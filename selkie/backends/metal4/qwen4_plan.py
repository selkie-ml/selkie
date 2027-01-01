"""Qwen4 weights, verified whole-round tapes and episode-scoped native decoding."""
from __future__ import annotations

import gc
import json
import struct
import sys
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from math import ceil, isfinite, prod
from operator import index
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ...contracts import require
from ...lower.execution_plan import (
    BarrierKind, BufferSlot, ExecutionPlan, RCB_FLAG_LOGITS, StorageClass,
    build_execution_plan, make_rcb,
)
from ...models.qwen4 import Qwen4Config
from . import qwen4_kernels as kernels
from .runner import Metal4Runner


_CTRL_STRUCT = struct.Struct("<I8i8iif8i8f3I4I8i8fI5I")
assert _CTRL_STRUCT.size == 256
_SHORTLIST, _PREFILL, _LOGITS, _REPAIR = 1, 2, 4, 8


def _flags(**values):
    for name, value in values.items():
        if type(value) is not bool:
            raise TypeError(f"{name} must be bool")


def _profile(profile):
    if type(profile) is not bool and (type(profile) is not str or profile not in ("off", "hw", "full")):
        raise ValueError("profile must be bool or 'off'/'hw'/'full'")


@dataclass(frozen=True, slots=True)
class Qwen4Ctrl:
    """Writable companion of the immutable round descriptor. Floats are binary32."""

    accepted_len: int = 0
    accept_path: tuple = (0,) * 8
    emitted_tokens: tuple = (0,) * 8
    bonus_token: int = 0
    target_p_top1: float = 0.
    mtp_top2_id: tuple = (0,) * 8
    mtp_top2_p: tuple = (0.,) * 8
    fifo_len: int = 0
    mtp_wave_b: int = 1
    mtp_wave_depth: int = 0
    mtp_wave_src: tuple = (0,) * 4
    verify_preds: tuple = (0,) * 8
    verify_probs: tuple = (0.,) * 8
    ctrl_flags: int = 0

    def pack(self) -> bytes:
        if (any(len(x) != 8 for x in (self.accept_path, self.emitted_tokens, self.mtp_top2_id,
                                      self.mtp_top2_p, self.verify_preds, self.verify_probs))
                or len(self.mtp_wave_src) != 4 or self.accepted_len > 8
                or self.ctrl_flags & ~15 or self.mtp_wave_depth > 1 or self.mtp_wave_b > 4):
            raise ValueError("Invalid Qwen4 control fields")
        return _CTRL_STRUCT.pack(
            self.accepted_len, *self.accept_path, *self.emitted_tokens, self.bonus_token,
            self.target_p_top1, *self.mtp_top2_id, *self.mtp_top2_p, self.fifo_len,
            self.mtp_wave_b, self.mtp_wave_depth, *self.mtp_wave_src, *self.verify_preds,
            *self.verify_probs, self.ctrl_flags, *(0,) * 5)

    @classmethod
    def unpack(cls, data: bytes) -> Qwen4Ctrl:
        a = _CTRL_STRUCT.unpack(data)
        if any(a[59:]):
            raise ValueError("Nonzero Qwen4 control padding")
        return cls(a[0], a[1:9], a[9:17], a[17], a[18], a[19:27], a[27:35],
                   *a[35:38], a[38:42], a[42:50], a[50:58], a[58])


@dataclass(frozen=True, slots=True)
class WeightStats:
    """Shared tensors count once."""
    codec: str
    total_bytes: int
    ple_bytes: int
    quantized_bytes: int
    unquantized_bytes: int
    shards_read: int
    tensors_loaded: int
    vision_excluded: int
    quantized_bytes_per_weight: float


@dataclass(frozen=True, slots=True)
class Qwen4NativeWeights:
    config: Qwen4Config
    target: dict[str, Any]
    draft: dict[str, Any] | None
    ple_table: Any
    layer_types: tuple[str, ...]
    ple_layer_idx: int | None
    stats: WeightStats


_SHARED_WEIGHTS = ("embed_tokens", "lm_head")


def _weight_config(config, codec, layer_types, ple):
    from dataclasses import fields

    if not isinstance(config, Qwen4Config):
        raw = config.get("text_config", config)
        aliases = {
            "num_hidden_layers": "layers", "hidden_size": "d_model", "vocab_size": "vocab",
            "num_attention_heads": "n_heads", "num_key_value_heads": "kv_heads",
            "num_experts": "experts", "num_experts_per_tok": "top_k", "eos_token_id": "eos",
            "moe_intermediate_size": "expert_dim", "linear_num_key_heads": "H_k",
            "linear_num_value_heads": "H_v", "linear_key_head_dim": "D_k",
            "linear_value_head_dim": "D_v",
        }
        names = {f.name for f in fields(Qwen4Config)}
        values = {aliases.get(k, k): v for k, v in raw.items() if aliases.get(k, k) in names}
        if isinstance(values.get("eos"), list):
            values["eos"] = values["eos"][0]
        config = Qwen4Config(**values)
        if layer_types is None:
            layer_types = raw.get("layer_types")
        if ple is ...:
            ple = raw.get("ple_layer_idx", ...)
            if ple is ... and "ple_layer_ids" in raw:
                ids = raw["ple_layer_ids"]
                ple = ids[0] - 1 if ids else None
    if codec is not None:
        config = replace(config, codec=codec)
    if config.codec not in ("bf16", "q4_g64") or config.expert_codec not in (None, "bf16", "q4_g64"):
        raise ValueError("expected bf16 or q4_g64 weights")
    if layer_types is None:
        layer_types = ("full_attention" if i % 4 == 3 else "linear_attention" for i in range(config.layers))
    aliases = {"delta": "linear_attention", "linear": "linear_attention", "deltanet": "linear_attention",
               "qsa": "full_attention", "full": "full_attention", "sparse_attention": "full_attention"}
    kinds = tuple(aliases.get(t.lower(), t.lower()) for t in layer_types)
    if len(kinds) != config.layers or set(kinds) - {"linear_attention", "full_attention"}:
        raise ValueError("expected a DeltaNet or QSA layer type per target layer")
    if ple is ...:
        ple = None
    if isinstance(ple, (list, tuple)):
        ple, = ple
    if ple is not None:
        raise ValueError("Unsupported extra embedding layer")
    return config, kinds, ple


def _source_shapes(c, kinds, ple):
    """Read the two block layouts from the model graph, permitting any layer order."""
    from ...models.qwen4 import qwen4_35b_a3b, qwen4_mtp

    cycle = qwen4_35b_a3b(c, layers=4)
    target = {w.name: w.shape for w in cycle.weight_packs[-1].weights}
    for i, kind in enumerate(kinds):
        block = cycle.weight_packs[0 if kind == "linear_attention" else 3]
        target.update({f"l{i}." + w.name[3:]: w.shape for w in block.weights})
    draft = {w.name: w.shape for p in qwen4_mtp(c).weight_packs for w in p.weights}
    return target, draft


def _fusion_groups(kinds):
    for i, kind in enumerate(kinds):
        p = f"l{i}."
        yield p + "shared_gu", ("gate_proj", "up_proj")
        if kind == "linear_attention":
            yield p + "qkvz", ("qkv", "z")
            yield p + "ab", ("a", "b")
        else:
            yield p + "qkv_idx", ("q_gate_proj", "k_proj", "v_proj", "index_qk")


def _projection_groups(kinds):
    for key, names in _fusion_groups(kinds):
        prefix = key.partition(".")[0] + "."
        yield key, tuple(prefix + name + ".weight" for name in names)


def _fuse_projection(dest, names, xp):
    """Use the same row order for shape inference, dense data and all three Q4 arrays."""
    rows = [dest.pop(name) for name in names]
    if xp is None:
        return (sum(s[0] for s in rows), rows[0][1])
    if isinstance(rows[0], tuple):
        fused = tuple(xp.concatenate(parts, axis=0) for parts in zip(*rows, strict=True))
    else:
        fused = xp.concatenate(rows, axis=0)
    if xp is not np:
        xp.eval(*(fused if isinstance(fused, tuple) else (fused,)))
    return fused


def _fuse_projections(dest, kinds, xp=None):
    for key, names in _projection_groups(kinds):
        if key not in dest:
            dest[key] = _fuse_projection(dest, names, xp)


def native_shapes(c, layer_types, ple_layer_idx):
    """Logical dense geometry after fusion."""
    target, draft = _source_shapes(c, layer_types, ple_layer_idx)
    _fuse_projections(target, layer_types)
    _fuse_projections(draft, ("full_attention",))
    return target, draft


def is_fp32(name):
    return (("norm" in name and not name.endswith(".delta_norm.weight"))
            or name.endswith((".A_log", ".dt_bias", ".router.weight", ".shared_expert_gate.weight")))


def is_quantized(c, name, shape, quantize_lm_head):
    _flags(quantize_lm_head=quantize_lm_head)
    codec = (c.expert_codec or c.codec) if ".experts." in name else c.codec
    return (codec == "q4_g64" and len(shape) >= 2 and shape[-1] % 64 == 0
            and name != "embed_tokens" and (name != "lm_head" or quantize_lm_head)
            and not is_fp32(name)
            and not name.endswith((".a.weight", ".b.weight", ".ab", ".block_inject", "_conv.weight")))


def _bf16_bits(value):
    if value.dtype == np.uint16:
        return np.ascontiguousarray(value)
    floats = np.ascontiguousarray(value, dtype=np.float32)
    bits = floats.view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    return np.where(np.isnan(floats), 0x7fc0, rounded).astype(np.uint16)


def _encode_tensor(c, name, value, xp, quantize_lm_head):
    """Fold gain offsets only on the raw checkpoint path."""
    _flags(quantize_lm_head=quantize_lm_head)
    if xp is np:
        if value.dtype == np.uint16:
            if not is_fp32(name) and not is_quantized(c, name, value.shape, quantize_lm_head):
                return value
            value = np.left_shift(value, 16, dtype=np.uint32).view(np.float32)
        value = value.astype(np.float32, copy=False)
    else:
        value = xp.array(value)
        if value.dtype == xp.uint16:
            value = value.view(xp.bfloat16)
    if is_fp32(name):
        value = value.astype(xp.float32)
        if "norm" in name:
            value = value + 1.0
    elif is_quantized(c, name, value.shape, quantize_lm_head):
        if xp is np:
            from ...pack import pack_q4_g64
            return pack_q4_g64(value, scale_dtype=np.float16)
        value = tuple(xp.quantize(value.astype(xp.float16), group_size=64, bits=4, mode="affine"))
    else:
        value = _bf16_bits(value) if xp is np else value.astype(xp.bfloat16)
    if xp is not np:
        xp.eval(*(value if isinstance(value, tuple) else (value,)))
    return value


def _nbytes(value):
    return int(value.nbytes) if hasattr(value, "nbytes") else memoryview(value).nbytes


def _finish_weights(c, kinds, ple, target, draft, table, shards, loaded, excluded):
    """Keep one binding each for embeddings and the readout, including the MTP case."""
    ple_bytes = 0 if table is None else _nbytes(table)
    dense, packed, count = ple_bytes, 0, 0
    for weights in (target, draft):
        for value in weights.values():
            if isinstance(value, tuple):
                packed += sum(map(_nbytes, value))
                count += 2 * _nbytes(value[0])
            else:
                dense += _nbytes(value)
    if draft:
        draft.update({name: target[name] for name in _SHARED_WEIGHTS})
    stats = WeightStats(c.codec, dense + packed, ple_bytes, packed, dense, shards, loaded,
                        excluded, packed / count if count else 0.)
    return Qwen4NativeWeights(c, target, draft or None, table, kinds, ple, stats)


def _weight_allocator(ext):
    if ext is None and sys.platform == "darwin":
        from .build_ext import load_metal4_ext
        ext = load_metal4_ext()
        if not ext.device_info()["supports_metal4"]:
            return None  # Offline packing uses the existing size-guarded NumPy path.
    return getattr(ext, "alloc_weight_buffer", None)


def _upload(value, alloc):
    if isinstance(value, tuple):
        return tuple(_upload(a, alloc) for a in value)
    if alloc is None or not isinstance(value, np.ndarray):
        return value
    buf = alloc(value.nbytes)
    with memoryview(buf) as dst:
        dst[:] = memoryview(np.ascontiguousarray(value)).cast("B")
    buf.seal()
    return buf


def _upload_projections(target, draft, alloc):
    # Replace arrays one tensor at a time. Immutable
    # bindings are then shared across context lengths and all episode leases.
    if alloc is not None:
        for group in (target, draft):
            for key, value in group.items():
                group[key] = _upload(value, alloc)


def _check_numpy_size(size, allow_numpy_fallback):
    _flags(allow_numpy_fallback=allow_numpy_fallback)
    if size > 4 * 1024**3 and not allow_numpy_fallback:
        raise ValueError("NumPy fallback for weights > 4 GiB requires allow_numpy_fallback=True")


def _guard_numpy(c, shapes, quant_head, allow_numpy_fallback):
    _flags(quantize_lm_head=quant_head, allow_numpy_fallback=allow_numpy_fallback)
    if allow_numpy_fallback:
        return
    size = 0
    for side, group in enumerate(shapes):
        for key, shape in group.items():
            if side and key in _SHARED_WEIGHTS:
                continue
            n = prod(shape)
            # Each Q4 group has 32 packed bytes and two FP16 parameters.
            size += (n // 64 * 36 if is_quantized(c, key, shape, quant_head)
                     else n * (4 if is_fp32(key) else 2))
    _check_numpy_size(size, allow_numpy_fallback)


def pack_qwen4_native_weights(weights_obj, *, ext=None, allow_large_copy: bool = False,
                              allow_numpy_fallback: bool = False) -> Qwen4NativeWeights:
    """Adapt already encoded arrays without folding gains or quantizing a second time."""
    _flags(allow_large_copy=allow_large_copy, allow_numpy_fallback=allow_numpy_fallback)
    w = weights_obj
    c, kinds, ple = _weight_config(w.config, None, w.layer_types, w.ple_layer_idx)
    if getattr(w, "ple_table", None) is not None or getattr(w, "ple_shards", ()):
        raise ValueError("Unsupported extra checkpoint tables")
    source_shapes = _source_shapes(c, kinds, ple)
    if isinstance(w, Qwen4NativeWeights):
        numpy_bytes = sum(a.nbytes for side, group in enumerate((w.target, w.draft or {}))
                          for key, value in group.items() if not side or key not in _SHARED_WEIGHTS
                          for a in (value if isinstance(value, tuple) else (value,))
                          if isinstance(a, np.ndarray))
        if not numpy_bytes:
            return w
        _check_numpy_size(max(w.stats.total_bytes, numpy_bytes), allow_numpy_fallback)
        alloc = _weight_allocator(ext)
        if alloc is None:
            return w
        target, draft = dict(w.target), dict(w.draft or {})
        for name in _SHARED_WEIGHTS:
            draft.pop(name, None)
        _upload_projections(target, draft, alloc)
        if draft:
            draft.update({name: target[name] for name in _SHARED_WEIGHTS})
        return replace(w, target=target, draft=draft or None)
    xp = w.xp
    target, draft = {}, {}
    quant_head = isinstance(w.target["lm_head"], tuple)
    if xp is np:
        _guard_numpy(c, source_shapes[:1] if w.draft is None else source_shapes,
                     quant_head, allow_numpy_fallback)
    alloc = _weight_allocator(ext)
    shapes = native_shapes(c, kinds, ple)
    for source, dest, layout, expected in (
        (w.target, target, kinds, shapes[0]), (w.draft, draft, ("full_attention",), shapes[1])
    ):
        if source is None:
            continue
        values = dict(source)
        for key in tuple(values):
            if key.endswith(".down_inject"):
                p = key.removesuffix("down_inject")
                both = values.pop(key)
                values[p + "down"] = both[:c.hc_rank]
                values[p + "block_inject"] = both[c.hc_rank:]
        _fuse_projections(values, layout, xp)
        for name, shape in expected.items():
            if dest is draft and name in _SHARED_WEIGHTS:
                continue
            value = values[name]
            if is_quantized(c, name, shape, quant_head):
                geometry = tuple((*shape[:-1], shape[-1] // n) for n in (8, 64, 64))
                if (not isinstance(value, tuple) or tuple(a.shape for a in value) != geometry
                        or tuple(a.dtype for a in value) != (xp.uint32, xp.float16, xp.float16)):
                    raise ValueError(f"incorrect Q4 layout for {name}")
                dest[name] = tuple(xp.ascontiguousarray(a) for a in value) if xp is np else value
            else:
                if isinstance(value, tuple) or value.shape != shape:
                    raise ValueError(f"incorrect dense layout for {name}")
                if xp is np:
                    value = np.ascontiguousarray(value, dtype=np.float32) if is_fp32(name) else _bf16_bits(value)
                else:
                    value = value.astype(xp.float32 if is_fp32(name) else xp.bfloat16)
                dest[name] = value
    _upload_projections(target, draft, alloc)
    s = w.stats
    return _finish_weights(c, kinds, ple, target, draft, None,
                           s.shards_read, s.tensors_loaded, s.vision_excluded)


_HF_SUFFIXES = {
    "embed_tokens": "embed_tokens.weight", "lm_head": "lm_head.weight",
    "qkv.weight": "linear_attn.in_proj_qkv.weight", "z.weight": "linear_attn.in_proj_z.weight",
    "a.weight": "linear_attn.in_proj_a.weight", "b.weight": "linear_attn.in_proj_b.weight",
    "delta_conv.weight": "linear_attn.conv1d.weight", "delta_norm.weight": "linear_attn.norm.weight",
    "A_log": "linear_attn.A_log", "dt_bias": "linear_attn.dt_bias",
    "q_gate_proj.weight": "self_attn.q_proj.weight",
    "index_qk.weight": "self_attn.indexer.index_qk_proj.weight",
    "index_q_norm.weight": "self_attn.indexer.q_layernorm.weight",
    "index_k_norm.weight": "self_attn.indexer.k_layernorm.weight",
    "router.weight": "mlp.gate.weight", "shared_expert_gate.weight": "mlp.shared_expert_gate.weight",
    **{k + ".weight": "self_attn." + k + ".weight" for k in ("k_proj", "v_proj", "q_norm", "k_norm")},
    **{k: "mlp." + k for k in ("experts.gate_up_proj", "experts.down_proj")},
    **{k + ".weight": "mlp.shared_expert." + k + ".weight" for k in ("gate_proj", "up_proj", "down_proj")},
    **{key + "." + suffix: prefix + "." + name + ".weight"
       for key, prefix in (("attn_hc", "attn_hyper_connection"), ("mlp_hc", "mlp_hyper_connection"),
                           ("mixer", "hyper_connection_mixer"))
       for suffix, name in (("hc_norm.weight", "hc_norm"), ("down", "input_mix_weight_down"),
                            ("up", "input_mix_weight_up"), ("block_inject", "block_inject_weight"))},
}


def _weight_aliases(shapes, kinds):
    aliases = {}
    for name in shapes:
        short = name.removesuffix(".weight").replace("experts.gate_up_proj", "moe_gu")
        short = short.replace("experts.down_proj", "moe_down")
        first, _, suffix = name.partition(".")
        if first.startswith("l") and first[1:].isdigit():
            i = int(first[1:])
            prefix = f"layers.{i}."
            if suffix == "o_proj.weight":
                hf = "linear_attn.out_proj.weight" if kinds[i] == "linear_attention" else "self_attn.o_proj.weight"
            else:
                hf = _HF_SUFFIXES[suffix]
        else:
            prefix, hf = "", _HF_SUFFIXES.get(name, name)
        for key in (name, short, prefix + hf):
            aliases[key] = name
    return aliases


def _select_shards(directory, index, shapes, kinds):
    aliases = (_weight_aliases(shapes[0], kinds), _weight_aliases(shapes[1], ("full_attention",)))
    files, seen = {}, (set(), set())
    excluded = 0
    for key, filename in index.items():
        if "vision" in key or "visual" in key:
            excluded += 1
            continue
        short = key.removeprefix("model.").removeprefix("language_model.")
        side = int(short.startswith("mtp."))
        short = short.removeprefix("mtp.")
        name = aliases[side].get(short)
        if name is None or (side and name in _SHARED_WEIGHTS):
            continue
        if name in seen[side]:
            raise ValueError(f"duplicate Qwen4 tensor {key}")
        seen[side].add(name)
        if not filename or Path(filename).name != filename or filename == "..":
            raise ValueError("expected a local checkpoint shard filename")
        files.setdefault(directory / filename, {})[key] = side, name
    for i, names in enumerate(seen):
        if i and not names:
            continue
        missing = shapes[i].keys() - names - (set(_SHARED_WEIGHTS) if i else set())
        if missing:
            raise ValueError(f"missing Qwen4 tensor {min(missing)}")
    return files, excluded


def _read_weight_shard(path, entries, shapes, dest, c, quantize_lm_head, groups, alloc):
    """Read selected text weight ranges only."""
    _flags(quantize_lm_head=quantize_lm_head)
    dtypes = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "F64": "<f8",
              "I32": "<i4", "I64": "<i8", "U32": "<u4", "U64": "<u8"}
    size = path.stat().st_size
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        base = 8 + length
        if not 0 < length <= 100_000_000 or base > size:
            raise ValueError(f"invalid safetensors header in {path.name}")
        header = json.loads(stream.read(length))
        missing = entries.keys() - header.keys()
        if missing:
            raise ValueError(f"missing Qwen4 tensor {min(missing)} in {path.name}")
        previous = 0
        for key in sorted(entries, key=lambda k: header[k]["data_offsets"][0]):
            side, name = entries[key]
            entry = header[key]
            start, end = entry["data_offsets"]
            shape = tuple(entry["shape"])
            dtype = np.dtype(dtypes[entry["dtype"]])
            if (type(start) is not int or type(end) is not int
                    or not previous <= start < end <= size - base
                    or any(type(n) is not int or n <= 0 for n in shape)
                    or end - start != prod(shape) * dtype.itemsize):
                raise ValueError(f"invalid safetensors extent for {key}")
            previous = end
            expected = shapes[side][name]
            if shape != expected and not ("norm" in name and prod(shape) == expected[0]):
                raise ValueError(f"{key} expected {expected}, got {shape}")
            if dtype.kind != "f" and entry["dtype"] != "BF16":
                raise ValueError(f"expected floating-point weights for {key}")
            stream.seek(base + start)
            value = np.fromfile(stream, dtype, prod(shape)).reshape(expected)
            weights = dest[side]
            weights[name] = _encode_tensor(c, name, value, np, quantize_lm_head)
            del value
            # Keep incomplete groups across shards, in each model's own dictionary.
            if group := groups[side].get(name):
                name, members = group
                if not all(member in weights for member in members):
                    continue
                weights[name] = _fuse_projection(weights, members, np)
            if alloc is not None:
                weights[name] = _upload(weights[name], alloc)


def load_qwen4_native_weights(model_dir, *, ext=None, codec="q4_g64", quantize_lm_head=True,
                              layer_types=None, ple_layer_idx=...,
                              allow_numpy_fallback: bool = False) -> Qwen4NativeWeights:
    """Stream an indexed local text checkpoint into native immutable weight bindings."""
    _flags(quantize_lm_head=quantize_lm_head, allow_numpy_fallback=allow_numpy_fallback)
    directory = Path(model_dir)
    raw = json.loads((directory / "config.json").read_text())
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    c, kinds, ple = _weight_config(raw, codec, layer_types, ple_layer_idx)
    shapes = _source_shapes(c, kinds, ple)
    alloc = _weight_allocator(ext)
    if alloc is None:
        has_draft = any(key.removeprefix("model.").removeprefix("language_model.").startswith("mtp.")
                        for key in index)
        _guard_numpy(c, shapes if has_draft else shapes[:1], quantize_lm_head, allow_numpy_fallback)
    files, excluded = _select_shards(directory, index, shapes, kinds)
    groups = tuple(
        {name: (key, members) for key, members in _projection_groups(layout) for name in members}
        for layout in (kinds, ("full_attention",))
    )
    target, draft = {}, {}
    for path, entries in files.items():
        _read_weight_shard(path, entries, shapes, (target, draft), c, quantize_lm_head, groups, alloc)
        gc.collect()
    return _finish_weights(c, kinds, ple, target, draft, None, len(files),
                           sum(map(len, files.values())), excluded)


@dataclass(frozen=True)
class Qwen4PlanBundle:
    """Unbound plans share one slot table. Shape-only bundles have no model bindings."""
    config: Qwen4Config
    max_len: int
    named_plans: dict[str, tuple[ExecutionPlan, ...]]
    slots: tuple[BufferSlot, ...]
    slot_ids: dict[str, int]
    logical_slot_map: dict[str, tuple[int, int, int]]
    bindings: dict[int, Any]
    draft_shortlist_size: int
    draft_fifo_cap: int

    @property
    def logical_slot_count(self):
        return len(self.logical_slot_map)

    def journal_bytes(self, m):
        return sum(s.nbytes * m // 8 for s in self.slots if s.name.startswith("delta_journal_"))


class _Layout:
    def __init__(self, c, weights, length, shortlist, cap):
        _, self.kinds, self.ple = _weight_config(
            c, None, getattr(weights, "layer_types", None), getattr(weights, "ple_layer_idx", ...))
        self.c, self.max_len = c, length
        self.shape_only = weights is None
        self.draft = weights is None or weights.draft is not None
        self.nd = self.kinds.count("linear_attention")
        self.nq = c.layers - self.nd
        self.shortlist_size, self.fifo_cap = min(c.vocab, shortlist), cap
        self.ids, self.logical, self.bindings, self.slots = {}, {}, {}, []
        for name in ("rcb", "qwen4_ctrl"):
            self.add(name, (256,), "uint8", StorageClass.CTRL_IO)
        self.state()
        self.weights(weights)

    def add(self, key, shape, dtype="bf16", storage=StorageClass.EPISODE_RW, value=None):
        n = len(self.slots)
        self.ids[key] = n
        size = prod(shape) * {"bf16": 2, "float16": 2, "float32": 4, "int32": 4,
                              "uint32": 4, "int64": 8, "uint64": 8, "uint8": 1}[dtype]
        ro = storage == StorageClass.WEIGHT_RO
        self.slots.append(BufferSlot(n, key, storage, size, 128, dtype, shape, not ro))
        if value is not None:
            if isinstance(value, np.ndarray):
                binding = ("owned", "shared", value.tobytes())
            elif hasattr(value, "seal"):
                binding = ("weight_buf", value, None)
            else:
                binding = value
            if _nbytes(value) != size:
                raise ValueError(f"Wrong weight size for {key}")
            self.bindings[n] = binding

    def logical_view(self, name, slot, row=0, count=1, size=None):
        i = self.ids[slot]
        stride = size or self.slots[i].nbytes // count
        self.logical[name] = (i, row * stride, stride)

    def state(self):
        c, length = self.c, self.max_len
        nk, nv = c.H_k * c.D_k, c.H_v * c.D_v
        nd, nq, r = self.nd, self.nq, c.index_dim
        wide = c.streams * c.d_model
        if nd:
            self.add("delta_states", (nd, c.H_v, c.D_v, c.D_k), "float32")
            self.add("delta_conv_hists", (nd, 3, 2*nk + nv))
            self.add("delta_conv_pending", (nd, 8, 2*nk + nv))
            self.add("delta_journal_k", (nd, 8, c.H_k, c.D_k), "float32")
            self.add("delta_journal_u", (nd, 8, c.H_v, c.D_v), "float32")
            self.add("delta_journal_g", (nd, 8, c.H_v), "float32")
        attn = ("kv", "index_blocks", "index_raw_tail")
        for prefix, dims in (("qsa_", (nq,)), ("mtp_", ())):
            if not (nq if dims else self.draft):
                continue
            self.add(prefix+"kv", (*dims, 2, length, c.kv_heads, c.head_dim))
            self.add(prefix+"index_blocks", (*dims, (length+3)//4, r))
            self.add(prefix+"index_raw_tail", (*dims, 3, r))
            self.add(prefix+"pending_kv", (*dims, 2, 8, c.kv_heads, c.head_dim))
            self.add(prefix+"pending_blocks", (*dims, 8, r))
            self.add(prefix+"pending_raw", (*dims, 8, r))
            self.add(prefix+"selected_blocks", (*dims, 8, c.budget//4), "int32")
        di = qi = 0
        for i, kind in enumerate(self.kinds):
            p = f"l{i}."
            if kind == "linear_attention":
                self.logical_view(p+"delta_state", "delta_states", di, nd)
                self.logical_view(p+"delta_conv_hist", "delta_conv_hists", di, nd)
                di += 1
            else:
                for key in attn:
                    self.logical_view(p+key, "qsa_"+key, qi, nq)
                qi += 1
        self.add("target_lengths", (4,), "int32")
        self.add("target_pending_hidden", (8, c.streams, c.d_model))
        self.add("debug_logits", (8, c.vocab))
        # Direct host readback avoids a maintenance submission on ring zero.
        self.bindings[self.ids["debug_logits"]] = ("owned", "shared", None)
        for j, scope in enumerate(("target", "draft") if self.draft else ("target",)):
            self.add(scope+"_wide_hidden", (c.streams, c.d_model))
            self.add(scope+"_rng", (2,), "uint64")
            self.logical_view(scope+".wide_hidden", scope+"_wide_hidden")
            self.logical_view(scope+".lengths", "target_lengths", j, size=4)
            self.logical_view(scope+".rng", scope+"_rng")
        if self.draft:
            for key in attn:
                self.logical_view("mtp.l0."+key, "mtp_"+key)
            self.add("draft_fifo_ids", (self.fifo_cap,), "int32")
            self.add("draft_fifo_bitmap", ((c.vocab+31)//32,), "uint32")
            self.add("draft_fifo_cursor", (1,), "uint32")
            self.add("mtp_w1_hidden", (2, c.streams, c.d_model))
            self.add("mtp_w1_kv", (2, 2, c.kv_heads, c.head_dim))
            self.add("mtp_w1_block", (2, r))
            self.add("mtp_w1_raw", (2, r))

    def weights(self, weights):
        c, ro = self.c, StorageClass.WEIGHT_RO
        head_q4 = weights is None or isinstance(weights.target["lm_head"], tuple)
        for j, shapes in enumerate(native_shapes(c, self.kinds, self.ple)):
            if j and not self.draft:
                break
            group = None if weights is None else (weights.draft if j else weights.target)
            for key, shape in sorted(shapes.items()):
                name = ("mtp." if j else "") + key
                value = None if group is None else group[key]
                packed = is_quantized(c, key, shape, head_q4)
                parts = ((".words", 8, "uint32"), (".scales", 64, "float16"),
                         (".biases", 64, "float16")) if packed else (
                             ("", 1, "float32" if is_fp32(key) else "bf16"),)
                for part, (suffix, divisor, dtype) in enumerate(parts):
                    if j and key in _SHARED_WEIGHTS:
                        self.ids[name+suffix] = self.ids[key+suffix]
                        continue
                    arr = value[part] if packed and value is not None else value
                    self.add(name+suffix, (*shape[:-1], shape[-1]//divisor), dtype, ro, arr)
        if self.draft:
            s = self.shortlist_size
            ids = np.arange(s, dtype=np.int32)
            tail = min(c.vocab-c.eos, 276) if c.eos >= s else 0
            if 0 < tail < s:
                ids[-tail:] = np.arange(c.eos, c.eos+tail)
            bitmap = np.zeros((c.vocab+31)//32, np.uint32)
            np.bitwise_or.at(bitmap, ids//32, np.uint32(1) << (ids%32).astype(np.uint32))
            self.add("shortlist_ids", ids.shape, "int32", ro, ids)
            self.add("shortlist_bitmap", bitmap.shape, "uint32", ro, bitmap)


def build_qwen4_execution_plans(config, weights=None, *, max_len=4096, mode="direct_m4",
                                draft_shortlist_size=32768, draft_fifo_cap=2048,
                                schedule_dag_opt: bool = False, eliminate_war_aliases: bool = True):
    """Build all tapes without importing an accelerator SDK. None selects a shape-only pair."""
    c = config
    if (mode not in ("direct_m4", "hybrid_icb4") or not 1 <= max_len <= 4096
            or not 1 <= draft_fifo_cap <= 2048 or draft_shortlist_size < 1
            or c.budget < 4 or c.budget % 4 or c.kv_codec != "bf16"
            or c.n_heads % c.kv_heads or c.H_v % c.H_k
            or c.rope_dim % 2 or not 0 <= c.rope_dim <= min(c.index_dim, c.head_dim)
            or not 1 <= c.top_k <= min(c.experts, 8)):
        raise ValueError("Unsupported Qwen4 plan dimensions or mode")
    if weights is not None:
        if not isinstance(weights, Qwen4NativeWeights):
            weights = pack_qwen4_native_weights(weights)
        if weights.config != c:
            raise ValueError("Model and weights disagree")
    layout = _Layout(c, weights, max_len, draft_shortlist_size, draft_fifo_cap)
    widths = dict(target_ar=(1,), target_vacr=(4, 8), target_verify=(4, 8), target_commit=(4, 8))
    if layout.draft:
        widths["mtp_wave"] = (4,)
    tapes = {(kind, m): kernels.make_tape(layout, kind, m)
             for kind, sizes in widths.items() for m in sizes}
    arena = max(t.allocate() for t in tapes.values())
    layout.add("scratch", (arena,), "uint8", StorageClass.SCRATCH_TEMP)
    if layout.draft:
        draft_bytes = max(t.draft_bytes for t in tapes.values())
        layout.add("draft_scratch", (draft_bytes,), "uint8", StorageClass.SCRATCH_TEMP)
    slots = tuple(layout.slots)

    def build(t, short=False):
        _flags(short=short)
        epochs = tuple(t.epochs())
        if short:
            # The runner checks LM panel geometry at compile time. Specialize
            # only that launch, preserving the global reducer's full row stride.
            panels = ceil(min(c.vocab, layout.shortlist_size + draft_fifo_cap)/kernels.LM_PANEL_ROWS)
            epochs = tuple(replace(e, ops=tuple(
                replace(op, grid=(panels, 1, 1)) if op.op_id.startswith("q4_draft_lm_head_shortlist_panel")
                else op for op in e.ops)) for e in epochs)
        return build_execution_plan(t.bucket, slots, epochs, t.artifacts.values(),
                                    rcb_slot=0, out_slot=1, force_direct=mode == "direct_m4",
                                    auto_barriers=True, cache_line_bytes=128, dag_layout_map=layout.logical,
                                    schedule_dag_opt=schedule_dag_opt, eliminate_war_aliases=eliminate_war_aliases)

    plans = {kind: tuple(build(tapes[kind, m]) for m in sizes) for kind, sizes in widths.items()}
    if layout.draft and layout.shortlist_size + draft_fifo_cap < c.vocab:
        for kind in ("target_vacr", "mtp_wave"):
            plans[kind+"_shortlist"] = tuple(build(tapes[kind, m], True) for m in widths[kind])
    return Qwen4PlanBundle(c, max_len, plans, slots, layout.ids, layout.logical, layout.bindings,
                           layout.shortlist_size, draft_fifo_cap)


def predict_qwen4_native_selkie_sim(profile=None, config=None, *, bundle=None, m=1, ctx=None,
                                    e_l=1., mtp_steps=0, use_shortlist=False, codec=None,
                                    expert_union_exp=.56, wave_widths=None):
    """Estimate native latency from tape counts and a bandwidth floor for active weights/state.

    mtp_steps counts the repair pass plus zero to two additional speculative waves.
    Pass wave_widths to specify the active branches for each extra submission.
    The default assumes a linear three-token proposal at M=4 with two waves,
    and tree proposals for M>=5 or M=4 with one wave.
    """
    from ...sim import SelkieSim
    from ...target import HARDWARE_PROFILES

    _flags(use_shortlist=use_shortlist)
    if isinstance(profile, Qwen4PlanBundle):
        bundle, profile = profile, None
    if profile is None or isinstance(profile, str):
        profile = HARDWARE_PROFILES[profile or "m5_ultra_80c"]
    sim = SelkieSim(profile, runtime="direct_m4")
    if bundle is None:
        c = config or Qwen4Config()
        bundle = build_qwen4_execution_plans(replace(c, codec=codec or c.codec))
    c = bundle.config
    if ctx is None:
        ctx = min(128, bundle.max_len)
    if (type(m) is not int or type(mtp_steps) is not int
            or not 1 <= m <= 8 or not 0 < e_l <= m or not 0 <= ctx <= bundle.max_len
            or not 0 <= mtp_steps <= 3 or not 0 <= expert_union_exp <= 1):
        raise ValueError("Invalid round geometry")
    waves = max(0, mtp_steps-1)
    if wave_widths is None:
        tree = m >= 5 or (m == 4 and waves == 1)
        wave_widths = ((2, min(3, m-3)) if tree else (1, 1))[:waves]
    wave_widths = tuple(wave_widths)
    if len(wave_widths) != waves or any(type(n) is not int or not 1 <= n <= 4 for n in wave_widths):
        raise ValueError("Expected one active branch width per speculative wave")
    if mtp_steps and "mtp_wave" not in bundle.named_plans:
        raise ValueError("Missing draft weights")
    kind = "target_ar" if m == 1 and not mtp_steps else "target_vacr"
    totals = dict(dispatches=0, barriers=0, segments=0, active_bytes_per_round=0.)
    submissions = [(n, "mtp_wave") for n in wave_widths] + [(m, kind)]
    for active, name in submissions:
        wave = name == "mtp_wave"
        if use_shortlist and name+"_shortlist" in bundle.named_plans:
            name += "_shortlist"
        tape = next(p for p in bundle.named_plans[name] if p.bucket_m >= active)
        counts = dict(dispatches=0, barriers=0, segments=len(tape.segments))
        traffic = 0.
        draft = wave
        for e in tape.epochs:
            counts["barriers"] += int(e.pre_barrier != BarrierKind.NONE)
            for op in e.ops:
                counts["dispatches"] += 1
                if op.op_id.startswith("q4_mtp_input_norm"):
                    draft = True
                if draft and not mtp_steps:
                    continue
                rows = e_l if draft and not wave else active
                for b in op.bindings:
                    s = tape.slots[b.slot_id]
                    if s.storage == StorageClass.WEIGHT_RO:
                        fraction = 1.
                        if s.name == "embed_tokens":
                            traffic += 2*c.d_model*rows
                            continue
                        if ".experts." in s.name:
                            fraction = min(1., c.top_k*rows**expert_union_exp/c.experts)
                        if draft and use_shortlist and s.name.startswith("lm_head"):
                            fraction = min(1., (bundle.draft_shortlist_size+bundle.draft_fifo_cap)/c.vocab)
                        traffic += fraction*s.nbytes
                if op.op_id.startswith("q4_qsa_sdpa_merge"):
                    traffic += 4*rows*c.n_heads*4*(c.head_dim+2)
                elif op.op_id.startswith("q4_qsa_sdpa"):
                    traffic += 4*c.kv_heads*c.head_dim*min(ctx, c.budget+3)
                    if op.op_id.startswith("q4_qsa_sdpa_split"):
                        traffic += 4*rows*c.n_heads*4*(c.head_dim+2)
                if op.op_id.startswith(("q4_delta_verify", "q4_delta_scan_ar", "q4_delta_commit")):
                    traffic += 4*c.H_v*c.D_v*c.D_k * (
                        2*op.grid[2] if "verify" not in op.op_id else 1)
        result = sim.simulate_tape_round(traffic/(1e6*profile.dram_read_gbs), **counts, M=active)
        totals["active_bytes_per_round"] += traffic
        for key, value in (counts | result).items():
            if key not in ("runtime", "gpu_tok_s", "wall_tok_s"):
                totals[key] = totals.get(key, 0) + value
    totals["active_bytes_per_round"] = int(totals["active_bytes_per_round"])
    return dict(totals, runtime=sim.runtime, barrier_us=sim.profile.serial_drain_us,
                gpu_tok_s=1000*e_l/totals["gpu_ms_per_round"],
                wall_tok_s=1000*e_l/totals["wall_ms_per_round"])


@dataclass(frozen=True)
class RoundResult:
    ctrl: Qwen4Ctrl
    receipt: Any
    logits: np.ndarray | None = None
    journal_bytes: int = 0
    qsa_selected_blocks: np.ndarray | None = None

    @property
    def next_token(self):
        return self.ctrl.bonus_token

    @property
    def accepted_path(self):
        return self.ctrl.accept_path[:self.ctrl.accepted_len]

    @property
    def emitted_tokens(self):
        return self.ctrl.emitted_tokens[:self.ctrl.accepted_len]

    @property
    def top2(self):
        c = self.ctrl
        return tuple(tuple(zip(c.mtp_top2_id[i:i+2], c.mtp_top2_p[i:i+2]))
                     for i in range(0, 2*c.mtp_wave_b, 2))


@dataclass(frozen=True)
class GenerationResult:
    tokens: list[int]
    telemetry: dict

    @property
    def wipe_receipt(self):
        return self.telemetry["wipe_receipt"]


class Qwen4NativeEpisode:
    """One runner lease. Only explicitly requested debugging data crosses to the host."""

    def __init__(self, engine, bundle, lease):
        self.engine, self.bundle, self._lease = engine, bundle, lease
        self.max_len = bundle.max_len
        self.pos = self.draft_pos = self.wave_rows = 0
        self.ctrl = Qwen4Ctrl()
        self.seed = self.expected_root = self.pending = self.prepared = None
        self.pipelined = engine.pipelined
        self.ring = 0
        self.receipts = []
        self.prepare_us = self.exposed_prepare_us = self.commit_us = 0.
        self._invalid = False
        self.session = lease.__enter__()

    @property
    def closed(self):
        return self._invalid or self.session.closed

    @property
    def wipe_receipt(self):
        return self.session.wipe_receipt

    def __enter__(self):
        self.engine._check(self)
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()
        else:
            with suppress(BaseException):
                self.close()

    def close(self):
        if not self._invalid:
            self._invalid = True
            self.ctrl = Qwen4Ctrl()
            self.seed = self.expected_root = self.pending = self.prepared = None
            self.wave_rows = self.draft_pos = self.pos = 0
            self._lease.__exit__(None, None, None)
        return self.wipe_receipt

    @contextmanager
    def _submitted(self):
        """A failed submission, readback or publication can leave the device ahead of the host."""
        try:
            yield
        except BaseException:
            self.prepared = self.pending = None
            # The runner drains outstanding tickets on close, including a failed wait.
            with suppress(BaseException):
                self.close()
            raise

    def read(self, name):
        """Read a physical slot or a single logical view for parity audits."""
        # Private-buffer transfers use the runner's maintenance command buffer
        # on ring slot zero, invalidating any outstanding preparation there.
        if self.ring == 0:
            self.prepared = None
        if name in self.bundle.logical_slot_map:
            return self.session.read_slot_range(*self.bundle.logical_slot_map[name])
        return self.session.read_slot_bytes(self.bundle.slot_ids[name])

    def _validate_controls(self, kind, rcb, ctrl):
        """Check both descriptors together before publishing either one."""
        m, flags = rcb.active_M, ctrl.ctrl_flags
        vocab = self.engine.config.vocab
        _deployment_parents(self, m, rcb.anc[:m], prefill=bool(flags & _PREFILL))
        if (rcb.pos != self.pos or rcb.max_ctx != self.max_len
                or self.pos + m > self.max_len or rcb.kv_span > self.max_len
                or rcb.ring_cursor != (rcb.pos & 1023) or rcb.flash_splits > 1024
                or rcb._rsv0 or rcb.flags & ~RCB_FLAG_LOGITS
                or any(not 0 <= v < vocab for v in rcb.tokens[:m])):
            raise ValueError("Invalid Qwen4 control position or capacity")
        if not 0 <= ctrl.fifo_len <= self.bundle.draft_fifo_cap or ctrl.fifo_len != self.ctrl.fifo_len:
            raise ValueError("Invalid draft FIFO length")
        if kind == "target_commit":
            if rcb != self.pending or not 0 <= ctrl.accepted_len <= m:
                raise ValueError("Commit must reference the pending verification")
            if (ctrl.verify_preds != self.ctrl.verify_preds
                    or any(not 0 <= v < vocab for v in ctrl.verify_preds[:m])):
                raise ValueError("Invalid pending prediction")
            parent = -1
            for j in ctrl.accept_path[:ctrl.accepted_len]:
                if not 0 <= j < m or rcb.anc[j] != parent:
                    raise ValueError("Expected a connected accepted path")
                parent = j
            return
        wave = kind == "mtp_wave"
        if kind not in ("target_ar", "target_verify", "target_vacr", "mtp_wave") or ctrl.accepted_len:
            raise ValueError("Invalid Qwen4 operation or accepted length")
        if (bool(flags & _LOGITS) != bool(rcb.flags & RCB_FLAG_LOGITS)
                or (kind != "target_vacr" and flags & ~(_SHORTLIST if wave else _LOGITS))):
            raise ValueError("Invalid Qwen4 flags for operation")
        anc = rcb.anc[:m]
        if wave:
            depth = ctrl.mtp_wave_depth
            if (m != ctrl.mtp_wave_b or depth not in (0, 1) or anc != (-1,)*m
                    or any(not 0 <= i < (self.wave_rows if depth else 2) for i in ctrl.mtp_wave_src[:m])):
                raise ValueError("Invalid MTP wave or parent branches")
            if self.seed is None or self.pos != self.draft_pos:
                raise RuntimeError("MTP requires a synchronized draft prefix")
        if flags & _PREFILL:
            if anc != tuple(range(-1, m-1)) or not -1 <= ctrl.bonus_token < vocab:
                raise ValueError("Invalid prefill chain or lookahead token")
        if flags & _REPAIR:
            if self.engine.weights.draft is None or self.pos != self.draft_pos:
                raise RuntimeError("Draft prefix is out of sync")
            if not flags & _PREFILL and self.seed is not None and rcb.tokens[0] != self.expected_root:
                raise ValueError("Repair root must match the previous bonus token")
        masks, positions = _row_geometry(self.pos, anc, ctrl.mtp_wave_depth if wave else None)
        if (positions != rcb.row_pos[:m] or masks != rcb.tree_mask[:m]
                or rcb.kv_span != max(positions)+1 or rcb.tree_depth != max(positions)-self.pos):
            raise ValueError("Inconsistent Qwen4 row positions or ancestry")

    def dispatch(self, kind, rcb, ctrl, profile, anticipate=None):
        """Only encode tape geometry ahead. Publish both controls after the preceding wait."""
        self.engine._check(self)
        _profile(profile)
        _flags(pipelined=self.pipelined)
        self._validate_controls(kind, rcb, ctrl)

        def key(name, width):
            if ctrl.ctrl_flags & _SHORTLIST and name+"_shortlist" in self.bundle.named_plans:
                name += "_shortlist"
            if not any(p.bucket_m == width for p in self.bundle.named_plans.get(name, ())):
                raise ValueError("Unknown Qwen4 tape or bucket width")
            return name, width, profile

        def prepare(spec):
            name, width, timing = spec
            self.prepared = None
            report = self.session.prepare_round(self.ring, width, profile=timing, plan_kind=name)
            self.prepared = spec
            self.prepare_us += report["prepare_encode_us"]
            return report["prepare_encode_us"]

        spec = key(kind, rcb.bucket_M)
        upcoming = key(*anticipate) if anticipate is not None else None
        self.session.write_slot_range(1, 0, ctrl.pack())
        if self.pipelined and self.prepared != spec:
            self.exposed_prepare_us += prepare(spec)
        self.prepared = None
        with self._submitted():
            if self.pipelined:
                ticket = self.session.commit_prepared(self.ring, rcb, sync=False)
                self.ring = (self.ring+1) % 3
                if upcoming is not None:
                    try:
                        prepare(upcoming)
                    except BaseException:
                        with suppress(BaseException):
                            self.session.wait(ticket)
                        raise
            else:
                ticket = self.session.submit(rcb.bucket_M, rcb, plan_kind=spec[0], profile=profile)
            receipt = self.session.wait(ticket)
            # The runner times encoding on submit, late control publication plus
            # commit on commit_prepared. Anticipation has its own timer above.
            if self.pipelined:
                self.commit_us += receipt.cpu_encode_us
            else:
                self.prepare_us += receipt.cpu_encode_us
                self.exposed_prepare_us += receipt.cpu_encode_us
            self.receipts.append(receipt)
            result = Qwen4Ctrl.unpack(self.session.read_output())
            vocab = self.engine.config.vocab
            if kind == "mtp_wave":
                predictions = result.mtp_top2_id[:2*rcb.active_M]
            else:
                predictions = result.verify_preds[:rcb.active_M]
                if kind in ("target_ar", "target_vacr"):
                    predictions += (result.bonus_token, *result.emitted_tokens[:result.accepted_len])
                if ctrl.ctrl_flags & _REPAIR:
                    # Both prefill and repair seed the next tree from one top-two pair.
                    predictions += result.mtp_top2_id[:2]
            if any(not 0 <= token < vocab for token in predictions):
                raise FloatingPointError("Invalid Qwen4 prediction outside vocabulary")
            if not all(map(isfinite, (result.target_p_top1, *result.verify_probs, *result.mtp_top2_p))):
                raise FloatingPointError("Nonfinite Qwen4 prediction")
            if (result.accepted_len > rcb.active_M or result.fifo_len > self.bundle.draft_fifo_cap
                    or (kind in ("target_ar", "target_vacr") and not result.accepted_len)
                    or (kind == "target_commit" and result.accepted_len != ctrl.accepted_len)):
                raise RuntimeError("Invalid Qwen4 completion control")
            self.ctrl = result
            # The device journal and completion now describe this submission.
            # Only the high-level verify wrapper may publish a pending handle.
            self.pending = None
            return receipt


def _ids(tokens, vocab):
    ids = tuple(map(index, tokens))
    if not ids or min(ids) < 0 or max(ids) >= vocab:
        raise ValueError("Expected nonempty vocabulary IDs")
    return ids


def _row_geometry(pos, anc, wave):
    if wave is not None:
        return tuple(1 << i for i in range(len(anc))), (pos+wave,) * len(anc)
    if anc[0] != -1 or any(not 0 <= anc[i] < i for i in range(1, len(anc))):
        raise ValueError("Expected one connected tree in parent-first order")
    masks = []
    for i, parent in enumerate(anc):
        masks.append((1 << i) | (masks[parent] if i else 0))
    return tuple(masks), tuple(pos + v.bit_count()-1 for v in masks)


def _deployment_parents(ep, m, parents, *, prefill):
    batch = getattr(ep.bundle, "batch", None)
    if batch is not None:
        require(m <= batch.verify_width_per_stream, "verification exceeds deployment width")
        # Prompt tokens always form a causal chain, independent of the
        # speculation tree used when checking candidate continuations.
        if batch.parents_per_stream and not prefill:
            tree = batch.parents_per_stream[0][:m]
            require(parents is None or tuple(map(index, parents)) == tree,
                    "parents disagree with deployment tree")
            return tree
    return parents


def _control(ep, tokens, parents=None, *, ar=False, wave=None, capture=False, prefill=False):
    _flags(ar=ar, capture_logits=capture, prefill=prefill)
    m = len(tokens)
    if not 1 <= m <= (1 if ar else 4 if wave is not None else 8):
        raise ValueError("Unsupported active width")
    parents = _deployment_parents(ep, m, parents, prefill=prefill)
    if wave is not None:
        anc = (-1,) * m
    else:
        anc = tuple(range(-1, m-1)) if parents is None else tuple(map(index, parents))
        if len(anc) != m:
            raise ValueError("Expected one parent per candidate")
    masks, positions = _row_geometry(ep.pos, anc, wave)
    if ep.pos + m > ep.max_len or max(positions) >= ep.max_len:
        raise ValueError("Episode capacity exceeded")
    return make_rcb(pos=ep.pos, active_M=m, bucket_M=1 if ar else 8 if prefill or m>4 else 4,
                    tokens=tokens, anc=anc, row_pos=positions, tree_mask=masks,
                    max_ctx=ep.max_len, kv_span=max(positions)+1,
                    tree_depth=max(positions)-ep.pos, flash_splits=4 if ep.max_len > 128 else 1,
                    flags=RCB_FLAG_LOGITS if capture else 0)


class Qwen4NativeMetal4Engine:
    """Single-sequence greedy inference with resident target and optional one-layer draft."""

    def __init__(self, config, weights=None, *, ext=None, runner=None, mode="direct_m4",
                 pipelined=True, draft_shortlist_size=32768, draft_fifo_cap=2048):
        _flags(pipelined=pipelined)
        if weights is None:
            weights, config = config, config.config
        self.runner = runner or Metal4Runner(mode=mode, ext=ext)
        if ext is None and runner is not None:
            ext = getattr(runner, "_ext", None)
        self.weights = pack_qwen4_native_weights(weights, ext=ext)
        self.config, self.mode, self.pipelined = config, mode, pipelined
        self.options = dict(mode=mode, draft_shortlist_size=draft_shortlist_size,
                            draft_fifo_cap=draft_fifo_cap)
        self._programs = {}

    def open_episode(self, max_len=None) -> Qwen4NativeEpisode:
        length = self.config.max_len if max_len is None else index(max_len)
        if not 1 <= length <= min(self.config.max_len, 4096):
            raise ValueError("Episode must fit model capacity and 4096 positions")
        if length not in self._programs:
            bundle = build_qwen4_execution_plans(self.config, self.weights, max_len=length, **self.options)
            program = self.runner.compile_buckets((), mode=self.mode, named_plans=bundle.named_plans)
            self._programs[length] = bundle, program
        bundle, program = self._programs[length]
        return Qwen4NativeEpisode(self, bundle, self.runner.open_episode(program, bundle.bindings))

    def _check(self, ep):
        if ep.engine is not self or ep.closed:
            raise RuntimeError("Foreign or closed Qwen4 episode")

    def _target(self, ep, kind, tokens, *, parents=None, capture=False, profile=False,
                prompt=False, lookahead=-1, repair=False, shortlist=False, anticipate=None):
        self._check(ep)
        _flags(capture_logits=capture, prompt=prompt, repair=repair, use_shortlist=shortlist)
        rcb = _control(ep, tokens, parents, ar=kind=="target_ar", capture=capture, prefill=prompt)
        flags = ((_LOGITS if capture else 0) | (_PREFILL if prompt else 0)
                 | (_REPAIR if repair else 0) | (_SHORTLIST if shortlist else 0))
        ctrl = Qwen4Ctrl(fifo_len=ep.ctrl.fifo_len, bonus_token=lookahead, ctrl_flags=flags)
        receipt = ep.dispatch(kind, rcb, ctrl, profile, anticipate)
        with ep._submitted():
            ctrl = ep.ctrl
            logits = selected = None
            journal = 0
            if capture:
                slot = ep.bundle.slot_ids["debug_logits"]
                if ep.ring == 0 and ep.bundle.bindings.get(slot, ())[:2] != ("owned", "shared"):
                    ep.prepared = None
                raw = ep.session.read_slot_range(slot, 0, len(tokens)*self.config.vocab*2)
                bits = np.frombuffer(raw, "<u2").astype(np.uint32) << 16
                logits = bits.view(np.float32).reshape(1, len(tokens), self.config.vocab)
            if kind == "target_verify":
                journal = ep.bundle.journal_bytes(rcb.active_M)
                if "qsa_selected_blocks" in ep.bundle.slot_ids:
                    raw = ep.read("qsa_selected_blocks")
                    selected = np.frombuffer(raw, "<i4").reshape(-1, 8, self.config.budget//4)
                    selected = selected[:, :rcb.active_M]
                ep.pending = rcb
            else:
                ep.pending = None
                ep.pos += ctrl.accepted_len
                ep.wave_rows = 0
                ep.seed = ctrl if repair else None
                ep.expected_root = ctrl.bonus_token if repair else None
                if repair:
                    ep.draft_pos = ep.pos
            return RoundResult(ctrl, receipt, logits, journal, selected)

    def prefill(self, ep, prompt_ids, *, init_mtp=True, capture_logits=False):
        return self._prefill(ep, prompt_ids, init_mtp, capture_logits, False)

    def _prefill(self, ep, prompt_ids, init_mtp, capture, shortlist):
        self._check(ep)
        _flags(init_mtp=init_mtp, capture_logits=capture, use_shortlist=shortlist)
        ids = _ids(prompt_ids, self.config.vocab)
        repair = init_mtp and self.weights.draft is not None
        if repair and ep.pos:
            raise RuntimeError("Shifted MTP prefill requires a fresh episode")
        if ep.pos+len(ids) > ep.max_len:
            raise ValueError("Prompt exceeds capacity")
        chunks = []
        started = False
        try:
            for i in range(0, len(ids), 8):
                more = i+8 < len(ids)
                result = self._target(ep, "target_vacr", ids[i:i+8], capture=capture, prompt=True,
                                      lookahead=ids[i+8] if more else -1, repair=repair,
                                      shortlist=shortlist, anticipate=("target_vacr", 8) if more else None)
                started = True
                if capture:
                    chunks.append(result.logits)
            return replace(result, logits=np.concatenate(chunks, axis=1)) if capture else result
        except BaseException:
            if started and not ep.closed:
                ep.pending = ep.prepared = None
                ep.close()
            raise

    def step_ar(self, ep, token_id, *, profile=False, capture_logits=False):
        return self._target(ep, "target_ar", _ids([token_id], self.config.vocab),
                            profile=profile, capture=capture_logits, anticipate=("target_ar", 1))

    def verify_candidates(self, ep, tokens, *, parents=None, capture_logits=False):
        """Stage a read-only target verification, replacing any prior pending candidates."""
        return self._target(ep, "target_verify", _ids(tokens, self.config.vocab), parents=parents,
                            capture=capture_logits)

    def commit_candidates(self, ep, accepted_path):
        self._check(ep)
        rcb = ep.pending
        if rcb is None:
            raise RuntimeError("No pending verification")
        path = tuple(map(index, accepted_path))
        ctrl = replace(ep.ctrl, accepted_len=len(path), accept_path=path+(0,)*(8-len(path)))
        ep.dispatch("target_commit", rcb, ctrl, False)
        with ep._submitted():
            ep.pending = None
            if path:
                ep.pos += len(path)
                ep.seed = ep.expected_root = None
                ep.wave_rows = 0
            return len(path)

    def draft_mtp_wave(self, ep, branch_tokens, *, depth=0, src_idx=(0, 0, 0, 0),
                       use_shortlist=False, profile=False):
        return self._wave(ep, branch_tokens, depth, src_idx, use_shortlist, profile, None)

    def _wave(self, ep, branch_tokens, depth, src_idx, use_shortlist, profile, anticipate):
        self._check(ep)
        _flags(use_shortlist=use_shortlist)
        ids = _ids(branch_tokens, self.config.vocab)
        src = tuple(map(index, src_idx))
        if type(depth) is not int or depth not in (0, 1) or not len(ids) <= len(src) <= 4:
            raise ValueError("Invalid MTP wave or parent branches")
        rcb = _control(ep, ids, wave=depth)
        ctrl = Qwen4Ctrl(mtp_wave_b=len(ids), mtp_wave_depth=depth, mtp_wave_src=src+(0,)*(4-len(src)),
                         fifo_len=ep.ctrl.fifo_len, ctrl_flags=_SHORTLIST if use_shortlist else 0)
        receipt = ep.dispatch("mtp_wave", rcb, ctrl, profile, anticipate)
        with ep._submitted():
            if not depth:
                ep.wave_rows = min(len(ids), 2)
            return RoundResult(ep.ctrl, receipt)

    def step_verify_accept_commit_repair(self, ep, tokens, *, parents=None,
                                         use_shortlist=False, profile=False):
        ids = _ids(tokens, self.config.vocab)
        return self._target(ep, "target_vacr", ids, parents=parents, shortlist=use_shortlist,
                            repair=self.weights.draft is not None, profile=profile)

    def _propose(self, ep, root, width, tree, adaptive, shortlist, profile):
        _flags(tree=tree, adaptive=adaptive, use_shortlist=shortlist)
        _profile(profile)
        seed = ep.seed
        if tree and adaptive:
            limit = 3 if seed.target_p_top1 < .55 else 4 if seed.target_p_top1 < .78 else width
            width = min(width, limit)
        first = tuple(zip(seed.mtp_top2_id[:2], seed.mtp_top2_p[:2]))
        tokens, parents = [root], [-1]
        verify = ("target_vacr", 4 if width <= 4 else 8)

        def wave(ids, depth, anticipate, sources=(0, 0, 0, 0)):
            return self._wave(ep, ids, depth, sources, shortlist, profile, anticipate).top2

        if not tree or width == 2:
            tokens.append(first[0][0])
            for depth in range(width-2):
                upcoming = ("mtp_wave", 4) if depth+1 < width-2 else verify
                tokens.append(wave([tokens[-1]], depth, upcoming)[0][0][0])
            return tokens, None
        if width == 3:
            return [root, first[0][0], first[1][0]], [-1, 0, 0]

        # At width four a second wave depends on the child probabilities.
        children = wave([v for v, _ in first], 0, ("mtp_wave", 4) if width >= 5 else None)
        pool = [(first[i][1]*q, v, i, j) for i in range(2)
                for j, (v, q) in enumerate(children[i])]
        pool.sort(key=lambda item: -item[0])
        grandchildren = {}
        if width >= 5 or pool[0][0] > first[1][1]:
            chosen = pool[:min(3, width-3)]
            rows = wave([x[1] for x in chosen], 1, verify, [x[2] for x in chosen])
            grandchildren = {(i, j): row for (_, _, i, j), row in zip(chosen, rows)}
        # Only offer descendants of nodes already selected, preserving connectivity on ties.
        frontier = [(p, token, 0, (i,)) for i, (token, p) in enumerate(first)]
        while len(tokens) < width and frontier:
            best = max(range(len(frontier)), key=lambda i: frontier[i][0])
            mass, token, parent, path = frontier.pop(best)
            parents.append(parent)
            tokens.append(token)
            more = children[path[0]] if len(path)==1 else grandchildren.get(path, ())
            for j, (vid, prob) in enumerate(more):
                frontier.append((mass*prob, vid, len(tokens)-1, path+(j,)))
        return tokens, parents

    def _generate(self, prompt, count, width, tree, adaptive, shortlist, eos, length, profile, pipeline):
        _flags(tree=tree, adaptive=adaptive, use_shortlist=shortlist)
        _profile(profile)
        if pipeline is not None:
            _flags(pipelined=pipeline)
        count = index(count)
        if count < 0 or (width > 1 and self.weights.draft is None):
            raise ValueError("Invalid generation length or missing draft weights")

        def next_tape(left):
            # Only anticipate when every possible accepted length gives the
            # same next dispatch, including the truncated last round.
            size = min(width, left)
            if size <= 0 or (tree and adaptive and size >= 4):
                return None
            if size == 1:
                return "target_ar", 1
            if size >= (4 if tree else 3):
                return "mtp_wave", 4
            return "target_vacr", 4

        stop = {self.config.eos} if eos is None else set(eos)
        tokens = []
        rounds = calls = verified = 0
        with self.open_episode(length) as ep:
            if pipeline is not None:
                ep.pipelined = pipeline
            first = self._prefill(ep, prompt, width>1, False, shortlist)
            if count:
                tokens.append(first.next_token)
            ep.receipts.clear()
            ep.prepare_us = ep.exposed_prepare_us = ep.commit_us = 0.
            start = perf_counter()
            while len(tokens) < count and tokens[-1] not in stop and ep.pos < ep.max_len:
                remaining = min(count-len(tokens), ep.max_len-ep.pos)
                m = min(width, remaining)
                if m == 1:
                    result = self._target(ep, "target_ar", _ids([tokens[-1]], self.config.vocab),
                                          profile=profile, anticipate=next_tape(remaining-1))
                    verified += 1
                else:
                    prev = len(ep.receipts)
                    ids, parents = self._propose(ep, tokens[-1], m, tree, adaptive, shortlist, profile)
                    calls += len(ep.receipts)-prev
                    verified += len(ids)
                    # Tree proposals contain at most a root and three generations.
                    max_accepted = min(4, len(ids)) if tree else len(ids)
                    upcoming = next_tape(remaining-1)
                    if upcoming != next_tape(remaining-max_accepted):
                        upcoming = None
                    result = self._target(ep, "target_vacr", _ids(ids, self.config.vocab),
                                          parents=parents, shortlist=shortlist, repair=True,
                                          profile=profile, anticipate=upcoming)
                rounds += 1
                for token in result.emitted_tokens:
                    tokens.append(token)
                    if token in stop or len(tokens) == count:
                        break
            wall = (perf_counter()-start)*1000
            crossings = ep.session.external_queue_crossings
        # The first token comes from prefill and is excluded from decode throughput.
        emitted = max(0, len(tokens)-1)
        n = max(1, rounds)
        gpu = (sum(r.gpu_ms for r in ep.receipts) if ep.receipts and
               all(r.gpu_ms is not None for r in ep.receipts) else None)
        timing = dict(rounds=rounds, emitted=emitted, E_L=emitted/n,
                      avg_mtp_calls=calls/n, avg_verify_m=verified/n,
                      wall_ms_per_round=wall/n, gpu_ms_per_round=None if gpu is None else gpu/n,
                      wall_tok_s=1000*emitted/max(wall, 1e-9),
                      gpu_tok_s=1000*emitted/gpu if gpu else None,
                      mean_prepare_encode_us=ep.prepare_us/n,
                      mean_exposed_prepare_us=ep.exposed_prepare_us/n,
                      mean_commit_cpu_us=ep.commit_us/n,
                      mean_cpu_encode_us=(ep.prepare_us+ep.commit_us)/n,
                      mean_host_gap_us=None if gpu is None else 1000*(wall-gpu)/n,
                      external_queue_crossings=crossings, wipe_receipt=ep.wipe_receipt)
        return GenerationResult(tokens, timing)

    def generate_ar(self, prompt_ids, max_new_tokens, *, eos_ids=None, max_len=None,
                    profile=False, pipelined=None):
        return self._generate(prompt_ids, max_new_tokens, 1, False, False, False, eos_ids,
                              max_len, profile, pipelined)

    def generate_mtp(self, prompt_ids, max_new_tokens, *, num_draft=1, use_shortlist=False,
                     eos_ids=None, max_len=None, profile=False, pipelined=None):
        if type(num_draft) is not int or not 1 <= num_draft <= 3:
            raise ValueError("Linear MTP supports one to three draft tokens")
        return self._generate(prompt_ids, max_new_tokens, num_draft+1, False, False, use_shortlist,
                              eos_ids, max_len, profile, pipelined)

    def generate_tree_mtp(self, prompt_ids, max_new_tokens, *, max_m=4, adaptive=True,
                          use_shortlist=False, eos_ids=None, max_len=None, profile=False,
                          pipelined=None):
        if type(max_m) is not int or not 2 <= max_m <= 8:
            raise ValueError("Tree width must be between two and eight")
        return self._generate(prompt_ids, max_new_tokens, max_m, True, adaptive, use_shortlist,
                              eos_ids, max_len, profile, pipelined)
