"""Qwen4 weights, verified whole-round tapes and episode-scoped native decoding."""
from __future__ import annotations

import gc
import json
import struct
import sys
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from functools import wraps
from math import ceil, isfinite, prod
from operator import index
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Any

import numpy as np

from ...contracts import require
from ...lower.execution_plan import (
    BarrierKind, BufferSlot, ExecutionPlan, RCB_FLAG_LOGITS, StorageClass,
    build_execution_plan, make_rcb,
)
from ...models.qwen4 import (
    Qwen4Config, ShardedPLETable, qwen4_ple_weight_shapes, qwen4_weight_config,
)
from . import qwen4_kernels as kernels
from .hf_q4_engine import _exclusive
from .runner import Metal4Runner


_CTRL_STRUCT = struct.Struct("<I8i8iif8i8f3I4I8i8fI5I")
assert _CTRL_STRUCT.size == 256
_SHORTLIST, _PREFILL, _LOGITS, _REPAIR = 1, 2, 4, 8
MAX_QWEN4_QSA_LEN = 4096  # One entry per four positions in order[1024].
MAX_QWEN4_LINEAR_LEN = 32768


def _qwen4_max_context(config, weights=None, *, batched=False):
    """Respect explicit checkpoint layer order and the default four-layer cycle."""
    types = getattr(weights, "layer_types", getattr(config, "layer_types", None))
    has_qsa = (config.layers >= 4 if types is None else
               any(t.lower() not in ("linear_attention", "linear", "deltanet", "delta") for t in types))
    # The optional MTP draft itself contains QSA. Batch tapes only run the target.
    if not batched and getattr(weights, "draft", None) is not None:
        has_qsa = True
    return min(config.max_len, MAX_QWEN4_QSA_LEN if has_qsa else MAX_QWEN4_LINEAR_LEN)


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
    max_emit: int | None = None
    eos_ids: tuple = ()

    def pack(self) -> bytes:
        if (any(len(x) != 8 for x in (self.accept_path, self.emitted_tokens, self.mtp_top2_id,
                                      self.mtp_top2_p, self.verify_preds, self.verify_probs))
                or len(self.mtp_wave_src) != 4 or self.accepted_len > 8
                or self.ctrl_flags & ~15 or self.mtp_wave_depth > 1 or self.mtp_wave_b > 4):
            raise ValueError("Invalid Qwen4 control fields")
        if ((self.max_emit is not None and (type(self.max_emit) is not int or not 0 <= self.max_emit <= 8))
                or len(self.eos_ids) > 4 or any(not 0 <= v < 2**31 for v in self.eos_ids)):
            raise ValueError("Invalid Qwen4 output bounds")
        return _CTRL_STRUCT.pack(
            self.accepted_len, *self.accept_path, *self.emitted_tokens, self.bonus_token,
            self.target_p_top1, *self.mtp_top2_id, *self.mtp_top2_p, self.fifo_len,
            self.mtp_wave_b, self.mtp_wave_depth, *self.mtp_wave_src, *self.verify_preds,
            *self.verify_probs, self.ctrl_flags, 0 if self.max_emit is None else self.max_emit+1,
            *(v+1 for v in self.eos_ids), *(0,)*(4-len(self.eos_ids)))

    @classmethod
    def unpack(cls, data: bytes) -> Qwen4Ctrl:
        a = _CTRL_STRUCT.unpack(data)
        if a[59] > 9 or any(a[i] and not a[i-1] for i in range(61, 64)):
            raise ValueError("Nonzero Qwen4 control padding")
        return cls(a[0], a[1:9], a[9:17], a[17], a[18], a[19:27], a[27:35],
                   *a[35:38], a[38:42], a[42:50], a[50:58], a[58],
                   a[59]-1 if a[59] else None, tuple(v-1 for v in a[60:] if v))


@dataclass(frozen=True, slots=True)
class WeightStats:
    """Resident bytes count shared tensors once. ple_bytes separately reports mapped rows."""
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
    generation_eos_ids: tuple[int, ...] = ()


_SHARED_WEIGHTS = ("embed_tokens", "lm_head")


def _weight_config(config, codec, layer_types, ple):
    return qwen4_weight_config(config, codec, layer_types, ple)


def _source_shapes(c, kinds, ple):
    """Read the two block layouts from the model graph, permitting any layer order."""
    from ...models.qwen4 import qwen4_35b_a3b, qwen4_mtp

    cycle = qwen4_35b_a3b(c, layers=4, ple_layer_ids=())
    target = {w.name: w.shape for w in cycle.weight_packs[-1].weights}
    for i, kind in enumerate(kinds):
        block = cycle.weight_packs[0 if kind == "linear_attention" else 3]
        target.update({f"l{i}." + w.name[3:]: w.shape for w in block.weights})
    target.update(qwen4_ple_weight_shapes(c, ple))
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
            and ".ple." not in name and not is_fp32(name)
            and not name.endswith((".a.weight", ".b.weight", ".ab", ".block_inject", "_conv.weight")))


def _bf16_bits(value):
    if value.dtype == np.uint16:
        return np.ascontiguousarray(value)
    floats = np.ascontiguousarray(value, dtype=np.float32)
    bits = floats.view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    return np.where(np.isnan(floats), 0x7fc0, rounded).astype(np.uint16)


def _pack_bf16(value, pack=None):
    """Encode raw BF16 directly into sealed storage, or bound the portable FP32 scratch."""
    if value.dtype != np.uint16 or not value.ndim or not value.size or value.shape[-1] % 64:
        raise ValueError("expected BF16 weights with a multiple of 64 channels")
    value = np.ascontiguousarray(value)
    if pack is not None:
        parts = pack(value)
        if (not isinstance(parts, tuple) or len(parts) != 3
                or any(not getattr(a, "sealed", False) or _nbytes(a) != value.size // 64 * size
                       for a, size in zip(parts, (32, 2, 2)))):
            raise ValueError("invalid native Q4 weight buffers")
        return parts

    from ...pack import pack_q4_g64
    groups = value.reshape(-1, 64)
    words = np.empty((len(groups), 8), np.uint32)
    scales = np.empty((len(groups), 1), np.float16)
    biases = np.empty_like(scales)
    for start in range(0, len(groups), 16384):
        part = slice(start, start + 16384)
        floats = np.left_shift(groups[part], 16, dtype=np.uint32).view(np.float32)
        words[part], scales[part], biases[part] = pack_q4_g64(floats, scale_dtype=np.float16)
        del floats
    return tuple(a.reshape(*value.shape[:-1], value.shape[-1] // divisor)
                 for a, divisor in zip((words, scales, biases), (8, 64, 64)))


def _encode_tensor(c, name, value, xp, quantize_lm_head, *, pack=None):
    """Fold gain offsets only on the raw checkpoint path."""
    _flags(quantize_lm_head=quantize_lm_head)
    if xp is np:
        if value.dtype == np.uint16:
            if is_quantized(c, name, value.shape, quantize_lm_head):
                return _pack_bf16(value, pack)
            if not is_fp32(name):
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


def _finish_weights(c, kinds, ple, target, draft, table, shards, loaded, excluded, generation_eos_ids=()):
    """Keep one binding each for embeddings and the readout, including the MTP case."""
    ple_bytes = 0 if table is None else _nbytes(table)
    dense, packed, count = 0, 0, 0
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
    return Qwen4NativeWeights(c, target, draft or None, table, kinds, ple, stats, generation_eos_ids)


def _weight_extension(ext):
    if ext is None and sys.platform == "darwin":
        from .build_ext import load_metal4_ext
        ext = load_metal4_ext()
        if not ext.device_info()["supports_metal4"]:
            return None  # Offline packing uses the existing size-guarded NumPy path.
    return ext


def _weight_allocator(ext):
    return getattr(_weight_extension(ext), "alloc_weight_buffer", None)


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
    table = getattr(w, "ple_table", None)
    if (ple is None) != (table is None) or getattr(w, "ple_shards", ()):
        raise ValueError("Expected one sharded PLE table for the configured layer")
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
    return _finish_weights(c, kinds, ple, target, draft, table,
                           s.shards_read, s.tensors_loaded, s.vision_excluded,
                           getattr(w, "generation_eos_ids", ()))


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
                hf = suffix if suffix.startswith("ple.") else _HF_SUFFIXES[suffix]
        else:
            prefix, hf = "", _HF_SUFFIXES.get(name, name)
        for key in (name, short, prefix + hf):
            aliases[key] = name
    return aliases


def _has_mtp(index):
    return any(key.removeprefix("model.").removeprefix("language_model.").startswith("mtp.")
               for key in index)


def _validate_mtp_config(raw):
    text = raw.get("text_config", raw)
    layers = text.get("mtp_num_hidden_layers")
    if layers is not None and (type(layers) is not int or layers != 1):
        raise ValueError("Qwen4 requires mtp_num_hidden_layers=1")
    mtp = text.get("mtp", {})
    if not isinstance(mtp, dict):
        raise ValueError("Qwen4 mtp must be a dictionary")
    depth = mtp.get("num_hidden_layers")
    if depth is not None and (type(depth) is not int or depth != 1):
        raise ValueError("Qwen4 requires mtp.num_hidden_layers=1")
    if text.get("mtp_use_dedicated_embeddings", False):
        raise ValueError("Qwen4 MTP requires shared embeddings")
    if mtp.get("mtp_use_hidden_state_from_layer") is not None:
        raise ValueError("Qwen4 MTP requires the final pre-mixer hidden state")
    if "layer_types" in mtp:
        try:
            kinds = list(mtp["layer_types"])
        except TypeError as exc:
            raise ValueError("Invalid Qwen4 MTP layer_types") from exc
        if kinds != ["full_attention"]:
            raise ValueError("Qwen4 MTP requires one full_attention layer")
    theta = mtp.get("rope_theta", 1e7)
    if type(theta) not in (int, float) or theta != 1e7:
        raise ValueError("Qwen4 MTP requires rope_theta=10000000")


def _select_shards(directory, index, shapes, kinds, *, use_mtp=True):
    aliases = (_weight_aliases(shapes[0], kinds), _weight_aliases(shapes[1], ("full_attention",)))
    files, seen = {}, (set(), set())
    excluded = 0
    for key, filename in index.items():
        short = key.removeprefix("model.").removeprefix("language_model.")
        side = int(short.startswith("mtp."))
        if not side and ("vision" in key or "visual" in key):
            excluded += 1
            continue
        short = short.removeprefix("mtp.")
        if side and (not use_mtp or short.endswith("rotary_emb.inv_freq")):
            continue
        name = aliases[side].get(short)
        if side and (name is None or name in _SHARED_WEIGHTS):
            raise ValueError(f"unexpected Qwen4 MTP tensor {key}")
        if name is None:
            continue
        if name in seen[side]:
            raise ValueError(f"duplicate Qwen4 tensor {key}")
        seen[side].add(name)
        if not filename or Path(filename).name != filename or filename == "..":
            raise ValueError("expected a local checkpoint shard filename")
        files.setdefault(directory / filename, {})[key] = side, name
    for i, names in enumerate(seen):
        if i and not (use_mtp and _has_mtp(index)):
            continue
        missing = shapes[i].keys() - names - (set(_SHARED_WEIGHTS) if i else set())
        if missing:
            raise ValueError(f"missing Qwen4 tensor {min(missing)}")
    return files, excluded


def _read_weight_shard(path, entries, shapes, dest, c, quantize_lm_head, groups, alloc, pack=None):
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
            if shape != expected and not (not side and "norm" in name and prod(shape) == expected[0]):
                raise ValueError(f"{key} expected {expected}, got {shape}")
            if dtype.kind != "f" and entry["dtype"] != "BF16":
                raise ValueError(f"expected floating-point weights for {key}")
            if ".ple." in name and entry["dtype"] != "BF16":
                raise ValueError(f"expected BF16 PLE weights for {key}")
            stream.seek(base + start)
            value = np.fromfile(stream, dtype, prod(shape)).reshape(expected)
            weights = dest[side]
            # Each output row is independent. Fuse raw rows once, even across shards.
            if group := groups[side].get(name):
                weights[name] = value
                name, members = group
                if not all(member in weights for member in members):
                    continue
                if any(weights[k].dtype != np.uint16 for k in members):
                    # Never promote BF16 bit patterns as numeric unsigned integers.
                    for k in members:
                        if weights[k].dtype == np.uint16:
                            weights[k] = np.left_shift(weights[k], 16, dtype=np.uint32).view(np.float32)
                value = _fuse_projection(weights, members, np)
            encoded = _encode_tensor(c, name, value, np, quantize_lm_head, pack=pack)
            del value
            weights[name] = _upload(encoded, alloc)
            del encoded


def _stream_weights(files, shapes, c, kinds, quantize_lm_head, ext):
    alloc = getattr(ext, "alloc_weight_buffer", None)
    pack = getattr(ext, "pack_q4_g64_bf16_weights", None)
    groups = tuple(
        {name: (key, members) for key, members in _projection_groups(layout) for name in members}
        for layout in (kinds, ("full_attention",))
    )
    target, draft = {}, {}
    for path, entries in files.items():
        _read_weight_shard(path, entries, shapes, (target, draft), c, quantize_lm_head, groups, alloc, pack)
        gc.collect()
    return target, draft


def _load_qwen4_draft_weights(directory, raw, index, c, kinds, ple, *, ext, codec,
                               quantize_lm_head=True, allow_numpy_fallback=False):
    """Load only the single MTP layer alongside an independently bound HF target."""
    _flags(quantize_lm_head=quantize_lm_head, allow_numpy_fallback=allow_numpy_fallback)
    _validate_mtp_config(raw)
    if not _has_mtp(index):
        raise ValueError("missing Qwen4 MTP tensors")
    if codec != c.codec:
        raise ValueError("Qwen4 draft and target codecs must match")
    # An empty target layout excludes every target alias and its completeness
    # checks, even if target and draft tensors share a physical shard.
    shapes = ({}, _source_shapes(c, kinds, ple)[1])
    files, _ = _select_shards(directory, index, shapes, kinds)
    ext = _weight_extension(ext)
    if getattr(ext, "alloc_weight_buffer", None) is None:
        _guard_numpy(c, shapes, quantize_lm_head, allow_numpy_fallback)
    _, draft = _stream_weights(files, shapes, c, kinds, quantize_lm_head, ext)
    return draft, sum(map(len, files.values()))


def load_qwen4_native_weights(model_dir, *, ext=None, codec="q4_g64", quantize_lm_head=True,
                              layer_types=None, ple_layer_idx=..., use_mtp: bool = True,
                              allow_numpy_fallback: bool = False) -> Qwen4NativeWeights:
    """Stream an indexed local text checkpoint into native immutable weight bindings."""
    from ...serve.hf_loader import load_generation_eos_ids

    _flags(quantize_lm_head=quantize_lm_head, allow_numpy_fallback=allow_numpy_fallback, use_mtp=use_mtp)
    directory = Path(model_dir)
    raw = json.loads((directory / "config.json").read_text())
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    has_mtp = _has_mtp(index)
    if use_mtp and has_mtp:
        _validate_mtp_config(raw)
    c, kinds, ple = _weight_config(raw, codec, layer_types, ple_layer_idx)
    generation_eos_ids = load_generation_eos_ids(directory / "generation_config.json", c.vocab)
    shapes = _source_shapes(c, kinds, ple)
    ext = _weight_extension(ext)
    if getattr(ext, "alloc_weight_buffer", None) is None:
        _guard_numpy(c, shapes if use_mtp and has_mtp else shapes[:1], quantize_lm_head, allow_numpy_fallback)
    files, excluded = _select_shards(directory, index, shapes, kinds, use_mtp=use_mtp)
    target, draft = _stream_weights(files, shapes, c, kinds, quantize_lm_head, ext)
    table = ShardedPLETable.load(c, ple, index, directory)
    return _finish_weights(c, kinds, ple, target, draft, table, len(files),
                           sum(map(len, files.values())), excluded, generation_eos_ids)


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
    valid_vocab_size: int

    @property
    def logical_slot_count(self):
        return len(self.logical_slot_map)

    def journal_bytes(self, m):
        return sum(s.nbytes * m // 8 for s in self.slots if s.name.startswith("delta_journal_"))


def _valid_vocab_size(c, size):
    if size is None:
        return c.vocab
    if type(size) is not int or not 1 <= size <= c.vocab:
        raise ValueError(f"valid_vocab_size must be an integer in 1..{c.vocab}")
    return size


class _Layout:
    def __init__(self, c, weights, length, shortlist, cap, valid_vocab_size: int | None = None):
        _, self.kinds, self.ple = _weight_config(
            c, None, getattr(weights, "layer_types", None), getattr(weights, "ple_layer_idx", ...))
        self.c, self.max_len = c, length
        self.shape_only = weights is None
        self.draft = length <= MAX_QWEN4_QSA_LEN if weights is None else weights.draft is not None
        self.nd = self.kinds.count("linear_attention")
        self.nq = c.layers - self.nd
        self.valid_vocab_size = _valid_vocab_size(c, valid_vocab_size)
        self.shortlist_size, self.fifo_cap = min(self.valid_vocab_size, shortlist), cap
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
        if self.ple is not None:
            self.add("ple_embed_in", (8, c.ple_dim), storage=StorageClass.CTRL_IO)
            self.bindings[self.ids["ple_embed_in"]] = ("owned", "shared", None)
            self.add("ple_conv_hist", (9, wide))
            self.add("ple_conv_pending", (8, wide))
            self.logical_view(f"l{self.ple}.ple_conv_hist", "ple_conv_hist")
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
            tail = min(self.valid_vocab_size-c.eos, 276) if s <= c.eos < self.valid_vocab_size else 0
            if 0 < tail < s:
                ids[-tail:] = np.arange(c.eos, c.eos+tail)
            bitmap = np.zeros((c.vocab+31)//32, np.uint32)
            np.bitwise_or.at(bitmap, ids//32, np.uint32(1) << (ids%32).astype(np.uint32))
            self.add("shortlist_ids", ids.shape, "int32", ro, ids)
            self.add("shortlist_bitmap", bitmap.shape, "uint32", ro, bitmap)


def build_qwen4_execution_plans(config, weights=None, *, max_len=None, mode="direct_m4",
                                draft_shortlist_size=32768, draft_fifo_cap=2048,
                                valid_vocab_size: int | None = None,
                                schedule_dag_opt: bool = False, eliminate_war_aliases: bool = True,
                                guarded_burst=False):
    """Build tapes without an accelerator SDK. Shape-only drafts require QSA capacity."""
    c = config
    limit = _qwen4_max_context(c, weights)
    if max_len is None:
        max_len = min(limit, MAX_QWEN4_QSA_LEN)
    if (mode not in ("direct_m4", "hybrid_icb4") or not 1 <= max_len <= limit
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
    layout = _Layout(c, weights, max_len, draft_shortlist_size, draft_fifo_cap, valid_vocab_size)
    widths = dict(target_ar=(1,), target_vacr=(4, 8), target_verify=(4, 8), target_commit=(4, 8))
    if guarded_burst:
        if mode != "direct_m4" or layout.ple is not None:
            raise ValueError("guarded AR requires direct execution without host PLE")
        layout.add("loop_rcb", (256,), "uint8", StorageClass.CTRL_IO)
        layout.add("loop_state", (24,), "uint32", StorageClass.CTRL_IO)
        widths.update(loop_init=(1,), loop_body=(1,), loop_advance=(1,))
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
            panels = ceil(min(layout.valid_vocab_size, layout.shortlist_size + draft_fifo_cap)/kernels.LM_PANEL_ROWS)
            epochs = tuple(replace(e, ops=tuple(
                replace(op, grid=(panels, 1, 1)) if op.op_id.startswith("q4_draft_lm_head_shortlist_panel")
                else op for op in e.ops)) for e in epochs)
        return build_execution_plan(t.bucket, slots, epochs, t.artifacts.values(),
                                    rcb_slot=0, out_slot=1, force_direct=mode == "direct_m4",
                                    auto_barriers=True, cache_line_bytes=128, dag_layout_map=layout.logical,
                                    schedule_dag_opt=schedule_dag_opt, eliminate_war_aliases=eliminate_war_aliases)

    plans = {kind: tuple(build(tapes[kind, m]) for m in sizes) for kind, sizes in widths.items()}
    if layout.draft and layout.shortlist_size + draft_fifo_cap < layout.valid_vocab_size:
        for kind in ("target_vacr", "mtp_wave"):
            plans[kind+"_shortlist"] = tuple(build(tapes[kind, m], True) for m in widths[kind])
    return Qwen4PlanBundle(c, max_len, plans, slots, layout.ids, layout.logical, layout.bindings,
                           layout.shortlist_size, draft_fifo_cap, layout.valid_vocab_size)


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


def _open_with_ple(table, opener, *args):
    """Pin the table before native allocation, including across a concurrent engine close."""
    if table is None:
        return opener(*args)
    table.borrow()
    try:
        return opener(*args)
    except BaseException:
        table.release()
        raise


class Qwen4NativeEpisode:
    """One runner lease. Only explicitly requested debugging data crosses to the host."""

    def __init__(self, engine, bundle, lease):
        self.engine, self.bundle, self._lease = engine, bundle, lease
        self._operation = RLock()
        self.max_len = bundle.max_len
        self.valid_vocab_size = getattr(bundle, "valid_vocab_size", engine.config.vocab)
        self.pos = self.draft_pos = self.wave_rows = 0
        self.ctrl = Qwen4Ctrl()
        self.seed = self.expected_root = self.pending = self.prepared = None
        self.pipelined = engine.pipelined
        self.ring = 0
        self.receipts = []
        self.prepare_us = self.exposed_prepare_us = self.commit_us = 0.
        self._invalid = False
        c = engine.config
        self._ple_token_hist = (np.full((1, c.ngram_size-1), c.eos, np.int64)
                                if "ple_embed_in" in bundle.slot_ids else None)
        # Generic compiled Metal models share this lease without a PLE binding.
        self._ple_table = engine.weights.ple_table if self._ple_token_hist is not None else None
        self._ple_staging = bytearray(8 * c.ple_dim * 2 if self._ple_table is not None else 0)
        self._ple_staging_mv = memoryview(self._ple_staging)
        self.session = _open_with_ple(self._ple_table, lease.__enter__)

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
        # Wait for staging and host publication before the final wipe. A failed
        # submission can also close its own lease while holding this lock.
        with self._operation:
            if not self._invalid:
                self._invalid = True
                self.ctrl = Qwen4Ctrl()
                self.seed = self.expected_root = self.pending = self.prepared = None
                self.wave_rows = self.draft_pos = self.pos = 0
                if self._ple_token_hist is not None:
                    self._ple_token_hist.fill(0)
                    self._ple_staging[:] = b"\x00" * len(self._ple_staging)
                try:
                    self._lease.__exit__(None, None, None)
                finally:
                    if self._ple_table is not None:
                        self._ple_table.release()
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

    @_exclusive
    def read(self, name):
        """Read a physical slot or a single logical view for parity audits."""
        self.engine._check(self)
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
        vocab = self.valid_vocab_size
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

    @_exclusive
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
        hist = self._ple_token_hist
        if hist is not None and kind in ("target_ar", "target_verify", "target_vacr"):
            table = self._ple_table
            m = rcb.active_M
            mv = self._ple_staging_mv[:m * table.ple_embed_dim * 2]
            table.hash_and_lookup_bf16_into(rcb.tokens[:m], hist[0], mv, rcb.anc[:m])
            self.session.write_slot_range(self.bundle.slot_ids["ple_embed_in"], 0, mv)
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
            vocab = self.valid_vocab_size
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
            if hist is not None and kind in ("target_ar", "target_vacr", "target_commit"):
                parent = -1
                for node in result.accept_path[:result.accepted_len]:
                    if not 0 <= node < rcb.active_M or rcb.anc[node] != parent:
                        raise RuntimeError("Invalid committed PLE path")
                    hist[0, :-1] = hist[0, 1:]
                    hist[0, -1] = rcb.tokens[node]
                    parent = node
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


def _episode_operation(method):
    """Keep validation, dispatch, readback and publication in one lease operation."""
    @wraps(method)
    def guarded(self, ep, *args, **kwargs):
        with ep._operation:
            self._check(ep)
            return method(self, ep, *args, **kwargs)
    return guarded


class Qwen4NativeMetal4Engine:
    """Single-sequence greedy inference with resident target and optional one-layer draft."""

    def __init__(self, config, weights=None, *, ext=None, runner=None, mode="direct_m4",
                 pipelined=True, draft_shortlist_size=32768, draft_fifo_cap=2048, guarded_burst=False):
        _flags(pipelined=pipelined)
        if weights is None:
            weights, config = config, config.config
        self.runner = runner or Metal4Runner(mode=mode, ext=ext)
        if ext is None and runner is not None:
            ext = getattr(runner, "_ext", None)
        self.weights = pack_qwen4_native_weights(weights, ext=ext)
        self.config, self.mode, self.pipelined = config, mode, pipelined
        self.options = dict(mode=mode, draft_shortlist_size=draft_shortlist_size,
                            draft_fifo_cap=draft_fifo_cap, guarded_burst=guarded_burst)
        self._programs = {}

    def open_episode(self, max_len=None, *, valid_vocab_size: int | None = None) -> Qwen4NativeEpisode:
        limit = _qwen4_max_context(self.config, self.weights)
        length = limit if max_len is None else index(max_len)
        if not 1 <= length <= limit:
            raise ValueError(f"Episode must fit model capacity and {limit} positions")
        valid_vocab = _valid_vocab_size(self.config, valid_vocab_size)
        key = (length, valid_vocab)
        if key not in self._programs:
            bundle = build_qwen4_execution_plans(self.config, self.weights, max_len=length,
                                                  valid_vocab_size=valid_vocab, **self.options)
            program = self.runner.compile_buckets((), mode=self.mode, named_plans=bundle.named_plans)
            self._programs[key] = bundle, program
        bundle, program = self._programs[key]
        return Qwen4NativeEpisode(self, bundle, self.runner.open_episode(program, bundle.bindings))

    def _check(self, ep):
        if ep.engine is not self or ep.closed:
            raise RuntimeError("Foreign or closed Qwen4 episode")

    @_episode_operation
    def _target(self, ep, kind, tokens, *, parents=None, capture=False, profile=False,
                prompt=False, lookahead=-1, repair=False, shortlist=False, anticipate=None,
                max_emit=None, eos_ids=()):
        _flags(capture_logits=capture, prompt=prompt, repair=repair, use_shortlist=shortlist)
        rcb = _control(ep, tokens, parents, ar=kind=="target_ar", capture=capture, prefill=prompt)
        flags = ((_LOGITS if capture else 0) | (_PREFILL if prompt else 0)
                 | (_REPAIR if repair else 0) | (_SHORTLIST if shortlist else 0))
        ctrl = Qwen4Ctrl(fifo_len=ep.ctrl.fifo_len, bonus_token=lookahead, ctrl_flags=flags,
                         max_emit=max_emit, eos_ids=eos_ids)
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

    @_episode_operation
    def _prefill(self, ep, prompt_ids, init_mtp, capture, shortlist, publish_bonus=True, *, cancel_event=None):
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
                if cancel_event is not None and cancel_event.is_set():
                    return None
                more = i+8 < len(ids)
                result = self._target(ep, "target_vacr", ids[i:i+8], capture=capture, prompt=True,
                                      lookahead=ids[i+8] if more else -1, repair=repair,
                                      max_emit=0 if more or not publish_bonus else None,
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

    @_episode_operation
    def step_guarded_burst(self, ep, token_id, *, k, eos_id=None, eos_ids=None):
        """Greedy AR only, returning the pending final token as the last element."""
        if ("loop_state" not in ep.bundle.slot_ids or ep.prepared or ep.pending
                or type(k) is not int or not 1 <= k <= 16):
            raise ValueError("requires an idle guarded AR episode and 1..16 steps")
        if eos_ids is not None:
            stop = tuple(sorted({index(v) for v in eos_ids if 0 <= v < self.config.vocab}))
        elif eos_id is not None:
            stop = (_ids([eos_id], self.config.vocab)[0],)
        else:
            raw = self.weights.generation_eos_ids or (self.config.eos,)
            stop = tuple(sorted({index(v) for v in raw if 0 <= v < self.config.vocab}))
        if len(stop) > 4:
            raise ValueError("guarded AR supports at most 4 EOS IDs; use single-token AR")
        encoded_eos = tuple(v + 1 for v in stop) + (0,) * (4 - len(stop))
        rcb = _control(ep, _ids([token_id], self.config.vocab), ar=True)
        slot = ep.bundle.slot_ids["loop_state"]
        with ep._submitted():
            ticket = ep.session.submit_burst(1, rcb, k=k, plan_kind="loop_body",
                init_kind="loop_init", advance_kind="loop_advance",
                inputs={slot: struct.pack("<24I", k, *encoded_eos, *(0,)*19)})
            ep.receipts.append(ep.session.wait_burst(ticket))
            _, _, _, _, _, n, error, _, *tokens = struct.unpack("<24I", ep.read("loop_state"))
            if error or not 1 <= n <= min(k, ep.max_len-ep.pos):
                raise RuntimeError("invalid guarded AR completion")
            ep.ctrl = Qwen4Ctrl.unpack(ep.session.read_output())
            ep.pos += n
            ep.seed = ep.expected_root = None
            ep.wave_rows = 0
            return _ids(tokens[:n], ep.valid_vocab_size)

    def step_ar(self, ep, token_id, *, profile=False, capture_logits=False):
        return self._target(ep, "target_ar", _ids([token_id], self.config.vocab),
                            profile=profile, capture=capture_logits, anticipate=("target_ar", 1))

    def verify_candidates(self, ep, tokens, *, parents=None, capture_logits=False):
        """Stage a read-only target verification, replacing any prior pending candidates."""
        return self._target(ep, "target_verify", _ids(tokens, self.config.vocab), parents=parents,
                            capture=capture_logits)

    @_episode_operation
    def commit_candidates(self, ep, accepted_path):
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

    @_episode_operation
    def _wave(self, ep, branch_tokens, depth, src_idx, use_shortlist, profile, anticipate):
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

    @_episode_operation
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
            table = ep._ple_table
            if table is not None:
                if tree:
                    known = [root, first[0][0], first[1][0]]
                    ancestry = [-1, 0, 0]
                    if depth:
                        known.extend(ids)
                        ancestry.extend(branch+1 for branch in sources)
                    table.prefetch_tokens(known, ep._ple_token_hist[0], ancestry)
                else:
                    table.prefetch_tokens(tokens, ep._ple_token_hist[0])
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
            # Adaptive trees usually need a wave. Dispatch checks the actual
            # spec again if the next seed narrows the tree to three nodes.
            size = min(width, left)
            if size <= 0:
                return None
            if size == 1:
                return "target_ar", 1
            if size >= (4 if tree else 3):
                return "mtp_wave", 4
            return "target_vacr", 4

        stop = set(self.weights.generation_eos_ids or (self.config.eos,)) if eos is None else set(eos)
        stop = {index(v) for v in stop if 0 <= v < self.config.vocab}
        if len(stop) > 4:
            width = 1  # More stops than fit the companion control. Host checks each token.
        tokens = []
        rounds = calls = verified = 0
        draft_wall = draft_gpu = 0.
        with self.open_episode(length) as ep:
            if pipeline is not None:
                ep.pipelined = pipeline
            first = self._prefill(ep, prompt, width>1, False, shortlist, publish_bonus=bool(count))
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
                    wave_start = perf_counter()
                    ids, parents = self._propose(ep, tokens[-1], m, tree, adaptive, shortlist, profile)
                    if len(ep.receipts) > prev:
                        draft_wall += (perf_counter()-wave_start)*1000
                        draft_gpu += sum(r.gpu_ms or 0. for r in ep.receipts[prev:])
                        calls += len(ep.receipts)-prev
                    verified += len(ids)
                    # Tree proposals contain at most a root and three generations.
                    max_accepted = min(4, len(ids)) if tree else len(ids)
                    upcoming = next_tape(remaining-1)
                    if upcoming != next_tape(remaining-max_accepted):
                        upcoming = None
                    result = self._target(ep, "target_vacr", _ids(ids, self.config.vocab),
                                          parents=parents, shortlist=shortlist, repair=True,
                                          profile=profile, anticipate=upcoming, max_emit=min(remaining, 8),
                                          eos_ids=tuple(sorted(stop)))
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
        # Shifted repair runs in the target submission. Only separate proposal
        # waves are charged to draft, with all remaining decode time in verify.
        timing = dict(rounds=rounds, emitted=emitted, E_L=emitted/n,
                      avg_mtp_calls=calls/n, avg_verify_m=verified/n,
                      wall_ms_per_round=wall/n, gpu_ms_per_round=None if gpu is None else gpu/n,
                      draft_wall_ms_per_round=draft_wall/n, verify_wall_ms_per_round=(wall-draft_wall)/n,
                      draft_gpu_ms_per_round=None if gpu is None else draft_gpu/n,
                      verify_gpu_ms_per_round=None if gpu is None else (gpu-draft_gpu)/n,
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


_BATCH_CTRL = struct.Struct("<8I64i64I")
_BATCH_WIDTHS = (1, 4, 16, 64)


@dataclass(frozen=True, slots=True)
class Qwen4BatchCtrl:
    active_batch: int
    batch_size: int
    batch_idx: int
    start_pos: int
    seq_len: int
    max_len: int
    flags: int
    tokens: tuple
    pos: tuple

    def pack(self):
        n = len(self.tokens)
        if not (1 <= self.active_batch <= self.batch_size <= 64 and 0 <= self.batch_idx < 64
                and 1 <= self.seq_len <= 8 and 1 <= self.max_len <= MAX_QWEN4_LINEAR_LEN
                and n == len(self.pos) == self.active_batch*self.seq_len <= 64
                and all(0 <= p < self.max_len for p in self.pos)):
            raise ValueError("Invalid Qwen4 batch control")
        pad = (0,)*(64-n)
        return _BATCH_CTRL.pack(self.active_batch, self.batch_size, self.batch_idx, self.start_pos,
                                self.seq_len, self.max_len, self.flags, 0, *self.tokens, *pad, *self.pos, *pad)


@dataclass(frozen=True, slots=True)
class BatchedStepResult:
    argmax: np.ndarray
    logits: np.ndarray | None
    elapsed_ms: float
    gpu_ms: float | None

    @property
    def valid_mask(self):
        """False marks a nonfinite row whose recurrent state was reset."""
        return self.argmax != -1


class _BatchLayout(_Layout):
    """All persistent state is slot-major. Prefill journals live for one command only."""

    def __init__(self, c, weights, length, batch):
        self.max_batch = batch
        self.state_strides = {}
        super().__init__(c, weights, length, 0, 0)

    def state(self):
        self.draft = False
        c, length = self.c, self.max_len
        rows = max(8, self.max_batch)
        wide, v, k = c.d_model*c.streams, c.H_v*c.D_v, c.H_k*c.D_k
        self.add("ctrl", (_BATCH_CTRL.size,), "uint8", StorageClass.CTRL_IO)
        self.add("out", (64,), "int32", StorageClass.CTRL_IO)
        self.add("logits", (rows, c.vocab), storage=StorageClass.CTRL_IO)
        self.add("target_pending_hidden", (8, wide), storage=StorageClass.SCRATCH_TEMP)

        def state(key, shape, dtype="bf16"):
            self.add(key, (self.max_batch, *shape), dtype)
            self.state_strides[key] = self.slots[-1].nbytes//self.max_batch

        state("target_wide_hidden", (wide,))
        if self.ple is not None:
            self.add("ple_embed_in", (rows, c.ple_dim), storage=StorageClass.CTRL_IO)
            state("ple_conv_hist", (9, wide))
            self.add("ple_conv_pending", (8, wide))
        if self.nd:
            state("delta_states", (self.nd, c.H_v, c.D_v, c.D_k), "float32")
            state("delta_conv_hists", (self.nd, 3, 2*k+v))
            self.add("delta_conv_pending", (self.nd, 8, 2*k+v))
            for key, width in (("k", k), ("u", v), ("g", c.H_v)):
                self.add("delta_journal_"+key, (self.nd, 8, width), "float32")
        if self.nq:
            r, n = c.index_dim, c.kv_heads*c.head_dim
            state("qsa_kv", (self.nq, 2, length, n))
            state("qsa_index_blocks", (self.nq, (length+3)//4, r))
            state("qsa_index_raw_tail", (self.nq, 3, r))
            state("qsa_selected_blocks", (self.nq, 8, c.budget//4), "int32")
            self.add("qsa_pending_kv", (self.nq, 2, 8, n))
            self.add("qsa_pending_blocks", (self.nq, 8, r))
            self.add("qsa_pending_raw", (self.nq, 8, r))


def _batch_program(config, weights, max_batch, max_len):
    from .runner import plan_to_ext_specs

    c = config
    if (max_batch not in _BATCH_WIDTHS or not 1 <= max_len <= _qwen4_max_context(c, weights, batched=True)
            or c.kv_codec != "bf16" or c.budget < 4 or c.budget % 4
            or c.n_heads % c.kv_heads or c.H_v % c.H_k
            or c.rope_dim % 2 or not 0 <= c.rope_dim <= min(c.index_dim, c.head_dim)
            or not 1 <= c.top_k <= min(c.experts, 8)):
        raise ValueError("Unsupported Qwen4 batch dimensions")
    if weights is not None and weights.config != c:
        raise ValueError("Model and weights disagree")
    layout = _BatchLayout(c, weights, max_len, max_batch)
    tapes = {"prefill_c8": kernels.make_batch_tape(layout, 8, True),
             "reset_batch": kernels.make_batch_reset(layout)}
    for width in _BATCH_WIDTHS:
        if width <= max_batch:
            tapes[f"decode_b{width}"] = kernels.make_batch_tape(layout, width)
    arena = max(t.allocate() for t in tapes.values())
    layout.add("scratch", (arena,), "uint8", StorageClass.SCRATCH_TEMP)
    plans = {name: (build_execution_plan(1, layout.slots, t.epochs(), t.artifacts.values(),
                                        rcb_slot=0, out_slot=layout.ids["out"], force_direct=True,
                                        auto_barriers=True, cache_line_bytes=128),)
             for name, t in tapes.items()}
    return (*plan_to_ext_specs((), named_plans=plans), layout)


def build_qwen4_batched_program_spec(config, weights=None, *, max_batch=64, max_len=None):
    """Portable, verified direct-Metal program using one runner lane per command."""
    if max_len is None:
        max_len = min(_qwen4_max_context(config, weights, batched=True), MAX_QWEN4_QSA_LEN)
    sources, buckets, layout = _batch_program(config, weights, max_batch, max_len)
    return sources, buckets, layout.ids


class Qwen4BatchedMetal4Engine:
    """Compiled batch programs borrow the original sealed target weights and PLE mapping."""

    def __init__(self, config, weights=None, *, ext=None, max_batch=64, max_len=None):
        if weights is None:
            weights, config = config, config.config
        if ext is None:
            from .build_ext import load_metal4_ext
            ext = load_metal4_ext()
        self.ext, self.config = ext, config
        self.weights = pack_qwen4_native_weights(weights, ext=ext)
        self.max_batch = index(max_batch)
        limit = _qwen4_max_context(config, self.weights, batched=True)
        self.max_len = limit if max_len is None else index(max_len)
        if self.max_batch not in _BATCH_WIDTHS or not 1 <= self.max_len <= limit:
            raise ValueError("Invalid Qwen4 batch capacity")
        self._programs = {}
        self._compile_lock = RLock()

    def open_episode(self, *, max_batch=None, max_len=None):
        batch = self.max_batch if max_batch is None else index(max_batch)
        length = self.max_len if max_len is None else index(max_len)
        if batch not in _BATCH_WIDTHS or batch > self.max_batch or not 1 <= length <= self.max_len:
            raise ValueError("Invalid Qwen4 batch episode dimensions")
        with self._compile_lock:
            spec = self._compile(batch, length)
        return Qwen4BatchedEpisode(self, *spec)

    def _compile(self, batch, length):
        key = batch, length
        if key not in self._programs:
            sources, buckets, layout = _batch_program(self.config, self.weights, batch, length)
            for slot in layout.slots:
                if slot.storage != StorageClass.WEIGHT_RO:
                    mode = "shared" if slot.storage == StorageClass.CTRL_IO else "private"
                    layout.bindings[slot.slot_id] = ("owned", mode, None)
            program = self.ext.compile_program(sources, buckets, mode="direct_m4")
            self._programs[key] = program, layout
        return self._programs[key]


class Qwen4BatchedEpisode:
    def __init__(self, engine, program, layout):
        self.engine, self._ext, self._slots = engine, engine.ext, layout.ids
        self.max_batch, self.max_len = layout.max_batch, layout.max_len
        self._positions = [0]*self.max_batch
        self._rcb = make_rcb(max_ctx=self.max_len).pack()
        mutable = [s for s in layout.slots if s.storage != StorageClass.WEIGHT_RO]
        self._wipe_slots = tuple(s.slot_id for s in mutable)
        self._wipe_bytes = sum(s.nbytes for s in mutable)
        c = engine.config
        self._ple_token_hist = (np.full((self.max_batch, c.ngram_size-1), c.eos, np.int64)
                                if layout.ple is not None else None)
        self._ple_staging = bytearray(max(8, self.max_batch) * c.ple_dim * 2 if layout.ple is not None else 0)
        self._ple_staging_mv = memoryview(self._ple_staging)
        self._pipelined = all(callable(getattr(self._ext, method, None))
                              for method in ("prepare_round", "commit_prepared", "wait"))
        self._ring = 0
        self._prepared = None
        # A failed transaction closes the lease while still holding the operation lock.
        self._operation = RLock()
        self.wipe_receipt = None
        self._episode = _open_with_ple(engine.weights.ple_table, self._ext.open_episode, program, layout.bindings)

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *exc):
        self.close()

    def _live(self):
        if self._episode is None:
            raise RuntimeError("Closed Qwen4 batch episode")
        return self._episode

    @_exclusive
    def close(self):
        if self._episode is not None:
            episode, self._episode = self._episode, None
            self._prepared = None
            if self._ple_token_hist is not None:
                self._ple_token_hist.fill(0)
                self._ple_staging[:] = b"\x00" * len(self._ple_staging)
            self._positions.clear()
            try:
                self.wipe_receipt = self._ext.close_episode(episode)
            finally:
                if self.engine.weights.ple_table is not None:
                    self.engine.weights.ple_table.release()
        r = self.wipe_receipt
        if not (isinstance(r, dict) and r.get("wipe_verified") is True
                and r.get("residency_detached") is True and r.get("quarantine_triggered") is False
                and r.get("verify_zero_status") == 0 and r.get("allocation_count") == 0
                and tuple(r.get("wiped_slots", ())) == self._wipe_slots
                and r.get("wiped_bytes", -1) >= self._wipe_bytes):
            raise RuntimeError("Metal episode wipe verification failed")
        return r

    @contextmanager
    def _transaction(self):
        self._live()
        try:
            yield
        except BaseException:
            with suppress(BaseException):
                self.close()
            raise

    def _prepare(self, ep, kind):
        self._prepared = None
        self._ext.prepare_round(ep, self._ring, 1, plan_kind=kind, profile="hw")
        self._prepared = kind

    def _submit(self, kind, ctrl, *, anticipate=None):
        ep = self._live()
        ext = self._ext
        ext.write_slot_range(ep, self._slots["ctrl"], 0, ctrl.pack())
        if kind == "prefill_c8":
            commit = Qwen4Ctrl(accepted_len=ctrl.seq_len, accept_path=tuple(range(8)))
            ext.write_slot_range(ep, self._slots["qwen4_ctrl"], 0, commit.pack())
        hist = self._ple_token_hist
        if hist is not None and kind != "reset_batch":
            table = self.engine.weights.ple_table
            rows = slice(ctrl.batch_idx, ctrl.batch_idx+ctrl.active_batch)
            # A prefill is one chain. Decode has one independent token per slot.
            # Keep small batches scalar and issue a single batch of page requests.
            if ctrl.active_batch == 1:
                ids = table.hash_rows_fast(ctrl.tokens, hist[ctrl.batch_idx])
            elif ctrl.active_batch <= 8:
                ids = []
                for token, previous in zip(ctrl.tokens, hist[rows], strict=True):
                    ids.extend(table.hash_rows_fast((token,), previous))
            else:
                ids, _ = table.hash(np.asarray(ctrl.tokens, np.int64)[:, None], hist[rows])
            mv = self._ple_staging_mv[:len(ctrl.tokens) * table.ple_embed_dim * 2]
            table.lookup_bf16_into(ids, mv)
            ext.write_slot_range(ep, self._slots["ple_embed_in"], 0, mv)
        if self._pipelined:
            if self._prepared != kind:
                self._prepare(ep, kind)
            self._prepared = None
            ticket = ext.commit_prepared(ep, self._ring, self._rcb, sync=False)["ticket_id"]
            self._ring = (self._ring+1) % 3
            # Encode only geometry while shared controls and staging are in use.
            if anticipate is not None:
                try:
                    self._prepare(ep, anticipate)
                except BaseException:
                    with suppress(BaseException):
                        ext.wait(ep, ticket)
                    raise
            receipt = ext.wait(ep, ticket)
            if (receipt["ticket_id"] != ticket or receipt["completed"] is not True
                    or receipt.get("bucket_m", 1) != 1):
                raise RuntimeError("Invalid Qwen4 batch completion receipt")
        else:
            receipt = ext.submit(ep, 1, self._rcb, sync=True, plan_kind=kind, profile="hw")
        if hist is not None and kind != "reset_batch":
            if ctrl.seq_len == 1:
                hist[rows, 0] = hist[rows, 1]
                hist[rows, 1] = ctrl.tokens
            else:
                hist[ctrl.batch_idx] = ctrl.tokens[-2:]
        if receipt:
            return receipt.get("hw_gpu_ms") or receipt.get("agx_gpu_ms")

    def _read(self, start, count, capture, started, gpu_ms, *, batch_idx=0):
        ep = self._live()
        vocab = self.engine.config.vocab
        data = self._ext.read_slot_range(ep, self._slots["out"], start*4, count*4)
        argmax = np.frombuffer(data, "<i4")
        if argmax.size != count or np.any(argmax < -1) or np.any(argmax >= vocab):
            raise RuntimeError("Malformed Qwen4 prediction readback")
        logits = None
        if capture:
            data = self._ext.read_slot_range(ep, self._slots["logits"], start*vocab*2, count*vocab*2)
            bits = np.frombuffer(data, "<u2").astype(np.uint32) << 16
            logits = bits.view(np.float32).reshape(count, vocab)
        # Decode updates state in place before scoring. A failed row must start
        # fresh, while its siblings retain their newly committed positions.
        for row in np.flatnonzero(argmax == -1):
            self.reset_batch(batch_idx + int(row))
        return BatchedStepResult(argmax, logits, (perf_counter()-started)*1000, gpu_ms)

    def _row(self, row):
        self._live()
        row = index(row)
        if not 0 <= row < self.max_batch:
            raise ValueError("Invalid Qwen4 slot")
        return row

    @_exclusive
    def reset_batch(self, batch_idx=None):
        rows = range(self.max_batch) if batch_idx is None else (self._row(batch_idx),)
        with self._transaction():
            for row in rows:
                self._submit("reset_batch", Qwen4BatchCtrl(1, 1, row, 0, 1, self.max_len, 0, (0,), (0,)))
                self._positions[row] = 0
                if self._ple_token_hist is not None:
                    self._ple_token_hist[row].fill(self.engine.config.eos)

    @_exclusive
    def prefill(self, tokens, *, batch_idx=0, capture_logits=False, start_pos=None):
        """Append prompt chunks to one slot and return its final prediction."""
        started = perf_counter()
        row = self._row(batch_idx)
        values = _ids(tokens, self.engine.config.vocab)
        pos = self._positions[row] if start_pos is None else index(start_pos)
        if pos not in (0, self._positions[row]) or pos+len(values) > self.max_len:
            raise ValueError("Prefill must fit capacity and append or reset recurrent state")
        if not pos and self._positions[row]:
            self.reset_batch(row)
        gpu = []
        with self._transaction():
            for i in range(0, len(values), 8):
                chunk = values[i:i+8]
                n = len(chunk)
                ctrl = Qwen4BatchCtrl(1, 1, row, pos, n, self.max_len, _LOGITS if capture_logits else 0,
                                      chunk, tuple(range(pos, pos+n)))
                gpu.append(self._submit("prefill_c8", ctrl,
                                        anticipate="prefill_c8" if i+n < len(values) else None))
                pos += n
            self._positions[row] = pos
            return self._read(n-1, 1, capture_logits, started, None if None in gpu else sum(gpu), batch_idx=row)

    @_exclusive
    def step_decode(self, tokens, *, positions=None, capture_logits=False, bucket=None):
        started = perf_counter()
        self._live()
        values = _ids(tokens, self.engine.config.vocab)
        n = len(values)
        if n > self.max_batch:
            raise ValueError("Batch exceeds capacity")
        width = next(w for w in _BATCH_WIDTHS if w >= n) if bucket is None else index(bucket)
        if width not in _BATCH_WIDTHS or not n <= width <= self.max_batch:
            raise ValueError("Invalid decode bucket")
        pos = tuple(self._positions[:n])
        if max(pos) >= self.max_len or positions is not None and tuple(map(index, positions)) != pos:
            raise ValueError("Decode requires the current position of each live slot")
        ctrl = Qwen4BatchCtrl(n, width, 0, 0, 1, self.max_len, _LOGITS if capture_logits else 0, values, pos)
        with self._transaction():
            kind = f"decode_b{width}"
            gpu = self._submit(kind, ctrl, anticipate=kind)
            self._positions[:n] = [p+1 for p in pos]
            return self._read(0, n, capture_logits, started, gpu)


@dataclass(frozen=True, slots=True)
class DraftFIFO:
    ids: tuple[int, ...] = ()
    cursor: int = 0

    @property
    def bitmap(self):
        return frozenset(self.ids)


def accept_fifo_reference(tokens, preds, *, vocab, capacity, fifo=DraftFIFO(), fixed=(),
                          parents=None, prompt=False, lookahead=None, eos_ids=(),
                          max_emit=None, context_left=8, commit=True):
    """Pure mirror of connected-path resolution and post-commit ring insertion."""
    m = len(tokens)
    parents = tuple(range(-1, m-1)) if parents is None else parents
    if (not 1 <= m <= 8 or len(preds) != m or len(parents) != m or capacity < 1
            or len(fifo.ids) > capacity or len(fifo.bitmap) != len(fifo.ids)
            or not 0 <= fifo.cursor < capacity
            or (len(fifo.ids) < capacity and fifo.cursor != 0)
            or (max_emit is not None and max_emit < 0)):
        raise ValueError("invalid FIFO or candidate geometry")
    if not commit or any(not 0 <= v < vocab for v in (*tokens, *preds, *fifo.ids)):
        return (), (), fifo
    path = [0]
    for i in range(1, m):
        if prompt or (parents[i] == path[-1] and tokens[i] == preds[path[-1]]):
            path.append(i)
    if prompt:
        last = preds[-1] if lookahead is None else lookahead
        if not 0 <= last < vocab:
            return (), (), fifo
        emitted = (*tokens[1:], last)
        publish = (*tokens, last) if lookahead is None and max_emit != 0 else tokens
    else:
        path = path[:max_emit]
        for i, row in enumerate(path):
            if preds[row] in eos_ids:
                path = path[:i+1]
                break
        publish = emitted = tuple(preds[i] for i in path)
    if not path or len(path) > context_left:
        return (), (), fifo
    ids, cursor = list(fifo.ids), fifo.cursor
    for v in publish:
        if v in fixed or v in ids:
            continue
        if len(ids) < capacity:
            ids.append(v)
        else:
            ids[cursor] = v
            cursor = (cursor+1) % capacity
    return tuple(path), emitted, DraftFIFO(tuple(ids), cursor)
