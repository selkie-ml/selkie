"""Local affine Q4 checkpoints and episode-scoped Metal 4 inference."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from functools import wraps
import json
import math
from pathlib import Path
import struct
from threading import Lock
from time import perf_counter

import numpy as np

from .hf_q4_kernels import (
    BURST_RESULT, BURST_SEED, MAX_STOPS, burst_flash_splits,
    FLAG_CAPTURE_LOGITS, FLAG_SKIP_HEAD, MAX_BATCH, MAX_PREFILL_CHUNK, HFQ4Config, HFQ4Ctrl,
    MAX_METAL4_MODEL_LEN, _align, build_hf_q4_program_spec, decode_buckets,
    scratch_region_layout, supports_nax, weight_layout,
)
from .hf_q4_moe import DEFAULT_GROUPED_MIN_ROWS, moe_config, select_dispatch


@dataclass(frozen=True)
class HFQ4WeightStats:
    """Resident bytes count the tied embedding table once."""

    total_bytes: int
    quantized_bytes: int
    unquantized_bytes: int
    tensors_loaded: int
    shards_read: int


@dataclass(frozen=True)
class HFQ4Weights:
    config: HFQ4Config
    buffers: dict[str, object]
    stats: HFQ4WeightStats


@dataclass(frozen=True)
class HFQ4StepResult:
    argmax: np.ndarray
    logits: np.ndarray | None
    elapsed_ms: float


@dataclass(frozen=True)
class BurstTicket:
    ticket_id: int
    positions: tuple[int, ...]
    k: int
    valid_vocab: int
    encode_ms: float


@dataclass(frozen=True)
class BurstResult:
    """Only the first produced_counts[row] entries are live. Batched padding is -1."""
    token_ids: list[int] | list[list[int]]
    produced_counts: tuple[int, ...]
    next_positions: tuple[int, ...]
    next_tokens: tuple[int, ...]
    stop_reasons: tuple[str, ...]
    gpu_ms: float | None
    encode_ms: float
    wait_ms: float
    status: str
    commit_count: int = 1
    inter_step_waits: int = 0
    readbacks: int = 0


_REASONS = ("burst", "stop", "eos", "length", "context", "nonfinite")


def counter_uniform(seed, row, pos):
    """Stateless Philox draw for a sampled continuation at an absolute KV position."""
    return np.random.Generator(np.random.Philox(key=seed, counter=(row << 64) | pos)).random()


def _exclusive(method):
    """Reject overlapping calls, including during a native GIL-releasing wait."""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        if not self._operation.acquire(blocking=False):
            raise RuntimeError("episode busy")
        try:
            return method(self, *args, **kwargs)
        finally:
            self._operation.release()
    return guarded


def _text_config(raw):
    if raw.get("model_type") == "mistral3" and isinstance(raw.get("text_config"), dict):
        text = dict(raw["text_config"], model_type="mistral")
        for key in ("quantization", "quantization_config", "tie_word_embeddings", "eos_token_id"):
            if key in raw:
                text.setdefault(key, raw[key])
        return text
    return raw


def is_hf_q4_checkpoint(raw_config: dict) -> bool:
    """Recognize the affine layout before opening any weight files."""
    if not isinstance(raw_config, dict):
        return False
    raw_config = _text_config(raw_config)
    if raw_config.get("model_type") not in ("qwen3", "qwen3_moe", "qwen2", "llama", "mistral"):
        return False
    quant = raw_config.get("quantization") or raw_config.get("quantization_config")
    return (isinstance(quant, dict) and quant.get("group_size") == 64
            and quant.get("bits") == 4 and quant.get("mode", "affine") == "affine"
            and quant.get("quant_method", "mlx") == "mlx")


def _config(raw, tensors, *, allow_bf16_router_weights: bool = False, table_encoding=None):
    raw = _text_config(raw)
    if type(allow_bf16_router_weights) is not bool:
        raise ValueError("allow_bf16_router_weights must be a boolean")
    qwen = raw["model_type"] in ("qwen3", "qwen3_moe")
    moe = raw["model_type"] == "qwen3_moe"
    arch = {"qwen3": "Qwen3ForCausalLM", "qwen2": "Qwen2ForCausalLM",
            "qwen3_moe": "Qwen3MoeForCausalLM",
            "llama": "LlamaForCausalLM", "mistral": "MistralForCausalLM"}[raw["model_type"]]
    if any(name.endswith(".bias") for name in tensors):
        raise ValueError("unsupported projection bias tensor")
    window = raw.get("sliding_window") if raw.get("use_sliding_window", True) else None
    kind = "sliding_attention" if window is not None else "full_attention"
    max_window_layers = raw.get("max_window_layers")
    if (window is not None and not raw.get("layer_types")
            and isinstance(max_window_layers, int) and not isinstance(max_window_layers, bool)
            and max_window_layers < raw["num_hidden_layers"]):
        raise ValueError("mixed sliding and full attention layers are unsupported")
    if (raw.get("architectures", [arch]) != [arch] or raw.get("hidden_act", "silu") != "silu"
            or raw.get("hidden_activation", "silu") != "silu"
            or (raw.get("use_sliding_window") and window is None)
            or any(t != kind for t in raw.get("layer_types") or ())
            or raw.get("attention_bias") or raw.get("mlp_bias") or raw.get("rope_traditional")
            or raw.get("partial_rotary_factor", 1) != 1 or raw.get("qk_norm", qwen) != qwen
            or raw.get("use_qk_norm", qwen) != qwen):
        raise ValueError("expected a SiLU decoder with full attention, full RoPE and no biases")
    rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    if not isinstance(rope, dict) or rope.get("partial_rotary_factor", 1) != 1:
        raise ValueError("unsupported rotary parameters")
    width, heads = raw["hidden_size"], raw["num_attention_heads"]
    if type(heads) is not int or heads <= 0 or type(width) is not int:
        raise ValueError("invalid attention dimensions")
    if "head_dim" not in raw and width % heads:
        raise ValueError("head_dim is required for a non-divisible hidden size")
    tied = raw.get("tie_word_embeddings", False)
    if type(tied) is not bool:
        raise ValueError("tie_word_embeddings must be boolean")
    if table_encoding is None:
        embed_q4 = tensors["model.embed_tokens.weight"][1]["dtype"] == "U32"
        head_q4 = embed_q4 if tied else tensors["lm_head.weight"][1]["dtype"] == "U32"
    else:
        embed_q4, head_q4 = table_encoding
        if tied:
            embed_q4 = head_q4
    eos = raw.get("eos_token_id")
    eos = () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)
    router_dtype = "F32"
    if moe:
        n_layers = raw["num_hidden_layers"]
        seen_router_dtypes = set()
        for layer in range(n_layers):
            rname = f"model.layers.{layer}.mlp.gate.weight"
            if rname not in tensors:
                continue
            rdt = tensors[rname][1]["dtype"]
            if rdt == "F32":
                seen_router_dtypes.add("F32")
            elif rdt == "BF16":
                if not allow_bf16_router_weights:
                    raise ValueError(
                        f"MoE router {rname!r} BF16 storage requires explicit "
                        "allow_bf16_router_weights=True"
                    )
                seen_router_dtypes.add("BF16")
            else:
                raise ValueError(
                    f"Q4/quantized MoE router weights are forbidden at {rname!r} (got {rdt!r}); "
                    "expected F32 (or opt-in BF16)"
                )
        if len(seen_router_dtypes) > 1:
            raise ValueError(f"inconsistent MoE router dtypes across layers: {sorted(seen_router_dtypes)}")
        if seen_router_dtypes:
            router_dtype = next(iter(seen_router_dtypes))
    return HFQ4Config(
        model_type=raw["model_type"], vocab_size=raw["vocab_size"], hidden_size=width,
        intermediate_size=raw["intermediate_size"], num_hidden_layers=raw["num_hidden_layers"],
        num_attention_heads=heads, num_key_value_heads=raw.get("num_key_value_heads", heads),
        head_dim=raw.get("head_dim", width // heads), rms_norm_eps=raw["rms_norm_eps"],
        rope_theta=rope.get("rope_theta", raw.get("rope_theta", 10000.0)),
        rope_scaling=rope or None, group_size=64, bits=4, has_qk_norm=qwen,
        tie_word_embeddings=tied, max_position_embeddings=raw.get("max_position_embeddings", 4096),
        embed_quantized=embed_q4, lm_head_quantized=head_q4,
        eos_token_ids=tuple(_integer(i, 0, raw["vocab_size"]-1, "eos_token_id") for i in eos),
        router_dtype=router_dtype, sliding_window=window,
        **(moe_config(raw) if moe else {}),
    )


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate checkpoint JSON key")
    return obj


def _headers(directory, stack):
    index = directory / "model.safetensors.index.json"
    mapping = None
    if index.exists():
        mapping = json.loads(index.read_bytes(), object_pairs_hook=_unique)["weight_map"]
        if (not isinstance(mapping, dict) or not mapping
                or not all(isinstance(shard, str) for shard in mapping.values())):
            raise ValueError("expected a nonempty weight_map")
        filenames = sorted(set(mapping.values()))
    elif ((directory / "model-00001-of-00001.safetensors").is_file()
          and not (directory / "model.safetensors").exists()):
        filenames = ["model-00001-of-00001.safetensors"]
    else:
        filenames = ["model.safetensors"]
    tensors = {}
    for filename in filenames:
        if Path(filename).name != filename or "\\" in filename or not filename.endswith(".safetensors"):
            raise ValueError(f"invalid checkpoint shard name {filename!r}")
        f = stack.enter_context((directory / filename).open("rb", buffering=0))
        size = f.seek(0, 2)
        f.seek(0)
        if size < 8:
            raise ValueError(f"invalid safetensors header size in {filename}")
        header_len, = struct.unpack("<Q", f.read(8))
        if not 2 <= header_len <= min(100_000_000, size - 8):
            raise ValueError(f"invalid safetensors header size in {filename}")
        header = json.loads(f.read(header_len), object_pairs_hook=_unique)
        if not isinstance(header, dict):
            raise ValueError(f"invalid safetensors header in {filename}")
        header.pop("__metadata__", None)
        spans = []
        for name, entry in header.items():
            if name in tensors or (mapping is not None and mapping.get(name) != filename):
                raise ValueError(f"duplicate or misindexed tensor {name}")
            if not isinstance(entry, dict) or not isinstance(entry.get("data_offsets"), list):
                raise ValueError(f"invalid offsets for {name}")
            start, end = entry["data_offsets"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                raise ValueError(f"invalid offsets for {name}")
            spans.append((start, end))
            tensors[name] = (f, entry, 8 + header_len + start, end - start)
        cursor = 0
        for start, end in sorted(spans):
            if start != cursor:
                raise ValueError(f"overlap or gap in {filename}")
            cursor = end
        if cursor + header_len + 8 != size:
            raise ValueError(f"incorrect payload size in {filename}")
    if mapping is not None and tensors.keys() != mapping.keys():
        raise ValueError("missing indexed tensors")
    return tensors, len(filenames)


def _text_headers(raw, directory, stack):
    headers, shards = _headers(directory, stack)
    if raw.get("model_type") != "mistral3":
        return headers, shards
    text = {}
    for name, entry in headers.items():
        if name.startswith(("vision_tower.", "multi_modal_projector.", "model.vision_tower.",
                            "model.multi_modal_projector.")):
            continue
        key = name.removeprefix("language_model.").replace("model.language_model.", "model.", 1)
        if key in text:
            raise ValueError(f"duplicate Mistral text tensor {key}")
        text[key] = entry
    return text, shards


def _load(directory, ext, stack, *, allow_bf16_router_weights: bool = False):
    raw = json.loads((directory / "config.json").read_bytes(), object_pairs_hook=_unique)
    if not is_hf_q4_checkpoint(raw):
        raise ValueError("unsupported model or quantization, expected affine Q4 group_size=64")
    tensors, shards = _text_headers(raw, directory, stack)
    config = _config(raw, tensors, allow_bf16_router_weights=allow_bf16_router_weights)
    sizes, layout = weight_layout(config)
    missing = layout.keys() - tensors.keys()
    if missing:
        raise ValueError(f"missing tensor {min(missing)}")
    # Some exporters persist the derived rotary frequencies. The kernels
    # reconstruct them from the model's RoPE parameters.
    rotary = {"model.rotary_emb.inv_freq"} | {
        f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(config.num_hidden_layers)
    }
    # A tied checkpoint may also serialize the shared table under lm_head.
    # Validate the redundant table, but bind the embedding allocation only.
    expected = layout.copy()
    if config.tie_word_embeddings and "lm_head.weight" in tensors:
        expected.update({name.replace("model.embed_tokens.", "lm_head."): spec
                         for name, spec in layout.items() if name.startswith("model.embed_tokens.")})
        if not expected.keys() <= tensors.keys():
            raise ValueError("incomplete tied lm_head")
    dense_bytes = 0
    for name, (_, entry, _, length) in tensors.items():
        if name in expected:
            _, _, dtype, shape = expected[name]
            if name in layout and dtype in ("BF16", "F32") and not name.endswith((".scales", ".biases")):
                dense_bytes += length
        elif name in rotary:
            dtype, shape = "F32", (config.head_dim // 2,)
        else:
            raise ValueError(f"unexpected tensor {name}")
        if (entry["dtype"] != dtype or entry["shape"] != list(shape)
                or any(type(n) is not int for n in entry["shape"])
                or length != math.prod(shape) * (2 if dtype == "BF16" else 4)):
            raise ValueError(f"invalid dtype, shape or byte length for {name}, expected {dtype} {shape}")

    if ext is not None and hasattr(ext, "device_info"):
        limit = ext.device_info().get("max_buffer_length")
        if limit is not None and max(sizes.values()) > limit:
            raise ValueError("Q4 weight family exceeds Metal maxBufferLength")
    buffers = {key: (np.zeros(size, dtype=np.uint8) if ext is None else ext.alloc_weight_buffer(size))
               for key, size in sizes.items()}
    # Follow file offsets to keep sequential readahead effective across planes.
    for name in sorted(layout, key=lambda key: (tensors[key][0].name, tensors[key][2])):
        family, offset, _, _ = layout[name]
        f, _, start, length = tensors[name]
        f.seek(start)
        with memoryview(buffers[family]) as dst:
            cursor = offset
            while cursor < offset + length:
                with dst[cursor:offset + length] as target:
                    count = f.readinto(target)
                if not count:
                    raise ValueError(f"truncated tensor {name}")
                cursor += count
    for buffer in buffers.values():
        if ext is None:
            buffer.setflags(write=False)
        else:
            buffer.seal()
    total = sum(sizes.values())
    stats = HFQ4WeightStats(total, total - dense_bytes, dense_bytes, len(layout), shards)
    return HFQ4Weights(config, buffers, stats)


def load_hf_q4_weights(model_dir, *, ext=None,
                       allow_bf16_router_weights: bool = False) -> HFQ4Weights:
    """Validate all headers, then stream each tensor into its final family buffer."""
    with ExitStack() as stack:
        try:
            return _load(Path(model_dir), ext, stack,
                         allow_bf16_router_weights=allow_bf16_router_weights)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed or missing checkpoint field or tensor {exc}") from exc


def _gguf_numpy(codes, fmt, rows, width, rope, destinations):
    """Reference conversion in bounded row chunks, using the stored BF16 grid."""
    from selkie.numeric import bf16_fence_np
    from selkie.weight_bundle import decode_gguf_blocks

    def plane(i, dtype):
        buf, off = destinations[i]
        columns = width if not quantized else width // (8 if i == 0 else 64)
        return np.frombuffer(buf, dtype, offset=off, count=rows*columns).reshape(rows, columns)

    quantized = len(destinations) == 3
    out = plane(0, "<u4" if quantized else "<u2")
    if quantized:
        scales, biases = plane(1, "<u2"), plane(2, "<u2")
    step = max(1, (1 << 20) // width)
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        src = codes[start:stop]
        if rope:
            r = np.arange(start, stop)
            src = codes[r // rope * rope + 2 * (r % (rope // 2)) + (r % rope >= rope // 2)]
        if fmt.startswith("gguf_"):
            x = decode_gguf_blocks(src, fmt)
        elif fmt == "bf16":
            x = (src.astype(np.uint32) << 16).view(np.float32)
        else:
            x = src.astype(np.float32, copy=False)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite GGUF weights")
        if not quantized:
            y = bf16_fence_np(x)
            if not np.isfinite(y).all():
                raise ValueError("GGUF BF16 overflow")
            out[start:stop] = y.view(np.uint32) >> 16
            continue
        x = x.reshape(stop-start, -1, 64)
        b = bf16_fence_np(x.min(axis=-1))
        high = x.max(axis=-1)
        s = bf16_fence_np(np.maximum(high-b, 0) / np.float32(15))
        s[(high > b) & (s == 0)] = np.finfo(np.float32).tiny
        if not (np.isfinite(s).all() and np.isfinite(b).all()):
            raise ValueError("GGUF affine parameter overflow")
        biases[start:stop] = b.view(np.uint32) >> 16
        scales[start:stop] = s.view(np.uint32) >> 16
        q = np.divide(x-b[..., None], s[..., None], where=s[..., None] > 0, out=np.zeros_like(x))
        q = np.rint(q).clip(0, 15).astype(np.uint32).reshape(stop-start, -1, 8)
        out[start:stop] = np.bitwise_or.reduce(q << (4*np.arange(8, dtype=np.uint32)), axis=-1)


def _gguf_layout(bundle, quantize_embed, quantize_lm_head):
    from selkie.serve.hf_loader import _gg_name, gguf_metadata_to_hf_config

    meta, entries = bundle.gguf_metadata, bundle.entries
    raw = gguf_metadata_to_hf_config(meta, {name: e.shape for name, e in entries.items()})
    arch = raw["model_type"]
    if (arch not in ("llama", "mistral", "qwen2", "qwen3") or raw.get("num_experts")
            or raw.get("attn_logit_softcapping") or raw.get("final_logit_softcapping")
            or raw.get("v_head_dim", raw.get("head_dim")) != raw.get("head_dim")
            or meta.get(arch+".partial_rotary_factor", 1.) != 1.
            or any(meta.get(arch+"."+key, "silu") != "silu" for key in ("hidden_act", "hidden_activation"))):
        raise ValueError("expected a dense Llama/Mistral/Qwen2/Qwen3 SiLU GGUF")
    raw.setdefault("rms_norm_eps", 1e-5)
    c = _config(raw, entries, table_encoding=(quantize_embed, quantize_lm_head))
    if any(v % 64 for v in (c.hidden_size, c.intermediate_size, c.q_dim, c.kv_dim)):
        raise ValueError("GGUF projection widths must be multiples of 64")
    sizes, layout = weight_layout(c)
    jobs = []
    expected = {name for name in layout if name.endswith(".weight")}
    for name, entry in entries.items():
        if name == "rope_freqs.weight":
            from selkie.weight_bundle import decode_packed
            with bundle.mapped(names=(name,)) as planes:
                freqs = np.asarray(decode_packed(entry.scheme, planes[name]), dtype=np.float32).reshape(-1)
            if not (np.isfinite(freqs).all() and np.allclose(freqs, 1.0, atol=1e-6, rtol=0.0)):
                raise ValueError("unsupported non-unit GGUF rope_freqs.weight")
            continue
        key = _gg_name(name)
        if key != "lm_head.weight":
            key = "model." + key
        if key not in expected:
            raise ValueError(f"unexpected GGUF tensor {name}")
        expected.remove(key)
        _, _, dtype, shape = layout[key]
        rows, width = (1, *shape) if len(shape) == 1 else shape
        keys = [key]
        if dtype == "U32":
            width *= 8
            keys.extend(key.removesuffix("weight")+s for s in ("scales", "biases"))
        if entry.shape != (rows, width):
            raise ValueError(f"invalid GGUF shape for {name}, expected {(rows, width)}")
        rope = c.head_dim if (arch in ("llama", "mistral") and
                              name.endswith((".attn_q.weight", ".attn_k.weight"))) else 0
        jobs.append((name, rows, width, rope, [layout[k][:2] for k in keys]))
    if expected:
        raise ValueError(f"missing GGUF tensor for {min(expected)}")
    return c, sizes, jobs


def load_gguf_q4_weights(gguf_path, *, ext=None, quantize_embed: bool = False,
                         quantize_lm_head: bool = True) -> HFQ4Weights:
    """Read a standalone GGUF directly into the native fused weight planes."""
    from selkie.weight_bundle import WeightBundle, _GGML, _maps, _view
    from selkie.weight_stream import madvise_dontneed

    if type(quantize_embed) is not bool or type(quantize_lm_head) is not bool:
        raise ValueError("expected boolean GGUF table encoding options")
    bundle = WeightBundle(gguf_path)
    try:
        config, sizes, jobs = _gguf_layout(bundle, quantize_embed, quantize_lm_head)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid GGUF metadata {exc}") from exc
    if ext is not None and hasattr(ext, "device_info"):
        limit = ext.device_info().get("max_buffer_length")
        if limit is not None and max(sizes.values()) > limit:
            raise ValueError("Q4 weight family exceeds Metal maxBufferLength")
    buffers = {name: np.zeros(size, np.uint8) if ext is None else ext.alloc_weight_buffer(size)
               for name, size in sizes.items()}
    types = {info[0]: kind for kind, info in _GGML.items()}
    dense = 0
    entries = bundle.entries
    # Both converters check finiteness during decode. Borrow the physical
    # plane directly to avoid a separate scan through every block scale.
    with _maps() as files:
        for name, rows, width, rope, planes in jobs:
            destinations = [(buffers[family], offset) for family, offset in planes]
            fmt = entries[name].scheme.format
            if len(planes) == 1:
                dense += rows*width*2
                convert = getattr(ext, "dequant_gguf_to_bf16_into", None)
            else:
                convert = getattr(ext, "repack_gguf_to_q4_g64_into", None)
            physical = dict(entries[name].parts[0][3])["codes"]
            data = _view(files, physical)
            if convert is None:
                _gguf_numpy(data, fmt, rows, width, rope, destinations)
            else:
                convert(data, types[fmt], rows, width, rope,
                        *(item for plane in destinations for item in plane))
            del data
            madvise_dontneed(files[physical.path], physical.offset, physical.nbytes)
    for buf in buffers.values():
        if ext is None:
            buf.setflags(write=False)
        else:
            buf.seal()
    total = sum(sizes.values())
    return HFQ4Weights(config, buffers, HFQ4WeightStats(total, total-dense, dense, len(jobs), 1))


def _integer(value, lower, upper, name):
    if (not isinstance(value, (int, np.integer)) or isinstance(value, bool)
            or not lower <= int(value) <= upper):
        raise ValueError(f"{name} must be an integer between {lower} and {upper}")
    return int(value)


@dataclass(frozen=True)
class _ProgramSpec:
    program: object
    bindings: dict
    slots: dict
    wipe_slots: tuple[int, ...]
    wipe_bytes: int
    plans_keys: frozenset[str] = frozenset()
    nax_sk_plans: frozenset[str] = frozenset()
    layer_stride: int = 0
    scratch_layout: tuple = ()

    def __iter__(self):
        # Preserve the five-field interface used by standalone runner probes.
        return iter((self.program, self.bindings, self.slots, self.wipe_slots, self.wipe_bytes))


def _check_wipe(r, slots, minimum, *, detached):
    alloc = r.get("allocation_count") if isinstance(r, dict) else None
    lifecycle_ok = (
        (r.get("residency_detached") is True and alloc == 0 and not r.get("pooled_reuse", False))
        if detached else
        (r.get("pooled_reuse") is True and r.get("residency_detached") is False
         and type(alloc) is int and alloc > 0)
    ) if isinstance(r, dict) else False
    if not (isinstance(r, dict) and r.get("wipe_verified") is True
            and r.get("quarantine_triggered") is False and r.get("verify_zero_status") == 0
            and tuple(r.get("wiped_slots", ())) == slots and r.get("wiped_bytes", -1) >= minimum
            and lifecycle_ok):
        raise RuntimeError("Metal episode wipe verification failed")


class HFQ4Metal4Engine:
    """Cache native programs by capacity and share only immutable weight buffers."""

    def __init__(self, weights, *, ext=None, max_batch=16, max_seq_len=2048, prefill_chunk=None,
                 use_nax: bool | None = None, shared_kv=False,
                 moe_dispatch="auto", grouped_min_rows=DEFAULT_GROUPED_MIN_ROWS,
                 wave50_coissue: bool = False, reuse_episode_slot: bool = False, pool_size: int = 1,
                 short_prefill: bool | None = None):
        if type(reuse_episode_slot) is not bool:
            raise ValueError("reuse_episode_slot must be bool")
        self.reuse_episode_slot = reuse_episode_slot
        self.pool_size = _integer(pool_size, 1, 64, "pool_size")
        if ext is None:
            from .build_ext import load_metal4_ext
            ext = load_metal4_ext()
        self.ext = ext
        self.wave50_coissue = bool(wave50_coissue)
        self.use_nax = use_nax is not False and supports_nax(ext.device_info())
        self.config = weights.config
        select_dispatch(moe_dispatch, 0, grouped_min_rows)
        self.moe_dispatch, self.grouped_min_rows = moe_dispatch, grouped_min_rows
        self.shared_kv = shared_kv
        self.router_readbacks = 0
        self.moe_dispatch_counts = {"gather": 0, "grouped_indirect": 0}
        self.last_burst_stats = None
        self.max_batch = _integer(max_batch, 1, MAX_BATCH, "max_batch")
        self.max_seq_len = _integer(max_seq_len, 1, min(self.config.max_position_embeddings,
                                                       MAX_METAL4_MODEL_LEN), "max_seq_len")
        if prefill_chunk is None:
            prefill_chunk = min(MAX_PREFILL_CHUNK, max_seq_len) if max_seq_len >= 256 else 64
        self.prefill_chunk = _integer(prefill_chunk, 1, MAX_PREFILL_CHUNK, "prefill_chunk")
        self.short_prefill = (not self.use_nax and self.prefill_chunk > 16 and hasattr(ext, "reset_episode")
                              if short_prefill is None else bool(short_prefill))
        self._buffers = {}
        for family, value in weights.buffers.items():
            if isinstance(value, np.ndarray):
                buf = ext.alloc_weight_buffer(value.nbytes)
                with memoryview(buf) as dst:
                    dst[:] = memoryview(value)
                buf.seal()
                value = buf
            self._buffers[family] = value
        self._programs = {}
        self._teardown_meta: dict[tuple[int, int], tuple[tuple[int, ...], int]] = {}
        self._pool: dict[tuple[int, int], list[object]] = {}
        self._closed = False
        self._teardown_receipts: list[dict] = []
        self._lock = Lock()

    def build_wave50_coissue_plan(self, spec, tile, **kwargs):
        """Build an independent dense BF16 probe without touching the Q4 cache."""
        if not self.wave50_coissue:
            raise ValueError("enable wave50_coissue to build a Wave 50 plan")
        from .wave50_coissue import build_wave50_program_spec
        return build_wave50_program_spec(spec, tile, **kwargs)

    def _compile(self, batch, length):
        kernels, buckets, slots = build_hf_q4_program_spec(
            self.config, max_batch=batch, max_seq_len=length, prefill_chunk=self.prefill_chunk,
            use_nax=self.use_nax, bursts=hasattr(self.ext, "submit_burst"), short_prefill=self.short_prefill,
            moe_dispatch=self.moe_dispatch, grouped_min_rows=self.grouped_min_rows)
        mutable = [s for s in next(iter(buckets.values()))["slots"] if s["storage"] != 0]
        wipe_slots = tuple(sorted(s["slot_id"] for s in mutable))
        wipe_bytes = sum(s["nbytes"] for s in mutable)
        bindings = {}
        for name, slot in slots.items():
            if slot in wipe_slots:
                shared = name in ("ctrl", "out", "rcb", "logits", "burst_seed", "burst_stops", "burst_result")
                storage = "shared" if shared or (self.shared_kv and name in ("kv_k", "kv_v")) else "private"
                bindings[slot] = ("owned", storage, None)
            else:
                bindings[slot] = ("weight_buf", self._buffers[name], None)
        scratch_layout, sk_plans = (), frozenset()
        if self.config.model_type != "qwen3_moe":
            size, regions = scratch_region_layout(self.config, batch, self.prefill_chunk, use_nax=self.use_nax)
            scratch_layout = tuple(regions)
            if size != next(s["nbytes"] for s in mutable if s["slot_id"] == slots["scratch"]):
                raise RuntimeError("inconsistent scratch layout")
            sk_offset = next(off for name, off, _, _ in regions if name == "nax_sk")
            sk_plans = frozenset(
                kind for (kind, _), plan in buckets.items()
                if any(b["slot_id"] == slots["scratch"] and b["byte_offset"] == sk_offset
                       and b["access"] == "write" for epoch in plan["epochs"]
                       for op in epoch["ops"] for b in op["bindings"]))
        program = self.ext.compile_program(kernels, buckets, mode="direct_m4")
        return _ProgramSpec(program, bindings, slots, wipe_slots, wipe_bytes,
                            frozenset(k for k, _ in buckets), sk_plans,
                            _align(batch * length * self.config.kv_dim * 2), scratch_layout)

    def _program(self, max_batch, max_len):
        batch = self.max_batch if max_batch is None else _integer(max_batch, 1, self.max_batch, "max_batch")
        length = self.max_seq_len if max_len is None else _integer(max_len, 1, self.max_seq_len, "max_len")
        with self._lock:
            if self._closed:
                raise RuntimeError("engine is closed")
            key = (batch, length)
            if key not in self._programs:
                spec = self._compile(batch, length)
                self._programs[key] = spec
                self._teardown_meta[key] = (spec.wipe_slots, spec.wipe_bytes)
            return batch, length, self._programs[key]

    def pipeline_info(self, *, max_batch=None, max_len=None):
        """Inspect the cached pipelines, compiling on first use without opening an episode."""
        inspect = getattr(self.ext, "program_pipeline_info", None)
        if inspect is None:
            return {}
        _, _, spec = self._program(max_batch, max_len)
        return inspect(spec.program)

    def open_episode(self, *, max_batch=None, max_len=None) -> HFQ4Episode:
        batch, length, spec = self._program(max_batch, max_len)
        reuse = self.reuse_episode_slot and hasattr(self.ext, "reset_episode")
        with self._lock:
            if self._closed:
                raise RuntimeError("engine is closed")
            pool = self._pool.get((batch, length))
            cap = pool.pop() if reuse and pool else None
        return HFQ4Episode(self, batch, length, spec, pooled_episode_cap=cap, reuse_slot=reuse)

    @property
    def pooled_slot_count(self):
        with self._lock:
            return sum(map(len, self._pool.values()))

    def _can_pool(self, key):
        with self._lock:
            return not self._closed and len(self._pool.get(key, ())) < self.pool_size

    def _teardown(self, key, cap):
        wipe_slots, wipe_bytes = self._teardown_meta[key]
        receipt = self.ext.close_episode(cap)
        _check_wipe(receipt, wipe_slots, wipe_bytes, detached=True)
        self._teardown_receipts.append(receipt)

    def _release_to_pool(self, key, cap):
        with self._lock:
            if self._closed or len(self._pool.get(key, ())) >= self.pool_size:
                self._teardown(key, cap)
            else:
                self._pool.setdefault(key, []).append(cap)

    def close(self):
        with self._lock:
            self._closed = True
            pool, self._pool = self._pool, {}
            error = None
            for key, caps in pool.items():
                for cap in caps:
                    try:
                        self._teardown(key, cap)
                    except Exception as exc:
                        error = exc
            self._programs.clear()
            self._buffers.clear()
            if error is not None:
                raise error
            return self._teardown_receipts.copy()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class HFQ4Episode:
    """One native lease. Each batch row owns a contiguous, rewindable KV prefix."""

    def __init__(self, engine, batch, length, spec, *, pooled_episode_cap=None, reuse_slot=False):
        self._engine = engine
        self._operation = Lock()
        self._burst = None
        self.router_readbacks = 0
        self.moe_dispatch_counts = {"gather": 0, "grouped_indirect": 0}
        self.last_burst_stats = None
        self._ext = engine.ext
        self._vocab = engine.config.vocab_size
        self._chunk = engine.prefill_chunk
        self.max_batch, self.max_len = batch, length
        buckets = decode_buckets(batch, config=getattr(engine, "config", None),
                                 use_nax=getattr(engine, "use_nax", False))
        self._widths = tuple(width for width, _ in buckets)
        self._positions = [0] * batch
        self._hwm_kv_pos = [0] * batch
        self._hwm_rows = 0
        self._used_plans: set[str] = set()
        self._pool_key, self._reuse_slot = (batch, length), reuse_slot
        self.wipe_receipt = None
        if not isinstance(spec, _ProgramSpec):
            spec = _ProgramSpec(*spec)
        self._plan_names, self._nax_sk_plans = spec.plans_keys, spec.nax_sk_plans
        self._layer_stride, self._scratch_layout = spec.layer_stride, spec.scratch_layout
        program, bindings, self._slots, self._wipe_slots, self._wipe_bytes = spec
        # The runner sees one active lane. All per-row data lives in HFQ4Ctrl.
        self._rcb = struct.pack("<3Q10I8i8i128x", 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0,
                                length, 0, *([-1] * 8), *([-2] * 8))
        self._episode = (pooled_episode_cap if pooled_episode_cap is not None
                         else self._ext.open_episode(program, bindings))

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def live_episodes(self):
        return int(self._episode is not None)

    def _live(self):
        if self._burst is not None:
            raise RuntimeError("outstanding burst")
        if self._episode is None:
            raise RuntimeError("episode is closed")
        return self._episode

    def _track_submit(self, kind, ctrl):
        self._used_plans.add(kind)
        seq_len = int(ctrl.seq_len)
        active_batch = int(ctrl.active_batch)
        batch_idx = int(ctrl.batch_idx)
        rows = max(seq_len, active_batch)
        self._hwm_rows = max(self._hwm_rows, rows)
        if seq_len > 1:
            row = batch_idx
            peak = max(int(p) for p in ctrl.pos[:rows]) + 1
            self._hwm_kv_pos[row] = max(self._hwm_kv_pos[row], peak)
        else:
            for i in range(rows):
                row = batch_idx + i
                self._hwm_kv_pos[row] = max(self._hwm_kv_pos[row], int(ctrl.pos[i]) + 1)

    def _hwm_wipe_ranges(self):
        c = self._engine.config
        head_stride = self.max_len * c.head_dim * 2
        heads, layers = c.num_key_value_heads, c.num_hidden_layers
        kv = []
        if self.max_batch == 1 and self._layer_stride == heads * head_stride:
            if self._hwm_kv_pos[0]:
                kv.append((0, self._hwm_kv_pos[0] * c.head_dim * 2, head_stride, layers * heads))
        else:
            for layer in range(layers):
                for row, pos in enumerate(self._hwm_kv_pos):
                    if pos:
                        offset = layer * self._layer_stride + row * heads * head_stride
                        kv.append((offset, pos * c.head_dim * 2, head_stride, heads))
        ranges = {self._slots[name]: kv for name in ("kv_k", "kv_v")}
        # Start with all mutable slots. Replace only the slots with proven bounds.
        expected = self._wipe_bytes - 2 * layers * self._layer_stride
        expected += 2 * sum(size * count for _, size, _, count in kv)
        if c.model_type != "qwen3_moe":
            scratch = []
            for name, offset, size, row_bytes in self._scratch_layout:
                if row_bytes:
                    used = min(size, (self._hwm_rows * row_bytes + 3) & ~3)
                elif name == "nax_sk" and self._used_plans.isdisjoint(self._nax_sk_plans):
                    used = 0
                else:
                    used = size
                if used:
                    scratch.append((offset, used))
                expected -= size - used
            ranges[self._slots["scratch"]] = scratch
        return ranges, expected

    @_exclusive
    def close(self):
        if self._burst is not None:
            raise RuntimeError("collect outstanding burst before close")
        if self._episode is not None:
            episode, self._episode = self._episode, None
            self._positions.clear()
            if (self._reuse_slot and hasattr(self._ext, "reset_episode")
                    and self._engine._can_pool(self._pool_key)):
                try:
                    ranges, minimum = self._hwm_wipe_ranges()
                    receipt = self._ext.reset_episode(episode, ranges)
                    _check_wipe(receipt, self._wipe_slots, minimum, detached=False)
                except BaseException:
                    try:
                        self._ext.close_episode(episode)
                    except BaseException:
                        pass
                    raise
                self._engine._release_to_pool(self._pool_key, episode)
            else:
                receipt = self._ext.close_episode(episode)
                _check_wipe(receipt, self._wipe_slots, self._wipe_bytes, detached=True)
            self.wipe_receipt = receipt
        if self.wipe_receipt is None:
            raise RuntimeError("Metal episode wipe verification failed")
        return self.wipe_receipt

    @_exclusive
    def reset_batch_pos(self, batch_idx=0, pos=0):
        self._live()
        row = _integer(batch_idx, 0, self.max_batch - 1, "batch_idx")
        self._positions[row] = _integer(pos, 0, self._positions[row], "pos")

    def _tokens(self, tokens):
        self._live()
        values = tuple(_integer(token, 0, self._vocab - 1, "token") for token in tokens)
        if not values:
            raise ValueError("expected at least one token")
        return values

    def _dispatch(self, rows=0, steps=1):
        engine = self._engine
        if engine.config.model_type == "qwen3_moe":
            mode = select_dispatch(engine.moe_dispatch, rows, engine.grouped_min_rows)
            self.moe_dispatch_counts[mode] += steps
            engine.moe_dispatch_counts[mode] += steps
            if mode == "grouped_indirect" and engine.moe_dispatch == "auto":
                return "_grouped"
        return ""

    def _submit_locked(self, kind, ctrl):
        ep = self._live()
        kind += self._dispatch(int(ctrl.seq_len) if kind.startswith("prefill") else int(ctrl.active_batch))
        self._track_submit(kind, ctrl)
        self._ext.write_slot_range(ep, self._slots["ctrl"], 0, ctrl.pack(self._chunk))
        self._ext.submit(ep, 1, self._rcb, sync=True, plan_kind=kind)

    @_exclusive
    def _submit(self, kind, ctrl):
        return self._submit_locked(kind, ctrl)

    def _read(self, rows, capture, started):
        ep = self._live()
        data = self._ext.read_slot_range(ep, self._slots["out"], 0, rows * 4)
        argmax = np.frombuffer(data, dtype="<i4")
        logits = None
        if capture:
            data = self._ext.read_slot_range(ep, self._slots["logits"], 0, rows * self._vocab * 4)
            logits = np.frombuffer(data, dtype="<f4").reshape(rows, self._vocab)
        return HFQ4StepResult(argmax, logits, (perf_counter() - started) * 1000)

    @_exclusive
    def prefill(self, tokens, *, batch_idx=0, capture_logits=False, start_pos=None,
                cancel_event=None, valid_vocab_size=None) -> HFQ4StepResult | None:
        """Return the final prediction, or None on cancellation after any completed chunks."""
        started = perf_counter()
        values = self._tokens(tokens)
        row = _integer(batch_idx, 0, self.max_batch - 1, "batch_idx")
        pos = self._positions[row]
        if start_pos is not None:
            pos = _integer(start_pos, 0, pos, "start_pos")
        if pos + len(values) > self.max_len:
            raise ValueError("prefill exceeds max_len")
        final_flags = FLAG_CAPTURE_LOGITS if capture_logits else 0
        valid = 0 if valid_vocab_size is None else _integer(valid_vocab_size, 1, self._vocab, "valid_vocab_size")
        for i in range(0, len(values), self._chunk):
            if cancel_event is not None and cancel_event.is_set():
                return None
            chunk = values[i:i + self._chunk]
            end = pos + len(chunk)
            final = i + len(chunk) == len(values)
            ctrl = HFQ4Ctrl(tokens=chunk, pos=tuple(range(pos, end)), batch_size=1, active_batch=1,
                            batch_idx=row, start_pos=pos, seq_len=len(chunk), max_len=self.max_len,
                            flags=final_flags if final else FLAG_SKIP_HEAD, valid_vocab=valid)
            kind = f"prefill_c{self._chunk}"
            for width in (16, 32):
                if len(chunk) <= width and f"prefill_c{width}" in self._plan_names:
                    kind = f"prefill_c{width}"
                    break
            self._submit_locked(kind, ctrl)
            self._positions[row] = pos = end
        if cancel_event is not None and cancel_event.is_set():
            return None
        return self._read(1, capture_logits, started)

    def _decode_width(self, rows, bucket=None):
        if bucket is None:
            return next(w for w in self._widths if w >= rows)
        width = _integer(bucket, rows, self._widths[-1], "bucket")
        if width not in self._widths:
            raise ValueError("unsupported decode bucket")
        return width

    @_exclusive
    def step_decode(self, tokens, *, positions=None, capture_logits=True, bucket=None) -> HFQ4StepResult:
        started = perf_counter()
        values = self._tokens(tokens)
        rows = _integer(len(values), 1, self.max_batch, "batch size")
        width = self._decode_width(rows, bucket)
        if positions is None:
            pos = tuple(self._positions[:rows])
            if max(pos) >= self.max_len:
                raise ValueError("decode exceeds max_len")
        else:
            pos = tuple(positions)
            if len(pos) != rows:
                raise ValueError("one position required per decode row")
            pos = tuple(_integer(p, 0, min(n, self.max_len - 1), "position")
                        for p, n in zip(pos, self._positions))
        ctrl = HFQ4Ctrl(tokens=values, pos=pos, batch_size=width, active_batch=rows,
                        batch_idx=0, start_pos=0, seq_len=1, max_len=self.max_len,
                        flags=FLAG_CAPTURE_LOGITS if capture_logits else 0)
        self._submit_locked(f"decode_b{width}", ctrl)
        self._positions[:rows] = [p + 1 for p in pos]
        return self._read(rows, capture_logits, started)

    def step_ar(self, token, *, capture_logits=True) -> HFQ4StepResult:
        return self.step_decode((token,), capture_logits=capture_logits)

    @_exclusive
    def submit_decode_burst(self, token_ids, *, k=8, stop_token_ids=(), max_new_tokens=None,
                            ignore_eos=False, valid_vocab_size=None, profile=False) -> BurstTicket:
        ep = self._live()
        k = _integer(k, 1, 16, "k")
        limit = (0xffffffff if max_new_tokens is None else
                 _integer(max_new_tokens, 0, 0xffffffff, "max_new_tokens"))
        valid = (self._vocab if valid_vocab_size is None else
                 _integer(valid_vocab_size, 1, self._vocab, "valid_vocab_size"))
        if isinstance(token_ids, (int, np.integer)):
            token_ids = (token_ids,)
        tokens = self._tokens(token_ids)
        rows = _integer(len(tokens), 1, self.max_batch, "batch size")
        width = self._decode_width(rows)
        positions = tuple(self._positions[:rows])
        stops = tuple(dict.fromkeys(_integer(i, 0, self._vocab-1, "stop token") for i in stop_token_ids))
        eos = () if ignore_eos else self._engine.config.eos_token_ids
        all_stops = stops + tuple(i for i in eos if i not in stops)
        if len(all_stops) > MAX_STOPS:
            raise ValueError("too many burst stops")
        if "burst_seed" not in self._slots:
            raise RuntimeError("Metal runner lacks burst support")
        seed = b"".join(BURST_SEED.pack(token, pos, rows, width, k, limit, len(all_stops),
                                       len(stops), valid, self.max_len)
                        for token, pos in zip(tokens, positions))
        inputs = {self._slots["burst_seed"]: seed,
                  self._slots["burst_stops"]: struct.pack(f"<{len(all_stops)}I", *all_stops)}
        rcb = bytearray(self._rcb)
        struct.pack_into("<I", rcb, 48, burst_flash_splits(positions, k, self.max_len))
        plan_kind = f"decode_b{width}"
        mode = select_dispatch(self._engine.moe_dispatch, rows, self._engine.grouped_min_rows) \
if self._engine.config.model_type == "qwen3_moe" else "gather"
        if mode == "grouped_indirect" and self._engine.moe_dispatch == "auto":
            plan_kind += "_grouped"
        self._used_plans.update((plan_kind, "burst_init", "burst_advance"))
        self._hwm_rows = max(self._hwm_rows, rows)
        for row, pos in enumerate(positions):
            self._hwm_kv_pos[row] = max(self._hwm_kv_pos[row], min(self.max_len, pos + k))
        receipt = self._ext.submit_burst(ep, 1, bytes(rcb), k, inputs, plan_kind,
                                         "burst_init", "burst_advance", profile=profile)
        self._burst = BurstTicket(receipt["ticket_id"], positions, k, valid, receipt["cpu_encode_us"]/1000)
        if self._engine.config.model_type == "qwen3_moe":
            self.moe_dispatch_counts[mode] += k
            self._engine.moe_dispatch_counts[mode] += k
        return self._burst

    @_exclusive
    def _collect(self, ticket, block):
        if ticket is None or ticket is not self._burst:
            raise ValueError("unknown or expired burst ticket")
        collect = self._ext.wait_burst if block else self._ext.try_collect_burst
        start = perf_counter()
        try:
            receipt = collect(self._episode, ticket.ticket_id)
        except BaseException:
            self._burst = None
            raise
        if receipt is None:
            return None
        wait_ms = (perf_counter()-start)*1000
        self._burst = None
        rows = len(ticket.positions)
        data = self._ext.read_slot_range(self._episode, self._slots["burst_result"], 0, rows*BURST_RESULT.size)
        generated, counts, positions, tokens, reasons = [], [], [], [], []
        for row, (token, pos, count, reason, *ids) in enumerate(BURST_RESULT.iter_unpack(data)):
            if (count > ticket.k or pos != ticket.positions[row]+count or pos > self.max_len
                    or reason >= len(_REASONS) or (not reason and count != ticket.k)
                    or any(i >= ticket.valid_vocab for i in ids[:count])
                    or (count and token != ids[count-1])):
                raise RuntimeError("inconsistent GPU burst publication")
            generated.append(ids[:count])
            counts.append(count)
            positions.append(pos)
            tokens.append(token)
            reasons.append(_REASONS[reason])
        if len(counts) != rows:
            raise RuntimeError("truncated GPU burst publication")
        self._positions[:rows] = positions
        result = BurstResult(generated[0] if rows == 1 else
                             [ids + [-1]*(ticket.k-len(ids)) for ids in generated],
                             tuple(counts), tuple(positions), tuple(tokens), tuple(reasons),
                             receipt["hw_gpu_ms"] or receipt.get("agx_gpu_ms"), ticket.encode_ms, wait_ms,
                             "nonfinite" if "nonfinite" in reasons else "ok")
        self.last_burst_stats = self._engine.last_burst_stats = result
        return result

    def try_collect_burst(self, ticket: BurstTicket) -> BurstResult | None:
        return self._collect(ticket, False)

    def wait_burst(self, ticket: BurstTicket) -> BurstResult:
        return self._collect(ticket, True)

    def step_decode_burst(self, token_ids, **kwargs) -> BurstResult:
        return self.wait_burst(self.submit_decode_burst(token_ids, **kwargs))
