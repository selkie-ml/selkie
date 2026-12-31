"""Local affine Q4 checkpoints and synchronous, episode-scoped Metal 4 inference."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from threading import Lock
from time import perf_counter

import numpy as np

from .hf_q4_kernels import (
    FLAG_CAPTURE_LOGITS, FLAG_SKIP_HEAD, MAX_BATCH, MAX_PREFILL_CHUNK, HFQ4Config, HFQ4Ctrl,
    build_hf_q4_program_spec, decode_buckets, supports_nax, weight_layout,
)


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


def is_hf_q4_checkpoint(raw_config: dict) -> bool:
    """Recognize the affine layout before opening any weight files."""
    if not isinstance(raw_config, dict) or raw_config.get("model_type") not in ("qwen3", "qwen2", "llama"):
        return False
    quant = raw_config.get("quantization") or raw_config.get("quantization_config")
    return (isinstance(quant, dict) and quant.get("group_size") == 64
            and quant.get("bits") == 4 and quant.get("mode", "affine") == "affine"
            and quant.get("quant_method", "mlx") == "mlx")


def _config(raw, tensors):
    qwen = raw["model_type"] == "qwen3"
    arch = {"qwen3": "Qwen3ForCausalLM", "qwen2": "Qwen2ForCausalLM",
            "llama": "LlamaForCausalLM"}[raw["model_type"]]
    if any(name.endswith(".bias") for name in tensors):
        raise ValueError("unsupported projection bias tensor")
    if (raw.get("architectures", [arch]) != [arch] or raw.get("hidden_act", "silu") != "silu"
            or raw.get("use_sliding_window", bool(raw.get("sliding_window")))
            or any(t != "full_attention" for t in raw.get("layer_types") or ())
            or raw.get("attention_bias") or raw.get("mlp_bias") or raw.get("rope_traditional")
            or raw.get("partial_rotary_factor", 1) != 1 or raw.get("qk_norm", qwen) != qwen
            or raw.get("use_qk_norm", qwen) != qwen):
        raise ValueError("expected a dense SiLU decoder with full attention, full RoPE and no biases")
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
    embed_q4 = tensors["model.embed_tokens.weight"][1]["dtype"] == "U32"
    head_q4 = embed_q4 if tied else tensors["lm_head.weight"][1]["dtype"] == "U32"
    return HFQ4Config(
        model_type=raw["model_type"], vocab_size=raw["vocab_size"], hidden_size=width,
        intermediate_size=raw["intermediate_size"], num_hidden_layers=raw["num_hidden_layers"],
        num_attention_heads=heads, num_key_value_heads=raw.get("num_key_value_heads", heads),
        head_dim=raw.get("head_dim", width // heads), rms_norm_eps=raw["rms_norm_eps"],
        rope_theta=rope.get("rope_theta", raw.get("rope_theta", 10000.0)),
        rope_scaling=rope or None, group_size=64, bits=4, has_qk_norm=qwen,
        tie_word_embeddings=tied, max_position_embeddings=raw.get("max_position_embeddings", 4096),
        embed_quantized=embed_q4, lm_head_quantized=head_q4,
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
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("expected a nonempty weight_map")
        filenames = sorted(set(mapping.values()))
    else:
        filenames = ["model.safetensors"]
    tensors = {}
    for filename in filenames:
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"invalid checkpoint shard name {filename!r}")
        f = stack.enter_context((directory / filename).open("rb", buffering=0))
        size = f.seek(0, 2)
        f.seek(0)
        header_len = int.from_bytes(f.read(8), "little")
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


def _load(directory, ext, stack):
    raw = json.loads((directory / "config.json").read_bytes(), object_pairs_hook=_unique)
    if not is_hf_q4_checkpoint(raw):
        raise ValueError("unsupported model or quantization, expected affine Q4 group_size=64")
    tensors, shards = _headers(directory, stack)
    config = _config(raw, tensors)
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
            if name in layout and dtype == "BF16" and not name.endswith((".scales", ".biases")):
                dense_bytes += length
        elif name in rotary:
            dtype, shape = "F32", (config.head_dim // 2,)
        else:
            raise ValueError(f"unexpected tensor {name}")
        if (entry["dtype"] != dtype or entry["shape"] != list(shape)
                or any(type(n) is not int for n in entry["shape"])
                or length != math.prod(shape) * (2 if dtype == "BF16" else 4)):
            raise ValueError(f"invalid dtype, shape or byte length for {name}, expected {dtype} {shape}")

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


def load_hf_q4_weights(model_dir, *, ext=None) -> HFQ4Weights:
    """Validate all headers, then stream each tensor into its final family buffer."""
    with ExitStack() as stack:
        try:
            return _load(Path(model_dir), ext, stack)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed or missing checkpoint field or tensor {exc}") from exc


def _integer(value, lower, upper, name):
    if (not isinstance(value, (int, np.integer)) or isinstance(value, bool)
            or not lower <= int(value) <= upper):
        raise ValueError(f"{name} must be an integer between {lower} and {upper}")
    return int(value)


class HFQ4Metal4Engine:
    """Cache native programs by capacity and share only immutable weight buffers."""

    def __init__(self, weights, *, ext=None, max_batch=16, max_seq_len=2048, prefill_chunk=None,
                 use_nax: bool | None = None):
        if ext is None:
            from .build_ext import load_metal4_ext
            ext = load_metal4_ext()
        self.ext = ext
        self.use_nax = use_nax is not False and supports_nax(ext.device_info())
        self.config = weights.config
        self.max_batch = _integer(max_batch, 1, MAX_BATCH, "max_batch")
        self.max_seq_len = _integer(max_seq_len, 1, self.config.max_position_embeddings, "max_seq_len")
        if prefill_chunk is None:
            prefill_chunk = min(MAX_PREFILL_CHUNK, max_seq_len) if max_seq_len >= 256 else 64
        self.prefill_chunk = _integer(prefill_chunk, 1, MAX_PREFILL_CHUNK, "prefill_chunk")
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
        self._lock = Lock()

    def _compile(self, batch, length):
        kernels, buckets, slots = build_hf_q4_program_spec(
            self.config, max_batch=batch, max_seq_len=length, prefill_chunk=self.prefill_chunk,
            use_nax=self.use_nax)
        mutable = [s for s in next(iter(buckets.values()))["slots"] if s["storage"] != 0]
        wipe_slots = tuple(sorted(s["slot_id"] for s in mutable))
        wipe_bytes = sum(s["nbytes"] for s in mutable)
        bindings = {}
        for name, slot in slots.items():
            if slot in wipe_slots:
                storage = "private" if name in ("kv_k", "kv_v", "scratch") else "shared"
                bindings[slot] = ("owned", storage, None)
            else:
                bindings[slot] = ("weight_buf", self._buffers[name], None)
        program = self.ext.compile_program(kernels, buckets, mode="direct_m4")
        return program, bindings, slots, wipe_slots, wipe_bytes

    def _program(self, max_batch, max_len):
        batch = self.max_batch if max_batch is None else _integer(max_batch, 1, self.max_batch, "max_batch")
        length = self.max_seq_len if max_len is None else _integer(max_len, 1, self.max_seq_len, "max_len")
        with self._lock:
            key = (batch, length)
            if key not in self._programs:
                self._programs[key] = self._compile(batch, length)
            return batch, length, self._programs[key]

    def pipeline_info(self, *, max_batch=None, max_len=None):
        """Inspect the cached pipelines, compiling on first use without opening an episode."""
        inspect = getattr(self.ext, "program_pipeline_info", None)
        if inspect is None:
            return {}
        _, _, spec = self._program(max_batch, max_len)
        return inspect(spec[0])

    def open_episode(self, *, max_batch=None, max_len=None) -> HFQ4Episode:
        return HFQ4Episode(self, *self._program(max_batch, max_len))


class HFQ4Episode:
    """One native lease. Each batch row owns a contiguous, rewindable KV prefix."""

    def __init__(self, engine, batch, length, spec):
        self._ext = engine.ext
        self._vocab = engine.config.vocab_size
        self._chunk = engine.prefill_chunk
        self.max_batch, self.max_len = batch, length
        self._widths = tuple(width for width, _ in decode_buckets(batch))
        self._positions = [0] * batch
        self.wipe_receipt = None
        program, bindings, self._slots, self._wipe_slots, self._wipe_bytes = spec
        # The runner sees one active lane. All per-row data lives in HFQ4Ctrl.
        self._rcb = struct.pack("<3Q10I8i8i128x", 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0,
                                length, 0, *([-1] * 8), *([-2] * 8))
        self._episode = self._ext.open_episode(program, bindings)

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *exc):
        self.close()

    def _live(self):
        if self._episode is None:
            raise RuntimeError("episode is closed")
        return self._episode

    def close(self):
        if self._episode is not None:
            episode, self._episode = self._episode, None
            self._positions.clear()
            self.wipe_receipt = self._ext.close_episode(episode)
        r = self.wipe_receipt
        if not (isinstance(r, dict) and r.get("wipe_verified") is True
                and r.get("residency_detached") is True and r.get("quarantine_triggered") is False
                and r.get("verify_zero_status") == 0 and r.get("allocation_count") == 0
                and tuple(r.get("wiped_slots", ())) == self._wipe_slots
                and r.get("wiped_bytes", -1) >= self._wipe_bytes):
            raise RuntimeError("Metal episode wipe verification failed")
        return r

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

    def _submit(self, kind, ctrl):
        ep = self._live()
        self._ext.write_slot_range(ep, self._slots["ctrl"], 0, ctrl.pack(self._chunk))
        self._ext.submit(ep, 1, self._rcb, sync=True, plan_kind=kind)

    def _read(self, rows, capture, started):
        ep = self._live()
        data = self._ext.read_slot_range(ep, self._slots["out"], 0, rows * 4)
        argmax = np.frombuffer(data, dtype="<i4")
        logits = None
        if capture:
            data = self._ext.read_slot_range(ep, self._slots["logits"], 0, rows * self._vocab * 4)
            logits = np.frombuffer(data, dtype="<f4").reshape(rows, self._vocab)
        return HFQ4StepResult(argmax, logits, (perf_counter() - started) * 1000)

    def prefill(self, tokens, *, batch_idx=0, capture_logits=False, start_pos=None,
                cancel_event=None) -> HFQ4StepResult | None:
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
        for i in range(0, len(values), self._chunk):
            if cancel_event is not None and cancel_event.is_set():
                return None
            chunk = values[i:i + self._chunk]
            end = pos + len(chunk)
            final = i + len(chunk) == len(values)
            ctrl = HFQ4Ctrl(tokens=chunk, pos=tuple(range(pos, end)), batch_size=1, active_batch=1,
                            batch_idx=row, start_pos=pos, seq_len=len(chunk), max_len=self.max_len,
                            flags=final_flags if final else FLAG_SKIP_HEAD)
            self._submit(f"prefill_c{self._chunk}", ctrl)
            self._positions[row] = pos = end
        if cancel_event is not None and cancel_event.is_set():
            return None
        return self._read(1, capture_logits, started)

    def step_decode(self, tokens, *, positions=None, capture_logits=True, bucket=None) -> HFQ4StepResult:
        started = perf_counter()
        values = self._tokens(tokens)
        rows = _integer(len(values), 1, self.max_batch, "batch size")
        if bucket is None:
            width = next(w for w in self._widths if w >= rows)
        else:
            width = _integer(bucket, rows, self._widths[-1], "bucket")
            if width not in self._widths:
                raise ValueError("unsupported decode bucket")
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
        self._submit(f"decode_b{width}", ctrl)
        self._positions[:rows] = [p + 1 for p in pos]
        return self._read(rows, capture_logits, started)

    def step_ar(self, token, *, capture_logits=True) -> HFQ4StepResult:
        return self.step_decode((token,), capture_logits=capture_logits)
