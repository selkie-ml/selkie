"""Single-device TPU serving. Device discovery and JAX imports are opt-in."""
from __future__ import annotations

from pathlib import Path
import math
import sys
import time

import numpy as np

from selkie.serve.engine import BackendChecks, BackendUnavailableError, LogitsEngine
from selkie.serve.hf_loader import (
    BackendCapability, LoadedHFModel, adapter_options, capability, load_hf_model, normalize_quant,
)

from . import _require_platform


_FAMILIES = {"llama", "qwen3", "qwen3_moe", "deepseek_v3", "gemma3_text", "mamba2"}
_FORMATS = {"bf16", "q4_g64"}
_NOTES = "Single TPU, BF16 or runtime affine Q4, BF16/E5M2 attention or recurrent SSD."


def supports_hf_family(family_name: str, quant_format: str = "bf16") -> BackendCapability:
    quant = normalize_quant(quant_format)
    if family_name == "mamba2" and quant not in _FORMATS:
        return BackendCapability(False, "tpu_pallas", family_name, quant,
            reason=f"Missing {quant} SSD weight reader or projection.",
            hint="Try cpu_sme with this checkpoint. tpu_pallas accepts bf16, q4_g64 for mamba2.",
            missing_ops=("SSD",), notes=_NOTES)
    return capability("tpu_pallas", family_name, quant, _FORMATS if family_name in _FAMILIES else None, _NOTES)


def supports_runtime_quant(family_name: str, quant_format: str) -> BackendCapability:
    return capability("tpu_pallas", family_name, quant_format,
                      {"q4_g64"} if family_name in _FAMILIES else None, _NOTES)


def _device():
    _require_platform()
    checks = BackendChecks("tpu_pallas", "TPU")
    with checks.require("JAX/TPU unavailable", "JAX with a visible TPU device",
                        "Install JAX with libtpu on a TPU host or select cpu_sme."):
        import jax
        return jax.devices("tpu")[0]


def available():
    if sys.platform == "win32":
        return False
    if not (Path("/dev/accel0").exists() or Path("/dev/vfio").is_dir()):
        return False
    try:
        _device()
        return True
    except BackendUnavailableError:
        return False


def validate_checkpoint(raw, names, source, quant):
    from selkie.serve.hf_loader import normalized_text_config, require_full_attention
    from selkie.frontend.hf_configs import parse_hf_config

    text = normalized_text_config(raw)
    mt = text.get("model_type")
    if source != quant and (source, quant) != ("bf16", "q4_g64"):
        raise ValueError("TPU serving requires a matching checkpoint codec or BF16->q4_g64 runtime packing")
    if quant not in _FORMATS or mt not in _FAMILIES | {"deepseek_v2"}:
        raise ValueError(f"Unsupported TPU checkpoint {mt} ({quant})")
    if mt in ("llama", "qwen3", "qwen3_moe"):
        require_full_attention(text)
        return
    # Reuse frontend geometry, routing, time-step and rotary validation, including HF defaults.
    p = parse_hf_config(text).params
    if mt == "mamba2":
        if p["use_bias"]:
            raise ValueError("Mamba-2 use_bias is unsupported")
        return
    if p["attention_bias"] or p.get("mlp_bias"):
        raise ValueError("Projection biases are unsupported")
    if mt == "gemma3_text":
        if any(text.get(k, "gelu_pytorch_tanh") not in ("gelu_pytorch_tanh", "gelu", "geglu")
               for k in ("hidden_act", "hidden_activation")):
            raise ValueError("Expected Gemma GELU activation")
    elif any(text.get(k, "silu") != "silu" for k in ("hidden_act", "hidden_activation")):
        raise ValueError("Expected SiLU activation")


def accepts_checkpoint(directory, raw, source, quant):
    try:
        validate_checkpoint(raw, (), source, quant)
        return True
    except (ValueError, KeyError, TypeError):
        return False


def _dense_schedules(weights, *, profile, calibration):
    """Resolve once per projection shape before tracing the decoder."""
    from ...lower.tpu_schedule import TpuSchedule, dma_dense_candidates, ranking_enabled, select_tpu_schedule

    if not ranking_enabled(calibration, "dense"):
        return {}
    dma = dma_dense_candidates(profile)
    if not dma:
        return {}
    legacy = TpuSchedule("dense", 8, 256, 256, 2, 1, profile.tpu.mosaic_limit_bytes,
                         "float32", "ordered", ("tpu_pipeline",))
    candidates = (legacy, *dma)
    result = {}
    for n, k in sorted({w.shape for w in weights.values() if getattr(w, "ndim", None) == 2}):
        if min(n, k) < 256 or n % 256 or k % 256:
            continue
        best = select_tpu_schedule(candidates, profile=profile, calibration=calibration,
                                   workload=dict(m=1, n=n, k=k, fp32_activations=True))
        if best.implementation_id == "dma_dense":
            result[n, k] = best
    return result


class _TpuEngine(LogitsEngine):
    def __init__(self, loaded, device, *, calibration=None, kv_dtype: str = "bf16",
                 state_dtype: str | None = None, use_pallas_moe: bool | None = None, **options):
        import jax
        from .breadth_serve import make_step, stream_weights

        if kv_dtype not in ("bf16", "e5m2") or state_dtype not in (None, "fp32", "bf16"):
            raise ValueError("Expected bf16/e5m2 KV and fp32/bf16 SSD state")
        opts = dict(tokenizer=loaded.tokenizer, max_model_len=loaded.max_model_len,
                    quant=loaded.quant_format, served_model_name=loaded.served_model_name)
        opts.update(options)
        super().__init__(model_path=loaded.model_path, backend="tpu_pallas", **opts)
        self.device, self.config = device, loaded.hf_config
        self.kv_dtype = kv_dtype
        self.state_dtype = state_dtype or "fp32"
        self._batch = self._contexts = None
        self._active = {}
        self.schedules = {}
        v6e = False
        if device.platform == "tpu":
            from .probe_driver import _device_arch
            v6e = _device_arch(device.device_kind) == "v6e"
        self.use_pallas_moe = v6e if use_pallas_moe is None else use_pallas_moe and device.platform == "tpu"
        with jax.default_device(device):
            self.weights = stream_weights(loaded, self.info.quant, self.use_pallas_moe)
        if calibration and v6e:
            from ...target import TPU_HARDWARE_PROFILES
            self.schedules = _dense_schedules(self.weights, profile=TPU_HARDWARE_PROFILES["tpu_v6e_1"],
                                              calibration=calibration)
        # HF Mamba2ForCausalLM ignores config.norm_before_gate and always applies
        # SiLU(gate) before grouped RMSNorm (norm_before_gate=False), even though
        # Mamba2Config serializes a dead default norm_before_gate=True.
        archs = loaded.raw_config.get("architectures") or ()
        mamba2_nbg = (False if self.config.model_type == "mamba2" and "Mamba2ForCausalLM" in archs
                      else self.config.params.get("norm_before_gate", False))
        self.step = make_step(self.config, self.info.vocab_size, self.schedules,
                              mamba2_norm_before_gate=mamba2_nbg)

    def _allocate(self, batch, capacity, *, state_dtype=None):
        import jax.numpy as jnp
        from .breadth_serve import state_layout

        if self.weights is None:
            raise RuntimeError("TPU engine closed")
        dtype = state_dtype or self.state_dtype
        layout = tuple(state_layout(self.config, batch, capacity, self.kv_dtype, dtype))
        stats = self.device.memory_stats() or {}
        required = sum(math.prod(shape)*np.dtype(dt).itemsize for pair in layout for shape, dt in pair)
        if stats.get("bytes_limit") and required > stats["bytes_limit"] - stats["bytes_in_use"]:
            raise MemoryError(f"Insufficient HBM for {required} bytes of episode state")
        return tuple(tuple(jnp.zeros(shape, dt, device=self.device) for shape, dt in pair) for pair in layout)

    def _check(self, contexts):
        if (not len(contexts) or any(not 0 < len(row) <= self.info.max_model_len for row in contexts)
                or any(not isinstance(t, (int, np.integer)) or not 0 <= t < self.info.vocab_size
                       for row in contexts for t in row)):
            raise ValueError("Invalid TPU context or token")

    def _forward(self, rows, lengths, state):
        import jax

        width = max(map(len, rows))
        # Bucket prefills to reuse compiled programs across different prompt lengths.
        if width > 1:
            width = min(self.info.max_model_len, max(64, 1 << (width-1).bit_length()))
        tokens = np.zeros((len(rows), width), np.int32)
        for i, row in enumerate(rows):
            tokens[i, :len(row)] = row
        return self.step(self.weights, jax.device_put(tokens, self.device),
                         jax.device_put(np.asarray(lengths, np.int32), self.device), state)

    def _logits(self, prompt_ids, cancel_event):
        from .wipe import wipe_jax_buffers

        if cancel_event.is_set():
            return
        self._check([prompt_ids])
        key = object()
        self._active[key] = self._allocate(1, self.info.max_model_len)
        try:
            row, length = prompt_ids, len(prompt_ids)
            while key in self._active and not cancel_event.is_set():
                logits, self._active[key], _ = self._forward([row], [length], self._active[key])
                host = np.array(logits[0], np.float32)
                if cancel_event.is_set():
                    return
                token = yield host
                if length == self.info.max_model_len or key not in self._active or cancel_event.is_set():
                    return
                row = [int(host.argmax()) if token is None else token]
                self._check([row])
                length += 1
        finally:
            wipe_jax_buffers(self._active.pop(key, None))

    def _reset_batch(self):
        from .wipe import wipe_jax_buffers

        state, self._batch, self._contexts = self._batch, None, None
        if state is not None:
            wipe_jax_buffers(state)

    def batch_logits(self, contexts):
        rows = tuple(map(tuple, contexts))
        self._check(rows)
        continuation = (self._contexts is not None and len(rows) == len(self._contexts)
                        and all(row[:-1] == prev for row, prev in zip(rows, self._contexts)))
        try:
            if not continuation:
                self._reset_batch()
                self._batch = self._allocate(len(rows), self.info.max_model_len)
            inputs = [row[-1:] for row in rows] if continuation else rows
            logits, self._batch, _ = self._forward(inputs, list(map(len, rows)), self._batch)
            self._contexts = rows
            return np.array(logits, np.float32)
        except BaseException:
            self._reset_batch()
            raise

    def reset(self):
        from .wipe import wipe_jax_buffers

        state = self._batch, tuple(self._active.values())
        self._active.clear()
        self._batch = self._contexts = None
        wipe_jax_buffers(state)

    def close(self):
        try:
            self.reset()
        finally:
            self.weights = None

    def benchmark_decode(self, batch_size: int, pos: int, *, context_len: int | None = None,
                         warmup: int = 5, iters: int = 20, state_dtype: str | None = None) -> dict:
        """Time fixed-length decode on synthetic state. pos counts live tokens including this one."""
        import jax
        import jax.numpy as jnp
        from .breadth_serve import active_bytes
        from .wipe import wipe_jax_buffers

        capacity = pos if context_len is None else context_len
        if state_dtype not in (None, "fp32", "bf16"):
            raise ValueError("Expected fp32 or bf16 state_dtype")
        if (any(type(n) is not int for n in (batch_size, pos, capacity, warmup, iters)) or
                not (batch_size > 0 and 1 <= pos <= capacity <= self.info.max_model_len and warmup >= 0 and iters > 0)):
            raise ValueError("Invalid TPU decode benchmark dimensions")
        self._reset_batch()
        tokens = jax.device_put((np.arange(batch_size, dtype=np.int32) % self.info.vocab_size)[:, None], self.device)
        lengths = jax.device_put(np.full(batch_size, pos, np.int32), self.device)
        state = self._allocate(batch_size, capacity, state_dtype=state_dtype)
        try:
            times, bad = [], 0
            for i in range(-max(1, warmup), iters):
                start = time.perf_counter()
                logits, state, routes = self.step(self.weights, tokens, lengths, state)
                jax.block_until_ready((logits, state, routes))
                if i >= 0:
                    times.append(time.perf_counter() - start)
                    bad += int(jnp.count_nonzero(~jnp.isfinite(logits)))
            recurrent = self.config.model_type == "mamba2"
            traffic = active_bytes(self.weights, routes, state, pos, recurrent)
            seconds = float(np.median(times))
            bw = traffic / seconds / 1e9
            return dict(batch_size=batch_size, pos=pos, context_len=capacity, ms_per_step=seconds*1000,
                        tok_per_s=batch_size/seconds, active_bytes_per_step=traffic,
                        achieved_hbm_bw_gb_s=bw, pct_peak_hbm_bw=bw/1600.*100,
                        quant_format=self.info.quant, kv_dtype=self.kv_dtype, nonfinite_count=bad,
                        state_dtype=str(state[0][1].dtype) if recurrent else None)
        finally:
            wipe_jax_buffers(state)


def from_hf_bundle(loaded_hf: LoadedHFModel, *, calibration=None, **kwargs) -> _TpuEngine:
    _require_platform()
    opts = adapter_options(loaded_hf, "tpu_pallas", kwargs)
    device = _device()
    checks = BackendChecks("tpu_pallas", "TPU")
    with checks.require("cannot load TPU decoder", "supported TPU architecture and BF16 or affine Q4",
                        "Use cpu_sme for other layouts."):
        return _TpuEngine(loaded_hf, device, calibration=calibration, **opts)


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096, served_model_name=None,
                        tokenizer=None, **kwargs):
    return load_hf_model(model_path, backend="tpu_pallas", quant=quant, max_model_len=max_model_len,
                         served_model_name=served_model_name, tokenizer=tokenizer,
                         instantiate_engine=True, strict_backend=False, **kwargs)
