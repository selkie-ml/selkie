"""Single-device TPU serving. Device discovery and JAX imports are opt-in."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from selkie.serve.engine import BackendChecks, BackendUnavailableError, LogitsEngine
from selkie.serve.hf_loader import BackendCapability, LoadedHFModel, adapter_options, capability, load_hf_model

from . import _require_platform


def supports_hf_family(family_name: str, quant_format: str = "bf16") -> BackendCapability:
    formats = {"bf16", "q4_g64"} if family_name in ("llama", "qwen3", "qwen3_moe") else None
    return capability("tpu_pallas", family_name, quant_format, formats,
                      "Single TPU, full attention, BF16 KV. Affine Q4 expands at load time.")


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
    require_full_attention(normalized_text_config(raw))
    if source != quant:
        raise ValueError("TPU serving requires a matching checkpoint codec")


def accepts_checkpoint(directory, raw, source, quant):
    try:
        validate_checkpoint(raw, (), source, quant)
        return True
    except ValueError:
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
    for n, k in sorted({w.shape for w in weights.values() if w.ndim == 2}):
        if min(n, k) < 256 or n % 256 or k % 256:
            continue
        best = select_tpu_schedule(candidates, profile=profile, calibration=calibration,
                                   workload=dict(m=1, n=n, k=k, fp32_activations=True))
        if best.implementation_id == "dma_dense":
            result[n, k] = best
    return result


def _make_step(config, *, schedules=None):
    import jax
    import jax.numpy as jnp
    from selkie.frontend.hf_coreir import _frequencies
    from .dma_dense import build_dma_dense
    from .q4_decode import append_kv, decode_attention, rms_norm

    # RMSNorm and attention return FP32 activations with resident BF16 weights.
    projections = {shape: build_dma_dense(tile_m=s.tile_m, tile_n=s.tile_n, tile_k=s.tile_k,
        buffers=s.buffers, dma_slots=s.dma_slots, vmem_limit_bytes=s.vmem_limit_bytes,
        fp32_activations=True) for shape, s in (schedules or {}).items()}

    def project(x, weight):
        dense = projections.get(weight.shape)
        if (dense is not None and x.ndim == 2 and x.shape[0] == 1 and
                x.dtype == jnp.float32 and weight.dtype == jnp.bfloat16):
            return dense(x, weight)
        return x @ weight.T

    p = config.params
    d, kv, heads = p["head_dim"], p["num_key_value_heads"], p["num_attention_heads"]
    inv, gain = _frequencies(p, d)
    eps = p["rms_norm_eps"]

    def step(weights, token, pos, cache):
        x = weights["embed_tokens.weight"][token][None, :]
        phase = jnp.asarray(inv, jnp.float32) * pos
        cos, sin = gain*jnp.cos(phase), gain*jnp.sin(phase)
        for i in range(p["num_hidden_layers"]):
            prefix = f"layers.{i}."

            def w(name):
                return weights[prefix + name + ".weight"]

            def rotate(label, h):
                a = project(y, w("self_attn."+label+"_proj")).reshape(1, h, d)
                if config.model_type != "llama":
                    a = rms_norm(a, w("self_attn."+label+"_norm"), eps)
                u, v = jnp.split(a, 2, axis=-1)
                return jnp.concatenate((u*cos-v*sin, v*cos+u*sin), axis=-1)

            y = rms_norm(x, w("input_layernorm"), eps)
            q = rotate("q", heads).reshape(1, kv, heads//kv, d)
            v = project(y, w("self_attn.v_proj")).reshape(1, kv, d)
            cache = append_kv(cache, i, pos, jnp.stack((rotate("k", kv), v)), None)
            a = decode_attention(q, cache[i], pos, backend="xla")
            x = x + project(a, w("self_attn.o_proj"))
            y = rms_norm(x, w("post_attention_layernorm"), eps)
            if prefix+"mlp.gate.weight" in weights:
                logits = project(y, w("mlp.gate"))
                scores, ids = jax.lax.top_k(logits, p["num_experts_per_tok"])
                probs = (jax.nn.softmax(scores) if p["norm_topk_prob"] else
                         jnp.take_along_axis(jax.nn.softmax(logits), ids, axis=-1))

                def expert(name):
                    return w("mlp.experts."+name+"_proj")[ids[0]]

                gate = jnp.einsum("bi,koi->ko", y, expert("gate"))
                up = jnp.einsum("bi,koi->ko", y, expert("up"))
                x += probs @ jnp.einsum("ki,koi->ko", jax.nn.silu(gate)*up, expert("down"))
            else:
                gate = jax.nn.silu(project(y, w("mlp.gate_proj")))
                x += project(gate * project(y, w("mlp.up_proj")), w("mlp.down_proj"))
        logits = project(rms_norm(x, weights["norm.weight"], eps), weights["lm_head.weight"])
        return logits[0], cache

    return jax.jit(step, donate_argnums=(3,))


class _TpuEngine(LogitsEngine):
    def __init__(self, loaded, device, *, calibration=None, **options):
        import jax
        import jax.numpy as jnp

        super().__init__(model_path=loaded.model_path, backend="tpu_pallas", **options)
        self.device = device
        p = loaded.hf_config.params
        self.shape = (p["num_hidden_layers"], 2, 1, p["num_key_value_heads"],
                      self.info.max_model_len, p["head_dim"])
        with jax.default_device(device):
            self.weights = {name: jnp.asarray(a, jnp.bfloat16 if a.ndim > 1 else jnp.float32)
                            for name, a in loaded.bind_weights().items()}
        self.schedules = {}
        if calibration:
            from ...target import TPU_HARDWARE_PROFILES
            from .probe_driver import _device_arch
            if _device_arch(device.device_kind) == "v6e":
                self.schedules = _dense_schedules(self.weights, profile=TPU_HARDWARE_PROFILES["tpu_v6e_1"],
                                                  calibration=calibration)
        self.step = _make_step(loaded.hf_config, schedules=self.schedules)

    def _logits(self, prompt_ids, cancel_event):
        import jax
        import jax.numpy as jnp
        from .wipe import wipe_jax_buffers

        with jax.default_device(self.device):
            cache = jnp.zeros(self.shape, jnp.bfloat16)
        try:
            pos = 0
            chunk = prompt_ids
            while pos < self.info.max_model_len and not cancel_event.is_set():
                for token in chunk:
                    if cancel_event.is_set():
                        return
                    if pos >= self.info.max_model_len or not 0 <= token < self.info.vocab_size:
                        raise ValueError("Invalid TPU context or token")
                    logits, cache = self.step(self.weights, int(token), pos, cache)
                    pos += 1
                row = np.array(logits[:self.info.vocab_size], np.float32)
                token = yield row
                chunk = [int(row.argmax()) if token is None else token]
        finally:
            wipe_jax_buffers(cache)

    def close(self):
        self.weights = None


def from_hf_bundle(loaded_hf: LoadedHFModel, *, calibration=None, **kwargs) -> _TpuEngine:
    _require_platform()
    opts = adapter_options(loaded_hf, "tpu_pallas", kwargs)
    device = _device()
    checks = BackendChecks("tpu_pallas", "TPU")
    with checks.require("cannot load TPU decoder", "full attention and RoPE, bias-free SiLU, BF16 or affine Q4",
                        "Use cpu_sme for other layouts."):
        return _TpuEngine(loaded_hf, device, calibration=calibration, **opts)


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096, served_model_name=None,
                        tokenizer=None, **kwargs):
    _device()
    return load_hf_model(model_path, backend="tpu_pallas", quant=quant, max_model_len=max_model_len,
                         served_model_name=served_model_name, tokenizer=tokenizer,
                         instantiate_engine=True, strict_backend=False, **kwargs)
