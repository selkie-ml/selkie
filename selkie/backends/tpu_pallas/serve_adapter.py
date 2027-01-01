"""Single-device TPU serving. Device discovery and JAX imports are opt-in."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from selkie.serve.engine import BackendChecks, BackendUnavailableError, LogitsEngine
from selkie.serve.hf_loader import BackendCapability, LoadedHFModel, adapter_options, capability, load_hf_model


def supports_hf_family(family_name: str, quant_format: str = "bf16") -> BackendCapability:
    formats = {"bf16", "q4_g64"} if family_name in ("llama", "qwen3", "qwen3_moe") else None
    return capability("tpu_pallas", family_name, quant_format, formats,
                      "Single TPU, full attention, BF16 KV. Affine Q4 expands at load time.")


def _device():
    checks = BackendChecks("tpu_pallas", "TPU")
    with checks.require("JAX/TPU unavailable", "JAX with a visible TPU device",
                        "Install JAX with libtpu on a TPU host or select cpu_sme."):
        import jax
        return jax.devices("tpu")[0]


def available():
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


def _make_step(config):
    import jax
    import jax.numpy as jnp
    from selkie.frontend.hf_coreir import _frequencies
    from .q4_decode import append_kv, decode_attention, rms_norm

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
                a = (y @ w("self_attn."+label+"_proj").T).reshape(1, h, d)
                if config.model_type != "llama":
                    a = rms_norm(a, w("self_attn."+label+"_norm"), eps)
                u, v = jnp.split(a, 2, axis=-1)
                return jnp.concatenate((u*cos-v*sin, v*cos+u*sin), axis=-1)

            y = rms_norm(x, w("input_layernorm"), eps)
            q = rotate("q", heads).reshape(1, kv, heads//kv, d)
            v = (y @ w("self_attn.v_proj").T).reshape(1, kv, d)
            cache = append_kv(cache, i, pos, jnp.stack((rotate("k", kv), v)), None)
            a = decode_attention(q, cache[i], pos, backend="xla")
            x = x + a @ w("self_attn.o_proj").T
            y = rms_norm(x, w("post_attention_layernorm"), eps)
            if prefix+"mlp.gate.weight" in weights:
                logits = y @ w("mlp.gate").T
                scores, ids = jax.lax.top_k(logits, p["num_experts_per_tok"])
                probs = (jax.nn.softmax(scores) if p["norm_topk_prob"] else
                         jnp.take_along_axis(jax.nn.softmax(logits), ids, axis=-1))

                def expert(name):
                    return w("mlp.experts."+name+"_proj")[ids[0]]

                gate = jnp.einsum("bi,koi->ko", y, expert("gate"))
                up = jnp.einsum("bi,koi->ko", y, expert("up"))
                x += probs @ jnp.einsum("ki,koi->ko", jax.nn.silu(gate)*up, expert("down"))
            else:
                gate = jax.nn.silu(y @ w("mlp.gate_proj").T)
                x += (gate * (y @ w("mlp.up_proj").T)) @ w("mlp.down_proj").T
        logits = rms_norm(x, weights["norm.weight"], eps) @ weights["lm_head.weight"].T
        return logits[0], cache

    return jax.jit(step, donate_argnums=(3,))


class _TpuEngine(LogitsEngine):
    def __init__(self, loaded, device, **options):
        import jax
        import jax.numpy as jnp

        super().__init__(model_path=loaded.model_path, backend="tpu_pallas", **options)
        self.device = device
        self.step = _make_step(loaded.hf_config)
        p = loaded.hf_config.params
        self.shape = (p["num_hidden_layers"], 2, 1, p["num_key_value_heads"],
                      self.info.max_model_len, p["head_dim"])
        with jax.default_device(device):
            self.weights = {name: jnp.asarray(a, jnp.bfloat16 if a.ndim > 1 else jnp.float32)
                            for name, a in loaded.bind_weights().items()}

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


def from_hf_bundle(loaded_hf: LoadedHFModel, **kwargs) -> _TpuEngine:
    opts = adapter_options(loaded_hf, "tpu_pallas", kwargs)
    device = _device()
    checks = BackendChecks("tpu_pallas", "TPU")
    with checks.require("cannot load TPU decoder", "full attention and RoPE, bias-free SiLU, BF16 or affine Q4",
                        "Use cpu_sme for other layouts."):
        return _TpuEngine(loaded_hf, device, **opts)


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096, served_model_name=None,
                        tokenizer=None, **kwargs):
    _device()
    return load_hf_model(model_path, backend="tpu_pallas", quant=quant, max_model_len=max_model_len,
                         served_model_name=served_model_name, tokenizer=tokenizer,
                         instantiate_engine=True, strict_backend=False, **kwargs)
