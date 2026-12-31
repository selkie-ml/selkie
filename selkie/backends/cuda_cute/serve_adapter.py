"""Local dense Hugging Face decoders for CUDA. No device imports at discovery."""
from __future__ import annotations

from contextlib import closing
from contextvars import ContextVar
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

from selkie.serve.engine import BackendChecks, LogitsEngine


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate checkpoint JSON key")
    return obj


@dataclass(frozen=True)
class _Decoder:
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    theta: float
    scaling: float | tuple
    shapes: dict


def _layout(config):
    kind = config["model_type"]
    architectures = {"llama": "LlamaForCausalLM", "qwen2": "Qwen2ForCausalLM",
                     "qwen3": "Qwen3ForCausalLM"}
    if kind not in architectures or (
        config.get("architectures") and config["architectures"] != [architectures[kind]]
    ):
        raise ValueError("expected a dense Llama, Qwen2 or Qwen3 causal LM")
    if (config.get("quantization_config") or config.get("quantization")
            or config.get("hidden_act", "silu") != "silu"
            or config.get("use_sliding_window", bool(config.get("sliding_window")))
            or any(t != "full_attention" for t in config.get("layer_types") or ())
            or config.get("partial_rotary_factor", 1) != 1):
        raise ValueError("expected floating-point SiLU weights with full attention and full RoPE")
    layers, width, vocab, ffn, heads = (config[key] for key in (
        "num_hidden_layers", "hidden_size", "vocab_size", "intermediate_size", "num_attention_heads"
    ))
    kv = config.get("num_key_value_heads", heads)
    dim = config.get("head_dim", width // heads)
    if (any(type(n) is not int or n <= 0 for n in (layers, width, vocab, ffn, heads, kv, dim))
            or heads % kv or dim % 2 or (not config.get("head_dim") and width % heads)):
        raise ValueError("invalid decoder dimensions or grouped attention layout")
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    theta = float(rope.get("rope_theta", config.get("rope_theta", 10000.0)))
    eps = float(config["rms_norm_eps"])
    scaling = 1.0
    mode = rope.get("rope_type", rope.get("type", "default"))
    if mode == "llama3":
        scaling = tuple(float(rope[key]) for key in (
            "factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"
        ))
        if scaling[1] >= scaling[2] or not all(math.isfinite(x) and x > 0 for x in scaling):
            raise ValueError("invalid Llama 3 RoPE scaling")
    elif mode != "default":
        raise ValueError(f"unsupported RoPE scaling {mode!r}")
    if not all(math.isfinite(x) and x > 0 for x in (theta, eps)) or rope.get("partial_rotary_factor", 1) != 1:
        raise ValueError("invalid RMS normalization or unsupported rotary dimensions")

    shapes = {"model.embed_tokens.weight": (vocab, width), "model.norm.weight": (width,)}
    if not config.get("tie_word_embeddings", False):
        shapes["lm_head.weight"] = (vocab, width)
    for i in range(layers):
        prefix = f"model.layers.{i}."
        shapes[prefix + "input_layernorm.weight"] = (width,)
        shapes[prefix + "post_attention_layernorm.weight"] = (width,)
        for proj, n in (("q", heads), ("k", kv), ("v", kv)):
            key = prefix + f"self_attn.{proj}_proj."
            shapes[key + "weight"] = (n * dim, width)
            if kind == "qwen2" or config.get("attention_bias"):
                shapes[key + "bias"] = (n * dim,)
        if kind == "qwen3":
            shapes[prefix + "self_attn.q_norm.weight"] = (dim,)
            shapes[prefix + "self_attn.k_norm.weight"] = (dim,)
        shapes[prefix + "self_attn.o_proj.weight"] = (width, heads * dim)
        if config.get("attention_bias") and kind != "qwen2":
            shapes[prefix + "self_attn.o_proj.bias"] = (width,)
        for proj, shape in (("gate", (ffn, width)), ("up", (ffn, width)), ("down", (width, ffn))):
            key = prefix + f"mlp.{proj}_proj."
            shapes[key + "weight"] = shape
            if config.get("mlp_bias"):
                shapes[key + "bias"] = (shape[0],)
    return _Decoder(layers, heads, kv, dim, eps, theta, scaling, shapes)


def _weights(torch, path, shapes, dtype, device):
    """Validate the shard index and stream one dense tensor at a time."""
    index = path / "model.safetensors.index.json"
    if index.exists():
        files = json.loads(index.read_bytes(), object_pairs_hook=_unique)["weight_map"]
        if set(files) != shapes.keys():
            raise ValueError("weight index does not match config.json and the expected dense layout")
        shards = sorted(set(files.values()))
    else:
        files = None
        shards = [p.name for p in path.glob("*.safetensors")]
        if len(shards) != 1:
            raise ValueError("provide a single .safetensors file or model.safetensors.index.json")
    weights = {}
    types = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    for name in shards:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("invalid safetensors shard name")
        shard = path / name
        with shard.open("rb") as f:
            length = shard.stat().st_size
            size = int.from_bytes(f.read(8), "little")
            if not 2 <= size <= min(100_000_000, length - 8):
                raise ValueError(f"invalid safetensors header length in {name}")
            header = json.loads(f.read(size), object_pairs_hook=_unique)
            header.pop("__metadata__", None)
            entries = sorted(header.items(), key=lambda item: item[1]["data_offsets"])
            offset = 0
            for key, info in entries:
                start, end = info["data_offsets"]
                src = types.get(info["dtype"])
                if (key not in shapes or key in weights or tuple(info["shape"]) != shapes[key]
                        or (files is not None and files[key] != name) or src is None
                        or type(start) is not int or type(end) is not int or start != offset
                        or end - start != src.itemsize * math.prod(shapes[key]) or end + size + 8 > length):
                    raise ValueError(f"unsupported or invalid safetensors entry {key} in {name}")
                data = bytearray(end - start)
                if f.readinto(data) != len(data):
                    raise ValueError(f"truncated {key} in {name}")
                weights[key] = torch.frombuffer(data, dtype=src).reshape(shapes[key]).to(device, dtype)
                del data
                offset = end
            if f.read(1):
                raise ValueError(f"unexpected trailing data in {name}")
    missing = shapes.keys() - weights.keys()
    if missing:
        raise ValueError(f"checkpoint is missing {min(missing)}")
    weights.setdefault("lm_head.weight", weights["model.embed_tokens.weight"])
    return weights


def _prefill_sdpa(torch, query, keys, values, end: int):
    """Causal square attention with the first two output axes in query head order."""
    heads, length, dim = query.shape
    kv_heads = keys.shape[0]
    if kv_heads <= 0 or heads <= 0 or heads % kv_heads:
        raise ValueError("query heads must be a positive multiple of KV heads")
    if end != length or end > keys.shape[1] or keys.shape != values.shape or keys.shape[2] != dim:
        raise ValueError("prefill requires a matching KV cache and end equal to query length")

    ops = torch.nn.functional
    groups = heads // kv_heads
    k, v = keys[:, :end], values[:, :end]
    if groups == 1:
        return ops.scaled_dot_product_attention(query[None], k[None], v[None], is_causal=True)

    attention = getattr(torch.nn, "attention", None)
    params_type = getattr(attention, "SDPAParams", None)
    sdpa_kernel = getattr(attention, "sdpa_kernel", None)
    flash = getattr(getattr(attention, "SDPBackend", None), "FLASH_ATTENTION", None)
    cuda = getattr(getattr(torch, "backends", None), "cuda", None)
    can_flash = getattr(cuda, "can_use_flash_attention", None)
    if callable(params_type) and callable(sdpa_kernel) and flash is not None and callable(can_flash):
        # Avoid a pybind argument error that would format CUDA tensors on 2.4.
        legacy = hasattr(params_type, "is_causal") and not hasattr(params_type, "enable_gqa")
        params = None
        if not legacy:
            q4, k4, v4 = query[None], k[None], v[None]
            try:
                params = params_type(q4, k4, v4, None, 0.0, True, True)
            except TypeError:  # Six-argument constructor without exposed fields.
                legacy = True
        if params is not None and can_flash(params, False):
            with sdpa_kernel(flash):
                return ops.scaled_dot_product_attention(q4, k4, v4, is_causal=True, enable_gqa=True)

        # Use KV heads as the batch and broadcast each across its query heads.
        q4 = query.unflatten(0, (kv_heads, groups))
        k4 = k[:, None].expand(-1, groups, -1, -1)
        v4 = v[:, None].expand(-1, groups, -1, -1)
        try:
            if legacy:
                params = params_type(q4, k4, v4, None, 0.0, True)
            else:
                params = params_type(q4, k4, v4, None, 0.0, True, False)
        except TypeError:
            params = None
        if params is not None and can_flash(params, False):
            with sdpa_kernel(flash):
                return ops.scaled_dot_product_attention(q4, k4, v4, is_causal=True)

    k_rep, v_rep = k.repeat_interleave(groups, 0), v.repeat_interleave(groups, 0)
    return ops.scaled_dot_product_attention(query[None], k_rep[None], v_rep[None], is_causal=True)


_generation = ContextVar("cuda_generation", default=None)


class _CudaEngine(LogitsEngine):
    def __init__(self, tokenizer, model_path, torch, decoder, weights, **options):
        super().__init__(tokenizer, model_path, backend="cuda_cute", **options)
        self._torch = torch
        self._decoder = decoder
        self._weights = weights
        self._rope_mode = os.getenv("SELKIE_CUDA_ROPE", "fused")
        self._bound_kv = os.getenv("SELKIE_CUDA_BOUND_KV", "1") != "0"

    def generate(self, request, cancel_event=None):
        # The parent resolves BOS/EOS and opens the episode on first next().
        # Never leave a binding installed across a yield to another request.
        with closing(super().generate(request, cancel_event)) as events:
            token = _generation.set((self, request.max_tokens))
            try:
                first = next(events, None)
            finally:
                _generation.reset(token)
            if first is not None:
                yield first
                yield from events

    def _forward(self, ids, start, cache, cancel_event):
        from .real_decode import _angles, rotate_append

        end = start + len(ids)
        if not 0 <= start < end <= cache.shape[-2]:
            raise ValueError("invalid KV cache range")
        if start > 0 and len(ids) != 1:
            raise ValueError("non-zero KV cache offset requires single-token decode (len(ids) == 1)")
        torch, cfg, weights = self._torch, self._decoder, self._weights
        ops = torch.nn.functional
        pos = torch.arange(start, end, device=cache.device)
        angles = (None if self._rope_mode == "baseline" else
                  _angles(pos, cfg.head_dim, cfg.theta, cfg.scaling))
        embed = weights["model.embed_tokens.weight"]
        if any(not 0 <= token < len(embed) for token in ids):
            raise ValueError("token outside the checkpoint vocabulary")
        x = embed[torch.tensor(ids, device=cache.device, dtype=torch.long)]

        def norm(x, name):
            xf = x.float()
            y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + cfg.eps)
            return y.to(x.dtype) * weights[name + ".weight"]

        def linear(x, name):
            return ops.linear(x, weights[name + ".weight"], weights.get(name + ".bias"))

        for i in range(cfg.layers):
            if cancel_event.is_set():
                return None
            layer = f"model.layers.{i}."
            attn = layer + "self_attn."
            y = norm(x, layer + "input_layernorm")
            q, k, v = (linear(y, attn + p + "_proj").view(len(ids), -1, cfg.head_dim)
                       for p in ("q", "k", "v"))
            if attn + "q_norm.weight" in weights:
                q, k = norm(q, attn + "q_norm"), norm(k, attn + "k_norm")
            keys, values = cache[i]
            q = rotate_append(q, k, v, keys, values, start, pos, cfg.theta, cfg.scaling,
                              angles, fused=self._rope_mode == "fused")
            query = q.transpose(0, 1)
            if start == 0:
                context = _prefill_sdpa(torch, query, keys, values, end)
            else:
                # Single-token decode sees the entire prefix.
                query = query.reshape(cfg.kv_heads, -1, 1, cfg.head_dim)
                context = ops.scaled_dot_product_attention(query, keys[:, None, :end], values[:, None, :end])
            y = context.flatten(0, 1).transpose(0, 1).reshape(len(ids), -1)
            x = x + linear(y, attn + "o_proj")
            y = norm(x, layer + "post_attention_layernorm")
            mlp = layer + "mlp."
            z = ops.silu(linear(y, mlp + "gate_proj")) * linear(y, mlp + "up_proj")
            x = x + linear(z, mlp + "down_proj")
        # Some checkpoints pad the LM head beyond the tokenizer vocabulary.
        logits = linear(norm(x[-1], "model.norm"), "lm_head")
        return logits[:self.info.vocab_size].float().cpu().numpy()

    def _logits(self, prompt_ids, cancel_event, max_new_tokens=None):
        if cancel_event.is_set():
            return
        capacity = self.info.max_model_len
        context = _generation.get()
        if max_new_tokens is None and context is not None and context[0] is self:
            max_new_tokens = context[1]
        if max_new_tokens is not None:
            limit = min(max_new_tokens, capacity - len(prompt_ids))
            if limit <= 0:
                return
            if self._bound_kv:
                capacity = min(capacity, len(prompt_ids) + limit)
        cfg = self._decoder
        embed = self._weights["model.embed_tokens.weight"]
        cache = embed.new_empty((cfg.layers, 2, cfg.kv_heads, capacity, cfg.head_dim))
        try:
            ids, start = prompt_ids, 0
            while not cancel_event.is_set():
                with self._torch.inference_mode():
                    logits = self._forward(ids, start, cache, cancel_event)
                if logits is None or cancel_event.is_set():
                    return
                start += len(ids)
                token = yield logits
                ids = [token]
        finally:
            cache.zero_()
            self._torch.cuda.current_stream(cache.device).synchronize()

    def close(self):
        self._weights.clear()


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096,
                        served_model_name=None, tokenizer=None):
    """Load immutable local weights once. Each generator owns a distinct KV cache."""
    checks = BackendChecks("cuda_cute", "CUDA")
    if quant not in ("auto", "bf16", "fp16"):
        raise checks.error(f"does not support --quant {quant}", "--quant auto, bf16 or fp16",
                           "Use --quant auto with a dense floating-point checkpoint.")
    install = "Run `uv pip install 'selkie-ml[cuda]'` and select a CUDA-enabled PyTorch wheel."
    with checks.require("cannot load PyTorch", "CUDA-enabled PyTorch (torch)", install):
        import torch

        if not torch.version.cuda:
            build = "ROCm" if getattr(torch.version, "hip", None) else "CPU-only"
            raise checks.error(f"unavailable with {build} PyTorch", "a CUDA-enabled PyTorch build", install)
    checks.detected += f", PyTorch CUDA {torch.version.cuda}"
    with checks.require("device unavailable", "an NVIDIA GPU with a working CUDA driver",
                        "Run `nvidia-smi` and check the NVIDIA driver and GPU access in Linux or WSL2."):
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() returned False")
    path = Path(model_path)
    config = checks.config(path, object_pairs_hook=_unique)
    with checks.require(
        f"cannot use config.json with model_type={config.get('model_type')!r}, "
        f"architectures={config.get('architectures')!r}",
        "a dense floating-point llama, qwen2 or qwen3 checkpoint with SiLU, full attention and full RoPE",
        "Select a supported dense causal LM without quantization or sliding-window attention.",
    ):
        decoder = _layout(config)
        checks.model_len(max_model_len, config.get("max_position_embeddings"))
    if quant != "fp16":
        with checks.require("cannot use BF16", "a GPU with BF16 support", "Use --quant fp16."):
            bf16 = torch.cuda.is_bf16_supported()
            if quant == "bf16" and not bf16:
                raise ValueError("GPU does not support BF16")
            quant = "bf16" if bf16 else "fp16"
    if tokenizer is None:
        tokenizer = checks.tokenizer(path)
    checks.vocabulary(tokenizer, config["vocab_size"])
    with checks.require(f"cannot load weights from {path}",
                        "one .safetensors file or model.safetensors.index.json and all listed shards",
                        "Check the shard names, tensor shapes and floating-point weights against config.json."):
        dtype = torch.bfloat16 if quant == "bf16" else torch.float16
        weights = _weights(torch, path, decoder.shapes, dtype, "cuda")
        return _CudaEngine(tokenizer, model_path, torch, decoder, weights, quant=quant,
                           max_model_len=max_model_len, served_model_name=served_model_name)
