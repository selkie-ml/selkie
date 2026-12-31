"""Single-sequence serving on the native gfx942 transformer kernels."""

from __future__ import annotations

import json
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from selkie.serve.engine import BackendUnavailableError, LogitsEngine
from selkie.serve.tokenizer import load_tokenizer


def _checkpoint_shape(directory, max_model_len):
    from .real_model import MODELS

    path = directory / "config.json"
    config = json.loads(path.read_text()) if path.is_file() else {}
    matches = []
    for name, shape in MODELS.items():
        family = "qwen3_moe" if shape.experts else "qwen3" if shape.qk_norm else "llama"
        architecture = {"llama": "Llama", "qwen3": "Qwen3", "qwen3_moe": "Qwen3Moe"}[family]
        if config.get("architectures") and architecture + "ForCausalLM" not in config["architectures"]:
            continue
        fields = {
            "model_type": family,
            "num_hidden_layers": shape.layers,
            "hidden_size": shape.d,
            "num_attention_heads": shape.heads,
            "num_key_value_heads": shape.kv,
            "head_dim": shape.hd,
            "vocab_size": shape.vocab,
            "moe_intermediate_size" if shape.experts else "intermediate_size": shape.f,
            "num_experts": shape.experts,
            "num_experts_per_tok": shape.top,
            "rms_norm_eps": shape.eps,
            "rope_theta": shape.theta,
        }
        if any(config.get(key, value) != value for key, value in fields.items()):
            continue
        if directory.name in (name, shape.folder) or config.get("architectures") or fields.keys() & config.keys():
            matches.append(shape)
    if len(matches) != 1 or config.get("rope_scaling") or config.get("use_sliding_window"):
        raise ValueError(f"expected an unscaled BF16 checkpoint for one of {', '.join(MODELS)}")
    # The prefill grid uses one y block per prompt token.
    limit = min(65535, config.get("max_position_embeddings", 40960 if matches[0].qk_norm else 8192))
    if not 1 <= max_model_len <= limit:
        raise ValueError(f"max_model_len must be between 1 and {limit}")
    return matches[0]


class _HipEngine(LogitsEngine):
    def __init__(self, tokenizer, model_path, driver, weights, resources, **options):
        super().__init__(tokenizer, model_path, backend="rocm_hip", **options)
        self._driver = driver
        self._weights = weights
        self._resources = resources.pop_all()

    def _logits(self, prompt_ids, cancel_event):
        from .real_model import Session, _storage

        if cancel_event.is_set():
            return
        driver = self._driver
        with _storage(driver, {}) as (alloc, capture):
            # Session sizes KV and scratch from its constructor prefix plus a
            # fixed benchmark tail. Reserve the context before setting active rows.
            session = Session(driver, alloc, self._weights, 1, self.info.max_model_len)
            session.prefix = len(prompt_ids)
            session.begin(np.asarray([prompt_ids], dtype=np.int32))
            session.forward(True)
            graph = None
            while not cancel_event.is_set():
                logits = driver.download(session.logits, self._weights.shape.vocab)
                if cancel_event.is_set():
                    break
                token = yield logits
                if cancel_event.is_set():
                    break
                # The kernel advances the position and writes its greedy choice.
                # Replace that choice with the sampler's token before replay.
                driver.write(session.tokens, np.array([token], dtype=np.int32))
                if graph is None:
                    graph = capture(lambda: session.forward(False))
                graph.replay()

    def close(self):
        self._resources.close()


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096,
                        served_model_name=None, tokenizer=None):
    """Load BF16 safetensors once, optionally packing projections to group-64 Q4."""
    codec = {"auto": "bf16", "q4": "q4_g64"}.get(quant, quant)
    if codec not in ("bf16", "q4_g64"):
        raise BackendUnavailableError("ROCm HIP supports auto, bf16, q4 or q4_g64")
    if sys.platform != "linux":
        raise BackendUnavailableError("ROCm HIP requires Linux, a gfx942 GPU and /usr/bin/hipcc")
    try:
        from .real_model import LiveHipGraphDriver, SafetensorsShardReader, Weights, _storage

        directory = Path(model_path)
        if not directory.is_dir():
            raise ValueError("expected a local BF16 safetensors model directory")
        shape = _checkpoint_shape(directory, max_model_len)
        with ExitStack() as resources:
            with SafetensorsShardReader(directory) as reader:
                if tokenizer is None:
                    tokenizer = load_tokenizer(directory)
                if tokenizer.vocab_size > shape.vocab:
                    raise ValueError("tokenizer vocabulary exceeds the checkpoint embeddings")
                driver = resources.enter_context(LiveHipGraphDriver())
                arch = driver.info()["gcnArchName"]
                if arch.split(":")[0] != "gfx942":
                    raise ValueError(f"expected gfx942, found {arch}")
                receipt = {}
                alloc, _ = resources.enter_context(_storage(driver, receipt))
                weights = Weights(driver, alloc, reader, shape, codec, 0, receipt)
            return _HipEngine(tokenizer, model_path, driver, weights, resources,
                              quant=codec, max_model_len=max_model_len,
                              served_model_name=served_model_name)
    except Exception as exc:
        raise BackendUnavailableError(
            f"Cannot load ROCm HIP model (requires gfx942, /usr/bin/hipcc and local BF16 weights): {exc}"
        ) from exc
