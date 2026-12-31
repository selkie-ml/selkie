"""Single-sequence serving with a fresh native Metal 4 lease per request."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

from selkie.serve.engine import BackendUnavailableError, LogitsEngine
from selkie.serve.tokenizer import load_tokenizer


class _MetalEngine(LogitsEngine):
    def __init__(self, tokenizer, model_path, native, **options):
        super().__init__(tokenizer, model_path, backend="metal4", **options)
        self._native = native

    def _logits(self, prompt_ids, cancel_event):
        if cancel_event.is_set():
            return
        native = self._native
        episode = native.open_episode(max_len=self.info.max_model_len)
        try:
            # Native prefill concatenates every captured row. Only the final
            # eight-token bucket needs to cross to the host for sampling.
            for start in range(0, len(prompt_ids), 8):
                if cancel_event.is_set():
                    return
                result = native.prefill(episode, prompt_ids[start:start + 8], init_mtp=False,
                                        capture_logits=start + 8 >= len(prompt_ids))
            while not cancel_event.is_set():
                token = yield result.logits[0, -1]
                if cancel_event.is_set():
                    break
                result = native.step_ar(episode, token, capture_logits=True)
        finally:
            episode.close()

    def close(self):
        # The native engine owns immutable weights and compiled programs.
        self._native = None


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096,
                        served_model_name=None, tokenizer=None):
    """Load indexed Qwen4 weights and use the native autoregressive path."""
    codec = {"auto": "q4_g64", "q4": "q4_g64"}.get(quant, quant)
    if codec not in ("bf16", "q4_g64"):
        raise BackendUnavailableError("Metal 4 supports auto, bf16, q4 or q4_g64")
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise BackendUnavailableError(
            "Metal 4 requires Apple Silicon (darwin/arm64), macOS 26+ and the Xcode SDK")
    try:
        from .build_ext import load_metal4_ext
        from .qwen4_plan import Qwen4NativeMetal4Engine, load_qwen4_native_weights

        directory = Path(model_path)
        raw = json.loads((directory / "config.json").read_text())
        config = raw.get("text_config", raw)
        family = config.get("model_type", raw.get("model_type"))
        if family and not family.startswith("qwen4"):
            raise ValueError(f"unsupported model type {family}")
        if not (directory / "model.safetensors.index.json").is_file():
            raise ValueError("missing model.safetensors.index.json")
        limit = min(4096, config.get("max_len", 4096), config.get("max_position_embeddings", 4096))
        if not 1 <= max_model_len <= limit:
            raise ValueError(f"max_model_len must be between 1 and {limit}")
        ext = load_metal4_ext()
        if not ext.device_info()["supports_metal4"] or ext.is_quarantined():
            raise RuntimeError("Metal 4 device unavailable or quarantined")
        if tokenizer is None:
            tokenizer = load_tokenizer(directory)
        weights = load_qwen4_native_weights(directory, ext=ext, codec=codec)
        if tokenizer.vocab_size > weights.config.vocab:
            raise ValueError("tokenizer vocabulary exceeds the checkpoint embeddings")
        native = Qwen4NativeMetal4Engine(weights, ext=ext)
        return _MetalEngine(tokenizer, model_path, native, quant=codec,
                            max_model_len=max_model_len, served_model_name=served_model_name)
    except Exception as exc:
        raise BackendUnavailableError(
            f"Cannot load Metal 4 model (requires the native Metal 4 extension built with Xcode "
            f"on macOS 26+ and indexed local Qwen4 weights): {exc}"
        ) from exc
