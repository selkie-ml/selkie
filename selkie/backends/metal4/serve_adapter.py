"""Single-sequence serving with a fresh native Metal 4 lease per request."""

from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path

from selkie.serve.engine import BackendChecks, LogitsEngine


def _host():
    host = f"{platform.system()} {platform.machine()}"
    if sys.platform == "darwin" and (version := platform.mac_ver()[0]):
        host += f", macOS {version}"
    return host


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


class _HFQ4MetalEngine(_MetalEngine):
    def _greedy_stream(self, prompt_ids, *, max_tokens, stop_token_ids, cancel_event):
        with self._native.open_episode(max_batch=1, max_len=self.info.max_model_len) as episode:
            first = episode.prefill(prompt_ids, valid_vocab_size=self.info.vocab_size, cancel_event=cancel_event)
            if first is None or cancel_event.is_set():
                return
            token = int(first.argmax[0])
            if not 0 <= token < self.info.vocab_size:
                raise ValueError("invalid prefill prediction or nonfinite logits")
            yield token
            remaining = max_tokens - 1
            while remaining and token not in stop_token_ids and not cancel_event.is_set():
                # LogitsEngine already merged tokenizer EOS according to ignore_eos.
                result = episode.step_decode_burst(token, k=min(8, remaining), max_new_tokens=remaining,
                                                   valid_vocab_size=self.info.vocab_size,
                                                   stop_token_ids=stop_token_ids, ignore_eos=True)
                if result.status != "ok":
                    raise ValueError("nonfinite burst logits")
                if not result.produced_counts[0]:
                    return
                for token in result.token_ids:
                    if cancel_event.is_set():
                        return
                    yield token
                    remaining -= 1

    def _logits(self, prompt_ids, cancel_event):
        if cancel_event.is_set():
            return
        native = self._native
        episode = native.open_episode(max_batch=1, max_len=self.info.max_model_len)
        try:
            result = episode.prefill(prompt_ids, capture_logits=True, cancel_event=cancel_event)
            if result is None:
                return
            while not cancel_event.is_set():
                token = yield result.logits[0]
                if cancel_event.is_set():
                    break
                result = episode.step_ar(token, capture_logits=True)
        finally:
            episode.close()


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096,
                        served_model_name=None, tokenizer=None):
    """Serve native affine Q4 checkpoints or indexed Qwen4 weights."""
    checks = BackendChecks("metal4", "Metal 4", _host())
    codec = {"auto": "q4_g64", "q4": "q4_g64"}.get(quant, quant)
    if codec not in ("bf16", "q4_g64"):
        raise checks.error(f"does not support --quant {quant}", "--quant auto, bf16, q4 or q4_g64",
                           "Use --quant auto for Q4 or --quant bf16.")
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise checks.error(
            "requires Apple Silicon", "macOS 26+ on Apple Silicon (darwin/arm64) with Xcode",
            "Use --backend cuda_cute on NVIDIA Linux, --backend rocm_hip on AMD MI300X Linux, "
            "or `selkie serve demo --backend echo` for CPU testing.")
    directory = Path(model_path)
    raw = checks.config(directory)
    from .hf_q4_engine import is_hf_q4_checkpoint

    with checks.require("cannot read the model layout in config.json", "a qwen4* or affine Q4 checkpoint",
                        "Use a Qwen4 or affine 4-bit (group size 64) Qwen3/MoE/Qwen2/Llama checkpoint."):
        config = raw.get("text_config", raw)
        family = config.get("model_type", raw.get("model_type"))
        hf_q4 = is_hf_q4_checkpoint(raw)
        if hf_q4 and codec != "q4_g64":
            raise checks.error(
                f"does not support --quant {quant} for affine Q4 checkpoints",
                "--quant auto, q4 or q4_g64",
                "Use --quant auto or --quant q4 for affine 4-bit checkpoints.")
        if not hf_q4 and (not isinstance(family, str) or not family.startswith("qwen4")):
            raise checks.error(
                f"found model_type={family!r} in config.json", "a qwen4* checkpoint",
                "Select a Qwen4 model directory or an affine 4-bit (group size 64) Qwen3/Qwen2/Llama checkpoint.")
        limit = min(4096, config.get("max_position_embeddings", 4096))
        if not hf_q4:
            limit = min(limit, config.get("max_len", 4096))
        checks.model_len(max_model_len, limit)
    install = "Run `uv pip install 'selkie-ml[metal]'`."
    if not hf_q4:
        index = directory / "model.safetensors.index.json"
        if not index.is_file():
            raise checks.error(f"cannot find {index}", index.name,
                               "Restore the Qwen4 safetensors index and all matching text shards.")
        with checks.require("cannot find MLX", "mlx", install):
            if importlib.util.find_spec("mlx") is None:
                raise ModuleNotFoundError("Missing mlx")
    with checks.require("extension unavailable", "a working Metal 4 device and native extension",
                        "Use macOS 26+ with Metal 4 and run `xcode-select --install`. "
                        "For shader version errors, run `export SELKIE_METAL_LANG_VERSION=4.0` and retry."):
        from .build_ext import load_metal4_ext

        ext = load_metal4_ext()
        if not ext.device_info()["supports_metal4"]:
            raise RuntimeError("Device does not support Metal 4")
        if ext.is_quarantined():
            raise RuntimeError("Metal 4 device is quarantined")
    if tokenizer is None:
        tokenizer = checks.tokenizer(directory)
    if hf_q4:
        with checks.require(f"cannot load affine Q4 weights from {directory}",
                            "safetensors weights matching config.json",
                            "Check that all checkpoint safetensors shards are present and intact."):
            from .hf_q4_engine import HFQ4Metal4Engine, load_hf_q4_weights

            weights = load_hf_q4_weights(directory, ext=ext)
            checks.vocabulary(tokenizer, weights.config.vocab_size)
            native = HFQ4Metal4Engine(weights, ext=ext, max_batch=1, max_seq_len=max_model_len)
            return _HFQ4MetalEngine(tokenizer, model_path, native, quant=codec,
                                    max_model_len=max_model_len, served_model_name=served_model_name)
    # The weight reader otherwise treats a broken MLX install as a NumPy fallback.
    with checks.require("cannot load MLX", "mlx.core", install):
        from ..metal_common.optional_sdk import require_mlx

        require_mlx()
    with checks.require(f"cannot load Qwen4 weights from {directory}",
                        "model.safetensors.index.json and matching safetensors shards",
                        "Check that all Qwen4 text shards listed in the index are present and intact."):
        from .qwen4_plan import Qwen4NativeMetal4Engine, load_qwen4_native_weights

        weights = load_qwen4_native_weights(directory, ext=ext, codec=codec)
        checks.vocabulary(tokenizer, weights.config.vocab)
        native = Qwen4NativeMetal4Engine(weights, ext=ext)
        return _MetalEngine(tokenizer, model_path, native, quant=codec,
                            max_model_len=max_model_len, served_model_name=served_model_name)
