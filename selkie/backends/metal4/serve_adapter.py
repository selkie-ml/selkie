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


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096,
                        served_model_name=None, tokenizer=None):
    """Load indexed Qwen4 weights and use the native autoregressive path."""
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
    with checks.require("cannot read the model layout in config.json", "a qwen4* checkpoint",
                        "Use a Qwen4 checkpoint with a valid text configuration."):
        config = raw.get("text_config", raw)
        family = config.get("model_type", raw.get("model_type"))
        if not isinstance(family, str) or not family.startswith("qwen4"):
            raise checks.error(f"found model_type={family!r} in config.json", "a qwen4* checkpoint",
                               "Select a Qwen4 model directory.")
        limit = min(4096, config.get("max_len", 4096), config.get("max_position_embeddings", 4096))
        checks.model_len(max_model_len, limit)
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        raise checks.error(f"cannot find {index}", index.name,
                           "Restore the Qwen4 safetensors index and all matching text shards.")
    install = "Run `uv pip install 'selkie-ml[metal]'`."
    with checks.require("cannot find MLX", "mlx", install):
        if importlib.util.find_spec("mlx") is None:
            raise ModuleNotFoundError("Missing mlx")
    with checks.require("extension unavailable", "a working Metal 4 device and native extension",
                        "Use macOS 26+ with Metal 4 and run `xcode-select --install`. "
                        "For shader version errors, run `export SELKIE_METAL_LANG_VERSION=4.0` and retry."):
        from .build_ext import load_metal4_ext
        from .qwen4_plan import Qwen4NativeMetal4Engine, load_qwen4_native_weights

        ext = load_metal4_ext()
        if not ext.device_info()["supports_metal4"]:
            raise RuntimeError("Device does not support Metal 4")
        if ext.is_quarantined():
            raise RuntimeError("Metal 4 device is quarantined")
    if tokenizer is None:
        tokenizer = checks.tokenizer(directory)
    # The weight reader otherwise treats a broken MLX install as a NumPy fallback.
    with checks.require("cannot load MLX", "mlx.core", install):
        importlib.import_module("mlx.core")
    with checks.require(f"cannot load Qwen4 weights from {directory}",
                        "model.safetensors.index.json and matching safetensors shards",
                        "Check that all Qwen4 text shards listed in the index are present and intact."):
        weights = load_qwen4_native_weights(directory, ext=ext, codec=codec)
        checks.vocabulary(tokenizer, weights.config.vocab)
        native = Qwen4NativeMetal4Engine(weights, ext=ext)
        return _MetalEngine(tokenizer, model_path, native, quant=codec,
                            max_model_len=max_model_len, served_model_name=served_model_name)
