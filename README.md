<p align="center">
  <img src="https://selkie-ml.org/assets/monograph-banner.png" alt="Selkie — Compile & serve models across Metal 4, CUDA, ROCm, and TPU" width="840">
</p>

**Selkie compiles model graphs to native accelerator kernels so they run fast across platforms.**

<p align="center">
  <img src="https://selkie-ml.org/assets/charts/bench_inferencex_pareto.png" alt="AMD MI300X · 4-bit Qwen3-8B Pareto Frontier (Selkie vs SGLang vs vLLM)" width="840">
</p>

**Serve open-weight models locally.** Selkie’s OpenAI-compatible server runs on Apple Silicon, AMD MI300X, NVIDIA GPUs, Google TPU v6e and host CPUs. Serve directly from a Hugging Face repo ID, local checkpoint directory or standalone `.gguf` file — with zero PyTorch, zero MLX and zero `huggingface_hub` dependency.

**Plan training and verify kernels.** Compare memory use, checkpointing and sharding across hardware targets. Check generated kernels against numerical references and extend the compiler with custom models and operations.

### New in [v0.5.1](https://github.com/selkie-ml/selkie/blob/main/CHANGELOG.md#051---2027-01-02)

- **Cross-backend `B=4` throughput gains:** Unified `BatchRegimeSolver` lifts `B=4` decode by `+9.9%–16.2%` on MI300X, `+8.8%` on B300 MIG (`2,264 tok/s` at `B=64`), and `+12.4%` on M5 Ultra with FP16 overflow NaN fixes.
- **Faster Metal 4 warm TTFT & GGUF quant expansion:** Pooled episode slots with verified HWM wipes cut warm TTFT by `1.54×–2.79×`, alongside native GGUF `Q4_1`/`Q5_*` on Metal 4 & CUDA and 32K Metal 4 context.
- **Server hardening, model compatibility & slimmer wheels:** Opt-in `--cors-origin` (default off), broader Hugging Face/GGUF/chat-template compatibility, and slimmer PyPI wheels — see the [full v0.5.1 changelog](https://github.com/selkie-ml/selkie/blob/main/CHANGELOG.md#051---2027-01-02).

### Runtime and benchmarks

- **No PyTorch or MLX runtime dependency.** CoreIR compiles an 80-layer graph in 0.74–0.92 ms and loads a precompiled `.selkie_ir` artifact in 0.42 ms.
- **Model support.** CoreIR and native C++ Multi-CPU (`+85%` `B=1` decode) cover 18+ Hugging Face families and 16 quantization formats. Native GPU/TPU serving covers Llama, Qwen2/3/4, Qwen3-MoE, DeepSeek-V2 (absorbed MLA), Gemma-3, Codestral-Mamba (Mamba-2 SSD), Mistral (`.gguf`), GPT-OSS (`mxfp4_g32`), and Inkling-2-Mini.
- **[Measured decode throughput](https://selkie-ml.org/benchmarks.html)** at `B=64` reaches 4,626 tok/s on MI300X (Llama-3-8B Q4; 865 tok/s at `B=4`), 2,433 on M5 Ultra (Qwen3-8B 4-bit; 205 tok/s at `B=4` on Mistral-Small-3.1-24B GGUF) and 2,264 on B300 MIG (Qwen3-30B-A3B AWQ). TPU v6e reaches 8,597 tok/s (`S=1024`) and 4,656 tok/s (`S=4096`, `int4+fwht`) on Llama-3-8B.
- **Hardware calibration** spans five backends. Local learning with `--learn` or `selkie tune` stays off by default.

## Quickstart for OpenAI-compatible inference

### 01 · Install

Use Python 3.11 or newer and choose one of these commands.

```sh
uv pip install selkie-ml
# or
pip install selkie-ml
```

The core package requires NumPy 1.26 or newer. Metal, CUDA and ROCm use native system libraries. Optional dependencies are available through `selkie-ml[tpu]` and `selkie-ml[dev]`.

### 02 · Serve or Run

Run a one-shot prompt or start the OpenAI-compatible server with a Hugging Face repo ID, a local checkpoint directory, or a standalone `.gguf` file. The server supports streaming at `/v1/chat/completions` and `/v1/completions`, model discovery at `/v1/models` and health checks at `/health`.

```sh
selkie run /path/to/model-or-file.gguf --prompt "Explain ping-pong GEMM."
# or start the OpenAI-compatible HTTP server
selkie serve /path/to/model --port 8000
```

In a second terminal, send a streaming request.

```sh
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"default","messages":[{"role":"user","content":"Explain ping-pong GEMM."}],"stream":true}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
resp = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "When does fusion hurt occupancy?"}],
)
print(resp.choices[0].message.content)
```

### From source (optional)

For an editable install, clone the repository and install from the checkout.

```sh
git clone https://github.com/selkie-ml/selkie.git && cd selkie && \
  uv sync && uv pip install -e .
```

You can use `python3 -B -m selkie` in place of `selkie` from the checkout.

## Native Compilation, Fusion & Verification

Selkie generates kernels for Metal 4/NAX, CUDA, ROCm/HIP and TPU Pallas. On Apple Silicon, it can schedule work across the GPU, CPU and Neural Engines together.

The compiler weighs the cost of moving data against the cost of recomputing it. It fuses compatible operations and tracks which byte ranges each kernel reads and writes so it can remove unnecessary synchronization. You can simulate a model before downloading its weights and use fault-guided numerical tests to isolate kernel errors.

## Verified Silicon Benchmarks

<p align="center">
  <img src="https://selkie-ml.org/assets/charts/bench_m5_ultra.png" alt="Apple M5 Ultra single-stream bandwidth saturation and whole-SoC unison benchmarks" width="840">
</p>

<p align="center">
  <img src="https://selkie-ml.org/assets/charts/bench_multiplatform_kernels.png" alt="Cross-silicon kernel, quantization, and automatic fusion gains on AMD MI300X, NVIDIA B300 MIG, and Ada L4" width="840">
</p>

See the [benchmark data](https://github.com/selkie-ml/selkie/blob/main/site/data/benchmarks.json), [interactive comparisons](https://selkie-ml.org/benchmarks.html) and [hardware notes](https://github.com/selkie-ml/selkie/blob/main/docs/HARDWARE_NOTES.md) for hardware, precision and workload details.

## Plugins (`selkie.plugins`)

Use a `pyproject.toml` entry point to extend Selkie without changing the built-in catalog.

```toml
[project.entry-points."selkie.plugins"]
example = "example_plugin:register"
```

Each hook receives an immutable `ModelRegistry` and returns a new one. The registry rejects duplicate names.

```python
from selkie.models.llama import decoder_fixture

def register(registry):
    return (
        registry
        .register_model("small_demo", lambda **kw: decoder_fixture(layers=3, **kw))
        .register_cost_profile("demo", (("launch_us", 2.0),))
    )
```

Load plugins explicitly to query models, cost tables, kernel emitters and CUDA certificate hooks.

```python
from selkie.models import build_model_spec
from selkie.registry import load_entry_point_plugins

registry = load_entry_point_plugins()
graph = build_model_spec("small_demo", registry=registry)
costs = registry.get_cost_profile("demo")
```

## Contributing

See [CONTRIBUTING.md](https://github.com/selkie-ml/selkie/blob/main/CONTRIBUTING.md) and [CLA.md](https://github.com/selkie-ml/selkie/blob/main/CLA.md). Copyright 2026–2027 Solomon Matthews. Selkie is licensed under the [Apache License, Version 2.0](https://github.com/selkie-ml/selkie/blob/main/LICENSE), which permits commercial use, modification, and distribution under its terms. To discuss alternative licensing arrangements, hardware partnerships, or general inquiries, contact [hello@selkie-ml.org](mailto:hello@selkie-ml.org).
