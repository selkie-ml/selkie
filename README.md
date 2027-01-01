<p align="center">
  <img src="site/assets/monograph-banner.png" alt="Selkie — Compile & serve models across Metal 4, CUDA, ROCm, and TPU" width="840">
</p>

**Selkie compiles model graphs to native accelerator kernels so they run fast across platforms.**

<p align="center">
  <img src="site/assets/charts/bench_inferencex_pareto.png" alt="AMD MI300X · 4-bit Qwen3-8B Pareto Frontier (Selkie vs SGLang vs vLLM)" width="840">
</p>

**Serve open-weight models locally.** Selkie’s OpenAI-compatible server runs on Apple Silicon, AMD MI300X and NVIDIA GPUs. The native Metal 4, HIP and CUDA serving paths run without PyTorch.

**Plan training and verify kernels.** Compare memory use, checkpointing and sharding across hardware targets. Check generated kernels against numerical references and extend the compiler with custom models and operations.

### New in [v0.4.1](CHANGELOG.md#041)

- **Native Windows support.** NTFS-safe caching and weight streaming, AVX-512 and AMX builds, and native CUDA DLL loading. The CPU runtime was verified on Windows Server 2022 with Intel Sapphire Rapids.
- **Qwen4-35B-A3B on Apple Silicon.** Metal 4 combines 4-bit `q4_g64` weights with exact BF16 Per-Layer Embeddings (PLE). Multi-Token Prediction (MTP) reached 306.4 tok/s at `B=1` on M5 Ultra and matched greedy decoding token for token.

### Runtime and benchmarks

- **No PyTorch or MLX runtime dependency.** CoreIR compiles an 80-layer graph in 0.74–0.92 ms and loads a precompiled `.selkie_ir` artifact in 0.42 ms.
- **Model support.** CoreIR and portable Multi-CPU execution cover 18 Hugging Face families and 16 quantization formats. Fast native GPU serving covers Llama, Qwen2, Qwen3, Qwen3-MoE and Qwen4-35B-A3B (PLE).
- **[Measured decode throughput](https://selkie-ml.org/benchmarks.html)** at `B=64` reaches 4,382 tok/s on MI300X (Llama-3-8B Q4), 2,449 on M5 Ultra (Qwen3-8B 4-bit) and 2,244 on B300 MIG (Qwen3-8B AWQ). TPU v6e reaches 8,560 tok/s in the Llama-3-8B shape test at `S=1024`.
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

### 02 · Serve

Start the server with a local model directory. It supports streaming at `/v1/chat/completions` and `/v1/completions`, model discovery at `/v1/models` and health checks at `/health`.

```sh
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
  <img src="site/assets/charts/bench_m5_ultra.png" alt="Apple M5 Ultra single-stream bandwidth saturation and whole-SoC unison benchmarks" width="840">
</p>

<p align="center">
  <img src="site/assets/charts/bench_multiplatform_kernels.png" alt="Cross-silicon kernel, quantization, and automatic fusion gains on AMD MI300X, NVIDIA B300 MIG, and Ada L4" width="840">
</p>

See the [benchmark data](site/data/benchmarks.json), [interactive comparisons](https://selkie-ml.org/benchmarks.html) and [hardware notes](docs/HARDWARE_NOTES.md) for hardware, precision and workload details.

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

## Roadmap

From `v0.4` → `v0.5`, Selkie will preserve existing serving and planning workflows while extending direct CoreIR lowering to GPUs and TPUs. Planned work includes joint selection of code and data layouts, CPU and GPU address translation costs, dynamic sparsity and lossless self-speculation without retraining.

See [ROADMAP.md](ROADMAP.md) for the full plan or read it at [selkie-ml.org/docs.html#roadmap](https://selkie-ml.org/docs.html#roadmap).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CLA.md](CLA.md). Copyright 2026 Solomon Matthews. Licensed under [Apache-2.0](LICENSE).
