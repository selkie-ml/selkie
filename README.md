<p align="center">
  <img src="site/assets/monograph-banner.png" alt="Selkie — Compile & serve models across Metal 4, CUDA, ROCm, and TPU" width="840">
</p>

**Selkie compiles model graphs to native accelerator kernels so they run fast across platforms.**

<p align="center">
  <img src="site/assets/charts/bench_inferencex_pareto.png" alt="AMD MI300X · 4-bit Qwen3-8B Pareto Frontier (Selkie vs SGLang vs vLLM)" width="840">
</p>

**Serve open-weight models locally.** Selkie’s OpenAI-compatible server runs on Apple Silicon, AMD MI300X, NVIDIA GPUs, Google TPU v6e and host CPUs. Serve directly from a Hugging Face repo ID, local checkpoint directory or standalone `.gguf` file — with zero PyTorch, zero MLX and zero `huggingface_hub` dependency.

**Plan training and verify kernels.** Compare memory use, checkpointing and sharding across hardware targets. Check generated kernels against numerical references and extend the compiler with custom models and operations.

### New in [v0.5.0](CHANGELOG.md#050)

- **Zero-friction `selkie run`, Hugging Face Hub auto-fetch & standalone `.gguf`.** Run or serve models directly from Hugging Face repo IDs (stdlib HTTPS, zero `huggingface_hub`) or standalone `.gguf` files without `config.json`, across Metal 4, CUDA, ROCm HIP, TPU Pallas and native C++ CPU.
- **Six newly live-certified architectures.** Pure-Selkie `Inkling-2-Mini` (`299–1,569 tok/s` on M5 Ultra), `Mistral-Small-3.1-24B` `.gguf Q4_K_M` (`1.42×` prefill / `1.10×` `B=1` decode vs `llama.cpp 1.2.0` on M5 Ultra; `72.6%` BW on L4), `DeepSeek-V2-Lite-Chat` absorbed MLA (`302.6–3,984.7 tok/s` on TPU v6e), `Gemma-3-12B-IT` (`70.7%` BW, `0.159 mBPB` KL on TPU v6e), `Codestral-Mamba-7B` `O(1)` SSD (`76.8–2,094.4 tok/s` flat `1K→4K` on TPU v6e), and `GPT-OSS-20B` native `mxfp4_g32` (`82.4%` BW at `B=4` on L4).
- **MI300X, TPU v6e, long-context & RL compiler leaps.** MI300X reaches **4,674.8 tok/s** on Llama-3-8B (`+24.9%` `B=1`, ahead of SGLang & vLLM BF16 at `B=64`) and **3,548.9 tok/s** on Qwen3-30B-A3B (`+29.5%` `B=1`, `+28.0%` `B=64`). TPU v6e `int4+fwht` at `S=4096` jumps `+26.8%` to **4,655.8 tok/s** on Llama-3-8B and `+8.4%` to **2,716.1 tok/s** on Qwen3-30B-A3B. Plus coupled TLB/Walker/SLC compilation, `S=32K` sparse-KV self-speculation (`4.04×–14.41×`), bit-exact RL rollouts (`selkie.rollout.v1`), sealed `0500` compiled bundles, and `RobustInsightBank`.

### Runtime and benchmarks

- **No PyTorch or MLX runtime dependency.** CoreIR compiles an 80-layer graph in 0.74–0.92 ms and loads a precompiled `.selkie_ir` artifact in 0.42 ms.
- **Model support.** CoreIR and native C++ Multi-CPU (`+85%` `B=1` decode) cover 18+ Hugging Face families and 16 quantization formats. Native GPU/TPU serving covers Llama, Qwen2/3/4, Qwen3-MoE, DeepSeek-V2 (absorbed MLA), Gemma-3, Codestral-Mamba (Mamba-2 SSD), Mistral (`.gguf`), GPT-OSS (`mxfp4_g32`), and Inkling-2-Mini.
- **[Measured decode throughput](https://selkie-ml.org/benchmarks.html)** at `B=64` reaches 4,675 tok/s on MI300X (Llama-3-8B Q4), 2,449 on M5 Ultra (Qwen3-8B 4-bit) and 2,244 on B300 MIG (Qwen3-8B AWQ). TPU v6e reaches 8,597 tok/s (`S=1024`) and 4,656 tok/s (`S=4096`, `int4+fwht`) on Llama-3-8B.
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

`v0.5.0` shipped coupled TLB/Walker/SLC compilation, program-flow ↔ data duality, `S=32K` sparse-KV self-speculation, bit-exact RL rollouts, `RobustInsightBank`, native C++ CPU decode, and live certification of six additional model architectures across Metal 4, CUDA, ROCm HIP and TPU Pallas. From `v0.5` → `v0.6`, Selkie focuses on native `tcgen05` MXFP4 & batched dense GGUF CUDA prefill, Pallas dense Q4 decoding for Gemma-3, `RobustInsightBank` calibration/distillation reuse, hot/cold tiered weight consolidation, and algebraic online-streaming synthesis.

See [ROADMAP.md](ROADMAP.md) for the full plan or read it at [selkie-ml.org/docs.html#roadmap](https://selkie-ml.org/docs.html#roadmap).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CLA.md](CLA.md). Copyright 2026 Solomon Matthews. Licensed under [Apache-2.0](LICENSE).
