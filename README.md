<p align="center">
  <img src="site/assets/og-card.png" alt="Selkie — Compile & serve models across Metal 4, CUDA, ROCm, and TPU" width="840">
</p>
<p align="center">
  <a href="https://selkie-ml.org">selkie-ml.org</a> ·
  <a href="https://selkie-ml.org/benchmarks.html">Benchmarks</a> ·
  <a href="https://github.com/selkie-ml/selkie">GitHub</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

# Selkie

Selkie compiles model graphs to native accelerator kernels so they run fast across platforms.

<p align="center">
  <img src="site/assets/charts/bench_inferencex_pareto.png" alt="4-bit Qwen3-8B Pareto Frontier across MI300X, B300 MIG, M5 Ultra, and L4" width="840">
</p>

1. **Fast local LLM inference.** Run open-weight models at hardware limits on Apple Silicon, AMD MI300X, and NVIDIA GPUs via a drop-in OpenAI-compatible server (`selkie serve`) with zero extra HTTP/tokenizer dependencies and zero PyTorch runtime requirement on native Metal 4 or pure-HIP `gfx942`. Speedups come from cross-op subgraph fusion, `ByteSpan` sync/dispatch elimination, targeted quantization (NVFP4, FP8, INT8, Q4), SoC multi-engine unison, and `0.0 mBPB` KL speculative decoding.
2. **Model training & ML engineering.** Plan memory, rematerialization, and sharding (`selkie train-sim`, `selkie sim`, `selkie optimize`); characterize silicon against a 75-SKU Bayesian catalog (`selkie hw-detect`); verify kernels via fault-guided numerical testing (`selkie numcheck`); and ship custom ops/kernels via `selkie.plugins`.

## Install

Requires **Python >= 3.11**; core depends **only** on `numpy>=1.26`:

```sh
uv pip install selkie-ml
# or with pip:
pip install selkie-ml
# or from a source checkout:
uv sync && uv pip install -e .
```

Optional extras: `selkie-ml[metal]`, `selkie-ml[cuda]`, `selkie-ml[rocm]`, `selkie-ml[tpu]`, `selkie-ml[dev]` (and `.[dev-torch]` from source).

## Quickstart: OpenAI-Compatible Inference (`selkie serve`)

Shipping in `v0.1.0` alongside Selkie's verification and planning CLI, `selkie serve` exposes `/v1/chat/completions`, `/v1/completions` (SSE streaming), `/v1/models`, and `/health` with zero extra runtime packages—compatible with `curl`, the official `openai` SDK, local coding agents, and `InferenceX`:

```sh
selkie serve /path/to/model --port 8000
```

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

## Native Compilation, Fusion & Verification

- **Multi-backend codegen & SoC unison:** From a zero-dependency Python control plane (`numpy>=1.26` + stdlib), emits native kernels for **Apple Metal 4 / NAX** (`metal4`), **NVIDIA CUDA / CuTe / PTX (`sm_75`–`sm_103a`)** (`cuda_cute`), **AMD ROCm / HIP / MFMA (`gfx942`)** (`rocm_hip`, pure-HIP, zero PyTorch required), **Google TPU Pallas (`v5e`/`v6e`)** (`tpu_pallas`), and **Arm/Apple CPU SME/AMX + Apple ANE** (`cpu_sme`, `apple_ane`), co-scheduling GPU + CPU + Dual-ANE concurrently.
- **Automatic fusion & `ByteSpan` scheduling:** Algebraic pre-fusion, cost-guided monotone subgraph fusion, 6-primitive multi-backend codegen (MSL/CUDA/HIP/Pallas), and `ByteSpan` DAG barrier/WAR-alias elimination.
- **Verification & planning CLI** (also runnable via `python3 -m selkie`):
  - `selkie hw-detect`: 75-SKU Bayesian hardware prior catalog with live OOD auto-characterization.
  - `selkie numcheck`: Budgeted guided numerical testing (`18/18` mutants killed in `15 ms`) + reproducer shrinking.
  - `selkie sim` / `selkie train-sim` / `selkie optimize` / `selkie profile`: Latency, HBM, remat, and sharding planning across weightless open model builders (`dspark`, `inkling_2_mini` [alias `inkling`], `llama3_8b`, `qwen3_30b_a3b`, `qwen4_35b_a3b`, `qwen4_mtp`, and synthetic fixtures via `selkie models`).
  - `selkie doctor`: 4-layer architecture boundary, import-cycle, and contract checks.

```sh
selkie hw-detect --probe
selkie numcheck --tier quick
selkie doctor
selkie models
selkie sim llama3_8b --target h100_sm90 --m 1 --ctx 2048
pytest -q selkie/tests
```

## Verified Silicon Benchmarks

<p align="center">
  <img src="site/assets/charts/bench_m5_ultra.png" alt="Apple M5 Ultra single-stream bandwidth saturation and whole-SoC unison benchmarks" width="840">
</p>

<p align="center">
  <img src="site/assets/charts/bench_multiplatform_kernels.png" alt="Cross-silicon kernel, quantization, and automatic fusion gains on AMD MI300X, NVIDIA B300 MIG, and Ada L4" width="840">
</p>

Verified receipts live in [`site/data/benchmarks.json`](site/data/benchmarks.json); live cross-engine `InferenceX` sweeps across `vLLM`, `SGLang`, `mlx_lm`, `llama.cpp`, and `Selkie` are actively updating at [selkie-ml.org/benchmarks.html](https://selkie-ml.org/benchmarks.html).

## Plugins (`selkie.plugins`)

Extend Selkie via `pyproject.toml` entry points without mutating the built-in catalog:

```toml
[project.entry-points."selkie.plugins"]
example = "example_plugin:register"
```

Each hook receives an immutable `ModelRegistry` and returns a new one (rejecting duplicate names):

```python
from selkie.models.llama import decoder_fixture

def register(registry):
    return (
        registry
        .register_model("small_demo", lambda **kw: decoder_fixture(layers=3, **kw))
        .register_cost_profile("demo", (("launch_us", 2.0),))
    )
```

Load plugins explicitly to query models, cost tables, kernel emitters (`register_kernel(name, emitter)` / `get_kernel(name)`), and CUDA certificate hooks (`register_cert_hook(name, callback)` invoked as `callback(row, graph, plan, source)`):

```python
from selkie.models import build_model_spec
from selkie.registry import load_entry_point_plugins

registry = load_entry_point_plugins()
graph = build_model_spec("small_demo", registry=registry)
costs = registry.get_cost_profile("demo")
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CLA.md](CLA.md). Copyright 2026 Solomon Matthews. Licensed under [Apache-2.0](LICENSE).
