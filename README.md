<p align="center">
  <img src="https://selkie-ml.org/assets/monograph-banner.png" alt="Selkie — Compile & serve models across Metal 4, CUDA, ROCm, and TPU" width="840">
</p>

**Physics-guided ML compiler and engine for NVIDIA, AMD, Apple Silicon, and TPU, built for both human and agent tuning.**

**From local inference to datacenter accelerators.** Run Hugging Face checkpoints and standalone `.gguf` files on Apple Silicon (M1–M5, Metal 3/4), NVIDIA GPUs, AMD Instinct, Google TPU, and host CPUs through an OpenAI-compatible server — with no PyTorch or MLX required.

<p align="center">
  <img src="https://selkie-ml.org/assets/charts/bench_inferencex_pareto.png" alt="AMD MI300X · 4-bit Qwen3-8B Pareto Frontier (Selkie vs SGLang vs vLLM)" width="840">
</p>

*Selkie measures native 1k prompt / 128 output decode; SGLang and vLLM baselines measure end-to-end 1k/1k HTTP serving. See [benchmarks.json](https://github.com/selkie-ml/selkie/blob/main/site/data/benchmarks.json) for full conditions.*

### New in [v0.5.2](https://github.com/selkie-ml/selkie/blob/main/CHANGELOG.md#052---2027-01-02)

- **Updated positioning & website:** Reframed project docs and [selkie-ml.org](https://selkie-ml.org) around cross-accelerator compilation from Apple Silicon (M1–M5) to datacenter GPUs and TPUs.
- **Fresh `v0.5.2` receipts & transparent benchmarks:** Added verified M5 Ultra and L4 `v0.5.2` receipts, removed pre-`v0.5.0` data, added an explicit 1k/128 vs 1k/1k HTTP methodology banner, and fixed fastest-baseline comparisons.
- **Verified CLI & docs cleanup:** Fixed `selkie run` syntax, streamlined quickstart and tuning examples, and preserved all `v0.5.1` runtime and kernel behavior — see [CHANGELOG.md](https://github.com/selkie-ml/selkie/blob/main/CHANGELOG.md#052---2027-01-02).

## Quickstart

### 01 · Install

```sh
uv pip install selkie-ml
# or
pip install selkie-ml
```

Lightweight Python + NumPy package; Metal, CUDA, and ROCm use native system libraries (install `selkie-ml[tpu]` for TPU support).

### 02 · Run or Serve

Run a one-shot prompt or start the OpenAI-compatible server with a Hugging Face repo ID, a local checkpoint directory, or a standalone `.gguf` file (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health`).

```sh
selkie run Qwen/Qwen3-8B "Explain ping-pong GEMM."
# or start the OpenAI-compatible HTTP server
selkie serve /path/to/model.gguf --port 8000
```

Send a streaming request from a second terminal or the OpenAI Python SDK:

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

```sh
git clone https://github.com/selkie-ml/selkie.git && cd selkie && \
  uv sync && uv pip install -e .
```

You can run `python3 -B -m selkie` in place of `selkie` from a checkout.

## Tune by hand or with a coding agent

Every diagnostic, verifier, and planner command supports `--json` so engineers and coding agents can share the same workflow:

1. **Check environment and hardware bounds:** Run `selkie doctor --json` and `selkie hw-detect --probe --json`.
2. **Verify kernels:** Run `selkie numcheck --tier quick --json`. If a check fails, save its replay recipe as `repro.json` and re-run with `selkie numcheck --repro repro.json --json`.
3. **Search and calibrate schedules:** List built-in models with `selkie models --json`, rank memory-bounded schedules with `selkie optimize llama3_8b --target h100_sm90 --m 1 --ctx 2048 --max-ram-gib 16 --json`, attribute traces with `selkie profile`, and fit offline overlays with `selkie calibrate`.

## Highlights & Benchmarks

- **AMD MI300X:** `Qwen3-8B` 4-bit reaches **4,230 tok/s** at `B=64` (`300.5` at `B=1`); `Qwen3-30B-A3B` MoE reaches **3,506 tok/s** (`1.56×` vLLM GPTQ `1k/1k` HTTP).
- **Apple Silicon (M1–M5):** `Qwen3-8B` 4-bit reaches **2,433 tok/s** at `B=64` on M5 Ultra (`1.30×` `mlx_lm` at `B=16`); `Mistral-Small-3.1-24B` GGUF reaches `1.42×` prefill vs `llama.cpp 1.2.0`.
- **NVIDIA B300 MIG & L4:** `Qwen3-30B-A3B` AWQ MoE reaches **2,264 tok/s** at `B=64` on B300 MIG (`2.24×` vLLM `1k/1k` HTTP); `GPT-OSS-20B` MXFP4 sustains `82.4%` DRAM bandwidth on L4.
- **Google TPU v6e:** Real-weight `DeepSeek-V2-Lite-Chat` MLA + MoE reaches **3,985 tok/s** at `B=64`, and `Codestral-Mamba-7B` sustains **2,094 tok/s** flat from 1K to 4K context.

See the [interactive benchmarks](https://selkie-ml.org/benchmarks.html), [raw benchmark JSON](https://github.com/selkie-ml/selkie/blob/main/site/data/benchmarks.json), and [hardware notes](https://github.com/selkie-ml/selkie/blob/main/docs/HARDWARE_NOTES.md) for full hardware, precision, and workload details.

## Compilation, Training Planning & Plugins

Selkie lowers 18+ Hugging Face model families to native kernels for Metal 3/4, CUDA, ROCm/HIP, TPU Pallas, and multi-core CPUs, using cost-guided fusion and byte-level memory-effect tracking to cut data movement and redundant synchronization. Use `selkie sim` and `selkie train-sim` to model inference or training memory, checkpointing, and sharding before downloading weights.

Extend Selkie with custom models, cost tables, or operators via `selkie.plugins` entry points — see the [custom operator guide](https://selkie-ml.org/docs.html#plugins).

## Contributing

See [CONTRIBUTING.md](https://github.com/selkie-ml/selkie/blob/main/CONTRIBUTING.md) and [CLA.md](https://github.com/selkie-ml/selkie/blob/main/CLA.md). Copyright 2026–2027 Solomon Matthews. Selkie is licensed under the [Apache License, Version 2.0](https://github.com/selkie-ml/selkie/blob/main/LICENSE), which permits commercial use, modification, and distribution under its terms. To discuss alternative licensing arrangements, hardware partnerships, or general inquiries, contact [hello@selkie-ml.org](mailto:hello@selkie-ml.org).
