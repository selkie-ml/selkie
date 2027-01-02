# Changelog

## [0.5.2] - 2027-01-02

### Positioning, benchmark presentation & CLI documentation

- **Updated positioning & website cleanup:** Reframed `README.md`, `pyproject.toml`, and `selkie-ml.org` around cross-accelerator compilation from local inference on Apple Silicon (M1–M5) to datacenter GPUs and TPUs; streamlined prose across `index.html`, `docs.html`, `architecture.html`, and `contributing.html`; and removed the standalone `Notes` page (`site/notes.html`) from navigation and site search.
- **Fresh `v0.5.2` receipts, `v0.5.0+` cleanup & `pareto.js` fixes:** Removed all pre-`v0.5.0` benchmark tabs, legacy series, and microbenchmark tables/charts and added three newly verified `v0.5.2` receipts (`v0.5.0–v0.5.2`, 20 verified Pareto tabs; all passing `100%` greedy parity, `4K Needle PASS`, `0` NaN, and `0` batch leak):
  - **Apple M5 Ultra (`Qwen3-30B-A3B` MoE 4-bit, FP32 routers, `1k/128`):** `197.12 / 454.48 / 1,005.39 / 1,932.41 tok/s` across `c=1/4/16/64` (`1.09×` `llama.cpp` at `c=1`; `1.20× / 1.23× / 1.24×` `mlx_lm` at `c=4/16/64`; `5,009.3 tok/s` prefill; `1.07 mBPB` KL).
  - **NVIDIA Ada L4 (`Qwen3-8B` 4-bit AWQ, `1k/128`):** `43.33 / 170.28 / 489.83 / 867.95 tok/s` across `c=1/4/16/64` (`1.08× / 1.26× / 1.74×` SGLang `1.0.1` `1k/1k` HTTP at `c=4/16/64`; `0.009 mBPB` KL).
  - **NVIDIA Ada L4 (`Qwen3-30B-A3B` MoE 4-bit GPTQ-Int4, `ctx=1024` CUDA Graph):** `98.84 / 201.34 / 672.71 / 1,243.22 tok/s` across `c=1/4/16/64` fitting `c=64` in 24 GB VRAM (`1.53×` SGLang `1.0.1` at `c=16`, `2.83×` peak baseline at `c=64`; `0.416 mBPB` KL; `1k/128` steady decode `97.72 / 192.62 / 625.35 tok/s` at `c=1/4/16`).
  - Added an explicit 1k/128 native decode vs 1k/1k HTTP baseline methodology banner on `benchmarks.html`; fixed `pareto.js` to compare against the fastest baseline at each concurrency, exclude parity-failed points from peaks/speedups, and ignore prior-version Selkie baselines; and ordered real-weight TPU results ahead of synthetic shape benchmarks.
- **Verified CLI documentation:** Fixed `selkie run <model> "<prompt>"` positional prompt syntax, aligned quickstart and JSON diagnostic/planning examples with the live parser, and preserved all `v0.5.1` runtime, kernel, and serving behavior unchanged.

## [0.5.1] - 2027-01-02

### Pareto-kink regime solver & cross-backend `B=4` recovery

- **Unified `BatchRegimeSolver` & traffic-chord kink detector (`selkie/lower/batch_regime_solver.py`, `selkie/lower/kink_detector.py`):** Replaced hand-tuned batch thresholds with a shared analytical kernel capability solver across ROCm HIP, CUDA, and Metal 4, plus log-space overflow-guarded traffic-chord kink scoring (`audit_benchmarks_json`).
- **AMD Instinct MI300X (`gfx942`, ROCm/HIP):** Wired `BatchRegimeSolver`, enabled proven-finite MFMA binding by default, and fixed the `B=4` `m4_flat` kink (`0` scratch spills across 41 audited kernels, `12×` replay determinism `0` diffs, `4K Needle PASS`, `0 NaN`, `0 Batch Leak`):
  - `Qwen3-8B` (`q4_g64`, `1k/128`): `B=4` lifted **`+16.2%`** (`695.08 → 807.94 tok/s`, kink score `5.34 → 3.13`), with `300.45 / 807.94 / 2,443.71 / 4,229.79 tok/s` across `B=1/4/16/64`.
  - `Llama-3-8B` (`q4_g64`, `1k/128`): `B=4` lifted **`+15.2%`** (`750.54 → 864.88 tok/s`, kink score `5.32 → 3.27`), with `323.12 / 864.88 / 2,664.35 / 4,626.35 tok/s` across `B=1/4/16/64`.
  - `Qwen3-30B-A3B` (`q4_g64` MoE, `1k/128`): `B=4` lifted **`+9.9%`** (`624.33 → 686.11 tok/s`, kink score `1.10 → 0.21`, **`0` flagged batches**), with `272.76 / 686.11 / 1,560.53 / 3,505.52 tok/s` across `B=1/4/16/64`.
- **NVIDIA Blackwell B300 MIG (`sm_103a`, CUDA):** Solver-driven MoE/TMMA `B=4` dispatch, grouped prefetch, and 16 MiB cuBLASLt workspace lift `Qwen3-30B-A3B` AWQ `B=4` by **`+8.8%`** (`335.04 → 364.39 tok/s`, ahead of SGLang `358.54 tok/s`, kink score `3.19 → 2.39`) and `B=64` to **`2,264.04 tok/s`** (`2.47×` SGLang / `2.24×` vLLM), with `0` spills, `Parity KL 0.00 mBPB`, `100%` greedy match, `4K Needle PASS`, and `0` batch leak.
- **Apple M5 Ultra (Metal 4):** Wired `BatchRegimeSolver`, fixed FP16 overflow NaN (`0` NaN on `2,000`-scale overflow tests) and `H=5120` row normalization, lifting standalone `.gguf Q4_K_M` `Mistral-Small-3.1-24B` `B=4` by **`+12.4%`** (`182.78 → 205.48 tok/s` wall / `206.88` GPU; `c=4` kink score `3.93 → 2.64`, chord `1.46 → 0.54`, scaling to `1,232.90 tok/s` at `B=64` with `4/4` greedy match vs `llama.cpp 1.2.0` and `4K Needle PASS`).

### Metal 4 pooled episode slots, HWM verified wipe & GGUF quant expansion

- **Metal 4 pooled episode slot & high-water-mark verified wipe:** Eliminated per-request buffer teardown/reallocation overhead (`open_episode` `15.35 → 0.02 ms`, `close_wipe` `1.83 → 0.33 ms`, `1.13–2.41%` wiped bytes vs full buffer) while preserving `100%` verified wipe isolation and exact token parity on `Qwen3-8B-4bit`, cutting warm TTFT by **`1.54×–1.58×`** on Apple10 NAX (`45.94 → 29.82 ms` at 24 tok, `48.66 → 30.89 ms` at 64 tok) and **`2.79×`** on portable Apple9 short-prefill tiles (`107.76 → 38.56 ms` at 24 tok), plus expanded Metal 4 context (up to 32,768 tokens; Qwen4 QSA 4,096; `8K+` smoke verified).
- **GGUF `Q4_1`, `Q5_0`, `Q5_1`, `Q5_K` native decode:** Added exact bit-verified GGUF block decode and repacking for `Q4_1`, `Q5_0`, `Q5_1`, and `Q5_K` across `weight_bundle`, Metal 4, and CUDA.

### Breaking / Behavior Changes

- **HTTP CORS is now opt-in (`--cors-origin`, default off):** `v0.5.0` emitted `Access-Control-Allow-Origin: *` unconditionally; `v0.5.1` omits wildcard `Access-Control-Allow-Origin` and other CORS headers by default unless explicitly configured via `--cors-origin <origin>` (for example, `--cors-origin https://app.local` or `--cors-origin '*'` for local browser clients).
- **`/v1/chat/completions` default `max_completion_tokens` raised from `16` to `512`** (bounded automatically by remaining context `max_model_len - prompt_tokens`; `/v1/completions` remains `16`).

### OpenAI server, CLI & 50-model compatibility hardening

- **OpenAI HTTP server & CLI:** Added opt-in `--cors-origin` (explicit `X-Stainless-*` preflight headers for official OpenAI JS/TS SDKs), `HEAD /health` & `HEAD /v1/models` (`200`), explicit JSON `null` option coalescing, assistant `tool_calls` turns without `content`, clean HTTP `400` validation for lone UTF-16 surrogates, `--execution-policy` forwarding, and backend/quant CLI alias normalization.
- **50-model Hugging Face / GGUF / chat-template fixes:**
  - Stopped `parse_hf_config` from leaking `_DEFAULTS` (`head_dim=128`, Llama-3.1 `factor=8.0` RoPE, Phi-3.5 `longrope`, Mistral `sliding_window=4096`, Cohere `use_qk_norm`) onto real checkpoints (TinyLlama, SmolLM2, Llama-2, Phi-4, Mistral-Small-3.1).
  - Fixed `require_full_attention` rejecting Qwen2/Qwen2.5/Qwen3 configs with `use_sliding_window=false` alongside an integer `sliding_window`.
  - Fixed GGUF Q/K rotary de-interleaving scrambling non-rotary dimensions when `partial_rotary_factor < 1.0` and skipping fused `blk.N.attn_qkv.weight`.
  - Preserved DeepSeek-V3/R1 GGUF (`deepseek2`) sigmoid `noaux_tc` routing, group counts, and `blk.N.exp_probs_b.bias` (`e_score_correction_bias`), plus added Gemma-2/3 `post_ffw_norm` GGUF alias.
  - Extended bounded `jinja_mini` with inline `if` without `else`, `strftime_now`, non-recursive `{% macro %}`, `~` concat, `| safe`, and `loop.{revindex,revindex0,previtem,nextitem}` — unblocking live HF templates for `Falcon3`, `Mistral-Small-3.1`, `Granite-3.1`, `Qwen3-Coder`, and `Qwen3.5`.
  - Added canonical `hf_loader` quantization aliases (`q4_g128`, `awq_g128`, `mxfp4_g32`, `nvfp4_g16`, `fp8_e4m3fn`, `q8`, `q4_1`, `q5_*`) to `BatchRegimeSolver`.
- **Public repository hygiene:** Pruned deprecated planning notes and non-shipping stubs from public documentation.

## [0.5.0] - 2027-01-02

### Model breadth & zero-friction UX

- **One-command serving & Hugging Face auto-fetch:** Added `selkie run` and a stdlib-only HTTPS Hugging Face Hub auto-fetcher (`selkie/serve/hf_hub.py`, zero `huggingface_hub` dependency) with `Content-Range`/SHA-256/ETag resume integrity, per-file locking, HTTPS redirect checks, and offline manifests.
- **Standalone `.gguf` serving without `config.json`:** Load standalone GGUF v3 checkpoints directly using their embedded tokenizer and fast parallel GPU/Metal 4 weight repacking.
- **Expanded CLI backends & MLA absorption:** Wired `cpu_sme` and `tpu_pallas` into `selkie serve`, expanded `--quant` (`q8`/`mxfp4`/`gguf`/`awq`), and added exact two-stage Multi-Head Latent Attention (MLA) algebraic weight absorption (`8.9–71×` KV cache reduction).
- **Six newly live-certified architectures & models:**
  - **`Inkling-2-Mini`** (Apple M5 Ultra): 100% pure-Selkie zero-MLX Metal 4 serving with deterministic prefix-sum scatter, `299–1,569 tok/s` (`B=1..32`, `M=4`), `0.0 mBPB` batch isolation, `4K Needle PASS`, and `3/3` smoke checks.
  - **`Mistral-Small-3.1-24B` (`.gguf Q4_K_M`)**: `1.42×` faster prefill (`2,133` vs `1,505 tok/s`) and `1.10–1.11×` faster `B=1` decode (`69.8` wall / `70.6` GPU vs `63.4 tok/s`, scaling to `1,232 tok/s` at `B=64`) vs `llama.cpp 1.2.0` on Apple M5 Ultra; `72.6%` peak DRAM bandwidth on NVIDIA L4 (`15.5–74.0 tok/s`).
  - **`DeepSeek-V2-Lite-Chat`** (Google TPU v6e): Absorbed MLA (`8.89×` KV cut) + `q4_g64` MoE reaching `302.6–3,984.7 tok/s` (`B=1..64`, `S=1024`), `4K Needle PASS`, and `0.0 mBPB` sibling leak.
  - **`Gemma-3-12B-IT`** (Google TPU v6e): `head_dim=256`, 5:1 sliding/global ring cache, finite `-1e9` logit soft-cap (`0` NaN), `0.159 mBPB` KL, `100%` greedy parity, `70.7%` HBM bandwidth (`46.9–490.1 tok/s` BF16).
  - **`Codestral-Mamba-7B`** (Google TPU v6e): Trillium `C=128` chunked SSD with flat `O(1)` decode from `1K→4K` (`76.8–2,094.4 tok/s`, `70.0%` HBM bandwidth), `0.109 mBPB` KL, and `4K Needle PASS`.
  - **`GPT-OSS-20B`** (NVIDIA CUDA): Native `mxfp4_g32` serving reaching `82.4%` NVIDIA L4 DRAM bandwidth at `B=4` (`54.1–372.4 tok/s`), `100%` greedy match, `0.0 mBPB` batch isolation, and live Blackwell `sm_103a` verification.

### Cross-backend compiler & kernel speedups

- **AMD Instinct MI300X (ROCm/HIP):** Added the Wave-Quant Launch Solver, branchless proven-finite FP4/Q4 math, cooperative `B=1` split-KV attention reduction, and warp-LDS parallel MoE grouping (`0` scratch spills, `12×` replay determinism `0` diffs):
  - `Llama-3-8B` (`q4_g64`): `B=1` `+24.9%` (`330.0 tok/s`) and `B=64` **`4,674.8 tok/s`** (`+6.7%`, ahead of SGLang `4,581` and vLLM `4,631` BF16).
  - `Qwen3-8B` (`q4_g64`): `B=1` `+26.8%` (`308.5 tok/s`) and `B=64` **`4,276.1 tok/s`** (`+7.6%`).
  - `Qwen3-30B-A3B` (`q4_g64` MoE): `B=1` `+29.5%` (`275.6 tok/s`) and `B=64` **`3,548.9 tok/s`** (`+28.0%`).
- **Google TPU v6e (Pallas/Trillium):** Ring `int4_g64+fwht` BF16-pair unpack lifts `Llama-3-8B B=64 S=4096` to **`4,655.8 tok/s`** (`+26.8%`) and `Qwen3-30B-A3B B=64 S=4096` to **`2,716.1 tok/s`** (`+8.4%`), with `Llama-3-8B S=1024` at `8,597.0 tok/s`, absorbed MLA (`13.0×`), Gemma-3 soft-cap (`172 TFLOP/s`, `0` NaN), and Mamba-2 `C=128` prefill (`90k tok/s`).
- **Program-Flow ↔ Data Duality & Coupled TLB/Walker/SLC Compiler:** Live-certified across Apple M5 Ultra (Darwin L1I probe `9.4 ms`, ARM64 `MAP_JIT` gather), NVIDIA Ada `sm_89` (CUDA 13 Conditional `WHILE`, 64B `FlatTape`, PTX `.cs`), and NVIDIA Blackwell `sm_103a` (`-gencode arch=compute_103a,code=sm_103a`, `numcheck 294/294 ✓`, `persistable=true`).
- **Long-Context (`S >= 32K`) Sparse-KV Self-Speculation:** Added OCP FP8 `e4m3fn` post-RoPE outward min-max page indexing (`0.781%` KV overhead, `0` violations), online step-`j` early stop + `K=0` escape, Markov-exact `CUT=0` compact MoE (`0` spills), and `strict_active_m` cascade attention (`4.04×–14.41×` speedup at `S=32K` on Blackwell `sm_103a`).
- **RL, Quality & Robust Search Core:** Added fresh-process bit-exact RL rollout bridge (`selkie.rollout.v1`, `max|r-1| = 0.0`), Shared-Prefix Cascade `Best-of-N` (`fp32_page128`), strictly read-only `chmod 0500` sealed compiled bundles (`compiled_bundle.v1`), `BN=64` whole-row Fisher split-slab quantization, and `RobustInsightBank` (`selkie.insights.v1`, Kleene 3-valued fail-open pruners with minimax regret certificates).
- **Native C++ CPU CoreIR Decode Loop & Multi-Thread AMX:** `+85%` `B=1` CPU decode speedup and `-67%` episode scratch wipe overhead.

## [0.4.2] - 2027-01-02

### Windows fixes

- Verified CUDA 12.8 on Windows Server 2022 with an NVIDIA L4. The NVRTC loader selected `nvrtc64_120_0.dll` over `.alt.dll` variants, and 151/151 live `numcheck --backend cuda` cases passed.
- The `numcheck` quick tier allows 30 seconds for cold compilation with `nvcc` and MSVC and 45 seconds overall.
- `LearnStore` avoids repeated directory checks while NTFS directories are pinned for reads. Calibration cache tests now collect on Windows.
- In WDDM driver mode, display-scheduler jitter can cause calibration to reject the direct-launch and drain channels. CUDA graphs and memory bandwidth calibrated cleanly. TCC mode testing and WDDM calibration handling will follow.

## [0.4.1] - 2027-01-02

### Native Windows support

- Added a shared platform layer (`selkie/_platform.py`) and made `LearnStore`, `ArtifactCache` and weight streaming safe on NTFS.
- LLVM `clang++` builds `selkie_rt` and the `cpu_sme` AVX-512 and AMX kernels against the Universal C Runtime (UCRT). Verified on Windows Server 2022 with Intel Sapphire Rapids.
- The CUDA loader handles Win64 LLP64 types and resolves `nvcuda.dll`, `nvrtc64` and `cublasLt64`.

### Qwen4-35B-A3B on Apple Silicon

- Metal 4 serves 4-bit `q4_g64` weights with exact BF16 Per-Layer Embeddings (PLE). On M5 Ultra, native parallel loading and packing took 12.7 s, resident memory was 19.6 GiB and autoregressive decode reached 168–703 tok/s.
- Multi-Token Prediction (MTP) speculative decoding reached 306.4 tok/s at `B=1` with `linear_k3_short` and zero token differences from greedy decoding. PLE staging and command-buffer changes cut the gap between wall time and GPU time to 0.256 ms.

### Backend and loader fixes

- ROCm now uses split-K Q4 kernels for eligible MoE attention output projections at decode batches of 16–64.
- The Hugging Face loader and Metal 4 adapter now honor `use_mtp=False` when only the draft model declares checkpoint quantization.

## [0.4.0] - 2027-01-01

### Runtime and compiler

- Removed 7,419 lines of PyTorch and MLX integration. The runtime uses neither framework. The core package lists only NumPy in `requires_dist`.
- CoreIR compiles an 80-layer graph in 0.74–0.92 ms. Executable refinement checks how kernels implement the plan, and `SemiringMap` preserves exact 64-bit integer arithmetic. The ahead-of-time (AOT) importer loads a `.selkie_ir` artifact in 0.42 ms without PyTorch.
- Unified hardware counters and the self-calibrating cost model across five backends. Held-out MAPE is 0.17%–1.28% across NVIDIA Blackwell and Ada, AMD MI300X, Apple Silicon Metal 4, Google TPU v6e and Multi-CPU. A warm persistent cache loads in under 1 ms. Learning with `--learn` or `selkie tune` remains off by default.
- Quality-sensitive passes use symmetric `fwht_b64` and require FP32 MoE routers. A DFA risk sidecar costs 0.47 ns and can trigger an 11.8 µs top-K LM-head rescue.

**Model support.** CoreIR and portable Multi-CPU execution (SME2, AMX, AVX-512 and NEON) cover 18 Hugging Face model families and 16 quantization formats. Fast native GPU serving covers Llama, Qwen2, Qwen3, Qwen3-MoE and Qwen4-35B-A3B (PLE).

### Decode performance

The B300 MIG, MI300X and M5 Ultra comparisons use `B=64` unless indicated. Selkie runs use 1k/128 and HTTP baselines use 1k/1k.

- **NVIDIA Blackwell B300 MIG (`sm_103a`).** Native `tcgen05` W4A16 reaches 2,244 tok/s on Qwen3-8B AWQ, 1.15× faster than BF16 and 2.49× SGLang / 2.07× vLLM. Qwen3-30B-A3B MoE reaches 2,242 tok/s. Tensor Core GQA Flash-Decode sustains 853 GB/s (93.0% of the roof) and Llama-3-8B BF16 reaches 2,038 tok/s.
- **AMD ROCm MI300X (`gfx942`).** Deterministic grouped MoE reaches 2,773 tok/s on Qwen3-30B-A3B (+39.8% vs v0.3.1). Prefill time to first token improved by 3.3–4.0× with zero scratch spills and `solo_vs_batched = 0.000063 mBPB`. Llama-3-8B reaches 4,382 tok/s and Qwen3-8B reaches 3,973 tok/s.
- **Apple M5 Ultra (Metal 4).** Barrier elision removes 17.8% of dense barriers and 23.5% of MoE barriers. Switching kernels for small batches raises throughput by 20.3% at `B=2` and 9.4% at `B=4`. Qwen3-8B reaches 2,449 tok/s and Qwen3-30B-A3B reaches 2,058 tok/s with FP32 routers.
- **Qwen4-35B-A3B.** The native loader memory-maps exactly 38.15 GiB of PLE weights without copying or using MLX. BF16 autoregressive decode spans 86–497 tok/s with 0.0 mBPB batch isolation error.
- **Google Cloud TPU v6e.** A four-slot Pallas ring and `int4_g64 + fwht` reduce KV HBM use by 46.9%. Single-chip shape tests at `B=64`, `S=4096` reach 3,667.2 tok/s on Llama-3-8B (+11.3%) and 3,327.0 tok/s on Qwen3-8B (+11.2%). At `S=1024`, Llama-3-8B reaches 8,408/8,560 tok/s (g128/g256) and Qwen3-30B-A3B reaches 3,601.5 tok/s (3,679.4 tok/s with g256 e5m2). At `S=4096`, the MoE reaches 2,496.0 tok/s with compressed KV.

## [0.3.1] - 2027-01-01

### Inference, Serving & Decode Optimization

- **Continuous decode Pareto scheduling & unified envelope IR:** Added barrier-aware split-K scheduling, concave kink detection, serial K-loop latency modeling, and exact-centered transposed `m16n8k16` CUDA decode kernels with double-buffered GQA FlashDecoding and accurate MoE byte accounting.
- **Apple M5 Ultra cold-DRAM decode:** Tuned cold-DRAM decode across batch sizes (`B=2` SIMT `M4`, `B=3..16` `W=32` `SK=4`) to smooth throughput transitions without batch-boundary kinks.
- **Shared-prefix & speculative-tree serving (CUDA Tensor-Core Cascade):** Added native shared-prefix and speculative-tree verification (`K=4..32`, `uint64` tree mask) with FP16+BF16 `mma.sync`, striped key layout, occupancy-tuned attention, exact prefix/tree I/O floor modeling, and algebraic factoring.
- **General contraction prologue/epilogue fusion (`default=OFF`):** Added functor-bound contraction IR, schedule verification, and fused prologue/epilogue paths for CUDA Tensor Core and Metal 4 kernels (with odd-width scalar tails, residual pre-fences, and strict-math guards), keeping serving defaults unchanged.
- **Standalone release quality-sanity gate (`< 10 s`):** Added `selkie/serve/quality_sanity.py` for local and HTTP decoders covering prompt logit/greedy parity (KL in mBPB), 1K/4K Needle-in-a-Haystack recall, arithmetic/code/JSON smoke prompts, output hygiene (`NaN`/`Inf`, UTF-8, repetition loops), and `B=1` vs batched/shared-prefix isolation checks.
- **Opt-in self-optimizing compiler (`default=OFF`):** Added `--learn` / `--tune` CLI support, `LearningSession`, stratified fixed-point coreset storage, non-poisoning fitting, anytime-valid ABBA e-process testing, Page-Hinkley rollback, group-lookahead value-of-information scheduling, artifact caching, and lightweight backend probes for CUDA, Metal 4, and TPU Pallas. All online tuning remains strictly disabled by default.

### Google Cloud TPU v6e (Trillium)

- **Default-ON factored BF16 & multi-step decode bursts:** Enabled byte-factored BF16 Q4 decode by default for `B<=16`, added multi-step `make_decode_burst` execution to eliminate host dispatch gaps, and added opt-in `q4_g128`, `factored_i8`, and pipelined native KV variants alongside vectorized staging-buffer `two_stage_moe`, opt-in `g256`, dense `dma_slots` 2..6, and exact `K=24` resident MoE execution (reaching **8,715.7 tok/s** at `B=64` and **319.9 tok/s** at `B=1` on Llama-3-8B, **8,067.4 tok/s** at `B=64` on Qwen3-8B, and **3,532.4 tok/s** at `B=64` / **400.0 tok/s** at `B=1` on Qwen3-30B-A3B).
- **Fused decode ops & wider panels:** Added `tk=2048/4096` panels with 3-slot DMA pipelining, fused `post_qkv_rope_kv_write`, dual-accumulator factored BF16 dots, `vmem_resident` MoE execution, and vectorized `block_m=128` Pallas codegen with exact 3-pass BF16 MXU RoPE and split `gdn_prefill`/`gdn_decode` XProf LOGO-CV calibration.

### Training Rematerialization

- **Red-Blue 4-action rematerialization solver:** Added residual-accounting Red-Blue rematerialization planning with legality verification, `REMAT_ONCE_TRANSIENT` bijective in-place CUDA L4 execution, and TPU v6e training emitter integration (dropping redundant RMS inputs and fixing BF16 MoE widening).

### Formal Verification, E-Graphs & Numerical Checking

- **Bounded e-graph saturation & DAG-CSE:** Added bounded equality saturation, deterministic DAG-CSE extraction, a compact proof kernel, compositional `ε`-budget tracking, and exact Revolve I/O floor modeling.
- **Two-tier `numcheck` & CEGAR:** Added cross-ISA floating-point environment modeling, two-tier numerical checking with CEGAR, FP counterexample shrinking, `ExitCode.UNRESOLVED_ENV` reporting, and deterministic reduction checks.

### Portable Microsecond Zero-LLVM JIT

- **W^X stencil JIT runtime:** Added a zero-LLVM W^X copy-and-patch microsecond JIT runtime with frozen ABI, tri-target generated stencil headers (`linux_x86_64`, `linux_aarch64`, `macos_arm64`), DFA sampling filter integration, gated micro-ops, telemetry toggle, and certification harness.

### Safety, Codegen & Soundness Fixes

- **Codegen safety invariants:** Fixed fault-flag propagation, 64-bit offset arithmetic, and `OrderPolicy.EXACT` enforcement (rejecting nondeterministic `atomicAdd` paths when exact ordering is required).
- **Soundness & proof fixes:** Fixed fidelity, symbolic layout, sentinel handling, Q0.48 verification, codec catalog, execution plan, and `numpy_ref` soundness defects with targeted regression tests.

### ROCm/HIP, Metal 4 & Packaging Hygiene

- **AMD MI300X ROCm/HIP batch-isolation & Q4 parity:** Fixed ROCm HIP batch-isolation defects, MoE grid splitting, and Q4 GEMV/MFMA parity using pure-`ctypes` `libamdhip64.so`, and added a matched-width sibling leak control to `quality_sanity.py` (`4,368.9 tok/s` Llama-3-8B, `3,999.6 tok/s` Qwen3-8B, and `1,984.2 tok/s` Qwen3-30B-A3B at `B=64`, `q4_g64`, `1k/128`, 4K Needle PASS, 0 NaN).
- **Zero-MLX Metal 4 Qwen4 native loader:** Removed legacy `mlx` dependencies from `metal4/serve_adapter.py` and `qwen4_plan.py` with streaming weight upload.
- **Zero-PyTorch / Zero-MLX packaging extras:** Removed `torch>=2.4` from `cuda`/`rocm` extras, removed `dev-torch`, and removed `mlx` from the `metal` extra in `pyproject.toml` (`cuda = []`, `rocm = []`, `metal = []`, keeping `tpu = ["jax", "ml-dtypes"]`).

### Documentation

- Updated `docs/HARDWARE_NOTES.md` with verified findings across Apple M5 Ultra SME2, Intel Xeon 6 (Granite Rapids) AMX, NVIDIA Ada/Blackwell, AMD MI300X `E4M3FNUZ`/`E4M3FN`, and Google Cloud TPU v6e multi-step decode bursts and single-queue Pallas `make_async_copy` (`1,081 GB/s`) vs XLA (`1,481 GB/s`) HBM streaming.
- Refreshed `site/benchmarks.html` and `site/data/benchmarks.json` with verified `0.3.1` throughput and quality-sanity receipts.

## [0.3.0]

### NVIDIA CUDA

- Serve Qwen3-30B-A3B mixture-of-experts models from AWQ or GPTQ weights without PyTorch. A parallel router selects experts, and GQA-8 FlashDecoding shares key and value reads across query heads. The native server also supports Llama-3-8B on Ada L4.
- The `direct_mma` path loads 512 bytes directly into the register layout used by matrix instructions, eliminating warp shuffles. Rounding in the dense kernel cut standalone BF16 casts from 129 to 0 in the Llama-3-8B decode plan.

### Apple Silicon

- Metal 4 records 4–16 decode steps in one command encoder. Qwen3-30B-A3B keeps expert routing on the GPU without host readback. A NAX router and grouped indirect kernels use 32-row tiles for prefill and 16-row tiles for decode at batch sizes of 16 or more. Batch size 4 uses a 4-row SIMT kernel.
- On M5 Ultra, unified SIMD grouped-query attention removed fences and cut latency from 139.0 to 49.1 µs. A non-elided memory stream reached 1,017.8 GB/s, or 91.6% of the GPU port’s 1,111.55 GB/s.
- Running the GPU, CPU and Neural Engine together delivered 40.04 TFLOP/s, 2.19× GPU-only throughput. The scheduler accounts for scaling across both Neural Engines. Chunked prefill reached 1,991 tok/s (3.22×). Atomic GPU↔CPU handoffs took 18.53 µs per hop, 14.8× faster than cold dispatch.
- Metal now counts only the portion of each packed weight or KV buffer accessed by a kernel. This removed 8.73 GB of overcounted traffic from the Llama-3-8B decode estimate.

### AMD MI300X (ROCm/HIP, `gfx942`)

On the InferenceX 1k/1k workload, Qwen3-8B Q4 used a BF16 KV cache and output head. At one concurrent request, throughput was 2.87× SGLang and 3.21× vLLM.

| Concurrent requests | 1 | 4 | 16 | 64 |
| --- | ---: | ---: | ---: | ---: |
| Total tok/s | 285.9 | 725.1 | 2,107.8 | 3,977.2 |

- In separate real-weight tests, Llama-3-8B Q4 reached 242.0 tok/s. Qwen3-30B-A3B reached 699.9 tok/s at batch size 4 with a 512-token prompt, 2.91× the vLLM baseline for that prompt length.
- At batch size 4, Q4/BF16 matrix-vector products now keep intermediate values in registers. At 4096³, `pingpong_gemm` reached 881.7 TOPS for INT8 and 870.1 TFLOP/s for FP8 with 0% LDS bank conflicts.

### Google TPU v6e (Trillium)

- TPU v6e now uses symmetric INT8-KV by default for quantized KV-cache decode. INT8-KV and E5M2-KV avoid Trillium’s slower E4M3FN VPU unpack path, reaching ~1,480–1,485 GB/s vs ~825 GB/s.
- With synthetic weights at `B=64`, Llama-3-8B Q4 reached 5,892.1 tok/s at `ctx=1024` (`cos=0.999991`) and 3,180.1 tok/s at 4K (+74.6% vs BF16-KV).
- Under the same conditions, Qwen3-8B Q4 reached 5,582.6 tok/s at `B=64`, `ctx=1024` (`cos=0.999988`) and 2,916.3 tok/s at 4K (+78.8% vs BF16-KV).
- The 48-layer Qwen3-30B-A3B Q4 decoder reached 3,384.9 tok/s at `B=64`, `ctx=1024` with synthetic weights and INT8-KV (1,070.9 GB/s, 98.5% of the HBM roof, `cos=0.999985`). At `B=1`, BF16-KV delivered 348.6 tok/s and INT8-KV delivered 344.0 tok/s. INT8-KV reached 834.4 tok/s at `B=4`, 1,420.4 tok/s at `B=16` and 2,314.8 tok/s at `B=64` with 4K context (+42.3% vs BF16-KV).
- Live tests of chunked Gated DeltaNet covered backward propagation and decode, with a reported 7.9× speedup. Segmented expert kernels delivered an 8.2× speedup in tests covering 64, 66 and 128 routes. Generated rotary embeddings now avoid strided slices and empty tails on Mosaic.
- A training step took 7.50 ms at 419.5 TFLOP/s and 1.09 million tok/s. XProf calibration with Huber regression and leave-one-group-out validation reduced selection regret by a factor of 2.98. The new `byte_coverage` breakdown separates missing, zero and filtered byte counts from active traffic.

### Compiler and verification

- The compiler estimates minimum data movement with Hong–Kung I/O bounds in `io_floor.py`. It accounts for causal scan work and reuses attention scores across GPU lanes.
- Certified algebraic rewrites can absorb projections into multi-head latent attention. In the decode test case, the expanded plan required 114× the FLOPs and 14.33× the KV bytes of the absorbed plan.
- Fusion regions now lower to executable kernels with a shared scratch arena. Training search respects backend limits, and the fusion cost model prices compute and memory continuously. The planner tracks quantized weight residency and sizes segmented expert work from route counts.
- Training plans support three tiers of protected checkpointing, Revolve recomputation and a companion `BackwardPlan`. A shared FlashDecoding representation handles grouped-query attention. The compiler streams weight repacking in kernel-sized units, fuses adjacent decoder operations and preserves rotary embedding semantics across backends.
- Hardware-specific calibration overlays use tiered counter collectors that run without PyTorch. The verifier, `doctor` checks and test suite run faster.

## [0.2.0]

See the [v0.2.0 tag](https://github.com/selkie-ml/selkie/tree/v0.2.0) for the previous release.
