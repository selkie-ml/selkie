# Changelog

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

- The 48-layer Qwen3-30B-A3B decoder reached 3,256 tok/s, up 19% with 46% fewer operations. It delivered 349 tok/s at batch size 1 and 2,104 tok/s at 4K context.
- FP8 KV-cache decode reached 4,993 and 2,366 tok/s for Llama and 4,696 and 2,154 tok/s for Qwen3 across the two benchmark settings. Batched FP8 decode on the matrix unit ran 3.75× faster in Pallas.
- Vector-unit conversion to BF16 depended on the input format. E4M3FN reached 823 GB/s, E5M2 reached 1,510 GB/s and INT8 reached 1,481 GB/s.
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
