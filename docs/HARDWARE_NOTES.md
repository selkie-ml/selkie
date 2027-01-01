# Hardware Notes

These notes record verified silicon behavior and instruction set quirks that inform Selkie’s backends and hardware probes. They explain how the measurements guide kernel selection across batch sizes, weight formats and accumulator types.

## Apple Silicon (M5 Ultra / T6050) — Native SME2 `LUTI2`/`LUTI4` & Non-Uniform Codebooks (`V16`)

### 1. Platform

The Apple M5 Ultra (`Mac17,15`, T6050) had 256 GiB of unified memory, a 16,384 B page size and a 128 B cache line (`HW_CACHELINE`). The tests ran on Darwin 27.3.0 with Apple clang 21.0.0. Both `RDSVL` and the `sme_max_svl_b` value from `sysctl` confirmed a streaming vector length of 64 bytes (`SVL = 64 B`).

The CPU has 36 physical and 36 logical cores, with six cores per L2 cluster and no Efficiency tier.

| Core type | Cores | L1I per core | L1D per core | L2 per cluster | Total L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Super | 12 | 192 KiB | 128 KiB | 16 MiB | 32 MiB |
| Performance | 24 | 128 KiB | 64 KiB | 8 MiB | 32 MiB |

The 64 MiB aggregate L2 is split across six independent clusters. A single cluster cannot use the full capacity.

`UI` denotes worker threads running at `USER_INTERACTIVE` QoS. macOS does not provide hard CPU core pinning. Static NEON read streams reached **663.07 GB/s** for the 64 MiB read proxy (34 UI) and **469.28 GB/s** for the 512 MiB DRAM read reference (35 UI).

All GB/s and TOP/s figures use decimal units. Capacities use binary KiB, MiB and GiB. One multiply-accumulate counts as two operations (1 MAC = 2 ops).

### 2. Undocumented Native `SME2 LUTI2` / `LUTI4` Execution

Both baseline SME2 instructions executed natively in streaming mode using the 64-byte `ZT0` lookup table. Both probes returned signal `0`.

| Instruction | Mismatches with 32-bit slots | Mismatches with a linear byte table |
| --- | ---: | ---: |
| `LUTI2` (`x4`) | **0/256** | 189/256 |
| `LUTI4` (`x2`) | **0/128** | 121/128 |

For these byte lookups, only the low byte of each 32-bit `ZT0` slot was required. Repeating the same byte four times per slot also worked.

**Feature reporting.** On this machine, macOS `sysctl` reported `FEAT_LUT = 0` and `FEAT_SME_LUTv2 = 0`. The 64-byte `ZT0` register and baseline `LUTI2` and `LUTI4` instructions belong to [core SME2](https://developer.arm.com/community/arm-community-blogs/b/architectures-and-processors-blog/posts/part4-arm-sme2-introduction). They do not require the optional `SME_LUTv2` extension.

**Probe rule.** Always run streaming `LUTI2` and `LUTI4` directly in a signal-guarded child process. Do not gate baseline support solely on either `sysctl` flag. Compiler macros and accepted compiler flags alone cannot establish hardware support.

### 3. Measured `LUTI` & `ZT0` Throughput

`LUTI` rates count billions of byte results per second (GB/s of output). For `ldr_zt0`, GB/s measures bytes loaded into the 64-byte table.

| Operation | 1 UI | 6 UI | 12 UI | 36 UI |
| --- | ---: | ---: | ---: | ---: |
| `luti2_x1` | 268.48 | 1,452.91 | 1,602.54 | 1,300.74 |
| `luti2_x2` | 267.97 | 1,608.95 | 1,617.60 | 1,603.84 |
| `luti2_x4` | 267.99 | 1,610.96 | 1,603.60 | 932.13 |
| `luti4_x1` | 267.72 | 1,454.34 | 1,598.86 | 1,593.53 |
| `luti4_x2` | 268.05 | 1,616.33 | 1,618.03 | 1,020.45 |
| `ldr_zt0` | 128.49 | 745.88 | 785.49 | 232.09 |

- **1 UI.** `luti2_x1` reached **268.48 GB/s**, `luti4_x2` **268.05 GB/s** and `ldr_zt0` **128.49 GB/s**. The load issue rate corresponds to **0.4981 ns** per streamed 64-byte table. The test did not measure dependency latency.
- **12 UI.** `luti4_x2` reached **1,618.03 GB/s**, `luti2_x2` **1,617.60 GB/s** and `ldr_zt0` **785.49 GB/s**. The worker count matches the number of Super cores, but placement was up to the scheduler.

Throughput saturated around 6–12 UI workers. At 36 UI, throughput fell most sharply for `ldr_zt0`, `luti4_x2` and `luti2_x4`.

### 4. Kernel Impact (`LUTI4 + SMOPA` vs `NEON SDOT`)

The `4096×4096` Q4 tests used 4-bit weights, one FP16 scale per 64 weights and 8-bit A8 activations. At `B=16` with 36 workers, repeated runs gave median end-to-end times of **125.50 µs** for `LUTI4 + SMOPA` (`L36`) and **281.04 µs** for `NEON SDOT` (`D36`), a **2.24×** speedup.

The fastest kernel depended on batch size.

- **`B=1`.** `NEON SDOT` was fastest at **12.58 µs** (708.3 GB/s). A single token uses only one row of a 16-row `SMOPA` tile.
- **`B=64`.** `LUTI4 + SMOPA` and `shift + SMOPA` effectively tied, with repeated medians of **456.71 µs** and **456.50 µs** respectively.
- **`B=256`.** `LUTI4 + SMOPA` reached **4.922 TOP/s**.

**Numerical verification.** Across all 1,893 low-bit measurements, comparison with an independent INT64/FP64 reference gave a worst normalized arithmetic RMSE of **3.12e-7** and a maximum absolute error of **1.05e-5**. For `4096×4096` Q4 at `B=1`, arithmetic RMSE was `2.28e-7`. Quantizing the activations from FP32 to A8 introduced `0.01287` RMSE on its own.

### 5. Zero-Overhead Non-Uniform Vector Quantization (`V16`)

`V16` uses each 4-bit index to select one of 16 arbitrary signed-byte centroids. At `4096×12288`, the indices, one FP16 scale per 64 weights and a 16-byte non-uniform codebook per layer occupy **26,738,704 bytes** (4.250003 bits/weight). Uniform Q4 occupies 26,738,688 bytes.

At `B=1` with 36 workers, the two formats had nearly identical timings on the `4096×12288` shape used for `gate` and `up` projections.

| Weight format and kernel | Effective bandwidth | Time | Throughput |
| --- | ---: | ---: | ---: |
| `V16` (`TBL1 + SDOT`) | **871.9 GB/s** | **30.67 µs** | **3.282 TOP/s** |
| Uniform Q4 (`SDOT`) | 869.2 GB/s | 30.76 µs | 3.272 TOP/s |

On `4096×4096` at the same batch size and worker count, `V16` reached 695.5 GB/s (12.82 µs) and uniform Q4 reached 708.3 GB/s (12.58 µs).

**Cache reuse.** The `4096×12288` weight panel occupies about 25.5 MiB and fits within the 64 MiB aggregate L2. Repeated calls can reuse cached weights, so effective bandwidth can exceed the 512 MiB DRAM read reference of 469.28 GB/s.

**Compiler takeaway.** Use byte-table gathers (`TBL1` or `LUTI4` with `ZT0`) for 16-entry codebooks built with K-means or scalar quantization. On this CPU, the lookup added little or no time relative to uniform Q4. It avoids the extra dequantization arithmetic that GPU kernels can incur. These runs included no direct GPU Q4/VQ timing comparison.

### 6. Companion Verified M5 Ultra ISA & Precision Notes

| `sysctl` value | Features |
| --- | --- |
| `1` | `SME`, `SME2`, `SME2p1`, `SME_F16F16`, `SME_B16B16`, `SME_F64F64`, `SME_I16I64`, `SVE_B16B16`, `FP16`, `BF16`, `EBF16`, `DotProd`, `I8MM` |
| `0` | `FEAT_LUT`, `SME_LUTv2`, `FP8`, `SME_F8F16`, `SME_F8F32` |

These reports do not establish execution of any `SME2p1`-only opcode or FP8 arithmetic.

**Streaming mode.** Non-streaming SVE `PTRUE + BFMLA` raised **`SIGILL`** (signal 4) in an isolated child process. The streaming counterpart executed cleanly. Reading `CTR_EL0` also trapped. Keep SVE/SME vector kernels in streaming SME mode on this machine.

**Accumulator precision.** A `2048×2048` GEMM with 24 UI workers compared `ZA16` and `ZA32` accumulators. Parentheses give the higher-precision figures where available.

| Input → accumulator | Tile | TOP/s | Worst normalized RMSE |
| --- | --- | ---: | ---: |
| `BF16→BF16` | `ZA16` | **11.30** (11.295) | **7.38%** (7.382%) |
| `FP16→FP16` | `ZA16` | **11.01** (11.013) | **0.951%** |
| `BF16→F32` | `ZA32` | **5.70** (5.703) | **6.84e-7** |
| `FP16→F32` | `ZA32` | **5.72** (5.716) | — |
| `S8→S32` | `ZA32` | **11.65** (11.654) | **0** (exact) |

Default to FP32 or INT32 accumulators. Use `ZA16` only after verifying that draining partial sums into FP32 in chunks meets the workload’s numerical requirements.

**Measurement scope.** These CPU microbenchmarks used no hard core pinning. They did not isolate system-level cache (SLC) capacity, compare GPU Q4 and VQ kernels directly, or measure power draw (watts) or die area.

### 7. Additional Apple M5 Ultra SME2 Execution & Scheduling Findings

- **Peak outer-product throughput.** Sustained SME2 outer-product kernels reached **171 TOP/s** on M5 Ultra.
- **Streaming-mode scalar penalty (`SM=1`).** Executing scalar control or integer bookkeeping inside `smstart`/`smstop` incurs a **72.7×** slowdown relative to non-streaming mode. Keep scalar loops, index arithmetic, and control flow outside streaming regions and enter streaming mode strictly around vectorized tile kernels.
- **Callee-saved FP register zeroing.** Entering or exiting streaming mode (`smstart`/`smstop`) zeroes the AAPCS64 callee-saved vector low-64 lanes **`d8–d15`**. Preserve any live `d8–d15` state across streaming transitions (or isolate streaming code behind a boundary compiled with SME ABI awareness).
- **Heterogeneous core stragglers.** Across the 12 Super + 24 Performance cores, static work partitioning suffered a **612–890 µs** straggler spread. Switching to dynamic work stealing collapsed the tail spread to **18–29 µs**.
- **Cold DRAM 16-entry BF16 palette streaming.** Cold 1 GiB streaming with a 16-entry BF16 palette lookup sustained **588 GB/s** from unified memory.

## Intel Xeon 6 (Granite Rapids) — AMX Tile Transitions

On Intel Xeon 6 (Granite Rapids), interleaving AMX tile instructions with AVX-512 vector work measured a **1.003×** transition overhead. On this microarchitecture, AMX tiles can be freely interleaved with AVX-512 epilogues and elementwise passes without material transition penalty.

## NVIDIA Ada (`sm_89`) & Blackwell (`sm_103a`) — Subnormals & Bit-Plane MMA

- **Subnormal MMA precision.** Both Ada (`sm_89`) and Blackwell (`sm_103a`) exhibit zero-FTZ (gradual underflow) behavior in MMA paths tested without flush-to-zero enabled. Quantized and low-bit scaling checks should account for subnormal preservation rather than assuming FTZ truncation.
- **1-bit bit-plane MMA.** On Blackwell (`sm_103a`), `mma.b1` is software-emulated at **8.77 TOP/s**, **217× slower** than the Ada L4 at **1,900.5 TOP/s**. Account for emulation when selecting binary dot-product kernels.
- **Tensor Core throughput.** On B300 MIG, legacy warp-level MMA peaked at 70.0 TFLOPS. Native `tcgen05` paths sustained 186–238 TFLOPS.
- **Loop dispatch.** CUDA 13 Graph conditional `WHILE` nodes took 4.14 µs/it. A flat bytecode tape took 0.84 µs/it in the same test.

## Apple M5 Ultra (`apple10`) — Matrix throughput and address translation

`BMOPA` sustained 165–171 TOP/s. With 16 KiB pages, the measured L1 TLB held 128 entries and the L2 TLB held 2,048 entries. These cover 2 MiB and 32 MiB respectively.

## Streaming loads and page tables

In cache-thrashing tests, GPU `.cs` streaming loads provided 100% L2 and page table entry (PTE) protection. ARM64 `ldnp` non-temporal loads provided 84–115% PTE protection relative to the reference workload. These figures describe the measured workloads and depend on the access pattern.

## Structured transforms and precision recovery

The structured transform tests covered Kronecker transforms at `R65`, `R128` and `R16384`. Reverse-Ozaki split-precision tests used `FP16 R1024` and `BF16 R255` to recover precision from lower-precision products.

## AMD Instinct MI300X (`gfx942`) — FP8 Format Conversion Invariant

MI300X hardware FP8 uses **`E4M3FNUZ`** (exponent bias **8**, `0x80` encodes `NaN`, no negative zero `-0.0`), whereas Hugging Face checkpoints commonly store **`E4M3FN`** (exponent bias **7**). Always apply the explicit format and scale conversion invariant when loading or exporting FP8 tensors between `E4M3FN` checkpoints and native `gfx942` `E4M3FNUZ` kernels (bias adjustment and `0x80` / `-0.0` handling).

## Google Cloud TPU v6e (Trillium) — Multi-Step Decode Burst & Q4 Streaming Wall

Dispatching single-step decode kernels from the host hides the memory roof behind host launch overhead. Grouping **`k=16`** consecutive decode steps into a multi-step decode burst eliminates the host dispatch gap down to **0.001 ms**, exposing the true **`1,085 GB/s`** Q4 DRAM streaming wall (**3.68 ms** per step for an 8B model with `g64` group quantization).

Single-queue Pallas `grid=(1,)` kernels issuing `make_async_copy` HBM transfers peak around **`1,081 GB/s`**, whereas XLA's multi-engine HBM streaming path sustains **`1,481 GB/s`**. Decode and bandwidth-bound paths should account for this single-queue DMA ceiling when comparing Pallas loops against XLA-scheduled streaming.
