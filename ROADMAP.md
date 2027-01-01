# Selkie roadmap

## Strategic Spine — The 4-Move Causal Compiler Architecture (Core Priority)

### Move 1 — Compositional Semantic Core IR

Replace the closed vocabulary of fixed LLM macro-ops and the requirement for static extents with a small intermediate representation (IR) closed under differentiation. Its primitives cover indexed contractions, semiring elementwise operations, associative scans, ragged gather/scatter, structured control flow and symbolic dependent shapes. Compose new model families, including SSMs, DiTs, ragged MoE and adaptive-depth or tree graphs, without writing O(K × B) implementations for K operations across B backends.

### Move 2 — Executable Refinement & End-to-End Compiler Ownership

Unify the analytical planner and handwritten backend engines by lowering every deployed plan through one IR for layouts, tiles and asynchronous pipelines. Hand-tuned native kernels can implement a plan only through explicit, machine-checked realization contracts.

### Move 3 — Uncertainty- & Regret-Guided Physics Selection (Constrained by Compositional Correctness)

Use partial identification to bound plausible costs when the evidence cannot distinguish schedules. Feed live backend compiler diagnostics (register use, spills, occupancy and VMEM) and hardware counters into physics-guided selection. Track realized decision regret against the best feasible alternative. Constrain selection with compositional, end-to-end proofs of numerical error and margin-aware correctness. Isolated empirical samples cannot establish those guarantees.

### Move 4 — Staged Dynamic Resource Ownership

Keep tile invariants static and manage resource ownership at runtime. Use block tables to virtualize KV and SSM arenas, copy-on-write radix pools to share prefixes and ragged execution to handle variable lengths. This separation is a prerequisite for dynamic multi-request serving and irregular training.

Selkie orders work by dependency. Graph semantics define what the compiler can lower, realization contracts define which schedules it can check, and verified tiles provide the basis for dynamic execution. Each move lands incrementally, preserving existing static isolation checks, explicit backend boundaries and current `v0.4.x` serving and planning workflows. Experimental learning (`--learn` / `selkie tune`) stays off by default.

### Gauge-Rescaling Monoid & FlashAttention-Class Algebraic Synthesis (Post-Move 1 + Move 2)

Once Move 1 (Compositional Semantic Core IR) and Move 2 (Executable Refinement) land, Selkie adds general **semidirect-product gauge-rescaling monoid lifting** to automatically derive $O(N^2) \to O(N)$ online streaming kernels from naive mathematical specifications — without handwritten attention-specific templates:

- **Core primitives:** `GaugeMonoidReduce` lifts reductions over rescalable states into associative streaming operators, and `TileRecurrenceSpec` describes tiled state updates independent of target hardware.
- **Differentiation & reuse:** Post-VJP Fubini reordering and forward-SSA common-subexpression elimination transform naive forward and backward graphs into fused streaming passes (including FlashAttention-1/2 forward and backward identities such as `D = rowsum(dO * O)`).
- **Proof-carrying lowering:** Contractive `ProofKernel` induction verifies online-vs-naive numerical equivalence across tile steps, while declarative per-ISA tile skeletons emit backend kernels from the same verified recurrence.
- **Target kernel families:** Automatically derives FlashAttention-1/2 (forward and backward), fused `lm_head` cross-entropy, Norm+GEMM, linear-attention/SSM scans, and attention sinks modeled cleanly as monoid seeds.

**Anti-Mirage PoC Gate** (required before promotion beyond prototype):
- Zero attention-specific names inside the lowering pass.
- 128K-vocab fused cross-entropy + backward lowered into 1 kernel with `0` materialized `O(BV)` bytes.
- GQA + logit softcap + attention sink + dual-value VJP lowered in `O(N)` intermediate memory.
- At least `4/6` held-out non-attention operator families eliminate their major intermediate buffers automatically.

## Planned for v0.5.0

- **Select program flow and data representation together.** Represent code, schedule tapes, lookup tables and layouts jointly in `CoreIR`. Use monotonic promotion within each workload regime so a candidate replaces the current plan only when it improves that regime.
- **Model CPU and GPU address translation together.** Probe the CPU and GPU translation hierarchy in under 50 ms. Account for TLB capacity, page-table walkers and contention in the shared system-level cache (SLC). Use monolithic slab allocation and non-temporal load hints (`.cs` and `ldnp`) to limit interference.
- **Combine multi-axis dynamic sparsity with lossless self-speculation.** Use page-block KV indexers and lookahead block-neuron sparsity at `B=1..4`, then switch to grouped execution at `B>=16`. Use bit-plane escalation to increase precision and verify sparse proposals against the full model without retraining.
- **Lower CoreIR directly to GPU and TPU serving kernels.** Expand native GPU serving from five families to all 18+ CoreIR families, including Gemma 3/4, gpt-oss-120b and Inkling-2-Mini.

## Ongoing compiler work

- **Reuse robust search guidance from v0.5.0 → v0.6.0.** Use [`RobustInsightBank`](docs/ROBUST_INSIGHTS_SPEC.md) (`selkie.insights.v1`) to share candidate rankings, conditional pruning rules and regret bounds between `selkie compile --calibrate` (`<= 1 min`) and `selkie distill` (`<= 1 hr`). Keep hardware tables immutable and retain the canonical plan.
- **Hot/Cold Tiered Weight Consolidation (v0.5.0 → v0.6.0).** Keep ~50% of cold weights in host RAM or NVMe Flash using activation×sensitivity reordering, hardware-cost-guided light KL consolidation training, 1-layer lookahead asynchronous prefetch, and `Rare5`/needle retention gates.
- **Unified optimal hardware utilization & kink-free Pareto compilation.** Implement barrier-drain-aware split-K, transposed-operand MMA and exact centered dequantization.
- **Opt-in fast local hardware learning mode.** Keep `--learn` / `selkie tune` off by default. Make evidence caching order-invariant, prevent roof-probe transfer from poisoning local evidence and require anytime-valid monotonic promotion.
- **General contraction register-tile prologue/epilogue fusion.** Transform inputs and outputs in registers to avoid materializing intermediate tensors.
- **Shared-prefix cascade attention & bitmasked speculative-tree factoring.** Reuse attention over shared prefixes and encode branch visibility with bitmasks.
- **I/O-optimal red-blue pebble selective rematerialization.** Choose which activations to recompute on training graphs to minimize data movement within a memory budget.
- **Bounded e-graph algebraic rewrite discovery.** Search equivalent expressions under two-tier numerical error budgets.
- **Deep CPU & SIMD/SME2/LUT optimization.** Target matrix extensions, zero-multiply low-bit table lookup, dynamic sparsity and cache-aware streaming.
- **Formal correctness proof infrastructure.** Require proof-carrying rewrites and layout bijections, static floating-point and quantization error bounds, and static verification of kernel race freedom, uniformity and bounds.
- **Zero-byte symbolic config tracing.** Trace 8B–51B Hugging Face configurations in 35–123 ms without downloading or materializing weight tensors.

## Explicitly Scoped Out Until the Core Spine Is Solid (Deliberate Non-Goals for Now)

- **General multi-node distributed SPMD compilation.** Mesh compilers that coordinate collectives and compute across nodes for tensor, pipeline and expert parallelism (TP/PP/EP) over RDMA.
- **Multi-tenant cloud HTTP serving orchestration.** Fleet-scale disaggregated prefill/decode pools and cloud request routers.
- **Turnkey general training engine.** Arbitrary caller-owned distributed optimizer loops, global clipping and transactional checkpointing.

Adding these systems before Moves 1–4 land would multiply backend execution stacks that bypass the compiler. Once the four moves are in place, each system can compose the same graph semantics, execution contracts, correctness guarantees and resource management without a separate engine.
