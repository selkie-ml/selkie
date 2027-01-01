"""CPU planning and standalone CUDA C++17 training primitives.

The tape names each weight gradient separately, including repeated writes.
CuTe tiles describe the native layout. The toolkit-only implementation breaks
each CTA tile into warp MMA fragments, including on Hopper and Blackwell.
"""
from dataclasses import dataclass, replace
from typing import NamedTuple

from ...autodiff import (
    OptimizerSpec, RematPlan, ShardingPlan, TrainingGraph, _PE6_COEFFS, verify_training_graph,
)
from ...contracts import OrderPolicy, require
from ...lower.sharding import valid as valid_mesh
from ...ops import OpKind
from ...train_sim import _Ref, _graph_fingerprint, _layout
from .emit import (
    _FP8_GUARD, _mma, arch_supports_bf16, arch_supports_fp8,
    arch_supports_pdl, emit_cute_dsl_descriptor,
)
from .ops_cuh import _VERIFY_ZERO


@dataclass(frozen=True, slots=True)
class CuteTrainingDescriptor:
    op_id: str
    phase: str
    op_kind: str
    arch: str
    shape: tuple[int, ...]
    codec: str
    cta_tile: tuple[int, int, int]
    mma_atom: str
    smem_swizzle: str
    smem_bytes: int
    threads: int
    uses_pdl: bool
    uses_fp8: bool
    accum_dw: bool
    fsdp_overlap_stream: str | None
    # Per-operand order matters for VJPs with mixed overwrite and add modes.
    dx_writes: tuple[tuple[str, bool], ...]
    # For an independent matrix dW, the dX before which its inputs are ready.
    dw_fork: str | None = None

    @property
    def accum_dx(self) -> bool:
        """Beta for the first (or only) activation destination."""
        return bool(self.dx_writes and self.dx_writes[0][1])


class _Fence(NamedTuple):
    kind: str
    weight: str
    op_id: str
    placement: str
    axis: str


@dataclass(frozen=True, slots=True)
class CuteTrainingPlan:
    model_name: str
    arch: str
    codec: str
    descriptors: tuple[CuteTrainingDescriptor, ...]
    remat_ops: tuple[str, ...]
    sharding: ShardingPlan
    pdl_edges: tuple[tuple[str, str], ...]
    fsdp_events: tuple[_Fence, ...]
    estimated_smem_peak_bytes: int
    opt: OptimizerSpec


def _check_target(arch, codec, pdl):
    require(arch_supports_bf16(arch), "BF16 training requires sm80 or later")
    require(codec in ("bf16", "fp8"), "expected bf16 or fp8 training")
    require(codec != "fp8" or arch_supports_fp8(arch), "scaled FP8 requires sm89 or later")
    require(not pdl or arch_supports_pdl(arch), "PDL requires sm90 or sm100 or sm103")


def _replay_schedule(graph, ids):
    """Recompute each requested forward value before its first reverse read."""
    ops = {op.op_id: op for op in graph.forward_ops}
    require(len(set(ids)) == len(ids) and set(ids) <= ops.keys(), "invalid remat operation")
    producers = {t.name: key for key in ids for t in ops[key].outputs}
    deadline = {}
    for i, bwd in enumerate(graph.backward_ops):
        if bwd.fwd_op_id in ids:
            deadline.setdefault(bwd.fwd_op_id, i)
        for x in bwd.saved:
            if x in producers:
                deadline.setdefault(producers[x], i)
    for key in reversed(ops):
        if key in deadline:
            for x in ops[key].inputs:
                if x in producers:
                    parent = producers[x]
                    deadline[parent] = min(deadline.get(parent, deadline[key]), deadline[key])
    require(len(deadline) == len(ids), "unreachable remat operation")
    schedule = {}
    for op in graph.forward_ops:
        if op.op_id in deadline:
            schedule.setdefault(deadline[op.op_id], []).append(op)
    return schedule


def emit_cuda_training_plan(graph: TrainingGraph, remat: RematPlan | None = None,
                            sharding: ShardingPlan | None = None, *, arch="sm90",
                            codec="bf16", pdl=True) -> CuteTrainingPlan:
    """Plan all visits and one optimizer dispatch per canonical parameter.

    EP partitions tokens and experts. FSDP packs whole Muon matrices and
    whole experts within each EP shard into owner buckets. Dense gradients
    are summed over EP too.
    The callback must normalize CE by the global count of valid targets.
    """
    _check_target(arch, codec, pdl)
    verify_training_graph(graph)
    require(not remat or not remat.revolve_actions, "CUDA training does not support Revolve schedules")
    shards = sharding or ShardingPlan()
    # Match the simulator's implicit stage 3 for an FSDP mesh.
    mesh = replace(shards, zero_stage=3) if (type(shards.fsdp) is int and shards.fsdp > 1
            and type(shards.zero_stage) is int and shards.zero_stage == 0) else shards
    require(valid_mesh(graph, mesh), "invalid CUDA mesh for training batch or experts")
    require(mesh.tp == mesh.pp == mesh.cp == 1 and mesh.zero_stage in (0, 3)
            and not mesh.offload_ema_to_host, "CUDA supports DP, stage-3 FSDP and EP only")
    require(shards.pe6_sharding_mode == "expert_and_whole_matrix",
            "CUDA PE6 requires whole matrices or whole experts")
    if remat and (remat.graph_fingerprint or remat.batch_size or remat.seq_len or remat.sharding):
        require(remat.batch_size == graph.batch_size and remat.seq_len == graph.seq_len
                and remat.graph_fingerprint == _graph_fingerprint(_Ref(graph))
                and remat.sharding == _layout(graph, mesh),
                "CUDA rematerialization plan does not match training graph or sharding")
    ids = remat.recompute_op_ids if remat else ()
    replay = _replay_schedule(graph, ids)
    weights = {w.name: w.shape for w in graph.canonical_weights}
    groups = {w: g for g in graph.optimizer_groups for w in g.weights}
    reverse = {b.fwd_op_id: b for b in graph.backward_ops}
    fwd = {o.op_id: o for o in graph.forward_ops}
    remaining = {name: len(visits) for name, visits in graph.grad_accum_map}
    written_dx = set()
    experts = {t.canonical_weight for b in graph.backward_ops if b.op is OpKind.GroupedMoE
               for t in b.grad_weights[:2]}
    placement = {}
    for w, shape in weights.items():
        bucket = groups[w].bucket
        if w in experts:
            require(shape[0] % (shards.ep * shards.fsdp) == 0,
                    "EP and FSDP must divide each bank into whole experts")
            placement[w] = "expert"
        else:
            placement[w] = "whole_matrix" if bucket == "muon_2d" else "flat"

    descriptors, edges, events = [], [], []
    gathered = set()
    previous = set()

    def append(key, phase, kind, shape, *, inputs=(), outputs=(), accum=False, fence=False,
               dw_fork=None, fork_point=False):
        nonlocal previous
        native = emit_cute_dsl_descriptor(kind, arch, shape, codec, pdl_overlap=pdl)
        # A stream wait between launches breaks a programmatic dependency.
        if pdl and not fence and not fork_point and previous.intersection(inputs):
            edges.append((descriptors[-1].op_id, key))
        dx_writes = []
        if phase == "dx":
            for name in outputs:
                dx_writes.append((name, name in written_dx))
                written_dx.add(name)
        previous = set(outputs)
        descriptors.append(CuteTrainingDescriptor(
            key, phase, kind, arch, shape, codec, native.cta_tile, native.mma_atom,
            native.smem_swizzle, native.shared_bytes, native.threads, False,
            native.uses_fp8, accum, "comm_stream" if fence else None, tuple(dx_writes), dw_fork))

    def forward(op, phase):
        key = op.op_id if phase == "fwd" else "remat." + op.op_id
        fence = False
        if shards.fsdp > 1 and op.op_id in reverse:
            for w in dict.fromkeys(t.canonical_weight for t in reverse[op.op_id].grad_weights):
                if w in gathered and shards.hoist_loop_fsdp:
                    continue
                events.append(_Fence("AllGather", w, key, placement[w], "fsdp"))
                gathered.add(w)
                fence = True
        # CE's scalar loss is produced by a tiled vocabulary projection.
        shape = op.outputs[0].shape or (graph.batch_size * graph.seq_len, graph.spec.vocab,
                                        graph.spec.d_model)
        append(key, phase, op.op.value, shape, inputs=op.inputs,
               outputs=(t.name for t in op.outputs), fence=fence)

    for op in graph.forward_ops:
        forward(op, "fwd")
    for i, bwd in enumerate(graph.backward_ops):
        for op in replay.get(i, ()):
            forward(op, "remat")
        op = fwd[bwd.fwd_op_id]
        # Only a plain one-input projection has a certified independent matrix
        # VJP. Keep fused heads, rotations, bias reductions and mixed VJPs serial.
        attrs = dict(op.attrs)
        fork = (bwd.op is OpKind.Linear and len(bwd.grad_inputs) == len(bwd.grad_outputs) == 1
                and bwd.saved == op.inputs and len(op.inputs) == 1
                and len(op.outputs) == 1 and len(attrs.get("segments", ())) <= 1
                and bool(bwd.grad_weights) and len(weights[bwd.grad_weights[0].canonical_weight]) == 2
                and not any(attrs.get(k) for k in ("softcap", "rot128", "fjepa")))
        append(bwd.op_id, "dx", bwd.op.value, op.outputs[0].shape or (
            graph.batch_size, graph.seq_len, graph.spec.d_model),
            inputs=(*bwd.grad_inputs, *bwd.saved), outputs=bwd.grad_outputs, fork_point=fork)
        visits = {}
        for index, target in enumerate(bwd.grad_weights):
            w = target.canonical_weight
            visits[w] = visits.get(w, 0) + 1
            key = bwd.op_id + ".dw." + w
            if visits[w] > 1:
                key += f".visit{visits[w]}"
            remaining[w] -= 1
            start = len(events)
            if not remaining[w] and shards.fsdp > 1:
                events.append(_Fence("ReduceScatter", w, key, placement[w], "fsdp"))
            if not remaining[w] and shards.ep > 1 and placement[w] != "expert":
                events.append(_Fence("AllReduce", w, key, placement[w], "ep"))
            if not remaining[w] and shards.dp > 1:
                events.append(_Fence("AllReduce", w, key, placement[w], "dp"))
            append(key, "dw", bwd.op.value, weights[w], accum=target.accumulate,
                   fence=len(events) > start, dw_fork=bwd.op_id if fork and index == 0 else None)
    for w, shape in weights.items():
        append("opt." + w, "opt", groups[w].algo, shape, fence=bool(events))
    require(len({d.op_id for d in descriptors}) == len(descriptors), "duplicate CUDA dispatch")
    linked = {key for edge in edges for key in edge}
    descriptors = tuple(replace(d, uses_pdl=True) if d.op_id in linked else d for d in descriptors)
    return CuteTrainingPlan(graph.spec.name, arch, codec, descriptors, ids, shards,
                            tuple(edges), tuple(events), max(d.smem_bytes for d in descriptors), graph.opt)


_GEMM = r"""
// Row major X[M,K], W[N,K], dY[M,N]. FP8 is E4M3 with one dequantization
// scale per operand. Store FP32 so revisited weights never round partial dW.
using Input = @input;
constexpr int TM = @tm, TN = @tn, TK = @tk, THREADS = @threads;
constexpr int WARPS = THREADS / 32, FRAGS = (TM/16)*(TN/8)/WARPS;
constexpr int WARPS_M = (WARPS >= 2 && TM >= 32) ? 2 : 1;
constexpr int WARPS_N = WARPS / WARPS_M;
constexpr int WM_TILES = (TM / 16) / WARPS_M;
constexpr int WN_TILES = (TN / 8) / WARPS_N;
static_assert(TK * sizeof(Input) == 32 && FRAGS > 0 && WM_TILES * WN_TILES == FRAGS);

// CuTe Swizzle<3,4,3> on byte addresses, expressed in 32-bit words.
// Bits [1:0] are untouched, so 16-byte (4-word) aligned chunks stay contiguous.
__device__ inline int swizzle(int i) { return i ^ ((i >> 3) & 28); }
// Conflict-free 16B-chunk swizzle for 128B (8-chunk) non-transposed rows and transposed tiles.
__device__ __forceinline__ int sw_nt128(int row, int c16) { return row * 8 + (c16 ^ (row & 7)); }
__device__ __forceinline__ int sw_t(int k, int c16, int tile_c16) {
    int mask = (tile_c16 >= 8) ? 7 : 3;
    return k * tile_c16 + (c16 ^ (k & mask));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
// Load 16(row) x 32(k) transposed FP8 tile via ldmatrix.x4.trans + warp-shuffle/prmt byte transpose.
__device__ __forceinline__ void load_fp8_T_16x32(
        uint32_t (&out)[4], const uint4* s_c16, int r_base, int k0, int lane, int tile_c16) {
    const int g = lane >> 2, j = lane & 3;
    const int lk = k0 + (lane >> 3) * 8 + (lane & 7);
    const int lc = r_base >> 4;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_c16[sw_t(lk, lc, tile_c16)]));
    uint32_t u[4];
    ldmatrix_x4_trans(u, addr);
    uint32_t e[4];
    const uint32_t sel = (j & 1) ? 0x7531u : 0x6420u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t peer = __shfl_xor_sync(0xffffffffu, u[i], 1);
        uint32_t lo = (j & 1) ? peer : u[i];
        uint32_t hi = (j & 1) ? u[i] : peer;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(e[i]) : "r"(lo), "r"(hi), "r"(sel));
    }
    const int src0 = ((g >> 1) << 2) | ((j & 1) << 1) | (g & 1);
    const int src1 = src0 + 16;
    uint32_t a0_lo = __shfl_sync(0xffffffffu, e[0], src0);
    uint32_t a0_hi = __shfl_sync(0xffffffffu, e[1], src0);
    out[0] = (j < 2) ? a0_lo : a0_hi;
    uint32_t a1_lo = __shfl_sync(0xffffffffu, e[0], src1);
    uint32_t a1_hi = __shfl_sync(0xffffffffu, e[1], src1);
    out[1] = (j < 2) ? a1_lo : a1_hi;
    uint32_t a2_lo = __shfl_sync(0xffffffffu, e[2], src0);
    uint32_t a2_hi = __shfl_sync(0xffffffffu, e[3], src0);
    out[2] = (j < 2) ? a2_lo : a2_hi;
    uint32_t a3_lo = __shfl_sync(0xffffffffu, e[2], src1);
    uint32_t a3_hi = __shfl_sync(0xffffffffu, e[3], src1);
    out[3] = (j < 2) ? a3_lo : a3_hi;
}
#endif

template<bool TransA, bool TransB>
__device__ void matmul(const Input* A, const Input* B, float* out,
                      int M, int N, int K, float scale, int beta) {
    // 2-stage 128B-wide K pipeline (48 KiB static smem for TM=64, TN=128):
    // 100% 128B coalesced cp.async.cg for fwd, dx, AND dw with 1 barrier per 4*TK.
    constexpr int K_MULT = 4;
    constexpr int TK_STAGE = TK * K_MULT;
    constexpr int K_C16 = (TK_STAGE * sizeof(Input)) / 16; // 8 (128B)
    constexpr int A_C16 = TM * K_C16;
    constexpr int B_C16 = TN * K_C16;
    __shared__ __align__(16) uint4 smem[2][A_C16 + B_C16];
    const int tid = threadIdx.x, lane = tid & 31, group = lane >> 2, j = lane & 3;
    const int warp = tid >> 5, wm = warp / WARPS_N, wn = warp % WARPS_N;
    const size_t m = size_t(blockIdx.y) * TM, n = size_t(blockIdx.x) * TN;
    float acc[FRAGS][4] = {};
    constexpr int pack = 4 / sizeof(Input);
    auto mma_stage_scalar = [&](const uint32_t* p) {
        uint32_t a_reg[WM_TILES][4];
        #pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            int x = ((wm * WM_TILES + mi) * 16 + group) * 8 + j;
            a_reg[mi][0] = p[swizzle(x)];
            a_reg[mi][1] = p[swizzle(x + 64)];
            a_reg[mi][2] = p[swizzle(x + 4)];
            a_reg[mi][3] = p[swizzle(x + 68)];
        }
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            int y = (TM + (wn * WN_TILES + ni) * 8 + group) * 8 + j;
            uint32_t b[2] = {p[swizzle(y)], p[swizzle(y + 4)]};
            #pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                uint32_t a[4] = {a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3]};
                float* c = acc[mi * WN_TILES + ni];
@mma
            }
        }
    };
    wait_dependency();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int A_TILE_C16 = (TM * sizeof(Input)) / 16;
    constexpr int B_TILE_C16 = (TN * sizeof(Input)) / 16;
    constexpr int ELEMS_PER_C16 = 16 / sizeof(Input);
    const bool a_async = ((reinterpret_cast<size_t>(A) & 15u) == 0)
        && (((TransA ? size_t(M) : size_t(K)) * sizeof(Input)) & 15u) == 0;
    const bool b_async = ((reinterpret_cast<size_t>(B) & 15u) == 0)
        && (((TransB ? size_t(N) : size_t(K)) * sizeof(Input)) & 15u) == 0;
    const bool use_async = (K > 0) && a_async && b_async && (WN_TILES % 2 == 0)
        && (A_TILE_C16 >= 4) && (B_TILE_C16 >= 4);
    if (use_async) {
        auto issue = [&](int stage, size_t k_off) {
            uint4* sA = smem[stage];
            uint4* sB = smem[stage] + A_C16;
            #pragma unroll
            for (int idx = tid; idx < A_C16; idx += THREADS) {
                if constexpr (!TransA) {
                    int r = idx / K_C16, c = idx % K_C16;
                    size_t row = m + r, col = k_off + size_t(c) * ELEMS_PER_C16;
                    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[sw_nt128(r, c)]));
                    uint32_t sz = (row < size_t(M) && col < size_t(K)) ? 16u : 0u;
                    const void* gptr = sz ? static_cast<const void*>(A + row * size_t(K) + col)
                                          : static_cast<const void*>(A);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(saddr), "l"(gptr), "r"(sz) : "memory");
                } else {
                    int kk = idx / A_TILE_C16, c = idx % A_TILE_C16;
                    size_t k_idx = k_off + kk, row = m + size_t(c) * ELEMS_PER_C16;
                    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[sw_t(kk, c, A_TILE_C16)]));
                    uint32_t sz = (k_idx < size_t(K) && row < size_t(M)) ? 16u : 0u;
                    const void* gptr = sz ? static_cast<const void*>(A + k_idx * size_t(M) + row)
                                          : static_cast<const void*>(A);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(saddr), "l"(gptr), "r"(sz) : "memory");
                }
            }
            #pragma unroll
            for (int idx = tid; idx < B_C16; idx += THREADS) {
                if constexpr (!TransB) {
                    int r = idx / K_C16, c = idx % K_C16;
                    size_t row = n + r, col = k_off + size_t(c) * ELEMS_PER_C16;
                    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[sw_nt128(r, c)]));
                    uint32_t sz = (row < size_t(N) && col < size_t(K)) ? 16u : 0u;
                    const void* gptr = sz ? static_cast<const void*>(B + row * size_t(K) + col)
                                          : static_cast<const void*>(B);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(saddr), "l"(gptr), "r"(sz) : "memory");
                } else {
                    int kk = idx / B_TILE_C16, c = idx % B_TILE_C16;
                    size_t k_idx = k_off + kk, row = n + size_t(c) * ELEMS_PER_C16;
                    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[sw_t(kk, c, B_TILE_C16)]));
                    uint32_t sz = (k_idx < size_t(K) && row < size_t(N)) ? 16u : 0u;
                    const void* gptr = sz ? static_cast<const void*>(B + k_idx * size_t(N) + row)
                                          : static_cast<const void*>(B);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(saddr), "l"(gptr), "r"(sz) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        auto mma_stage = [&](int stage) {
            const uint4* sA = smem[stage];
            const uint4* sB = smem[stage] + A_C16;
            #pragma unroll
            for (int ks = 0; ks < K_MULT; ++ks) {
                uint32_t a_reg[WM_TILES][4];
                uint32_t b_reg[WN_TILES][2];
                #pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    int r_base = (wm * WM_TILES + mi) * 16;
                    if constexpr (!TransA) {
                        int lr = r_base + (lane & 15), lc = ks * 2 + ((lane >> 4) & 1);
                        ldmatrix_x4(a_reg[mi], static_cast<uint32_t>(__cvta_generic_to_shared(&sA[sw_nt128(lr, lc)])));
                    } else if constexpr (sizeof(Input) == 2) {
                        int lk = ks * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
                        int lc = (r_base + ((lane >> 3) & 1) * 8) >> 3;
                        ldmatrix_x4_trans(a_reg[mi], static_cast<uint32_t>(__cvta_generic_to_shared(&sA[sw_t(lk, lc, A_TILE_C16)])));
                    } else {
                        load_fp8_T_16x32(a_reg[mi], sA, r_base, ks * 32, lane, A_TILE_C16);
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < WN_TILES; ni += 2) {
                    int r_base = (wn * WN_TILES + ni) * 8;
                    uint32_t tmp[4];
                    if constexpr (!TransB) {
                        int lr = r_base + ((lane >> 4) & 1) * 8 + (lane & 7);
                        int lc = ks * 2 + ((lane >> 3) & 1);
                        ldmatrix_x4(tmp, static_cast<uint32_t>(__cvta_generic_to_shared(&sB[sw_nt128(lr, lc)])));
                        b_reg[ni][0] = tmp[0]; b_reg[ni][1] = tmp[1];
                        b_reg[ni+1][0] = tmp[2]; b_reg[ni+1][1] = tmp[3];
                    } else if constexpr (sizeof(Input) == 2) {
                        int lk = ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                        int lc = (r_base + ((lane >> 4) & 1) * 8) >> 3;
                        ldmatrix_x4_trans(tmp, static_cast<uint32_t>(__cvta_generic_to_shared(&sB[sw_t(lk, lc, B_TILE_C16)])));
                        b_reg[ni][0] = tmp[0]; b_reg[ni][1] = tmp[1];
                        b_reg[ni+1][0] = tmp[2]; b_reg[ni+1][1] = tmp[3];
                    } else {
                        load_fp8_T_16x32(tmp, sB, r_base, ks * 32, lane, B_TILE_C16);
                        b_reg[ni][0] = tmp[0]; b_reg[ni][1] = tmp[2];
                        b_reg[ni+1][0] = tmp[1]; b_reg[ni+1][1] = tmp[3];
                    }
                }
                #pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni) {
                        uint32_t* a = a_reg[mi];
                        uint32_t* b = b_reg[ni];
                        float* c = acc[mi * WN_TILES + ni];
@mma
                    }
                }
            }
        };
        issue(0, 0);
        int stage = 0;
        for (size_t k = 0; k < size_t(K); k += TK_STAGE) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + TK_STAGE < size_t(K)) issue(stage ^ 1, k + TK_STAGE);
            mma_stage(stage);
            stage ^= 1;
        }
    } else
#endif
    {
        uint32_t* panel0 = reinterpret_cast<uint32_t*>(smem[0]);
        for (size_t k = 0; k < size_t(K); k += TK) {
            for (int i = tid; i < (TM + TN)*8; i += THREADS) {
                int r = i / 8;
                size_t col = k + (i % 8) * pack;
                size_t row = r < TM ? m + r : n + r - TM;
                size_t rows = r < TM ? M : N;
                const Input* src = r < TM ? A : B;
                bool transpose = r < TM ? TransA : TransB;
                uint32_t word = 0;
                if (!transpose && row < rows && col + pack <= size_t(K) &&
                    ((reinterpret_cast<size_t>(src + row*K + col) & 3u) == 0)) {
                    word = *reinterpret_cast<const uint32_t*>(src + row*K + col);
                } else if (row < rows) {
                    #pragma unroll
                    for (int p = 0; p < pack; ++p) {
                        if (col + p < size_t(K)) {
                            size_t idx = transpose ? (col+p)*rows+row : row*K+col+p;
                            reinterpret_cast<Input*>(&word)[p] = src[idx];
                        }
                    }
                }
                panel0[swizzle(i)] = word;
            }
            __syncthreads();
            mma_stage_scalar(panel0);
            __syncthreads();
        }
    }
    trigger_dependents();
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            int f = mi * WN_TILES + ni;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                size_t row = m + (wm * WM_TILES + mi) * 16 + group + 8 * (i / 2);
                size_t col = n + (wn * WN_TILES + ni) * 8 + (lane % 4) * 2 + i % 2;
                if (row < size_t(M) && col < size_t(N)) {
                    size_t j = row*N + col;
                    out[j] = scale * acc[f][i] + (beta ? out[j] : 0.f);
                }
            }
        }
    }
}

// Grid (ceil(output_cols/TN), ceil(output_rows/TM)), THREADS threads.
extern "C" __global__ void selkie_train_fwd(const Input* x, const Input* w, float* y,
        int M, int N, int K, float sx, float sw) {
    matmul<false, false>(x, w, y, M, N, K, sx*sw, 0);
}
extern "C" __global__ void selkie_train_dx(const Input* dy, const Input* w, float* dx,
        int M, int N, int K, float sdy, float sw, int beta) {
    matmul<false, true>(dy, w, dx, M, K, N, sdy*sw, beta);
}
extern "C" __global__ void selkie_train_dw(const Input* dy, const Input* x, float* dw,
        int M, int N, int K, float sdy, float sx, int beta) {
    // beta=0 overwrites the first contribution, beta=1 adds later visits.
    matmul<true, true>(dy, x, dw, N, K, M, sdy*sx, beta);
}
"""


_BACKWARD = r"""
// One block per row or matrix, with THREADS threads. The last barrier
// keeps subsequent reductions from clobbering the result before all reads.
template<bool Max = false>
__device__ float reduce_block(float value) {
    __shared__ float buf[THREADS];
    int t = threadIdx.x;
    buf[t] = value;
    __syncthreads();
    for (int s = blockDim.x / 2; s; s /= 2) {
        if (t < s) buf[t] = Max ? fmaxf(buf[t], buf[t+s]) : buf[t] + buf[t+s];
        __syncthreads();
    }
    float result = buf[0];
    __syncthreads();
    return result;
}

// Zero any atomic dW destination before the first contribution only.
extern "C" __global__ void selkie_train_rmsnorm_bwd(
        const float* x, const float* dy, const float* w, const float* inv_rms,
        float* dx, float* dw, int D, int beta) {
    wait_dependency();
    size_t base = size_t(blockIdx.x)*D;
    float inv = inv_rms[blockIdx.x], dot = 0.f;
    for (size_t d = threadIdx.x; d < size_t(D); d += blockDim.x)
        dot += x[base+d] * dy[base+d] * w[d];
    float correction = reduce_block(dot) * inv * inv / D;
    trigger_dependents();
    for (size_t d = threadIdx.x; d < size_t(D); d += blockDim.x) {
        dx[base+d] = inv * (dy[base+d]*w[d] - x[base+d]*correction)
                     + (beta ? dx[base+d] : 0.f);
        atomicAdd(dw+d, dy[base+d]*x[base+d]*inv);
    }
}

extern "C" __global__ void selkie_train_swiglu_bwd(
        const float* gate, const float* up, const float* dy,
        float* dgate, float* dup, size_t elements, int beta_gate, int beta_up) {
    wait_dependency();
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < elements) {
        float g = gate[i], sig = 1.f / (1.f + expf(-g));
        dgate[i] = dy[i]*up[i]*sig*(1.f + g*(1.f-sig)) + (beta_gate ? dgate[i] : 0.f);
        dup[i] = dy[i]*g*sig + (beta_up ? dup[i] : 0.f);
    }
    trigger_dependents();
}

__device__ float logit(const float* h, const float* w, int D) {
    float raw = 0.f;
    for (size_t d = 0; d < size_t(D); ++d) raw = fmaf(h[d], w[d], raw);
    return raw;
}

// Online softcap CE. No [tokens,vocab] scratch. Pass 1/max(1,valid_tokens)
// for inv_count. Zero each atomic dW/db before its first contribution.
// Unbiased heads pass null bias and db. Bind invalid_target from Submission.
extern "C" __global__ void selkie_train_ce_bwd(
        const float* hidden, const float* weight, const float* bias, const int* labels,
        float* dh, float* dw, float* db, float* loss, int D, int V,
        int ignore_index, float softcap, float inv_count, int beta, uint32_t* invalid_target) {
    wait_dependency();
    int t = blockIdx.x, target = labels[t];
    const float* h = hidden + size_t(t)*D;
    float* dx = dh + size_t(t)*D;
    if (!beta)
        for (size_t d = threadIdx.x; d < size_t(D); d += blockDim.x) dx[d] = 0.f;
    __syncthreads();
    if (target == ignore_index || target < 0 || target >= V) {
        if (threadIdx.x == 0) {
            loss[t] = 0.f;
            if (target != ignore_index) atomicOr(invalid_target, 1u);
        }
        trigger_dependents();
        return;
    }
    float m = -INFINITY, z = 0.f, gold = 0.f;
    for (size_t v = threadIdx.x; v < size_t(V); v += blockDim.x) {
        float raw = logit(h, weight + v*D, D) + (bias ? bias[v] : 0.f);
        float score = softcap > 0 ? softcap*tanhf(raw/softcap) : raw;
        float next = fmaxf(m, score);
        z = z*expf(m-next) + expf(score-next);
        m = next;
        if (v == size_t(target)) gold = score;
    }
    float peak = reduce_block<true>(m);
    float denom = reduce_block(z*expf(m-peak));
    gold = reduce_block(gold);
    if (threadIdx.x == 0) loss[t] = (peak - gold + logf(denom))*inv_count;
    for (size_t v = threadIdx.x; v < size_t(V); v += blockDim.x) {
        size_t base = v*D;
        float raw = logit(h, weight + base, D) + (bias ? bias[v] : 0.f);
        float u = softcap > 0 ? tanhf(raw/softcap) : 0.f;
        float score = softcap > 0 ? softcap*u : raw;
        float ds = (expf(score-peak)/denom - float(v == size_t(target))) * (1.f-u*u)*inv_count;
        if (db) atomicAdd(db+v, ds);
        for (size_t d = 0; d < size_t(D); ++d) {
            atomicAdd(dx+d, ds*weight[base+d]);
            atomicAdd(dw+base+d, ds*h[d]);
        }
    }
    trigger_dependents();
}
"""


_OPTIMIZER = r"""
extern "C" __global__ void selkie_train_adamw_step(
        float* master, __nv_bfloat16* live, const float* grad, float* m, float* v,
        size_t count, int step, float lr, float wd, float b1, float b2, float eps) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < count) {
        float g = grad[i];
        float mt = m[i] = b1*m[i] + (1.f-b1)*g;
        float vt = v[i] = b2*v[i] + (1.f-b2)*g*g;
        float u = (mt / (1.f-powf(b1, step+1))) / (sqrtf(vt / (1.f-powf(b2, step+1)))+eps);
        master[i] = master[i]*(1.f-lr*wd) - lr*u;
        if (live) live[i] = __float2bfloat16(master[i]);
    }
}

__device__ __constant__ float pe6[6][3] = {
@coefficients
};

// One block per complete matrix. Scratch in floats per block:
// 2*rows*cols + 2*min(rows,cols)^2. Pass variance=nullptr for expert
// blocks, with direction_scale and lr supplied by the expert schedule.
// For dense matrices variance has max(rows,cols) elements per block.
extern "C" __global__ void selkie_train_muon_pe6_step(
        float* master, __nv_bfloat16* live, const float* grad, float* momentum,
        float* variance, float* scratch, int rows, int cols, float lr, float wd,
        float beta, float eps, float direction_scale) {
    int batch = blockIdx.x, t = threadIdx.x, stride = blockDim.x;
    bool tall = rows > cols;
    int r = tall ? cols : rows, c = tall ? rows : cols;
    size_t n = size_t(r)*c, rr = size_t(r)*r, base = batch*n;
    float* x = scratch + batch*(2*n + 2*rr);
    float* y = x + n;
    float* gram = y + n;
    float* poly = gram + rr;
    float norm2 = 0.f;
    for (size_t i = t; i < n; i += stride) {
        size_t j = base + (tall ? i%c*r + i/c : i);
        float g = grad[j];
        momentum[j] = beta*momentum[j] + g;
        float u = x[i] = g + beta*momentum[j];
        norm2 += u*u;
    }
    float norm = sqrtf(reduce_block(norm2));
    for (size_t i = t; i < n; i += stride)
        x[i] = isfinite(norm) ? x[i]/(1.01f*norm+1.e-7f) : 0.f;
    __syncthreads();
    for (int step = 0; step < @steps; ++step) {
        for (size_t i = t; i < rr; i += stride) {
            float g = 0.f;
            for (int k = 0; k < c; ++k)
                g = fmaf(x[i/r*c+k], x[i%r*c+k], g);
            gram[i] = g;
        }
        __syncthreads();
        for (size_t i = t; i < rr; i += stride) {
            float g2 = 0.f;
            for (int k = 0; k < r; ++k)
                g2 = fmaf(gram[i/r*r+k], gram[size_t(k)*r+i%r], g2);
            poly[i] = pe6[step][1]*gram[i] + pe6[step][2]*g2;
        }
        __syncthreads();
        for (size_t i = t; i < n; i += stride) {
            float u = pe6[step][0]*x[i];
            for (int k = 0; k < r; ++k)
                u = fmaf(poly[i/c*r+k], x[size_t(k)*c+i%c], u);
            y[i] = u;
        }
        __syncthreads();
        float* tmp = x;
        x = y;
        y = tmp;
    }
    if (variance) {
        variance += size_t(batch)*c;
        norm2 = 0.f;
        for (size_t j = t; j < size_t(c); j += stride) {
            float sum = 0.f;
            for (int k = 0; k < r; ++k) {
                float u = x[rows == cols ? size_t(j)*c+k : size_t(k)*c+j];
                sum += u*u;
            }
            variance[j] = 0.95f*variance[j] + 0.05f*sum/r;
            float denom = sqrtf(variance[j]) + eps;
            for (int k = 0; k < r; ++k) {
                size_t i = rows == cols ? size_t(j)*c+k : size_t(k)*c+j;
                x[i] /= denom;
                norm2 += x[i]*x[i];
            }
        }
        direction_scale *= sqrtf(float(rows))/fmaxf(sqrtf(reduce_block(norm2)), eps);
    }
    for (size_t i = t; i < n; i += stride) {
        size_t j = base + (tall ? i%c*r + i/c : i);
        master[j] = master[j]*(1.f-lr*wd) - lr*direction_scale*x[i];
        if (live) live[j] = __float2bfloat16(master[j]);
    }
}
"""


_HOST = r"""
#ifndef __CUDACC_RTC__
namespace selkie {
// Keep this handle with its allocation. A failed episode may never reuse it.
struct Workspace {
    void* ptr;
    size_t bytes;
    bool quarantined = false;
};
struct EpisodeScratch {
    Workspace& storage;
    cudaError_t& result;
    cudaStream_t compute_stream, comm_stream;
    cudaStream_t dw_stream;
    bool overlap() const {
        return dw_stream && dw_stream != compute_stream && dw_stream != comm_stream;
    }
    uint32_t* status = nullptr;
    cudaError_t teardown_error = cudaSuccess;
    void check(cudaError_t error) {
        if (error != cudaSuccess && teardown_error == cudaSuccess) teardown_error = error;
    }
    cudaError_t initialize() {
        if (storage.bytes && (!storage.ptr || uintptr_t(storage.ptr) % alignof(uint64_t)))
            return cudaErrorInvalidValue;
        cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&status), sizeof(*status));
        if (error != cudaSuccess) return error;
        return cudaMemsetAsync(status, 0, sizeof(*status), compute_stream);
    }
    ~EpisodeScratch() {
        // Always attempt the wipe, including after an earlier launch error.
        void* ptr = storage.ptr;
        size_t bytes = storage.bytes;
        if (overlap()) check(cudaStreamSynchronize(dw_stream));
        if (comm_stream != compute_stream) check(cudaStreamSynchronize(comm_stream));
        if (bytes) check(cudaMemsetAsync(ptr, 0, bytes, compute_stream));
        uint32_t dirty = 1;
        if (bytes && status) {
            check(cudaMemsetAsync(status, 0, sizeof(*status), compute_stream));
            auto* words = static_cast<const uint64_t*>(ptr);
            uint64_t count = bytes / 8;
            auto* tail = static_cast<const uint8_t*>(ptr) + count*8;
            uint32_t tail_bytes = bytes % 8;
            void* args[] = {&words, &count, &tail, &tail_bytes, &status};
            check(cudaLaunchKernel(reinterpret_cast<const void*>(selkie_verify_zero_u64_kernel),
                                   dim3(256), dim3(256), args, 0, compute_stream));
            check(cudaMemcpyAsync(&dirty, status, sizeof(dirty), cudaMemcpyDeviceToHost, compute_stream));
        }
        check(cudaStreamSynchronize(compute_stream));
        if (status) check(cudaFree(status));
        if (teardown_error != cudaSuccess) result = teardown_error;
        if (bytes && dirty && result == cudaSuccess) result = cudaErrorUnknown;
        storage.quarantined = result != cudaSuccess;
    }
};
struct Event {
    EpisodeScratch& episode;
    cudaEvent_t handle = nullptr;
    ~Event() { if (handle) episode.check(cudaEventDestroy(handle)); }
    cudaError_t create() { return cudaEventCreateWithFlags(&handle, cudaEventDisableTiming); }
};
struct Submission {
    cudaStream_t stream;
    int beta;
    bool dependent;
    const char* dx_beta;
    uint32_t* invalid_target;
    bool accum_dx(size_t operand) const { return dx_beta[operand] == '1'; }
    template<class Kernel, class... Args>
    cudaError_t launch(dim3 grid, Kernel kernel, Args... args) const {
@launch
    }
};

enum class Kind { AllGather, ReduceScatter, AllReduce, AnyInvalid };
enum class Placement { flat, whole_matrix, expert };
enum class Axis { fsdp, ep, dp, mesh };
struct Transfer {
    int at, weight;
    Kind kind;
    Placement placement;
    Axis axis;
    uint32_t* status = nullptr;
};
// Weight numbers follow optimizer dispatch order. Whole matrices travel
// in owner buckets. FSDP gathers and scatters whole experts within each EP
// shard. DP then sums matching owner buckets across replica groups.
[[maybe_unused]] static constexpr std::array<Transfer, @nfences> transfers = {{
@transfers
}};
[[maybe_unused]] static constexpr int first_opt = @first_opt;
[[maybe_unused]] static constexpr char beta[] = "@beta";
[[maybe_unused]] static constexpr char dx_beta[][@width] = {
@dx_beta
};
[[maybe_unused]] static constexpr char dependent[] = "@dependent";
[[maybe_unused]] static constexpr char on_dw[] = "@on_dw";

// These primitives do not implement a standalone graph or optimizer.
// The caller must implement the graph (including optional heads), global
// clipping, optimizer schedules and staged updates. Publish candidate
// state outside this function only after a successful verified teardown.
struct CallbackSupport {
    bool graph_vjps = false, optimizer = false, global_clipping = false;
    bool transactional_updates = false, ema = false, fourclock = false;
    bool distributed = false;
};
// run(index, Submission) and collective(Transfer, stream) return cudaError_t.
// AnyInvalid ORs the target validation bit in place over all ranks.
// Passing a distinct caller-owned dw_stream certifies that Linear callbacks
// honor Submission.stream, with separate outputs/scratch and immutable dY/X.
// Omit the stream to use serial execution with shared callback scratch.
template<class Run, class Collective>
cudaError_t enqueue_training(EpisodeScratch& episode, Run& run, Collective& collective,
                             CallbackSupport support) {
    auto compute_stream = episode.compute_stream, comm_stream = episode.comm_stream;
    auto dw_stream = episode.dw_stream;
    Event ready{episode}, produced{episode}, reduced{episode}, inputs_ready{episode};
    #define SELKIE_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) return e; } while (0)
    SELKIE_CHECK(episode.initialize());
    if (!support.graph_vjps || !support.optimizer || !support.global_clipping
        || !support.transactional_updates || (@ema && !support.ema)
        || (@fourclock && !support.fourclock) || (!transfers.empty() && !support.distributed))
        return cudaErrorNotSupported;
    size_t cursor = 0;
    int wait_at = -1;
    // Prefetch one group ahead so AllGather overlaps preceding forward work.
    auto prefetch = [&]() -> cudaError_t {
        wait_at = -1;
        if (cursor == transfers.size() || transfers[cursor].kind != Kind::AllGather)
            return cudaSuccess;
        wait_at = transfers[cursor].at;
        do {
            SELKIE_CHECK(collective(transfers[cursor], comm_stream));
            ++cursor;
        } while (cursor < transfers.size() && transfers[cursor].at == wait_at);
        return cudaEventRecord(ready.handle, comm_stream);
    };
    if (episode.overlap()) SELKIE_CHECK(inputs_ready.create());
    if (!transfers.empty() || episode.overlap()) SELKIE_CHECK(produced.create());
    if (!transfers.empty()) {
        SELKIE_CHECK(ready.create());
        SELKIE_CHECK(reduced.create());
        SELKIE_CHECK(prefetch());
    }
    bool pending_dw = false;
    for (int i = 0; i < int(sizeof(beta)-1); ++i) {
        // Join before *any* subsequent dispatch, including remat storage reuse,
        // tied beta accumulation, the AnyInvalid vote and global clipping.
        if (pending_dw) {
            SELKIE_CHECK(cudaStreamWaitEvent(compute_stream, produced.handle, 0));
            pending_dw = false;
        }
        if (i == wait_at) {
            SELKIE_CHECK(cudaStreamWaitEvent(compute_stream, ready.handle, 0));
            SELKIE_CHECK(prefetch());
        }
        if (i == first_opt) {
            if (cursor != transfers.size()) return cudaErrorInvalidValue;
            if (!transfers.empty()) {
                SELKIE_CHECK(cudaEventRecord(reduced.handle, comm_stream));
                SELKIE_CHECK(cudaStreamWaitEvent(compute_stream, reduced.handle, 0));
                Transfer vote{i, -1, Kind::AnyInvalid, Placement::flat, Axis::mesh, episode.status};
                SELKIE_CHECK(collective(vote, compute_stream));
            }
            uint32_t invalid = 1;
            SELKIE_CHECK(cudaMemcpyAsync(&invalid, episode.status, sizeof(invalid),
                                         cudaMemcpyDeviceToHost, compute_stream));
            SELKIE_CHECK(cudaStreamSynchronize(compute_stream));
            if (invalid) return cudaErrorInvalidValue;
        }
        if (episode.overlap() && on_dw[i+1] == '1') {
            // dY and any replay producing saved X precede this dX on compute.
            SELKIE_CHECK(cudaEventRecord(inputs_ready.handle, compute_stream));
            SELKIE_CHECK(cudaStreamWaitEvent(dw_stream, inputs_ready.handle, 0));
        }
        pending_dw = episode.overlap() && on_dw[i] == '1';
        auto writer_stream = pending_dw ? dw_stream : compute_stream;
        Submission launch{writer_stream, beta[i]-'0', dependent[i]=='1', dx_beta[i], episode.status};
        SELKIE_CHECK(run(i, launch));
        // ReduceScatter follows the last dW and overlaps subsequent backward work.
        bool transfer = cursor < transfers.size() && transfers[cursor].at == i;
        if (pending_dw || transfer) SELKIE_CHECK(cudaEventRecord(produced.handle, writer_stream));
        if (transfer) {
            SELKIE_CHECK(cudaStreamWaitEvent(comm_stream, produced.handle, 0));
            do {
                SELKIE_CHECK(collective(transfers[cursor], comm_stream));
                ++cursor;
            } while (cursor < transfers.size() && transfers[cursor].at == i);
            SELKIE_CHECK(prefetch());
        }
    }
    #undef SELKIE_CHECK
    return cudaSuccess;
}
template<class Run, class Collective>
cudaError_t selkie_training_step(cudaStream_t compute_stream, cudaStream_t comm_stream,
        Workspace& scratch, Run&& run, Collective&& collective, CallbackSupport support = {},
        cudaStream_t dw_stream = {}) {
    if (scratch.quarantined) return cudaErrorInvalidValue;
    cudaError_t result = cudaErrorUnknown;
    {
        EpisodeScratch episode{scratch, result, compute_stream, comm_stream, dw_stream};
        result = enqueue_training(episode, run, collective, support);
    }
    return result;
}
} // namespace selkie
#endif
"""

_LAUNCH = r"""
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = dim3(THREADS);
        config.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        if (dependent) {
            config.attrs = &attr;
            config.numAttrs = 1;
        }
        return cudaLaunchKernelEx(&config, kernel, args...);
"""

_ORDINARY = r"""
        void* params[] = {static_cast<void*>(&args)...};
        return cudaLaunchKernel(reinterpret_cast<const void*>(kernel), grid,
                                dim3(THREADS), params, 0, stream);
"""


def _host_source(plan, pdl):
    indices = {d.op_id: i for i, d in enumerate(plan.descriptors)}
    first_opt = next(i for i, d in enumerate(plan.descriptors) if d.phase == "opt")
    rows = []
    for event in plan.fsdp_events:
        require(event.kind in ("AllGather", "ReduceScatter", "AllReduce")
                and event.placement in ("whole_matrix", "flat", "expert")
                and event.axis in ("dp", "fsdp", "ep"), "unknown CUDA collective")
        w = indices["opt." + event.weight] - first_opt
        rows.append(f"    {{{indices[event.op_id]}, {w}, Kind::{event.kind}, "
                    f"Placement::{event.placement}, Axis::{event.axis}}},")
    consumers = {dst for _, dst in plan.pdl_edges}
    for i, d in enumerate(plan.descriptors):
        if d.dw_fork is not None:
            require(0 < i < first_opt and d.phase == "dw" and d.op_kind == "Linear"
                    and plan.descriptors[i - 1].phase == "dx"
                    and plan.descriptors[i - 1].op_id == d.dw_fork
                    and d.op_id.startswith(d.dw_fork + ".dw.")
                    and d.dw_fork not in consumers and not d.uses_pdl,
                    "unsafe CUDA dW fork")
    dx = ["".join(str(int(add)) for _, add in d.dx_writes) for d in plan.descriptors]
    fourclock = any(d.phase == "opt" and d.op_kind == "muon_pe6" and len(d.shape) == 3
                    for d in plan.descriptors)
    return (_HOST.replace("@launch", _LAUNCH if pdl else _ORDINARY)
            .replace("@first_opt", str(first_opt)).replace("@nfences", str(len(rows)))
            .replace("@transfers", "\n".join(rows))
            .replace("@ema", str(plan.opt.ema_poles > 0).lower())
            .replace("@fourclock", str(fourclock).lower())
            .replace("@width", str(1 + max(map(len, dx))))
            .replace("@dx_beta", ", ".join(f'"{modes}"' for modes in dx))
            .replace("@on_dw", "".join(str(int(d.dw_fork is not None)) for d in plan.descriptors))
            .replace("@beta", "".join(str(int(d.accum_dw or d.accum_dx)) for d in plan.descriptors))
            .replace("@dependent", "".join(str(int(d.op_id in consumers)) for d in plan.descriptors)))


def emit_cuda_training_source(plan: CuteTrainingPlan, *, order_policy: OrderPolicy = OrderPolicy.ORDERED) -> str:
    """Emit one CUDA translation unit. Bind data and collective callbacks at launch."""
    require(isinstance(order_policy, OrderPolicy), "expected an OrderPolicy")
    require(order_policy is not OrderPolicy.EXACT,
            "OrderPolicy.EXACT forbids nondeterministic atomicAdd in CUDA training backward kernels "
            "(selkie_train_rmsnorm_bwd, selkie_train_ce_bwd)")
    pdl = bool(plan.pdl_edges)
    _check_target(plan.arch, plan.codec, pdl)
    native = emit_cute_dsl_descriptor("Linear", plan.arch, (1,), plan.codec, pdl_overlap=pdl)
    tm, tn, tk = native.cta_tile
    fp8 = native.uses_fp8
    mma = _mma(plan.arch, plan.codec)
    if fp8:
        mma = (f"#if {_FP8_GUARD}\n{mma}\n#elif defined(__CUDA_ARCH__)\n"
               '#error "FP8 training requires sm89+ and CUDA 12.4+"\n#endif')
    header = f"""// CUDA C++17 {plan.arch} {plan.codec}: {native.mma_atom}
#ifdef __CUDACC_RTC__
using uint8_t = unsigned char;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
#ifndef INFINITY
#define INFINITY __uint_as_float(0x7f800000u)
#endif
// The GEMMs consume BF16 as packed bytes. Only the optimizer casts a scalar.
using __nv_bfloat16 = unsigned short;
__device__ inline __nv_bfloat16 __float2bfloat16(float x) {{
    unsigned short bits;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(x));
    return bits;
}}
#else
#include <array>
#include <cmath>
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#endif
"""
    for helper, intrinsic in (("wait_dependency", "cudaGridDependencySynchronize"),
                              ("trigger_dependents", "cudaTriggerProgrammaticLaunchCompletion")):
        header += f"__device__ inline void {helper}() {{\n"
        if pdl:
            header += f"#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n    {intrinsic}();\n#endif\n"
        header += "}\n"
    gemm = (_GEMM.replace("@input", "uint8_t" if fp8 else "__nv_bfloat16")
            .replace("@tm", str(tm)).replace("@tn", str(tn)).replace("@tk", str(tk))
            .replace("@threads", str(native.threads)).replace("@mma", mma))
    coeffs = "\n".join("    {" + ", ".join(f"{c:.12g}f" for c in row) + "}," for row in _PE6_COEFFS)
    steps = plan.opt.pe6_steps
    require(type(steps) is int and 1 <= steps <= 6, "invalid CUDA PE6 iteration count")
    optimizer = _OPTIMIZER.replace("@coefficients", coeffs).replace("@steps", str(steps))
    # The shared kernel closes the decode header's include guard.
    verify = _VERIFY_ZERO.removesuffix("#endif\n")
    return header + gemm + _BACKWARD + optimizer + verify + _host_source(plan, pdl)
