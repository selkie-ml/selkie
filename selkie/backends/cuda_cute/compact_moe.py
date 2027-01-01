"""Fixed CUDA grids for stable compact expert dispatch.

Inputs are BF16 tokens[R,D], gate/up[E,2*I_DIM,D] and down[E,D,I_DIM].
The caller supplies int32 ids[R,K], FP32 router weights[R,K] and a device
int32 rows[1]. Scratch and all grids are fixed at the bucket capacity.
"""
import ctypes as ct
from dataclasses import dataclass, replace
import re
from string import Template

import numpy as np

from selkie.contracts import require
from selkie.ir import AccessMode
from selkie.lower.compact_tiles import (
    CompactedTilePlan, CompactedTileTable, max_small_runs,
    plan_tiles, source_key, verify,
)
from selkie.lower.execution_plan import (
    BarrierKind, BoundedConditional, BufferBinding, BufferSlot, ByteSpan, EpochStep,
    ExecutionPlan, FillNode, GridPolicy, KernelArtifactRef, LaunchNode, StorageClass,
    WipeContract, build_execution_plan, compute_plan_digest, verify_full_slot_wipe_coverage,
)
from .graph_runner import CudaGraphPlan, CudaKernelBinding, build_cuda_graph_plan, supports_cuda_conditional_graph
from .kernel_utils import BF16_MMA

__all__ = ["CompactMoePlan", "build_compact_moe_plan", "emit_compact_moe_source",
           "plan_tiles", "verify_no_atomics", "pack_live_moe_rows", "unpack_live_moe_rows",
           "simulate_compact_moe_routing", "verify_compact_moe_table"]


def _live_mask(active_m, batch, width):
    live = np.asarray(active_m)
    require(live.shape == (batch,) and live.dtype.kind in "iu"
            and np.all((0 <= live) & (live <= width)), "invalid active row counts")
    return np.arange(width) < live[:, None]


def pack_live_moe_rows(tokens, route_experts, route_weights, active_m, *, E, K):
    """Stable batch-major packing. Offsets include the final exclusive bound."""
    x, ids, weights = map(np.asarray, (tokens, route_experts, route_weights))
    require(x.ndim == 3 and 0 < K <= E and ids.dtype.kind in "iu"
            and ids.shape == weights.shape == (*x.shape[:2], K), "invalid MoE input shapes")
    live = _live_mask(active_m, *x.shape[:2])
    packed = ids[live]
    require(np.all((packed >= 0) & (packed < E)), "invalid live expert")
    offsets = np.concatenate(([0], np.cumsum(active_m, dtype=np.int64)))
    return x[live], packed, weights[live], len(packed), offsets


def unpack_live_moe_rows(packed_out, active_m, B, M):
    live = _live_mask(active_m, B, M)
    packed = np.asarray(packed_out)
    require(packed.ndim == 2 and len(packed) == live.sum(), "invalid packed output")
    out = np.zeros((B, M, packed.shape[1]), dtype=packed.dtype)
    out[live] = packed
    return out


def simulate_compact_moe_routing(ids, active_rows, E, K, *, bm=16, cut=8,
                                 exact_verify=False, allow_sentinel_skip=False):
    """CPU oracle for compact's header, stable route permutation and tile lists."""
    ids = np.asarray(ids)
    require(0 < K <= E and bm > 0 and cut >= 0 and ids.size % K == 0
            and ids.dtype.kind in "iu", "invalid compact inputs")
    n = min(ids.size, max(0, active_rows) * K)
    live = ids.ravel()[:n]
    skipped = int(np.count_nonzero(live == E)) if allow_sentinel_skip else 0
    valid = np.flatnonzero((live >= 0) & (live < E))
    if len(valid) + skipped != n:
        valid = valid[:0]
    order = valid[np.argsort(live[valid], kind="stable")]
    inverse = np.full(ids.size, -1, np.int32)
    inverse[order] = np.arange(len(order))
    counts = np.bincount(live[order].astype(np.intp), minlength=E)
    experts = np.flatnonzero(counts)
    cutoff = 0 if exact_verify else cut
    small = np.flatnonzero(counts[experts] <= cutoff)
    tiles = [(run, start, min(bm, count - start))
             for run, count in enumerate(counts[experts]) if count > cutoff
             for start in range(0, count, bm)]
    return dict(routes=len(order), skipped=skipped, runs=len(experts), small=len(small),
                large=len(tiles), has_small=int(bool(len(small))), has_large=int(bool(tiles)),
                counts=counts, offsets=np.concatenate(([0], counts.cumsum())),
                inverse_perm=inverse, sorted_routes=order, run_experts=experts,
                small_runs=small, large_tiles=np.asarray(tiles, np.int32).reshape(-1, 3))


@dataclass(frozen=True, slots=True)
class CompactMoePlan:
    table: CompactedTileTable
    source: str
    source_key: str
    tape: ExecutionPlan
    wipe_contract: WipeContract
    graph: CudaGraphPlan
    exact_verify: bool = False

    def kernel_bindings(self, functions, *, gate_up: int, down: int, reference_check):
        """Bind runtime kernel addresses and two immutable BF16 device pointers.

        The caller retains the module and both weight allocations until close.
        All other arguments are resolved from the session's verified slots.
        """
        weights = {"gate_up_weights": gate_up, "down_weights": down}
        require(all(type(p) is int and 0 < p < 2**64 and p % 16 == 0 for p in weights.values())
                and callable(reference_check), "invalid weights or reference check")
        verify_compact_moe_table(self.table.plan, self.table, exact_verify=self.exact_verify)
        require(source_key(self.table.plan, self.source) == self.source_key
                and all(k.source_key == self.source_key for k in self.tape.kernels)
                and self.tape.plan_digest == compute_plan_digest(self.tape)
                and self.wipe_contract.wipe_spans == self.graph.wipe_spans,
                "compact source or tape mismatch")
        ops = {op.op_id: op for epoch in self.tape.epochs for op in epoch.ops
               if isinstance(op, LaunchNode)}
        addresses = dict(functions)
        require(addresses.keys() == ops.keys() and all(type(p) is int and 0 < p < 2**64
                for p in addresses.values()), "expected one native address per compact kernel")

        def bind(node, pointer):
            args = []
            for binding in ops[node.op_id].bindings:
                slot = self.tape.slots[binding.slot_id]
                if slot.storage == StorageClass.WEIGHT_RO:
                    args.append(ct.c_void_p(weights[slot.name] + binding.byte_offset))
                else:
                    args.append(pointer(slot.slot_id, binding.byte_offset))
            return addresses[node.kernel_name], tuple(args)

        return {name: CudaKernelBinding(op.grid, op.threads, op.tg_mem_bytes, bind, reference_check,
                                        resource_plan_digest=self.graph.plan_digest)
                for name, op in ops.items()}


def verify_no_atomics(source: str) -> None:
    require(isinstance(source, str) and not re.search(r"\batomic\w*|\batom\.", source),
            "compact dispatch requires single writers")


def _warps(plan):
    # At most 32 KiB of per-warp histograms, even for wide expert domains.
    return min(16, 8192 // plan.E)


def _table_layout(plan, dim, exact_verify):
    table = CompactedTileTable.from_plan(plan, dim)
    if not exact_verify:
        return table, plan.n_large_max
    # Each nonempty run can now waste up to BM-1 rows, even a singleton.
    n = plan.route_capacity
    cap = (n + (plan.bm - 1) * min(plan.E, n)) // plan.bm
    tiles = table.large_tiles._replace(nbytes=_align(12 * cap))
    projected = table.projected._replace(offset=tiles.offset + tiles.nbytes)
    end = projected.offset + projected.nbytes
    require(end < 1 << 64, "compact scratch capacity overflow")
    return replace(table, large_tiles=tiles, projected=projected,
                   slot=replace(table.slot, nbytes=end)), cap


def verify_compact_moe_table(plan: CompactedTilePlan, table: CompactedTileTable, *,
                             exact_verify: bool = False, profile=None,
                             wipe_contract: WipeContract | None = None) -> None:
    """Verify table layout, 128-byte alignment and full-slot wipe coverage."""
    if not exact_verify:
        verify(plan, table, profile=profile, wipe_contract=wipe_contract)
        return
    verify(plan, None, profile=profile)
    require(type(table) is CompactedTileTable and type(table.slot) is BufferSlot,
            "invalid compact table")
    expected, _ = _table_layout(plan, table.hidden_dim, True)
    regions = (table.header, table.counts, table.offsets, table.inverse_perm,
               table.sorted_routes, table.run_experts, table.small_runs,
               table.large_tiles, table.projected)
    require(table == expected and table.slot.wipe_on_exit is True
            and table.slot.align == 128 and table.nbytes % 128 == 0
            and all(r.offset % 128 == 0 and r.nbytes % 128 == 0 for r in regions),
            "incorrect exact-verify compact scratch layout or storage")
    contract = table.wipe_contract() if wipe_contract is None else wipe_contract
    require(type(contract) is WipeContract and type(contract.wipe_spans) is tuple,
            "expected wipe contract")
    verify_full_slot_wipe_coverage({table.slot.slot_id: table.nbytes}, contract.wipe_spans,
                                   mil_tmp_wiped=contract.mil_tmp_wiped,
                                   mil_unload_wiped=contract.mil_unload_wiped)


def emit_compact_moe_source(plan: CompactedTilePlan | None, *, D: int, I_DIM: int,
                            profile=None, exact_verify: bool = False,
                            allow_sentinel_skip: bool = False) -> str:
    """Specialize a header-free C++17 module. Only compact reads the live row count."""
    if plan is None:
        return ""
    require(type(plan) is CompactedTilePlan and all(type(v) is int and 0 < v < 2**30
            for v in (D, I_DIM)) and plan.E <= 8192, "invalid compact geometry")
    n = plan.route_capacity
    small = max_small_runs(plan.E, n)
    require(not exact_verify or D % 64 == I_DIM % 64 == 0,
            "exact verification requires MMA-aligned dimensions")
    table, large = _table_layout(plan, D, exact_verify)
    require(max(small, large) <= 65535 and max(n * I_DIM, plan.rows * D) <= (2**31 - 1)*256
            and 2*I_DIM <= 2**31 - 64
            and plan.E * D * I_DIM < 2**61, "compact grid or allocation overflow")
    verify_compact_moe_table(plan, table, exact_verify=exact_verify, profile=profile)
    cut = (f"constexpr int CUT=0;\nconstexpr int BM={plan.bm}, WARPS={_warps(plan)};"
           if exact_verify else f"constexpr int BM={plan.bm}, CUT={plan.cut}, WARPS={_warps(plan)};")
    defines = f"""
using BF = unsigned short;
using Index = unsigned long long;
constexpr int R={plan.rows}, E={plan.E}, K={plan.K}, D={D}, I_DIM={I_DIM};
{cut}
constexpr int SMALL_CAP={small}, LARGE_CAP={large}, STRIDE={table.row_bytes // 4};
struct __align__(128) Table {{
    int runs, small, large, routes, has_small, has_large{', input_routes' if allow_sentinel_skip else ''};
"""
    for field in ("counts", "offsets", "inverse_perm", "sorted_routes", "run_experts",
                  "small_runs", "large_tiles", "projected"):
        dtype = "float" if field == "projected" else "int"
        offset = getattr(table, field).offset
        defines += (f"    __device__ {dtype}* {field}() {{ return reinterpret_cast<{dtype}*>("
                    f"reinterpret_cast<char*>(this)+{offset}ULL); }}\n")
    if exact_verify:
        defines = ("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800\n"
                   "#error Exact verification requires BF16 MMA\n#endif\n" + defines)
    compact = _COMPACT.substitute(
        init=_SKIP_INIT if allow_sentinel_skip else "",
        count=_SKIP_COUNT if allow_sentinel_skip else "",
        check=_SKIP_CHECK if allow_sentinel_skip else "if(base!=n) runs=ns=nl=base=0;",
        valid=" && e!=E" if allow_sentinel_skip else "")
    project = _PROJECT.substitute(
        bound="t->input_routes" if allow_sentinel_skip else "t->routes",
        accumulate=_SKIP_ACCUM if allow_sentinel_skip else
        "sum=fmaf(projected[Index(inv[s])*STRIDE+d],weights[s],sum);")
    source = (defines + "};\n" + compact + "\n#if __CUDA_ARCH__ >= 800\n" +
              BF16_MMA + _MATRIX + "\n#endif\n" + project)
    verify_no_atomics(source)
    return source


def build_compact_moe_plan(plan: CompactedTilePlan | None, *, D: int, I_DIM: int,
                           arch: str = "sm89", profile=None,
                           device_conditionals: bool = False, exact_verify: bool = False,
                           allow_sentinel_skip: bool = False) -> CompactMoePlan | None:
    """Build a seven-launch tape or the five-launch single-writer MMA tape.

    Weights are immutable external allocations. Device IFs need a matching trusted
    target profile. With guards alone every launch uses its fixed maximum grid.
    """
    if plan is None:
        return None
    arch = arch.replace("sm_", "sm")
    require(not (device_conditionals and exact_verify), "exact verification uses fixed launches")
    require(not exact_verify or (arch.startswith("sm") and arch[2:].isdigit()
            and int(arch[2:]) >= 80), "exact verification requires SM80 or newer")
    require(type(device_conditionals) is bool and (not device_conditionals or
            profile is not None and supports_cuda_conditional_graph(arch, profile)),
            "device conditionals require an admitted CUDA target")
    source = emit_compact_moe_source(plan, D=D, I_DIM=I_DIM, profile=profile,
                                     exact_verify=exact_verify, allow_sentinel_skip=allow_sentinel_skip)
    key = source_key(plan, source)
    table, large = _table_layout(plan, D, exact_verify)
    n = plan.route_capacity
    ctrl, temp, ro = StorageClass.CTRL_IO, StorageClass.SCRATCH_TEMP, StorageClass.WEIGHT_RO
    slots = [BufferSlot(0, "rcb", ctrl, 256),
             BufferSlot(1, "token_out", ctrl, _align(4*plan.rows*D), dtype="float32",
                        shape=(plan.rows, D)), table.slot]

    def slot(name, storage, size, dtype):
        index = len(slots)
        slots.append(BufferSlot(index, name, storage, _align(size), dtype=dtype,
                                wipe_on_exit=storage != ro))
        return index

    ids = slot("route_experts", ctrl, 4*n, "int32")
    weights = slot("route_weights", ctrl, 4*n, "float32")
    rows = slot("active_rows", ctrl, 4, "int32")
    tokens = slot("tokens", ctrl, 2*plan.rows*D, "bf16")
    wgu = slot("gate_up_weights", ro, 4*plan.E*D*I_DIM, "bf16")
    wdown = slot("down_weights", ro, 2*plan.E*D*I_DIM, "bf16")
    gu = slot("gate_up", temp, 8*n*I_DIM, "float32")
    hidden = slot("hidden", temp, 2*n*I_DIM, "bf16")
    read, write = AccessMode.READ, AccessMode.WRITE
    end = table.projected.offset
    epochs, kernels = [], []
    if device_conditionals:
        # A skipped projection must leave initialized output on every replay.
        clears = (FillNode("clear_gu", gu, 0, slots[gu].nbytes),
                  FillNode("clear_projected", table.slot.slot_id, end, table.projected.nbytes))
        epochs.append(EpochStep(0, False, BarrierKind.NONE, (), clears))

    def launch(name, x, y, threads, bindings, owner=None, cutoff=None):
        guard = None
        if device_conditionals and owner is not None:
            counter = slot(name + "_counter", temp, 128, "uint32")
            guard = BoundedConditional("IF", 0, 1, counter, predicate="device_counter")
        block = (threads, 1, 1)
        kernels.append(KernelArtifactRef(name, name, key, required_threads=block,
                                         classify_cutoff=cutoff, run_owner=owner))
        op = LaunchNode(name, name, (x, max(1, y), 1), block, 0, bindings,
                        uses_rcb=guard is not None, grid_policy=GridPolicy.FIXED, conditional=guard)
        barrier = BarrierKind.DEVICE_RAW if epochs else BarrierKind.NONE
        epochs.append(EpochStep(len(epochs), False, barrier, (), (op,)))

    t = table.slot.slot_id
    launch("compact", 1, 1, 32*_warps(plan), (BufferBinding(0, ids, 0, read),
           BufferBinding(1, rows, 0, read), BufferBinding(2, t, 0, write, end)),
           cutoff=None if exact_verify else plan.cut)
    for down, x, w, width in ((False, tokens, wgu, 2*I_DIM), (True, hidden, wdown, D)):
        inputs = (BufferBinding(0, x, 0, read), BufferBinding(1, w, 0, read))
        if down:
            spans = (ByteSpan(0, end, read), ByteSpan(end, table.nbytes, write))
            args = (*inputs, BufferBinding(2, t, 0, write, spans=spans))
        else:
            args = (*inputs, BufferBinding(2, t, 0, read, end), BufferBinding(3, gu, 0, write))
        suffix = "_down" if down else "_gu"
        if not exact_verify:
            launch("thin" + suffix, (width+7)//8, plan.small_cap, 256, args, owner=0)
        launch("thick" + suffix, (width+63)//64, large, 128, args, owner=None if exact_verify else 1)
        if not down:
            launch("activate", (n*I_DIM+255)//256, 1, 256, (BufferBinding(0, gu, 0, read),
                   BufferBinding(1, hidden, 0, write), BufferBinding(2, t, 0, read, end)))
    launch("combine", (plan.rows*D+255)//256, 1, 256, (BufferBinding(0, t, 0, read),
           BufferBinding(1, weights, 0, read), BufferBinding(2, 1, 0, write)))
    wipe = WipeContract(tuple((s.slot_id, 0, s.nbytes) for s in slots if s.wipe_on_exit), True, True)
    tape = build_execution_plan(1, slots, epochs, kernels, rcb_slot=0, out_slot=1, profile=profile,
                                cache_line_bytes=128, strict_wipes=True, wipe_contract=wipe)
    graph = build_cuda_graph_plan(tape, arch=arch, profile=profile)
    return CompactMoePlan(table, source, key, tape, wipe, graph, exact_verify=exact_verify)


def _align(size):
    return (size + 127) // 128 * 128


_SKIP_INIT = """
    __shared__ int padding[WARPS];
    if(!lane) padding[w]=0;"""
_SKIP_COUNT = """
        unsigned pad=__ballot_sync(~0u,s<n && e==E);
        if(!lane) padding[w]+=__popc(pad);
        if(s<n && e==E) t->inverse_perm()[s]=-1;"""
_SKIP_CHECK = """int skipped=0;
        for(int a=0;a<WARPS;a++) skipped+=padding[a];
        if(base + skipped != n) runs=ns=nl=base=0;
        t->input_routes=base ? n : 0;"""
_SKIP_ACCUM = """int slot = inv[s];
            if(slot >= 0) sum=fmaf(projected[Index(slot)*STRIDE+d],weights[s],sum);"""


_COMPACT = Template(r"""
// Each warp owns consecutive routes. Scan warp counts in warp order, then
// assign ranks within each peer group in lane order. No per-route stack array.
extern "C" __global__ void compact(const int* ids,const int* rows,Table* t) {
    __shared__ int hist[WARPS][E];
    int i=threadIdx.x, w=i/32, lane=i%32, n=min(R,max(0,*rows))*K;
    int rounds=(n+WARPS*32-1)/(WARPS*32);$init
    for(int e=lane;e<E;e+=32) hist[w][e]=0;
    __syncwarp();
    for(int j=0;j<rounds;j++) {
        int s=(w*rounds+j)*32+lane;
        int e=s<n ? ids[s] : E;$count
        unsigned peers=__match_any_sync(~0u,e);
        if(unsigned(e)<E && lane==__ffs(peers)-1) hist[w][e]+=__popc(peers);
        __syncwarp();
    }
    __syncthreads();
    for(int e=i;e<E;e+=WARPS*32) {
        int sum=0;
        for(int a=0;a<WARPS;a++) {
            int v=hist[a][e];
            hist[a][e]=sum;
            sum+=v;
        }
        t->counts()[e]=sum;
    }
    __syncthreads();
    if(i==0) {
        int base=0, ns=0, nl=0, runs=0;
        for(int e=0;e<E;e++) {
            int len=t->counts()[e];
            t->offsets()[e]=base;
            if(!len) continue;
            t->run_experts()[runs]=e;
            if(len<=CUT) {
                if(ns<SMALL_CAP) t->small_runs()[ns++]=runs;
            } else for(int m=0;m<len;m+=BM) {
                if(nl<LARGE_CAP) {
                    int* tile=t->large_tiles()+3*nl++;
                    tile[0]=runs; tile[1]=m; tile[2]=min(BM,len-m);
                }
            }
            base+=len;
            runs++;
        }
        t->offsets()[E]=base;
        // Reject an invalid expert ID without consuming a stale permutation.
        $check
        t->runs=runs; t->small=ns; t->large=nl; t->routes=base;
        t->has_small=ns>0; t->has_large=nl>0;
    }
    __syncthreads();
    if(!t->routes) return;
    for(int j=0;j<rounds;j++) {
        int s=(w*rounds+j)*32+lane;
        int e=s<n ? ids[s] : E;
        unsigned peers=__match_any_sync(~0u,e);
        int prev=e<E ? hist[w][e] : 0;
        __syncwarp();
        if(s<n$valid) {
            int slot=t->offsets()[e]+prev+__popc(peers&((1u<<lane)-1));
            t->inverse_perm()[s]=slot;
            t->sorted_routes()[slot]=s;
            if(lane==__ffs(peers)-1) hist[w][e]=prev+__popc(peers);
        }
        __syncwarp();
    }
}
""")


_MATRIX = r"""
__device__ inline int sector(int r,int v) { return r*64+8*(v^(r&7)); }
__device__ inline void load4(unsigned* v,BF* p) {
    unsigned a=__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]) : "r"(a));
}

// Four warps stripe 64 columns. Zero-fill the masked rows of the last tile.
template<bool Down,int DIM,int OUT>
__device__ __forceinline__ void matrix(const BF* x,const BF* wt,float* dst,
                                       int begin,int len,const int* perm) {
    __shared__ __align__(16) BF sa[2][BM*64], sb[2][64*64];
    __shared__ int slots[BM];
    int tid=threadIdx.x, warp=tid/32, lane=tid%32, col=blockIdx.x*64;
    if(tid<BM) slots[tid]=tid<len ? (Down ? begin+tid : perm[begin+tid]/K) : -1;
    __syncthreads();
    wt+=Index(col)*DIM;
    auto stage=[&](int k,int ping) {
        int v=tid%8;
        #pragma unroll
        for(int r=tid/8;r<BM;r+=16) {
            int row=slots[r];
            copy16(sa[ping]+sector(r,v),row<0 ? x : x+Index(row)*DIM+k+8*v,row>=0);
        }
        #pragma unroll
        for(int r=tid/8;r<64;r+=16)
            copy16(sb[ping]+sector(r,v),wt+Index(r)*DIM+k+8*v,true);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[BM/16][8]={};
    stage(0,0);
    #pragma unroll 1
    for(int k=0,ping=0;k<DIM;k+=64,ping^=1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if(k+64<DIM) stage(k+64,ping^1);
        #pragma unroll
        for(int d=0;d<4;d++) {
            unsigned b[4];
            load4(b,sb[ping]+sector(warp*16+(lane&7)+8*(lane/16),2*d+(lane/8&1)));
            #pragma unroll
            for(int m=0;m<BM/16;m++) {
                unsigned a[4];
                load4(a,sa[ping]+sector(m*16+(lane&15),2*d+lane/16));
                mma16(acc[m],a,b);
                mma16(acc[m]+4,a,b+2);
            }
        }
    }
    #pragma unroll
    for(int m=0;m<BM/16;m++) for(int h=0;h<2;h++) {
        int r=m*16+lane/4+h*8;
        if(r<len) for(int n=0;n<2;n++) {
            int j=col+warp*16+2*(lane%4)+n*8, p=n*4+h*2;
            *reinterpret_cast<float2*>(dst+Index(begin+r)*OUT+j)=make_float2(acc[m][p],acc[m][p+1]);
        }
    }
}
"""


_PROJECT = Template(r"""
__device__ inline float unpack(BF x) { return __uint_as_float(unsigned(x)<<16); }

template<bool Down,bool Thick>
__device__ __forceinline__ void project(const BF* x,const BF* wt,Table* t,float* dst) {
    constexpr int DIM=Down ? I_DIM : D, OUT=Down ? D : 2*I_DIM;
    int job=blockIdx.y;
    if(job>=(Thick ? t->large : t->small)) return;
    int run=Thick ? t->large_tiles()[3*job] : t->small_runs()[job];
    int e=t->run_experts()[run], count=t->counts()[e];
    if(count<1 || (count>CUT)!=Thick) return;
    int begin=t->offsets()[e]+(Thick ? t->large_tiles()[3*job+1] : 0);
    int len=Thick ? t->large_tiles()[3*job+2] : count;
    wt+=Index(e)*OUT*DIM;
    #if __CUDA_ARCH__ >= 800
    if constexpr(Thick && DIM%64==0 && OUT%64==0) {
        matrix<Down,DIM,OUT>(x,wt,dst,begin,len,t->sorted_routes());
        return;
    }
    #endif
    // Unpadded warp dots also cover odd widths and pre-MMA devices.
    constexpr int cols=Thick ? 64 : 8;
    int lane=threadIdx.x%32, first=blockIdx.x*cols;
    for(int col=first+threadIdx.x/32;col<min(first+cols,OUT);col+=blockDim.x/32) {
        for(int r=0;r<len;r++) {
            int slot=begin+r, row=Down ? slot : t->sorted_routes()[slot]/K;
            float acc=0.f;
            for(int d=lane;d<DIM;d+=32)
                acc=fmaf(unpack(x[Index(row)*DIM+d]),unpack(wt[Index(col)*DIM+d]),acc);
            for(int d=16;d;d/=2) acc+=__shfl_down_sync(~0u,acc,d);
            if(!lane) dst[Index(slot)*(Down ? STRIDE : OUT)+col]=acc;
        }
    }
}
extern "C" __global__ void thin_gu(const BF* x,const BF* w,Table* t,float* gu) {
    project<false,false>(x,w,t,gu);
}
extern "C" __global__ void thick_gu(const BF* x,const BF* w,Table* t,float* gu) {
    project<false,true>(x,w,t,gu);
}
extern "C" __global__ void thin_down(const BF* x,const BF* w,Table* t) {
    project<true,false>(x,w,t,t->projected());
}
extern "C" __global__ void thick_down(const BF* x,const BF* w,Table* t) {
    project<true,true>(x,w,t,t->projected());
}
extern "C" __global__ void activate(const float* gu,BF* hidden,const Table* t) {
    Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=Index(t->routes)*I_DIM) return;
    Index j=(i/I_DIM)*2*I_DIM+i%I_DIM;
    float g=gu[j], v=g/(1.f+__expf(-g))*gu[j+I_DIM];
    unsigned bits=__float_as_uint(v);
    hidden[i]=BF((bits+0x7fffu+((bits>>16)&1u))>>16);
}
extern "C" __global__ void combine(Table* t,const float* weights,float* out) {
    Index i=Index(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=Index(R)*D) return;
    int row=i/D, d=i%D;
    float sum=0.f;
    if(row*K<$bound) {
        const int* inv=t->inverse_perm();
        const float* projected=t->projected();
        for(int rank=0;rank<K;rank++) {
            int s=row*K+rank;
            $accumulate
        }
    }
    out[i]=sum;
}
""")
