"""Blackwell Ultra instruction probes and standalone CUDA 13.2 sources."""

import re
from typing import NamedTuple

from selkie.algebra.layout import Swizzle, check_b300_smem_bounds, check_b300_tmem_bounds
from selkie.ir import Tcgen05Tile

MODIFIERS = (".scale_vec::4X", ".block16")
PROBES = ((128, 128, 64), (128, 128, 96), (128, 256, 96), (256, 128, 96), (256, 256, 96))
SWIZZLE128 = Swizzle.from_cute(3, 4, 3)
SWIZZLE128.validate_atom_bits(128)
_AB = (1 << 46) | (1 << 16) | (64 << 32) | (2 << 61)
_SF = (1 << 46) | (8 << 32) | (1 << 16)
_GUARD = """#if __CUDA_ARCH__ != 1030 || !defined(__CUDA_ARCH_SPECIFIC__)
#error Requires -arch=sm_103a
#endif
"""


def _arch(arch):
    if arch != "sm103":
        raise ValueError("requires sm103")


def validate_sm103_source(src):
    if not (src.startswith(_GUARD) or re.search(r"^\.target sm_103a\s*$", src, re.M)):
        raise ValueError("missing sm_103a target")
    if re.search(r"\.scale_vec::4X\s*\.block16|\.block16\s*\.scale_vec::4X", src):
        raise ValueError("combined block scale modifiers")
    if "/dev/shm" in src or "dlopen" in src or re.search(r"\.so\b", src):
        raise ValueError("unexpected shared object or filesystem reference")
    return src


def k96_scale_layout(n):
    if type(n) is not int or n not in (128, 256):
        raise ValueError("unsupported scale width")
    return "per_k" if n == 256 else "per_128"


def k96_mma_modifier(spelling):
    if spelling not in MODIFIERS:
        raise ValueError("expected a single block scale modifier")
    return spelling


def nvfp4_idesc(m, n, k, cta_group):
    """Return the dense E2M1/UE4M3 descriptor and B scale plane order."""
    layout = k96_scale_layout(n) if k == 96 else "per_128"
    Tcgen05Tile(m, n, k, cta_group, layout, 512).validate("sm103")
    return (int(k == 96) << 31) | (m << 20) | (n << 14) | 0x480, layout


class K96Plan(NamedTuple):
    k96_steps: int
    tail_k: int

    @property
    def needs_padding(self):
        return self.tail_k not in (0, 64)


def plan_k96_steps(k):
    if type(k) is not int or k <= 0:
        raise ValueError("expected positive K")
    return K96Plan(*divmod(k, 96))


def probe_smem(n, k, group):
    return (128 + n // group) * 128 + (1 + n // 128) * (1 if k == 64 else 2) * 512


def k96_probe_ptx(m, n, k, spelling=".scale_vec::4X", *, arch="sm103"):
    """One 128-thread CTA per 128 output rows.

    Each input slab contains swizzled A, swizzled local B, local A scales
    and all B scales. Each scale plane is 512 bytes. Output is FP32.
    """
    _arch(arch)
    group = m // 128
    desc, _ = nvfp4_idesc(m, n, k, group)
    mod = k96_mma_modifier(spelling)
    size = probe_smem(n, k, group)
    check_b300_smem_bounds(size)
    planes = 1 if k == 64 else 2
    check_b300_tmem_bounds(1, n, 1, planes)
    copies = []
    b_offset = planes * (n // 32)
    for i in range(planes * (1 + n // 128)):
        offset = (128 + n // group) * 8 + i * 32
        column = 4*i if i < planes else b_offset + 4*(i-planes)
        copies.append(f"""    add.u32 tmp, sf, {column};
    add.u64 sd, base, {_SF + offset};
    tcgen05.cp.cta_group::{group}.32x128b.warpx4 [tmp], sd;""")
    cluster = ".reqnctapercluster 2,1,1" if group == 2 else ""
    sync = ("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;"
            if group == 2 else "bar.sync 0;")
    mask = ".reg .b16 mask;" if group == 2 else ""
    set_mask = "mov.u16 mask, 3;" if group == 2 else ""
    commit = ("multicast::cluster.b64 [bar], mask;" if group == 2 else "b64 [bar];")
    regs = ", ".join(f"v{i}" for i in range(16))
    stores = "\n".join(
        f"    st.global.v4.b32 [dst+{4*i}], {{v{i},v{i+1},v{i+2},v{i+3}}};"
        for i in range(0, 16, 4))
    return validate_sm103_source(f""".version 9.2
.target sm_103a
.address_size 64
.extern .shared .align 1024 .b8 slab[];
.visible .entry probe(.param .u64 input_ptr, .param .u64 output_ptr)
.reqntid 128,1,1
{cluster}
{{
    .shared .align 8 .b64 done;
    .shared .align 4 .b32 allocation;
    .reg .pred p;
    {mask}
    .reg .b32 t, rank, i, a, b, c, d, sh, ptr, bar, acc, sf, sb, tmp, id, v<16>;
    .reg .b64 src, dst, ad, bd, base, sd;
    mov.u32 t, %tid.x;
    mov.u32 rank, %ctaid.x;
    mov.u32 sh, slab;
    mov.u32 bar, done;
    ld.param.u64 src, [input_ptr];
    mad.lo.u32 i, rank, {size}, 0;
    mad.lo.u32 i, t, 16, i;
    cvt.u64.u32 base, i;
    add.u64 src, src, base;
    shl.b32 i, t, 4;
COPY:
    add.u32 ptr, sh, i;
    ld.global.v4.b32 {{a,b,c,d}}, [src];
    st.shared.v4.b32 [ptr], {{a,b,c,d}};
    add.u64 src, src, 2048;
    add.u32 i, i, 2048;
    setp.lt.u32 p, i, {size};
    @p bra COPY;
    setp.ne.u32 p, t, 0;
    @p bra INIT;
    mbarrier.init.shared::cta.b64 [bar], 1;
    fence.mbarrier_init.release.cluster;
INIT:
    fence.proxy.async.shared::cta;
    setp.ge.u32 p, t, 32;
    @p bra ALLOCATED;
    mov.u32 ptr, allocation;
    tcgen05.alloc.cta_group::{group}.sync.aligned.shared::cta.b32 [ptr], 512;
    tcgen05.relinquish_alloc_permit.cta_group::{group}.sync.aligned;
ALLOCATED:
    bar.sync 0;
    {sync}
    ld.shared.u32 acc, [allocation];
    or.b32 tmp, t, rank;
    setp.ne.u32 p, tmp, 0;
    @p bra WAIT;
    shr.u32 tmp, sh, 4;
    cvt.u64.u32 base, tmp;
    add.u64 ad, base, {_AB};
    add.u64 bd, ad, 1024;
    add.u32 sf, acc, {n};
    add.u32 sb, sf, {b_offset};
{chr(10).join(copies)}
    mov.b32 id, 0x{desc:08x};
    tcgen05.mma.cta_group::{group}.kind::mxf4nvf4.block_scale{mod} [acc], ad, bd, id, [sf], [sb], p;
    {set_mask}
    tcgen05.commit.cta_group::{group}.mbarrier::arrive::one.shared::cluster.{commit}
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 p, [bar], 0;
    @!p bra WAIT;
    tcgen05.fence::after_thread_sync;
    ld.param.u64 dst, [output_ptr];
    mad.lo.u32 i, rank, 128, t;
    mul.wide.u32 base, i, {4*n};
    add.u64 dst, dst, base;
    shr.u32 tmp, t, 5;
    shl.b32 tmp, tmp, 21;
    add.u32 ptr, acc, tmp;
    mov.u32 i, 0;
READ:
    tcgen05.ld.sync.aligned.32x32b.x16.b32 {{{regs}}}, [ptr];
    tcgen05.wait::ld.sync.aligned;
{stores}
    add.u64 dst, dst, 64;
    add.u32 ptr, ptr, 16;
    add.u32 i, i, 16;
    setp.lt.u32 p, i, {n};
    @p bra READ;
    tcgen05.fence::before_thread_sync;
    {sync}
    setp.ge.u32 p, t, 32;
    @p bra END;
    tcgen05.dealloc.cta_group::{group}.sync.aligned.b32 acc, 512;
END:
    ret;
}}
""")


def k96_persistent_tma_source(stages=3, width=256, group=2, direct_bf16=True,
                              spelling=".scale_vec::4X", padded=False, *, arch="sm103",
                              paired=True):
    """One or two 48-byte payloads at 64-byte intervals per 128-byte TMA row.

    Pass logical K. The last stage is zero filled to a whole box, including
    scale planes. A has [M/128, boxes, slots, 2, 512] bytes and B has
    [N/width, boxes, slots, 2, width/128, 512]. The K64 tail uses plane
    zero alone, so the two 128-row B groups are adjacent for either K.
    """
    return _persistent("nvfp4", stages, width, 2, group, direct_bf16, arch,
                       96, 2 if paired else 1, k96_mma_modifier(spelling), padded)


def bf16_fp8_tma_source(codec, stages=4, width=256, depth=2, group=2,
                        direct_bf16=True, *, arch="sm103"):
    """Dense BF16/FP8 or native NVFP4 K64. Depth counts 64-byte segments."""
    if codec not in ("bf16", "fp8", "nvfp4"):
        raise ValueError("unsupported codec")
    return _persistent(codec, stages, width, depth, group, direct_bf16, arch,
                       {"bf16": 16, "fp8": 32, "nvfp4": 64}[codec], 2*depth,
                       MODIFIERS[0], False)


def _persistent(codec, stages, width, depth, group, direct, arch, mma_k, slots, mod, padded):
    _arch(arch)
    if (any(type(v) is not int for v in (stages, width, depth, group))
            or not 2 <= stages <= 6 or depth not in (1, 2)
            or width not in (128, 256) or group not in (1, 2)):
        raise ValueError("invalid pipeline geometry")
    fp4 = codec == "nvfp4"
    planes = 2 if mma_k == 96 else int(fp4)
    box = depth * 64
    accumulators = 1 if fp4 and width == 256 else 2
    scale_bytes = slots * planes * 512
    shared = stages * ((128 + width//group)*box + scale_bytes*(1 + width//128))
    check_b300_smem_bounds(shared)
    if fp4:
        # Reserve equally sized, naturally aligned A and B scale regions.
        check_b300_tmem_bounds(accumulators, width, stages, slots * planes // 2)
        desc = nvfp4_idesc(128*group, width, mma_k, group)[0]
        op = f"mxf4nvf4.block_scale{mod} [%0], %1, %2, %3, [%5], [%6], p;"
    else:
        desc = (group << 27) | (width << 14) | (0x490 if codec == "bf16" else 0x10)
        masks = ",".join(["%5"] * (4*group))
        kind = "f16" if codec == "bf16" else "f8f6f4"
        op = f"{kind} [%0], %1, %2, %3, {{{masks}}}, p;"
    registers = ",".join(f"%{i}" for i in range(128))
    outputs = ",".join(f'"=f"(v[{i}])' for i in range(128))
    return validate_sm103_source(_GUARD + f"""
#define STAGES {stages}
#define WIDTH {width}
#define GROUP {group}
#define SHARED_BYTES {shared}
#define FP4 {int(fp4)}
#define BF16_OUT {int(direct)}
#define MMA_GROUP "cta_group::{group}"
#define MMA "tcgen05.mma.cta_group::{group}.kind::{op}"
#define LOAD "tcgen05.ld.sync.aligned.32x32b.x128.b32 {{{registers}}}, [%128];"
#define OUTPUTS {outputs}
using U64 = unsigned long long;
constexpr int bytes_k = {box}, slots = {slots}, mma_k = {mma_k}, planes = {planes};
constexpr int accumulators = {accumulators}, columns = {512 if fp4 else accumulators*width};
constexpr unsigned descriptor = 0x{desc:08x}u;
constexpr bool padded = {str(bool(padded)).lower()};
constexpr U64 layout = {_AB if depth == 2 else (1<<46)|(1<<16)|(32<<32)|(4<<61)}ull;
#if FP4
constexpr U64 scale_layout = {_SF}ull;
#endif
""" + _TMA)


_TMA = r"""
struct alignas(128) TensorMap { U64 opaque[16]; };
constexpr int readers = WIDTH, groups_b = WIDTH / 128;
constexpr int b_offset = groups_b*planes*4, sf_stride = 2*b_offset;
static_assert(accumulators*WIDTH + STAGES*slots*sf_stride <= columns);
struct Stage {
    unsigned char a[128][bytes_k], b[WIDTH/GROUP][bytes_k];
#if FP4
    unsigned char sa[slots][planes][512], sb[slots][planes][groups_b][512];
#endif
};
static_assert(sizeof(Stage)*STAGES == SHARED_BYTES);

__device__ __forceinline__ void wait_phase(unsigned barrier, unsigned phase) {
    unsigned done, spins = 0;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(done)
                     : "r"(barrier), "r"(phase) : "memory");
        // Fail the launch on a stalled peer, never reuse an unfinished stage.
        if (!done && ++spins == 65536u) asm volatile("trap;");
    } while (!done);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void copy_tile(void *p, const TensorMap *map,
                                          int x, int y, unsigned ready) {
    unsigned dst = __cvta_generic_to_shared(p);
#if GROUP == 2
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2 "
#else
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
#endif
                 "[%0], [%1, {%2, %3}], [%4];" :: "r"(dst), "l"(map),
                 "r"(x), "r"(y), "r"(ready) : "memory");
}

__device__ __forceinline__ void commit_mma(unsigned barrier) {
#if GROUP == 2
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster."
                 "multicast::cluster.b64 [%0], %1;"
                 :: "r"(barrier), "h"((unsigned short)3) : "memory");
#else
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(barrier) : "memory");
#endif
}

__device__ __forceinline__ void arrive_leader(unsigned bar) {
#if GROUP == 2
    unsigned peer;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer) : "r"(bar));
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                 :: "r"(peer) : "memory");
#else
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
#endif
}

#if FP4 && GROUP == 1
template<int size>
__device__ __forceinline__ void copy_scales(void *p, const unsigned char *src,
                                            int index, unsigned bar) {
    unsigned dst = __cvta_generic_to_shared(p);
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], %2, [%3];" :: "r"(dst), "l"(src+index*size),
                 "n"(size), "r"(bar) : "memory");
}
#endif

// GROUP=2 is launched with CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = (2,1,1).
extern "C" __global__ __launch_bounds__(readers+64)
void persistent(const __grid_constant__ TensorMap a, const __grid_constant__ TensorMap b,
#if FP4 && GROUP == 2
                const __grid_constant__ TensorMap sa, const __grid_constant__ TensorMap sb,
#elif FP4
                const unsigned char *sa, const unsigned char *sb,
#endif
#if BF16_OUT
                unsigned short *out,
#else
                float *out,
#endif
                int M, int n, int K) {
    extern __shared__ __align__(1024) unsigned char storage[];
    auto stages = reinterpret_cast<Stage *>(storage);
    if (M % (128*GROUP) || n % WIDTH || (mma_k == 96 ?
        (!padded && K%96 != 0 && K%96 != 64) : K%(mma_k*slots) != 0)) return;
    int instructions = (K + mma_k-1)/mma_k;
    int steps = (instructions+slots-1)/slots;
    int rows = M/(128*GROUP), tiles = n/WIDTH;
    __shared__ unsigned addr;
    __shared__ U64 barriers[2 * STAGES + 2 * accumulators];
    unsigned full = __cvta_generic_to_shared(barriers);
    unsigned empty = full + 8*STAGES, ready = empty + 8*STAGES;
    unsigned free_acc = ready + 8*accumulators;
    int t = threadIdx.x, lane = t & 31;
    int rank = blockIdx.x % GROUP;
    if (t < 2 * STAGES + 2 * accumulators) {
        unsigned count = t >= 2 * STAGES + accumulators ? GROUP * readers/32 : 1;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                     :: "r"(full+t*8), "r"(count) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#if GROUP == 2
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
#if GROUP == 2
    asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
#endif
    if (t >= readers+32) {
        unsigned p = __cvta_generic_to_shared(&addr);
        asm volatile("tcgen05.alloc." MMA_GROUP ".sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(p), "n"(columns) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit." MMA_GROUP ".sync.aligned;" ::: "memory");
    }
    __syncthreads();
    unsigned dest = addr;
    unsigned leader_full = full;
#if GROUP == 2
    // The TMA destinations remain local. Only the completion address
    // names rank zero, for both payloads and unswizzled scale boxes.
    asm("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(leader_full) : "r"(full));
#endif
    // Ring positions continue across tile boundaries, even for partial laps.
    int slot = 0, iter = 0;
    unsigned phase = 0;
    for (int tile = blockIdx.x/GROUP; tile < rows*tiles; tile += gridDim.x/GROUP, ++iter) {
        int first = tile / (8*tiles) * 8;
        int local = tile - first*tiles, height = min(8, rows-first);
        int m = 128*(GROUP*(first + local%height) + rank), col = WIDTH*(local/height);
        int ab = iter % accumulators;
        unsigned acc = dest + ab*WIDTH, parity = (iter / accumulators) & 1;
        if (t == readers) {
            // One producer issues both operands and all scales per CTA.
            for (int i = 0; i < steps; ++i) {
                if (iter*steps+i >= STAGES)
                    wait_phase(empty+8*slot, phase^1u);
                Stage &s = stages[slot];
                unsigned bar = leader_full+8*slot;
                if (!rank)
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                                 :: "r"(bar), "n"(GROUP*sizeof(Stage)) : "memory");
                copy_tile(s.a, &a, i*bytes_k, m, bar);
                copy_tile(s.b, &b, i*bytes_k, col+rank*(WIDTH/GROUP), bar);
#if FP4 && GROUP == 2
                copy_tile(s.sa, &sa, 0, (m/128*steps+i)*(sizeof(s.sa)/128), bar);
                copy_tile(s.sb, &sb, 0, (col/WIDTH*steps+i)*(sizeof(s.sb)/128), bar);
#elif FP4
                copy_scales<sizeof(s.sa)>(s.sa,sa,m/128*steps+i,bar);
                copy_scales<sizeof(s.sb)>(s.sb,sb,col/WIDTH*steps+i,bar);
#endif
                if (++slot == STAGES) { slot = 0; phase ^= 1; }
            }
        } else if (t == readers+32 && !rank) {
            if (iter >= accumulators) wait_phase(free_acc+8*ab, parity^1u);
            for (int i = 0; i < steps; ++i) {
                Stage &s = stages[slot];
                wait_phase(full+8*slot, phase);
                #pragma unroll
                for (int j = 0; j < slots; ++j) {
                    int index = i*slots+j;
                    if (mma_k == 96 && index >= instructions) break;
                    int offset = j*(mma_k == 96 ? 64 : 32);
                    U64 ad = layout | (__cvta_generic_to_shared(&s.a[0][offset]) >> 4);
                    U64 bd = layout | (__cvta_generic_to_shared(&s.b[0][offset]) >> 4);
                    unsigned id = descriptor;
#if FP4
                    unsigned sf = dest + accumulators*WIDTH + (slot*slots+j)*sf_stride;
                    unsigned bf = sf + b_offset;
                    if (!padded && mma_k == 96 && K-index*96 == 64)
                        id &= 0x7fffffffu;
                    #pragma unroll
                    for (int h = 0; h < (1+groups_b)*planes; ++h) {
                        auto ptr = h < planes ? s.sa[j][h] :
                            s.sb[j][(h-planes)/groups_b][(h-planes)%groups_b];
                        U64 sd = scale_layout | (__cvta_generic_to_shared(ptr) >> 4);
                        unsigned dst = h < planes ? sf+4*h : bf+4*(h-planes);
                        asm volatile("tcgen05.cp." MMA_GROUP ".32x128b.warpx4 [%0], %1;"
                                     :: "r"(dst), "l"(sd) : "memory");
                    }
#endif
                    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; " MMA " }"
                        :: "r"(acc), "l"(ad), "l"(bd), "r"(id), "r"(index)
#if FP4
                           , "r"(sf), "r"(bf)
#else
                           , "r"(0u)
#endif
                        : "memory");
                }
                commit_mma(empty+8*slot);
                if (++slot == STAGES) { slot = 0; phase ^= 1; }
            }
            commit_mma(ready+8*ab);
        } else if (t < readers) {
            wait_phase(ready+8*ab, parity);
            unsigned warp = ((t & 127) >> 5) << 21;
            float v[128];
            asm volatile(LOAD "tcgen05.wait::ld.sync.aligned;"
                         : OUTPUTS : "r"(acc+warp+(t & 128)) : "memory");
            // Early release after the complete 128-column warpgroup read.
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            __syncwarp();
            if (!lane) arrive_leader(free_acc+8*ab);
            auto dst = out + (m+(t & 127))*n + col+(t & 128);
            #pragma unroll
            for (int j = 0; j < 128; j += 8) {
#if BF16_OUT
                unsigned pair[4];
                #pragma unroll
                for (int h=0; h<4; ++h)
                    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair[h])
                        : "f"(v[j+2*h+1]), "f"(v[j+2*h]));
                asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                    :: "l"(dst+j), "r"(pair[0]), "r"(pair[1]), "r"(pair[2]),
                       "r"(pair[3]) : "memory");
#else
                asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                    :: "l"(dst+j), "f"(v[j]), "f"(v[j+1]), "f"(v[j+2]),
                       "f"(v[j+3]), "f"(v[j+4]), "f"(v[j+5]),
                       "f"(v[j+6]), "f"(v[j+7]) : "memory");
#endif
            }
        }
    }
    __syncthreads();
#if GROUP == 2
    asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
#endif
    if (t >= readers+32)
        asm volatile("tcgen05.dealloc." MMA_GROUP ".sync.aligned.b32 %0, %1;"
                     :: "r"(dest), "n"(columns) : "memory");
}
"""


def quant16_source(*, arch="sm103"):
    """One thread per 16 BF16 values. K is a multiple of 64.

    Scale storage rounds rows up to 128. Zero the unused rows before use.
    """
    _arch(arch)
    return validate_sm103_source(_GUARD + r"""
extern "C" __global__ void quant16(const uint4 *input, unsigned long long *packed,
                                  unsigned char *scales, int m, int k) {
    int i = blockIdx.x*blockDim.x + threadIdx.x, cols = k/16;
    if (i >= m*cols) return;
    uint4 data[2] = {input[2*i], input[2*i+1]};
    float x[16], peak = 0.f;
    #pragma unroll
    for (int j=0; j<16; ++j) {
        unsigned bits = reinterpret_cast<unsigned *>(&data)[j/2];
        x[j] = __uint_as_float((j&1 ? bits : bits<<16) & 0xffff0000u);
        peak = fmaxf(peak, fabsf(x[j]));
    }
    unsigned short s;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(s) : "f"(peak/6.f));
    int row = i/cols, col = i%cols;
    scales[((row/128*(cols/4)+col/4)*32+row%32)*16+(row/32%4)*4+col%4] = s;
    float scale;
    asm("{ .reg .b32 h; .reg .b16 a,b; cvt.rn.f16x2.e4m3x2 h,%1; "
        "mov.b32 {a,b},h; cvt.f32.f16 %0,a; }" : "=f"(scale) : "h"(s));
    unsigned long long result = 0;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        unsigned short pair;
        float lo = scale ? x[2*j]/scale : 0.f, hi = scale ? x[2*j+1]/scale : 0.f;
        asm("{ .reg .b8 x; cvt.rn.satfinite.e2m1x2.f32 x,%1,%2; cvt.u16.u8 %0,x; }" : "=h"(pair) : "f"(hi), "f"(lo));
        result |= (unsigned long long)(pair & 255) << (8*j);
    }
    packed[i] = result;
}
""")


# (elements per conversion, bits, mantissa bits, exponent bias, max finite)
_FORMATS = {"e2m1": (4, 4, 1, 1, "6.f"), "e4m3": (4, 8, 3, 7, "448.f"),
            "bf16": (2, 16, 7, 127, "0x1.fep127f"), "f16": (2, 16, 10, 15, "65504.f")}


def cvt_rs_source(kind, seed=3101, *, arch="sm103"):
    return _round_source(kind, seed, arch, True)


def cvt_rs_sw_source(kind, seed=3101, *, arch="sm103"):
    return _round_source(kind, seed, arch, False)


def _round_source(kind, seed, arch, hardware):
    """Four packed conversions per Philox counter, vector-aligned inputs."""
    _arch(arch)
    if kind not in _FORMATS or type(seed) is not int or not 0 <= seed < 1 << 64:
        raise ValueError("invalid format or Philox seed")
    lanes, bits, mant, bias, limit = _FORMATS[kind]
    output, reg, constraint = ("unsigned short", 16, "h") if bits == 4 else ("unsigned", 32, "r")
    if hardware:
        op = "cvt.rs" + (".satfinite" if lanes == 4 else "") + f".{kind}x{lanes}.f32"
        args = "{%4,%3,%2,%1}, %5" if lanes == 4 else "%2, %1, %3"
        inputs = ", ".join(f'"f"(x[{i}])' for i in range(lanes))
        convert = f"""
        asm("{{ .reg .b{reg} d; {op} d, {args}; mov.b{reg} %0,d; }}"
            : "={constraint}"(value) : {inputs}, "r"(rb));"""
    else:
        # Round the magnitude in units of the target ULP. Subnormal inputs
        # share the minimum normal binade's spacing. E2M1 pairs consume
        # corresponding bytes of the two halves of the random word.
        shift = "((j&1)*16 + (j/2)*8)" if bits == 4 else f"(j*{32//lanes})"
        random_bits = min(32//lanes, 23-mant)
        convert = f"""
        value = 0;
        #pragma unroll
        for (int j=0; j<{lanes}; ++j) {{
            float a = fminf(fabsf(x[j]), {limit});
            int e = max(int(__float_as_uint(a)>>23)-127, 1-{bias});
            float units = ldexpf(a, {mant}-e);
            unsigned code = ((e+{bias}-1)<<{mant}) + unsigned(units);
            unsigned r = (rb >> {shift}) & {(1 << random_bits)-1}u;
            code += units-unsigned(units) + r*0x1p-{random_bits}f >= 1.f;
            code |= (__float_as_uint(x[j])>>31) << {bits-1};
            value |= code << (j*{bits});
        }}"""
    return validate_sm103_source(_GUARD + f"""
__device__ __forceinline__ uint4 philox4x32_10(unsigned id) {{
    unsigned a=id, b=0, c=0, d=0, k0={seed & 0xffffffff}u, k1={seed >> 32}u;
    #pragma unroll
    for (int i=0; i<10; ++i) {{
        unsigned u=0xd2511f53u, v=0xcd9e8d57u;
        unsigned left = __umulhi(v,c)^b^k0, right = __umulhi(u,a)^d^k1;
        b=v*c; d=u*a; a=left; c=right;
        k0+=0x9e3779b9u; k1+=0xbb67ae85u;
    }}
    return make_uint4(a,b,c,d);
}}
extern "C" __global__ void rounding(const float *src, {output} *dst, int n) {{
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    uint4 random = philox4x32_10(i);
    #pragma unroll
    for (int h=0; h<4; ++h) {{
        unsigned g=4*i+h;
        if (g >= n/{lanes}) return;
        unsigned rb = reinterpret_cast<unsigned *>(&random)[h];
        auto x = src + g*{lanes};
        {output} value;
        {convert}
        dst[g] = value;
    }}
}}
""")
