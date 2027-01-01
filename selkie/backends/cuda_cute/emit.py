"""CPU-only CuTe layout planning, weight packing and standalone CUDA C++17 source.

The one-warp kernels use PTX directly, so certification needs only the CUDA
toolkit. Matrix operands are output-major [M,K], [N,K]. Grid comments specify
blocks, not threads.
"""
from dataclasses import dataclass
import math

import numpy as np

from selkie._schedule import Schedule
from selkie.algebra.layout import Swizzle
from selkie.lower.gqa_flash_decode import (
    DECODE_RESOURCE_PROFILES, DecodeResources, GQAFlashDecodeIR, SplitKVSchedule, select_split_kv,
)
from selkie.lower.plan import (
    CUDA_BLOCK_GROUPS, CUDA_DELTA_WIDTHS, CUDA_SPARSE_WIDTHS, kernel_launch_geometry,
    verify_cuda_dims as _check_dims, verify_cuda_flash, verify_cuda_linear, verify_cuda_moe,
)
from selkie.schedule import NVIDIA_ARCHES as SUPPORTED_CUDA_ARCHES
from .ops_cuh import emit_ops_cuh


_W8_FIELDS = (3, 4, 3)
W8_SWIZZLE = Swizzle.from_cute(*_W8_FIELDS)
W8_SWIZZLE.validate_atom_bits(128)
if any(W8_SWIZZLE(i * 128) != (i ^ (i >> 3)) * 128 for i in range(64)):
    raise ValueError("incompatible tiled vector swizzle")
_SWIZZLE = "Swizzle<%d,%d,%d>" % _W8_FIELDS
_CODECS = ("w8a8", "fp16", "bf16", "nvfp4", "mxfp8", "q4_g64", "fp8_e4m3fn")
_FP8_GUARD = ("defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && "
              "(!defined(__CUDACC_VER_MAJOR__) || (__CUDACC_VER_MAJOR__ > 12 || "
              "(__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4)))")


def arch_sm_number(arch: str) -> int:
    if arch not in SUPPORTED_CUDA_ARCHES:
        raise ValueError(f"unsupported CUDA architecture {arch!r}")
    return int(arch[2:])


def arch_supports_pdl(arch: str) -> bool:
    return arch_sm_number(arch) >= 90


def arch_supports_bf16(arch: str) -> bool:
    return arch_sm_number(arch) >= 80


def arch_supports_cp_async(arch: str) -> bool:
    return arch_sm_number(arch) >= 80


def arch_supports_fp8(arch: str) -> bool:
    return arch_sm_number(arch) >= 89


def arch_supports_fp4(arch: str) -> bool:
    return arch_sm_number(arch) >= 100


def _check(arch, pdl, *dims):
    if not arch_supports_pdl(arch) and pdl:
        raise ValueError("PDL requires sm90 or sm100 or sm103")
    _check_dims(*dims)


@dataclass(frozen=True, slots=True)
class CuteKernelDescriptor:
    op_kind: str
    arch: str
    cta_tile: tuple[int, int, int]
    mma_atom: str
    smem_swizzle: str
    sf_atom: str
    has_pdl: bool
    has_tma: bool
    uses_fp8: bool
    uses_fp4: bool
    shared_bytes: int
    threads: int


def emit_cute_dsl_descriptor(op_kind: str, arch: str, shape: tuple[int, ...],
                             codec: str = "w8a8", *, pdl_overlap: bool = False) -> CuteKernelDescriptor:
    """Plan the native CuTe path. Portable inline PTX also supports smaller warp tiles."""
    _check(arch, pdl_overlap, *shape)
    if not shape or not op_kind or codec not in _CODECS + ("fp8",):
        raise ValueError("expected an operation, a nonempty shape and a supported codec")
    attention = any(s in op_kind.lower() for s in ("flash", "attention", "attn", "prefill"))
    if codec == "bf16" and not arch_supports_bf16(arch):
        raise ValueError("native BF16 MMA requires sm80 or later")
    if codec == "fp8_e4m3fn" and not arch_supports_fp8(arch):
        raise ValueError("native FP8 MMA requires sm89 or later")
    fp8 = codec in ("fp8_e4m3fn", "fp8", "mxfp8") and not attention
    if fp8 and codec != "mxfp8" and not arch_supports_fp8(arch):
        raise ValueError("native FP8 MMA requires sm89 or later")
    fp8 = fp8 and arch_supports_fp8(arch)
    fp4 = codec == "nvfp4" and arch_supports_fp4(arch)
    tma = arch_sm_number(arch) >= 90
    if arch == "sm75":
        if codec == "w8a8" and not attention and "moe" not in op_kind.lower():
            tile, bits = (8, 8, 16), 8
            atom = "SM75_8x8x16_S32S8S8S32_TN"
        else:
            tile, bits = (16, 8, 8), 16
            atom = "SM75_16x8x8_F32F16F16F32_TN"
    elif fp4:
        tile, bits = (128, 128, 64), 4
        atom = "SM100_128x128x64_F32NVFP4_SS_TN"
    elif fp8 and arch == "sm103":
        tile, bits = (64, 128, 32), 8
        atom = "SM89_16x8x32_F32E4M3E4M3F32_TN"
    elif fp8 and tma:
        tile, bits = (64, 128, 32), 8
        atom = "SM90_64x128x32_F32E4M3E4M3_SS_TN"
    elif fp8:
        tile, bits = (64, 128, 32), 8
        atom = "SM89_16x8x32_F32E4M3E4M3F32_TN"
    elif codec == "w8a8" and not attention:
        tile, bits = (16, 8, 32), 8
        atom = "SM80_16x8x32_S32S8S8S32_TN"
    elif codec == "fp16":
        tile, bits = (64, 128, 16), 16
        atom = "SM80_16x8x16_F32F16F16F32_TN"
    else:
        tile, bits = (64, 128, 16), 16
        atom = "SM80_16x8x16_F32BF16BF16F32_TN"
    m, n, k = tile
    stages = 2 if m >= 64 else 1
    return CuteKernelDescriptor(op_kind, arch, tile, atom, _SWIZZLE, "SfAtom<128,4>",
                                pdl_overlap, tma, fp8, fp4, stages*(m+n)*k*bits//8, 128 if m >= 64 else 32)


def _source(arch, pdl, body):
    _check(arch, pdl)
    wait = trigger = ""
    if pdl:
        guard = ("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && "
                 "(!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ >= 12)\n    {}();\n#endif")
        wait = guard.format("cudaGridDependencySynchronize")
        trigger = guard.format("cudaTriggerProgrammaticLaunchCompletion")
    header = emit_ops_cuh(arch, pdl_overlap=pdl)
    return header + "\n" + body.replace("@wait", wait).replace("@trigger", trigger)


def _mma(arch, codec):
    if arch == "sm75":
        # Preserve the 16x8 output layout. A is ordered by K half, then M half.
        if codec == "w8a8":
            return "\n".join(f'''asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{{%0,%1}}, {{%2}}, {{%3}}, {{%0,%1}};"
                : "+r"(c[{2*m}]), "+r"(c[{2*m+1}]) : "r"(a[{2*k+m}]), "r"(b[{k}]));'''
                for m in range(2) for k in range(2))
        if codec == "fp16":
            return "\n".join(f'''asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{{%0,%1,%2,%3}}, {{%4,%5}}, {{%6}}, {{%0,%1,%2,%3}};"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                : "r"(a[{2*k}]), "r"(a[{2*k+1}]), "r"(b[{k}]));''' for k in range(2))
        raise ValueError(f"unsupported Turing MMA codec {codec}")
    op = {
        "w8a8": "m16n8k32.row.col.s32.s8.s8.s32",
        "fp16": "m16n8k16.row.col.f32.f16.f16.f32",
        "bf16": "m16n8k16.row.col.f32.bf16.bf16.f32",
        "fp8": "m16n8k32.row.col.f32.e4m3.e4m3.f32",
    }[codec]
    reg = "r" if codec == "w8a8" else "f"
    return f'''asm volatile("mma.sync.aligned.{op} "
            "{{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};"
            : "+{reg}"(c[0]), "+{reg}"(c[1]), "+{reg}"(c[2]), "+{reg}"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));'''


def _dims(names, values):
    if not values:
        return ""
    fields = ", ".join(f"{name} = {value}" for name, value in zip(names, values, strict=True))
    return f"constexpr int {fields};"


def _dense(arch, codec, split, dims=(), *, fanout=()):
    scalar = {"w8a8": "int8_t", "bf16": "__nv_bfloat16", "fp16": "__half", "fp8": "uint8_t"}[codec]
    acc = "int32_t" if codec == "w8a8" else "float"
    name = "selkie_dense_" + codec
    params = "" if dims else ", int M, int N, int K"
    ports = f"const {scalar}* B, {acc}* out{params}"
    dimensions, route, store = _dims("MNK", dims), "", "c[i]"
    if fanout:
        # Route whole N tiles to independent matrices. Keep the same MMA
        # reduction and round once at each original BF16 output boundary.
        if codec != "bf16" or split != 1 or any(n <= 0 or n % 8 for n in fanout) or sum(fanout) != dims[1]:
            raise ValueError("unsupported dense fanout geometry")
        name = "selkie_dense_bf16_fanout"
        dimensions = _dims("MK", (dims[0], dims[2]))
        ports = ", ".join(f"{qual}{scalar}* {key}{j}" for qual, key in (("const ", "B"), ("", "out"))
                          for j in range(len(fanout)))
        route = f"const {scalar}* B; {scalar}* out; int N;\n"
        offset = 0
        for j, width in enumerate(fanout):
            route += (f"    if (n < {offset+width}) {{ B=B{j}; out=out{j}; N={width}; n-={offset}; }} else ")
            offset += width
        route += "return;"
        store = "__float2bfloat16_rn(c[i])"
    mma = _mma(arch, codec)
    if codec == "fp8":
        mma = f'''#if {_FP8_GUARD}
        {mma}
#elif defined(__CUDA_ARCH__)
#error "FP8 MMA requires CUDA 12.4+ (PTX ISA 8.4)"
#endif'''
    return f"""
// Grid (ceil(N/8),ceil(M/16),{split}) x 32. Partial output [{split},M,N].
extern "C" __global__ void {name}(const {scalar}* A, {ports}) {{
    {dimensions}
    constexpr int pack = 4 / sizeof({scalar}), step = 8 * pack;
    __shared__ uint32_t panel[24 * 8];
    int lane = threadIdx.x, group = lane >> 2, j = lane % 4;
    int m = blockIdx.y * 16, n = blockIdx.x * 8;{route}
    const unsigned long long tiles = (static_cast<unsigned long long>(K) + step - 1) / step;
    const int start = tiles * blockIdx.z / {split}, end = tiles * (blockIdx.z + 1ULL) / {split};
    {acc} c[4] = {{}};
    auto swizzle = [](int word) {{ return word ^ ((word >> 3) & 28); }}; // Swizzle<3,4,3>
@wait
    for (int t = start; t < end; ++t) {{
        #pragma unroll
        for (int i = lane; i < 192; i += 32) {{
            int r = i / 8, col = t * step + (i % 8) * pack;
            int row = r < 16 ? m + r : n + r - 16;
            uint32_t v = 0;
            if (row < (r < 16 ? M : N)) {{
                auto src = (r < 16 ? A : B) + size_t(row)*K;
                #pragma unroll
                for (int p = 0; p < pack; ++p)
                    if (col+p < K)
                        reinterpret_cast<{scalar}*>(&v)[p] = src[col+p];
            }}
            panel[swizzle(i)] = v;
        }}
        __syncwarp();
        int x = group * 8 + j;
        uint32_t a[4] = {{panel[swizzle(x)], panel[swizzle(x+64)],
                         panel[swizzle(x+4)], panel[swizzle(x+68)]}};
        uint32_t b[2] = {{panel[swizzle(x+128)], panel[swizzle(x+132)]}};
        {mma}
        __syncwarp();
    }}
    for (int i = 0; i < 4; ++i) {{
        int row = m + group + 8*(i/2), col = n + 2*j + i%2;
        if (row < M && col < N) out[(size_t(blockIdx.z)*M + row)*N + col] = {store};
    }}
@trigger
}}
""" + ("" if split == 1 else f"""
// Second stage, ceil(M*N/256) blocks of 256. Keep INT32 partials exact.
extern "C" __global__ void {name}_split_k_reduce(const {acc}* partial, {acc}* out) {{
    {_dims("MN", dims[:2])}
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x, count = size_t(M)*N;
@wait
    if (i < count) {{
        {acc} total = 0;
        for (int z = 0; z < {split}; ++z) total += partial[z*count + i];
        out[i] = total;
    }}
@trigger
}}
""")


def emit_dense_w8a8_kernel(arch: str, m: int, n: int, k: int, *,
                           split_k: int = 1, pdl_overlap: bool = False) -> str:
    _check(arch, pdl_overlap, m, n, k, split_k)
    if k >= 131072:
        raise ValueError("signed int8 dot may overflow INT32")
    return _source(arch, pdl_overlap, _dense(arch, "w8a8", split_k, (m, n, k)))


def emit_dense_fp16_kernel(arch: str, m: int, n: int, k: int, *,
                           split_k: int = 1, pdl_overlap: bool = False) -> str:
    _check(arch, pdl_overlap, m, n, k, split_k)
    return _source(arch, pdl_overlap, _dense(arch, "fp16", split_k, (m, n, k)))


def emit_dense_bf16_kernel(arch: str, m: int, n: int, k: int, *,
                           split_k: int = 1, pdl_overlap: bool = False, fanout: tuple[int, ...] = ()) -> str:
    _check(arch, pdl_overlap, m, n, k, split_k)
    if not arch_supports_bf16(arch):
        raise ValueError("native BF16 MMA requires sm80 or later")
    return _source(arch, pdl_overlap, _dense(arch, "bf16", split_k, (m, n, k), fanout=fanout))


def emit_dense_fp8_kernel(arch: str, m: int, n: int, k: int, *,
                          split_k: int = 1, pdl_overlap: bool = False) -> str:
    _check(arch, pdl_overlap, m, n, k, split_k)
    if not arch_supports_fp8(arch):
        raise ValueError("native FP8 MMA requires sm89 or later")
    return _source(arch, pdl_overlap, _dense(arch, "fp8", split_k, (m, n, k)))


def _dense_w8a8_tiled(arch, codec="w8a8"):
    if arch == "sm75":
        return ""
    source = r"""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int selkie_w8_sw(int row, int c16) { return row * 8 + (c16 ^ (row & 7)); }
#endif
// Tiled 64x128x128 (2-stage 128B K, cp.async.cg + ldmatrix + warp MMA), 128 threads.
extern "C" __global__ void selkie_dense_@codec_tiled(const int8_t* A, const int8_t* B,
                                                   @acc* out, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int TM = 64, TN = 128, TK = 128, K_C16 = 8, THREADS = 128;
    constexpr int A_C16 = TM * K_C16, B_C16 = TN * K_C16;
    __shared__ __align__(16) uint4 smem[2][A_C16 + B_C16];
    const int tid = threadIdx.x, lane = tid & 31, group = lane >> 2, j = lane & 3;
    const int warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const size_t m = size_t(blockIdx.y) * TM, n = size_t(blockIdx.x) * TN;
    @acc acc[16][4] = {};

    auto issue = [&](int stage, size_t k_off) {
        uint4* sA = smem[stage];
        uint4* sB = smem[stage] + A_C16;
        #pragma unroll
        for (int idx = tid; idx < A_C16; idx += THREADS) {
            int r = idx >> 3, c = idx & 7;
            size_t row = m + r, col = k_off + size_t(c) * 16;
            uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[selkie_w8_sw(r, c)]));
            uint32_t sz = (row < size_t(M) && col < size_t(K)) ? 16u : 0u;
            const void* gptr = sz ? static_cast<const void*>(A + row * size_t(K) + col)
                                  : static_cast<const void*>(A);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(saddr), "l"(gptr), "r"(sz) : "memory");
        }
        #pragma unroll
        for (int idx = tid; idx < B_C16; idx += THREADS) {
            int r = idx >> 3, c = idx & 7;
            size_t row = n + r, col = k_off + size_t(c) * 16;
            uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[selkie_w8_sw(r, c)]));
            uint32_t sz = (row < size_t(N) && col < size_t(K)) ? 16u : 0u;
            const void* gptr = sz ? static_cast<const void*>(B + row * size_t(K) + col)
                                  : static_cast<const void*>(B);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(saddr), "l"(gptr), "r"(sz) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    auto mma_stage = [&](int stage) {
        const uint4* sA = smem[stage];
        const uint4* sB = smem[stage] + A_C16;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a_reg[2][4];
            uint32_t b_reg[8][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int lr = (wm * 2 + mi) * 16 + (lane & 15);
                int lc = ks * 2 + ((lane >> 4) & 1);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[selkie_w8_sw(lr, lc)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a_reg[mi][0]), "=r"(a_reg[mi][1]), "=r"(a_reg[mi][2]), "=r"(a_reg[mi][3])
                             : "r"(addr));
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ni += 2) {
                int lr = (wn * 8 + ni) * 8 + ((lane >> 4) & 1) * 8 + (lane & 7);
                int lc = ks * 2 + ((lane >> 3) & 1);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[selkie_w8_sw(lr, lc)]));
                uint32_t tmp[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(tmp[0]), "=r"(tmp[1]), "=r"(tmp[2]), "=r"(tmp[3]) : "r"(addr));
                b_reg[ni][0] = tmp[0]; b_reg[ni][1] = tmp[1];
                b_reg[ni+1][0] = tmp[2]; b_reg[ni+1][1] = tmp[3];
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    @acc* c = acc[mi * 8 + ni];
                    uint32_t* a = a_reg[mi];
                    uint32_t* b = b_reg[ni];
                    @mma
                }
            }
        }
    };

    issue(0, 0);
    int stage = 0;
    for (size_t k = 0; k < size_t(K); k += TK) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k + TK < size_t(K)) issue(stage ^ 1, k + TK);
        mma_stage(stage);
        stage ^= 1;
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int f = mi * 8 + ni;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                size_t row = m + (wm * 2 + mi) * 16 + group + 8 * (i / 2);
                size_t col = n + (wn * 8 + ni) * 8 + j * 2 + (i & 1);
                if (row < size_t(M) && col < size_t(N)) out[row * size_t(N) + col] = acc[f][i];
            }
        }
    }
#endif
}
"""
    acc = "int32_t" if codec == "w8a8" else "float"
    return source.replace("@codec", codec).replace("@acc", acc).replace("@mma", _mma(arch, codec))


def emit_tiled_gemm(arch, codec):
    """128-thread 64x128 tile. A and B are row major, K is the byte stride (multiple of 16)."""
    if arch != "sm103" or codec not in ("w8a8", "bf16", "fp8"):
        raise ValueError("unsupported tiled GEMM")
    return _source(arch, False, _dense_w8a8_tiled(arch, codec))


def q4_decode_tile(m, n, sms):
    """Return columns per warp and warps per CTA, retaining two waves for narrow outputs."""
    _check_dims(m, n, sms)
    cols = 4 if m == 1 else 2
    while cols > 1 and (n % cols or n < cols * sms * 8):
        cols //= 2
    warps = 4 if n >= 8 * cols * sms else 1
    return cols, warps


def emit_q4_decode_tile(arch, rows, cols):
    """Grid (ceil(N/(cols*warps)), M/rows) with 32*warps threads. Aligned K%256=0."""
    if arch != "sm103" or rows not in (1, 4) or cols not in (1, 2, 4):
        raise ValueError("unsupported decode tile")
    return _source(arch, False, r"""
extern "C" __global__ void selkie_q4_decode_tile(const float4* __restrict__ x,
        const unsigned* __restrict__ words, const __half* scales, const __half* bias,
        float* out, int N, int K) {
    constexpr int R=@rows, C=@cols;
    int lane=threadIdx.x%32, m=blockIdx.y*R;
    int n=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*C;
    if (n>=N) return;
    float sums[C][R]={};
    // Preserve the original K order within each lane and the shuffle tree.
    for (int j=lane; j<K/8; j+=32) {
        float4 lo[R], hi[R];
        #pragma unroll
        for (int r=0; r<R; ++r) {
            size_t a=size_t(m+r)*(K/4)+2*j;
            lo[r]=x[a]; hi[r]=x[a+1];
        }
        #pragma unroll
        for (int c=0; c<C; ++c) {
            size_t w=size_t(n+c)*(K/8)+j;
            float v[8];
            dequant_q4_g64_word(words[w],scales[w/8],bias[w/8],v);
            #pragma unroll
            for (int r=0; r<R; ++r) {
                float s=sums[c][r];
                s=fmaf(lo[r].x,v[0],s); s=fmaf(lo[r].y,v[1],s);
                s=fmaf(lo[r].z,v[2],s); s=fmaf(lo[r].w,v[3],s);
                s=fmaf(hi[r].x,v[4],s); s=fmaf(hi[r].y,v[5],s);
                s=fmaf(hi[r].z,v[6],s); s=fmaf(hi[r].w,v[7],s);
                sums[c][r]=s;
            }
        }
    }
    #pragma unroll
    for (int c=0; c<C; ++c)
        #pragma unroll
        for (int r=0; r<R; ++r) {
            float s=selkie_warp_sum(sums[c][r]);
            if (!lane) out[size_t(m+r)*N+n+c]=s;
        }
}
""".replace("@rows", str(rows)).replace("@cols", str(cols)))


def _q4(dims=()):
    params = "" if dims else ", int M, int N, int K"
    multirow = "" if dims else r"""
// Multi-row Q4 G64 kernel: dequantize each 32-bit weight word ONCE across up to BM rows.
template<int BM>
__global__ void selkie_q4_g64_linear_mr(const float* x, const uint32_t* words,
        const __half* scales, const __half* biases, float* out, int M, int N, int K) {
    size_t n = blockIdx.x, m0 = size_t(blockIdx.y) * BM;
    int m_cnt = (m0 + BM <= size_t(M)) ? BM : int(size_t(M) - m0);
    unsigned lane = threadIdx.x, n_words = unsigned(K) / 8;
    const uint32_t* w_row = words + n * n_words;
    const __half* sc_row = scales + n * (size_t(K) / 64);
    const __half* bi_row = biases + n * (size_t(K) / 64);
    const bool aligned_x = ((reinterpret_cast<size_t>(x) | (size_t(K) * 4)) & 15u) == 0;
    float sum[BM] = {};
    for (unsigned j = lane; j < n_words; j += 32) {
        float w[8];
        dequant_q4_g64_word(w_row[j], sc_row[j >> 3], bi_row[j >> 3], w);
        #pragma unroll
        for (int r = 0; r < BM; ++r) {
            if (r < m_cnt) {
                const float* xr = x + (m0 + r) * size_t(K) + size_t(j) * 8;
                float s = sum[r];
                if (aligned_x) {
                    float4 x0 = *reinterpret_cast<const float4*>(xr);
                    float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
                    s = fmaf(x0.x, w[0], s); s = fmaf(x0.y, w[1], s);
                    s = fmaf(x0.z, w[2], s); s = fmaf(x0.w, w[3], s);
                    s = fmaf(x1.x, w[4], s); s = fmaf(x1.y, w[5], s);
                    s = fmaf(x1.z, w[6], s); s = fmaf(x1.w, w[7], s);
                } else {
                    #pragma unroll
                    for (unsigned i = 0; i < 8; ++i) s = fmaf(xr[i], w[i], s);
                }
                sum[r] = s;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < BM; ++r) {
        if (r < m_cnt) {
            float y = selkie_warp_sum(sum[r]);
            if (!lane) out[(m0 + r) * size_t(N) + n] = y;
        }
    }
}
"""
    return f"""
// Grid (N,M) x 32. Unsigned low-first nibbles with one affine pair per 64.
extern "C" __global__ void selkie_q4_g64_linear(const float* x, const uint32_t* words,
        const __half* scales, const __half* biases, float* out{params}) {{
    {_dims("NK", dims)}
    size_t n = blockIdx.x, m = blockIdx.y, offset = n * (K/64);
@wait
    float y = dot_q4_g64_warp(x + m*K, words + n*(K/8), scales + offset, biases + offset, K, threadIdx.x);
    if (!threadIdx.x) out[m*N + n] = y;
@trigger
}}
""" + multirow


def emit_q4_g64_linear_kernel(arch: str, m: int, n: int, k: int, *, pdl_overlap: bool = False) -> str:
    _check(arch, pdl_overlap, m, n, k)
    if k % 64:
        raise ValueError("Q4 requires whole groups of 64")
    return _source(arch, pdl_overlap, _q4((n, k)))


def _dense_block_scaled(arch, codec, m, n, k, pdl_overlap):
    """One warp per output, with separate row-major word and scale planes."""
    verify_cuda_linear(arch, codec, Schedule())
    kernel_launch_geometry(codec, (m, n, k))
    group = CUDA_BLOCK_GROUPS[codec]
    # NVFP4 dot16 divides its checkpoint gain by 2688. Dense scales are raw.
    dot = ("nvfp4_dot16_f32(row, words + i*2, scales[i], 2688.f)" if codec == "nvfp4" else
           "mxfp8_dot32_f32(row, reinterpret_cast<const uint8_t*>(words + i*8), scales[i])")
    return _source(arch, pdl_overlap, f"""
// Grid (N,M) x 32. Each lane processes whole groups along K.
extern "C" __global__ void selkie_dense_{codec}(const __nv_bfloat16* x,
        const uint32_t* words, const uint8_t* scales, __nv_bfloat16* out) {{
    {_dims("NK", (n, k))}
    constexpr int group = {group}, groups = K / group;
    size_t n = blockIdx.x, m = blockIdx.y;
@wait
    float acc = 0.f;
    for (unsigned j = threadIdx.x; j < groups; j += 32) {{
        size_t i = n*groups + j;
        const __nv_bfloat16* row = x + m*K + j*group;
        acc += {dot};
    }}
    float y = selkie_warp_sum(acc);
    if (!threadIdx.x) out[m*N + n] = __ushort_as_bfloat16(uint16_t(__float_as_uint(bf16_fence(y)) >> 16));
@trigger
}}
""")


def emit_dense_nvfp4_kernel(arch: str, m: int, n: int, k: int, *, pdl_overlap: bool = False) -> str:
    return _dense_block_scaled(arch, "nvfp4", m, n, k, pdl_overlap)


def emit_dense_mxfp8_kernel(arch: str, m: int, n: int, k: int, *, pdl_overlap: bool = False) -> str:
    return _dense_block_scaled(arch, "mxfp8", m, n, k, pdl_overlap)


_GROUPED_DECODE = r"""
// Grid (B*KV*ceil(G/4), S), block 128. Each half-warp loads one D=128 token.
// Strides preserve alignment. A sliced base may still need scalar loads.
__device__ __forceinline__ uint4 gqa_load8(const __nv_bfloat16* x) {
    if ((reinterpret_cast<size_t>(x) & 15u) == 0)
        return *reinterpret_cast<const uint4*>(x);
    auto pair = [](const __nv_bfloat16* p) {
        return unsigned(__bfloat16_as_ushort(p[0])) | (unsigned(__bfloat16_as_ushort(p[1])) << 16);
    };
    return make_uint4(pair(x), pair(x+2), pair(x+4), pair(x+6));
}
__device__ __forceinline__ uint2 gqa_load8(const uint8_t* x) {
    if ((reinterpret_cast<size_t>(x) & 7u) == 0)
        return *reinterpret_cast<const uint2*>(x);
    auto pack = [](const uint8_t* p) {
        return unsigned(p[0]) | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16) | (unsigned(p[3]) << 24);
    };
    return make_uint2(pack(x), pack(x+4));
}
__device__ __forceinline__ void gqa_unpack8(uint4 raw, float* x) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2*i] = __uint_as_float(words[i] << 16);
        x[2*i+1] = __uint_as_float(words[i] & 0xffff0000u);
    }
}
__device__ __forceinline__ void gqa_unpack8(uint2 raw, float* x) {
    float4 a = unpack_e4m3fn4_prmt(raw.x), b = unpack_e4m3fn4_prmt(raw.y);
    x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
    x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
}
template<bool GATED>
__device__ __forceinline__ void gqa_store(float* out, const float* gate, size_t i, float num, float mass) {
    float y = mass == 0.f ? 0.f : num / mass;
    if constexpr (GATED) {
        if (mass != 0.f && gate) y *= selkie_sigmoid(gate[i]);
    }
    out[i] = y;
}

template<bool BF16, bool DIRECT, bool GATED, class T>
__device__ __forceinline__ void gqa_decode_d128_t4(
        const float* q, const T* k, const T* v, const float* gate, float* dst,
        int L, int H, int KV, int S, float k_scale, float v_scale) {
@wait
    constexpr int SUBWARPS = 8;
    const int G = H / KV;
    const int g_groups = (G + 3) / 4;
    const int bkv_g = blockIdx.x;
    const int g_tile = bkv_g % g_groups;
    const int bkv = bkv_g / g_groups;
    const int b = bkv / KV;
    const int kvh = bkv % KV;
    const int s = blockIdx.y;

    const int tid = threadIdx.x;
    const int sub = tid >> 4;
    const int lane16 = tid & 15;
    const int g0 = g_tile * 4;
    const int g_cnt = (g0 + 4 <= G) ? 4 : (G - g0);
    const float q_scale = (BF16 ? 1.f : k_scale) * rsqrtf(128.f);

    float q_reg[4][8];
    float peak[4], mass[4];
    float acc[4][8];
    #pragma unroll
    for (int gi = 0; gi < 4; ++gi) {
        peak[gi] = __uint_as_float(0xff800000u);
        mass[gi] = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[gi][i] = 0.f;
        if (gi < g_cnt) {
            int h_idx = kvh * G + g0 + gi;
            const float* qp = q + (size_t(b) * H + h_idx) * 128 + lane16 * 8;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float* x = qp + c*4;
                float4 a = (reinterpret_cast<size_t>(x) & 15u) == 0
                    ? *reinterpret_cast<const float4*>(x) : make_float4(x[0], x[1], x[2], x[3]);
                q_reg[gi][4*c] = a.x * q_scale; q_reg[gi][4*c+1] = a.y * q_scale;
                q_reg[gi][4*c+2] = a.z * q_scale; q_reg[gi][4*c+3] = a.w * q_scale;
            }
        }
    }

    const unsigned t_start = size_t(s) * L / S;
    const unsigned t_end = size_t(s + 1) * L / S;
    const size_t kv_base = (size_t(b) * L * KV + kvh) * 128 + lane16 * 8;
    const size_t kv_stride = size_t(KV) * 128;
    const unsigned sub_mask = (sub & 1) ? 0xffff0000u : 0x0000ffffu;

    unsigned t = t_start + sub;
    if (t < t_end) {
        size_t offset = kv_base + size_t(t) * kv_stride;
        auto kw = gqa_load8(k + offset), vw = gqa_load8(v + offset);
        for (; t < t_end; t += SUBWARPS) {
            const unsigned t_next = t + SUBWARPS;
            auto kw_n = kw, vw_n = vw;
            if (t_next < t_end) {
                size_t next_offset = kv_base + size_t(t_next) * kv_stride;
                kw_n = gqa_load8(k + next_offset);
                vw_n = gqa_load8(v + next_offset);
            }
            float kf[8], vf[8];
            gqa_unpack8(kw, kf);
            gqa_unpack8(vw, vf);
            if constexpr (!BF16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) vf[i] *= v_scale;
            }
            #pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                if (gi < g_cnt) {
                    float dot = 0.f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[gi][i], kf[i], dot);
                    dot += __shfl_xor_sync(sub_mask, dot, 8, 16);
                    dot += __shfl_xor_sync(sub_mask, dot, 4, 16);
                    dot += __shfl_xor_sync(sub_mask, dot, 2, 16);
                    dot += __shfl_xor_sync(sub_mask, dot, 1, 16);
                    float next = fmax_nan(peak[gi], dot);
                    float alpha = (peak[gi] == next && __float_as_uint(peak[gi]) != 0xff800000u && !selkie_nan(next))
                                  ? 1.f : flash_weight(peak[gi], next);
                    float p = flash_weight(dot, next);
                    mass[gi] = mass[gi] * alpha + p;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[gi][i] = fmaf(p, vf[i], acc[gi][i] * alpha);
                    peak[gi] = next;
                }
            }
            kw = kw_n; vw = vw_n;
        }
    }

    __shared__ float sm_peak[4][8];
    __shared__ float sm_mass[4][8];
    __shared__ float sm_acc[4][8][128];
    #pragma unroll
    for (int gi = 0; gi < 4; ++gi) {
        if (gi < g_cnt) {
            if (lane16 == 0) { sm_peak[gi][sub] = peak[gi]; sm_mass[gi][sub] = mass[gi]; }
            #pragma unroll
            for (int i = 0; i < 8; ++i) sm_acc[gi][sub][lane16 * 8 + i] = acc[gi][i];
        }
    }
    __syncthreads();
    const int warp = tid >> 5, wlane = tid & 31;
    if (warp < g_cnt) {
        int gi = warp;
        float m_peak = __uint_as_float(0xff800000u);
        #pragma unroll
        for (int j = 0; j < SUBWARPS; ++j)
            if (sm_mass[gi][j] != 0.f) m_peak = fmax_nan(m_peak, sm_peak[gi][j]);
        float m_mass = 0.f, w[SUBWARPS];
        #pragma unroll
        for (int j = 0; j < SUBWARPS; ++j) {
            w[j] = (sm_mass[gi][j] != 0.f) ? flash_weight(sm_peak[gi][j], m_peak) : 0.f;
            m_mass += sm_mass[gi][j] * w[j];
        }
        size_t r = size_t(b) * H + kvh * G + g0 + gi;
        // Split records [B,H,S,130] hold (peak, mass, numerator[128]).
        if constexpr (!DIRECT) {
            float* partial = dst + (r * S + s) * 130;
            if (wlane == 0) { partial[0] = m_peak; partial[1] = m_mass; }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = wlane * 4 + c;
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j < SUBWARPS; ++j)
                sum = fmaf(sm_acc[gi][j][d], w[j], sum);
            if constexpr (DIRECT)
                gqa_store<GATED>(dst, gate, r * 128 + d, sum, m_mass);
            else
                dst[(r * S + s) * 130 + 2 + d] = m_mass == 0.f ? 0.f : sum;
        }
    }
@trigger
}
"""


def _grouped_flash(codec, gated, dims, *, scales, route=None):
    """Emit just the scheduled entries, or all entries for the legacy bundle."""
    bf16 = codec == "bf16"
    kv_type = "__nv_bfloat16" if bf16 else "uint8_t"
    name = f"selkie_gqa_decode_{codec}_d128_t4"
    gate_arg = "const float* gate, " if gated else ""
    gate = "gate" if gated else "nullptr"
    scale_args = "" if bf16 else f", float k_scale = {scales[0]}, float v_scale = {scales[1]}"
    scale_values = "1.f, 1.f" if bf16 else "k_scale, v_scale"
    entries = [_GROUPED_DECODE]
    for direct in (True, False):
        kind = "direct" if direct else "split"
        if route and route != kind:
            continue
        target = gate_arg + "float* out" if direct else "float* scratch"
        names = ("H", "KV") if direct else ("H", "KV", "S")
        params = "" if dims else "".join(f", int {n}" for n in names)
        shape = _dims(names, dims[:2] if direct else dims[:2] + dims[3:])
        flags = ", ".join(str(b).lower() for b in (bf16, direct, direct and gated))
        entries.append(f"""
extern "C" __global__ void {name}_{kind}(
        const float* q, const {kv_type}* k, const {kv_type}* v, {target},
        int L{params}{scale_args}) {{
    {shape}
    gqa_decode_d128_t4<{flags}>(
        q, k, v, {gate if direct else "nullptr"}, {"out" if direct else "scratch"},
        L, H, KV, {"1" if direct else "S"}, {scale_values});
}}
""")
    if route == "direct":
        return "".join(entries)
    if not bf16 and route is None:
        entries.append(r"""
extern "C" __global__ void selkie_flash_decode_gqa_fp8_d128(
        const float* q, const uint8_t* k, const uint8_t* v, float* scratch,
        int L, int H, int KV, int S) {
    gqa_decode_d128_t4<false, false, false>(
        q, k, v, nullptr, scratch, L, H, KV, S, 0.0625f, 0.03125f);
}
""")
    entries.append(f"""
extern "C" __global__ void selkie_flash_merge_128(
        const float* scratch, {gate_arg}float* out, int D, int S) {{
@wait
    size_t row = blockIdx.x;
    int d = threadIdx.x;
    if (d < D) {{
        float peak = __uint_as_float(0xff800000u), mass = 0.f, num = 0.f;
        for (int s = 0; s < S; ++s) {{
            const float* p = scratch + (row * S + s) * (D + 2);
            if (p[1] == 0.f) continue;
            float next = fmax_nan(peak, p[0]);
            float a = flash_weight(peak, next), b = flash_weight(p[0], next);
            mass = mass * a + p[1] * b;
            num = num * a + p[d + 2] * b;
            peak = next;
        }}
        gqa_store<{str(gated).lower()}>(out, {gate}, row * D + d, num, mass);
    }}
@trigger
}}
""")
    return "".join(entries)


def _flash(codec="fp8", gated=False, dims=(), *, direct=False, scales=None):
    kv_type = "uint8_t" if codec == "fp8" else "__nv_bfloat16"
    load = """
    uint32_t bits = 0;
    if (d + 4 <= D && ((reinterpret_cast<size_t>(x + d) & 3u) == 0)) {
        bits = *reinterpret_cast<const uint32_t*>(x + d);
    } else {
        for (int i = 0; i < 4 && d+i < D; ++i) bits |= uint32_t(x[d+i]) << (8*i);
    }
    float4 v = unpack_e4m3fn4_prmt(bits);
    return make_float4(v.x*scale, v.y*scale, v.z*scale, v.w*scale);
""" if codec == "fp8" else """
    if (d + 4 <= D && ((reinterpret_cast<size_t>(x + d) & 7u) == 0)) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + d);
        return make_float4(float(__ushort_as_bfloat16(uint16_t(raw.x))),
                           float(__ushort_as_bfloat16(uint16_t(raw.x >> 16))),
                           float(__ushort_as_bfloat16(uint16_t(raw.y))),
                           float(__ushort_as_bfloat16(uint16_t(raw.y >> 16))));
    }
    return make_float4(float(x[d]), d+1<D ? float(x[d+1]) : 0.f,
                       d+2<D ? float(x[d+2]) : 0.f, d+3<D ? float(x[d+3]) : 0.f);
"""
    params = "" if dims else ", int H, int KV, int D, int S"
    scales = scales or _flash_scales(codec, None, None)
    gqa_fast = ""
    if not dims or dims[2] == 128:
        gqa_fast = _grouped_flash(codec, gated, dims, scales=scales, route="direct" if direct else None)
    target = "float* scratch"
    store = """
    if (!lane) { partial[0] = peak; partial[1] = mass; }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int d = g*128 + lane*4;
        if (d < D) {
            partial[d + 2] = acc[g].x;
            if (d + 1 < D) partial[d + 3] = acc[g].y;
            if (d + 2 < D) partial[d + 4] = acc[g].z;
            if (d + 3 < D) partial[d + 5] = acc[g].w;
        }
    }
"""
    if direct:
        target = ("const float* gate, " if gated else "") + "float* out"
        store = f"""
    #pragma unroll
    for (int g = 0; g < 4; ++g) {{
        float4 a = acc[g];
        float values[4] = {{a.x, a.y, a.z, a.w}};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {{
            int d = g*128 + lane*4 + c;
            if (d >= D) continue;
            size_t i = size_t(r)*D + d;
            float y = mass == 0.f ? 0.f : values[c] / mass;
            {"if (mass != 0.f && gate) y *= selkie_sigmoid(gate[i]);" if gated else ""}
            out[i] = y;
        }}
    }}
"""
    decode = f"""
__device__ inline float4 kv_load4(const {kv_type}* x, int d, int D, float scale) {{
    {load}
}}
// Grid (B*H,S) x 32. Q [B,H,D], K/V [B,L,KV,D], {"out [B,H,D]" if direct else "scratch [B,H,S,2+D]"}.
extern "C" __global__ void selkie_flash_decode(const float* q, const {kv_type}* k,
        const {kv_type}* v, {target}, int L{params}) {{
    {_dims(("H", "KV", "D", "S"), dims)}
    int r = blockIdx.x, s = blockIdx.y, lane = threadIdx.x;
    size_t base = (size_t(r/H)*L*KV + r%H/(H/KV))*D;
    {"" if direct else "float* partial = scratch + (size_t(r)*S + s)*(D+2);"}
    const float* q_row = q + size_t(r)*D;
    const float inv_sqrt_d = rsqrtf(float(D));
    float peak = __uint_as_float(0xff800000u), mass = 0.f;
    float4 q_reg[4] = {{}};
    float4 acc[4] = {{}};
@wait
    #pragma unroll
    for (int g = 0; g < 4; ++g) {{
        int d = g*128 + lane*4;
        if (d < D) {{
            if (d + 4 <= D && ((reinterpret_cast<size_t>(q_row + d) & 15u) == 0)) {{
                q_reg[g] = *reinterpret_cast<const float4*>(q_row + d);
            }} else {{
                q_reg[g] = make_float4(q_row[d], d+1<D ? q_row[d+1] : 0.f,
                                       d+2<D ? q_row[d+2] : 0.f, d+3<D ? q_row[d+3] : 0.f);
            }}
        }}
    }}
    for (int t = size_t(s)*L/S; t < size_t(s+1)*L/S; ++t) {{
        size_t offset = base + size_t(t)*KV*D;
        float sum = 0.f;
        float4 val_reg[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {{
            int d = g*128 + lane*4;
            if (d < D) {{
                float4 key = kv_load4(k+offset,d,D,{scales[0]});
                val_reg[g] = kv_load4(v+offset,d,D,{scales[1]});
                sum = fmaf(q_reg[g].x, key.x, sum);
                if (d + 1 < D) sum = fmaf(q_reg[g].y, key.y, sum);
                if (d + 2 < D) sum = fmaf(q_reg[g].z, key.z, sum);
                if (d + 3 < D) sum = fmaf(q_reg[g].w, key.w, sum);
            }}
        }}
        float score = selkie_warp_sum(sum) * inv_sqrt_d;
        float next = fmax_nan(peak,score);
        float alpha = (peak == next && __float_as_uint(peak) != 0xff800000u && !selkie_nan(next))
                      ? 1.f : flash_weight(peak,next);
        float p = flash_weight(score,next);
        mass = mass*alpha + p;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {{
            int d = g*128 + lane*4;
            if (d < D) {{
                acc[g].x = fmaf(p, val_reg[g].x, acc[g].x * alpha);
                acc[g].y = fmaf(p, val_reg[g].y, acc[g].y * alpha);
                acc[g].z = fmaf(p, val_reg[g].z, acc[g].z * alpha);
                acc[g].w = fmaf(p, val_reg[g].w, acc[g].w * alpha);
            }}
        }}
        peak = next;
    }}
{store}@trigger
}}
"""
    if direct:
        return decode + gqa_fast
    return decode + f"""
// Grid (B*H) x 32. Empty splits are the identity even when L=0.
extern "C" __global__ void selkie_flash_merge(const float* scratch, const float* gate, float* out{params}) {{
    {_dims("DS", dims[2:])}
    size_t row = blockIdx.x;
@wait
    for (int d = threadIdx.x; d < D; d += 32) {{
        float peak = __uint_as_float(0xff800000u), mass = 0, num = 0;
        for (int s = 0; s < S; ++s) {{
            auto p = scratch + (row*S+s)*(D+2);
            if (p[1] == 0.f) continue;
            float next = fmax_nan(peak,p[0]);
            float a = flash_weight(peak,next), b = flash_weight(p[0],next);
            mass = mass*a + p[1]*b;
            num = num*a + p[d+2]*b;
            peak = next;
        }}
        size_t i = row*D+d;
        out[i] = mass == 0 ? 0.f : num/mass{" * (gate ? selkie_sigmoid(gate[i]) : 1.f)" if gated else ""};
    }}
@trigger
}}
""" + gqa_fast


def _decode_arch(arch):
    normalized = arch.replace("sm_", "sm")
    return "sm103" if normalized == "sm103a" else normalized


def select_cuda_decode_schedule(ir: GQAFlashDecodeIR, *, arch: str, ctx: int | None = None,
                                resources: DecodeResources | None = None, **kwargs) -> SplitKVSchedule:
    """Use the calibrated CUDA profile unless the caller supplies live resources."""
    arch = _decode_arch(arch)
    arch_sm_number(arch)
    if resources is None:
        key = "sm_103a" if arch == "sm103" else "sm_" + arch[2:]
        resources = DECODE_RESOURCE_PROFILES.get(key)
        if resources is None:
            raise ValueError(f"no calibrated CUDA decode profile for {arch}, supply resources")
    return select_split_kv(ir, resources, ctx=ctx, **kwargs)


def _flash_scales(codec, k_scale, v_scale):
    defaults = (1., 1.) if codec == "bf16" else (0.0625, 0.03125)
    scales = tuple(default if value is None else float(value)
                   for value, default in zip((k_scale, v_scale), defaults))
    if codec == "bf16" and scales != defaults:
        raise ValueError("BF16 decode requires unit scales")
    fp32 = np.finfo(np.float32)
    if not all(float(fp32.smallest_subnormal) <= s <= float(fp32.max) for s in scales):
        raise ValueError("expected positive finite FP32 scales")
    return tuple(f"{s}f" for s in scales)


def lower_grouped_prefix_decode(ir: GQAFlashDecodeIR, schedule: SplitKVSchedule, *, arch: str,
                                pdl_overlap: bool = False) -> dict:
    """Validate segmented bindings before asking the cascade backend for its launch descriptor."""
    from importlib import import_module
    from inspect import signature
    from selkie.lower.prefix_tree import (
        FLAT_FALLBACK, SINGLE_CTA_TREE, check_backend_compatibility, verify,
    )

    plan = ir.prefix_plan
    verify(plan)
    if plan.mode == FLAT_FALLBACK:
        raise ValueError("segmented KV requires an explicit fallback")
    if (ir.batch, ir.m_tokens, ir.h_q, ir.h_kv, ir.d_k, ir.d_v, ir.window) != (
            plan.batch_size, plan.bucket_m, plan.n_heads, plan.kv_heads, plan.head_dim,
            plan.head_dim, plan.window or 0):
        raise ValueError("prefix geometry or window mismatch")
    codec = ir.kv_codec
    if (ir.q_dtype not in ("bf16", "fp16") or ir.q_dtype != codec.dtype
            or ir.out_dtype != "fp32" or plan.elem_bytes != 2
            or (plan.policy and plan.policy.kernel_path not in ("simt", ir.q_dtype + "_tc"))):
        raise ValueError("expected matching 16-bit prefix inputs and FP32 output")
    if (codec.scale_kind != "constant" or codec.k_scale != 1 or codec.v_scale != 1
            or np.float32(ir.effective_logit_scale) != np.float32(ir.d_k ** -.5)):
        raise ValueError("unsupported prefix scaling")
    if (ir.kv_source.is_aliased or ir.layout != "BSHD" or ir.ring_capacity or ir.paged_kv is not None
            or ir.sink is not None or ir.n_sink_tokens or (ir.gate is not None and ir.gate is not False)
            or pdl_overlap):
        raise ValueError("unsupported segmented decode binding")
    if schedule.split_k != plan.splits:
        raise ValueError("prefix split count mismatch")
    if plan.mode == SINGLE_CTA_TREE:
        if schedule.route != "direct" or schedule.workspace_bytes:
            raise ValueError("single CTA tree requires direct decode without workspace")
    elif schedule.route != "cascade" or schedule.workspace_bytes < plan.prefix_partial_bytes:
        raise ValueError("expected cascade schedule with sufficient prefix workspace")

    arch = _decode_arch(arch)
    # Resolve the optional binding only after package initialization. Its
    # graph runner consumes the base emitters defined in this module.
    lower_prefix_tree_plan = import_module(f"{__package__}.cascade_attn").lower_prefix_tree_plan
    if plan.abi_version == 2 and codec.dtype == "bf16":
        check_backend_compatibility(plan, "cuda_v2")
        return lower_prefix_tree_plan(plan, arch=arch)
    check_backend_compatibility(plan, "cuda_v3")
    if not {"abi", "input_dtype"} <= signature(lower_prefix_tree_plan).parameters.keys():
        raise NotImplementedError("installed CUDA cascade backend lacks ABI v3 support")
    desc = lower_prefix_tree_plan(plan, arch=arch, abi=3, input_dtype=codec.dtype)
    # ABI v3 may pad each FP32 record to a float4 boundary.
    stride = desc.get("partial_stride", plan.head_dim + 2)
    shape = desc.get("partial_shape")
    expected = 0
    if not plan.pass0_skipped:
        if stride not in (plan.head_dim + 2, plan.head_dim + 4):
            raise ValueError("inconsistent CUDA cascade v3 partial stride")
        expected = plan.prefix_partial_bytes // (plan.head_dim + 2) * stride
    if (desc.get("abi") != 3 or desc.get("route") != plan.mode or not desc.get("source")
            or len(desc.get("kernels", ())) != (1 if plan.pass0_skipped else 2)
            or desc.get("partial_bytes") != expected
            or (shape is not None and not plan.pass0_skipped and 4 * math.prod(shape) != expected)):
        raise ValueError("inconsistent CUDA cascade v3 descriptor")
    return desc


def emit_grouped_flash_decode(ir: GQAFlashDecodeIR, schedule: SplitKVSchedule, *, arch: str,
                              pdl_overlap: bool = False) -> str:
    """Emit the selected D=128 BSHD route. FP8 launches append float k_scale, v_scale.

    Direct takes (q,k,v,[gate,]out,L), split takes (q,k,v,scratch,L).
    Split also launches merge_128(scratch,[gate,]out,128,S) with one CTA per row.
    Both stages use 128 threads and zero dynamic shared memory.
    """
    if ir.prefix_plan is not None:
        return lower_grouped_prefix_decode(ir, schedule, arch=arch, pdl_overlap=pdl_overlap)["source"]
    arch = _decode_arch(arch)
    codec = ir.kv_codec
    verify_cuda_flash(ir.h_q, ir.h_kv, ir.d_k, codec.dtype, d_v=ir.d_v)
    if (ir.d_k != 128 or ir.d_v != 128 or ir.m_tokens != 1 or ir.layout != "BSHD"
            or ir.kv_source.is_aliased or codec.scale_kind != "constant"
            or ir.window or ir.ring_capacity or ir.sink is not None or ir.n_sink_tokens
            or np.float32(ir.effective_logit_scale) != np.float32(128 ** -.5)
            or ir.q_dtype != "fp32" or ir.out_dtype != "fp32"):
        raise ValueError("expected dense single-token BSHD grouped decode with D=128 and FP32 Q/O")
    if schedule.route not in ("direct", "split") or schedule.g_cta not in (4, min(4, ir.group_size)):
        raise ValueError("expected direct or split grouped decode with a four-head tile")
    if schedule.route == "split" and schedule.workspace_bytes < ir.batch * ir.h_q * schedule.split_k * 130 * 4:
        raise ValueError("insufficient grouped decode workspace")
    dims = ir.h_q, ir.h_kv, ir.d_k, schedule.split_k
    gated = ir.gate is not None and ir.gate is not False
    scales = _flash_scales(codec.dtype, codec.k_scale, codec.v_scale)
    body = _grouped_flash("bf16" if codec.dtype == "bf16" else "fp8", gated, dims,
                          route=schedule.route, scales=scales)
    return _source(arch, pdl_overlap, body)


def emit_flash_decoding_kernel(arch: str, h: int, kv: int, hd: int, *, splits: int = 16,
                                kv_codec: str = "fp8", o_gate: bool = False,
                                pdl_overlap: bool = False, k_scale=None, v_scale=None,
                                route: str | None = None) -> str:
    """Keep the warp ABI split by default. Explicit direct graphs write the result in one launch."""
    arch = _decode_arch(arch)
    _check(arch, pdl_overlap, h, kv, hd, splits)
    verify_cuda_flash(h, kv, hd, kv_codec)
    if route not in (None, "split", "direct") or route == "direct" and splits != 1:
        raise ValueError("expected split decode or direct decode with splits=1")
    dims = (h, kv, hd, splits)
    scales = _flash_scales(kv_codec, k_scale, v_scale)
    body = _flash("bf16" if kv_codec == "bf16" else "fp8", o_gate, dims,
                  direct=route == "direct", scales=scales)
    return _source(arch, pdl_overlap, body)


def emit_flash_singletons(arch, h, kv):
    """Empty prefix, BF16 KV, D=128. Grid (H,M), M <= split count."""
    _check(arch, False, h, kv)
    verify_cuda_flash(h, kv, 128, "bf16")
    return _source(arch, False, f"constexpr int H={h}, KV={kv};\n" + r"""
extern "C" __global__ void selkie_flash_singletons(const float* q,
        const __nv_bfloat16* k, const __nv_bfloat16* v, float* out) {
    int lane = threadIdx.x, head = blockIdx.x, row = blockIdx.y;
    int dst = (row*H+head)*128 + 4*lane;
    float query[4], num[4]={};
    #pragma unroll
    for (int j=0;j<4;++j) query[j]=q[dst+j];
    const float neg_inf = __uint_as_float(0xff800000u);
    float peak=neg_inf, mass=0.f;
    // For L<=S the nonempty partitions in ascending split order are
    // exactly tokens 0..L-1. Keep the singleton and merge fences separate.
    for (int t=0;t<=row;++t) {
        int src = (t*KV+head/(H/KV))*128 + 4*lane;
        float dot=0.f;
        #pragma unroll
        for (int j=0;j<4;++j) dot=fmaf(query[j],float(k[src+j]),dot);
        float score=selkie_warp_sum(dot)*rsqrtf(128.f);
        float single=fmax_nan(neg_inf,score);
        float alpha=flash_weight(neg_inf,single), p=flash_weight(score,single);
        float weight=0.f*alpha+p;
        if (weight==0.f) continue;
        float next=fmax_nan(peak,single);
        float a=flash_weight(peak,next), b=flash_weight(single,next);
        // Match the split merge on Ada. Round the incoming product first,
        // then fuse the running accumulator's rescale with the addition.
        mass=fmaf(mass,a,__fmul_rn(weight,b));
        #pragma unroll
        for (int j=0;j<4;++j) {
            float part=fmaf(p,float(v[src+j]),0.f*alpha);
            num[j]=fmaf(num[j],a,__fmul_rn(part,b));
        }
        peak=next;
    }
    #pragma unroll
    for (int j=0;j<4;++j) out[dst+j]=mass==0.f ? 0.f : num[j]/mass;
}
""")


_QWEN_DELTA = r"""
// One block of 32 per value row, per batch. State [B,Hv,Dv,Dk].
// Candidate inputs and journal are token-major [B,M,heads,channels].
@linkage __global__ void selkie_delta_verify@suffix(const float* state, const float* q, const float* k,
        const float* v, const float* a, const float* b, const float* alog, const float* bias,
        const int* parents, const int* active, float* y, float* keys,
        float* updates, float* gamma, int M, int Hk, int Hv, int Dv) {
    int lane = threadIdx.x % 32, row = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    size_t batch = blockIdx.y, token = batch*M, st = batch*Hv*Dv*@dim;
    size_t qi = token*Hk*@dim, hi = token*Hv, vi = hi*Dv;
@wait
    if (M < 1 || M > 8) return;
    RoundControlBlock ctrl = {};
    ctrl.bucket_m = M;
    ctrl.active_m = active[batch];
    for (int t = 0; t < M; ++t) ctrl.anc[t] = parents[token+t];
    gated_deltanet_verify_journal_device<@dim>(state+st,q+qi,k+qi,v+vi,a+hi,b+hi,alog,bias,
        y+vi,keys+qi,updates+vi,gamma+hi,ctrl,Hk,Hv,Dv,row,lane);
    // All heads share key factors. Commit is a separate grid after every writer has finished.
@trigger
}
@linkage __global__ void selkie_delta_commit@suffix(const float* state, const float* keys, const float* updates,
        const float* gamma, const int* parents, const int* active, const int* path,
        float* committed, int M, int Hk, int Hv, int Dv) {
    size_t token = size_t(blockIdx.y)*M, st = size_t(blockIdx.y)*Hv*Dv*@dim;
@wait
    if (M < 1 || M > 8) return;
    RoundControlBlock ctrl = {};
    ctrl.bucket_m = M;
    ctrl.active_m = active[blockIdx.y];
    unsigned n = 0;
    for (int t = 0; t < M; ++t) {
        ctrl.anc[t] = parents[token+t];
        if (path[token+t] >= 0 && n == t) ++n;
    }
    gated_deltanet_commit_journal_device<@dim>(state+st,keys+token*Hk*@dim,updates+token*Hv*Dv,
        gamma+token*Hv,path+token,n,ctrl,committed+st,Hk,Hv,Dv,blockIdx.x*(blockDim.x/32)+threadIdx.x/32,threadIdx.x%32);
@trigger
}
"""


def _qwen_variants(source, param, widths=(), *, default=None):
    """Keep the template for nvcc callers and export fixed widths for driver lookup."""
    decl = param if default is None else f"{param}={default}"
    kernels = source.replace("@linkage", f"template<unsigned {decl}>").replace("@suffix", "")
    kernels = kernels.replace("@dim", param)
    for width in widths:
        name = f"_{param.lower()}{width}"
        entry = source.replace("@linkage", 'extern "C"').replace("@suffix", name)
        kernels += entry.replace("@dim", str(width))
    return kernels


_QWEN_TREE = r"""
// Tree metadata and accepted paths are [B,M], active counts [B]. Paths start
// at the root and are padded with -1. A null path commits the live prefix.
__device__ __forceinline__ bool selkie_valid_parent(int t, int p) {
    return t == 0 ? p == -1 : p >= 0 && p < t;
}

__device__ __forceinline__ int selkie_accepted_count(const int32_t* parents,
        const int32_t* accepted_path, int live) {
    if (!accepted_path) {
        if (parents) {
            for (int i = 0; i < live; ++i)
                if (parents[i] != i - 1) return 0;
        }
        return live;
    }
    int n = 0, prev = -1;
    for (; n < live; ++n) {
        int t = accepted_path[n];
        if (t == -1) break;
        if (t >= live || !selkie_valid_parent(t,prev) || (parents ? parents[t] : t-1) != prev)
            return 0;
        prev = t;
    }
    return n;
}

"""


_CERT = r"""
// C ABI. All arrays are contiguous device buffers owned by the caller.
// Return cudaError_t as int. Callers synchronize the supplied stream before
// reading outputs. No allocations, host callbacks or hidden default streams.
__global__ void cert_roundtrip(const uint8_t* x, float* y, uint8_t* z, int count) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < count) {
        y[i] = unpack_e4m3fn_to_f32(x[i]);
        z[i] = pack_e4m3fn_from_f32(y[i]);
    }
}
__global__ void cert_rotate(const float4* x, float4* y) {
    size_t i = size_t(blockIdx.x)*32+threadIdx.x;
    y[i] = rotate128_warp(x[i],threadIdx.x);
}
#if !defined(__CUDACC_RTC__)
extern "C" int selkie_cert_e4m3fn_roundtrip(const uint8_t* x, float* y, uint8_t* z,
                                            int count, cudaStream_t stream) {
    if (count < 1) return cudaErrorInvalidValue;
    cert_roundtrip<<<(count+255u)/256,256,0,stream>>>(x,y,z,count);
    return cudaGetLastError();
}
// Two 16-byte aligned [rows,128] buffers.
extern "C" int selkie_cert_rotate128(const float* x, float* y, int rows, cudaStream_t stream) {
    if (rows < 1) return cudaErrorInvalidValue;
    cert_rotate<<<rows,32,0,stream>>>((const float4*)x,(float4*)y);
    return cudaGetLastError();
}
extern "C" int selkie_cert_w8a8_mma_int32(const int8_t* a, const int8_t* b, int32_t* out,
                                           int m, int n, int k, cudaStream_t stream) {
    if (m < 1 || n < 1 || k < 1 || k >= 131072) return cudaErrorInvalidValue;
@w8a8_dispatch
    return cudaGetLastError();
}
extern "C" int selkie_cert_q4_g64_linear(const float* x, const uint32_t* words,
        const __half* scales, const __half* biases, float* out, int m, int n, int k, cudaStream_t stream) {
    if (m < 1 || n < 1 || k < 1 || k%64) return cudaErrorInvalidValue;
    if (m >= 8) {
        selkie_q4_g64_linear_mr<8><<<dim3(n,(m+7u)/8),32,0,stream>>>(x,words,scales,biases,out,m,n,k);
    } else if (m >= 2) {
        selkie_q4_g64_linear_mr<4><<<dim3(n,(m+3u)/4),32,0,stream>>>(x,words,scales,biases,out,m,n,k);
    } else {
        selkie_q4_g64_linear<<<dim3(n,m),32,0,stream>>>(x,words,scales,biases,out,m,n,k);
    }
    return cudaGetLastError();
}
// Parents/path [B,M], -1 for roots/path padding. Active lengths [B] in 0..M.
// Y and updates match V, keys match K, gamma matches A, committed matches state.
extern "C" int selkie_cert_deltanet_verify_commit(const float* state, const float* q, const float* k,
        const float* v, const float* a, const float* b, const float* alog, const float* bias,
        const int* parents, const int* active, const int* path, float* y, float* keys,
        float* updates, float* gamma, float* committed, int batch, int m, int hk, int hv,
        int dk, int dv, cudaStream_t stream) {
    if (batch < 1 || m < 1 || m > 8 || hk < 1 || hv < 1 || hv%hk || dv < 1)
        return cudaErrorInvalidValue;
    dim3 grid(hv*dv,batch);
    switch (dk) {
@cases
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
extern "C" int selkie_cert_flash_decode(const float* q, const uint8_t* k, const uint8_t* v,
        float* scratch, float* out, int batch, int length, int h, int kv, int hd, int splits,
        cudaStream_t stream) {
    if (batch < 1 || length < 0 || h < 1 || kv < 1 || h%kv || hd < 1 || hd > 512 || splits < 1)
        return cudaErrorInvalidValue;
    if (hd == 128) {
        int g_groups = ((h / kv) + 3) / 4;
        if (splits == 1) {
            selkie_gqa_decode_fp8_d128_t4_direct<<<batch*kv*g_groups,128,0,stream>>>(
                q,k,v,out,length,h,kv,0.0625f,0.03125f);
            return cudaGetLastError();
        }
        selkie_flash_decode_gqa_fp8_d128<<<dim3(batch*kv*g_groups,splits),128,0,stream>>>(
            q,k,v,scratch,length,h,kv,splits);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        selkie_flash_merge_128<<<batch*h,128,0,stream>>>(scratch,out,hd,splits);
        return cudaGetLastError();
    }
    selkie_flash_decode<<<dim3(batch*h,splits),32,0,stream>>>(q,k,v,scratch,length,h,kv,hd,splits);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    selkie_flash_merge<<<batch*h,32,0,stream>>>(scratch,nullptr,out,h,kv,hd,splits);
    return cudaGetLastError();
}
// Count is bytes, including any unaligned suffix. One uint32 status, zero on success.
extern "C" int selkie_cert_verify_zero_u64(const uint64_t* data, uint32_t* status, size_t count,
                                           cudaStream_t stream) {
    cudaError_t err = cudaMemsetAsync(status,0,sizeof(uint32_t),stream);
    if (err != cudaSuccess || !count) return err;
    auto tail = reinterpret_cast<const uint8_t*>(data+count/8);
    selkie_verify_zero_u64_kernel<<<(count+2047)/2048,256,0,stream>>>(data,count/8,tail,count%8,status);
    return cudaGetLastError();
}
#endif
"""


def emit_certification_bundle(arch: str = "sm89") -> str:
    """One translation unit for nvcc -std=c++17 -shared -Xcompiler -fPIC."""
    _check(arch, False)
    cases = "".join(f"""
        case {dk}: {{
            selkie_delta_verify<{dk}><<<grid,32,0,stream>>>(state,q,k,v,a,b,alog,bias,parents,active,
                y,keys,updates,gamma,m,hk,hv,dv);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            selkie_delta_commit<{dk}><<<grid,32,0,stream>>>(state,keys,updates,gamma,parents,active,
                path,committed,m,hk,hv,dv);
            break;
        }}""" for dk in (4, 8, 16, 32, 64, 128))
    w8a8_dispatch = (
        "    selkie_dense_w8a8<<<dim3((n+7u)/8,(m+15u)/16),32,0,stream>>>(a,b,out,m,n,k);"
        if arch == "sm75" else
        "    if (m >= 16 && n >= 32 && ((reinterpret_cast<size_t>(a) | reinterpret_cast<size_t>(b) | size_t(k)) & 15u) == 0) {\n"
        "        selkie_dense_w8a8_tiled<<<dim3((n+127u)/128,(m+63u)/64),128,0,stream>>>(a,b,out,m,n,k);\n"
        "    } else {\n"
        "        selkie_dense_w8a8<<<dim3((n+7u)/8,(m+15u)/16),32,0,stream>>>(a,b,out,m,n,k);\n"
        "    }"
    )
    return _source(arch, False, _dense(arch, "w8a8", 1) + _dense_w8a8_tiled(arch) + _q4() + _flash() + _QWEN_TREE
                   + _qwen_variants(_QWEN_DELTA, "DK", (64, 128))
                   + _CERT.replace("@cases", cases).replace("@w8a8_dispatch", w8a8_dispatch))


def emit_prefill_attention_kernel(arch: str, h: int, kv: int, hd: int, *,
                                  sliding_window: int = 0, o_gate: bool = False,
                                  pdl_overlap: bool = False) -> str:
    _check(arch, pdl_overlap, h, kv, hd)
    if h % kv or type(sliding_window) is not int or not 0 <= sliding_window < 2**31:
        raise ValueError("invalid grouped heads or sliding window")
    dtype, bits, mma = (("__nv_bfloat16", "__bfloat16_as_ushort", "bf16")
                        if arch_supports_bf16(arch) else ("__half", "__half_as_ushort", "fp16"))
    return _source(arch, pdl_overlap, f"""
// Grid (ceil(L/16),H,B) x 32. Q, gate, out [B,L,H,D], K and V [B,L,KV,D].
extern "C" __global__ void selkie_prefill_attention(const {dtype}* q,
        const {dtype}* k, const {dtype}* v, const float* gate, float* out, int L) {{
    constexpr int H={h}, KV={kv}, D={hd}, W={sliding_window};
    int first = 16*blockIdx.x, head = blockIdx.y, group = threadIdx.x/4, j = threadIdx.x%4;
    size_t qb = (size_t(blockIdx.z)*L*H+head)*D, kb = (size_t(blockIdx.z)*L*KV+head/(H/KV))*D;
    float empty = __uint_as_float(0xff800000u);
    float peak[2] = {{empty,empty}}, mass[2] = {{}}, accum[2][(D+3)/4] = {{}};
    __shared__ float scores[16][8];
    auto pair = [](const {dtype}* x, size_t base, int d) {{
        unsigned lo = d < D ? {bits}(x[base+d]) : 0;
        unsigned hi = d+1 < D ? {bits}(x[base+d+1]) : 0;
        return lo | (hi << 16);
    }};
@wait
    for (int t = W && first >= W ? first-W+1 : 0; t < L && t < first+16; t += 8) {{
        float c[4] = {{}};
        for (int base = 0; base < D; base += 16) {{
            int d = base + 2*j;
            uint32_t a[4], b[2];
            for (int i = 0; i < 4; ++i) {{
                int r = first + group + 8*(i%2);
                a[i] = r < L ? pair(q,qb+size_t(r)*H*D,d+8*(i/2)) : 0;
            }}
            for (int i = 0; i < 2; ++i)
                b[i] = t+group < L ? pair(k,kb+size_t(t+group)*KV*D,d+8*i) : 0;
            {_mma(arch, mma)}
        }}
        for (int i = 0; i < 4; ++i)
            scores[group+8*(i/2)][j*2+i%2] = c[i] * rsqrtf(float(D));
        __syncwarp();
        for (int i = 0; i < 2; ++i) {{
            int row = first + group + 8*i;
            if (row >= L) continue;
            for (int s = t; s < t+8 && s <= row; ++s) {{
                if (W && row-s >= W) continue;
                float score = scores[row-first][s-t], next = fmax_nan(peak[i],score);
                float a = flash_weight(peak[i],next), b = flash_weight(score,next);
                mass[i] = a*mass[i]+b;
                for (int d = j; d < D; d += 4)
                    accum[i][d/4] = a*accum[i][d/4] + b*float(v[kb+size_t(s)*KV*D+d]);
                peak[i] = next;
            }}
        }}
        __syncwarp();
    }}
    for (int i = 0; i < 2; ++i) {{
        int row = first + group + 8*i;
        if (row < L) for (int d = j; d < D; d += 4) {{
            size_t pos = qb + size_t(row)*H*D+d;
            out[pos] = mass[i] == 0 ? 0.f : accum[i][d/4]/mass[i]{" * selkie_sigmoid(gate[pos])" if o_gate else ""};
        }}
    }}
@trigger
}}
""")


_QWEN_STEP = r"""
// GatedDeltaNet single-step, grid (Hv*Dv,B) x 32.
@linkage __global__ void selkie_delta_step@suffix(const float* state, const float* q, const float* k,
        const float* v, const float* a, const float* b, const float* alog, const float* bias,
        float* y, float* updated, int Hk, int Hv, int Dv) {
    size_t hi = size_t(blockIdx.y)*Hv, vi = hi*Dv, qi = size_t(blockIdx.y)*Hk*@dim;
@wait
    gated_deltanet_step_device<@dim>(state+vi*@dim,q+qi,k+qi,v+vi,a+hi,b+hi,alog,bias,
        y+vi,updated+vi*@dim,Hk,Hv,Dv,blockIdx.x*(blockDim.x/32)+threadIdx.x/32,threadIdx.x%32);
@trigger
}
"""

SPARSE_THREADS = 256


def sparse_launch_geometry(batch, *, baseline=False):
    """Native decode CTA. The portable one-warp deployment ABI remains valid."""
    _check_dims(batch)
    return (batch, 1, 1), (32 if baseline else SPARSE_THREADS, 1, 1), 0


_QWEN_SPARSE_BASELINE = r"""
// Original one-warp reference. Inputs are normalized and rotated.
// Select complete four-token blocks, then append any trailing partial block.
@linkage __global__ void selkie_sparse_indexer_attention_baseline@suffix(const float* iq, const float* blocks,
        const float* q, const float* k, const float* v, const float* gate, float* scores,
        int* chosen, int* pos, float* out, int ih, int dim, int h, int kv, int length, int budget) {
    int lane = threadIdx.x, count = length/4, keep = count < budget/4 ? count : budget/4;
    int visible = 4*keep+length%4;
    size_t batch = blockIdx.x;
    scores += batch*count;
    chosen += batch*keep;
    pos += batch*visible;
@wait
    for (int i = 0; i < count; ++i) {
        float s = sparse_index_score_device(iq+batch*ih*dim,blocks+(batch*count+i)*dim,ih,dim,lane);
        if (!lane) scores[i] = s;
    }
    __syncwarp();
    sparse_index_topk_device(scores,count,keep,chosen,lane);
    __syncwarp();
    for (int i = lane; i < visible; i += 32)
        pos[i] = 4*(i < 4*keep ? chosen[i/4] : count) + i%4;
    __syncwarp();
    for (int i = 0; i < h; ++i) {
        size_t qi = (batch*h+i)*@dim, ki = (batch*length*kv + i/(h/kv))*@dim;
        sparse_gqa_gather_device<@dim>(q+qi,k+ki,v+ki,pos,visible,kv*@dim,gate ? gate+qi : nullptr,out+qi,lane);
    }
@trigger
}
"""

_QWEN_SPARSE = r"""
// One CTA per batch row. length is the causal prefix including the current token.
// The native launch uses eight warps. Derive strides from the CTA so older
// verified one-warp deployments can still issue this entry point safely.
@linkage __global__ void selkie_sparse_indexer_attention@suffix(const float* iq, const float* blocks,
        const float* q, const float* k, const float* v, const float* gate, float* scores,
        int* chosen, int* positions, float* out, int ih, int dim, int h, int kv, int length, int budget) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
    int count = length/4, keep = count < budget/4 ? count : budget/4;
    int visible = 4*keep + length%4, pos = length - 1;
    size_t batch = blockIdx.x;
    chosen += batch*keep;
    positions += batch*visible;
@wait
    if (pos + 1 <= budget) {
        // G.index_budget. No ranking inputs or private score scratch required.
        for (int i = threadIdx.x; i < count; i += blockDim.x) chosen[i] = i;
        for (int i = threadIdx.x; i < length; i += blockDim.x) positions[i] = i;
    } else {
        scores += batch*count;
        for (int i = warp; i < count; i += warps) {
            float s = sparse_index_score_device(iq+batch*ih*dim,blocks+(batch*count+i)*dim,ih,dim,lane);
            if (!lane) scores[i] = s;
        }
        __syncthreads();
        if (warp == 0)
            sparse_index_select_device(scores,count,keep,chosen,positions,visible,lane);
    }
    __syncthreads();
    for (int i = warp; i < h; i += warps) {
        size_t qi = (batch*h+i)*@dim, ki = (batch*length*kv + i/(h/kv))*@dim;
        sparse_gqa_gather_device<@dim>(q+qi,k+ki,v+ki,positions,visible,kv*@dim,
                                       gate ? gate+qi : nullptr,out+qi,lane);
    }
@trigger
}
"""

_QWEN_MIX = r"""
// HyperConnection. One warp per row and rank*sizeof(float) dynamic shared memory.
// Set inject and alpha to nullptr for the final mixer.
extern "C" __global__ void selkie_hyper_connection_read(const float* normed, const float* down,
        const float* up, const float* inject, float* alpha, float* out, int C, int d, int rank) {
    extern __shared__ float mid[];
    size_t row = blockIdx.x;
@wait
    hyper_connection_read_device(normed+row*C*d,down,up,inject,mid,alpha ? alpha+row*C : nullptr,
                                 out+row*d,C,d,rank,threadIdx.x);
@trigger
}
extern "C" __global__ void selkie_hyper_connection_inject(const float* h, const float* alpha,
        const float* x, float* out, int C, int d) {
    size_t row = blockIdx.x;
@wait
    hyper_connection_inject_device(h+row*C*d,alpha+row*C,x+row*d,out+row*C*d,C,d,threadIdx.x);
@trigger
}
// DilatedConv4. Grid (M,B) x 32. seq = [history; inputs] and history output
// must not alias. Only block t=0 writes the accepted history for each batch.
// Convolution uses [4,D] newest-first weights and optional [B,M,heads,4] deltas.
// Qwen uses [D,1,4] oldest-first weights. A null bias or dynamic pointer disables it.
extern "C" __global__ void selkie_dilated_conv4(const float* seq, const float* w,
        const int32_t* parents, const int32_t* active, const int32_t* accepted_path,
        float* out, float* history, int D, int dilation, bool silu,
        const float* bias, bool residual, const float* dynamic, int heads,
        bool tap_major, bool reverse) {
    int t = blockIdx.x, M = gridDim.x;
    if (dilation != 1 && dilation != 3) return;
    if (dynamic && (heads <= 0 || D % heads != 0)) return;
    int past = 3*dilation;
    size_t batch = blockIdx.y;
    seq += batch*(past+M)*D;
    if (parents) parents += batch*M;
    if (accepted_path) accepted_path += batch*M;
@wait
    int live = active ? active[batch] : M;
    if (live < 0 || live > M) live = 0;
    // Negative ancestors index the committed prefix, with -1 the newest.
    int row[4], node = t;
    bool valid = t < live;
    for (int tap = 3; tap >= 0 && valid; --tap) {
        row[tap] = past+node;
        for (int i = 0; tap && i < dilation; ++i) {
            int p = parents && node >= 0 ? parents[node] : node-1;
            if (node >= 0 && !selkie_valid_parent(node,p)) {
                valid = false;
                break;
            }
            node = p;
        }
    }
    int n = t == 0 ? selkie_accepted_count(parents,accepted_path,live) : 0;
    for (int d = threadIdx.x; d < D; d += 32) {
        float y = 0.f;
        if (valid) {
            float taps[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) taps[i] = seq[size_t(row[i])*D+d];
            float coeff[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int tap = reverse ? 3-i : i;
                coeff[i] = w[tap_major ? size_t(tap)*D+d : size_t(d)*4+tap];
                if (dynamic) {
                    size_t head = (batch*M+t)*heads + d / (D / heads);
                    coeff[i] += dynamic[head*4+tap];
                }
            }
            y = dilated_conv4_device(taps,coeff,1,1,false);
            if (bias) y += bias[d];
            if (residual) y = (y + taps[3]) * rsqrtf(dynamic ? 9.f : 5.f);
            if (silu) y *= selkie_sigmoid(y);
        }
        out[(batch*M+t)*D+d] = y;
        if (t == 0) {
            for (int i = 0; i < past; ++i) {
                int src = n+i;
                if (src >= past && accepted_path) src = past+accepted_path[src-past];
                history[(batch*past+i)*D+d] = seq[size_t(src)*D+d];
            }
        }
    }
@trigger
}
"""


def emit_qwen4_kernels(arch: str, *, pdl_overlap: bool = False) -> str:
    delta = _qwen_variants(_QWEN_DELTA, "DK", CUDA_DELTA_WIDTHS)
    step = _qwen_variants(_QWEN_STEP, "DK", CUDA_DELTA_WIDTHS, default=128)
    sparse = _qwen_variants(_QWEN_SPARSE + _QWEN_SPARSE_BASELINE, "D", CUDA_SPARSE_WIDTHS, default=256)
    return _source(arch, pdl_overlap, delta + step + sparse + _QWEN_TREE + _QWEN_MIX)


_MOE_DECODE = {
    "nvfp4": """
    unsigned nibble = w.bytes[moe_swizzle(i/2)] >> (4*(i%2));
    float scale = unpack_e4m3fn_to_f32(w.scales[sf]);
    return lop3_prmt_e2m1_decode(nibble)*scale*((w.gain ? w.gain[e*w.gain_stride] : 1.f)/2688.f);
""",
    "mxfp8": """
    float value = unpack_e4m3fn_to_f32(w.bytes[moe_swizzle(i)]);
    float scaled;
    asm("mul.rn.f32 %0,%1,%2;" : "=f"(scaled) : "f"(value), "f"(mxfp8_scale_antiftz(w.scales[sf])));
    return scaled;
""",
    "q4_g64": """
    unsigned code = (w.bytes[moe_swizzle(i/2)] >> (4*(i%2))) & 15u;
    return fmaf(float(code),float(w.scales[sf]),w.bias ? float(w.bias[sf]) : 0.f);
""",
    "bf16": """
    return float(reinterpret_cast<const __nv_bfloat16*>(w.bytes)[moe_swizzle(2*i)/2]);
""",
}


def _moe_q4_aligned(arch):
    """Aligned experts. Each four-lane group consumes two 128-bit swizzled sectors."""
    return r"""
__device__ __forceinline__ unsigned moe_pair(float a, float b) {
    unsigned packed;
    asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(packed) : "f"(a), "f"(b));
    return packed;
}
__device__ __forceinline__ void moe_projection(const float* x, MoeWeights w, const int* route,
        int e, size_t N, int K, size_t offset, bool down, float* c) {
    int g=threadIdx.x/4, j=threadIdx.x%4;
    size_t n=blockIdx.x*8+g+offset, rows=down ? N : 2*N;
    size_t start=(size_t(e)*rows+n)*(K/2);
    int r0=route[g], r1=route[g+8];
    for (int base=0; base<K; base+=64) {
        size_t sf=moe_sf(e,n,base/64,rows,K/64);
        float sc=float(w.scales[sf]), bi=w.bias ? float(w.bias[sf]) : 0.f;
        size_t addr=moe_swizzle(start+base/2+16*(j/2));
        uint4 v=*reinterpret_cast<const uint4*>(w.bytes+addr);
        unsigned lo=j%2 ? v.z : v.x, hi=j%2 ? v.w : v.y;
        #pragma unroll
        for (int step=0; step<4; ++step) {
            unsigned a[4]={}, b[2];
            unsigned x0=__shfl_sync(0xffffffff,lo,step,4)>>(8*j);
            unsigned x1=__shfl_sync(0xffffffff,hi,step,4)>>(8*j);
            #pragma unroll
            for (int i=0; i<2; ++i) {
                unsigned raw=i ? x1 : x0;
                b[i]=moe_pair(fmaf(float(raw&15),sc,bi),fmaf(float((raw>>4)&15),sc,bi));
                int r=i ? r1 : r0;
                if (r>=0) {
                    auto p=x+size_t(down ? r : r/TopK)*K+base+16*step+2*j;
                    a[i]=moe_pair(p[0],p[1]);
                    a[i+2]=moe_pair(p[8],p[9]);
                }
            }
            @mma
        }
    }
}
""".replace("@mma", _mma(arch, "bf16"))


def _moe_bf16(arch, codec, group):
    scale = "" if codec == "bf16" else f"size_t sf = moe_sf(e,n,k/{group},N,K/{group});"
    mma = "bf16" if arch_supports_bf16(arch) else "fp16"
    convert = ("__float_as_uint(bf16_fence(x)) >> 16" if mma == "bf16"
               else "__half_as_ushort(__float2half_rn(x))")
    # BF16 packing already fences the inputs. Turing converts fenced rows to FP16.
    row_pair = ("p[0], k+1 < K ? p[1] : 0.f" if mma == "bf16"
                else "bf16_fence(p[0]), k+1 < K ? bf16_fence(p[1]) : 0.f")
    if codec == "mxfp8" and mma == "fp16":
        # Turing FP16 cannot represent extreme E8M0 exponents (>65504 or <2^-14).
        # Run each 32-wide group MMA on unscaled E4M3FN [-448, 448] (exact in FP16),
        # then apply the E8M0 group scale in FP32 via non-FTZ mul.rn.f32.
        return f"""
__device__ inline float moe_mxfp8_unscaled(MoeWeights w, int e, size_t n, int k, size_t N, int K) {{
    size_t i = (size_t(e)*N+n)*K+k;
    return unpack_e4m3fn_to_f32(w.bytes[moe_swizzle(i)]);
}}
__device__ inline unsigned moe_bits(float x) {{
    return {convert};
}}
__device__ inline unsigned moe_pair(float a, float b) {{
    return moe_bits(a) | (moe_bits(b) << 16);
}}
__device__ inline void moe_projection(const float* x, MoeWeights w, const int* route,
        int e, size_t N, int K, size_t offset, bool down, float* out) {{
    int g = threadIdx.x/4, j = threadIdx.x%4, n = blockIdx.x*8+g;
    size_t rows = down ? N : 2*N;
    for (int base = 0; base < K; base += 32) {{
        float c[4] = {{}};
        for (int sub = 0; sub < 32; sub += 16) {{
            uint32_t a[4] = {{}}, b[2] = {{}};
            for (int i = 0; i < 4; ++i) {{
                int r = route[g+8*(i%2)], k = base+sub+2*j+8*(i/2);
                if (r >= 0 && k < K) {{
                    auto p = x + size_t(down ? r : r/TopK)*K + k;
                    a[i] = moe_pair({row_pair});
                }}
            }}
            for (int i = 0; i < 2; ++i) {{
                int k = base+sub+2*j+8*i;
                if (n < N && k < K)
                    b[i] = moe_pair(moe_mxfp8_unscaled(w,e,n+offset,k,rows,K),
                                    k+1<K ? moe_mxfp8_unscaled(w,e,n+offset,k+1,rows,K) : 0.f);
            }}
            {_mma(arch, mma)}
        }}
        for (int i = 0; i < 4; ++i) {{
            int col = blockIdx.x*8 + 2*j + i%2;
            if (col < N) {{
                size_t sf = moe_sf(e,col+offset,base/32,rows,K/32);
                float scaled;
                asm("mul.rn.f32 %0,%1,%2;" : "=f"(scaled)
                    : "f"(c[i]), "f"(mxfp8_scale_antiftz(w.scales[sf])));
                out[i] += scaled;
            }}
        }}
    }}
}}
"""
    return f"""
__device__ inline float moe_weight(MoeWeights w, int e, size_t n, int k, size_t N, int K) {{
    size_t i = (size_t(e)*N+n)*K+k;
    {scale}
    {_MOE_DECODE[codec]}
}}
__device__ inline unsigned moe_bits(float x) {{
    return {convert};
}}
__device__ inline unsigned moe_pair(float a, float b) {{
    return moe_bits(a) | (moe_bits(b) << 16);
}}
// Dequantize the selected experts to {mma} operands and accumulate in FP32.
__device__ inline void moe_projection(const float* x, MoeWeights w, const int* route,
        int e, size_t N, int K, size_t offset, bool down, float* c) {{
    int g = threadIdx.x/4, j = threadIdx.x%4, n = blockIdx.x*8+g;
    size_t rows = down ? N : 2*N;
    for (unsigned base = 0; base < K; base += 16) {{
        uint32_t a[4] = {{}}, b[2] = {{}};
        for (int i = 0; i < 4; ++i) {{
            int r = route[g+8*(i%2)], k = base+2*j+8*(i/2);
            if (r >= 0 && k < K) {{
                auto p = x + size_t(down ? r : r/TopK)*K + k;
                a[i] = moe_pair({row_pair});
            }}
        }}
        for (int i = 0; i < 2; ++i) {{
            int k = base+2*j+8*i;
            if (n < N && k < K)
                b[i] = moe_pair(moe_weight(w,e,n+offset,k,rows,K),
                                k+1<K ? moe_weight(w,e,n+offset,k+1,rows,K) : 0.f);
        }}
        {_mma(arch, mma)}
    }}
}}
"""


def _moe_fp8(arch):
    return f"""
// Native MXFP8. Quantize each 32-activation group per row to E4M3FN
// using absmax/448. Scale the FP32 fragment before adding the next group.
__device__ inline void moe_projection(const float* x, MoeWeights w, const int* route,
        int e, size_t N, int K, size_t offset, bool down, float* out) {{
    int g = threadIdx.x/4, j = threadIdx.x%4, n = blockIdx.x*8+g;
    size_t rows = down ? N : 2*N;
    for (int base = 0; base < K; base += 32) {{
        uint32_t a[4] = {{}}, b[2] = {{}};
        float sx[2], c[4] = {{}};
        for (int i = 0; i < 2; ++i) {{
            int r = route[g+8*i];
            float v[8], peak = 0.f;
            for (int t = 0; t < 8; ++t) {{
                int k = base + 4*j + (t/4)*16 + t%4;
                v[t] = r < 0 ? 0.f : bf16_fence(x[size_t(down ? r : r/TopK)*K + k]);
                peak = fmax_nan(peak,fabsf(v[t]));
            }}
            for (int mask = 1; mask <= 2; mask *= 2)
                peak = fmax_nan(peak,__shfl_xor_sync(0xffffffffu,peak,mask,4));
            float s = peak == 0.f ? 1.f : fmaxf(peak/448.f,__uint_as_float(1u));
            sx[i] = finite_bits(peak) ? s : __uint_as_float(0x7fc00000u);
            for (int t = 0; t < 8; ++t)
                a[i+2*(t/4)] |= uint32_t(pack_e4m3fn_from_f32(v[t]/s)) << (8*(t%4));
        }}
        if (n < N) {{
            size_t start = (size_t(e)*rows+n+offset)*K + base + 4*j;
            for (int i = 0; i < 2; ++i)
                b[i] = reinterpret_cast<const uint32_t*>(w.bytes)[moe_swizzle(start+16*i)/4];
        }}
        {_mma(arch, "fp8")}
        for (int i = 0; i < 4; ++i) {{
            int col = blockIdx.x*8 + 2*j + i%2;
            if (col < N) {{
                size_t sf = moe_sf(e,col+offset,base/32,rows,K/32);
                float scale = mxfp8_scale_antiftz(w.scales[sf]), scaled;
                asm("mul.rn.f32 %0,%1,%2;" : "=f"(scaled) : "f"(c[i]*sx[i/2]), "f"(scale));
                out[i] += scaled;
            }}
        }}
    }}
}}
"""


def emit_grouped_moe_kernel(arch: str, experts: int, top_k: int, d_model: int, ffn_dim: int, *,
                            codec: str = "nvfp4", gate_cap: float = 0.0, up_cap: float = 0.0,
                            quantize_activations_fp8: bool = False,
                            pdl_overlap: bool = False) -> str:
    """Routed SwiGLU. Opt in to BOUNDED MXFP8 activation quantization on SM89+."""
    _check(arch, pdl_overlap, experts, top_k, d_model, ffn_dim)
    group = verify_cuda_moe(experts, top_k, d_model, ffn_dim, codec, gate_cap, up_cap)
    scale = "__half" if codec == "q4_g64" else "uint8_t"
    if quantize_activations_fp8:
        if codec != "mxfp8" or not arch_supports_fp8(arch):
            raise ValueError("FP8 activation quantization requires MXFP8 weights and SM89 or later")
        projection = f"""#if defined(__CUDA_ARCH__) && !({_FP8_GUARD})
#error "FP8 MMA requires SM89 and CUDA 12.4+ (PTX ISA 8.4)"
#endif
{_moe_fp8(arch)}"""
    elif arch == "sm103" and codec == "q4_g64" and not (d_model % 64 or ffn_dim % 64):
        projection = _moe_q4_aligned(arch)
    else:
        projection = _moe_bf16(arch, codec, group)
    return _source(arch, pdl_overlap, f"""
// Packed [E,N,K] weights from repack_weights_cuda. Gate rows precede up rows.
// Each block owns 16 routes of one expert. route[tile,16] = token*TopK+rank,
// padded with -1. Each live ID occurs once. tile_expert[tile] maps the tile.
// Launch gate_up then down with grid (ceil(output_dim/8),tiles) x 32.
// Mid [tokens*TopK,F], projected [tokens*TopK,D]. Reduce in rank order.
constexpr int TopK={top_k}, D={d_model}, F={ffn_dim}, Experts={experts};
struct MoeWeights {{
    const uint8_t* bytes;
    const {scale}* scales;
    const __half* bias;
    const float* gain;
    int gain_stride;
}};
__device__ inline size_t moe_swizzle(size_t i) {{
    return i ^ ((i >> 3) & 112); // CuTe Swizzle<3,4,3> on bytes
}}
__device__ inline size_t moe_sf(int e, size_t n, int g, size_t N, int groups) {{
    // SfAtom<128,4> has contiguous columns, adjacent rows 32 apart.
    size_t panel = (size_t(e)*((N+127)/128)+n/128)*((groups+3)/4)+g/4;
    return panel*512 + (n%32)*16 + ((n/32)%4)*4 + g%4;
}}
{projection}
extern "C" __global__ void selkie_grouped_moe_gate_up(const float* x, MoeWeights w,
        const int* route, const int* tile_expert, float* mid) {{
@wait
    int e = tile_expert[blockIdx.y], lane = threadIdx.x;
    route += blockIdx.y*16;
    float g[4] = {{}}, u[4] = {{}};
    if (unsigned(e) < Experts) {{
        moe_projection(x,w,route,e,F,D,0,false,g);
        moe_projection(x,w,route,e,F,D,F,false,u);
        for (int i = 0; i < 4; ++i) {{
            int r = route[lane/4+8*(i/2)], n = blockIdx.x*8+2*(lane%4)+i%2;
            if (r >= 0 && n < F) mid[size_t(r)*F+n] = bf16_fence(
                swiglu_capped_device(bf16_fence(g[i]),bf16_fence(u[i]),{float(gate_cap)}f,{float(up_cap)}f));
        }}
    }}
@trigger
}}
extern "C" __global__ void selkie_grouped_moe_down(const float* mid, MoeWeights w,
        const int* route, const int* tile_expert, float* projected) {{
@wait
    int e = tile_expert[blockIdx.y], lane = threadIdx.x;
    route += blockIdx.y*16;
    float c[4] = {{}};
    if (unsigned(e) < Experts) {{
        moe_projection(mid,w,route,e,D,F,0,true,c);
        for (int i = 0; i < 4; ++i) {{
            int r = route[lane/4+8*(i/2)], n = blockIdx.x*8+2*(lane%4)+i%2;
            if (r >= 0 && n < D) projected[size_t(r)*D+n] = bf16_fence(c[i]);
        }}
    }}
@trigger
}}
// One block per token.
extern "C" __global__ void selkie_grouped_moe_reduce(const float* projected,
        const float* weights, float* y) {{
@wait
    size_t token = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {{
        float sum = 0.f;
        for (int i = 0; i < TopK; ++i) {{
            size_t r = token*TopK+i;
            sum += projected[r*D+d]*weights[r];
        }}
        y[token*D+d] = bf16_fence(sum);
    }}
@trigger
}}
""")


def _swizzle(array):
    """CuTe Swizzle<3,4,3> is its own inverse within each 1024-byte tile."""
    size = array.dtype.itemsize
    if array.dtype.kind not in "iuf" or size not in (1, 2, 4, 8) or not array.size:
        raise ValueError("expected a nonempty numeric weight buffer")
    flat = np.ascontiguousarray(array).reshape(-1)
    width = 1024 // size
    result = np.zeros(((flat.size+width-1)//width, width), dtype=flat.dtype)
    i = np.arange(width)
    perm = i ^ ((i >> 3) & (112 // size))
    whole, tail = divmod(flat.size, width)
    result[:whole, perm] = flat[:whole*width].reshape(whole, width)
    if tail:
        result[-1, perm[:tail]] = flat[whole*width:]
    return result


def _sf_pack(x):
    """Tile the final [rows,groups] axes, preserving expert boundaries."""
    rows, groups = x.shape[-2:]
    a, b = (rows+127)//128, (groups+3)//4
    panel = np.zeros((*x.shape[:-2], a*128, b*4), dtype=x.dtype)
    panel[..., :rows, :groups] = x
    split = panel.reshape(*x.shape[:-2], a, 4, 32, b, 4)
    return np.ascontiguousarray(np.moveaxis(split, (-2, -4), (-4, -2)))


def _sf_unpack(data, shape):
    rows, groups = shape[-2:]
    panel = np.moveaxis(data, (-4, -2), (-2, -4))
    x = panel.reshape(*shape[:-2], panel.shape[-5]*128, panel.shape[-2]*4)
    return x[..., :rows, :groups].copy()


def _device_factors(values, dtype, *, divisor=None):
    """Check nonzero preservation against the original, unscaled factors."""
    with np.errstate(over="ignore", under="ignore"):
        scaled = values if divisor is None else values / divisor
        converted = scaled.astype(dtype, copy=False)
    if not np.isfinite(converted).all() or np.any((values != 0) & (converted == 0)):
        raise ValueError(f"weight metadata outside {np.dtype(dtype)} range")
    return converted


def repack_weights_cuda(weights, codec: str, *, arch: str = "sm89",
                        strip_metal_nvfp4_factor: bool = True) -> dict:
    """Pack an array, (codes, scales[, bias/gain]) tuple or named array mapping.

    Portable NVFP4 tuples use raw checkpoint gain, exactly as in the CPU oracle.
    For an already adjusted Metal gain use the explicit key metal_global_scale
    (raw gain times 16384). The CUDA kernel applies the remaining 1/2688 itself.
    Codes use byte swizzling. Group factors use SfAtom<128,4>. Returned buffers
    own their storage and include zero padding at incomplete tile boundaries.
    Q4 scale/bias values round to FP16 and NVFP4 gains to FP32 at this ABI.
    """
    _check(arch, False)
    if codec not in _CODECS:
        raise ValueError(f"unsupported codec {codec!r}")
    if isinstance(weights, dict):
        kind, items = "dict", weights
    elif isinstance(weights, tuple):
        names = ("codes", "scales", "global_scale" if codec == "nvfp4" else "biases")
        if not 1 <= len(weights) <= len(names):
            raise ValueError("expected one to three arrays")
        kind, items = "tuple", dict(zip(names, weights))
    else:
        kind, items = "array", {"codes": weights}
    if not items or not all(isinstance(k, str) for k in items):
        raise ValueError("expected named weights")
    stripped = codec == "nvfp4" and "metal_global_scale" in items and bool(strip_metal_nvfp4_factor)
    result = dict(codec=codec, arch=arch, layout=_SWIZZLE, sf_atom="128x4",
                  metal_nvfp4_factor_stripped=stripped, kind=kind, fields={})
    experts = next((np.asarray(v).shape[0] for k, v in items.items()
                    if k not in ("global_scale", "metal_global_scale", "gain")
                    and np.asarray(v).ndim >= 3), None)
    for name, value in items.items():
        x = np.asarray(value)
        field = "global_scale" if name == "metal_global_scale" else name
        if field in result or x.dtype.kind not in "iuf" or not x.size:
            raise ValueError(f"invalid or reserved weight field {name!r}")
        if name in ("global_scale", "metal_global_scale", "gain"):
            mode, data = "gain", x.copy()
            divisor = None
            if name == "metal_global_scale" and stripped:
                if x.dtype.kind != "f":
                    raise ValueError("expected floating Metal gain")
                divisor = np.float32(16384)
            if codec == "nvfp4":
                factors = _device_factors(data, np.float32, divisor=divisor)
                data = np.ascontiguousarray(factors).reshape(x.shape)
                if experts is not None and data.size == 1:
                    mode = "gain_broadcast"
                    data = np.broadcast_to(data.reshape(1), (experts,)).copy()
                elif experts is not None and data.size != experts:
                    raise ValueError("expected one NVFP4 gain per expert")
        elif name in ("scales", "scale", "bias", "biases"):
            factors = _device_factors(x, np.float16) if codec == "q4_g64" else x
            if x.ndim >= 2 and codec in ("nvfp4", "mxfp8", "q4_g64"):
                mode, data = "sf", _sf_pack(factors)
            else:
                mode, data = "plain", factors.copy()
        else:
            mode, data = "swizzle", _swizzle(x)
        result["fields"][name] = (field, mode, x.shape, x.dtype.str)
        result[field] = data
    return result


def unpack_weights_cuda(packed: dict):
    """Undo CUDA physical packing and recover the original input container."""
    if packed["layout"] != _SWIZZLE or packed["sf_atom"] != "128x4":
        raise ValueError("unsupported CUDA weight layout")
    values = {}
    for name, (field, mode, shape, dtype) in packed["fields"].items():
        data = packed[field]
        if mode == "swizzle":
            x = _swizzle(data).reshape(-1)[:int(np.prod(shape))].reshape(shape)
        elif mode == "sf":
            x = _sf_unpack(data, shape)
        elif mode == "gain_broadcast":
            x = data[:1].reshape(shape).copy()
            if name == "metal_global_scale" and packed["metal_nvfp4_factor_stripped"]:
                x = x * np.float32(16384)
        elif name == "metal_global_scale" and packed["metal_nvfp4_factor_stripped"]:
            x = data * np.float32(16384)
        else:
            x = data.copy()
        values[name] = np.asarray(x, dtype=dtype)
    if packed["kind"] == "array":
        return values["codes"]
    return tuple(values.values()) if packed["kind"] == "tuple" else values


def kv_split_options(length, heads, sms, l2_bytes, bytes_per_token):
    """Sweep one to eight CTA waves, including the cache-capacity boundary."""
    _check_dims(length, heads, sms, l2_bytes, bytes_per_token)
    bound = max(1, length // 32)
    waves = [(sms * i + heads - 1) // heads for i in (1, 2, 4, 8)]
    cache = (length * bytes_per_token + l2_bytes - 1) // l2_bytes
    return sorted({min(bound, n) for n in [*waves, cache, 8, 16]})


def emit_nvfp4_unpack(arch):
    """Expand two packed E2M1 operands using one E4M3 scale per 16 values."""
    if arch != "sm103":
        raise ValueError("unsupported unpack target")
    return _source(arch, False, r"""
extern "C" __global__ void selkie_unpack_nvfp4(const uint8_t* a, const uint8_t* b,
        const uint8_t* sa, const uint8_t* sb, uint16_t* out, int groups) {
    int g=blockIdx.x*blockDim.x+threadIdx.x;
    if (g>=groups) return;
    uint2 raw=reinterpret_cast<const uint2*>(blockIdx.y ? b : a)[g];
    float scale=unpack_e4m3fn_to_f32((blockIdx.y ? sb : sa)[g]);
    out+=16*(size_t(blockIdx.y)*groups+g);
    #pragma unroll
    for (int i=0; i<16; ++i) {
        float v=scale*lop3_prmt_e2m1_decode((i<8 ? raw.x : raw.y)>>(4*(i%8)));
        asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(out[i]) : "f"(v));
    }
}
""")


def emit_tcgen05_nvfp4(arch):
    """SM103a square GEMM. Grid (n/128, n/128), 128 threads, n divisible by 128.

    Inputs are row-major [n,n] E2M1 packed low nibble first, with contiguous
    [n,n/16] UE4M3 scales. The 128x128x64 CTA accumulates in FP32.
    """
    if arch != "sm103":
        raise ValueError("requires sm_103a")
    return r"""
extern "C" __global__ void selkie_tc_nvfp4(const uint4* a, const uint4* b,
        const unsigned* sa, const unsigned* sb, float* out, int n) {
    __shared__ uint4 A[256], B[256];
    __shared__ unsigned addr;
    __shared__ unsigned long long barrier;
    int t=threadIdx.x, lane=t%32;
    unsigned mba=__cvta_generic_to_shared(&barrier);
    if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(mba):"memory");
    if (t<32) {
        unsigned p=__cvta_generic_to_shared(&addr);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"::"r"(p):"memory");
    }
    __syncthreads();
    // K-major, no swizzle. Each core matrix holds eight 16-byte rows.
    // The two K halves occupy separate 128-row panels (LBO and SBO in 16-byte units).
    constexpr unsigned long long layout=(1ull<<46)|(8ull<<32)|(128ull<<16);
    unsigned long long ad=layout|(__cvta_generic_to_shared(A)>>4);
    unsigned long long bd=layout|(__cvta_generic_to_shared(B)>>4);
    constexpr unsigned id=(1u<<7)|(1u<<10)|(16u<<17)|(1u<<27);
    unsigned dest=addr, warp=(t/32)<<21;
    int m=128*blockIdx.y, col=128*blockIdx.x;
    for (int i=0;i<n/64;++i) {
        #pragma unroll
        for (int j=t;j<256;j+=128) {
            A[j]=a[(m+j%128)*(n/32)+2*i+j/128];
            B[j]=b[(col+j%128)*(n/32)+2*i+j/128];
        }
        // Replicate the 32-lane scale layout across the four Tensor Memory subpartitions.
        #pragma unroll
        for (int h=0;h<2;h++) {
            const unsigned* p=(h ? sb : sa)+((h ? col : m)+lane)*(n/64)+i;
            int stride=32*(n/64);
            asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
                 ::"r"(dest+warp+128+4*h),"r"(p[0]),"r"(p[stride]),"r"(p[2*stride]),"r"(p[3*stride]):"memory");
        }
        asm volatile("tcgen05.wait::st.sync.aligned; fence.proxy.async.shared::cta; "
                     "tcgen05.fence::before_thread_sync;":::"memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;":::"memory");
        if (!t) {
            asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0; "
                         "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X "
                         "[%0], %1, %2, %3, [%4], [%5], p; "
                         "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%7]; }"
                         :: "r"(dest),"l"(ad),"l"(bd),"r"(id),"r"(dest+128),"r"(dest+132),"r"(i),"r"(mba):"memory");
        }
        unsigned done;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                         "selp.u32 %0, 1, 0, p; }":"=r"(done):"r"(mba),"r"(i&1):"memory");
        } while (!done);
        asm volatile("tcgen05.fence::after_thread_sync;":::"memory");
    }
    for (int c=0;c<128;c+=8) {
        float v[8];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     "tcgen05.wait::ld.sync.aligned;"
                     :"=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7])
                     :"r"(dest+warp+c):"memory");
        #pragma unroll
        for (int j=0;j<8;++j) out[(m+t)*n+col+c+j]=v[j];
    }
    __syncthreads();
    if (t<32) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"::"r"(dest):"memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
}
"""
