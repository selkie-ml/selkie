"""Shared CUDA kernel source and ctypes launch bindings."""
import ctypes as ct
from functools import lru_cache

from .graph_runner import compile_cuda_library

DEFAULT_ARCH = "sm89"


@lru_cache(maxsize=48)
def compile_kernels(source, names, *, arch=DEFAULT_ARCH):
    """Bind the emitted globals directly. No temporary compiler files outside tmpfs."""
    cases = ''.join(f'case {i}: f=(const void*){name}; break;\n' for i, name in enumerate(names))
    host = """
#include <cuda_runtime.h>
extern "C" int launch_real(int index, int x, int y, int z, int threads,
                           cudaStream_t stream, void** args) {
    const void* f=nullptr;
    switch(index) {
""" + cases + """
    default: return cudaErrorInvalidValue;
    }
    return cudaLaunchKernel(f,dim3(x,y,z),dim3(threads),args,0,stream);
}
"""
    lib = compile_cuda_library(source + host, arch)
    lib.launch_real.restype = ct.c_int
    lib.launch_real.argtypes = [ct.c_int]*5 + [ct.c_void_p, ct.POINTER(ct.c_void_p)]

    def bind(name, grid, threads, *args, stream=None):
        def pack(a):
            if a is None:
                return ct.c_void_p()
            if isinstance(a, float):
                return ct.c_float(a)
            if isinstance(a, int):
                return ct.c_int(a)
            return a
        values = [pack(x) for x in args]
        params = (ct.c_void_p * len(args))(*(ct.addressof(x) for x in values))
        dims = (grid,) if isinstance(grid, int) else grid
        call = (names.index(name), *dims, *([1]*(3-len(dims))), threads,
                stream, params)
        def submit(keepalive=(args,values)):
            code = lib.launch_real(*call)
            if code:
                raise RuntimeError(f"{name} CUDA launch error {code}")
        return submit

    def launch(*args, stream=None):
        bind(*args, stream=stream)()
    launch.bind = bind
    return launch


def split16_residual_bound(x: float) -> float:
    """Bound |x - hi - lo| for a finite FP32 lane with gradual underflow.

    The first subtraction is exact by Sterbenz's lemma or trivially when
    hi is zero. Two normal BF16 roundings cost at most (2^-8)^2 |x|. Below
    normal range the final rounding costs at most half a BF16 quantum.
    """
    magnitude = abs(float(x))
    if not magnitude < float.fromhex("0x1.ffp127"):
        raise ValueError("split16 requires a finite BF16 high part")
    return max(magnitude * 2.0**-16, 2.0**-134)


# Shared by the standalone BF16 contractions. A and C fragments are
# ordered by K/N half, then by M half. Pairs pack low column first.
BF16_MMA = r"""
__device__ __forceinline__ void copy16(void *dst,const void *src,bool live) {
    unsigned addr=__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr),"l"(src),"r"(live ? 16 : 0) : "memory");
}
__device__ __forceinline__ unsigned pair16(float x,float y) {
    unsigned p;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(p) : "f"(y),"f"(x));
    return p;
}
// Two-term approximation per lane. See split16_residual_bound for the
// discarded residual before the two separate MMA accumulations.
__device__ __forceinline__ void split16(float x,float y,unsigned& hi,unsigned& lo) {
    hi=pair16(x,y);
    lo=pair16(x-__uint_as_float(hi<<16),y-__uint_as_float(hi&0xffff0000u));
}
__device__ __forceinline__ void trans16(const void *src,unsigned *b) {
    unsigned addr=__cvta_generic_to_shared(src);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]),"=r"(b[1]) : "r"(addr));
}
__device__ __forceinline__ void mma16(float *c,const unsigned *a,const unsigned *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
"""
