"""Q4 word and half2 permutations via the CUDA Driver API and NVRTC."""
from contextlib import ExitStack
import ctypes as ct
from ctypes.util import find_library
from statistics import median

import numpy as np

from selkie.lower import atom_repack


_COL = "sm89_lop3_col4"
_LANE = "sm103_mma_lane"

# Single device allocation per side. q is the number of code words, g = K/64.
COL4 = r"""
template<bool INV>
__device__ __forceinline__ void perm(const unsigned *src, unsigned *dst, int q, int g) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (q + q/8)/4) return;
    int base = (t >= q/4) ? q : 0;
    int w = base ? g : 8*g;
    int j = t - base/4;
    int col = (g & (g-1)) ? j % w : (j & (w-1));
    int i = 4*t - 3*col;
    if (INV) {
        uint4 a = reinterpret_cast<const uint4*>(src)[t];
        dst[i] = a.x; dst[i+w] = a.y; dst[i+2*w] = a.z; dst[i+3*w] = a.w;
    } else {
        uint4 a = {src[i], src[i+w], src[i+2*w], src[i+3*w]};
        reinterpret_cast<uint4*>(dst)[t] = a;
    }
}
"""

LANE = r"""
// One CTA transposes 16 rows x 8 code groups, or 16 rows x 32 metadata groups.
// Padding keeps the four consecutive output words per lane bank independent.
template<bool INV>
__device__ __forceinline__ void perm(const unsigned *src, unsigned *dst, int q, int g) {
    __shared__ __align__(16) unsigned tile[16*68];
    int t = threadIdx.x, b = blockIdx.x;
    if (g % 32) {
        // Short or ragged tiles. Map each packed word back to its logical index.
        int out = b*256 + t;
        if (out >= q + q/8) return;
        bool meta = out >= q;
        int j = meta ? out-q : out;
        int group = meta ? j/16 : j/128;
        int r = (meta ? j/2 : j/16)%8 + 8*(j%2);
        int i = (group/g*16 + r)*g + group%g;
        i = meta ? q+i : i*8 + (j/4)%4 + 4*((j/2)%2);
        if (INV) dst[i] = src[out];
        else dst[out] = src[i];
        return;
    }
    if (b < q/1024) {
        int ng = b*8, first = (g & (g-1)) ? ng % g : ng & (g-1);
        int base = (ng-first)*16*8 + first*8;
        int row = t/16, col = (t%16)*4;
        int ix = base + row*8*g + col;
        int r = (t/4)%8, k = (t/32)*8 + t%4;
        unsigned *lo = tile + r*68 + k, *hi = lo + 8*68;
        uint4 *line = reinterpret_cast<uint4*>(tile + row*68 + col);
        int out = b*1024 + t*4;
        if (INV) {
            uint4 a = *reinterpret_cast<const uint4*>(src + out);
            lo[0] = a.x; hi[0] = a.y;
            lo[4] = a.z; hi[4] = a.w;
            __syncthreads();
            *reinterpret_cast<uint4*>(dst + ix) = *line;
        } else {
            *line = *reinterpret_cast<const uint4*>(src + ix);
            __syncthreads();
            *reinterpret_cast<uint4*>(dst + out) = uint4{lo[0], hi[0], lo[4], hi[4]};
        }
    } else {
        b -= q/1024;
        int ng = b*32, first = (g & (g-1)) ? ng % g : ng & (g-1);
        int base = q + (ng-first)*16 + first;
        #pragma unroll
        for (int j=t; j<512; j+=256) {
            int row = j/32, col = j%32, r = (j/2)%8 + 8*(j%2), k = j/16;
            if (INV) tile[r*34+k] = src[q+b*512+j];
            else tile[row*34+col] = src[base+row*g+col];
        }
        __syncthreads();
        #pragma unroll
        for (int j=t; j<512; j+=256) {
            int row = j/32, col = j%32, r = (j/2)%8 + 8*(j%2), k = j/16;
            if (INV) dst[base+row*g+col] = tile[row*34+col];
            else dst[q+b*512+j] = tile[r*34+k];
        }
    }
}
"""

REPACK_ENTRY = r"""
extern "C" __global__ void forward(const unsigned *x, unsigned *y, int q, int g) {
    perm<false>(x,y,q,g);
}
extern "C" __global__ void inverse(const unsigned *x, unsigned *y, int q, int g) {
    perm<true>(x,y,q,g);
}
"""


def build_col4_source():
    return COL4 + REPACK_ENTRY


def build_lane_source():
    return LANE + REPACK_ENTRY


def _check(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} failed with status {rc}")


def _nvrtc():
    for name in ("libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2",
                 find_library("nvrtc")):
        if name:
            try:
                return ct.CDLL(name)
            except OSError:
                pass
    raise RuntimeError("NVRTC is unavailable")


def _image(rtc, source, arch):
    program = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram, ct.byref(program), source.encode(), b"repack.cu", 0, None, None)

    def data(kind):
        size = ct.c_size_t()
        _check(getattr(rtc, "nvrtcGet" + kind + "Size"), program, ct.byref(size))
        buf = ct.create_string_buffer(size.value)
        _check(getattr(rtc, "nvrtcGet" + kind), program, buf)
        return buf

    try:
        options = (ct.c_char_p * 2)(b"--std=c++14", f"--gpu-architecture=sm_{arch}".encode())
        if rtc.nvrtcCompileProgram(program, len(options), options):
            raise RuntimeError(data("ProgramLog").value.decode(errors="replace"))
        return data("CUBIN")
    finally:
        _check(rtc.nvrtcDestroyProgram, ct.byref(program))


def _geometry(atom, n, g):
    if atom not in (_COL, _LANE) or min(n, g) <= 0 or n % (4 if atom == _COL else 16):
        raise ValueError("invalid Q4 atom or matrix shape")
    q = n*g*8
    if q + q//8 > 2**31 - 1:
        raise ValueError("repack exceeds CUDA signed word index range")
    if atom == _COL:
        grid = (q + q//8 + 1023)//1024
    elif g % 32:
        grid = (q + q//8 + 255)//256
    else:
        grid = q//1024 + q//4096
    return q, grid


class CudaRepackSession:
    """Retain and push a primary context on this thread, caching both entry points."""

    def __init__(self, ordinal=0):
        self.ordinal = ordinal
        self.stack = ExitStack()
        self.functions = {}

    def __enter__(self):
        try:
            cu = self.cu = ct.CDLL("libcuda.so.1")
            self.rtc = _nvrtc()
            _check(cu.cuInit, 0)
            dev, ctx = ct.c_int(), ct.c_void_p()
            _check(cu.cuDeviceGet, ct.byref(dev), self.ordinal)
            _check(cu.cuDevicePrimaryCtxRetain, ct.byref(ctx), dev)
            self.stack.callback(_check, cu.cuDevicePrimaryCtxRelease_v2, dev)
            _check(cu.cuCtxPushCurrent_v2, ctx)
            self.stack.callback(_check, cu.cuCtxPopCurrent_v2, ct.byref(ct.c_void_p()))
            major, minor = ct.c_int(), ct.c_int()
            _check(cu.cuDeviceGetAttribute, ct.byref(major), 75, dev)
            _check(cu.cuDeviceGetAttribute, ct.byref(minor), 76, dev)
            self.arch = 10*major.value + minor.value
            return self
        except (OSError, AttributeError, RuntimeError) as exc:
            self.stack.close()
            raise RuntimeError(f"CUDA repack unavailable: {exc}") from exc

    def __exit__(self, *exc):
        self.functions.clear()
        self.stack.close()

    def _kernel(self, atom, inverse):
        if atom not in self.functions:
            source = build_col4_source() if atom == _COL else build_lane_source()
            module = ct.c_void_p()
            _check(self.cu.cuModuleLoadData, ct.byref(module), _image(self.rtc, source, self.arch))
            self.stack.callback(_check, self.cu.cuModuleUnload, module)
            pair = (ct.c_void_p(), ct.c_void_p())
            for fn, name in zip(pair, (b"forward", b"inverse")):
                _check(self.cu.cuModuleGetFunction, ct.byref(fn), module, name)
                local_bytes = ct.c_int()
                _check(self.cu.cuFuncGetAttribute, ct.byref(local_bytes), 3, fn)
                if local_bytes.value:
                    raise RuntimeError(f"{atom} {name.decode()} uses {local_bytes.value} local bytes")
            self.functions[atom] = pair
        return self.functions[atom][inverse]

    def _allocate(self, pool, size, *, pinned=False):
        ptr = ct.c_void_p()
        alloc, free = ((self.cu.cuMemAllocHost_v2, self.cu.cuMemFreeHost) if pinned else
                       (self.cu.cuMemAlloc_v2, self.cu.cuMemFree_v2))
        _check(alloc, ct.byref(ptr), ct.c_size_t(size))
        pool.callback(_check, free, ptr)
        return ptr

    def _launch(self, atom, inverse, n, g, src, dst):
        q, grid = _geometry(atom, n, g)
        fn = self._kernel(atom, inverse)
        args = src, dst, ct.c_int(q), ct.c_int(g)
        params = (ct.c_void_p * 4)(*(ct.addressof(x) for x in args))

        def launch():
            _check(self.cu.cuLaunchKernel, fn, grid, 1, 1, 256, 1, 1, 0, None, params, None)

        # Retain all argument storage until the final launch.
        launch.args = args
        return launch

    def repack(self, atom, codes, meta, *, inverse=False):
        n, g = _validate(atom, codes, meta)
        size = codes.nbytes + meta.nbytes
        with ExitStack() as pool:
            src, dst = (self._allocate(pool, size) for _ in range(2))
            launch = self._launch(atom, inverse, n, g, src, dst)
            for a, offset in ((codes, 0), (meta, codes.nbytes)):
                _check(self.cu.cuMemcpyHtoD_v2, ct.c_void_p(src.value + offset),
                       ct.c_void_p(a.ctypes.data), ct.c_size_t(a.nbytes))
            launch()
            result = np.empty_like(codes), np.empty_like(meta)
            for a, offset in zip(result, (0, codes.nbytes)):
                _check(self.cu.cuMemcpyDtoH_v2, ct.c_void_p(a.ctypes.data),
                       ct.c_void_p(dst.value + offset), ct.c_size_t(a.nbytes))
            return result


def cuda_available():
    try:
        with CudaRepackSession():
            return True
    except RuntimeError:
        return False


def _validate(atom, codes, meta):
    if (meta.ndim != 2 or codes.shape != (meta.shape[0], meta.shape[1]*8)
            or any(x.dtype != np.uint32 or not x.flags.c_contiguous for x in (codes, meta))):
        raise ValueError("expected contiguous uint32 codes [N,8g] and half2 words [N,g]")
    _geometry(atom, *meta.shape)
    return meta.shape


def _host(atom, codes, meta, inverse):
    n, g = meta.shape
    if atom == _COL:
        layouts = (((n//4, 4, width), (0, 2, 1)) for width in (g*8, g))
    else:
        layouts = (((n//16, 2, 8, g, 2, 4), (0, 3, 2, 5, 4, 1)),
                   ((n//16, 2, 8, g), (0, 3, 2, 1)))
    output = []
    for x, (shape, axes) in zip((codes, meta), layouts):
        if inverse:
            shape, axes = tuple(shape[i] for i in axes), tuple(np.argsort(axes))
        output.append(np.ascontiguousarray(x.reshape(shape).transpose(axes)).reshape(x.shape))
    return tuple(output)


def _repack(atom, codes, meta, inverse, device):
    _validate(atom, codes, meta)
    if isinstance(device, CudaRepackSession):
        return device.repack(atom, codes, meta, inverse=inverse)
    if device not in ("cuda", "cpu", "auto"):
        raise ValueError("unknown device")
    if device == "cpu":
        return _host(atom, codes, meta, inverse)
    with ExitStack() as stack:
        try:
            session = stack.enter_context(CudaRepackSession())
        except RuntimeError:
            if device == "cuda":
                raise
            return _host(atom, codes, meta, inverse)
        return session.repack(atom, codes, meta, inverse=inverse)


def repack_sm89_col4(codes, meta, *, inverse=False, device="auto"):
    """Return packed uint32 planes retaining the input shapes for inversion."""
    return _repack(_COL, codes, meta, inverse, device)


def repack_sm103_mma_lane(codes, meta, *, inverse=False, device="auto"):
    """Return packed uint32 planes retaining the input shapes for inversion."""
    return _repack(_LANE, codes, meta, inverse, device)


def repack_q4_buffer(spec, inputs, *, inverse=False, device="auto"):
    """Atom interface. Inputs and outputs have pack_atom/unpack_atom semantics."""
    if spec.atom not in (_COL, _LANE):
        raise ValueError("expected CUDA Q4 atom")
    if spec.source_abi == "expert":
        if device not in ("auto", "cpu"):
            raise ValueError("expert wire ABI requires host repacking")
        return (atom_repack.unpack_atom if inverse else atom_repack.pack_atom)(spec, inputs)
    e, n, k = spec.logical_enk
    g = k//64
    prefix = (e, n) if e > 1 else (n,)
    if inverse:
        raw = atom_repack._packed(spec, inputs)
        atom_repack._check_io(raw.values(), ())
        words, pairs = _repack(spec.atom, raw["codes"].view("u4").reshape(e*n, g*8),
                               raw["meta"].view("u4").reshape(e*n, g), True, device)
        fields = pairs.view("f2").reshape(*prefix, g, 2)
        count = 2 if spec.codec.zero_mode == "offset" else 1
        if count == 1:
            atom_repack._check_zero(fields[..., 1])
        meta = (atom_repack._convert(fields[..., i].copy(), "f16", spec.codec.scale_dtype, "exact")
                for i in range(count))
        return words.reshape(*prefix, g*8), *meta
    arrays = atom_repack._inputs(spec, inputs)
    atom_repack._check_io(arrays, ())
    codes, *fields = atom_repack._prepare(spec, arrays)
    pairs = np.zeros((e*n, g, 2), "f2")
    for i, field in enumerate(fields):
        pairs[..., i] = field.reshape(e*n, g)
    words, meta = _repack(spec.atom, codes.reshape(e*n, g*8), pairs.view("u4").reshape(e*n, g),
                          False, device)
    return dict(codes=words.view("u1").ravel(), meta=meta.view("u1").ravel())


def benchmark_repack(atom_id, n, k, batch=1, warmups=3, iterations=10):
    """Median CUDA event times, excluding compilation and allocation."""
    if (any(type(x) is not int or x <= 0 for x in (n, k, batch, iterations))
            or k % 64 or type(warmups) is not int or warmups < 0):
        raise ValueError("invalid benchmark geometry or sample count")
    g = k//64
    _geometry(atom_id, n, g)
    q, _ = _geometry(atom_id, n*batch, g)
    size = 4*(q + q//8)
    with CudaRepackSession() as session, ExitStack() as pool:
        cu = session.cu
        host = session._allocate(pool, size, pinned=True)
        ct.memset(host, 0x35, size)
        src, dst = (session._allocate(pool, size) for _ in range(2))
        forward = session._launch(atom_id, False, n*batch, g, src, dst)
        inverse = session._launch(atom_id, True, n*batch, g, dst, src)
        start, stop = ct.c_void_p(), ct.c_void_p()
        for event in (start, stop):
            _check(cu.cuEventCreate, ct.byref(event), 0)
            pool.callback(_check, cu.cuEventDestroy_v2, event)
        elapsed = getattr(cu, "cuEventElapsedTime_v2", None) or cu.cuEventElapsedTime

        def upload():
            _check(cu.cuMemcpyHtoDAsync_v2, src, host, ct.c_size_t(size), None)

        def measure(launch, transfer=False):
            samples = []
            for i in range(warmups + iterations):
                _check(cu.cuEventRecord, start, None)
                if transfer:
                    upload()
                launch()
                _check(cu.cuEventRecord, stop, None)
                _check(cu.cuEventSynchronize, stop)
                ms = ct.c_float()
                _check(elapsed, ct.byref(ms), start, stop)
                if i >= warmups:
                    samples.append(ms.value)
            return median(samples)

        upload()
        return dict(atom_id=atom_id, logical_bytes=size, batch=batch,
                    kernel_ms=measure(forward), inverse_ms=measure(inverse),
                    pinned_h2d_repack_ms=measure(forward, True))
