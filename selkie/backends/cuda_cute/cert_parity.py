"""Live CUDA certification against deterministic NumPy fixtures."""
from contextlib import contextmanager
import ctypes as ct
from functools import cache

import numpy as np

from selkie.numeric import bf16_fence_np, fwht128_sign, swar_e4m3fn_pack, swar_e4m3fn_unpack
from selkie.numpy_ref import (
    ref_gated_deltanet_commit_journal, ref_gated_deltanet_verify_journal,
)
from .emit import arch_supports_bf16, arch_supports_fp8, emit_certification_bundle
from .graph_runner import compile_cuda_library


# Use the toolkit runtime linked into the bundle, including for the default
# stream. The last word of the one allocation holds the verifier's status.
_MEMORY = r"""
extern "C" int cert_allocate(void** base, size_t bytes) {
    return cudaMalloc(base, bytes + sizeof(uint32_t));
}
extern "C" int cert_copy(void* device, void* host, size_t bytes, int upload) {
    return upload ? cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice)
                  : cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost);
}
extern "C" int cert_release(void* base, size_t bytes) {
    auto data = static_cast<uint64_t*>(base);
    auto flag = reinterpret_cast<uint32_t*>(data + bytes / 8);
    auto first = static_cast<uint32_t*>(base);
    cudaError_t error = cudaSuccess;
    auto check = [&](int rc) {
        if (rc && !error) error = static_cast<cudaError_t>(rc);
    };
    auto verify = [&](const uint64_t* ptr, size_t size, uint32_t* status) {
        uint32_t dirty = 1;
        check(selkie_cert_verify_zero_u64(ptr, status, size, nullptr));
        check(cudaMemcpy(&dirty, status, sizeof(dirty), cudaMemcpyDeviceToHost));
        if (dirty) check(cudaErrorUnknown);
    };
    // Attempt every teardown operation even after a failed launch or transfer.
    // Reuse the wiped first word to check the flag without another allocation.
    for (int attempt = 0; attempt < 2; ++attempt) {
        check(cudaMemsetAsync(base, 0, bytes + sizeof(*flag), nullptr));
        verify(data, bytes, flag);
        // Even a failed verification may have written a nonzero flag.
        check(cudaMemsetAsync(flag, 0, sizeof(*flag), nullptr));
        verify(reinterpret_cast<const uint64_t*>(flag), sizeof(*flag), first);
        check(cudaStreamSynchronize(nullptr));
        if (!error) break;
    }
    check(cudaFree(base));
    return error;
}
"""


def _bind(fn, *types):
    fn.argtypes, fn.restype = list(types), ct.c_int
    return fn


def _call(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} failed with CUDA status {rc}")


@cache
def _bundle(arch):
    """Cache only compiled entry points. All data belongs to one context."""
    lib = compile_cuda_library(emit_certification_bundle(arch) + _MEMORY, arch)
    ptr, size = ct.c_void_p, ct.c_size_t
    _bind(lib.cert_allocate, ct.POINTER(ptr), size)
    _bind(lib.cert_copy, ptr, ptr, size, ct.c_int)
    _bind(lib.cert_release, ptr, size)
    _bind(lib.selkie_cert_verify_zero_u64, ptr, ptr, size, ptr)
    return lib


@contextmanager
def device_arrays(arch, arrays):
    """Upload writable contiguous arrays, copy back on exit, then verify erasure.

    All users must launch on the default stream and keep the host buffers
    unchanged while the context is active. Device pointers expire on exit.
    """
    arrays = tuple(arrays)
    offsets = []
    size = 0
    for a in arrays:
        if (not isinstance(a, np.ndarray) or a.dtype.hasobject or not a.flags.writeable
                or not (a.flags.c_contiguous or a.flags.f_contiguous)):
            raise ValueError("expected writable contiguous NumPy buffers without objects")
        offsets.append(size)
        size += (max(1, a.nbytes) + 255) & ~255
    if not arrays:
        yield []
        return
    if size + 4 >= 1 << (8 * ct.sizeof(ct.c_size_t)):
        raise OverflowError("CUDA allocation size overflow")
    lib = _bundle(arch)
    base = ct.c_void_p()
    try:
        _call(lib.cert_allocate, ct.byref(base), size)
        if not base.value:
            raise RuntimeError("CUDA returned a null allocation")
        buffers = [(ct.c_void_p(base.value + off), a.ctypes.data_as(ct.c_void_p), a.nbytes)
                   for off, a in zip(offsets, arrays, strict=True)]
        for args in buffers:
            _call(lib.cert_copy, *args, 1)
        try:
            yield [ct.c_void_p(p.value) for p, _, _ in buffers]
        finally:
            for args in buffers:
                _call(lib.cert_copy, *args, 0)
    finally:
        if base.value:
            _call(lib.cert_release, base, size)


def _run(arch, name, arrays, *dims):
    fn = getattr(_bundle(arch), "selkie_cert_" + name)
    _bind(fn, *([ct.c_void_p] * len(arrays)), *([ct.c_int] * len(dims)), ct.c_void_p)
    with device_arrays(arch, arrays) as pointers:
        _call(fn, *pointers, *dims, None)


def _compare(name, actual, expected, *, atol=2e-5, rtol=2e-5):
    """Return a finite maximum absolute error. Discrete results must match."""
    if actual.shape != expected.shape or not actual.size:
        raise ValueError(f"invalid {name} result shape")
    if actual.dtype.kind != "f":
        np.testing.assert_array_equal(actual, expected, err_msg=name)
        return 0
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise FloatingPointError(f"nonfinite {name} result")
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=name)
    return float(np.max(np.abs(actual.astype(np.float64) - expected)))


def _output(shape):
    return np.full(shape, np.nan, np.float32)


def _roundtrip(arch):
    codes = np.arange(256, dtype=np.uint8)
    decoded, encoded = _output(codes.shape), np.zeros_like(codes)
    ref = swar_e4m3fn_unpack(codes)
    _run(arch, "e4m3fn_roundtrip", [codes, decoded, encoded], codes.size)
    _compare("re-encoded bytes", encoded, swar_e4m3fn_pack(ref))
    _compare("NaN codes", np.isnan(decoded), np.isnan(ref))
    _compare("signs", np.signbit(decoded), np.signbit(ref))
    finite = np.isfinite(ref)
    return _compare("decoded values", decoded[finite], ref[finite])


def _tree_parity(arch, rng):
    delta = 0.0
    for dk in (64, 128):
        batch, m, hk, hv, dv = 2, 5, 2, 4, 7
        parents = np.array([[-1, 0, 0, 1, 2], [-1, 0, 1, 0, -2]], np.int32)
        active = np.array([5, 4], np.int32)
        path = np.array([[0, 2, 4, -1, -1], [0, 1, -1, -1, -1]], np.int32)
        paths = [row[row >= 0] for row in path]
        shapes = [(batch, hv, dv, dk), (batch, m, hk, dk), (batch, m, hk, dk),
                  (batch, m, hv, dv), (batch, m, hv), (batch, m, hv), (hv,), (hv,)]
        inputs = [rng.standard_normal(shape, dtype=np.float32) for shape in shapes]
        state = inputs[0].astype(np.float64)
        y, journal = ref_gated_deltanet_verify_journal(
            state, *inputs[1:], parents=parents, active_m=active)
        refs = dict(y=y, keys=journal["k_hat"], updates=journal["u"], gamma=journal["gamma"],
                    committed=ref_gated_deltanet_commit_journal(state, journal, paths))
        outputs = [_output(ref.shape) for ref in refs.values()]
        _run(arch, "deltanet_verify_commit", [*inputs, parents, active, path, *outputs],
             batch, m, hk, hv, dk, dv)
        delta = max(delta, max(_compare(f"deltanet dk={dk} {key}", out, refs[key])
                               for key, out in zip(refs, outputs, strict=True)))
        _compare("immutable DeltaNet state", inputs[0], state)

    return delta


def _flash(arch, rng):
    worst = 0.0
    for batch, length, h, kv, d, splits in ((2, 11, 4, 2, 133, 3), (2, 37, 8, 2, 128, 4)):
        q = rng.standard_normal((batch, h, d), dtype=np.float32)
        k, v = [swar_e4m3fn_pack(rng.normal(size=(batch, length, kv, d)) * scale)
                for scale in (16, 32)]
        keys, values = [swar_e4m3fn_unpack(x).astype(np.float64).repeat(h // kv, axis=2) / scale
                        for x, scale in ((k, 16), (v, 32))]
        scores = np.einsum("bhd,blhd->bhl", q, keys) / np.sqrt(d)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        ref = np.einsum("bhl,blhd->bhd", probs, values)
        scratch, out = _output((batch, h, splits, d + 2)), _output(q.shape)
        _run(arch, "flash_decode", [q, k, v, scratch, out], batch, length, h, kv, d, splits)
        worst = max(worst, _compare(f"flash decode d={d}", out, ref))
    return worst


def _verify_zero(arch):
    data = np.zeros((3, 2055), np.uint8)
    data[1, 2047] = 128
    data[2, -1] = 1
    expected = data.any(axis=1).astype(np.uint32)
    flags = np.full(3, 99, np.uint32)
    verify = _bundle(arch).selkie_cert_verify_zero_u64
    with device_arrays(arch, [*data, *np.split(flags, 3)]) as ptrs:
        for buf, flag in zip(ptrs[:3], ptrs[3:], strict=True):
            _call(verify, buf, flag, data.shape[1], None)
    return _compare("zero verification", flags, expected)


def bundle_parity(arch: str) -> dict:
    """Run every certification ABI and report maximum errors by entry point."""
    rng = np.random.default_rng(712)
    metrics = {"e4m3fn_roundtrip": _roundtrip(arch)}
    x = rng.standard_normal((5, 128), dtype=np.float32)
    out, ref = _output(x.shape), fwht128_sign(x)
    _run(arch, "rotate128", [x, out], len(x))
    metrics["rotate128"] = _compare("rotate128", out, ref)

    w8_err = 0
    for m, n, k in ((19, 13, 67), (67, 131, 128)):
        a, b = [rng.integers(-128, 128, (rows, k), dtype=np.int8) for rows in (m, n)]
        acc = np.full((m, n), np.iinfo(np.int32).min, np.int32)
        ref = a.astype(np.int32) @ b.astype(np.int32).T
        _run(arch, "w8a8_mma_int32", [a, b, acc], m, n, k)
        w8_err = max(w8_err, _compare(f"integer MMA {m}x{n}x{k}", acc, ref))
    metrics["w8a8_mma_int32"] = w8_err

    q4_err = 0.0
    for m, n, k in ((1, 7, 320), (3, 7, 320), (9, 11, 256)):
        x = rng.standard_normal((m, k), dtype=np.float32)
        codes = rng.integers(0, 16, (n, k), dtype=np.uint32)
        shifts = 4 * np.arange(8, dtype=np.uint32)
        words = np.bitwise_or.reduce(codes.reshape(n, -1, 8) << shifts, axis=-1)
        scales = rng.uniform(.01, .1, (n, k // 64)).astype(np.float16)
        biases = rng.uniform(-.8, .2, scales.shape).astype(np.float16)
        weights = codes * scales.astype(np.float64).repeat(64, axis=1) + biases.repeat(64, axis=1)
        out, ref = _output((m, n)), x @ weights.T
        _run(arch, "q4_g64_linear", [x, words, scales, biases, out], m, n, k)
        q4_err = max(q4_err, _compare(f"Q4 linear m={m}", out, ref))
    metrics["q4_g64_linear"] = q4_err
    metrics["deltanet_verify_commit"] = _tree_parity(arch, rng)
    metrics["flash_decode"] = _flash(arch, rng)
    metrics["verify_zero_u64"] = _verify_zero(arch)
    return metrics


_TRAIN = r"""
extern "C" int cert_train(const Input* x, const Input* w, const Input* dy,
        float* y, float* dx, float* dw, float* master, __nv_bfloat16* live,
        float* m, float* v, int M, int N, int K, float sx, float sw, float sdy,
        int step, float lr, float wd, float b1, float b2, float eps) {
    auto grid = [](int rows, int cols) {
        return dim3((cols+TN-1)/TN, (rows+TM-1)/TM);
    };
    selkie::Submission submit{nullptr, 0, false, "0", nullptr};
    cudaError_t rc = submit.launch(grid(M,N), selkie_train_fwd, x, w, y, M,N,K, sx,sw);
    if (rc) return rc;
    rc = submit.launch(grid(M,K), selkie_train_dx, dy, w, dx, M,N,K, sdy,sw, 0);
    if (rc) return rc;
    rc = submit.launch(grid(N,K), selkie_train_dw, dy, x, dw, M,N,K, sdy,sx, 0);
    if (rc) return rc;
    // The second visit consumes the first dW. Submission enables programmatic
    // serialization for this edge when the supplied plan was emitted with PDL.
    submit.dependent = true;
    rc = submit.launch(grid(N,K), selkie_train_dw, dy, x, dw, M,N,K, sdy,sx, 1);
    if (rc) return rc;
    submit.dependent = false;
    size_t count = size_t(N)*K;
    return submit.launch(dim3((count+THREADS-1)/THREADS), selkie_train_adamw_step,
                         master, live, static_cast<const float*>(dw), m, v, count,
                         step, lr, wd, b1, b2, eps);
}
"""


def _operand(rng, shape, codec, scale):
    values = rng.normal(0, .25, shape).astype(np.float32)
    if codec == "fp8":
        raw = swar_e4m3fn_pack(values / scale)
        decoded = swar_e4m3fn_unpack(raw)
    else:
        decoded = bf16_fence_np(values)
        raw = (decoded.view(np.uint32) >> 16).astype(np.uint16)
    return raw, decoded.astype(np.float64) * scale


def training_parity(arch: str, codec: str, source: str) -> dict:
    """Check projection, both adjoints, repeated dW and a stateful AdamW step."""
    if (codec not in ("bf16", "fp8") or not arch_supports_bf16(arch)
            or (codec == "fp8" and not arch_supports_fp8(arch))):
        raise ValueError(f"unsupported training target {arch} {codec}")
    if not source.startswith(f"// CUDA C++17 {arch} {codec}:"):
        raise ValueError("training source does not match the requested target and codec")
    lib = compile_cuda_library(source + _TRAIN, arch)
    launch = _bind(lib.cert_train, *([ct.c_void_p] * 10), *([ct.c_int] * 3),
                   *([ct.c_float] * 3), ct.c_int, *([ct.c_float] * 5))

    rng = np.random.default_rng(713)
    sx, sw, sdy = (.125, .0625, .25) if codec == "fp8" else (1., 1., 1.)
    # Ada/Hopper FP8 m16n8k32.f32.e4m3.e4m3.f32 tensor cores accumulate products
    # internally with a 14-bit significand (FP22, ~2^-13 ULP per K-tile; verified
    # bit-exact against cuBLASLt torch._scaled_mm), whereas BF16 uses full FP32.
    gemm_tol = dict(atol=2e-3, rtol=2e-3) if codec == "fp8" else {}
    opt_tol = dict(atol=5e-4, rtol=2e-3) if codec == "fp8" else {}
    worst = {k: 0.0 for k in ("forward", "dx", "dw", "adamw", "adamw_m", "adamw_v", "adamw_live")}
    # Exercise both unaligned scalar fallback (67x131x37) and aligned cp.async fast path (128x128x128).
    for rows, cols, width in ((67, 131, 37), (128, 128, 128)):
        x, x_ref = _operand(rng, (rows, width), codec, sx)
        w, w_ref = _operand(rng, (cols, width), codec, sw)
        dy, dy_ref = _operand(rng, (rows, cols), codec, sdy)
        y, dx, dw = _output(dy.shape), _output(x.shape), _output(w.shape)
        y_ref = x_ref @ w_ref.T
        dx_ref = dy_ref @ w_ref
        dw_ref = 2 * (dy_ref.T @ x_ref)

        step, lr, wd, b1, b2, eps = 3, .01, .1, .9, .99, 1e-6
        master = w_ref.astype(np.float32)
        live = np.zeros(w.shape, np.uint16)
        m = rng.normal(0, .1, w.shape).astype(np.float32)
        v = rng.uniform(.01, .2, w.shape).astype(np.float32)
        m_ref = b1 * m.astype(np.float64) + (1 - b1) * dw_ref
        v_ref = b2 * v.astype(np.float64) + (1 - b2) * dw_ref**2
        direction = (m_ref / (1 - b1**(step+1))) / (np.sqrt(v_ref / (1 - b2**(step+1))) + eps)
        master_ref = w_ref * (1 - lr * wd) - lr * direction
        with device_arrays(arch, [x, w, dy, y, dx, dw, master, live, m, v]) as pointers:
            _call(launch, *pointers, rows, cols, width, sx, sw, sdy, step, lr, wd, b1, b2, eps)
        live_fp32 = (live.astype(np.uint32) << 16).view(np.float32)
        errs = {
            "forward": _compare(f"forward {rows}x{cols}x{width}", y, y_ref, **gemm_tol),
            "dx": _compare(f"input gradient {rows}x{cols}x{width}", dx, dx_ref, **gemm_tol),
            "dw": _compare(f"accumulated weight gradient {rows}x{cols}x{width}", dw, dw_ref, **gemm_tol),
            "adamw": _compare("AdamW master", master, master_ref),
            "adamw_m": _compare("AdamW momentum", m, m_ref, **opt_tol),
            "adamw_v": _compare("AdamW variance", v, v_ref, **opt_tol),
            "adamw_live": _compare("AdamW BF16", live_fp32, bf16_fence_np(master_ref), rtol=.008),
        }
        for key, val in errs.items():
            worst[key] = max(worst[key], val)
    return worst
