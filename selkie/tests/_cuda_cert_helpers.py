"""Pure offline certification helpers extracted for self-contained CUDA tests.

Contains only shape-pricing, ULP/bit comparison, and mock-compatible device wipe
verification helpers with zero top-level accelerator SDK imports.
"""
import ctypes as ct
import math
import numpy as np

import selkie
from selkie.sim import OpSpec

WIDTH, LAYERS, HEAD_DIM, SAMPLES = 4096, 4, 128, 9
PHASES = ("dense", "attn", "moe", "full")


def matrix_dtype(arch: str) -> str:
    return "fp16" if arch == "sm75" else "bf16"


def decode_ops(m, ctx, phase, profile, *, warm_input=False):
    """Price the timed Llama-3-width (4096) layer with zero fitting from probed rates."""
    d, h = WIDTH, WIDTH // HEAD_DIM
    tile = selkie.Schedule(tile_m=16, tile_n=128, tile_k=256)
    dtype = matrix_dtype(profile.key.arch)

    def matrix(family, k, n, *, warm=True):
        mt, nt = math.ceil(m / tile.tile_m), math.ceil(n / tile.tile_n)
        x, w = 2 * m * k, 2 * n * k
        return OpSpec(family, nt * mt, x * nt + w * mt, 2 * m * n,
                      reusable_bytes=x * (nt if warm else nt - 1) + w * (mt - 1), live_bytes=x,
                      reuse_distance=2 * k * tile.tile_n,
                      M=m, N=n, K=k, matrix=dtype, schedule=tile)

    def pointwise(family, size, reads, ops):
        size_bytes = reads * size * 2
        return OpSpec(family, math.ceil(size / 256), size_bytes, 2 * size,
                      reusable_bytes=size_bytes, live_bytes=size_bytes, alu_ops=ops * size)

    if phase in ("dense", "full"):
        yield matrix("dense", d, d, warm=warm_input)
    if phase in ("attn", "full"):
        kv = 2 * h * ctx * HEAD_DIM * 2
        q = h * m * HEAD_DIM * 2
        yield OpSpec("attn", h, kv + q, q, alu_ops=4 * h * m * ctx * HEAD_DIM)
    if phase in ("moe", "full"):
        for expert in range(2):
            yield matrix("moe", d, d, warm=warm_input or phase == "full" or expert > 0)
            yield pointwise("moe", m * d, 1, 4)
            yield matrix("moe", d, d)
        yield pointwise("moe", m * d, 2, 3)


def predict(sim, m, ctx, phase):
    """Price the actual decoder topology, independent of measured durations."""
    costs = {}
    dispatches = 0
    for layer in range(LAYERS):
        for op in decode_ops(m, ctx, phase, sim.profile, warm_input=layer > 0):
            costs[op.family] = costs.get(op.family, 0.) + sim.op_cost(op).us / 1000
            dispatches += 1
    costs["overhead"] = sim.overhead_us(graphs=1, edges=dispatches - 1) / 1000
    return costs


def compare(result, name, actual, expected, *, atol=0.):
    """Use exact checks for integers and bits. ULP is diagnostic for FP32."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not expected.size:
        raise ValueError(f"incorrect shape in {name}")
    row = result[name] = dict(elements=actual.size, exact=atol == 0., atol=atol)
    if expected.dtype == np.float32:
        if actual.dtype != np.float32 or not atol:
            raise ValueError("expected FP32 with a calibrated absolute tolerance")

        def ordered(arr):
            words = arr.view(np.uint32).astype(np.int64)
            return np.where(words < 2**31, words, 2**31 - words)

        distance = np.abs(ordered(actual) - ordered(expected))
        err = np.abs(actual.astype(np.float64) - expected)
        nonfinite = ~np.isfinite(actual) | ~np.isfinite(expected)
        row.update(max_ulp=int(distance.max()), unequal=int(np.count_nonzero(distance)),
                   nonfinite=int(np.count_nonzero(nonfinite)), max_abs_err=float(err.max()))
        failures = nonfinite | (err > atol)
    else:
        failures = actual != expected
    row["mismatches"] = int(np.count_nonzero(failures))
    row["passed"] = row["mismatches"] == 0


def wipe_device(arrays, stream, owned, library, receipt):
    """Zero, fence, then check each device allocation before releasing it."""
    if not owned:
        return
    receipt.update(passed=False)
    errors = []
    for x in owned:
        try:
            x.zero_()
        except Exception as exc:
            errors.append(exc)
    try:
        stream.synchronize()
        verify = library.selkie_cert_verify_zero_u64
        verify.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p]
        verify.restype = ct.c_int
        flags = arrays.full((len(owned),), -1, device=stream.device, dtype=arrays.int32)
        try:
            for i, x in enumerate(owned):
                try:
                    if not x.is_contiguous():
                        raise ValueError("expected whole contiguous CUDA allocation")
                    code = verify(x.data_ptr(), flags.data_ptr() + i * flags.element_size(),
                                  x.nbytes, stream.cuda_stream)
                    if code:
                        raise RuntimeError(f"device verification launch failed ({code})")
                except Exception as exc:
                    errors.append(exc)
            stream.synchronize()
            dirty = int(np.bitwise_or.reduce(flags.cpu().numpy()))
            receipt["verify_zero_status"] = receipt.get("verify_zero_status", 0) | dirty
            if dirty:
                errors.append(RuntimeError("nonzero bytes after CUDA wipe"))
        finally:
            flags.zero_()
            stream.synchronize()
        if errors:
            raise errors[0]
    except Exception as exc:
        receipt["quarantined"] = True
        raise RuntimeError("CUDA buffer wipe failed, device quarantined") from exc
    receipt.update(passed=True, quarantined=False,
                   verified_tensors=receipt.get("verified_tensors", 0) + len(owned),
                   verified_bytes=receipt.get("verified_bytes", 0) + sum(x.nbytes for x in owned))
