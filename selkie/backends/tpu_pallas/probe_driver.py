"""JAX/Mosaic single-chip probes. CPU verification uses fixed projected times."""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import sys
from statistics import median
from time import monotonic_ns, perf_counter_ns

import numpy as np

from selkie.target import DeviceKey, ProbeMeasurement, TargetProfile, TPU_HARDWARE_PROFILES

from . import _require_platform

MIB = 1 << 20
_IDENTITY = ("device_kind", "num_devices", "TPU_ACCELERATOR_TYPE", "jaxlib_version", "libtpu_version")
_RECEIPT = Path(os.environ.get("SELKIE_TPU_RECEIPT", "/dev/shm/selkie_tpu_probe/summary.json"))
_RATE_GROUPS = {
    "hbm": ("hbm_read_gbs", "hbm_write_gbs", "hbm_rw_gbs", "dispatch_overhead_us"),
    "vmem": ("vmem_bw_gbs",),
    "mxu": ("mxu_bf16_tflops", "mxu_i8_tops"),
    "dma_overlap": ("dma_overlap_eff",),
}


def _key(profile, target, *, synthetic=False, receipt=False):
    identity = tuple(target.get(k) for k in _IDENTITY)
    uuid = sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
    return replace(profile.key, device_uuid=uuid, backend="synthetic" if synthetic else "tpu_pallas",
                   os_build="fixture" if synthetic else "stage1" if receipt else platform.release(),
                   driver=target.get("libtpu_version") or "unknown", runtime=target["jax_version"],
                   sdk=target["jaxlib_version"], flags=("stage1",) if receipt else ())


def _device_arch(kind):
    kind = kind.lower()
    for version in ("v6", "v5"):
        if version + "e" in kind or version + " lite" in kind:
            return version + "e"
    return None


def _profile_for(target, synthetic=False):
    arch = _device_arch(target["device_kind"])
    if (not arch or target["platform"] != ("synthetic" if synthetic else "tpu")
            or type(target["num_devices"]) is not int
            or target["num_devices"] != 1):
        raise ValueError("expected a single-chip v6e or v5e TPU")
    profile = TPU_HARDWARE_PROFILES[f"tpu_{arch}_1"]
    if target.get("mxu_dim", profile.tpu.mxu_dim) != profile.tpu.mxu_dim:
        raise ValueError("inconsistent MXU dimension")
    return profile


def _checked(name, x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError(f"invalid rate {name}")
    if name == "dma_overlap_eff":
        return min(1., max(0., x))
    if x <= 0:
        raise ValueError(f"nonpositive rate {name}")
    return x


def _measured(profile, key, rates, drain, small=()):
    # Preserve the Stage-1 FP32 FMA proxy. Do not inherit synthetic link rates.
    vmem = rates["vmem_bw_gbs"]
    f32 = vmem / 4000
    d = profile.tpu.mxu_dim
    matrices = []
    for kind, unit in (("bf16", "bf16_tflops"), ("s8", "i8_tops")):
        rate = rates["mxu_" + unit]
        resident = rates.get("pallas_" + unit, rate)
        matrices += [(f"{kind}_issued_{d}x{d}x{d}", resident),
                     (f"{kind}_issued_4096x4096x4096", rate)]
    caps = replace(profile.tpu, vmem_gbs=vmem, dma_overlap_eff=_checked(
        "dma_overlap_eff", rates["dma_overlap_eff"]), small_m_rates=small,
        h2d_gbs=None, d2h_gbs=None, h2d_latency_us=None, d2h_latency_us=None,
        vpu_tops=(("f32", f32), ("fp32", f32)))
    return replace(profile, key=key, dram_read_gbs=rates["hbm_read_gbs"],
                   dram_write_gbs=rates["hbm_write_gbs"], dram_rw_gbs=rates["hbm_rw_gbs"],
                   issue_us=rates["dispatch_overhead_us"], serial_drain_us=drain,
                   alu_f32_tops=f32, bw_coh_1tg_gbs=vmem, matrix_tops=tuple(matrices) + small,
                   tpu=caps)


def stage1_receipt_exists(path=_RECEIPT):
    """Whether a complete, valid live calibration receipt is available."""
    try:
        return ingest_stage1_receipt(path).key.backend == "tpu_pallas"
    except (OSError, ValueError):
        return False


def ingest_stage1_receipt(path) -> TargetProfile:
    """Import final rates, preserving synthetic provenance and discarding old UUIDs."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        synthetic = report["synthetic"]
        mode = "synthetic" if synthetic else "live"
        if (report["verdict"] != "✓" or type(synthetic) is not bool
                or report.get("mode", mode) != mode or report.get("failure_reasons")):
            raise ValueError("expected a successful TPU receipt")
        target = report["target"]
        profile = _profile_for(target, synthetic)
        key = _key(profile, target, synthetic=synthetic, receipt=True)
        audit = report.get("pallas", {})
        if audit.get("passed", True) is not True or any(
                row["gate5"] != "pass" or row["mlir"] != "pass"
                for row in audit.get("cases", {}).values()):
            raise ValueError("failed Pallas verification")
        for family in ("dma_overlap", "ragged_moe", "gated_deltanet"):
            if report.get(family, {}).get("parity", {}).get("passed", True) is not True:
                raise ValueError("failed numerical parity")
        rates = {}
        for family, fields in _RATE_GROUPS.items():
            for name in fields:
                source = report.get(family, {})
                ceiling = report.get("ceilings", source)[name]
                rates[name] = _checked(name, ceiling)
                if name in source and _checked(name, source[name]) != rates[name]:
                    raise ValueError(f"inconsistent rate {name}")
        for name in ("pallas_bf16_tflops", "pallas_i8_tops"):
            if name in report.get("mxu", {}):
                rates[name] = _checked(name, report["mxu"][name])
        drain = report.get("hbm", {}).get("dispatch_intercept_us", rates["dispatch_overhead_us"])
        if type(drain) not in (int, float) or not math.isfinite(drain):
            raise ValueError("invalid dispatch intercept")
        return _measured(profile, key, rates, max(drain, .001))
    except (TypeError, AttributeError, KeyError) as exc:
        raise ValueError("incomplete TPU receipt") from exc


# Stage-1 kernels. Scalar loop bounds keep both slope points on one executable.
_VMEM_SIZES = (MIB // 4, MIB, 4 * MIB, 16 * MIB)
_DMA_MODES = ("serial", "double_buffered", "dma_only", "compute_only")
_TILE = (256, 256)


def _hbm_read(count, source):
    # Mix the low mantissa bits before widening. A floating-point transform
    # can let XLA hoist the conversion and stream FP32 on every pass.
    from jax import lax
    import jax.numpy as jnp
    bits = lax.bitcast_convert_type(source, jnp.uint16)

    def read(i, acc):
        values = lax.bitcast_convert_type(bits ^ i.astype(jnp.uint16), jnp.bfloat16)
        return acc + jnp.sum(values, dtype=jnp.float32)
    return lax.fori_loop(0, count[0], read, jnp.float32(0))


def _hbm_write(count, source, *, checksum=True):
    from jax import lax
    import jax.numpy as jnp
    def write(i, prev):
        # Only one word feeds back. The materialization barrier prevents
        # fusion with this gather or with the fixed final checksum.
        seed = prev[i, 0] + jnp.bfloat16(1)
        lanes = jnp.arange(source.shape[1], dtype=jnp.bfloat16) + seed
        return lax.optimization_barrier(jnp.broadcast_to(lanes, source.shape))
    result = lax.fori_loop(0, count[0], write, source)
    return jnp.sum(result, dtype=jnp.float32) if checksum else result


def _hbm_rw(count, source, *, checksum=True):
    from jax import lax
    import jax.numpy as jnp
    def update(_, x):
        return x + jnp.bfloat16(0.0625)
    result = lax.fori_loop(0, count[0], update, source)
    return jnp.sum(result, dtype=jnp.float32) if checksum else result


def _vmem_sweeps(size):
    if type(size) is not int or size <= 0:
        raise ValueError("expected a positive VMEM footprint")
    return max(1, 4096 * 4 * MIB // size)


def _vmem_limit(size):
    return (48 if size == 16 * MIB else 16) * MIB


def _vmem_case(size, *, interpret=False):
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    rows = size // (128 * 4)
    tile = (128, 128)
    chunks = rows // tile[0]

    def kernel(count, seed, out, acc):
        # Traverse the entire footprint before revisiting the first tile.
        # Tiling keeps the 16 MiB scratch out of the vector registers.
        def section(i):
            return pl.ds(i * tile[0], tile[0]), slice(None)

        def init(i, _):
            acc[section(i)] = seed[...]
        lax.fori_loop(0, chunks, init, None)

        def update(i, _):
            idx = section(i)
            acc[idx] = acc[idx] * 0.999 + 0.01

        def sweep(_, state):
            return lax.fori_loop(0, chunks, update, state)
        lax.fori_loop(0, count[0], sweep, None)

        def checksum(i, total):
            return total + acc[section(i)]
        out[...] = lax.fori_loop(0, chunks, checksum, jnp.zeros(tile, jnp.float32))

    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, scratch_shapes=(pltpu.VMEM((rows, 128), jnp.float32),))
    out = jax.ShapeDtypeStruct(tile, jnp.float32)
    call = pl.pallas_call(kernel, out_shape=out, grid_spec=spec, interpret=interpret,
                          compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_vmem_limit(size)))
    return lambda n, x: jnp.sum(call(n, x), dtype=jnp.float32)


def _matmul(a, b):
    from jax import lax
    import jax.numpy as jnp
    if a.dtype == jnp.int8:
        return lax.dot_general(
            a, b, (((1,), (0,)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.int32,
        )
    return jnp.dot(a, b, precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)


def _xla_mxu(count, a, b):
    # Alternate two dynamic lhs slices to defeat loop-invariant dot hoisting.
    from jax import lax
    import jax.numpy as jnp
    def step(i, acc):
        return acc + _matmul(a[i & 1], b)
    dtype = jnp.int32 if b.dtype == jnp.int8 else jnp.float32
    out = jnp.zeros((a.shape[1], b.shape[1]), dtype)
    return jnp.sum(lax.fori_loop(0, count[0], step, out), dtype=jnp.float32)


def _mxu_case(dtype, n, *, interpret=False):
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    accum = jnp.int32 if dtype == jnp.int8 else jnp.float32

    def kernel(count, a, b, out):
        def step(i, acc):
            return acc + _matmul(a[i & 1], b[...])
        out[...] = lax.fori_loop(0, count[0], step, jnp.zeros((n, n), accum))

    spec = pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1)
    out = jax.ShapeDtypeStruct((n, n), accum)
    call = pl.pallas_call(kernel, out_shape=out, grid_spec=spec, interpret=interpret)
    return lambda n, a, b: jnp.sum(call(n, a, b), dtype=jnp.float32)


def simulate_dma_ring_schedule(total_tiles, dma_slots):
    """Yield (event, absolute tile, slot), including the final drain waits."""
    if (type(total_tiles) is not int or total_tiles < 0 or
            type(dma_slots) is not int or dma_slots not in (1, 2, 4)):
        raise ValueError("invalid DMA ring")
    events = [("start", i, i) for i in range(min(total_tiles, dma_slots))]
    for i in range(total_tiles):
        slot = i % dma_slots
        events.extend((("wait", i, slot), ("consume", i, slot)))
        if i + dma_slots < total_tiles:
            events.append(("start", i + dma_slots, slot))
    return tuple(events)


def dma_ring_vmem_bytes(tile, dma_slots):
    if (type(tile) is not tuple or len(tile) != 2 or
            any(type(d) is not int or d <= 0 for d in tile) or
            tile[0] < 16 or tile[0] % 8 or tile[1] % 128 or
            type(dma_slots) is not int or dma_slots not in (1, 2, 4)):
        raise ValueError("invalid DMA geometry")
    return 2 * math.prod(tile) * dma_slots


def _dma_case(mode, tiles, *, interpret=False, repeats=1, dma_slots: int | None = None, tile=_TILE):
    slots = (2 if mode == "double_buffered" else 1) if dma_slots is None else dma_slots
    if dma_ring_vmem_bytes(tile, slots) >= 16*MIB or tiles < 1 or repeats < 1:
        raise ValueError("invalid DMA geometry")
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from .dma_dense import dma_ring

    out_shape = (16, 128) if mode == "dma_only" else tile

    def kernel(count, source, rhs, out, buffer, sem):
        total_steps = count[0] * tiles
        def copy(i, slot):
            return pltpu.make_async_copy(source.at[lax.rem(i, jnp.int32(tiles))], buffer.at[slot], sem.at[slot])

        def transform(x):
            for _ in range(3):
                x = _matmul(x, rhs[...]).astype(jnp.bfloat16)
            return _matmul(x, rhs[...])

        zero = np.int32(0)
        initial = jnp.zeros(out_shape, jnp.float32)
        if mode == "compute_only":
            copy(zero, zero).start()
            copy(zero, zero).wait()

            def reuse(_, state):
                # Chain the N groups of four dots to prevent hoisting, while
                # reinjecting buffer[zero] under contraction to stay O(1) finite.
                x, acc = state
                y = transform(x)
                return (y + buffer[zero]).astype(jnp.bfloat16), acc + y

            _, total = lax.fori_loop(0, total_steps, reuse, (buffer[zero], initial))
            out[...] = total
            return

        def consume(i, acc):
            slot = i & (slots - 1)
            if mode == "dma_only":
                return acc + buffer[slot, :16, :128].astype(jnp.float32)
            return acc + transform(buffer[slot])

        out[...] = dma_ring(total_steps, ((slots, copy),), consume, initial)

    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, in_specs=(pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec()),
        scratch_shapes=(pltpu.VMEM((slots, *tile), jnp.bfloat16), pltpu.SemaphoreType.DMA((slots,))))
    call = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(out_shape, jnp.float32),
                          grid_spec=spec, interpret=interpret)

    def run(src, rhs, repeat_count=repeats):
        y = call(jnp.asarray(repeat_count, jnp.int32).reshape((1,)), src, rhs)
        return y, jnp.sum(y, dtype=jnp.float32)
    return run


def _routes(m, e, k):
    # Fixed expert popularity plus token-specific jitter. Each token selects k
    # distinct experts. Larger batches extend the same prefix of assignments.
    rng = np.random.default_rng(39 + e)
    logits = rng.normal(size=e) + rng.gumbel(size=(m, e))
    ids = np.argsort(-logits, axis=1)[:, :k]
    top = np.take_along_axis(logits, ids, axis=1)
    mix = np.exp(top - top[:, :1])
    sizes = np.bincount(ids.ravel(), minlength=e).astype(np.int32)
    order = np.argsort(ids.ravel(), kind="stable").astype(np.int32)
    return sizes, order, (mix / mix.sum(axis=1, keepdims=True)).astype(np.float32), ids


def _expert_forward(grouped_dot):
    import jax
    import jax.numpy as jnp
    def forward(x, gate_up, down, sizes, order, mix):
        k = mix.shape[1]
        rows = x[order // k]
        gate, up = jnp.split(grouped_dot(rows, gate_up, sizes, preferred_element_type=jnp.float32), 2, axis=-1)
        hidden = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
        projected = grouped_dot(hidden, down, sizes, preferred_element_type=jnp.float32)
        routed = jnp.zeros_like(projected).at[order].set(projected, unique_indices=True)
        y = (routed.reshape(*mix.shape, -1) * mix[..., None]).sum(axis=1).astype(jnp.bfloat16)
        return y, y.sum(dtype=jnp.float32)
    return forward


def _dense_experts(x, gate_up, down, ids, mix):
    # Original token order and individual expert matrices, independent of
    # both the sorted row permutation and ragged group boundaries.
    import jax
    from jax import lax
    import jax.numpy as jnp
    pair = jnp.einsum("md,mkdf->mkf", x, gate_up[ids], preferred_element_type=jnp.float32)
    g, u = jnp.split(pair, 2, axis=-1)
    hidden = (jax.nn.silu(g) * u).astype(jnp.bfloat16)
    projected = jnp.einsum("mkf,mkfd->mkd", hidden, down[ids], preferred_element_type=jnp.float32)
    return jnp.einsum("mkd,mk->md", projected, mix, precision=lax.Precision.HIGHEST).astype(jnp.bfloat16)


def _expert_params(e, d, f):
    # Generate the large arrays on device once per geometry, outside timing.
    import jax
    import jax.numpy as jnp
    def weights(key, shape, fan_in):
        scale = math.sqrt(3 / fan_in)
        return jax.random.uniform(key, shape, jnp.bfloat16, minval=-scale, maxval=scale)

    def init(key):
        a, b = jax.random.split(key)
        return weights(a, (e, d, 2 * f), d), weights(b, (e, f, d), f)
    return jax.jit(init)(jax.random.PRNGKey(e))


def _delta_inputs():
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(281)

    def normal(heads, width):
        return rng.standard_normal((512, 1, heads, width), dtype=np.float32)

    state = rng.standard_normal((1, 32, 128, 128), dtype=np.float32) * .05
    q, k, v = (jnp.asarray(normal(h, 128), jnp.bfloat16) for h in (16, 16, 32))
    # Include slowly decaying heads, so that errors across chunk boundaries
    # remain visible. The scan and chunked path share identical raw inputs.
    a_log = np.linspace(-1, 1, 32, dtype=np.float32)[:, None]
    bias = np.linspace(-4, -2, 32, dtype=np.float32)[:, None]
    return jax.device_put((state, a_log, bias, q, k, v, normal(32, 1), normal(32, 1)))


def _delta_features(a_log, bias, q, k, v, a, b):
    import jax
    from jax import lax
    import jax.numpy as jnp
    def normalized(x):
        x = x.astype(jnp.float32)
        x = x * lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-6)
        return jnp.repeat(x, 2, axis=-2)

    log_g = -jnp.exp(a_log) * jax.nn.softplus(a + bias)
    return normalized(q) * 128**-.5, normalized(k), v.astype(jnp.float32), log_g, jax.nn.sigmoid(b)


def _delta_step(state, features):
    import jax.numpy as jnp
    q, k, v, log_g, beta = features
    prior = state * jnp.exp(log_g)[..., None]
    delta = beta * (v - jnp.sum(prior * k[..., None, :], axis=-1))
    state = prior + delta[..., None] * k[..., None, :]
    return state, jnp.sum(state * q[..., None, :], axis=-1)


def _delta_decode(state, a_log, bias, *tokens):
    # Sixteen independent inputs with a strict recurrent state dependency.
    # Retain every output so all query projections survive optimization.
    from jax import lax
    import jax.numpy as jnp
    def body(i, carry):
        state, y = carry
        features = _delta_features(a_log, bias, *(x[i] for x in tokens))
        state, out = _delta_step(state, features)
        return state, y.at[i].set(out)

    state, y = lax.fori_loop(0, 16, body, (state, jnp.zeros_like(tokens[2], dtype=jnp.float32)))
    return y, state, y.sum()


def _delta_recurrent(state, a_log, bias, *tokens):
    from jax import lax
    state, y = lax.scan(_delta_step, state, _delta_features(a_log, bias, *tokens))
    return y, state, y.sum()


def _delta_chunked(state, a_log, bias, *tokens):
    # WY form. Solve all independent chunks together, leaving only eight
    # inter-chunk state updates on the serial path. [chunks,B,H,C,width]
    from jax import lax
    import jax.numpy as jnp
    c = 64

    def chunks(x):
        return x.reshape(-1, c, *x.shape[1:]).transpose(0, 2, 3, 1, 4)

    def mm(a, b):
        return jnp.matmul(a, b, precision=lax.Precision.HIGHEST)

    q, k, v, log_g, beta = map(chunks, _delta_features(a_log, bias, *tokens))
    prefix = jnp.cumsum(log_g, axis=-2)
    gain = jnp.exp(prefix)
    # Mask before exp so an unused inverse decay cannot overflow.
    causal = jnp.arange(c)[:, None] >= jnp.arange(c)[None, :]
    decay = jnp.exp(jnp.where(causal, prefix - prefix.mT, -jnp.inf))
    # State layout is [B, H_v, D_v, D_k]. Innovations D = U - W S^T.
    lower = jnp.tril(beta * decay * mm(k, k.mT), -1)
    rhs = beta * jnp.concatenate((v, gain * k), axis=-1)
    uw = lax.linalg.triangular_solve(lower, rhs, left_side=True, lower=True, unit_diagonal=True)
    u, w = jnp.split(uw, 2, axis=-1)
    qk = decay * mm(q, k.mT)
    end_k = k * jnp.exp(prefix[..., -1:, :] - prefix)

    def update(state, terms):
        u, w, q0, qk, end_k, end_gain = terms
        innovations = u - mm(w, state.mT)
        out = mm(q0, state.mT) + mm(qk, innovations)
        return end_gain * state + mm(innovations.mT, end_k), out

    state, y = lax.scan(update, state, (u, w, gain * q, qk, end_k, gain[..., -1:, :]))
    y = y.transpose(0, 3, 1, 2, 4).reshape(tokens[2].shape)
    return y, state, y.sum()


class _Probes:
    """Hardware-only inputs. Never retain model tensors or query history."""

    def __init__(self, profile, synthetic):
        self.profile = profile
        self.synthetic = synthetic
        self.rows = []

    def measure(self, kind, variant, shape, fn, args, *, fixture_ns=None, passes=1,
                read=0, write=0, ops=0, dispatches=1):
        # JAX has no portable TPU event timer. Use fenced completion for
        # both timing vectors and do the checksum transfer outside timing.
        import jax
        out = jax.block_until_ready(fn(*args))
        times = []
        if self.synthetic:
            times.append(round(fixture_ns))
        else:
            for _ in range(8):
                start = perf_counter_ns()
                out = jax.block_until_ready(fn(*args))
                times.append(perf_counter_ns() - start)
        total = float(out[-1] if isinstance(out, tuple) else out)
        if not math.isfinite(total):
            raise ValueError(f"nonfinite {kind} checksum")
        checksum = int(np.float64(total).view(np.uint64))
        self.rows.append(ProbeMeasurement(kind, shape, variant, len(times), dispatches, passes,
                                          read, write, ops, tuple(times), tuple(times),
                                          checksum, True, self.synthetic))
        return median(times), out

    def slope(self, kind, variant, shape, fn, args, first, *, read=0, write=0, ops=0, batch=1):
        import jax
        from jax import lax
        import jax.numpy as jnp
        def group(bound, *inputs):
            def step(i, total):
                count, _ = lax.optimization_barrier((bound, i))
                return total + fn(count, *inputs)
            return lax.fori_loop(0, batch, step, jnp.float32(0))

        run = jax.jit(group if batch > 1 else fn)
        step_p = first
        for attempt in range(6):
            times = []
            for p in (step_p, 2 * step_p):
                n = p * batch
                ns, _ = self.measure(kind, variant, shape, run, (jnp.array([p], jnp.int32), *args),
                                     passes=n, read=read*n, write=write*n, ops=ops*n)
                times.append(ns)
            delta = times[1] - times[0]
            # Ensure live slope deltas rise cleanly above host-RPC fence jitter (>=0.5 ms).
            if self.synthetic or delta >= 500_000 or attempt == 5:
                return _checked(variant, delta / (step_p * batch))
            step_p *= 4

    def ceilings(self):
        import jax
        import jax.numpy as jnp
        rates = {}
        rng = np.random.default_rng(21)
        for size in (256 * MIB, 512 * MIB):
            shape = size // 256, 128
            src = jax.device_put(rng.integers(0, 8, shape, dtype=np.int8).astype(jnp.bfloat16))
            for kind, fn in (("read", _hbm_read), ("write", _hbm_write), ("rw", _hbm_rw)):
                read = size if kind != "write" else 0
                write = size if kind != "read" else 0
                ns = self.slope("hbm", kind, shape, fn, (src,), 4, read=read, write=write)
                rates[f"hbm_{kind}_gbs"] = (read + write) / ns
        tiny = jax.jit(lambda x: x + jnp.float32(1))
        times = []
        for n in (16, 64):
            def dispatch(x):
                for _ in range(n):
                    x = tiny(x)
                return x
            ns, _ = self.measure("dispatch", "raw", (1,), dispatch, (jnp.float32(0),),
                                 dispatches=n)
            times.append(ns)
        issue = rates["dispatch_overhead_us"] = _checked("dispatch", (times[1]-times[0])/48000)
        drain = max(.001, times[0]/1000 - 16*issue)
        d = self.profile.tpu.mxu_dim
        sizes = _VMEM_SIZES if d == 256 else _VMEM_SIZES[:-1]
        bandwidth = []
        for size in sizes:
            # Keep sweeps inside one Pallas launch so delta is multi-ms above fence jitter.
            sweeps = _vmem_sweeps(size)
            ns = self.slope("vmem", "fma", (size,), _vmem_case(size),
                            (jnp.ones((128, 128), jnp.float32),), sweeps,
                            read=size, write=size, batch=1)
            bandwidth.append(2 * size / ns)
        rates["vmem_bw_gbs"] = max(bandwidth)
        small = []
        for tag, dtype, unit in (("bf16", jnp.bfloat16, "bf16_tflops"), ("s8", jnp.int8, "i8_tops")):
            for m, n in ((4096, 4096), (d, d), *((m, 2048) for m in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256))):
                lhs = rng.integers(-4, 5, (2, m, n), dtype=np.int8).astype(dtype)
                rhs = rng.integers(-4, 5, (n, n), dtype=np.int8).astype(dtype)
                resident = n == d
                fn = _mxu_case(dtype, d) if resident else _xla_mxu
                ops = 2 * m * n**2
                if resident:
                    first = 65536 if d == 128 else 8192
                elif n == 4096:
                    first = 8
                else:
                    first = 512 if m <= 32 else 128
                ns = self.slope("mxu", tag, (m, n, n), fn, jax.device_put((lhs, rhs)),
                                first, ops=ops, batch=1)
                rate = ops / (1000 * ns)
                if m == n:
                    rates[("pallas_" if resident else "mxu_") + unit] = rate
                else:
                    small.append((f"{tag}_useful_m{m}_n{n}_k{n}", rate))
        return rates, drain, tuple(small)

    def fixtures(self):
        import jax
        import jax.numpy as jnp
        p = self.profile
        src = jnp.full((128, 128), 2, jnp.bfloat16)
        count = jnp.array([4], jnp.int32)
        for label, fn, rate in (("read", _hbm_read, p.dram_read_gbs),
                                ("write", _hbm_write, p.dram_write_gbs),
                                ("rw", _hbm_rw, p.dram_rw_gbs)):
            size = 4 * src.nbytes
            read = size if label != "write" else 0
            write = size if label != "read" else 0
            self.measure("hbm", label, src.shape, jax.jit(fn), (count, src), passes=4,
                         fixture_ns=(read+write)/rate, read=read, write=write)
        size = MIB//4
        _, value = self.measure("vmem", "fma", (size,), jax.jit(_vmem_case(size, interpret=True)),
                                (count, src.astype(jnp.float32)), passes=4, read=4*size, write=4*size,
                                fixture_ns=8*size/p.tpu.vmem_gbs)
        np.testing.assert_allclose(value, (10 - 8 * .999**4) * size/4, rtol=1e-4)
        n = p.tpu.mxu_dim
        for tag, dtype in (("bf16", jnp.bfloat16), ("s8", jnp.int8)):
            args = count, jnp.ones((2, n, n), dtype), jnp.ones((n, n), dtype)
            ops = 8*n**3
            rate = p.matrix_rate(f"{tag}_issued_{n}x{n}x{n}")
            _, value = self.measure("mxu", tag, (n, n, n), jax.jit(_mxu_case(dtype, n, interpret=True)),
                                    args, passes=4, ops=ops, fixture_ns=ops/(1000*rate))
            np.testing.assert_allclose(value, 4*n**3, rtol=1e-5)

    def dma(self):
        import jax
        import jax.numpy as jnp
        rng = np.random.default_rng(23)
        tile_counts = (16, 32) if self.synthetic else (512, 1024)
        repeats = 1 if self.synthetic else 4
        max_tiles = tile_counts[-1]
        src = jax.device_put(rng.standard_normal((max_tiles, *_TILE), dtype=np.float32).astype(jnp.bfloat16))
        rhs = jax.device_put((rng.standard_normal(_TILE, dtype=np.float32)/32).astype(jnp.bfloat16))
        times = []
        for tiles in tile_counts:
            sample = []
            outputs = []
            for mode, latency in zip(_DMA_MODES, (48000, 33000, 20000, 28000)):
                fn = jax.jit(_dma_case(mode, tiles, interpret=self.synthetic, repeats=repeats))
                n = 1 if mode == "compute_only" else tiles
                ns, (y, _) = self.measure(
                    "dma_overlap", mode, (tiles, *_TILE), fn,
                    (src[:n], rhs), fixture_ns=latency*tiles/32, read=n*repeats*rhs.nbytes,
                    ops=0 if mode == "dma_only" else 8*tiles*repeats*256**3)
                sample.append(ns)
                outputs.append(y)
            np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-3, rtol=1e-4)
            times.append(sample)
        serial, buffered, dma, compute = (
            _checked("DMA slope", hi-lo) for lo, hi in zip(*times))
        return _checked("dma_overlap_eff", (serial-buffered)/min(dma, compute))

    def moe(self):
        import jax
        from jax import lax
        import jax.numpy as jnp
        ragged = jax.jit(_expert_forward(lax.ragged_dot))
        for e, f, fixtures in ((128, 768, (.12, .32, .50, 1.36)), (256, 512, (.10, .27, .44, 1.65))):
            d, k = 2048, 8
            dp, fp = (d//16, f//16) if self.synthetic else (d, f)
            weights = _expert_params(e, dp, fp)
            x = np.random.default_rng(75).standard_normal((64, dp), dtype=np.float32)
            for m, ms in zip((1, 4, 8, 64), fixtures):
                if self.synthetic and m != 4:
                    continue
                sizes, order, mix, ids = _routes(m, e, k)
                args = jnp.asarray(x[:m], jnp.bfloat16), *weights, *jax.device_put((sizes, order, mix))
                active = int(np.count_nonzero(sizes))
                _, (y, _) = self.measure("ragged_moe", "ragged_dot", (e, m, k, d, f),
                                         ragged, args, fixture_ns=ms*1e6, ops=6*m*k*d*f,
                                         read=2*(3*active*d*f + m*d), write=2*m*d)
                if m == 4:
                    ref = jax.jit(_dense_experts)(args[0], *weights, jnp.asarray(ids, jnp.int32), args[-1])
                    np.testing.assert_allclose(y.astype(jnp.float32), ref.astype(jnp.float32), rtol=.02, atol=.02)

    def delta(self):
        import jax
        state, a_log, bias, *tokens = _delta_inputs()
        outputs = []
        for label, s, fn, ms in (("decode", 1, _delta_decode, .013),
                                 ("verify", 4, _delta_recurrent, .049),
                                 ("recurrent", 512, _delta_recurrent, 5.85),
                                 ("chunked", 512, _delta_chunked, .91)):
            rounds = 16 if s == 1 else 1
            args = state, a_log, bias, *(x[:s*rounds] for x in tokens)
            _, (y, final, _) = self.measure("gated_deltanet", label, (s, 32, 128, 128),
                                             jax.jit(fn), args, fixture_ns=ms*1e6*rounds,
                                             passes=rounds, read=state.nbytes, write=state.nbytes)
            if s == 512:
                outputs.append((y, final))
        for got, ref in zip(*outputs):
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def available():
    if sys.platform == "win32":
        return False
    try:
        import jax
        return jax.default_backend() == "tpu"
    except (ImportError, RuntimeError, OSError):
        return False


class TpuProbeDriver:
    """Explicit synthetic mode runs numerical checks on CPU. Live mode requires TPU."""

    def __init__(self, *, synthetic=False, sku=None):
        _require_platform()
        import jax
        import jaxlib
        self.synthetic = synthetic
        if synthetic:
            self.device = jax.devices("cpu")[0]
            profile = TPU_HARDWARE_PROFILES[sku or "tpu_v6e_1"]
            kind, count = f"synthetic TPU {profile.key.arch}", profile.tpu.chips
        else:
            devices = jax.devices()
            self.device = devices[0]
            if self.device.platform != "tpu":
                raise RuntimeError("a live TPU is required for TPU calibration")
            kind, count = self.device.device_kind, len(devices)
        try:
            driver = version("libtpu")
        except PackageNotFoundError:
            driver = "unavailable"
        target = dict(device_kind=kind, num_devices=count, platform=self.device.platform,
                      TPU_ACCELERATOR_TYPE=os.getenv("TPU_ACCELERATOR_TYPE"),
                      jaxlib_version=jaxlib.__version__, jax_version=jax.__version__,
                      libtpu_version=driver)
        if not synthetic:
            profile = _profile_for(target)
            if sku and sku != profile.key.sku:
                raise ValueError("TPU model mismatch")
        self._template = replace(profile, key=_key(profile, target, synthetic=synthetic))

    def device_key(self) -> DeviceKey:
        return self._template.key

    def probe(self) -> tuple[TargetProfile, tuple[ProbeMeasurement, ...]]:
        import jax
        probes = _Probes(self._template, self.synthetic)
        with jax.default_device(self.device):
            if self.synthetic:
                probes.fixtures()
                profile = self._template
            else:
                rates, drain, small = probes.ceilings()
            efficiency = probes.dma()
            probes.moe()
            probes.delta()
            if not self.synthetic:
                rates["dma_overlap_eff"] = efficiency
                profile = _measured(self._template, self.device_key(), rates, drain, small)
        return profile, tuple(probes.rows)


# One 128 MiB pass per count. Deltas cover >=1 GiB or >=1 TFLOP.
_STREAM_BYTES = 128 * MIB
_STREAM_POINTS = (8, 24, 16)  # two slope points (>=1.5ms delta) and midpoint holdout
_FAST_POINTS = {"dma2": (8, 16), "dma4": (8, 16),
                "read": _STREAM_POINTS, "write": _STREAM_POINTS, "rw": _STREAM_POINTS,
                "bf16": (32768, 65536), "int8": (32768, 65536),
                "dispatch": (64, 256, 128), "step": (1,)}


class ProbeWipeError(RuntimeError):
    """The calibration backend must be retired after a failed device scrub."""


class _LiveCalibration:
    """Compile a single fixed signature for each microkernel, outside the timing loop."""

    def __init__(self, dma_tile=_TILE):
        self.dma_tile = dma_tile
        self.quarantined = False
        self.wipe_ok = False

    def __enter__(self):
        if self.quarantined:
            raise ProbeWipeError("TPU calibration quarantined after wipe failure")
        import jax
        from .wipe import TpuEpisodeWiper, wipe_jax_buffers

        if jax.default_backend() != "tpu" or _device_arch(jax.devices()[0].device_kind) != "v6e":
            raise RuntimeError("TPU v6e required")
        self.owner = TpuEpisodeWiper()
        self.wipe_outputs = wipe_jax_buffers
        self.wipe_ok = False
        self.owner.__enter__()
        return self

    def __exit__(self, *exc):
        try:
            self.owner.__exit__(*exc)
        except Exception as error:
            self.quarantined = True
            raise ProbeWipeError("TPU calibration wipe failed") from error
        self.wipe_ok = not self.quarantined and self.owner.last_wipe_receipt["passed"]

    def _measure(self, fn, args, *, calls, fence, reduce_sum):
        # Retain at most one invocation, including every scalar in a dispatch
        # chain. The checksum and verified donation of all results are untimed.
        outputs = []
        try:
            start = perf_counter_ns()
            outputs.append(fn(*args))
            for _ in range(1, calls):
                outputs.append(fn(outputs[-1]))
            out = outputs[-1]
            fence(out)
            elapsed = perf_counter_ns() - start
            if reduce_sum is None:
                value = float(out)
            else:
                sums = []
                for x in out if isinstance(out, tuple) else (out,):
                    outputs.append(reduce_sum(x))
                    sums.append(float(outputs[-1]))
                value = tuple(sums) if isinstance(out, tuple) else sums[0]
            return elapsed, value
        finally:
            try:
                self.wipe_outputs(outputs)
            except Exception as error:
                self.quarantined = True
                raise ProbeWipeError("TPU calibration output wipe failed") from error

    def prepare(self, name):
        import jax
        import jax.numpy as jnp

        def full(shape, value, dtype=jnp.bfloat16):
            return self.owner.own(jnp.full(shape, value, dtype))

        d = 256
        if name.startswith("dma"):
            tiles = _STREAM_BYTES // dma_ring_vmem_bytes(self.dma_tile, 1)
            run = _dma_case("dma_only", tiles, dma_slots=int(name[-1]), tile=self.dma_tile)
            rhs = full(_TILE, 1)
            inputs = [(full((tiles, *self.dma_tile), v), rhs) for v in (1, 2)]
            def kernel(count, src, rhs):
                return run(src, rhs, count)[1]
            def expected(n, v):
                return n * tiles * v * 16 * 128
        elif name in ("read", "write", "rw"):
            inputs = [(full((_STREAM_BYTES//256, 128), v),) for v in (1, 2)]
            op = _hbm_write if name == "write" else _hbm_rw
            def kernel(count, src):
                return _hbm_read(count, src) if name == "read" else op(count, src, checksum=False)
            def expected(n, v):
                if name == "read":
                    # v is a power of two. XOR with i < 128 sets its BF16 mantissa.
                    return v * (n + n*(n-1)/256) * (_STREAM_BYTES//2)
                return (v + (n + 63.5 if name == "write" else n/16)) * (_STREAM_BYTES//2)
        elif name in ("bf16", "int8"):
            dtype = jnp.int8 if name == "int8" else jnp.bfloat16
            inputs = [(full((2, d, d), -v, dtype), full(_TILE, 1, dtype)) for v in (1, 2)]
            kernel = _mxu_case(dtype, d)
            def expected(n, v):
                return -v * n * d**3
        elif name == "dispatch":
            inputs = [(full((), v, jnp.float32),) for v in (1, 2)]
            def kernel(x):
                return x + jnp.float32(1)
            def expected(n, v):
                return v + n
        else:
            # Same four arguments and logits/KV result structure as the deployed step.
            inputs = [({"embed": full(_TILE, v), "head": full(_TILE, 1)},
                       full((), 1, jnp.int32), full((), 0, jnp.int32),
                       full((1, 2, 1, 1, 8, d), 0)) for v in (1, 2)]
            def kernel(weights, token, pos, cache):
                x = weights["embed"][token]
                return x @ weights["head"].T, cache.at[0, :, 0, 0, pos].set(x)
            def expected(n, v):
                return v*d*d, 2*v*d

        counts = {n: full((1,), n, jnp.int32) for n in _FAST_POINTS[name]}
        jax.block_until_ready((inputs, counts))
        fn = jax.jit(kernel)
        def sample(n, rotation):
            args = inputs[rotation]
            if name not in ("step", "dispatch"):
                args = (counts[n], *args)
            def checksum(x):
                return jnp.sum(x, dtype=jnp.float32)
            elapsed, value = self._measure(fn, args, calls=n if name == "dispatch" else 1,
                fence=jax.block_until_ready, reduce_sum=checksum if name in ("step", "write", "rw") else None)
            return elapsed, value, expected(n, rotation+1)
        return sample


def _block_rates(points):
    """Fit the two slope points only. Keep the signed dispatch intercept separate."""
    def center(name, count):
        return median(points[name][str(count)])

    def slope(name):
        lo, hi = _FAST_POINTS[name][:2]
        delta = center(name, hi) - center(name, lo)
        if name != "dispatch" and delta <= 500_000:
            raise ValueError(f"insufficient timing delta for {name}")
        return delta / (hi-lo)

    first = _FAST_POINTS["dispatch"][0]
    issue = slope("dispatch")
    return dict(dma_read_gbs={s: _STREAM_BYTES/slope("dma"+s) for s in ("2", "4")},
                hbm_read_gbs=_STREAM_BYTES/slope("read"),
                hbm_write_gbs=_STREAM_BYTES/slope("write"), hbm_rw_gbs=2*_STREAM_BYTES/slope("rw"),
                mxu_bf16_tflops=2*256**3/(1000*slope("bf16")),
                mxu_int8_tops=2*256**3/(1000*slope("int8")), dispatch_us=issue/1000,
                dispatch_intercept_us=(center("dispatch", first)-first*issue)/1000,
                step_overhead_us=center("step", 1)/1000)


def calibration_rates(blocks):
    """Aggregate block slopes without pooling different DMA regimes."""
    rates = [_block_rates(p) for p in blocks]
    if not rates:
        raise ValueError("missing TPU calibration blocks")
    summary = {k: median(r[k] for r in rates) for k in rates[0] if k != "dma_read_gbs"}
    summary["dma_read_gbs"] = {s: median(r["dma_read_gbs"][s] for r in rates) for s in ("2", "4")}
    summary["dma4_speedup"] = summary["dma_read_gbs"]["4"] / summary["dma_read_gbs"]["2"]
    summary["block_spread"] = {}
    for k in ("hbm_read_gbs", "hbm_write_gbs", "hbm_rw_gbs", "dispatch_us"):
        values = [r[k] for r in rates]
        summary["block_spread"][k] = max(values)/min(values)-1 if min(values) > 0 else None
    if summary["dispatch_us"] <= 0:
        summary["dispatch_us"] = summary["dispatch_intercept_us"] = None
    return summary


def run_tpu_calibration_probes(*, deadline_ns, clock_ns=None, driver=None, blocks=3, repeats=15,
                               dma_tile=_TILE):
    """A driver owns its buffers and returns (fenced_ns, checksum, reference) per call."""
    _require_platform()
    clock = clock_ns or monotonic_ns
    def check():
        if clock() >= deadline_ns:
            raise TimeoutError("TPU calibration deadline exceeded")

    if type(blocks) is not int or blocks < 1 or type(repeats) is not int or repeats < 5:
        raise ValueError("need positive blocks and at least five repetitions")
    check()
    if dma_ring_vmem_bytes(dma_tile, 4) >= 16*MIB or _STREAM_BYTES % dma_ring_vmem_bytes(dma_tile, 1):
        raise ValueError("DMA tile must fit VMEM and divide the streaming footprint")
    driver = _LiveCalibration(dma_tile) if driver is None else driver
    samples = []
    with driver as live:
        runs = {}
        def measure(name, n, rotation):
            check()
            ns, actual, reference = runs[name](n, rotation)
            if (not math.isfinite(ns) or ns <= 0 or not np.isfinite(actual).all()
                    or not np.allclose(actual, reference, rtol=1e-6, atol=0)):
                raise ValueError(f"invalid timing or checksum mismatch for {name}")
            return float(ns)

        for name, counts in _FAST_POINTS.items():
            check()
            runs[name] = live.prepare(name)
            measure(name, counts[0], 0)
            measure(name, counts[1] if len(counts) > 1 else counts[0], 1)
        for block in range(blocks):
            points = {}
            for name, counts in _FAST_POINTS.items():
                points[name] = {str(n): tuple(measure(name, n, (i+block) % 2) for i in range(repeats))
                                for n in counts}
            samples.append(points)
    if driver.wipe_ok is not True:
        raise ProbeWipeError("TPU calibration wipe failed")
    check()
    return dict(calibration_rates(samples), blocks=tuple(samples), dma_tile=dma_tile, wipe_ok=True, parity_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="CPU verification and projections")
    args = parser.parse_args(argv)
    profile, rows = TpuProbeDriver(synthetic=args.synthetic).probe()
    print(json.dumps(dict(verdict="✓", synthetic=args.synthetic, profile=profile.to_dict(),
                          measurements=[r.to_dict() for r in rows]), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
