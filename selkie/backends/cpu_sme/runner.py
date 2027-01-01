"""Synchronous CPU kernels and verified round execution.

Prepared operands and bound weights use private snapshots.
Inside open_episode, outputs and packed
panels are owned by the session and all outstanding views observe the wipe.
Outside an episode the caller owns the returned arrays and prepared panels.
"""
from contextlib import contextmanager
from enum import IntEnum
from functools import partial, wraps
from math import isfinite, prod
import os
from statistics import median
from threading import Event, RLock
from time import perf_counter_ns
from weakref import WeakSet

import numpy as np

from ...contracts import OrderPolicy, require
from ...ir import AccessMode
from ...lower.execution_plan import (
    CopyNode, FillNode, LaunchNode, RoundControlBlock, StorageClass, verify_execution_plan,
)
from ...numeric import swar_e4m3fn_unpack
from ..base import (
    BackendRunnerBase, CompiledBuckets, EpisodeBindings, RoundReceipt, RoundTicket, WipeReceipt,
)
from .build_ext import load_cpu_sme_ext
from .cost_model import execution_choice, gated_dictionary, resolve_calibration, run_panels


_QUARANTINE = Event()
_FALLBACK_LOCK = RLock()
_RUNNERS = WeakSet()
_KINDS = ("bf16", "fp32", "int8", "bf16_za16", "fp16_za16", "fp16_f32")
_STEPS = (2, 1, 4, 1, 1, 2)
_DTYPES = (np.uint16, np.float32, np.int8, np.uint16, np.float16, np.float16)


def _after_fork():
    # Rebuild synchronization owned by vanished threads, retaining any failure.
    global _FALLBACK_LOCK, _QUARANTINE
    _FALLBACK_LOCK = RLock()
    for runner in _RUNNERS:
        runner._lock = RLock()
    quarantined = _QUARANTINE.is_set()
    _QUARANTINE = Event()
    if quarantined:
        _QUARANTINE.set()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _synchronized(fn):
    @wraps(fn)
    def guarded(self, *args, **kwargs):
        with self._lock:
            if self._episode is not None:
                self._episode._require_idle()
            if self.ext is None:
                with _FALLBACK_LOCK:
                    if self.quarantined:
                        raise RuntimeError("CPU runtime quarantined")
                    return fn(self, *args, **kwargs)
            if self.quarantined:
                raise RuntimeError("CPU runtime quarantined")
            return fn(self, *args, **kwargs)
    return guarded


def rusage_delta(before, after):
    """Subtract process snapshots. The ARM timer frequency is independent of core clocks."""
    def delta(key):
        start, end = before.get(key), after.get(key)
        return end - start if start is not None and end is not None and end >= start else None

    ok = all(s.get("available", s.get("supported", False)) for s in (before, after))
    cycles, instructions, energy = (delta(k) for k in ("cycles", "instructions", "energy_nj"))
    ok = bool(ok and cycles and instructions is not None)
    hz = after.get("cntfrq_hz") or before.get("cntfrq_hz")
    ticks = delta("cntvct")
    elapsed = ticks * 1e9 / hz if hz and ticks is not None else delta("cntvct_ns")
    return dict(available=ok, supported=ok, d_wall_ns=delta("wall_ns"),
                d_cycles=cycles if ok else None, d_instructions=instructions if ok else None,
                ipc=instructions / cycles if ok else None,
                energy_mj=energy / 1e6 if ok and energy is not None else None,
                d_cntvct_ns=elapsed if ok else None, freq_ghz=hz / 1e9 if ok and hz else None)


class Contract58(IntEnum):
    ORDERED = 1
    BOUNDED = 2
    FULL_K = 3
    A8 = 4
    LOW16 = 5
    INT_EXACT = 6


def _policy(policy, idx=None):
    if idx == 2:
        if policy is None or policy is OrderPolicy.EXACT or policy == Contract58.INT_EXACT:
            return Contract58.INT_EXACT
        if isinstance(policy, str) and policy.lower() == "exact":
            return Contract58.INT_EXACT
        require(False, "invalid CPU integer contract")
    if policy is None:
        return Contract58.BOUNDED
    if isinstance(policy, OrderPolicy):
        policy = policy.value
    if isinstance(policy, str):
        policy = {"ordered": 1, "bounded": 2, "full_k": 3}.get(policy.lower())
    require(policy in (1, 2, 3), "invalid CPU floating-point contract")
    return Contract58(policy)


def _kind_index(kind, order_policy):
    idx = _KINDS.index(kind)
    if idx in (3, 4):
        require(order_policy is OrderPolicy.BOUNDED, "ZA16 requires explicit OrderPolicy.BOUNDED")
    else:
        require(_policy(order_policy, idx) != Contract58.FULL_K or idx == 0, "FULL_K requires BF16")
    return idx


# Static lookup tables contain no episode data.
_SHIFTS = np.arange(0, 32, 4, dtype=np.uint32)
_E4M3 = swar_e4m3fn_unpack(np.arange(256, dtype=np.uint8))
_E2M1 = np.array((0., .5, 1., 1.5, 2., 3., 4., 6.,
                  -0., -.5, -1., -1.5, -2., -3., -4., -6.), np.float32)
for _table in (_SHIFTS, _E4M3, _E2M1):
    _table.flags.writeable = False


class _Temps:
    """Register private destinations before NumPy writes them."""

    def __init__(self):
        self.arrays = []

    def track(self, array):
        self.arrays.append(array)
        return array

    def empty(self, shape, dtype=np.float32):
        return self.track(np.empty(shape, dtype))

    def borrow(self, value):
        x = np.asarray(value)
        # A custom __array__ provider can return a caller-owned ndarray even
        # when OWNDATA is set. Plain sequences instead get a fresh allocation.
        if x.flags.owndata and (isinstance(value, np.generic) or
                                not hasattr(value, "__array__")):
            self.track(x)
        require(not x.dtype.hasobject, "object arrays are not CPU operands")
        return x

    def array(self, value, dtype=None):
        x = self.borrow(value)
        dt = x.dtype if dtype is None else np.dtype(dtype)
        if x.flags.c_contiguous and x.flags.aligned and x.dtype == dt:
            return x
        out = self.empty(x.shape, dt)
        out[...] = x
        return out

    def matrix(self, value, kind):
        x = self.borrow(value)
        require(x.ndim == 2 and min(x.shape) > 0, "expected nonempty matrix")
        if kind == 2:
            require(x.dtype == np.int8, "expected int8 operands")
        if kind in (0, 3) and x.dtype != np.uint16:
            return self.array(x, np.float32)
        return self.array(x, _DTYPES[kind])


@contextmanager
def _temporaries():
    temps = _Temps()
    try:
        yield temps
    finally:
        for t in temps.arrays:
            if isinstance(t, np.ndarray) and t.flags.writeable:
                t.fill(0)


def _round_bf16(x, bits, nan):
    """Round a private FP32 array in place using reusable scratch."""
    raw = x.view(np.uint32)
    np.isnan(x, out=nan)
    np.right_shift(raw, 16, out=bits)
    bits &= 1
    bits += 0x7fff
    raw += bits
    raw &= 0xffff0000
    raw[nan] = 0x7fc00000


def _bf16(temps, x):
    out = temps.empty(x.shape)
    if x.dtype == np.uint16:
        np.left_shift(x, 16, dtype=np.uint32, out=out.view(np.uint32))
    else:
        out[:] = x
        _round_bf16(out, temps.empty(x.shape, np.uint32), temps.empty(x.shape, bool))
    return out


def _fma_accumulate(product, acc, total, high, low, adjust, mask):
    """NumPy reference TwoSum and round-to-odd with wipeable scratch."""
    np.add(product, acc, out=total)
    with np.errstate(invalid="ignore"):
        np.subtract(total, product, out=high)
        np.subtract(total, high, out=low)
        np.subtract(product, low, out=low)
        np.subtract(acc, high, out=high)
        low += high
        # An inexact binary64 sum can land exactly on a binary32 midpoint.
        # Nudge even sums towards the exact value before narrowing.
        np.not_equal(low, 0, out=adjust)
        np.isfinite(total, out=mask)
        adjust &= mask
        parity = high.view(np.uint64)
        np.bitwise_and(total.view(np.uint64), 1, out=parity)
        np.equal(parity, 0, out=mask)
        adjust &= mask
        np.copysign(np.inf, low, out=high)
        np.nextafter(total, high, where=adjust, out=total)
    acc[:] = total


def _numpy_gemm(temps, a, b, kind, out, *, full_k=False):
    """Use explicit destinations throughout, including inside each K tile."""
    if kind == 2:
        np.einsum("ik,kj->ij", a, b, dtype=np.int32, out=out, optimize=False)
        return
    if kind in (0, 3):
        a, b = _bf16(temps, a), _bf16(temps, b)
    acc = temps.empty(out.shape)
    product = temps.empty(out.shape, np.float64)
    if kind == 1:
        scratch = tuple(temps.empty(out.shape, dtype)
                        for dtype in (np.float64, np.float64, np.float64, bool, bool))
    elif kind == 3:
        bits, nan = temps.empty(out.shape, np.uint32), temps.empty(out.shape, bool)
    elif kind == 4:
        half = temps.empty(out.shape, np.float16)
    out.fill(0)
    tile = a.shape[1] if kind in (3, 4) or full_k else 256
    for first in range(0, a.shape[1], tile):
        acc.fill(0)
        for i in range(first, min(first + tile, a.shape[1])):
            np.multiply(a[:, i, None], b[None, i, :], dtype=np.float64, out=product)
            if kind == 1:
                _fma_accumulate(product, acc, *scratch)
                continue
            np.add(product, acc, out=acc)
            if kind == 3:
                _round_bf16(acc, bits, nan)
            elif kind == 4:
                half[:] = acc
                acc[:] = half
        out += acc


def _reference58(temps, a, b, kind, out, policy):
    if _policy(policy, kind) == Contract58.FULL_K:
        _numpy_gemm(temps, a, b, kind, out, full_k=True)
    else:
        _numpy_gemm(temps, a, b, kind, out)


def _quantize_int8(temps, x):
    """Symmetric row quantization with the reference nonfinite-row poison."""
    rows = temps.empty(x.shape)
    sx = temps.empty(len(x))
    poison = temps.empty(len(x), bool)
    factor = temps.empty(len(x))
    q = temps.empty(x.shape, np.int8)
    np.abs(x, out=rows)
    np.max(rows, axis=1, out=sx)
    np.isfinite(sx, out=poison)
    np.logical_not(poison, out=poison)
    sx[poison] = np.inf
    np.maximum(sx, np.float32(1e-8), out=sx)
    np.divide(np.float32(127), sx, out=factor)
    rows[:] = x
    rows[poison] = 0
    rows *= factor[:, None]
    np.rint(rows, out=rows)
    np.clip(rows, -127, 127, out=rows)
    q[:] = rows
    sx /= np.float32(127)
    return q, sx


def _unpack(temps, kind, words, scales, extra):
    packed = temps.empty((*words.shape, 8), np.uint32)
    np.right_shift(words[..., None], _SHIFTS, out=packed)
    packed &= 15
    codes = packed.reshape(*scales.shape, -1)
    values = temps.empty(codes.shape)
    if kind == 1:
        np.take(_E2M1, temps.array(codes, np.intp), out=values, mode="clip")
        factors = temps.empty(scales.shape)
        np.take(_E4M3, temps.array(scales, np.intp), out=factors, mode="clip")
        factors *= extra / np.float32(2688)
    else:
        values[:] = codes
        factors = scales
    values *= factors[..., None]
    if kind == 0 and extra is not None:
        values += extra[..., None]
    return values.reshape(len(words), -1)


def _sigmoid(temps, x):
    out = temps.empty(x.shape)
    np.negative(x, out=out)
    np.logaddexp(0., out, out=out)
    np.negative(out, out=out)
    np.exp(out, out=out)
    return out


def _cap(temps, x, limit):
    if not limit:
        return x
    out = temps.empty(x.shape)
    np.divide(x, limit, out=out)
    np.tanh(out, out=out)
    out *= limit
    return out


class EpisodeArena:
    """Keep the complete backing allocations, including all alignment slack."""

    def __init__(self, runner, plans):
        self.runner = runner
        self.plans = {p.bucket_m: p for p in plans}
        self.slabs = []
        self.slots = {}
        self.receipt = None
        self._fault = False
        self._rounds = {}
        self._output = None
        self._scratch = {}
        self._static_weights = {}
        self._static_panels = set()
        self._launch = None
        self._vtables = []

    def _require_idle(self):
        for resolve in self._vtables:
            cap = resolve()
            if cap is not None and not self.runner.ext.vtable_last_stats(cap)["closed"]:
                raise RuntimeError("CPU episode has a live GEMM vtable")
        self._vtables.clear()

    def _check(self, *, closing=False):
        if not closing and self.runner.quarantined:
            raise RuntimeError("CPU runtime quarantined")
        if self.runner._episode is not self or self.receipt is not None:
            raise RuntimeError("inactive CPU episode")
        if not closing:
            self._require_idle()

    @contextmanager
    def _guard(self):
        with self.runner._lock:
            if self.runner.ext is None:
                with _FALLBACK_LOCK:
                    yield
            else:
                yield

    def allocate(self, nbytes, *, alignment=64):
        with self._guard():
            self._check()
            require(type(nbytes) is int and nbytes > 0, "expected a positive allocation size")
            require(type(alignment) is int and alignment > 0 and not alignment & (alignment - 1),
                    "invalid alignment")
            alignment = max(64, alignment)
            raw = np.zeros(((nbytes + 63) & ~63) + alignment, np.uint8)
            start = -raw.ctypes.data % alignment
            self.slabs.append(raw)
            return raw[start:start + nbytes]

    def _bind(self, bindings):
        with self._guard():
            sources = dict(bindings.slots)
            plans = tuple(self.plans.values())
            slots = plans[0].slots if plans else ()
            require(len(sources) == len(bindings.slots) and sources.keys() <= set(range(len(slots))),
                    "unknown or duplicate CPU slot binding")
            for slot in slots:
                source = sources.get(slot.slot_id)
                if source is not None:
                    data = memoryview(source).cast("B")
                    require(len(data) == slot.nbytes, "binding size mismatch")
                if slot.storage is StorageClass.WEIGHT_RO:
                    require(source is not None, "missing read-only weight")
                    # Copy even read-only views, whose exporters may be mutable.
                    # DLPack keeps the allocation alive behind an opaque capsule,
                    # so the owner cannot be made writable through ndarray.base.
                    raw = np.empty(slot.nbytes + slot.align - 1, np.uint8)
                    start = -raw.ctypes.data % slot.align
                    snapshot = raw[start:start + slot.nbytes]
                    snapshot[:] = np.frombuffer(data, np.uint8)
                    value = np.from_dlpack(snapshot)
                    value.flags.writeable = False
                    self._static_weights[id(value)] = value
                else:
                    value = self.allocate(slot.nbytes, alignment=slot.align)
                    if source is not None:
                        value[:] = np.frombuffer(data, np.uint8)
                self.slots[slot.slot_id] = value

    def inject_wipe_fault_for_test(self):
        with self._guard():
            self._check()
            if not self.slabs:
                self.allocate(1)
            self._fault = True

    def submit(self, bucket_m, rcb, *, sync=True, profile=False):
        """The CPU completes even a sync=False submission before returning."""
        with self._guard():
            self._check()
            require(bucket_m in self.plans and RoundControlBlock.unpack(rcb).bucket_M == bucket_m,
                    "missing bucket or mismatched control block")
            plan = self.plans[bucket_m]
            self._output = None
            start = perf_counter_ns()
            self.slots[plan.rcb_slot][:256] = np.frombuffer(rcb, np.uint8)
            for epoch in plan.epochs:
                for op in epoch.ops:
                    if isinstance(op, FillNode):
                        self.slots[op.slot_id][op.offset:op.offset + op.nbytes].fill(op.value)
                    elif isinstance(op, CopyNode):
                        src = self.slots[op.src_slot][op.src_off:op.src_off + op.nbytes]
                        self.slots[op.dst_slot][op.dst_off:op.dst_off + op.nbytes] = src
                    else:
                        name, buffers = _launch_spec(plan, op)
                        args = [self.slots[b.slot_id][b.byte_offset:].view(dt).reshape(shape)
                                for b, dt, shape in buffers]
                        # Only internal launches reuse buffers. A direct call
                        # may have returned a view that is still in use.
                        self._launch = (bucket_m, op.op_id)
                        self._cursor = 0
                        try:
                            args[-1][:] = getattr(self.runner, name)(*args[:-1])
                        finally:
                            self._launch = None
            elapsed = (perf_counter_ns() - start) / 1e6
            ticket = RoundTicket(len(self._rounds) + 1, bucket_m, completed=True)
            self._rounds[ticket.sequence] = RoundReceipt(ticket, wall_ms=elapsed,
                                                        allocator_bytes=sum(map(len, self.slabs)))
            self._output = self.slots[plan.out_slot]
            return ticket

    def wait(self, ticket):
        with self._guard():
            self._check()
            result = self._rounds.get(ticket.sequence)
            require(result is not None and result.ticket is ticket, "foreign ticket")
            return result

    def read_output(self):
        with self._guard():
            self._check()
            require(self._output is not None, "no completed round")
            return memoryview(self._output).toreadonly()

    def export_gemm_vtable(self, a, b, *, kind="bf16", ref_out=None, engine_id="cpu",
                           workers=None, order_policy=None):
        with self._guard():
            self._check()
            return self.runner.export_gemm_vtable(
                a, b, kind=kind, ref_out=ref_out, engine_id=engine_id, workers=workers,
                order_policy=order_policy)

    def close(self):
        return self.runner.close_episode(self)


def _launch_spec(plan, op):
    """Allow only CPU primitives with documented, statically shaped arguments."""
    name = next(k.entry_name for k in plan.kernels if k.kernel_id == op.kernel_id)
    require(name in ("bf16_gemm", "fp32_gemm", "int8_gemm", "swiglu", "rmsnorm"),
            "unsupported CPU launch")
    args = sorted(op.bindings, key=lambda b: b.arg_index)
    require(len(args) == 3 or (name == "rmsnorm" and len(args) == 2), "invalid CPU arity")
    result = []
    for i, b in enumerate(args):
        slot = plan.slots[b.slot_id]
        dtype = np.dtype({"bf16": "uint16", "f32": "float32"}.get(slot.dtype, slot.dtype))
        output = i == len(args) - 1
        access = AccessMode.WRITE if output else AccessMode.READ
        allowed = (np.float32,)
        if name == "int8_gemm":
            allowed = (np.int32,) if output else (np.int8,)
        elif name == "bf16_gemm" and not output:
            allowed = (np.uint16, np.float32)
        require(b.arg_index == i and b.access is access and dtype in allowed and slot.shape and
                prod(slot.shape) * dtype.itemsize == slot.nbytes - b.byte_offset and
                b.nbytes in (0, slot.nbytes - b.byte_offset), "invalid typed CPU binding")
        result.append((b, dtype, slot.shape))
    shapes = [item[2] for item in result]
    if name.endswith("_gemm"):
        a, b, out = shapes
        require(len(a) == len(b) == 2 and a[1] == b[0] and out == (a[0], b[1])
                and (name != "int8_gemm" or a[1] < 131072), "invalid CPU matrix launch")
    else:
        require(shapes[0] == shapes[-1] and
                (shapes[1] == shapes[0] if name == "swiglu" else
                 len(args) == 2 or shapes[1] == shapes[0][-1:]), "invalid CPU vector launch")
    return name, result


def bf16_affine_to_fp32(value):
    """Expand native-endian BF16 bits exactly, including signed zero and subnormals."""
    bits = np.asarray(value)
    require(bits.dtype == np.uint16 and bits.flags.aligned and bits.flags.c_contiguous,
            "expected contiguous aligned BF16 bits")
    require(not np.any((bits & 0x7f80) == 0x7f80), "nonfinite BF16 parameter")
    words = bits.view(np.uint16).astype(np.uint32)
    words <<= 16
    return words.view(np.float32)


class CpuSmeRunner(BackendRunnerBase):
    def __init__(self, workers=None, *, fast_only=True, benchmark_full=False, calibration=None,
                 choice_policy=None, portable=False):
        require(workers is None or type(workers) is int and workers > 0, "invalid worker count")
        require(type(fast_only) is bool, "expected boolean fast_only")
        require(type(benchmark_full) is bool, "expected boolean benchmark_full")
        self.benchmark_full = benchmark_full
        self.calibration, self.choice_policy = resolve_calibration(calibration), choice_policy
        self._explicit_workers = workers
        self.last_choice = None
        self.fast_only = fast_only = fast_only and not benchmark_full
        self.workers = min(workers or 10, 12) if fast_only else workers or 0
        self._lock = RLock()
        _RUNNERS.add(self)
        self._episode = None
        try:
            self.ext = None if portable else load_cpu_sme_ext()
            if self.ext is not None and (workers or fast_only or benchmark_full):
                self.workers = self.ext.worker_count(0, workers or 0, fast_only, benchmark_full)
        except RuntimeError:
            self.ext = None

    @property
    def quarantined(self):
        if self.ext is not None and self.ext.is_quarantined():
            _QUARANTINE.set()
        return _QUARANTINE.is_set()

    def device_info(self):
        info = self.ext.device_info() if self.ext is not None else {}
        info["fast_only"] = self.fast_only
        info["configured_workers"] = self.workers
        info["quarantined"] = self.quarantined
        return info

    info = device_info

    @property
    def profile58(self):
        return self.device_info()["profile58"]

    @property
    def pool58(self):
        return self.device_info()["pool58"]

    @property
    def last58(self):
        return self.device_info()["last58"]

    @property
    def probe58(self):
        return self.device_info()["probe58"]

    @_synchronized
    def calibrate58(self):
        return self.ext.calibrate58(self.benchmark_full)["profile58"]["sync_ns"]

    @_synchronized
    def prepare58(self, op, flags, p, inputs, outputs, workers=0):
        if self.ext is None:
            raise NotImplementedError("CPU58 plans unavailable")
        if self._episode is not None:
            raise RuntimeError("prepare58 inside open_episode() is not supported; prepare plans outside episode scope")
        if self.benchmark_full:
            flags |= 64  # C58_BENCH_FULL
        if workers == 0:
            workers = self.workers
        return self.ext.prepare58(op, flags, p, inputs, outputs, workers)

    @_synchronized
    def run58(self, plan, inputs, outputs, p=None):
        if self.ext is None:
            raise NotImplementedError("CPU58 plans unavailable")
        return self.ext.run58(plan, inputs, outputs, p)

    @_synchronized
    def lut58_apply(self, kind, table, indices, count, *, backend="auto"):
        """Decode exactly count logical codes. Packed codes are low-bit first."""
        require(type(count) is int and count > 0, "invalid LUT length")
        out = self._empty((count,), np.uint8)
        return self.ext.lut58_apply(kind, table, indices, count, backend, out)

    @_synchronized
    def micro58(self, op, a, b, *, up=None, kind="bf16", variant="auto",
                inline=False, repeats=1):
        """Measure one owner's small GEMM, router, EAGLE or rank-32 SiLU LoRA.

        Inputs are [M,K], [K,N] (or [K,32] and [32,N] for LoRA). Router
        returns (scores, ids). last58 reports average ns, including any
        inline packing, scans and top-8. Explicit tile requests may fall back.
        """
        require(kind in ("bf16", "int8"), "expected BF16 or S8")
        require(op in ("gemm", "lora", "router", "eagle"), "invalid micro op")
        require((op == "lora") == (up is not None), "LoRA needs two weights")
        index = _KINDS.index(kind)
        with _temporaries() as temps:
            a, b = temps.matrix(a, index), temps.matrix(b, index)
            m, k = a.shape
            require(m <= 32 and b.shape[0] == k, "invalid micro dimensions")
            n = b.shape[1]
            if up is not None:
                up = temps.matrix(up, index)
                require(n == up.shape[0] == 32, "expected rank 32")
                n = up.shape[1]
                up = self._pack(temps, up, index, True, transient=True)
            if not inline:
                a = self._pack(temps, a, index, False, transient=True)
            b = self._pack(temps, b, index, True, transient=True)
            out = self._empty((m, n), np.int32 if index else np.float32)
            ids = self._empty((m, 8), np.int32) if op == "router" else None
            opcode = {"gemm": 1, "lora": 3, "router": 4, "eagle": 5}[op]
            self.ext.c58_micro_run(opcode, index, a, b, out, k, up, ids, variant, repeats)
            return out if ids is None else (out, ids)

    def rusage_snapshot(self) -> dict:
        """Sample process totals and the reference timer, if available."""
        if self.ext is not None:
            return self.ext.rusage_snapshot()
        return dict(available=False, supported=False, cycles=None, instructions=None, energy_nj=None,
                    cntvct=None, cntfrq_hz=None, cntvct_ns=None, freq_ghz=None, wall_ns=perf_counter_ns(), source="fallback")

    def measure_rusage(self, fn):
        """Return a synchronous call's result and its process-wide counter deltas."""
        before = self.rusage_snapshot()
        result = fn()
        return result, rusage_delta(before, self.rusage_snapshot())

    def compile_buckets(self, plans, *, mode="cpu"):
        plans = tuple(plans)
        require(mode in ("cpu", "hybrid_icb4") and plans, "expected CPU execution plans")
        for plan in plans:
            verify_execution_plan(plan)
            require(plan.slots == plans[0].slots, "incompatible CPU bucket storage")
            for epoch in plan.epochs:
                for op in epoch.ops:
                    if isinstance(op, LaunchNode):
                        _launch_spec(plan, op)
        require(len({p.bucket_m for p in plans}) == len(plans), "duplicate CPU bucket")
        return CompiledBuckets(plans, mode)

    def compile_and_verify(self, plan):
        self.compile_buckets((plan,))
        return True

    def benchmark_abba(self, incumbent, candidate, *, blocks=8):
        """Median paired milliseconds from synchronous calls or session triples."""
        require(type(blocks) is int and blocks > 0, "invalid block count")

        def measure(arm):
            if callable(arm):
                start = perf_counter_ns()
                value = arm()
                elapsed = (perf_counter_ns() - start) / 1e6
                ms = value if isinstance(value, (int, float)) else elapsed
            else:
                session, m, control = arm
                ms = session.wait(session.submit(m, control, profile=True)).wall_ms
            require(isfinite(ms) and ms >= 0, "invalid CPU timing")
            return ms

        arms, samples = (incumbent, candidate), ([], [])
        for i in range(blocks):
            outer, inner = i % 2, 1 - i % 2
            a, b, c, d = (measure(arms[j]) for j in (outer, inner, inner, outer))
            samples[outer].append((a + d) / 2)
            samples[inner].append((b + c) / 2)
        return tuple(map(median, samples))

    @contextmanager
    def open_episode(self, compiled=None, bindings=EpisodeBindings()):
        plans = () if compiled is None else self.compile_buckets(
            compiled.plans, mode=compiled.mode).plans
        with self._lock:
            if self.ext is None:
                with _FALLBACK_LOCK:
                    if self.quarantined:
                        raise RuntimeError("CPU runtime quarantined")
                    if self._episode is not None:
                        raise RuntimeError("CPU runner busy")
                    session = self._episode = EpisodeArena(self, plans)
            else:
                if self.quarantined:
                    raise RuntimeError("CPU runtime quarantined")
                if self._episode is not None:
                    raise RuntimeError("CPU runner busy")
                self.ext.open_episode()
                session = self._episode = EpisodeArena(self, plans)
        try:
            session._bind(bindings)
            yield session
        finally:
            self.close_episode(session)

    def close_episode(self, session):
        with self._lock:
            require(session.runner is self, "foreign CPU episode")
            if session.receipt is not None:
                return session.receipt
            session._check(closing=True)
            slabs = tuple(session.slabs)
            try:
                if self.ext is None:
                    with _FALLBACK_LOCK:
                        try:
                            for slab in slabs:
                                slab.fill(0)
                            if session._fault:
                                slabs[-1][-1] = 1
                            status = int(bool(sum(bool(slab.any()) for slab in slabs)))
                            if status:
                                _QUARANTINE.set()
                                for slab in slabs:
                                    slab.fill(0)
                        except BaseException:
                            # Publish failure before accepting any peer submission.
                            _QUARANTINE.set()
                            raise
                else:
                    status = 0
                    for resolve in session._vtables:
                        cap = resolve()
                        if cap is not None:
                            status |= int(not self.ext.close_vtable(cap)["clean"])
                    status |= self.ext.wipe(slabs, session._fault, self.fast_only)
                    if status:
                        _QUARANTINE.set()
                slots = next(iter(session.plans.values())).wipe_slots if session.plans else ()
                session.receipt = WipeReceipt(slots, status == 0, True, sum(map(len, slabs)),
                                              status, len(slabs), bool(status))
                return session.receipt
            except BaseException:
                _QUARANTINE.set()
                wiped = 0
                for slab in slabs:
                    try:
                        slab.fill(0)
                        wiped += len(slab)
                    except BaseException:
                        # Preserve the original failure and attempt every slab.
                        continue
                session.receipt = WipeReceipt((), False, True, wiped, 1, len(slabs), True)
                raise
            finally:
                session._output = None
                session.slots.clear()
                session.slabs.clear()
                session._rounds.clear()
                session._scratch.clear()
                session._static_weights.clear()
                session._static_panels.clear()
                session._vtables.clear()
                self._episode = None

    @staticmethod
    def reset_quarantine_for_test():
        try:
            ext = load_cpu_sme_ext()
        except RuntimeError:
            ext = None
        if ext is not None:
            ext.reset_quarantine_for_test()
        with _FALLBACK_LOCK:
            _QUARANTINE.clear()

    def inject_wipe_fault_for_test(self):
        with self._lock:
            if self._episode is None:
                raise RuntimeError("no CPU episode")
            self._episode.inject_wipe_fault_for_test()

    @contextmanager
    def decode_step(self, slot=0):
        """Reuse an episode scratch bank. Views expire at the next step in that bank."""
        with self._lock:
            session = self._episode
            require(type(slot) is int and slot in (0, 1), "invalid decode bank")
            require(session is not None and session._launch is None, "expected idle CPU episode")
            session._check()
            session._launch, session._cursor = ("decode", slot), 0
            try:
                yield session
            finally:
                session._launch = None

    def _empty(self, shape, dtype=np.float32):
        session = self._episode
        if session is None:
            return np.empty(shape, dtype)
        if session._launch is not None:
            key = (session._launch, session._cursor, shape, np.dtype(dtype))
            session._cursor += 1
            if key in session._scratch:
                return session._scratch[key]
        raw = session.allocate(prod(shape) * np.dtype(dtype).itemsize)
        view = raw.view(dtype).reshape(shape)
        if session._launch is not None:
            session._scratch[key] = view
        return view

    def _result(self, array):
        """Transfer a scratch result to caller or episode ownership."""
        out = self._empty(array.shape, array.dtype)
        out[:] = array
        return out

    def _choice(self, m, n, k, kind, *, calibration=None, choice_policy=None, workers=None,
                reuse=1, dictionary=None):
        data = self.calibration if calibration is None else resolve_calibration(calibration)
        policy = choice_policy or self.choice_policy
        if data is None and policy is None and workers is None:
            return None
        explicit = self._explicit_workers if workers is None else workers
        default = self.workers or 1
        if self.ext is not None and not explicit and not (data and data.get("worker_scaling")):
            default = self.ext.worker_count(0, 0)
        choice = execution_choice(m, n, k, kind, calibration=data, policy=policy, workers=explicit,
                                  reuse=reuse, default_workers=default, dictionary=dictionary)
        self.last_choice = choice
        return choice

    def _pack(self, temps, x, idx, transpose, *, transient=False, private=False, choice=None):
        rows, k = x.T.shape if transpose else x.shape
        step = _STEPS[idx]
        shape = ((rows + 31) // 32, (k + step - 1) // step, 32, step)
        session = None if private else self._episode
        allocate = temps.empty if transient and session is None else self._empty
        dst = allocate(shape, _DTYPES[idx])
        if self.ext is not None:
            # Only cache views of the session's immutable WEIGHT_RO snapshots.
            static = (session is not None and session._launch is not None and
                      id(x.base) in session._static_weights)
            if static and id(dst) in session._static_panels:
                return dst
            self.ext.pack(idx, x, dst, transpose, choice.workers if choice else self.workers,
                          choice.fast_only if choice else self.fast_only, self.benchmark_full)
            if static:
                dst.flags.writeable = False
                session._static_panels.add(id(dst))
        else:
            if idx in (0, 3) and x.dtype != np.uint16:
                bits = _bf16(temps, x).view(np.uint32)
                bits >>= 16
                x = bits
            dst.fill(0)
            source = x.T if transpose else x
            for j in range(step):
                target = dst[..., j].transpose(0, 2, 1)
                for i in range(len(dst)):
                    part = source[32*i:32*i+32, j::step]
                    target[i, :len(part), :part.shape[1]] = part
        return dst

    @_synchronized
    def pack_b(self, b, kind="bf16", *, order_policy=None, workers=None, calibration=None,
               choice_policy=None, reuse=16):
        """Return zero-padded [panel, K group, step, 32] logical B panels.

        The transposed view interleaves the reduction group physically for MOPA.
        """
        idx = _kind_index(kind, order_policy)
        with _temporaries() as temps:
            b = temps.matrix(b, idx)
            choice = self._choice(1, b.shape[1], b.shape[0], kind, calibration=calibration,
                                  choice_policy=choice_policy, workers=workers, reuse=reuse)
            return self._pack(temps, b, idx, True, choice=choice).swapaxes(-1, -2)

    @_synchronized
    def export_gemm_vtable(self, a, b, *, kind="bf16", ref_out=None, engine_id="cpu",
                           workers=None, order_policy=None):
        """Freeze a native GEMM. A live export has exclusive use of its arena."""
        if self.ext is None:
            raise RuntimeError("CPU GEMM vtable requires the native extension")
        idx = _kind_index(kind, order_policy)
        if workers is None:
            workers = self.workers
        require(type(workers) is int and workers >= 0, "invalid worker count")
        with _temporaries() as temps:
            a, b = temps.matrix(a, idx), temps.matrix(b, idx)
            m, k = a.shape
            require(k == b.shape[0], "incompatible matrix dimensions")
            require(idx != 2 or k * 128**2 < 2**31, "possible int32 accumulator overflow")
            left = self._pack(temps, a, idx, False, transient=True, private=True)
            right = self._pack(temps, b, idx, True, transient=True, private=True)
            cap = self.ext.export_gemm_vtable(
                idx, left, right, k, workers, engine_id, ref_out, m, b.shape[1], self.fast_only,
                _policy(order_policy, idx), self.benchmark_full)
            if self._episode is not None:
                # A PyCapsule cannot be weakref.ref'd. The native link is
                # invalidated by its destructor and holds no Python references.
                self._episode._vtables.append(
                    partial(self.ext._resolve_vtable, self.ext._weak_vtable(cap)))
            return cap

    @_synchronized
    def prepare_gemm(self, a, b, kind="bf16", *, order_policy=None, workers=None,
                     calibration=None, choice_policy=None, reuse=16):
        """Freeze both operands. The callable writes the same result on each use."""
        idx = _kind_index(kind, order_policy)
        episode = self._episode
        with _temporaries() as temps:
            a, b = temps.matrix(a, idx), temps.matrix(b, idx)
            m, k = a.shape
            require(k == b.shape[0], "incompatible matrix dimensions")
            require(idx != 2 or k * 128**2 < 2**31, "possible int32 accumulator overflow")
            data = self.calibration if calibration is None else resolve_calibration(calibration)
            options = dict(calibration=data, choice_policy=choice_policy, workers=workers, reuse=reuse)
            choice = self._choice(m, b.shape[1], k, kind, **options)
            dictionary = None
            inline = choice is not None and choice.packing == "inline"
            out = self._empty((m, b.shape[1]), np.int32 if idx == 2 else np.float32)
            if self.ext is not None:
                left = self._pack(temps, a, idx, False, choice=choice)
                right = self._result(b) if inline else self._pack(temps, b, idx, True, choice=choice)
                if (episode is None and idx == 0 and m == 1 and order_policy is None and not inline
                        and data and data.get("enable_dictionary")):
                    dictionary = gated_dictionary(self.ext, right, b.shape[1], k, choice, reuse)
                    if dictionary is not None:
                        choice = self._choice(m, b.shape[1], k, kind, dictionary=dictionary, **options)
            else:
                left, right = self._result(a), self._result(b)
            # Internal launches reuse arena storage. All other preparations
            # own private read-only snapshots, including the packed form.
            if episode is None or episode._launch is None:
                left.flags.writeable = right.flags.writeable = False

        def run():
            with self._lock:
                if episode is not None:
                    episode._require_idle()
                if self.ext is None:
                    with _FALLBACK_LOCK:
                        if self.quarantined:
                            raise RuntimeError("CPU runtime quarantined")
                        if episode is not self._episode:
                            raise RuntimeError("expired CPU GEMM")
                        try:
                            with _temporaries() as temps:
                                _reference58(temps, left, right, idx, out, order_policy)
                        except BaseException:
                            out.fill(0)
                            raise
                        return out
                if self.quarantined:
                    raise RuntimeError("CPU runtime quarantined")
                if episode is not self._episode:
                    raise RuntimeError("expired CPU GEMM")
                try:
                    if choice is None:
                        self.ext.gemm(idx, left, right, out, k, self.workers, self.fast_only,
                                      _policy(order_policy, idx), self.benchmark_full)
                    elif choice.packing == "dictionary":
                        dictionary.run(left, out)
                    else:
                        with _temporaries() as temps:
                            panel = self._pack(temps, right, idx, True, transient=True, private=True,
                                               choice=choice) if inline else right
                            run_panels(self.ext, idx, left, panel, out, k, choice,
                                       _policy(order_policy, idx), self.benchmark_full)
                except BaseException:
                    out.fill(0)
                    raise
                return out

        run.choice = choice
        return run

    @_synchronized
    def _gemm(self, a, b, kind, order_policy=None):
        """One-shot calls borrow fresh operands and retain no preparation."""
        idx = _kind_index(kind, order_policy)
        with _temporaries() as temps:
            a, b = temps.matrix(a, idx), temps.matrix(b, idx)
            m, k = a.shape
            require(k == b.shape[0], "incompatible matrix dimensions")
            require(idx != 2 or k * 128**2 < 2**31, "possible int32 accumulator overflow")
            dtype = np.int32 if idx == 2 else np.float32
            choice = self._choice(m, b.shape[1], k, kind)
            if self.ext is None:
                out = temps.empty((m, b.shape[1]), dtype)
                _reference58(temps, a, b, idx, out, order_policy)
                return self._result(out)
            left = self._pack(temps, a, idx, False, transient=True, choice=choice)
            right = self._pack(temps, b, idx, True, transient=True, choice=choice)
            out = self._empty((m, b.shape[1]), dtype)
            if choice is not None:
                run_panels(self.ext, idx, left, right, out, k, choice,
                           _policy(order_policy, idx), self.benchmark_full)
            else:
                self.ext.gemm(idx, left, right, out, k, self.workers, self.fast_only,
                              _policy(order_policy, idx), self.benchmark_full)
            return out

    def bf16_gemm(self, a, b, *, order_policy=None):
        return self._gemm(a, b, "bf16", order_policy)

    def fp16_f32_gemm(self, a, b, *, order_policy=None):
        return self._gemm(a, b, "fp16_f32", order_policy)

    def fp32_gemm(self, a, b):
        return self._gemm(a, b, "fp32")

    def int8_gemm(self, a, b):
        return self._gemm(a, b, "int8")

    def bf16_za16_gemm(self, a, b, *, order_policy):
        return self._gemm(a, b, "bf16_za16", order_policy)

    def fp16_za16_gemm(self, a, b, *, order_policy):
        return self._gemm(a, b, "fp16_za16", order_policy)

    @_synchronized
    def dense_mlp_block(self, x, gate, up, down, *, gate_cap=0., up_cap=0., kind="bf16"):
        """Selkie output-major weight matrices [hidden, input] and [output, hidden]."""
        require(kind in ("bf16", "fp32"), "expected bf16 or fp32 dense MLP")
        mm = self.bf16_gemm if kind == "bf16" else self.fp32_gemm
        with _temporaries() as temps:
            g = temps.track(mm(x, temps.borrow(gate).T))
            u = temps.track(mm(x, temps.borrow(up).T))
            active = temps.track(self.swiglu(g, u, gate_cap, up_cap))
            return mm(active, temps.borrow(down).T)

    @_synchronized
    def _moe(self, kind, x, expert_ids, codes, scales, extra=None, *, sx=None, scheduler="static"):
        mode = ("static", "whole_lpt", "split_lpt").index(scheduler)
        with _temporaries() as temps:
            x, ids = temps.array(x, None if kind == 3 else np.float32), temps.array(expert_ids)
            codes = temps.array(codes)
            scales = temps.borrow(scales) if kind in (0, 3) else temps.array(scales)
            require(x.ndim == ids.ndim == 2 and codes.ndim == 3 and
                    min(*x.shape, *ids.shape, *codes.shape) > 0 and x.shape[0] == ids.shape[0]
                    and ids.dtype == np.int32, "invalid routed rows or expert IDs")
            e, n, width = codes.shape
            k = x.shape[1]
            require(ids.min() >= 0 and ids.max() < e, "invalid expert index")
            if kind == 3:
                if sx is None:
                    require(x.dtype == np.float32 and np.isfinite(x).all(), "expected finite FP32 for A8")
                    x, sx = _quantize_int8(temps, x)
                else:
                    sx = temps.array(sx)
                    require(x.dtype == np.int8 and sx.dtype == np.float32 and
                            sx.shape == (len(x),) and np.isfinite(sx).all() and sx.min() > 0,
                            "expected signed A8 and positive row scales")
            if kind == 2:
                require(codes.dtype == np.int8 and k == width and k < 131072 and
                        scales.dtype == np.float32 and scales.shape == (e, n), "invalid W8A8 layout")
                x, sx = _quantize_int8(temps, x)
            else:
                group = 64 if kind in (0, 3) else 16
                require(codes.dtype == np.uint32 and width * 8 == k and k % group == 0 and
                        scales.shape == (e, n, k // group), "invalid packed expert dimensions")
                if kind in (0, 3):
                    def affine(param):
                        require(param.shape == scales.shape and param.flags.c_contiguous
                                and param.flags.aligned and
                                param.dtype in (np.float16, np.float32, np.uint16),
                                "invalid Q4 affine parameter")
                        if self.ext is None:
                            if param.dtype == np.uint16:
                                return temps.track(bf16_affine_to_fp32(param))
                            require(np.isfinite(param).all(), "nonfinite Q4 affine parameter")
                        return param

                    scales = affine(scales)
                    if extra is not None:
                        extra = affine(temps.borrow(extra))
                else:
                    extra = temps.borrow(extra)
                    require(scales.dtype == np.uint8 and extra.shape in ((), (e,)), "invalid NVFP4")
                    extra = temps.array(np.broadcast_to(extra, (e,)), np.float32)
            if self.ext is not None:
                out = self._empty((*ids.shape, n))
                self.ext.moe(kind, x, ids, codes, scales, extra, sx, out, self.workers,
                             self.fast_only, mode, self.benchmark_full)
                return out
            out = temps.empty((*ids.shape, n))
            ids = temps.track(ids.copy())
            require(ids.min() >= 0 and ids.max() < e, "invalid expert index")
            if kind == 3:
                require(scales.min() > 0, "invalid A8 weight scale")
                for row, lane in np.ndindex(ids.shape):
                    expert = ids[row, lane]
                    with _temporaries() as local:
                        q = local.empty((n, k // 8, 8), np.uint32)
                        np.right_shift(codes[expert, ..., None], _SHIFTS, out=q)
                        q &= 15
                        a = x[row].reshape(-1, 64)
                        d = local.empty((n, k // 64), np.int32)
                        np.einsum("ngk,gk->ng", q.view(np.int32).reshape(n, -1, 64), a,
                                  dtype=np.int32, out=d)
                        values = local.array(d, np.float32)
                        values *= scales[expert]
                        if extra is not None:
                            sums = local.empty((k // 64,))
                            np.sum(a, axis=1, dtype=np.int32, out=sums)
                            correction = local.empty(values.shape)
                            np.multiply(extra[expert], sums, out=correction)
                            values += correction
                        values *= sx[row]
                        out[row, lane].fill(0)
                        for group in values.T:
                            out[row, lane] += group
                return self._result(out)
            for expert in set(ids.flat):
                # Release the expanded weights before unpacking another expert.
                with _temporaries() as local:
                    mask = local.empty(ids.shape, bool)
                    np.equal(ids, expert, out=mask)
                    rows, lanes = np.nonzero(mask)
                    local.track(rows)
                    local.track(lanes)
                    inputs = local.track(x[rows])
                    values = local.empty((len(rows), n))
                    if kind == 2:
                        acc = local.empty(values.shape, np.int32)
                        _numpy_gemm(local, inputs, codes[expert].T, 2, acc)
                        factors = local.track(sx[rows])
                        np.multiply(factors[:, None], scales[expert], out=values)
                        np.multiply(values, acc, dtype=np.float32, out=values)
                    else:
                        offset = None if extra is None else extra[expert]
                        weights = _unpack(local, kind, codes[expert], scales[expert], offset)
                        _numpy_gemm(local, inputs, weights.T, 1, values)
                    out[rows, lanes] = values
            return self._result(out)

    def moe_gemv_q4_g64(self, x, expert_ids, words, scales, biases=None, *,
                        a8=False, sx=None, scheduler="static"):
        require(type(a8) is bool and (a8 or sx is None), "A8 must be explicitly enabled")
        return self._moe(3 if a8 else 0, x, expert_ids, words, scales, biases,
                         sx=sx, scheduler=scheduler)

    def moe_gemv_nvfp4(self, x, expert_ids, words, scales, gain=1.0, *, scheduler="static"):
        return self._moe(1, x, expert_ids, words, scales, gain, scheduler=scheduler)

    def moe_gemv_w8a8(self, x, expert_ids, codes, scales, *, scheduler="static"):
        return self._moe(2, x, expert_ids, codes, scales, scheduler=scheduler)

    def _vector(self, temps, kind, x, weight, aux, group, p=0., q=0., bf=False):
        def flat(a):
            return None if a is None else temps.array(a, np.float32).reshape(-1)

        out = self._empty(x.shape)
        rows = x.reshape(-1, x.shape[-1])
        self.ext.vector(kind, rows, flat(weight), flat(aux), out.reshape(rows.shape),
                        group, p, q, bf, self.workers, self.fast_only, self.benchmark_full)
        return out

    @_synchronized
    def rmsnorm(self, x, weight=None, eps=1e-6, group_size=0, scale_offset=0.0,
                gate=None, bf16_before_scale=False):
        with _temporaries() as temps:
            x = temps.array(x, np.float32)
            require(x.ndim and x.size, "expected nonempty features")
            group = group_size or x.shape[-1]
            require(group > 0 and x.shape[-1] % group == 0, "invalid RMSNorm group")
            if gate is not None:
                gate = np.broadcast_to(temps.array(gate, np.float32), x.shape)
            if self.ext is not None:
                return self._vector(temps, 0, x, weight, gate, group, eps, scale_offset,
                                    bf16_before_scale)
            rows = x.reshape(-1, group)
            y = temps.empty(x.shape)
            denom = temps.empty((len(rows), 1))
            np.square(x, out=y)
            np.mean(y.reshape(rows.shape), axis=1, keepdims=True, out=denom)
            denom += eps
            np.sqrt(denom, out=denom)
            np.divide(rows, denom, out=y.reshape(rows.shape))
            if bf16_before_scale:
                bits, nan = temps.empty(x.shape, np.uint32), temps.empty(x.shape, bool)
                _round_bf16(y, bits, nan)
            if weight is not None:
                w = temps.array(weight, np.float32)
                require(w.size in (group, x.shape[-1]), "invalid RMSNorm scale width")
                scale = temps.empty(w.size)
                np.add(w.reshape(-1), scale_offset, out=scale)
                y.reshape(-1, w.size)[:] *= scale
                if bf16_before_scale:
                    _round_bf16(y, bits, nan)
            if gate is not None:
                y *= _sigmoid(temps, gate)
                if bf16_before_scale:
                    _round_bf16(y, bits, nan)
            return self._result(y)

    @_synchronized
    def rope(self, x, inv_freq, positions, rotary_dim=0):
        with _temporaries() as temps:
            x = temps.array(x, np.float32)
            require(x.ndim and x.size, "expected nonempty features")
            d = rotary_dim or x.shape[-1]
            freq = temps.array(inv_freq, np.float32)
            require(0 < d <= x.shape[-1] and d % 2 == 0 and freq.shape == (d//2,),
                    "invalid rotary width or frequencies")
            pos = temps.array(positions, np.float32)
            # Prefer sequence positions over per-head values even when S == H.
            if (0 < pos.ndim <= x.ndim - 2 and
                    all(p in (1, n) for p, n in zip(pos.shape, x.shape[-2-pos.ndim:-2]))):
                pos = pos[..., None]
            pos = np.broadcast_to(pos, x.shape[:-1])
            if self.ext is not None:
                return self._vector(temps, 1, x, freq, pos, d)
            a, b = x[..., :d//2], x[..., d//2:d]
            phase, c, s = (temps.empty(a.shape) for _ in range(3))
            np.multiply(pos[..., None], freq, out=phase)
            np.cos(phase, out=c)
            np.sin(phase, out=s)
            out = temps.empty(x.shape)
            left, right = out[..., :d//2], out[..., d//2:d]
            np.multiply(a, c, out=left)
            np.multiply(b, s, out=phase)
            left -= phase
            np.multiply(a, s, out=right)
            np.multiply(b, c, out=phase)
            right += phase
            out[..., d:] = x[..., d:]
            return self._result(out)

    @_synchronized
    def swiglu(self, gate, up, gate_cap=0., up_cap=0.):
        with _temporaries() as temps:
            x, u = temps.array(gate, np.float32), temps.array(up, np.float32)
            require(x.ndim and x.size and x.shape == u.shape, "expected matching SwiGLU operands")
            if self.ext is not None:
                return self._vector(temps, 2, x, u, None, x.shape[-1], gate_cap, up_cap)
            out = _sigmoid(temps, x)
            out *= _cap(temps, x, gate_cap)
            out *= _cap(temps, u, up_cap)
            valid, finite = temps.empty(x.shape, bool), temps.empty(x.shape, bool)
            np.isfinite(x, out=valid)
            np.isfinite(u, out=finite)
            valid &= finite
            np.logical_not(valid, out=valid)
            out[valid] = np.nan
            return self._result(out)

    @_synchronized
    def barrier_us(self, repeats=100, wide=False):
        if self.ext is None:
            # Synchronous single-owner NumPy dispatch. No native pool exists.
            require(repeats > 0, "expected positive repeat count")
            a = np.zeros(1, np.uint8)
            start = perf_counter_ns()
            for _ in range(repeats):
                np.copyto(a, a)
            return max(1, perf_counter_ns() - start) / (1000 * repeats)
        return self.ext.barrier_us(repeats, (wide or self.benchmark_full) and not self.fast_only,
                                   self.workers, self.benchmark_full)

    barrier_bench = barrier_us

    @property
    def probe_implementation(self):
        return "numpy" if self.ext is None else "cpu58"

    @_synchronized
    def memory_sweep(self, src, dst, mode, *, repeats=1):
        require(type(repeats) is int and repeats > 0, "invalid sweep repeat count")
        index = ("read", "write", "copy", "read_u64", "write_u64").index(mode)
        if self.ext is None:
            require(src.dtype == dst.dtype == np.uint8 and src.ndim == 1 and src.shape == dst.shape
                    and not np.shares_memory(src, dst), "invalid sweep storage")
            if index >= 3:
                src, dst = src.view(np.uint64), dst.view(np.uint64)
                mode = mode.removesuffix("_u64")
            checksum = 0
            for _ in range(repeats):
                if mode == "read":
                    checksum += int(src.sum(dtype=np.uint64))
                elif mode == "write":
                    dst.fill(1)
                else:
                    np.copyto(dst, src)
            return checksum
        return self.ext.memory_sweep(src, dst, index, self.workers, self.fast_only,
                                     self.benchmark_full, repeats)
