"""Standalone bindings for the four CPU58 plan operations.

One owner per plan. Arrays are native-endian, C-contiguous, with uint16
representing BF16 bits. The synchronous Python team is for partition tests.
"""
from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import math
from operator import index
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from . import build_ext
from . import _winbuild
from .build_ext import CpuIsaProfile

CPU58_ABI = 1
CPU58_ALIGN = 64
C58_OK, C58_EINVAL, C58_EABI, C58_EISA, C58_EBOUNDS, C58_EOVERFLOW, C58_ESPACE = range(0, -7, -1)
C58_EEMPTY, C58_EBUSY, C58_EQUARANTINE, C58_EFORK, C58_EVERIFY, C58_EFALLBACK, C58_EINTERNAL = range(-7, -14, -1)
C58_U8, C58_I8, C58_U16, C58_BF16, C58_F16, C58_F32, C58_I32, C58_U32, C58_U64 = range(1, 10)
C58_MASKED_LINEAR, C58_KV_GATHER, C58_DFA_GREEDY, C58_BF16_DICT = range(32, 36)
C58_KN, C58_BLOCK16, C58_Q4, C58_FROZEN = 1, 2, 4, 8
C58_PREFETCH, C58_ALLOW_DICT, C58_BENCH_FULL, C58_FORCE_DENSE = 16, 32, 64, 128
C58_DFA_RISK_FORCED, C58_DFA_RISK_PROSE, C58_DFA_RISK_STRUCT, C58_DFA_RISK_ENUM = range(4)
MODE_RAW, MODE_TOP15, MODE_ROW_LOCAL_K256 = range(3)

_U32, _U64, _Ptr = ct.c_uint32, ct.c_uint64, ct.c_void_p
_fields = build_ext._fields


class CpuView(ct.Structure):
    _fields_ = [("data", _Ptr), ("bytes", _U64), ("dtype", _U32), ("ndim", _U32),
                ("dim", _U64 * 4)]


class CpuCall(ct.Structure):
    _fields_ = (_fields(_U32, "abi size op flags nin nout") +
                [("p", ct.c_int64 * 8), ("in", ct.POINTER(CpuView)), ("out", ct.POINTER(CpuView))])


CpuTask = ct.CFUNCTYPE(None, _Ptr, ct.c_int, ct.c_int)
CpuParallel = ct.CFUNCTYPE(ct.c_int32, _Ptr, CpuTask, _Ptr, _U32)


class CpuHost(ct.Structure):
    _fields_ = (_fields(_U32, "abi size cap requested") +
                [("profile", ct.POINTER(CpuIsaProfile)), ("ctx", _Ptr), ("parallel", CpuParallel)])


class PlanHeader58(ct.Structure):
    _fields_ = (_fields(_U32, "magic version op flags nin dtype workers locality_class")
                + _fields(_U64, "plan_bytes work_bytes checksum") + [("p", _U64 * 5)]
                + _fields(ct.c_double, "dense_est_ns sparse_est_ns ratio last_row_density "
                          "last_union_density ns_per_unit threshold sync_ns")
                + _fields(_U64, "mode streak steps used_sparse switch_count last_active_blocks "
                          "raw_total_bytes compressed_total_bytes panel_count escape_count edges scanned"))


class _Panel(ct.Structure):
    _fields_ = _fields(_U64, "offset bytes escapes") + _fields(_U32, "mode cols")


assert tuple(map(ct.sizeof, (CpuIsaProfile, CpuView, CpuCall, CpuHost, PlanHeader58, _Panel))) == (
    2936, 56, 104, 40, 256, 32)


class Cpu58Error(ValueError):
    def __init__(self, code: int):
        self.code = code
        name = next((k for k, v in globals().items() if k.startswith("C58_E") and v == code), str(code))
        super().__init__(name)


def _check(code: int) -> None:
    if code:
        raise Cpu58Error(code)


_lock = threading.Lock()
_cached = None


def _after_fork():
    global _lock
    _lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _cleanup(pid, directory):
    if os.getpid() == pid:
        shutil.rmtree(directory, ignore_errors=True)


def _library() -> ct.CDLL:
    global _cached
    pid = os.getpid()
    with _lock:
        if _cached and _cached[0] == pid:
            return _cached[1]
        tmp = tempfile.mkdtemp(prefix="cpu58-", dir=build_ext._exec_build_root())
        try:
            win = sys.platform == "win32"
            path = Path(tmp, "plans.dll" if win else "plans.so")
            compiler, flags, _, _ = build_ext._matrix(neon=False)
            sources = [Path(__file__).resolve().with_name(f"cpu58_{name}.cpp")
                       for name in ("plans", "sparse", "kv", "dfa", "dict")]
            link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            cmd = [*compiler, *flags, link, *sources]
            if win:
                cmd.extend(_winbuild.link_flags(compiler[0]))
                cache = _winbuild.cache(compiler[0], "plans", build_ext._digest(False), cmd)
            if not win or not _winbuild.validate_cache(cache, (path.name,)):
                subprocess.run([*cmd, "-o", path], cwd=tmp, check=True,
                               env=dict(os.environ, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1"))
                if win:
                    _winbuild.publish(cache, path)
            if win:
                with _winbuild.dll_search(compiler[0]):
                    lib = ct.CDLL(str(cache / path.name))
            else:
                lib = ct.CDLL(str(path))
            host, call, size = ct.POINTER(CpuHost), ct.POINTER(CpuCall), ct.POINTER(_U64)
            lib.cpu58_c_size.argtypes = [host, call, size]
            lib.cpu58_c_init.argtypes = [host, call, _Ptr, _U64]
            lib.cpu58_c_work.argtypes = [host, _Ptr, _U64, size]
            lib.cpu58_c_run.argtypes = [host, _Ptr, _U64, call, _Ptr, _U64]
            for name in ("size", "init", "work", "run"):
                getattr(lib, "cpu58_c_" + name).restype = ct.c_int32
        except BaseException:
            _cleanup(pid, tmp)
            raise
        if win:
            _cleanup(pid, tmp)
        else:
            atexit.register(_cleanup, pid, tmp)
        _cached = pid, lib
        return lib


@CpuParallel
def _parallel(ctx, task, data, workers):
    for i in range(workers):
        task(data, i, workers)
    return C58_OK


def make_host(workers: int = 1, parallel: CpuParallel = _parallel) -> CpuHost:
    if not 1 <= index(workers) <= 64:
        raise ValueError("Expected 1 to 64 workers")
    return CpuHost(CPU58_ABI, ct.sizeof(CpuHost), workers, workers, None, None, parallel)


def make_threaded_host(workers: int) -> tuple[CpuHost, CpuParallel]:
    """Create a synchronous host backed by a real thread pool (caller holds ref)."""
    w = index(workers)
    if not 1 <= w <= 64:
        raise ValueError("Expected 1 to 64 workers")

    @CpuParallel
    def run_threads(ctx, task, data, n):
        if n <= 1:
            task(data, 0, 1)
            return C58_OK
        with ThreadPoolExecutor(max_workers=n) as pool:
            futs = [pool.submit(task, data, i, n) for i in range(n)]
            for fut in futs:
                fut.result()
        return C58_OK

    return make_host(w, run_threads), run_threads


def _aligned(n: int) -> np.ndarray:
    buf = np.empty(n + 63, np.uint8)
    start = -buf.ctypes.data % CPU58_ALIGN
    return buf[start:start + n]


_types = {np.dtype(t): code for t, code in (
    (np.uint8, C58_U8), (np.int8, C58_I8), (np.uint16, C58_BF16), (np.float16, C58_F16),
    (np.float32, C58_F32), (np.int32, C58_I32), (np.uint32, C58_U32), (np.uint64, C58_U64))}


def _view(a: np.ndarray, output=False) -> CpuView:
    if (not isinstance(a, np.ndarray) or not a.flags.c_contiguous or a.dtype not in _types or
            not 1 <= a.ndim <= 4 or (output and not a.flags.writeable)):
        raise Cpu58Error(C58_EINVAL)
    return CpuView(a.ctypes.data, a.nbytes, _types[a.dtype], a.ndim, (_U64 * 4)(*a.shape))


def _call(op, flags, params, inputs, outputs):
    params = tuple(map(index, params))
    if not 0 <= flags < 2**32 or any(not -(2**63) <= x < 2**63 for x in params):
        raise Cpu58Error(C58_EOVERFLOW)
    ins = (CpuView * len(inputs))(*map(_view, inputs))
    outs = (CpuView * len(outputs))(*(_view(a, True) for a in outputs))
    call = CpuCall(CPU58_ABI, ct.sizeof(CpuCall), op, flags, len(ins), len(outs),
                   (ct.c_int64 * 8)(*params), ins, outs)
    call.owners = inputs, outputs
    return call


class _Plan:
    def __init__(self, workers):
        self.host = make_host(workers)
        self._lib = _library()
        self._plan = None

    def _init(self, spec):
        n = _U64()
        _check(self._lib.cpu58_c_size(self.host, spec, n))
        plan = _aligned(n.value)
        _check(self._lib.cpu58_c_init(self.host, spec, plan.ctypes.data, plan.size))
        _check(self._lib.cpu58_c_work(self.host, plan.ctypes.data, plan.size, n))
        self._work = _aligned(n.value)
        self._plan = plan

    def _run(self, call):
        if self._plan is None:
            self._init(call)
        _check(self._lib.cpu58_c_run(self.host, self._plan.ctypes.data, self._plan.size, call,
                                      self._work.ctypes.data, self._work.size))

    def stats(self) -> dict:
        if self._plan is None:
            return {}
        h = PlanHeader58.from_buffer_copy(self._plan)
        return {name: tuple(h.p) if name == "p" else getattr(h, name) for name, _ in h._fields_}


def pack_bf16_panel(arr: np.ndarray) -> np.ndarray:
    """Pack logical [rows, K] BF16 bits or round FP32 to nearest-even."""
    a = np.asarray(arr)
    if a.dtype == np.float32:
        u = a.view(np.uint32)
        a = np.where(np.isnan(a), 0x7fc0, (u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    if a.dtype != np.uint16 or a.ndim != 2:
        raise ValueError("Expected BF16 bits or float32 matrix")
    n, k = a.shape
    out = np.zeros(((n + 31) // 32, (k + 1) // 2, 32, 2), np.uint16)
    for j in range(32):
        for parity in range(2):
            group = a[j::32, parity::2]
            out[:len(group), :group.shape[1], j, parity] = group
    return out


def pack_q4_nk(q_u8: np.ndarray) -> np.ndarray:
    """Pack adjacent columns low nibble first, with a zero high tail."""
    q = np.asarray(q_u8)
    if q.dtype != np.uint8 or q.ndim != 2 or np.any(q > 15):
        raise ValueError("Expected uint8 matrix of 4-bit codes")
    packed = q[:, ::2].copy()
    packed[:, :q.shape[1] // 2] |= q[:, 1::2] << 4
    return packed


def pack_q4_kn(q_u8: np.ndarray) -> np.ndarray:
    """Input is already [K, N]. Pack along N."""
    return pack_q4_nk(q_u8)


class MaskedLinearPlan(_Plan):
    """Shape is fixed. Q4 bias is optional and inferred from run arguments."""

    def __init__(self, m: int, n: int, k: int, *, kn=False, q4=False, force_dense=False,
                 workers=1, flags: int | None = None):
        super().__init__(workers)
        self.flags = flags if flags is not None else (
            (C58_KN if kn else C58_BLOCK16) | (C58_Q4 if q4 else 0)
            | (C58_FORCE_DENSE if force_dense else 0))
        self.params = m, n, k, 64 if self.flags & C58_Q4 else 0

    def run(self, x: np.ndarray, w: np.ndarray, support: np.ndarray, scales=None,
            biases=None, out=None) -> np.ndarray:
        inputs = [x, w, support]
        if scales is not None:
            inputs.append(scales)
        if biases is not None:
            if scales is None:
                raise Cpu58Error(C58_EINVAL)
            inputs.append(biases)
        if out is None:
            out = np.empty(self.params[:2], np.float32)
        self._run(_call(C58_MASKED_LINEAR, self.flags, self.params, inputs, [out]))
        return out

    def selector_state(self) -> dict:
        return self.stats()


def compile_gather_reduce(indices, *, translation=None, **options):
    """Explicit stationary reduction only. KV copies keep their native semantics."""
    from selkie.jit.micro_ops import GatherReducePlan
    return GatherReducePlan.compile(indices, translation=translation, **options)


class KvGatherPlan(_Plan):
    def __init__(self, page_size: int = 1, *, ahead: int = 8, prefetch=True, workers=1,
                 specialized=False):
        self.specialized = specialized
        super().__init__(workers)
        self.page_size, self.ahead = index(page_size), index(ahead)
        if self.page_size < 1 or self.ahead < 0:
            raise Cpu58Error(C58_EINVAL)
        self.flags = C58_PREFETCH if prefetch else 0
        self._key = None

    def run(self, k: np.ndarray, v: np.ndarray, page_ids: np.ndarray,
            k_out=None, v_out=None) -> tuple[np.ndarray, np.ndarray]:
        t, d = k.shape
        p, length = self.page_size, len(page_ids)
        shape = (length * p + t % p, d)
        if k_out is None:
            k_out = np.empty(shape, k.dtype)
        if v_out is None:
            v_out = np.empty(shape, k.dtype)
        params = t, d, p, length, self.ahead
        call = _call(C58_KV_GATHER, self.flags, params, [k, v, page_ids], [k_out, v_out])
        key = params, k.dtype, self.flags
        if self.specialized:
            key += (page_ids.dtype, page_ids.tobytes())
        if self._key != key:
            self._init(call)
            self._key = key
        self._run(call)
        return k_out, v_out


def pack_risk_bits(risks: np.ndarray) -> np.ndarray:
    """Pack per-state 2-bit risk classes (0..3) into uint8[ceil(S/4)] LSB-first."""
    if isinstance(risks, np.ma.MaskedArray):
        raise ValueError("Masked arrays are not supported for risk_bits")
    r = np.asarray(risks)
    if r.ndim != 1 or r.dtype.kind not in "iu" or r.size == 0:
        raise ValueError("Expected nonempty 1-D integer risk array")
    if int(r.min()) < 0 or int(r.max()) > 3:
        raise ValueError("Risk classes must be in 0..3")
    r_u8 = np.ascontiguousarray(r, dtype=np.uint8)
    packed = np.zeros((r_u8.size + 3) // 4, dtype=np.uint8)
    for slot in range(4):
        vals = r_u8[slot::4]
        packed[:vals.size] |= vals << (2 * slot)
    return packed


def classify_csr_risk_bits(offsets: np.ndarray, legal_ids: np.ndarray, vocab_size: int,
                           token_risk_classes: np.ndarray | None = None) -> np.ndarray:
    """Compute packed uint8[ceil(S/4)] risk sidecar for a CSR DFA.

    00 (forced) strictly for out-degree == 1 (overrides semantic labels).
    11 (enum/copy) for dead states (deg == 0) or unlabeled deg >= 2.
    For deg >= 2 with token_risk_classes[V] in {1, 2, 3}, takes max (3 > 2 > 1).
    """
    vocab = index(vocab_size)
    if vocab < 1:
        raise ValueError("vocab_size must be positive")
    offs = np.asarray(offsets)
    ids = np.asarray(legal_ids)
    if offs.ndim != 1 or offs.size < 2 or offs.dtype != np.uint32:
        raise ValueError("Expected uint32 CSR offsets of length >= 2")
    if ids.ndim != 1 or ids.dtype != np.int32:
        raise ValueError("Expected int32 legal token IDs")
    labels = None
    if token_risk_classes is not None:
        if (type(token_risk_classes) is not np.ndarray or token_risk_classes.ndim != 1
                or token_risk_classes.shape != (vocab,) or not token_risk_classes.flags.c_contiguous
                or token_risk_classes.dtype.kind not in "iu"):
            raise ValueError("token_risk_classes must be contiguous integer[vocab_size]")
        if int(token_risk_classes.min()) < 1 or int(token_risk_classes.max()) > 3:
            raise ValueError("token_risk_classes values must be in 1..3 (0 is reserved for deg==1)")
        labels = token_risk_classes
    states = offs.size - 1
    edges = ids.size
    if int(offs[0]) != 0 or int(offs[states]) != edges:
        raise ValueError("Malformed CSR offsets")
    if edges and (int(ids.min()) < 0 or int(ids.max()) >= vocab):
        raise ValueError("Token ID outside vocabulary")
    risks = np.full(states, C58_DFA_RISK_ENUM, dtype=np.uint8)
    for s in range(states):
        first = int(offs[s])
        end = int(offs[s + 1])
        if end < first or end > edges:
            raise ValueError("Malformed CSR offsets")
        deg = end - first
        if deg == 1:
            risks[s] = C58_DFA_RISK_FORCED
        elif deg >= 2 and labels is not None:
            risks[s] = np.uint8(int(labels[ids[first:end]].max()))
    return pack_risk_bits(risks)


class DfaGreedyPlan(_Plan):
    def __init__(self, offsets: np.ndarray, legal_ids: np.ndarray, destinations: np.ndarray,
                 vocab_size: int, *, dtype=np.float32, workers=1,
                 risk_bits: np.ndarray | None = None,
                 token_risk_classes: np.ndarray | None = None):
        super().__init__(workers)
        if risk_bits is not None and token_risk_classes is not None:
            raise ValueError("Specify at most one of risk_bits and token_risk_classes")
        self.states = len(offsets) - 1
        self.vocab_size = index(vocab_size)
        self._out = np.empty(2, np.int32)
        risk_arr = None
        if token_risk_classes is not None:
            risk_arr = classify_csr_risk_bits(offsets, legal_ids, self.vocab_size, token_risk_classes)
        elif risk_bits is not None:
            if (type(risk_bits) is not np.ndarray or risk_bits.ndim != 1
                    or risk_bits.dtype != np.uint8 or not risk_bits.flags.c_contiguous):
                raise ValueError("risk_bits must be a contiguous 1-D uint8 array")
            risk_arr = risk_bits
        self._tables = (offsets, legal_ids, destinations) + ((risk_arr,) if risk_arr is not None else ())
        self._init(self._spec(np.empty(self.vocab_size, dtype), 0))
        # Run only needs table descriptors. Back them with owned plan storage
        # so the original CSR can be freed immediately after preparation.
        off = ct.sizeof(PlanHeader58)
        owned = memoryview(self._plan).toreadonly()
        self.offsets = np.frombuffer(owned, np.uint32, self.states + 1, off)
        self.edges = np.frombuffer(owned, np.int32, len(legal_ids) * 2,
                                   off + self.offsets.nbytes).reshape(-1, 2)
        risk_off = off + self.offsets.nbytes + self.edges.nbytes
        self.risk_bits = np.frombuffer(owned, np.uint8, (self.states + 3) // 4, risk_off)
        self._tables = (self.offsets, *self.edges.reshape(2, -1)) + (
            (self.risk_bits,) if risk_arr is not None else ())

    def _spec(self, logits, state):
        return _call(C58_DFA_GREEDY, C58_FROZEN, (self.states, self.vocab_size, state),
                     [logits, *self._tables], [self._out])

    def row_bounds(self, state: int) -> tuple[int, int]:
        s = index(state)
        if not 0 <= s < self.states:
            raise Cpu58Error(C58_EBOUNDS)
        if int(self.offsets[0]) != 0 or int(self.offsets[self.states]) != len(self.edges):
            raise Cpu58Error(C58_EINVAL)
        first = int(self.offsets[s])
        end = int(self.offsets[s + 1])
        if end < first or end > len(self.edges):
            raise Cpu58Error(C58_EINVAL)
        return first, end

    def probe_risk(self, state: int) -> int:
        """Pure O(1) risk-class lookup (0..3) with structural consistency validation."""
        s = index(state)
        first, end = self.row_bounds(s)
        if (self.states & 3) and (int(self.risk_bits[-1]) >> (2 * (self.states & 3))):
            raise Cpu58Error(C58_EINVAL)
        risk = (int(self.risk_bits[s >> 2]) >> (2 * (s & 3))) & 3
        deg = end - first
        if (risk == C58_DFA_RISK_FORCED) != (deg == 1) or (deg == 0 and risk != C58_DFA_RISK_ENUM):
            raise Cpu58Error(C58_EINVAL)
        return risk

    def forced_token(self, state: int) -> int | None:
        """Pure O(1) forced token ID lookup when risk == 00 (deg == 1), else None."""
        s = index(state)
        if self.probe_risk(s) != C58_DFA_RISK_FORCED:
            return None
        first, _ = self.row_bounds(s)
        tok = int(self.edges[first, 0])
        dest = int(self.edges[first, 1])
        if not 0 <= tok < self.vocab_size or not 0 <= dest < self.states:
            raise Cpu58Error(C58_EBOUNDS)
        return tok

    def run(self, logits: np.ndarray, state: int) -> tuple[int, int]:
        self._run(self._spec(logits, state))
        return int(self._out[0]), int(self._out[1])


def should_enable_dict(median_raw_ns: float, median_dict_ns: float,
                       p95_raw_ns: float, p95_dict_ns: float) -> bool:
    return (all(math.isfinite(x) and x > 0 for x in
                (median_raw_ns, median_dict_ns, p95_raw_ns, p95_dict_ns))
            and median_raw_ns / median_dict_ns >= 1.10 and p95_dict_ns <= p95_raw_ns)


class Bf16DictPlan(_Plan):
    bench_gate = staticmethod(should_enable_dict)

    def __init__(self, w_packed: np.ndarray, n: int, k: int, *, reuse=0, workers=1,
                 flags=C58_ALLOW_DICT | C58_FROZEN, enforce_gate: bool = False):
        super().__init__(workers)
        self.params, self.flags = (n, k, reuse), flags
        self.enforce_gate = bool(enforce_gate)
        self.gate_passed: bool | None = None
        self.gate_metrics: dict[str, float] = {}
        self._weights = w_packed
        self._init(self._spec(np.empty((1, (k + 1) // 2, 32, 2), np.uint16),
                              np.empty((1, n), np.float32)))
        # A shape-only run descriptor, never dereferenced by the kernel.
        self._weights = np.ndarray(w_packed.shape, np.uint16, buffer=self._plan,
                                   offset=self._plan.size - w_packed.nbytes)

    def _spec(self, x, out):
        return _call(C58_BF16_DICT, self.flags, self.params, [x, self._weights], [out])

    def evaluate_gate(self, raw_fn, x_packed: np.ndarray, *, rounds: int = 9) -> bool:
        """Benchmark paired raw vs dictionary latency and record gate verdict."""
        self.gate_passed = False
        self.gate_metrics = {}
        if rounds < 1:
            raise ValueError("Expected at least one benchmark round")
        out = np.empty((1, self.params[0]), np.float32)
        raw_fn(x_packed)
        self._run(self._spec(x_packed, out))
        raw_ns, dict_ns = [], []
        for _ in range(rounds):
            t0 = time.perf_counter_ns()
            raw_fn(x_packed)
            raw_ns.append(float(time.perf_counter_ns() - t0))
            t1 = time.perf_counter_ns()
            self._run(self._spec(x_packed, out))
            dict_ns.append(float(time.perf_counter_ns() - t1))
        raw_med = float(np.median(raw_ns))
        dict_med = float(np.median(dict_ns))
        raw_p95 = float(np.percentile(raw_ns, 95))
        dict_p95 = float(np.percentile(dict_ns, 95))
        passed = should_enable_dict(raw_med, dict_med, raw_p95, dict_p95)
        self.gate_passed = passed
        self.gate_metrics = {
            "median_raw_ns": raw_med,
            "median_dict_ns": dict_med,
            "p95_raw_ns": raw_p95,
            "p95_dict_ns": dict_p95,
        }
        return passed

    def admitted(self, n, k, workers):
        return (self.enforce_gate and self.gate_passed is True and self.params[:2] == (n, k)
                and workers == self.host.requested and should_enable_dict(**self.gate_metrics))

    def run(self, x_packed: np.ndarray, out=None) -> np.ndarray:
        if self.enforce_gate and self.gate_passed is not True:
            raise Cpu58Error(C58_EFALLBACK)
        if out is None:
            out = np.empty((1, self.params[0]), np.float32)
        self._run(self._spec(x_packed, out))
        return out

    def _panels(self):
        count = (self.params[0] + 31) // 32
        return (_Panel * count).from_buffer_copy(self._plan, ct.sizeof(PlanHeader58))

    def stats(self) -> dict:
        stats = super().stats()
        panels = self._panels()
        stats.update(modes=tuple(p.mode for p in panels), panel_bytes=tuple(p.bytes for p in panels),
                     escapes=tuple(p.escapes for p in panels))
        return stats

    def decode(self) -> np.ndarray:
        """Diagnostic unpack to logical [N, K] uint16. Never used by run()."""
        n, k, _ = self.params
        out = np.empty((n, k), np.uint16)
        for i, panel in enumerate(self._panels()):
            cols = panel.cols
            target = out[i * 32:i * 32 + cols]
            data = self._plan[panel.offset:panel.offset + panel.bytes]
            if panel.mode == MODE_RAW:
                raw = data.view(np.uint16).reshape(-1, 32, 2)
                target[:] = raw[:, :cols].transpose(1, 0, 2).reshape(cols, -1)[:, :k]
                continue
            top = panel.mode == MODE_TOP15
            count = cols * k
            start = 16 if top else 16 * cols * ((k + 255) // 256)
            sm = data[start:start + count].astype(np.uint16)
            end = start + count + (count + 1) // 2
            codes = data[start + count:end]
            code = np.column_stack((codes & 15, codes >> 4)).ravel()[:count]
            if top:
                exp = data[code]
                exp[code == 15] = data[end:end + panel.escapes]
            else:
                idx = np.arange(count)
                exp = data[((idx // cols // 256) * cols + idx % cols) * 16 + code]
            bits = ((sm & 128) << 8) | (exp.astype(np.uint16) << 7) | (sm & 127)
            target[:] = bits.reshape(k, cols).T
        return out
