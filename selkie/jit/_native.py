"""Lazy LP64 bindings. Consumers only pass arrays and operation IDs across the ABI."""
import ctypes as c
from contextlib import contextmanager
from functools import lru_cache
import os
import subprocess
import sys
import threading

import numpy as np

DFA, TELEMETRY, FUSED, SPARSE_DOT, SPARSE_MATVEC = range(1, 6)
U16, U32, U64, I32 = c.c_uint16, c.c_uint32, c.c_uint64, c.c_int32
P, Handle, Size = c.POINTER, c.c_void_p, c.c_size_t
FloatPtr = P(c.c_float)


class SjHole(c.Structure):
    _fields_ = [("offset", U32), ("kind", U16), ("value_index", U16), ("addend", c.c_int64)]


class SjStencil(c.Structure):
    _fields_ = [("bytes", P(c.c_uint8)), ("holes", P(SjHole)),
                ("size", U32), ("hole_count", U32), ("isa", U32), ("flags", U32)]


class SjArgs(c.Structure):
    _fields_ = [("x", FloatPtr), ("rhs", FloatPtr), ("out", FloatPtr), ("meta", P(U32)),
                ("params", FloatPtr), ("context", Handle), ("n", U64), ("rows", U64)]


SjKernel = c.CFUNCTYPE(U64, P(SjArgs))
SjInvoke = c.CFUNCTYPE(U64, SjKernel, P(SjArgs))


class SjVariant(c.Structure):
    _fields_ = [("stencil", P(SjStencil)), ("aot", SjKernel), ("invoke", SjInvoke),
                ("values", U64 * 8)]


class SjProbe(c.Structure):
    _fields_ = ([(k, U32) for k in ("abi", "size", "method", "supported")]
                + [(k, I32) for k in ("error_no", "kern_return", "signal_no", "stage")]
                + [("page_size", U64), ("features", U64)])


def bind(lib):
    if (sys.byteorder != "little" or c.sizeof(c.c_long) != 8 or c.sizeof(Handle) != 8
            or [c.sizeof(t) for t in (SjHole, SjStencil, SjArgs, SjVariant, SjProbe)]
            != [16, 32, 64, 88, 48]
            or [SjHole.addend.offset, SjStencil.size.offset, SjArgs.context.offset,
                SjArgs.n.offset, SjVariant.values.offset, SjProbe.page_size.offset]
            != [8, 16, 40, 48, 24, 32]):
        raise ValueError("unsupported native layout")
    signatures = {
        "sj_abi_version": [], "sj_probe_all": [P(SjProbe)],
        "sj_create": [U32, U32, P(SjVariant), U32, P(Handle)],
        "sj_publish": [Handle, P(SjVariant), P(U64)], "sj_select": [Handle, U32, P(U64)],
        "sj_call": [Handle, P(SjArgs), P(U64), P(U64)],
        "sj_drained": [Handle, U64], "sj_destroy": [Handle],
        "sjb_create": [U32, U32, P(U32), Size, FloatPtr, Size, FloatPtr, Size, P(Handle)],
        "sjb_run": [Handle, FloatPtr, Size, FloatPtr, Size, FloatPtr, Size, P(U64)],
        "sjb_toggle": [Handle, U32, P(U64)], "sjb_drained": [Handle, U64],
        "sjb_counts": [Handle, P(U64), P(U64)], "sjb_destroy": [Handle],
    }
    # Wave 59 mock and externally supplied v1 libraries predate this extension.
    if hasattr(lib, "sjg_create"):
        create = [U32, P(U32), Size, Size, U32]
        signatures.update(sjg_create=[*create, Size, P(Handle)],
                          sjg_create_aot=[*create, P(Handle)],
                          sjg_run=[Handle, P(SjArgs), P(U64), P(U64)],
                          sjg_info=[Handle, P(Size), P(U32)], sjg_destroy=[Handle])
    for name, args in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = U32 if name == "sj_abi_version" else I32
    if lib.sj_abi_version() != 1:
        raise ValueError("unsupported native ABI")
    return lib


@lru_cache(maxsize=2)
def _load(pid, path):
    try:
        if path:
            return bind(c.CDLL(path))
        from .build_ext import load_native
        lib = load_native()
        # CDLL caches function objects and their argtypes. Share the loaded
        # handle, but keep consumer types separate from build_ext's probe frame.
        return bind(c.CDLL(lib._name, handle=lib._handle)) if lib else None
    except (ImportError, AttributeError, OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return None


def load_native():
    return _load(os.getpid(), os.getenv("SELKIE_W59_NATIVE_LIB"))


def array(a, *, dtype=np.float32, shape=None, writable=False):
    if (not isinstance(a, np.ndarray) or a.dtype != dtype or not a.flags.c_contiguous
            or not a.flags.aligned or (writable and not a.flags.writeable)
            or (shape is not None and a.shape != shape)):
        raise ValueError(f"expected aligned contiguous {dtype} array of shape {shape}")
    return a


def output(out, shape, dtype=np.float32):
    return np.empty(shape, dtype) if out is None else array(out, shape=shape, dtype=dtype, writable=True)


def arithmetic_inputs(x, residual, out):
    array(x)
    if not x.size or x.ndim != 1:
        raise ValueError("expected a nonempty vector")
    array(residual, shape=x.shape)
    y = output(out, x.shape)
    for a, b in ((x, y), (residual, y), (x, residual)):
        if np.shares_memory(a, b) and a.ctypes.data != b.ctypes.data:
            raise ValueError("partial overlap")
    return y


def _ptr(a, typ=FloatPtr):
    return None if a is None else a.ctypes.data_as(typ)


def _size(a):
    return 0 if a is None else a.size


def check(status):
    if status == 3:
        raise ValueError("invalid native plan arguments")
    if status:
        raise RuntimeError(f"native status {status}")


class Plan:
    """Keep destruction exclusive without holding a lock across sjb_run."""

    def __init__(self, lib, handle):
        self.lib, self.handle = lib, handle
        self.pid = os.getpid()
        self.cond = threading.Condition()
        self.active = 0
        self.closing = False
        self.destroyed = False

    @classmethod
    def create(cls, op, *, meta=None, weights=None, params=None, jit=False):
        lib = load_native()
        if lib is None:
            return None
        if jit and not os.getenv("SELKIE_W59_NATIVE_LIB"):
            from .build_ext import jit_probe_all
            jit = bool(jit_probe_all().available)
        for a, dtype in ((meta, np.uint32), (weights, np.float32), (params, np.float32)):
            if a is not None:
                array(a, dtype=dtype)
        handle = Handle()
        status = lib.sjb_create(op, jit, _ptr(meta, P(U32)), _size(meta), _ptr(weights),
                                _size(weights), _ptr(params), _size(params), c.byref(handle))
        if status in (1, 2, 4, 5):
            return None
        check(status)
        return cls(lib, handle)

    @contextmanager
    def borrow(self):
        if self.pid != os.getpid():
            raise RuntimeError("inherited native plan")
        with self.cond:
            handle = self.handle
            if self.closing or self.destroyed or handle is None:
                raise RuntimeError("closed native plan")
            self.active += 1
        try:
            yield handle
        finally:
            with self.cond:
                self.active -= 1
                if not self.active:
                    self.cond.notify_all()

    def run(self, x, rhs, out):
        array(x)
        array(out, writable=True)
        if rhs is not None:
            array(rhs)
        ticket = U64()
        with self.borrow() as h:
            check(self.lib.sjb_run(h, _ptr(x), x.size, _ptr(rhs), _size(rhs), _ptr(out),
                                   out.size, c.byref(ticket)))
        return ticket.value

    def close(self):
        if self.pid != os.getpid():
            return
        with self.cond:
            if self.destroyed:
                return
            if self.closing:
                self.cond.wait_for(lambda: self.destroyed)
                return
            self.closing = True
            handle = self.handle
            self.cond.wait_for(lambda: self.active == 0)
            try:
                if handle is not None:
                    self._destroy(handle)
            finally:
                self.handle = None
                self.destroyed = True
                self.cond.notify_all()

    def _destroy(self, handle):
        check(self.lib.sjb_destroy(handle))

    def __del__(self):
        if self.handle is not None:
            self.close()
