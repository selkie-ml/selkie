"""Publish an immutable arithmetic variant, then optionally wait for older calls."""
from collections import Counter
from contextlib import AbstractContextManager
import ctypes
import math
import os
import threading
import time

import numpy as np

from . import _native, policy
from .micro_ops import DEFAULTS, _arithmetic


class TelemetryKernel(AbstractContextManager):
    def __init__(self, enabled=False, *, use_native=True):
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._closed = False
        self._enabled = False
        self._generation = 1
        self._active = Counter()
        self._calls = self._hits = 0
        self._params = np.asarray(DEFAULTS, np.float32)
        self._plan = (_native.Plan.create(_native.TELEMETRY,
                                         jit=policy.certified("telemetry", (4096,), 1))
                      if use_native else None)
        if enabled:
            self.set_enabled(True)

    def _check(self):
        if self._closed:
            raise RuntimeError("closed telemetry kernel")
        if self._pid != os.getpid():
            self._lock = threading.Lock()
            self._active = Counter()
            self._plan = None
            self._pid = os.getpid()

    def set_enabled(self, enabled) -> int:
        self._check()
        with self._lock:
            if self._plan:
                ticket = _native.U64()
                with self._plan.borrow() as h:
                    _native.check(self._plan.lib.sjb_toggle(h, bool(enabled), ctypes.byref(ticket)))
                self._generation = ticket.value
            else:
                self._generation += 1
            self._enabled = bool(enabled)
            return self._generation

    def drained(self, ticket) -> bool:
        self._check()
        if type(ticket) is not int or not 0 < ticket <= self._generation:
            raise ValueError("invalid generation")
        if self._plan:
            with self._plan.borrow() as h:
                status = self._plan.lib.sjb_drained(h, ticket)
            if status == 7:
                return False
            _native.check(status)
            return True
        with self._lock:
            return not any(t < ticket for t in self._active)

    def disable_and_drain(self, timeout_s=1.0) -> int:
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("invalid timeout")
        deadline = time.monotonic() + timeout_s
        ticket = self.set_enabled(False)
        while not self.drained(ticket):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("earlier telemetry calls still active")
            time.sleep(min(remaining, .0001))
        return ticket

    def run(self, x, residual, *, out=None):
        self._check()
        y = _native.arithmetic_inputs(x, residual, out)
        if self._plan:
            self._plan.run(x, residual, y)
            return y
        with self._lock:
            generation, enabled = self._generation, self._enabled
            self._active[generation] += 1
        try:
            if enabled:
                bad = ~np.isfinite(x) | ~np.isfinite(residual)
            _arithmetic(x, residual, self._params, y)
            if enabled:
                hits = int(np.count_nonzero(bad | ~np.isfinite(y)))
                with self._lock:
                    self._calls += 1
                    self._hits += hits
        finally:
            with self._lock:
                self._active[generation] -= 1
                if not self._active[generation]:
                    del self._active[generation]
        return y

    def counts(self):
        self._check()
        if self._plan:
            calls, hits = _native.U64(), _native.U64()
            with self._plan.borrow() as h:
                _native.check(self._plan.lib.sjb_counts(h, ctypes.byref(calls), ctypes.byref(hits)))
            return calls.value, hits.value
        with self._lock:
            return self._calls, self._hits

    def close(self):
        self._closed = True
        if self._plan:
            self._plan.close()

    def __exit__(self, *args):
        self.close()
