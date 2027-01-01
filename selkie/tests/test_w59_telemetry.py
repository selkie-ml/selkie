from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest

from selkie.jit import _native, telemetry
from selkie.jit.telemetry import TelemetryKernel
from tools.w59 import spec


@pytest.fixture(params=[False, True])
def kernel(request, monkeypatch):
    if request.param:
        monkeypatch.setattr(_native, "load_native", spec.build_standalone_mock)
    with TelemetryKernel(use_native=request.param) as k:
        assert (k._plan is not None) == request.param
        yield k


def test_instrumented_lanes(kernel):
    x = np.linspace(-15, 15, 4096, dtype=np.float32)
    r = x[::-1].copy()
    x[:4] = [np.nan, np.inf, -np.inf, np.finfo(np.float32).max]
    r[2] = r[7] = np.inf
    with np.errstate(invalid="ignore", over="ignore"):
        z = x * np.float32(1.37) - .25
        y = np.clip(z * (.5 + .5*z/(1 + abs(z))) + r, -4, 4)
    np.testing.assert_array_equal(kernel.run(x, r), y)
    assert kernel.counts() == (0, 0)
    ticket = kernel.set_enabled(True)
    assert kernel.drained(ticket)
    np.testing.assert_array_equal(kernel.run(x, r, out=x), y)
    assert kernel.counts() == (1, 5)
    ticket = kernel.disable_and_drain()
    assert kernel.drained(ticket)
    kernel.run(x, r)
    assert kernel.counts() == (1, 5)


def test_concurrent_switch(kernel):
    x = np.full(4096, np.nan, np.float32)
    r = np.zeros_like(x)
    barrier = threading.Barrier(5)
    switched = threading.Event()
    kernel.set_enabled(True)

    def reader():
        kernel.run(x, r)
        barrier.wait(timeout=5)
        while not switched.is_set():
            kernel.run(x, r)
        for _ in range(100):
            kernel.run(x, r)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(reader) for _ in range(4)]
        try:
            barrier.wait(timeout=5)
            for _ in range(20):
                kernel.set_enabled(False)
                kernel.set_enabled(True)
            ticket = kernel.set_enabled(False)
            assert kernel.drained(kernel.disable_and_drain(timeout_s=5))
            assert kernel.drained(ticket)
            before = kernel.counts()
        finally:
            switched.set()
        for f in futures:
            f.result()
    assert kernel.counts() == before
    assert before[0] >= 4 and before[1] == 4096*before[0]


def test_timeout(kernel, monkeypatch):
    monkeypatch.setattr(kernel, "drained", lambda ticket: False)
    with pytest.raises(TimeoutError):
        kernel.disable_and_drain(timeout_s=0)


def test_sleeping_generation(monkeypatch):
    ready, resume = threading.Event(), threading.Event()
    arithmetic = telemetry._arithmetic

    def pause(*args):
        ready.set()
        assert resume.wait(5)
        arithmetic(*args)

    monkeypatch.setattr(telemetry, "_arithmetic", pause)
    x = np.ones(4, np.float32)
    with TelemetryKernel(True, use_native=False) as k, ThreadPoolExecutor(1) as pool:
        result = pool.submit(k.run, x, x)
        try:
            assert ready.wait(5)
            assert not k.drained(k.set_enabled(False))
            with pytest.raises(TimeoutError):
                k.disable_and_drain(0)
        finally:
            resume.set()
        result.result()
        assert k.drained(k.disable_and_drain())
        assert k.counts() == (1, 0)
