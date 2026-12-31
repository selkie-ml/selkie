"""CPU-only checks for ROCm storage teardown and command dispatch."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from selkie.backends.rocm_hip.numcheck import HipAdapter, registry
from selkie.backends.rocm_hip.real_model import _storage
from selkie.numcheck.types import ExitCode


class _Fault(BaseException):
    pass


class _Driver:
    def __init__(self, failures=(), nonzero=0):
        self.events = []
        self.errors = {op: _Fault(op) for op in failures}
        self.nonzero = nonzero
        self.ptr = 0

    def _record(self, op, index, *args):
        self.events.append((op, index, *args))
        if index == 1 and op in self.errors:
            raise self.errors[op]

    def alloc(self, size):
        self.ptr += 1
        return self.ptr

    def capture(self, callback):
        index = callback()
        return SimpleNamespace(close=lambda: self._record("close", index))

    def fill(self, ptr, size):
        self._record("fill", ptr, size)

    def verify_zero_u64(self, ptr, size):
        self._record("verify", ptr, size)
        return self.nonzero if ptr == 1 else 0

    def free(self, ptr):
        self._record("free", ptr)


def _exercise_storage(driver, receipt, body_error=None):
    with _storage(driver, receipt) as (alloc, capture):
        alloc(8)
        alloc(24)
        capture(lambda: 0)
        capture(lambda: 1)
        capture(lambda: 2)
        if body_error is not None:
            raise body_error


_CLEANUP = [
    ("close", 2), ("close", 1), ("close", 0),
    ("fill", 1, 8), ("fill", 2, 24),
    ("verify", 1, 8), ("free", 1), ("verify", 2, 24), ("free", 2),
]


@pytest.mark.parametrize("op", ["close", "fill", "verify", "free"])
def test_storage_attempts_every_cleanup_after_single_failure(op):
    driver = _Driver([op])
    receipt = {}
    with pytest.raises(_Fault) as caught:
        _exercise_storage(driver, receipt)
    assert caught.value is driver.errors[op]
    assert driver.events == _CLEANUP
    assert bool(receipt["verify_zero_u64"]) == (op in ("fill", "verify"))


def test_storage_reports_nonzero_and_preserves_previous_flags():
    receipt = {"verify_zero_u64": 2}
    driver = _Driver(nonzero=4)
    with pytest.raises(RuntimeError, match="^nonzero device memory after wipe$"):
        _exercise_storage(driver, receipt)
    assert driver.events == _CLEANUP
    assert receipt["verify_zero_u64"] == 6
    clean = _Driver()
    _exercise_storage(clean, receipt)
    assert clean.events == _CLEANUP
    assert receipt["verify_zero_u64"] == 6


def test_storage_groups_cleanup_failures_without_body_error():
    driver = _Driver(["close", "fill", "verify", "free"])
    receipt = {}
    with pytest.raises(BaseExceptionGroup) as caught:
        _exercise_storage(driver, receipt)
    assert caught.value.exceptions == tuple(driver.errors.values())
    assert driver.events == _CLEANUP
    assert receipt["verify_zero_u64"] != 0


@pytest.mark.parametrize("failures,nonzero", [
    ((), 0), ((), 4), (("close", "fill", "verify", "free"), 0),
])
def test_storage_preserves_body_error_and_notes_cleanup_failures(failures, nonzero):
    driver = _Driver(failures, nonzero)
    receipt = {}
    original = _Fault("body")
    with pytest.raises(_Fault) as caught:
        _exercise_storage(driver, receipt, original)
    assert caught.value is original
    assert driver.events == _CLEANUP
    assert bool(receipt["verify_zero_u64"]) == bool(failures or nonzero)
    notes = getattr(original, "__notes__", [])
    assert len(notes) == len(failures) + bool(nonzero)
    for error in driver.errors.values():
        assert any(repr(error) in note for note in notes)
    if nonzero:
        assert "nonzero device memory after wipe" in notes[0]


def _numcheck(*args):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "selkie", "numcheck", "--backend", "rocm_hip", *args, "--json"],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
        env={**os.environ, "PYTHONPROFILEIMPORTTIME": "1"},
    )
    imports = {line.rsplit("|", 1)[-1].strip() for line in result.stderr.splitlines()
               if line.startswith("import time:")}
    assert "selkie" in imports
    assert not any(name.split(".")[0] == "torch" or "mi300x" in name for name in imports)
    return result.returncode, json.loads(result.stdout)


def test_numcheck_rocm_lists_all_cases_without_device():
    code, result = _numcheck("--list")
    assert code == 0
    assert result["backends"] == ["rocm_hip"]
    assert len(result["cases"]) == 11
    assert result["cases"] == list(registry().list_cases())


def test_numcheck_rocm_quick_unavailable_on_cpu_host():
    if HipAdapter().available():
        pytest.skip("requires a host without ROCm")
    code, result = _numcheck("--tier", "quick")
    assert code == result["exit_code"] == ExitCode.INFRA_ERROR == 4
    assert result["backend"] == "rocm_hip" and result["status"] == "infra_error"
    assert any("unavailable_on_host" in msg for msg in result["checks_summary"]["errors"])
