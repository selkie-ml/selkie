"""Two-pass numerical checks on one compiled HIP library and fixed graph storage."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from pathlib import Path
from subprocess import CalledProcessError
import sys
from time import perf_counter

import numpy as np

from selkie.numcheck import (
    AtomicPolicy,
    CaseSpec,
    CheckRecord,
    ExitCode,
    NumcheckRegistry,
    Tier,
)
from selkie.numcheck.bank import ALL_LANES, lane_values, make_two_pass_inputs

from . import _require_platform
from .kernels import _PAD, GEMMS, MOE, OPS, Q4, Prepared, errors, fixture, reference


def _inputs(name, variant, seed, shape, lanes):
    a, masks = fixture(name, seed, rows=shape["m"])
    if variant == 2 and name in (Q4, MOE):
        for key in a:
            if key.endswith(("_s", "_z")):
                a[key] = a[key].astype(np.float16)
    if name in GEMMS and lanes:
        x = a["x"]
        count = min(len(lanes), shape["m"])
        values = lane_values(seed, x.shape[1:], lanes[:count])
        if name == "i8_gemm":
            x[1:count] = np.clip(np.rint(values[1:] * 31), -128, 127)
        else:
            x[:count] = values / 16
    return a, masks


def _extra_rows(name, variant, inputs):
    if name == Q4 and variant == 2:
        return tuple(m for m in (1, 4) if m < len(inputs["x"]) - _PAD)
    return ()


def _reference(name, variant, inputs):
    result = reference(name, inputs)
    for m in _extra_rows(name, variant, inputs):
        result[f"y_m{m}"] = result["y"][:m]
    return result


class _Candidate:
    """The first call binds immutable pointers. The second only updates storage."""

    def __init__(self, name, variant, driver):
        self.name, self.variant, self.driver = name, variant, driver
        self.stack = ExitStack()
        self.prepared = self.graph = None
        self.compile_count = driver.compile_count if driver is not None else 0
        self.graph_recaptures = driver.recaptures if driver is not None else 0
        self.captures = driver.captures if driver is not None else 0
        self.replays = 0

    def __call__(self, inputs):
        if self.driver is None:
            from .graph_runner import LiveHipGraphDriver

            self.driver = self.stack.enter_context(LiveHipGraphDriver())
        if self.prepared is None:
            self.prepared = Prepared(
                self.driver, self.name, inputs, variants=(self.variant,),
                q4_rows=_extra_rows(self.name, self.variant, inputs),
            )
            self.graph = self.driver.capture(lambda: self.prepared.launch(self.variant))
        else:
            self.prepared.update(inputs)
        self.graph.replay()
        self.replays += 1
        result = self.prepared.read()
        self.compile_count = self.driver.compile_count
        self.captures = self.driver.captures
        self.graph_recaptures = self.driver.recaptures
        return result

    def wipe(self):
        try:
            if self.graph is not None:
                self.graph.close()
            return self.prepared is None or self.prepared.wipe()
        finally:
            self.stack.close()


def _probes(op, inputs, got, ref, tier, checks):
    if "parity" not in checks:
        return
    if got.keys() != ref.keys():
        raise ValueError("output set differs from FP64 oracle")
    for key, expected in ref.items():
        if key == "state":
            unchanged = got[key].tobytes() == inputs[key].tobytes()
            check = CheckRecord(
                "immutable_state", float(not unchanged), 0.0, unchanged, tol_class="read_only_storage"
            )
            yield check, got[key], expected
            continue
        metric = errors(got[key], expected)
        kind = "exact_int32" if expected.dtype == np.int32 else "fp32_atol_rtol"
        details = tuple((k, metric[k]) for k in ("finite", "max_abs", "max_rel"))
        check = CheckRecord(
            "forward." + key,
            metric["ratio"] if metric["finite"] else 2.0,
            1.0,
            metric["passed"],
            metric["max_abs"] if metric["finite"] else float("inf"),
            kind,
            details,
        )
        yield check, got[key], expected


def cases(variant=0, *, driver=None):
    """Construct all portable case specifications without touching the device."""
    return tuple(
        CaseSpec(
            name,
            "rocm_hip",
            AtomicPolicy.DETERMINISTIC,
            ("parity", "poison"),
            (("m", len(ALL_LANES) if name in GEMMS else 5),),
            partial(_inputs, name, variant),
            partial(_Candidate, name, variant, driver),
            lambda name=name: partial(_reference, name, variant),
            probes=_probes,
        )
        for name in OPS
    )


class HipAdapter:
    name = "rocm_hip"

    def __init__(self, driver=None):
        self.driver = driver

    def available(self):
        if sys.platform == "win32":
            return False
        return self.driver is not None or (Path("/usr/bin/hipcc").is_file() and Path("/dev/kfd").exists())

    def info(self):
        return {"synchronization": "hipStreamSynchronize", "timing_quality": "warm"}

    def run_case(self, spec, *, shape, arch, cold):
        _require_platform()
        if spec.family != self.name or arch not in (None, "auto", "gfx942"):
            raise ValueError("expected a gfx942 case")
        return spec.make_candidate()


def registry(variant=0, *, driver=None):
    return NumcheckRegistry(cases(variant, driver=driver)).register_backend(
        "rocm_hip", partial(HipAdapter, driver)
    )


def _run_case(spec, seed):
    inputs, inactive = spec.make_inputs(seed, dict(spec.default_shape), ALL_LANES)
    clean, poison = make_two_pass_inputs(inputs, inactive)
    expected = spec.make_reference()(clean)
    operator = spec.make_candidate()
    try:
        got = operator(clean)
        checks = [
            record
            for record, _, _ in spec.probes(operator, clean, got, expected, Tier.QUICK, spec.check_kinds)
        ]
        counts = operator.compile_count, operator.graph_recaptures, operator.captures
        replayed = operator(poison)
        dc = operator.compile_count - counts[0]
        dr = max(abs(operator.graph_recaptures - counts[1]), abs(operator.captures - counts[2]))
        checks.append(
            CheckRecord(
                "poison_replay_counters",
                abs(dc) + abs(dr),
                0.0,
                dc == dr == 0,
                details=(("delta_compiles", dc), ("delta_recaptures", dr)),
            )
        )
        for key, baseline in got.items():
            replay = replayed[key]
            same = bool(
                np.isfinite(replay).all()
                and (
                    np.array_equal(replay, baseline)
                    if replay.dtype == np.int32
                    else np.allclose(replay, baseline, atol=1e-5, rtol=1e-5)
                )
            )
            checks.append(
                CheckRecord(
                    "padding_isolation." + key, float(not same), 0.0, same, tol_class="same_graph_replay"
                )
            )
    finally:
        wiped = operator.wipe()
    checks.append(CheckRecord("verify_zero_u64", float(not wiped), 0.0, wiped))
    ok = all(record.passed for record in checks)
    records = [asdict(check) for check in checks]
    for record in records:
        if not np.isfinite(record["max_error"]):
            record["max_error"] = None
    return {
        "name": spec.name,
        "shape": dict(spec.default_shape),
        "verdict": "✓" if ok else "✗",
        "replays": operator.replays,
        "checks": records,
    }


def run_numcheck(variant=0, *, seed=30017):
    from .graph_runner import LiveHipGraphDriver

    start = perf_counter()
    results, driver, error = [], None, None
    try:
        with LiveHipGraphDriver() as driver:
            for spec in registry(variant, driver=driver).cases:
                if perf_counter() - start >= 30:
                    break
                results.append(_run_case(spec, seed))
    except (RuntimeError, OSError, ValueError, CalledProcessError) as exc:
        error = f"{type(exc).__name__} {exc}"
    wall_s = perf_counter() - start
    compiles = driver.compile_count if driver is not None else 0
    captures = driver.captures if driver is not None else 0
    recaptures = max(driver.recaptures, captures - len(results)) if driver is not None else 0
    leaked = driver.leaked_bytes if driver is not None else 0
    if error:
        code = ExitCode.INFRA_ERROR
    elif leaked or recaptures or any(case["verdict"] == "✗" for case in results):
        code = ExitCode.NUMERICAL_FAIL
    elif compiles > 1 or wall_s >= 30 or len(results) != len(OPS) or captures != len(results):
        code = ExitCode.INCOMPLETE_BUDGET
    else:
        code = ExitCode.PASS
    verdict = {ExitCode.PASS: "✓", ExitCode.INCOMPLETE_BUDGET: "⊘"}.get(code, "✗")
    return {
        "ok": code == ExitCode.PASS,
        "exit_code": int(code),
        "verdict": verdict,
        "error": error,
        "tier": Tier.QUICK.value,
        "seed": seed,
        "backend": "rocm_hip",
        "variant": variant,
        "cases": results,
        "compile_count": compiles,
        "captures": captures,
        "graph_recaptures": recaptures,
        "leaked_bytes": leaked,
        "wall_s": wall_s,
        "relative_error_floor": 1e-12,
    }
