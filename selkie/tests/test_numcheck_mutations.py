"""Black-box mutation score and raw witness checks for the portable suite."""
from time import perf_counter

import numpy as np
import pytest

from selkie.numcheck.bank import ALL_LANES, make_two_pass_inputs
from selkie.numcheck.cases import CORE_OPS, MUTATIONS, builtin_cases, make_case_operator
from selkie.numcheck.diagnose import classify_failure
from selkie.numcheck.types import CheckRecord, ExitCode


def _trace(case, op):
    values, inactive = case.make_inputs(3, dict(case.default_shape), ALL_LANES)
    clean, poisoned = make_two_pass_inputs(values, inactive)
    calls = [clean, poisoned, clean]
    if case.name == "causal_flash_attn":
        calls.append(dict(clean, p_len=0, s_len=values["q"].shape[1]))
    return [{name: x.copy() for name, x in op(data).items()} for data in calls]


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_mutation_alters_observable_output(mutation):
    """Witness inequivalence independently of any oracle or classification rule."""
    case = next(c for c in builtin_cases() if c.name == MUTATIONS[mutation])
    original = _trace(case, case.make_candidate())
    mutated = _trace(case, make_case_operator(case.name, mutation))
    assert any(not np.array_equal(a[name], b[name])
               for a, b in zip(original, mutated, strict=True) for name in a)


def test_mutation_score_and_blind_localization():
    from selkie.numcheck.runner import run_suite

    assert len(CORE_OPS) == 6 and len(MUTATIONS) == 18
    start = perf_counter()
    clean = run_suite(ops=CORE_OPS, shrink=False)
    elapsed_ms = (perf_counter() - start) * 1000
    assert clean.ok and len(clean.cases) == 6 and not clean.autopsies, clean
    assert elapsed_ms < 100
    for mutation, name in MUTATIONS.items():
        report = run_suite(ops=(name,), mutation=mutation, shrink=False)
        assert report.exit_code == ExitCode.NUMERICAL_FAIL, (mutation, report)
        failure, = report.autopsies
        # Strip everything except the observed check name, statistic and threshold.
        failed = tuple(CheckRecord(c.name, c.metric, c.threshold, False)
                       for c in report.cases[0]["checks"] if not c.passed)
        assert classify_failure(failed) == failure.predicted_class == mutation, failed
    print(f"✓ 18/18 killed, 0/6 false positives, 18/18 blind localizations, clean CPU {elapsed_ms:.3f} ms")


def test_true_subnormals_and_native_ftz():
    case = next(c for c in builtin_cases() if c.name == "norm_swiglu_rope_ce")
    inputs, _ = case.make_inputs(0, dict(case.default_shape), ALL_LANES)
    clean = case.make_candidate()(inputs)
    flushed = make_case_operator(case.name, "subnormal_ftz_cliff")(inputs)
    for key, dtype in (("tiny16", np.float16), ("tiny32", np.float32)):
        values = inputs[key]
        assert values.dtype == dtype
        assert np.all((0 < np.abs(values)) & (np.abs(values) < np.finfo(dtype).tiny))
        assert np.all(clean[key] != 0) and not np.any(flushed[key])


def _delta_checks(op):
    case = next(c for c in builtin_cases() if c.name == "gated_deltanet")
    inputs, _ = case.make_inputs(3, dict(case.default_shape), (0,))
    got, ref = op(inputs), case.make_reference()(inputs)
    records = case.probes(op, inputs, got, ref, "quick", {"invariants"})
    return {record.name: record for record, _, _ in records}


def test_spectral_probe_propagates_candidate_error():
    candidate = make_case_operator("gated_deltanet")

    def op(data):
        if "beta" in data:
            raise RuntimeError("raw delta step unavailable")
        return candidate(data)

    with pytest.raises(RuntimeError, match="raw delta step unavailable"):
        _delta_checks(op)


def test_spectral_probe_detects_skipped_candidate_update():
    candidate = make_case_operator("gated_deltanet")

    def op(data):
        out = candidate(data)
        if "beta" in data:
            assert data["beta"] * (data["k"] @ data["k"]) > 1
            assert not np.any(data["v"])
            out["state"] = data["state"]
        return out

    checks = _delta_checks(op)
    assert {name for name, record in checks.items() if not record.passed} == {"delta_stability"}


@pytest.mark.parametrize("counter", ["graph_recaptures", "compile_count"])
def test_delta_replay_detects_new_graph_work(counter):
    candidate = make_case_operator("gated_deltanet")

    def op(data):
        setattr(op, counter, getattr(op, counter) + 1)
        return candidate(data)

    setattr(op, counter, 0)
    assert not _delta_checks(op)["replay"].passed


@pytest.mark.parametrize("fault,expected", [
    (None, None),
    ("batch_cross_contamination", "batch_isolation"),
    ("cross_episode_stale_state", "episode_reset"),
])
def test_delta_snapshots_reused_output_storage(fault, expected):
    candidate = make_case_operator("gated_deltanet", fault)
    buffers = {}

    def op(data):
        # An adapter may overwrite all prior outputs as soon as it is called.
        for buf in buffers.values():
            buf.fill(0)
        current = candidate(data)
        for key, value in current.items():
            if key not in buffers or buffers[key].shape != value.shape:
                buffers[key] = np.empty_like(value)
            np.copyto(buffers[key], value)
        return buffers

    checks = _delta_checks(op)
    if expected is None:
        assert all(record.passed for record in checks.values())
    else:
        assert not checks[expected].passed


@pytest.mark.parametrize("name,uint,dtype,sign,peak,unit", [
    ("tiny16", np.uint16, np.float16, 0x8000, 1023, 2. ** -24),
    ("tiny32", np.uint32, np.float32, 0x80000000, 8388607, 2. ** -149),
])
def test_subnormal_reference_survives_flushed_native_promotion(name, uint, dtype, sign, peak, unit):
    class FlushingArray(np.ndarray):
        def astype(self, dtype, *args, **kwargs):
            return np.zeros(self.shape, dtype=dtype)

    case = next(c for c in builtin_cases() if c.name == "norm_swiglu_rope_ce")
    inputs, _ = case.make_inputs(0, dict(case.default_shape), (0,))
    bits = np.array([1, sign + 2, peak, sign + peak], dtype=uint)
    inputs[name] = bits.view(dtype).view(FlushingArray)
    candidate, reference = case.make_candidate()(inputs), case.make_reference()(inputs)
    raw = np.array([1., -2., peak, -peak]) * unit
    expected = raw / np.sqrt(np.mean(raw**2) + 1e-6)
    np.testing.assert_array_equal(reference[name], expected)
    assert not np.any(candidate[name])
    probes = case.probes(None, inputs, candidate, reference, "quick", {"invariants"})
    assert [dict(record.details)["input"] for record, _, _ in probes if not record.passed] == [name]
