"""Deterministic time and resource limits."""
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from selkie.numcheck.budget import BudgetGovernor, TIER_BUDGETS
from selkie.numcheck.invariants import check_episode_wipe, check_pad_poison
from selkie.numcheck.registry import CPUAdapter, NumcheckRegistry, default_registry
from selkie.numcheck.report import dumps, format_report, loads, resolve_exit_code
from selkie.numcheck.runner import run_suite
from selkie.numcheck.types import CheckRecord, ExitCode, Tier


class Clock:
    now = 0.

    def __call__(self):
        return self.now


@pytest.mark.parametrize("tier", list(Tier))
def test_reserves_and_caps(tier):
    clock = Clock()
    b = TIER_BUDGETS[tier]
    g = BudgetGovernor(b, clock=clock)
    assert g.remaining_s() == b.wall_s
    work = b.wall_s - b.shrink_reserve_s - b.report_reserve_s
    assert g.remaining_for_checks_s() == work
    assert g.can_start_check(work) and not g.can_start_check(work + 1e-5)
    for i in range(b.max_new_compiles):
        assert g.can_start_check(needs_compile=True)
        g.record_compile(.1)
    assert not g.can_start_check(needs_compile=True)
    for i in range(b.extra_static_shapes):
        assert g.can_start_check(is_extra_static=True)
        g.record_extra_static(.1)
    assert not g.can_start_check(is_extra_static=True)
    assert g.can_start_check()
    clock.now = work
    assert not g.can_start_check() and g.remaining_s() == b.report_reserve_s + b.shrink_reserve_s
    clock.now += b.shrink_reserve_s
    assert g.remaining_s() == b.report_reserve_s
    clock.now += b.report_reserve_s + 1
    assert g.remaining_s() == g.remaining_for_checks_s() == 0.


def test_seconds_independently_limit_compile_and_static():
    b = TIER_BUDGETS["standard"]
    g = BudgetGovernor(b)
    g.record_compile(b.compile_s)
    assert not g.can_start_check(needs_compile=True)
    assert g.can_start_check(is_extra_static=True)
    g.record_extra_static(b.extra_static_s - .5)
    assert not g.can_start_check(.51, is_extra_static=True)
    assert g.can_start_check(.5, is_extra_static=True)
    g.record_extra_static(.6)
    assert g.skipped


def test_timeout_never_passes_and_failure_precedence():
    report = run_suite(budget_s=0.)
    assert report.exit_code == 3 and report.status == "skipped_due_to_budget"
    assert not report.ok and report.skipped and "⊘" in format_report(report)
    assert resolve_exit_code(True, True, True) == 1
    assert resolve_exit_code(False, True, True) == 4
    assert resolve_exit_code(False, False, True) == 3
    assert resolve_exit_code() == 0


@pytest.mark.parametrize("wipe", [True, False])
def test_compile_accounted_once_wipe_and_timeout(wipe):
    clock = Clock()
    calls = []

    class Compiled(CPUAdapter):
        def info(self):
            return {"needs_compile": True}

        def run_case(self, spec, **kwargs):
            clock.now += .25
            fn = spec.make_candidate()

            def run(x):
                calls.append(x)
                clock.now += .25
                return fn(x)

            run.wipe = lambda: wipe
            return run

    registry = default_registry().register_backend("compiled", Compiled)
    names = ("shortlist_dw_prefix", "quant_gemm")
    r = run_suite(registry=registry, backend="compiled", ops=names, clock=clock,
                  checks=("forward", "poison"), max_new_compiles=1)
    assert r.cost.compile_count == 1 and r.cost.compile_ms == 250
    assert r.cost.first_exec_ms == r.cost.warm_exec_total_ms == 250
    assert r.cost.wall_ms == 750 and r.cost.launches == len(calls) == 2
    assert r.skipped == names[1:]
    assert r.exit_code == (3 if wipe else 1)


@pytest.mark.parametrize("count, seconds", [(2, .25), (1, TIER_BUDGETS[Tier.QUICK].compile_s + 0.5)])
def test_unannounced_setup_compiles_charge_count_and_time(count, seconds):
    clock = Clock()

    class Unexpected(CPUAdapter):
        compiles = 7

        def info(self):
            return {"needs_compile": False, "compile_count": self.compiles}

        def run_case(self, spec, **kwargs):
            clock.now += seconds
            self.compiles += count
            return spec.make_candidate()

    name = "shortlist_dw_prefix"
    registry = default_registry().register_backend("unexpected", Unexpected)
    report = run_suite(registry=registry, backend="unexpected", ops=(name,), clock=clock,
                       max_new_compiles=1)
    assert report.cost.compile_count == count and report.cost.compile_ms == seconds * 1000
    assert name in report.skipped and report.exit_code == ExitCode.INCOMPLETE_BUDGET
    assert not report.ok and report.status == "skipped_due_to_budget"


def test_cold_failure_does_not_recompile_to_shrink():
    report = run_suite(mutation="oob_pad_poison_read", cold=True)
    assert report.exit_code == ExitCode.NUMERICAL_FAIL and report.repros[0].cli_command
    assert report.cost.packed_cases == 1


def test_numeric_failure_survives_deadline_and_later_exception():
    clock = Clock()
    base = default_registry().get_case("shortlist_dw_prefix")

    def faulty(x):
        clock.now += TIER_BUDGETS[Tier.QUICK].wall_s
        return {key: value + 1 for key, value in base.make_reference()(x).items()}

    spec = replace(base, make_candidate=lambda: faulty)
    registry = NumcheckRegistry((spec,)).register_backend("cpu", CPUAdapter)
    report = run_suite(registry=registry, clock=clock)
    assert report.failures and report.skipped and report.exit_code == ExitCode.NUMERICAL_FAIL

    def broken(x):
        raise RuntimeError("failed launch")

    registry = NumcheckRegistry((replace(spec, make_candidate=lambda: broken),))
    report = run_suite(registry=registry.register_backend("cpu", CPUAdapter))
    assert report.status == "infra_error" and report.exit_code == 4
    assert "failed launch" in report.cases[0]["error"] and report.cost.launches == 1


def test_json_nonfinite_round_trip():
    check = CheckRecord("nonfinite", math.inf, 1., False, np.float32(-np.inf),
                        details=(("x", np.nan),))
    text = dumps(check)
    raw = json.loads(text)
    assert raw["metric"] == {"__nonfinite__": "inf"}
    assert raw["max_error"] == {"__nonfinite__": "-inf"}
    assert raw["details"][0][1] == {"__nonfinite__": "nan"}
    restored = loads(text)
    assert restored["metric"] == math.inf and restored["max_error"] == -math.inf
    assert math.isnan(restored["details"][0][1])


def _run_operator(name, operator, **options):
    spec = replace(default_registry().get_case(name), make_candidate=lambda: operator)
    registry = NumcheckRegistry((spec,)).register_backend("cpu", CPUAdapter)
    return run_suite(registry=registry, shrink=False, **options)


@pytest.mark.parametrize("failed_reset", range(4))
def test_each_reset_must_succeed_even_with_identical_outputs(failed_reset):
    outcomes = iter(i != failed_reset for i in range(4))
    result = check_episode_wipe(lambda x: x, lambda: next(outcomes), np.ones(2), np.zeros(2))
    assert not result.passed and not dict(result.details)["resets_ok"]
    assert list(outcomes) == []


@pytest.mark.parametrize("timeout", [False, True])
def test_intermediate_wipe_failure_latched_across_success_and_timeout(timeout):
    clock = Clock()
    resets = []
    op = default_registry().get_case("gated_deltanet").make_candidate()

    class Candidate:
        def __call__(self, data):
            return op(data)

        def wipe(self):
            resets.append(len(resets) > 0)
            if timeout:
                clock.now = TIER_BUDGETS[Tier.QUICK].wall_s + 1.
            return resets[-1]

    report = _run_operator("gated_deltanet", Candidate(), clock=clock)
    assert resets[0] is False and resets[-1] is True
    assert bool(report.skipped) == timeout
    assert report.exit_code == ExitCode.NUMERICAL_FAIL
    wipe, = [r for r in report.cases[0]["checks"] if r.name == "wipe"]
    assert not wipe.passed and wipe.metric == 1


@pytest.mark.parametrize("overrun_on", [1, 2])
def test_deadline_drains_later_outputs_before_stopping(overrun_on):
    clock = Clock()
    base = default_registry().get_case("shortlist_dw_prefix").make_candidate()
    calls = []

    def op(inputs):
        output = base(inputs)
        calls.append(1)
        if len(calls) == overrun_on:
            clock.now = TIER_BUDGETS[Tier.QUICK].wall_s + 1.
            output["prefix"][:, -1] += 1
        return output

    report = _run_operator("shortlist_dw_prefix", op, clock=clock, checks=("forward", "poison"))
    assert len(calls) == overrun_on
    assert report.skipped and report.exit_code == ExitCode.NUMERICAL_FAIL
    assert report.autopsies[0].worst_coord.output_index == 1


@pytest.mark.parametrize("counter", ["compile_count", "graph_recaptures"])
def test_pass_two_detects_lazy_compile_or_recapture(counter):
    base = default_registry().get_case("shortlist_dw_prefix").make_candidate()

    class Lazy:
        compile_count = graph_recaptures = calls = 0

        def __call__(self, inputs):
            self.calls += 1
            if self.calls == 2:
                setattr(self, counter, 1)
            return base(inputs)

    report = _run_operator("shortlist_dw_prefix", Lazy(), checks=("poison",))
    assert report.exit_code == ExitCode.NUMERICAL_FAIL
    assert getattr(report.cost, counter) == 1
    assert report.failures[0].check_name == "poison_replay_counters"
    assert sum(dict(report.autopsies[0].evidence[0].details).values()) == 1

    def identity(inputs):
        setattr(identity, counter, getattr(identity, counter, 0) + 1)
        return inputs["x"]

    assert not check_pad_poison(identity, {"x": np.ones(2)}, {}).passed


def test_discrete_forward_rejects_rounded_float_ids():
    ids = np.array([2**53 + 1], np.int64)
    base = default_registry().get_case("shortlist_dw_prefix")
    spec = replace(base, make_reference=lambda: lambda x: {"ids": ids},
                   make_candidate=lambda: lambda x: {"ids": ids.astype(float)})
    registry = NumcheckRegistry((spec,)).register_backend("cpu", CPUAdapter)
    report = run_suite(registry=registry, checks=("forward",), shrink=False)
    assert report.exit_code == ExitCode.NUMERICAL_FAIL
    assert report.failures[0].check_name == "forward.ids"


def test_graph_counter_reported_by_adapter_during_replay():
    class Capture(CPUAdapter):
        captures = 0

        def info(self):
            return {"graph_recaptures": self.captures}

        def run_case(self, spec, **kwargs):
            op = spec.make_candidate()

            def run(inputs):
                if not np.isfinite(inputs["prefix"]).all():
                    self.captures += 1
                return op(inputs)

            return run

    registry = default_registry().register_backend("capture", Capture)
    report = run_suite(registry=registry, backend="capture", ops=("shortlist_dw_prefix",),
                       shrink=False)
    assert report.exit_code == 1 and report.cost.graph_recaptures == 1
    assert report.failures[0].check_name == "poison_replay_counters"
