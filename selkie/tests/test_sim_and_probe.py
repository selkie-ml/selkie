"""CPU checks of the probe, prediction and offline search contracts."""
from dataclasses import FrozenInstanceError, replace
import json
from math import isfinite
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import pytest

from selkie import optimize as public_optimize
from selkie._schedule import Schedule as CanonicalSchedule
from selkie.backends.metal_common.probe_driver import _plan, _profile
from selkie.calibrate import (Observation, ResidualRecord, check_physics_gap, cross_validate,
                              evaluate_observations, fit_calibration, log_residual)
from selkie.contracts import OrderPolicy
from selkie.models import sparse_decoder
from selkie.optimize import BackendRunner, optimize
from selkie.probe import (ProbeDriver, SyntheticProbeDriver,
                          get_probe_driver, join_delta, probe, register_probe_driver)
from selkie.schedule import Schedule, load_v4
from selkie.sim import OpSpec, SelkieSim, check_guardrails, pareto_front
from selkie.target import (CalibrationCoeffs, HARDWARE_PROFILES, PhysicsGapAlert,
                           SYNTHETIC_M5U_PROFILE as P, TargetProfile,
                           cache_plateau_gbs, detect_cache_knee)


def test_json_and_fingerprint():
    driver = get_probe_driver("synthetic")
    assert isinstance(driver, ProbeDriver)
    p, rows = driver.probe()
    assert p == P and p.key == driver.device_key()
    for value in (p.key, p, rows[0], p.joins[-1], CalibrationCoeffs(p.key)):
        restored = type(value).from_dict(json.loads(json.dumps(value.to_dict())))
        assert value == restored
        assert hash(value) == hash(restored)
    fp = p.key.fingerprint_sha256()
    assert len(fp) == 64
    assert fp == TargetProfile.from_dict(p.to_dict()).key.fingerprint_sha256()
    for field, change in (("driver", "new"), ("flags", ("-O3",)), ("partition", "half"),
                          ("probe_rev", 2), ("cores", 64)):
        assert replace(p.key, **{field: change}).fingerprint_sha256() != fp
    assert p.matrix_rate("s8") == 24 and p.matrix_rate("bf16_32") == 18
    with pytest.raises(KeyError):
        p.matrix_rate("unsupported")
    with pytest.raises(FrozenInstanceError):
        p.issue_us = 0
    for args in (dict(issue_us=0), dict(dram_rw_gbs=float("inf")), dict(alu_f32_tops=float("nan")),
                 dict(matrix_tops=[("s8", 1)]), dict(max_threads=True), dict(has_pdl=True),
                 dict(measurement_basis="peak"), dict(cache_gbs=None)):
        with pytest.raises(ValueError):
            replace(p, **args)
    for args in (dict(family_beta=(("dense", .499),)), dict(host_us=(("full", -1),)),
                 dict(cache_fraction=.86), dict(overlap_rho=(("siblings", 1.01),))):
        with pytest.raises(ValueError):
            CalibrationCoeffs(P.key, **args)


def test_fingerprinted_cache_and_force(tmp_path):
    class CountingDriver(SyntheticProbeDriver):
        calls = 0

        def probe(self):
            self.calls += 1
            return super().probe()

    driver = CountingDriver()
    register_probe_driver("counting", lambda: driver)
    assert probe("counting", cache_dir=tmp_path) == P
    path = tmp_path / (P.key.fingerprint_sha256() + ".json")
    assert json.loads(path.read_text()) == P.to_dict()
    assert probe(driver, cache_dir=tmp_path) == P and driver.calls == 1
    path.write_text(json.dumps(HARDWARE_PROFILES["a100_sm80"].to_dict()))
    assert probe(driver, cache_dir=tmp_path) == P and driver.calls == 2
    assert probe(driver, cache_dir=tmp_path, force=True) == P and driver.calls == 3


def test_replay_metal_estimator_on_cpu():
    # Alter the intercept of each timing. Paired two-point slopes must be invariant.
    driver = SyntheticProbeDriver()
    samples = []
    for _ in range(7):
        start = perf_counter_ns()
        p, rows = driver.probe()
        samples.append(perf_counter_ns()-start)
    assert median(samples) < 5_000_000
    assert (p, rows) == driver.probe()
    assert all(row.valid and row.synthetic and row.checksum for row in rows)
    with pytest.raises(ValueError, match="raw_wide"):
        _profile(p.key, (1024, 32768), p.ram_bytes, rows)
    # The portable fixture covers one-group issue only. Generate a matched
    # wide pair with a distinct issue slope to catch accidental subtraction
    # of the narrow control from the wide RAW chain.
    wide = []
    for r in rows:
        if r.kind == "dispatch":
            extra = 700*r.dispatches
            wide.append(replace(r, shape=(p.key.cores*256, 256), variant=r.variant+"_wide",
                                read_bytes=r.read_bytes*p.key.cores*256,
                                write_bytes=r.write_bytes*p.key.cores*256,
                                gpu_ns=tuple(ns+extra for ns in r.gpu_ns),
                                wall_ns=tuple(ns+extra for ns in r.wall_ns)))
    rows = tuple(r for r in rows if r.variant != "raw") + tuple(wide)
    _, recipes = _plan(p.key.cores)
    assert sorted((r.kind, r.shape, r.variant, r.blocks, r.dispatches, r.passes,
                   r.read_bytes, r.write_bytes, r.ops) for r in rows) == sorted(t for t, _ in recipes)
    assert len([r for r in rows if r.kind == "slc" and r.dispatches == 1]) == 24
    shifted = tuple(replace(r, gpu_ns=tuple(ns + 100000 for ns in r.gpu_ns))
                    if r.kind != "dram" else r for r in rows)
    actual = _profile(p.key, (1024, 32768), p.ram_bytes, shifted)
    assert actual.cache_bytes == 64 << 20
    for name in ("dram_read_gbs", "dram_write_gbs", "dram_rw_gbs", "cache_gbs",
                 "bw_coh_1tg_gbs", "alu_f32_tops", "issue_us", "serial_drain_us",
                 "scope_us", "enc_switch_us"):
        assert getattr(actual, name) == pytest.approx(getattr(p, name), rel=1e-5)
    expected_rates = dict(p.matrix_tops)
    expected_rates.update({name+"_reload": .75*rate for name, rate in p.matrix_tops})
    assert dict(actual.matrix_tops) == pytest.approx(expected_rates, rel=1e-5)
    assert len(actual.joins) == 24
    for j, expected in zip(actual.joins, p.joins, strict=True):
        assert j.delta_us == pytest.approx(expected.delta_us, abs=1e-9)
        assert j.removed_us == pytest.approx(actual.issue_us + actual.serial_drain_us)


def test_no_knee_on_noisy_sweep():
    assert detect_cache_knee(P.cache_sweep) == 64 << 20
    assert detect_cache_knee(((1, 200), (2, 150), (3, 200), (4, 110))) is None
    sweep = ((1, 200), (2, 180), (3, 150))
    assert detect_cache_knee(sweep) == 1
    assert detect_cache_knee(sweep, ((180, 210), (170, 190), (120, 160))) is None
    assert detect_cache_knee(((1, 110), (2, 99), (3, 98))) is None
    assert cache_plateau_gbs((), None) is None


def test_last_level_cache_separates_two_hot_tiers():
    footprints = (2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
    rates = (3202, 4689, 4641, 2491, 2265, 2065, 1980, 2107, 1977, 1733, 1264, 915)
    sweep = tuple((mib << 20, rate) for mib, rate in zip(footprints, rates))
    knee = detect_cache_knee(sweep)
    assert knee == 128 << 20
    assert cache_plateau_gbs(sweep, knee) == 2065
    for p in HARDWARE_PROFILES.values():
        assert detect_cache_knee(p.cache_sweep) == p.cache_bytes
        assert cache_plateau_gbs(p.cache_sweep, p.cache_bytes) == p.cache_gbs


@pytest.mark.parametrize(("phase", "edges"), [
    ("iso_moe_nvfp4_44v", 43*5), ("iso_attn_48v_4k", 47*5), ("iso_dense_proj6_oproj", 95*2),
])
def test_isolated_phase_serial_edges(phase, edges):
    sim = SelkieSim(replace(P, serial_drain_us=5.75))
    args = (8, 4096, "greedy", 1.)
    serial = sim.predict(phase+"_serial", *args)
    independent = sim.predict(phase+"_indep", *args)
    assert serial-independent == pytest.approx(edges*5.75/1000)


def test_single_token_round_has_no_speculative_joins():
    sim = SelkieSim(P)
    single = sim.simulate_round(1, 2048, "greedy", 1.)
    assert single.get("joins_ms", 0.) == pytest.approx(0.)
    assert single.get("draft_ms", 0.) == pytest.approx(0.)
    assert single["serial_drain_ms"] > 0
    assert sim.simulate_round(4, 2048, "greedy", 2.)["joins_ms"] != 0


def test_streaming_rate_uses_reload_ceiling_once():
    tile = "s8_16x64x256_reload"
    for reload, expected in ((12., 12.), (30., 24.)):
        p = replace(P, matrix_tops=P.matrix_tops+((tile, reload),))
        s = SelkieSim(p)
        for family in ("dense", "lm_head", "draft"):
            cost = s.op_cost(OpSpec(family, 80, 2304*64, M=4, K=2304, N=64))
            assert cost.matrix_us == pytest.approx(2*16*2304*64/(1e6*expected*cost.eta_pipe))
        # A 576-wide split uses nine 64-wide steps with the same measured
        # M/N tile. A different measured K must not lose the reload ceiling.
        short = CanonicalSchedule(tile_k=64, split_k=4)
        cost = s.op_cost(OpSpec("dense", 80, 2304*64, M=4, K=2304, N=64, schedule=short))
        assert cost.eta_pipe == pytest.approx(9/10.5)
        assert cost.matrix_us == pytest.approx(2*16*2304*64/(1e6*expected*cost.eta_pipe))
        assert s.projection_us(4, 2304, 135*64, 4) == pytest.approx(
            s.projection_us(4, 2304, 135*64, 4, schedule=short))


def test_reload_and_draft_traffic_reach_round_costs():
    # A slow reload control makes the streaming bound visible even on the
    # normally bandwidth-limited head. Single-token GEMV uses no matrix tile.
    base = SelkieSim(P)
    slow = SelkieSim(replace(P, matrix_tops=P.matrix_tops+(("s8_16x64x256_reload", 3.),)))
    args = (2048, "greedy", 1.)
    assert slow.predict("full", 1, *args) == pytest.approx(base.predict("full", 1, *args))
    for width in (4, 8):
        regular = base.simulate_round(width, *args)
        limited = slow.simulate_round(width, *args)
        for family in ("dense_ms", "lm_head_ms", "draft_ms"):
            assert limited[family] > regular[family]
        assert regular["router_ms"] > 0 and regular["loopmix_ms"] > 0
        longer = base.simulate_round(width, 4096, "greedy", 1.)
        assert longer["draft_ms"] > regular["draft_ms"]
        assert longer["dense_ms"] == pytest.approx(regular["dense_ms"])


def test_five_arm_identity_and_crossover():
    p, rows = SyntheticProbeDriver().probe()
    for j in p.joins:
        shape = (j.fanin, j.domains, j.partial_bytes)
        arms = {r.variant: median(r.gpu_ns)/1000 for r in rows if r.kind == "ltw" and r.shape == shape}
        measured = join_delta(j.family, *shape, j.reducers, **arms, H0=j.removed_us)
        assert measured.delta_us == pytest.approx(arms["J"] - arms["Q"])
        assert measured.delta_us == pytest.approx(j.bypass_us+j.election_us+j.collapse_us-j.removed_us)
        assert p.ltw_delta_us(*shape) == pytest.approx(j.delta_us)
    assert p.ltw_delta_us(4, 135, 2048) < 0
    assert p.ltw_delta_us(12, 36, 2048) < 0
    assert 39 < p.ltw_delta_us(3126, 1, 64) < 63
    s = SelkieSim(p)
    assert 39 < s.delta_ltw(32, 8, 4*3*130*4, reduction="global", rows=4) < 63
    assert 39 < s.delta_ltw(32, 8, 8*3*130*4, reduction="draft", rows=8) < 63
    # The two nucleus receipts have small positive costs, both below 1 µs.
    assert 0 < s.delta_ltw(32, 8, 65*5*4, reduction="nucleus") < 1
    assert replace(p, bw_coh_1tg_gbs=20).ltw_delta_us(3126, 1, 64) > p.ltw_delta_us(3126, 1, 64)


def test_tiny_router_does_not_inherit_large_stripe_saving():
    anchor = next(j for j in P.joins if (j.fanin, j.domains) == (16, 1))
    slow_stripe = replace(anchor, collapse_us=anchor.collapse_us-15, delta_us=anchor.delta_us-15)
    base = replace(P, joins=(anchor,))
    altered = replace(P, joins=(slow_stripe,))
    assert altered.ltw_delta_us(16, 1, 4096) == pytest.approx(slow_stripe.delta_us)
    # Only 32 bytes are folded per arrival in the router, versus 4096 in the probe.
    change = altered.ltw_delta_us(16, 1, 32) - base.ltw_delta_us(16, 1, 32)
    assert -15*32/4096 <= change <= 0


def test_realized_rates_wave_and_compute_equations():
    s = SelkieSim(P)
    op = OpSpec("dense", 81, 900000, 200000, 400000, P.cache_bytes//2-500, 1000,
                M=17, N=1024, K=512, schedule=Schedule(split_k=2))
    c = s.op_cost(op)
    assert c.slc_hit == pytest.approx(.5)
    assert c.memory_us == pytest.approx(
        (400000 / P.dram_rw_gbs + 500000 / P.dram_read_gbs + 200000 / P.cache_gbs) / 1000)
    assert c.matrix_ops == 2*32*512*1024
    assert c.eta_pipe == pytest.approx(1/2.5)
    assert c.compute_us == pytest.approx(c.matrix_ops/(1e6*24*c.eta_pipe))
    assert c.waves == 2
    assert c.us == pytest.approx(.43 + 160/81*max(c.compute_us, c.memory_us))
    assert s._drain(10) == pytest.approx(.065)
    read_bytes = round(1000 * P.dram_read_gbs)
    write_bytes = round(1000 * P.dram_write_gbs)
    assert s.op_cost(OpSpec("read", 80, read_bytes)).us == pytest.approx(1.43)
    assert s.op_cost(OpSpec("write", 80, 0, write_bytes)).us == pytest.approx(1.43)
    assert SelkieSim(replace(P, cache_bytes=None, cache_gbs=None)).op_cost(op).slc_hit == 0
    a, b = OpSpec("x", 80, 10 * read_bytes), OpSpec("y", 80, 0, alu_ops=26e7)
    # Two full heavy waves cannot co-reside, even for disjoint resources.
    # Both 10 us bodies and both 0.43 us issues remain at full overlap.
    assert s.epoch_us((a, b), 0) == pytest.approx(20.86)
    assert s.epoch_us((a, b), 1) == pytest.approx(20.86)
    # The second DRAM stream pays the calibrated bandwidth contention cost.
    assert s.epoch_us((a, a), 1) == pytest.approx(.86 + 10 + 10 / P.knowledge.sync.bw_concurrency_cap)
    with pytest.raises(ValueError):
        SelkieSim(P, CalibrationCoeffs(replace(P.key, abi=2)))


@pytest.mark.parametrize(("gate", "params"), [
    ("G1", dict(consumer_grid=32, producer_grid=64)),
    ("G2", dict(consumer_planes=3)), ("G2", dict(panels=135)),
    ("G2", dict(carrier_bytes=17, eager_bytes=8)), ("G2", dict(repeat_us=3, saved_us=5)),
    ("G3", dict(partial_width=33)), ("G4", dict(live_bytes=17 << 20)),
    ("G5", dict(bindings=P.max_bindings+1)), ("G6", dict(reassociate=True)),
    ("G6", dict(poison_safe=False)),
    ("G7", dict(sibling_grids=(160, 160), combined_gbs=1.15 * P.dram_read_gbs + 1)),
    ("G8", dict(sibling_grids=(87*4, 48*4), packed_grid=135*4)),
])
def test_guardrail_rejection(gate, params):
    report = check_guardrails(P, **params)
    assert not report.passed and report.failures == (gate,)


def test_guardrail_acceptance():
    assert check_guardrails(P, sibling_grids=(160, 160), combined_gbs=1.15 * P.dram_read_gbs).passed
    assert check_guardrails(P, panels=128, consumer_planes=1, carrier_bytes=16,
                            eager_bytes=8, repeat_us=2.5, saved_us=5).passed
    assert check_guardrails(P, sibling_grids=(87*4, 48*4), packed_grid=135*4, split_win=True).passed


def test_simulator_throughput_and_sensitivity():
    s = SelkieSim(P)
    samples = []
    for i in range(500):
        start = perf_counter_ns()
        r = s.simulate_round(8, 2048+i, "greedy", 2.)
        samples.append((perf_counter_ns()-start)/1000)
    assert median(samples) < 1000
    assert r["gpu_ms_per_round"]*r["gpu_tok_s"] == pytest.approx(2000)
    g = s.sensitivity(8, 2048, "greedy", 2.)
    assert g["E_L"]["elasticity_tok_s"] == pytest.approx(1.)
    assert g["serial_drain_us"]["d_ms_dp"] > 0
    assert g["dram_read_gbs"]["d_ms_dp"] < 0
    assert all(isfinite(v["elasticity_ms"]) for v in g.values())


def test_alert_boundary_and_numeric_log(tmp_path):
    o = Observation("private-receipt", "full", 4, 2048, "private-domain", 2., 1.)
    for pred in (.85, 1.15, 1.):
        assert check_physics_gap(o, pred, {}) is None
    assert check_physics_gap(replace(o, actual_ms=.05), .06, {}) is None
    alert = check_physics_gap(o, 1.16, {"moe": .2, "dense": .9})
    assert isinstance(alert, PhysicsGapAlert) and alert.dominant_term == "dense"
    assert PhysicsGapAlert.from_dict(alert.to_dict()) == alert
    log_residual(tmp_path/"residuals", ResidualRecord.from_observation(o, 1.16))
    saved = json.loads((tmp_path/"residuals").read_text())
    assert all(type(x) in (float, int) for x in saved.values())
    assert saved["abs_err_us"] == pytest.approx(160.)


def test_regularized_fit_and_whole_receipt_holdouts():
    s = SelkieSim(P)
    rows = []
    for i in range(9):
        m = (1, 4, 8)[i % 3]
        t = s.predict("full", m, 2048, "greedy", 1)
        rows.append(Observation(str(i//3), "full", m, 2048, "greedy", 1., t*1.06, t*1.06+1))
    coeffs = fit_calibration(P, rows)
    assert .25 <= coeffs.cache_fraction <= .85
    assert dict(coeffs.host_us)["full"] == pytest.approx(1000.)
    assert coeffs.beta("unseen") == 1.
    for factor in (.01, 20.):
        fit = fit_calibration(P, [replace(o, actual_ms=o.actual_ms*factor) for o in rows])
        assert all(.5 <= v <= 1.35 for _, v in fit.family_beta)
    calibrated = SelkieSim(P, coeffs)
    assert evaluate_observations(calibrated, rows)["mape_pct"] < evaluate_observations(s, rows)["mape_pct"]
    r = calibrated.simulate_round(4, 2048, "greedy", 1)
    assert r["wall_ms_per_round"] - r["gpu_ms_per_round"] == pytest.approx(1.)
    cv = cross_validate(P, rows, "receipt")
    assert len(cv["folds"]) == 3 and cv["n"] == 9
    changed = [replace(o, actual_ms=o.actual_ms*2) if o.receipt == "0" else o for o in rows]
    assert cross_validate(P, changed, "receipt")["folds"]["0"]["coeffs"] == cv["folds"]["0"]["coeffs"]


def test_family_holdout_and_weighted_rounds():
    s = SelkieSim(P)
    times = [s.predict("full", m, 2048, "greedy", 2.) for m in (1, 8)]
    o = Observation("one", "full", 8, 2048, "greedy", 2., (times[0]+3*times[1])/4,
                    buckets=((1, 1), (8, 3)))
    isolated = replace(o, phase="iso_attn_48v_4k_serial", family="attention",
                       buckets=(), actual_ms=3., ctx=4096)
    assert evaluate_observations(s, [o])["mape_pct"] < 1e-10
    cv = cross_validate(P, [o, isolated], "family")
    assert set(cv["folds"]) == {"full", "attention"}
    assert dict(cv["folds"]["full"]["coeffs"]["family_beta"])["dense"] == pytest.approx(1.)


def test_tables_and_pareto():
    assert Schedule is CanonicalSchedule
    for p in HARDWARE_PROFILES.values():
        if p.key.arch == "apple10":
            table = load_v4(p)
            assert table.sku == p.key.sku and table.version == 4
            assert isinstance(table.incumbent.proj6, Schedule)
            with pytest.raises(FrozenInstanceError):
                table.flash_splits = 0
    assert pareto_front([(1., 20, 1), (2., 20, 1), (2., 10, 1)]) == [0, 2]


def test_optimizer_end_to_end(tmp_path):
    from selkie.model_sim import calibrated_draft_profile
    with calibrated_draft_profile(sparse_decoder(max_len=2048)):
        class Runner:
            def compile_and_verify(self, plan):
                return plan.physical_plan is not None

            def benchmark_abba(self, incumbent, candidate, *, blocks):
                assert blocks == 8
                return incumbent.gpu_ms_per_round, .7*candidate.gpu_ms_per_round

        spec = sparse_decoder(max_len=2048)
        assert isinstance(Runner(), BackendRunner)
        result = public_optimize(spec, target="synthetic", runner=Runner(),
                                 residual_log_path=tmp_path/"measurements")
        assert result.profile == P
        assert result.incumbent.visit_classes == (tuple(range(48)),)
        assert len(result.candidates) == 4 and result.candidates[0] == result.incumbent
        assert result.incumbent.gpu_ms_per_round == pytest.approx(SelkieSim(P).predict("full", 8, 2048, "greedy", 1))
        assert result.best in result.candidates[1:] and result.pareto_frontier
        assert len(result.alerts) == len(result.residuals) == 3
        assert result.search_ms < 50
        assert all(plan.peak_ram_bytes <= .90*P.ram_bytes for plan in result.candidates)
        with pytest.raises(ValueError):
            optimize(spec, P, max_ram_bytes=1024)
        with pytest.raises(ValueError):
            optimize(SimpleNamespace(order=OrderPolicy.BOUNDED, visits=spec.visits), P)


def test_nax_peak_plan_shaders_and_profile_extraction():
    from selkie.backends.metal_common.probe_driver import _HEADER, _NAX_PEAK_TILES, _shaders
    from selkie.target import ProbeMeasurement

    shader_src = _shaders()
    assert "kernel void burn_alu(" in _HEADER and "kernel void burn_alu(" in shader_src
    expected_peaks = {f"{dt}_{m}x{n}x{k}_indep8" for dt, m, n, k, *_ in _NAX_PEAK_TILES}
    for name in expected_peaks:
        assert f"kernel void {name}(" in shader_src
    _, base_recipes = _plan(80)
    _, peak_recipes = _plan(80, include_nax_peak=True)
    assert not any(t[2] == "peak_indep8" for t, _ in base_recipes)
    peak_shapes = {t[1] for t, _ in peak_recipes if t[0] == "matrix" and t[2] == "peak_indep8"}
    expected_by_shape = {
        (32, 64, 256, 8): ("s8_32x64x256_indep8", 260.0),
        (32, 64, 256, 4): ("s8_i4_32x64x256_indep8", 235.0),
        (32, 32, 64, 16): ("bf16_32x32x64_indep8", 132.0),
    }
    assert peak_shapes == set(expected_by_shape)
    # Replay synthetic probe rows plus synthetic NAX peak measurements through _profile.
    driver = SyntheticProbeDriver()
    p, rows = driver.probe()
    wide = [replace(r, shape=(p.key.cores * 256, 256), variant=r.variant + "_wide",
                    read_bytes=r.read_bytes * p.key.cores * 256,
                    write_bytes=r.write_bytes * p.key.cores * 256,
                    gpu_ns=tuple(ns + 700 * r.dispatches for ns in r.gpu_ns),
                    wall_ns=tuple(ns + 700 * r.dispatches for ns in r.wall_ns))
            for r in rows if r.kind == "dispatch"]
    rows = tuple(r for r in rows if r.variant != "raw") + tuple(wide)
    extra_rows = []
    for (kind, shape, variant, blocks, dispatches, passes, r_b, w_b, ops), _ in peak_recipes:
        if variant == "peak_indep8":
            _, want = expected_by_shape[shape]
            ns = int(round(100_000 + ops / (want * 1e3)))
            extra_rows.append(ProbeMeasurement(
                kind, shape, variant, blocks, dispatches, passes, r_b, w_b, ops,
                (ns,) * 7, (ns,) * 7, 1, True, True,
            ))
    actual = _profile(p.key, (1024, 32768), p.ram_bytes, rows + tuple(extra_rows))
    rates = dict(actual.matrix_tops)
    for _, (name, want) in expected_by_shape.items():
        assert rates[name] == pytest.approx(want, rel=1e-3)
