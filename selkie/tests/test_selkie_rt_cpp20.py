"""Differential and lifecycle tests for the native serving boundary."""
from dataclasses import asdict, astuple, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import struct
import sys
from threading import Barrier, Event, Thread
from time import perf_counter_ns
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from selkie.backends.metal4.whole_m5u_serving import (
    WholeM5UServingRuntime, default_m5u_whole_chip_fabric,
)
from selkie.backends.selkie_rt import RtWipeReceipt, SelkieRtSession, load_selkie_rt_ext
from selkie.backends.selkie_rt.build_ext import build_tracked_ext, build_and_run_sanitizer_test
from selkie.runtime import (
    FrozenSlaCaps, FrozenTier0Config, SpecCurve, UnifiedWholeChipServer,
    allocate_ragged_trees, frozen_plan_from_fabric, simulate_n_engine_completion,
    verify_and_load_frozen_plan,
)
from selkie.runtime import frozen_plan, whole_chip_conc as wc
from selkie.speculate.tier0 import ByteTable, Tier0Speculator
from selkie.tests import test_whole_chip_conc as measured
from selkie.tests.test_unified_whole_m5u_serving import M1, M8, CPU, ANE, SP32, ANE_RECEIPT

F = default_m5u_whole_chip_fabric()
PLAN = frozen_plan_from_fabric(F)
WIDTHS = (1, 4, 8, 12, 16)
ROLES = ("gpu", "accel", "cpu")


@pytest.fixture(scope="module")
def ext():
    return build_tracked_ext()


def section(data, optional):
    core = data[68:]
    directory = struct.pack("<4sIII4sIII", b"CORE", 0, 84, len(core),
                            b"NEXT", optional, 84+len(core), 3)
    body = directory + core + b"new"
    return data[:16] + struct.pack("<I", 2) + sha256(body).digest() + body


def signed(body):
    payload = {k: v for k, v in body.items() if k != "payload_sha256"}
    digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return json.dumps(dict(payload, payload_sha256=digest))


def test_wire_contract(ext):
    p = frozen_plan_from_fabric(F, extensions={"z": "value", "a": {"v": 1}})
    raw, text = p.to_binary(), p.to_canonical_json()
    assert raw[:4] == b"SRTP" and raw[20:52] == sha256(raw[52:]).digest()
    assert raw[68:].decode() == text
    for data in (text, raw, section(raw, 1)):
        loaded = verify_and_load_frozen_plan(data)
        assert loaded == p and loaded.to_binary() == raw
        r = ext.verify_frozen_plan(data)
        assert r["valid"] and r["payload_sha256"] == p.payload_sha256
        assert r["primary_engine_id"] == "gpu" and r["engine_count"] == 3
    body = json.loads(text)
    assert ext.verify_frozen_plan(signed(dict(body, extras={"future": 2}, extensions={"q": [1]})))["valid"]
    invalid = [section(raw, 0), raw[:12], signed(dict(body, abi_version=2)),
               signed(dict(body, engines=body["engines"]*2)),
               signed(dict(body, chip_bw_gbs=math.inf)), signed(dict(body, chip_bw_gbs=math.nan)),
               json.dumps(dict(body, payload_sha256="")),
               signed(dict(body, tier0=dict(body["tier0"], max_pages=-1))),
               signed(dict(body, sla=dict(body["sla"], max_unsatisfied_gpu_waits=0)))]
    for i in (0, 4, 8, 16, 20, 52, 61, 70, len(raw)-1):
        invalid.append(raw[:i] + bytes([raw[i] ^ 1]) + raw[i+1:])
    for data in invalid:
        with pytest.raises(ValueError):
            verify_and_load_frozen_plan(data)
        assert not ext.verify_frozen_plan(data)["valid"]
        if isinstance(data, bytes):
            with pytest.raises(ValueError):
                ext.Session(data)
    source = Path(frozen_plan.__file__).read_text().lower()
    assert not any(t in source for t in
                   "m5 apple ane metal nvidia h100 b200 cuda tpu v6e sme h17g ultra darwin mps mlx coreml iosurface sparse_moe".split())


def tree_dict(result):
    return dict(asdict(result), nodes_by_stream=tuple(tuple(astuple(n) for n in nodes)
                                                      for nodes in result.nodes_by_stream))


def test_ragged_exact(ext):
    assert ext.abi_info()["tracked"] and ext.abi_info()["allocation_probe"] == 1
    rng = random.Random(441)
    for i in range(120):
        curves = [SpecCurve(a) for a in (0, 1, .5, .81, .81000000001, .025)]
        curves += [SpecCurve(rng.random(), (.5, .25, .75), rng.random(), rng.randint(1, 16))]
        opts = dict(branching_factor=rng.choice((1, 2, 3, 7, 19)), sibling_share=rng.choice((0, .25, 1)),
                    allow_branching=i % 4 != 0, lut_bins=rng.choice((2, 101, 128)))
        if i % 2:
            opts.update(max_nodes_by_stream=(1, 3, 2, 8, 11, 7, 16), max_path_by_stream=(8, 2, 3, 5, 6, 4, 1),
                        max_depth_cap=rng.randrange(8))
        budget = rng.randint(7, 112)
        assert ext.kkt_allocate_ragged(curves, budget, **opts) == tree_dict(
            allocate_ragged_trees(curves, budget, **opts))
        assert ext.last_kkt_alloc_count() == 0
    with pytest.raises(ValueError):
        ext.kkt_allocate_ragged([SpecCurve()]*65, 65)


def compare(ext, f, jobs, merge=False, limit=1.08):
    data = asdict(f)
    assert ext.conc_predict_n_rates(data, jobs) == wc.predict_n_engine_rates(f, jobs)
    assert ext.conc_simulate_completion(data, jobs) == simulate_n_engine_completion(f, jobs)
    if len(jobs) < 2:
        return
    a, b = jobs[:2]
    def _strip_translation(rates):
        assert (rates["s_cache_a"], rates["s_cache_b"], rates["s_walker_a"],
                rates["s_walker_b"], rates["cliff_guarded"]) == (1.0, 1.0, 1.0, 1.0, False)
        return {k: v for k, v in rates.items()
                if k not in ("s_cache_a", "s_cache_b", "s_walker_a", "s_walker_b", "cliff_guarded")}

    assert ext.conc_predict_joint(data, asdict(a), b) == _strip_translation(
        asdict(wc.predict_joint_rates(f, a, b)))
    sched = asdict(wc.decide_whole_chip_schedule(f, a, b, mergeable=merge))
    sched["rates"] = _strip_translation(sched["rates"])
    assert ext.conc_decide_schedule(data, a, b, merge) == sched
    assert ext.conc_admit_bg(data, a, jobs[1:], limit) == asdict(
        wc.admit_bg_engines(f, a, jobs[1:], max_primary_stretch=limit))


def test_all_measured_points(ext, monkeypatch):
    # Reuse the literal calibration inputs, including repeated observations.
    seen = []

    def score(f, cases):
        for jobs, _ in cases:
            compare(ext, f, jobs)
            seen.append(jobs)
        return wc.evaluate_joint_f_mape(f, cases)

    monkeypatch.setattr(measured, "evaluate_joint_f_mape", score)
    measured.test_whole_chip_joint_f_mape_and_all_13_s1b_points()
    assert len(seen) == 13


def test_concurrency_edges(ext):
    for jobs in ((), (M1,), (M1, replace(M1, shares_cold_weights=True)), (M8, M8),
                 (M1, replace(CPU.demand, chunk_ms=6), ANE.demand),
                 (M1, replace(ANE.demand, dram_gbs=1500)), (M1, CPU.demand, ANE.demand)):
        compare(ext, F, jobs, True)
        compare(ext, replace(F, handoff_spatial_us=4000), jobs)
    for cap in (1, 80, 132):
        e = replace(F.engines[0], has_core_partitioning=True, unit_cap=cap, staging_cap_bytes=512)
        f = replace(F, engines=(e,), requires_explicit_staging=cap == 1)
        for reserved in (0, 20, cap):
            compare(ext, f, (replace(M1, reserved_units=reserved), M8))
        compare(ext, f, (replace(M8, staging_bytes=513), M1))
    rng = random.Random(82)
    for _ in range(100):
        group = tuple(replace(rng.choice((M1, M8, ANE.demand, CPU.demand)),
                              chunk_ms=rng.choice((0, .75, 1, 3.4)), dram_gbs=rng.random()*800)
                      for _ in range(rng.randint(2, 6)))
        compare(ext, F, group, limit=2.0)


def test_unified_and_renaming(ext):
    names = {"gpu": "left", "cpu": "other", "accel": "right"}
    renamed = replace(F, engines=tuple(replace(e, engine_id=names[e.engine_id]) for e in F.engines))
    jobs = (M1, CPU.demand, ANE.demand)
    opaque = tuple(replace(d, engine_id=names[d.engine_id]) for d in jobs)
    assert ext.conc_predict_n_rates(F, jobs) == ext.conc_predict_n_rates(renamed, opaque)
    compare(ext, renamed, opaque)
    with SelkieRtSession(frozen_plan_from_fabric(renamed), tracked=True) as s:
        bg = tuple(replace(c, engine_id=names[c.engine_id], demand=d) for c, d in zip((CPU, ANE), opaque[1:]))
        assert s.plan_tick(primary_demand=opaque[0], bg_candidates=bg)["bg_admitted"] == ("other", "right")
    for ram in (0, 100):
        p = frozen_plan_from_fabric(F, sla=FrozenSlaCaps(ram_budget_bytes=ram))
        server = UnifiedWholeChipServer(F, ram_budget_bytes=ram)
        with SelkieRtSession(p, tracked=True) as s:
            scenarios = [
                {}, dict(bg_candidates=(CPU, ANE)), dict(primary_demand=M1, bg_candidates=(SP32, CPU, ANE)),
                dict(primary_demand=M8, bg_candidates=(CPU, CPU, ANE)),
                dict(primary_demand=M1, bg_candidates=(replace(CPU, engine_id="bad"),
                     replace(CPU, engine_id="accel"), CPU, CPU)),
                dict(primary_demand=M1, sibling_demand=replace(M1, solo_ms=8.8),
                     bg_candidates=(ANE, replace(CPU, demand=replace(CPU.demand, dram_gbs=200.)))),
                dict(primary_demand=M1, sibling_demand=replace(M1, solo_ms=2.), bg_candidates=(CPU,)),
            ]
            scenarios += [dict(primary_demand=replace(M8, shares_cold_weights=True), sibling_demand=M8,
                               sibling_mergeable=b, merged_solo_ms=3.7, bg_candidates=(ANE,)) for b in (True, False)]
            for opts in scenarios:
                opts.update(active_ram_bytes=25, primary_ram_bytes=35)
                ref = server.plan_tick(1., **opts)
                got = s.plan_tick(1., **opts)
                assert got["primary_mode"] == ref.primary.mode
                assert got["bg_plans"] == tuple(c.chunk_id for c in ref.bg_plans)
                for key in got.keys() - {"primary_mode", "bg_plans", "bg_admitted"}:
                    assert got[key] == getattr(ref, key), key
                assert s.last_alloc_count() == 0


def reference(sampled=False):
    # Empty pieces disable all lexical and byte sources, preserving the real
    # occurrence index, candidate pooling, observation and ranking code.
    return Tier0Speculator(ByteTable([b""]*512), terminal_ids=(511,), mode="coupled" if sampled else "greedy")


def query_pair(s, ref, root, v=None, recent=None):
    got = s.tier0_candidates(root, v, recent)
    assert s.last_alloc_count() == 0
    expected = ref.candidates(root, v, recent)
    assert [c[:3] for c in got] == [c[:3] for c in expected]
    for c, d in zip(got, expected):
        assert c[3] == pytest.approx(d.survival, abs=2e-6) if v is not None else c[3] == d.survival
    actual = s.tier0_propose_plans(root, WIDTHS, v, recent)
    assert s.last_alloc_count() == 0
    plans = ref.propose_plans(root, WIDTHS, root_u=v, recent_u=recent, include_laws=False)
    assert actual.keys() == plans.keys()
    for w, plan in plans.items():
        tokens, parents, width, route, forecast, tags = actual[w]
        assert (tokens, parents, width, route, tags) == (
            plan.tokens, plan.parents, plan.width, plan.route, plan.source_tags)
        assert forecast == pytest.approx(plan.forecast_el, abs=2e-5 if v is not None else 1e-12)
    return got


@pytest.mark.parametrize("sampled", (False, True))
def test_exact_and_calibration(ext, sampled):
    ref = reference(sampled)
    p = frozen_plan_from_fabric(F, tier0=FrozenTier0Config(prior_miss_sampled=sampled, vocab_size=512))
    with SelkieRtSession(p, terminal_ids=(511,), tracked=True) as s:
        rng = random.Random(91)
        for seq in ([1]*50, [1, 2, 3, 4, 5]*16, [1, 2, 9, 1, 2, 8, 1, 2, 9]*8,
                    rng.choices(range(6), k=250)):
            for page in ([1, 2, *range(20)], [1, 2, 8, 511, 1, 2, 7]):
                ref.register_page(page)
                s.register_page(page)
            for token in seq:
                query_pair(s, ref, token)
                ref.commit(token)
                s.tier0_commit(token)
                assert s.last_alloc_count() == 0
            ref.commit(511)
            s.tier0_commit(511)
            assert not s.tier0_candidates(2)
            assert not s.tier0_candidates(511)


@pytest.mark.parametrize("case", ("anchor", "hybrid", "veto", "common"))
def test_centered_omp(ext, case):
    ref = reference()
    eye = np.eye(128, dtype=np.float32)
    with SelkieRtSession(PLAN, tracked=True) as s:
        for page, n in enumerate((61, 63)):
            ids = [4, 50+page, 9+int(case == "veto" and page == 1), *range(70+page*64, 70+page*64+n-3)]
            if case == "common":
                ids[10:22] = [50+page]*12
            vecs = eye[page*64:page*64+n]
            ref.register_page(ids, vecs)
            s.register_page(ids, vecs if page else vecs.tobytes())
        s.finalize_pages()
        ref.finalize_pages()
        ref.commit(4)
        s.tier0_commit(4)
        v = eye[1] if case == "anchor" else eye[1]+.94*eye[65]
        got = query_pair(s, ref, 360, v, np.stack([v]*8))
        assert [x[1] for x in got] == {"anchor": ["anchor"], "hybrid": ["hybrid"]*2}.get(case, [])
        for token in (360, 9, 75, 22, 23, 24, 25, 26):
            ref.commit(token)
            s.tier0_commit(token)
        assert ref.refresh_due()
        assert query_pair(s, ref, 361, eye[86])[0][1] == "anchor"
        assert RtWipeReceipt(**s.tier0_wipe()).clean
        assert not s.tier0_candidates(361, eye[86])


def mocks(ext, barrier=False, ns=0, **faults):
    gate = ext.create_test_barrier(3) if barrier else None
    return {name: ext.create_mock_engine_vtable(name, ns, i, barrier_capsule=gate, **faults.get(name, {}))
            for i, name in enumerate(ROLES)}


def immutable(x):
    if isinstance(x, MappingProxyType):
        for v in x.values():
            immutable(v)
    elif isinstance(x, tuple):
        for v in x:
            immutable(v)
    else:
        assert x is None or isinstance(x, (str, int, float, bool))


def test_tracked_workers_and_overlap(ext):
    kwargs = dict(primary_demand=M1, bg_candidates=(CPU, ANE), tier0_root=1,
                  kkt_curves=(SpecCurve(.8), SpecCurve(.51)), kkt_row_budget=16)
    with SelkieRtSession(PLAN, tracked=True, **mocks(ext, True, 10000)) as s:
        for t in [0, 1, 2]*10+[0]:
            s.tier0_commit(t)
        s.reset_alloc_counter()
        r = s.run_tick(**kwargs)
        immutable(r)
        assert r["tier0_candidates"] and r["overlap_ms"] > 0
        assert r["kkt_plan"] == tree_dict(allocate_ragged_trees(kwargs["kkt_curves"], 16))
        assert r["heap_allocs"] == s.last_alloc_count() == 0
        assert r["union_ms"] == pytest.approx((r["end_ns"]-r["start_ns"])*1e-6)
        b = s.run_ticks_batch(200, **kwargs)
        assert b["all_ok"] and b["overlap_ms_p50"] > 0
        assert b["heap_allocs_total"] == b["heap_allocs_max"] == 0
        immutable(b)
    report = s.close()
    immutable(report)
    assert report["all_clean"] and report["arena"]["wiped_bytes"] > 0
    assert all(x["clean"] for x in report["engines"].values())
    assert not s.is_quarantined() and s.is_closed()


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("fault", ("fail_run", "fail_wipe", "fail_verify_nonzero", "fail_drain"))
def test_faults(ext, role, fault):
    value = 37 if fault == "fail_verify_nonzero" else True
    engines = mocks(ext, True, **{role: {fault: value}})
    s = SelkieRtSession(PLAN, tracked=True, **engines).open_episode()
    if fault in ("fail_run", "fail_drain"):
        with pytest.raises(RuntimeError):
            s.run_ticks_batch(5)
    else:
        s.run_tick()
    report = s.close()
    assert report["quarantined"] and s.is_quarantined() and s.is_closed()
    assert report["arena"]["clean"]
    assert report["verify_zero_u64"] == (37 if fault == "fail_verify_nonzero" else 0)
    assert all(report["engines"][k]["clean"] for k in ROLES if k != role)
    for fn in (s.run_tick, s.open_episode):
        with pytest.raises(RuntimeError):
            fn()


@pytest.mark.parametrize("fault", (dict(wipe_fail=True), dict(verify_nonzero=91)))
def test_arena_fault(ext, fault):
    s = SelkieRtSession(PLAN, tracked=True, terminal_ids=(99,), **mocks(ext)).open_episode()
    s.inject_arena_fault(**fault)
    with pytest.raises(ValueError):
        s.tier0_commit(99)
    report = s.close()
    assert report["verify_zero_u64"] == fault.get("verify_nonzero", 0)
    assert report["quarantined"] and not report["arena"]["clean"]
    assert all(x["clean"] for x in report["engines"].values())
    with pytest.raises(RuntimeError):
        s.run_tick()


def test_timeout_and_context_exit(ext):
    p = frozen_plan_from_fabric(F, sla=FrozenSlaCaps(tick_timeout_ms=.01))
    s = SelkieRtSession(p, tracked=True, **mocks(ext, ns=2000000)).open_episode()
    start = perf_counter_ns()
    with pytest.raises(RuntimeError):
        s.run_tick()
    assert perf_counter_ns()-start >= 2000000
    assert s.close()["quarantined"]
    with pytest.raises(RuntimeError, match="teardown"):
        with SelkieRtSession(PLAN, tracked=True, **mocks(ext, gpu=dict(fail_wipe=True))):
            pass
    with pytest.raises(ValueError):
        with SelkieRtSession(PLAN, tracked=True) as s:
            s.plan_tick(max_unsatisfied_gpu_waits=2)
    assert s.is_quarantined()


@pytest.mark.parametrize("fail", (False, True))
def test_python_adapter(ext, fail):
    barrier = Barrier(3, timeout=3)
    drained, wiped = set(), []

    class Engine:
        def __init__(self, name):
            self.name = name

        def submit(self, args):
            return args["tick_id"]

        def wait(self, ticket, timeout):
            barrier.wait()
            drained.add(self.name)
            if fail and self.name == "cpu":
                raise KeyboardInterrupt
            return dict(checksum=ticket, output_tokens=(4, 6))

        def wipe(self):
            wiped.append((self.name, drained.copy()))
            if fail and self.name == "gpu":
                raise RuntimeError
            return dict(verified_zero=True, verify_zero_u64=0, allocation_count=0,
                        residency_detached=True, live_resources=0, quarantined=False)

        def device_info(self):
            return dict(healthy=True)

    s = SelkieRtSession(PLAN, tracked=True, **{k: Engine(k) for k in ROLES}).open_episode()
    if fail:
        with pytest.raises(RuntimeError):
            s.run_tick()
    else:
        r = s.run_tick()
        assert r["cpu_result"]["output_tokens"] == (4, 6)
        assert r["accel_result"]["checksum"] == 1
    assert s.close()["quarantined"] == fail
    assert wiped == [(k, set(ROLES)) for k in ROLES]
    with SelkieRtSession(PLAN, tracked=True, cpu=lambda: 101) as s:
        assert s.run_tick()["cpu_result"]["checksum"] == 101


def test_gil_and_exclusive_session(ext):
    started = Event()
    observations = []

    def observer():
        started.wait()
        try:
            s.plan_tick()
        except RuntimeError:
            observations.append("busy")

    with SelkieRtSession(PLAN, tracked=True, gpu=ext.create_mock_engine_vtable("gpu", 200000, sleep=True)) as s:
        thread = Thread(target=observer)
        thread.start()
        started.set()
        assert s.run_ticks_batch(200)["all_ok"]
        thread.join()
        assert observations == ["busy"]


def test_latency():
    module = load_selkie_rt_ext()
    opts = dict(primary_demand=M1, bg_candidates=(CPU, ANE))
    with SelkieRtSession(PLAN, **mocks(module)) as s:
        s.run_ticks_batch(25, **opts)
        native = s.run_ticks_batch(500, **opts)
    bridge = SimpleNamespace(max_unsatisfied_gpu_waits=1, lanes=2, mode=SimpleNamespace(value="burst_d4_autonomous"),
                             run_autonomous_burst=lambda inputs, depth: 1, close=lambda: ANE_RECEIPT)
    times = []
    with WholeM5UServingRuntime(UnifiedWholeChipServer(F), ane_bridge=bridge) as runtime:
        for _ in range(500):
            start = perf_counter_ns()
            plan = runtime.server.plan_tick(0., **opts)
            runtime.run_tick(plan, gpu_fn=lambda: 1, ane_inputs=(1,), cpu_fn=lambda: 1)
            times.append((perf_counter_ns()-start)*.001)
    times.sort()
    print(f"500 ticks, C++ p50 {native['p50_us']} µs p99 {native['p99_us']} µs, "
          f"Python p50 {times[250]} µs p99 {times[495]} µs")
    if sys.platform.startswith("linux"):
        assert native["p50_us"] < 25 and native["p99_us"] < 50


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux sanitizer builds")
@pytest.mark.parametrize("mode", ("asan_ubsan", "tsan"))
def test_sanitizer(mode):
    assert build_and_run_sanitizer_test(mode).returncode == 0


def test_reference_cycle_and_independent_cleanup(ext):
    import gc
    import weakref

    wiped = []

    class Cyclic:
        def submit(self, args):
            return 1

        def wait(self, ticket, timeout):
            return ticket

        def wipe(self):
            wiped.append(True)
            return dict(verified_zero=True, verify_zero_u64=0, allocation_count=0,
                        residency_detached=True, live_resources=0, quarantined=False)

        def device_info(self):
            return dict(healthy=True)

    callback = Cyclic()
    weak = weakref.ref(callback)
    callback.owner = SelkieRtSession(PLAN, tracked=True, cpu=callback).open_episode()
    del callback
    gc.collect()
    assert weak() is None and wiped == [True]


def test_bad_inputs_quarantine(ext):
    for bad in (np.ones((3, 2), np.float32), [[1., float("nan")]], b"x"):
        s = SelkieRtSession(PLAN, tracked=True).open_episode()
        with pytest.raises(ValueError):
            s.register_page([1], bad)
        assert s.close()["quarantined"]
    s = SelkieRtSession(PLAN, tracked=True, arena_bytes=128)
    with pytest.raises(ValueError):
        s.open_episode()
    assert s.is_quarantined() and s.close()["arena"]["verified_zero"]


def test_combined_failures(ext):
    s = SelkieRtSession(PLAN, tracked=True, **mocks(
        ext, True, gpu={"fail_run": True}, accel={"fail_wipe": True},
        cpu={"fail_verify_nonzero": 2})).open_episode()
    s.inject_arena_fault(verify_nonzero=4)
    with pytest.raises(RuntimeError):
        s.run_tick()
    report = s.close()
    assert report["verify_zero_u64"] == 6 and report["quarantined"]
    assert report["engines"]["gpu"]["clean"]
    assert not report["engines"]["accel"]["clean"]
    assert not report["engines"]["cpu"]["clean"]
    assert report["arena"]["verify_zero_u64"] == 4
