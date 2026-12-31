"""Joint cost, admission and execution-boundary checks on CPU."""
from dataclasses import replace
from statistics import median
from time import perf_counter_ns

import pytest

import selkie as sk
from selkie.contracts import OrderPolicy, VerificationError
from selkie.dsl import ObservableContract
from selkie.lower import algebraic_exposure, execution_plan, fusion, fusion_cost as cost
from selkie.lower import hw_solver, joint_selection as joint
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.lower.hw_solver import SyncEdgeQuery, SyncStrategy
from selkie.ops import OpKind as K
from selkie.target import SYNTHETIC_M5U_PROFILE as PROFILE
from selkie.tests.test_rewrite_search import check_source

P = cost.load_fusion_cost_profile(PROFILE)
BARRIER = SyncStrategy.DEVICE_BARRIER
POINT = joint.ParetoPoint


@pytest.fixture(scope="module")
def example():
    model = sk.llama3_8b(layers=1)
    regions = fusion.fuse_model(model).ops
    return regions, fusion.estimate_model_cache_pressure(model, PROFILE)


def _hints(region, **values):
    return replace(region, attrs=tuple((dict(region.attrs) | values).items()))


def _pair(example):
    regions, report = example
    first, second = (r for r in regions if r.ops[0].op is K.PositionalEncode)
    return first, second, report


def _attention(example):
    return next(r for r in example[0] if r.ops[0].op is K.GQAAttention)


def test_api_and_source():
    assert {"expose", "select_joint", "Choice", "merge_template_pareto"} <= set(joint.__all__)
    assert joint.select_joint((), PROFILE, None) is None
    check_source(joint, ("selkie.algebra.timeline", "selkie.lower.fusion"))


@pytest.mark.parametrize("builder", [sk.llama3_8b, sk.qwen3_30b_a3b, sk.qwen4_35b_a3b])
def test_joint_runtime(builder):
    spec = builder(layers=1)
    regions = fusion.fuse_model(spec).ops
    report = fusion.estimate_model_cache_pressure(spec, PROFILE)
    expected = joint.select_joint(regions, PROFILE, report)
    joint.validate_epochs(expected.epochs, len(regions))
    timings = []
    for _ in range(31):
        start = perf_counter_ns()
        actual = joint.select_joint(regions, PROFILE, report)
        timings.append((perf_counter_ns() - start) / 1e6)
        assert actual == expected
    print(f"{builder.__name__} median {median(timings):.6f} ms/key")
    assert median(timings) < 5


def test_multilayer_cliff_beats_myopic_split_then_sync(example):
    fp = cost.KernelFootprint(10, 128, 0, 32, 2_000_000, 0, 0, 0, False)
    partial = 1 << 17
    region = _hints(_attention(example), footprint=fp, split_extent=16, partial_bytes_per_split=partial)
    report = replace(example[1], attention_layers=32, headroom_bytes=0,
                     external_cache_pressure_bytes=P.l2_bytes)
    # Price the myopic body without the cross-layer displacement. Then give
    # that split its best synchronization and price both plans identically.
    def price(split, *, isolated=False):
        body = cost.estimate_kernel_body_us(replace(fp, grid_tgs=10 * split), P) + P.issue_us
        if split == 1:
            return body
        body += P.issue_us + P.raw_barrier_us + split * partial / (4e6 * P.vector_tflops)
        if isolated:
            return body
        query = SyncEdgeQuery(producer_grid=10 * split, consumer_grid=10, fan_in=split,
                              n_winners=10, coherent_bytes_per_tg=(partial + 9) // 10,
                              can_fuse_ltw=True)
        sync = hw_solver.select_sync_strategy(PROFILE, query)
        traffic = fusion.price_fusion_candidate(report, PROFILE, partials_per_layer_bytes=partial * split)
        assert traffic.slc_eviction_penalty_us > 0
        return body + sync.estimated_delta_us + traffic.net_delta_us / traffic.layers

    factors = (1, 2, 4, 8, 16)
    myopic = min(factors, key=lambda s: price(s, isolated=True))
    joint_best = joint.select_joint((region,), PROFILE, report)
    assert myopic == 16 and joint_best.split == min(factors, key=price) == 8
    assert joint_best.estimated_us == pytest.approx(price(joint_best.split))
    assert joint_best.estimated_us < price(myopic)
    assert joint.select_joint((_hints(region, max_split=4),), PROFILE, report).split <= 4
    assert joint.select_joint((_hints(region, split_extent=3),), PROFILE, report).split == 1
    assert joint.select_joint((replace(region, order=OrderPolicy.EXACT),), PROFILE, report).split == 1


def test_concurrency_conflicts_and_ownership(example):
    a, b, report = _pair(example)
    concurrent = joint.select_joint((a, b), PROFILE, report)
    assert concurrent.epochs == ((0, 1),) and concurrent.sync is SyncStrategy.NONE_CONCURRENT
    for left, right in ((replace(a, state_writes=("s",)), replace(b, state_reads=("s",))),
                        (replace(a, state_writes=("s",)), replace(b, state_writes=("s",))),
                        (replace(a, state_reads=("s",)), replace(b, state_writes=("s",))),
                        (a, replace(b, inputs=(*b.inputs, a.outputs[0].name))),
                        (a, _hints(b, allow_overlap=False))):
        choice = joint.select_joint((left, right), PROFILE, report)
        assert choice.epochs == ((0,), (1,)) and choice.sync is BARRIER
    for bad in (replace(b, member_indices=a.member_indices), replace(b, outputs=a.outputs),
                _hints(b, ownership_compatible=False), _hints(b, supported=False),
                replace(b, pattern="op:Unknown")):
        with pytest.raises(VerificationError):
            joint.select_joint((a, bad), PROFILE, report)
    with pytest.raises(VerificationError, match="unordered"):
        joint.select_joint((replace(a, inputs=(b.outputs[0].name,)), b), PROFILE, report)
    with pytest.raises(VerificationError, match="reordered"):
        joint.select_joint((replace(b, state_reads=("s",)), replace(a, state_writes=("s",))),
                           PROFILE, report)
    for invalid in (((0, 0),), ((1,), (0,)), ((0,), (), (1,)), ((0,),)):
        with pytest.raises(VerificationError):
            joint.validate_epochs(invalid, 2)


def test_bandwidth_and_hardware_cliffs(example):
    a, b, report = _pair(example)
    fp = cost.KernelFootprint(P.n_cores * 2, 128, 0, 16, 1 << 20, 0, 0, 0, False)
    pair = tuple(_hints(r, footprint=fp) for r in (a, b))
    assert joint.select_joint(pair, PROFILE, report).epochs == ((0,), (1,))
    for kw in (dict(tg_mem_bytes=P.tg_mem_bytes + 1), dict(tg_mem_bytes=16385),
               dict(regs_per_thread=P.max_regs_per_thread + 1), dict(tmem_cols=P.tmem_cols + 1),
               dict(threads_per_tg=P.max_threads_per_group + 1)):
        with pytest.raises(VerificationError):
            joint.select_joint((_hints(a, footprint=replace(fp, **kw), base_footprint=fp),), PROFILE, report)
    # Individually feasible groups cannot be colocated.
    big = replace(fp, tg_mem_bytes=P.tg_mem_bytes, dram_read_bytes=0)
    pair = tuple(_hints(r, footprint=big) for r in (a, b))
    assert joint.select_joint(pair, PROFILE, report).epochs == ((0,), (1,))


def test_fallback_and_injected_sync_api(monkeypatch, example):
    queries = (SyncEdgeQuery(has_raw_or_waw=False),
               SyncEdgeQuery(has_raw_or_waw=False, combined_bw_gbs=1e9),
               SyncEdgeQuery(has_raw_or_waw=False, has_war=True),
               SyncEdgeQuery(can_fuse_sram_chain=True),
               SyncEdgeQuery(can_fuse_sram_chain=True, consumer_sram_bytes=1 << 30),
               SyncEdgeQuery(can_fuse_ltw=True, producer_grid=8, fan_in=8),
               SyncEdgeQuery(can_fuse_ltw=True, producer_grid=1, fan_in=8),
               SyncEdgeQuery(can_fuse_ltw=True, producer_grid=8, fan_in=8, all_to_all_broadcast=True),
               SyncEdgeQuery(can_fuse_ltw=True, producer_grid=8, fan_in=8, coherent_bytes_per_tg=1 << 28))
    for q in queries:
        menu = joint._fallback_sync_strategies(PROFILE, q)
        baseline = hw_solver.select_sync_strategy(PROFILE, q)
        assert BARRIER in {d.strategy for d in menu} and len(menu) <= 5
        winner = min(menu, key=lambda d: d.estimated_delta_us)
        assert winner.strategy is baseline.strategy
        assert winner.estimated_delta_us == pytest.approx(baseline.estimated_delta_us)
    monkeypatch.delattr(hw_solver, "enumerate_sync_strategies", raising=False)
    regions, report = example
    expected = joint.select_joint(regions, PROFILE, report)
    calls = []

    def injected(profile, query):
        calls.append(query)
        return tuple(reversed(joint._fallback_sync_strategies(profile, query)))

    monkeypatch.setattr(hw_solver, "enumerate_sync_strategies", injected, raising=False)
    assert joint.select_joint(regions, PROFILE, report) == expected
    assert any(q.fan_in > 1 for q in calls) and any(not q.has_raw_or_waw for q in calls)
    a, b, report = _pair(example)
    dependent = _hints(replace(b, inputs=(*b.inputs, a.outputs[0].name)), can_fuse_sram_chain=True)
    assert joint.select_joint((a, dependent), PROFILE, report).sync is SyncStrategy.SINGLE_TG_SRAM_CHAIN


def test_pareto_multiplicity_and_global_eviction(example):
    curves = ((POINT(6), POINT(2, 1000), POINT(5, 1500)), (POINT(3), POINT(2, 2000)))
    front = joint.merge_template_pareto(curves, (3, 2))
    assert front == (POINT(24), POINT(12, 3000), POINT(10, 7000))
    report = replace(example[1], external_cache_pressure_bytes=P.l2_bytes, headroom_bytes=0)
    priced = joint.merge_template_pareto(curves, (3, 2), pressure=report, profile=PROFILE)
    for a, b in zip(front, priced, strict=True):
        pressure = fusion.price_fusion_candidate(report, PROFILE, partials_per_layer_bytes=a.partial_bytes,
                                                  layers=1)
        assert b.estimated_us == pytest.approx(a.estimated_us + pressure.net_delta_us)
    assert joint.merge_template_pareto(((POINT(1), POINT(.99, 1 << 24)),), (1,),
                                       pressure=report) == (POINT(1),)
    curve = tuple(POINT(100 - i, i) for i in range(100))
    bounded = joint.merge_template_pareto((curve,) * 4, (1, 2, 4, 8))
    assert len(bounded) == 64 and bounded[0] == POINT(1500) and bounded[-1] == POINT(15, 1485)
    for n, limit in ((5, 64), (1, 65), (1, 0)):
        with pytest.raises(VerificationError):
            joint.merge_template_pareto((curve,) * n, (1,) * n, max_points=limit)


def test_compiled_plan_and_exposure_boundary():
    spec = sk.llama3_8b(layers=1)
    contract = ObservableContract("decode_step", 1)
    result = joint.expose(spec, contract, profile=PROFILE)
    assert isinstance(result, algebraic_exposure.TemplateExposureResult)
    assert result.witness_count == 0
    cert, = result.certificates
    assert cert.cost_profile == algebraic_exposure.cost_profile_from_target(PROFILE)
    sliced = specialize_causal_slice(spec, contract)
    compiled = sk.compile_model_metal4(spec, buckets=(1,)).execution_plan
    execution_plan.verify_execution_plan(compiled)
    execution_plan.verify_execution_plan(compiled.with_epochs(compiled.epochs))
    with pytest.raises(VerificationError, match="physical ownership proof"):
        execution_plan.apply_algebraic_exposure_to_plan(compiled, sliced, cert)
    # Retain the source weight names and individual state owners. The
    # certified decode contract leaves the executable tape unchanged.
    def reconstruct(model, source, exposure):
        assert source == sliced and exposure == cert and not exposure.rewrites
        tape = sk.compile_model_metal4(model, buckets=(1,), enabled_rules=(),
                                      ar_inplace=False, pack_state_slabs=False).execution_plan
        return tape, tape

    dense, _ = reconstruct(spec, sliced, cert)
    execution_plan.verify_execution_plan(dense)
    applied = execution_plan.apply_algebraic_exposure_to_plan(
        dense, sliced, cert, _reconstruct=reconstruct)
    execution_plan.verify_execution_plan(applied)
    assert applied == dense
