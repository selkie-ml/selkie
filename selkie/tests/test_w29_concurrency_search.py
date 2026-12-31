"""CPU checks for resource pricing, sibling discovery and verified Metal emission."""
from dataclasses import replace

import pytest

import selkie as sk
from selkie.contracts import VerificationError
from selkie.hw_knowledge import SyncGraphCapability, hw_with_runtime_overlay
from selkie.ir import discover_sibling_epochs, materialize_sibling_epochs
from selkie.lower.execution_plan import verify_execution_plan
from selkie.lower.physical_ir import verify_sibling_state_order
from selkie.lower.stagger import select_stagger_sync_mechanism
from selkie.model_sim import _gpu_reachable
from selkie.optimize import materialize_concurrent_plan
from selkie.sim import OpSpec, SelkieSim

M5 = sk.REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
QKV = ("l0.q_proj", "l0.k_proj", "l0.v_proj")
GU = ("l0.gate_proj", "l0.up_proj")


@pytest.mark.parametrize("q", [2048, 4096])
def test_compute_bound_prefill(q):
    sim = SelkieSim(M5)
    # Four and a half matrix waves leave room for half a wave of DMA.
    matrix = OpSpec("dense", 360, 32 << 20, M=q, N=4096, K=4096)
    dma = OpSpec("norm", 40, q * 4096 * 2)
    cost = sim.op_cost(matrix)
    assert cost.matrix_us > 5 * cost.memory_us
    assert sim.epoch_us((matrix, dma), 1) == pytest.approx(cost.us + M5.issue_us)
    assert sim.epoch_net_delta_us((matrix, dma), 1, barrier="none") < 0


def test_dram_contention_and_drains():
    sim = SelkieSim(M5, runtime="direct_m4")
    moe = OpSpec("moe", 80, 100 << 20)
    t = sim.op_cost(moe).memory_us
    assert t > 15
    assert sim.epoch_us((moe, moe), 1) == pytest.approx(2 * sim.profile.issue_us + t + t / .85)
    assert sim.epoch_net_delta_us((moe, moe), 1) > 0
    assert sim.epoch_drain_us("exec_war") == pytest.approx(2.08)
    assert sim.epoch_drain_us() == pytest.approx(2.7925)
    hw = hw_with_runtime_overlay(M5.knowledge, issue_us=M5.issue_us,
                                 serial_drain_us=M5.serial_drain_us, exec_war_drain_us=1.75)
    assert hw.sync.effective_exec_war_drain_us == pytest.approx(1.75)
    assert sim.epoch_drain_us("none") == 0
    with pytest.raises(ValueError):
        sim.epoch_drain_us("bad")
    for ops, rho in [((), 1), ((moe,), -1), ((moe,), 2)]:
        with pytest.raises(ValueError):
            sim.epoch_us(ops, rho)


@pytest.mark.parametrize("family", ["q_map_a8", "activate_gu_masked", "router"])
def test_light_activation_overlap(family):
    sim = SelkieSim(M5)
    cached = OpSpec(family, 40, 4 << 20, reusable_bytes=4 << 20)
    scalar = OpSpec("norm", 40, 0, alu_ops=2e6 * M5.alu_f32_tops)
    assert sim.op_cost(cached).dram_bytes == 0
    for rho in (.5, 1.):
        delta = sim.epoch_net_delta_us((cached, scalar), rho, barrier="none")
        assert delta == pytest.approx(-rho * min(sim.op_cost(op).us - M5.issue_us
                                                for op in (cached, scalar)))
        assert delta < 0


def test_residency_and_wave_tail():
    sim = SelkieSim(M5)
    full = OpSpec("x", 80, 0, latency_us=2)
    assert sim.epoch_us((full, full), 1) == pytest.approx(4 + 2*M5.issue_us)
    a = replace(full, grid=60)
    assert sim.epoch_us((a, a), 1) == pytest.approx(4 + 2*M5.issue_us)
    half = replace(a, grid=40)
    assert sim.epoch_us((half, half), 1) == pytest.approx(2 + 2*M5.issue_us)
    shared = SelkieSim(replace(M5, residency=(("heavy", 2),)))
    a = replace(a, grid=120)
    assert shared.epoch_us((a, a), 1) == pytest.approx(2 + 2*M5.issue_us)


def test_split_sync_capabilities():
    sync = M5.knowledge.sync
    assert sync.effective_has_intra_encoder_concurrency and not sync.has_graph_fork_join
    assert sync.fork_join_event_us == 25.2 and not sync.has_pdl
    assert not replace(sync, has_concurrent_epochs=False).effective_has_intra_encoder_concurrency
    old = sync.to_dict()
    for key in ("has_intra_encoder_concurrency", "has_graph_fork_join", "fork_join_event_us"):
        del old[key]
    assert SyncGraphCapability.from_dict(old) == replace(sync, fork_join_event_us=0.)
    for invalid in (dict(has_intra_encoder_concurrency=1), dict(has_graph_fork_join=None),
                    dict(fork_join_event_us=-1)):
        with pytest.raises(ValueError):
            replace(sync, **invalid)
    for target, pdl in (("h100_sm90", True), ("a100_sm80", False)):
        hw = sk.REFERENCE_TARGET_PROFILES[target].knowledge
        assert not hw.sync.effective_has_intra_encoder_concurrency
        assert hw.sync.has_graph_fork_join and hw.sync.has_pdl is pdl
        assert hw.sync.fork_join_event_us == hw.sync.event_us
        if pdl:
            assert select_stagger_sync_mechanism(hw).tag == "pdl_dual_wave_overlap"


@pytest.mark.parametrize("builder,kwargs,groups", [
    (sk.llama3_8b, dict(layers=1), (QKV, GU)),
    # The model verifier caps width at eight. Exercise 2048 and 4096 matrix rows in batches.
    (sk.llama3_8b, dict(layers=1, max_batch=256, max_len=64), (QKV, GU)),
    (sk.llama3_8b, dict(layers=1, max_batch=512, max_len=64), (QKV, GU)),
    (sk.qwen3_30b_a3b, dict(layers=1), (QKV,)),
    (sk.qwen4_35b_a3b, dict(layers=1), (("l0.qkv", "l0.z", "l0.a", "l0.b"),
                                       ("l0.shared_expert_gate", *GU))),
])
def test_discovery_and_physical_search(builder, kwargs, groups):
    model = builder(**kwargs)
    discovered = discover_sibling_epochs(model)
    assert set(groups) <= set(discovered[0])
    scheduled = materialize_sibling_epochs(model)
    assert materialize_sibling_epochs(scheduled) == scheduled
    sk.verify_static_isolation(scheduled)
    verify_sibling_state_order(scheduled, [g for visit in discovered for g in visit])
    result = sk.optimize(model, "m5_ultra_80c", speculative_ms=(model.max_verify_m,), top_k=5)
    candidate = next(c for c in result.candidates if c.concurrent_pairs)
    assert not candidate.executable and candidate.physical_plan is None
    plan = materialize_concurrent_plan(model, M5, candidate)
    sk.verify_plan(plan, M5)
    assert set(groups) <= {w.op_ids for w in plan.windows if w.concurrent}


def test_three_way_simulation_and_dependencies():
    model = sk.llama3_8b(layers=1)
    names = (("q_proj", "k_proj", "v_proj"),)
    report = sk.simulate_model(model, M5, concurrent_pairs=names)
    assert report.concurrent_pairs == names
    with pytest.raises(ValueError, match="dependent"):
        sk.simulate_model(model, M5, concurrent_pairs=(("q_proj", "o_proj"),))


def test_contended_feed_forward_keeps_only_profitable_attention_group():
    model = sk.llama3_8b(layers=1, max_verify_m=1)
    serial, attention, feed_forward = (
        sk.simulate_model(model, M5, m=1, weight_layout="col_panel64", concurrent_pairs=pairs)
        for pairs in ((), (QKV,), (GU,)))
    assert attention.gpu_ms_per_round < serial.gpu_ms_per_round < feed_forward.gpu_ms_per_round
    assert dict(feed_forward.breakdown)["dense"] > dict(serial.breakdown)["dense"]
    for report, edges in ((attention, 2), (feed_forward, 1)):
        delta = dict(report.breakdown)["overheads"] - dict(serial.breakdown)["overheads"]
        assert 1000 * delta == pytest.approx(M5.scope_us - edges * M5.serial_drain_us)

    scheduled = materialize_sibling_epochs(model)
    result = sk.optimize(scheduled, M5, speculative_ms=(1,), top_k=5)
    assert {c.concurrent_pairs for c in result.candidates} == {(), (QKV,)}
    candidate = next(c for c in result.candidates if c.concurrent_pairs)
    for group in (QKV, ("q_proj", "k_proj", "v_proj")):
        plan = materialize_concurrent_plan(scheduled, M5, replace(candidate, concurrent_pairs=(group,)))
        assert [w.op_ids for w in plan.windows if w.concurrent] == [QKV]


def test_cuda_fork_join_charges_one_event():
    model = sk.llama3_8b(layers=1)
    profile = sk.REFERENCE_TARGET_PROFILES["h100_sm90"]
    sync = profile.knowledge.sync
    serial, concurrent = (sk.simulate_model(model, profile, concurrent_pairs=pairs)
                          for pairs in ((), (QKV,)))
    delta = dict(concurrent.breakdown)["overheads"] - dict(serial.breakdown)["overheads"]
    assert 1000 * delta + 2 * sync.serial_drain_us == pytest.approx(sync.scope_us + sync.fork_join_event_us)


def test_state_alias_blocks_hoisting():
    spec = sk.llama3_8b(layers=2)
    visit = spec.visits[0]
    key, value = (next(o for o in visit.ops if o.op_id == name) for name in ("l0.k_proj", "l0.v_proj"))
    slots = tuple(replace(s, alias_group="shared") for s in spec.state_slots)
    key = replace(key, state_reads=(slots[0].name,), state_writes=(slots[0].name,))
    value = replace(value, state_reads=(slots[1].name,))
    nodes = (key, value)
    assert 1 in _gpu_reachable(nodes, slots)[0]
    model = replace(spec, visits=(replace(visit, ops=nodes),), state_slots=slots)
    assert discover_sibling_epochs(model) == ((),)


def test_real_metal_epochs():
    model = sk.llama3_8b(layers=1, d_model=128, n_heads=4, kv_heads=2, head_dim=32,
                         ffn_dim=256, vocab=128, max_len=64, max_verify_m=1)
    serial = sk.compile_model_metal4(model, buckets=(1,)).plans[0]
    scheduled = materialize_sibling_epochs(model)
    plan = sk.compile_model_metal4(scheduled, buckets=(1,)).plans[0]
    verify_execution_plan(plan, cache_line_bytes=M5.knowledge.memory.cache_line_bytes)
    widths = [len(e.ops) for e in plan.epochs if e.concurrent]
    print(f"serial epochs={len(serial.epochs)}, scheduled epochs={len(plan.epochs)}, widths={widths}")
    assert widths == [3, 2]
    hw = M5.knowledge
    disabled = replace(hw, sync=replace(hw.sync, has_intra_encoder_concurrency=False))
    fallback = sk.compile_model_metal4(scheduled, buckets=(1,), profile_or_hw=disabled).plans[0]
    assert not any(e.concurrent for e in fallback.epochs)

    # A repeated write inside a multi-launch member must keep that group serial.
    linear = next(e for e in sk.DEFAULT_REGISTRY.entries if e.name == "Linear")

    def repeated_write(region, ctx):
        linear.emitter(region, ctx)
        if region.ops[0].op_id == QKV[0]:
            ctx.tape.ops.append(ctx.tape.ops[-1])

    registry = sk.register_emitter(replace(linear, name="repeated", priority=200, emitter=repeated_write))
    guarded = sk.compile_model_metal4(scheduled, buckets=(1,), registry=registry).execution_plan
    verify_execution_plan(guarded)
    assert [len(e.ops) for e in guarded.epochs if e.concurrent] == [2]

    def fail_pass(epochs, ctx):
        if any(e.concurrent for e in epochs):
            raise VerificationError("unrelated pass failure")
        return epochs

    registry = sk.DEFAULT_REGISTRY.register_epoch_pass("fail", fail_pass)
    with pytest.raises(VerificationError, match="unrelated pass failure"):
        sk.compile_model_metal4(scheduled, buckets=(1,), registry=registry)

    def conflict(epochs, ctx):
        for epoch in epochs:
            if epoch.concurrent and len(epoch.ops) == 3:
                first, second, third = epoch.ops
                # Alias a writer after the initial physical access check.
                epoch = replace(epoch, ops=(first, replace(first, op_id=second.op_id), third))
            yield epoch

    registry = sk.DEFAULT_REGISTRY.register_epoch_pass("conflict", conflict)
    guarded = sk.compile_model_metal4(scheduled, buckets=(1,), registry=registry).execution_plan
    verify_execution_plan(guarded)
    assert [len(e.ops) for e in guarded.epochs if e.concurrent] == [2]
