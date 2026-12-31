"""Offline emitter parity for distributed training search."""
from dataclasses import replace

import pytest

from selkie import ShardingPlan, TrainingConfig, auto_tune_training, build_training_graph
from selkie.backends.cuda_cute.train_emit import emit_cuda_training_plan
from selkie.backends.tpu_pallas.train_emit import emit_jax_training_module
from selkie.lower import sharding as search
from selkie.models.synthetic import training_moe

CUDA, TPU = "h100_sm90", "tpu_v6e_1"
EMITTERS = {CUDA: emit_cuda_training_plan, TPU: emit_jax_training_module}
CFG = TrainingConfig(8, 64)


@pytest.fixture(scope="module")
def graph():
    return build_training_graph(training_moe(d_model=128, vocab=256), batch_size=8, seq_len=64)


def mesh(plan):
    return plan.dp, plan.fsdp, plan.tp, plan.ep, plan.pp, plan.cp, plan.zero_stage


def test_ranked_emission_and_pruning(graph, monkeypatch):
    simulated, floors = [], []
    simulate, floor = search._simulate_graph, search._persistent_floor

    def spy(g, *args, **kwargs):
        simulated.append(kwargs["sharding"])
        return simulate(g, *args, **kwargs)

    def floor_spy(g, plan):
        floors.append(plan)
        return floor(g, plan)

    monkeypatch.setattr(search, "_simulate_graph", spy)
    monkeypatch.setattr(search, "_persistent_floor", floor_spy)
    emitted = set()
    for sku, emit in EMITTERS.items():
        caps = search.capabilities_for_target(sku)
        rejected = {p for p in search.enumerate_sharding_candidates(graph, 8) if caps.rejection(graph, p)}
        assert rejected
        simulated.clear()
        floors.clear()
        rows = search.solve_sharding(graph, sku, CFG, search.default_interconnect(sku, 8),
                                     selection="ranked", top_k=5)
        assert floors and simulated and rejected.isdisjoint(floors)
        calls = sum(p in rejected for p in simulated)
        assert calls == 0
        assert len(rows) == len({mesh(r.sharding_plan) for r in rows}) == 5
        for row in rows:
            assert row.executable_on_target and row.fits_mem
            assert row.remat_plan.batch_size == graph.batch_size and row.remat_plan.seq_len == 64
            assert emit(graph, row.remat_plan, row.sharding_plan)
            emitted.add((sku, mesh(row.sharding_plan)))
        print(f"C2 {sku} 5/5 emitted {[mesh(r.sharding_plan) for r in rows]}")
        print(f"C2 {sku} rejected _simulate_graph() calls = {calls}")
    assert len(emitted) == 10
    print("C2 10/10 distinct target plans emitted")


@pytest.mark.parametrize("sku", EMITTERS)
def test_pareto_and_research_modes(graph, sku):
    args = graph, sku, CFG, search.default_interconnect(sku, 8)
    caps = search.capabilities_for_target(sku)
    frontier = search.solve_sharding(*args)
    assert frontier and frontier == search.solve_sharding(*args, mode="emittable")
    assert all(r.executable_on_target and not caps.rejection(graph, r.sharding_plan) for r in frontier)
    assert all(a.step_ms < b.step_ms and a.peak_mem_bytes > b.peak_mem_bytes
               for a, b in zip(frontier, frontier[1:]))
    ranked = search.solve_sharding(*args, selection="ranked", top_k=100)
    assert ranked[:len(frontier)] == frontier
    for a in frontier:
        assert not any(b.step_ms <= a.step_ms and b.peak_mem_bytes <= a.peak_mem_bytes
                       and (b.step_ms < a.step_ms or b.peak_mem_bytes < a.peak_mem_bytes) for b in ranked)
    ideal = search.solve_sharding(*args, mode="simulation_only", selection="ranked", top_k=500)
    assert any(r.sharding_plan.cp > 1 for r in ideal)
    assert any(r.to_dict()["executable_on_target"] is False for r in ideal)
    assert all(r.executable_on_target == (caps.rejection(graph, r.sharding_plan) is None) for r in ideal)


@pytest.mark.parametrize("sku", EMITTERS)
def test_emitter_rules(graph, sku):
    emit = EMITTERS[sku]
    caps = search.capabilities_for_target(sku)
    for plan in (ShardingPlan(fsdp=2), ShardingPlan(fsdp=2, hoist_loop_fsdp=False),
                 ShardingPlan(fsdp=2, zero_stage=2), ShardingPlan(ep=2, dp=2),
                 ShardingPlan(cp=2), ShardingPlan(pp=2), ShardingPlan(tp=2),
                 ShardingPlan(pe6_sharding_mode="gram_allreduce"), ShardingPlan(offload_ema_to_host=True)):
        if caps.rejection(graph, plan):
            with pytest.raises(ValueError):
                emit(graph, None, plan)
        else:
            assert emit(graph, None, plan)
    six = build_training_graph(graph.spec, batch_size=6, seq_len=64)
    plan = ShardingPlan(fsdp=3, ep=2)
    assert (caps.rejection(six, plan) is None) == (sku == TPU)
    if sku == TPU:
        assert emit(six, None, plan)
    else:
        with pytest.raises(ValueError, match="whole experts"):
            emit(six, None, plan)


def test_modes_and_microbatch(graph, monkeypatch):
    link = search.default_interconnect(CUDA, 8)
    with pytest.raises(ValueError, match="unsupported executable"):
        search.solve_sharding(graph, "m5_ultra_80c", CFG, link, mode="executable")
    for bad in (dict(mode="typo"), dict(selection="typo")):
        with pytest.raises(ValueError):
            search.solve_sharding(graph, CUDA, CFG, link, **bad)
    cfg = replace(CFG, micro_batches=2)
    small = build_training_graph(graph.spec, batch_size=4, seq_len=64)
    row = search.solve_sharding(graph, TPU, cfg, link)[0]
    assert emit_jax_training_module(small, row.remat_plan, row.sharding_plan)
    opts = dict(chips=2, remat_policies=("none",))
    assert auto_tune_training(graph.spec, CUDA, CFG, **opts) == auto_tune_training(
        graph.spec, CUDA, CFG, mode="simulation_only", **opts)
    denied = replace(search.capabilities_for_target(CUDA), allowed_axes=frozenset())
    monkeypatch.setattr(search, "_persistent_floor", lambda *_: pytest.fail("reached memory pruning"))
    assert not auto_tune_training(graph.spec, CUDA, CFG, mode="executable", capabilities=denied,
                                  selection="ranked", **opts)
