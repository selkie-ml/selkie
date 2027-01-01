from dataclasses import replace
import json

import pytest

from selkie import autodiff as ad, train_sim as sim
from selkie.contracts import VerificationError
from selkie.lower import checkpointing as cp
from selkie.models import llama3_8b, training_decoder
from selkie.ops import OpKind


@pytest.fixture(scope="module")
def replay():
    graph = ad.build_training_graph(training_decoder(tiny=True, loop_passes=2), seq_len=16)
    return graph, cp.solve_remat(graph, "tpu_v6e_1", policy="per_layer")


def test_a0_descriptor_and_json(replay):
    graph, plan = replay
    assert ad.RematAction is cp.RematAction
    assert [a.value for a in ad.RematAction] == ["keep", "remat_once_transient", "revolve_drop", "offload_staged"]
    assert plan == replace(plan) and hash(plan) == hash(replace(plan))
    cp.validate_remat_plan_legality(graph, plan)
    report = sim.simulate_training(graph.spec, "tpu_v6e_1", sim.TrainingConfig(seq_len=16), remat=plan)
    data = json.loads(json.dumps(report.to_dict()))["remat_plan"]
    assert data["op_actions"] == plan.op_actions and data["recompute_pair_ops"] == []


@pytest.mark.parametrize("action", (cp.RematAction.OFFLOAD_STAGED, "unknown", "offload_staged",
                                     cp.RematAction.REVOLVE_DROP))
def test_invalid_action(replay, action):
    graph, plan = replay
    with pytest.raises(VerificationError):
        cp.validate_remat_plan_legality(graph, replace(
            plan, op_actions={**plan.op_actions, plan.recompute_op_ids[0]: action}))


def test_protected_effects_rng_and_stale_fingerprint(replay):
    graph, plan = replay
    key = ad.default_protected_remat_ops(graph)[0]
    with pytest.raises(VerificationError, match="protected"):
        cp.validate_remat_plan_legality(graph, replace(
            plan, op_actions={**plan.op_actions, key: ad.RematAction.REMAT_ONCE_TRANSIENT}))
    with pytest.raises(VerificationError, match="fingerprint"):
        cp.validate_remat_plan_legality(graph, replace(plan, graph_fingerprint="other"))
    key = plan.recompute_op_ids[0]
    op = next(o for o in graph.forward_ops if o.op_id == key)
    for bad in (replace(op, state_writes=("cache",)), replace(op, inputs=(*op.inputs, "rng")),
                replace(op, op=OpKind.StochasticSelect)):
        altered = replace(graph, forward_ops=tuple(bad if o is op else o for o in graph.forward_ops))
        assert key in ad.default_protected_remat_ops(altered)
        with pytest.raises(VerificationError):
            cp.validate_remat_plan_legality(altered, plan)


def test_identity_proof_is_mandatory(replay):
    graph, plan = replay
    metadata = dict(plan.segments)
    proof, *rest = metadata.pop("kv_identity_proofs")
    for proofs in ((), (replace(proof, inputs=proof.inputs[::-1]), *rest)):
        with pytest.raises(VerificationError, match="identity proof"):
            cp.validate_remat_plan_legality(graph, replace(
                plan, segments=(*metadata.items(), ("kv_identity_proofs", proofs))))


def test_zero_capacity_never_allocates_dp(monkeypatch):
    graph = ad.build_training_graph(llama3_8b(), seq_len=2048)
    monkeypatch.setattr(cp, "_budgeted_path", lambda *args: pytest.fail("unexpected DP"))
    for sku, expected in (("l4_24gb_sm89", 0), ("tpu_v6e_1", 0), ("b300_288gb_sm100", 110_057_956_311)):
        assert sim._default_activation_budget(graph, sku, ad.ShardingPlan()) == expected
        for budget in (None, 0, -1):
            plan = cp.solve_remat(graph, sku, act_budget_bytes=budget)
            assert plan.act_budget_bytes == (expected if budget is None else budget)
            assert dict(plan.segments)["fits"] is (plan.act_budget_bytes > 0)
            assert plan.arena_peak_bytes > 0 and set(plan.op_actions.values()) == {cp.RematAction.KEEP}


def test_empty_and_out_of_order_ranges_rejected(replay):
    graph, plan = replay
    metadata = dict(plan.segments)
    with pytest.raises(VerificationError, match="range"):
        cp.validate_remat_plan_legality(graph, replace(
            plan, segments=(*(k for k in plan.segments if k[0] != "ranges"), ("ranges", ()))))
    left, right = metadata["ranges"][0]
    cut = next(i for i, op in enumerate(graph.forward_ops) if op.op_id == "l0.swiglu")
    with pytest.raises(VerificationError, match="after consuming VJP"):
        cp.validate_remat_plan_legality(graph, replace(
            plan, segments=(*(k for k in plan.segments if k[0] != "ranges"),
                            ("ranges", ((left, cut), (cut, right), *metadata["ranges"][1:])))))


def test_default_none_uses_arena_peak_for_fits_mem():
    from selkie.models import training_moe
    spec = training_moe(d_model=768, layers=28)
    cfg = sim.TrainingConfig(batch_size=1, seq_len=8, remat_policy="none")
    base = sim.simulate_training(spec, "tpu_v6e_1", cfg)
    assert base.remat_plan.arena_peak_bytes > base.remat_plan.peak_act_bytes
    fixed = base.peak_mem_bytes - base.act_peak_bytes
    tight_budget = fixed + base.remat_plan.peak_act_bytes
    assert tight_budget < fixed + base.remat_plan.arena_peak_bytes
    profile = sim.resolve_profile("tpu_v6e_1")
    headroom = tight_budget / profile.ram_bytes
    tight = sim.simulate_training(spec, profile, replace(cfg, hbm_headroom_frac=headroom))
    assert not tight.fits_mem and "memory" in tight.bottlenecks
