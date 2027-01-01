"""Wave 52 Pkg B CPU tests for A0 RematPlan contract, replay validation, and _region matching."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from selkie import autodiff as ad
from selkie.backends.tpu_pallas import train_emit as train
from selkie.lower import checkpointing as cp
from selkie.models.qwen4 import Qwen4Config, qwen4_35b_a3b
from selkie.ops import OpKind
from selkie.tests.test_tpu_pallas import _training_decoder


TARGET = "tpu_v6e_1"


def _plan_with(plan, **extra):
    """Legacy wire inputs carry no fingerprint or certified storage map."""
    data = {f: getattr(plan, f) for f in plan.__slots__}
    data.update(graph_fingerprint="", saved_bytes_by_op={}, arena_peak_bytes=0)
    data.update(extra)
    return NS(**data)


def test_replay_ranges_accepts_a0_op_actions_and_fails_closed_on_offload():
    graph = ad.build_training_graph(_training_decoder(), seq_len=64)
    plan = cp.solve_remat(graph, TARGET, policy="per_layer")
    first_recomp = plan.recompute_op_ids[0]
    first_prot = next(iter(ad.default_protected_remat_ops(graph)))

    # Lowercase and uppercase wire values both accepted
    for actions in (
        {first_recomp: "remat_once_transient"},
        {first_recomp: "REMAT_ONCE_TRANSIENT"},
        {first_prot: NS(value="KEEP")},
    ):
        wrapped = _plan_with(plan, op_actions=actions)
        ranges, _ = train._replay_ranges(graph, wrapped, plan.sharding)
        assert ranges

    for actions in ({"tensor_x": "keep"}, {"tensor_y": "revolve_drop"},
                    {first_recomp: "revolve_drop"}):
        with pytest.raises(ValueError, match="unknown|unsupported"):
            train._replay_ranges(graph, _plan_with(plan, op_actions=actions), plan.sharding)
    with pytest.raises(ValueError, match="unselected"):
        train._replay_ranges(graph, NS(op_actions={first_recomp: "remat_once_transient"}), plan.sharding)
    with pytest.raises(ValueError, match="solver receipt"):
        train._replay_ranges(graph, _plan_with(plan, graph_fingerprint=plan.graph_fingerprint), plan.sharding)

    # offload_staged and unknown actions fail closed
    for bad in ("offload_staged", "OFFLOAD_STAGED", "stream_fuse_async", "bogus"):
        wrapped = _plan_with(plan, op_actions={first_recomp: bad})
        with pytest.raises(ValueError, match="unsupported JAX RematAction"):
            train._replay_ranges(graph, wrapped, plan.sharding)

    # Protected op cannot be marked remat_once_transient or revolve_drop
    for bad in ("remat_once_transient", "revolve_drop"):
        wrapped = _plan_with(plan, op_actions={first_prot: bad})
        with pytest.raises(ValueError, match="protected"):
            train._replay_ranges(graph, wrapped, plan.sharding)

    # Conflict between recompute_op_ids and op_actions='keep' rejected
    wrapped = _plan_with(plan, op_actions={first_recomp: "keep"})
    with pytest.raises(ValueError, match="conflicting remat action"):
        train._replay_ranges(graph, wrapped, plan.sharding)


def test_revolve_actions_still_raise_value_error():
    graph = ad.build_training_graph(_training_decoder(), seq_len=64)
    plan = cp.solve_remat(graph, TARGET, policy="per_layer")
    bad = replace(plan, revolve_actions=(ad.RevolveAction("advance", 0, 1),))
    with pytest.raises(ValueError, match="Revolve"):
        train._replay_ranges(graph, bad, plan.sharding)


def test_program_binds_recompute_pair_ops_from_remat_plan():
    config = Qwen4Config.tiny(
        d_model=128, layers=2, experts=8, top_k=2,
        expert_dim=128, max_batch=2, max_len=64,
    )
    graph = ad.build_training_graph(qwen4_35b_a3b(config), batch_size=2, seq_len=64)
    moe_ops = [op for op in graph.forward_ops if op.op is OpKind.GroupedMoE]
    assert len(moe_ops) == 2
    base_plan = cp.solve_remat(graph, TARGET, policy="none")
    assert base_plan.recompute_pair_ops == {op.op_id for op in moe_ops}
    prog = train._program(graph, base_plan, base_plan.sharding, "v6e")
    assert [e[4]["recompute_pair"] for e in prog["tape"] if e[0] == "GroupedMoE"] == [True, True]

    # Without recompute_pair_ops, attrs leave recompute_pair unset (fallback applies)
    legacy = _plan_with(base_plan)
    del legacy.recompute_pair_ops
    prog_none = train._program(graph, legacy, ad.ShardingPlan(), "v6e")
    moe_entries = [e for e in prog_none["tape"] if e[0] == "GroupedMoE"]
    assert all("recompute_pair" not in e[4] for e in moe_entries)

    # With recompute_pair_ops set to only the first MoE op, binding is exact per-op
    plan_sel = _plan_with(base_plan, recompute_pair_ops=(moe_ops[0].op_id,))
    prog_sel = train._program(graph, plan_sel, ad.ShardingPlan(), "v6e")
    moe_entries = [e for e in prog_sel["tape"] if e[0] == "GroupedMoE"]
    assert [e[4]["recompute_pair"] for e in moe_entries] == [True, False]

    # Empty recompute_pair_ops disables replay for all MoE ops explicitly
    plan_empty = _plan_with(base_plan, recompute_pair_ops=())
    prog_empty = train._program(graph, plan_empty, ad.ShardingPlan(), "v6e")
    moe_entries = [e for e in prog_empty["tape"] if e[0] == "GroupedMoE"]
    assert [e[4]["recompute_pair"] for e in moe_entries] == [False, False]


def test_region_matcher_fuses_valid_chains_and_rejects_unsafe():
    rms = ("RMSNorm", ("x",), ("n1",), ("y",), {"dim": 16, "eps": 1e-6, "rot128": False})
    lin = ("Linear", ("y",), ("w1",), ("z",), {"bias": False, "softcap": 0., "rot128": False, "segments": (32,)})
    act = ("ElementwiseAct", ("z",), (), ("h",), {"op": "swiglu", "gate_cap": 0., "up_cap": 0.})

    # RMSNorm -> Linear
    matched = train._match_fused_region_ops([rms, lin], ("z",), ())
    assert [t for t, _ in matched] == ["rms_linear"]

    # RMSNorm -> GateUp -> SwiGLU
    matched = train._match_fused_region_ops([rms, lin, act], ("h",), ())
    assert [t for t, _ in matched] == ["rms_gate_up_swiglu"]

    # Reject when intermediate RMSNorm output is a region output
    matched = train._match_fused_region_ops([rms, lin], ("y", "z"), ())
    assert [t for t, _ in matched] == ["op", "op"]

    # Reject when intermediate RMSNorm output is checkpointed (keep)
    matched = train._match_fused_region_ops([rms, lin], ("z",), ("y",))
    assert [t for t, _ in matched] == ["op", "op"]

    # Reject when intermediate RMSNorm output has multiple consumers
    extra = ("ElementwiseAct", ("y",), (), ("u",), {"op": "silu"})
    matched = train._match_fused_region_ops([rms, lin, extra], ("z", "u"), ())
    assert [t for t, _ in matched] == ["op", "op", "op"]

    # Reject when Linear intermediate is kept, still fuses RMSNorm -> Linear
    matched = train._match_fused_region_ops([rms, lin, act], ("h",), ("z",))
    assert [t for t, _ in matched] == ["rms_linear", "op"]

    # Reject when Linear has bias, softcap, rot128, or multiple split segments
    for bad_attr in (
        {"bias": True},
        {"softcap": 30.0},
        {"rot128": True},
        {"segments": (16, 16)},
    ):
        bad_lin = (lin[0], lin[1], lin[2], lin[3], {**lin[4], **bad_attr})
        matched = train._match_fused_region_ops([rms, bad_lin], ("z",), ())
        assert [t for t, _ in matched] == ["op", "op"]

    # Reject when RMSNorm has rot128, gate, scale_offset, bf16_before_scale, or defer_peak
    for bad_attr in (
        {"rot128": True},
        {"gate": "sigmoid"},
        {"scale_offset": 1.0},
        {"bf16_before_scale": True},
        {"defer_peak": True},
    ):
        bad_rms = (rms[0], rms[1], rms[2], rms[3], {**rms[4], **bad_attr})
        matched = train._match_fused_region_ops([bad_rms, lin], ("z",), ())
        assert [t for t, _ in matched] == ["op", "op"]

    # Reject when Linear output has multiple consumers before SwiGLU
    extra_z = ("ElementwiseAct", ("z",), (), ("u",), {"op": "silu"})
    matched = train._match_fused_region_ops([rms, lin, act, extra_z], ("h", "u"), ())
    assert [t for t, _ in matched] == ["rms_linear", "op", "op"]

    # Accept canonical V1/V2 RMSNorm defaults (gate="none", group_size=0, per_head=False)
    canon_rms = (
        "RMSNorm", ("x",), ("n1",), ("y",),
        {"dim": 16, "eps": 1e-6, "rot128": False, "gate": "none", "group_size": 0,
         "per_head": False, "scale_offset": 0., "bf16_before_scale": False, "defer_peak": False},
    )
    matched = train._match_fused_region_ops([canon_rms, lin, act], ("h",), ())
    assert [t for t, _ in matched] == ["rms_gate_up_swiglu"]

    # Real split Q/K/V and split gate/up tapes have multi-consumer norms: safely left unfused
    graph = ad.build_training_graph(_training_decoder(), seq_len=64)
    prog = train._program(graph, None, ad.ShardingPlan(), "v6e")
    matched = train._match_fused_region_ops(prog["tape"], ("loss",), ())
    assert all(t == "op" for t, _ in matched)

    # Reject non-zero grouped normalization (group_size != dim) and per_head normalization
    for bad_attr in ({"group_size": 8}, {"per_head": True}):
        grouped_rms = (rms[0], rms[1], rms[2], rms[3], {**rms[4], **bad_attr})
        matched = train._match_fused_region_ops([grouped_rms, lin], ("z",), ())
        assert [t for t, _ in matched] == ["op", "op"]


def test_packed_swiglu_remat_policies_match_precision():
    jax = pytest.importorskip("jax")
    import numpy as np
    from selkie.models.llama import _Decoder

    jnp = jax.numpy
    bf = jnp.bfloat16
    rng = np.random.default_rng(9)
    g = _Decoder(8, 32, 1, 64, 8, "bf16", "bf16", 1e-5)
    x = g.embed()
    with g.layer(0):
        y = g.norm("attention_norm", x, 8)
        y = g.gqa(y, 2, 1, 4, 500000., (8., 1., 4., 8192))
        x = g.act("residual", "add", 8, x, y)
        y = g.norm("mlp_norm", x, 8)
        gu = g.linear("gate_up_proj", y, 32)
        h = g.act("swiglu", "swiglu", 16, gu)
        z = g.linear("down_proj", h, 8, 16)
        x = g.act("out", "add", 8, x, z)
    spec = g.finish("Packed", g.norm("final_norm", x, 8))
    graph = ad.build_training_graph(spec, seq_len=8)
    tok = jnp.arange(8, dtype=jnp.int32)[None, :]
    params = {
        w.name: (jnp.ones(w.shape, bf) if len(w.shape) == 1 else jnp.array(rng.normal(size=w.shape), bf) * 0.3)
        for w in graph.canonical_weights
    }
    outputs = []
    for policy in ("none", "per_layer"):
        rm = cp.solve_remat(graph, "v6e", policy=policy)
        step = train.build_jax_training_step(graph, rm, ad.ShardingPlan(), arch="v6e", interpret=True)
        outputs.append(jax.jit(step)(params, tok, tok + 1))
    assert float(outputs[0][0]) == float(outputs[1][0])
    p, q = (o[1]["l0.gate_up_proj.weight"].astype(jnp.float32) for o in outputs)
    assert float(jnp.linalg.norm(p - q) / jnp.maximum(jnp.linalg.norm(p), 1e-20)) == 0.0
