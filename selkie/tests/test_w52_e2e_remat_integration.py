"""Exercise solver receipts through both training emitters on CPU."""
from dataclasses import replace
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from selkie import autodiff as ad
from selkie.backends.cuda_cute import train_emit as cuda
from selkie.backends.tpu_pallas import train_emit as tpu
from selkie.contracts import VerificationError
from selkie.lower import checkpointing as cp
from selkie.models import llama3_8b, qwen3_30b_a3b, training_moe
from selkie.models.qwen4 import Qwen4Config, qwen4_35b_a3b
from selkie.ops import OpKind
from selkie.tests.test_residual_accounting import routed


@pytest.mark.parametrize("k", (2, 8))
def test_solver_to_tpu_pair_storage(k):
    graph = routed(k)
    plan = cp.solve_remat(graph, "tpu_v6e_1", policy="none")
    cp.validate_remat_plan_legality(graph, plan)
    program = tpu._program(graph, plan, plan.sharding, "v6e")
    entry, = (e for e in program["tape"] if e[0] == "GroupedMoE")
    moe, = (op for op in graph.forward_ops if op.op is OpKind.GroupedMoE)
    pair, = next(b.saved_residuals for b in graph.backward_ops if b.fwd_op_id == moe.op_id)
    assert pair.name.endswith(".moe_gu") and pair.dtype == "bf16"
    assert plan.recompute_pair_ops == ({moe.op_id} if k == 2 else set())
    assert entry[4]["recompute_pair"] is (k == 2)
    # The packed label stays available to the VJP even with zero physical storage.
    assert program["checkpoints"] == plan.checkpoint_tensors
    assert "internal." + moe.outputs[0].name in plan.checkpoint_tensors
    full = graph.batch_size * graph.seq_len * k * 2 * dict(moe.attrs)["f"] * 2
    assert plan.saved_bytes_by_op[moe.op_id] == (0 if k == 2 else full)
    assert sum(plan.saved_bytes_by_op.values()) == plan.saved_act_bytes


@pytest.fixture(scope="module")
def transient():
    spec = llama3_8b(layers=1, d_model=256, n_heads=4, kv_heads=2, head_dim=64,
                     ffn_dim=512, vocab=512)
    graph = ad.build_training_graph(spec, seq_len=8)
    plan = cp.solve_remat(graph, "l4_sm89", policy="per_layer")
    cp.validate_remat_plan_legality(graph, plan)
    return graph, plan


@pytest.fixture(scope="module")
def emitted(transient):
    graph, plan = transient
    cuda_plan = cuda.emit_cuda_training_plan(graph, plan, plan.sharding, arch="sm89", pdl=False)
    return cuda_plan, cuda.emit_cuda_training_source(cuda_plan)


def test_solver_to_cuda_transient(transient, emitted):
    _, plan = transient
    cuda_plan, source = emitted
    assert plan.op_actions["l0.swiglu"] is ad.RematAction.REMAT_ONCE_TRANSIENT
    assert cuda_plan.remat_ops == plan.recompute_op_ids
    assert dict(cuda_plan.remat_actions) == {k: v.value for k, v in plan.op_actions.items()}
    proof, = cuda_plan.alias_proofs
    assert proof.op_id == "l0.swiglu" and proof.in_place
    mask = re.search(r'char allow_alias\[\] = "([01]+)"', source).group(1)
    aliases = [d for d, bit in zip(cuda_plan.descriptors, mask, strict=True) if bit == "1"]
    assert [(d.op_id, d.op_kind) for d in aliases] == [("bwd.l0.swiglu", "swiglu_bwd_emit_h")]
    assert "requires_in_place_alias" in source and "true && allow_alias[i]" in source
    assert "selkie_train_swiglu_bwd_emit_h(" in source


def test_offload_rejected_at_each_boundary(transient):
    graph, plan = transient
    assert tpu._replay_ranges(graph, plan, plan.sharding)[0]
    bad = replace(plan, op_actions={**plan.op_actions, "l0.swiglu": ad.RematAction.OFFLOAD_STAGED})
    with pytest.raises(VerificationError, match="reserved remat action"):
        cp.validate_remat_plan_legality(graph, bad)
    with pytest.raises(ValueError, match="unsupported JAX RematAction"):
        tpu._replay_ranges(graph, bad, bad.sharding)
    with pytest.raises(VerificationError, match="offload_staged"):
        cuda.emit_cuda_training_plan(graph, bad, bad.sharding, arch="sm89", pdl=False)


def test_tampered_accounting(transient):
    graph, plan = transient
    assert cp.validate_remat_plan_legality is ad.validate_remat_plan_legality
    saved = plan.saved_bytes_by_op
    assert saved["embedding"] > saved["logits"] > 0 and saved["l0.swiglu"] == 0
    for bad in ({}, dict.fromkeys(saved, 0), {k: v for k, v in saved.items() if k != "l0.swiglu"},
                {**saved, "embedding": 0}, {**saved, "embedding": saved["embedding"] + 1},
                {**saved, "embedding": saved["logits"], "logits": saved["embedding"]}):
        with pytest.raises(VerificationError, match="storage owner|saved_bytes_by_op"):
            cp.validate_remat_plan_legality(graph, replace(plan, saved_bytes_by_op=bad))
    with pytest.raises(VerificationError, match="saved_act_bytes"):
        cp.validate_remat_plan_legality(graph, replace(plan, saved_act_bytes=plan.saved_act_bytes - 1))
    for peak in (0, plan.arena_peak_bytes - 256, plan.arena_peak_bytes + 256):
        with pytest.raises(VerificationError, match="arena_peak_bytes"):
            cp.validate_remat_plan_legality(graph, replace(plan, arena_peak_bytes=peak, peak_act_bytes=peak))


def test_partial_context_chunks_and_unbudgeted_peak():
    graph = ad.build_training_graph(qwen4_35b_a3b(Qwen4Config.tiny(max_len=130)), batch_size=2, seq_len=130)
    shard = ad.ShardingPlan(dp=2, cp=2, tp=2, pp=3)
    plan = cp.solve_remat(graph, "tpu_v6e_1", policy="none", sharding=shard)
    assert plan.peak_act_bytes != plan.arena_peak_bytes
    assert sum(plan.saved_bytes_by_op.values()) == plan.saved_act_bytes
    cp.validate_remat_plan_legality(graph, plan)
    with pytest.raises(VerificationError, match="arena_peak_bytes"):
        cp.validate_remat_plan_legality(graph, replace(plan, arena_peak_bytes=plan.peak_act_bytes))


def test_revolve_restarts_and_peak():
    spec = llama3_8b(layers=12, d_model=128, n_heads=2, kv_heads=1, head_dim=64, ffn_dim=512, vocab=256)
    graph = ad.build_training_graph(spec, seq_len=64)
    plan = cp.solve_remat(graph, "tpu_v6e_1", sharding=ad.ShardingPlan(pp=2), act_budget_bytes=295_167)
    payload = sum(plan.saved_bytes_by_op.values())
    assert plan.revolve_actions and plan.saved_act_bytes == payload + 6 * 8192
    cp.validate_remat_plan_legality(graph, plan)
    with pytest.raises(VerificationError, match="saved_act_bytes"):
        cp.validate_remat_plan_legality(graph, replace(plan, saved_act_bytes=payload))
    with pytest.raises(VerificationError, match="arena_peak_bytes"):
        cp.validate_remat_plan_legality(graph, replace(plan, arena_peak_bytes=plan.arena_peak_bytes - 256))
    for ranges in (((30, -8),), ((0, 1),), None):
        bad = replace(plan, segments=tuple(dict(plan.segments, ranges=ranges).items()))
        with pytest.raises(VerificationError, match="ranges"):
            cp.validate_remat_plan_legality(graph, bad)


@pytest.mark.parametrize("pdl", (True, False))
def test_cuda_dispatch_arena(pdl):
    spec = llama3_8b(layers=1, d_model=128, n_heads=2, kv_heads=1, head_dim=64, ffn_dim=512, vocab=256)
    graph = ad.build_training_graph(spec, seq_len=8)
    receipt = cp.solve_remat(graph, "l4_sm89", policy="per_layer")
    plan = cuda.emit_cuda_training_plan(graph, receipt, arch="sm90", pdl=pdl)
    order = [d.op_id for d in plan.descriptors]
    dx = order.index("bwd.l0.down_proj")
    dw = order.index("bwd.l0.down_proj.dw.l0.down_proj.weight")
    act = order.index("bwd.l0.swiglu")
    slots = {name: s for s in plan.arena_slots for name in s.names}
    assert slots["d.l0.down_proj"].last >= dw
    assert slots["d.l0.up_proj"].first <= act
    if pdl:
        assert order.index("remat.l0.swiglu") < dx < dw < act
        assert slots["d.l0.down_proj"].last < slots["d.l0.up_proj"].first
        assert "l0.swiglu.h_tmp" not in slots
    else:
        assert dx < act < dw
        assert slots["l0.swiglu.h_tmp"] == slots["d.l0.swiglu"]
        assert slots["l0.swiglu.h_tmp"].last >= dw
    peak = 0
    for i in range(len(order)):
        live = sorted((s.offset, s.size) for s in plan.arena_slots if s.first <= i <= s.last and s.size)
        assert all(a + size <= b for (a, size), (b, _) in zip(live, live[1:]))
        peak = max(peak, sum(size for _, size in live))
    assert peak <= plan.estimated_peak_bytes <= receipt.arena_peak_bytes == 57_600


def test_cleared_receipt(transient):
    graph, plan = transient
    for saved in (-1, plan.saved_act_bytes):
        bad = replace(plan, op_actions={}, saved_bytes_by_op={}, recompute_pair_ops=frozenset(),
                      arena_peak_bytes=0, saved_act_bytes=saved)
        with pytest.raises(VerificationError, match="actions"):
            ad.validate_remat_plan_legality(graph, bad)


def test_capacity_receipt(transient):
    graph, plan = transient
    for change in (dict(peak_act_bytes=-1), dict(act_budget_bytes=0),
                   dict(act_budget_bytes=False), dict(act_budget_bytes=1.5),
                   dict(segments=tuple(dict(plan.segments, fits=False).items()))):
        with pytest.raises(VerificationError, match="peak_act_bytes|fits|act_budget_bytes"):
            ad.validate_remat_plan_legality(graph, replace(plan, **change))
    assert not replace(plan, act_budget_bytes=0).fits
    plain = cp.solve_remat(graph, "l4_sm89", policy="none")
    assert plain.peak_act_bytes != plain.arena_peak_bytes
    ad.validate_remat_plan_legality(graph, plain)
    with pytest.raises(VerificationError, match="peak_act_bytes"):
        ad.validate_remat_plan_legality(graph, replace(plain, act_budget_bytes=plain.arena_peak_bytes))


@pytest.mark.parametrize("key", ("embedding", "logits", "l0.pending_k"))
def test_cuda_replay_guards(transient, key):
    graph, _ = transient
    plan = cp.solve_remat(graph, "l4_sm89", policy="none")
    actions = {key: ad.RematAction.REMAT_ONCE_TRANSIENT}
    for bad in (replace(plan, op_actions={**plan.op_actions, **actions}),
                SimpleNamespace(op_actions=actions), SimpleNamespace(recompute_op_ids=(key,))):
        with pytest.raises(VerificationError, match="protected|identity proof|actions disagree"):
            cuda.emit_cuda_training_plan(graph, bad)


def test_tpu_receipt_guards():
    graph = routed(2)
    plan = cp.solve_remat(graph, "tpu_v6e_1", policy="none")
    for bad in (replace(plan, recompute_pair_ops=frozenset()),
                replace(plan, op_actions={**plan.op_actions, "unknown": ad.RematAction.KEEP}),
                replace(plan, op_actions={**plan.op_actions, "l0.mlp_norm": ad.RematAction.REMAT_ONCE_TRANSIENT})):
        with pytest.raises(ValueError, match="pair replay|owner|unselected"):
            tpu._program(graph, bad, plan.sharding, "v6e")


def test_router_split_storage():
    graph = routed(2)
    plain = cp.solve_remat(graph, "tpu_v6e_1", policy="none")
    for policy in ("selective_moe", "per_layer", "selective"):
        plan = cp.solve_remat(graph, "tpu_v6e_1", policy=policy)
        program = tpu._program(graph, plan, plan.sharding, "v6e")
        assert "l0.mlp_norm" in program["checkpoints"]
        assert plan.saved_bytes_by_op["l0.mlp_norm"] == 16_384
        if policy == "selective_moe":
            assert not program["ranges"] and plan.saved_act_bytes == plain.saved_act_bytes
    native = cp.solve_remat(graph, "l4_sm89", policy="selective_moe")
    with pytest.raises(ValueError, match="MoE input"):
        tpu._program(graph, native, native.sharding, "v6e")


def test_fp32_pair():
    spec = qwen3_30b_a3b(layers=1, d_model=128, n_heads=2, kv_heads=1, head_dim=64,
                         experts=8, top_k=8, expert_dim=768, vocab=256, codec="f32")
    graph = ad.build_training_graph(spec, seq_len=64)
    plan = cp.solve_remat(graph, "tpu_v6e_1", policy="none")
    program = tpu._program(graph, plan, plan.sharding, "v6e")
    entry, = (e for e in program["tape"] if e[0] == "GroupedMoE")
    pair, = next(b.saved_residuals for b in graph.backward_ops if b.op is OpKind.GroupedMoE)
    assert pair.dtype == entry[4]["pair_dtype"] == "f32"
    assert not entry[4]["recompute_pair"]
    assert plan.saved_bytes_by_op["l0.moe"] == 3_145_728


def test_packed_budget_witness():
    graph = ad.build_training_graph(training_moe(d_model=128, layers=1), seq_len=1)
    for budget in (3328, 3072):
        plan = cp.solve_remat(graph, "l4_sm89", policy="auto", act_budget_bytes=budget)
        ad.validate_remat_plan_legality(graph, plan)
        assert plan.fits and plan.arena_peak_bytes <= 3072
    graph4 = ad.build_training_graph(training_moe(d_model=128, layers=4), seq_len=1)
    for budget in (7936, 6144):
        plan = cp.solve_remat(graph4, "l4_sm89", policy="auto", act_budget_bytes=budget)
        ad.validate_remat_plan_legality(graph4, plan)
        assert plan.fits and plan.arena_peak_bytes <= 6144


def test_cuda_arena_tagged_primal_d_prefix():
    spec = llama3_8b(layers=1, d_model=128, n_heads=2, kv_heads=1, head_dim=64,
                     ffn_dim=512, vocab=512)
    visit, = spec.visits
    ops = list(visit.ops)
    dp_idx = next(i for i, o in enumerate(ops) if o.op_id == "l0.down_proj")
    old_name = ops[dp_idx].outputs[0].name
    new_name = "d.l0.swiglu"
    ops[dp_idx] = replace(ops[dp_idx], outputs=(replace(ops[dp_idx].outputs[0], name=new_name),))
    for i in range(dp_idx + 1, len(ops)):
        ops[i] = replace(ops[i], inputs=tuple(new_name if x == old_name else x for x in ops[i].inputs))
    renamed = replace(spec, visits=(replace(visit, ops=tuple(ops)),))
    graph = ad.build_training_graph(renamed, seq_len=8)
    remat = cp.solve_remat(graph, "l4_sm89", policy="per_layer")
    cplan = cuda.emit_cuda_training_plan(graph, remat, remat.sharding, arch="sm89", pdl=False)
    for i, a in enumerate(cplan.arena_slots):
        for b in cplan.arena_slots[i + 1:]:
            if a.first <= b.last and b.first <= a.last:
                assert not (a.offset < b.offset + b.size and b.offset < a.offset + a.size), (a, b)
    primal_slot = next(s for s in cplan.arena_slots if "d.l0.swiglu" in s.names)
    htmp_slot = next(s for s in cplan.arena_slots if "l0.swiglu.h_tmp" in s.names)
    assert primal_slot.size == 2048 and htmp_slot.size == 8192 and primal_slot.offset != htmp_slot.offset


def test_fp32_param_dtype_moe_pair():
    from selkie.models.qwen3 import qwen3_30b_a3b
    spec = qwen3_30b_a3b(layers=1, d_model=128, n_heads=2, kv_heads=1, head_dim=64,
                         experts=8, top_k=8, expert_dim=768, vocab=256, codec="bf16")
    graph = ad.build_training_graph(spec, seq_len=64, opt=ad.OptimizerSpec(param_dtype="f32"))
    plan = cp.solve_remat(graph, "tpu_v6e_1", policy="none")
    cp.validate_remat_plan_legality(graph, plan)
    program = tpu._program(graph, plan, plan.sharding, "v6e")
    entry, = (e for e in program["tape"] if e[0] == "GroupedMoE")
    pair, = next(b.saved_residuals for b in graph.backward_ops if b.op is OpKind.GroupedMoE)
    assert pair.dtype == entry[4]["pair_dtype"] == "f32"
    assert not entry[4]["recompute_pair"]
    assert plan.saved_bytes_by_op["l0.moe"] == 3_145_728


def test_standalone_verifier_registration(monkeypatch):
    from selkie.models.llama import decoder_fixture
    monkeypatch.setattr(ad, "_remat_verifier", None)
    ad._register_remat_verifier(cp._verify_remat_accounting)
    graph = ad.build_training_graph(decoder_fixture(width=64, vocab=256, max_len=64),
                                    batch_size=1, seq_len=64,
                                    opt=ad.OptimizerSpec(param_dtype="f32", pe6_dtype="f32"))
    plan = cp.solve_remat(graph, "tpu_v6e_1", policy="none")
    assert tpu._replay_ranges(graph, plan, plan.sharding) == ((), plan.checkpoint_tensors)


def test_alias_planner_checks_capacity_and_external_spans():
    check = cuda.check_bijective_inplace_legality
    spans = ((0, 256), (256, 256), (512, 256))
    assert check(src_spans=spans, src_shapes=((128,),) * 3).in_place
    assert check(src_spans=spans, src_shapes=((129,),) * 3).fallback_reason == "insufficient_capacity"
    assert check(src_spans=spans, live_spans=((766, 4),)).fallback_reason == "overlapping_spans"
    assert check(src_spans=((6, 2), (12, 2), (18, 2)), alignment=6).fallback_reason == "misaligned"


def test_emitted_alias_guard(emitted, tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ unavailable")
    _, source = emitted
    start = source.index("inline bool selkie_check_inplace_alias(")
    guard = source[start:source.index("struct Submission", start)]
    headers = "#include <cassert>\n#include <stddef.h>\n#include <stdint.h>\n"
    probe = r"""
int main() {
    alignas(256) unsigned char storage[768];
    void *g = storage, *u = storage + 256, *h = storage + 512;
    auto check = [](void* a, void* b, void* c, size_t n, size_t align = 256) {
        return selkie_check_inplace_alias(a,b,c,a,b,c,n,0,0,0,align);
    };
    assert(check(g,u,h,256));
    assert(check(storage+2,storage+4,storage+6,2,2));
    assert(!check(g,u,h,0) && !check(g,u,h,1));
    assert(!check(nullptr,u,h,256) && !check(storage+2,u,h,128));
    assert(!check(g,u,h,258) && !check(g,g,h,2) && !check(g,u,g,2) && !check(g,u,u,2));
    assert(!selkie_check_inplace_alias(g,u,h,u,g,h,256,0,0,0));
    assert(!selkie_check_inplace_alias(g,u,h,g,u,h,256,1,0,0));
    assert(!selkie_check_inplace_alias(g,u,h,g,u,h,256,0,1,0));
    assert(!selkie_check_inplace_alias(g,u,h,g,u,h,256,0,0,1));
    auto ptr = [](uintptr_t p) { return reinterpret_cast<void*>(p); };
    assert(!check(ptr(6),ptr(12),ptr(18),2,6));
    void* end = ptr(UINTPTR_MAX - 255);
    assert(!check(end,u,h,256) && !check(g,end,h,256) && !check(g,u,end,256));
}
"""
    binary = tmp_path / "alias_guard"
    subprocess.run([compiler, "-std=c++17", "-x", "c++", "-", "-o", str(binary)],
                   input=headers + guard + probe, text=True, check=True)
    subprocess.run([str(binary)], cwd=tmp_path, check=True)
