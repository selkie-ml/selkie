"""Cold decoder compilation, proof isolation and exact expansion checks."""
from collections import Counter
from dataclasses import fields, replace
import gc
import math
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pytest

from selkie import models
from selkie.algebra.fidelity import Fidelity, FidelityTier
from selkie.contracts import VerificationError
from selkie.dsl import (AlgebraicExposurePolicy as Policy, AlgebraicRuleId as Rule,
                        DeploymentOverlay, ObservableContract)
from selkie.ir import (OpNode, StateSlot, TensorSpec, WeightSpec, build_visit_template_table,
                       discover_sibling_epochs, materialize_sibling_epochs)
from selkie.lower import algebraic_exposure as algebra
from selkie.lower.causal_slice import (_template_regions, quotient_model_for_templates, specialize_causal_slice,
                                       specialize_causal_slice_templates)
from selkie.lower.fusion import fuse_model, fuse_model_template_scoped, verify_fused_graph
from selkie.models.llama import _Decoder
from selkie.ops import OpKind as K
from selkie.verifier import derive_commit_bindings


POLICY = Policy(2, chain_only=True, indexed_loads=True)
PREFILL_ONLY = (Rule.FINAL_STATE, Rule.WINDOW_RING)


def _chain(spec, n=4):
    return ObservableContract("prefill_chunk", n, last=n, finite_scope="declared",
                              values=((spec.post_ops[-1].outputs[0].name, (1 << n) - 1),))


def _flat_storage(table):
    assert not hasattr(table, "__dict__")
    for field in fields(table):
        value = getattr(table, field.name)
        if type(value) is tuple:
            assert all(type(x) in (int, str) for x in gc.get_referents(value))
        else:
            assert type(value) in (int, str, bytes)


def _labels(graph):
    labels = {op.op_id: i for i, region in enumerate(graph.ops) for op in region.ops}
    return tuple(labels[o.op_id] for o in graph.model.ops)


def _bindings(rows):
    alias, reduced, indexed, rings = {}, {}, {}, {}
    for w in rows:
        if w.rule_id in (Rule.PENDING_VIEW, Rule.INDEX_VIEW, Rule.BROADCAST_VIEW):
            alias[w.operand] = w.dimensions[0 if w.rule_id is Rule.BROADCAST_VIEW else 1]
        elif w.rule_id is Rule.WINDOW_RING:
            rings[w.operand] = (w.dimensions[1], w.capacity)
        else:
            reduced[w.operand] = w.capacity
            indexed[w.before_ops[0]] = w
    for x in alias:
        while alias[x] in alias:
            alias[x] = alias[alias[x]]
    return alias, reduced, indexed, rings


def _parity(spec, c, *, fallback=False):
    plan = specialize_causal_slice(spec, c)
    reference = algebra.expose_algebraic_dead_work(spec, plan, POLICY)
    with patch.object(algebra, "certify_algebraic_exposure",
                      wraps=algebra.certify_algebraic_exposure) as certify:
        result = algebra.expose_algebraic_dead_work_templates(spec, c, POLICY)
    assert result.used_fallback is fallback
    assert Counter(result.rewrites) == Counter(reference.rewrites)
    assert (result.alias, result.reduced, result.indexed, result.rings) == _bindings(reference.rewrites)
    assert len({w.slot for w in result.rewrites}) == result.witness_count
    if c.mode.value != "prefill_for_decode":
        assert not any(w.rule_id in PREFILL_ONLY for w in result.rewrites)
    if fallback:
        assert result.certificates == (reference,)
        assert result.quotient.compact is spec
        assert specialize_causal_slice_templates(spec, c) == ((spec, plan),)
    else:
        table = result.table
        assert 0 < certify.call_count <= table.key_count <= 2 * table.template_count
        assert len(result.quotient.compact.visits) == len(result.keys) == table.key_count
        assert all(w.fidelity is FidelityTier.EXACT_0ULP for w in result.rewrites)
        assert all(result.keys[k][1] == (("state", "Z"),) for k in table.key_ids[:-1])
        assert result.keys[table.key_ids[-1]][1] == (("accept", "Z"), ("state", "Z"))
        _flat_storage(table)
        _flat_storage(result.lifted)
        ops = spec.ops
        assert all(ops[start:stop] == visit.ops for start, stop, visit in
                   zip(table.op_starts, table.op_stops, spec.visits, strict=True))
    graph = fuse_model(spec)
    fused = fuse_model_template_scoped(spec, quotient=result.quotient, materialize=True)
    assert fused.used_fallback is fallback
    assert fused.region_labels == _labels(graph)
    assert fused.graph == graph
    verify_fused_graph(fused.graph)
    return result, fused


@pytest.mark.parametrize("scale", (1, 2, 4, 8))
def test_stacked_decoders(scale):
    spec = models.qwen4_35b_a3b(layers=40 * scale)
    result, fused = _parity(spec, _chain(spec))
    assert result.witness_count and result.table.template_count < 8
    assert spec.visits[1].ops[0].op is K.RMSNorm
    assert result.table.op_starts[1] in fused.stitch_links
    assert len(fused.stitch_links) == len(spec.visits)
    assert all(fused.region_labels[i-1] == fused.region_labels[i] for i in fused.stitch_links)


def test_mix_prefix_and_shared_packs():
    spec = models.inkling_2_mini()
    assert len({v.shared_pack_id for v in spec.visits}) < len(spec.visits)
    reversible, _ = _parity(spec, _chain(spec), fallback=True)
    assert reversible.table.fallback_reason == "nonlocal mix producer"
    previous = {}
    for v in reversible.quotient.compact.visits:
        for op in v.ops:
            if op.op is K.GatedLowRankMix:
                assert op.inputs[-1] == previous[v.shared_pack_id]
        previous[v.shared_pack_id] = v.ops[-1].outputs[0].name
    assert reversible.indexed and not reversible.rings
    spec = replace(spec, commit_bindings=derive_commit_bindings(spec))
    prefill, _ = _parity(spec, ObservableContract("prefill_for_decode", 4, finite_scope="declared"),
                         fallback=True)
    assert prefill.rings and not prefill.keys


def test_prefill_state_port_relocation():
    spec = models.qwen4_35b_a3b(models.Qwen4Config.tiny(layers=12, max_len=256))
    result, _ = _parity(spec, ObservableContract("prefill_for_decode", 128, finite_scope="declared"))
    assert sum(w.rule_id is Rule.FINAL_STATE for w in result.rewrites) == 9


def _replace_visit(spec, i, v):
    return replace(spec, visits=(*spec.visits[:i], v, *spec.visits[i+1:]))


def _with_write(spec):
    v = spec.visits[0]
    w = WeightSpec("cell_matrix", (3 * spec.d_model, spec.d_model), "bf16")
    slot = StateSlot("scratch", (1, spec.d_model), "f32", "recurrent", "round_temp", "clear_each_round")
    op = OpNode("advance", K.RecurrentCell, (v.ops[-1].outputs[0].name, "ancestors", "active_M"),
                (TensorSpec("cell_output", "bf16", (1, spec.max_verify_m, spec.d_model)),),
                (w.name, w.name), (slot.name,), (slot.name,),
                attrs=(("kind", "gru"), ("state_dim", spec.d_model)))
    v = replace(v, ops=(*v.ops, op), state_reads=(*v.state_reads, slot.name), state_writes=(slot.name,))
    pack, *rest = spec.weight_packs
    return replace(_replace_visit(spec, 0, v), state_slots=(*spec.state_slots, slot),
                   weight_packs=(replace(pack, weights=(*pack.weights, w)), *rest))


def test_epoch_and_effect_fallback():
    spec = models.llama3_8b(layers=4)
    epochs = discover_sibling_epochs(spec)
    assert all(epochs) and all(not v.sibling_epochs for v in spec.visits)
    attached = materialize_sibling_epochs(spec)
    assert discover_sibling_epochs(attached) == epochs
    v = spec.visits[1]
    explicit = _replace_visit(spec, 1, replace(v, sibling_epochs=(epochs[1][0][:2],)))
    written = _with_write(spec)
    for source in (attached, explicit, written):
        assert build_visit_template_table(source).used_fallback
        _parity(source, _chain(source), fallback=True)
    # Inconsistent summaries must choose the ordinary verifier too.
    v = written.visits[0]
    for broken in (replace(v, state_writes=()), replace(v, ops=v.ops[:-1])):
        source = _replace_visit(written, 0, broken)
        with pytest.raises(VerificationError):
            quotient_model_for_templates(source)
        with pytest.raises(VerificationError):
            fuse_model_template_scoped(source)


def test_unknown_prefix_falls_back():
    spec = models.llama3_8b(layers=3)
    v = spec.visits[1]
    carry = v.ops[0].inputs[0]
    extra = OpNode("prefix", K.ElementwiseAct, (carry, carry),
                   (replace(v.ops[0].outputs[0], name="prefix"),),
                   attrs=(("gate_cap", 0.), ("op", "add"), ("up_cap", 0.)))
    spec = _replace_visit(spec, 1, replace(v, ops=(extra, *v.ops)))
    _parity(spec, _chain(spec), fallback=True)


@pytest.mark.parametrize("options", [
    dict(ar_inplace=True), dict(pack_state_slabs=False), dict(enabled_rules=()),
    dict(disabled_rules=("fanout_linear",)), dict(overlay=DeploymentOverlay()),
])
def test_fusion_options(options):
    spec = models.llama3_8b(layers=3)
    result = fuse_model_template_scoped(spec, **options)
    assert result.used_fallback and result.graph == fuse_model(spec, **options)
    verify_fused_graph(result.graph)


def test_tree_and_multiple_streams():
    spec = models.llama3_8b(layers=3, max_batch=2)
    for c in (ObservableContract("speculative_verify_tree", 4, parents=(-1, 0, 0, 2),
                                 finite_scope="declared"), replace(_chain(spec), streams=2)):
        result, _ = _parity(spec, c, fallback=True)
        assert not any(w.rule_id in PREFILL_ONLY for w in result.rewrites)


def test_static_shortlist():
    for dtype in (np.int32, np.uint64, np.float64):
        algebra.validate_shortlist_static(np.array([0, 4, 4], dtype=dtype), 5)
    for invalid in (np.array([2**64-1], np.uint64), np.array([2**32], np.uint64),
                    np.array([-1]), np.array([5]), np.array([5.0]), np.array([1.00000000001]),
                    np.array([np.nan]), np.array([np.inf]), np.array([-np.inf])):
        with pytest.raises(VerificationError):
            algebra.validate_shortlist_static(invalid, 5)


@pytest.mark.parametrize("allow", (True, False))
def test_training_opt_in(allow):
    spec = models.llama3_8b(layers=2, max_batch=2)
    c = ObservableContract("train_fwd_bwd", 128, streams=2, finite_scope="declared",
                           labels=(1 << 128) - (1 << 64))
    p = Policy(2, FidelityTier.REAL_EXACT_BOUNDED_FP, "gradients", 0.02, finite_vjp=True)
    plan = specialize_causal_slice(spec, c)
    index = algebra._build_algebraic_index(spec, plan)
    options = dict(allow_real_exact_bounded_fp=allow)
    assert bool(tuple(algebra.propose(index, p, **options))) is allow
    direct = algebra.expose_algebraic_dead_work(spec, plan, p, **options)
    assert bool(direct.rewrites) is allow
    assert all(w.rule_id is Rule.MASKED_DW for w in direct.rewrites)
    for source in (plan, c):
        result = algebra.expose_algebraic_dead_work_templates(spec, source, p, **options)
        assert result.used_fallback and result.certificates == (direct,)
    assert fuse_model_template_scoped(spec, contract=c).used_fallback


def test_boundary_domains_and_tampering():
    spec = models.llama3_8b(layers=7)
    c = _chain(spec)
    expose = algebra.expose_algebraic_dead_work_templates
    result = expose(spec, c, POLICY)
    assert result.table.template_count == 1 and len(result.keys) == 2
    alternate = (("accept", "P"), ("state", "Z"), ("passive", Fidelity.approx(0.01)))
    changed = expose(spec, c, POLICY, observer=alternate)
    assert changed.keys[0] == result.keys[0] and changed.keys[1][1] == alternate
    with pytest.raises(VerificationError):
        expose(spec, c, POLICY, observer=alternate, expected_keys=result.keys)
    with pytest.raises(VerificationError):
        expose(spec, c, POLICY, observer=(("state", "Z"),))
    with pytest.raises(VerificationError):
        expose(spec, c, replace(POLICY, indexed_loads=False), expected_keys=result.keys)
    with pytest.raises(VerificationError):
        expose(spec, c, POLICY, expected_keys=result.keys,
               cost_profile=replace(result.certificates[0].cost_profile, issue_us=1.0))
    changed_op = replace(spec.visits[2].ops[0], attrs=tuple(
        (k, 1e-4 if k == "eps" else v) for k, v in spec.visits[2].ops[0].attrs))
    changed_visit = replace(spec.visits[2], ops=(changed_op, *spec.visits[2].ops[1:]))
    mutated = _replace_visit(spec, 2, changed_visit)
    with pytest.raises(VerificationError):
        expose(mutated, c, POLICY, expected_keys=result.keys)
    with pytest.raises(VerificationError):
        _ = replace(result, keys=changed.keys).rewrites
    q = result.quotient
    with pytest.raises(VerificationError):
        fuse_model_template_scoped(spec, quotient=replace(q, table=replace(q.table, key_ids=(0,)*7)))
    with pytest.raises(VerificationError):
        fuse_model_template_scoped(replace(spec), quotient=q)
    with pytest.raises(VerificationError):
        algebra._resolve_aliases({"a": "b", "b": "a"})
    duplicate = _replace_visit(spec, 2, replace(spec.visits[2], state_reads=spec.visits[0].state_reads))
    with pytest.raises(VerificationError):
        expose(duplicate, c, POLICY)
    with patch("selkie.ir.sha256") as digest, pytest.raises(VerificationError, match="collision"):
        digest.return_value.digest.return_value = b"collision"
        digest.return_value.hexdigest.return_value = "collision"
        build_visit_template_table(models.qwen4_35b_a3b())


def test_type_sensitive_interning():
    spec = models.llama3_8b(layers=7)
    for i, value in enumerate((1, 1., -0., 0.), 1):
        v = spec.visits[i]
        op = replace(v.ops[0], attrs=tuple((k, value if k == "scale_offset" else x)
                                          for k, x in v.ops[0].attrs))
        spec = _replace_visit(spec, i, replace(v, ops=(op, *v.ops[1:])))
    table = build_visit_template_table(spec)
    assert table.template_count == 4 and table.key_count == 5
    assert len(set(table.template_ids[1:5])) == 4
    invalid = replace(op, attrs=tuple((k, True if k == "scale_offset" else x) for k, x in op.attrs))
    with pytest.raises(VerificationError):
        build_visit_template_table(_replace_visit(spec, i, replace(v, ops=(invalid, *v.ops[1:]))))
    for field in ("max_batch", "vocab", "schema_version", "max_len", "max_verify_m", "d_model"):
        other = replace(spec, **{field: getattr(spec, field) + 1})
        try:
            derive_commit_bindings(other)
        except VerificationError:
            with pytest.raises(VerificationError):
                build_visit_template_table(other)
        else:
            assert build_visit_template_table(other).template_digests != table.template_digests


def _two_heads():
    g = _Decoder(64, 128, 1, 32, 4, "bf16", "bf16", 1e-6)
    x = g.embed()
    for i in range(6):
        with g.layer(i):
            if i == 5:
                g.slot("continuation", (64,), "bf16", "recurrent", "overwrite", x)
                scores = g.linear("base_scores", x, 128, role="lm_head")
                token, = g.op("StochasticSelect", (scores,), (("prediction", 0, "i32"),),
                              mode="greedy", temperature=0., top_p=1.)
                embedded = g.embed()
                g.ops[-1] = replace(g.ops[-1], inputs=(token,))
                x = g.act("combined", "add", 64, x, embedded)
            norm = g.norm("norm", x, 64)
            y = g.gqa(norm, 4, 2, 16, 10000., 1.)
            x = g.act("out", "add", 64, x, y)
    return g.finish("Two heads", g.norm("end", x, 64))


def test_selection_cut_preserves_both_observations():
    spec = _two_heads()
    c = _chain(spec)
    parts = tuple((s, specialize_causal_slice(s, scope)) for s, scope in _template_regions(spec, c))
    edits = tuple(w for section, plan in parts
                  for w in algebra.expose_algebraic_dead_work(section, plan, POLICY).rewrites)
    with patch.object(algebra, "certify_algebraic_exposure",
                      wraps=algebra.certify_algebraic_exposure) as certify:
        result = algebra.expose_algebraic_dead_work_templates(spec, c, POLICY)
    assert not result.used_fallback and certify.call_count == 2 <= result.table.key_count
    assert result.rewrites == edits and edits
    assert all(sum(o.op is K.StochasticSelect for o in s.ops) == 1 for s, _ in parts)
    fused = fuse_model_template_scoped(spec, quotient=result.quotient, materialize=True)
    assert fused.graph == fuse_model(spec)
    verify_fused_graph(fused.graph)


def test_reject_invalid_dropped_source_and_forged_continuation():
    spec = models.llama3_8b(layers=5)
    bad_pack = _replace_visit(spec, 2, replace(spec.visits[2], shared_pack_id=0))
    decoder = _two_heads()
    commits = tuple(replace(b, producer="unbound") if b.rule == "overwrite" else b
                    for b in decoder.commit_bindings)
    for source in (bad_pack, replace(decoder, commit_bindings=commits)):
        for check in (derive_commit_bindings, build_visit_template_table, quotient_model_for_templates,
                      fuse_model_template_scoped, lambda s: fuse_model_template_scoped(s, materialize=True),
                      lambda s: algebra.expose_algebraic_dead_work_templates(s, _chain(s), POLICY)):
            with pytest.raises(VerificationError):
                check(source)


def test_seals_reject_rebuilt_origins_and_swapped_rows():
    spec = models.llama3_8b(layers=6)
    result = algebra.expose_algebraic_dead_work_templates(spec, _chain(spec), POLICY)
    q = result.quotient
    bad = replace(q.table, key_ids=q.table.key_ids[:-1])
    for origin in (q._origin, (spec, q.compact, bad, q.contract)):
        forged = replace(q, table=bad, _origin=origin)
        with pytest.raises(VerificationError):
            fuse_model_template_scoped(spec, quotient=forged)
        with pytest.raises(VerificationError):
            _ = replace(result, quotient=forged).rewrites
    rows = replace(result.lifted, operands=("invented", *result.lifted.operands[1:]))
    for origin in (result._origin, (q, result.keys, result.certificates, rows)):
        with pytest.raises(VerificationError):
            _ = replace(result, lifted=rows, _origin=origin).rewrites
    with pytest.raises(VerificationError):
        _ = replace(result, certificates=()).alias


def test_boundary_pack_and_tie_closure():
    spec = models.llama3_8b(layers=6)
    packs = list(spec.weight_packs)
    # Each retained pack brings along another member with a tie into the next pack.
    for i, j in ((1, 1), (2, -1)):
        weights = list(packs[i].weights)
        weights[j] = replace(weights[j], tied_to=packs[i+1].weights[j].name)
        packs[i] = replace(packs[i], weights=tuple(weights))
    norm = replace(spec.post_ops[0], weights=(packs[1].weights[0].name,))
    spec = replace(spec, post_ops=(norm, *spec.post_ops[1:]), weight_packs=tuple(packs))
    result, fused = _parity(spec, _chain(spec))
    assert {1, 2, 3} <= {p.pack_id for p in result.quotient.compact.weight_packs}
    assert 1 not in result.table.representatives
    assert fuse_model_template_scoped(spec).region_labels == fused.region_labels


def test_global_ties_ordered_commit_and_choice_change_keys():
    spec = models.llama3_8b(layers=6)
    packs = list(spec.weight_packs)
    p = packs[3]
    tied = replace(p.weights[0], tied_to=packs[1].weights[0].name)
    packs[3] = replace(p, weights=(tied, *p.weights[1:]))
    commits = spec.commit_bindings[::-1]
    sink = spec.post_ops[-1]
    reordered = replace(sink, inputs=(*sink.inputs[:5], *(x for b in commits for x in b.values)),
                        state_writes=tuple(b.slot for b in commits))
    two = _two_heads()
    sink = two.post_ops[-1]
    choice = two.visits[-1].ops[1].outputs[0].name
    changed = replace(sink, inputs=(choice, *sink.inputs[1:]))
    for original, other in (
        (spec, replace(spec, weight_packs=tuple(packs))),
        (spec, replace(spec, post_ops=(*spec.post_ops[:-1], reordered), commit_bindings=commits)),
        (two, replace(two, post_ops=(*two.post_ops[:-1], changed))),
    ):
        old = algebra.expose_algebraic_dead_work_templates(original, _chain(original), POLICY)
        new = algebra.expose_algebraic_dead_work_templates(other, _chain(other), POLICY)
        assert old.keys and new.keys and old.keys != new.keys
        assert old.table.template_digests != new.table.template_digests
        with pytest.raises(VerificationError, match="stale"):
            algebra.expose_algebraic_dead_work_templates(other, _chain(other), POLICY, expected_keys=old.keys)


def test_epoch_crossing_selection_stays_unsplit():
    spec = _two_heads()
    v = spec.visits[-1]
    score, select = v.ops[:2]
    sibling = replace(score, op_id="independent", outputs=(replace(score.outputs[0], name="extra"),))
    v = replace(v, ops=(score, select, sibling, *v.ops[2:]),
                sibling_epochs=((score.op_id, sibling.op_id),))
    sink = spec.post_ops[-1]
    sink = replace(sink, inputs=(select.outputs[0].name, *sink.inputs[1:]))
    # One score observation, with the selector in the last visit.
    spec = replace(spec, visits=(*spec.visits[:-1], v), post_ops=(*spec.post_ops[:-2], sink))
    _parity(spec, _chain(spec), fallback=True)


def test_nonlocal_broadcast_uses_full_certificate():
    spec = models.qwen4_35b_a3b(models.Qwen4Config.tiny(layers=8))
    embedding, init = spec.pre_ops
    v = spec.visits[0]
    attrs = tuple((k, spec.d_model if k == "dim" else x) for k, x in v.ops[0].attrs)
    norm = replace(v.ops[0], op_id="entry_norm", inputs=init.inputs, weights=(), attrs=attrs,
                   outputs=(replace(embedding.outputs[0], name="entry_norm"),))
    spec = replace(_replace_visit(spec, 0, replace(v, ops=(norm, init, *v.ops))), pre_ops=(embedding,))
    c = _chain(spec)
    direct = algebra.expose_algebraic_dead_work(spec, specialize_causal_slice(spec, c), POLICY)
    assert any(w.rule_id is Rule.BROADCAST_VIEW for w in direct.rewrites)
    result = algebra.expose_algebraic_dead_work_templates(spec, c, POLICY)
    assert result.used_fallback and result.table.fallback_reason == "nonlocal witness"
    assert result.certificates == (direct,) and result.rewrites == direct.rewrites


def _measure(run, samples):
    gc.collect()
    run()
    start_gc = gc.get_stats()[2]["collections"]
    times, fallbacks = [], 0
    for i in range(samples):
        start = perf_counter_ns()
        exposure, fusion = run()
        times.append((perf_counter_ns() - start) / 1e6)
        fallbacks += int(getattr(exposure, "used_fallback", False))
        fallbacks += int(getattr(fusion, "used_fallback", False))
        if i + 1 < samples:
            del exposure, fusion
    gen2 = gc.get_stats()[2]["collections"] - start_gc
    times.sort()
    stats = median(times), times[math.ceil(.99 * samples)-1], times[-1], gen2, fallbacks
    return stats, exposure, fusion


def _bench_model(spec, samples, minimum_templates):
    """Cold includes full source verification, including its GC-tracked inventories."""
    assert gc.isenabled()
    contract = _chain(spec)

    def reference():
        plan = specialize_causal_slice(spec, contract)
        return algebra.expose_algebraic_dead_work(spec, plan, POLICY), fuse_model(spec)

    def templates(materialize=False):
        result = algebra.expose_algebraic_dead_work_templates(spec, contract, POLICY)
        return result, fuse_model_template_scoped(spec, quotient=result.quotient,
                                                 materialize=materialize)

    print(f"GC ON visits={len(spec.visits)} ops={len(spec.ops)}")
    print("heap path n p50_ms p99_ms max_ms speedup templates keys witnesses leaks fallbacks gen2")
    for heap, count in (("clean", 0), ("crowded", 250_000)):
        roots = [[] for _ in range(count)]
        for root in roots:
            root.append(root)
        assert all(gc.is_tracked(x) for x in roots)
        # Check parity against the final timed reference, outside the timer.
        # Release all graphs before the next path's GC and warmup.
        ref_n, flat_n, expanded_n = samples
        ref_stats, expected, stock = _measure(reference, ref_n)
        trial, partition = templates()
        expanded, materialized = templates(True)
        assert partition.region_labels == _labels(stock)
        assert materialized.graph == stock
        assert Counter(expected.rewrites) == Counter(trial.rewrites) == Counter(expanded.rewrites)
        assert not trial.used_fallback and not partition.used_fallback
        assert trial.table.template_count >= minimum_templates
        leaks = sum(w.rule_id in PREFILL_ONLY for w in trial.rewrites)
        assert not leaks
        table, witnesses = trial.table, trial.witness_count
        del expected, stock, trial, partition, expanded, materialized

        def report(name, n, stats):
            mid, tail, worst, gen2, fallbacks = stats
            speedup = ref_stats[0] / mid
            print(f"{heap} {name} {n} {mid:.3f} {tail:.3f} {worst:.3f} {speedup:.2f}x "
                  f"{table.template_count} {table.key_count} {witnesses} {leaks} {fallbacks} {gen2}",
                  flush=True)
            assert gc.isenabled() and len(roots) == count and not fallbacks
            if name == "flat":
                # The full verifier runs even for dropped visits. Its allocations
                # may collect generation 2, so test the observed end-to-end tail.
                assert speedup >= 4 and tail < 2 * mid

        report("reference", ref_n, ref_stats)
        report("flat", flat_n, _measure(templates, flat_n)[0])
        report("expanded", expanded_n, _measure(lambda: templates(True), expanded_n)[0])


def _benchmarks(samples):
    _bench_model(models.llama3_8b(layers=8 * 193), samples, 1)
    _bench_model(models.qwen4_35b_a3b(layers=8 * 40), samples, 3)


def test_bench_cold_compile():
    """Short regression run. Direct invocation measures 100 flat samples per heap."""
    _benchmarks((3, 10, 3))


if __name__ == "__main__":
    _benchmarks((5, 100, 6))
