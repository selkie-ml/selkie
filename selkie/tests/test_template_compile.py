"""Template admission, proof isolation, exact relocation and CPU timings."""
from collections import Counter
from dataclasses import replace
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import pytest

from selkie import models, numeric
from selkie.contracts import VerificationError
from selkie.dsl import AlgebraicExposurePolicy, AlgebraicRuleId, ObservableContract
from selkie.lower import algebraic_exposure as algebra, run_auto_fusion_pipeline as run
from selkie.lower import fusion, template_compile as tc
from selkie.lower.fusion_cost import M5_ULTRA_CARBON_REFERENCE
from selkie.lower.causal_slice import quotient_model_for_templates, specialize_causal_slice
from selkie.lower.prefusion import (assignment_seal_key, build_prefusion_plan, prefusion_digest,
                                    verify_prefusion)
from selkie.ops import OpKind
from selkie.target import SYNTHETIC_M5U_PROFILE


def _median_ms(fn):
    samples = []
    for _ in range(7):
        start = perf_counter_ns()
        result = fn()
        samples.append((perf_counter_ns() - start) / 1e6)
    return median(samples), result


@pytest.mark.parametrize("build,limit", [
    (lambda: models.qwen4_35b_a3b(layers=320), 15),
    (models.llama3_8b, 8), (models.qwen3_30b_a3b, 10), (models.inkling_2_mini, None),
])
def test_latency_and_parity(build, limit, monkeypatch, capsys):
    spec = build()
    monkeypatch.setattr(numeric, "precision_env_key", lambda: None, raising=False)
    cold, prepared = _median_ms(lambda: tc.prepare_fusion(spec))
    compact, program = _median_ms(lambda: run(prepared, materialize=False))
    expanded, result = _median_ms(lambda: run(prepared))
    assert isinstance(program, tc.TemplateProgram) and not program.used_fallback
    assert len(program.compact_graph.model.visits) == program.table.key_count
    assert program.source_digest == prepared.spec_digest
    monkeypatch.setattr(numeric, "precision_env_key", lambda: b"test environment")
    cached = tc.prepare_fusion(spec)
    hit, again = _median_ms(lambda: tc.prepare_fusion(spec))
    assert again is cached
    with capsys.disabled():
        print(f"\n{spec.name} {len(spec.visits)} visits, medians in ms "
              f"cold={cold:.3f} compact={compact:.3f} materialized={expanded:.3f} cache_hit={hit:.3f}")
    assert limit is None or compact < limit
    plan = build_prefusion_plan(spec)
    assert program.prefusion_plan == result.prefusion_plan == plan
    assert result.fused_graph == fusion.fuse_model(spec, prefusion=plan, cost_guided=True)
    fusion.verify_fused_graph(result.fused_graph, proof_carrying=True)
    verify_prefusion(spec, plan)
    if len(spec.visits) == 320:
        assert program.table.key_count == 3 and len(program.compact_graph.model.ops) == 77
        assert program.region_labels == fusion._region_labels(result.fused_graph)
        structural = fusion.fuse_model_template_scoped(spec, materialize=True)
        assert not structural.used_fallback and len(structural.compact_graph.model.ops) == 77
        assert structural.graph == fusion.fuse_model(spec)
        _witness_parity(spec, ObservableContract("decode_step", 1, finite_scope="declared"))


def _witness_parity(spec, contract):
    """Compare every field of relocated exact witnesses, including cost receipts."""
    q = quotient_model_for_templates(spec, contract, allow_pack_closure=True)
    policy = AlgebraicExposurePolicy(2, chain_only=True, indexed_loads=True)

    def expose(model):
        return algebra.expose_algebraic_dead_work(
            model, specialize_causal_slice(model, contract), policy).rewrites

    full, compact = expose(spec), expose(q.compact)
    moves = algebra._lift_witnesses(q, compact)
    lifted = []
    for i, j in enumerate(moves.proof_ids):
        w, operand = compact[j], moves.operands[i]
        dims = tuple(moves.sources[i] if type(x) is str else x for x in w.dimensions)
        slot = ("state:" if w.rule_id is AlgebraicRuleId.WINDOW_RING else "ssa:") + operand
        ops = (moves.first_ops[i], moves.last_ops[i])[:len(w.before_ops)]
        lifted.append(replace(w, before_ops=ops, operand=operand, dimensions=dims, slot=slot,
                              cost_gate=replace(w.cost_gate, operand=operand)))
    assert full and Counter(lifted) == Counter(full)


@pytest.mark.parametrize("mode,n", [("decode_step", 1), ("prefill_chunk", 4), ("prefill_for_decode", 4)])
def test_mix_closure_and_witnesses(mode, n):
    spec = models.inkling_2_mini()
    c = ObservableContract(mode, n, last=n, finite_scope="declared")
    p = tc.prepare_fusion(spec, contract=c)
    program = run(p, materialize=False)
    assert not program.used_fallback and 0 < program.table.key_count <= 9
    assert len(program.compact_graph.model.ops) == 154
    previous = {}
    for visit in program.compact_graph.model.visits:
        for op in visit.ops:
            if op.op is OpKind.GatedLowRankMix:
                assert op.inputs[-1] == previous[visit.shared_pack_id]
        previous[visit.shared_pack_id] = visit.ops[-1].outputs[0].name
    assert program.compact_graph.model.commit_bindings
    assert tc.compile_prepared_fusion(p) == fusion.fuse_model(spec, cost_guided=True, prefusion=p.prefusion_plan)
    _witness_parity(spec, c)


def test_one_analysis_and_pressure(monkeypatch):
    spec = models.qwen4_35b_a3b(layers=40)
    analyzed, priced, verified = [], [], []

    def record(fn, log):
        def wrapper(arg, *args, **kwargs):
            log.append(len(getattr(arg, "model", arg).visits))
            return fn(arg, *args, **kwargs)
        return wrapper

    options = dict(profile_or_hw=SYNTHETIC_M5U_PROFILE, external_cache_pressure_bytes=1234,
                   cost_guided=True, discover_clusters=True, allow_sibling_fusion=False,
                   pack_state_slabs=False, ar_inplace=True, disabled_rules=("dense_swiglu",))
    with monkeypatch.context() as patch:
        patch.setattr(fusion, "_plan", record(fusion._plan, analyzed))
        patch.setattr(fusion, "estimate_model_cache_pressure", record(fusion.estimate_model_cache_pressure, priced))
        patch.setattr(tc, "derive_commit_bindings", record(tc.derive_commit_bindings, verified))
        p = tc.prepare_fusion(spec, **options)
        program = run(p, materialize=False)
        graph = run(p).fused_graph
    assert verified == priced == [40] and analyzed == [p.table.key_count] == [3]
    assert program.compact_graph.cache_pressure == graph.cache_pressure == p.cache_pressure
    assert graph == fusion.fuse_model(spec, prefusion=p.prefusion_plan, **options)
    scoped = fusion.fuse_model_template_scoped(spec, prefusion=p.prefusion_plan, materialize=True,
                                               proof_carrying_verify=True, **options)
    assert not scoped.used_fallback and scoped.graph == graph


def _word(word):
    s = models.llama3_8b(layers=len(word))
    visits = []
    for letter, v in zip(word, s.visits, strict=True):
        first = v.ops[0]
        if letter == "B":
            attrs = tuple((k, x * 2 if k == "eps" else x) for k, x in first.attrs)
            first = replace(first, attrs=attrs)
        visits.append(replace(v, ops=(first, *v.ops[1:])))
    return replace(s, visits=tuple(visits))


@pytest.mark.parametrize("word", ["ABAA", "ABBA", "ABAAA"])
def test_escape_and_commit_masks(word):
    spec = _word(word)
    hidden = spec.visits[2].ops[11].outputs[0].name
    contract = ObservableContract("decode_step", 1, diagnostics=((hidden, 1),))
    p = tc.prepare_fusion(spec, contract=contract)
    args = p.visit_args
    assert args[0].commit_mask == args[2].commit_mask != 0
    assert args[2].escape_mask & args[2].commit_mask == args[2].commit_mask
    assert args[0].escape_mask != args[2].escape_mask and p.table.key_ids[0] != p.table.key_ids[2]
    if len(word) == 5:
        assert tc.prepare_fusion(spec).table.key_ids[2:4] == (2, 2)
        assert p.table.key_ids[2] != p.table.key_ids[3]
    result = run(p)
    assert hidden in {t.name for f in result.fused_graph.ops for t in f.outputs}
    assert result.fused_graph == fusion.fuse_model(spec, cost_guided=True, prefusion=p.prefusion_plan)
    fusion.verify_fused_graph(result.fused_graph, proof_carrying=True)
    verify_prefusion(spec, result.prefusion_plan)


def test_order_and_forgery():
    a, b = _word("ABAA"), _word("ABBA")
    pa, pb = map(tc.prepare_fusion, (a, b))
    assert assignment_seal_key(a, pa.table) != assignment_seal_key(b, pb.table)
    plan = pa.prefusion_plan
    with pytest.raises(VerificationError):
        verify_prefusion(b, plan)
    swapped = replace(pa.table, key_ids=pb.table.key_ids)
    bad = replace(plan, template_table=swapped,
                  assignment_key=assignment_seal_key(a, swapped, regime=plan.regime))
    with pytest.raises(VerificationError):
        verify_prefusion(a, replace(bad, digest=prefusion_digest(bad)))
    q = pa.quotient
    for forged in (replace(q, table=swapped), replace(q, visit_args=q.visit_args[::-1]),
                   replace(q, _origin=b""), replace(q, spec=b)):
        with pytest.raises(VerificationError):
            fusion.fuse_model_template_scoped(forged.spec, quotient=forged)
    with pytest.raises(VerificationError):
        tc.compile_prepared_fusion(replace(pa))
    graph = tc.compile_prepared_fusion(pa)
    forged = replace(graph.ops[0], pattern="forged")
    with pytest.raises(VerificationError):
        fusion.verify_fused_graph(replace(graph, ops=(forged, *graph.ops[1:])), proof_carrying=True)
    dropped = _word("ABAAA")
    admitted = tc.prepare_fusion(dropped)
    assert 3 not in admitted.table.representatives
    object.__setattr__(dropped.visits[3].ops[0], "op_id", "changed")
    with pytest.raises(VerificationError):
        verify_prefusion(dropped, admitted.prefusion_plan)
    assert run(admitted).fused_graph.model == _word("ABAAA")


def test_environment_isolation_and_optional_selection(monkeypatch):
    spec = _word("ABAA")
    monkeypatch.setattr(numeric, "precision_env_key", lambda: None, raising=False)
    p = tc.prepare_fusion(spec)
    assert tc._precision_env_key() is None and tc.prepare_fusion(spec) is not p
    assert run(p, materialize=False).source_digest == p.spec_digest
    monkeypatch.setattr(numeric, "precision_env_key", lambda: b"one")
    a = tc.prepare_fusion(spec)
    assert tc.prepare_fusion(replace(spec)) is a
    assert tc.prepare_fusion(spec, cost_guided=False).spec_digest != a.spec_digest
    with pytest.raises(VerificationError):
        run(a, materialize=False, cost_guided=False)
    monkeypatch.setattr(numeric, "precision_env_key", lambda: b"two")
    assert tc.prepare_fusion(spec).spec_digest != a.spec_digest
    with pytest.raises(VerificationError):
        run(a, materialize=False)

    def absent(name):
        assert name == "selkie.lower.joint_selection"
        raise ImportError(name)

    monkeypatch.setattr(tc, "import_module", absent)
    c = ObservableContract("decode_step", 1, finite_scope="declared")
    assert not run(spec, contract=c, optimize=True, materialize=False).used_fallback


def test_joint_selection_is_lazy(monkeypatch):
    spec = _word("ABAA")
    c = ObservableContract("decode_step", 1, finite_scope="declared")
    calls = []

    def expose(source, contract, *, profile):
        assert source is spec and c == contract and profile == SYNTHETIC_M5U_PROFILE
        calls.append("expose")
        return algebra.expose_algebraic_dead_work_templates(source, contract)

    def select(regions, profile, pressure):
        assert regions and pressure.attention_layers == len(spec.visits)
        calls.append("select")
        return 2

    joint = SimpleNamespace(expose=expose, select_joint=select)
    monkeypatch.setattr(tc, "import_module", lambda name: joint)
    tc.prepare_fusion(spec, optimize=True)
    tc.prepare_fusion(spec, contract=c)
    assert not calls
    prepared = tc.prepare_fusion(spec, optimize=True, contract=c)
    assert calls == ["expose", "select"] and prepared.selection == 2
    verify_prefusion(spec, prepared.prefusion_plan)


def test_collision_and_detached_results(monkeypatch):
    monkeypatch.setattr(numeric, "precision_env_key", lambda: b"collision test", raising=False)
    monkeypatch.setattr(tc, "sha256", lambda data: SimpleNamespace(digest=lambda: bytes(32)))
    a, b = _word("ABAA"), _word("ABBA")
    first, second = map(tc.prepare_fusion, (a, b))
    assert first is not second and second.spec == b
    program = run(second, materialize=False)
    object.__setattr__(program.compact_graph.ops[0], "pattern", "forged")
    assert run(second, materialize=False).compact_graph.ops[0].pattern != "forged"
    assert len({assignment_seal_key(a, second.table, boundary_tags=(v,))
                for v in (False, 0, 0.0, -0.0)}) == 4


@pytest.mark.parametrize("options", [
    dict(enabled_rules=(), cost_guided=True),
    dict(discover_clusters=True, cost_guided=False),
    dict(cost_guided=True, cost_profile=replace(M5_ULTRA_CARBON_REFERENCE, tg_mem_bytes=999999)),
])
def test_cluster_prefix_and_cost_profile(options):
    spec = models.qwen3_30b_a3b(layers=7)
    result = fusion.fuse_model_template_scoped(spec, materialize=True, **options)
    assert not result.used_fallback and result.graph == fusion.fuse_model(spec, **options)
