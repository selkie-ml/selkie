"""Wave 64 Package 64B-R1Gate E2E verification tests."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import sys

import numpy as np
import pytest

from selkie.codegen.quality_emit import (
    emit_quality_epilogues,
    emit_r1_forced_token_guard,
    emit_r1_topk_lmhead_q8,
    ref_r1_topk_lmhead_q8,
)
from selkie.contracts import VerificationError
from selkie.core_ir import (
    CoreGraph,
    CoreMeta,
    CoreNode,
    CoreOp,
    CoreTensor,
    Effect,
    EffectToken,
    StateSlotDesc,
    VisitInstance,
    VisitTemplate,
    VisitTemplateTable,
    graph_digest,
    make_params,
    verify_graph,
)
from selkie.core_ir.quality_epilogue import (
    CLOSED_CORE_OP_COUNT,
    LEGACY_R1_TOPK_SPEC_KEY,
    R1_TOPK_SPEC_KEY,
    R1TopKEpilogueSpec,
    attach_quality_epilogue,
    can_bypass_lmhead_for_forced_token,
    default_risk_gate_mode,
    extract_quality_epilogue,
    to_canonical_tuple,
    verify_quality_epilogue,
)
from selkie.jit.dfa_filter import DfaFilter, RISK_ENUM, RISK_FORCED, RISK_PROSE, RISK_STRUCT
from selkie.lower.quality_plan import build_tier0_quality_plan, r1_resident_bytes
from selkie.quality_uplift import TransformManifest, epilogue_attrs_from_manifest


SHA_A = hashlib.sha256(b"dfa-a").hexdigest()
SHA_B = hashlib.sha256(b"dfa-b").hexdigest()
MANIFEST = TransformManifest(
    bundle_sha256="1" * 64,
    cal_sha256="2" * 64,
    spec_sha256="3" * 64,
    kv_mode="fwht_b64",
    res_fp32_chunk=2048,
    fp32_master_residual=True,
    quant_regime="W4A16",
    lsq_enabled=True,
)
X = CoreTensor(0, "x", (4,), "f32")
Y = CoreTensor(1, "y", (4,), "f32")


def _r1(mode="skip00", sha=SHA_A, **kw):
    return R1TopKEpilogueSpec(risk_gate_mode=mode, dfa_sha256=sha if mode != "always" else kw.pop("dfa_sha256", sha), **kw)


def _graph(kind="", params=None, **kw):
    node = CoreNode(
        CoreOp.SemiringMap,
        (0,),
        (1,),
        make_params({**(params or {}), **kw}),
        meta=CoreMeta(source_op_kind=kind),
    )
    return CoreGraph((X, Y), (0,), (node,), (1,))


def _build_mixed_dfa_filter(vocab=32):
    """Build a 4-state DFA with states: 0=FORCED(00), 1=PROSE(01), 2=STRUCT(10), 3=ENUM(11)."""
    # 4 token classes:
    #   class 0 (tok 0..1): allowed in 0, 1, 2, 3
    #   class 1 (tok 2..9): allowed in 1, 2, 3 (prose tokens)
    #   class 2 (tok 10..19): allowed in 2, 3 (struct tokens)
    #   class 3 (tok 20..31): allowed in 3 (enum tokens)
    # State 0 only accepts token 0 (deg==1 -> FORCED 00).
    # We need class 0 to be size 1 for deg==1 at state 0!
    transitions = np.array(
        [
            [0, -1, -1, -1, -1],  # state 0: only class 0 (tok 0) -> deg==1 -> 00 FORCED
            [1, 1, 1, -1, -1],    # state 1: classes 0,1,2 -> max risk 01 PROSE
            [2, 2, 2, 2, -1],     # state 2: classes 0,1,2,3 -> max risk 10 STRUCT
            [3, 3, 3, 3, 3],      # state 3: all classes -> max risk 11 ENUM
        ],
        dtype=np.int32,
    )
    tok_classes = np.empty(vocab, dtype=np.int32)
    tok_classes[0] = 0
    tok_classes[1:8] = 1
    tok_classes[8:16] = 2
    tok_classes[16:24] = 3
    tok_classes[24:] = 4
    tok_risk = np.full(vocab, RISK_PROSE, dtype=np.int32)
    tok_risk[16:24] = RISK_STRUCT
    tok_risk[24:] = RISK_ENUM
    return DfaFilter.from_transitions(transitions, tok_classes, token_risk_classes=tok_risk)


def test_versioned_wave64_annotation_roundtrip_and_migration():
    assert R1_TOPK_SPEC_KEY == "wave64.r1_topk_lmhead_q8"
    assert LEGACY_R1_TOPK_SPEC_KEY == "wave63.r1_topk_lmhead_q8"
    assert len(CoreOp) == CLOSED_CORE_OP_COUNT
    assert default_risk_gate_mode(None) == "always"
    assert default_risk_gate_mode(SHA_A) == "skip00"

    for mode, expected_mask in (("always", 0b1111), ("skip00", 0b1110), ("skip00_and_01", 0b1100)):
        spec = R1TopKEpilogueSpec(risk_gate_mode=mode, dfa_sha256=None if mode == "always" else SHA_A)
        assert spec.risk_mask == expected_mask
        assert spec.separate_q8_resident_bytes == 641_777_664
        g = attach_quality_epilogue(_graph(), MANIFEST, r1_topk=spec)
        rep = verify_quality_epilogue(g, manifest=MANIFEST)
        assert rep.ok and rep.core_op_count == 22 and rep.flash_attn_vgpr_delta == 0
        assert rep.risk_gate_mode == mode
        assert rep.r1_separate_resident_bytes == 641_777_664
        parsed = extract_quality_epilogue(g)
        assert parsed["r1_topk"] == spec

    # Explicit migration of valid Wave-63 payload to risk_gate_mode="always".
    g_w64 = attach_quality_epilogue(_graph(), MANIFEST, r1_topk=R1TopKEpilogueSpec())
    legacy_payload = {
        "enabled": True,
        "top_k": 8,
        "base_format": "Q4_G64",
        "residual_format": "Q8_G64",
        "mode": "overwrite_q8",
        "group_size": 64,
        "hidden_dim": 4096,
        "vocab_size": 151936,
        "trigger_tau": 0.0,
        "hysteresis_gamma": 0.0,
        "stateless": True,
        "prefix_deterministic": True,
    }
    kept = tuple((k, v) for k, v in g_w64.annotations if k != R1_TOPK_SPEC_KEY)
    g_legacy = replace(g_w64, annotations=kept + to_canonical_tuple({LEGACY_R1_TOPK_SPEC_KEY: legacy_payload}))
    rep_legacy = verify_quality_epilogue(g_legacy, manifest=MANIFEST)
    assert rep_legacy.ok
    assert extract_quality_epilogue(g_legacy)["r1_topk"] == R1TopKEpilogueSpec(
        risk_gate_mode="always", dfa_sha256=None
    )

    # Duplicate versions (wave63 + wave64 simultaneously) MUST be rejected.
    g_dup = replace(g_w64, annotations=g_w64.annotations + to_canonical_tuple({LEGACY_R1_TOPK_SPEC_KEY: legacy_payload}))
    rep_dup = verify_quality_epilogue(g_dup, manifest=MANIFEST, raise_on_error=False)
    assert not rep_dup.ok and any("duplicate" in v for v in rep_dup.violations)

    # Missing or unexpected field in wave64 annotation rejected.
    bad_extra = dict(legacy_payload, risk_gate_mode="always", dfa_sha256=None, bogus=1)
    g_extra = replace(g_w64, annotations=kept + to_canonical_tuple({R1_TOPK_SPEC_KEY: bad_extra}))
    assert not verify_quality_epilogue(g_extra, raise_on_error=False).ok

    # Gated modes require enabled=True, valid dfa_sha256, trigger_tau==0, hysteresis_gamma==0.
    for kw in (
        dict(risk_gate_mode="invalid"),
        dict(risk_gate_mode="skip00", dfa_sha256=None),
        dict(risk_gate_mode="skip00", dfa_sha256="not-a-sha"),
        dict(risk_gate_mode="skip00", dfa_sha256=SHA_A, trigger_tau=0.1),
        dict(risk_gate_mode="skip00_and_01", dfa_sha256=SHA_A, hysteresis_gamma=0.2),
        dict(risk_gate_mode="skip00", dfa_sha256=SHA_A, enabled=False),
    ):
        with pytest.raises(ValueError):
            R1TopKEpilogueSpec(**kw)


def test_coreir_risk_bits_step_input_vs_mutable_taint():
    spec = R1TopKEpilogueSpec(risk_gate_mode="skip00", dfa_sha256=SHA_A)

    # Positive: dfa_risk_bits is a step graph input alongside a mutable KV StateSlot.
    kv_tok0 = EffectToken(0, "kv_cache", 0)
    kv_val = CoreTensor(2, "kv_snap", (4,), "f32")
    risk_in = CoreTensor(3, "dfa_risk_bits", (1,), "u8")
    out_val = CoreTensor(4, "logits_out", (4,), "f32")
    kv_read = CoreNode(CoreOp.StateRead, (), (2,), effects=(Effect("kv_cache", 0, token_in=0, token_out=0),))
    r1_node = CoreNode(
        CoreOp.SemiringMap,
        (0, 3),
        (4,),
        make_params({"dfa_mask_applied": True, "topk_order": "post_dfa_mask", "risk_gate_mode": "skip00", "risk_mask": 0b1110}),
        meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8"),
    )
    g_ok = CoreGraph(
        (X, kv_val, risk_in, out_val),
        (0, 3),
        (kv_read, r1_node),
        (4,),
        tokens_in=(kv_tok0,),
        tokens_out=(kv_tok0,),
        state_slots=(StateSlotDesc("kv_cache", (4,), "f32", writable=True),),
    )
    assert verify_quality_epilogue(attach_quality_epilogue(g_ok, MANIFEST, r1_topk=spec), manifest=MANIFEST).ok

    # Negative 1: dfa_risk_bits as a StateSlot MUST be rejected (Carbon's _mutable_value_taint catch).
    for writable in (True, False):
        g_slot = CoreGraph(
            (X, out_val),
            (0,),
            (CoreNode(CoreOp.SemiringMap, (0,), (4,), meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8")),),
            (4,),
            state_slots=(StateSlotDesc("dfa_risk_bits", (1,), "u8", writable=writable),),
        )
        rep = verify_quality_epilogue(attach_quality_epilogue(g_slot, MANIFEST, r1_topk=spec), raise_on_error=False)
        assert not rep.ok and any("StateSlot" in v for v in rep.violations)

    # Negative 2: dfa_risk_bits read via StateRead MUST be rejected.
    rb_tok = EffectToken(0, "dfa_state", 0)
    rb_read = CoreNode(
        CoreOp.StateRead,
        (),
        (3,),
        effects=(Effect("dfa_state", 0, token_in=0, token_out=0),),
        meta=CoreMeta(source_op_kind="read_dfa_risk_bits"),
    )
    g_read = CoreGraph(
        (X, risk_in, out_val),
        (0,),
        (rb_read, r1_node),
        (4,),
        tokens_in=(rb_tok,),
        tokens_out=(rb_tok,),
        state_slots=(StateSlotDesc("dfa_state", (1,), "u8", writable=True),),
    )
    rep_read = verify_quality_epilogue(attach_quality_epilogue(g_read, MANIFEST, r1_topk=spec), raise_on_error=False)
    assert not rep_read.ok and any("StateRead" in v or "mutable" in v for v in rep_read.violations)

    # Negative 3: proposal-derived risk_bits (post-lm_head Q4 top-1) MUST be rejected.
    prop_out = CoreTensor(5, "q4_logits", (4,), "f32")
    lm_node = CoreNode(CoreOp.SemiringMap, (0,), (5,), meta=CoreMeta(source_op_kind="q4_lm_head"))
    derive_rb = CoreNode(CoreOp.SemiringMap, (5,), (3,), meta=CoreMeta(source_op_kind="derive_risk_bits"))
    g_prop = CoreGraph((X, prop_out, risk_in, out_val), (0,), (lm_node, derive_rb, r1_node), (4,))
    rep_prop = verify_quality_epilogue(attach_quality_epilogue(g_prop, MANIFEST, r1_topk=spec), raise_on_error=False)
    assert not rep_prop.ok and any("proposal" in v for v in rep_prop.violations)

    # Negative 4: template VisitInstance binding a StateSlot named dfa_risk_bits MUST be rejected.
    t_body = CoreGraph((X, Y), (0,), (CoreNode(CoreOp.SemiringMap, (0,), (1,)),), (1,))
    tmpl = VisitTemplate(0, graph_digest(t_body), t_body, state_slot_params=("dfa_risk_bits",))
    table = VisitTemplateTable(1, (tmpl,), (VisitInstance(0, 0, slot_bindings=(("dfa_risk_bits", "kv_cache"),)),))
    g_tmpl = CoreGraph(
        (X, Y), (0,), (CoreNode(CoreOp.SemiringMap, (0,), (1,)),), (1,),
        state_slots=(StateSlotDesc("kv_cache", (4,), "f32", writable=True),),
        visit_templates=table,
    )
    rep_tmpl = verify_quality_epilogue(attach_quality_epilogue(g_tmpl, MANIFEST, r1_topk=spec), raise_on_error=False)
    assert not rep_tmpl.ok and any("template" in v for v in rep_tmpl.violations)

    # Negative 5: pre-DFA-mask top_k ordering MUST be rejected.
    for bad_params in (
        dict(dfa_mask_applied=False),
        dict(topk_after_dfa=False),
        dict(topk_order="pre_dfa_mask"),
        dict(risk_gate_mode="always"),
        dict(risk_mask=0b1111),
    ):
        g_bad = attach_quality_epilogue(_graph("R1_topK_lmhead_q8", **bad_params), MANIFEST, r1_topk=spec)
        with pytest.raises(VerificationError):
            verify_quality_epilogue(g_bad)


@pytest.mark.parametrize("mode", ["overwrite_q8", "delta_q8"])
@pytest.mark.parametrize("gate_mode", ["always", "skip00", "skip00_and_01"])
@pytest.mark.parametrize("batch_size", [1, 4, 16, 64])
def test_dfa_probe_risk_to_r1_heterogeneous_batches(mode, gate_mode, batch_size):
    rng = np.random.default_rng(64)
    vocab, hidden, top_k = 32, 128, 8
    w_q8 = rng.integers(-127, 128, size=(vocab, hidden), dtype=np.int8)
    s_f16 = rng.uniform(0.002, 0.05, size=(vocab, hidden // 64)).astype(np.float16)

    with _build_mixed_dfa_filter(vocab=vocab) as dfa:
        assert [dfa.probe_risk(s) for s in range(4)] == [RISK_FORCED, RISK_PROSE, RISK_STRUCT, RISK_ENUM]
        # Build heterogeneous batch cycling 0,1,2,3 across lanes.
        states = np.array([b % 4 for b in range(batch_size)], dtype=np.int32)
        risk_bits = np.array([dfa.probe_risk(int(s)) for s in states], dtype=np.uint8)
        legal_mask = np.zeros((batch_size, vocab), dtype=bool)
        forced_ids = np.zeros(batch_size, dtype=np.int64)
        for b, s in enumerate(states):
            legal_mask[b, dfa.legal_ids(int(s))] = True
            f = dfa.forced_token(int(s))
            forced_ids[b] = -1 if f is None else f

        h = rng.standard_normal((batch_size, hidden), dtype=np.float32)
        q4_logits = rng.standard_normal((batch_size, vocab), dtype=np.float32)
        # Boost illegal tokens on state 0/1 to prove DFA-before-R1 ordering!
        q4_logits[:, 24:] += 50.0
        rstd = np.full(batch_size, 1.0, dtype=np.float32)
        orig_logits = q4_logits.copy()

        out_b, ids_b, read_b = ref_r1_topk_lmhead_q8(
            h,
            q4_logits,
            w_q8,
            s_f16,
            top_k=top_k,
            mode=mode,
            dfa_legal_mask=legal_mask,
            dfa_risk_bits=risk_bits,
            risk_gate_mode=gate_mode,
            dfa_sha256=None if gate_mode == "always" else SHA_A,
            rstd_f32=rstd,
            forced_token_ids=forced_ids,
        )
        np.testing.assert_array_equal(q4_logits, orig_logits)

        # Bit-exact singleton B=1 parity (0 cross-lane leak!).
        expected_read = 0
        for b in range(batch_size):
            out_1, ids_1, read_1 = ref_r1_topk_lmhead_q8(
                h[b],
                q4_logits[b],
                w_q8,
                s_f16,
                top_k=top_k,
                mode=mode,
                dfa_legal_mask=legal_mask[b],
                dfa_risk_bits=risk_bits[b],
                risk_gate_mode=gate_mode,
                dfa_sha256=None if gate_mode == "always" else SHA_A,
                rstd_f32=rstd[b],
                forced_token_ids=forced_ids[b],
            )
            np.testing.assert_array_equal(out_b[b].view(np.uint32), out_1.view(np.uint32))
            np.testing.assert_array_equal(ids_b[b], ids_1)
            expected_read += read_1
            # Verify all selected IDs are strictly legal!
            valid_ids = ids_b[b][ids_b[b] >= 0]
            assert np.all(legal_mask[b, valid_ids])
            # Verify skipped lanes left logits bit-identical.
            r = int(risk_bits[b])
            active = ((0b1111 if gate_mode == "always" else (0b1110 if gate_mode == "skip00" else 0b1100)) >> r) & 1
            if not active:
                np.testing.assert_array_equal(out_b[b].view(np.uint32), orig_logits[b].view(np.uint32))
                assert np.all(ids_b[b] == -1)
            elif int(states[b]) == 0 and mode == "overwrite_q8":
                # deg==1 <= top_k: exact full head_Q8 match on the sole legal token!
                dense = (w_q8[0].astype(np.float32).reshape(-1, 64) * s_f16[0].astype(np.float32)[:, None]).reshape(hidden)
                expected_tok0 = np.sum(dense * h[b], dtype=np.float32)
                np.testing.assert_array_equal(out_b[b, 0].view(np.uint32), np.float32(expected_tok0).view(np.uint32))
        assert read_b == expected_read


def test_forced_token_bypass_nan_guard_and_logprobs():
    rng = np.random.default_rng(7)
    vocab, hidden = 16, 128
    w_q8 = rng.integers(-127, 128, size=(vocab, hidden), dtype=np.int8)
    s_f16 = rng.uniform(0.01, 0.05, size=(vocab, hidden // 64)).astype(np.float16)
    h = rng.standard_normal((2, hidden), dtype=np.float32)
    q4_logits = rng.standard_normal((2, vocab), dtype=np.float32)
    legal = np.zeros((2, vocab), dtype=bool)
    legal[:, 3] = True
    risk_bits = np.array([0, 0], dtype=np.uint8)
    forced_ids = np.array([3, 3], dtype=np.int64)

    # Precondition helper checks.
    assert can_bypass_lmhead_for_forced_token(risk=0, deg=1, hard_constrained_greedy=True, rstd_is_finite=True)[0]
    for bad in (
        dict(risk=1, deg=1, hard_constrained_greedy=True, rstd_is_finite=True),
        dict(risk=0, deg=2, hard_constrained_greedy=True, rstd_is_finite=True),
        dict(risk=0, deg=1, hard_constrained_greedy=False, rstd_is_finite=True),
        dict(risk=0, deg=1, hard_constrained_greedy=True, rstd_is_finite=False),
        dict(risk=0, deg=1, hard_constrained_greedy=True, rstd_is_finite=True, return_logprobs=True),
        dict(risk=0, deg=1, hard_constrained_greedy=True, rstd_is_finite=True, temperature_sampling=True),
        dict(risk=0, deg=1, hard_constrained_greedy=True, rstd_is_finite=True, spec_verify=True),
    ):
        assert not can_bypass_lmhead_for_forced_token(**bad)[0]

    # Case A: rstd=NaN on lane 0, healthy on lane 1 -> NaN MUST NOT be swallowed on lane 0!
    out_rstd, _, _ = ref_r1_topk_lmhead_q8(
        h, q4_logits, w_q8, s_f16, top_k=4, dfa_legal_mask=legal, dfa_risk_bits=risk_bits,
        risk_gate_mode="skip00", dfa_sha256=SHA_A,
        rstd_f32=np.array([np.nan, 1.0], dtype=np.float32),
        forced_token_ids=forced_ids,
    )
    assert np.isnan(out_rstd[0, 3])
    np.testing.assert_array_equal(out_rstd[1].view(np.uint32), q4_logits[1].view(np.uint32))

    # Case B: no rstd provided, h[0] contains NaN -> 1-row Q8 dot check catches NaN!
    h_nan = h.copy()
    h_nan[0, 17] = np.nan
    out_dot, _, read_dot = ref_r1_topk_lmhead_q8(
        h_nan, q4_logits, w_q8, s_f16, top_k=4, dfa_legal_mask=legal, dfa_risk_bits=risk_bits,
        risk_gate_mode="skip00", dfa_sha256=SHA_A, forced_token_ids=forced_ids,
    )
    assert np.isnan(out_dot[0, 3])
    assert not np.isnan(out_dot[1, 3])
    # Lane 0 short-circuited on non-finite h; lane 1 performed the 1-row Q8 dot check.
    assert read_dot == (hidden + (hidden // 64) * 2)

    # Case C: return_logprobs=True disables bypass on risk==00!
    _, ids_lp, read_lp = ref_r1_topk_lmhead_q8(
        h, q4_logits, w_q8, s_f16, top_k=4, dfa_legal_mask=legal, dfa_risk_bits=risk_bits,
        risk_gate_mode="skip00", dfa_sha256=SHA_A,
        rstd_f32=np.array([1.0, 1.0], dtype=np.float32),
        forced_token_ids=forced_ids, return_logprobs=True,
    )
    assert ids_lp[0, 0] == 3 and ids_lp[1, 0] == 3 and read_lp > 0


def test_astra_review_p1_and_p2_regressions():
    spec = R1TopKEpilogueSpec(risk_gate_mode="skip00", dfa_sha256=SHA_A)
    risk_in = CoreTensor(3, "dfa_risk_bits", (4,), "u8")
    out_val = CoreTensor(4, "logits_out", (4,), "f32")

    # P1 #1a: Immutable StateRead through alias key MUST be rejected.
    t0 = EffectToken(0, "cfg_slot", 0, phase="readonly_snap")
    rd = CoreNode(
        CoreOp.StateRead, (), (3,),
        effects=(Effect("cfg_slot", 0, token_in=0, token_out=0),),
    )
    r1_n = CoreNode(
        CoreOp.SemiringMap, (0,), (4,),
        make_params({"dfa_mask_applied": True, "topk_order": "post_dfa_mask"}),
        meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8"),
    )
    g_alias = CoreGraph(
        (X, risk_in, out_val), (0,), (rd, r1_n), (4,),
        tokens_in=(t0,), tokens_out=(t0,),
        state_slots=(StateSlotDesc("cfg_slot", (4,), "u8", alias_group="dfa_risk_alias", lifetime="prefix_immutable", writable=False),),
    )
    rep = verify_quality_epilogue(attach_quality_epilogue(g_alias, MANIFEST, r1_topk=spec), raise_on_error=False)
    assert not rep.ok and any("StateSlot" in v or "StateRead" in v for v in rep.violations)

    # P1 #1b: Outputless StateWrite consuming dfa_risk_bits MUST be rejected.
    wt0 = EffectToken(0, "log_slot", 0)
    wt1 = EffectToken(1, "log_slot", 1)
    sw = CoreNode(CoreOp.StateWrite, (3,), (), effects=(Effect("log_slot", 0, token_in=0, token_out=1),))
    g_sw = CoreGraph(
        (X, risk_in, out_val), (0, 3), (sw, r1_n), (4,),
        tokens_in=(wt0,), tokens_out=(wt1,),
        state_slots=(StateSlotDesc("log_slot", (4,), "u8", writable=True),),
    )
    assert verify_graph(g_sw).ok
    rep_sw = verify_quality_epilogue(attach_quality_epilogue(g_sw, MANIFEST, r1_topk=spec), raise_on_error=False)
    assert not rep_sw.ok and any("StateWrite" in v for v in rep_sw.violations)

    # P1 #1c: Proposal-derived risk carried through StructuredCond MUST be rejected.
    pred = CoreTensor(2, "pred", (), "bool")
    prop = CoreTensor(5, "q4_logits", (4,), "f32")
    lm = CoreNode(CoreOp.SemiringMap, (0,), (5,), meta=CoreMeta(source_op_kind="q4_lm_head"))
    r_in = CoreTensor(0, "a", (4,), "f32")
    r_out = CoreTensor(1, "b", (4,), "f32")
    id_reg = CoreGraph((r_in, r_out), (0,), (CoreNode(CoreOp.SemiringMap, (0,), (1,)),), (1,))
    cond = CoreNode(CoreOp.StructuredCond, (2, 5), (3,), regions=(id_reg, id_reg))
    r1_use = CoreNode(
        CoreOp.SemiringMap, (3,), (4,),
        make_params({"dfa_mask_applied": True, "topk_order": "post_dfa_mask"}),
        meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8"),
    )
    g_cond = CoreGraph((X, pred, prop, risk_in, out_val), (0, 2), (lm, cond, r1_use), (4,))
    rep_cond = verify_quality_epilogue(attach_quality_epilogue(g_cond, MANIFEST, r1_topk=spec), raise_on_error=False)
    assert not rep_cond.ok and any("proposal" in v for v in rep_cond.violations)

    # P1 #1d: Gated R1 missing dfa_risk_bits input MUST be rejected.
    g_missing_rb = attach_quality_epilogue(
        _graph("R1_topK_lmhead_q8", dfa_mask_applied=True, topk_order="post_dfa_mask"),
        MANIFEST, r1_topk=spec,
    )
    rep_miss = verify_quality_epilogue(g_missing_rb, raise_on_error=False)
    assert not rep_miss.ok and any("requires a dfa_risk_bits step input" in v for v in rep_miss.violations)

    # P1 #2: Ordering fails closed & conflicting node metadata rejected.
    for bad_params in (
        dict(),
        dict(topk_after_dfa=0),
        dict(dfa_mask_applied="false"),
        dict(topk_order="before_dfa_mask"),
        dict(dfa_mask_applied=True, dfa_sha256=SHA_B),
        dict(dfa_mask_applied=True, trigger_tau=0.5),
    ):
        g_bad_ord = CoreGraph(
            (X, risk_in, out_val), (0, 3),
            (CoreNode(CoreOp.SemiringMap, (3,), (4,), make_params(bad_params), meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8")),),
            (4,),
        )
        assert not verify_quality_epilogue(attach_quality_epilogue(g_bad_ord, MANIFEST, r1_topk=spec), raise_on_error=False).ok

    # P1 #3: Finite rstd (and rstd=0.0) with NaN/+Inf/-Inf in h MUST NOT be swallowed;
    #        absent both guards MUST fail closed (run R1).
    rng = np.random.default_rng(19)
    w_q8 = rng.integers(-127, 128, size=(8, 128), dtype=np.int8)
    s_f16 = rng.uniform(0.01, 0.05, size=(8, 2)).astype(np.float16)
    logits = np.zeros((3, 8), dtype=np.float32)
    h_bad = rng.standard_normal((3, 128), dtype=np.float32)
    h_bad[0, 5] = np.nan
    h_bad[1, 5] = np.inf
    h_bad[2, 5] = -np.inf
    legal = np.zeros((3, 8), dtype=bool)
    legal[:, 2] = True
    out_inf, _, _ = ref_r1_topk_lmhead_q8(
        h_bad, logits, w_q8, s_f16, top_k=2, dfa_legal_mask=legal,
        dfa_risk_bits=np.array([0, 0, 0], dtype=np.uint8),
        risk_gate_mode="skip00", dfa_sha256=SHA_A,
        rstd_f32=np.array([1.0, 1.0, 0.0], dtype=np.float32),
        forced_token_ids=np.array([2, 2, 2], dtype=np.int64),
    )
    assert np.all(np.isnan(out_inf[:, 2]))
    _, ids_fc, read_fc = ref_r1_topk_lmhead_q8(
        rng.standard_normal((1, 128), dtype=np.float32), np.zeros((1, 8), dtype=np.float32),
        w_q8, s_f16, top_k=2, dfa_legal_mask=legal[:1],
        dfa_risk_bits=np.array([0], dtype=np.uint8),
        risk_gate_mode="skip00", dfa_sha256=SHA_A,
    )
    assert ids_fc[0, 0] == 2 and read_fc > 0

    # P1 #5: Legal token scored -inf with illegal high logits MUST NOT pick illegal token!
    l_neg = np.array([[9.0, -np.inf, 5.0]], dtype=np.float32)
    m_neg = np.array([[False, True, False]], dtype=bool)
    _, ids_neg, _ = ref_r1_topk_lmhead_q8(
        np.ones((1, 128), dtype=np.float32), l_neg, w_q8[:3], s_f16[:3],
        top_k=2, dfa_legal_mask=m_neg,
    )
    assert ids_neg[0, 0] == 1 and ids_neg[0, 1] == -1

    # P2 #1: Unrelated fraud_risk_bits StateSlot MUST NOT trigger false positive.
    g_fraud = CoreGraph(
        (X, risk_in, out_val), (0, 3),
        (CoreNode(CoreOp.SemiringMap, (3,), (4,), make_params({"dfa_mask_applied": True, "topk_order": "post_dfa_mask"}), meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8")),),
        (4,),
        state_slots=(StateSlotDesc("fraud_risk_bits", (4,), "u8", writable=False, lifetime="prefix_immutable"),),
    )
    assert verify_quality_epilogue(attach_quality_epilogue(g_fraud, MANIFEST, r1_topk=spec)).ok

    # P2 #2: Reference rejects gated mode without dfa_sha256 (no fabricated all-zero digest).
    with pytest.raises(ValueError, match="dfa_sha256"):
        ref_r1_topk_lmhead_q8(
            np.ones((1, 128), dtype=np.float32), np.zeros((1, 8), dtype=np.float32),
            w_q8, s_f16, top_k=2, risk_gate_mode="skip00",
        )

    # P2 #3: Standalone emitters reject hidden_dim > 32-bit bound.
    for fn in (emit_r1_topk_lmhead_q8, emit_r1_forced_token_guard):
        with pytest.raises(ValueError, match="32-bit"):
            fn("cuda", hidden_dim=(1 << 32) + 64)

    # P1 #4 & #6: Pallas safe fori_loop scatter & force-active 0x4 override bit emitted.
    pallas_src = emit_r1_topk_lmhead_q8("tpu_pallas", risk_gate_mode="skip00", dfa_sha256=SHA_A)
    assert "lax.fori_loop" in pallas_src and "raw_val & 4" in pallas_src
    compile(pallas_src, "<pallas_r1_safe>", "exec")
    cuda_src = emit_r1_topk_lmhead_q8("cuda", risk_gate_mode="skip00", dfa_sha256=SHA_A)
    assert "force_active" in cuda_src and "raw & 4u" in cuda_src


def test_astra_turn2_p1_regressions():
    spec = R1TopKEpilogueSpec(risk_gate_mode="skip00", dfa_sha256=SHA_A)
    risk_in = CoreTensor(3, "dfa_risk_bits", (4,), "u8")
    out_val = CoreTensor(4, "logits_out", (4,), "f32")
    raw_u8 = CoreTensor(5, "raw_u8", (4,), "u8")
    r1_ok = CoreNode(
        CoreOp.SemiringMap, (3,), (4,),
        make_params({"dfa_mask_applied": True, "topk_order": "post_dfa_mask"}),
        meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8"),
    )

    # Turn-2 P1 #1a: Immutable StateRead -> View -> dfa_risk_bits MUST be rejected.
    t0 = EffectToken(0, "ro_cfg", 0, phase="readonly_snap")
    rd = CoreNode(CoreOp.StateRead, (), (5,), effects=(Effect("ro_cfg", 0, token_in=0, token_out=0),))
    vw = CoreNode(CoreOp.View, (5,), (3,), make_params({"shape": (4,)}))
    g_rv = CoreGraph(
        (X, raw_u8, risk_in, out_val), (0,), (rd, vw, r1_ok), (4,),
        tokens_in=(t0,), tokens_out=(t0,),
        state_slots=(StateSlotDesc("ro_cfg", (4,), "u8", lifetime="prefix_immutable", writable=False),),
    )
    rep_rv = verify_quality_epilogue(attach_quality_epilogue(g_rv, MANIFEST, r1_topk=spec), raise_on_error=False)
    assert not rep_rv.ok and any("step graph input" in v for v in rep_rv.violations)

    # Turn-2 P1 #1b: Constant zero named dfa_risk_bits MUST be rejected.
    cst = CoreNode(CoreOp.Const, (), (3,), make_params({"value": 0}))
    g_cst = CoreGraph((X, risk_in, out_val), (0,), (cst, r1_ok), (4,))
    rep_cst = verify_quality_epilogue(attach_quality_epilogue(g_cst, MANIFEST, r1_topk=spec), raise_on_error=False)
    assert not rep_cst.ok and any("step graph input" in v for v in rep_cst.violations)

    # Turn-2 P1 #1c: Untagged TopK -> Cast -> dfa_risk_bits MUST be rejected.
    tk_vals = CoreTensor(6, "tk_v", (4,), "f32")
    tk_ids = CoreTensor(7, "tk_i", (4,), "i32")
    tk = CoreNode(CoreOp.TopK, (0,), (6, 7), make_params({"k": 4}))
    cast = CoreNode(CoreOp.Cast, (7,), (3,), make_params({"to": "u8"}))
    g_tk = CoreGraph((X, tk_vals, tk_ids, risk_in, out_val), (0,), (tk, cast, r1_ok), (4,))
    rep_tk = verify_quality_epilogue(attach_quality_epilogue(g_tk, MANIFEST, r1_topk=spec), raise_on_error=False)
    assert not rep_tk.ok and any("step graph input" in v for v in rep_tk.violations)

    # Turn-2 P1 #2: Pre-mask CoreOp.TopK feeding gated R1 claiming post-mask MUST be rejected.
    tk_pre = CoreNode(
        CoreOp.TopK, (0,), (6, 7),
        make_params({"k": 4, "topk_order": "pre_dfa_mask", "dfa_mask_applied": False}),
    )
    r1_pair = CoreNode(
        CoreOp.SemiringMap, (3, 7), (4,),
        make_params({"dfa_mask_applied": True, "topk_order": "post_dfa_mask"}),
        meta=CoreMeta(source_op_kind="R1_topK_lmhead_q8"),
    )
    g_pre = CoreGraph((X, risk_in, tk_vals, tk_ids, out_val), (0, 3), (tk_pre, r1_pair), (4,))
    rep_pre = verify_quality_epilogue(attach_quality_epilogue(g_pre, MANIFEST, r1_topk=spec), raise_on_error=False)
    assert not rep_pre.ok and any("pre-DFA-mask" in v for v in rep_pre.violations)

    # Turn-2 P1 #3: Mismatched forced_token_id vs singleton legal set MUST raise ValueError!
    rng = np.random.default_rng(23)
    w_q8 = rng.integers(-127, 128, size=(4, 128), dtype=np.int8)
    s_f16 = rng.uniform(0.01, 0.05, size=(4, 2)).astype(np.float16)
    h_nan = np.full((1, 128), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="singleton DFA legal token"):
        ref_r1_topk_lmhead_q8(
            h_nan, np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
            w_q8, s_f16, top_k=2,
            dfa_legal_mask=np.array([[False, True, False, False]], dtype=bool),
            dfa_risk_bits=np.array([0], dtype=np.uint8),
            risk_gate_mode="skip00", dfa_sha256=SHA_A,
            rstd_f32=np.array([1.0], dtype=np.float32),
            forced_token_ids=np.array([2], dtype=np.int64),
        )


def test_quality_plan_prices_exact_separate_q8_hbm_bytes():
    for mode in ("overwrite_q8", "delta_q8"):
        spec = R1TopKEpilogueSpec(mode=mode, risk_gate_mode="skip00", dfa_sha256=SHA_A)
        assert r1_resident_bytes(spec) == 641_777_664
        plan = build_tier0_quality_plan(MANIFEST, r1_topk=spec)
        assert plan.r1_extra_resident_bytes == 641_777_664
        assert plan.cost.r1_extra_resident_bytes == 641_777_664
    assert r1_resident_bytes(None) == 0
    disabled = R1TopKEpilogueSpec(enabled=False, stateless=False, prefix_deterministic=False)
    assert r1_resident_bytes(disabled) == 0


@pytest.mark.parametrize("target", ["cuda", "hip", "metal4", "tpu_pallas"])
def test_multi_backend_emission_fixed_grid_and_cache_separation(target):
    attrs = epilogue_attrs_from_manifest(MANIFEST)
    k_always = emit_quality_epilogues(target, attrs, r1_topk=R1TopKEpilogueSpec(risk_gate_mode="always"))
    k_skip00 = emit_quality_epilogues(target, attrs, r1_topk=_r1("skip00", SHA_A))
    k_skip01 = emit_quality_epilogues(target, attrs, r1_topk=_r1("skip00_and_01", SHA_A))
    k_sha_b = emit_quality_epilogues(target, attrs, r1_topk=_r1("skip00", SHA_B))

    assert len({k_always.cache_key, k_skip00.cache_key, k_skip01.cache_key, k_sha_b.cache_key}) == 4
    assert k_skip00.metadata["risk_gate_mode"] == "skip00"
    assert k_skip00.metadata["risk_mask"] == 0b1110
    assert k_skip00.metadata["r1_separate_resident_bytes"] == 641_777_664
    assert "r1_greedy_forced_bypass_guard" in k_skip00.entry_points
    assert "r1_greedy_forced_bypass_guard" not in k_always.entry_points
    assert all("torch" not in k.source.lower() and "mlx" not in k.source.lower() for k in (k_always, k_skip00, k_skip01))
    assert "torch" not in sys.modules and "mlx" not in sys.modules

    src = k_skip00.source
    if k_skip00.backend == "pallas":
        assert "jax.lax.map" in src and "jax.lax.cond" in src
        compile(src, "<wave64_pallas>", "exec")
    else:
        assert "dfa_risk_bits" in src
        assert "blockIdx.y" in src or "gid.y" in src
        assert "14u" in src
        if k_skip00.backend == "msl":
            assert "[[buffer(7)]]" in src and "simd_shuffle_down" in src
        elif k_skip00.backend == "cuda":
            assert "__shfl_down_sync" in src
        elif k_skip00.backend == "hip":
            assert "__shfl_down(acc, offset, 32)" in src
    guard = emit_r1_forced_token_guard(target)
    assert "isfinite" in guard
