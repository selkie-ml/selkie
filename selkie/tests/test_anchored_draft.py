"""CPU contracts for the anchored draft objective, readout, and episode state."""
import ast
import copy
from dataclasses import replace
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

from selkie.cli import _imports
from dataclasses import dataclass
from selkie.speculate import anchored_draft as draft
from selkie.speculate.types import M5U_DRAFT_COSTS as COSTS


@dataclass(frozen=True)
class TargetConfig:
    d_model: int = 2304
    effective_vocab_size: int = 200058
    final_logit_softcap: float = 30.


def test_layer_one_isolation():
    tree = ast.parse(Path(draft.__file__).read_text())
    internal = {"selkie.contracts", "selkie.speculate.types"}
    for line, name in _imports(tree, draft.__package__):
        if name.partition(".")[0] in sys.stdlib_module_names | {"numpy"}:
            continue
        assert name in internal or name.rpartition(".")[0] in internal, (line, name)
    vendor = re.compile(r"apple|nvidia|cuda|metal|\bm1\b|m[2-9]|b200|sm100|tpu|v6e|rocm|intel|amd", re.I)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not vendor.search(node.value), (node.lineno, node.value)


def test_config_defaults_and_validation():
    cfg = draft.AnchoredDraftConfig()
    assert (cfg.d_model, cfg.rank, cfg.unpadded_vocab_size) == (2304, 256, 200058)
    assert (cfg.softcap, cfg.temp_nucleus, cfg.temp_sharp, cfg.top_p) == (30, .8, .25, .95)
    assert (cfg.tv_weight, cfg.kl_nucleus_weight, cfg.kl_sharp_weight) == (.65, .25, .10)
    assert (cfg.anchor_kl_prose, cfg.anchor_kl_code, cfg.l2_anchor) == (.03, .08, .001)
    assert cfg.depth_weights == (1., .78, .56, .18, .13, .09, .06)
    for invalid in (dict(rank=0), dict(softcap=np.inf), dict(temp_nucleus=0), dict(top_p=1.1),
                    dict(tv_weight=-.1), dict(depth_weights=()), dict(depth_weights=(0., 0.)),
                    dict(depth_weights=(1., np.nan)), dict(anchor_kl_code=-.1)):
        with pytest.raises(ValueError):
            replace(cfg, **invalid)


def _softmax(x):
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def _kl(p, q):
    keep = p > 0
    return p[keep] @ np.log(p[keep] / q[keep])


@pytest.mark.parametrize("k", [2, 5])
def test_loss_and_every_logit_derivative_against_dense_reference(k):
    rng = np.random.default_rng(451)
    cfg = draft.AnchoredDraftConfig(unpadded_vocab_size=5, depth_weights=(4., 1., 2.))
    logits, stock, teacher = rng.normal(size=(3, 2, 3, 5))
    code = np.array([False, True])
    ids = np.argsort(-teacher, axis=-1)[..., :k]
    if k == 5:
        ids[:] = np.arange(5)
    nucleus = _softmax(teacher / .8)
    sharp = _softmax(teacher / .25)
    p = np.take_along_axis(nucleus, ids, axis=-1)
    tail = 1 - p.sum(axis=-1) if k < 5 else np.zeros((2, 3))
    p_sharp = np.take_along_axis(sharp, ids, axis=-1)
    loss, grad = draft.anchored_tv_kl_loss_grad(logits, ids, p, tail, p_sharp, stock, code, cfg)

    def reference(x):
        total = 0.
        for b, anchor in enumerate((.03, .08)):
            for d, weight in enumerate((4., 1., 2.)):
                bins = np.eye(5)[:, ids[b, d]]
                if k < 5:
                    bins = np.column_stack((bins, 1 - bins.sum(axis=1)))
                teacher_nuc = nucleus[b, d] @ bins
                q = _softmax(x[b, d] / .8)
                tv = np.abs(teacher_nuc - q @ bins).sum() / 2
                total += weight * (
                    .65 * tv + .25 * .8**2 * _kl(teacher_nuc, q @ bins)
                    + .10 * .25**2 * _kl(sharp[b, d] @ bins, _softmax(x[b, d] / .25) @ bins)
                    + anchor * _kl(_softmax(stock[b, d] / .8), q)
                )
        return total / (2 * 7)

    assert loss == pytest.approx(reference(logits), abs=1e-12)
    numeric = np.empty_like(logits)
    for i in np.ndindex(logits.shape):
        delta = np.zeros_like(logits)
        delta[i] = 1e-5
        numeric[i] = (reference(logits + delta) - reference(logits - delta)) / 2e-5
    np.testing.assert_allclose(grad, numeric, atol=1e-9, rtol=1e-6)
    np.testing.assert_allclose(grad.sum(axis=-1), 0, atol=1e-12)


def test_tail_gradient_when_omitted_probability_underflows():
    x = np.array([[2000., -1., -4., 3.]])
    direction = np.array([[0., 1., -1., 0.]])
    args = (np.array([[0, 3]]), np.array([[.72, .12]]), np.array([.16]),
            np.array([[.89, .01]]), np.zeros_like(x), False,
            draft.AnchoredDraftConfig(unpadded_vocab_size=4))
    loss, grad = draft.anchored_tv_kl_loss_grad(x, *args)
    assert np.isfinite(loss) and np.isfinite(grad).all()
    step = 1e-4
    plus, _ = draft.anchored_tv_kl_loss_grad(x + step * direction, *args)
    minus, _ = draft.anchored_tv_kl_loss_grad(x - step * direction, *args)
    numeric = (plus - minus) / (2 * step)
    assert abs(numeric) > 1e-3
    assert np.sum(grad * direction) == pytest.approx(numeric, abs=1e-8)


def test_loss_rejects_nonfinite_and_invalid_teacher():
    cfg = draft.AnchoredDraftConfig(unpadded_vocab_size=3)
    args = [np.zeros((1, 3)), np.array([[2, 0]]), np.array([[.6, .3]]), np.array([.1]),
            np.array([[1., 0.]]), np.zeros((1, 3))]
    loss, grad = draft.anchored_tv_kl_loss_grad(*args, False, cfg)
    assert np.isfinite(loss) and np.isfinite(grad).all()
    for i in (0, 2, 3, 4, 5):
        bad = [a.copy() for a in args]
        bad[i].flat[0] = np.nan if i % 2 else np.inf
        with pytest.raises((FloatingPointError, ValueError)):
            draft.anchored_tv_kl_loss_grad(*bad, False, cfg)
    for i, value in ((1, [[2, 2]]), (1, [[-1, 0]]), (3, [.2])):
        bad = args.copy()
        bad[i] = np.array(value)
        with pytest.raises(ValueError):
            draft.anchored_tv_kl_loss_grad(*bad, False, cfg)


def test_padding_excluded_and_translation_invariance():
    cfg = draft.AnchoredDraftConfig(unpadded_vocab_size=4, temp_nucleus=1e-18)
    x4 = np.zeros((1, 4), dtype=np.float64)
    x6 = np.concatenate((x4, np.full((1, 2), 30.0)), axis=-1)
    q0_4 = np.zeros((1, 4), dtype=np.float64)
    q0_6 = np.concatenate((q0_4, np.full((1, 2), 30.0)), axis=-1)
    ids = np.array([[0, 1]])
    p_nuc = np.array([[0.5, 0.25]])
    p_tail = np.array([0.25])
    p_sharp = np.array([[0.8, 0.2]])
    loss4, grad4 = draft.anchored_tv_kl_loss_grad(x4, ids, p_nuc, p_tail, p_sharp, q0_4, False, cfg)
    loss6, grad6 = draft.anchored_tv_kl_loss_grad(x6, ids, p_nuc, p_tail, p_sharp, q0_6, False, cfg)
    assert loss6 == pytest.approx(loss4, abs=1e-15)
    np.testing.assert_allclose(grad6[..., :4], grad4, atol=1e-15)
    np.testing.assert_array_equal(grad6[..., 4:], 0.0)
    # Translation invariance at tiny temperature
    loss_shift, grad_shift = draft.anchored_tv_kl_loss_grad(
        x4 + 20.0, ids, p_nuc, p_tail, p_sharp, q0_4 + 20.0, False, cfg,
    )
    assert loss_shift == pytest.approx(loss4, abs=1e-15)
    np.testing.assert_allclose(grad_shift, grad4, atol=1e-15)
    # Reject ids pointing into padded tail or logits narrower than unpadded_vocab_size
    with pytest.raises(ValueError):
        draft.anchored_tv_kl_loss_grad(x6, np.array([[0, 4]]), p_nuc, p_tail, p_sharp, q0_6, False, cfg)
    with pytest.raises(ValueError):
        draft.anchored_tv_kl_loss_grad(x4[:, :3], ids, p_nuc, p_tail, p_sharp, q0_4[:, :3], False, cfg)


def test_bf16_round_ties_to_even_and_softcap_nonfinite():
    bits = np.array([0x3F807FFF, 0x3F808000, 0x3F808001, 0x3F818000,
                     0xBF818000, 0x80000000, 0x00008000, 0x00008001], np.uint32)
    rounded = draft.bf16_round(bits.view(np.float32))
    assert rounded.dtype == np.float32
    np.testing.assert_array_equal(rounded.view(np.uint32),
                                  [0x3F800000, 0x3F800000, 0x3F810000, 0x3F820000,
                                   0xBF820000, 0x80000000, 0, 0x00010000])
    special = draft.bf16_round(np.array([np.nan, np.inf, -np.inf], np.float32))
    assert np.isnan(special[0]) and np.isposinf(special[1]) and np.isneginf(special[2])
    raw = np.array([-100., 0., 30., np.nan, np.inf, -np.inf])
    capped = draft.softcap_logits(raw)
    np.testing.assert_allclose(capped[:3], 30 * np.tanh(raw[:3] / 30))
    assert np.isnan(capped[3:]).all()
    with pytest.raises(ValueError):
        draft.softcap_logits(np.array([1.0], dtype=np.float32), cap=1e40)
    # Boundary overflow guard for INT8 quantization at exact finfo.max / 127
    boundary = np.array([[np.float32(np.finfo(np.float32).max / 127.0), 0.0]], dtype=np.float32)
    qb, sb = draft.quantize_rows_i8_unrotated(boundary)
    np.testing.assert_array_equal(qb, [[127, 0]])
    assert np.isfinite(sb).all()


def test_folded_logits_and_zero_overhead_receipt():
    rng = np.random.default_rng(72)
    lm = rng.normal(0, .25, (31, 12)).astype(np.float32)
    w = rng.normal(0, .1, (12, 5)).astype(np.float32)
    b = rng.normal(0, .2, 12).astype(np.float32)
    h = rng.normal(size=(9, 12)).astype(np.float32)
    z = rng.normal(size=(9, 5)).astype(np.float32)
    cap = 2.5
    folded = draft.fold_hidden_out_i8(lm, w, b, softcap=cap)
    arrays = folded.w_i8, folded.scale_f32, folded.bias_f32
    assert [a.dtype for a in arrays] == [np.int8, np.float32, np.float32]
    assert all(not a.flags.writeable for a in arrays)
    w_bf, b_bf = draft.bf16_round(w), draft.bf16_round(b)
    projection = draft.bf16_round(lm @ w_bf)
    peaks = np.abs(projection).max(axis=1)
    scales = peaks / 127
    quant = np.rint(projection.astype(float) * 127 / peaks[:, None]).astype(np.int8)
    np.testing.assert_array_equal(folded.w_i8, quant)
    np.testing.assert_allclose(folded.scale_f32, scales, rtol=1e-5)
    np.testing.assert_allclose(folded.bias_f32, lm @ b_bf, atol=1e-6)
    base = h @ lm.T
    actual = draft.eval_folded_logits(base, z, folded)
    raw = base + (z @ quant.astype(np.float32).T) * scales + lm @ b_bf
    np.testing.assert_allclose(actual, cap * np.tanh(raw / cap), atol=1e-5)
    reference = cap * np.tanh(((h + z @ w_bf.T + b_bf) @ lm.T) / cap)
    diff = np.abs(actual - reference)
    assert 0 < diff.max() < .15
    result = draft.verify_zero_overhead_fold(lm, w, b, h, z, softcap=cap)
    assert result["max_abs_diff"] == pytest.approx(diff.max(), abs=1e-5)
    assert result["mean_abs_diff"] == pytest.approx(diff.mean(), abs=1e-5)
    agreement = np.mean(actual.argmax(axis=1) == reference.argmax(axis=1))
    assert result["top1_agree"] == pytest.approx(agreement)
    assert result["folded_bytes"] == sum(a.nbytes for a in arrays)
    assert result["runtime_overhead_ms"] == 0.0 and result["numeric_passed"] and result["passed"]
    assert not draft.verify_zero_overhead_fold(lm, w, b, h, z, max_abs_tol=1e-8)["passed"]
    # Near-tie flips top-1: numeric passes, top-1 & overall fail!
    lm_tie = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    w_tie = np.array([[0.01, 0.0], [0.0, 1.0]], dtype=np.float32)
    b_tie = np.array([0.0, 0.0], dtype=np.float32)
    h_tie = np.array([[0.0, 0.0]], dtype=np.float32)
    z_tie = np.array([[1.0, 0.0]], dtype=np.float32)
    # Construct deterministic near-tie where INT8 rounding flips argmax between row 0 and row 1
    lm_flip = np.array([[1.0, 1.0], [1.0001, 1.0], [0.0, 0.0]], dtype=np.float32)
    w_flip = np.array([[1.0, 0.003], [0.0, 0.0]], dtype=np.float32)
    b_flip = np.array([0.0, 0.0], dtype=np.float32)
    h_flip = np.array([[0.0, 0.0]], dtype=np.float32)
    z_flip = np.array([[0.0, 1.0]], dtype=np.float32)
    res_flip = draft.verify_zero_overhead_fold(lm_flip, w_flip, b_flip, h_flip, z_flip, max_abs_tol=0.15)
    assert res_flip["numeric_passed"] and res_flip["top1_agree"] == 0.0
    assert not res_flip["top1_passed"] and not res_flip["passed"]
    # Reject accidental Cartesian broadcasting across leading dims
    with pytest.raises(ValueError):
        draft.verify_zero_overhead_fold(lm, w, b, h[:3, None, :], z[:3, :])
    with pytest.raises(ValueError):
        draft.eval_folded_logits(base[:3, None, :], z[:3, :], folded)
    for i in range(5):
        args = [a.copy() for a in (lm, w, b, h, z)]
        args[i].flat[0] = np.inf if i % 2 else np.nan
        with pytest.raises(FloatingPointError):
            draft.verify_zero_overhead_fold(*args)


def test_quantize_unrotated_zero_row_and_extrema():
    mat = np.array([[0, 0, 0], [-127, 1, 127], [2, 0, -2]], dtype=np.float32)
    q, scale = draft.quantize_rows_i8_unrotated(mat)
    np.testing.assert_array_equal(q, [[0, 0, 0], [-127, 1, 127], [127, 0, -127]])
    assert scale.shape == (3,) and np.isfinite(scale).all()
    np.testing.assert_allclose(q * scale[:, None], mat, atol=1e-6)


def _rms(x):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6)


def test_alignment_corrects_two_low_rank_distortions_on_held_out_taps():
    rng = np.random.default_rng(220)
    t48 = rng.normal(size=(120, 12))
    t23, t41 = t48.copy(), t48.copy()
    t23[:, :2] *= -1
    t41[:, -2:] *= -1
    v23, u23, v41, u41, stats = draft.fit_detached_pass_alignment(
        t23[:80], t41[:80], t48[:80], align_rank=2)
    target = t48[80:]

    def cosine(x):
        norm = np.linalg.norm(x, axis=1) * np.linalg.norm(target, axis=1)
        return np.mean((x * target).sum(axis=1) / norm)

    for name, source, v, u in (("t23", t23, v23, u23), ("t41", t41, v41, u41)):
        assert v.shape == u.T.shape == (2, 12)
        assert not v.flags.writeable and not u.flags.writeable
        x = _rms(source[80:])
        aligned = _rms(x + x @ v.T @ u.T)
        assert cosine(aligned) > cosine(x) + .1
        assert stats[f"{name}_mse_after"] < stats[f"{name}_mse_before"]


@pytest.fixture
def velocity():
    cfg = draft.LoopVelocityConfig(d_model=9, rank=5, align_rank=3)
    weights = draft.LoopVelocityWeights.init_zero_residual(cfg, seed=68)
    rng = np.random.default_rng(13)
    return cfg, weights, rng.normal(size=(3, 9)), rng.normal(size=5)


def test_velocity_identity_derivative_and_ablation(velocity):
    cfg, weights, taps, parent = velocity
    assert not weights.u_vel.any()
    with pytest.raises(FloatingPointError):
        replace(weights, u_vel=np.full_like(weights.u_vel, np.nan))
    for matrix in (weights.v_t48, weights.v_dv, weights.v_parent):
        assert np.linalg.matrix_rank(matrix) == cfg.rank and not matrix.flags.writeable

    def step(scale, ablate=False):
        w = replace(weights, u_vel=scale * np.eye(cfg.rank))
        with draft.LoopVelocityDraftHead(cfg, w) as head:
            head.prepare_round(*taps, zero_velocity=ablate)
            return head.step_residual(parent)

    np.testing.assert_array_equal(step(0), parent)
    dv = _rms(_rms(_rms(taps[1])) - _rms(_rms(taps[0])))
    h = weights.v_t48 @ _rms(taps[2]) + weights.v_dv @ dv + weights.v_parent @ parent
    derivative = (step(.001) - step(-.001)) / .002
    assert np.linalg.norm(derivative) > 1e-3
    np.testing.assert_allclose(derivative, h / (1 + np.exp(-h)), atol=1e-5)
    assert not np.allclose(step(1), step(1, ablate=True))


def _scratch(head):
    return head._root_ctx, head._t48_norm, head._dv_norm, head._last_delta_z


def test_reprepare_wipes_old_scratch_without_touching_caller_arrays(velocity):
    cfg, weights, taps, parent = velocity
    taps, parent = taps.astype(np.float32), parent.astype(np.float32)
    with draft.LoopVelocityDraftHead(cfg, replace(weights, u_vel=np.eye(cfg.rank))) as head:
        head.prepare_round(*taps)
        aliases = _scratch(head)
        output = head.step_residual(parent)
        assert not any(np.shares_memory(a, x) for a in aliases for x in (taps, parent, output))
        taps.fill(1)
        np.testing.assert_allclose(head.step_residual(parent), output, atol=1e-5)
        head.prepare_round(*taps)
        assert all(not a.view(np.uint8).any() for a in aliases)
    assert np.all(taps == 1) and parent.any() and output.any()


def test_wipe_erases_aliases_and_detects_negative_zero(velocity):
    cfg, weights, taps, parent = velocity
    head = draft.LoopVelocityDraftHead(cfg, replace(weights, u_vel=np.eye(cfg.rank)))
    head.prepare_round(*taps)
    head.step_residual(parent)
    aliases = _scratch(head)
    assert all(a.any() for a in aliases)
    receipt = head.wipe()
    assert receipt.all_zero and receipt.wiped_bytes == sum(a.nbytes for a in aliases)
    assert receipt.cross_episode_matches == 0
    proof = receipt.proof
    assert proof is not None and proof.episode_slot_bytes == receipt.wiped_bytes
    assert proof.ephemeral_only and proof.readonly_weights and proof.complete_wipe_plan
    assert proof.zero_persistent_handles and proof.passive_ops_only and proof.causal_active_m_closed
    assert head.verify_zero_u64() == 0 and all(not a.view(np.uint8).any() for a in aliases)
    with pytest.raises(RuntimeError):
        head.step_residual(parent)
    head.prepare_round(*taps)
    for a in _scratch(head):
        a.fill(0)
    assert head.verify_zero_u64() == 0
    for a in _scratch(head):
        a[-1] = -0.0  # Odd-length FP32 leaves this sign bit outside the last complete uint64.
        assert head.verify_zero_u64() != 0
        a.fill(0)
    head.wipe()


def test_velocity_cleanup_after_error(velocity):
    cfg, weights, taps, parent = velocity
    # Deepcopy must preserve read-only weight proof
    copied = copy.deepcopy(weights)
    assert all(not getattr(copied, f.name).flags.writeable for f in copied.__dataclass_fields__.values())
    with pytest.raises(ArithmeticError, match="abort"):
        with draft.LoopVelocityDraftHead(cfg, weights) as head:
            head.prepare_round(*taps)
            head.step_residual(parent)
            aliases = _scratch(head)
            raise ArithmeticError("abort")
    assert all(not a.view(np.uint8).any() for a in aliases)
    assert head.verify_zero_u64() == 0
    with pytest.raises(RuntimeError):
        head.step_residual(parent)
    # P0 regression: retained exception tracebacks inside anchored_draft must NOT hold nonzero owned temporaries!
    def _collect_callee_frame_arrays(tb):
        found = []
        tb = tb.tb_next  # skip test function's own frame (which holds fixture arrays)
        while tb is not None:
            for val in tb.tb_frame.f_locals.values():
                if isinstance(val, np.ndarray):
                    found.append(val)
                elif isinstance(val, (list, tuple)):
                    found.extend(x for x in val if isinstance(x, np.ndarray))
            tb = tb.tb_next
        return found

    caller_taps = [np.arange(cfg.d_model, dtype=np.float64), np.arange(cfg.d_model, dtype=np.float64),
                   np.arange(cfg.d_model + 1, dtype=np.float64)]
    try:
        head.prepare_round(*caller_taps)
        pytest.fail("expected ValueError for mismatched tap shape")
    except ValueError as exc:
        for arr in _collect_callee_frame_arrays(exc.__traceback__):
            if not any(np.shares_memory(arr, c) for c in caller_taps) and arr.flags.writeable:
                assert not arr.view(np.uint8).any()
    assert caller_taps[0][-1] == cfg.d_model - 1  # caller arrays preserved
    # Projection overflow inside prepare_round must scrub all owned intermediates in traceback
    huge_v = np.full((cfg.rank, cfg.d_model), 1e38, dtype=np.float32)
    head_prep_ov = draft.LoopVelocityDraftHead(cfg, replace(weights, v_t48=huge_v))
    caller_good = [np.arange(1, cfg.d_model + 1, dtype=np.float64) for _ in range(3)]
    try:
        head_prep_ov.prepare_round(*caller_good)
        pytest.fail("expected FloatingPointError on prepare_round overflow")
    except FloatingPointError as exc:
        for arr in _collect_callee_frame_arrays(exc.__traceback__):
            if not any(np.shares_memory(arr, c) for c in caller_good) and arr.flags.writeable:
                assert not arr.view(np.uint8).any()
    assert head_prep_ov.verify_zero_u64() == 0
    # Projection overflow inside step_residual must scrub all owned intermediates in traceback
    huge_u = np.full((cfg.rank, cfg.rank), 3e38, dtype=np.float32)
    pos_b = np.full(cfg.rank, 10.0, dtype=np.float32)
    head_ov = draft.LoopVelocityDraftHead(cfg, replace(weights, u_vel=huge_u, b_vel=pos_b))
    head_ov.prepare_round(*taps)
    caller_p = np.ones(cfg.rank, dtype=np.float32)
    try:
        head_ov.step_residual(caller_p)
        pytest.fail("expected FloatingPointError on overflow")
    except FloatingPointError as exc:
        for arr in _collect_callee_frame_arrays(exc.__traceback__):
            if not np.shares_memory(arr, caller_p) and arr.flags.writeable:
                assert not arr.view(np.uint8).any()
    assert caller_p.all()
    assert head_ov.verify_zero_u64() == 0
    with pytest.raises(RuntimeError):
        head_ov.step_residual(caller_p)
    # Turn-2 P0 regressions: underflow errstate, list inputs, and ragged malformed parent
    head_u = draft.LoopVelocityDraftHead(cfg, weights)
    extreme = np.array([1e-20, 1e30, 1e30, 0., 0., 0., 0., 0., 0.], dtype=np.float32)
    with np.errstate(under="raise"):
        head_u.prepare_round(extreme, extreme, extreme)
        head_u.step_residual(parent)
    head_u.wipe()
    # List input shape error must scrub any converted owned array in traceback
    try:
        head_u.prepare_round([1.0] * cfg.d_model, [2.0] * cfg.d_model, [3.0] * (cfg.d_model + 1))
        pytest.fail("expected ValueError for list tap shape")
    except ValueError as exc:
        for arr in _collect_callee_frame_arrays(exc.__traceback__):
            if arr.flags.writeable:
                assert not arr.view(np.uint8).any()
    # Ragged malformed parent must wipe & invalidate the prepared round
    head_u.prepare_round(*taps)
    aliases_u = _scratch(head_u)
    with pytest.raises(ValueError):
        head_u.step_residual([[1], [1, 2]])
    assert all(not a.view(np.uint8).any() for a in aliases_u)
    assert head_u.verify_zero_u64() == 0
    with pytest.raises(RuntimeError):
        head_u.step_residual(parent)
    # Turn-2 P1: writable weight injected after prepare_round MUST still wipe scratch before raising!
    head_mut = draft.LoopVelocityDraftHead(cfg, weights)
    head_mut.prepare_round(*taps)
    aliases_mut = _scratch(head_mut)
    object.__setattr__(head_mut.weights, "u_vel", np.zeros((cfg.rank, cfg.rank), dtype=np.float32))
    with pytest.raises(RuntimeError, match="writable"):
        head_mut.wipe()
    assert all(not a.view(np.uint8).any() for a in aliases_mut)
    assert head_mut.verify_zero_u64() == 0
    # Turn-2 P1: raw uint16 BF16 bit storage must be rejected in fold and manifest
    raw_bf16_one = np.full((4, 3), 0x3F80, dtype=np.uint16)
    with pytest.raises(ValueError, match="decoded floating-point"):
        draft.fold_hidden_out_i8(
            np.ones((5, 4), dtype=np.float32), raw_bf16_one, np.zeros(4, dtype=np.float32),
        )


@pytest.mark.parametrize("width", [1, 4, 8])
def test_expected_tokens_and_round_cost(width):
    survival = [.88, .67, .48, .24, .16, .08, .03]
    expected = 1 + sum(survival[:width - 1])
    assert draft.expected_accepted_from_survival(survival, width) == pytest.approx(expected)
    estimate = draft.estimate_b1_throughput(expected, width, COSTS, head_overhead_ms=.3)
    baseline = 1000 / COSTS.verify_ms[1]
    overhead = .3 if width > 1 else 0.
    ms = COSTS.verify_ms[width] + COSTS.draft_ms.get(width, 0.) + overhead
    assert estimate.width_m == width and estimate.expected_accepted == expected
    assert estimate.round_ms == pytest.approx(ms)
    assert estimate.head_overhead_ms == overhead
    assert estimate.effective_tok_s == pytest.approx(1000 * expected / ms)
    assert estimate.m1_baseline_tok_s == pytest.approx(baseline)
    assert estimate.speedup_vs_m1 == pytest.approx(1000 * expected / ms / baseline)
    assert estimate.target_kl_mbpb == 0.


def test_width_selection_and_exact_target_guard():
    for invalid in ([.2, .3], [1.1], [-.1], [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            draft.expected_accepted_from_survival(invalid, 4)
    for survival, expected in (([0.] * 7, 1), ([1.] * 3 + [0.] * 4, 4), ([1.] * 7, 8)):
        assert draft.choose_best_b1_width(survival, COSTS).width_m == expected
    assert draft.choose_best_b1_width([1.] * 7, COSTS, candidate_widths=(1, 4)).width_m == 4
    assert draft.choose_best_b1_width([1.] * 7, COSTS, head_overhead_ms=100.).width_m == 1
    for accepted, kl in ((.99, 0.), (4.01, 0.), (np.nan, 0.), (2., 1e-12), (2., -.1)):
        with pytest.raises(ValueError):
            draft.estimate_b1_throughput(accepted, 4, COSTS, target_kl_mbpb=kl)
    # Reject unpriced draft width (M=2 has verify_ms but no draft_ms in COSTS)
    with pytest.raises(ValueError):
        draft.estimate_b1_throughput(1.5, 2, COSTS)
    with pytest.raises(ValueError):
        draft.choose_best_b1_width([0.9] * 7, COSTS, candidate_widths=(1, 2, 4))
    # Extended precision tiny nonzero must not narrow to 0.0
    tiny = np.longdouble("1e-400")
    if tiny != 0:
        with pytest.raises(ValueError):
            draft.estimate_b1_throughput(2.0, 4, COSTS, target_kl_mbpb=tiny)


def _valid_arm_tensors(arm: str, d_model: int = 2304, rank: int = 256, align_rank: int = 64):
    shapes = draft.required_manifest_tensor_shapes(arm, d_model, rank, align_rank)
    return {
        name: np.full(shape, (i + 1) * 0.01, dtype=np.float32)
        for i, (name, shape) in enumerate(shapes.items())
    }


@pytest.mark.parametrize("arm", ["anchored_592k", "velocity_shortlist_head"])
def test_manifest_round_trip_provenance_and_tamper_detection(tmp_path, arm):
    tensors = _valid_arm_tensors(arm)
    digests = {k: draft.tensor_digest_sha256(v) for k, v in tensors.items()}
    manifest = draft.AnchoredDraftManifest(arm=arm, tensor_sha256=digests)
    assert manifest.tensor_sha256 == tuple(sorted(digests.items()))
    assert manifest.schema_version == "selkie.anchored_draft.v1"
    assert (manifest.d_model, manifest.rank, manifest.unpadded_vocab_size) == (2304, 256, 200058)
    assert (manifest.final_logit_softcap, manifest.fold_mode, manifest.head_mode) == (
        30., "i8_unrotated", "q4_g64")
    assert manifest.target_kl_mbpb == manifest.overlap_13gram_count == 0
    manifest.validate_against_target()
    path = tmp_path / "manifest.json"
    draft.save_anchored_draft_manifest(manifest, path)
    config = TargetConfig()
    assert draft.load_anchored_draft_manifest(
        path, target_config=config, expected_tensors=tensors) == manifest
    for invalid in (dict(d_model=512), dict(effective_vocab_size=200057), dict(final_logit_softcap=20.)):
        with pytest.raises(ValueError):
            draft.load_anchored_draft_manifest(path, target_config=replace(config, **invalid))
    w_key = "markov_head.hidden_out.weight"
    arr = tensors[w_key]
    for altered in (arr + 1, arr.reshape(256, 2304), arr.view(np.int32)):
        with pytest.raises(ValueError):
            draft.load_anchored_draft_manifest(path, expected_tensors={**tensors, w_key: altered})
    # Wrong geometry even if digest matches must be rejected
    bad_tiny = {**tensors, w_key: np.ones((2, 2), dtype=np.float32)}
    bad_manifest = draft.AnchoredDraftManifest(
        arm=arm, tensor_sha256={k: draft.tensor_digest_sha256(v) for k, v in bad_tiny.items()},
    )
    bad_path = tmp_path / "bad_geom.json"
    draft.save_anchored_draft_manifest(bad_manifest, bad_path)
    with pytest.raises(ValueError, match="shape mismatch"):
        draft.load_anchored_draft_manifest(bad_path, expected_tensors=bad_tiny)
    # Raw uint16 BF16 (including BF16 NaN 0x7FC0) must be rejected on manifest tensor load
    u16_tensors = {**tensors, w_key: np.full(tensors[w_key].shape, 0x7FC0, dtype=np.uint16)}
    u16_manifest = draft.AnchoredDraftManifest(
        arm=arm, tensor_sha256={k: draft.tensor_digest_sha256(v) for k, v in u16_tensors.items()},
    )
    u16_path = tmp_path / "u16_bf16.json"
    draft.save_anchored_draft_manifest(u16_manifest, u16_path)
    with pytest.raises(ValueError, match="Unsupported tensor dtype"):
        draft.load_anchored_draft_manifest(u16_path, expected_tensors=u16_tensors)


def test_manifest_strict_schema_and_exactness(tmp_path):
    tensors = _valid_arm_tensors("anchored_592k")
    digests = {k: draft.tensor_digest_sha256(v) for k, v in tensors.items()}
    manifest = draft.AnchoredDraftManifest(arm="anchored_592k", tensor_sha256=digests)
    path = tmp_path / "manifest.json"
    draft.save_anchored_draft_manifest(manifest, path)
    original = json.loads(path.read_text())
    assert original["tensor_sha256"] == dict(manifest.tensor_sha256)
    encoded = json.dumps(original)
    for invalid in ('{"rank": 256, ' + encoded[1:],
                    encoded.replace('"target_kl_mbpb": 0.0', '"target_kl_mbpb": 1e-999')):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            draft.load_anchored_draft_manifest(path)
    for bad in (dict(target_kl_mbpb=1e-12), dict(overlap_13gram_count=1), dict(arm="unknown"),
                dict(schema_version="v2"), dict(tensor_sha256={"x": "1" * 64}),
                dict(tensor_sha256={**digests, "markov_head.hidden_out.bias": "not-a-digest"})):
        with pytest.raises(ValueError):
            replace(manifest, **bad).validate_against_target()
    for bad in (dict(original, extra=True), dict(original, overlap_13gram_count=1),
                dict(original, target_kl_mbpb=1e-12), dict(original, schema_version="v2"),
                {k: v for k, v in original.items() if k != "rank"}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            draft.load_anchored_draft_manifest(path)
