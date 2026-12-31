"""Cross-check physical panel scans against the established per-token ledger."""
from dataclasses import replace

import pytest

from selkie import models
from selkie.contracts import VerificationError
from selkie.dsl import AlgebraicExposurePolicy, ObservableContract, codec_weight_nbytes, weight_spec_nbytes
from selkie.lower.algebraic_exposure import (
    expose_algebraic_dead_work, expose_scan_accounting, summarize_scan_credits,
)
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.model_sim import _causal_contractions, price_causal_slice
from selkie.scan_accounting import (
    build_complete_weight_shapes, compute_index_budget_scan_credit, compute_shortlist_scan_credit,
    contiguous_runs, dispatch_run_count,
)
from selkie.verifier import (
    _shortlist_scan_bytes, causal_contractions_checked, validate_causal_shape_map, verify_scan_credit_receipt,
)


def _compile(builder):
    spec = builder(max_len=1025, max_batch=1)
    plan = specialize_causal_slice(spec, ObservableContract("prefill_for_decode", 1024, finite_scope="declared"))
    cert = expose_algebraic_dead_work(spec, plan, AlgebraicExposurePolicy(stage=2, indexed_loads=True))
    return spec, plan, cert


@pytest.mark.parametrize("builder,layer", [(models.qwen4_35b_a3b, 3), (models.qwen4_mtp, 0)])
def test_public_pricing_and_checked_contractions(builder, layer):
    spec, plan, cert = _compile(builder)
    assert price_causal_slice(spec, plan).active_flops > 0
    shapes = build_complete_weight_shapes(spec)
    name = f"l{layer}.q_norm.weight"
    op = next(o for o in spec.ops if name in o.weights)
    assert len(shapes[name]) == len(shapes[f"l{layer}.k_norm.weight"]) == 1
    masks = tuple(dict(plan.certificate.rows)[t.name] for t in op.outputs)
    work = dict(plan.certificate.effects)[op.op_id]
    args = op, masks, work, shapes, plan.contract
    assert causal_contractions_checked(*args) == _causal_contractions(*args) > 0
    matrices = {k: v for k, v in shapes.items() if len(v) == 2}
    with pytest.raises(ValueError, match=f"causal_contractions.*{op.op_id}.*{name}") as err:
        causal_contractions_checked(op, masks, work, matrices, plan.contract)
    print(type(err.value).__name__, err.value)
    for invalid in [(), (0,), (True,), [1]]:
        with pytest.raises(ValueError, match=f"probe.*{name}"):
            validate_causal_shape_map(op, shapes | {name: invalid}, context="probe")
    report = verify_scan_credit_receipt(spec, plan, cert)
    assert report == expose_scan_accounting(spec, plan, cert)
    if layer == 3:
        assert [c.rows_removed for c in report.credits] == [1024] * 9 + [1]
        assert all(c.panel_bytes == 589824 and c.panels_removed == 1 for c in report.credits)
        summary = summarize_scan_credits(spec, plan, cert)
        print(summary)
        assert summary == dict(flops_saved=19_329_449_984, row_stream_weight_bytes=5_436_407_808,
                               channel_first_scan_bytes=5_898_240, cohort_union_bytes=0)
        with pytest.raises(VerificationError):
            verify_scan_credit_receipt(spec, plan, replace(cert, rewrites=cert.rewrites[:-1]))


def test_runs_and_partial_budget():
    for mask in (0, 1, 0b111001110, (1 << 8192) - 8, (1 << 24578) | 129):
        runs = contiguous_runs(mask)
        assert len(runs) == dispatch_run_count(mask)
        assert sum((1 << hi) - (1 << lo) for lo, hi in runs) == mask
    spec, plan, cert = _compile(models.qwen4_mtp)
    op = next(o for o in spec.ops if o.outputs[0].name == "l0.index_q")
    w = next(w for p in spec.weight_packs for w in p.weights if w.name == op.weights[0])
    for demand, removed in ((0b11001100, 0), (0b11000000, 1), (0, 2)):
        credit = compute_index_budget_scan_credit(op, w, mask=0b11001111, demand=demand,
                                                  streams=16, width=op.outputs[0].shape[-1])
        assert credit.channel_first_scan_bytes == removed * 589824
        assert credit.row_stream_weight_bytes == 16 * (6 - demand.bit_count()) * 589824


def test_shortlist_cohort_union():
    spec, plan, cert = _compile(models.shortlist_decoder)
    credit, = verify_scan_credit_receipt(spec, plan, cert).credits
    op = next(o for o in spec.ops if o.op_id == "logits")
    w = next(w for p in spec.weight_packs for w in p.weights if w.name == op.weights[0])
    full = weight_spec_nbytes(w)
    def packed(n):
        return codec_weight_nbytes((n, w.shape[-1]), w.codec, w.scale_dtype)

    assert credit.cohort_union_bytes == packed(32768 + 2048)
    assert credit.channel_first_scan_bytes == full - credit.cohort_union_bytes
    def account(**kwargs):
        return compute_shortlist_scan_credit(op, w, mask=1, streams=4, static_n=64, ring_n=64, **kwargs)

    unproved = account(unproved_panels=True)
    assert unproved.channel_first_scan_bytes == 0 and unproved.cohort_union_bytes == full
    assert account().cohort_union_bytes == packed(320)
    proved = account(panel_rows=tuple(range(192)))
    assert proved.row_stream_weight_bytes == 4 * (full - packed(128))
    assert proved.channel_first_scan_bytes == full - packed(192)


@pytest.mark.parametrize("mask,unproved", [(0, False), (0, True), (1, True)])
def test_shortlist_no_scan_credit(mask, unproved):
    spec = models.shortlist_decoder()
    op = next(o for o in spec.ops if o.op_id == "logits")
    w = next(w for p in spec.weight_packs for w in p.weights if w.name == op.weights[0])
    credit = compute_shortlist_scan_credit(op, w, mask=mask, streams=1, static_n=64, ring_n=64,
                                            unproved_panels=unproved)
    expected = _shortlist_scan_bytes(w, 64, 64, mask.bit_count(), unproved)
    assert expected == (weight_spec_nbytes(w), weight_spec_nbytes(w) if mask else 0, 0)
    assert expected == (credit.panel_bytes, credit.cohort_union_bytes, credit.channel_first_scan_bytes)
