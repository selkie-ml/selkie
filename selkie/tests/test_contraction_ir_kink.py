"""CPU tests for contraction order, packed formats and roofline diagnostics."""
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json

import numpy as np
import pytest

from selkie.lower.contraction_ir import (
    CodecKind, CodecPackLayout, ContractionFamily, ContractionSchedule, ContractionSpec,
    EpilogueKind, EpilogueSpec, FP8Format, NumericContract, bitwise_equal_f32, cast_output,
    ctz_tree_reduce_leaves, decode_e2m1, decode_e4m3, decode_weights, ordered_f32_ulp_diff,
    reference_contract, reference_contract_naive, unpack_nibbles_low_first,
)
from selkie.lower.kink_detector import ParetoPoint, RooflineParams, detect_pareto_kinks
from selkie.numeric import bf16_fence_np


F = np.float32
BASE = ContractionSchedule(ContractionFamily.REG_VEC, 1, 32, 32, 1, 1)
BF = CodecPackLayout(CodecKind.BF16)


def _weights(rng, layout, n, k):
    w = rng.standard_normal((n, k), dtype=F) / F(8)
    codec = layout.codec
    if codec == CodecKind.BF16:
        codes = (bf16_fence_np(w).view(np.uint32) >> 16).astype(np.uint16)
        return decode_weights(layout, codes)
    if codec == CodecKind.FP16:
        return decode_weights(layout, w.astype(np.float16))
    if codec == CodecKind.FP8:
        codes = rng.integers(0, 65, w.shape, dtype=np.uint8)
        codes |= rng.integers(0, 2, w.shape, dtype=np.uint8) << 7
        return decode_weights(layout, codes)
    q = rng.integers(0, 16, w.shape, dtype=np.uint8)
    packed = q[:, ::2] | (q[:, 1::2] << 4)
    shape = (n, k // layout.group_size)
    if codec == CodecKind.NVFP4:
        scales = rng.integers(1, 33, shape, dtype=np.uint8)
        return decode_weights(layout, packed, scales, tensor_scale=F(.75))
    scales = np.abs(rng.standard_normal(shape, dtype=F)) / F(32)
    zeros = (rng.standard_normal(shape, dtype=F) / F(8) if codec == CodecKind.Q4_G64
             else rng.integers(0, 16, shape, dtype=np.uint8))
    return decode_weights(layout, packed, scales, zeros)


def _tree(x, w):
    """Independent full tree with bit-reversed vec4 lanes for XOR 4, 2, 1."""
    p = x[:, None, :] * w[None, :, :]
    width = max(32, 1 << (x.shape[1] - 1).bit_length())
    p = np.pad(p, ((0, 0), (0, 0), (0, width - x.shape[1])))
    p = p.reshape(len(x), len(w), -1, 8, 4)
    p = p[..., [0, 4, 2, 6, 1, 5, 3, 7], :].reshape(len(x), len(w), width)
    while p.shape[-1] > 1:
        p = p[..., ::2] + p[..., 1::2]
    return p[..., 0]


def _exact(actual, expected):
    assert actual.dtype == F
    assert ordered_f32_ulp_diff(actual, expected) == 0
    assert bitwise_equal_f32(actual, expected)


@pytest.mark.parametrize("codec", list(CodecKind))
@pytest.mark.parametrize("m,n,k", [(16, 128, 256), (7, 128, 256), (7, 64, 2304)])
def test_schedule_grid(codec, m, n, k):
    rng = np.random.default_rng(42)
    layout = CodecPackLayout(codec)
    x = bf16_fence_np(rng.standard_normal((m, k), dtype=F) / F(8))
    w, up = (_weights(rng, layout, n, k) for _ in range(2))
    bias = rng.standard_normal(n, dtype=F)
    residual = rng.standard_normal((m, n), dtype=F)
    y, u = _tree(x, w), _tree(x, up)
    e = np.exp(-np.abs(y))
    prob = np.where(y >= 0, F(1) / (F(1) + e), e / (F(1) + e))
    tiles = y.reshape(m, -1, 32)
    indices = tiles.argmax(-1) + 32 * np.arange(n // 32)
    expected = {
        EpilogueKind.NONE: y,
        EpilogueKind.BIAS: y + bias,
        EpilogueKind.RESIDUAL: y + residual,
        EpilogueKind.DUAL_SWIGLU: y * prob * u,
        EpilogueKind.ARGMAX_PARTIAL: tiles.max(-1),
    }
    for kind in EpilogueKind:
        dual = kind == EpilogueKind.DUAL_SWIGLU
        argmax = kind == EpilogueKind.ARGMAX_PARTIAL
        spec = ContractionSpec(m, n, k, layout, rhs_up_layout=layout if dual else None,
                               out_aux_dtype="i32" if argmax else None,
                               epilogue=EpilogueSpec(kind, stage="stage1" if argmax else "final"))
        for bm, bn, split in product((1, 2, 4, 8, 16), (32, 64), (1, 2, 4, 8)):
            s = replace(BASE, bm=bm, bn=bn, split_k=split)
            actual, idx = reference_contract(spec, x, w, schedule=s, bias=bias,
                                             residual=residual, w_up=up if dual else None)
            _exact(actual, expected[kind])
            if argmax:
                assert idx.dtype == np.int32 and np.array_equal(idx, indices)
            else:
                assert idx is None


def test_naive_drift():
    rng = np.random.default_rng(42)
    x = bf16_fence_np(rng.standard_normal((7, 2304), dtype=F))
    w = _weights(rng, BF, 64, 2304)
    spec = ContractionSpec(7, 64, 2304, BF)
    naive = reference_contract_naive(x, w)
    canonical, _ = reference_contract(spec, x, w, schedule=BASE)
    for split in (2, 4, 8):
        _exact(reference_contract(spec, x, w, schedule=replace(BASE, split_k=split))[0], canonical)
        assert ordered_f32_ulp_diff(reference_contract_naive(x, w, split_k=split), naive) > 0


@pytest.mark.parametrize("k", [1, 7, 31, 32, 33, 73, 129, 1025, 32768])
def test_tail_and_capacity(k):
    rng = np.random.default_rng(k)
    x, w = rng.standard_normal((2, 1, k), dtype=F)
    spec = ContractionSpec(1, 1, k, BF)
    for split in (1, 2, 4, 8):
        y, _ = reference_contract(spec, x, w, schedule=replace(BASE, split_k=split))
        _exact(y, _tree(x, w))


def test_stack_boundary_and_signed_zero():
    assert ctz_tree_reduce_leaves([1, 2, 3], max_stack=2) == 6
    assert ctz_tree_reduce_leaves(np.ones(1024, F)) == 1024
    for n in (0, 1025):
        with pytest.raises(ValueError):
            ctz_tree_reduce_leaves(np.zeros(n, F))
    assert ordered_f32_ulp_diff(-0., 0.) == 0
    assert not bitwise_equal_f32(-0., 0.)
    tiny = np.nextafter(F(0), F(1))
    assert ordered_f32_ulp_diff(-tiny, tiny) == 2
    for split in (1, 8):
        out, _ = reference_contract(ContractionSpec(1, 1, 32, BF), np.full((1, 32), -0., F),
                                    np.ones((1, 32), F), schedule=replace(BASE, split_k=split))
        assert np.signbit(out).all()


def test_format_edges_and_fences():
    codes = np.arange(256, dtype=np.uint8)
    fn = decode_e4m3(codes)
    uz = decode_e4m3(codes, FP8Format.E4M3FNUZ)
    assert fn[0x38] == 1 and uz[0x38] == .5
    assert fn[1] == 2**-9 and uz[1] == 2**-10
    assert fn[128] == 0 and np.signbit(fn[128])
    assert (fn[126], fn[254], uz[127], uz[255]) == (448, -448, 240, -240)
    assert np.flatnonzero(np.isnan(fn)).tolist() == [127, 255]
    assert np.flatnonzero(np.isnan(uz)).tolist() == [128]
    e2 = decode_e2m1(codes[:16])
    assert np.signbit(e2[8])
    _exact(e2[:8], [0, .5, 1, 1.5, 2, 3, 4, 6])
    _exact(e2[8:], -e2[:8])
    _exact(decode_weights(BF, [0x3f80, 0x8000]), [1, -0.])
    _exact(decode_weights(CodecPackLayout("fp16"), np.array([0x3c00], np.uint16)), [1])
    half = np.array([0x3f808000, 0x3f818000], np.uint32).view(F)
    _exact(cast_output(half, "bf16"), [1, 1 + 2**-6])
    for name in ("fp16", "f16"):
        _exact(cast_output([1 + 2**-11, 1 + 3 * 2**-11], name), [1, 1 + 2**-9])
    _exact(cast_output(half, "f32"), half)


def test_fp8_scale_groups_and_formats():
    layout = CodecPackLayout("fp8", group_size=2)
    assert layout.fp8_format is FP8Format.E4M3FN
    codes = np.full(5, 0x38, np.uint8)
    _exact(decode_weights(layout, codes, [1, 2, 4]), [1, 1, 2, 2, 4])
    uz = replace(layout, fp8_format="e4m3fnuz", scale_dtype="e8m0")
    _exact(decode_weights(uz, codes, [127, 128, 129]), [.5, .5, 1, 1, 2])
    with pytest.raises(ValueError):
        decode_weights(uz, codes, [127, 128, 255])
    with pytest.raises(ValueError):
        CodecPackLayout("fp8", fp8_format="e5m2")
    with pytest.raises(ValueError):
        CodecPackLayout("nvfp4", fp8_format="e4m3fnuz", scale_dtype="e4m3fn")
    with pytest.raises(ValueError):
        replace(BF, fp8_format="e4m3fn")


def test_nibbles_and_affine_decoding():
    q = np.arange(16, dtype=np.uint8).reshape(2, 8)
    packed = q[:, ::2] | (q[:, 1::2] << 4)
    assert np.array_equal(unpack_nibbles_low_first(packed, 7), q[:, :7])
    words = np.array([[0x76543210], [0xfedcba98]], np.uint32)
    assert np.array_equal(unpack_nibbles_low_first(words, order="row_major"), q)
    words = np.array([[0x75316420], [0xfdb9eca8]], np.uint32)
    assert np.array_equal(unpack_nibbles_low_first(words, order="awq_interleaved"), q)
    awq = CodecPackLayout("awq_u4", pack_bits=32, order="awq_interleaved", group_size=4)
    _exact(decode_weights(awq, words, [2, 3], [7, 1], k=7),
           (q[:, :7].astype(F) - np.repeat(F([7, 1]), 4)[:7]) * np.repeat(F([2, 3]), 4)[:7])
    for zero in (-1, 16, 3.5):
        with pytest.raises(ValueError):
            decode_weights(awq, words, 1, zero)
    layout = CodecPackLayout("q4_g64")
    codes = np.full((1, 33), 0x73, np.uint8)
    _exact(decode_weights(layout, codes, [.1, 2], [-.3, 1], k=65),
           [np.r_[np.tile(F([3, 7]) * F(.1) - F(.3), 32), F(7)]])


def test_nvfp4_scale_policy():
    layout = CodecPackLayout("nvfp4")
    codes = np.array([0xf1], np.uint8)
    _exact(decode_weights(layout, codes, 0x38, tensor_scale=.5), [.25, -3])
    for bad in (127, 128, 255):
        with pytest.raises(ValueError):
            decode_weights(layout, codes, bad)
    for gain in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            decode_weights(layout, codes, 1, tensor_scale=gain)
    uz = CodecPackLayout("nvfp4", fp8_format="e4m3fnuz")
    _exact(decode_weights(uz, codes, 127), [120, -1440])
    with pytest.raises(ValueError):
        decode_weights(uz, codes, 128)


def test_partial_argmax_runs_after_merge():
    spec = ContractionSpec(1, 35, 64, BF, epilogue=EpilogueSpec("argmax_partial"),
                           out_aux_dtype="i32")
    x = np.ones((1, 64), F)
    w = np.zeros((35, 64), F)
    w[:, 0] = -5
    w[[4, 8, 33, 34], 0] = -2
    w[1, 0], w[1, 32] = 10, -30
    with pytest.raises(ValueError, match="argmax_partial.*split_k"):
        reference_contract(spec, x, w, schedule=replace(BASE, split_k=2))
    with pytest.raises(ValueError, match="bn"):
        spec.validate_schedule(replace(BASE, bn=16))
    y, idx = reference_contract(spec, x, w, schedule=BASE)
    _exact(y, [[-2, -2]])
    assert idx.dtype == np.int32 and idx.tolist() == [[4, 33]]
    spec = replace(spec, epilogue=replace(spec.epilogue, stage="stage1"))
    for split in (1, 2, 4, 8):
        values, indices = reference_contract(spec, x, w, schedule=replace(BASE, split_k=split))
        _exact(values, y)
        assert np.array_equal(indices, idx)


def test_dual_swiglu_extreme_logits():
    spec = ContractionSpec(1, 2, 1, BF, rhs_up_layout=BF, epilogue=EpilogueSpec("dual_swiglu"))
    with np.errstate(over="raise"):
        y, _ = reference_contract(spec, [[1]], [[-1000], [1000]], schedule=BASE,
                                  w_up=[[2], [3]])
    _exact(y, [[-0., 3000]])
    with pytest.raises(ValueError, match="w_up"):
        reference_contract(spec, [[1]], [[1], [1]], schedule=BASE)


def test_spec_validation_and_digest():
    spec = ContractionSpec(1, 2, 3, CodecPackLayout("fp8"))
    data = json.dumps(asdict(spec), sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert spec.digest() == replace(spec).digest() == sha256(data.encode()).hexdigest()
    assert spec.digest() != replace(spec, epilogue=EpilogueSpec("bias")).digest()
    assert spec.digest() != replace(spec, rhs_layout=CodecPackLayout("fp8", fp8_format="e4m3fnuz")).digest()
    for kwargs in (dict(m=True), dict(n=0), dict(k=-1), dict(k=32769), dict(leaf_k=16),
                   dict(lhs_dtype="i8"), dict(epilogue=EpilogueSpec("dual_swiglu")),
                   dict(rhs_up_layout=BF), dict(epilogue=EpilogueSpec("argmax_partial")),
                   dict(epilogue=EpilogueSpec("argmax_partial"), out_aux_dtype="f32"),
                   dict(out_aux_dtype="i32"), dict(approx_firewall=0)):
        with pytest.raises(ValueError):
            replace(spec, **kwargs)
    for kwargs in (dict(allow_fast_math=True), dict(require_strict_order=False),
                   dict(compute_dtype="f16"), dict(acc_dtype="bf16"), dict(reduce_dtype="f16"),
                   dict(ulp_limit=1), dict(atol=1e-8), dict(rtol=1e-8)):
        with pytest.raises(ValueError):
            replace(spec, numeric=replace(spec.numeric, **kwargs))
    assert replace(spec, numeric=NumericContract(), approx_firewall=False).numeric.ulp_limit == 1


def test_layout_and_schedule_validation():
    for changes in (dict(order="unknown"), dict(pack_bits=4), dict(nibble_order="high_first"),
                    dict(group_size=0), dict(order="awq_interleaved")):
        with pytest.raises(ValueError):
            replace(BF, **changes)
    for codec in ("q4_g64", "nvfp4"):
        with pytest.raises(ValueError):
            CodecPackLayout(codec, group_size=32)
    for changes in (dict(bm=True), dict(bm=3), dict(bn=3), dict(bk=16), dict(bk=33),
                    dict(split_k=3), dict(waves_tg=0)):
        with pytest.raises(ValueError):
            replace(BASE, **changes)
    for family in ContractionFamily:
        assert replace(BASE, family=family, bm=16, bn=24, bk=96).family == family
    for changes in (dict(stage="first"), dict(argmax_tile_n=16), dict(out_dtype="i32")):
        with pytest.raises(ValueError):
            EpilogueSpec(**changes)


# Stage-1 H3 measurements in batch, milliseconds, GB/s order.
CURVES = {
    "p4": [(1, 4.624794960021973, 1148.3784595662953),
           (4, 7.9217143058776855, 730.5550814557938),
           (16, 17.917949676513672, 429.30043285492036),
           (64, 53.86982345581055, 284.2393425061135)],
    "p5": [(1, 3.486382007598877, 1523.3600048486294),
           (4, 6.772266864776611, 854.5511799158696),
           (16, 7.565441608428955, 1016.7527488983375),
           (64, 16.101999282836914, 950.933044464916)],
    "a1": [(1, 7.644612936928752, 602.7423167157986),
           (4, 12.400822609038187, 371.5666175759753),
           (16, 14.183813430349801, 324.85845464807164)],
    "a2": [(1, 6.202591469104846, 742.8720293688768),
           (4, 10.3347861253269, 445.8468376726328),
           (16, 13.335512140997707, 345.52341621993895)],
    "no": [(1, 6.259867858489088, 736.0749166216657),
           (4, 12.164708336285912, 378.778642662206),
           (16, 47.75849057841697, 96.47984381822836)],
    "b": [(1, 0.21580800414085388, 568.4839748572384),
          (4, 0.2176000028848648, 563.8023454664818),
          (16, 0.22860799729824066, 536.6539817062828),
          (64, 0.2726399898529053, 449.9831153389866)],
}
TRUTH = {("p4", 16), ("p4", 64), ("p5", 4), ("no", 16)}
MI = RooflineParams(4524.866499920121, 599.7445136062564, 5311014912, flops_per_token=15.2e9)
M5 = RooflineParams(1017.82, 132.3, 4607731712, flops_per_token=15.2e9)
MIG = RooflineParams(800.7453474311588, 239.76482410697835, 122683392, flops_per_token=430e6)
MODELS = dict(p4=MI, p5=MI, a1=M5, a2=M5, no=replace(M5, tops_sust=32.95), b=MIG)


@pytest.mark.parametrize("modeled", [False, True])
def test_historical_curves(modeled):
    flags = set()
    for label, rows in CURVES.items():
        points = [ParetoPoint(*row, label=label) for row in rows]
        report = detect_pareto_kinks(points, roofline=MODELS[label] if modeled else None)
        assert report.label == label and len(report.findings) == len(rows)
        base = report.findings[0]
        assert base.reason == "baseline" and not base.flagged and base.score == 0
        flags.update((label, b) for b in report.flagged_batches)
    assert flags == TRUTH


BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
KNEES = {
    "bf16": RooflineParams(2000, 100, 16e9, 1e6, 16e9, .05),
    "fp8": RooflineParams(2000, 150, 8e9, 1e6, 16e9, .05),
    "nvfp4": RooflineParams(2000, 200, 4.5e9, 1e6, 16e9, .05),
}


def _smooth(label):
    roof = KNEES[label]
    points = []
    for b in BATCHES:
        latency = 1.75 * roof.latency_ms(b)
        bw = (roof.base_bytes + b * roof.bytes_per_token) / (latency * 1e6)
        points.append(ParetoPoint(b, latency, bw, label=label))
    return points


@pytest.mark.parametrize("label", KNEES)
def test_compute_knees(label):
    points = _smooth(label)
    roof = KNEES[label]
    for anchor in (False, True):
        report = detect_pareto_kinks(points, roofline=roof, use_anchored_roof=anchor)
        assert report.flagged_batches == ()
        assert max(f.excess_slope for f in report.findings) < 1e-14
        assert report.findings[-1].meas_slope > .9
    explicit = [replace(p, roof_latency_ms=roof.latency_ms(p.batch)) for p in points]
    assert detect_pareto_kinks(explicit).flagged_batches == ()
    assert detect_pareto_kinks(explicit, roofline=MI).flagged_batches == ()


@pytest.mark.parametrize("label", KNEES)
@pytest.mark.parametrize("jump", [False, True])
@pytest.mark.parametrize("drop", [.36, .5, .75])
def test_terminal_cliff(label, jump, drop):
    points = _smooth(label)
    last = points[-1]
    points[-1] = replace(last, bandwidth_gbs=last.bandwidth_gbs * (1 - drop),
                         latency_ms=last.latency_ms / (1 - drop) if jump else last.latency_ms)
    report = detect_pareto_kinks(points, roofline=KNEES[label])
    assert report.flagged_batches == (256,)
    assert report.findings[-1].bw_drop > .35
    if not jump:
        assert report.findings[-1].reason == "bmax_cliff"


def test_notches_and_moderate_drops():
    def detect(bandwidths):
        return detect_pareto_kinks(ParetoPoint(2**i, 1, bw) for i, bw in enumerate(bandwidths))

    assert detect([100, 60, 90, 90]).flagged_batches == (2,)
    assert detect([100, 95, 60, 85]).flagged_batches == (4,)
    assert detect([100, 70, 60, 50]).flagged_batches == ()
    assert detect([100, 65]).flagged_batches == ()
    assert detect([100, 64]).flagged_batches == (2,)


def test_detector_validation_and_units():
    model = RooflineParams(1000, 100, 1e9, 1e6, 10e9, .25)
    assert model.latency_ms(1) == pytest.approx(1.251)
    assert model.latency_ms(20) == pytest.approx(2.25)
    first = ParetoPoint(2, 1, 1)
    for batch, latency, bw in [(1, 1, 1), (2, 1, 1), (0, 1, 1), (3, 0, 1),
                               (3, -1, 1), (3, 1, 0), (3, np.inf, 1), (3, 1, np.nan)]:
        with pytest.raises(ValueError):
            detect_pareto_kinks([first, ParetoPoint(batch, latency, bw)])
    for points in ([], [first]):
        with pytest.raises(ValueError):
            detect_pareto_kinks(points)
    with pytest.raises(ValueError):
        RooflineParams(0, 1)
