"""Independent checks of packed expert weights and model-aware repack policy."""
import ast
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
import re
import sys

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block, routed_block

from selkie.models.synthetic import shortlist_decoder
from selkie import Qwen4Config, dsl, lower, qwen4_35b_a3b
from selkie.algebra.fidelity import FidelityTier
from selkie.cli import _imports
from selkie.contracts import VerificationError
from selkie.verifier import verify_codec_provenance_overlay as verify


U9 = "u9_coarse_lut4_s8"
ODD = "odd_uniform_r4_g16"
MAP = "map162_nvfp4_int8"
NAX = "bf16_nax_nvfp4"
BF16 = dsl.ProvenanceTag("bf16")
NVFP4 = dsl.ProvenanceTag("bf16", prior_codec="nvfp4_e2m1_e4m3")
CALIBRATED = replace(NVFP4, allow_lossy_repack=True, calibration_digest="measured")
EXACT = dsl.PrecisionContract("exact_0ulp")
GATED = dsl.PrecisionContract("opt_in_quality_gated", max_kl_mbpb=.25)


@pytest.mark.parametrize("filename", ["codec_catalog.py", "__init__.py"])
def test_pure_lowering(filename):
    path = Path(lower.__file__).with_name(filename)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for line, target in _imports(tree, "selkie.lower"):
        assert target.partition(".")[0] in sys.stdlib_module_names | {"numpy", "selkie"}, (line, target)
        assert not target.startswith("selkie.backends"), (line, target)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not re.search(r"(?<![a-z0-9])(apple10|m5|v6e|tpu|b300|h100)(?![a-z0-9])",
                                 node.value, re.I), (node.lineno, node.value)


def _bf16(x):
    """Round float32 to nearest, ties to even, keeping a NumPy float32 carrier."""
    bits = x.astype(np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)


@pytest.fixture(scope="module")
def weights():
    shape = (128, 2304)
    gaussian = np.random.default_rng(91).standard_normal(shape)
    student = np.random.default_rng(91).standard_t(5, shape)
    return _bf16(gaussian), _bf16(np.sqrt(.6) * student)


def test_rotation_orthogonality_and_block_boundaries():
    eye = np.eye(128, dtype=np.float32)
    rotated = lower.rotate128_np(np.concatenate((eye, -eye), axis=-1))
    first, second = np.split(rotated, 2, axis=-1)
    np.testing.assert_allclose(first @ first.T, eye, atol=1e-5)
    masks = (0x81C3725B, 0x45AB239D, 0x0379CAE5, 0x9BD10687)
    signs = [(-1) ** ((masks[i % 4] >> (i // 4)) & 1) for i in range(128)]
    hadamard = np.array([[(-1) ** (i & j).bit_count() for i in range(128)] for j in range(128)])
    np.testing.assert_allclose(first, hadamard * signs / np.sqrt(128), atol=1e-5)
    np.testing.assert_allclose(second, -first, atol=1e-5)
    np.testing.assert_allclose(lower.unrotate128_np(rotated), np.concatenate((eye, -eye), axis=-1),
                               atol=1e-5)
    for rotate in (lower.rotate128_np, lower.unrotate128_np):
        with pytest.raises(ValueError):
            rotate(np.ones((2, 192), dtype=np.float32))


@pytest.mark.parametrize("name,thresholds", [(U9, (20.4, 20.3)), (ODD, (21.7, 21.7))])
def test_bf16_quality(weights, name, thresholds):
    encode = getattr(lower, "encode_" + name)
    decode = getattr(lower, "decode_" + name)
    for original, floor in zip(weights, thresholds):
        packed = encode(original)
        assert packed.rotated and packed.orig_shape == original.shape
        assert packed.piece_width == 576 and packed.scales.dtype == np.float16
        footprint = lower.u9_footprint_bytes if name == U9 else lower.odd_uniform_footprint_bytes
        assert packed.nbytes == footprint(original.size)
        assert packed.bits_per_weight == lower.CODEC_CATALOG[name].piece_pack.bits_per_weight < 4.5
        q, scales = getattr(lower, "decode_" + name + "_int8")(packed)
        assert np.max(np.abs(q.astype(np.int16))) <= (127 if name == U9 else 120)
        assert scales.dtype == np.float32 and np.isfinite(scales).all()
        values = decode(packed)
        reconstructed = decode(packed, unrotate=True)
        np.testing.assert_allclose(reconstructed, lower.unrotate128_np(values), atol=1e-5)
        x = original.astype(np.float64)
        score = 10 * np.log10(np.sum(x ** 2) / np.sum((x - reconstructed) ** 2))
        assert lower.sqnr_db(original, reconstructed) == pytest.approx(score, abs=1e-5)
        assert score >= floor


def test_lut4_codebook():
    expected = (-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127)
    assert lower.gaussian_lloyd_max_lut4_int8() == lower.U9_LUT4_INT8 == expected
    assert lower.U9_ALPHAS == tuple(i / 20 for i in range(10, 23))


def test_piece_width_selection_and_sqnr():
    assert lower.piece_size(2304) == 576
    assert lower.piece_size(1024) == 1024
    assert lower.piece_size(512, target=256) == 256
    assert lower.sqnr_db([2.], [1.]) == pytest.approx(10 * np.log10(4))
    assert lower.sqnr_db([1.], [1.]) == np.inf
    assert lower.sqnr_db([0.], [1.]) == -np.inf
    assert lower.sqnr_db([0.], [0.]) == 0.
    with pytest.raises(ValueError):
        lower.sqnr_db([1.], [[1.]])
    with pytest.raises(ValueError):
        lower.piece_size(0)


def _forged(record, **changes):
    """Simulate deserialization bypassing dataclass __post_init__."""
    result = object.__new__(type(record))
    for field in fields(record):
        object.__setattr__(result, field.name, getattr(record, field.name))
    for key, value in changes.items():
        object.__setattr__(result, key, value)
    return result


def test_odd_uniform_all_codes_and_multipliers():
    # Eight consecutive 3-bit fields straddle two byte boundaries.
    packed = lower.encode_odd_uniform_r4_g16(np.ones((1, 128)), piece_width=128, rotate=False)
    nibbles = np.tile(np.arange(0x10, 0x100, 0x22, dtype=np.uint8), 8)
    bits = sum(i << (3 * i) for i in range(8))
    multipliers = np.frombuffer(bits.to_bytes(3, "little"), dtype=np.uint8)
    encoded = replace(packed, packed_nibbles=nibbles.reshape(packed.packed_nibbles.shape),
                      packed_multipliers=multipliers.reshape(packed.packed_multipliers.shape))
    q, _ = lower.decode_odd_uniform_r4_g16_int8(encoded)
    u, m = np.arange(16), np.arange(1, 9)[:, None]
    expected = m * (2 * u - 15)
    swar = ((u * (2 * m) + (128 - 15 * m)) ^ 0x80).astype(np.uint8).view(np.int8)
    np.testing.assert_array_equal(swar, expected)
    np.testing.assert_array_equal(q.reshape(8, 16), expected)


def test_extreme_finite_values_and_container_ownership(weights):
    gaussian, _ = weights
    sample = gaussian[:4, :576]
    # Rotation of 128 copies of 1e37 must stay finite via FP64 intermediates.
    big_rot = lower.rotate128_np(np.full((1, 128), 1e37, dtype=np.float32))
    assert np.isfinite(big_rot).all()
    for scale, floor_u9, floor_odd in ((1e20, 20.0, 21.5), (1e-25, 20.0, 21.5)):
        scaled = (sample * np.float32(scale)).astype(np.float32)
        u9_p = lower.encode_u9_coarse_lut4_s8(scaled, rotate=False, scale_dtype="float32")
        odd_p = lower.encode_odd_uniform_r4_g16(scaled, rotate=False, scale_dtype="float32")
        assert lower.sqnr_db(scaled, lower.decode_u9_coarse_lut4_s8(u9_p)) >= floor_u9
        assert lower.sqnr_db(scaled, lower.decode_odd_uniform_r4_g16(odd_p)) >= floor_odd
    # Subnormal-to-FP16 underflow for nonzero pieces must fail loudly, not emit zero scales.
    tiny = np.full((1, 576), 1e-25, dtype=np.float32)
    with pytest.raises(ValueError):
        lower.encode_u9_coarse_lut4_s8(tiny, rotate=False, scale_dtype="float16")
    with pytest.raises(ValueError):
        lower.encode_odd_uniform_r4_g16(tiny, rotate=False, scale_dtype="float16")
    # Direct container construction must copy writeable inputs rather than mutating them.
    packed = lower.encode_u9_coarse_lut4_s8(np.ones((1, 128)), piece_width=64, rotate=False)
    assert packed.scale_mode == "p64"
    w_copy = packed.words.copy()
    s_copy = packed.scales.copy()
    rebuilt = lower.U9EncodedPiece(w_copy, s_copy, packed.orig_shape, packed.piece_width,
                                   packed.rotated, packed.scale_mode)
    assert w_copy.flags.writeable and s_copy.flags.writeable
    assert not rebuilt.words.flags.writeable and not rebuilt.scales.flags.writeable
    with pytest.raises(ValueError):
        replace(packed, orig_shape=(1, 256))


@pytest.mark.parametrize("name", [U9, ODD])
@pytest.mark.parametrize("width,dtype", [(576, "float16"), (1728, "float32")])
def test_packed_storage_and_integer_decode(name, width, dtype):
    encode = getattr(lower, "encode_" + name)
    decode = getattr(lower, "decode_" + name)
    decode_int8 = getattr(lower, "decode_" + name + "_int8")
    x = np.random.default_rng(7).standard_normal((2, 1728)).astype(np.float32)
    options = dict(piece_width=width, rotate=False, scale_dtype=dtype)
    packed, again = encode(x, **options), encode(x, **options)
    assert packed.orig_shape == x.shape and packed.piece_width == width and not packed.rotated
    assert packed.scales.dtype == np.dtype(dtype) and packed.scales.shape == (2, 1728 // width)
    with pytest.raises(FrozenInstanceError):
        packed.piece_width = 1
    footprint = dict(piece_width=width, scale_dtype=dtype)
    expected = x.size // 2 + x.size // width * np.dtype(dtype).itemsize
    if name == U9:
        assert isinstance(packed, lower.U9EncodedPiece)
        assert packed.scale_mode == ("row" if width == 1728 else "p576")
        assert packed.words.dtype == np.uint32
        fields = ("words",)
        assert lower.u9_footprint_bytes(x.size, n_rows=2, **footprint) == expected
    else:
        assert isinstance(packed, lower.OddUniformEncodedPiece)
        assert packed.group_size == 16
        assert packed.packed_nibbles.dtype == packed.packed_multipliers.dtype == np.uint8
        fields = ("packed_nibbles", "packed_multipliers")
        expected += (x.size // 16 * 3 + 7) // 8
        assert lower.odd_uniform_footprint_bytes(x.size, **footprint) == expected
    assert packed.nbytes == expected == sum(getattr(packed, f).nbytes for f in (*fields, "scales"))
    assert packed.bits_per_weight == pytest.approx(8 * expected / x.size)
    assert not packed.scales.flags.writeable
    assert packed.scales.tobytes() == again.scales.tobytes()
    for field in fields:
        data = getattr(packed, field)
        assert not data.flags.writeable
        np.testing.assert_array_equal(data, getattr(again, field))
        with pytest.raises(ValueError):
            replace(packed, **{field: data.ravel()[:-1]})
        with pytest.raises(ValueError):
            decode(_forged(packed, **{field: data.ravel()[:-1]}))
    q, scales = decode_int8(packed)
    assert q.dtype == np.int8 and q.shape == x.shape
    assert scales.dtype == np.float32 and scales.shape == packed.scales.shape
    np.testing.assert_allclose(scales, packed.scales, atol=1e-5)
    reference = q * np.repeat(scales.astype(np.float32), width, axis=-1)
    np.testing.assert_allclose(decode(packed), reference, atol=1e-5)
    if name == U9:
        codes = (packed.words.ravel()[:, None] >> (4 * np.arange(8))) & 15
        np.testing.assert_array_equal(q, np.array(lower.U9_LUT4_INT8)[codes].reshape(x.shape))
    for bad in (dict(orig_shape=(2, 1727)), dict(scales=packed.scales[:-1]),
                dict(scales=np.full_like(packed.scales, np.nan))):
        with pytest.raises(ValueError):
            replace(packed, **bad)
        with pytest.raises(ValueError):
            decode(_forged(packed, **bad))


@pytest.mark.parametrize("name", [U9, ODD])
def test_zeros_and_invalid_inputs(name):
    encode = getattr(lower, "encode_" + name)
    decode = getattr(lower, "decode_" + name)
    x = np.zeros((2, 128), dtype=np.float32)
    packed = encode(x, piece_width=128)
    assert not packed.scales.any()
    if name == U9:
        assert not packed.words.any()
    else:
        assert not packed.packed_nibbles.any() and not packed.packed_multipliers.any()
    np.testing.assert_allclose(decode(packed, unrotate=True), x, atol=1e-5)
    for value in (np.inf, np.nan, -np.inf):
        with pytest.raises(ValueError):
            encode(np.full_like(x, value))
    for options in (dict(piece_width=96), dict(piece_width=0), dict(scale_dtype="int8"),
                    dict(alphas=()), dict(alphas=(np.nan,)), dict(alphas=(-1.,))):
        with pytest.raises(ValueError):
            encode(x, **options)
    with pytest.raises(ValueError):
        encode(x[:, :63], rotate=False)
    with pytest.raises(ValueError):
        encode(x[:, :64], rotate=True)


def test_odd_multiplier_padding():
    packed = lower.encode_odd_uniform_r4_g16(np.ones((1, 576)), rotate=False)
    assert packed.packed_multipliers.nbytes == 14  # 36 groups leave four spare bits.
    corrupt = packed.packed_multipliers.copy()
    corrupt.flat[-1] |= 0x80
    with pytest.raises(ValueError):
        replace(packed, packed_multipliers=corrupt)
    with pytest.raises(ValueError):
        lower.decode_odd_uniform_r4_g16(_forged(packed, packed_multipliers=corrupt))


def test_footprint_vs_source_format():
    n = 8_000_000
    assert lower.nvfp4_footprint_bytes(n) == n // 2 + n // 16 + 8
    assert lower.nvfp4_footprint_bytes(n, n_experts=3, outer_fp32_per_expert=1) == n // 2 + n // 16 + 12
    assert lower.u9_footprint_bytes(1152, n_rows=1, piece_width=None, scale_dtype="float16") == 580
    assert lower.u9_footprint_bytes(1152, n_rows=1, piece_width=None, scale_dtype="float16") == (
        lower.encode_u9_coarse_lut4_s8(np.zeros((1, 1152)), rotate=False).nbytes
    )
    assert lower.u9_footprint_bytes(3456, n_rows=2, piece_width=1728, scale_dtype="float32") == 1728 + 8
    reference = lower.nvfp4_footprint_bytes(n) * 8 / n
    assert reference == pytest.approx(4.500008)
    for width, dtype, bits, savings in ((576, "float16", 16, 10.50), (1728, "float32", 32, 10.70)):
        size = lower.u9_footprint_bytes(2 * 1728, n_rows=2, piece_width=width, scale_dtype=dtype)
        bpw = size * 8 / (2 * 1728)
        assert bpw == pytest.approx(4 + bits / width)
        assert 100 * (1 - bpw / reference) == pytest.approx(savings, abs=.01)


def test_invalid_layouts():
    with pytest.raises(ValueError):
        lower.nvfp4_footprint_bytes(17)
    with pytest.raises(ValueError):
        lower.u9_footprint_bytes(576, n_rows=5)
    with pytest.raises(ValueError):
        lower.u9_footprint_bytes(128, n_rows=1, piece_width=2)
    with pytest.raises(ValueError):
        lower.odd_uniform_footprint_bytes(576, group_size=8)
    with pytest.raises(ValueError):
        lower.encode_odd_uniform_r4_g16(np.ones(128), group_size=8)


@pytest.mark.parametrize("name,dtype,tier,lut,k,bpw,ops,gaussian,tail", [
    (U9, "int8_mma", FidelityTier.BOUNDED_METRIC, 16, 128, 4 + 16 / 576,
     3.5, 20.459451502683663, 20.40842964100996),
    (ODD, "int8_mma", FidelityTier.BOUNDED_METRIC, 0, 128, 4 + 3 / 16 + 16 / 576,
     1.5625, 21.842, 21.893),
    (MAP, "int8_mma", FidelityTier.BOUNDED_METRIC, 1296, 16, 4.5, None, None, None),
    (NAX, "bf16_mma", FidelityTier.REAL_EXACT_BOUNDED_FP, 0, 64, 4.5, None, None, None),
])
def test_catalog(name, dtype, tier, lut, k, bpw, ops, gaussian, tail):
    assert set(lower.CODEC_CATALOG) == {U9, ODD, MAP, NAX}
    entry = lower.CODEC_CATALOG[name]
    with pytest.raises(TypeError):
        lower.CODEC_CATALOG[name] = entry
    with pytest.raises(FrozenInstanceError):
        entry.name = "other"
    lossless = name == NAX
    history = {MAP: CALIBRATED, NAX: NVFP4}.get(name, BF16)
    assert entry.name == name and entry.target_family == "expert"
    assert entry.requires_prior_codec == history.prior_codec
    assert entry.payload_bits_per_weight == 4 and entry.int_ops_per_weight == ops
    assert (entry.receipt_gaussian_sqnr_db, entry.receipt_heavy_tail_sqnr_db) == (gaussian, tail)
    pack = dsl.PiecePack((name,), bpw, lut_bytes=lut, is_lossless_repack=lossless,
                         tile_m_min=16, tile_k_multiple=k, max_kl_mbpb=0 if lossless else .25)
    assert entry.to_lowering(history) == dsl.ExecutionCodecLowering(name, "expert", pack, history, dtype, tier)
    with pytest.raises(VerificationError):
        lower.build_provenance_guarded_overlay(None, name, history)
    with pytest.raises(VerificationError):
        lower.build_provenance_guarded_overlay(None, name, BF16 if history != BF16 else NVFP4, allow_model_free=True)


def test_map_table_size_from_legal_scale_pairs():
    # Enumerate every E4M3 scale pair with a positive denominator and all E2M1 signs.
    codes = np.arange(127)
    scales = np.where(codes < 8, codes / 512, (1 + codes % 8 / 8) * 2. ** (codes // 8 - 7))
    d, g = np.tril_indices(len(scales))
    ratios = scales[g[1:]] / scales[d[1:]]
    magnitudes = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
    table = np.rint(127 * ratios[:, None] * magnitudes / 6).astype(np.uint8)
    assert table.shape == (8127, 8) and table.size * 2 == 130032
    rows = np.unique(table, axis=0)
    assert rows.shape == (162, 8)
    assert lower.CODEC_CATALOG[MAP].piece_pack.lut_bytes == rows.nbytes == 1296


@pytest.fixture(scope="module", params=["routed", "qwen"])
def bf16_model(request):
    if request.param == "routed":
        return routed_block()
    return qwen4_35b_a3b(Qwen4Config.tiny())


@pytest.fixture(scope="module")
def quantized():
    return stencil_block(max_len=128, max_verify_m=4)


@pytest.mark.parametrize("name", [U9, ODD])
def test_first_quantization_requires_budget(bf16_model, name):
    build = lower.build_provenance_guarded_overlay
    assert lower.model_moe_weight_codecs(bf16_model) == {"bf16"}
    overlay = build(bf16_model, name, BF16)
    assert overlay.precision == GATED and overlay.visit_bindings == ()
    verify(overlay, model=bf16_model)
    (choice,) = overlay.codec_lowerings
    assert choice.provenance == BF16 and choice.exactness_tier is FidelityTier.BOUNDED_METRIC
    assert 0 < choice.piece_pack.max_kl_mbpb <= GATED.max_kl_mbpb
    for policy in (EXACT, dsl.PrecisionContract("opt_in_quality_gated")):
        with pytest.raises(VerificationError):
            build(bf16_model, name, BF16, precision=policy)
    with pytest.raises(VerificationError):
        build(bf16_model, name, BF16, precision=GATED, max_lossy_kl_mbpb=choice.piece_pack.max_kl_mbpb / 2)


@pytest.mark.parametrize("name", [MAP, NAX])
def test_nvfp4_repack_requires_nvfp4_weights(bf16_model, name):
    with pytest.raises(VerificationError):
        lower.build_provenance_guarded_overlay(bf16_model, name, CALIBRATED if name == MAP else NVFP4,
                                               precision=GATED)


@pytest.mark.parametrize("name", [U9, ODD])
def test_double_quantization_and_catalog_origin_guard(quantized, name):
    build = lower.build_provenance_guarded_overlay
    assert lower.model_moe_weight_codecs(quantized) == {"nvfp4"}
    choice = lower.CODEC_CATALOG[name].to_lowering(CALIBRATED)
    overlay = dsl.DeploymentOverlay(codec_lowerings=(choice,), precision=GATED)
    verify(overlay, model=quantized)
    assert choice.provenance == CALIBRATED
    for history in (NVFP4, replace(CALIBRATED, allow_lossy_repack=False),
                    replace(CALIBRATED, calibration_digest="")):
        with pytest.raises(VerificationError):
            build(quantized, name, history, precision=GATED)
        with pytest.raises(VerificationError):
            verify(replace(overlay, codec_lowerings=(replace(choice, provenance=history),)), model=quantized)
    with pytest.raises(VerificationError):
        build(quantized, name, BF16, precision=GATED)
    with pytest.raises(VerificationError):
        build(quantized, name, CALIBRATED, precision=GATED)


def test_exact_precision(quantized):
    build = lower.build_provenance_guarded_overlay
    for history, precision in ((NVFP4, GATED), (CALIBRATED, EXACT)):
        with pytest.raises(VerificationError):
            build(quantized, MAP, history, precision=precision)
    verify(build(quantized, MAP, CALIBRATED), model=quantized)
    overlay = build(quantized, NAX, NVFP4)
    assert overlay.precision.inherit_model_codecs
    verify(overlay, model=quantized)
    with pytest.raises(VerificationError):
        build(quantized, NAX, NVFP4, precision=EXACT)


@pytest.mark.parametrize("name,history", [(U9, BF16), (ODD, BF16), (MAP, CALIBRATED), (NAX, NVFP4)])
def test_draft_has_no_eligible_experts(name, history):
    draft = shortlist_decoder(tiny=True, max_len=128, max_verify_m=4)
    assert not lower.model_moe_weight_codecs(draft)
    with pytest.raises(VerificationError):
        lower.build_provenance_guarded_overlay(draft, name, history)


@pytest.mark.parametrize("name", [MAP, NAX])
def test_mixed_model_visits_and_prefix_binding(name):
    model = stencil_block(shared=True, mixed=True)
    first, last = (0, 3), (3, 4)
    assert lower.model_moe_weight_codecs(model) == {"nvfp4", "mxfp8"}
    assert lower.model_moe_weight_codecs(model, visit_span=first) == {"nvfp4"}
    assert lower.model_moe_weight_codecs(model, visit_span=last) == {"mxfp8"}
    build = lower.build_provenance_guarded_overlay
    history = CALIBRATED if name == MAP else NVFP4
    verify(build(model, name, history), model=model)
    overlay = build(model, name, history, visit_span=first,
                    prefix_class="private_stream", role="early")
    verify(overlay, model=model)
    (binding,) = overlay.visit_bindings
    assert binding.visit_span == first and binding.lowering_id == overlay.codec_lowerings[0].lowering_id
    assert binding.prefix_class == "private_stream" and binding.role == "early"
    for span in (last, (2, 4), (0, 5), (True, 1), (0, 0)):
        with pytest.raises(VerificationError):
            build(model, name, history, visit_span=span)
    with pytest.raises(VerificationError):
        build(model, name, history, prefix_class="private_stream")
    with pytest.raises(VerificationError):
        build(model, name, history, role="early")


def test_provenance_history_aliases_and_deserialized_ops(quantized):
    build = lower.build_provenance_guarded_overlay
    bf16 = routed_block()
    # Inconsistent origin_dtype / repack_chain must be rejected.
    with pytest.raises(VerificationError):
        build(bf16, U9, replace(BF16, repack_chain=("nvfp4_e2m1_e4m3",)))
    with pytest.raises(VerificationError):
        build(quantized, MAP, replace(CALIBRATED, origin_dtype="invalid"))
    # NVFP4 origin_dtype is accepted alongside BF16 origin_dtype for NVFP4 repacks.
    verify(build(quantized, MAP, replace(CALIBRATED, origin_dtype="nvfp4_e2m1_e4m3")),
           model=quantized)
    # Deserialized string op kind must not slip past GroupedMoE weight inspection.
    bad_visits = tuple(
        replace(v, ops=tuple(replace(op, op="GroupedMoE") if op.op.name == "GroupedMoE" else op
                             for op in v.ops))
        for v in quantized.visits
    )
    with pytest.raises(VerificationError):
        lower.model_moe_weight_codecs(replace(quantized, visits=bad_visits))
    # Contradictory op.attrs codec vs storage codec must fail.
    bad_attr_visits = tuple(
        replace(v, ops=tuple(
            replace(op, attrs=tuple((k, "bf16" if k == "codec" else v) for k, v in op.attrs))
            if op.op.name == "GroupedMoE" else op for op in v.ops
        ))
        for v in quantized.visits
    )
    with pytest.raises(VerificationError):
        lower.model_moe_weight_codecs(replace(quantized, visits=bad_attr_visits))
    # A BF16 label tied_to or alias_group-linked to NVFP4 storage must fail.
    target_pack = next(p for p in bf16.weight_packs if any(w.name.endswith("gate_up") for w in p.weights))
    first_moe_w = next(w for w in target_pack.weights if w.name.endswith("gate_up"))
    hidden_nvfp4 = replace(first_moe_w, name="hidden.nvfp4", codec="nvfp4", alias_group="")
    tied_w = replace(first_moe_w, tied_to="hidden.nvfp4")
    tied_pack = replace(target_pack, weights=tuple(
        tied_w if w.name == first_moe_w.name else w for w in target_pack.weights
    ) + (hidden_nvfp4,))
    tied_model = replace(bf16, weight_packs=tuple(
        tied_pack if p.pack_id == target_pack.pack_id else p for p in bf16.weight_packs
    ))
    with pytest.raises(VerificationError):
        build(tied_model, U9, BF16)
    aliased_a = replace(first_moe_w, alias_group="shared_moe_bank")
    aliased_b = replace(hidden_nvfp4, alias_group="shared_moe_bank")
    alias_pack = replace(target_pack, weights=tuple(
        aliased_a if w.name == first_moe_w.name else w for w in target_pack.weights
    ) + (aliased_b,))
    alias_model = replace(bf16, weight_packs=tuple(
        alias_pack if p.pack_id == target_pack.pack_id else p for p in bf16.weight_packs
    ))
    with pytest.raises(VerificationError):
        build(alias_model, U9, BF16)
