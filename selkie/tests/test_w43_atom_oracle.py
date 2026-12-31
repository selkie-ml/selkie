"""Ordered FP32 oracle and metadata regressions for Wave 43."""
import numpy as np
import pytest

from selkie.lower.atom_repack import build_atom_spec, pack_atom, unpack_atom
from selkie.lower.contraction_ir import (
    CodecPackLayout, ContractionFamily, ContractionSchedule, ContractionSpec, FP8Format,
    REPACK_EXACT_CONTRACT, bitwise_equal_f32, decode_e4m3, decode_weights,
    family_numeric_contract, is_repack_exact, ordered_f32_ulp_diff, reference_contract,
)
from selkie.tests.test_w43_atom_repack import ATOMS, TAILS, TPU, logical_data


@pytest.mark.parametrize("dtype", [None, "bf16", "f32", "f16"])
@pytest.mark.parametrize("codec", ["q4_g64", "awq_u4"])
def test_metadata_bits(codec, dtype):
    layout = CodecPackLayout(codec, scale_dtype=dtype)
    assert layout.scale_dtype == (dtype or "f32")
    one = np.uint16(0x3c00 if dtype == "f16" else 0x3f80)
    zero = np.uint16(0)
    codes = np.array([0x11], "u1")
    assert bitwise_equal_f32(decode_weights(layout, codes, one, zero), [1., 1.])
    negzero = np.uint16(0x8000)
    bias = negzero if codec == "q4_g64" else zero
    assert bitwise_equal_f32(decode_weights(layout, codes, negzero, bias), [-0., -0.])
    if codec == "q4_g64":
        assert bitwise_equal_f32(decode_weights(layout, codes, zero, one), [1., 1.])
    if dtype == "bf16":
        with pytest.raises(ValueError, match="bf16"):
            decode_weights(layout, codes, np.float16(1), zero)
    if dtype == "f16":
        with pytest.raises(ValueError, match="f16"):
            decode_weights(layout, codes, np.float32(1), zero)


def test_metadata_override():
    layout = CodecPackLayout("q4_g64")
    args = (layout, np.array([0x11], "u1"), np.uint16(0x3c00), np.uint16(0))
    assert bitwise_equal_f32(decode_weights(*args, meta_dtype="f16"), [1., 1.])
    assert bitwise_equal_f32(decode_weights(*args, meta_dtype="bf16"), [2**-7, 2**-7])
    for scale in (1, 1., np.float16(1), np.float32(1), np.float64(1)):
        assert bitwise_equal_f32(decode_weights(layout, args[1], scale, 0), [1., 1.])


def test_fnuz_scale_sign_and_nan():
    values = decode_e4m3(np.array([0x80, 0x7f, 0xff], "u1"), FP8Format.E4M3FNUZ)
    assert np.isnan(values[0]) and tuple(values[1:]) == (240., -240.)
    layout = CodecPackLayout("nvfp4", fp8_format="e4m3fnuz")
    codes = np.array([0x22], "u1")
    assert bitwise_equal_f32(decode_weights(layout, codes, 127), [240., 240.])
    for byte in range(128, 256):
        with pytest.raises(ValueError, match="scale"):
            decode_weights(layout, codes, byte)


def _ordered(x, data):
    """Direct logical nibble decode, FP32 butterfly and zero-padded binary tree."""
    def expand(a):
        if a.dtype == np.uint16:
            a = (a.astype("u4") << 16).view("f4")
        return a.astype("f4").repeat(64, axis=-1)

    codes, scale, *bias = data
    q = np.stack([(codes >> (4*i)) & 15 for i in range(8)], -1).reshape(len(codes), -1)
    w = q.astype("f4") * expand(scale)
    if bias:
        w += expand(bias[0])
    p = (x[:, None, :] * w[None, :, :]).reshape(len(x), len(w), -1, 8, 4)
    lanes = (p[..., 0] + p[..., 1]) + (p[..., 2] + p[..., 3])
    for mask in (4, 2, 1):
        lanes = lanes[..., :mask] + lanes[..., mask:]
    leaves = lanes[..., 0]
    while leaves.shape[-1] > 1:
        if leaves.shape[-1] % 2:
            leaves = np.pad(leaves, ((0, 0), (0, 0), (0, 1)))
        leaves = leaves[..., ::2] + leaves[..., 1::2]
    return leaves[..., 0]


@pytest.mark.parametrize("atom,n,k,options", [
    *((atom, 128, 256, options) for atom, options in ATOMS), *TAILS,
    (TPU, 129, 192, dict(role="down", bn=128, bk=128, mode="scale_only")),
])
def test_zero_ulp_ordered_contraction(atom, n, k, options):
    spec = build_atom_spec(atom, n, k, **options)
    data = logical_data(spec)
    x = np.random.default_rng(4302).standard_normal((3, k), dtype="f4")
    expected = _ordered(x, data)
    decoded = decode_weights(spec.codec, *unpack_atom(spec, pack_atom(spec, data)))
    contract = ContractionSpec(len(x), n, k, spec.codec, lhs_dtype="f32")
    for split in (1, 2, 4, 8):
        schedule = ContractionSchedule("REG_VEC", 2, 32, 64, split, 1)
        actual, _ = reference_contract(contract, x, decoded, schedule=schedule)
        assert bitwise_equal_f32(actual, expected)
        assert ordered_f32_ulp_diff(actual, expected) == 0


def test_numeric_contracts_and_geometry():
    assert is_repack_exact(REPACK_EXACT_CONTRACT)
    assert REPACK_EXACT_CONTRACT == family_numeric_contract("REG_VEC")
    rounded = family_numeric_contract("MMA_MFMA", compute_dtype="bf16", allow_fast_math=True,
                                      require_strict_order=False, ulp_limit=4)
    assert not is_repack_exact(rounded) and rounded.compute_dtype == "bf16"
    with pytest.raises(ValueError, match="firewall"):
        ContractionSpec(1, 1, 64, CodecPackLayout("q4_g64"), numeric=rounded)
    for family in ContractionFamily:
        for tolerance in (dict(ulp_limit=1), dict(atol=1e-6), dict(rtol=1e-5)):
            assert not is_repack_exact(family_numeric_contract(family, **tolerance))
        for bm in (32, 64, 128):
            for bk in (128, 256, 512, 1024):
                s = ContractionSchedule(family, bm, 128, bk, 4, 1)
                assert (s.bm, s.bk) == (bm, bk)
    with pytest.raises(ValueError):
        family_numeric_contract("unknown")
    with pytest.raises(ValueError):
        family_numeric_contract("MMA_MFMA", ulp_limit=-1)
