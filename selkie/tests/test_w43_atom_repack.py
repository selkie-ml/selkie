"""Independent CPU physical formulas and inverse checks for Wave 43."""
from dataclasses import asdict, replace
from hashlib import sha256
import json

import numpy as np
import pytest

from selkie.algebra.layout import (
    ComposedLayout, Layout, LayoutView, PlaneLayout, ScaleLayout, Shape, Stride, Swizzle,
    dequant_mma_ref,
)
from selkie.lower.atom_repack import (
    ATOM_REGISTRY, atom_digest, build_atom_spec, derive_bit_field_transfer, pack_atom,
    repack_into, unpack_atom, unpack_into, validate_atom_spec, validate_metadata_conversion,
    validate_pad_fill_finite_zero,
)


GFX, COL, LANE, APPLE, TPU = (
    "gfx942_mfma16", "sm89_lop3_col4", "sm103_mma_lane", "apple_simdgroup_u4",
    "tpu_8x128_panel")
ATOMS = [(GFX, {}), (COL, {}), (LANE, {}), (LANE, dict(source_abi="expert")),
         (APPLE, {}), (TPU, dict(bn=256, bk=256))]
TAILS = [(TPU, 131, 192, dict(bn=128, bk=128)),
         (TPU, 192, 192, dict(bn=256, bk=256, halves=2)),
         (TPU, 1024, 1024, dict(bn=1024, bk=1024)),
         (APPLE, 65, 192, {})]


def logical_data(spec, pattern="random"):
    rng = np.random.default_rng(4301)
    e, n, k = spec.logical_enk
    prefix = (e, n) if e > 1 else (n,)
    i, j = np.ogrid[:n, :k]
    if pattern == "extremes":
        q = np.array([0, 15, 15, 0, 8, 7, 7, 8, 1, 14, 0, 0, 15, 15, 8, 0], "u1")[(i + j) % 16]
    elif pattern == "ids":
        q = ((i * 7 + i // 16 + j * 3 + j // 16 + j // 256) % 16).astype("u1")
    else:
        q = rng.integers(0, 16, (*prefix, k), dtype="u1")
    codes = (q[..., ::2] | (q[..., 1::2] << 4)).view("u4")

    def aux():
        x = rng.standard_normal((*prefix, k // 64), dtype="f4")
        x.flat[0] = -0.
        if spec.codec.scale_dtype == "bf16":
            return (x.view("u4") >> 16).astype("u2")
        return x.astype("f2" if spec.codec.scale_dtype == "f16" else "f4")

    return (codes, aux(), aux()) if spec.codec.zero_mode == "offset" else (codes, aux())


def _bytes(*planes):
    return np.concatenate([np.ascontiguousarray(x).view("u1").ravel() for x in planes])


def _reference(atom, inputs, *, source_abi="row_major", bn=256, bk=256, halves=1, **kwargs):
    """Compute hardware bytes without using any layout or transfer descriptors."""
    codes, scale, bias = inputs
    if atom == APPLE:
        return _bytes(*inputs)
    n, g = scale.shape
    pair = scale.view("u2").astype("u4") | (bias.view("u2").astype("u4") << 16)
    if atom == GFX:
        lanes = np.zeros((n // 16, g, 64, 2), "u4")
        for t in range(4):
            for sl in range(4):
                w = codes[:, 2*t + sl//2::8] >> (16 * (sl % 2))
                for j in range(4):
                    shift = 16 * (j % 2) + 8 * (t % 2) + 4 * (j // 2)
                    val = ((w >> (4*j)) & 15) << shift
                    lanes[:, :, 16*sl:16*sl+16, t//2] |= val.reshape(-1, 16, g).swapaxes(1, 2)
        pairs = pair.reshape(-1, 16, g).swapaxes(1, 2)
        return _bytes(np.concatenate((lanes.reshape(-1, 128), pairs.reshape(-1, 16)), axis=1))
    if atom == COL:
        return _bytes(*(x.reshape(-1, 4, x.shape[-1]).swapaxes(1, 2) for x in (codes, pair)))
    if atom == LANE and source_abi == "row_major":
        return _bytes(codes.reshape(-1, 2, 8, g, 2, 4).transpose(0, 3, 2, 5, 4, 1),
                      pair.reshape(-1, 2, 8, g).transpose(0, 3, 2, 1))
    if atom == LANE:
        wire = _expert_source(inputs)
        i = np.arange(64)
        raw = wire[0].reshape(-1, 64, 16)[:, i ^ (i >> 3)].copy()
        lanes = raw.reshape(n//8, 8, g//4, 2, 2, 8, 4).transpose(0, 2, 3, 1, 6, 4, 5)
        pairs = np.stack(wire[1:], -1).reshape(n//128, g//4, 32, 4, 4, 2)
        pairs = pairs.transpose(0, 3, 2, 1, 4, 5).reshape(n//8, 8, g//4, 4, 2)
        return _bytes(lanes, pairs.transpose(0, 2, 3, 1, 4))
    assert atom == TPU
    nt, kt = (n + bn - 1) // bn, (64*g + bk - 1) // bk
    rows = bk // 8 + ((bk // 64 + 7) // 8) * 8
    panels = np.zeros((nt, kt, rows, bn), "u4")
    row = np.arange(n)
    if halves == 2:
        row[n//2:] += (bn - n) // 2
    for group in range(g):
        tile, local = divmod(group, bk // 64)
        panels[row // bn, tile, bk//8 + local, row % bn] = pair[:, group]
        for r in range(8):
            word = np.zeros(n, "u4")
            for s in range(8):
                word |= ((codes[:, 8*group + s] >> (4*r)) & 15) << (4*s)
            panels[row // bn, tile, 8*local + r, row % bn] = word
    return _bytes(panels)


def _expert_source(inputs):
    codes, *meta = inputs
    n, g = meta[0].shape
    i = np.arange(1024)
    raw = codes.view("u1").reshape(-1, 1024)[:, i ^ ((i >> 3) & 112)]
    return (raw.reshape(n, -1).copy(),
            *(x.reshape(n//128, 4, 32, g//4, 4).transpose(0, 3, 2, 1, 4).reshape(n, g).copy()
              for x in meta))


def _check(spec, inputs):
    validate_atom_spec(spec)
    packed = pack_atom(spec, inputs)
    back = unpack_atom(spec, packed)
    assert all(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
               for x, y in zip(inputs, back, strict=True))
    second = pack_atom(spec, back)
    assert all(np.array_equal(v, second[key]) for key, v in packed.items())
    return packed


@pytest.mark.parametrize("atom,options", ATOMS)
@pytest.mark.parametrize("n,k,pattern", [(128, 256, "extremes"), (256, 512, "ids"),
                                         (128, 768, "random"), (128, 256, "random")])
def test_stage_one_bytes(atom, options, n, k, pattern):
    spec = build_atom_spec(atom, n, k, **options)
    data = logical_data(spec, pattern)
    packed = _check(spec, data)
    assert np.array_equal(_bytes(*packed.values()), _reference(atom, data, **options))


@pytest.mark.parametrize("atom,n,k,options", TAILS + [
    (TPU, 131, 320, dict(bn=128, bk=128, role="down")),
    (TPU, 2, 64, dict(bn=128, bk=128, halves=2)),
    (GFX, 16, 64, {}), (COL, 4, 64, {}), (APPLE, 1, 64, dict(meta_dtype="f32")),
    (APPLE, 65, 192, dict(meta_dtype="f16"))])
def test_tails(atom, n, k, options):
    spec = build_atom_spec(atom, n, k, **options)
    data = logical_data(spec, "ids")
    packed = _check(spec, data)
    assert np.array_equal(_bytes(*packed.values()), _reference(atom, data, **options))
    if atom == APPLE:
        assert all(np.shares_memory(x, y) for x, y in zip(data, packed.values()))
    if options.get("halves") == 2:
        assert [r.role for r in spec.records] == ["gate", "up"]
        assert spec.records[1].dst_origin == (options["bn"] // 2, 0)


@pytest.mark.parametrize("atom,options", ATOMS + [
    (TPU, dict(bn=256, bk=128, halves=2)), (TPU, dict(bn=128, bk=128, role="down"))])
@pytest.mark.parametrize("mode", ["offset", "scale_only"])
def test_experts_and_preallocated(atom, options, mode):
    spec = build_atom_spec(atom, 128, 512, e=2, mode=mode, **options)
    data = logical_data(spec)
    packed = _check(spec, data)
    destination = {key: np.full(size, 255, "u1") for key, size in spec.storage_sizes}
    repack_into(spec, dict(zip(("codes", "scale", "bias"), data)), destination)
    assert all(np.array_equal(v, destination[k]) for k, v in packed.items())
    out = tuple(np.empty_like(x) for x in data)
    unpack_into(spec, destination, out)
    assert np.array_equal(_bytes(*data), _bytes(*out))
    if mode == "offset":
        for i in range(2):
            actual = _bytes(*(v.reshape(2, -1)[i] for v in packed.values()))
            assert np.array_equal(actual, _reference(atom, tuple(x[i] for x in data), **options))


def test_expert_source_xor():
    sw = Swizzle.from_cute(3, 4, 3)
    for i in range(1024):
        assert sw(8*i) == 8 * (i ^ ((i >> 3) & 112))
        assert sw(sw(8*i)) == 8*i
    spec = build_atom_spec(LANE, 256, 512, source_abi="expert")
    assert isinstance(spec.records[0].src_code.view.mapping, ComposedLayout)
    data = logical_data(spec)
    wire = _expert_source(data)
    packed = pack_atom(spec, wire)
    assert np.array_equal(_bytes(*packed.values()), _reference(LANE, data, source_abi="expert"))
    out = tuple(np.empty_like(x) for x in wire)
    unpack_into(spec, packed, out)
    assert np.array_equal(_bytes(*out), _bytes(*wire))


def test_down_concat_per_expert():
    options = dict(e=2, bn=256, bk=128)
    gu = build_atom_spec(TPU, 192, 192, halves=2, **options)
    down = build_atom_spec(TPU, 131, 64, role="down", **options)
    split = dict(gu.storage_sizes)["packed"] // 2
    arena = np.full((2, split + dict(down.storage_sizes)["packed"] // 2), 255, "u1")
    for spec, span in ((gu, arena[:, :split]), (down, arena[:, split:])):
        repack_into(spec, logical_data(spec), {"packed": span})
    for spec, span in ((gu, arena[:, :split]), (down, arena[:, split:])):
        data = logical_data(spec)
        assert np.array_equal(_bytes(*unpack_atom(spec, {"packed": span})), _bytes(*data))
        for i in range(2):
            expected = _reference(TPU, tuple(x[i] for x in data), **options,
                                  halves=spec.records[0].halves)
            assert np.array_equal(span[i], expected)


def test_invalid_images():
    spec = build_atom_spec(TPU, 192, 192, bn=256, bk=128, halves=2)
    p, q, *rest = spec.planes
    a, b = spec.records
    for changes in [dict(planes=(p, replace(q, mapping=p.mapping), *rest)),
                    dict(planes=(p, *spec.planes)), dict(records=(a, a)),
                    dict(records=(a, replace(b, dst_code=a.dst_code))),
                    dict(records=(a, replace(b, dst_meta=a.dst_meta))),
                    dict(records=(replace(a, pad_fill_byte=1), b)),
                    dict(planes=(replace(p, pad_bits=1), q, *rest)),
                    dict(buffers=(replace(spec.buffers[0], storage_bits=1),))]:
        with pytest.raises(ValueError):
            replace(spec, **changes)
    for atom, n, k, options in [
        (TPU, 3, 192, dict(halves=2)), (TPU, 256, 128, dict(halves=2, bn=128)),
        (TPU, 128, 64, dict(bk=64)), (TPU, 128, 64, dict(bn=True)), (GFX, 15, 64, {}),
        (COL, 6, 64, {}), (LANE, 128, 128, dict(source_abi="expert")),
        (APPLE, True, 64, {}), (APPLE, 2, 65, {}), (APPLE, 1, 64, dict(e=False))]:
        with pytest.raises(ValueError):
            build_atom_spec(atom, n, k, **options)


def test_pad_complement():
    spec = build_atom_spec(TPU, 131, 192, bn=128, bk=128)
    packed = pack_atom(spec, logical_data(spec))
    words = packed["packed"].view("u4").reshape(2, 2, 24, 128)
    for idx in [(0, 0, 18, 0), (0, 1, 8, 0), (1, 0, 0, 3), (1, 1, 17, 0), (1, 1, 23, 127)]:
        for bit in (0, 7, 15, 31):
            words[idx] ^= 1 << bit
            with pytest.raises(ValueError, match="pad"):
                unpack_atom(spec, packed)
            words[idx] ^= 1 << bit
    spec = build_atom_spec(GFX, 16, 64, mode="scale_only")
    packed = pack_atom(spec, logical_data(spec))
    packed["packed"][-1] = 128
    with pytest.raises(ValueError, match="pad"):
        unpack_atom(spec, packed)


def test_independent_physical_inverse():
    spec = build_atom_spec(TPU, 192, 192, bn=256, bk=128, halves=2)
    data = logical_data(spec)
    buf = _reference(TPU, data, bn=256, bk=128, halves=2)
    words = buf.view("u4").reshape(2, 24, 256)
    words[1, 2, 128] ^= 0x80000001
    back = unpack_atom(spec, {"packed": buf})
    assert np.array_equal(pack_atom(spec, back)["packed"], buf)
    assert not np.array_equal(back[0], data[0])
    for column in (96, 127, 224, 255):
        words[0, 16, column] = 0x80000000
        with pytest.raises(ValueError, match="pad"):
            unpack_atom(spec, {"packed": buf})
        words[0, 16, column] = 0


def test_finite_padding_and_metadata():
    validate_pad_fill_finite_zero("mxfp8", "e8m0", 0)
    assert np.isfinite(2.**-127) and 0 * 2.**-127 == 0
    for codec, dtype in [("mxfp8", "e8m0"), ("nvfp4", "e4m3fn"), ("q4_g64", "bf16")]:
        for fill in (1, 128, 255, False):
            with pytest.raises(ValueError):
                validate_pad_fill_finite_zero(codec, dtype, fill)
    for dtype, bad in [("f16", np.inf), ("bf16", 0x7fc0), ("f32", np.nan)]:
        spec = build_atom_spec(APPLE, 2, 64, meta_dtype=dtype)
        data = logical_data(spec)
        packed = pack_atom(spec, data)
        data[-1][0, 0] = bad
        with pytest.raises(ValueError, match="finite"):
            pack_atom(spec, data)
        with pytest.raises(ValueError, match="finite"):
            unpack_atom(spec, packed)


@pytest.mark.parametrize("src,dst,lossy,exact", [
    ("f32", "f16", np.float32(1.0001), np.float32(-0.)),
    ("f32", "bf16", np.float32(1.0001), np.float32(1.)),
    ("f16", "bf16", np.float16(1.001), np.float16(-1.)),
    ("bf16", "f16", np.uint16(0x3300), np.uint16(0x3f80))])
def test_conversion(src, dst, lossy, exact):
    for values in (None, lossy):
        with pytest.raises(ValueError):
            validate_metadata_conversion(src, dst, "exact", values)
    validate_metadata_conversion(src, dst, "exact", exact)
    validate_metadata_conversion(src, dst, "explicit_round", lossy)
    validate_metadata_conversion(src, src, "exact", lossy)


def test_pack_narrowing_and_alias_checks():
    spec = build_atom_spec(COL, 4, 64, meta_dtype="f32")
    data = logical_data(spec)
    with pytest.raises(ValueError, match="lossy"):
        pack_atom(spec, data)
    rounded = replace(spec, conversion="explicit_round")
    back = unpack_atom(rounded, pack_atom(rounded, data))
    assert np.array_equal(back[1], data[1].astype("f2").astype("f4"))
    exact = (data[0], *(x.astype("f2").astype("f4") for x in data[1:]))
    packed = _check(spec, exact)
    with pytest.raises(ValueError):
        repack_into(spec, exact, dict(packed, codes=packed["codes"][:-1]))
    alias = dict(packed, codes=data[0].view("u1"))
    with pytest.raises(ValueError, match="alias"):
        repack_into(spec, exact, alias)
    with pytest.raises(ValueError, match="alias"):
        unpack_into(spec, alias, exact)


def _field(name, dtype, count, step=1, offset=0):
    bits = dict(f16=16, bf16=16, f32=32, u8=8, e8m0=8)[dtype]
    layout = Layout(Shape((count,)), Stride((step,)), offset, bits)
    return PlaneLayout(name, dtype, LayoutView(layout.shape, layout, count * 2 * bits))


@pytest.mark.parametrize("rows", [16, 4096])
@pytest.mark.parametrize("dtype,bits", [("f16", 16), ("bf16", 16), ("f32", 32)])
def test_logical_projection(rows, dtype, bits):
    data = Layout(Shape((rows, 128)), Stride((1, rows)), unit_bits=4)
    scale = _field("pair", dtype, rows * 2, 2)
    bias = _field("pair", dtype, rows * 2, 2, 1)
    layout = ScaleLayout((1, 64), data, bits, "q4_g64", scale=scale, bias=bias, mode="offset")
    assert scale.to_dict()["dtype"] == dtype and scale.is_injective()
    for i in (0, 1, 63, 64, 127, 128, 129, data.size - 1):
        assert layout.bit_offset(i) == layout.plane_bit_offset(i, "scale") == (i//64)*2*bits
        assert layout.plane_bit_offset(i, "bias") == ((i//64)*2+1)*bits
    for update in [dict(bias=scale), dict(bias=None), dict(mode="scale_only"),
                   dict(scale=_field("a", dtype, 2)), dict(bias=_field("b", dtype, rows * 2, 0))]:
        with pytest.raises(ValueError):
            replace(layout, **update)
    if dtype == "f16":
        with pytest.raises(ValueError):
            replace(layout, bias=replace(bias, dtype="bf16"))
    with pytest.raises(ValueError):
        replace(scale, dtype="e8m0")


@pytest.mark.parametrize("codec,dtype,g,bits", [("nvfp4", "u8", 16, 4), ("mxfp8", "e8m0", 32, 8)])
def test_interleaved_block(codec, dtype, g, bits):
    data = Layout(Shape((5, 2*g)), Stride((2, 11)), unit_bits=bits)
    with pytest.raises(ValueError):
        ScaleLayout((1, g), data, 8, codec)
    for mode in ("scale_only", "block"):
        layout = ScaleLayout((1, g), data, 8, codec, scale=_field("s", dtype, 10), mode=mode)
        assert layout.bit_offset(2*g + 1) == 16
        for role in ("bias", "other"):
            with pytest.raises(ValueError):
                layout.plane_bit_offset(0, role)


def test_block_oracle_gathers_typed_scale_plane():
    layout = ScaleLayout((1, 32), Layout(Shape((2, 64)), Stride((1, 2))), 8, "mxfp8",
                         scale=_field("s", "e8m0", 4, 2, 1))
    scales = np.array([255, 127, 255, 128, 255, 129, 255, 130], "u1")
    codes = np.full((2, 64), 0x38, "u1")
    out = dequant_mma_ref(np.ones((1, 64)), codes, "mxfp8", scales, layout=layout)
    assert np.array_equal(out, [[96., 384.]])


def test_digest_and_transfers():
    assert set(ATOM_REGISTRY) == {GFX, COL, LANE, APPLE, TPU}
    spec = build_atom_spec(TPU, 131, 192, bn=128, bk=128)
    data = dict(reversed(list(asdict(spec).items())))
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert atom_digest(spec) == spec.layout_digest == sha256(encoded.encode()).hexdigest()
    assert atom_digest(spec) == atom_digest(build_atom_spec(TPU, 131, 192, bn=128, bk=128))
    for other in (replace(spec, schema_version=2), replace(spec, packer_version=2),
                  replace(spec, buffers=(replace(spec.buffers[0], align_bytes=32),)),
                  replace(spec, conversion="explicit_round"), build_atom_spec(TPU, 131, 192)):
        assert atom_digest(spec) != atom_digest(other)
    layout = Layout(Shape((3, 8)), Stride((8, 1)), unit_bits=4)
    tr = derive_bit_field_transfer(layout)
    assert tr.outer_words.unit_bits == tr.micro_bits == 32
    assert tr.word_shifts == tr.dst_word_shifts == tuple(range(0, 32, 4))
    for layout in (spec.records[0].dst_code.view.mapping,
                   Layout(Shape((4, 2)), Stride((1, 4)), unit_bits=4),
                   Layout(Shape((3, 7)), Stride((7, 1)), unit_bits=4)):
        tr = derive_bit_field_transfer(layout)
        offsets = [base + shift for base in tr.outer_words.bit_offsets() for shift in tr.dst_word_shifts]
        assert tuple(offsets) == layout.bit_offsets()
