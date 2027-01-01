"""Wave 61A CPU wire-format oracles, admission proofs and streaming limits."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

from selkie import repack_cache as cache
from selkie import weight_bundle as wb
from selkie import weight_stream
from selkie.pack import (BufferedStreamingArena, pack_affine_f32_meta, pack_asym_int_u4_meta,
                         prove_exact_affine_f16_bias, unpack_asym_int_u4_meta, unpack_q4_g64)
from selkie.weight_bundle import (PackedPlanes, QuantSchemeSpec as Scheme, RepackRoute as Route,
                                  TargetSlotSpec as Slot, WeightBundle, decode_packed)


F32, BF16 = Scheme("f32", 32), Scheme("bf16", 16)
OPTIONS = dict(arch_atom_id="cpu", codec="q4_g64", atom_digest="a"*64)
DTYPES = {"f": "F32", "e": "F16", "H": "BF16", "I": "U32", "i": "I32", "B": "U8"}


def checkpoint(path, fields, types=None):
    header, payload = {}, bytearray()
    for key, a in fields.items():
        dtype = (types or {}).get(key, DTYPES[a.dtype.char])
        header[key] = dict(dtype=dtype, shape=list(a.shape),
                           data_offsets=[len(payload), len(payload)+a.nbytes])
        payload.extend(a.tobytes())
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    return path


def source(root, fields, types=None):
    names = {"layer."+k: v for k, v in fields.items()}
    path = checkpoint(root / "test.safetensors", names, {"layer."+k: v for k, v in (types or {}).items()})
    return WeightBundle(path)


def stream(bundle, target, entry=None, rows=3, **kw):
    entry = entry or bundle["layer.weight"]
    arena = BufferedStreamingArena()
    route = bundle.stream_repack(entry, Slot(target), arena, chunk_rows=rows, **kw)
    return route, arena[entry.name]


def bits_equal(actual, reference):
    expected = np.asarray(reference, np.float32)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def verify(bundle, ref):
    e = bundle["layer.weight"]
    assert e.shape == ref.shape
    with bundle.mapped("layer.") as m:
        assert not m[e.name].codes.flags.writeable
        bits_equal(decode_packed(e.scheme, m[e.name]), ref)
    route, out = stream(bundle, F32)
    assert route.is_exact
    bits_equal(out["codes"].view("f4").reshape(ref.shape), ref)


def halves(x):
    return (x.astype("f4").view("u4") >> 16).astype("u2")


def test_dense_raw_bits_and_slices(tmp_path):
    bits = np.array([[0x8000, 0x7fc3, 0xffa1, 0x0001], [0, 0x3f80, 0xbf80, 0x7f80]], "u2")
    expected = np.array([[int(b) * 65536 for b in row] for row in bits], "u4").view("f4")
    verify(source(tmp_path, {"weight": bits}), expected)
    for dtype, proj, sizes in (("f2", "qkv_proj", (3, 2, 1)), ("f4", "gate_up_proj", (2, 4))):
        x = np.arange(48, dtype=dtype).reshape(6, 8)
        name = proj+".weight"
        bundle = WeightBundle(checkpoint(tmp_path / "dense.safetensors", {name: x}))
        e = bundle[name]
        pieces = bundle.slice_fused(name, sizes)
        assert all(p.parts[0][3] is e.parts[0][3] for p in pieces)
        for p in pieces:
            _, start, stop, _ = p.parts[0]
            _, out = stream(bundle, F32, p, rows=1)
            bits_equal(out["codes"].view("f4").reshape(p.shape), x[start:stop])
        for invalid in ((6, 0), (4, 1), (7, -1)):
            with pytest.raises(ValueError):
                bundle.slice_fused(name, invalid)


def words(a, awq=False):
    shifts = [0, 16, 4, 20, 8, 24, 12, 28] if awq else range(0, 32, 4)
    return np.array([[sum(int(row[i+j]) << shift for j, shift in enumerate(shifts))
                      for i in range(0, len(row), 8)] for row in a], "u4")


def fixture_q4(n=16, k=256):
    rng = np.random.default_rng(61)
    q = rng.integers(0, 16, (n, k), dtype="u1")
    z = rng.integers(1, 16, (n, k//128), dtype="u1")
    s = (np.arange(1, z.size+1).reshape(z.shape)/32).astype("f2")
    return q, s, z


def qref(q, s, z=None, bias=None, idx=None):
    group = q.shape[1] // s.shape[1]
    out = np.empty(q.shape, "f4")
    for i, row in enumerate(q):
        for j, code in enumerate(row):
            g = j//group if idx is None else idx[j]
            if z is not None:
                out[i, j] = (int(code)-int(z[i, g])) * float(s[i, g])
            else:
                out[i, j] = float(s[i, g]) * int(code) + float(bias[i, g])
    return out


def awq(tmp_path, q, s, z):
    return source(tmp_path, dict(qweight=words(q.T, True).view("i4"),
                                 scales=s.T, qzeros=words(z.T, True).view("i4")))


def gptq(tmp_path, q, s, z, idx=None):
    fields = dict(qweight=words(q).T.view("i4"), scales=s.T, qzeros=words(z.T-1))
    if idx is not None:
        fields["g_idx"] = idx
    return source(tmp_path, fields)


@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.parametrize("order", ["absent", "seq", "desc_act"])
def test_gptq_and_awq(tmp_path, sym, order):
    q, s, z = fixture_q4()
    if sym:
        z.fill(8)
    idx = np.arange(q.shape[1], dtype="i4")//128
    if order == "desc_act":
        np.random.default_rng(2).shuffle(idx)
    bundle = gptq(tmp_path, q, s, z, None if order == "absent" else idx)
    e = bundle["layer.weight"]
    assert e.scheme.format == ("gptq_sym" if sym else "gptq_asym")
    assert e.scheme.group_order == ("desc_act" if order == "desc_act" else "seq")
    verify(bundle, qref(q, s, z, idx=idx))
    target = Scheme("awq_g128", 4, 128, zero_mode="asym_int_u4", scale_dtype="fp16",
                    packing_order="04152637")
    if order == "desc_act":
        with pytest.raises(ValueError, match="--quant"):
            stream(bundle, target)
    else:
        route, out = stream(bundle, target)
        assert route == Route.LOSSLESS_SHUFFLE
        assert out["codes"].tobytes() == words(q.T, True).tobytes()
        assert out["zeros"].tobytes() == words(z.T, True).tobytes()
        bundle = awq(tmp_path, q, s, z)
        verify(bundle, qref(q, s, z))
        if not sym:
            _, out = stream(bundle, e.scheme)
            assert out["codes"].tobytes() == words(q).T.tobytes()
            assert out["zeros"].tobytes() == words(z.T-1).tobytes()


@pytest.mark.parametrize("bad", [-1, 2])
def test_bad_g_idx(tmp_path, bad):
    idx = np.zeros(256, "i4")
    idx[-1] = bad
    bundle = gptq(tmp_path, *fixture_q4(), idx)
    with pytest.raises(ValueError, match="g_idx"):
        with bundle.mapped():
            pytest.fail()


@pytest.mark.parametrize("explicit", [False, True, "packed"])
@pytest.mark.parametrize("bf", [False, True])
def test_ct(tmp_path, explicit, bf):
    q, s, z = fixture_q4()
    fields = dict(weight_packed=words(q).view("i4"), weight_scale=halves(s) if bf else s)
    if explicit:
        fields["weight_zero_point"] = z if explicit is True else words(z.T).T
    else:
        z.fill(8)
    bundle = source(tmp_path, fields)
    verify(bundle, qref(q, s, z))
    if not explicit:
        target = Scheme("gptq_sym", 4, 128, zero_mode="sym_off8", scale_dtype="fp16")
        route, out = stream(bundle, target)
        assert route == Route.LOSSLESS_SHUFFLE
        assert out["zeros"].tobytes() == words(z.T-1).tobytes()


@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("scale,bias", [("f2", "u2"), ("u2", "f4"), ("f4", "f2")])
def test_mlx(tmp_path, group, scale, bias):
    q, s, z = fixture_q4()
    s = np.repeat(s % .5 + .03125, 128//group, axis=1)
    b = -s * np.repeat(z, 128//group, axis=1)
    fields = dict(weight=words(q), scales=halves(s) if scale == "u2" else s.astype(scale),
                  biases=halves(b) if bias == "u2" else b.astype(bias))
    bundle = source(tmp_path, fields)
    verify(bundle, qref(q, s, bias=b))
    if group == 128:
        target = Scheme("awq_g128", 4, 128, zero_mode="asym_int_u4", scale_dtype="fp16")
        assert stream(bundle, target)[1]["zeros"].tobytes() == words(z.T, True).tobytes()


def scalar_fp8(code, uz=False):
    code = int(code)
    if (code == 128 if uz else code & 127 == 127):
        return np.nan
    exp, frac = (code >> 3) & 15, code & 7
    value = (frac / 8 + int(exp != 0)) * 2.**(max(1, exp) - (8 if uz else 7))
    return -value if code >= 128 else value


def test_all_fp8_bytes():
    codes = np.arange(256, dtype="u1")
    for uz, fn in ((False, wb.decode_e4m3fn_u8), (True, wb.decode_e4m3fnuz_u8)):
        ref = np.array([scalar_fp8(c, uz) for c in codes], "f4")
        np.testing.assert_array_equal(np.isnan(fn(codes)), np.isnan(ref))
        valid = ~np.isnan(ref)
        bits_equal(fn(codes)[valid], ref[valid])
    valid = codes[(codes & 127) != 127]
    converted, scale = wb.convert_e4m3fn_to_e4m3fnuz(valid, np.array([.375], "f2"))
    assert scale.dtype == np.float16
    assert np.array_equal(converted, np.where(valid == 128, 0, valid))
    np.testing.assert_array_equal(wb.decode_e4m3fnuz_u8(converted)*scale,
                                  wb.decode_e4m3fn_u8(valid)*.375)
    for bad in (127, 255):
        with pytest.raises(ValueError, match="NaN"):
            wb.convert_e4m3fn_to_e4m3fnuz(codes[bad:bad+1], scale)
    _, large = wb.convert_e4m3fn_to_e4m3fnuz(valid, np.array([65504], "f2"))
    assert large.dtype == np.float32 and large.item() == 131008
    with pytest.raises(ValueError, match="overflow"):
        wb.convert_e4m3fn_to_e4m3fnuz(valid, np.array([3.e38], "f4"))


@pytest.mark.parametrize("mode", ["tensor", "channel", "block128"])
def test_fp8_scales(tmp_path, mode):
    shape = (130, 260)
    codes = np.resize(np.delete(np.arange(256, dtype="u1"), [127, 255]), shape)
    grid = {"tensor": (), "channel": (130, 1), "block128": (2, 3)}[mode]
    scale = np.arange(1, int(np.prod(grid))+1, dtype="f4").reshape(grid)
    key = "weight_scale_inv" if mode == "block128" else "weight_scale"
    b = source(tmp_path, {"weight": codes, key: scale}, {"weight": "F8_E4M3FN"})
    ref = np.empty(shape, "f4")
    for i, row in enumerate(codes):
        for j, c in enumerate(row):
            idx = {"tensor": (), "channel": (i, 0), "block128": (i//128, j//128)}[mode]
            ref[i, j] = scalar_fp8(c) * float(scale[idx])
    verify(b, ref)
    s = b["layer.weight"].scheme
    assert s.format == "fp8_"+mode
    route, out = stream(b, replace(s, packing_order="e4m3fnuz"))
    assert route == Route.LOSSLESS_SHUFFLE
    assert out["codes"].tobytes() == np.where(codes == 128, 0, codes).tobytes()
    assert out["scales"].tobytes() == (scale*2).tobytes()


def fp4_fields(gain=None):
    raw = np.resize(np.arange(16, dtype="u1"), (4, 64))
    fields = dict(weight=raw[:, ::2] | (raw[:, 1::2] << 4))
    if gain is None:
        fields["weight_scale"] = np.arange(123, 131, dtype="u1").reshape(4, 2)
    else:
        fields["weight_scale"] = np.arange(48, 64, dtype="u1").reshape(4, 4)
        fields["weight_scale_2"] = np.array([gain], "f4")
    return fields


def fp4_ref(fields):
    out = np.empty((4, 64), "f4")
    for i, row in enumerate(fields["weight"]):
        for j in range(64):
            nibble = (int(row[j//2]) >> (4*(j%2))) & 15
            v = [0., .5, 1., 1.5, 2., 3., 4., 6.][nibble & 7]
            if "weight_scale_2" in fields:
                scale = scalar_fp8(fields["weight_scale"][i, j//16])*fields["weight_scale_2"].item()
            else:
                scale = 2.**(int(fields["weight_scale"][i, j//32])-127)
            out[i, j] = (-v if nibble & 8 else v)*scale
    return out


def test_mxfp4(tmp_path):
    exp = np.arange(256, dtype="u1")
    bits_equal(wb.decode_e8m0_u8(exp[:-1]), [2.**(i-127) for i in range(255)])
    with pytest.raises(ValueError, match="E8M0"):
        wb.decode_e8m0_u8(exp)
    fields = fp4_fields()
    b = source(tmp_path, fields, {"weight_scale": "F8_E8M0"})
    verify(b, fp4_ref(fields))
    route, out = stream(b, BF16)
    assert route == Route.LOSSLESS_WIDEN
    assert out["codes"].tobytes() == halves(fp4_ref(fields)).tobytes()
    fields["weight_scale"][-1, -1] = 255
    with pytest.raises(ValueError, match="E8M0"):
        stream(source(tmp_path, fields), BF16)


def test_nvfp4_experts_and_gain(tmp_path):
    index, expected = {}, []
    for i, gain in enumerate((.375, 1.25)):
        fields = fp4_fields(gain)
        expected.append(fp4_ref(fields))
        shard = f"{i}.safetensors"
        tensors = {f"expert{i}."+k: v for k, v in fields.items()}
        checkpoint(tmp_path/shard, tensors)
        index.update(dict.fromkeys(tensors, shard))
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    b = WeightBundle(tmp_path)
    names = b.list_logical_tensors()
    assert names == ("expert0.weight", "expert1.weight")
    with b.mapped() as planes:
        for name, gain, ref in zip(names, (.375, 1.25), expected):
            s = b[name].scheme
            assert s.global_gain == planes[name].global_scales.item() == gain
            assert wb.nvfp4_ref_effective_gain(gain) == np.float32(gain * 2688.)
            bits_equal(decode_packed(s, planes[name]), ref)
            assert s.scheme_digest() != replace(s, global_gain=gain*2).scheme_digest()
    e = b.stack_experts(names)
    assert e.shape == (2, 4, 64)
    _, out = stream(b, F32, e)
    bits_equal(out["codes"].view("f4").reshape(e.shape), expected)
    _, raw = stream(b, e.scheme, e)
    np.testing.assert_array_equal(raw["global_scales"].view("f4"), [.375, 1.25])
    manifest = cache.build_manifest(b, **OPTIONS)
    assert manifest == cache.build_manifest(tmp_path, bundle=b, **OPTIONS)
    schemes = {name: b[name].scheme.canonical_dict() for name in names}
    assert manifest["source_quant_scheme_digest"] == sha256(cache._canonical(schemes)).hexdigest()
    assert len(manifest["shards"]) == 2


def string(text):
    return struct.pack("<Q", len(text)) + text.encode()


def ggfile(path, records, alignment=64):
    meta = [("general.alignment", 4, struct.pack("<I", alignment))]
    for i, fmt in enumerate("BbHhIifBxxQqd"):
        if i == 8:
            data = string("sample")
        elif i == 9:
            data = struct.pack("<IQ", 8, 2)+string("one")+string("two")
        else:
            data = struct.pack("<"+fmt, 1)
        meta.append((str(i), i, data))
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(records), len(meta))
    header += b"".join(string(key)+struct.pack("<I", kind)+data for key, kind, data in meta)
    payload = bytearray()
    for name, (kind, k, rows) in records.items():
        payload.extend(bytes(-len(payload) % alignment))
        header += string(name)+struct.pack("<IQQIQ", 2, k, len(rows), kind, len(payload))
        payload.extend(b"".join(rows))
    path.write_bytes(header + b"\x99" * (-len(header) % alignment) + payload)
    return header


def ggref(kind, raw):
    values = []
    d = struct.unpack_from("<e", raw, 208 if kind == 14 else 0)[0]
    if kind == 2:
        return [d*(((raw[2+i%16] >> (4*(i//16))) & 15)-8) for i in range(32)]
    if kind == 8:
        return [d*q for q in struct.unpack_from("<32b", raw, 2)]
    if kind == 12:
        dmin = struct.unpack_from("<e", raw, 2)[0]
        s = raw[4:16]
        for j in range(8):
            if j < 4:
                sc, mn = s[j] & 63, s[j+4] & 63
            else:
                sc = (s[j+4] & 15) | ((s[j-4] >> 6) << 4)
                mn = (s[j+4] >> 4) | ((s[j] >> 6) << 4)
            for i in range(32):
                q = (raw[16+32*(j//2)+i] >> (4*(j%2))) & 15
                values.append(d*sc*q - dmin*mn)
    if kind == 14:
        scales = struct.unpack_from("<16b", raw, 192)
        for i in range(256):
            half, lane = divmod(i, 128)
            lo = (raw[64*half+lane%64] >> (4*(lane//64))) & 15
            hi = (raw[128+32*half+lane%32] >> (2*(lane//32))) & 3
            values.append(d * scales[i//16] * (lo + 16*hi - 32))
    return values


def test_gguf_mixed_and_header_cache(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    records, expected = {}, {}
    for kind, size, width in ((2, 18, 32), (8, 34, 32), (12, 144, 256), (14, 210, 256)):
        name = f"q{kind}.weight"
        rows, ref = [], []
        for _ in range(5):
            blocks = []
            for i in range(2):
                block = bytearray(rng.bytes(size))
                struct.pack_into("<e", block, 208 if kind == 14 else 0, -.03125 if i else .0625)
                if kind == 12:
                    struct.pack_into("<e", block, 2, .125)
                blocks.append(block)
            rows.append(b"".join(blocks))
            ref.append(ggref(kind, blocks[0])+ggref(kind, blocks[1]))
        records[name], expected[name] = (kind, 2*width, rows), ref
    for kind, dtype in ((0, "f4"), (1, "f2"), (30, "u2")):
        a = np.arange(24, dtype="f4").reshape(3, 8)
        raw = halves(a) if kind == 30 else a.astype(dtype)
        records[dtype], expected[dtype] = (kind, 8, [r.tobytes() for r in raw]), a
    path = tmp_path/"mixed.bin"
    header = ggfile(path, records)
    original, ends = Path.open, []

    def spy(p, *args, **kw):
        f = original(p, *args, **kw)
        read = f.read

        def tracked(n=-1):
            data = read(n)
            ends.append(f.tell())
            return data
        f.read = tracked
        return f

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", spy)
        patch.setattr(wb.mmap, "mmap", lambda *a, **kw: pytest.fail("mapped GGUF payload"))
        b = WeightBundle(path)
        m = cache.build_manifest(path, **OPTIONS)
        assert m == cache.build_manifest(b, **OPTIONS)
    assert max(ends) == len(header)
    assert m["gguf_header_sha256"] == sha256(header).hexdigest()
    assert m["safetensors_header_sha256"] is None and m["source_format_tag"] == "gguf_v3"
    assert set(b.list_logical_tensors()) == set(expected)
    with b.mapped() as planes:
        for name, ref in expected.items():
            e = b[name]
            bits_equal(decode_packed(e.scheme, planes[name]), ref)
            _, out = stream(b, F32, e, rows=2)
            bits_equal(out["codes"].view("f4").reshape(e.shape), ref)
    ggfile(path, {"bad": (99, 8, [bytes(8)])})
    with pytest.raises(ValueError, match="block type"):
        WeightBundle(path)


@pytest.mark.parametrize("bad", [b"GGUF"+struct.pack("<I", 2),
                                 struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, 2**63)+bytes(32),
                                 struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)+string("a")+
                                 struct.pack("<IIQ", 9, 4, 99999)])
def test_gguf_bounds(tmp_path, bad):
    path = tmp_path/"broken.gguf"
    path.write_bytes(bad)
    with pytest.raises(ValueError):
        cache.build_manifest(path, **OPTIONS)


def qslot(mode="affine_f16", group=64):
    dtype = "f32" if mode == "affine_f32" else "fp16"
    return Scheme(f"q4_g{group}", 4, group, zero_mode=mode, scale_dtype=dtype,
                  bias_dtype=dtype if mode.startswith("affine") else None, packing_order="lsb")


def test_13_by_12_routes():
    a = Scheme("awq_g128", 4, 128, zero_mode="asym_int_u4")
    g = Scheme("gptq_asym", 4, 128, zero_mode="asym_u8_1_16")
    c = Scheme("ct_sym_g128", 4, 128, zero_mode="sym_off8")
    m = Scheme("mxfp4_g32", 4, 32)
    f = Scheme("fp8_block128", 8, 128)
    d = replace(g, group_order="desc_act", g_idx_mode="explicit")
    src = [F32, BF16, Scheme("fp16", 16), m, f, a, g, c, qslot(), qslot(group=128),
           Scheme("gguf_q4_k", 4, 32), Scheme("gguf_q6_k", 6, 16), d]
    dest = src[:10] + [replace(f, packing_order="fnuz"), qslot("asym_int_u4")]
    # Each row is an independent expectation in destination order.
    expected = ["IR----------", "WI----------", "WRI---------", "WW-I--------",
                "WR--I-----S-", "WR---IS-DS-D", "WR---SI-DS-D", "WR---SSIDS-D",
                "WR------I--S", "WR---SS-DI-D", "WR----------", "WR----------", "WR----------"]
    labels = dict(zip("ISDWR-", Route))
    for s, row in zip(src, expected, strict=True):
        for t, label in zip(dest, row, strict=True):
            route = wb.classify_repack_route(s, Slot(t))
            assert route == labels[label], (s, t, route)
            assert route.is_exact == (label in "ISDW")
    for dst in (Slot(BF16, allow_bf16_rounding=False), Slot(BF16)):
        with pytest.raises(ValueError, match="fp8_block128.*bf16.*--allow-bf16-widen"):
            wb.plan_repack_route(f, dst, allow_rounding_widen=not dst.allow_bf16_rounding)


def test_requant_and_bf16_rounding(tmp_path):
    x = np.random.default_rng(3).normal(size=(19, 128)).astype("f4")
    b = source(tmp_path, {"weight": x})
    with pytest.raises(ValueError, match="f32.*q4_g64.*--quant.*allow_requant=True"):
        stream(b, qslot())
    route, out = stream(b, qslot(), allow_requant=True)
    assert route == Route.REQUANT
    decoded = unpack_q4_g64(out["codes"].view("u4").reshape(19, 16),
                            out["scales"].view("f2").reshape(19, 2),
                            out["biases"].view("f2").reshape(19, 2))
    assert np.max(abs(x-decoded)) < .25
    route, out = stream(b, BF16)
    assert route == Route.ROUNDING_WIDEN_BF16
    rounded = [round(int(v)/65536) for v in x.view("u4").flat]
    np.testing.assert_array_equal(out["codes"].view("u2"), rounded)


def test_awq_606_biases_and_split(tmp_path):
    rng = np.random.default_rng(76)
    s = rng.uniform(.001, .1, (128, 8)).astype("f2")
    z = rng.integers(0, 16, s.shape, dtype="u1")
    q = rng.integers(0, 16, (128, 1024), dtype="u1")
    exact = -s.astype("f8") * z
    assert np.count_nonzero(exact.astype("f2") != exact) == 606
    assert prove_exact_affine_f16_bias(s, z) == (False, None)
    meta = pack_asym_int_u4_meta(s, z)
    assert meta.nbytes == 4*s.size
    scale, zero = unpack_asym_int_u4_meta(meta)
    np.testing.assert_array_equal(-zero.astype("f4")*scale.astype("f4"), exact)
    b = awq(tmp_path, q, s, z)
    ref = qref(q, s, z)
    verify(b, ref)
    for group in (64, 128):
        for mode in ("asym_int_u4", "affine_f32"):
            route, out = stream(b, qslot(mode, group), rows=13)
            assert route == (Route.LOSSLESS_G128_TO_2XG64 if group == 64 else Route.LOSSLESS_SHUFFLE)
            shape = (128, 1024//group)
            if mode == "asym_int_u4":
                assert out["meta"].nbytes == 4*np.prod(shape)
                scale, zero = unpack_asym_int_u4_meta(out["meta"].view("u2").reshape(*shape, 2))
                scale = scale.astype("f4")
                bias = -zero.astype("f4")*scale
            else:
                scale, bias = (out[key].view("f4").reshape(shape) for key in ("scales", "biases"))
            w = out["codes"].view("u4").reshape(128, 128)
            np.testing.assert_array_equal(unpack_q4_g64(w, np.repeat(scale, group//64, 1),
                                                        np.repeat(bias, group//64, 1)), ref)
        with pytest.raises(ValueError, match="affine_f16"):
            stream(b, qslot("affine_f16", group))
    s.fill(.125)
    assert prove_exact_affine_f16_bias(s, z)[0]
    b = awq(tmp_path, q, s, z)
    _, out = stream(b, qslot())
    assert out["biases"].tobytes() == np.repeat(-s*z, 2, axis=1).tobytes()
    s[-1, -1], z[-1, -1] = .1, 13
    b = awq(tmp_path, q, s, z)
    arena = BufferedStreamingArena()
    with pytest.raises(ValueError, match="affine_f16"):
        b.stream_repack(b["layer.weight"], Slot(qslot()), arena, chunk_rows=8)
    assert not arena._pending and not arena.committed_bytes


def test_gptq_zero_16(tmp_path):
    q, s, z = fixture_q4()
    z[-1, -1] = 16
    b = gptq(tmp_path, q, s, z)
    verify(b, qref(q, s, z))
    targets = (Scheme("awq_g128", 4, 128, zero_mode="asym_int_u4"), qslot("asym_int_u4"))
    for target in targets:
        with pytest.raises(ValueError, match="16.*u4"):
            stream(b, target)
    _, out = stream(b, qslot("affine_f32"))
    assert out["biases"].view("f4")[-1] == -16*s[-1, -1]
    z[-1, -1] = 15
    b = gptq(tmp_path, q, s, z)
    for target in targets:
        assert stream(b, target)[0].is_exact


def test_metadata_contracts():
    z = np.array([3], "i4")
    bad = np.array([.1], "f4")
    assert not prove_exact_affine_f16_bias(bad, z)[0]
    with pytest.raises(ValueError, match="inexact"):
        pack_affine_f32_meta(bad, z, require_exact=True)
    assert pack_affine_f32_meta(bad, z)[1] == np.float32(-3*float(bad[0]))
    for v in (-1, 16, 1.5):
        with pytest.raises(ValueError, match="0..15"):
            pack_asym_int_u4_meta(bad, np.array([v]))
    with pytest.raises(ValueError, match="mutually"):
        PackedPlanes(z, bad, zeros=z, biases=bad)


def test_manifest_v2(tmp_path):
    path = checkpoint(tmp_path/"single.safetensors", {"weight": np.ones((2, 5), "f2")})
    m = cache.build_manifest(path, **OPTIONS)
    assert m["schema_version"] == 2 and m["gain_norm_version"] == m["packer_version"] == 1
    assert m["safetensors_header_sha256"] and m["gguf_header_sha256"] is None
    assert cache._DOMAIN == b"selkie.repack_cache.v2\0"
    assert cache.cache_key(m) != sha256(b"selkie.repack_cache.v1\0" + cache._canonical(m)).hexdigest()
    assert cache.cache_key(m) == cache.cache_key(dict(reversed(list(m.items()))))
    for key in ("source_quant_scheme_digest", "source_format_tag", "gain_norm_version",
                "bias_dtype", "scale_dtype", "zero_mode", "route_kind", "extra"):
        changed = cache.build_manifest(path, **OPTIONS, **{key: "different"})
        assert cache.cache_key(m) != cache.cache_key(changed)
    for invalid in (np.nan, np.inf):
        with pytest.raises(ValueError):
            cache.cache_key(dict(m, x=invalid))


def test_optional_dontneed(tmp_path, monkeypatch):
    path = checkpoint(tmp_path/"model.safetensors", {"x": np.zeros((4, 64), "f4")})
    stream = weight_stream.WeightStream(path)
    calls = []
    monkeypatch.setattr(weight_stream, "madvise_dontneed", lambda mm, off, n: calls.append((off, n)))
    for enabled in (False, True):
        assert sum(part.size for _, part, _ in stream.stream_tensor_chunks(
            "x", chunk_bytes=256, dontneed=enabled)) == 1024
        assert len(calls) == (4 if enabled else 0)


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="Linux RSS counters unavailable")
def test_bounded_rss(tmp_path):
    # Sparse input files have real file-backed pages on first access. The sink
    # performs actual synchronous writes and verifies every reservation.
    result = subprocess.run([sys.executable, "-B", "-c", r"""
import json, sys, tempfile
from pathlib import Path
from time import perf_counter
blocked = {"torch", "mlx", "safetensors", "gguf", "cuda", "triton", "jax"}
class NoSDK:
    def find_spec(self, name, *args):
        if name.partition(".")[0] in blocked:
            raise AssertionError(name)
sys.meta_path.insert(0, NoSDK())
from selkie.weight_bundle import WeightBundle, TargetSlotSpec
from selkie.repack_cache import build_manifest

root = Path(sys.argv[1])
status = Path("/proc/self/status")
def memory(field):
    return int(status.read_text().split(field+":")[1].split()[0]) * 1024

tensor = 16 << 20
shard = tensor * 4
index = {}
for i in range(4):
    path = root / f"{i}.safetensors"
    header = {}
    for j in range(4):
        key = f"layer{i}.{j}.weight"
        header[key] = dict(dtype="F32", shape=[2048, 2048], data_offsets=[j*tensor, (j+1)*tensor])
        index[key] = path.name
    raw = json.dumps(header).encode()
    with path.open("wb") as f:
        f.write(len(raw).to_bytes(8, "little")+raw)
        f.truncate(f.tell()+shard)
(root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":index}))

class FileSink:
    count = 0
    def reserve(self, name, sizes, alignment=256):
        assert sizes == {"codes":tensor}
        self.file = tempfile.TemporaryFile(dir=root, buffering=0)
    def write_span(self, name, plane, offset, source):
        assert plane == "codes" and self.file.tell() == offset
        assert source.nbytes <= 1 << 20
        assert self.file.write(source) == source.nbytes
    def commit(self, name):
        assert self.file.tell() == tensor
        self.file.close()
        self.count += 1
    def abort(self, name):
        self.file.close()

sink = FileSink()
initial = memory("VmRSS")
start = perf_counter()
b = WeightBundle(root)
for e in b.entries.values():
    b.stream_repack(e, TargetSlotSpec(e.scheme), sink, chunk_rows=128)
assert sink.count == 16 and blocked.isdisjoint(sys.modules)
peak = memory("VmHWM")
delta = peak-initial
print(f"RSS initial={initial} peak={peak} delta={delta} tensor={delta/tensor:.8f} shard={delta/shard:.8f} seconds={perf_counter()-start:.3f}")
assert delta <= 1.35*tensor and delta <= 1.35*shard
""", str(tmp_path)], capture_output=True, text=True)
    print(result.stdout.strip())
    assert result.returncode == 0, result.stderr + result.stdout


@pytest.mark.parametrize("fmt,width,lo,hi", [
    ("gguf_q4_0", 32, -8, 8), ("gguf_q8_0", 32, -128, 128),
    ("gguf_q4_k", 256, 0, 16), ("gguf_q6_k", 256, -32, 32)])
def test_gguf_encoders(fmt, width, lo, hi):
    rng = np.random.default_rng(9)
    codes = rng.integers(lo, hi, size=(3, 2*width))
    d = np.arange(1, 7, dtype="f4")/16
    expected = codes.reshape(6, width)*d[:, None]
    metadata = {}
    if fmt == "gguf_q4_k":
        s, m = rng.integers(0, 64, size=(2, 6, 8))
        metadata.update(scales=s, mins=m, dmin=d/4)
        expected = expected*s.repeat(32, axis=1) - m.repeat(32, axis=1)*d[:, None]/4
    if fmt == "gguf_q6_k":
        s = rng.integers(-128, 128, size=(6, 16))
        metadata.update(scales=s)
        expected *= s.repeat(16, axis=1)
    raw = wb.encode_gguf_blocks(codes, fmt, d, **metadata)
    bits_equal(wb.decode_gguf_blocks(raw, fmt), expected.reshape(3, -1))
    codes[-1, -1] = hi
    with pytest.raises(ValueError):
        wb.encode_gguf_blocks(codes, fmt, d, **metadata)


def test_float_encoders():
    codes = np.arange(256, dtype="u1")
    for uz in (True, False):
        finite = codes[codes != 128] if uz else codes[(codes & 127) != 127]
        x = np.array([scalar_fp8(i, uz) for i in finite], "f4")
        np.testing.assert_array_equal(wb.encode_e4m3fn_u8(x, fnuz=uz), finite)
    np.testing.assert_array_equal(wb.encode_e2m1_u4(wb.decode_e2m1_u4(codes[:16])), codes[:16])
    np.testing.assert_array_equal(wb.encode_e8m0_u8(wb.decode_e8m0_u8(codes[:-1])), codes[:-1])
    for encode in (wb.encode_e4m3fn_u8, wb.encode_e2m1_u4, wb.encode_e8m0_u8):
        with pytest.raises(ValueError):
            encode(np.array([.1234]))


def test_abort_on_first_proof_or_write_error(tmp_path):
    class Spy(BufferedStreamingArena):
        events = []
        def reserve(self, *args):
            self.events.append("reserve")
            return super().reserve(*args)

        def write_span(self, *args):
            raise OSError("sink failure")

        def abort(self, name):
            self.events.append("abort")
            super().abort(name)

    q, scale, z = fixture_q4()
    scale.fill(.1)
    z.fill(13)
    b = awq(tmp_path, q, scale, z)
    e = b["layer.weight"]
    sink = Spy()
    with pytest.raises(ValueError, match="affine_f16"):
        b.stream_repack(e, Slot(qslot()), sink)
    with pytest.raises(OSError, match="sink failure"):
        b.stream_repack(e, Slot(e.scheme), sink)
    assert sink.events == ["reserve", "abort"]*2
    assert not sink._pending and not sink.committed_bytes


def test_nvfp4_header_only_and_physical_digest(tmp_path, monkeypatch):
    manifests = []
    for gain in (.0625, .125):
        fields = fp4_fields(gain)
        with monkeypatch.context() as patch:
            patch.setattr(wb.mmap, "mmap", lambda *a, **kw: pytest.fail("mapped NVFP4 payload"))
            b = source(tmp_path, fields)
            assert cache.build_manifest(b, **OPTIONS) == cache.build_manifest(b.path, **OPTIONS)
        assert b["layer.weight"].scheme.global_gain == gain
        manifests.append(cache.build_manifest(b, **OPTIONS))
    assert manifests[0]["source_quant_scheme_digest"] != manifests[1]["source_quant_scheme_digest"]
    fields["weight_scale"][-1, -1] = 255
    with pytest.raises(ValueError, match="NVFP4"):
        stream(source(tmp_path, fields), F32)


def test_bad_headers_and_zero_planes(tmp_path):
    q, s, z = fixture_q4()
    for fields in (dict(qweight=words(q.T, True), scales=s.T),
                   dict(qweight=words(q).T, scales=s.T, qzeros=words(z.T)[:1]),
                   dict(weight=words(q), scales=s, biases=s, weight_zero_point=z),
                   dict(weight_packed=words(q), weight_scale=s.astype("f4")),
                   dict(weight=q, weight_scale_inv=np.ones((3, 2), "f4"))):
        with pytest.raises(ValueError):
            source(tmp_path, fields)
    z[-1, 0] = 16
    b = source(tmp_path, dict(weight_packed=words(q), weight_scale=s, weight_zero_point=z))
    with pytest.raises(ValueError, match="u4"):
        stream(b, F32)


def test_desc_act_to_sym_requires_opt_in(tmp_path):
    q, s, z = fixture_q4()
    idx = np.arange(256, dtype="i4") % 2
    b = gptq(tmp_path, q, s, z, idx)
    target = qslot("sym_off8")
    with pytest.raises(ValueError, match="--quant"):
        stream(b, target)
    route, out = stream(b, target, allow_requant=True)
    assert route == Route.REQUANT and set(out) == {"codes", "scales"}
    assert out["codes"].size == q.size//2 and out["scales"].size == q.size//32


def test_packed_output_respects_subword_chunks(tmp_path, monkeypatch):
    q, s, z = fixture_q4()
    b = gptq(tmp_path, q, s, z)
    target = Scheme("awq_g128", 4, 128, zero_mode="asym_int_u4", scale_dtype="fp16")
    original = wb._q4_rows
    chunks = []

    def counted(scheme, planes, lo, hi):
        chunks.append(hi-lo)
        return original(scheme, planes, lo, hi)

    monkeypatch.setattr(wb, "_q4_rows", counted)
    for limit in (1, 3, 7, 8, 13, 16):
        chunks.clear()
        _, out = stream(b, target, rows=limit)
        assert sum(chunks) == len(q) and max(chunks) <= limit
        assert out["codes"].tobytes() == words(q.T, True).tobytes()
        assert out["zeros"].tobytes() == words(z.T, True).tobytes()
        assert out["scales"].tobytes() == s.T.tobytes()


def test_legacy_byte_plane_manifest(tmp_path):
    path = checkpoint(tmp_path/"legacy.safetensors", {"weight": np.zeros((4, 8), "u1")})
    m = cache.build_manifest(path, **OPTIONS)
    assert m["safetensors_header_sha256"] == weight_stream.safetensors_header_sha256(path)
    with pytest.raises(ValueError):
        WeightBundle(path)


def test_gpt_oss_mxfp4_blocks_scales_parity(tmp_path):
    """Verify HF gpt-oss-120b packed MXFP4 *_blocks/*_scales (2D and 3D expert stacks)."""
    rng = np.random.default_rng(6109)
    e2m1_lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

    def scalar_mxfp4(blocks, scales):
        # blocks: [..., N, K//32, 16] uint8; scales: [..., N, K//32] uint8 E8M0
        lead = blocks.shape[:-2]
        groups, bpg = blocks.shape[-2], blocks.shape[-1]
        assert bpg == 16
        flat_b = blocks.reshape(-1, groups, 16)
        flat_s = scales.reshape(-1, groups)
        out = np.empty((flat_b.shape[0], groups * 32), dtype=np.float32)
        for r in range(flat_b.shape[0]):
            for g in range(groups):
                exp = int(flat_s[r, g])
                assert exp != 255
                scale = np.ldexp(np.float32(1.0), exp - 127) if exp != 0 else np.float32(2.0 ** -126)
                for byte_i in range(16):
                    byte = int(flat_b[r, g, byte_i])
                    lo = np.float32(e2m1_lut[byte & 0xF])
                    hi = np.float32(e2m1_lut[(byte >> 4) & 0xF])
                    out[r, g * 32 + 2 * byte_i] = lo * scale
                    out[r, g * 32 + 2 * byte_i + 1] = hi * scale
        return out.reshape(*lead, groups * 32)

    gu_blocks = rng.integers(0, 256, size=(2, 8, 4, 16), dtype=np.uint8)
    gu_scales = rng.integers(120, 134, size=(2, 8, 4), dtype=np.uint8)
    d_blocks = rng.integers(0, 256, size=(2, 4, 2, 16), dtype=np.uint8)
    d_scales = rng.integers(120, 134, size=(2, 4, 2), dtype=np.uint8)
    lin_blocks = rng.integers(0, 256, size=(6, 2, 16), dtype=np.uint8)
    lin_scales = rng.integers(120, 134, size=(6, 2), dtype=np.uint8)
    path = checkpoint(tmp_path / "gpt_oss.safetensors", {
        "model.layers.0.mlp.experts.gate_up_proj_blocks": gu_blocks,
        "model.layers.0.mlp.experts.gate_up_proj_scales": gu_scales,
        "model.layers.0.mlp.experts.down_proj_blocks": d_blocks,
        "model.layers.0.mlp.experts.down_proj_scales": d_scales,
        "model.layers.0.mlp.single_blocks": lin_blocks,
        "model.layers.0.mlp.single_scales": lin_scales,
    })
    bundle = WeightBundle(path)
    expected_keys = {
        "model.layers.0.mlp.experts.gate_up_proj": ((2, 8, 128), gu_blocks, gu_scales),
        "model.layers.0.mlp.experts.down_proj": ((2, 4, 64), d_blocks, d_scales),
        "model.layers.0.mlp.single": ((6, 64), lin_blocks, lin_scales),
    }
    assert set(bundle.list_logical_tensors()) == set(expected_keys)
    with bundle.mapped() as views:
        for name, (shape, blk, sc) in expected_keys.items():
            entry = bundle[name]
            assert entry.shape == shape
            assert entry.scheme.format == "mxfp4_g32"
            assert entry.scheme.bits == 4 and entry.scheme.group_size == 32
            assert entry.scheme.scale_dtype == "e8m0"
            actual = decode_packed(entry.scheme, views[name])
            expected = scalar_mxfp4(blk, sc)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    # Verify streaming IDENTITY repack + exact LOSSLESS_WIDEN to BF16
    for name in ("model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.single"):
        entry = bundle[name]
        id_route, id_out = stream(bundle, entry.scheme, entry=entry)
        assert id_route == Route.IDENTITY
        assert id_out["codes"].nbytes == (np.prod(entry.shape) // 2)
        bf_route, bf_out = stream(bundle, Scheme("bf16", 16), entry=entry)
        assert bf_route == Route.LOSSLESS_WIDEN
        bf_f32 = (bf_out["codes"].view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        expected = scalar_mxfp4(*(expected_keys[name][1:])).reshape(-1)
        np.testing.assert_array_equal(bf_f32.view(np.uint32), expected.view(np.uint32))
    # Orphan *_scales rejected
    bad = checkpoint(tmp_path / "orphan.safetensors", {"orphan_scales": lin_scales})
    with pytest.raises(ValueError, match="orphan"):
        WeightBundle(bad)


def test_stacked_expert_metadata_decoding():
    """P1 #1: per-expert FP8 scalar scales [E], GPTQ g_idx [E,K], NVFP4 global_scales [E]."""
    # 1. FP8 tensor scales [E] with E == K == 2 (must broadcast per expert, not across columns!)
    fp8_s = Scheme("fp8_tensor", 8, 0, scale_dtype="f32", packing_order="e4m3fn")
    codes = np.full((2, 2, 2), 0x38, dtype=np.uint8)  # E4M3FN 1.0
    scales = np.array([0.5, 1.25], dtype=np.float32)
    decoded = decode_packed(fp8_s, PackedPlanes(codes=codes, scales=scales))
    np.testing.assert_array_equal(decoded[0], np.full((2, 2), 0.5, dtype=np.float32))
    np.testing.assert_array_equal(decoded[1], np.full((2, 2), 1.25, dtype=np.float32))

    # 2. GPTQ g_idx [E, K]
    q, s, z = fixture_q4(n=16, k=1024)
    g0 = np.arange(q.shape[1], dtype=np.int32) // 128
    g1 = np.roll(g0, 13)
    gptq_s = Scheme("gptq_asym", 4, 128, zero_mode="asym_u8_1_16", g_idx_mode="explicit",
                    scale_dtype="f16", packing_order="gptq")
    qw = np.stack([wb.pack_u4(q).T, wb.pack_u4(q).T])
    sc = np.stack([s.T, s.T])
    qz = np.stack([wb.pack_u4((z - 1).T), wb.pack_u4((z - 1).T)])
    g_idx = np.stack([g0, g1])
    dec_g = decode_packed(gptq_s, PackedPlanes(codes=qw, scales=sc, zeros=qz, g_idx=g_idx))
    assert dec_g.shape == (2, 16, 1024)
    np.testing.assert_array_equal(
        dec_g[0], decode_packed(gptq_s, PackedPlanes(codes=qw[0], scales=sc[0], zeros=qz[0], g_idx=g0))
    )
    np.testing.assert_array_equal(
        dec_g[1], decode_packed(gptq_s, PackedPlanes(codes=qw[1], scales=sc[1], zeros=qz[1], g_idx=g1))
    )

    # 3. NVFP4 global_scales [E]
    nv_s = Scheme("nvfp4_g16", 4, 16, scale_dtype="e4m3fn", packing_order="lsb")
    nv_c = np.full((2, 2, 8), 0x22, dtype=np.uint8)  # E2M1 1.0
    nv_sc = np.full((2, 2, 1), 0x38, dtype=np.uint8)  # E4M3FN 1.0
    nv_g = np.array([0.25, 2.0], dtype=np.float32)
    dec_nv = decode_packed(nv_s, PackedPlanes(codes=nv_c, scales=nv_sc, global_scales=nv_g))
    np.testing.assert_array_equal(dec_nv[0], np.full((2, 16), 0.25, dtype=np.float32))
    np.testing.assert_array_equal(dec_nv[1], np.full((2, 16), 2.0, dtype=np.float32))


def test_sliced_identity_preserves_wire_layout(tmp_path):
    """P1 #2: sliced IDENTITY keeps CT vertical zero packing and omits synthesized GPTQ sym zeros."""
    rng = np.random.default_rng(6110)
    # 1. compressed-tensors G128 with vertically packed zeros [N/8, G]
    n, k = 16, 256
    groups = k // 128
    q_nib = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    ct_codes = wb.pack_u4(q_nib)
    ct_scales = np.full((n, groups), 0.25, dtype=np.float16)
    z_nib = rng.integers(0, 16, size=(n, groups), dtype=np.uint8)
    ct_zeros_v = np.ascontiguousarray(wb.pack_u4(z_nib.T).T)  # [N/8, groups]
    p_ct = checkpoint(tmp_path / "ct_vpack.safetensors", {
        "layer.weight_packed": ct_codes,
        "layer.weight_scale": ct_scales,
        "layer.weight_zero_point": ct_zeros_v,
    })
    b_ct = WeightBundle(p_ct)
    slices = b_ct.slice_fused("layer.weight", (8, 8))
    route0, out0 = stream(b_ct, slices[0].scheme, entry=slices[0])
    route1, out1 = stream(b_ct, slices[1].scheme, entry=slices[1])
    assert route0 == Route.IDENTITY and route1 == Route.IDENTITY
    # 8 rows * 2 groups packed vertically (8 rows/u32) -> 1 * 2 * 4 = 8 bytes, NOT 16!
    assert out0["zeros"].nbytes == 8 and out1["zeros"].nbytes == 8
    assert out0["zeros"].tobytes() == ct_zeros_v[:1].tobytes()
    assert out1["zeros"].tobytes() == ct_zeros_v[1:].tobytes()

    # 2. GPTQ sym with NO physical zeros plane stays zero-plane-free on sliced IDENTITY
    qw = rng.integers(0, 2**32, size=(k // 8, n), dtype=np.uint32)
    sc = np.full((groups, n), 0.25, dtype=np.float16)
    p_gp = checkpoint(tmp_path / "gptq_sym.safetensors", {
        "layer.qweight": qw,
        "layer.scales": sc,
    })
    b_gp = WeightBundle(p_gp)
    g0, g1 = b_gp.slice_fused("layer.weight", (8, 8))
    r0, o0 = stream(b_gp, g0.scheme, entry=g0)
    assert r0 == Route.IDENTITY and "zeros" not in o0 and "g_idx" not in o0
    assert o0["codes"].nbytes == (k // 8) * 8 * 4


def test_fp16_narrowing_and_finite_overflow_refused(tmp_path):
    """P1 #3: F32/BF16 -> FP16 requires REQUANT opt-in; finite->inf overflow aborts before commit."""
    from selkie.weight_bundle import classify_repack_route
    assert classify_repack_route(Scheme("f32", 32), Slot(Scheme("fp16", 16))) == Route.REQUANT
    assert classify_repack_route(Scheme("bf16", 16), Slot(Scheme("fp16", 16))) == Route.REQUANT
    assert classify_repack_route(Scheme("f32", 32), Slot(Scheme("bf16", 16))) == Route.ROUNDING_WIDEN_BF16
    assert classify_repack_route(Scheme("mxfp4_g32", 4, 32, scale_dtype="e8m0"),
                                 Slot(Scheme("bf16", 16))) == Route.LOSSLESS_WIDEN

    big = np.full((4, 8), 70000.0, dtype=np.float32)
    b = WeightBundle(checkpoint(tmp_path / "big.safetensors", {"layer.weight": big}))
    # Default refused without allow_requant
    with pytest.raises(ValueError, match="allow_requant=True"):
        stream(b, Scheme("fp16", 16))
    # Even with allow_requant=True, finite -> inf must abort cleanly!
    arena = BufferedStreamingArena()
    with pytest.raises(ValueError, match="overflow"):
        b.stream_repack(b["layer.weight"], Slot(Scheme("fp16", 16)), arena, allow_requant=True)
    assert not arena._pending and not arena.committed_bytes

    huge = np.full((4, 8), np.finfo(np.float32).max, dtype=np.float32)
    b2 = WeightBundle(checkpoint(tmp_path / "huge.safetensors", {"layer.weight": huge}))
    arena2 = BufferedStreamingArena()
    with pytest.raises(ValueError, match="overflow"):
        b2.stream_repack(b2["layer.weight"], Slot(Scheme("bf16", 16)), arena2, allow_rounding_widen=True)
    assert not arena2._pending and not arena2.committed_bytes


def test_gpt_oss_3d_slice_fused(tmp_path):
    """P1 #4: slice_fused works on 3D [E, N, K] native GPT-OSS MXFP4 expert stacks."""
    rng = np.random.default_rng(6111)
    gu_blocks = rng.integers(0, 256, size=(2, 8, 4, 16), dtype=np.uint8)
    gu_scales = rng.integers(120, 134, size=(2, 8, 4), dtype=np.uint8)
    p = checkpoint(tmp_path / "gpt_oss_slice.safetensors", {
        "model.layers.0.mlp.experts.gate_up_proj_blocks": gu_blocks,
        "model.layers.0.mlp.experts.gate_up_proj_scales": gu_scales,
    })
    bundle = WeightBundle(p)
    gate, up = bundle.slice_fused("model.layers.0.mlp.experts.gate_up_proj", (4, 4))
    assert gate.shape == (2, 4, 128) and up.shape == (2, 4, 128)
    assert len(gate.parts) == 2 and len(up.parts) == 2
    r_g, o_g = stream(bundle, gate.scheme, entry=gate)
    r_u, o_u = stream(bundle, up.scheme, entry=up)
    assert r_g == Route.IDENTITY and r_u == Route.IDENTITY
    np.testing.assert_array_equal(
        o_g["codes"].reshape(2, 4, 4, 16), gu_blocks[:, :4]
    )
    np.testing.assert_array_equal(
        o_u["codes"].reshape(2, 4, 4, 16), gu_blocks[:, 4:]
    )
    np.testing.assert_array_equal(o_g["scales"].reshape(2, 4, 4), gu_scales[:, :4])
    np.testing.assert_array_equal(o_u["scales"].reshape(2, 4, 4), gu_scales[:, 4:])
    # Exact BF16 widening across both experts of the sliced gate projection
    r_bf, o_bf = stream(bundle, Scheme("bf16", 16), entry=gate)
    assert r_bf == Route.LOSSLESS_WIDEN
    full_bf = decode_packed(gate.scheme, PackedPlanes(
        codes=gu_blocks[:, :4].reshape(2, 4, 64), scales=gu_scales[:, :4]
    ))
    got_bf = (o_bf["codes"].view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(2, 4, 128)
    np.testing.assert_array_equal(got_bf.view(np.uint32), full_bf.view(np.uint32))


def test_mapped_quantized_evicts_chunks(tmp_path, monkeypatch):
    """P1 #5: mapped() calls madvise_dontneed incrementally during quantized validation."""
    from selkie import weight_bundle as wb
    calls = []
    monkeypatch.setattr(wb, "madvise_dontneed", lambda mm, off, n: calls.append((off, n)))
    p = checkpoint(tmp_path / "fp8_big.safetensors", {
        "layer.weight": np.full((384, 128), 0x38, dtype=np.uint8),
        "layer.weight_scale_inv": np.ones((3, 1), dtype=np.float32),
    })
    bundle = WeightBundle(p)
    with bundle.mapped() as views:
        assert "layer.weight" in views
        # 384 rows in 128-row chunks => at least 3 incremental DONTNEED calls BEFORE exit!
        assert len(calls) >= 3
