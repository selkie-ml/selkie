"""Wave 43 CPU coverage for streaming, physical identity and device layouts."""
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace as NS
import weakref

import numpy as np
import pytest

from selkie import verifier_core as verifier
from selkie.backends.cuda_cute import repack_q4 as cuda, sm103_kernels as sm
from selkie.backends.metal4 import repack_q4 as metal
from selkie.backends.rocm_hip import repack_q4 as hip
from selkie.ir import ModelSpec, OpNode, TensorSpec, WeightPack, WeightSpec
from selkie.lower.atom_repack import build_atom_spec, pack_atom, unpack_atom
from selkie.ops import OpKind
from selkie.pack import BufferedStreamingArena, repack_spec_key, repack_weights, unpack_q4_g64
from selkie.weight_stream import (WeightStream, aligned_buffer, check_alignment, require_alignment,
                                  safetensors_header_sha256, tensor_data_offset)


def model(*weights):
    return ModelSpec("weights", 8, 64, 1, 4, 1, (WeightPack(0, "head_embed", weights),),
                     (), (), (), ())


def data(n=32, g=3, e=None):
    rng = np.random.default_rng(43)
    prefix = (n,) if e is None else (e, n)
    codes = rng.integers(2**32, size=(*prefix, g*8), dtype="u4")
    scale, bias = (rng.standard_normal((*prefix, g)).astype("f2") for _ in range(2))
    bias.flat[0] = -0.
    return codes, scale, bias


def same(actual, expected):
    for x, y in zip(actual, expected, strict=True):
        assert x.flags.c_contiguous and x.tobytes() == y.tobytes()


@pytest.mark.parametrize("arch", ["sm89", "gfx942", "apple9", "apple10"])
@pytest.mark.parametrize("source_kind", ["mapping", "iterator", "callable"])
def test_tied_storage(arch, source_kind):
    w = WeightSpec("embed_tokens", (32, 192), "q4_g64", 64, "fp16", repack_role="embedding")
    twin = replace(w, name="same", tied_to=w.name)
    head = replace(twin, name="lm_head", repack_role="lm_head")
    assert len({repack_spec_key(x, arch=arch) for x in (w, twin, head)}) == 2
    src = data()
    source = {w.name: src}
    if source_kind == "iterator":
        source = iter(source.items())
    elif source_kind == "callable":
        source = source.get
    arena = BufferedStreamingArena()
    result, = repack_weights(model(head, w, twin), source, NS(schedule_arch=arch), arena,
                             copy_packed=False)
    assert result.layout_tag == ("apple_packed" if arch.startswith("apple") else arch + "_packed")
    assert arena["same"] is arena[w.name]
    same(arena[head.name], src)
    for orig, stored, other in zip(src, arena[w.name], arena[head.name]):
        assert np.shares_memory(orig, stored) == arch.startswith("apple")
        assert orig.flags.writeable and not stored.flags.writeable
        assert not np.shares_memory(stored, other)


def test_custom_spec_and_distinct_tied_source():
    w = WeightSpec("left", (1, 64), "f32")
    right = replace(w, name="right", tied_to=w.name)
    src = {"left": np.ones(w.shape, "f4"), "right": np.zeros(w.shape, "f4")}
    arena = BufferedStreamingArena()
    repack_weights(model(w, right), src, None, arena, repack_spec_fn=lambda x: x.name)
    assert arena["left"][0].all() and not arena["right"][0].any()


def test_raw_bf16_q4_linear():
    w = WeightSpec("w", (4, 64), "q4_g64", 64, "bf16", repack_role="dense_q4")
    op = OpNode("project", OpKind.Linear, ("x",), (TensorSpec("y", "f32", (1, 1, 4)),),
                ("w",), attrs=(("bias", False), ("codec", "q4_g64"), ("rot128", False),
                               ("segments", (4,)), ("softcap", 0.)))
    spec = replace(model(w), post_ops=(op,))
    src = np.resize(np.arange(16, dtype="f4"), w.shape) - 2
    arena = BufferedStreamingArena()
    repack_weights(spec, {"w": src}, None, arena)
    q, s, b = arena["w"]
    assert s.dtype == b.dtype == np.uint16 and np.all(s == 0x3f80)
    np.testing.assert_array_equal(unpack_q4_g64(q, s, b), src)
    with pytest.raises(ValueError, match="nonfinite"):
        repack_weights(spec, {"w": (q, np.full_like(s, 0x7fc0), b)}, None, BufferedStreamingArena())


def test_arena():
    arena = BufferedStreamingArena()
    with pytest.raises(ValueError):
        arena.reserve("bad", {"p": 1}, alignment=3)
    temp = weakref.ref(arena.reserve("x", {"p": 100})["p"])
    arena.abort("x")
    assert temp() is None and arena.committed_bytes == 0
    with pytest.raises(KeyError):
        arena["x"]
    p = arena.reserve("x", (("p", 8192),), alignment=1024)["p"]
    assert p.ctypes.data % 1024 == 0
    chunk = bytes(range(256))
    arena.write_span("x", "p", 256, chunk)
    for offset in (-1, 8192, 1, 256, 511):
        with pytest.raises(ValueError):
            arena.write_span("x", "p", offset, chunk)
    with pytest.raises(ValueError):
        arena.commit("x")
    for i in (0, *range(2, 32)):
        arena.write_span("x", "p", i*256, chunk)
    arena.commit("x")
    assert p.tobytes() == chunk*32 and arena["x"]["p"] is p
    arena.alias_view("other", "x", {"a": p[:256]})
    assert arena.peak_staging_bytes == 256 and arena.committed_bytes == p.size
    arena.seal()
    assert not p.flags.writeable and not arena["other"]["a"].flags.writeable
    with pytest.raises(ValueError):
        arena.reserve("late", {"p": 42})


def write(path, header, body=b""):
    raw = header if isinstance(header, bytes) else json.dumps(header).encode()
    raw += b" " * (-len(raw) % 256)
    framed = len(raw).to_bytes(8, "little") + raw
    path.write_bytes(framed + body)
    return framed


def entry(dtype, n, off, size):
    return dict(dtype=dtype, shape=[n], data_offsets=[off, off+size])


def test_headers_and_streaming(tmp_path):
    a, b = (tmp_path / (name + ".safetensors") for name in ("a", "b"))
    payload = bytes(range(256))*32 + b"end"
    header = {"large": entry("U8", len(payload), 0, len(payload))}
    raw = write(a, header, payload)
    assert safetensors_header_sha256(a) == sha256(raw).hexdigest()
    types = dict(U4=1, U8=2, I8=2, U16=4, U32=8, FP8=2, F8_E4M3=2, BF16=4,
                 F16=4, F32=8, I32=8, I64=16)
    off, header = 0, {}
    for key, size in types.items():
        header[key] = entry(key, 2, off, size)
        off += size
    write(b, header, bytes(off))
    index = tmp_path / "model.safetensors.index.json"
    files = dict.fromkeys(types, b.name)
    files["large"] = a.name
    index.write_text(json.dumps(dict(weight_map=files)))
    stream = WeightStream(tmp_path)
    assert {k: stream.entries[k].nbytes for k in types} == types
    where = tensor_data_offset(stream.entries["large"])
    assert where == len(raw) and where % 256 == 8
    for alignment in (16, 256, 16384):
        assert not check_alignment(where, alignment)
        with pytest.raises(ValueError, match="aligned"):
            require_alignment(where, alignment)
        with pytest.raises(ValueError, match="aligned"):
            WeightStream(a, strict_alignment=alignment)
    addresses = set()
    for offset, part, last in stream.stream_tensor_chunks("large", chunk_bytes=128, alignment=16384):
        addresses.add(part.ctypes.data)
        require_alignment(part.ctypes.data, 16384)
        assert part.tobytes() == payload[offset:offset+128]
        assert last == (offset + part.size == len(payload))
    assert len(addresses) == 1 and stream.peak_buffer_bytes == 128
    assert stream.total_bytes_read == len(payload)
    for limit in (63, (64 << 20) + 1):
        with pytest.raises(ValueError):
            next(stream.stream_tensor_chunks("large", chunk_bytes=limit))
    index.write_text(json.dumps(dict(weight_map=files), sort_keys=True))
    a.write_bytes(raw + bytes(len(payload)))
    assert safetensors_header_sha256(tmp_path) == stream.header_sha256
    index.write_text(json.dumps(dict(weight_map={"w": "../a.safetensors"})))
    with pytest.raises(ValueError, match="shard"):
        WeightStream(tmp_path)


@pytest.mark.parametrize("header,body", [
    (b'{"w": {}, "w": {}}', b""), ({}, b"trailing"),
    ({"a": entry("U4", 3, 0, 2)}, b"ab"), ({"a": entry("U32", 1, 0, 1)}, b"a"),
    ({"a": entry("U8", 1, 1, 1)}, b"ab"), ({"a": entry("U8", 2, 0, 2)}, b"a"),
    ({"a": entry("U8", True, 0, 1)}, b"a"), ({"a": entry("X", 1, 0, 1)}, b"a"),
])
def test_bad_headers(tmp_path, header, body):
    path = tmp_path / "a.safetensors"
    write(path, header, body)
    with pytest.raises(ValueError):
        WeightStream(path)
    path.write_bytes((100_000_001).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="length"):
        WeightStream(path)


@pytest.mark.parametrize("atom,fn,pack,source", [
    ("sm89_lop3_col4", cuda.repack_sm89_col4, sm.pack_panel, cuda.build_col4_source),
    ("sm103_mma_lane", cuda.repack_sm103_mma_lane, sm.pack_mma_panel, cuda.build_lane_source)])
@pytest.mark.parametrize("g", [1, 3, 32, 96])
def test_cuda(atom, fn, pack, source, g):
    spec = build_atom_spec(atom, 32, g*64)
    q, s, b = inputs = data(g=g)
    ref = pack_atom(spec, inputs)
    pair = np.stack((s, b), -1).view("u4").reshape(s.shape)
    physical = fn(q, pair, device="cpu")
    same(physical, ref.values())
    same(fn(*physical, inverse=True, device="cpu"), (q, pair))
    same(pack((q.view("u1"), s, b)), ref.values())
    actual = cuda.repack_q4_buffer(spec, inputs, device="cpu")
    same(actual.values(), ref.values())
    same(cuda.repack_q4_buffer(spec, actual, inverse=True, device="cpu"), unpack_atom(spec, ref))
    assert all(x in source() for x in ("forward", "inverse", "uint4"))
    if atom.startswith("sm103"):
        assert "tile[16*68]" in source() and "__syncthreads" in source()


def test_cuda_auto_and_scale_only(monkeypatch):
    def unavailable(self):
        raise RuntimeError("unavailable")
    monkeypatch.setattr(cuda.CudaRepackSession, "__enter__", unavailable)
    assert not cuda.cuda_available()
    spec = build_atom_spec("sm103_mma_lane", 32, 192, e=2, mode="scale_only")
    inputs = data(e=2)[:2]
    actual = cuda.repack_q4_buffer(spec, inputs)
    same(actual.values(), pack_atom(spec, inputs).values())
    same(cuda.repack_q4_buffer(spec, actual, inverse=True), inputs)
    with pytest.raises(RuntimeError):
        cuda.repack_q4_buffer(spec, inputs, device="cuda")
    actual["meta"][-1] ^= 128
    with pytest.raises(ValueError, match="pad"):
        cuda.repack_q4_buffer(spec, actual, inverse=True)


def test_expert_wire():
    spec = build_atom_spec("sm103_mma_lane", 128, 512, e=2, source_abi="expert")
    q, s, b = data(128, 8, 2)
    wire = q.view("u1"), s, b
    same(sm.pack_expert_lanes(wire, 128, 512), pack_atom(spec, wire).values())


def test_apple_identity():
    arena = BufferedStreamingArena()
    planes = []
    for i, x in enumerate(data()):
        if i:
            x = (x.astype("f4").view("u4") >> 16).astype("u2")
        arr = aligned_buffer(x.nbytes, 16384).view(x.dtype).reshape(x.shape)
        arr[:] = x
        planes.append(arr)
    assert metal.check_zero_copy_eligible(*planes)[0]
    views = metal.alias_apple_q4(*planes, arena=arena, require_page_aligned=True)
    ref = pack_atom(build_atom_spec("apple_simdgroup_u4", 32, 192), planes)
    same(views, ref.values())
    same(arena["apple_simdgroup_u4"].values(), ref.values())
    for x, y in zip(views, planes):
        assert np.shares_memory(x, y) and metal.is_page_aligned(x)
    shifted = [x[1:] for x in planes]
    assert not metal.check_zero_copy_eligible(*shifted)[0]
    with pytest.raises(ValueError, match="alignment"):
        metal.alias_apple_q4(*shifted, require_page_aligned=True)
    with pytest.raises(ValueError, match="col_panel64"):
        metal.alias_apple_q4(*planes, layout="col_panel64")


@pytest.mark.parametrize("chunk", [1, 4, 256])
def test_hip_records(chunk):
    spec = build_atom_spec("gfx942_mfma16", 32, 192)
    inputs = data()
    ref = pack_atom(spec, inputs)
    out = np.empty((2, 3, 576), "u1")
    physical = hip.repack_gfx942_mfma16(*inputs, chunk_records=chunk, out=out)
    assert physical is out and physical.tobytes() == ref["packed"].tobytes()
    logical = hip.repack_gfx942_mfma16(physical, inverse=True, chunk_records=chunk)
    same(logical, unpack_atom(spec, ref))
    assert all(x in hip.build_hip_repack_source() for x in ("forward", "inverse", "rec*144"))


def verify(w, names, sizes, mutable=()):
    plan = NS(physical=NS(model=model(w)))
    slots = {"w" + key: NS(nbytes=size, slot_id=i)
             for i, (key, size) in enumerate(zip(names, sizes, strict=True))}
    verifier._verify_weight_slots(plan, slots, dict.fromkeys(mutable))


@pytest.mark.parametrize("dtype", ["float16", "fp16", "bf16", "bfloat16", "float32", "f32"])
def test_q4_planes(dtype):
    w = WeightSpec("w", (32, 192), "q4_g64", 64, dtype)
    q, s, b = data()
    if dtype in ("bf16", "bfloat16"):
        s, b = ((x.astype("f4").view("u4") >> 16).astype("u2") for x in (s, b))
    elif dtype in ("float32", "f32"):
        s, b = s.astype("f4"), b.astype("f4")
    for src in ((q, s), (q, s, b)):
        arena = BufferedStreamingArena()
        repack_weights(model(w), {"w": src}, None, arena)
        same(arena["w"], src)
        assert np.isfinite(unpack_q4_g64(*src)).all()
        verify(w, (".words", ".scales", ".biases")[:len(src)], [x.nbytes for x in src])
    scale_only = replace(w, repack_role="scale_only")
    verifier.verify_model_spec(model(scale_only))
    verify(scale_only, ("",), (q.nbytes + s.nbytes,))
    with pytest.raises(ValueError):
        verify(scale_only, (".words", ".scales", ".biases"), (q.nbytes, s.nbytes, b.nbytes))
    with pytest.raises(ValueError):
        verify(w, ("",), (q.nbytes + s.nbytes,))
    with pytest.raises(ValueError):
        verify(w, (".words", ".scales"), (q.nbytes, s.nbytes - 1))
    with pytest.raises(ValueError):
        verify(w, (".words", ".scales"), (q.nbytes, s.nbytes), ("w.scales",))


@pytest.mark.parametrize("names", [(".words",), (".scales",), (".biases",), (".words", ".biases"),
                                   (".scales", ".biases"), (".words", ".scales", ".codes"),
                                   ("", ".words", ".scales")])
def test_partial_planes(names):
    with pytest.raises(ValueError):
        verify(WeightSpec("w", (32, 192), "q4_g64", 64), names, [99999]*len(names))
