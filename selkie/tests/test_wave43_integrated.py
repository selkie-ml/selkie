"""CPU-only integration of streamed Q4 weights, scheduling and physical layouts."""
from dataclasses import replace
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.cuda_cute import decode_helpers, repack_q4 as cuda
from selkie.backends.metal4.repack_q4 import alias_apple_q4
from selkie.backends.rocm_hip.repack_q4 import repack_gfx942_mfma16
from selkie.backends.tpu_pallas.kernels.repack_q4 import repack_q4_tpu_numpy
from selkie.codegen.contraction_emitter import emit_contraction
from selkie.dsl import weight_spec_nbytes
from selkie.ir import ModelSpec, WeightPack, WeightSpec
from selkie.lower import contraction_schedule as cs
from selkie.lower.async_pipeline import pipeline_digest, plan_pipeline
from selkie.lower.atom_repack import atom_digest, build_atom_spec, repack_into, unpack_atom, unpack_into
from selkie.lower.contraction_ir import (
    CodecPackLayout, ContractionSchedule, ContractionSpec, EpilogueSpec, bitwise_equal_f32,
    decode_weights, reference_contract,
)
from selkie.model_sim import weight_nbytes
from selkie.pack import BufferedStreamingArena, StreamingArena, repack_weights, unpack_q4_g64
from selkie.repack_cache import RepackCache, build_manifest, cache_key
from selkie.tests.test_contraction_emitter import _run_pallas
from selkie.weight_stream import WeightStream


N, K = 128, 256
TILE = (4, 64, 128)
SCHEDULE = ContractionSchedule("REG_VEC", *TILE, 1, 4)
TARGETS = {
    "sm89_lop3_col4": "l4_sm89",
    "sm103_mma_lane": "b300_mig_sm103",
    "gfx942_mfma16": "gfx942",
    "apple_simdgroup_u4": "m5_ultra_apple10",
    "tpu_8x128_panel": "tpu_v6e_1",
}


def _stream(path, arena: StreamingArena):
    rng = np.random.default_rng(43)
    words = rng.integers(2**32, size=(N, K // 8), dtype="u4")
    scale, bias = rng.standard_normal((2, N, K // 64)).astype("f2")
    bias[0, 0] = -0.
    fields = dict(codes=words, scale=scale, bias=bias)
    header, body = {}, bytearray()
    for name, x in fields.items():
        header[name] = dict(dtype="U32" if name == "codes" else "F16", shape=x.shape,
                            data_offsets=[len(body), len(body) + x.nbytes])
        body.extend(x.tobytes())
    raw = json.dumps(header).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + body)
    stream = WeightStream(path)
    arena.reserve("source", {k: v.nbytes for k, v in stream.entries.items()}, alignment=16384)
    for name in fields:
        for offset, chunk, _ in stream.stream_tensor_chunks(name, chunk_bytes=193):
            arena.write_span("source", name, offset, chunk)
    arena.commit("source")
    assert stream.total_bytes_read == arena.committed_bytes == len(body)
    assert stream.peak_buffer_bytes == 193
    return tuple(arena["source"][name].view(x.dtype).reshape(x.shape) for name, x in fields.items())


def _tied_weights(src, atoms):
    owner = WeightSpec("embedding", (N, K), "q4_g64", 64, "fp16", repack_role="embedding")
    twin = replace(owner, name="twin", tied_to=owner.name)
    head = replace(twin, name="head", repack_role="lm_head")
    other = replace(head, name="other")
    model = ModelSpec("ties", N, K, 1, 4, 1, (WeightPack(0, "head_embed", (other, head, twin, owner)),),
                      (), (), (), ())
    layouts = {owner.name: atoms["sm89_lop3_col4"], twin.name: build_atom_spec("sm89_lop3_col4", N, K),
               head.name: atoms["sm103_mma_lane"], other.name: atoms["sm103_mma_lane"]}
    arena = BufferedStreamingArena()
    loads = []
    scratch = src[0].copy()

    def load(name):
        loads.append(name)
        if name == other.name:
            scratch.fill(0)
        elif name != owner.name:
            raise KeyError(name)
        return scratch, *src[1:]

    repack_weights(model, load, None, arena, repack_spec_fn=lambda w: layouts[w.name])
    assert loads == [owner.name, other.name, head.name] and not arena["other"][0].any()
    assert arena["twin"] is arena["embedding"]
    assert arena.committed_bytes == 3 * weight_spec_nbytes(owner)
    for a, b in zip(arena["twin"], arena["head"], strict=True):
        assert a.tobytes() == b.tobytes() and not np.shares_memory(a, b)
        assert not a.flags.writeable and not b.flags.writeable
    return arena


def _tune(root, atom):
    target = cs.get_target_descriptor(TARGETS[atom.atom])
    spec = ContractionSpec(4, N, K, atom.codec)
    plan = plan_pipeline(spec, TILE, target, atom=atom)
    assert plan.valid and plan.spec_digest == spec.digest()
    assert plan.atom_digest == atom_digest(atom)
    candidate = cs.ScheduleCandidate(SCHEDULE, atom_digest=plan.atom_digest, pipeline_plan=plan)
    key, _ = cs.build_cache_key(spec, target, atom_digest=atom_digest(atom),
                                pipeline_digest=pipeline_digest(plan))

    def tune(timer):
        return cs.autotune_contraction(spec, target, candidates=[candidate], timer_fn=timer,
                                       cache=cs.MicroAutotuneCache(root))

    first, hit = tune(lambda _: 12), tune(pytest.fail)
    assert not first.cache_hit and hit.cache_hit and hit.hit_source == "disk"
    assert first.request_id == hit.request_id == key
    assert first.winner == hit.winner and hit.winner.candidate == candidate
    return hit.winner.candidate


def _flow(root):
    path = root / "model.safetensors"
    arena = BufferedStreamingArena()
    src = _stream(path, arena)
    atoms = {name: build_atom_spec(name, N, K, meta_dtype="f16", bn=128, bk=128) for name in TARGETS}
    tied = _tied_weights(src, atoms)
    cache = RepackCache(root / "packed", verify_payload_sha256=True)
    for name, atom in atoms.items():
        winner = _tune(root / "timings", atom)
        data = tied["head" if name == "sm103_mma_lane" else "twin"]
        dst = arena.reserve(name, atom.storage_sizes)
        repack_into(atom, data, dst)
        arena.commit(name)
        if name.startswith("sm"):
            physical = cuda.repack_q4_buffer(atom, data, device="cpu")
        elif name == "apple_simdgroup_u4":
            alias_apple_q4(*src, arena=arena, name="apple", require_page_aligned=True)
            physical = arena["apple"]
            assert np.shares_memory(physical["scale"], src[1])
        elif name == "gfx942_mfma16":
            physical = {"packed": repack_gfx942_mfma16(*data, chunk_records=3)}
        else:
            physical = {"packed": repack_q4_tpu_numpy(*(a[None] for a in data))}
        manifest = build_manifest(path, arch_atom_id=name, codec=atom.codec.codec,
                                  atom_digest=winner.atom_digest, tensor_names=list(arena["source"]))
        key = cache_key(manifest)
        assert cache.lookup(key) is None
        cache.put(key, manifest, (physical[k] for k in dst))
        assert cache.get(key) == b"".join(arena[name].values())
        assert cache.lookup(cache_key(dict(manifest, atom_digest="0" * 64))) is None
        logical = unpack_atom(atom, arena[name])
        assert all(a.tobytes() == b.tobytes() for a, b in zip(logical, src, strict=True))
        assert bitwise_equal_f32(decode_weights(atom.codec, *logical), unpack_q4_g64(*src))
    linear = SimpleNamespace(op=SimpleNamespace(value="Linear"), attrs={"codec": "q4_g64"}, weights=("w",))
    weights = {"w": src}
    decode_helpers._prepare_q4(SimpleNamespace(ops=[linear]), weights, 1, (8, 9))
    assert b"".join(weights["w"]) == b"".join(arena["sm89_lop3_col4"].values())
    arena.seal()
    assert all(not plane.flags.writeable for name in atoms for plane in arena[name].values())


def test_stream_to_backends_without_torch(tmp_path, monkeypatch):
    monkeypatch.setenv("SELKIE_CUDA_ADA_PANEL", "1")
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from pathlib import Path
attempts = []
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {"torch", "jax", "mlx", "cuda"}:
            attempts.append(fullname)
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
from selkie.tests.test_wave43_integrated import _flow
_flow(Path(sys.argv[1]))
assert not attempts and "torch" not in sys.modules, attempts
""", str(tmp_path)], check=True)


def test_plan_identity_and_cliffs():
    target = cs.get_target_descriptor("gfx942")
    atom = build_atom_spec("gfx942_mfma16", N, K, mode="scale_only")
    spec = ContractionSpec(4, N, K, atom.codec)
    plan = plan_pipeline(spec, TILE, target, stages=1, atom=atom, min_occ=2)
    assert plan.stage_bytes == 4 * 128 * 2 + 64 * 2 * 36
    assert not plan_pipeline(spec, TILE, target, atom=build_atom_spec(atom.atom, N, K)).valid
    assert not plan_pipeline(spec, TILE, target, atom=atom, stages=1, sram_cap_bytes=5376).valid
    candidate = cs.ScheduleCandidate(SCHEDULE, atom_digest=plan.atom_digest, pipeline_plan=plan)
    for bad in (replace(candidate, atom_digest="x"),
                replace(candidate, pipeline_plan=replace(plan, atom_digest="")),
                replace(candidate, pipeline_plan=replace(plan, spec_digest="")),
                replace(candidate, pipeline_plan=replace(plan, spec_digest="x")),
                replace(candidate, schedule=replace(SCHEDULE, dequant_site="sram")),
                replace(candidate, compiler_report=cs.CompilerResourceReport(32, 0, 17000))):
        assert not cs.build_stratified_shortlist(spec, target, [bad])
    cache = cs.MicroAutotuneCache()
    keys = set()
    for choice in (candidate, replace(candidate, pipeline_plan=replace(plan, min_occ=1)),
                   replace(candidate, pipeline_plan=None),
                   replace(candidate, pipeline_plan=None, atom_digest=atom_digest(replace(atom, packer_version=2)))):
        result = cs.autotune_contraction(spec, target, candidates=[choice], cache=cache, timer_fn=lambda _: 1)
        assert not result.cache_hit and result.winner.candidate == choice
        keys.add(result.request_id)
    assert len(keys) == 4
    dual = replace(spec, rhs_up_layout=spec.rhs_layout, epilogue=EpilogueSpec("dual_swiglu"))
    tile = (4, 128, 128)
    schedule = ContractionSchedule("REG_VEC", *tile, 1, 4)
    for stages in (1, 2):
        p = plan_pipeline(dual, tile, target, atom=atom, stages=stages)
        cost = cs.estimate_schedule_cost(dual, schedule, target, pipeline_plan=p)
        assert cost.feasible == p.valid == (stages == 1)
        if stages == 2:
            assert "SRAM" in cost.reject_reason
            result = cs.autotune_contraction(dual, target, candidates=[cost.candidate],
                                             cache=cache, timer_fn=pytest.fail)
            assert result.winner is None and not result.receipts
    mig = cs.get_target_descriptor("b300_mig_sm103")
    p = plan_pipeline(spec, TILE, mig, min_occ=2)
    report = cs.CompilerResourceReport(32, 0, mig.sram_pool_bytes // 2)
    cost = cs.estimate_schedule_cost(spec, SCHEDULE, mig, pipeline_plan=p, compiler_report=report)
    assert cost.reject_reason == "below_min_occ" and cost.resident_tgs_core == 1
    tpu = cs.get_target_descriptor("tpu_v6e_1")
    panel = build_atom_spec("tpu_8x128_panel", N, K, bn=128, bk=128, mode="scale_only")
    p = plan_pipeline(spec, tile, tpu, atom=panel, stage_a=False, stages=1)
    assert p.stage_bytes == panel.records[0].record_stride_bytes
    report = cs.CompilerResourceReport(32, 0, p.configured_bytes - 1)
    assert not cs.estimate_schedule_cost(spec, schedule, tpu, pipeline_plan=p, compiler_report=report).feasible


@pytest.mark.parametrize("dtype", ["bf16", "f16"])
@pytest.mark.parametrize("mode", ["scale_only", "offset"])
def test_metadata_through_contraction(dtype, mode):
    atom = build_atom_spec("apple_simdgroup_u4", 4, 64, meta_dtype=dtype, mode=mode)
    layout = atom.records[0].src_meta
    assert layout.mode == mode and layout.plane_bit_offset(64) == 16
    q = np.full((4, 8), 0x76543210, np.uint32)
    s = np.array([1., -0., -2., .5], "f4").reshape(4, 1)
    s = (s.view("u4") >> 16).astype("u2") if dtype == "bf16" else s.astype("f2")
    data = (q, s) if mode == "scale_only" else (q, s, s[::-1].copy())
    w = WeightSpec("w", (4, 64), "q4_g64", 64, "fp16" if dtype == "f16" else dtype,
                   repack_role="scale_only" if mode == "scale_only" else "dense_q4")
    assert weight_spec_nbytes(w) == weight_nbytes(w) == sum(a.nbytes for a in data)
    if mode == "scale_only":
        with pytest.raises(ValueError, match="bias"):
            decode_weights(atom.codec, *data, s)
    spec = ContractionSpec(4, 4, 64, atom.codec, lhs_dtype="f32", epilogue=EpilogueSpec(out_dtype="f32"))
    if dtype == "bf16" or mode == "scale_only":
        assert cs.native_rejection(spec, replace(SCHEDULE, bm=16), "sm89")
    x = np.ones((4, 64), "f4")
    inputs = dict(x=x, w=q, scales=s)
    if mode == "offset":
        inputs["zeros"] = data[2]
    for backend in ("cuda", "hip", "metal", "pallas"):
        program = emit_contraction(spec, SCHEDULE, backend)
        assert program.launches[0].bindings == (*inputs, "out")
        if backend == "pallas":
            _run_pallas(program, inputs)
        else:
            assert ("ushort" if backend == "metal" else "uint16_t") + " *scales" in program.source
            load = "fp32(unsigned(scales[g]) << 16)" if dtype == "bf16" else "widen_half(scales[g])"
            assert load in program.source
    expected, _ = reference_contract(spec, x, unpack_q4_g64(*data), schedule=SCHEDULE)
    assert bitwise_equal_f32(inputs["out"], expected)


@pytest.mark.parametrize("dtype,one", [("f16", 0x3c00), ("bf16", 0x3f80)])
def test_raw_metadata_roundtrip(dtype, one):
    atom = build_atom_spec("sm89_lop3_col4", 4, 64, meta_dtype=dtype)
    raw = (np.full((4, 8), 0x11111111, "u4"), np.full((4, 1), one, "u2"),
           np.full((4, 1), 0x8000, "u2"))
    packed = cuda.repack_q4_buffer(atom, raw, device="cpu")
    back = cuda.repack_q4_buffer(atom, packed, inverse=True, device="cpu")
    assert bitwise_equal_f32(decode_weights(atom.codec, *back), np.ones((4, 64)))
    dst = tuple(np.empty_like(a) for a in raw)
    unpack_into(atom, packed, dst)
    assert all(a.tobytes() == b.tobytes() for a, b in zip(raw, dst, strict=True))


def test_sign_and_inverse_alias_guards():
    layout = CodecPackLayout("nvfp4", fp8_format="e4m3fnuz")
    codes = np.array([0xA2], "u1")
    assert bitwise_equal_f32(decode_weights(layout, codes, 127), [240., -240.])
    for byte in (128, 129, 255):
        with pytest.raises(ValueError, match="scale"):
            decode_weights(layout, codes, byte)
    words, meta = np.zeros((16, 8), "u4"), np.ones((16, 1), "f2")
    packed = repack_gfx942_mfma16(words, meta, -meta)
    with pytest.raises(ValueError):
        repack_gfx942_mfma16(packed, inverse=True, out=(words, meta, meta))
    assert np.all(meta == 1)
