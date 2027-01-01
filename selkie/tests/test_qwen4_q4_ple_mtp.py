"""Indexed BF16 PLE tables with affine Q4 target and draft projections."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
import mmap
import os
from pathlib import Path
import platform
import subprocess
import sys
from threading import Event

import numpy as np
import pytest

from selkie.backends.metal4 import qwen4_plan as plan, runner, serve_adapter as adapter
from selkie.backends.metal4_nax import qwen4_engine as reference
from selkie.models.qwen4 import Qwen4Config, ShardedPLETable, ple_embedding_keys
from selkie.pack import pack_q4_g64
from selkie.serve import BackendUnavailableError, load_hf_model
from selkie.serve.hf_loader import _qwen4_fp32_source, check_qwen4_ple, validate_qwen4_ple_config
from selkie.tests.test_move1_wave61_e2e import _write_safetensors
from selkie.tests.test_qwen4_direct_m4 import _Allocator, metal
from selkie.tests.test_qwen4_ple import EOS, MULT, OFFSETS, PREFIX, SIZES, _StagingOracle, _fixture, _tiny, _write
from selkie.tests.test_qwen4_ple_mtp import PROMPT, _indexed, _manifest, _mock_metal
from selkie.weight_bundle import WeightBundle
from selkie.weight_stream import WeightStream


live = pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64",
                          reason="requires Apple Silicon Metal 4")
FAMILY = "qwen4_35b_a3b"


@pytest.mark.parametrize("quant", ["auto", "q4", "q4_g64", "bf16"])
def test_serve_quant(tmp_path, monkeypatch, quant):
    raw, names, _ = _indexed(tmp_path)
    codec = "bf16" if quant == "bf16" else "q4_g64"
    cap = adapter.supports_hf_family(FAMILY, quant, ple_layer_ids=[2], tensor_names=names)
    assert cap and cap.quant_format == codec
    assert adapter.accepts_checkpoint(tmp_path, raw, "bf16", quant)
    _mock_metal(monkeypatch)
    with load_hf_model(tmp_path, "auto", quant=quant, strict_backend=False) as loaded:
        assert loaded.has_ple and loaded.quant_format == codec and loaded.backend == "metal4"
        with closing(adapter.from_hf_bundle(loaded)) as engine:
            assert engine.has_mtp and engine._native.config.codec == codec
    with closing(adapter.create_serve_engine(tmp_path, quant=quant, max_model_len=32)) as engine:
        w = engine._native.weights
        assert engine.has_mtp and w.config.codec == codec
        for group in (w.target, w.draft):
            assert isinstance(group["l0.experts.down_proj"], tuple) == (codec == "q4_g64")


@pytest.mark.parametrize("quant", ["q4_g64", "bf16"])
def test_fp32_router_and_shared_gate(tmp_path, monkeypatch, quant):
    raw, names, draft = _indexed(tmp_path)
    target, _ = _fixture(_tiny())
    fp32 = {key: target.pop(key) for key in ("l0.router.weight", "l0.shared_expert_gate.weight")}
    _write(tmp_path/"text.safetensors", {k.replace("l1.ple.", PREFIX): v for k, v in target.items()})
    tensors = {key: draft[name] for key, (name, _) in _manifest(_tiny()).items()}
    for key in ("mtp.layers.0.mlp.gate.weight", "mtp.layers.0.mlp.shared_expert_gate.weight"):
        fp32[key] = tensors.pop(key)
    for shard in {names[k] for k in tensors}:
        _write(tmp_path/shard, {k: v for k, v in tensors.items() if names[k] == shard})
    shard = _write_safetensors(tmp_path/"routers.safetensors", fp32)
    names.update(dict.fromkeys(fp32, shard.name))
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=names)))
    assert {entry.dtype for entry in WeightStream(shard).entries.values()} == {"F32"}
    assert adapter.accepts_checkpoint(tmp_path, raw, "bf16", quant)
    _mock_metal(monkeypatch)
    with load_hf_model(tmp_path, "metal4", quant=quant, strict_backend=False) as loaded:
        assert loaded.source_format == "bf16" and loaded.quant_format == quant
    with closing(adapter.create_serve_engine(tmp_path, quant=quant, max_model_len=32)) as engine:
        assert engine.has_mtp and engine._native.config.codec == quant


def test_rejections_before_device_binding(tmp_path):
    raw, _, _ = _indexed(tmp_path)
    for codec in ("fp16", "q8"):
        assert not adapter.supports_hf_family(FAMILY, codec, ple_layer_ids=[2])
        with pytest.raises(BackendUnavailableError, match="PLE"):
            load_hf_model(tmp_path, "metal4", quant=codec, strict_backend=False)
        with pytest.raises(BackendUnavailableError):
            adapter.create_serve_engine(tmp_path, quant=codec)
    for backend in ("cpu_sme", "cuda_cute", "rocm_hip", "tpu_pallas"):
        with pytest.raises(BackendUnavailableError, match="PLE"):
            check_qwen4_ple(raw, backend, "q4")
        with pytest.raises(BackendUnavailableError, match="PLE"):
            load_hf_model(tmp_path, backend, quant="q4", strict_backend=False)
    text = raw["text_config"]
    for codec in (None, "bf16", "q4_g64"):
        assert validate_qwen4_ple_config(dict(text, expert_codec=codec), quant="q4") == 1
    for invalid in (dict(dtype="float16"), dict(expert_codec="q8")):
        with pytest.raises(BackendUnavailableError, match="PLE"):
            validate_qwen4_ple_config(dict(text, **invalid), quant="q4_g64")


def test_fp32_source_aliases():
    for suffix in ("", ".weight"):
        assert _qwen4_fp32_source("l0.router" + suffix)
        assert _qwen4_fp32_source("l0.shared_expert_gate" + suffix)
        assert not _qwen4_fp32_source("l0.delta_norm" + suffix)


def test_ple_requires_bf16_source_even_when_runtime_is_q4(tmp_path):
    raw, names, _ = _indexed(tmp_path)
    assert not adapter.accepts_checkpoint(tmp_path, raw, "q4_g64", "auto")
    for key in ("quantization", "quantization_config"):
        declaration = {key: {"bits": 4, "group_size": 64}}
        draft_only = dict(raw["text_config"], mtp=declaration)
        assert validate_qwen4_ple_config(draft_only, use_mtp=False) == 1
        with pytest.raises(BackendUnavailableError, match="quantization"):
            validate_qwen4_ple_config(draft_only, use_mtp=True)
        for bad in (raw | declaration, dict(raw, text_config=raw["text_config"] | declaration)):
            with pytest.raises(BackendUnavailableError, match="PLE"):
                check_qwen4_ple(bad, "metal4", "q4")
    with load_hf_model(tmp_path, "metal4", strict_backend=False) as loaded:
        assert loaded.source_format == "bf16" and loaded.quant_format == "q4_g64"
        with pytest.raises(BackendUnavailableError, match="PLE"):
            adapter.from_hf_bundle(replace(loaded, source_format="q4_g64"))

    # Replace just one backbone projection, without declaring quantization.
    target, _ = _fixture(_tiny())
    packed = pack_q4_g64(target.pop("l0.qkv.weight"))
    _write(tmp_path/"text.safetensors", {k.replace("l1.ple.", PREFIX): v for k, v in target.items()})
    planes = dict(zip(("l0.qkv.weight", "l0.qkv.scales", "l0.qkv.biases"), packed))
    shard = _write_safetensors(tmp_path/"affine.safetensors", planes)
    entries = WeightStream(shard).entries
    assert [entries[k].dtype for k in planes] == ["U32", "F16", "F16"]
    names.update(dict.fromkeys(planes, shard.name))
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=names)))
    assert WeightBundle(shard).entries["l0.qkv.weight"].scheme.format == "mlx_affine_g64"
    with pytest.raises(BackendUnavailableError, match="PLE.*packed source plane"):
        check_qwen4_ple(raw, "metal4", "auto", names=names)
    for source in ("bf16", "q4_g64"):
        assert not adapter.accepts_checkpoint(tmp_path, raw, source, "auto")
    with pytest.raises(BackendUnavailableError, match="PLE.*l0.qkv.weight"):
        validate_qwen4_ple_config(raw, directory=tmp_path)
    for quant in ("auto", "q4", "bf16"):
        with pytest.raises(BackendUnavailableError, match="PLE"):
            load_hf_model(tmp_path, "metal4", quant=quant, strict_backend=False)
        with pytest.raises(BackendUnavailableError, match="PLE"):
            adapter.create_serve_engine(tmp_path, quant=quant, max_model_len=32)


def test_draft_quantization_requires_mtp_opt_out(tmp_path, monkeypatch):
    raw, _, _ = _indexed(tmp_path)
    raw["text_config"]["mtp"]["quantization_config"] = {"bits": 4, "group_size": 64}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    _mock_metal(monkeypatch)
    with pytest.raises(BackendUnavailableError, match="quantization"):
        load_hf_model(tmp_path, "auto", use_mtp=True)
    with load_hf_model(tmp_path, "auto", use_mtp=False) as loaded:
        assert loaded.backend == "metal4"
        with closing(adapter.from_hf_bundle(loaded, use_mtp=False)) as engine:
            assert not engine.has_mtp


def test_ple_checks_draft_source_headers(tmp_path, monkeypatch):
    raw, names, _ = _indexed(tmp_path)
    name = "mtp.fc_hidden.weight"
    path = tmp_path/names[name]
    data = path.read_bytes()
    start = data.index(b'"BF16"', data.index(name.encode()))
    path.write_bytes(data[:start] + b'"F16" ' + data[start+6:])
    with pytest.raises(BackendUnavailableError, match="PLE.*mtp.fc_hidden.weight"):
        check_qwen4_ple(raw, "metal4", "auto", directory=tmp_path)
    assert adapter.accepts_checkpoint(tmp_path, raw, "bf16", "auto", use_mtp=False)
    _mock_metal(monkeypatch)
    with load_hf_model(tmp_path, "metal4", strict_backend=False, use_mtp=False) as loaded:
        with closing(adapter.from_hf_bundle(loaded, use_mtp=False)) as engine:
            assert not engine.has_mtp
    with closing(adapter.create_serve_engine(tmp_path, use_mtp=False, max_model_len=32)) as engine:
        assert not engine.has_mtp


@pytest.mark.parametrize("name", ["key_proj.weight", "norm_query.weight",
                                  "ple_embedding.ngram_embedding.shard_2.weight"])
def test_reject_fp16_ple_on_disk(tmp_path, name):
    raw, _, _ = _indexed(tmp_path)
    path = tmp_path / "text.safetensors"
    data = path.read_bytes()
    start = data.index(b'"BF16"', data.index((".ple."+name+'"').encode()))
    path.write_bytes(data[:start] + b'"F16" ' + data[start+6:])
    with pytest.raises(BackendUnavailableError, match="PLE"):
        validate_qwen4_ple_config(raw, directory=tmp_path, quant="q4")


def _precision(name):
    if name == "embed_tokens" or name.endswith((".ab", ".a.weight", ".b.weight", ".block_inject",
                                               ".delta_conv.weight", ".delta_norm.weight")):
        return "bf16"
    if "norm" in name or name.endswith((".A_log", ".dt_bias", ".router.weight", ".shared_expert_gate.weight")):
        return "float32"
    return "bf16" if ".ple." in name else "q4_g64"


@pytest.mark.parametrize("c", [_tiny(codec="q4_g64"), Qwen4Config(ple_layer_ids=(2,))], ids=["tiny", "35B"])
def test_every_projection(c):
    c, kinds, ple = plan._weight_config(c, None, None, ...)
    layout = plan._Layout(c, None, c.max_len, 32, 8)
    gates = routers = total = 0
    for side, shapes in enumerate(plan.native_shapes(c, kinds, ple)):
        for name, shape in shapes.items():
            dtype = _precision(name)
            quant = dtype == "q4_g64"
            assert plan.is_quantized(c, name, shape, True) == quant, name
            assert reference._use_q4(name, shape, c.codec, True) == quant, name
            assert plan.is_fp32(name) == (dtype == "float32"), name
            gates += name.endswith(".shared_expert_gate.weight")
            routers += name.endswith(".router.weight")
            prefix = "mtp." if side else ""
            parts = ((".words", "uint32"), (".scales", "float16"), (".biases", "float16")) if quant else (
                ("", dtype),)
            for suffix, storage in parts:
                slot = layout.slots[layout.ids[prefix+name+suffix]]
                assert slot.dtype == storage, name
                if side and name in ("embed_tokens", "lm_head"):
                    assert slot.slot_id == layout.ids[name+suffix]
                else:
                    total += slot.nbytes
    assert routers == gates == c.layers+1
    assert not plan.is_quantized(c, "lm_head", (c.vocab, c.d_model), False)
    assert not reference._use_q4("lm_head", (c.vocab, c.d_model), c.codec, False)
    if c.layers == 40:
        assert c.split_ngram_parts == 128 and total/2**30 == pytest.approx(19.596, abs=.001)


class _PackingAllocator(_Allocator):
    def __init__(self):
        super().__init__()
        self.packed = []

    def pack_q4_g64_bf16_weights(self, value):
        assert value.flags.c_contiguous and value.dtype == np.uint16
        self.packed.append(value.shape)
        return plan._upload(pack_q4_g64(_float(value)), self.alloc_weight_buffer)


def _float(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


@pytest.mark.parametrize("head", [True, False])
def test_stream_fused_bf16_once_and_standalone_draft(tmp_path, head):
    raw, names, _ = _indexed(tmp_path)
    c, kinds, ple = plan._weight_config(raw, "q4_g64", None, ...)
    ext = _PackingAllocator()
    kwargs = dict(codec=c.codec, quantize_lm_head=head, ext=ext)
    w = plan.load_qwen4_native_weights(tmp_path, **kwargs)
    with closing(w.ple_table):
        expected = list(_fixture(c))
        assert w.draft["lm_head"] is w.target["lm_head"]
        assert isinstance(w.target["lm_head"], tuple) == head
        assert sum(ext.sizes) == w.stats.total_bytes
        packed = []
        for side, (dest, shapes, layout) in enumerate(zip((w.target, w.draft), plan.native_shapes(c, kinds, ple),
                                                         (kinds, ("full_attention",)))):
            plan._fuse_projections(expected[side], layout, np)
            for name, shape in shapes.items():
                if side and name in ("embed_tokens", "lm_head"):
                    continue
                source = expected[side][name]
                dtype = "bf16" if name == "lm_head" and not head else _precision(name)
                if dtype == "q4_g64":
                    packed.append(shape)
                    for actual, ref in zip(dest[name], pack_q4_g64(source), strict=True):
                        assert actual.sealed and actual == ref.tobytes(), name
                else:
                    if dtype == "bf16":
                        source = (source.view(np.uint32) >> 16).astype(np.uint16)
                    elif "norm" in name:
                        source = source + 1.
                    assert dest[name].sealed and dest[name] == source.tobytes(), name
        assert sorted(ext.packed) == sorted(packed)
        draft, count = plan._load_qwen4_draft_weights(tmp_path, raw, names, c, kinds, ple, **kwargs)
        assert count == 31 and draft == {k: v for k, v in w.draft.items() if k not in plan._SHARED_WEIGHTS}


def _pack_cases():
    x = np.random.default_rng(7).standard_normal((3, 2732, 128), dtype=np.float32)
    raw = (x.view(np.uint32) >> 16).astype(np.uint16)
    groups = raw.reshape(-1, 64)
    groups[0] = 0xc000
    groups[1] = [0, 1]*32
    groups[2] = [0x3f80, 0x3f81]*32  # FP16 lattice, estimated scale misses the high endpoint.
    groups[256] = [0x3900, 0x3901]*32
    groups[-1] = [0xbf80, 0xbf81]*32
    return raw


def _check_pack(pack):
    raw = _pack_cases()
    expected = pack_q4_g64(_float(raw), scale_dtype=np.float16)
    assert expected[1].flat[1] == np.finfo(np.float16).smallest_subnormal
    assert expected[1].flat[2] != np.float16(2**-7/15)
    for actual, ref in zip(pack(raw), expected, strict=True):
        assert memoryview(actual).cast("B") == memoryview(ref).cast("B")
    for bits in (0x7fc0, 0x7f80, 0xff80, 0x4780):
        with pytest.raises(ValueError, match="nonfinite|overflow"):
            pack(np.full(64, bits, np.uint16))
    with pytest.raises(ValueError, match="overflow"):
        pack(np.array([0, 0x4980]*32, np.uint16))
    with pytest.raises(ValueError):
        pack(np.zeros(65, np.uint16))


def test_chunked_packing(monkeypatch):
    def bounded(x, **kwargs):
        assert x.dtype == np.float32 and x.size <= 2**20
        return pack_q4_g64(x, **kwargs)

    monkeypatch.setattr("selkie.pack.pack_q4_g64", bounded)
    _check_pack(plan._pack_bf16)


@live
def test_sealed_metal_pack(metal):
    def pack(raw):
        result = metal.pack_q4_g64_bf16_weights(raw)
        assert len(result) == 3 and all(a.sealed and memoryview(a).readonly for a in result)
        return result

    _check_pack(pack)
    with pytest.raises(ValueError):
        pack(np.zeros(64, np.float32))
    with pytest.raises((ValueError, BufferError)):
        pack(np.zeros(128, np.uint16)[::2])


def test_ple_metadata_is_an_immutable_snapshot():
    metadata = [np.array(values, np.int64) for values in ([3, 5, 7], [11, 13], [0, 11])]
    with closing(ShardedPLETable.from_arrays(np.zeros((24, 2), np.uint16), *metadata, 127)) as table:
        tokens = [9, 5, 1]
        expected = table.hash(tokens, None)[0]
        for original, frozen in zip(metadata, (table.layer_multipliers, table.head_vocab_sizes, table.head_offsets)):
            assert not np.shares_memory(original, frozen)
            original.fill(0)
            with pytest.raises(ValueError, match="read-only"):
                frozen[0] = 1
        np.testing.assert_array_equal(table.hash(tokens, None)[0], expected)
        assert table.hash_rows_fast(tokens, None) == expected.ravel().tolist()


def test_scalar_hash_full_vocab_and_signed_wrap():
    # Supply the full geometry as a read-only broadcast, without allocating the 38 GiB table.
    shard = np.broadcast_to(np.uint16(0), (160003584, 128))
    for mult in (MULT, [2**63-1, 2**62-1, 2**61-1]):
        with closing(ShardedPLETable.from_arrays(shard, mult, SIZES, OFFSETS, EOS)) as table:
            tokens = [248319, 229171, EOS, EOS, 312, 208200, 361, EOS, 248011, 15]
            for parents in (None, np.array([-1, 0, 0, 1, 2, 3, 0, 6, 7, 1])):
                hist = [EOS, 248046]
                expected, _ = table.hash(tokens, hist, parents)
                assert table.hash_rows_fast(tokens, hist, parents) == expected.ravel().tolist()


def test_direct_rows_and_eof(tmp_path):
    meta, keys = ple_embedding_keys(1, 3)
    values, _ = _fixture(_tiny())
    idx = _write(tmp_path/"rows.safetensors", {k: values[k] for k in meta+keys})
    table = ShardedPLETable.from_safetensors_dir(tmp_path, idx, 1, 127, 3, 2, 64, 3)
    arrays = ShardedPLETable.from_arrays([values[k] for k in keys], *(values[k] for k in meta), 127)
    assert table._uniform_rows == 21 and table._row_bytes == 32
    rows = np.concatenate([values[k] for k in keys])
    events = []

    class Mapping:
        def __init__(self, mapping):
            self.mapping = mapping

        def madvise(self, advice, offset, length):
            assert offset % mmap.PAGESIZE == 0 and 0 < length <= len(self.mapping)-offset
            events.append("advise")
            if hasattr(self.mapping, "madvise"):
                self.mapping.madvise(advice, offset, length)

        def __getitem__(self, key):
            events.append("copy")
            return self.mapping[key]

    with closing(table), closing(arrays):
        table._direct = tuple((Mapping(m), *rest) for m, *rest in table._direct)
        ids = np.array([[0, 20, 21, 41], [42, 58, 59, 59]])
        assert table._direct[-1][1]+18*32 == table._direct[-1][-1]
        expected = (rows[ids].view(np.uint32) >> 16).astype(np.uint16).reshape(2, 64)
        np.testing.assert_array_equal(table.lookup_bf16_bits(ids), expected)
        if table._willneed is not None:
            assert events == ["advise"]*8 + ["copy"]*8
        table.prefetch_ids(ids.flat)
        for source in (table, arrays):
            for tokens, hist, parents in [([1], None, None), ([127, 4, 2], [21, 127], None),
                                          ([1, 127, 3, 4, 5, 7], [127, 5], [-1, 0, 0, 1, 2, -1])]:
                ids, _ = source.hash(tokens, hist, parents)
                assert source.hash_rows_fast(tokens, hist, parents) == ids.ravel().tolist()
                source.prefetch_tokens(tokens, hist, parents)
                ref = arrays.lookup_bf16_bits(ids)
                out = memoryview(bytearray(ref.nbytes))
                source.lookup_bf16_into(ids, out)
                assert out == ref.tobytes()
                source.hash_and_lookup_bf16_into(tokens, hist, out, parents)
                assert out == ref.tobytes()
            for bad in (-1, 60):
                with pytest.raises(ValueError, match="outside"):
                    source.lookup_bf16_into([0, 0, 0, bad], bytearray(128))
            with pytest.raises(ValueError):
                source.hash_rows_fast([1], None, [0])
            with pytest.raises(ValueError):
                source.lookup_bf16_into([1]*4, bytearray(127))
    for method, args in ((table.hash_rows_fast, ([1], None)), (table.prefetch_tokens, ([1], None)),
                         (table.prefetch_ids, ([1],)), (table.lookup_bf16_into, ([1]*4, bytearray(128)))):
        with pytest.raises(RuntimeError, match="Closed"):
            method(*args)


def test_rcb_fast_path(monkeypatch):
    block = plan.make_rcb(pos=3, tokens=(7,), max_ctx=32)
    raw = block.pack()
    assert runner._pack_control(raw) == (1, raw)
    with pytest.raises(ValueError):
        runner._pack_control(raw[:-1]+b"\x01")
    monkeypatch.setattr(runner, "_RCB_STRUCT", None)
    assert runner._pack_control(block) == (1, raw)
    for bad in (dict(kv_span=33), dict(ring_cursor=4), dict(flags=16), dict(_rsv0=1)):
        with pytest.raises(ValueError):
            runner._pack_control(replace(block, **bad))


def test_rcb_subclasses_and_shifted_vectors():
    class Unchecked(runner.RoundControlBlock):
        def __post_init__(self):
            pass

    class CorruptPadding(Unchecked):
        def pack(self):
            return super().pack()[:-1] + b"\x01"

    assert runner._pack_control(Unchecked()) == (1, Unchecked().pack())
    with pytest.raises(ValueError, match="padding"):
        runner._pack_control(CorruptPadding())
    for cls in (runner.RoundControlBlock, Unchecked):
        # The total field count still fits the struct, but the vector boundaries moved.
        for short, long in (("tokens", "anc"), ("anc", "row_pos"), ("row_pos", "tree_mask"),
                            ("tree_mask", "row_pos")):
            block = cls()
            object.__setattr__(block, short, getattr(block, short)[:-1])
            object.__setattr__(block, long, getattr(block, long)+(0,))
            with pytest.raises(ValueError, match="eight rows"):
                runner._pack_control(block)


def test_native_retirement_guards_both_gil_releasing_waits():
    # Check the lifetime guard on hosts where the Metal extension cannot run.
    source = Path(runner.__file__).with_suffix(".cpp").read_text()
    retire = source.split("void retire(", 1)[1].split("\n    }", 1)[0]
    close = source.split("PyObject *close_episode(", 1)[1].split("\n}", 1)[0]
    assert "int retiring = 0;" in source
    assert "++n;" in retire and "~RetireGuard() { --n; }" in retire
    assert retire.index("guard(retiring)") < retire.index("fence(event, ticket)") < retire.index("f->wait()")
    assert close.index("!s.bound->burst_ticket && !s.bound->retiring") < close.index("s.close()")


@pytest.fixture
def weights(tmp_path):
    _indexed(tmp_path)
    w = plan.load_qwen4_native_weights(tmp_path, ext=_PackingAllocator())
    with closing(w.ple_table):
        yield w


@pytest.mark.parametrize("pause_at", ["lookup", "publication", "prefetch"])
def test_close_waits_for_ple_copy_and_publication(weights, monkeypatch, pause_at):
    engine = plan.Qwen4NativeMetal4Engine(weights, ext=_StagingOracle())
    paused, resume, closing_started = Event(), Event(), Event()

    def pause():
        paused.set()
        assert resume.wait(5)

    def close():
        closing_started.set()
        return ep.close()

    with engine.open_episode() as ep, ThreadPoolExecutor(max_workers=2) as pool:
        if pause_at == "publication":
            dispatch = ep.dispatch

            def pause_after_dispatch(*args):
                receipt = dispatch(*args)
                pause()
                return receipt

            monkeypatch.setattr(ep, "dispatch", pause_after_dispatch)
        else:
            method = "prefetch_tokens" if pause_at == "prefetch" else "hash_and_lookup_bf16_into"
            original = getattr(weights.ple_table, method)

            def pause_before_lookup(*args):
                pause()
                original(*args)
                assert any(ep._ple_staging)

            monkeypatch.setattr(weights.ple_table, method, pause_before_lookup)
        if pause_at == "prefetch":
            root = engine.prefill(ep, [5, 6]).next_token
            step = pool.submit(engine._propose, ep, root, 3, False, False, False, False)
        else:
            step = pool.submit(engine.step_ar, ep, 7)
        try:
            assert paused.wait(5)
            wipe = pool.submit(close)
            assert closing_started.wait(5)
            assert not wipe.done() and not ep.closed
        finally:
            resume.set()
        result = step.result(timeout=5)
        if pause_at == "prefetch":
            assert result == ([7, 8, 9], None)
        else:
            assert result.next_token == 8
        assert wipe.result(timeout=5).verified_zero
    assert ep.closed and ep.pos == 0 and not weights.ple_table._borrowers
    assert not any(ep._ple_staging) and not ep._ple_token_hist.any()
    with pytest.raises(RuntimeError, match="closed"):
        engine.step_ar(ep, 9)


class _BatchOracle(_StagingOracle):
    def write_slot_range(self, ep, slot, offset, data):
        assert not ep["busy"]
        if next(iter(ep["program"].values()))["slots"][slot]["name"] == "ple_embed_in":
            assert isinstance(data, memoryview) and data.contiguous
        super().write_slot_range(ep, slot, offset, data)

    def read_slot_range(self, ep, *args):
        assert not ep["busy"]
        return super().read_slot_range(ep, *args)

    def commit_prepared(self, ep, ring, data, *, sync):
        assert not sync and ring == ep["ticket"] % 3
        return super().commit_prepared(ep, ring, data, sync=sync)


@pytest.mark.parametrize("pipeline", [True, False])
def test_batch_ring_and_isolation(weights, pipeline):
    ext = _BatchOracle()
    if not pipeline:
        ext.prepare_round = ext.commit_prepared = ext.wait = None
    engine = plan.Qwen4BatchedMetal4Engine(weights, ext=ext, max_batch=4)
    with engine.open_episode() as ep:
        ep.prefill(PROMPT, batch_idx=1)
        ep.prefill([2, 3], batch_idx=3)
        assert ep._positions == [0, len(PROMPT), 0, 2]
        for i in range(5):
            tokens = np.arange(i, i+4)
            ids, tail = weights.ple_table.hash(tokens[:, None], ep._ple_token_hist)
            result = ep.step_decode(tokens)
            assert result.gpu_ms == .1 and ext.staging[-1] == weights.ple_table.lookup_bf16_bits(ids).tobytes()
            np.testing.assert_array_equal(ep._ple_token_hist, tail)
        assert ep._positions == [5, len(PROMPT)+5, 5, 7]
        if pipeline:
            assert all(busy for _, busy in ext.specs[-5:])
            assert {r for r, _ in ext.specs[-5:]} == {0, 1, 2}
        else:
            assert not ext.specs
        with pytest.raises(ValueError):
            ep.step_decode([8], positions=[0])
        ep.step_decode([8])
        ep.reset_batch(2)
        assert ep._positions == [6, len(PROMPT)+5, 0, 7]
        np.testing.assert_array_equal(ep._ple_token_hist, [[4, 8], [4, 5], [127, 127], [6, 7]])
        ep.prefill([8, 9], batch_idx=1, start_pos=0)
        ep.reset_batch()
        assert ep._positions == [0]*4 and (ep._ple_token_hist == 127).all()
        assert any(ep._ple_staging)
    assert ep.close()["wipe_verified"] and not ep._ple_token_hist.any() and not any(ep._ple_staging)
    assert weights.ple_table._borrowers == 0


@pytest.mark.parametrize("fault", ["overlap", "commit", "wait", "receipt", "read", "reset", "prefill", "wipe"])
def test_batch_teardown(weights, fault):
    class Fail(_BatchOracle):
        drained = False

        def prepare_round(self, ep, *args, plan_kind, **kwargs):
            if ((fault == "overlap" and ep["busy"]) or (fault == "reset" and plan_kind == "reset_batch")
                    or (fault == "prefill" and plan_kind == "prefill_c8")):
                raise RuntimeError("prepare")
            return super().prepare_round(ep, *args, plan_kind=plan_kind, **kwargs)

        def commit_prepared(self, *args, **kwargs):
            if fault == "commit":
                raise RuntimeError("commit")
            return super().commit_prepared(*args, **kwargs)

        def wait(self, ep, seq):
            receipt = super().wait(ep, seq)
            self.drained = True
            if fault == "wait":
                raise RuntimeError("wait")
            if fault == "receipt":
                receipt["ticket_id"] += 1
            return receipt

        def read_slot_range(self, *args):
            if fault == "read":
                raise RuntimeError("read")
            return super().read_slot_range(*args)

        def close_episode(self, ep):
            receipt = super().close_episode(ep)
            if fault == "wipe":
                receipt["wipe_verified"] = False
            return receipt

    ext = Fail()
    ep = plan.Qwen4BatchedMetal4Engine(weights, ext=ext, max_batch=4).open_episode()
    with pytest.raises(RuntimeError):
        ep.step_decode([1, 2, 3, 4])
        if fault == "reset":
            ep.reset_batch(1)
        elif fault == "prefill":
            ep.prefill([1], batch_idx=1)
        elif fault == "wipe":
            ep.close()
    if fault == "overlap":
        assert ext.drained
    assert ep._episode is None and not ep._ple_token_hist.any() and not any(ep._ple_staging)
    assert not weights.ple_table._borrowers and not ep._positions
    if fault != "wipe":
        assert ep.close()["wipe_verified"]
    with pytest.raises(RuntimeError, match="Closed"):
        ep.step_decode([1])


@pytest.mark.parametrize("tree", [False, True])
def test_prefetch_precedes_wave_and_narrowing(weights, monkeypatch, tree):
    ext = _StagingOracle()
    engine = plan.Qwen4NativeMetal4Engine(weights, ext=ext, draft_shortlist_size=32, draft_fifo_cap=8)
    events = []
    prefetch, wave = weights.ple_table.prefetch_tokens, engine._wave

    def record(tokens, hist, parents=None):
        events.append((tuple(tokens), tuple(hist), parents))
        prefetch(tokens, hist, parents)

    def check(*args):
        assert events and events[-1] != "wave"
        events.append("wave")
        return wave(*args)

    monkeypatch.setattr(weights.ple_table, "prefetch_tokens", record)
    monkeypatch.setattr(engine, "_wave", check)
    with engine.open_episode() as ep:
        root = engine.prefill(ep, [5, 6]).next_token
        engine._propose(ep, root, 4, tree, True, False, False)
        assert events[0] == (((7, 8, 10), (5, 6), [-1, 0, 0]) if tree else ((7, 8), (5, 6), None))
    assert not any(ep._ple_staging) and ep.wipe_receipt.verified_zero
    if tree:
        ext.specs.clear()
        ext.preparations.clear()
        original = ext.read_output

        def narrow(ep):
            ctrl = plan.Qwen4Ctrl.unpack(original(ep))
            return replace(ctrl, target_p_top1=.1).pack()

        monkeypatch.setattr(ext, "read_output", narrow)
        out = engine.generate_tree_mtp([1], 15, max_m=8, use_shortlist=True)
        assert out.tokens == list(range(2, 17))
        i = ext.preparations.index(("mtp_wave_shortlist", 4))
        assert ext.specs[i][1] and ext.preparations[i+1] == ("target_vacr_shortlist", 4)


@pytest.fixture
def live_engine(tmp_path, metal):
    _indexed(tmp_path)
    w = plan.load_qwen4_native_weights(tmp_path, ext=metal, codec="q4_g64", use_mtp=True)
    with closing(w.ple_table):
        yield plan.Qwen4NativeMetal4Engine(w, ext=metal, draft_shortlist_size=32, draft_fifo_cap=8)


@live
@pytest.mark.parametrize("shortlist", [False, True])
def test_metal_ar_mtp_and_rollback(live_engine, shortlist):
    engine = live_engine
    common = dict(eos_ids=[], profile="hw")
    ar = engine.generate_ar(PROMPT, 12, **common)
    for generate, options in [(engine.generate_mtp, dict(num_draft=3)),
                              (engine.generate_tree_mtp, dict(max_m=4)),
                              (engine.generate_tree_mtp, dict(max_m=8))]:
        result = generate(PROMPT, 12, use_shortlist=shortlist, **common, **options)
        assert result.tokens == ar.tokens and result.telemetry["wipe_receipt"].verified_zero
        assert result.telemetry["gpu_ms_per_round"] > 0
    root, child, bonus = ar.tokens[:3]
    with engine.open_episode() as ep, engine.open_episode() as clean:
        engine.prefill(ep, PROMPT)
        engine.prefill(clean, PROMPT+[root, child])
        result = engine.step_verify_accept_commit_repair(
            ep, [root, (child+1)%128, child, (bonus+1)%128], parents=(-1, 0, 0, 2), use_shortlist=shortlist)
        assert tuple(result.accepted_path) == (0, 2) and result.next_token == bonus
        assert ep.pos == clean.pos and ep.draft_pos == clean.draft_pos
        for name in ("ple_conv_hist", "mtp.l0.kv", "mtp.l0.index_blocks", "mtp.l0.index_raw_tail"):
            assert ep.read(name) == clean.read(name)
        np.testing.assert_array_equal(ep._ple_token_hist, clean._ple_token_hist)
        np.testing.assert_array_equal(engine.step_ar(ep, bonus, capture_logits=True).logits,
                                      engine.step_ar(clean, bonus, capture_logits=True).logits)
    assert ep.wipe_receipt.verified_zero and not any(ep._ple_staging)


@live
def test_metal_batch_isolation(live_engine, metal):
    engine = plan.Qwen4BatchedMetal4Engine(live_engine.weights, ext=metal, max_batch=4)
    with engine.open_episode() as ep:
        assert ep._pipelined
        prompts = [PROMPT, [2], [3, 127, 4], [6, 7]]
        expected = []
        for row, prompt in enumerate(prompts):
            ep.prefill(prompt, batch_idx=row)
            with engine.open_episode() as single:
                single.prefill(prompt)
                expected.append([single.step_decode([i+row], capture_logits=True).logits[0] for i in range(4)])
        for i in range(4):
            out = ep.step_decode(range(i, i+4), capture_logits=True)
            np.testing.assert_array_equal(out.logits, np.array(expected)[:, i])
        ep.reset_batch(2)
        assert ep._positions == [len(PROMPT)+4, 5, 0, 6]
    assert ep.close()["wipe_verified"] and not any(ep._ple_staging)

    class FailedPrepare:
        def __getattr__(self, name):
            return getattr(metal, name)

        def prepare_round(self, episode, ring, *args, **kwargs):
            if ring == 1:
                raise RuntimeError("injected preparation failure")
            return metal.prepare_round(episode, ring, *args, **kwargs)

    failed = engine.open_episode()
    failed._ext = FailedPrepare()
    with pytest.raises(RuntimeError, match="injected"):
        failed.step_decode([1, 2, 3, 4])
    assert failed.close()["wipe_verified"] and not any(failed._ple_staging)


@live
@pytest.mark.skipif(not os.getenv("SELKIE_QWEN4_35B_DIR"), reason="requires the indexed 35B BF16 checkpoint")
def test_m5_ultra_35b_host_gap(metal):
    if "M5 Ultra" not in metal.device_info()["name"]:
        pytest.skip("latency budget is specific to M5 Ultra")
    directory = os.environ["SELKIE_QWEN4_35B_DIR"]
    w = plan.load_qwen4_native_weights(directory, ext=metal, codec="q4_g64", use_mtp=True)
    with closing(w.ple_table):
        assert w.config.layers == 40 and w.draft and len(w.ple_table.shards) == 128
        engine = plan.Qwen4NativeMetal4Engine(w, ext=metal)
        options = dict(profile="hw", eos_ids=[], max_len=256)
        gaps = {}
        for width in (1, 4, 8):
            # Different prefixes avoid warming the same sequence of PLE pages across modes.
            prompt = [width, *PROMPT]
            if width == 1:
                result = engine.generate_ar(prompt, 128, **options)
            else:
                result = engine.generate_tree_mtp(prompt, 128, use_shortlist=True, max_m=width, **options)
            t = result.telemetry
            assert t["wipe_receipt"].verified_zero
            gaps[width] = t["wall_ms_per_round"] - t["gpu_ms_per_round"]
        assert max(gaps.values()) <= .35, gaps


@pytest.mark.parametrize("device", ["mock", pytest.param("metal", marks=live)])
def test_framework_free_subprocess(tmp_path, device, request):
    if device == "metal":
        request.getfixturevalue("metal")
    _indexed(tmp_path)
    subprocess.run([sys.executable, "-B", "-c", """
import sys
class Block:
    def find_spec(self, name, *args):
        if name.partition('.')[0] in ('torch', 'mlx'):
            raise AssertionError('ZERO_IMPORT_' + name.upper())
sys.meta_path.insert(0, Block())
from contextlib import closing
from selkie.backends.metal4 import serve_adapter
if sys.argv[2] == 'mock':
    from selkie.tests.test_qwen4_ple_mtp import _mock_metal, pytest
    _mock_metal(pytest.MonkeyPatch())
with closing(serve_adapter.create_serve_engine(sys.argv[1], quant='auto', max_model_len=32)) as engine:
    assert engine.has_mtp and engine._native.config.codec == 'q4_g64'
    assert len(engine._native.generate_mtp([3, 4], 8, num_draft=3, eos_ids=[]).tokens) == 8
assert 'torch' not in sys.modules, 'ZERO_IMPORT_TORCH'
assert 'mlx' not in sys.modules, 'ZERO_IMPORT_MLX'
""", str(tmp_path), device], check=True)
