"""Portable Wave 47 contracts and small, checkpoint-free Apple GPU probes."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import json
import math
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.metal4.hf_q4_engine import (
    HFQ4Episode, HFQ4Metal4Engine, HFQ4Weights, _config, counter_uniform, is_hf_q4_checkpoint,
    load_hf_q4_weights,
)
from selkie.backends.metal4.hf_q4_kernels import (
    BURST_RESULT, BURST_SEED, BURST_STATE, HFQ4Ctrl, _Program, build_hf_q4_program_spec,
    burst_flash_splits, weight_layout,
)
from selkie.backends.metal4.hf_q4_moe import select_dispatch
from selkie.backends.metal4.hf_q4_moe_kernels import emit_moe
from selkie.backends.metal4.runner_common import INDIRECT_GRID, IndirectGridRef, _op_spec
from selkie.backends.metal4.serve_adapter import _HFQ4MetalEngine
from selkie.serve.engine import EchoServeEngine, GenerationRequest
from selkie.serve.tokenizer import EchoTokenizer
from selkie.ir import AccessMode
from selkie.lower.execution_ir import BarrierKind, BufferBinding, LaunchNode


RAW = dict(model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"], hidden_size=2048,
           intermediate_size=6144, moe_intermediate_size=768, num_hidden_layers=48,
           num_attention_heads=32, num_key_value_heads=4, head_dim=128, num_experts=128,
           num_experts_per_tok=8, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[],
           vocab_size=151936, tie_word_embeddings=False, max_position_embeddings=40960,
           rms_norm_eps=1e-6, rope_theta=1e6, quantization=dict(bits=4, group_size=64),
           eos_token_id=111)


def _moe(**changes):
    tensors = {k+".weight": (None, {"dtype": "U32"}) for k in ("model.embed_tokens", "lm_head")}
    return _config(dict(RAW, **changes), tensors)


def test_layout():
    assert is_hf_q4_checkpoint(RAW)
    assert not is_hf_q4_checkpoint(dict(RAW, quantization={"bits": 8, "group_size": 64}))
    for change in (dict(shared_expert=True), dict(norm_topk_prob=False), dict(mlp_only_layers=[1]),
                   dict(decoder_sparse_step=2), dict(architectures=["Qwen3ForCausalLM"])):
        with pytest.raises(ValueError):
            _moe(**change)
    c = _moe()
    assert c.has_qk_norm and c.q_dim == 8*c.kv_dim == 4096 and not c.shared_expert
    sizes, tensors = weight_layout(c)
    assert len(tensors) == 1255 and sum(sizes.values()) == 17217875968
    assert sizes["router"] == 48 * 128 * 2048 * 4 == 50331648
    assert sum(v for k, v in sizes.items() if k.startswith("experts")) == 48*339738624
    assert sum(v[2] == "BF16" for v in tensors.values()) == 869
    assert sum(v[2] == "F32" for v in tensors.values()) == 48
    assert len(sizes) <= 31
    for layer in range(48):
        prefix = f"model.layers.{layer}."
        family, offset, dtype, shape = tensors[prefix + "mlp.gate.weight"]
        assert (family, dtype, shape) == ("router", "F32", (128, 2048))
        assert offset % 128 == 0 and offset < sizes[family]
        assert prefix + "mlp.gate.scales" not in tensors
        assert prefix + "mlp.gate.biases" not in tensors
        shapes = {"self_attn.q_proj": (4096, 2048),
                  "self_attn.k_proj": (512, 2048), "self_attn.v_proj": (512, 2048),
                  "self_attn.o_proj": (2048, 4096), "mlp.switch_mlp.gate_proj": (128, 768, 2048),
                  "mlp.switch_mlp.up_proj": (128, 768, 2048), "mlp.switch_mlp.down_proj": (128, 2048, 768)}
        for key, (*dims, k) in shapes.items():
            for suffix in ("weight", "scales", "biases"):
                family, offset, dtype, shape = tensors[prefix+key+"."+suffix]
                assert offset % 128 == 0 and offset < sizes[family]
                if layer == 47 and "switch" in key:
                    assert offset > 2**32
                assert (dtype, shape) == (("U32", (*dims, k//8)) if suffix == "weight" else
                                          ("BF16", (*dims, k//64)))


@pytest.mark.parametrize("nax", [False, True])
def test_full_tapes(nax, monkeypatch):
    monkeypatch.setenv("SELKIE_METAL_LANG_VERSION", "4.1" if nax else "4.0")
    monkeypatch.delenv("SELKIE_METAL_DISABLE_NAX", raising=False)
    kernels, plans, ids = build_hf_q4_program_spec(
        _moe(), max_batch=64, prefill_chunk=1024, bursts=True, grouped_min_rows=4, use_nax=nax)
    assert ("hf_gqa_split_1_nax" in kernels) == nax
    moe_nax = {k for k in kernels if k.startswith("hf_moe_") and k.endswith("_nax")}
    expected_nax = {
        f"hf_moe_{kind}_grouped_tm{tm}_nax" for kind in ("gate_up", "down") for tm in (16, 32)}
    assert moe_nax == (expected_nax if nax else set())
    assert "hf_moe_router_f32" in kernels and "hf_moe_router_q4" not in kernels
    assert all(("matmul2d" in spec["source"]) == k.endswith("_nax") for k, spec in kernels.items())
    for src in {k["source"] for k in kernels.values()}:
        assert "@" not in src and src.count("{") == src.count("}")
    assert ("decode_b1_grouped", 1) not in plans
    tiles = {"decode_b4": 4, "decode_b16": 16, "decode_b32": 16, "decode_b64": 16, "prefill_c1024": 32}
    assert all((plan+"_grouped", 1) in plans for plan in tiles)
    for (name, width), plan in plans.items():
        assert width == 1 and plan["slots"][ids["rcb"]]["nbytes"] == 256
        assert set(plan["wipe_slots"]) == {s["slot_id"] for s in plan["slots"] if s["storage"]}
        for key in ("burst_seed", "burst_state", "burst_result", "burst_stops", "indirect_grids",
                    "tile_routes", "tile_desc", "route_hist", "kv_k", "kv_v"):
            assert ids[key] in plan["wipe_slots"] and plan["slots"][ids[key]]["nbytes"] % 128 == 0
        assert plan["slots"][ids["tile_desc"]]["nbytes"] >= (1024*8//4+128)*8
        assert plan["slots"][ids["tile_routes"]]["nbytes"] >= (1024*8+128*(32 if nax else 4))*4
        tm = tiles.get(name.removesuffix("_grouped")) if nax else 4
        panel = 64 if tm != 4 else 4
        indirect, producers = 0, set()
        for epoch in plan["epochs"]:
            op, = epoch["ops"]
            kernel = op["kernel_id"]
            assert len(op["bindings"]) <= 30
            if kernel.startswith("hf_moe_router_"):
                assert kernel == "hf_moe_router_f32"
            if name == "decode_b1" and kernel.startswith(("hf_moe_gate_up_", "hf_moe_down_")):
                assert kernel.endswith("_gather_q4")
            if "indirect_grid" in op:
                kind, n = ("down", 2048) if indirect % 2 else ("gate_up", 768)
                assert kernel == f"hf_moe_{kind}_grouped_tm{tm}" + ("_nax" if tm != 4 else "")
                assert op["grid"][0] == n//panel
                assert op["threads"] == (256 if tm != 4 else 128, 1, 1)
                ref = op["indirect_grid"]
                assert epoch["pre_barrier"] == 2 and ref["producer_op_id"] in producers
                assert ref["slot_id"] == ids["indirect_grids"] and ref["byte_offset"] == indirect % 2 * 12
                indirect += 1
            if kernel.startswith(("hf_moe_grids", "hf_moe_compact_1blk")):
                prefix_prod = "hf_moe_grids" if name.startswith("prefill") else "hf_moe_compact_1blk"
                assert kernel == prefix_prod + (f"_tm{tm}" if tm != 4 else "")
                producers.add(op["op_id"])
        assert indirect == (96 if name.endswith("_grouped") else 0)
    assert select_dispatch("auto", 0, 64) == select_dispatch("auto", 1) == select_dispatch("auto", 3) == "gather"
    assert select_dispatch("auto", 4) == select_dispatch("auto", 1024) == "grouped_indirect"
    assert select_dispatch("auto", 1024, None) == "gather"
    assert select_dispatch("auto", 1024, 1024) == "grouped_indirect"
    with pytest.raises(ValueError):
        select_dispatch("invalid", 1)


def test_abi():
    assert BURST_SEED.size == BURST_RESULT.size == BURST_STATE.size == 128
    assert INDIRECT_GRID.size == 12 and INDIRECT_GRID.unpack(INDIRECT_GRID.pack(1, 0, 3)) == (1, 0, 3)
    ref = IndirectGridRef(2, 12, "producer")
    for value in (ref, asdict(ref), SimpleNamespace(**asdict(ref))):
        assert IndirectGridRef.normalize(value) == ref
    for args in ((1, 2, "p"), (-1, 0, "p"), (1, 0, "")):
        with pytest.raises(ValueError):
            IndirectGridRef(*args)
    assert counter_uniform(4, 0, 9) == counter_uniform(4, 0, 9) != counter_uniform(4, 1, 9)


def test_indirect_serialization():
    @dataclass(frozen=True)
    class Launch(LaunchNode):
        indirect_grid: object = None

    ref = IndirectGridRef(2, 4, "make")
    producer = Launch("make", "make", (1, 1, 1), (32, 1, 1), 0,
                      (BufferBinding(0, 2, 0, AccessMode.WRITE, 16),))
    op = Launch("run", "run", (4, 1, 1), (32, 1, 1), 0, (), indirect_grid=ref)

    def serialize(node=op, segment="direct", size=16, storage=1, barrier=BarrierKind.DEVICE_RAW):
        slots = [None, None, dict(storage=storage, nbytes=size)]
        plan = SimpleNamespace(rcb_slot=0, out_slot=1, epochs=[SimpleNamespace(ops=[producer]),
                               SimpleNamespace(ops=[node], pre_barrier=barrier)],
                               segments=[SimpleNamespace(start_epoch=0, end_epoch=2, kind=segment)])
        return _op_spec(node, {}, plan, slots)

    for value in (ref, asdict(ref), SimpleNamespace(**asdict(ref))):
        spec = serialize(replace(op, indirect_grid=value))
        assert spec["grid_policy"] == "indirect_threadgroups" and spec["indirect_grid"] == asdict(ref)
    for args in (dict(segment="icb"), dict(storage=0), dict(size=15), dict(barrier=BarrierKind.EXEC_WAR),
                 dict(node=replace(op, dispatch_threads=True))):
        with pytest.raises(ValueError):
            serialize(**args)
    for invalid in (replace(ref, slot_id=0), replace(ref, slot_id=1), replace(ref, producer_op_id="late")):
        with pytest.raises(ValueError):
            serialize(replace(op, indirect_grid=invalid))


@pytest.mark.parametrize("pos,k,pages", [(254, 8, 2), (255, 16, 2), (4090, 8, 17), (255, 1, 1)])
def test_flash(pos, k, pages):
    assert burst_flash_splits([0, pos], k, 8192) == pages


class _FakeBurst:
    """Independent device model for testing host ownership and publication."""
    def open_episode(self, program, bindings):
        return object()

    def submit_burst(self, ep, width, rcb, k, inputs, kind, init, advance, profile):
        assert width == 1 and len(rcb) == 256 and (init, advance) == ("burst_init", "burst_advance")
        seed, stops = inputs[0], np.frombuffer(inputs[1], "<u4").tolist()
        self.result = bytearray()
        for token, pos, rows, bucket, steps, limit, size, eos_at, valid, cap in BURST_SEED.iter_unpack(seed):
            assert steps == k and size == len(stops) and rows <= bucket
            assert kind == f"decode_b{bucket}"
            ids, reason = [], 0
            for _ in range(k):
                if len(ids) == limit or pos >= cap:
                    reason = 3 if len(ids) == limit else 4
                    break
                token = (token+1) % valid
                pos += 1
                ids.append(token)
                if token in stops:
                    reason = 1 if stops.index(token) < eos_at else 2
                    break
            self.result.extend(BURST_RESULT.pack(token, pos, len(ids), reason, *ids, *([0]*(16-len(ids)))))
        return dict(ticket_id=7, cpu_encode_us=10)

    def try_collect_burst(self, ep, ticket):
        return None

    def wait_burst(self, ep, ticket):
        return dict(hw_gpu_ms=3)

    def read_slot_range(self, ep, slot, offset, size):
        assert slot == 2 and len(self.result) == size
        return self.result


def _episode():
    slots = dict(burst_seed=0, burst_stops=1, burst_result=2)
    engine = SimpleNamespace(ext=_FakeBurst(), config=_moe(), prefill_chunk=64, moe_dispatch="auto",
                             grouped_min_rows=None, moe_dispatch_counts={"gather": 0, "grouped_indirect": 0})
    return HFQ4Episode(engine, 4, 32, (None, None, slots, (), 0))


@pytest.mark.parametrize("k", [1, *range(4, 17)])
def test_ticket(k):
    ep = _episode()
    ticket = ep.submit_decode_burst([109, 0, 110], k=k, max_new_tokens=3, stop_token_ids=(1,))
    assert ep.try_collect_burst(ticket) is None
    for action in (ep.close, ep.reset_batch_pos, lambda: ep.submit_decode_burst(0), lambda: ep.step_ar(0)):
        with pytest.raises(RuntimeError, match="burst"):
            action()
    with pytest.raises(ValueError):
        ep.wait_burst(replace(ticket))
    r = ep.wait_burst(ticket)
    assert r.produced_counts == r.next_positions == (min(2, k), 1, 1)
    assert r.stop_reasons == ("eos" if k > 1 else "burst", "stop", "eos")
    assert (r.commit_count, r.inter_step_waits, r.readbacks) == (1, 0, 0)
    assert r.token_ids[2] == [111]+[-1]*(k-1)
    with pytest.raises(ValueError):
        ep.wait_burst(ticket)
    r = ep.step_decode_burst(110, ignore_eos=True, max_new_tokens=2)
    assert r.token_ids == [111, 112] and r.stop_reasons == ("length",)
    ep.reset_batch_pos(pos=1)
    assert ep.step_decode_burst(4, valid_vocab_size=5, k=1).token_ids == [0]
    ep._positions[0] = 31
    assert ep.step_decode_burst(4).stop_reasons == ("context",)
    assert ep.step_decode_burst(5).produced_counts == (0,)


def test_invalid_burst():
    ep = _episode()
    for kw in [dict(k=0), dict(k=True), dict(k=17), dict(stop_token_ids=[-1]),
               dict(valid_vocab_size=0), dict(max_new_tokens=-1), dict(stop_token_ids=range(257))]:
        with pytest.raises(ValueError):
            ep.submit_decode_burst(1, **kw)
    for tokens in ([], -1, 151936, [0]*5):
        with pytest.raises(ValueError):
            ep.submit_decode_burst(tokens)
    assert ep.step_decode_burst(3, max_new_tokens=0).produced_counts == (0,)


def test_serve():
    calls = []

    class Native:
        def open_episode(self, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            calls.append("close")

        def prefill(self, *args, **kwargs):
            calls.append("first")
            return SimpleNamespace(logits=np.eye(260)[[65]], argmax=[65])

        def step_decode_burst(self, token, **kw):
            calls.append(kw)
            return SimpleNamespace(token_ids=[256, 66, 67], produced_counts=(3,), status="ok")

        def step_ar(self, *args, **kwargs):
            calls.append("single")
            return SimpleNamespace(logits=np.eye(260)[[66]])

    engine = _HFQ4MetalEngine(EchoTokenizer(), "test", Native(), quant="q4", max_model_len=128)
    req = GenerationRequest([1], 4, temperature=0)
    stream = engine.generate(req)
    assert next(stream).token_id == 65 and calls == ["first"]
    assert next(stream).finish_reason == "stop" and 256 in calls[-1]["stop_token_ids"]
    stream.close()
    assert calls[-1] == "close"
    events = list(engine.generate(replace(req, ignore_eos=True, stop_token_ids=(66,), temperature=1, top_k=1)))
    assert [e.token_id for e in events] == [65, 256, 66] and events[-1].finish_reason == "stop"
    assert calls[-2]["stop_token_ids"] == (66,)
    for fallback in (replace(req, stop_strings=("AB",)), replace(req, temperature=0.8)):
        calls.clear()
        list(engine.generate(fallback))
        assert "single" in calls and calls[-1] == "close"
    calls.clear()
    cancel = Event()
    stream = engine.generate(req, cancel)
    next(stream)
    cancel.set()
    assert list(stream) == [] and calls == ["first", "close"]
    assert "".join(e.text_delta for e in EchoServeEngine().generate(req)) == "Echo"


def test_import_blocker():
    script = """
import sys
blocked = []
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('torch', 'mlx'):
            blocked.append(name)
            raise ImportError(name)
sys.meta_path.insert(0, Block())
from selkie.backends.metal4 import hf_q4_engine, hf_q4_moe, hf_q4_moe_kernels, runner, serve_adapter
import selkie.serve.engine
assert not blocked and not {'torch', 'mlx'}.intersection(sys.modules), blocked
print('ZERO_TORCH_MLX_OK')
"""
    assert "ZERO_TORCH_MLX_OK" in subprocess.check_output([sys.executable, "-B", "-c", script], text=True)
    print("ZERO_TORCH_MLX_OK")


class _ProbeProgram(_Program):
    """Compile production kernels plus deterministic KV and indirect side-effect counters."""

    def plan(self, rows, splits, **kwargs):
        super().plan(rows, splits, **kwargs)
        if not self.prefill:
            if rows == 4:
                self.epochs = []
                emit_moe(self, "model.layers.0.mlp.", "grouped_indirect")
                self.save_plan("grouped_decode")
            return
        for mode in ("gather", "grouped_indirect"):
            self.epochs = []
            emit_moe(self, "model.layers.0.mlp.", mode)
            self.save_plan(mode)
        self.epochs = []
        self.emit("probe_prediction", (1, 4, 1), 1, [("out", "*int", "out")],
                  "    out[row]=c.tokens[row]+1;")
        self.save_plan("probe")
        self.epochs = []
        producer = self.emit("probe_grid", (1, 1, 1), 1,
                             [("g", "*uint", "indirect_grids")], """
    g[0]=uint(c.tokens[0]); g[1]=uint(c.tokens[1]); g[2]=uint(c.tokens[2]);
""", row=None)
        self.emit("probe_count", (4, 5, 1), 1, [("out", "*atomic_uint", "out")],
                  "    atomic_fetch_add_explicit(out,1u,memory_order_relaxed);",
                  row=None, indirect=asdict(IndirectGridRef(self.ids["indirect_grids"], 0, producer)))
        self.save_plan("zero")


def _probe_spec(nax, wide=False):
    c = _moe(num_hidden_layers=1, hidden_size=128, intermediate_size=256, moe_intermediate_size=64,
             num_attention_heads=8, num_key_value_heads=1, vocab_size=128)
    if wide:
        c = replace(c, hidden_size=256, moe_intermediate_size=256)
    p = _ProbeProgram(c, 4, 272, 64, nax, bursts=True)
    kernels, plans, ids = p.build()
    return p, kernels, plans, ids


def _grid_rejections(ext, kernels, plans):
    # A tiny library keeps repeated parser-negative tests inexpensive.
    ks = {k: dict(kernels[k], source="#include <metal_stdlib>\nkernel void "+k+"() {}")
          for k in ("probe_grid", "probe_count")}
    for case in ("icb", "misaligned", "short", "alias", "rcb", "weight", "missing", "threads", "raw"):
        plan = deepcopy(plans["zero", 1])
        epoch = plan["epochs"][-1]
        op = epoch["ops"][0]
        ref = op["indirect_grid"]
        if case == "icb":
            plan["segments"][0]["kind"] = "icb"
        elif case == "threads":
            op["dispatch_threads"] = True
        elif case == "raw":
            epoch["pre_barrier"] = 1
        elif case == "missing":
            ref["producer_op_id"] = "missing"
        elif case in ("short", "misaligned"):
            ref["byte_offset"] = 120 if case == "short" else 1
        else:
            ref["slot_id"] = {"alias": plan["out_slot"], "rcb": plan["rcb_slot"], "weight": 0}[case]
        with pytest.raises(ValueError):
            ext.compile_program(ks, {1: plan})


def _bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u+0x7fff+((u >> 16) & 1)) >> 16).astype("<u2")


def _round(x):
    return (_bf16(x).astype(np.uint32) << 16).view(np.float32)


def _probe_weights(c):
    sizes, layout = weight_layout(c)
    buffers = {k: np.zeros(size, np.uint8) for k, size in sizes.items()}
    for name, (key, offset, dtype, shape) in layout.items():
        np_dtype = "<u4" if dtype == "U32" else "<f4" if dtype == "F32" else "<u2"
        a = np.ndarray(shape, np_dtype, buffer=buffers[key], offset=offset)
        if key.startswith("experts"):
            if dtype == "U32":
                a[:] = np.arange(1, 129, dtype=np.uint32)[:, None, None] % 16 * 0x11111111
            elif name.endswith("scales"):
                a[:] = _bf16(1/512 if key == "experts_up" else 1/256)
            else:
                a[:] = _bf16(-1/512)
            if c.hidden_size == 256:
                if dtype == "U32":
                    a[:] ^= (np.arange(32, dtype=np.uint32) * 0x1234567)
                elif name.endswith("scales"):
                    a[:] = _bf16(np.arange(1, 5)/1024)
                else:
                    a[:] = _bf16(np.arange(4)/2048)
        elif key == "router" and name.endswith("gate.weight"):
            # Positive rows select 0..7, negative rows select 120..127.
            if dtype == "F32":
                a[8:, 0] = -0.5
                a[120:, 0] = -1.0
            else:
                a[8:, 0] = _bf16(-0.5)
                a[120:, 0] = _bf16(-1.0)
        elif key == "norms":
            a[:] = _bf16(1.)
    return HFQ4Weights(c, buffers, None)


def test_four_shard_upload(tmp_path):
    c = _probe_spec(False)[0].c
    raw = dict(RAW, **asdict(c))
    (tmp_path/"config.json").write_text(json.dumps(raw))
    weights = _probe_weights(c)
    sizes, layout = weight_layout(c)
    index = {}
    for i in range(4):
        path = tmp_path/f"model-{i}.safetensors"
        data, header = bytearray(), {}
        for key, (family, off, dtype, shape) in list(layout.items())[i::4]:
            index[key] = path.name
            length = math.prod(shape)*(4 if dtype in ("U32", "F32") else 2)
            header[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data)+length])
            data.extend(weights.buffers[family][off:off+length].tobytes())
        meta = json.dumps(header).encode()
        path.write_bytes(len(meta).to_bytes(8, "little")+meta+data)
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))

    class Buffer(bytearray):
        def seal(self):
            self.sealed = True

    ext = SimpleNamespace(device_info=lambda: dict(max_buffer_length=max(sizes.values())-1))
    with pytest.raises(ValueError, match="maxBufferLength"):
        load_hf_q4_weights(tmp_path, ext=ext)
    ext.device_info = lambda: dict(max_buffer_length=max(sizes.values()))
    ext.alloc_weight_buffer = Buffer
    ext.submit_burst = object()
    ext.compile_program = lambda kernels, plans, mode: plans
    uploaded = load_hf_q4_weights(tmp_path, ext=ext)
    assert uploaded.stats.shards_read == 4 and uploaded.stats.total_bytes == sum(sizes.values())
    for key, value in uploaded.buffers.items():
        assert value.sealed and value == weights.buffers[key].tobytes()
    for shared in (False, True):
        engine = HFQ4Metal4Engine(uploaded, ext=ext, max_batch=4, max_seq_len=272, shared_kv=shared)
        plans, bindings, ids, wipe, _ = engine._compile(4, 272)
        assert all(tuple(plan["wipe_slots"]) == wipe for plan in plans.values())
        for name in ("kv_k", "kv_v"):
            assert bindings[ids[name]][1] == ("shared" if shared else "private")
        assert bindings[ids["burst_state"]][1] == "private"
        assert all(bindings[ids[k]][1] == "shared" for k in ("burst_seed", "burst_stops", "burst_result"))


def run_metal_smoke(ext, nax, wide=False):
    p, kernels, plans, ids = _probe_spec(nax, wide)
    if not wide:
        _grid_rejections(ext, kernels, plans)
    engine = HFQ4Metal4Engine(_probe_weights(p.c), ext=ext, max_batch=4, max_seq_len=272,
                              prefill_chunk=64, use_nax=nax, shared_kv=True, grouped_min_rows=None)
    # Keep the production KV writer and substitute only B=4's final argmax.
    plans["decode_b4", 1]["epochs"][-1]["ops"] = plans["probe", 1]["epochs"][0]["ops"]
    program = ext.compile_program(kernels, plans)
    slots = plans["zero", 1]["slots"]
    mutable = tuple(s["slot_id"] for s in slots if s["storage"])
    bindings = {i: (("owned", "private" if k == "burst_state" else "shared", None)
                    if i in mutable else ("weight_buf", engine._buffers[k], None)) for k, i in ids.items()}
    spec = program, bindings, ids, mutable, sum(slots[i]["nbytes"] for i in mutable)
    with HFQ4Episode(engine, 4, 272, spec) as ep:
        handle = ep._live()

        def read(name, n, dtype="<u4"):
            i, off = p.locations[name]
            return np.frombuffer(ext.read_slot_range(handle, i, off, n*np.dtype(dtype).itemsize), dtype)

        def write(name, data):
            i, off = p.locations[name]
            ext.write_slot_range(handle, i, off, data)

        def run(name, ctrl):
            write("ctrl", ctrl.pack(64))
            ext.submit(handle, 1, ep._rcb, plan_kind=name)

        if wide:
            rows = 61
            ctrl = HFQ4Ctrl(seq_len=rows, pos=tuple(range(rows)), max_len=272)
            x = (1 + np.arange(rows*256) % 31)/128
            write("normalized", _bf16(x).tobytes())
            outputs = []
            for mode in ("gather", "grouped_indirect"):
                for name in ("expert_hidden", "expert_out"):
                    write(name, bytes(rows*8*256*2))
                write("hidden", bytes(rows*256*2))
                run(mode, ctrl)
                bits = read("hidden", rows*256, "<u2").astype(np.uint32)
                outputs.append((bits << 16).view(np.float32))
            assert np.isfinite(outputs[0]).all() and outputs[0].any()
            np.testing.assert_allclose(outputs[1], outputs[0], atol=1e-6, rtol=.01)
            return

        for grid in ((0, 0, 0), (0, 5, 1), (2, 1, 0), (3, 2, 1)):
            write("out", bytes(4))
            run("zero", HFQ4Ctrl(tokens=grid, max_len=272))
            assert read("out", 1)[0] == math.prod(grid)
        with pytest.raises(ValueError):
            ext.submit(handle, 1, ep._rcb, plan_kind="zero", grid_overrides={"1_probe_count": (1, 1, 1)})

        for stop in (1, 2, 7, 8, None):
            for row in range(4):
                ep.reset_batch_pos(row)
            for key in ("kv_k", "kv_v"):
                write(key, b"\x5a"*(272*4*128*2))
            ticket = ep.submit_decode_burst([0, 20, 40, 60], stop_token_ids=() if stop is None else (stop,))
            with pytest.raises(RuntimeError):
                ext.read_slot_range(handle, ids["out"], 0, 4)
            with pytest.raises(RuntimeError):
                ext.close_episode(handle)
            r = ep.try_collect_burst(ticket) or ep.wait_burst(ticket)
            assert r.produced_counts == (stop or 8, 8, 8, 8)
            for key in ("kv_k", "kv_v"):
                kv = read(key, 4*272*128, "<u2").reshape(4, 272, 128)
                for row, count in enumerate(r.produced_counts):
                    assert np.all((kv[row, :count] & 0x7fff) == 0)
                    assert np.all(kv[row, count:] == 0x5a5a)
        ep.reset_batch_pos()
        assert ep.step_decode_burst(1, valid_vocab_size=97).token_ids == [0]*8
        ep.prefill([0]*254, start_pos=0)
        assert ep.step_decode_burst(1, k=16).next_positions == (270,)
        assert ep.step_decode_burst(1).produced_counts == (2,)
        for row in range(4):
            ep.reset_batch_pos(row)
        assert ep.step_decode_burst([110, 109]).stop_reasons == ("eos", "eos")
        assert ep.step_decode_burst([110, 109], ignore_eos=True).produced_counts == (8, 8)

        # Force two histogram blocks and a partial final tile for every winner.
        rows = 61
        ctrl = HFQ4Ctrl(tokens=(0,)*rows, pos=tuple(range(rows)), seq_len=rows, max_len=272)
        x = np.arange(1, rows+1, dtype=np.float32)[:, None]/64
        write("normalized", _bf16(np.repeat(x, 128, axis=1)).tobytes())

        def reference(values, experts):
            q = ((experts+1) % 16).astype(np.float32)
            w = q/256-1/512
            g = _round(values*128*w)
            u = _round(values*128*(q/512-1/512))
            mid = _round(g/(1+np.exp(-g))*u)
            return _round(_round(mid*64*w).mean(axis=1))

        expected = reference(x, np.arange(8))
        for mode in ("gather", "grouped_indirect"):
            write("hidden", bytes(rows*128*2))
            run(mode, ctrl)
            logits = read("router_logits", rows*128, "<f4").reshape(rows, 128)
            np.testing.assert_array_equal(logits[:, [0, 8, 127]], x*np.array([0, -.5, -1]))
            np.testing.assert_array_equal(read("topk_ids", rows*8), np.tile(np.arange(8), rows))
            # Summing eight equal softmax probabilities can round in FP32.
            np.testing.assert_allclose(read("topk_weights", rows*8, "<f4"), 1/8, rtol=3e-7)
            out = (read("hidden", rows*128, "<u2").astype(np.uint32) << 16).view(np.float32)
            np.testing.assert_allclose(out, np.repeat(expected, 128), atol=1e-6, rtol=.01)
        grids = [1, 16, 1, 2, 16, 1] if nax else [16, 128, 1, 32, 128, 1]
        np.testing.assert_array_equal(read("indirect_grids", 6), grids)
        np.testing.assert_array_equal(read("route_counts", 128), [rows]*8 + [0]*120)
        tm = 32 if nax else 4
        desc = read("tile_desc", grids[1]*2).reshape(8, -1, 2)
        np.testing.assert_array_equal(desc[:, :, 0], np.repeat(np.arange(8)[:, None], 64//tm, axis=1))
        np.testing.assert_array_equal(desc[:, :, 1], np.tile([tm]*(64//tm-1)+[rows % tm], (8, 1)))
        routes = read("tile_routes", grids[1]*tm).reshape(8, -1)
        np.testing.assert_array_equal(routes[:, :rows],
                                      np.arange(rows*8).reshape(rows, 8).T)

        # Partial, non-uniform decode tiles. A stopped leading row must
        # neither enter the histogram nor overwrite its residual.
        x = np.array([[1], [.5], [-.25], [.75]], np.float32)
        write("normalized", _bf16(np.repeat(x, 128, axis=1)).tobytes())
        write("hidden", _bf16(np.repeat([[7], [0], [0], [0]], 128, axis=1)).tobytes())
        ctrl = HFQ4Ctrl(batch_size=4, active_batch=4, max_len=272, flags=4)
        write("ctrl", ctrl.pack(64) + np.array([1]+[0]*63, "<u4").tobytes())
        ext.submit(handle, 1, ep._rcb, plan_kind="grouped_decode")
        winners = np.arange(8) + np.array([[0], [120], [0]])
        np.testing.assert_array_equal(read("topk_ids", 32).reshape(4, 8)[1:], winners)
        np.testing.assert_array_equal(read("route_counts", 128), [2]*8+[0]*112+[1]*8)
        tm = 4
        routes = read("tile_routes", 16*tm).reshape(16, tm)
        np.testing.assert_array_equal(routes[:8, :2], np.arange(8)[:, None]+[8, 24])
        np.testing.assert_array_equal(routes[8:, 0], np.arange(16, 24))
        expected = np.r_[7, reference(x[1:], winners)]
        out = (read("hidden", 4*128, "<u2").astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_allclose(out, np.repeat(expected, 128), atol=1e-6, rtol=.01)
    assert ep.wipe_receipt["verify_zero_status"] == 0


@pytest.mark.parametrize("version,wide", [("4.0", False), ("4.1", False), ("4.1", True)])
def test_synthetic_metal(version, wide, monkeypatch):
    if sys.platform != "darwin":
        pytest.skip("requires Metal 4")
    from selkie.backends.metal4.build_ext import load_metal4_ext

    monkeypatch.setenv("SELKIE_METAL_LANG_VERSION", version)
    ext = load_metal4_ext()
    if not ext.device_info()["supports_metal4"]:
        pytest.skip("no Metal 4 device exposed")
    run_metal_smoke(ext, version == "4.1", wide)
