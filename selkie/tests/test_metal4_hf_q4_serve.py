"""CPU checks for Metal 4 affine Q4 program generation and serving."""

import json
import math
import re
import struct
import sys
from dataclasses import asdict, replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from selkie import numpy_ref
from selkie.backends.metal4 import build_ext, qwen4_plan, serve_adapter
from selkie.backends.metal4.hf_q4_engine import HFQ4Metal4Engine, load_hf_q4_weights
from selkie.backends.metal4.hf_q4_kernels import (
    FLAG_CAPTURE_LOGITS, FLAG_SKIP_HEAD, HFQ4Config, HFQ4Ctrl, build_hf_q4_program_spec, weight_layout,
)
from selkie.lower.execution_plan import RoundControlBlock
from selkie.numeric import bf16_fence_np
from selkie.pack import unpack_q4_g64
from selkie.serve.engine import BackendUnavailableError


def _config(family, *, tied=False):
    qwen = family == "qwen3"
    return HFQ4Config(
        model_type=family, vocab_size=128, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=64, rms_norm_eps=1e-6, rope_theta=10000., rope_scaling=None, group_size=64, bits=4,
        has_qk_norm=qwen, tie_word_embeddings=tied, max_position_embeddings=128,
        embed_quantized=qwen, lm_head_quantized=qwen)


def test_control_layout():
    assert (FLAG_CAPTURE_LOGITS, FLAG_SKIP_HEAD) == (1, 2)
    ctrl = HFQ4Ctrl(tokens=(11, 17, 31), pos=(0, 27, 35), batch_size=4, active_batch=3,
                    batch_idx=0, start_pos=0, seq_len=1, flags=FLAG_CAPTURE_LOGITS, max_len=128)
    raw = ctrl.pack()
    assert len(raw) == struct.calcsize("<64i64I8I") == 544 and len(raw) % 16 == 0
    assert struct.unpack_from("<3i", raw) == (11, 17, 31)
    assert struct.unpack_from("<3I", raw, 256) == (0, 27, 35)
    assert struct.unpack_from("<8I", raw, 512) == (4, 3, 0, 0, 1, 1, 128, 0)
    assert HFQ4Ctrl.unpack(raw) == ctrl
    with pytest.raises(ValueError):
        HFQ4Ctrl.unpack(raw[:-1])


def _dimensions(dims):
    assert len(dims) == 3 and all(type(x) is int and x > 0 for x in dims)


def _check_source(source, *, nax):
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
    depth = 0
    for brace in re.findall("[{}]", code):
        depth += 1 if brace == "{" else -1
        assert depth >= 0
    assert depth == 0
    compact = re.sub(r"\s", "", code)
    assert "static_assert(sizeof(HFQ4Ctrl)==544" in compact
    assert "static_assert(sizeof(RoundControlBlock)==256" in compact
    assert ("matmul2d" in code) == nax
    if nax:
        assert "#include<metal_tensor>" in compact
        assert "#include<MetalPerformancePrimitives/MetalPerformancePrimitives.h>" in compact
        assert "static_assert(sizeof(t)<=16384" in compact
    assert "@" not in code
    assert not re.search(r"\bhalf(?:2|3|4|8|16)?\b", code)
    assert re.search(r"as_type\s*<float>\s*\([^;]*<<\s*16", code)
    fits = re.search(r"\w*fits\w*\s*\([^{};]*\)\s*\{([^{}]*)\}", code)
    assert fits
    assert all(name in fits[1] for name in ("pos", "batch", "kv_cap"))
    assert len(re.findall(r"[<>]", fits[1])) >= 2


def _check_launch(op, kernels, signatures, slots, ids):
    assert op["kind"] == "launch"
    kernel = kernels[op["kernel_id"]]
    assert op.get("threads", kernel["threads"]) == kernel["threads"]
    assert not op.get("dispatch_threads", False) and op.get("uses_rcb", True)
    _dimensions(op["grid"])
    size = op.get("tg_mem_bytes", 0)
    assert 0 <= size <= 16384 and size % 16 == 0 and 0 <= op.get("tg_mem_index", 0) < 4
    actual = []
    controls = [a for a in op["bindings"] if a["slot_id"] == ids["ctrl"]]
    assert len(controls) == 1 and controls[0]["access"] == "read" and not controls[0]["byte_offset"]
    for arg in op["bindings"]:
        assert arg["slot_id"] != ids["rcb"]
        slot = slots[arg["slot_id"]]
        assert 0 <= arg.get("byte_offset", 0) < slot["nbytes"]
        assert arg.get("byte_offset", 0) % 128 == 0
        assert arg["access"] in ("read", "write", "atomic_add")
        assert slot["storage"] or arg["access"] == "read"
        assert 0 <= arg["arg_index"] <= 29
        actual.append(arg["arg_index"])
    actual.append(30)
    assert len(actual) == len(set(actual))
    assert sorted(actual) == signatures[op["kernel_id"]]


@pytest.mark.parametrize("family", ["qwen3", "llama"])
@pytest.mark.parametrize("batch", [1, 16])
def test_program_spec(family, batch):
    c = _config(family)
    kernels, plans, ids = build_hf_q4_program_spec(c, max_batch=batch, max_seq_len=128)
    widths = [1] if batch == 1 else [1, 4, 16]
    assert set(plans) == {("prefill_c64", 1)} | {(f"decode_b{b}", 1) for b in widths}
    _check_program(c, kernels, plans, ids)


def _check_program(c, kernels, plans, ids):
    for source in {k["source"] for k in kernels.values()}:
        _check_source(source, nax=any(k["name"].endswith("_nax") and k["source"] == source
                                      for k in kernels.values()))
    signatures = {}
    for key, k in kernels.items():
        _dimensions(k["threads"])
        assert key and k["name"] and math.prod(k["threads"]) <= 1024
        pattern = rf"\bkernel\s+void\s+{re.escape(k['name'])}\s*\(([^{{}}]*)\)\s*\{{"
        args, = re.findall(pattern, k["source"])
        signatures[key] = sorted(map(int, re.findall(r"\bbuffer\s*\(\s*(\d+)\s*\)", args)))
        assert signatures[key]
        body = k["source"].split("kernel void " + k["name"] + "(", 1)[1].split("kernel void", 1)[0]
        assert ("op.run(" in body) == k["name"].endswith("_nax")
        final = k["name"].startswith(("hf_lm_head_", "hf_argmax_", "hf_final_norm"))
        assert ("if (c.flags & 2u) return;" in body) == final

    sizes, _ = weight_layout(c)
    mutable = {"rcb", "ctrl", "out", "logits", "kv_k", "kv_v", "scratch"}
    assert ids.keys() == sizes.keys() | mutable
    assert len(set(ids.values())) == len(ids)
    for (_, m), plan in plans.items():
        assert plan["bucket_m"] == m == 1
        assert plan["slots"] == plans["decode_b1", 1]["slots"]
        slots = {s["slot_id"]: s for s in plan["slots"]}
        assert len(slots) == len(plan["slots"]) and set(slots) == set(ids.values())
        assert plan["rcb_slot"] == ids["rcb"] and plan["out_slot"] == ids["out"]
        assert slots[ids["rcb"]]["nbytes"] == 256 and slots[ids["ctrl"]]["nbytes"] == 544
        assert sorted(plan["wipe_slots"]) == sorted(ids[name] for name in mutable)
        for name, i in ids.items():
            s = slots[i]
            align = s.get("align", 128)
            assert type(i) is int and i >= 0 and align > 0 and not (align & (align - 1))
            assert s["nbytes"] > 0 and 0 <= s["storage"] <= 4
            assert bool(s["storage"]) == s.get("wipe_on_exit", bool(s["storage"])) == (name in mutable)
            if name in sizes:
                assert s["nbytes"] == sizes[name]
        cursor, seen = 0, set()
        for segment in plan["segments"]:
            assert segment["kind"] == "direct"
            assert segment["start_epoch"] == cursor < segment["end_epoch"] <= len(plan["epochs"])
            cursor = segment["end_epoch"]
        assert cursor == len(plan["epochs"]) > 0
        for i, epoch in enumerate(plan["epochs"]):
            assert epoch["pre_barrier"] == (2 if i else 0)
            assert epoch["ops"] and (epoch.get("concurrent", False) or len(epoch["ops"]) == 1)
            for op in epoch["ops"]:
                assert op["op_id"] and op["op_id"] not in seen
                seen.add(op["op_id"])
                _check_launch(op, kernels, signatures, slots, ids)
    _check_dispatches(c, kernels, plans, ids)


def _scratch_offset(op, ids, access):
    offset, = [a["byte_offset"] for a in op["bindings"]
               if a["slot_id"] == ids["scratch"] and a["access"] == access]
    return offset


def _check_dispatches(c, kernels, plans, ids):
    projections = {
        "qkv": (c.hidden_size, c.q_dim + 2*c.kv_dim),
        "o_proj": (c.q_dim, c.hidden_size),
        "gate_up": (c.hidden_size, c.intermediate_size),
        "down_proj": (c.intermediate_size, c.hidden_size),
        "lm_head": (c.hidden_size, c.vocab_size),
    }
    geometry = {"decode_b1": (1, 32), "decode_b4": (4, 8), "decode_b16": (16, 4),
                "prefill_c64": (64, 1)}
    for (name, _), plan in plans.items():
        rows, splits = geometry[name]
        prefill = splits == 1
        ops = [op for e in plan["epochs"] for op in e["ops"]]

        def launches(prefix, expected, count, grid, threads=None):
            selected = [op for op in ops if kernels[op["kernel_id"]]["name"].startswith(prefix)]
            assert len(selected) == count, (name, prefix)
            for op in selected:
                kernel = kernels[op["kernel_id"]]
                assert kernel["name"] == expected and op["grid"] == grid, (name, expected, op)
                if threads is not None:
                    assert kernel["threads"] == (threads, 1, 1)
            return selected

        layers = c.num_hidden_layers
        launches("hf_gqa_split_", f"hf_gqa_split_{splits}", layers, (c.num_key_value_heads, rows, splits))
        launches("hf_gqa_merge_", f"hf_gqa_merge_{splits}", 0 if prefill else layers,
                 (c.num_attention_heads, rows, 1))
        launches("hf_final_norm", "hf_final_norm", 1, (1, 1 if prefill else rows, 1))
        for kind, (k, n) in projections.items():
            head = kind == "lm_head"
            m = 1 if head and prefill else rows
            tile = min(m, 16)
            nax = tile == 16 and k % 64 == n % 64 == 0
            if nax:
                panel = 64
            elif tile == 1:
                panel = 8 if kind == "gate_up" else 16
            else:
                panel = 4
            prefix = f"hf_{kind}_"
            split_k = 4 if (nax and not prefill and kind in ("qkv", "o_proj", "down_proj") and k % 256 == 0) else 1
            if split_k > 1:
                red_name = prefix + f"sk{split_k}_red"
                main_ops = [op for op in ops if kernels[op["kernel_id"]]["name"] == prefix + f"sk{split_k}_nax"]
                red_ops = [op for op in ops if kernels[op["kernel_id"]]["name"] == red_name]
                assert len(main_ops) == layers and len(red_ops) == layers
                for op in main_ops:
                    assert op["grid"] == (math.ceil(n / panel), math.ceil(m / tile), split_k)
                    assert kernels[op["kernel_id"]]["threads"] == (256, 1, 1)
                for op in red_ops:
                    assert op["grid"] == (math.ceil(n / panel), math.ceil(m / tile), 1)
                    assert kernels[op["kernel_id"]]["threads"] == (256, 1, 1)
                selected = main_ops
            else:
                expected = prefix + ("nax" if nax else f"m{tile}")
                grid = (math.ceil(n / panel), math.ceil(m / tile), 1)
                selected = launches(prefix, expected, 1 if head else layers, grid, 256 if nax else 128)
            if head:
                argmax, = launches("hf_argmax_", f"hf_argmax_{panel}", 1, (1, m, 1))
                # Both kernels must address the same array of (score, id) pairs.
                start = _scratch_offset(selected[0], ids, "write")
                assert start == _scratch_offset(argmax, ids, "read")
                size, = [s["nbytes"] for s in plan["slots"] if s["slot_id"] == ids["scratch"]]
                assert start + m * grid[0] * 8 <= size
                if not prefill:
                    partial = next(op for op in ops if op["kernel_id"].startswith("hf_gqa_split_"))
                    required = rows * c.num_attention_heads * splits * (c.head_dim+2) * 4
                    assert _scratch_offset(partial, ids, "write") + required <= start


def test_partial_projection_panels():
    # Q has a valid 128-wide input to o_proj, but Q + K + V has just 160 columns.
    c = replace(_config("qwen3"), head_dim=16, num_attention_heads=8, vocab_size=131)
    kernels, plans, ids = build_hf_q4_program_spec(c, max_seq_len=128)
    assert all(not k["name"].endswith(("qkv_nax", "lm_head_nax")) for k in kernels.values())
    _check_program(c, kernels, plans, ids)


def test_partial_input_groups():
    # Nine packed words per input row require two affine pairs. The last
    # packet contains a single word and must never fetch from the next row.
    c = replace(_config("qwen3"), hidden_size=72, intermediate_size=40,
                num_attention_heads=4, head_dim=18, vocab_size=43)
    _, tensors = weight_layout(c)
    assert tensors["model.embed_tokens.weight"][3] == (43, 9)
    assert tensors["model.embed_tokens.scales"][3] == (43, 2)
    kernels, plans, ids = build_hf_q4_program_spec(c, max_seq_len=128)
    assert all("matmul2d" not in k["source"] for k in kernels.values())
    _check_program(c, kernels, plans, ids)


def test_nax_q4_tile_indexing():
    # Reconstruct the 256 lanes' two-word loads for each plane and K tile.
    # Check a partial row tile, including a nonzero output column offset.
    rng = np.random.default_rng(16)
    x = bf16_fence_np(rng.standard_normal((9, 128), dtype=np.float32))
    words = rng.integers(0, 2**32, (256, 16), dtype=np.uint32)
    scales, biases = bf16_fence_np(rng.standard_normal((2, 256, 2), dtype=np.float32))
    dense = bf16_fence_np(unpack_q4_g64(words, scales, biases))
    tid = np.arange(256)
    for plane in range(2):
        col = 64 + plane*128
        acc = np.zeros((16, 64), dtype=np.float32)
        for k in (0, 64):
            group = (col+tid//4)*2 + k//64
            packet = words.reshape(-1, 2)[group*4 + tid%4]
            codes = ((packet[..., None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 15)
            tile = codes.reshape(256, 16).astype(np.float32) * scales.ravel()[group, None]
            tile += biases.ravel()[group, None]
            ws = bf16_fence_np(tile).reshape(64, 64)
            xs = np.zeros((16, 64), dtype=np.float32)
            xs[:len(x)] = x[:, k:k+64]
            acc += xs @ ws.T
        np.testing.assert_allclose(acc[:9], x @ dense[col:col+64].T, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(acc[9:], 0., atol=1e-5)


def test_qwen3_8b_layout_and_offsets():
    c = replace(_config("qwen3"), hidden_size=4096, intermediate_size=12288, head_dim=128,
                num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8,
                vocab_size=151936, max_position_embeddings=40960, rope_theta=1e6)
    sizes, tensors = weight_layout(c)
    assert len(tensors) == 907 and len(sizes) == 7
    kernels, plans, ids = build_hf_q4_program_spec(c)
    _check_program(c, kernels, plans, ids)
    source = next(iter(kernels.values()))["source"]
    table = re.search(r"inv_freq\[D/2\] = \{([^}]+)\}", source)[1]
    freqs = np.array([float(v.strip().removesuffix("f")) for v in table.split(",")])
    np.testing.assert_allclose(freqs, 1 / 1e6**(np.arange(64)/64), rtol=1e-6)
    plan = plans["decode_b16", 1]
    slots = {s["slot_id"]: s["nbytes"] for s in plan["slots"]}
    stride = 16 * 8 * 2048 * 128 * 2
    assert slots[ids["kv_k"]] == slots[ids["kv_v"]] == stride * 36
    assert slots[ids["logits"]] == 16 * 151936 * 4
    ops = [epoch["ops"][0] for epoch in plan["epochs"]]
    for slot in ("kv_k", "kv_v"):
        offsets = [b["byte_offset"] for op in ops for b in op["bindings"]
                   if b["slot_id"] == ids[slot] and b["access"] == "write"]
        assert offsets == [stride * layer for layer in range(36)]
    for family, prefix, names in (("qkv", "self_attn", ("q", "k", "v")),
                                  ("gate_up", "mlp", ("gate", "up"))):
        for layer in range(36):
            for suffix in ("weight", "scales", "biases"):
                end = None
                for name in names:
                    key = f"model.layers.{layer}.{prefix}.{name}_proj.{suffix}"
                    group, off, dtype, shape = tensors[key]
                    assert group == family and (end is None or off == end)
                    end = off + math.prod(shape) * (4 if dtype == "U32" else 2)
                    assert end <= sizes[group]


def _checkpoint(path, family):
    """Write independent Hugging Face names and shapes with distinct bytes per tensor."""
    c = _config(family, tied=family == "llama")
    raw = asdict(c)
    for name in ("embed_quantized", "lm_head_quantized", "has_qk_norm", "group_size", "bits"):
        del raw[name]
    raw["quantization"] = dict(mode="affine", group_size=64, bits=4)
    (path / "config.json").write_text(json.dumps(raw))
    shapes = {"model.norm.weight": (128,)}

    def linear(name, rows, cols, quantized=True):
        if quantized:
            shapes[name + ".scales"] = shapes[name + ".biases"] = (rows, cols // 64)
        shapes[name + ".weight"] = (rows, cols // 8 if quantized else cols)

    linear("model.embed_tokens", 128, 128, c.embed_quantized)
    if not c.tie_word_embeddings:
        linear("lm_head", 128, 128, c.lm_head_quantized)
    for layer in range(2):
        prefix = f"model.layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            shapes[prefix + norm + ".weight"] = (128,)
        for name, rows in (("q", 128), ("k", 64), ("v", 64), ("o", 128)):
            linear(prefix + f"self_attn.{name}_proj", rows, 128)
        if c.has_qk_norm:
            for name in ("q", "k"):
                shapes[prefix + f"self_attn.{name}_norm.weight"] = (64,)
        for name in ("gate", "up"):
            linear(prefix + f"mlp.{name}_proj", 256, 128)
        linear(prefix + "mlp.down_proj", 128, 256)

    files = ["a.safetensors", "b.safetensors"] if c.tie_word_embeddings else ["model.safetensors"]
    tensors, index = {}, {}
    for j, filename in enumerate(files):
        header, data = {}, bytearray()
        for name in list(shapes)[j::len(files)]:
            shape = shapes[name]
            packed = name.endswith(".weight") and name[:-6] + "scales" in shapes
            dtype, width = ("U32", 4) if packed else ("BF16", 2)
            payload = bytes([len(tensors) + 1]) * (math.prod(shape) * width)
            tensors[name] = (dtype, shape, payload)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(payload)])
            data.extend(payload)
            index[name] = filename
        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        (path / filename).write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    if len(files) > 1:
        (path / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
    return c, tensors


@pytest.mark.parametrize("family", ["qwen3", "llama"])
def test_load_weights(tmp_path, family):
    c, expected = _checkpoint(tmp_path, family)
    weights = load_hf_q4_weights(tmp_path)
    assert weights.config == c
    sizes, layout = weight_layout(c)
    assert layout.keys() == expected.keys() and weights.buffers.keys() == sizes.keys()
    assert weights.stats.tensors_loaded == len(expected)
    assert weights.stats.shards_read == (1 if family == "qwen3" else 2)
    assert weights.stats.total_bytes == sum(sizes.values())
    for name, (key, offset, dtype, shape) in layout.items():
        data = weights.buffers[key]
        assert data.dtype == np.uint8 and not data.flags.writeable and data.nbytes == sizes[key]
        d, dims, payload = expected[name]
        assert (dtype, shape) == (d, dims)
        assert data[offset:offset + len(payload)].tobytes() == payload


def test_reject_fp16_scale_before_upload(tmp_path):
    _checkpoint(tmp_path, "qwen3")
    path = tmp_path / "model.safetensors"
    data = path.read_bytes()
    size, = struct.unpack_from("<Q", data)
    header = json.loads(data[8:8+size])
    header["model.embed_tokens.scales"]["dtype"] = "F16"
    encoded = json.dumps(header).encode().ljust(size)
    path.write_bytes(data[:8] + encoded + data[8+size:])
    ext = Mock()
    with pytest.raises(ValueError, match=r"embed_tokens.scales.*BF16"):
        load_hf_q4_weights(tmp_path, ext=ext)
    ext.alloc_weight_buffer.assert_not_called()


class _Weight(bytearray):
    sealed = False

    def seal(self):
        assert not self.sealed
        self.append(0)  # Fail if a writable memoryview still exists.
        self.pop()
        self.sealed = True


class _Metal:
    """Emulate transfers, command submission and teardown, with sentinel outputs."""

    alloc_weight_buffer = _Weight
    seal_weight_buffer = staticmethod(_Weight.seal)

    def __init__(self, config):
        self.config = config
        self.calls, self.reads, self.receipts = [], [], []

    def device_info(self):
        return {"supports_metal4": True}

    def is_quarantined(self):
        return False

    def compile_program(self, kernels, buckets, mode="direct_m4"):
        assert mode == "direct_m4" and kernels
        batch = 16 if ("decode_b16", 1) in buckets else 1
        _, _, ids = build_hf_q4_program_spec(self.config, max_batch=batch, max_seq_len=128)
        return SimpleNamespace(plans=buckets, ids=ids)

    def open_episode(self, program, bindings):
        plan = program.plans["decode_b1", 1]
        slots = {}
        assert set(bindings) == set(program.ids.values())
        for s in plan["slots"]:
            i, size = s["slot_id"], s["nbytes"]
            kind, value, initial = bindings[i]
            if not s["storage"]:
                assert kind == "weight_buf" and value.sealed and initial is None
                slots[i] = value
            else:
                private = i in (program.ids["kv_k"], program.ids["kv_v"], program.ids["scratch"])
                assert kind == "owned" and value == ("private" if private else "shared")
                slots[i] = bytearray(size if initial is None else initial)
            assert len(slots[i]) == size
        return SimpleNamespace(program=program, slots=slots, wipe=plan["wipe_slots"], closed=False)

    def write_slot_range(self, ep, slot_id, offset, data_bytes):
        assert not ep.closed and slot_id in ep.wipe
        data = bytes(data_bytes)
        assert 0 <= offset < offset + len(data) <= len(ep.slots[slot_id])
        ep.slots[slot_id][offset:offset + len(data)] = data

    def read_slot_range(self, ep, slot_id, offset, nbytes):
        assert not ep.closed and 0 <= offset < offset + nbytes <= len(ep.slots[slot_id])
        self.reads.append((slot_id, nbytes))
        return bytes(ep.slots[slot_id][offset:offset + nbytes])

    def submit(self, ep, bucket_m, rcb_bytes, sync=True, profile=False, grid_overrides=None, plan_kind=""):
        assert not ep.closed and sync and (plan_kind, bucket_m) in ep.program.plans
        rcb = RoundControlBlock.unpack(rcb_bytes)
        assert rcb.bucket_M == rcb.active_M == bucket_m == 1 and rcb.ring_cursor == rcb.pos % 1024
        ids = ep.program.ids
        ctrl = HFQ4Ctrl.unpack(bytes(ep.slots[ids["ctrl"]]))
        self.calls.append((plan_kind, ctrl))
        if not ctrl.flags & FLAG_SKIP_HEAD:
            winners = np.arange(ctrl.active_batch, dtype="<i4") + len(self.calls)
            self.write_slot_range(ep, ids["out"], 0, winners)
            if ctrl.flags & FLAG_CAPTURE_LOGITS:
                self.write_slot_range(ep, ids["logits"], 0, np.eye(128, dtype="<f4")[winners])
        return dict(ticket_id=len(self.calls), bucket_m=1, ring_slot=0, completed=True,
                    cpu_encode_us=1., hw_gpu_ms=None, agx_gpu_ms=None)

    def close_episode(self, ep):
        assert not ep.closed
        ep.closed = True
        count = sum(len(ep.slots[i]) for i in ep.wipe)
        for i in ep.wipe:
            ep.slots[i][:] = bytes(len(ep.slots[i]))
        receipt = dict(wiped_slots=tuple(sorted(ep.wipe)), wiped_bytes=count, wipe_verified=True,
                       verify_zero_status=0, residency_detached=True, quarantine_triggered=False,
                       allocation_count=0)
        self.receipts.append(receipt)
        return receipt


def test_episode(tmp_path):
    c, _ = _checkpoint(tmp_path, "qwen3")
    ext = _Metal(c)
    engine = HFQ4Metal4Engine(load_hf_q4_weights(tmp_path, ext=ext), ext=ext, max_seq_len=128)
    ep = engine.open_episode()
    result = ep.prefill(list(range(67)), batch_idx=3, capture_logits=True)
    assert result.logits.shape == (1, 128) and result.logits.argmax() == 2
    assert [k for k, _ in ext.calls] == ["prefill_c64"] * 2
    assert [(c.batch_idx, c.start_pos, c.seq_len, c.flags) for _, c in ext.calls] == [
        (3, 0, 64, FLAG_SKIP_HEAD), (3, 64, 3, FLAG_CAPTURE_LOGITS)]
    assert ext.calls[1][1].tokens[:3] == (64, 65, 66)
    pos = [0] * 16
    pos[3] = 67
    for b in (1, 4, 16):
        for capture in (True, False):
            ext.reads.clear()
            result = ep.step_decode(list(range(b)), capture_logits=capture)
            plan, ctrl = ext.calls[-1]
            assert plan == f"decode_b{b}" and ctrl.active_batch == ctrl.batch_size == b
            assert ctrl.pos[:b] == tuple(pos[:b]) and ctrl.tokens[:b] == tuple(range(b))
            assert ctrl.flags == int(capture)
            np.testing.assert_array_equal(result.argmax, np.arange(b) + len(ext.calls))
            if capture:
                assert result.logits.shape == (b, 128) and result.logits.dtype == np.float32
                np.testing.assert_array_equal(result.logits.argmax(axis=1), result.argmax)
            else:
                assert result.logits is None and [size for _, size in ext.reads] == [4 * b]
            pos[:b] = [p + 1 for p in pos[:b]]
    ep.reset_batch_pos()
    assert ep.prefill(list(range(127))).logits is None
    ep.step_ar(1, capture_logits=False)
    assert ext.calls[-1][1].pos[0] == 127
    with pytest.raises(ValueError):
        ep.step_ar(1)
    ep.close()
    ep.close()
    assert ext.receipts == [ep.wipe_receipt] and ep.wipe_receipt["wipe_verified"]
    with pytest.raises(RuntimeError):
        ep.step_ar(1)


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("length", [11, 15])
def test_only_final_chunk_reads_predictions(tmp_path, capture, length):
    c, _ = _checkpoint(tmp_path, "qwen3")
    ext = _Metal(c)
    engine = HFQ4Metal4Engine(load_hf_q4_weights(tmp_path, ext=ext), ext=ext, max_seq_len=128, prefill_chunk=5)
    with engine.open_episode() as ep:
        result = ep.prefill(range(length), capture_logits=capture)
        assert [ctrl.seq_len for _, ctrl in ext.calls] == [5, 5, length - 10]
        assert [ctrl.flags for _, ctrl in ext.calls] == [FLAG_SKIP_HEAD, FLAG_SKIP_HEAD, int(capture)]
        assert [size for _, size in ext.reads] == ([4, 512] if capture else [4])
        assert result.argmax.tolist() == [3] and (result.logits is not None) == capture


def test_partial_batches_rewind_and_program_cache(tmp_path):
    c, _ = _checkpoint(tmp_path, "llama")
    ext = _Metal(c)
    ext.compile_program = Mock(wraps=ext.compile_program)
    engine = HFQ4Metal4Engine(load_hf_q4_weights(tmp_path), ext=ext, max_seq_len=128, prefill_chunk=5)
    with engine.open_episode() as ep:
        ep.prefill(range(11))
        assert [ctrl.seq_len for _, ctrl in ext.calls] == [5, 5, 1]
        assert ep.step_decode([3, 4], bucket=4).logits.shape == (2, 128)
        assert ext.calls[-1][1].pos[:2] == (11, 0)
        assert ep.step_decode(range(5), capture_logits=False).argmax.shape == (5,)
        name, ctrl = ext.calls[-1]
        assert name == "decode_b16" and ctrl.active_batch == 5
        assert ctrl.pos[:5] == (12, 1, 0, 0, 0)
        ep.reset_batch_pos(0, 3)
        ep.step_decode([7, 9], positions=[3, 1])
        with pytest.raises(ValueError):
            ep.step_decode([0, 1], positions=[4, 3])
        with pytest.raises(ValueError):
            ep.prefill([128])
        with pytest.raises(ValueError):
            ep.step_decode([0, 1], bucket=1)
    with engine.open_episode() as ep:
        ep.step_ar(2)
        assert ext.calls[-1][1].pos[0] == 0
    assert ext.compile_program.call_count == 1


@pytest.fixture
def serve(monkeypatch):
    monkeypatch.setattr(serve_adapter, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(serve_adapter, "platform", SimpleNamespace(
        machine=lambda: "arm64", system=lambda: "Darwin", mac_ver=lambda: ("26.0", (), "")))
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    tokenizer = SimpleNamespace(vocab_size=128, eos_token_ids=(127,))

    def create(path, ext, quant="auto"):
        monkeypatch.setattr(build_ext, "load_metal4_ext", lambda: ext)
        return serve_adapter.create_serve_engine(path, quant=quant, max_model_len=128, tokenizer=tokenizer)

    return create


@pytest.mark.parametrize("family,quant", [("qwen3", "auto"), ("llama", "q4")])
def test_serve_q4(tmp_path, serve, family, quant):
    c, _ = _checkpoint(tmp_path, family)
    ext = _Metal(c)
    engine = serve(tmp_path, ext, quant)
    assert engine.info.quant == "q4_g64" and engine.info.backend == "metal4"
    stream = engine._logits(list(range(67)), Event())
    assert next(stream).argmax() == 2
    assert [size for _, size in ext.reads] == [4, 512]
    assert stream.send(17).argmax() == 3
    stream.close()
    assert [name for name, _ in ext.calls] == ["prefill_c64", "prefill_c64", "decode_b1"]
    assert [ctrl.flags for _, ctrl in ext.calls] == [FLAG_SKIP_HEAD, FLAG_CAPTURE_LOGITS, FLAG_CAPTURE_LOGITS]
    assert len(ext.receipts) == 1
    engine.close()


@pytest.mark.parametrize("cancel_after", [1, 2])
def test_serve_cancel_during_prefill(tmp_path, serve, cancel_after):
    c, _ = _checkpoint(tmp_path, "qwen3")
    ext, cancel = _Metal(c), Event()
    submit = ext.submit

    def cancel_on_submit(*args, **kwargs):
        result = submit(*args, **kwargs)
        if len(ext.calls) == cancel_after:
            cancel.set()
        return result

    ext.submit = cancel_on_submit
    engine = serve(tmp_path, ext)
    assert list(engine._logits(list(range(67)), cancel)) == []
    assert [ctrl.flags for _, ctrl in ext.calls] == [FLAG_SKIP_HEAD, FLAG_CAPTURE_LOGITS][:cancel_after]
    assert not ext.reads and len(ext.receipts) == 1 and ext.receipts[0]["wipe_verified"]
    engine.close()


def test_serve_qwen4(tmp_path, serve, monkeypatch):
    (tmp_path / "config.json").write_text('{"text_config":{"model_type":"qwen4_moe"}}')
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    monkeypatch.setattr(serve_adapter.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace())
    load = Mock(return_value=SimpleNamespace(config=SimpleNamespace(vocab=128)))
    native = Mock()
    monkeypatch.setattr(qwen4_plan, "load_qwen4_native_weights", load)
    monkeypatch.setattr(qwen4_plan, "Qwen4NativeMetal4Engine", native)
    ext = _Metal(None)
    engine = serve(tmp_path, ext)
    load.assert_called_once_with(tmp_path, ext=ext, codec="q4_g64")
    native.assert_called_once_with(load.return_value, ext=ext)
    engine.close()


def test_serve_errors(tmp_path, serve):
    c, _ = _checkpoint(tmp_path, "qwen3")
    ext = _Metal(c)
    with pytest.raises(BackendUnavailableError, match="(?i)q4|4.bit|quant"):
        serve(tmp_path, ext, "bf16")
    with pytest.raises(BackendUnavailableError) as caught:
        serve(tmp_path, ext, "q8")
    assert "q4" in caught.value.format_user_message()
    (tmp_path / "config.json").write_text('{"model_type":"unknown_family"}')
    with pytest.raises(BackendUnavailableError, match="unknown_family"):
        serve(tmp_path, ext)


def test_bf16_affine_q4():
    ties = np.array([0x3f808000, 0x3f818000, 0xbf818000], np.uint32).view(np.float32)
    expected = np.array([1., 1.015625, -1.015625])
    np.testing.assert_allclose(bf16_fence_np(ties), expected, atol=1e-6)
    words = np.full((1, 16), 0xfedc3210, dtype=np.uint32)
    scales, biases = (np.array([[0x3e80, 0x4000], [0xbf80, 0x3f00]], np.uint32) << 16).view(np.float32)
    decoded = unpack_q4_g64(words, scales[None], biases[None])
    codes = np.tile([0, 1, 2, 3, 12, 13, 14, 15], 8)
    np.testing.assert_allclose(decoded[0], np.r_[codes / 4 - 1, codes * 2 + .5], atol=1e-6)


def test_affine_q4_group_dot():
    rng = np.random.default_rng(64)
    x = bf16_fence_np(rng.standard_normal((4, 3, 64), dtype=np.float32))
    words = rng.integers(0, 2**32, (7, 24), dtype=np.uint32)
    scales, biases = bf16_fence_np(rng.standard_normal((2, 7, 3), dtype=np.float32))
    dense = unpack_q4_g64(words, scales, biases)
    codes = ((words[..., None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 15).reshape(7, 3, 64)
    # Hoist each pair of affine coefficients past the dot over its 64 channels.
    dots = np.einsum("mgk,ngk->mng", x, codes.astype(np.float32))
    projected = (dots * scales + x.sum(-1)[:, None, :] * biases).sum(-1)
    np.testing.assert_allclose(projected, x.reshape(4, -1) @ dense.T, rtol=1e-5, atol=1e-4)


def test_qk_norm_neox_rope_and_swiglu():
    heads = np.array([[1, 2, 3, 4], [-10, 20, 30, -40]], np.float32)
    weight = np.array([.5, 2, 1, -1])
    norm = numpy_ref.ref_rmsnorm(heads, weight)
    ref = heads * weight / np.sqrt(np.sum(heads.astype(float)**2, axis=-1, keepdims=True) / 4 + 1e-6)
    np.testing.assert_allclose(norm, ref, atol=1e-6)
    rotated = numpy_ref._rope(norm, 7, 4, 10000.)
    pairs = (ref[:, :2] + 1j * ref[:, 2:]) * np.exp(1j * np.array([7., .07]))
    np.testing.assert_allclose(rotated, np.c_[pairs.real, pairs.imag], atol=1e-6)
    gate, up = norm
    expected = gate * up / (1. + np.exp(-gate))
    np.testing.assert_allclose(numpy_ref._act((gate, up), {"op": "swiglu"}), expected, atol=1e-6)


@pytest.mark.parametrize("pos,splits", [(0, 32), (2, 8), (63, 1), (129, 4)])
def test_causal_split_softmax(pos, splits):
    rng = np.random.default_rng(129)
    q, k, v = rng.standard_normal((3, 144, 128), dtype=np.float32)
    scores = k @ q[pos] / np.sqrt(128.)
    scores[pos+1:] = 1000  # Any leakage from future keys would dominate.
    parts = []
    for stream in range(4*splits):
        peak, mass, num = -np.inf, 0., np.zeros(128)
        for t in range(stream, pos+1, 4*splits):
            new_peak = max(peak, scores[t])
            decay, w = np.exp(peak-new_peak), np.exp(scores[t]-new_peak)
            peak, mass, num = new_peak, mass*decay+w, num*decay+w*v[t]
        parts.append((peak, mass, num))

    def merge(streams):
        peak = max(m for m, _, _ in streams)
        mass, num = 0., np.zeros(128)
        for m, z, n in streams:
            if z:
                mass += z * np.exp(m-peak)
                num += n * np.exp(m-peak)
        return peak, mass, num

    _, z, n = merge([merge(parts[i:i+4]) for i in range(0, len(parts), 4)])
    w = np.exp(scores[:pos+1])
    np.testing.assert_allclose(n/z, w @ v[:pos+1] / w.sum(), atol=1e-5)
