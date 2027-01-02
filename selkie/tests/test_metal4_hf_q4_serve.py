"""Affine Q4 program, serving, and optional synthetic Metal execution checks."""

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
    _Program, _RESIDUAL_ROW,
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


def _kernel_body(kernels, key):
    return kernels[key]["source"].split(f"kernel void {key}(", 1)[1].split("kernel void", 1)[0]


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
        assert "static_assert(sizeof(t)<=24576" in compact
    assert "@" not in code
    assert "simdgroup_matrix<half" not in code or "simdgroup_matrix<float" in code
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


@pytest.mark.parametrize("family", ["qwen3", "qwen2", "llama"])
@pytest.mark.parametrize("batch", [1, 16])
def test_program_spec(family, batch):
    c = _config(family)
    kernels, plans, ids = build_hf_q4_program_spec(c, max_batch=batch, max_seq_len=128)
    widths = [1] if batch == 1 else [1, 4, 16]
    assert set(plans) == {("prefill_c64", 1)} | {(f"decode_b{b}", 1) for b in widths}
    _check_program(c, kernels, plans, ids)


def test_split_k_row_rounds_before_residual():
    assert "pack4_bf16(unpack4(hidden[dst]) + unpack4(pack4_bf16(v)))" in _RESIDUAL_ROW
    assert "unpack4(hidden[dst]) + v" not in _RESIDUAL_ROW
    v = np.array([1.001953125], np.float32)
    assert bf16_fence_np(-1 + bf16_fence_np(v))[0] == 0
    assert bf16_fence_np(-1 + v)[0] != 0


@pytest.mark.parametrize("batch", [32, 64])
@pytest.mark.parametrize("nax", [False, True])
@pytest.mark.parametrize("vocab", [128, 131])
def test_program_spec_b32_b64(batch, nax, vocab, monkeypatch):
    monkeypatch.delenv("SELKIE_METAL_DISABLE_NAX", raising=False)
    monkeypatch.delenv("SELKIE_METAL_LANG_VERSION", raising=False)
    c = replace(_config("qwen3"), hidden_size=1024, intermediate_size=1536,
                num_attention_heads=4, head_dim=128, vocab_size=vocab)
    kernels, plans, ids = build_hf_q4_program_spec(c, max_batch=batch, max_seq_len=128, use_nax=nax)
    _check_program(c, kernels, plans, ids)
    widths = (1, 2, 4, 16, 32, 64) if nax else (1, 4, 16, 32, 64)
    assert set(plans) == {("prefill_c64", 1)} | {
        (f"decode_b{b}", 1) for b in widths if b <= batch}
    for b in (32, 64):
        if b > batch:
            continue
        plan = plans[f"decode_b{b}", 1]
        ops = [e["ops"][0] for e in plan["epochs"]]
        head, = [op for op in ops if op["kernel_id"].startswith("hf_lm_head_")]
        tile = b if nax and vocab % 64 == 0 else 16
        assert head["grid"][1] == math.ceil(b / tile)
        body = _kernel_body(kernels, head["kernel_id"])
        assert f"uint row = tg.y*{tile};" in body
        if vocab == 131:
            assert "candidates[(row+tid)*PANELS+tg.x]" in body
            assert "logits[(row+r)*N+col]" in body
        else:
            assert ("candidates[(row+r)*(N/WIDTH)+tg.x]" if nax else "candidates[(row+r)*(N/64)+tg.x]") in body
            if nax:
                assert "uint dst = (row+r)*N+col;" in body and "logits[dst]" in body
                assert "Q4WeightTiles" in body and "xs+k0" in body and "dynamic_length" not in body
                assert "reinterpret_cast<threadgroup float *>(t.ws)" in body
                assert body.count("threadgroup_barrier") == 3
                assert f"M = {b};" in body and f"SG = {4 if b == 64 else 8};" in body
                assert "M*WIDTH*sizeof(float) <= sizeof(t.ws)" in body and "r += SG" in body
            else:
                assert "logits[(row+r)*N+col0+lane]" in body
        if nax:
            for kind in ("qkv", "gate_up", "down_proj", "o_proj"):
                key = f"hf_{kind}_m{b}_nax"
                assert f"M = {b};" in _kernel_body(kernels, key)
        assert "hf_gqa_split_1_decode" not in kernels
        assert any(op["kernel_id"] == "hf_gqa_split_4" for op in ops)
        assert any(op["kernel_id"] == "hf_gqa_merge_4" for op in ops)
    one = _kernel_body(kernels, "hf_lm_head_m1")
    assert "uint row = c.seq_len-1;" in one and "row = 0;" in one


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
        body = _kernel_body(kernels, key)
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
    flash = c.head_dim == 128 and c.num_attention_heads == 4*c.num_key_value_heads
    geometry = {"decode_b1": (1, 32), "decode_b2": (2, 8), "decode_b4": (4, 8), "decode_b16": (16, 4),
                "decode_b32": (32, 4), "decode_b64": (64, 4), "prefill_c64": (64, 1)}
    for (name, _), plan in plans.items():
        rows, splits = geometry[name]
        prefill = name.startswith("prefill")
        ops = [op for e in plan["epochs"] for op in e["ops"]]
        nax_mode = any(key.endswith("_nax") for key in kernels)
        aligned_row_norm = 1024 <= c.hidden_size <= 16384 and c.hidden_size % 64 == 0
        dense_nax_cfg = (nax_mode and c.num_experts == 0 and c.hidden_size % 256 == 0
                         and c.q_dim % 256 == 0 and c.kv_dim % 64 == 0 and c.intermediate_size % 256 == 0)
        if name == "decode_b16" and dense_nax_cfg:
            splits = 8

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
        matrix = prefill and flash
        suffix = "_nax" if matrix and "hf_gqa_split_1_nax" in kernels else ""
        launches("hf_gqa_split_", f"hf_gqa_split_{splits}{suffix}", layers,
                 (c.num_attention_heads if matrix else c.num_key_value_heads,
                  rows//16 if matrix else rows, splits), 256 if suffix == "_nax" else 128)
        launches("hf_gqa_merge_", f"hf_gqa_merge_{splits}", 0 if splits == 1 else layers,
                 (c.num_attention_heads, rows, 1), 128 if splits == 32 and c.head_dim == 128 else 32)
        dense = not prefill and dense_nax_cfg
        fused = (
            (prefill and aligned_row_norm and c.q_dim % 64 == c.intermediate_size % 64 == 0)
            or (nax_mode and not prefill and rows > 4 and aligned_row_norm
                and c.hidden_size % 64 == 0 and c.q_dim % 256 == c.intermediate_size % 256 == 0)
        )
        fused_split = fused and not prefill
        launches("hf_final_norm", "hf_final_norm", 0 if fused_split else 1,
                 (1, 1 if prefill else rows, 1))
        norms = 0 if fused_split else 2*layers - 1 if fused else 2*layers
        launches("hf_rmsnorm", "hf_rmsnorm", norms, (1, rows, 1))
        launches("hf_embed", "hf_embed_norm" if fused else "hf_embed", 1, (1, rows, 1))
        size = plan["slots"][ids["scratch"]]["nbytes"]
        for kind, (k, n) in projections.items():
            head, gate = kind == "lm_head", kind == "gate_up"
            m = 1 if head and prefill else rows
            wide = prefill and not head and k % 64 == n % 64 == 0
            nax_wide = wide and f"hf_{kind}_wide_nax" in kernels
            nax_dec = nax_mode and not prefill and m in (4, 8, 16, 32, 64) and k % 64 == n % 64 == 0
            nax = nax_wide or nax_dec
            simd = (not nax_mode and not prefill and m >= 16 and k % 64 == n % 64 == 0
                    and (not head or c.lm_head_quantized))
            large_nax = nax_dec and m >= 32
            tile = 64 if wide else m if large_nax else 16 if nax_dec else min(m, 16)
            panel = (64 if wide or nax_dec or simd else 16 if head and m in (1, 4)
                     else 8 if m == 4 or (m == 1 and (gate or n > 6144)) else 4)
            prefix = f"hf_{kind}_"
            sk = 1
            if (nax_dec or simd) and not head and k % 256 == 0:
                if dense and gate and m <= 16:
                    sk = 4
                else:
                    sk = 2 if gate else 4
            planes = 2 if gate and (sk > 1 or (m > 1 and not (dense or wide or simd or nax))) else 1
            threads = 256 if (nax_dec and tile != 64) or (wide and not nax) else 128
            variant = ("wide_nax" if nax_wide else "wide_simd" if wide
                       else f"m{m}_nax" if large_nax
                       else "m16_simd" if simd else f"sk{sk}_nax" if sk > 1 else "nax" if nax_dec else f"m{tile}")
            if dense and m == 2:
                tile, panel, variant = 2, 16 if head else 8, ("m2" if head else "m2_bf4")
            elif nax_mode and not prefill and m == 4 and not head and k % 64 == 0 and n % 8 == 0:
                panel = 8
                if kind != "gate_up" and n % 16 == 0 and n >= 2048:
                    g16, g8 = n // 16, n // 8
                    if k >= 16384 or (g16 / (math.ceil(g16 / 80) * 80)) >= (g8 / (math.ceil(g8 / 80) * 80)):
                        panel = 16
                tile, sk, planes, threads = 4, 1, 1, 128
                variant = "m4_bf4" if kind == "down_proj" else "m4_h4"
            elif nax_mode and not prefill and m == 4 and head and k % 64 == n % 64 == 0 and n >= 1024:
                tile, panel, variant, sk, planes, threads = 16, 32, "w32_sk1_nax", 1, 1, 128
            elif nax_mode and not prefill and m == 4 and head and k % 64 == 0:
                tile, panel, variant, sk, planes, threads = 4, 16, "m4", 1, 1, 128
            elif dense and nax_dec and m <= 16 and not head:
                tile, panel, threads = 16, 32, 128
                variant = f"w32_sk{sk}_nax"
            grid = (math.ceil(n / panel), math.ceil(m / tile), sk * planes)
            selected = launches(prefix + variant, prefix + variant, 1 if head else layers, grid, threads)
            if sk > 1 or planes == 2:
                red = prefix + f"sk{sk}_red"
                x = 1 if fused and kind in ("o_proj", "down_proj") else math.ceil(n / 1024)
                reductions = launches(red, red, layers, (x, m, 1), 256)
                for main, reduce in zip(selected, reductions):
                    offset = _scratch_offset(main, ids, "write")
                    assert offset == _scratch_offset(reduce, ids, "read")
                    assert offset + sk*planes*m*n*4 <= size
                    assert ops.index(reduce) == ops.index(main) + 1
            if head:
                argmax, = launches("hf_argmax_", f"hf_argmax_{panel}", 1, (1, m, 1))
                # Both kernels must address the same array of (score, id) pairs.
                start = _scratch_offset(selected[0], ids, "write")
                assert start == _scratch_offset(argmax, ids, "read")
                assert argmax["threads"] == (256, 1, 1)
                assert start + m * grid[0] * 8 <= size
                if splits > 1:
                    partial = next(op for op in ops if op["kernel_id"].startswith("hf_gqa_split_"))
                    required = rows * c.num_attention_heads * splits * (c.head_dim+2) * 4
                    assert _scratch_offset(partial, ids, "write") + required <= start


@pytest.mark.parametrize("batch,chunk", [(2, 13), (5, 37), (16, 64), (17, 5), (33, 13)])
def test_fused_norm_bindings_and_partial_capacity(batch, chunk):
    c = replace(_config("llama"), hidden_size=1024, intermediate_size=1536,
                num_attention_heads=4, head_dim=128)
    kernels, plans, ids = build_hf_q4_program_spec(c, max_batch=batch, max_seq_len=128, prefill_chunk=chunk)
    _, tensors = weight_layout(c)
    expected = [tensors[f"model.layers.{layer}.{key}_layernorm.weight"][1]
                for layer in range(2) for key in ("input", "post_attention")]
    for (name, _), plan in plans.items():
        offsets = []
        for epoch in plan["epochs"]:
            op, = epoch["ops"]
            if op["kernel_id"] != "hf_qk_norm_rope_kv":
                offsets.extend(a["byte_offset"] for a in op["bindings"] if a["slot_id"] == ids["norms"])
            if op["kernel_id"].startswith("hf_gate_up_") and op["grid"][2] > 1:
                start = _scratch_offset(op, ids, "write")
                live = chunk if name.startswith("prefill") else min(batch, int(name.removeprefix("decode_b")))
                width = 4
                end = start + op["grid"][2]*live*c.intermediate_size*width
                assert end <= plan["slots"][ids["scratch"]]["nbytes"]
        assert offsets == expected + [tensors["model.norm.weight"][1]]
    assert any(key.startswith("hf_gate_up_wide_") for key in kernels)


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


@pytest.mark.parametrize("hidden,ffn", [(1024, 1536), (192, 320), (512, 1536), (1024, 8192), (1024, 8448)])
def test_pipeline_plans(hidden, ffn, monkeypatch):
    monkeypatch.delenv("SELKIE_METAL_DISABLE_NAX", raising=False)
    monkeypatch.delenv("SELKIE_METAL_LANG_VERSION", raising=False)
    c = replace(_config("qwen3"), hidden_size=hidden, intermediate_size=ffn,
                num_hidden_layers=1, num_attention_heads=4, head_dim=128)
    spec = _Program(c, 16, 113, 37, True)
    kernels, plans, ids = spec.build()
    def ops(name):
        return [e["ops"][0] for e in plans[name, 1]["epochs"]]

    dense = hidden % 256 == 0 and ffn % 256 == 0
    assert "hf_qkv_m1" in kernels
    assert "hf_qkv_m4_h4" in kernels and "hf_down_proj_m4_bf4" in kernels
    if dense:
        assert "hf_qkv_m2_bf4" in kernels
    else:
        assert "hf_qkv_m2_bf4" not in kernels
    for kind in ("qkv", "gate_up", "o_proj", "down_proj"):
        plans_to_check = ("decode_b16", "prefill_c37")
        for plan in plans_to_check:
            main, = [op for op in ops(plan) if op["kernel_id"].startswith(f"hf_{kind}_")
                     and op["kernel_id"].endswith("_nax")]
            body = spec.sources[main["kernel_id"]]
            assert "Q4WeightTiles" in body and "dynamic_length" not in body
            assert "int(live)" in body and "xs+k0" in body
            wide = plan == "prefill_c37"
            assert main["threads"] == ((128 if wide or dense else 256), 1, 1)
            assert ("uint4 *words" if wide else "uint2 *words") in body
            if kind == "down_proj" and not wide:
                assert main["grid"][2] == {320: 1}.get(ffn, 4)
            # A gate plane with an odd number of K groups reuses the last tile.
            assert body.count("threadgroup_barrier") == 1 + (kind == "gate_up" and hidden == 192)
    flash = spec.sources["hf_gqa_split_1_nax"]
    assert kernels["hf_gqa_split_1_nax"]["threads"] == (256, 1, 1)
    assert "t.kv" not in flash and "b+=64" in flash and "execution_simdgroups<8>" in flash
    assert "simd_max(lane<live" in flash and "last+1-b" in flash
    assert all("@" not in k["source"] for k in kernels.values())


@pytest.mark.parametrize("nax,hidden", [(False, 1024), (True, 72)])
def test_pipeline_fallbacks(nax, hidden, monkeypatch):
    monkeypatch.delenv("SELKIE_METAL_DISABLE_NAX", raising=False)
    monkeypatch.delenv("SELKIE_METAL_LANG_VERSION", raising=False)
    c = replace(_config("llama", tied=True), hidden_size=hidden,
                intermediate_size=40 if nax else 1536, num_attention_heads=4,
                head_dim=18 if nax else 128, vocab_size=131)
    opts = dict(max_seq_len=128, prefill_chunk=33, use_nax=nax)
    kernels, _, _ = build_hf_q4_program_spec(c, **opts)
    assert not any(name.endswith("_nax") for name in kernels)


def test_portable_simd_pipeline():
    c = replace(_config("qwen3"), hidden_size=4096, intermediate_size=12288, vocab_size=151936,
                num_hidden_layers=1, num_attention_heads=32, num_key_value_heads=8, head_dim=128)
    spec = _Program(c, 64, 113, 1024, False)
    kernels, plans, _ = spec.build()
    assert all("matmul2d" not in k["source"] and "metal_tensor" not in k["source"] for k in kernels.values())
    for suffix in ("wide_simd", "m16_simd"):
        shader = spec.sources[f"hf_gate_up_{suffix}"]
        loop = shader.split("for (uint k0=", 1)[1].split("simdgroup_store", 1)[0]
        assert "BK = 32" in shader and "sizeof(tile) <= 16384" in shader
        assert loop.count("threadgroup_barrier") == 2  # One per step, then one before aliasing.
        assert "M == 16 ? lo : unpack4(pack4_bf16(lo))" in loop and "8, ulong2(0), true" in loop
    flash = spec.sources["hf_gqa_split_1"]
    loop = flash.split("for(uint b=0;b<=last;b+=32)", 1)[1]
    assert "o[j]*=a;" in loop and "o[j]+=out4[tid+128*j]" in loop
    assert "thread_elements()" not in flash
    assert "min(CAP-1,simd_max(lane<live" in flash and "b+lane<=c.pos[row+r]" in loop
    ops = {op["kernel_id"]: op for e in plans["decode_b4", 1]["epochs"] for op in e["ops"]}
    for kind, n in (("lm_head", c.vocab_size), ("qkv", 6144), ("gate_up", 12288),
                    ("down_proj", 4096), ("o_proj", 4096)):
        panel = 16 if kind == "lm_head" else 8
        key = f"hf_{kind}_m4"
        assert ops[key]["grid"] == (n//panel, 1, 2 if kind == "gate_up" else 1)
        body = spec.sources[key]
        assert body.index("lo[o] = nibbles(w)") < body.index("for (uint r = 0; r < TILE; ++r)")
        assert body.count("nibbles(") == 2
    assert "dot(x0,nibbles(w))" in spec.sources["hf_lm_head_m1"]


@pytest.mark.parametrize("m,threads,live", [(16, 128, 13), (64, 256, 61)])
def test_portable_simd_tile_indexing(m, threads, live):
    rng = np.random.default_rng(32)
    x = bf16_fence_np(rng.standard_normal((live, 192), dtype=np.float32))
    words = rng.integers(0, 2**32, (128, 24), dtype=np.uint32)
    s, b = bf16_fence_np(rng.standard_normal((2, 128, 3), dtype=np.float32)/32)
    weights = unpack_q4_g64(words, s, b).astype("f2").astype("f4")
    # Simulate two K groups after a nonzero split offset and column offset.
    acc = np.zeros((m, 64), "f4")
    d = np.arange(m*8)
    r, k = divmod(d, 8)
    dst = (r//8)*64 + (k//2)*16 + (r%8)*2 + k%2
    # Eight rows of BK=32 occupy 256 halves, or 64 half4 packets.
    np.testing.assert_array_equal(np.sort(dst), d)
    sg, lane = divmod(np.arange(threads), 32)
    col, word = divmod(lane, 4)
    for k0 in (64, 128):
        for h in (0, 1):
            xs = np.zeros((m*8, 4), "f2")
            src = k0//4+h*8+k
            xs[dst[r < live]] = x.reshape(live, -1, 4)[r[r < live], src[r < live]]
            ws = np.empty((256, 8), "f2")
            for w in range(256//threads):
                block = sg+w*(threads//32)
                n = 64+block*8+col
                packet = words[n, k0//8+4*h+word]
                codes = (packet[:, None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 15
                # One row of eight codes fills two consecutive half4 packets.
                off = block*64+word*16+col*2
                ws[off//2] = codes.astype("f4")*s[n, k0//64, None]+b[n, k0//64, None]
            a = xs.reshape(m//8, 4, 8, 8).astype("f4")
            weights_tile = ws.reshape(8, 4, 8, 8).astype("f4")
            for z in range(4):
                acc += a[:, z].reshape(m, 8) @ weights_tile[:, z].reshape(64, 8).T
    np.testing.assert_allclose(acc[:live], x[:, 64:] @ weights[64:, 64:].T, atol=1e-5)
    np.testing.assert_array_equal(acc[live:], 0)


def _synthetic_layer():
    """One layer with exactly representable affine weights in both dot paths."""
    c = replace(_config("qwen3"), hidden_size=1024, intermediate_size=1024, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=1, head_dim=128)
    sizes, tensors = weight_layout(c)
    buffers = {name: np.zeros(size, np.uint8) for name, size in sizes.items()}
    rng = np.random.default_rng(72)
    dense = {}
    for name, (family, offset, dtype, shape) in tensors.items():
        scale = 1/8 if family == "embed" else 1/256
        if dtype == "U32":
            words = rng.integers(0, 2**32, shape, np.uint32)
            scales = np.full((shape[0], shape[1]//8), scale, np.float32)
            dense[name] = unpack_q4_g64(words, scales, -7.5*scales)
            data = words.view(np.uint8)
        else:
            value = 1 if family == "norms" else scale if name.endswith(".scales") else -7.5*scale
            data = np.full(shape, np.float32(value).view(np.uint32) >> 16, np.uint16).view(np.uint8)
        buffers[family][offset:offset+data.size] = data.ravel()
    return SimpleNamespace(config=c, buffers=buffers), dense


def _repeated_token_reference(dense):
    # Identical tokens give a constant V for every causal attention window.
    # This exercises split merging without using a second rotary implementation.
    def norm(x):
        return bf16_fence_np(x / np.sqrt(np.mean(x*x) + np.float32(1e-6)))

    def project(name, x):
        return bf16_fence_np(dense["model.layers.0."+name+"_proj.weight"] @ x)

    x = dense["model.embed_tokens.weight"][1]
    qkv = np.concatenate([project("self_attn."+key, norm(x)) for key in "qkv"])
    attn = np.tile(qkv[-128:], 4)
    x = bf16_fence_np(x + project("self_attn.o", attn))
    gate, up = (project("mlp."+key, norm(x)) for key in ("gate", "up"))
    mlp = bf16_fence_np((gate / (1 + np.exp(-gate))) * up)
    x = bf16_fence_np(x + project("mlp.down", mlp))
    return {"qkv": qkv, "attention": attn, "mlp": mlp, "hidden": x,
            "normalized": norm(x), "logits": dense["lm_head.weight"] @ norm(x)}


@pytest.mark.parametrize("nax", [False, True])
def test_metal_synthetic_layer(nax):
    if not build_ext.metal4_ext_available():
        pytest.skip("Metal 4 device unavailable")
    ext = build_ext.load_metal4_ext()
    weights, dense = _synthetic_layer()
    ref = _repeated_token_reference(dense)
    engine = HFQ4Metal4Engine(weights, ext=ext, max_batch=64, max_seq_len=113, prefill_chunk=128, use_nax=nax)
    if nax and not engine.use_nax:
        pytest.skip("NAX unavailable")
    layout = _Program(weights.config, 64, 113, 128, nax)
    for counter_set in ext.device_counter_sets():
        assert isinstance(counter_set["name"], str)
        assert all(isinstance(name, str) for name in counter_set["counters"])
    pipelines = engine.pipeline_info()
    assert pipelines["hf_lm_head_m1"]["threads"] == [128, 1, 1]
    for pipeline in pipelines.values():
        assert 0 <= pipeline["static_tg_bytes"] <= 16384
        assert pipeline["thread_execution_width"] == 32
        assert pipeline["max_total_threads_per_tg"] >= math.prod(pipeline["threads"])
    with engine.open_episode() as ep:
        for bucket, rows in ((1, 1), (4, 3), (4, 4), (16, 5), (16, 16),
                             (32, 17), (32, 32), (64, 33), (64, 64), (128, 18), (128, 64), (128, 101)):
            if bucket == 128:
                result = ep.prefill([1]*rows, start_pos=0, capture_logits=True)
            else:
                result = ep.step_decode([1]*rows, positions=[0]*rows, bucket=bucket)
            np.testing.assert_array_equal(result.argmax, result.logits.argmax(axis=1))
            assert np.ptp(result.logits, axis=0).max() == 0.0
            for name, expected in ref.items():
                if name == "logits":
                    actual = result.logits
                else:
                    slot, offset = layout.locations[name]
                    count = 1 if name == "normalized" and bucket == 128 else rows
                    if count != rows:
                        offset += (rows-1)*expected.size*2
                    raw = ext.read_slot_range(ep._live(), slot, offset, count*expected.size*2)
                    values = np.frombuffer(raw, "<u2").astype(np.uint32) << 16
                    actual = values.view(np.float32).reshape(count, -1)
                assert np.isfinite(actual).all()
                error = np.max(np.abs(actual - expected))
                cosine = (actual @ expected) / (np.linalg.norm(actual, axis=1) * np.linalg.norm(expected))
                assert error < 0.04 and cosine.min() > 0.9998, (bucket, rows, name, error, cosine.min())

        # Validate the causal mask and partial panels with nonconstant values
        # and a prefix already in KV. Compare against the actual rounded Q/K/V.
        def read(key, count):
            slot, offset = layout.locations[key]
            data = ext.read_slot_range(ep._live(), slot, offset, count*2)
            return (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view("f4")

        ep.prefill(range(13), start_pos=0)
        ep.prefill(range(13, 112))
        query = read("query", 99*512).reshape(99, 4, 128)
        keys = read("kv_k", 112*128).reshape(112, 128)
        values = read("kv_v", 112*128).reshape(112, 128)
        scores = query @ keys.T / np.sqrt(128.)
        causal = np.arange(112) <= np.arange(13, 112)[:, None, None]
        scores = np.where(causal, scores, -np.inf)
        # Only the numerator uses narrowed block probabilities.
        peak, mass, num = -np.inf, 0., 0.
        block = 64 if nax else 32
        for start in range(0, 112, block):
            s = scores[..., start:start+block]
            m = np.maximum(peak, s.max(-1, keepdims=True))
            decay = np.exp(peak-m)
            p = np.exp(s-m)
            mass = mass*decay + p.sum(-1, keepdims=True)
            narrow = bf16_fence_np(p.astype("f4")) if nax else p.astype("f2").astype("f4")
            num = num*decay + narrow @ values[start:start+block]
            peak = m
        expected = num/mass
        actual = read("attention", 99*512).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=.005)
        # Revisit populated locations out of order. The first tile ends at
        # position 27 but its first query must still include key 111.
        order = np.r_[98, :34]
        positions = tuple(map(int, order+13))
        ep._submit("prefill_c128", HFQ4Ctrl(tokens=positions, pos=positions, seq_len=len(order),
                                           max_len=113, flags=FLAG_SKIP_HEAD))
        actual = read("attention", len(order)*512).reshape(len(order), 4, 128)
        np.testing.assert_allclose(actual, expected[order], atol=1e-4, rtol=.005)
        # The first stream now spans every split. The others include empty
        # splits, so both paths must merge zero-mass states correctly.
        saved = list(ep._positions)
        for batch in (4, 16, 32, 64):
            ep._positions[:] = saved
            lengths = np.asarray(ep._positions[:batch]) + 1
            result = ep.step_decode(range(batch))
            assert np.isfinite(result.logits).all()
            np.testing.assert_array_equal(result.argmax, result.logits.argmax(axis=1))
            query = read("query", batch*512).reshape(batch, 4, 128)
            keys = read("kv_k", batch*113*128).reshape(batch, 113, 128)
            values = read("kv_v", batch*113*128).reshape(batch, 113, 128)
            actual = read("attention", batch*512).reshape(query.shape)
            for b, length in enumerate(lengths):
                scores = query[b] @ keys[b, :length].T / np.sqrt(128.)
                p = np.exp(scores - scores.max(-1, keepdims=True))
                expected = (p / p.sum(-1, keepdims=True)) @ values[b, :length]
                np.testing.assert_allclose(actual[b], expected, atol=1e-4, rtol=.005)
        if nax:
            # The leading row has reached the context limit. Other rows must
            # still advance through all eight iterations in each decode bucket.
            assert ep._positions[0] == ep.max_len
            for rows in (2, 4, 5, 9, 17, 33):
                burst = ep.step_decode_burst([0]*rows, k=8, valid_vocab_size=1)
                assert burst.stop_reasons == ("context",) + ("burst",)*(rows-1)
                assert burst.produced_counts == (0,) + (8,)*(rows-1)
                assert burst.token_ids == [[-1]*8] + [[0]*8]*(rows-1)
    assert ep.wipe_receipt["wipe_verified"] and ep.wipe_receipt["residency_detached"]


@pytest.mark.parametrize("rows,sk", [(1, 1), (3, 1), (4, 1), (3, 4), (4, 2),
                                     (5, 2), (16, 4), (37, 1), (64, 1)])
def test_projection_tiles_against_fp32(rows, sk):
    # Exercise one output tile at a nonzero offset in each gate plane.
    rng = np.random.default_rng(17)
    x = bf16_fence_np(rng.standard_normal((rows, 256), dtype=np.float32))
    words = rng.integers(0, 2**32, (256, 32), np.uint32)
    scales, biases = bf16_fence_np(rng.standard_normal((2, 256, 4), dtype=np.float32)/32)
    weights = unpack_q4_g64(words, scales, biases)
    direct = rows <= 4 and sk == 1
    if not direct:
        weights = bf16_fence_np(weights)
    expected = x @ weights.T
    tid = np.arange(256)
    for plane in range(2):
        start = 64+128*plane
        dst = np.zeros((rows, 64), np.float32)
        if direct:
            # Each lane owns a 32-channel half-group.
            codes = (words[start:start+64, :, None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 15
            packets = x.reshape(rows, 1, 8, 32)
            qx = codes.astype(np.float32).reshape(64, 8, 32) * packets
            s = scales[start:start+64].repeat(2, axis=1)
            b = biases[start:start+64].repeat(2, axis=1)
            dst[:] = (s*qx.sum(-1) + b*packets.sum(-1)).sum(-1)
        elif rows <= 16:
            partials = np.stack([a @ b.T for a, b in zip(np.split(x, sk, axis=1),
                                                        np.split(weights[start:start+64], sk, axis=1))])
            dst[:] = partials.sum(0)
        else:
            for k in range(0, 256, 64):
                group = (start + tid//4)*4 + k//64
                for h in (0, 1):
                    w = words.ravel()[group*8 + h*4 + tid%4]
                    q = (w[:, None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 15
                    tile = q.astype(np.float32)*scales.ravel()[group, None] + biases.ravel()[group, None]
                    a = k + 32*h
                    dst += x[:, a:a+32] @ bf16_fence_np(tile).reshape(64, 32).T
        ref = expected[:, start:start+64]
        assert np.isfinite(dst).all()
        np.testing.assert_allclose(dst, ref, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("groups", [2, 3, 4])
@pytest.mark.parametrize("width,packets", [(64, 2), (64, 4), (32, 4)])
def test_nax_q4_tile_indexing(groups, width, packets):
    # Two uint4 or four uint2 loads cover a 64-channel row.
    # Check a partial row tile, including a nonzero output column offset.
    rng = np.random.default_rng(16)
    x = bf16_fence_np(rng.standard_normal((9, 64*groups), dtype=np.float32))
    words = rng.integers(0, 2**32, (256, 8*groups), dtype=np.uint32)
    scales, biases = bf16_fence_np(rng.standard_normal((2, 256, groups), dtype=np.float32))
    dense = bf16_fence_np(unpack_q4_g64(words, scales, biases))
    tid = np.arange(width*packets)
    ws = np.empty((2, width, 64), np.float32)
    for plane in range(2):
        col = 64 + plane*128
        acc = np.zeros((16, width), dtype=np.float32)
        for k in range(0, 64*groups, 64):
            group = (col+tid//packets)*groups + k//64
            packet = words.reshape(-1, 8//packets)[group*packets + tid%packets]
            codes = ((packet[..., None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 15)
            tile = codes.reshape(len(tid), -1).astype(np.float32) * scales.ravel()[group, None]
            tile += biases.ravel()[group, None]
            ws[(k//64)&1] = bf16_fence_np(tile).reshape(width, 64)
            xs = np.zeros((16, 64), dtype=np.float32)
            xs[:len(x)] = x[:, k:k+64]
            acc += xs @ ws[(k//64)&1].T
        np.testing.assert_allclose(acc[:9], x @ dense[col:col+width].T, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(acc[9:], 0., atol=1e-5)


@pytest.mark.parametrize("nax", [False, True])
def test_qwen3_8b_layout_and_offsets(nax, monkeypatch):
    if nax:
        monkeypatch.delenv("SELKIE_METAL_DISABLE_NAX", raising=False)
        monkeypatch.delenv("SELKIE_METAL_LANG_VERSION", raising=False)
    c = replace(_config("qwen3"), hidden_size=4096, intermediate_size=12288, head_dim=128,
                num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8,
                vocab_size=151936, max_position_embeddings=40960, rope_theta=1e6)
    sizes, tensors = weight_layout(c)
    assert len(tensors) == 907 and len(sizes) == 7
    kernels, plans, ids = build_hf_q4_program_spec(c, use_nax=nax)
    _check_program(c, kernels, plans, ids)
    assert not any("wide_red" in k for k in kernels)
    assert ("hf_gate_up_w32_sk4_nax" in kernels) == nax
    assert ("hf_gate_up_m16_simd" in kernels) != nax
    source = kernels["hf_gqa_split_1_nax" if nax else "hf_gqa_split_1"]["source"]
    assert "fast::exp2" in source and ("b+=64" if nax else "b+=32") in source
    assert "t += SPLITS*4" in kernels["hf_gqa_split_8" if nax else "hf_gqa_split_4"]["source"]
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


@pytest.mark.parametrize("family", ["qwen3", "qwen2", "llama"])
def test_load_weights(tmp_path, family):
    c, expected = _checkpoint(tmp_path, family)
    weights = load_hf_q4_weights(tmp_path)
    assert weights.config == c
    sizes, layout = weight_layout(c)
    assert layout.keys() == expected.keys() and weights.buffers.keys() == sizes.keys()
    assert weights.stats.tensors_loaded == len(expected)
    assert weights.stats.shards_read == (2 if c.tie_word_embeddings else 1)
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
        batch = max(int(k[8:]) for k, _ in buckets if k.startswith("decode_b"))
        _, _, ids = build_hf_q4_program_spec(self.config, max_batch=batch, max_seq_len=128, use_nax=False)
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


@pytest.mark.parametrize("chunk", [64, 128, 256, 1024, None])
def test_long_prefill_control(chunk):
    c = replace(_config("qwen3"), max_position_embeddings=2048)
    sizes, _ = weight_layout(c)
    weights = SimpleNamespace(config=c, buffers={k: np.zeros(n, np.uint8) for k, n in sizes.items()})
    ext = _Metal(c)
    engine = HFQ4Metal4Engine(weights, ext=ext, prefill_chunk=chunk)
    width = chunk or 1024
    with engine.open_episode() as ep:
        ep.prefill([i%128 for i in range(1031)])
        assert len(ext.calls) == math.ceil(1031/width)
        for i, (name, ctrl) in enumerate(ext.calls):
            assert name == f"prefill_c{width}"
            assert ctrl.pos[:ctrl.seq_len] == tuple(range(i*width, i*width+ctrl.seq_len))
            assert ctrl.tokens[:ctrl.seq_len] == tuple(j%128 for j in ctrl.pos[:ctrl.seq_len])
            assert ctrl.flags == (FLAG_SKIP_HEAD if i+1 < len(ext.calls) else 0)
        ep.step_ar(1)
        assert ext.calls[-1][1].pos == (1031,) + (0,)*(width-1)


def test_large_decode_and_pipeline_cache(tmp_path):
    c, _ = _checkpoint(tmp_path, "qwen3")
    ext = _Metal(c)
    ext.compile_program = Mock(wraps=ext.compile_program)
    weights = load_hf_q4_weights(tmp_path, ext=ext)
    with pytest.raises(ValueError, match="max_batch"):
        HFQ4Metal4Engine(weights, ext=ext, max_batch=65)
    with pytest.raises(ValueError, match="batch"):
        build_hf_q4_program_spec(c, max_batch=65, max_seq_len=128)
    engine = HFQ4Metal4Engine(weights, ext=ext, max_batch=64, max_seq_len=128, prefill_chunk=5)
    assert engine.pipeline_info() == {}
    ext.compile_program.assert_not_called()
    info = {"hf_lm_head_m16_simd": dict(static_tg_bytes=10240, thread_execution_width=32,
                                       max_total_threads_per_tg=1024, threads=[128, 1, 1])}
    ext.program_pipeline_info = Mock(return_value=info)
    assert engine.pipeline_info() == info
    with engine.open_episode() as ep:
        ext.program_pipeline_info.assert_called_once_with(ep._live().program)
        for rows, width in [(1, 1), (2, 4), (5, 16), (17, 32), (32, 32), (33, 64), (64, 64)]:
            result = ep.step_decode(range(rows))
            name, ctrl = ext.calls[-1]
            assert (name, ctrl.batch_size, ctrl.active_batch) == (f"decode_b{width}", width, rows)
            assert ctrl.tokens[:rows] == tuple(range(rows))
            np.testing.assert_array_equal(result.logits.argmax(1), result.argmax)
        ep.step_decode(range(17), bucket=64)
        assert ext.calls[-1][0] == "decode_b64"
        for bucket in (16, 24, 65):
            with pytest.raises(ValueError, match="bucket"):
                ep.step_decode(range(17), bucket=bucket)
    assert ext.compile_program.call_count == 1
    with engine.open_episode(max_batch=17, max_len=64) as ep:
        ep.step_decode(range(17), bucket=32)
        with pytest.raises(ValueError, match="bucket"):
            ep.step_decode(range(17), bucket=64)
        assert engine.pipeline_info(max_batch=17, max_len=64) == info
        ext.program_pipeline_info.assert_called_with(ep._live().program)
    assert ext.compile_program.call_count == 2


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
    tokenizer = SimpleNamespace(vocab_size=128, eos_token_ids=(127,))

    def create(path, ext, quant="auto"):
        monkeypatch.setattr(build_ext, "load_metal4_ext", lambda: ext)
        return serve_adapter.create_serve_engine(path, quant=quant, max_model_len=128, tokenizer=tokenizer)

    return create


@pytest.mark.parametrize("family,quant", [("qwen3", "auto"), ("qwen2", "auto"), ("llama", "q4")])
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


@pytest.mark.parametrize("blocked", [False, True])
def test_serve_qwen4(tmp_path, serve, monkeypatch, blocked):
    from selkie.models.qwen4 import Qwen4Config
    from selkie.tests.test_move1_wave61_e2e import _write_safetensors
    from selkie.weight_bundle import WeightBundle

    for name in ("mlx", "mlx.core", "torch"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    if blocked:
        monkeypatch.setitem(sys.modules, "mlx", None)
        monkeypatch.setitem(sys.modules, "mlx.core", None)
    c = Qwen4Config.tiny(max_len=128)
    raw = dict(asdict(c), model_type="qwen4_moe")
    (tmp_path / "config.json").write_text(json.dumps({"text_config": raw}))
    _, kinds, ple = qwen4_plan._weight_config(c, None, None, None)
    shapes, _ = qwen4_plan._source_shapes(c, kinds, ple)
    arrays = {name: np.zeros(shape, np.uint16) for name, shape in shapes.items()}
    _write_safetensors(tmp_path / "model.safetensors", arrays)
    index = dict(weight_map=dict.fromkeys(arrays, "model.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    visit = Mock(wraps=WeightBundle.visit_shards)
    monkeypatch.setattr(WeightBundle, "visit_shards", lambda *args: visit(*args))
    monkeypatch.setattr(qwen4_plan, "load_qwen4_native_weights", lambda *a, **kw: pytest.fail("legacy loader"))
    native = Mock()
    monkeypatch.setattr(qwen4_plan, "Qwen4NativeMetal4Engine", native)
    ext = _Metal(None)
    engine = serve(tmp_path, ext)
    visit.assert_called_once()
    native.assert_called_once()
    weights, = native.call_args.args
    assert native.call_args.kwargs == {"ext": ext}
    assert weights.stats.codec == "q4_g64" and weights.stats.shards_read == 1
    engine.close()
    if blocked:
        assert sys.modules["mlx"] is sys.modules["mlx.core"] is None
    else:
        assert "mlx" not in sys.modules
    assert "torch" not in sys.modules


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


@pytest.mark.parametrize("env", [None, "SELKIE_METAL_DISABLE_NAX", "SELKIE_METAL_LANG_VERSION"])
def test_portable_q4(monkeypatch, env):
    if env:
        monkeypatch.setenv(env, "4.0" if env.endswith("VERSION") else "1")
    c = _config("qwen2")
    kernels, plans, ids = build_hf_q4_program_spec(c, max_seq_len=128, use_nax=bool(env))
    source = "".join(set(k["source"] for k in kernels.values()))
    assert "simdgroup_matrix" in source
    for word in ("metal_tensor", "MetalPerformancePrimitives", "matmul2d", "mpp::"):
        assert word not in source
    _check_program(c, kernels, plans, ids)


def test_qwen2_config():
    from selkie.backends.metal4.hf_q4_engine import _config as parse
    from selkie.backends.metal4.hf_q4_kernels import supports_nax
    assert not supports_nax({"supports_apple10": False})
    raw = dict(asdict(_config("qwen2")), architectures=["Qwen2ForCausalLM"])
    tensors = {key+".weight": (None, {"dtype": "U32"}) for key in ("model.embed_tokens","lm_head")}
    assert not parse(raw, tensors).has_qk_norm
    with pytest.raises(ValueError, match="bias"):
        parse(dict(raw, attention_bias=True), tensors)
    with pytest.raises(ValueError, match="bias"):
        parse(raw, dict(tensors, **{"model.layers.0.self_attn.q_proj.bias": None}))
