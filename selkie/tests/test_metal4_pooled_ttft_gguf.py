"""Portable format, scheduling and lease checks plus live Metal 4 isolation tests."""
from dataclasses import replace
import json
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.metal4 import build_ext, hf_q4_engine as engine, qwen4_plan, serve_adapter
from selkie.backends.metal4.hf_q4_kernels import (
    HFQ4Ctrl, _Program, build_hf_q4_program_spec, scratch_region_layout, weight_layout,
)
from selkie.models.qwen4 import Qwen4Config
from selkie.numeric import bf16_fence_np
from selkie.serve.engine import BackendUnavailableError
from selkie.tests.test_metal4_breadth_v050 import _bf, _plane
from selkie.tests.test_metal4_hf_q4_serve import (
    _Metal, _checkpoint, _config, _kernel_body, _synthetic_layer,
)
from selkie.tests.test_v050_track5a_breadth_ux import _write_gguf
from selkie.tests.test_wave47_metal4 import _moe
from selkie.tests.test_wave66b_metal4_kinks import _check_barrier_soundness
from selkie.weight_bundle import WeightBundle, decode_gguf_blocks, encode_gguf_blocks


def _darwin_xcrun_available():
    return sys.platform == "darwin" and bool(shutil.which("xcrun"))


def _darwin_metal4_available():
    if sys.platform != "darwin":
        return False
    # On macOS 26+ with Xcode CLI tools, let load_metal4_ext() raise loudly on C++ build regressions.
    major = int((platform.mac_ver()[0].split(".")[0] or "0"))
    if major >= 26 and shutil.which("xcrun"):
        return True
    return build_ext.metal4_ext_available()


live = pytest.mark.skipif(not _darwin_metal4_available(), reason="requires Darwin Metal 4")
msl_live = pytest.mark.skipif(not _darwin_xcrun_available(), reason="requires Darwin xcrun metal")

# Independent physical layout and inclusive code bounds.
FORMATS = {
    3: ("gguf_q4_1", 32, 20, 0, 15),
    6: ("gguf_q5_0", 32, 22, -16, 15),
    7: ("gguf_q5_1", 32, 24, 0, 31),
    13: ("gguf_q5_k", 256, 176, 0, 31),
}


def _scalar(block, kind):
    d = np.float32(struct.unpack_from("<e", block)[0])
    if kind != 6:
        m = np.float32(struct.unpack_from("<e", block, 2)[0])
    if kind == 13:
        factors = block[4:16]
        for g in range(8):
            if g < 4:
                sc, mn = factors[g] & 63, factors[g+4] & 63
            else:
                sc = (factors[g+4] & 15) + 16 * (factors[g-4] >> 6)
                mn = (factors[g+4] >> 4) + 16 * (factors[g] >> 6)
            for j in range(32):
                low = (block[48 + 32*(g//2) + j] >> (4*(g%2))) & 15
                code = low + 16 * ((block[16+j] >> g) & 1)
                yield (d * np.float32(sc)) * np.float32(code) - (m * np.float32(mn))
    else:
        qh = 0 if kind == 3 else struct.unpack_from("<I", block, 2 if kind == 6 else 4)[0]
        for j in range(32):
            nibble = (block[{3: 4, 6: 6, 7: 8}[kind] + j%16] >> (4*(j//16))) & 15
            code = nibble | (((qh >> j) & 1) << 4)
            yield d * np.float32(code-16) if kind == 6 else d * np.float32(code) + m


def _blocks(kind, shape):
    fmt, width, _, lo, hi = FORMATS[kind]
    rng = np.random.default_rng(513 + kind)
    n = int(np.prod(shape)) // width
    codes = rng.integers(lo, hi+1, shape)
    codes.flat[:2] = lo, hi
    d = rng.uniform(0.0001, 0.002, n).astype("<f2")
    args = {}
    if kind == 13:
        args.update(scales=rng.integers(64, size=(n, 8)), mins=rng.integers(64, size=(n, 8)),
                    dmin=rng.uniform(0, 0.01, n).astype("<f2"))
    elif kind != 6:
        args["m"] = rng.uniform(-0.03, 0.01, n).astype("<f2")
    return codes, d, args, encode_gguf_blocks(codes, fmt, d, **args)


@pytest.mark.parametrize("kind", FORMATS)
def test_block_layout_and_invalid_codes(kind):
    fmt, width, size, lo, hi = FORMATS[kind]
    codes, d, args, raw = _blocks(kind, (3, 512))
    assert raw.shape == (3, 512//width * size)
    ref = np.array([list(_scalar(b.tobytes(), kind)) for b in raw.reshape(-1, size)], "f4")
    values = codes.reshape(len(d), width).astype("f4")
    if kind == 13:
        sc, mn = (args[k].astype("f4").repeat(32, axis=1) for k in ("scales", "mins"))
        expected = (d.astype("f4")[:, None]*sc)*values - args["dmin"].astype("f4")[:, None]*mn
    else:
        expected = d.astype("f4")[:, None]*values
        if kind != 6:
            expected += args["m"][:, None]
    actual = decode_gguf_blocks(raw, fmt)
    assert actual.dtype == np.float32 and actual.shape == codes.shape
    assert actual.tobytes() == ref.tobytes() == expected.tobytes()
    for bad in (lo-1, hi+1):
        codes.flat[0] = bad
        with pytest.raises(ValueError, match="integer"):
            encode_gguf_blocks(codes, fmt, d, **args)
    codes.flat[0] = lo
    for field in ("d", *args):
        invalid = dict(args, d=d)
        invalid[field] = invalid[field].copy()
        invalid[field].flat[-1] = 64 if field in ("scales", "mins") else np.inf
        with pytest.raises(ValueError):
            encode_gguf_blocks(codes, fmt, **invalid)


@pytest.mark.parametrize("kind", FORMATS)
def test_mapped_nonfinite_scale_or_min(tmp_path, kind):
    _, _, size, _, _ = FORMATS[kind]
    for off in ((0,) if kind == 6 else (0, 2)):
        raw = _blocks(kind, (2, 512))[-1]
        raw[-1, -size+off:-size+off+2] = np.frombuffer(struct.pack("<e", np.nan), "u1")
        path = _write_gguf(tmp_path/"bad.gguf", {}, {"bad": ((2, 512), kind, raw)})
        with pytest.raises(ValueError, match="nonfinite GGUF"), WeightBundle(path).mapped():
            pass


def _gguf(path, length=32768):
    meta = {"general.architecture": "llama", "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": ["<s>", "</s>", *"abcdefghijklmnopqrstuvwxyz!?. "],
            "tokenizer.ggml.eos_token_id": 1, "tokenizer.ggml.bos_token_id": 0,
            "llama.embedding_length": 256, "llama.attention.head_count": 4,
            "llama.attention.head_count_kv": 2, "llama.attention.key_length": 64,
            "llama.block_count": 1, "llama.feed_forward_length": 256,
            "llama.context_length": length, "llama.attention.layer_norm_rms_epsilon": 1e-5}
    records = {key: ((256,), 0, np.ones(256, "f4"))
               for key in ("output_norm", "blk.0.attn_norm", "blk.0.ffn_norm")}
    for key, n, kind in (("token_embd", 32, 3), ("output", 32, 13),
                         ("blk.0.attn_q", 256, 13), ("blk.0.attn_k", 128, 6),
                         ("blk.0.attn_v", 128, 7), ("blk.0.attn_output", 256, 3),
                         ("blk.0.ffn_gate", 256, 6), ("blk.0.ffn_up", 256, 7),
                         ("blk.0.ffn_down", 256, 13)):
        shape = (n, 256)
        records[key] = (shape, kind, _blocks(kind, shape)[-1])
    return _write_gguf(path, meta, records)


def test_mixed_gguf_bundle_and_python_loader(tmp_path):
    path = _gguf(tmp_path/"mixed.gguf")
    bundle = WeightBundle(path)
    weights = engine.load_gguf_q4_weights(path)
    assert all(not b.flags.writeable for b in weights.buffers.values())
    with bundle.mapped() as data:
        embed = decode_gguf_blocks(data["token_embd.weight"].codes, "gguf_q4_1")
        np.testing.assert_array_equal(_plane(weights, "model.embed_tokens.weight"), _bf(embed))
        for label, kind in (("q", 13), ("k", 6), ("v", 7), ("output", 3)):
            name = f"blk.0.attn_{label}.weight"
            scheme = bundle[name].scheme
            assert (scheme.format, scheme.bits, scheme.group_size, scheme.zero_mode) == (
                FORMATS[kind][0], 4 if kind == 3 else 5, 32, "sym_off16" if kind == 6 else "affine_f32")
            x = decode_gguf_blocks(data[name].codes, scheme.format)
            if label in ("q", "k"):
                x = x.reshape(-1, 32, 2, 256).swapaxes(1, 2).reshape(-1, 256)
            x = x.reshape(len(x), -1, 64)
            b = bf16_fence_np(x.min(-1))
            s = bf16_fence_np(np.maximum(x.max(-1)-b, 0)/15)
            key = f"model.layers.0.self_attn.{label[0]}_proj."
            np.testing.assert_array_equal(_plane(weights, key+"biases"), _bf(b))
            np.testing.assert_array_equal(_plane(weights, key+"scales"), _bf(s))
            q = (_plane(weights, key+"weight")[..., None] >> (4*np.arange(8)) & 15).reshape(x.shape)
            np.testing.assert_array_equal(q, np.rint((x-b[..., None])/s[..., None]).clip(0, 15))


@live
def test_native_gguf_parity(tmp_path):
    ext = build_ext.load_metal4_ext()
    path = _gguf(tmp_path/"mixed.gguf")
    cpu, native = (engine.load_gguf_q4_weights(path, ext=e) for e in (None, ext))
    for key in weight_layout(cpu.config)[1]:
        np.testing.assert_array_equal(_plane(cpu, key), _plane(native, key))
    for kind, (fmt, *_) in FORMATS.items():
        widths = (256, 512) if kind == 13 else (32, 64, 192, 320, 512)
        for cols in widths:
            raw = _blocks(kind, (16, cols))[-1]
            for rope in (0, 8):
                cases = [(ext.dequant_gguf_to_bf16_into, (16 * cols * 2,))]
                if cols % 64 == 0:
                    cases.append((ext.repack_gguf_to_q4_g64_into,
                                  (16 * cols // 2, 16 * cols // 32, 16 * cols // 32)))
                for fn, sizes in cases:
                    expected = [(bytearray(n+8), 4) for n in sizes]
                    actual = [(bytearray(n+8), 4) for n in sizes]
                    engine._gguf_numpy(raw, fmt, 16, cols, rope, expected)
                    fn(raw, kind, 16, cols, rope, *(a for pair in actual for a in pair))
                    assert actual == expected


def test_short_plans_geometry_and_barriers():
    c = replace(_config("qwen3"), hidden_size=256, num_attention_heads=4, num_key_value_heads=2)
    p = _Program(c, 16, 128, 64, False, short_prefill=True, bursts=True)
    kernels, plans, ids = p.build()
    total, regions = scratch_region_layout(c, 16, 64)
    assert total == p.slots[ids["scratch"]]["nbytes"]
    for name, off, size, row_bytes in regions:
        assert p.locations[name] == (ids["scratch"], off)
        assert size % 128 == 0 and p.region_sizes[ids["scratch"], off] == size
        assert bool(row_bytes) == (name not in ("partial", "candidates", "nax_sk"))
    for plan in plans.values():
        _check_barrier_soundness(plan, p.region_sizes)
    for m, threads, suffix in ((16, 128, "m16_simd"), (32, 256, "m32_simd"), (64, 256, "wide_simd")):
        ops = {op["kernel_id"]: op for e in plans[f"prefill_c{m}", 1]["epochs"] for op in e["ops"]}
        for kind in ("gate_up", "qkv", "down_proj", "o_proj"):
            name = f"hf_{kind}_{suffix}"
            body = _kernel_body(kernels, name)
            assert f"M = {m}, SK = 1" in body and "COLS = M <= 32 ? 2 : 4" in body
            assert "sk_out" not in body
            assert ops[name]["threads"] == kernels[name]["threads"] == (threads, 1, 1)
            assert ops[name]["grid"][1:] == (1, 1)
        cols = 2 if m <= 32 else 4
        cells = [(sg//(8//cols)*16 + i, sg%(8//cols)*8*cols + j)
                 for sg in range(threads//32) for i in range(16) for j in range(8*cols)]
        assert sorted(cells) == [(i, j) for i in range(m) for j in range(64)]
    decode = [op["kernel_id"] for e in plans["decode_b16", 1]["epochs"] for op in e["ops"]]
    assert any("sk_out" in _kernel_body(kernels, k) for k in decode if k.startswith("hf_gate_up_"))
    assert "r+=(THREADS/32)" in _kernel_body(kernels, "hf_lm_head_m16_simd")


def test_short_plan_gating_and_moe():
    c = _moe(num_hidden_layers=1)
    for nax, short in ((False, True), (False, False), (True, True)):
        p = _Program(c, 1, 128, 64, nax, short_prefill=short, grouped_min_rows=32)
        _, plans, _ = p.build()
        names = {k for k, _ in plans if k.startswith("prefill")}
        extra = {"prefill_c16", "prefill_c32", "prefill_c32_grouped"} if short and not nax else set()
        assert names == {"prefill_c64", "prefill_c64_grouped"} | extra
        for plan in plans.values():
            _check_barrier_soundness(plan, p.region_sizes)


@msl_live
@pytest.mark.parametrize("nax", [True, False])
def test_msl_werror(nax, monkeypatch):
    monkeypatch.delenv("SELKIE_METAL_DISABLE_NAX", raising=False)
    monkeypatch.delenv("SELKIE_METAL_LANG_VERSION", raising=False)
    c = replace(_config("qwen3"), hidden_size=1024, intermediate_size=1024,
                num_attention_heads=4, head_dim=128, num_hidden_layers=1)
    kernels, _, _ = build_hf_q4_program_spec(c, max_seq_len=128, use_nax=nax, bursts=True, short_prefill=True)
    sources = {v["source"] for v in kernels.values()}
    runner = Path(engine.__file__).with_name("runner.cpp").read_text()
    sources.add(runner.split('kStridedWipeSource[] = R"MSL(')[1].split(')MSL"')[0])
    for source in sources:
        subprocess.run(["xcrun", "metal", "-std=metal4.1", "-fno-fast-math", "-Werror",
                        "-c", "-x", "metal", "-", "-o", "/dev/null"],
                       input=source, text=True, check=True, timeout=90)


@live
def test_live_short_prefill_matches_wide():
    weights, _ = _synthetic_layer()
    opts = dict(max_batch=1, max_seq_len=128, prefill_chunk=64, use_nax=False)
    for w in (weights,):
        wide, short = (engine.HFQ4Metal4Engine(w, short_prefill=flag, **opts) for flag in (False, True))
        with wide.open_episode() as ref, short.open_episode() as ep:
            for n in (13, 20, 24, 32, 64):
                a, b = (e.prefill(range(n), start_pos=0, capture_logits=True) for e in (ref, ep))
                np.testing.assert_array_equal(a.argmax, b.argmax)
                np.testing.assert_allclose(a.logits, b.logits, atol=1e-5, rtol=0)
    # Also test non-exact BF16 scale/bias weights to exercise the M=16 BF16 weight rounding fence.
    rng = np.random.default_rng(77)
    buffers = {}
    for fam, buf in weights.buffers.items():
        arr = np.frombuffer(buf, np.uint8).copy()
        if fam in ("qkv", "o_proj", "gate_up", "down_proj"):
            u16 = arr.view("<u2")
            # Perturb tail scales/biases to non-power-of-two BF16 values.
            n_tail = max(1, u16.size // 9)
            vals = bf16_fence_np(rng.uniform(0.013, 0.097, n_tail).astype(np.float32))
            u16[-n_tail:] = (vals.view("<u4") >> 16).astype("<u2")
        buffers[fam] = arr
    w2 = SimpleNamespace(config=weights.config, buffers=buffers)
    wide2, short2 = (engine.HFQ4Metal4Engine(w2, short_prefill=flag, **opts) for flag in (False, True))
    with wide2.open_episode() as ref, short2.open_episode() as ep:
        for n in (13, 20, 32):
            a, b = (e.prefill(range(n), start_pos=0, capture_logits=True) for e in (ref, ep))
            np.testing.assert_array_equal(a.argmax, b.argmax)
            np.testing.assert_allclose(a.logits, b.logits, atol=1e-5, rtol=0)


class _PoolMetal(_Metal):
    def __init__(self, config):
        super().__init__(config)
        self.resets = []

    def compile_program(self, kernels, buckets, mode):
        layout = _Program(self.config, 1, 128, 64, bursts=("burst_init", 1) in buckets)
        return SimpleNamespace(plans=buckets, ids=layout.ids)

    def open_episode(self, program, bindings):
        plan = program.plans["decode_b1", 1]
        slots = {s["slot_id"]: bytearray(s["nbytes"]) if s["storage"] else bindings[s["slot_id"]][1]
                 for s in plan["slots"]}
        assert slots.keys() == bindings.keys() == set(program.ids.values())
        return SimpleNamespace(program=program, slots=slots, wipe=plan["wipe_slots"], closed=False)

    def reset_episode(self, ep, ranges):
        assert not ep.closed and set(ranges) <= set(ep.wipe)
        total = 0
        for i in ep.wipe:
            buf = ep.slots[i]
            for span in ranges.get(i, [(0, len(buf))]):
                offset, size = span[:2]
                stride, count = span[2:] or (0, 1)
                assert size > 0 and count >= 1
                for k in range(count):
                    start = offset + k*stride
                    assert 0 <= start < start+size <= len(buf)
                    buf[start:start+size] = bytes(size)
                    total += size
        self.resets.append(ranges)
        return dict(wiped_slots=tuple(sorted(ep.wipe)), wiped_bytes=total, wipe_verified=True,
                    verify_zero_status=0, residency_detached=False, quarantine_triggered=False,
                    allocation_count=len(ep.slots), pooled_reuse=True)


def _mock_engine(c=None, *, batch=1, length=2048, **opts):
    c = c or replace(_config("qwen3"), max_position_embeddings=65536)
    ext = _PoolMetal(c)
    weights = SimpleNamespace(config=c, buffers={name: np.zeros(size, "u1")
                                               for name, size in weight_layout(c)[0].items()})
    return engine.HFQ4Metal4Engine(weights, ext=ext, max_batch=batch, max_seq_len=length,
                                  prefill_chunk=64, reuse_episode_slot=True, **opts)


@pytest.mark.parametrize("n,width", [(1, 16), (13, 16), (16, 16), (17, 32), (20, 32),
                                     (24, 32), (32, 32), (33, 64), (64, 64), (77, 16)])
def test_short_dispatch(n, width):
    native = _mock_engine(short_prefill=True)
    with native.open_episode() as ep:
        ep.prefill(range(n))
        expected = ["prefill_c64"] if n > 64 else []
        assert [k for k, _ in native.ext.calls] == [*expected, f"prefill_c{width}"]
        assert ep._hwm_rows == min(n, 64) and ep._hwm_kv_pos == [n]
    native.close()


def test_pool_wipe_high_water_and_teardown():
    native = _mock_engine()
    assert native.short_prefill and not native.pooled_slot_count
    with native.open_episode() as ep:
        cap = ep._live()
        ep.prefill(range(24))
        ep.step_ar(1)
        ep.reset_batch_pos(pos=2)
        ep.prefill([0, 1])
        assert ep._hwm_kv_pos == [25] and ep._hwm_rows == 24
        ranges, expected = ep._hwm_wipe_ranges()
        for key in ("kv_k", "kv_v"):
            assert ranges[ep._slots[key]] == [(0, 25*128, 2048*128, 2)]
        for name, off, size, row in ep._scratch_layout:
            if name != "nax_sk":
                assert (off, 24*row if row else size) in ranges[ep._slots["scratch"]]
    receipt = ep.close()
    assert expected <= receipt["wiped_bytes"] < ep._wipe_bytes // 4
    assert receipt["pooled_reuse"] and receipt["wipe_verified"] and not receipt["quarantine_triggered"]
    assert not receipt["residency_detached"] and native.pooled_slot_count == 1
    with native.open_episode() as second:
        assert second._live() is cap and native.pooled_slot_count == 0
        assert second._hwm_kv_pos == [0] and not second._used_plans
        assert second._hwm_wipe_ranges()[0][second._slots["kv_v"]] == []
    teardown, = native.close()
    assert teardown["allocation_count"] == 0 and teardown["residency_detached"] is True
    assert native.pooled_slot_count == 0 and native.close() == [teardown]
    with pytest.raises(RuntimeError, match="engine is closed"):
        native.open_episode()


@pytest.mark.parametrize("batch", [1, 3])
def test_padded_stride_and_per_row_high_water(batch):
    c = replace(_config("qwen3"), num_attention_heads=4, num_key_value_heads=2, head_dim=24)
    native = _mock_engine(c, batch=batch, length=113)
    with native.open_episode() as ep:
        ep.prefill(range(7), batch_idx=batch-1)
        ep.step_decode([1]*batch)
        ep.reset_batch_pos(batch-1)
        ep._submit("prefill_c16", HFQ4Ctrl(tokens=(1, 2), pos=(21, 3), seq_len=2, max_len=113))
        marks = [22] if batch == 1 else [22, 1, 8]
        assert ep._hwm_kv_pos == marks
        stride = (113 * 96 * batch + 127)//128*128
        spans = [(layer*stride + row*113*96, pos*48, 113*48, 2)
                 for layer in range(2) for row, pos in enumerate(marks)]
        ranges, _ = ep._hwm_wipe_ranges()
        assert ranges[ep._slots["kv_k"]] == ranges[ep._slots["kv_v"]] == spans
    native.close()


def test_split_k_and_failed_burst_are_covered():
    c = replace(_config("qwen3"), hidden_size=256, num_attention_heads=4)
    native = _mock_engine(c, batch=16, length=128)

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted burst")

    native.ext.submit_burst = fail
    with native.open_episode() as ep:
        _, sk, size, _ = ep._scratch_layout[-1]
        scratch = ep._slots["scratch"]
        assert size and (sk, size) not in ep._hwm_wipe_ranges()[0][scratch]
        with pytest.raises(RuntimeError, match="interrupted"):
            ep.submit_decode_burst([1]*5, k=8)
        assert ep._hwm_rows == 5 and ep._hwm_kv_pos == [8]*5 + [0]*11
        assert "decode_b16" in ep._used_plans & ep._nax_sk_plans
        assert (sk, size) in ep._hwm_wipe_ranges()[0][scratch]
    native.close()


def test_moe_scratch_falls_back_to_full_wipe():
    c = _moe(num_hidden_layers=1, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
             head_dim=64, vocab_size=128, moe_intermediate_size=64)
    native = _mock_engine(c, length=128)
    with native.open_episode() as ep:
        ep.prefill(range(8))
        assert "prefill_c16_grouped" in ep._used_plans
        ranges, expected = ep._hwm_wipe_ranges()
        assert set(ranges) == {ep._slots["kv_k"], ep._slots["kv_v"]}
        assert expected == ep._wipe_bytes - 2*(128-8)*128
    native.close()


@pytest.mark.parametrize("bad", [{"wipe_verified": False}, {"quarantine_triggered": True},
                                {"verify_zero_status": 1}, {"wiped_slots": ()}, {"wiped_bytes": 0},
                                {"pooled_reuse": False}, {"residency_detached": True},
                                {"allocation_count": 0}])
def test_failed_verification_never_pools(bad):
    native = _mock_engine()
    ep = native.open_episode()
    reset = native.ext.reset_episode
    native.ext.reset_episode = lambda *args: {**reset(*args), **bad}
    with pytest.raises(RuntimeError, match="verification failed"):
        ep.close()
    assert not native.pooled_slot_count and len(native.ext.receipts) == 1


def test_capacity_keys_pool_overflow_and_shutdown_during_reset():
    native = _mock_engine(pool_size=2)
    a, b, c = (native.open_episode() for _ in range(3))
    a.close()
    b.close()
    assert c.close()["residency_detached"] and native.pooled_slot_count == 2
    with native.open_episode(max_len=64):
        assert native.pooled_slot_count == 2
    assert native.pooled_slot_count == 3
    ep = native.open_episode()
    reset = native.ext.reset_episode

    def closing_reset(*args):
        assert len(native.close()) == 2
        return reset(*args)

    native.ext.reset_episode = closing_reset
    ep.close()
    assert not native.pooled_slot_count and len(native.close()) == 3
    assert len(native.ext.receipts) == 4


@pytest.mark.parametrize("opts", [{"pool_size": x} for x in (0, 65, True, 1.5)] + [{"reuse_episode_slot": 1}])
def test_invalid_pool_options(opts):
    with pytest.raises(ValueError):
        engine.HFQ4Metal4Engine(None, ext=None, **opts)


def test_direct_submit_numpy_positions_and_lock():
    native = _mock_engine(length=512)
    with native.open_episode() as ep:
        for scalar, expected_hwm in ((np.uint8(255), 256), (np.int8(127), 128), (np.int64(300), 301)):
            ctrl = HFQ4Ctrl(tokens=(1,), pos=(scalar,), batch_size=1, active_batch=1,
                            batch_idx=0, start_pos=0, seq_len=1, max_len=512)
            ep._submit("decode_b1", ctrl)
            assert ep._hwm_kv_pos[0] >= expected_hwm
            assert type(ep._hwm_kv_pos[0]) is int
        ranges, _ = ep._hwm_wipe_ranges()
        assert all(type(v) is int for span in ranges[ep._slots["kv_k"]] for v in span)
        # Verify _submit acquires the episode operation lock (blocks concurrent close).
        entered, release = threading.Event(), threading.Event()
        orig = native.ext.submit

        def slow_submit(*args, **kwargs):
            entered.set()
            release.wait(timeout=5)
            return orig(*args, **kwargs)

        native.ext.submit = slow_submit
        ctrl = HFQ4Ctrl(tokens=(1,), pos=(0,), batch_size=1, active_batch=1,
                        batch_idx=0, start_pos=0, seq_len=1, max_len=512)
        t = threading.Thread(target=ep._submit, args=("decode_b1", ctrl))
        t.start()
        assert entered.wait(timeout=5)
        with pytest.raises(RuntimeError, match="episode busy"):
            ep.close()
        release.set()
        t.join(timeout=5)
        native.ext.submit = orig
    assert native.pooled_slot_count == 1
    # Closing engine clears programs/buffers while still tearing down an active episode on close.
    ep2 = native.open_episode()
    native.close()
    assert not native._programs and not native._buffers
    ep2.close()
    assert len(native.ext.receipts) == 1


@live
def test_live_poison_reuse_and_teardown(tmp_path):
    ext = build_ext.load_metal4_ext()
    weights = engine.load_gguf_q4_weights(_gguf(tmp_path/"poison.gguf"), ext=ext)
    native = engine.HFQ4Metal4Engine(weights, ext=ext, max_batch=1, max_seq_len=8192,
                                    prefill_chunk=128, use_nax=False, reuse_episode_slot=True)
    with native.open_episode() as ep:
        cap, ids = ep._live(), ep._slots
        ep.prefill([i % 32 for i in range(64)], capture_logits=True)
        ep.reset_batch_pos()
        for name in ("kv_k", "kv_v", "scratch"):
            sid = ids[name]
            assert ext._verify_slot_for_test(cap, sid) != 0
            # An odd length at an odd offset beyond every written row.
            off = (97*weights.config.hidden_size*2 if name == "scratch" else 5000*weights.config.head_dim*2) + 3
            ext.write_slot_range(cap, sid, off, b"dirty!!")
            assert ext.read_slot_range(cap, sid, off, 7) == b"dirty!!"
        ranges, expected = ep._hwm_wipe_ranges()
        assert ranges[ids["kv_k"]] == [(0, 64*128, 8192*128, 2)]
    r = ep.wipe_receipt
    assert r["pooled_reuse"] and r["wipe_verified"] and not r["quarantine_triggered"]
    assert expected + 21 <= r["wiped_bytes"] < ep._wipe_bytes // 4
    with native.open_episode() as second:
        assert second._live() is cap
        for name in ("kv_k", "kv_v", "scratch", "ctrl", "out", "logits", "rcb",
                     "burst_seed", "burst_state", "burst_result", "burst_stops"):
            sid = ids[name]
            assert ext._verify_slot_for_test(cap, sid) == 0
            raw = ext.read_slot_bytes(cap, sid)
            assert raw and raw == bytes(len(raw))
    receipt, = native.close()
    assert receipt["allocation_count"] == 0 and receipt["residency_detached"] is True


@live
def test_live_native_reset_bounds_and_strides():
    ext = build_ext.load_metal4_ext()
    weights, _ = _synthetic_layer()
    native = engine.HFQ4Metal4Engine(weights, ext=ext, max_batch=1, max_seq_len=128, use_nax=False)
    with native.open_episode() as ep:
        cap, sid = ep._live(), ep._slots["kv_k"]
        length = len(ext.read_slot_bytes(cap, sid))
        with ext.read_output(cap), pytest.raises(RuntimeError, match="live output views"):
            ext.reset_episode(cap)
        for bad in ({ep._slots["embed"]: None}, {999999: []}, {sid: [(0, 2, 1, 2)]},
                    {sid: [(length, 1)]}, {sid: [(0, 1, 2, 0)]}, {sid: [(0, 4, 32, 2**62)]},
                    {sid: [(-1, 1)]}, {sid: [(1, 2, 3)]}):
            with pytest.raises(ValueError):
                ext.reset_episode(cap, bad)
        # GPU-written data lets us check gaps without host_dirty filling them.
        for start, size, stride in ((3, 11, 23), (8, 16, 32)):
            ep.prefill(range(32), start_pos=0)
            before = bytearray(ext.read_slot_bytes(cap, sid))
            assert any(before[:1024])
            for i in range(32):
                off = start + i*stride
                before[off:off+size] = bytes(size)
            r = ext.reset_episode(cap, {sid: [(start, size, stride, 32), (0, 0)]})
            assert r["wipe_verified"] and ext.read_slot_bytes(cap, sid) == before
        ext.write_slot_bytes(cap, sid, b"\x91"*length)
        ext.reset_episode(cap, {sid: []})
        assert ext.read_slot_bytes(cap, sid) == bytes(length)
        assert ext.reset_episode(cap, None)["wiped_bytes"] >= ep._wipe_bytes


@pytest.fixture
def metal(monkeypatch):
    ext = _PoolMetal(_config("qwen3"))
    monkeypatch.setattr(build_ext, "load_metal4_ext", lambda: ext)
    monkeypatch.setattr(serve_adapter, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(serve_adapter, "platform", SimpleNamespace(
        machine=lambda: "arm64", system=lambda: "Darwin", mac_ver=lambda: ("26.0", (), "")))
    return ext


@pytest.mark.parametrize("length", [8192, 16384, 32768])
def test_long_context_serving_engine_and_spec(tmp_path, metal, length):
    _checkpoint(tmp_path, "qwen3")
    path = tmp_path/"config.json"
    raw = json.loads(path.read_text())
    raw["max_position_embeddings"] = 65536
    path.write_text(json.dumps(raw))
    tokenizer = SimpleNamespace(vocab_size=128, eos_token_ids=(1,))
    adapter = serve_adapter.create_serve_engine(tmp_path, tokenizer=tokenizer, max_model_len=length)
    native = adapter._native
    assert native.reuse_episode_slot and native.max_seq_len == adapter.info.max_model_len == length
    with adapter.open_batched_episode() as ep:
        assert ep.max_len == length and ep._layer_stride == length*128
    assert native.pooled_slot_count == 1
    adapter.close()
    assert native._closed and not native.pooled_slot_count and len(metal.receipts) == 1
    gguf = _gguf(tmp_path/"long.gguf")
    adapter = serve_adapter.create_serve_engine(gguf, max_model_len=length)
    assert adapter.info.max_model_len == length
    adapter.close()
    adapter = serve_adapter.create_serve_engine(gguf)
    assert adapter.info.max_model_len == 4096
    adapter.close()


@pytest.mark.parametrize("limit,length", [(65536, 32769), (8192, 8193)])
def test_reject_oversized_context(tmp_path, metal, limit, length):
    c = replace(_config("qwen3"), max_position_embeddings=limit)
    with pytest.raises(ValueError):
        _mock_engine(c, length=length)
    with pytest.raises(ValueError):
        build_hf_q4_program_spec(c, max_seq_len=length, use_nax=False)
    with pytest.raises(BackendUnavailableError, match="max-model-len"):
        serve_adapter.create_serve_engine(_gguf(tmp_path/"bad.gguf", limit), max_model_len=length)


def test_inkling_context_limit(tmp_path, monkeypatch, metal):
    from selkie.backends.metal4 import inkling_ms_plan, inkling_ms_spec_plan

    config = dict(model_type="inkling_2_mini", max_position_embeddings=65536, max_len=16384)
    (tmp_path/"config.json").write_text(json.dumps(config))
    tokenizer = SimpleNamespace(vocab_size=128, eos_token_ids=(1,))
    weights = SimpleNamespace(config=SimpleNamespace(vocab_size=128, terminal_tokens=()))
    monkeypatch.setattr(inkling_ms_plan.InklingMSWeights, "from_hf_dir", lambda *a, **kw: weights)
    monkeypatch.setattr(inkling_ms_spec_plan, "InklingMSpecEngine", lambda w, **kw: SimpleNamespace(**kw))
    adapter = serve_adapter.create_serve_engine(tmp_path, tokenizer=tokenizer, max_model_len=16384)
    assert adapter._native.max_ctx == 16384
    adapter.close()
    with pytest.raises(BackendUnavailableError, match="max-model-len"):
        serve_adapter.create_serve_engine(tmp_path, tokenizer=tokenizer, max_model_len=16385)


def test_qwen4_context_by_layer_and_draft():
    assert qwen4_plan.build_qwen4_execution_plans(Qwen4Config.tiny()).max_len == 32
    qsa = Qwen4Config.tiny(max_len=65536)
    linear = replace(qsa, layers=2)
    assert qwen4_plan._qwen4_max_context(qsa) == qwen4_plan.MAX_QWEN4_QSA_LEN == 4096
    assert qwen4_plan._qwen4_max_context(linear) == qwen4_plan.MAX_QWEN4_LINEAR_LEN == 32768
    assert qwen4_plan._qwen4_max_context(replace(linear, max_len=123)) == 123
    weights = SimpleNamespace(layer_types=("linear_attention",)*4, draft=None)
    assert qwen4_plan._qwen4_max_context(qsa, weights) == 32768
    weights.draft = object()
    assert qwen4_plan._qwen4_max_context(qsa, weights) == 4096
    for build in (qwen4_plan.build_qwen4_execution_plans, qwen4_plan.build_qwen4_batched_program_spec):
        assert build(linear, max_len=32768)
        for config, length in ((linear, 32769), (qsa, 4097)):
            with pytest.raises(ValueError):
                build(config, max_len=length)
