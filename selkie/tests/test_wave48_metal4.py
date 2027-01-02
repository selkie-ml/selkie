"""Wave 48 Metal 4 Apple10 measured cold-DRAM Pareto policy checks.

Stage-1 SK=1 was falsified on live M5 Ultra serialized cold-DRAM decode
(+8.3..+12.1 ms regression due to probe_m5u_kink.py:1493 replay=false).
This suite verifies the adopted M5 Ultra winners:
- B=1: SIMT R1 (m1)
- B=2: SIMT R2 M4 (fused gate, zero NAX, zero SK scratch)
- B=3..16: NAX M=16 W=32 SG=4 SK=4 (all four body projections)
- B=17..32: NAX M=32 W=64 SG=8 SK=4/2 (unchanged optimal e8bda99 policy; SK=4 gate_up regressed +0.186 ms live)
- B=33..64: NAX M=64 W=64 SG=4 SK=4/2 (unchanged optimal e8bda99 policy)
"""
from dataclasses import replace
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import struct

import numpy as np
import pytest

from selkie.backends.metal4 import build_ext
from selkie.backends.metal4.hf_q4_engine import HFQ4Episode
from selkie.backends.metal4.hf_q4_kernels import (
    BURST_SEED, HFQ4Config, HFQ4Ctrl, _Program, _nax_projection, build_hf_q4_program_spec,
    decode_buckets, is_aligned_dense_nax, weight_layout,
)
from selkie.numeric import bf16_fence_np
from selkie.pack import unpack_q4_g64
from selkie.tests.test_wave47_metal4 import _FakeBurst, _moe


QWEN = HFQ4Config(
    model_type="qwen3", vocab_size=151936, hidden_size=4096, intermediate_size=12288,
    num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    rms_norm_eps=1e-6, rope_theta=1e6, group_size=64, bits=4, has_qk_norm=True,
    tie_word_embeddings=False, max_position_embeddings=40960, embed_quantized=True,
    lm_head_quantized=True)
LEGACY = ((1, 32), (4, 8), (16, 4), (32, 4), (64, 4))
DENSE = ((1, 32), (2, 8), (4, 8), (16, 8), (32, 4), (64, 4))


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    for key in ("SELKIE_METAL_LANG_VERSION", "SELKIE_METAL_DISABLE_NAX"):
        monkeypatch.delenv(key, raising=False)


def _ops(plan):
    return [e["ops"][0] for e in plan["epochs"]]


def test_bucket_policy():
    assert decode_buckets(64) == decode_buckets(64, use_nax=True) == LEGACY
    assert decode_buckets(64, config=QWEN) == LEGACY
    for c in (_moe(), replace(QWEN, hidden_size=192),
              replace(QWEN, head_dim=130), replace(QWEN, intermediate_size=12224)):
        assert not is_aligned_dense_nax(c, True)
        assert decode_buckets(64, config=c, use_nax=True) == LEGACY
    for c in (replace(QWEN, model_type="llama", has_qk_norm=False),
              replace(QWEN, hidden_size=1536), replace(QWEN, hidden_size=5120)):
        assert is_aligned_dense_nax(c, True)
        assert decode_buckets(64, config=c, use_nax=True) == DENSE
    for batch in range(1, 65):
        end = next(i+1 for i, (width, _) in enumerate(DENSE) if width >= batch)
        assert decode_buckets(batch, config=QWEN, use_nax=True) == DENSE[:end]


def test_dense_cold_dram_plans():
    p = _Program(QWEN, 64, 2048, 64, True, bursts=True)
    kernels, plans, ids = p.build()
    assert set(plans) == {(f"decode_b{b}", 1) for b, _ in DENSE} | {
        ("burst_init", 1), ("burst_advance", 1), ("prefill_c64", 1)}
    for b, splits in DENSE:
        plan = plans[f"decode_b{b}", 1]
        ops = _ops(plan)
        names = [op["kernel_id"] for op in ops]
        assert len(plan["epochs"]) == (328 if b <= 4 else 399)
        assert sum(e["pre_barrier"] == 2 for e in plan["epochs"]) == (327 if b <= 4 else 398)
        assert names.count(f"hf_gqa_split_{splits}") == 36
        if b <= 4:
            assert names[0] == "hf_embed"
            assert not any(name.endswith("_red") for name in names)
            if b <= 2:
                assert not any(name.endswith("_nax") for name in names)
                assert not any("_sk" in name for name in names)
            if b == 1:
                gate = p.sources["hf_gate_up_m1"]
                assert "simd_sum(acc[R+o][r])" in gate and "y[dst]" in gate and "sk_out" not in gate
            elif b == 2:
                gate = p.sources["hf_gate_up_m2_bf4"]
                assert "TILE = 2, R = 2, OUT = 4" in gate and "bfloat4 lo[OUT]" in gate
                assert "float4 sx[TILE]" in gate
                assert "simd_sum(acc[R+o][r])" in gate and "y[dst]" in gate and "sk_out" not in gate
                assert "TILE = 2, R = 4" in p.sources["hf_lm_head_m2"]
            else:
                gate = p.sources["hf_gate_up_m4_h4"]
                assert "TILE = 4, R = 2, OUT = 4" in gate and "half4 lo[OUT]" in gate
                assert "float4 sx[TILE]" in gate and "if (live == TILE)" in gate
                assert "simd_sum(acc[R+o][r])" in gate and "y[dst]" in gate and "sk_out" not in gate
                assert "hf_lm_head_w32_sk1_nax" in names and names[-1] == "hf_argmax_32"
            continue
        assert names[0] == "hf_embed_norm"
        assert names[-1] == "hf_argmax_64"
        for kind, n in (("qkv", 6144), ("o_proj", 4096), ("gate_up", 12288),
                        ("down_proj", 4096), ("lm_head", 151936)):
            selected = [op for op in ops if op["kernel_id"].startswith(f"hf_{kind}_")
                        and not op["kernel_id"].endswith("_red")]
            assert len(selected) == (1 if kind == "lm_head" else 36)
            op = selected[0]
            key = op["kernel_id"]
            src = p.sources[key]
            head = (kind == "lm_head")
            gate = (kind == "gate_up")
            if head:
                m, width, sk, sg = (16, 64, 1, 8) if b <= 16 else (b, 64, 1, 8 if b == 32 else 4)
                planes = 1
            elif b <= 16:
                m, width, sk, sg = 16, 32, 4, 4
                planes = 2 if gate else 1
            elif b == 32:
                m, width, sk, sg = 32, 64, 2 if gate else 4, 8
                planes = 2 if gate else 1
            else:
                m, width, sk, sg = 64, 64, 2 if gate else 4, 4
                planes = 2 if gate else 1
            assert op["grid"] == (n//width, (b+m-1)//m, sk*planes)
            assert kernels[key]["threads"] == op["threads"] == (sg*32, 1, 1)
            assert f"SK = {sk}, M = {m};" in src and f"SG = {sg};" in src
            assert f"WIDTH = {width};" in src and "PACKETS = THREADS/WIDTH" in src
            assert ("uint4 *words" if m == 64 else "uint2 *words") in src
            if sk > 1:
                assert f"sk_out[ulong(tg.z) * rows * N + dst] = v;" in src


def test_b64_scratch_matches_legacy_ceiling():
    p_new = _Program(QWEN, 64, 2048, 64, True)
    _, plans_new, ids_new = p_new.build()
    # B=64 stays 2*2*64*12288*4 = 12 MiB; B=32 stays 2*2*32*12288*4 = 6 MiB.
    sk_sid, sk_off = p_new.locations["nax_sk"]
    assert plans_new["decode_b64", 1]["slots"][ids_new["scratch"]]["nbytes"] - sk_off == 12 * 2**20
    p_b32 = _Program(QWEN, 32, 2048, 64, True)
    _, plans_b32, ids_b32 = p_b32.build()
    _, sk_off32 = p_b32.locations["nax_sk"]
    assert plans_b32["decode_b32", 1]["slots"][ids_b32["scratch"]]["nbytes"] - sk_off32 == 6 * 2**20


def test_odd_k_width32_sync():
    src = _nax_projection("gate_up", 192, 128, True, split_k=1, rows=16, width=32)
    assert src.count("threadgroup_barrier") == 2
    assert src.rindex("threadgroup_barrier") > src.index("op.run(")


@pytest.mark.parametrize("env", [None, "SELKIE_METAL_DISABLE_NAX", "SELKIE_METAL_LANG_VERSION"])
def test_portable_decode(env, monkeypatch):
    if env:
        monkeypatch.setenv(env, "4.0" if env.endswith("VERSION") else "1")
    kernels, plans, _ = build_hf_q4_program_spec(QWEN, max_batch=64, use_nax=bool(env))
    assert set(plans) == {("prefill_c64", 1)} | {(f"decode_b{b}", 1) for b, _ in LEGACY}
    source = "".join({k["source"] for k in kernels.values()})
    assert not any(word in source for word in ("matmul2d", "metal_tensor", "mpp::"))


def test_moe_keeps_legacy_decode():
    kernels, plans, _ = build_hf_q4_program_spec(_moe(), max_batch=64, use_nax=True, grouped_min_rows=4)
    assert {name for name, _ in plans if name.startswith("decode") and not name.endswith("_grouped")} == {
        f"decode_b{b}" for b, _ in LEGACY}
    assert "hf_moe_router_f32" in kernels and "hf_moe_router_q4" not in kernels
    assert "hf_qkv_sk4_nax" in kernels
    assert "hf_moe_gate_up_grouped_tm16_nax" in kernels
    assert "hf_moe_gate_up_grouped_tm32_nax" in kernels


def test_episode_and_k8_buckets():
    ext = _FakeBurst()
    ext.submit_burst = Mock(wraps=ext.submit_burst)
    engine = SimpleNamespace(ext=ext, config=QWEN, use_nax=True, prefill_chunk=64)
    slots = dict(burst_seed=0, burst_stops=1, burst_result=2)
    ep = HFQ4Episode(engine, 64, 512, (None, None, slots, (), 0))
    ep._submit_locked, ep._read = Mock(), Mock()
    for rows, width in ((1, 1), (2, 2), (3, 4), (4, 4), (5, 16), (16, 16), (17, 32), (32, 32), (33, 64), (64, 64)):
        ep.step_decode(range(rows))
        kind, ctrl = ep._submit_locked.call_args.args
        assert (kind, ctrl.batch_size, ctrl.active_batch) == (f"decode_b{width}", width, rows)
        result = ep.step_decode_burst(range(rows), k=8, stop_token_ids=(1,))
        _, _, rcb, k, inputs, burst_kind, init, advance = ext.submit_burst.call_args.args
        assert (burst_kind, k, init, advance) == (kind, 8, "burst_init", "burst_advance")
        assert BURST_SEED.unpack_from(inputs[0])[2:5] == (rows, width, 8)
        assert struct.unpack_from("<I", rcb, 48) == (1,)
        assert result.produced_counts == (1,) + (8,)*(rows-1)
    ep.step_decode([1, 2], bucket=4)
    assert ep._submit_locked.call_args.args[0] == "decode_b4"
    for bad in (1, 3, 8, 65):
        with pytest.raises(ValueError, match="bucket"):
            ep.step_decode([1, 2], bucket=bad)


def test_import_blocker():
    assert "torch" not in sys.modules and "mlx" not in sys.modules
    subprocess.run([sys.executable, "-B", "-c", """
import sys
class Block:
    def find_spec(self, name, *args):
        if name.partition('.')[0] in ('torch', 'mlx'):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
from selkie.backends.metal4 import hf_q4_engine, hf_q4_kernels, hf_q4_moe_kernels
assert 'torch' not in sys.modules and 'mlx' not in sys.modules
"""], check=True)


def _bf16(x):
    return (bf16_fence_np(x).view(np.uint32) >> 16).astype("<u2")


def _projection_probe():
    c = replace(QWEN, num_hidden_layers=1, vocab_size=128)
    p = _Program(c, 64, 16, 64, True, bursts=True)
    kernels, plans, ids = p.build()
    probes, used = {}, set()
    for b, _ in DENSE[1:]:
        plan = plans[f"decode_b{b}", 1]
        ops = [op for op in _ops(plan) if op["kernel_id"].startswith(
            ("hf_gate_up_", "hf_down_proj_", "hf_lm_head_", "hf_argmax_"))]
        # Keep lm_head ahead of down_proj because fused down_proj_sk4_red overwrites normalized.
        order = {"hf_lm_head_": 0, "hf_argmax_": 1, "hf_gate_up_": 2, "hf_down_proj_": 3}
        ops.sort(key=lambda op: next(v for pfx, v in order.items() if op["kernel_id"].startswith(pfx)))
        used.update(op["kernel_id"] for op in ops)
        epochs = [dict(pre_barrier=2 if i else 0, ops=[op]) for i, op in enumerate(ops)]
        probes[f"probe{b}", 1] = dict(plan, epochs=epochs, segments=[
            dict(kind="direct", start_epoch=0, end_epoch=len(epochs))])
    return p, {name: kernels[name] for name in used}, probes, ids


def _probe_buffers(p):
    rng = np.random.default_rng(48)
    sizes, tensors = weight_layout(p.c)
    buffers, dense = {}, {}
    for name, (family, offset, dtype, shape) in tensors.items():
        if family not in ("gate_up", "down_proj", "lm_head"):
            continue
        if family not in buffers:
            buffers[family] = bytearray(sizes[family])
        n, cols = shape
        if dtype == "U32":
            words = rng.integers(0, 2**32, (n, 24), dtype=np.uint32)
            dest = np.ndarray((n, cols//8, 8), "<u4", buffers[family], offset)
            dest[:, [0, 1, -1]] = words.reshape(n, 3, 8)
            scales = np.full((n, 3), 1/128, np.float32)
            dense[name.split(".")[-2]] = unpack_q4_g64(words, scales, -7.5*scales)
        else:
            dest = np.ndarray(shape, "<u2", buffers[family], offset)
            dest[:, [0, 1, -1]] = _bf16(1/128 if name.endswith(".scales") else -7.5/128)
    bindings = {i: ("owned", "shared", bytes(buffers[name]) if name in buffers else None)
                for name, i in p.ids.items()}
    x = rng.integers(-32, 33, (64, p.c.hidden_size)).astype("f4") / 64
    return bindings, dense, x


def test_live_projection_parity(monkeypatch):
    monkeypatch.setenv("SELKIE_METAL_LANG_VERSION", "4.1")
    if not build_ext.metal4_ext_available():
        pytest.skip("requires a Metal 4 device")
    ext = build_ext.load_metal4_ext()
    if not ext.device_info().get("supports_apple10"):
        pytest.skip("requires Apple10")
    p, kernels, plans, ids = _projection_probe()
    program = ext.compile_program(kernels, plans, mode="direct_m4")
    bindings, dense, x = _probe_buffers(p)
    wipe = tuple(s["slot_id"] for s in p.slots if s["storage"])
    engine = SimpleNamespace(ext=ext, config=p.c, use_nax=True, prefill_chunk=64)
    spec = program, bindings, ids, wipe, sum(p.slots[i]["nbytes"] for i in wipe)
    cols = np.r_[:128, -64:0]
    gate, up = (bf16_fence_np(x[:, cols] @ dense[key].T) for key in ("gate_proj", "up_proj"))
    expected_mlp = bf16_fence_np((gate / (1 + np.exp(-gate))) * up)
    expected_logits = x[:, cols] @ dense["lm_head"].T
    with HFQ4Episode(engine, 64, 16, spec) as ep:
        handle = ep._live()

        def write(name, data):
            ext.write_slot_range(handle, *p.locations[name], data)

        def read(name, width, dtype="<u2"):
            raw = ext.read_slot_range(handle, *p.locations[name], 64*width*np.dtype(dtype).itemsize)
            a = np.frombuffer(raw, dtype).reshape(64, width)
            return (a.astype(np.uint32) << 16).view("f4") if dtype == "<u2" else a

        def check(actual, expected, sentinel):
            assert np.max(np.abs(actual[live]-expected[live])) <= .01
            np.testing.assert_allclose(actual[live], expected[live], atol=.001, rtol=.005)
            np.testing.assert_array_equal(actual[~live], sentinel)

        write("normalized", _bf16(x))
        for rows in (2, 3, 4, 5, 16, 17, 32, 33, 64):
            b = next(w for w in ep._widths if w >= rows)
            done = np.zeros(64, "<u4")
            if rows not in (2, 17, 32, 64):
                done[[0, 16] if rows > 16 else [0]] = 1
            live = (np.arange(64) < rows) & (done == 0)
            ctrl = HFQ4Ctrl(batch_size=b, active_batch=rows, flags=5, max_len=16)
            write("ctrl", ctrl.pack() + done.tobytes())
            write("mlp", _bf16(np.full(expected_mlp.shape, -3, "f4")))
            write("hidden", _bf16(np.full(x.shape, .03125, "f4")))
            write("logits", np.full(expected_logits.shape, -5, "<f4"))
            write("out", np.full(64, -1, "<i4"))
            ext.submit(handle, 1, ep._rcb, sync=True, plan_kind=f"probe{b}")
            mlp = read("mlp", p.c.intermediate_size)
            check(mlp, expected_mlp, -3)
            # For b>=4, down_proj fuses ROW_NORM into sk4_red which overwrites normalized!
            # So re-write normalized after checking down_proj.
            down = bf16_fence_np(mlp[:, cols] @ dense["down_proj"].T)
            check(read("hidden", p.c.hidden_size), bf16_fence_np(.03125 + down), .03125)
            check(read("logits", p.c.vocab_size, "<f4"), expected_logits, -5)
            np.testing.assert_array_equal(read("out", 1, "<i4")[:, 0],
                                          np.where(live, expected_logits.argmax(1), -1))
            write("normalized", _bf16(x))
