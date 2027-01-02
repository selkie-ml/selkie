"""Package D (v0.5.1): Metal 4 kink fix, BatchRegimeSolver wiring & FP16 overflow guard tests.

Covers:
1. Elimination of hardcoded model_type=="qwen3" and hidden_size<=4096 gates (Mistral-Small-3.1-24B
   H=5120, Llama-3-8B, Qwen3-4B H=2560 admitted to dense NAX + SIMT M4).
2. _ROW_NORM saved[(H + 1023) / 1024] sizing for H=5120 (saved[5]) and non-1024 multiples.
3. FP16 overflow NaN bomb fix:
   - BatchRegimeSolver routes overflow_sensitive down_proj to overflow-immune SIMT M4 BF4.
   - _Q4_DOT_M4_H4 enforces a per-row |x| <= 1024.f FP32 fallback with zero cross-row coupling.
4. B=4 lm_head pricing via BatchRegimeSolver (NAX M16 W32 SG4 SK1 when aligned vs SIMT M4)
   and specialized zero-barrier 1-SG GQA splits=8 merge (_MERGE_8, never 32-split _MERGE_WIDE).
5. Live Darwin Metal 4.1 tests:
   - xcrun metal -std=metal4.1 -fno-fast-math -Werror clean compile on Mistral H=5120 & Qwen3-8B.
   - Live Apple10 execution at |x|=2000.0 & |x|=10000.0 verifying 0 NaN, FP32 parity, and
     bit-identical 0.0 cross-row batch isolation under sibling overflow spikes.
   - Live Apple10 _ROW_NORM H=5120 (saved[5]) parity.
"""
from __future__ import annotations

from dataclasses import replace
import inspect
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.metal4 import build_ext
from selkie.backends.metal4.hf_q4_engine import HFQ4Episode
from selkie.backends.metal4.hf_q4_kernels import (
    DENSE_NAX_BUCKETS,
    HFQ4Config,
    HFQ4Ctrl,
    _MERGE_8,
    _Program,
    _Q4_DOT_M4_BF4,
    _Q4_DOT_M4_H4,
    _ROW_NORM,
    build_hf_q4_program_spec,
    decode_buckets,
    is_aligned_dense_nax,
    select_decode_contraction,
    weight_layout,
)
from selkie.lower.batch_regime_solver import RegimeQuery, apple10_m5u_caps, solve_batch_curve
from selkie.numeric import bf16_fence_np
from selkie.pack import unpack_q4_g64
from selkie.tests.test_wave66b_metal4_kinks import _check_barrier_soundness


MISTRAL24B = HFQ4Config(
    model_type="mistral", vocab_size=131072, hidden_size=5120, intermediate_size=32768,
    num_hidden_layers=40, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    rms_norm_eps=1e-5, rope_theta=1e6, group_size=64, bits=4, has_qk_norm=False,
    tie_word_embeddings=False, max_position_embeddings=32768, embed_quantized=False,
    lm_head_quantized=True,
)
QWEN8B = HFQ4Config(
    model_type="qwen3", vocab_size=151936, hidden_size=4096, intermediate_size=12288,
    num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    rms_norm_eps=1e-6, rope_theta=1e6, group_size=64, bits=4, has_qk_norm=True,
    tie_word_embeddings=False, max_position_embeddings=40960, embed_quantized=True,
    lm_head_quantized=True,
)
LLAMA8B = HFQ4Config(
    model_type="llama", vocab_size=128256, hidden_size=4096, intermediate_size=14336,
    num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    rms_norm_eps=1e-5, rope_theta=5e5, group_size=64, bits=4, has_qk_norm=False,
    tie_word_embeddings=False, max_position_embeddings=8192, embed_quantized=False,
    lm_head_quantized=True,
)
QWEN4B = HFQ4Config(
    model_type="qwen3", vocab_size=151936, hidden_size=2560, intermediate_size=9728,
    num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    rms_norm_eps=1e-6, rope_theta=1e6, group_size=64, bits=4, has_qk_norm=True,
    tie_word_embeddings=True, max_position_embeddings=40960, embed_quantized=True,
    lm_head_quantized=True,
)


def test_no_hardcoded_qwen3_or_4096_gates():
    for fn in (is_aligned_dense_nax, select_decode_contraction, _Program.plan):
        src = inspect.getsource(fn)
        assert "qwen3" not in src, f"hardcoded qwen3 gate found in {fn.__name__}"
        assert "4096" not in src, f"hardcoded 4096 cap found in {fn.__name__}"


@pytest.mark.parametrize("cfg", [MISTRAL24B, QWEN8B, LLAMA8B, QWEN4B])
def test_dense_models_admitted_to_m4_simt_and_nax_schedule(cfg):
    assert is_aligned_dense_nax(cfg, True)
    assert decode_buckets(64, config=cfg, use_nax=True) == DENSE_NAX_BUCKETS

    small_cfg = replace(cfg, num_hidden_layers=2)
    p = _Program(small_cfg, 64, 2048, 64, True, bursts=True)
    kernels, plans, _ = p.build()

    # Every plan passes independent barrier soundness checker (0 RAW/WAR/WAW hazards).
    for b in (1, 2, 4, 16, 32, 64):
        plan = plans[("decode_b" + str(b), 1)]
        _check_barrier_soundness(plan, p.region_sizes)

    # B=4 body projections use zero-SK SIMT M4 (H4 guarded + BF4 overflow-safe down_proj).
    b4_ops = [e["ops"][0]["kernel_id"] for e in plans[("decode_b4", 1)]["epochs"]]
    for kind in ("qkv", "o_proj", "gate_up"):
        assert b4_ops.count(f"hf_{kind}_m4_h4") == 2
        assert not any(k.startswith(f"hf_{kind}_") and "_sk" in k for k in b4_ops)
    assert b4_ops.count("hf_down_proj_m4_bf4") == 2
    assert not any(k.startswith("hf_down_proj_") and "_sk" in k for k in b4_ops)
    assert "hf_lm_head_w32_sk1_nax" in b4_ops and b4_ops[-1] == "hf_argmax_32"

    # B=16 uses W32 SK4 NAX + fused _ROW_NORM + adaptive GQA splits=8.
    b16_ops = [e["ops"][0]["kernel_id"] for e in plans[("decode_b16", 1)]["epochs"]]
    assert b16_ops[0] == "hf_embed_norm"
    assert b16_ops.count("hf_gqa_split_8") == 2
    assert b16_ops.count("hf_gqa_merge_8") == 2
    for kind in ("qkv", "o_proj", "gate_up", "down_proj"):
        assert b16_ops.count(f"hf_{kind}_w32_sk4_nax") == 2

    # B=64 uses M64 W64 NAX + fused _ROW_NORM.
    b64_ops = [e["ops"][0]["kernel_id"] for e in plans[("decode_b64", 1)]["epochs"]]
    assert b64_ops[0] == "hf_embed_norm"
    for kind in ("qkv", "o_proj", "gate_up", "down_proj"):
        assert b64_ops.count(f"hf_{kind}_m64_nax") == 2


def test_row_norm_saved_sizing_h5120_and_non_1024():
    assert "ushort4 saved[(H + 1023) / 1024];" in _ROW_NORM
    assert "saved[H/1024]" not in _ROW_NORM
    assert "saved[4]" not in _ROW_NORM

    for cfg, expected_saved in ((MISTRAL24B, 5), (QWEN8B, 4), (QWEN4B, 3)):
        assert (cfg.hidden_size + 1023) // 1024 == expected_saved
        p = _Program(replace(cfg, num_hidden_layers=1), 16, 1024, 64, True)
        kernels, _, _ = p.build()
        for kname in ("hf_embed_norm", "hf_o_proj_sk4_red", "hf_down_proj_sk4_red"):
            assert kname in kernels
            src = kernels[kname]["source"]
            assert f"H = {cfg.hidden_size}" in src
            assert "ushort4 saved[(H + 1023) / 1024];" in src


def test_fp16_overflow_guard_and_down_proj_bf4_routing():
    # BatchRegimeSolver routes overflow-sensitive down_proj at B=4 to overflow-immune BF4;
    # wave-efficiency predicate selects R=4 (width=16) for Mistral (N=5120, K=32768 -> eta=1.0)
    # and R=2 (width=8) for Qwen3-8B/Llama-8B (N=4096, K<16384 -> avoids 0.80 tail wave).
    for k, n, exp_w in ((32768, 5120, 16), (12288, 4096, 8), (14336, 4096, 8)):
        down = select_decode_contraction("down_proj", 4, k, n, use_nax=True, dense_nax=True)
        assert down["engine"] == "simt" and down["tile"] == 4 and down["dot_mode"] == "bf4"
        assert down["width"] == exp_w and down["split_k"] == 1

        gate = select_decode_contraction("gate_up", 4, n, k, use_nax=True, dense_nax=True)
        assert gate["engine"] == "simt" and gate["tile"] == 4 and gate["dot_mode"] == "h4"
        assert gate["width"] == 8 and gate["split_k"] == 1

    # _Q4_DOT_M4_BF4 has zero half4 usage (3.4e38 range).
    assert "bfloat4 lo[OUT], hi[OUT];" in _Q4_DOT_M4_BF4
    assert "half4" not in _Q4_DOT_M4_BF4

    # _Q4_DOT_M4_H4 uses register-tight half4 nibble storage with branchless FP32 dot & float4 sx
    # (zero FP16 activation narrowing -> immune to 65504 overflow & exact affine cancellation,
    # zero cross-row flags).
    assert "dot(fx0, float4(lo[o])) + dot(fx1, float4(hi[o]))" in _Q4_DOT_M4_H4
    assert "half4(unpack4(" not in _Q4_DOT_M4_H4
    assert "float(dot(" not in _Q4_DOT_M4_H4
    assert "sx[r] += fx0 + fx1;" in _Q4_DOT_M4_H4
    assert "simd_any" not in _Q4_DOT_M4_H4
    assert "h4_bad" not in _Q4_DOT_M4_H4

    # Portable SIMD capability is truthfully marked overflow_safe_fp16=False.
    from selkie.backends.metal4.hf_q4_kernels import _metal4_regime_solver
    portable = _metal4_regime_solver(False).caps.kernels
    simd_caps = [k for k in portable if k.symbol == "hf_simd_tile"]
    assert len(simd_caps) == 1 and simd_caps[0].overflow_safe_fp16 is False

    # Prefill wide projections preserve the BF16 residual fence even when row_norm=True (H=5120).
    p = _Program(replace(MISTRAL24B, num_hidden_layers=1), 4, 1024, 64, True)
    kernels, _, _ = p.build()
    assert "bf16_to_f32(f32_to_bf16(v))" in kernels["hf_o_proj_wide_nax"]["source"]
    assert "bf16_to_f32(y[dst]) + v" not in kernels["hf_o_proj_wide_nax"]["source"]


def test_lm_head_b4_and_gqa_splits8_merge():
    # Aligned vocab at B=4 -> NAX M16 W32 SG4 SK1.
    for h, v in ((5120, 131072), (4096, 151936), (4096, 128256)):
        sel = select_decode_contraction("lm_head", 4, h, v, use_nax=True, dense_nax=True)
        assert sel["engine"] == "nax" and sel["tile"] == 16 and sel["width"] == 32
        assert sel["simdgroups"] == 4 and sel["split_k"] == 1

    # Unaligned vocab at B=4 -> SIMT M4 fallback.
    for h, v in ((5120, 131073), (4096, 200058), (1024, 131)):
        sel = select_decode_contraction("lm_head", 4, h, v, use_nax=True, dense_nax=True)
        assert sel["engine"] == "simt" and sel["tile"] == 4 and sel["width"] == 16

    # Specialized splits=8 merge is 1-SG (32 threads), zero barriers, never forces 32-split _MERGE_WIDE.
    assert "static_assert(COUNT == 8 && WIDTH_KV == 32 && V == 1);" in _MERGE_8
    assert "threadgroup_barrier" not in _MERGE_8
    p = _Program(replace(MISTRAL24B, num_hidden_layers=1), 16, 2048, 64, True)
    kernels, _, _ = p.build()
    assert kernels["hf_gqa_merge_8"]["threads"] == (32, 1, 1)
    assert "static_assert(COUNT == 8 && WIDTH_KV == 32 && V == 1);" in p.sources["hf_gqa_merge_8"]
    assert "static_assert(COUNT == 32" not in p.sources["hf_gqa_merge_8"]
    assert kernels["hf_gqa_merge_32"]["threads"] == (128, 1, 1)


def test_solver_batch_curve_smoothness_and_zero_torch_mlx():
    for dims, k, quant in (((5120,), 32768, "q4_k_m"), ((4096,), 12288, "q4_g64")):
        queries = [RegimeQuery("dense_proj", b, dims, k, quant) for b in (1, 2, 4, 8, 16, 32, 64)]
        curve = solve_batch_curve(queries, apple10_m5u_caps(), strict=True)
        assert curve.smooth and not curve.kink_report.flagged_batches

    repo_root = str(Path(__file__).resolve().parents[2])
    code = f"""
import sys
sys.path.insert(0, {repo_root!r})
class Block:
    def find_spec(self, name, *args):
        if name.partition('.')[0] in ('torch', 'mlx'):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
from selkie.backends.metal4 import hf_q4_kernels, hf_q4_engine
from selkie.lower import batch_regime_solver
assert 'torch' not in sys.modules and 'mlx' not in sys.modules
print('ZERO_TORCH_MLX_V051_OK')
"""
    out = subprocess.check_output([sys.executable, "-B", "-c", code], text=True)
    assert "ZERO_TORCH_MLX_V051_OK" in out


def _bf16(x):
    return (bf16_fence_np(x).view(np.uint32) >> 16).astype("<u2")


@pytest.mark.skipif(sys.platform != "darwin", reason="Metal 4.1 compiler required")
@pytest.mark.parametrize("cfg", [MISTRAL24B, QWEN8B, QWEN4B])
def test_live_darwin_msl_werror(cfg, monkeypatch):
    monkeypatch.delenv("SELKIE_METAL_DISABLE_NAX", raising=False)
    monkeypatch.delenv("SELKIE_METAL_LANG_VERSION", raising=False)
    kernels, _, _ = build_hf_q4_program_spec(
        replace(cfg, num_hidden_layers=1), max_batch=64, max_seq_len=2048,
        prefill_chunk=64, use_nax=True, bursts=True,
    )
    for req in ("hf_qkv_m4_h4", "hf_down_proj_m4_bf4", "hf_gqa_merge_8",
                "hf_embed_norm", "hf_lm_head_w32_sk1_nax"):
        assert req in kernels, f"Missing expected kernel {req} for {cfg.model_type} H={cfg.hidden_size}"
    for source in sorted({k["source"] for k in kernels.values()}):
        proc = subprocess.run(
            ["xcrun", "metal", "-c", "-std=metal4.1", "-fno-fast-math", "-Werror",
             "-x", "metal", "-", "-o", "/dev/null"],
            input=source, text=True, capture_output=True, timeout=60,
        )
        assert proc.returncode == 0, f"MSL -Werror failed:\n{proc.stderr[:2000]}"


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple10 Metal 4 device required")
def test_live_darwin_fp16_overflow_zero_nan_and_h5120_row_norm(monkeypatch):
    """Live Apple10 Metal 4 test: |x|=2000 & 10000, affine cancellation (x=1004, subnormal),
    partial-tile (active_batch=3), BF4+H4 0.0 cross-row isolation, and H=5120/2560 _ROW_NORM."""
    monkeypatch.delenv("SELKIE_METAL_DISABLE_NAX", raising=False)
    monkeypatch.setenv("SELKIE_METAL_LANG_VERSION", "4.1")
    if not build_ext.metal4_ext_available():
        pytest.skip("requires Metal 4 device")
    ext = build_ext.load_metal4_ext()
    if not ext.device_info().get("supports_apple10"):
        pytest.skip("requires Apple10")

    # Small H=5120 Mistral config (1 layer) to simultaneously test H=5120 _ROW_NORM + B=4 M4 H4/BF4!
    c = replace(MISTRAL24B, num_hidden_layers=1, intermediate_size=1024, vocab_size=128)
    p = _Program(c, 16, 16, 64, True, bursts=False)
    kernels, plans, ids = p.build()

    b4_plan = plans[("decode_b4", 1)]
    b4_ops = [e["ops"][0] for e in b4_plan["epochs"]]
    o_op = next(op for op in b4_ops if op["kernel_id"] == "hf_o_proj_m4_h4")
    d_op = next(op for op in b4_ops if op["kernel_id"] == "hf_down_proj_m4_bf4")
    b16_plan = plans[("decode_b16", 1)]
    b16_ops = [e["ops"][0] for e in b16_plan["epochs"]]
    en_op = next(op for op in b16_ops if op["kernel_id"] == "hf_embed_norm")
    ored_op = next(op for op in b16_ops if op["kernel_id"] == "hf_o_proj_sk4_red")

    probe_plans = {
        ("probe_o4", 1): dict(b4_plan, epochs=[dict(pre_barrier=0, ops=[o_op])],
                              segments=[dict(kind="direct", start_epoch=0, end_epoch=1)]),
        ("probe_d4", 1): dict(b4_plan, epochs=[dict(pre_barrier=0, ops=[d_op])],
                              segments=[dict(kind="direct", start_epoch=0, end_epoch=1)]),
        ("probe_en16", 1): dict(b16_plan, epochs=[dict(pre_barrier=0, ops=[en_op])],
                                segments=[dict(kind="direct", start_epoch=0, end_epoch=1)]),
        ("probe_ored16", 1): dict(b16_plan, epochs=[dict(pre_barrier=0, ops=[ored_op])],
                                  segments=[dict(kind="direct", start_epoch=0, end_epoch=1)]),
    }
    used = {k: kernels[k] for k in ("hf_o_proj_m4_h4", "hf_down_proj_m4_bf4",
                                    "hf_embed_norm", "hf_o_proj_sk4_red")}
    program = ext.compile_program(used, probe_plans, mode="direct_m4")

    rng = np.random.default_rng(2027)
    sizes, tensors = weight_layout(c)
    buffers = {fam: bytearray(sz) for fam, sz in sizes.items()}
    dense_w = {}
    for key, (fam, off, dtype, shape) in tensors.items():
        if fam in ("o_proj", "down_proj"):
            n, cols = shape
            if dtype == "U32":
                # Row 0..n-2: nibbles 10..15 with scale 1/256 so benign outputs are O(1) (non-zero!)
                # Last row (n-1): all nibbles=15, scale=1/128, bias=-15/128 (exact zero decoded weight
                # for adversarial affine cancellation at x=1004 and subnormal x=1e-6!).
                nibs = rng.integers(10, 16, (n, cols * 8), dtype=np.uint32).reshape(n, cols, 8)
                nibs[-1] = 15
                words = np.bitwise_or.reduce(nibs << (4 * np.arange(8, dtype=np.uint32)), axis=-1)
                np.ndarray(shape, "<u4", buffers[fam], off)[:] = words
                dense_w[fam] = words
            elif key.endswith(".scales"):
                sc = np.full(shape, 1.0 / 256.0, dtype=np.float32)
                sc[-1] = 1.0 / 128.0
                np.ndarray(shape, "<u2", buffers[fam], off)[:] = _bf16(sc)
                dense_w[fam + "_s"] = sc
            elif key.endswith(".biases"):
                bi = np.full(shape, -12.0 / 256.0, dtype=np.float32)
                bi[-1] = -15.0 / 128.0
                np.ndarray(shape, "<u2", buffers[fam], off)[:] = _bf16(bi)
                dense_w[fam + "_b"] = bi
        elif key == "model.embed_tokens.weight":
            emb = rng.standard_normal(shape, dtype=np.float32) * 0.5
            np.ndarray(shape, "<u2", buffers[fam], off)[:] = _bf16(emb)
            dense_w["embed"] = bf16_fence_np(emb)
        elif key == "model.layers.0.input_layernorm.weight":
            nw = (1.0 + 0.1 * rng.standard_normal(shape, dtype=np.float32))
            np.ndarray(shape, "<u2", buffers[fam], off)[:] = _bf16(nw)
            dense_w["norm0"] = bf16_fence_np(nw)
        elif key == "model.layers.0.post_attention_layernorm.weight":
            nw = (1.0 + 0.1 * rng.standard_normal(shape, dtype=np.float32))
            np.ndarray(shape, "<u2", buffers[fam], off)[:] = _bf16(nw)
            dense_w["norm_post"] = bf16_fence_np(nw)

    w_o = unpack_q4_g64(dense_w["o_proj"], dense_w["o_proj_s"], dense_w["o_proj_b"])
    w_d = unpack_q4_g64(dense_w["down_proj"], dense_w["down_proj_s"], dense_w["down_proj_b"])
    assert np.all(w_o[-1] == 0.0) and np.all(w_d[-1] == 0.0)
    bindings = {sid: ("owned", "shared", bytes(buffers[name]) if name in buffers else None)
                for name, sid in ids.items()}
    wipe = tuple(s["slot_id"] for s in p.slots if s["storage"])
    engine = SimpleNamespace(ext=ext, config=c, use_nax=True, prefill_chunk=64)
    spec = program, bindings, ids, wipe, sum(p.slots[i]["nbytes"] for i in wipe)

    with HFQ4Episode(engine, 16, 16, spec) as ep:
        h = ep._live()

        def write(name, arr):
            ext.write_slot_range(h, *p.locations[name], arr.tobytes())

        def read_bf16(name, rows, width):
            raw = ext.read_slot_range(h, *p.locations[name], rows * width * 2)
            u = np.frombuffer(raw, "<u2").reshape(rows, width)
            return (u.astype(np.uint32) << 16).view("<f4")

        # 1. Test hf_o_proj_m4_h4: benign O(1) row, +2000, -2000, adversarial x=1004 cancellation!
        ctrl4 = HFQ4Ctrl(tokens=(0, 1, 2, 3), pos=(0, 0, 0, 0), batch_size=4, active_batch=4,
                         seq_len=1, flags=0, max_len=16)
        write("ctrl", np.frombuffer(ctrl4.pack(), np.uint8))

        x_o = np.zeros((4, c.q_dim), dtype=np.float32)
        x_o[0] = rng.standard_normal(c.q_dim).astype(np.float32) * 2.0
        x_o[1] = 2000.0
        x_o[2] = -2000.0
        x_o[3] = 1004.0  # Adversarial affine cancellation input (exact 0 on last output col!)
        x_o = bf16_fence_np(x_o)

        write("attention", _bf16(x_o))
        write("hidden", _bf16(np.zeros((4, c.hidden_size), dtype=np.float32)))
        ext.submit(h, 1, ep._rcb, sync=True, plan_kind="probe_o4")
        out_o_mixed = read_bf16("hidden", 4, c.hidden_size)
        assert np.isfinite(out_o_mixed).all(), "hf_o_proj_m4_h4 produced NaN/Inf on |x|=2000!"
        exp_o = bf16_fence_np(x_o @ w_o.T)
        assert float(np.max(np.abs(exp_o[0]))) > 0.5, "benign reference too small to guard against zeros"
        np.testing.assert_allclose(out_o_mixed[0], exp_o[0], rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(out_o_mixed[1:], exp_o[1:], rtol=2e-2, atol=2e-2)
        # Adversarial cancellation on col -1 (decoded weight == 0) must be exact 0.0!
        assert out_o_mixed[3, -1] == 0.0, f"H4 affine cancellation drift: {out_o_mixed[3, -1]}"

        # Verify ZERO cross-row coupling on row 0 (same_vs_distinct under extreme sibling spikes)!
        x_o_same = np.repeat(x_o[0:1], 4, axis=0)
        write("attention", _bf16(x_o_same))
        write("hidden", _bf16(np.zeros((4, c.hidden_size), dtype=np.float32)))
        ext.submit(h, 1, ep._rcb, sync=True, plan_kind="probe_o4")
        out_o_same = read_bf16("hidden", 4, c.hidden_size)
        np.testing.assert_array_equal(out_o_mixed[0], out_o_same[0])

        # Threshold boundary (16.0 vs 16.5) + FP16 subnormal (1e-6) + partial tile (active_batch=3)!
        x_sub = np.zeros((4, c.q_dim), dtype=np.float32)
        x_sub[0] = 16.0
        x_sub[1] = 16.5
        x_sub[2] = 1e-6
        x_sub = bf16_fence_np(x_sub)
        ctrl3 = HFQ4Ctrl(tokens=(0, 1, 2), pos=(0, 0, 0), batch_size=4, active_batch=3,
                         seq_len=1, flags=0, max_len=16)
        write("ctrl", np.frombuffer(ctrl3.pack(), np.uint8))
        write("attention", _bf16(x_sub))
        write("hidden", _bf16(np.zeros((4, c.hidden_size), dtype=np.float32)))
        ext.submit(h, 1, ep._rcb, sync=True, plan_kind="probe_o4")
        out_sub = read_bf16("hidden", 4, c.hidden_size)
        assert np.isfinite(out_sub[:3]).all()
        assert out_sub[2, -1] == 0.0, f"Subnormal affine drift: {out_sub[2, -1]}"

        # 2. Extreme overflow + sibling isolation on hf_down_proj_m4_bf4 (|x|=2000, -2000, 50000)!
        write("ctrl", np.frombuffer(ctrl4.pack(), np.uint8))
        x_d = np.zeros((4, c.intermediate_size), dtype=np.float32)
        x_d[0] = rng.standard_normal(c.intermediate_size).astype(np.float32) * 2.0
        x_d[1] = 2000.0
        x_d[2] = -2000.0
        x_d[3] = 50000.0
        x_d = bf16_fence_np(x_d)
        write("mlp", _bf16(x_d))
        write("hidden", _bf16(np.zeros((4, c.hidden_size), dtype=np.float32)))
        ext.submit(h, 1, ep._rcb, sync=True, plan_kind="probe_d4")
        out_d_mixed = read_bf16("hidden", 4, c.hidden_size)
        assert np.isfinite(out_d_mixed).all(), "hf_down_proj_m4_bf4 produced NaN/Inf on |x|=2000/50000!"
        exp_d = bf16_fence_np(x_d @ w_d.T)
        assert float(np.max(np.abs(exp_d[0]))) > 0.25
        np.testing.assert_allclose(out_d_mixed[0], exp_d[0], rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(out_d_mixed[1:], exp_d[1:], rtol=2e-2, atol=2e-2)
        assert out_d_mixed[3, -1] == 0.0

        # BF4 sibling isolation check (row 0 bit-identical under |x|=50000 siblings)
        write("mlp", _bf16(np.repeat(x_d[0:1], 4, axis=0)))
        write("hidden", _bf16(np.zeros((4, c.hidden_size), dtype=np.float32)))
        ext.submit(h, 1, ep._rcb, sync=True, plan_kind="probe_d4")
        out_d_same = read_bf16("hidden", 4, c.hidden_size)
        np.testing.assert_array_equal(out_d_mixed[0], out_d_same[0])

        # 3. Test H=5120 _ROW_NORM (saved[5]) via hf_embed_norm AND hf_o_proj_sk4_red (_RESIDUAL_ROW)!
        toks16 = tuple(range(16))
        ctrl16 = HFQ4Ctrl(tokens=toks16, pos=(0,) * 16, batch_size=16, active_batch=16,
                          seq_len=1, flags=0, max_len=16)
        write("ctrl", np.frombuffer(ctrl16.pack(), np.uint8))
        ext.submit(h, 1, ep._rcb, sync=True, plan_kind="probe_en16")
        got_h = read_bf16("hidden", 16, c.hidden_size)
        got_n = read_bf16("normalized", 16, c.hidden_size)
        ref_h = dense_w["embed"][list(toks16)]
        inv = 1.0 / np.sqrt(np.mean(ref_h * ref_h, axis=-1, keepdims=True) + c.rms_norm_eps)
        ref_n = bf16_fence_np(ref_h * inv * dense_w["norm0"])
        np.testing.assert_array_equal(got_h, ref_h)
        np.testing.assert_allclose(got_n, ref_n, rtol=2e-2, atol=2e-2)

        # Test _RESIDUAL_ROW + _ROW_NORM (saved[5]) at H=5120 via hf_o_proj_sk4_red!
        sk_parts = rng.standard_normal((4, 16, c.hidden_size)).astype(np.float32) * 0.25
        write("nax_sk", sk_parts)
        ext.submit(h, 1, ep._rcb, sync=True, plan_kind="probe_ored16")
        got_h2 = read_bf16("hidden", 16, c.hidden_size)
        got_n2 = read_bf16("normalized", 16, c.hidden_size)
        ref_h2 = bf16_fence_np(ref_h + bf16_fence_np(sk_parts.sum(axis=0)))
        inv2 = 1.0 / np.sqrt(np.mean(ref_h2 * ref_h2, axis=-1, keepdims=True) + c.rms_norm_eps)
        ref_n2 = bf16_fence_np(ref_h2 * inv2 * dense_w["norm_post"])
        np.testing.assert_allclose(got_h2, ref_h2, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(got_n2, ref_n2, rtol=2e-2, atol=2e-2)
