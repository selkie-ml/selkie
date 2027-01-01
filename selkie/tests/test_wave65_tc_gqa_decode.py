"""CPU unit tests for Wave 65 Tensor-Core GQA Flash-Decode & C3 BF16 fusion."""
from __future__ import annotations

import ast
from contextlib import ExitStack, closing
import ctypes as ct
from dataclasses import replace
import inspect
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cuda_cute import pure_decode, pure_moe, pure_serve_engine as native
from selkie.backends.cuda_cute import serve_adapter as adapter
from selkie.cli import _imports
from selkie.tests.test_cuda_serve_pass2 import BatchDriver, _model


def test_zero_torch_mlx_imports():
    for mod in (pure_decode, pure_moe, native, adapter, sys.modules[__name__]):
        tree = ast.parse(Path(mod.__file__).read_text())
        for line, target in _imports(tree, mod.__package__):
            assert target.partition(".")[0] not in {"torch", "mlx"}, (mod, line)
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from selkie.backends.cuda_cute import pure_decode, pure_moe, pure_serve_engine
assert not {"torch", "mlx"}.intersection(sys.modules)
"""], check=True)


def test_cublaslt_struct_abi():
    assert ct.sizeof(native._CublasLtMatmulAlgo) == 64
    assert ct.sizeof(native._CublasLtMatmulHeuristicResult) == 96


def test_selector_zero_hardcoded_tables_and_fallbacks():
    src = inspect.getsource(pure_decode.select_tc_gqa_plan)
    for forbidden in ("sm_89", "sm_103", "sm_90", "b300", "L4", "H100"):
        assert forbidden.lower() not in src.lower()

    # Unsupported arch / head_dim / G cleanly fall back (return None).
    base = dict(compute_major=8, sm_count=58, max_smem_per_block=101376, max_smem_per_sm=102400,
                batch=4, h_kv=8, group_size=4, head_dim=128, seq_len=1024)
    assert pure_decode.select_tc_gqa_plan(**(base | dict(compute_major=7))) is None
    assert pure_decode.select_tc_gqa_plan(**(base | dict(head_dim=64))) is None
    assert pure_decode.select_tc_gqa_plan(**(base | dict(head_dim=256))) is None
    assert pure_decode.select_tc_gqa_plan(**(base | dict(group_size=17))) is None
    assert pure_decode.select_tc_gqa_plan(**(base | dict(group_size=0))) is None
    assert pure_decode.select_tc_gqa_plan(**(base | dict(max_smem_per_block=8192))) is None


@pytest.mark.parametrize("gpu_name,sms,blk_smem,sm_smem", [
    ("l4_sm89", 58, 101376, 102400),
    ("hopper_sm90", 132, 232448, 233472),
    ("b300_mig_sm103a", 18, 232448, 233472),
    ("synthetic_sm86", 42, 49152, 102400),
])
@pytest.mark.parametrize("batch", [1, 4, 16, 64])
@pytest.mark.parametrize("seq_len", [1, 7, 15, 16, 17, 129, 1024, 4096])
@pytest.mark.parametrize("group_size", [1, 2, 4, 8, 16])
def test_analytic_selector_invariants(gpu_name, sms, blk_smem, sm_smem, batch, seq_len, group_size):
    plan = pure_decode.select_tc_gqa_plan(
        compute_major=8 if gpu_name != "b300_mig_sm103a" else 10,
        sm_count=sms,
        max_smem_per_block=blk_smem,
        max_smem_per_sm=sm_smem,
        batch=batch,
        h_kv=8,
        group_size=group_size,
        head_dim=128,
        seq_len=seq_len,
    )
    assert plan is not None
    assert plan["warps"] in pure_decode.TC_GQA_WARPS
    assert plan["threads"] == plan["warps"] * 32
    assert plan["smem_bytes"] == 16384 * plan["warps"] <= blk_smem
    assert plan["dynamic_smem"] == (plan["smem_bytes"] if plan["smem_bytes"] > 49152 else 0)
    assert plan["g_rows"] == (4 if group_size <= 4 else (8 if group_size <= 8 else 16))
    assert plan["kernel"] == pure_decode.tc_gqa_kernel_name(plan["warps"], plan["g_rows"])
    assert plan["kernel"] in pure_decode.TC_GQA_KERNELS
    assert plan["grid"] == batch * 8 * plan["splits"]
    assert 1 <= plan["splits"] <= max(1, (seq_len + 63) // 64)
    if blk_smem <= 49152:
        assert plan["warps"] <= 2


def test_selector_overrides_and_live_occupancy():
    p = pure_decode.select_tc_gqa_plan(
        compute_major=10, sm_count=18, max_smem_per_block=232448, max_smem_per_sm=233472,
        batch=64, h_kv=8, group_size=4, head_dim=128, seq_len=1024,
        live_blk_per_sm={1: 12, 2: 6, 4: 3},
    )
    # High batch saturates GPU -> splits == 1 (skips merge_log2_fast completely!).
    assert p["splits"] == 1
    p_ov = pure_decode.select_tc_gqa_plan(
        compute_major=10, sm_count=18, max_smem_per_block=232448, max_smem_per_sm=233472,
        batch=4, h_kv=8, group_size=4, head_dim=128, seq_len=1024, splits_override=8,
    )
    assert p_ov["splits"] == 8 and p_ov["grid"] == 4 * 8 * 8


def test_active_splits_edge_cases():
    assert pure_decode.tc_gqa_active_splits(0, 8) == 0
    assert pure_decode.tc_gqa_active_splits(1, 8) == 1
    assert pure_decode.tc_gqa_active_splits(7, 8) == 1
    assert pure_decode.tc_gqa_active_splits(15, 8) == 1
    assert pure_decode.tc_gqa_active_splits(16, 8) == 1
    assert pure_decode.tc_gqa_active_splits(17, 8) == 1
    assert pure_decode.tc_gqa_active_splits(64, 8) == 1
    assert pure_decode.tc_gqa_active_splits(65, 8) == 2
    assert pure_decode.tc_gqa_active_splits(129, 8) == 3
    assert pure_decode.tc_gqa_active_splits(1024, 4) == 4
    assert pure_decode.tc_gqa_active_splits(4096, 1) == 1


@pytest.mark.parametrize("bf16", [False, True], ids=["fp16", "bf16"])
def test_source_generation_bf16_and_fp16(bf16):
    src = pure_decode.source(bf16, pair_packed=not bf16, profile="p4")
    full = native._source(128, bf16, 128, pair_packed=not bf16, kernel_profile="p4")
    assert "moe_" not in full
    if bf16:
        assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in src
        assert "cvt.rn.bf16x2.f32" in src
    else:
        assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in src
        assert "cvt.rn.f16x2.f32" in src
    for token in (
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
        "cp.async.cg.shared.global",
        "ex2.approx.ftz.f32",
        "tc_active_splits",
        "qknorm_rope_kv_append_qkv",
        "swiglu_concat_vec8",
        "swiglu_concat",
    ):
        assert token in src
    for w in pure_decode.TC_GQA_WARPS:
        for g in pure_decode.TC_GQA_G_TIERS:
            dyn = "true" if w == 4 else "false"
            assert f"DEFINE_TC_GQA({w}, {g}, {dyn})" in src
    assert "void merge_log2_fast(" in src
    assert set(pure_decode.TC_GQA_KERNELS) <= set(pure_decode.kernel_names("p4"))
    assert set(pure_decode.BF16_FUSION_KERNELS) <= set(pure_decode.kernel_names("p4"))

    standalone = pure_decode.tc_gqa_source(bf16)
    assert "merge_log2_fast" in standalone and "DEFINE_TC_GQA(2, 8, false)" in standalone


def test_xor_swizzle_bijection_and_causal_split_oracle():
    # Every row tok in 0..63 has a bijective col -> col ^ (tok & 7) map on 0..15.
    for tok in range(64):
        mapped = [col ^ (tok & 7) for col in range(16)]
        assert sorted(mapped) == list(range(16))

    # Exact base-2 online softmax split parity across non-16-multiple S and G in {1,2,4,8}.
    for g in (1, 2, 4, 8):
        for s_len in (1, 7, 15, 16, 17, 129, 1024):
            rng = np.random.default_rng(1000 * g + s_len)
            q = rng.standard_normal((g, 128)).astype(np.float32) * 0.5
            k = rng.standard_normal((s_len, 128)).astype(np.float32) * 0.5
            v = rng.standard_normal((s_len, 128)).astype(np.float32) * 0.5
            scale = np.float32(1.0 / np.sqrt(128.0))
            logits = (q @ k.T) * scale
            w_ref = np.exp(logits - logits.max(axis=1, keepdims=True))
            ref = (w_ref / w_ref.sum(axis=1, keepdims=True)) @ v

            scale_log2 = np.float32(scale * np.log2(np.e))
            for sp in (1, 2, 4, 8, 16):
                active = pure_decode.tc_gqa_active_splits(s_len, sp)
                span, extra = divmod(s_len, active)
                parts = []
                for idx in range(active):
                    start = idx * span + min(idx, extra)
                    end = start + span + (idx < extra)
                    m = np.full(g, -np.inf, dtype=np.float32)
                    l = np.zeros(g, dtype=np.float32)
                    o = np.zeros((g, 128), dtype=np.float32)
                    for t0 in range(start, end, 16):
                        t1 = min(end, t0 + 16)
                        sc = (q @ k[t0:t1].T) * scale_log2
                        tm = sc.max(axis=1)
                        nm = np.maximum(m, tm)
                        alpha = np.where(l > 0, np.exp2(m - nm), 0.0)
                        p = np.exp2(sc - nm[:, None])
                        l = l * alpha + p.sum(axis=1)
                        o = o * alpha[:, None] + p @ v[t0:t1]
                        m = nm
                    parts.append((m, l, o))
                peak = max(parts, key=lambda x: -1e38)
                peak_m = np.maximum.reduce([pm for pm, _, _ in parts])
                mass = np.zeros(g, dtype=np.float32)
                num = np.zeros((g, 128), dtype=np.float32)
                for pm, pl, po in parts:
                    wt = np.where(pl > 0, np.exp2(pm - peak_m), 0.0)
                    mass += wt * pl
                    num += wt[:, None] * po
                got = num / mass[:, None]
                np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_episode_tc_gqa_and_c3_wiring():
    cfg, weights = _model()
    # Add dense QKV + gate_up aliases simulating coalesced load_weights.
    cfg_dense = replace(cfg, group_size=0, quant_format="", heads=16, kv_heads=2)  # G=8
    d_weights = {}
    for i in range(cfg_dense.layers):
        p = f"model.layers.{i}."
        d_weights[p + "input_layernorm.weight"] = 0x1000
        d_weights[p + "post_attention_layernorm.weight"] = 0x1000
        for nm in ("q", "k", "v", "o"):
            d_weights[p + f"self_attn.{nm}_proj.weight"] = 0x2000
        d_weights[p + "self_attn.qkv_proj.weight"] = 0x2000
        for nm in ("gate", "up", "down"):
            d_weights[p + f"mlp.{nm}_proj.weight"] = 0x3000
        d_weights[p + "mlp.gate_up_proj.weight"] = 0x3000
    d_weights["model.embed_tokens.weight"] = 0x4000
    d_weights["model.norm.weight"] = 0x4000
    d_weights["lm_head.weight"] = 0x4000
    d_weights["freq"] = 0x5000

    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.compute_major, d.compute_minor, d.sm_count = 10, 3, 18
        d.max_smem_per_block = 49152
        d.max_smem_per_block_optin = 232448
        d.max_smem_per_sm = 233472
        d.regs_per_sm = 65536
        d.max_threads_per_sm = 2048
        d.bf16 = True
        d.stream = None
        d.kernel_profile = "p4"
        d.functions = {k: 1 for k in pure_decode.kernel_names("p4")}
        d.blas = SimpleNamespace(gemm=Mock(return_value=True))
        d.alloc = lambda size, owner: 0x10000
        d.wipe = Mock()
        d.launch = Mock()
        d.launch_grid = Mock()
        with closing(native.BatchEpisode(d, cfg_dense, d_weights, 1152, 16, 37, 16,
                                         kernel_profile="p4")) as ep:
            assert ep.tc_gqa_plan is not None
            assert ep.tc_gqa_plan["g_rows"] == 8
            ep._record()
            names = [c.args[0] for c in d.launch.call_args_list] + [c.args[0] for c in d.launch_grid.call_args_list]
            assert any(n.startswith("attention_decode_gqa_tc_swz_") and n.endswith("_g8") for n in names)
            assert "qknorm_rope_kv_append_qkv" in names
            assert "swiglu_concat_vec8" in names
            assert "add_residual" not in names  # beta_one=True fused residual!
            if ep.tc_gqa_plan["splits"] == 1:
                assert "merge_log2_fast" not in names
            else:
                assert "merge_log2_fast" in names
            assert "merge_fast" not in names
            assert any(c.kwargs.get("beta_one") is True for c in d.blas.gemm.call_args_list)

    # Unsupported G=24 falls back cleanly without crashing.
    cfg_big_g = replace(cfg_dense, heads=24, kv_heads=1)
    with ExitStack() as stack:
        d = BatchDriver(stack)
        d.compute_major, d.compute_minor, d.sm_count = 10, 3, 18
        d.kernel_profile = "p4"
        d.functions = {k: 1 for k in pure_decode.kernel_names("p4")}
        d.alloc = lambda size, owner: 0x10000
        d.wipe = Mock()
        d.launch = Mock()
        with closing(native.BatchEpisode(d, cfg_big_g, d_weights, 1152, 16, 37, 4,
                                         kernel_profile="p4")) as ep:
            assert ep.tc_gqa_plan is None


def test_moe_tc_gqa_default_on_and_fallback():
    cfg = adapter._layout(dict(
        model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"],
        num_hidden_layers=1, hidden_size=2048, num_attention_heads=32,
        head_dim=128, num_key_value_heads=4, intermediate_size=6144,
        moe_intermediate_size=768, num_experts=128, num_experts_per_tok=8,
        norm_topk_prob=True, mlp_only_layers=[], decoder_sparse_step=1,
        rope_theta=1e6, rms_norm_eps=1e-6, vocab_size=151936,
        torch_dtype="float16",
        quantization_config=dict(quant_method="gptq", bits=4, group_size=128, sym=True, desc_act=False),
    ))
    launch, launch_grid = Mock(), Mock()
    driver = SimpleNamespace(
        compute_major=10, compute_minor=3, sm_count=18,
        max_smem_per_block_optin=232448, max_smem_per_sm=233472,
        regs_per_sm=65536, max_threads_per_sm=2048,
        functions={k: 1 for k in pure_decode.kernel_names("p4")},
        launch=launch, launch_grid=launch_grid,
    )
    ep = SimpleNamespace(cfg=cfg, batch_size=64, prompt_len=1, fast_path=True, awq_mode="mma",
                         capacity=1152, kernel_profile="p4", driver=driver,
                         buf=dict(q=1, context=2, parts=3))
    pure_moe.attention(ep, 64, 4, 5, 6)
    names = [c.args[0] for c in launch.call_args_list] + [c.args[0] for c in launch_grid.call_args_list]
    assert any(n.startswith("attention_decode_gqa_tc_swz_") and n.endswith("_g8") for n in names)
    assert "moe_attention_decode_gqa" not in names
    assert "merge_log2_fast" not in names  # B=64 saturates -> splits=1

    # Fallback on driver without TC GQA functions.
    launch.reset_mock()
    driver_old = SimpleNamespace(launch=launch)
    ep_old = SimpleNamespace(cfg=cfg, batch_size=64, prompt_len=1, fast_path=True, awq_mode="h2_w",
                             capacity=1152, kernel_profile="p4", driver=driver_old,
                             buf=dict(q=1, context=2, parts=3))
    pure_moe.attention(ep_old, 64, 4, 5, 6)
    assert launch.call_args_list[0].args[0] == "moe_attention_decode_gqa"


def test_blas_skips_tuning_inside_capture():
    blas = object.__new__(native._Blas)
    blas.has_heuristic = True
    blas.algo_cache = {}
    blas.driver = SimpleNamespace(_in_capture=True)
    assert blas._select_algo(None, 0, 0, 0, 4, 6144, 4096, False, False) is None
    assert blas.algo_cache == {}


def test_selector_excludes_zero_occupancy_w4():
    p = pure_decode.select_tc_gqa_plan(
        compute_major=10, sm_count=18, max_smem_per_block=232448, max_smem_per_sm=233472,
        batch=1, h_kv=8, group_size=4, head_dim=128, seq_len=1024,
        live_blk_per_sm={1: 12, 2: 6, 4: 0},
    )
    assert p is not None and p["warps"] != 4


def test_load_weights_coalescing_6_part_key():
    import json, tempfile
    cfg_dict = dict(
        model_type="llama", architectures=["LlamaForCausalLM"],
        num_hidden_layers=1, hidden_size=256, num_attention_heads=2,
        num_key_value_heads=1, intermediate_size=512, head_dim=128,
        rms_norm_eps=1e-6, vocab_size=64, tie_word_embeddings=True,
        torch_dtype="bfloat16",
    )
    cfg = adapter._layout(cfg_dict)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        data, header = bytearray(), {}
        for k, shape in cfg.shapes.items():
            a = np.zeros(shape, dtype=np.uint16)
            header[k] = dict(dtype="BF16", shape=list(shape), data_offsets=[len(data), len(data) + a.nbytes])
            data.extend(a.tobytes())
        meta = json.dumps(header).encode()
        (p / "model.safetensors").write_bytes(len(meta).to_bytes(8, "little") + meta + data)

        class _FakeDriver:
            def __init__(self):
                self.next_ptr = 0x10000
                self.copies = []
                self.stack = ExitStack()
            def alloc(self, size, owner):
                ptr = self.next_ptr
                self.next_ptr += ((size + 255) // 256) * 256
                return ptr
            def upload(self, arr, staging=None):
                return self.alloc(arr.nbytes, staging if staging is not None else self.stack)
            def copy_d2d(self, dst, src, size):
                self.copies.append((dst, src, size))
            def sync(self):
                pass

        drv = _FakeDriver()
        w = native.load_weights(drv, p, cfg, bf16=True, q4=False)
        assert "model.layers.0.self_attn.qkv_proj.weight" in w
        assert "model.layers.0.mlp.gate_up_proj.weight" in w
        q_ptr = w["model.layers.0.self_attn.qkv_proj.weight"]
        assert w["model.layers.0.self_attn.q_proj.weight"] == q_ptr
        assert w["model.layers.0.self_attn.k_proj.weight"] == q_ptr + 256 * 256 * 2
        assert w["model.layers.0.self_attn.v_proj.weight"] == q_ptr + (256 + 128) * 256 * 2
        assert len(drv.copies) == 5  # q,k,v + gate,up


def test_syncwarp_present_for_w1_and_cached_moe_plan():
    src = pure_decode.tc_gqa_source(True)
    assert "else __syncwarp();" in src
    src_moe = inspect.getsource(pure_moe.attention)
    assert "moe_tc_gqa_plans" in src_moe


def test_bench_profile_beta_one_and_launch_grid():
    from selkie.backends.cuda_cute import bench_pure_serve as bench
    called = []
    drv = SimpleNamespace(
        launch=lambda *a: None,
        launch_grid=lambda name, grid, block, ptrs, dims=(), dynamic_smem=0: called.append((name, dynamic_smem)),
        device_telemetry=lambda: {},
        kernel_attributes=lambda name, thr, dyn=0: dict(block_threads=thr, local_bytes=0, dynamic_smem_bytes=dyn),
    )
    ep = SimpleNamespace(
        driver=drv,
        cfg=SimpleNamespace(moe_experts=0),
        blas_shapes={(16, 512, 512, False, True): True},
        _gemm=lambda *a, **kw: True,
        _record=lambda: (
            ep._gemm(1, 2, 3, 16, 512, 512, False, True),
            drv.launch_grid("attention_decode_gqa_tc_swz_w4_g4", (32,), (128,), (), (), 65536),
        ),
    )
    rep = bench._profile(ep, False, True)
    assert rep["total_ops"] == 2
    assert rep["non_zero_local_bytes"] == 0
    assert rep["kernel_attributes"]["attention_decode_gqa_tc_swz_w4_g4"]["dynamic_smem_bytes"] == 65536
    assert called == []  # enabled=False traces without executing

