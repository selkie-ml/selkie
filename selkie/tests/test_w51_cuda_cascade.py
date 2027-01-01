"""CPU tests for the independent cascade v3 wire format, lowering and oracle."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.cuda_cute import cascade_attn as legacy
from selkie.backends.cuda_cute import cascade_live as live
from selkie.backends.cuda_cute import cascade_v3 as v3
from selkie.dsl import SharedPrefixAttnTile
from selkie.lower import prefix_tree as tree


def plan(m=1, splits=4, **changes):
    base = tree.PrefixTreePlan(tuple(range(-1, m-1)), (0,)*m, tuple(range(m)), 128,
                               None, splits, tree.TWO_STAGE_CASCADE, suffix_len=12,
                               bucket_m=m, batch_size=2, n_heads=32, kv_heads=8, head_dim=128)
    return replace(base, **changes)


def lower(p, **kw):
    return v3.lower_prefix_tree_plan_v3(p, arch="sm_89", **kw)


def test_framework_free_imports():
    src = """
import sys
from selkie.backends.cuda_cute import cascade_attn, cascade_live, cascade_mma, cascade_v3
cascade_v3.emit_cascade_v3_source("sm_89", n_heads=4, kv_heads=1, head_dim=64, prefix_kv_splits=4)
assert "torch" not in sys.modules and "mlx" not in sys.modules
"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-c", src], check=True, env=env)
    subprocess.run([sys.executable, "-m", "selkie.backends.cuda_cute.cascade_live", "--help"],
                   check=True, env=env, stdout=subprocess.PIPE)


def test_legacy_sha_and_dispatch():
    tile = SharedPrefixAttnTile("test", shared_only=False, prefix_kv_splits=4,
                                suffix_mode="stream_grouped_cascade")
    desc = legacy.lower_shared_prefix_attn_tile(
        tile, arch="sm89", n_heads=32, kv_heads=8, head_dim=128, max_prefix_len=4096,
        max_suffix_len=256, max_batch=16, max_verify_m=4)
    assert sha256(json.dumps(desc, sort_keys=True).encode()).hexdigest() == (
        "e0e91f8b350b9871865a4ffc20fef2a810220bfd82e7faa77b2437fe6e1e14f6")
    p = tree.plan_tree([-1], [0], [0], 128, None, 1, profile=tree.L4_SM89, H=32, KV=8, D=128)
    default = legacy.lower_prefix_tree_plan(p, arch="sm89")
    assert default == legacy.lower_prefix_tree_plan(p, arch="sm89", abi=2)
    assert default["source_key"].startswith("cascade-v2:")
    for flags in (dict(abi=3), dict(input_dtype="fp16"), dict(q_dtype="bf16"),
                  dict(output_dtype="fp16"), dict(exact_pv=False), dict(sanitize_poison=True)):
        desc = legacy.lower_prefix_tree_plan(p, arch="sm89", **flags)
        assert desc["abi"] == 3 and len(desc["kernels"]) == 1
        assert "single_pass" in desc["kernels"][0]["name"]
        assert desc["partial_bytes"] == 0
    with pytest.raises(ValueError):
        legacy.lower_prefix_tree_plan(None, arch="sm89", abi=4)


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("exact", [True, False])
def test_cuda_contract(dtype, exact):
    desc = lower(plan(32), input_dtype=dtype, exact_pv=exact, sanitize_poison=exact)
    source = desc["source"]
    assert "#include" not in source and "#include" not in live.baseline_source(dtype)
    assert "u&31" not in source.replace(" ", "")
    for token in ("using Mask = unsigned long long", "sizeof(Mask) == 8", "using Index =",
                  "const unsigned long long* tree, const int* positions", "(bits >> u) & 1ull",
                  "u < 64", "u <= candidate", "long long x_i", "long long origin",
                  "l_part > 0.0f && m_part > empty", "L == 32", "D + 4", "float4",
                  "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32", "bf16.bf16.f32",
                  "cvt.rn.f16x2.f32", '"f"(y), "f"(x)', "cvt.f32.f16", "1.0f / 32768.0f",
                  "fabsf(v) <= 65504.0f", "cp.async.cg.shared.global", "wait_group 1",
                  "ex2.approx.ftz.f32", "bad_tok[ping]", "suffix_merge_small", "__syncwarp",
                  f"ExactPV={str(exact).lower()}", f"SANITIZE={str(exact).lower()}"):
        assert token in source
    assert source.count('extern "C" __global__') == 5
    assert source.count("const unsigned long long* tree, const int* positions") >= 5
    assert all(name in source for name in v3._names(dtype))
    finish, suffix = source.split("DEV void finish_small(")[1].split("DEV void small_tc(")
    tc, small = suffix.split("DEV void small(")
    assert finish.count("__syncthreads()") == 1
    assert "__syncthreads" not in suffix
    for token in ("start=16*warp", "start+=64", "Only r=0", "float score[4]",
                  "float acc[L][2]", "unsigned a[4]={}", "a[0]=g<4", "a[2]=g<4",
                  "Mask bits", "tree[b]&1ull", "mma16_row<DT>(score", "mma16_row<DT>(acc",
                  "if constexpr (ExactPV)", "__syncwarp()", "__reduce_or_sync", "finish_small<4"):
        assert token in tc
    assert "acc[L][4]" not in tc and "score[8]" not in tc
    assert "0x04000400u : 0x00800080u" in source and "0x80008000u" in source
    assert "((x & 0x7fff7fffu) + bias)" in source
    for token in ("W=16", "BK=2", "float dot[BK]", "uint4 x", "if (dirty)",
                  "is_nonfinite_pair_16<DT>", "__shfl_xor_sync(mask,dot[k]", "finish_small<8"):
        assert token in small
    assert source.index("l_part > 0.0f") < source.index("p + 4 + col")


def test_emitted_partial_poison_guards():
    source = " ".join(lower(plan())["source"].split())
    merge = source.split("DEV void merge(")[1].split("DEV void prefix_merge(")[0]
    guard = "if (!isfinite(m_part)) { state.poison = true; return; }"
    assert merge.index(guard) < merge.index("state.update(m_part*LOG2E,l_part,bad)")
    assert "else if (bad && (isnan(m_part) || m_part == -empty)) { state.poison = true; }" in merge
    output = source.split("DEV void output4(")[1].split("struct State")[0]
    assert "if (poison || mass<=0) { float x=poison ? invalid : 0.f;" in output


def test_dynamic_smem_and_descriptors():
    desc = lower(plan(), p1_kv_tile=32)
    assert "extern __shared__" in desc["source"]
    assert desc["required_alignment"] == 16
    assert desc["partial_shape"] == (8, 4, 8, 132)
    assert desc["partial_bytes"] == 8*4*8*528
    assert desc["partial_stride"] == 132
    assert desc["max_suffix_len"] == 13 and desc["max_prefix_len"] == 128
    a, b = desc["kernels"]
    assert a["grid"] == (8, 4, 1) and 49152 < a["dynamic_smem_bytes"] < 102400-1024
    assert b["grid"] == (8, 2, 1) and b["dynamic_smem_bytes"] == 0
    assert "suffix_merge_small" in b["name"]
    assert a["block"] == b["block"] == (128, 1, 1)
    assert a["args"] == b["args"] == (
        "q", "pk", "pv", "sk", "sv", "plen", "slen", "active_m", "tree",
        "positions", "partial", "out", "B", "M", "P", "S", "lo")
    assert "suffix_merge_pass2" in lower(plan(), fast_p2=False)["kernels"][1]["name"]
    assert "ASYNC=false" in lower(plan(), p2_async=False)["source"]
    assert lower(plan())["kernels"][0]["dynamic_smem_bytes"] == 0
    assert v3._smem(128, 16, 3, True, 4)[1] == 8*4*132*4
    assert v3._smem(128, 16, 3, True, 4)[4] == 4*(16*2+4)*128*2
    assert 2*(v3._smem(128, 16, 3, True, 4)[0]+1024) <= 102400
    assert lower(plan(mode=tree.FLAT_FALLBACK))["kernels"] == []


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("dtype,tag", [("bf16", "bf16"), ("fp16", "f16")])
def test_variant_dispatch(d, dtype, tag):
    p = plan(head_dim=d)
    options = {v: lower(p, input_dtype=dtype, p2_variant=v) for v in v3.P2_VARIANTS}
    assert len({v["source_key"] for v in options.values()}) == 3
    assert lower(p, input_dtype=dtype) == options["tc_keystripe"]
    for variant, desc in options.items():
        name = "small_tc" if variant == "tc_keystripe" else "small"
        kernel = desc["kernels"][1]
        assert desc["p2_variant"] == variant
        assert kernel["name"] == f"selkie_cascade_v3_suffix_merge_{name}_active_m_{tag}"
        assert kernel["dynamic_smem_bytes"] == 0
        assert kernel["block"] == (128, 1, 1) and kernel["grid"] == (8, 2, 1)
        assert ("ASYNC=false" in desc["source"]) == (variant == "simt_direct")
    assert lower(plan(4), p2_variant="tc_keystripe")["p2_variant"] == "tc_unstriped"
    assert lower(plan(4, n_heads=8))["p2_variant"] == "tc_keystripe"
    with pytest.raises(ValueError, match="p2_variant"):
        lower(p, p2_variant="invalid")


def test_static_key_and_pkg_a():
    p = plan(3, window=7)
    ctrl = tree.PrefixTreeControlIO(3, (100, 90), (2, 0), (3, 1), (1, 3, 7, 1, 0, 0))
    other = replace(ctrl, plen=(77, 55), active_m=(2, 0), tree_mask=(1, 1, 0, 0, 0, 0))
    a = lower(p, control_io=ctrl)
    b = lower(replace(p, positions=(3, 5, 7)), control_io=other)
    assert a["source_key"] == b["source_key"] and a["source"] == b["source"]
    assert a["control_io"] != b["control_io"] and a["slen"] == (5, 1)
    assert len({lower(p, output_dtype=dt)["source_key"] for dt in ("fp32", "bf16", "fp16")}) == 3
    assert "const int* positions" in a["source"] and "positions[]=" not in a["source"]
    bands = tuple(SimpleNamespace(first_stream=i, stop_stream=j, lo=x, hi=y, level=l)
                  for i, j, x, y, l in ((0, 2, 0, 32, 0), (0, 1, 32, 128, 1), (1, 2, 32, 128, 1)))
    extended = SimpleNamespace(**asdict(p))
    extended.abi_version, extended.bands = 3, bands
    extended.policy = SimpleNamespace(workspace_limit_bytes=2**28)
    desc = legacy.lower_prefix_tree_plan(extended, arch="sm_103a")
    assert desc["abi"] == 3 and desc["levels"] == 2
    assert desc["partial_shape"] == (2, 8, 4, 24, 132)
    assert desc["kernels"][0]["grid"] == (8, 4, 3)
    extended.policy.workspace_limit_bytes = 8
    with pytest.raises(ValueError):
        lower(extended)


def test_full_geometry_ranges():
    for sk in range(1, 65):
        m = (sk-1)%32+1
        desc = lower(plan(m, sk, head_dim=64), input_dtype="fp16", q_dtype="fp16")
        assert desc["partial_shape"] == (8, sk, 2*m*4, 68)
        assert desc["kernels"][0]["grid"] == (8, sk, (8*m+63)//64)
        assert desc["kernels"][1]["name"].endswith("active_m_f16")
        assert ("small" in desc["kernels"][1]["name"]) == (m == 1)


@pytest.mark.parametrize("fields", [dict(bucket_m=33), dict(bucket_m=0), dict(splits=65),
                                    dict(splits=0), dict(head_dim=256), dict(head_dim=96),
                                    dict(batch_size=65536), dict(batch_size=65535, bucket_m=32),
                                    dict(n_heads=31), dict(parents=(0,)), dict(suffix_len=2**31-1)])
def test_reject_bad_plans(fields):
    with pytest.raises(ValueError):
        lower(plan(**fields))


@pytest.mark.parametrize("kw", [dict(input_dtype="fp32"), dict(output_dtype="fp64"),
                                dict(q_dtype="fp16"), dict(p1_kv_tile=8), dict(p1_stages=4),
                                dict(p2_tile_k=0), dict(sanitize_poison=1), dict(exact_pv=None)])
def test_reject_bad_options(kw):
    with pytest.raises(ValueError):
        lower(plan(), **kw)
    with pytest.raises(ValueError):
        v3.lower_prefix_tree_plan_v3(plan(), arch="sm75")


def test_pack_wire_format():
    masks = [1, 0, 2**64-1, 1 << 40, 3, 0]
    pos = [-(2**31), 2**31-1, 0, 4, 5, 7]
    data = v3.pack_v3_controls(3, [1, 2], [3, 4], [3, 1], pos, masks)
    layout = v3.v3_control_layout(2, 3)
    assert layout == dict(plen=0, slen=16, active_m=32, positions=48, tree_mask=80, total_bytes=128)
    assert len(data) == layout["total_bytes"]
    assert struct.unpack_from("<2i", data, 16) == (6, 5)
    assert struct.unpack_from("<6i", data, 48) == tuple(pos)
    assert struct.unpack_from("<6Q", data, 80) == tuple(masks)
    assert not any(data[8:16]+data[24:32]+data[40:48]+data[72:80])


@pytest.mark.parametrize("field,value", [(0, 33), (1, [-1]), (2, [2**31-1]), (3, [2]),
                                         (4, [2**31]), (4, [True]), (4, []), (5, [-1]),
                                         (5, [2**64]), (5, [1.5]), (5, [1, 1])])
def test_bad_controls(field, value):
    args = [1, [1], [1], [1], [0], [1]]
    args[field] = value
    with pytest.raises(ValueError):
        v3.pack_v3_controls(*args)


def test_fp64_all_buckets_and_splits():
    rng = np.random.default_rng(7)
    for m in range(1, 33):
        q = rng.normal(size=(1, m, 4, 8))
        pk, pv = rng.normal(size=(2, 9, 2, 8))
        sk, sv = rng.normal(size=(2, 1, m+2, 2, 8))
        masks = [int(rng.integers(0, 1 << (i+1))) | (1 << 40) for i in range(m)]
        out, lse = v3.cascade_v3_reference(q, pk, pv, sk, sv, tree_mask=masks,
                                           canon_lo=1, prefix_kv_splits=2*m)
        for i in range(m):
            indices = [0, 1] + [2+j for j in range(i+1) if masks[i] >> j & 1]
            k = np.concatenate([pk[1:], sk[0, indices]]).repeat(2, axis=1)
            v = np.concatenate([pv[1:], sv[0, indices]]).repeat(2, axis=1)
            score = (q[0, i]*k).sum(axis=2)/np.sqrt(8.)
            logz = np.logaddexp.reduce(score)
            want = (np.exp(score-logz)[..., None]*v).sum(axis=0)
            np.testing.assert_allclose(out[0, i], want, atol=1e-14)
            np.testing.assert_allclose(lse[0, i], logz, atol=1e-14)


@pytest.mark.parametrize("m", [4, 8, 16, 32])
def test_sibling_isolation_and_high_bit(m):
    masks = live.topology(m)
    q = np.ones((1, m, 1, 2))
    sk = np.zeros_like(q)
    sv = np.full_like(q, 3.)
    clean, _ = v3.cascade_v3_reference(q, [], [], sk, sv, ancestors=masks)
    hidden = masks & np.uint64(4) == 0
    for val in (np.inf, np.nan, 1000.):
        sk[0, 2] = sv[0, 2] = val
        result, _ = v3.cascade_v3_reference(q, [], [], sk, sv, ancestors=masks)
        np.testing.assert_array_equal(clean[hidden], result[hidden])
        if val == 1000.:
            assert np.min(result[~hidden]) >= 100.
        else:
            assert np.isnan(result[~hidden]).all()
    if m == 32:
        masks[0, -1] = np.uint64(1 << 40)
        sv[0, 8] = 1000.
        out, lse = v3.cascade_v3_reference(q, [], [], sk, sv, tree_mask=masks)
        assert not out[0, -1].any() and np.isneginf(lse[0, -1]).all()


def test_ragged_window_and_empty_partial():
    q = np.ones((4, 3, 1, 1))
    pk = np.zeros((4, 1, 1))
    sk = np.zeros((4, 4, 1, 1))
    sv = np.broadcast_to(np.arange(4).reshape(1, 4, 1, 1), sk.shape)
    pos = [[-2**31, -2**31+1, 2**31-1]]*4
    out, lse = v3.cascade_v3_reference(
        q, pk, pk, sk, sv, active_m=[0, 1, 2, 3], window=2, positions=pos,
        suffix_len=[1, 2, 3, 4], tree_mask=[[1, 3, 7]]*4)
    np.testing.assert_allclose(out[..., 0, 0], [[0, 0, 0], [.5, 0, 0], [.5, 1.5, 0], [.5, 1.5, 3.]])
    assert np.isneginf(lse[0]).all()
    part = np.full((1, 2, 12, 5), np.nan)
    part[..., :4] = [-np.inf, 1., 1., 0.]
    out, lse = v3.cascade_v3_reference(q, pk, pk, [], [], prefix_kv_splits=2, poisoned_partials=part)
    assert not out.any() and np.isneginf(lse).all()
    part[..., :4] = [np.nan, 0., 1., 0.]
    out, _ = v3.cascade_v3_reference(q, pk, pk, [], [], prefix_kv_splits=2, poisoned_partials=part)
    assert np.isnan(out).all()
    part[..., :4] = [0., 0., 1., 0.]
    out, lse = v3.cascade_v3_reference(q, pk, pk, [], [], prefix_kv_splits=2, poisoned_partials=part)
    assert not out.any() and np.isneginf(lse).all()
    part[..., :4] = [np.inf, 1., 0., 0.]
    with np.errstate(invalid="raise"):
        out, _ = v3.cascade_v3_reference(q, pk, pk, [], [], prefix_kv_splits=2, poisoned_partials=part)
    assert np.isnan(out).all()
    part[..., :4] = [0., 1., 0., 0.]
    out, lse = v3.cascade_v3_reference(q, pk, pk, [], [], prefix_len=2, canon_lo=2,
                                       prefix_kv_splits=2, poisoned_partials=part)
    assert not out.any() and np.isneginf(lse).all()
    out, lse = v3.cascade_v3_reference(q, pk-np.inf, pk, [], [])
    assert not out.any() and np.isneginf(lse).all()


def test_fp16_residual_and_exp2_accuracy():
    p = np.exp(np.linspace(-18., 0., 1000)).astype(np.float32)
    high = (p*32768).astype(np.float16).astype(np.float32)
    low = (p*32768-high).astype(np.float16).astype(np.float32)
    np.testing.assert_allclose((high+low)/32768, p, atol=1e-12, rtol=2e-7)
    np.testing.assert_allclose(np.exp2(np.log(p)*np.float32(np.log2(np.e))), p, atol=1e-7)
    with pytest.raises(ValueError):
        live.encode([65505.], "fp16")
    assert live.targets("8.9")[0] == "sm_89" and live.targets("10.3")[0] == "sm_103a"


def test_receipt_on_failure(monkeypatch):
    written = []
    monkeypatch.setattr(Path, "write_text", lambda path, text: written.append(json.loads(text)))

    def fail(stack):
        raise RuntimeError("simulated no device")

    monkeypatch.setattr(live, "CudaDriver", fail)
    with pytest.raises(RuntimeError, match="no device"):
        live.main(["--out", "unused", "--mode", "tuning"])
    assert not written[0]["passed"] and "no device" in written[0]["error"]


def test_positive_and_poisoned_partial_merge():
    q = np.ones((1, 1, 2, 1))
    kv = np.zeros((4, 1, 1))
    parts = np.zeros((1, 2, 2, 5))
    parts[0, 0] = [0., 1., 0., 0., 3.]
    parts[0, 1] = [np.log(2), 2., 0., 0., 8.]
    parts[0, 1, 1] = [-np.inf, 1., 1., 0., np.nan]
    out, lse = v3.cascade_v3_reference(q, kv, kv, [], [], prefix_kv_splits=2,
                                       poisoned_partials=parts)
    np.testing.assert_allclose(out.ravel(), [19./5, 3.])
    np.testing.assert_allclose(lse.ravel(), [np.log(5.), 0.])
    parts[0, 0, 1, 2] = 1.
    out, _ = v3.cascade_v3_reference(q, kv, kv, [], [], prefix_kv_splits=2,
                                     poisoned_partials=parts)
    assert np.isfinite(out[0, 0, 0, 0]) and np.isnan(out[0, 0, 1, 0])


def test_reference_matches_current_plan_oracle():
    p = tree.plan_tree([-1, 0, 0, 2], [0]*4, [2, 3, 3, 4], 17, 9, 4,
                       profile=tree.L4_SM89, H=4, KV=2, D=64, suffix_len=3, canon_lo=4)
    rng = np.random.default_rng(11)
    q = rng.normal(size=(1, 4, 4, 64))
    pk, pv = rng.normal(size=(2, 17, 2, 64))
    sk, sv = rng.normal(size=(2, 1, 7, 2, 64))
    data = q, pk, pv, sk, sv
    expected = tree.oracle(p, *data)
    actual = v3.cascade_v3_reference(*data, window=p.window, positions=p.positions,
                                     canon_lo=4, ancestors=[1, 3, 5, 13], prefix_kv_splits=4)
    for got, want in zip(actual, expected):
        np.testing.assert_allclose(got, want, atol=1e-14)


def test_live_error_gates_and_adversarial_shapes():
    ref = np.array([1., 2.**-20])
    for dtype, threshold in (("bf16", 2.5e-4), ("fp16", 2.5e-5)):
        assert live.error_limit(dtype, True) == 1e-5
        assert live.error_limit(dtype, False) == threshold
        check = live._decode_check(ref+threshold*0.9, ref, ref, dtype, False)
        assert check["passed"] and check["max_abs_err_vs_pass5"] == pytest.approx(0.9*threshold)
        assert not live._decode_check(ref+threshold*1.1, ref, ref, dtype, False)["passed"]
        assert not live._decode_check(ref+threshold*0.9, ref, ref, dtype, True)["passed"]
    assert live.Probe.error(np.array([np.nan]), np.zeros(1), 0.)["nonfinite_count"] == 1
    for dtype in ("fp16", "bf16"):
        src = live.baseline_source(dtype)
        tag = "f16" if dtype == "fp16" else "bf16"
        assert f"tree_verify_unfactored_{tag}" in src
        assert "attention_decode_grouped" in src and "merge_fast" in src
        assert f"DtypeTag DT={dtype.upper()}" in src
        data = live.inputs(np.random.default_rng(11), dtype, 1, 4, 17, 4)
        assert live.reference(data, dtype, tree_mask=live.topology(4)).shape == (1, 4, 32, 128)


def test_tuning_rejects_spills_and_inaccurate_variants():
    records = [dict(passed=ok, spill_free=free, p2_ms=t, config=variant)
               for ok, free, t, variant in ((True, False, 0.01, "simt_direct"),
                                            (False, True, 0.02, "simt_async"),
                                            (True, True, 0.06, "tc_keystripe"))]
    assert live._best(records, "p2_ms") == "tc_keystripe"
    with pytest.raises(RuntimeError):
        live._best(records[:2], "p2_ms")


def test_tune_per_precision_and_spill_fallback(monkeypatch):
    from contextlib import nullcontext

    output = np.zeros((1,), np.float32)
    monkeypatch.setattr(live, "inputs", lambda *args: None)
    monkeypatch.setattr(live, "reference", lambda *args: output)
    monkeypatch.setattr(live, "Pool", lambda gpu: nullcontext(
        SimpleNamespace(get=lambda *args: np.zeros(1, np.uint16))))

    class FakeCase:
        def __init__(self, probe, pool, data, dtype):
            self.dtype = dtype

        def pass5(self, data):
            return lambda: None, 1, None

        def kernels(self, *, exact, p2_variant, **config):
            self.prefix_spill_free = True
            self.spill_free = p2_variant != "tc_keystripe"

            def suffix():
                prefer_async = (self.dtype == "bf16") == exact
                fastest = "simt_async" if prefer_async else "simt_direct"
                return 0.01 if p2_variant == "tc_keystripe" else 0.05 if p2_variant == fastest else 0.09

            return lambda: None, suffix

        def checked_run(self, fn):
            fn()
            return output

    monkeypatch.setattr(live, "Case", FakeCase)
    probe = SimpleNamespace(receipt={"tuning": []}, rng=None,
                            gpu=SimpleNamespace(abba=lambda *args: (0.1, 0.2, [], [])),
                            races=lambda anchor, candidate: (anchor(), candidate(), []))
    choices = live.tune(probe)
    assert len(choices) == 4
    for (dtype, exact), config in choices.items():
        winner = "simt_async" if (dtype == "bf16") == exact else "simt_direct"
        assert config["p2_variant"] == winner
    assert all("max_abs_err_vs_pass5" in r for r in probe.receipt["tuning"])
