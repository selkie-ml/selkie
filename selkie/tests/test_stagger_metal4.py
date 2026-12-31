"""CPU checks for the two-stream Metal tapes and their live certification path."""
import ast
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

from selkie.backends.base import WipeReceipt
from selkie.backends.metal4 import Metal4Runner, plan_to_ext_specs, stagger_bucket as stagger
from selkie.cli import _imports, _layer
from selkie.contracts import VerificationError
from selkie.lower.execution_plan import (
    BarrierKind, GridPolicy, StorageClass, compute_plan_digest, make_rcb, order_concurrent_ops,
    verify_execution_plan,
)
from selkie.tests import test_metal4_runner as mock


MODES = ("direct_m4", "hybrid_icb4")
SCHEDULES = ("seq", "batch_seq", "ping_pong")
TINY = stagger.StaggerWorkloadConfig(layers=2, ctx=64, d_model=128, n_ffn=128,
                                     n_heads=4, kv_heads=2, head_dim=32, m=4,
                                     shares_cold_weights=True)


@pytest.fixture(params=[True, False], ids=["shared", "disjoint"])
def config(request):
    return replace(TINY, shares_cold_weights=request.param)


@pytest.mark.parametrize("mode", MODES)
def test_schedules_and_simulation(config, mode):
    plans = stagger.build_stagger_bucket_plans(config, mode=mode)
    assert set(plans) == {"seq", "batch_seq", "ping_pong"}
    named = {key: (plan,) for key, plan in plans.items()}
    kernels, buckets = plan_to_ext_specs((), named_plans=named)
    assert set(buckets) == {(key, config.m) for key in plans}
    assert set(kernels) == {"stagger_attn_bf16", "stagger_gemm_bf16"}
    barriers, predicted = {}, {}
    for key, plan in plans.items():
        verify_execution_plan(plan)
        assert plan.slots == plans["seq"].slots
        assert sum(s.storage is StorageClass.WEIGHT_RO for s in plan.slots) == (
            1 if config.shares_cold_weights else 2)
        ops = [op for epoch in plan.epochs for op in epoch.ops]
        assert len(ops) == 4 * config.layers
        assert {op.op_id: op for op in ops} == {
            op.op_id: op for epoch in plans["seq"].epochs for op in epoch.ops}
        for op in ops:
            assert len(op.bindings) == 4
            assert all(b.nbytes > 0 and b.byte_offset % 128 == 0 for b in op.bindings)
        pairs = [e for e in plan.epochs if e.concurrent]
        assert len(pairs) == {"seq": 0, "batch_seq": 4, "ping_pong": 3}[key]
        for epoch in pairs:
            assert epoch.ops == order_concurrent_ops(epoch.ops)
            left, right = epoch.ops
            assert (np.prod(left.grid), left.op_id) < (np.prod(right.grid), right.op_id)
            assert (left.kernel_id == right.kernel_id) == (key == "batch_seq")
            for a, b in product(left.bindings, right.bindings):
                if a.slot_id == b.slot_id and plan.slots[a.slot_id].storage is not StorageClass.WEIGHT_RO:
                    assert (a.byte_offset + a.nbytes <= b.byte_offset or
                            b.byte_offset + b.nbytes <= a.byte_offset)
        barriers[key] = sum(e.pre_barrier is BarrierKind.DEVICE_RAW for e in plan.epochs)
        predicted[key] = stagger.predict_stagger_bucket_ms(config, plan, mode=mode)
        assert np.isfinite(predicted[key]) and predicted[key] > 0
    assert barriers == {"seq": 8, "batch_seq": 4, "ping_pong": 5}
    assert max(predicted["batch_seq"], predicted["ping_pong"]) < predicted["seq"]


@pytest.mark.parametrize("shared", [True, False])
def test_m5_tape_geometry_without_allocating_buffers(shared):
    c = stagger.StaggerWorkloadConfig.m5_cert(shares_cold_weights=shared)
    assert (c.layers, c.ctx, c.d_model, c.n_ffn) == (16, 4096, 2048, 4096 if shared else 2048)
    assert (c.n_heads, c.kv_heads, c.head_dim, c.m) == (16, 4, 128, 8)
    plans = stagger.build_stagger_bucket_plans(c, mode="hybrid_icb4")
    counts = {k: sum(e.pre_barrier is BarrierKind.DEVICE_RAW for e in p.epochs)
              for k, p in plans.items()}
    assert counts == {"seq": 64, "batch_seq": 32, "ping_pong": 33}
    plan = plans["seq"]
    slots = {s.name: s for s in plan.slots}
    assert slots["kv"].shape == (2, c.layers, 2, c.kv_heads, c.ctx, 32, 4)
    assert slots["weights_w0"].shape == (c.layers, c.n_ffn // 4, c.d_model // 32, 32, 4)
    assert sum(s.nbytes for s in plan.slots) + 4 * 256 < 1.5 * 2**30
    assert sum(s.nbytes for s in plan.slots if s.storage is StorageClass.WEIGHT_RO) == 256 * 2**20
    assert all(kernel.support_icb for kernel in plan.kernels)
    matrix = 2 * c.n_ffn * c.d_model
    for layer in range(c.layers):
        for stream in range(2):
            start = layer * 4 + stream * 2
            a, g = (e.ops[0] for e in plan.epochs[start:start+2])
            assert a.grid_policy is g.grid_policy is GridPolicy.FIXED
            assert a.grid == (16, 8, 1) and g.grid == (c.n_ffn // 16, 1, 1)
            weight = next(b for b in g.bindings if b.arg_index == 1)
            assert plan.slots[weight.slot_id].name == f"weights_w{0 if shared else stream}"
            assert (weight.byte_offset, weight.nbytes) == (layer * matrix, matrix)
    for epoch in plans["ping_pong"].epochs[1:-1]:
        a, g = epoch.ops
        assert a.kernel_id == "stagger_attn_bf16"  # Also first on ties by op_id.
        assert np.prod(a.grid) <= np.prod(g.grid)


@pytest.mark.parametrize("config", [stagger.StaggerWorkloadConfig.m5_cert(),
                                    stagger.StaggerWorkloadConfig.m5_cert(False),
                                    stagger.StaggerWorkloadConfig.m5_heldout(),
                                    stagger.StaggerWorkloadConfig.m5_heldout(ctx=512, shares_cold_weights=False)])
def test_large_tape_predictions(config):
    plans = stagger.build_stagger_bucket_plans(config, include_isolated=True)
    predictions = {name: stagger._predict_tape(config, plan, "direct_m4")
                   for name, plan in plans.items()}
    assert all(ms > 0 and dram > 0 and cache > 0 for ms, dram, cache in predictions.values())
    seq, batch, ping = (predictions[name][0] for name in SCHEDULES)
    assert max(batch, ping) < seq
    assert seq / batch >= 1.5
    # Verify exact lane-level SFU and shuffle operation counts on primary attention.
    attn_op = plans["seq"].epochs[0].ops[0]
    spec = stagger._op_spec(config, attn_op, 80)
    if config == stagger.StaggerWorkloadConfig.m5_cert():
        assert spec.exp_ops == 33_591_296
        assert spec.shuffle_ops == 83_814_400


def test_heldout_geometry_and_alignment():
    assert stagger.StaggerWorkloadConfig.m5_heldout() == replace(
        stagger.StaggerWorkloadConfig.m5_cert(), ctx=2048)
    aligned = replace(TINY, n_ffn=144)
    plan = stagger.build_stagger_bucket_plans(aligned)["seq"]
    assert plan.epochs[1].ops[0].grid == (9, 1, 1)
    with pytest.raises(VerificationError, match="aligned residuals"):
        replace(aligned, m=1)


def _with_epochs(plan, *epochs):
    changed = replace(plan, epochs=epochs)
    return replace(changed, plan_digest=compute_plan_digest(changed))


def test_verifier_rejects_stream_alias_and_missing_attention_visibility():
    plans = stagger.build_stagger_bucket_plans(TINY)
    plan = plans["batch_seq"]
    first, *rest = plan.epochs
    left, right = first.ops
    scratch = next(b for b in left.bindings if plan.slots[b.slot_id].storage is StorageClass.SCRATCH_TEMP)
    aliased = replace(right, bindings=tuple(
        replace(b, byte_offset=scratch.byte_offset) if b.slot_id == scratch.slot_id else b
        for b in right.bindings))
    with pytest.raises(VerificationError, match="conflicting concurrent bindings"):
        verify_execution_plan(_with_epochs(plan, replace(first, ops=(left, aliased)), *rest))

    plan = plans["seq"]
    attention, gemm, *rest = plan.epochs
    assert gemm.pre_barrier is BarrierKind.DEVICE_RAW
    with pytest.raises(VerificationError, match="RAW/WAW hazard"):
        verify_execution_plan(_with_epochs(plan, attention, replace(gemm, pre_barrier=BarrierKind.NONE), *rest))


def test_fp64_reference_causality_and_grouped_heads(config):
    c = replace(config, head_dim=128, d_model=512, n_ffn=512)
    inputs = np.zeros((2, c.m, c.n_ffn), np.float32)
    kv = np.zeros((2, c.layers, 2, c.kv_heads, c.ctx, 32, 4), np.uint16)
    # Zero queries give uniform attention. Only the last row can see this value.
    kv[:, 0, 1, 0, -1, 7, 3] = 0x3F80  # BF16 1 at feature 7 + 32*3
    w = np.zeros((c.layers, c.n_ffn // 4, c.d_model // 32, 32, 4), np.uint16)
    # Query head 1 shares KV head 0. Project its feature 103 to column 11.
    w[0, 2, c.head_dim // 32 + 3, 7, 3] = 0x3F80
    weights = (w,) if c.shares_cold_weights else (w, np.zeros_like(w))
    got = stagger.reference_stagger(c, inputs, kv, weights)
    assert got.dtype == np.float64
    expected = np.zeros_like(inputs, dtype=np.float64)
    expected[0, -1, 11] = 1 / c.ctx
    if c.shares_cold_weights:
        expected[1] = expected[0]
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)


def test_stagger_imports_are_portable():
    path = Path(stagger.__file__)
    allowed = {"selkie.backends.base", "selkie.backends.metal4.buckets",
               "selkie.backends.metal4.build_ext", "selkie.backends.metal4.runner"}
    for line, name in _imports(ast.parse(path.read_text()), stagger.__package__):
        root = name.partition(".")[0]
        detail = f"{path}:{line} imports {name}"
        assert root in sys.stdlib_module_names | {"numpy", "selkie"}, detail
        if root == "selkie":
            assert name != root, detail
            if _layer(name) == 4:
                assert any(name == mod or name.startswith(mod + ".") for mod in allowed), detail


def _dispatch(c, slots, ops, control, grids):
    """Interpret the translated bindings in FP32 without calling the FP64 oracle."""
    assert control.bucket_M == c.m
    for op in ops:
        args = {b["arg_index"]: b for b in op["bindings"]}

        def view(index, *shape, bf16=False):
            b = args[index]
            data = np.frombuffer(slots[b["slot_id"]], "<u2" if bf16 else "<f4",
                                 count=int(np.prod(shape)), offset=b["byte_offset"]).reshape(shape)
            return (data.astype("<u4") << 16).view("<f4") if bf16 else data

        if op["kernel_id"] == "stagger_attn_bf16":
            assert op["grid"] == (c.n_heads, c.m, 1)
            q = view(0, c.m, c.n_ffn)[:, :c.d_model].reshape(c.m, c.n_heads, c.head_dim)
            feature = np.arange(c.head_dim)
            offset = (feature % 32) * (c.head_dim // 32) + feature // 32
            k, v = (np.repeat(view(i, c.kv_heads, c.ctx, c.head_dim, bf16=True)[..., offset],
                              c.n_heads // c.kv_heads, axis=0) for i in (1, 2))
            scores = np.einsum("mhd,htd->mht", q, k) / np.float32(c.head_dim ** .5)
            rows, future = np.triu_indices(c.m, k=c.ctx-c.m+1, m=c.ctx)
            scores[rows, :, future] = -np.inf
            p = np.exp(scores - scores.max(axis=-1, keepdims=True))
            p /= p.sum(axis=-1, keepdims=True)
            view(3, c.m, c.d_model)[:] = np.einsum("mht,htd->mhd", p, v).reshape(c.m, c.d_model)
        else:
            assert op["kernel_id"] == "stagger_gemm_bf16"
            assert op["grid"] == (c.n_ffn // 16, 1, 1)
            a = view(0, c.m, c.d_model)
            packed = view(1, c.n_ffn // 4, c.d_model // 32, 32, 4, bf16=True)
            w = packed.transpose(0, 3, 1, 2).reshape(c.n_ffn, c.d_model)
            view(3, c.m, c.n_ffn)[:] = view(2, c.m, c.n_ffn) + a @ w.T


@pytest.mark.parametrize("mode", MODES)
def test_named_rounds_and_exact_wipe(config, mode, monkeypatch):
    monkeypatch.setattr(mock, "_simulate", lambda *args: _dispatch(config, *args))
    ext = mock._Metal()
    runner = Metal4Runner(ext=ext, mode=mode)
    plans = stagger.build_stagger_bucket_plans(config, mode=mode, include_isolated=True)
    assert set(plans) == {*SCHEDULES, "attn_only", "gemm_only", "attn_paired", "gemm_paired", "mixed_isolated"}
    for name in ("attn_paired", "gemm_paired", "mixed_isolated"):
        plan = plans[name]
        verify_execution_plan(plan)
        assert plan.slots == plans["seq"].slots
        assert all(e.concurrent and len(e.ops) == 2 for e in plan.epochs)
    for name, kernel, arg in (("attn_only", "stagger_attn_bf16", 0),
                              ("gemm_only", "stagger_gemm_bf16", 2)):
        plan = plans[name]
        verify_execution_plan(plan)
        assert plan.slots == plans["seq"].slots
        assert all(not e.concurrent and len(e.ops) == 1 for e in plan.epochs)
        ops = [e.ops[0] for e in plan.epochs]
        expected = [e.ops[0] for e in plans["seq"].epochs if e.ops[0].kernel_id == kernel]
        assert len(ops) == 2 * config.layers
        assert [op.op_id for op in ops] == [op.op_id for op in expected]
        assert all(op.kernel_id == kernel and plan.slots[op.bindings[arg].slot_id].name == "input"
                   for op in ops)
    named = {name: (plan,) for name, plan in plans.items()}
    _, buckets = plan_to_ext_specs((), named_plans=named)
    assert set(buckets) == {(name, config.m) for name in plans}
    compiled = runner.compile_buckets((), named_plans=named)
    plan = plans["seq"]
    bindings = {s.slot_id: ("owned", "private", bytes(s.nbytes)) for s in plan.slots
                if s.storage is StorageClass.WEIGHT_RO}
    mutable = tuple(s.slot_id for s in plan.slots if s.slot_id not in bindings)
    with runner.open_episode(compiled, bindings) as session:
        assert session.stats()["icb_count"] == (len(plans) if mode == "hybrid_icb4" else 0)
        control = make_rcb(bucket_M=config.m, active_M=config.m, max_ctx=config.ctx, kv_span=config.ctx)
        for key in plans:
            ticket = session.submit(config.m, control, plan_kind=key, sync=False)
            assert session.wait(ticket).ticket.completed
        for i in mutable:
            session.write_slot_bytes(i, b"*" * plan.slots[i].nbytes)
        output = session.read_output()
    assert not any(output)
    assert session.wipe_receipt == WipeReceipt(
        mutable, True, True, 4 * 256 + sum(plan.slots[i].nbytes for i in mutable))
    assert ext.compiles == ext.opens == ext.closes == 1


def test_certification_uses_bound_data(config, monkeypatch):
    times = {"seq": 3., "batch_seq": 2., "ping_pong": 1.}
    isolated = {"attn_only": 0.75, "gemm_only": 0.25, "attn_paired": 0.40,
                "gemm_paired": 0.15, "mixed_isolated": 0.80}

    class TimedMetal(mock._Metal):
        def submit(self, *args, plan_kind, **kwargs):
            receipt = super().submit(*args, plan_kind=plan_kind, **kwargs)
            if kwargs["profile"] == "hw":
                receipt["hw_gpu_ms"] = (times | isolated)[plan_kind]
            return receipt

    c = replace(config, n_heads=2, kv_heads=1, head_dim=128, d_model=256, n_ffn=256, layers=3)
    monkeypatch.setattr(mock, "_simulate", lambda *args: _dispatch(c, *args))
    ext = TimedMetal()
    result = stagger.run_live_stagger_metal4_cert(ext=ext, configs=(c,), modes=MODES, blocks=1)
    assert result["correctness_verdict"] == "✓", result
    assert result["perf_verdict"] == "✗" and result["verdict"] == "✗"  # Both verdicts required.
    assert {r["mode"] for r in result["results"]} == set(MODES)
    for row in result["results"]:
        assert row["correctness_verdict"] == "✓" and row["episodes"] == 2
        assert row["perf_verdict"] == "✗" and row["verdict"] == "✗"
        assert row["wipe_ok"] and row["reference_ok"] and row["stream_isolation_ok"]
        assert row["reference_mode"] == "full_fp64"
        assert row["reverse_isolation_ok"] and row["causal_mask_ok"]
        assert row["max_ulp"] == 0
        assert row["icb_count"] == (8 if row["mode"] == "hybrid_icb4" else 0)
        assert row["isolated_attn_hw_ms"] == row["attn_only_hw_ms"] == isolated["attn_only"]
        assert row["isolated_gemm_hw_ms"] == row["gemm_only_hw_ms"] == isolated["gemm_only"]
        assert row["isolated_hw_ms"] == isolated
        assert set(row["isolated_pred_ms"]) == set(isolated) and row["isolated_mape_pct"] > 0
        assert row["measured_dram_bytes"] is None and row["measured_dram_gbs"] is None
        assert row["hardware_dram_counters_available"] is False and row["hardware_dram_counters_note"]
        # Six attention/projection pairs. Count KV, weights, query, attention write/read and residual I/O.
        logical = 6 * (32768 + 131072 + 12288 + 8192)
        assert row["logical_bytes"] == logical
        pred = row["selkie_sim_pred_ms"]
        assert set(pred) == set(row["logical_eff_gbs"]) == set(times)
        assert set(row["predicted_dram_bytes"]) == set(row["predicted_dram_gbs"]) == set(times)
        assert set(row["predicted_cache_bytes"]) == set(row["predicted_cache_gbs"]) == set(times)
        for key, ms in times.items():
            assert row[f"{key}_hw_ms"] == ms
            assert row[f"{key}_eff_gbs"] == row["logical_eff_gbs"][key] == pytest.approx(logical / ms / 1e6)
            assert row["predicted_dram_bytes"][key] == row["predicted_dram_gbs"][key] == 0
            assert row["predicted_cache_bytes"][key] > 0 and row["predicted_cache_gbs"][key] > 0
        ratios = {"batch_seq": 1.5, "ping_pong": 3.}
        for key, speedup in ratios.items():
            assert row[f"{key}_speedup"] == speedup
        latency_errors = [abs(pred[k] - t) / t for k, t in times.items()]
        ratio_errors = [abs(pred["seq"] / pred[k] - r) / r for k, r in ratios.items()]
        assert row["selkie_sim_mape_pct"] == pytest.approx(100 * np.mean(latency_errors))
        assert row["speedup_mape_pct"] == pytest.approx(100 * np.mean(ratio_errors))
    assert ext.compiles == 2 and ext.opens == ext.closes == 4


@pytest.mark.parametrize("head_dim", [32, 160, 256])
def test_matched_timing_without_isolated_plans(head_dim, monkeypatch):
    c = replace(TINY, n_heads=2, kv_heads=1, head_dim=head_dim, d_model=2 * head_dim,
                n_ffn=2 * head_dim, ctx=4)
    times = stagger.predict_stagger_bucket_ms(c)

    class MatchedMetal(mock._Metal):
        def submit(self, *args, plan_kind, **kwargs):
            receipt = super().submit(*args, plan_kind=plan_kind, **kwargs)
            if kwargs["profile"] == "hw":
                receipt["hw_gpu_ms"] = times[plan_kind]
            return receipt

    monkeypatch.setattr(mock, "_simulate", lambda *args: _dispatch(c, *args))
    result = stagger.run_live_stagger_metal4_cert(MatchedMetal(), (c,), MODES[:1], blocks=1,
                                                 include_isolated=False)
    row, = result["results"]
    assert result["verdict"] == result["perf_verdict"] == row["perf_verdict"] == "✓"
    assert row["selkie_sim_mape_pct"] == pytest.approx(0)
    assert row["attn_only_hw_ms"] is row["gemm_only_hw_ms"] is None
    # A 16% latency error passes correctness but fails the registered <15% MAPE gate.
    class OffBy16Metal(mock._Metal):
        def submit(self, *args, plan_kind, **kwargs):
            receipt = super().submit(*args, plan_kind=plan_kind, **kwargs)
            if kwargs["profile"] == "hw":
                receipt["hw_gpu_ms"] = times[plan_kind] / 1.16
            return receipt

    slow = stagger.run_live_stagger_metal4_cert(OffBy16Metal(), (c,), MODES[:1], blocks=1,
                                                include_isolated=False)
    assert slow["correctness_verdict"] == "✓" and slow["perf_verdict"] == "✗" and slow["verdict"] == "✗"


def test_sampled_reference_checks_live_last_layer(monkeypatch):
    # Just over 8 MiB of packed data. Exercise the translated bindings once.
    c = replace(TINY, head_dim=64, d_model=256, n_ffn=256, ctx=4097)
    plan = stagger.build_stagger_bucket_plans(c)["seq"]
    bindings, ids, inputs, kv, weights = stagger._fixture(c, plan)
    assert kv.nbytes > 8 << 20
    assert stagger._reference_mode(kv, weights) == "sampled_last_layer"
    monkeypatch.setattr(stagger, "reference_stagger", lambda *args: pytest.fail("full unpack"))
    monkeypatch.setattr(mock, "_simulate", lambda *args: _dispatch(c, *args))
    runner = Metal4Runner(ext=mock._Metal(), mode="direct_m4")
    compiled = runner.compile_buckets((), named_plans={"seq": (plan,)})
    rcb = make_rcb(bucket_M=c.m, active_M=c.m, max_ctx=c.ctx, kv_span=c.ctx)
    with runner.open_episode(compiled, bindings) as session:
        session.wait(session.submit(c.m, rcb, plan_kind="seq"))
        output = np.frombuffer(session.read_output(), np.float32).reshape(inputs.shape).copy()

        def check(y):
            return stagger._reference_ok(c, session, ids, inputs, kv, weights, y)

        assert check(output)
        wrong = output.copy()
        wrong[1, -1, -1] += 1
        assert not check(wrong)
        attn = np.frombuffer(session.read_slot_bytes(ids["attn"]), np.float32).copy()
        attn[-1] += 1
        session.write_slot_bytes(ids["attn"], attn.tobytes())
        assert not check(output)


def test_noop_cannot_certify(monkeypatch):
    monkeypatch.setattr(mock, "_simulate", lambda *args: None)
    ext = mock._Metal()
    result = stagger.run_live_stagger_metal4_cert(ext=ext, configs=(TINY,), modes=MODES[:1], blocks=1)
    assert result["verdict"] == "✗"
    assert ext.opens == ext.closes > 0


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("fault", ["one_bit", "stream_isolation_ok", "reverse_isolation_ok",
                                   "causal_mask_ok"])
def test_cert_rejects_bit_error_and_leaks(monkeypatch, schedule, fault):
    class FaultyMetal(mock._Metal):
        def submit(self, ep, *args, plan_kind, **kwargs):
            receipt = super().submit(ep, *args, plan_kind=plan_kind, **kwargs)
            if self.opens != 1 or plan_kind != schedule:
                return receipt

            def changes(name):
                slot = next(s for s in ep.first["slots"] if s["name"] == name)
                i = slot["slot_id"]
                before, now = ep.bindings[i][2], ep.slots[i]
                return (np.frombuffer(before, "u2") != np.frombuffer(now, "u2"))

            changed = changes("input").reshape(2, -1).any(axis=1)
            kv = changes("kv").reshape(2, -1, TINY.ctx, TINY.head_dim).any(axis=(1, 3))
            # Inject a one-bit leak only on the corresponding perturbation.
            forward = changed[0] and not changed[1] and kv[0].all() and not kv[1].any()
            reverse = changed[1] and not changed[0] and kv[1].all() and not kv[0].any()
            masked = not changed.any() and kv[:, -1].all() and not kv[:, :-1].any()
            if (fault == "one_bit" or (fault == "stream_isolation_ok" and forward)
                    or (fault == "reverse_isolation_ok" and reverse)
                    or (fault == "causal_mask_ok" and masked)):
                target = 1 if fault == "stream_isolation_ok" else 0
                ep.slots[ep.first["out_slot"]][target * 4 * TINY.m * TINY.n_ffn] ^= 1
            return receipt

    monkeypatch.setattr(mock, "_simulate", lambda *args: _dispatch(TINY, *args))
    result = stagger.run_live_stagger_metal4_cert(FaultyMetal(), (TINY,), MODES[:1], blocks=1)
    row, = result["results"]
    assert result["verdict"] == row["verdict"] == row["correctness_verdict"] == "✗"
    assert row["wipe_ok"] and row["reference_ok"]
    assert row["max_ulp"] == (1 if fault == "one_bit" else 0)
    for check in ("stream_isolation_ok", "reverse_isolation_ok", "causal_mask_ok"):
        assert row[check] == (fault != check)


def test_wrong_wipe_byte_count_stops_before_timing(monkeypatch):
    class ShortWipeMetal(mock._Metal):
        def close_episode(self, ep):
            receipt = super().close_episode(ep)
            receipt["wiped_bytes"] -= 1
            return receipt

    monkeypatch.setattr(mock, "_simulate", lambda *args: _dispatch(TINY, *args))
    ext = ShortWipeMetal()
    result = stagger.run_live_stagger_metal4_cert(ext=ext, configs=(TINY,), modes=MODES, blocks=1)
    row, = result["results"]
    for report in (result, row):
        assert report["verdict"] == report["correctness_verdict"] == report["perf_verdict"] == "✗"
    assert not row["wipe_ok"]
    for name in (*SCHEDULES, "attn_only", "gemm_only", "isolated_attn", "isolated_gemm"):
        assert row[f"{name}_hw_ms"] is None
    assert row["selkie_sim_mape_pct"] is row["speedup_mape_pct"] is None
    assert ext.opens == ext.closes == 1
