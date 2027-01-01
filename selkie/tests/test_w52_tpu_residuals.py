"""Wave 52 Pkg B CPU tests for TPU v6e residuals, BF16 retention, and MoE VJP."""
import ast
import inspect
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from selkie import autodiff as ad
from selkie.backends.tpu_pallas import train_emit as train
from selkie.numeric import bf16_fence_np as bf16
from selkie.tests.test_tpu_pallas import _training_decoder
from selkie.tests.test_tpu_v6e_pass2 import sdk  # noqa: F401
from selkie.tests.test_tpu_v6e_pass6 import custom_vjp, mxu


def _install_bf16_mock(sdk_obj):
    """Install distinct narrow storage dtype (np.float16 stands in for bf16 on CPU)."""
    jnp = sdk_obj.env["jnp"]
    lax = sdk_obj.env["lax"]
    tag = np.float16
    jnp.bfloat16 = tag

    records = {"ragged_dot": [], "ragged_dot_general": []}

    class _ScatterZeros(np.ndarray):
        @property
        def at(self):
            def _idx(rows):
                def _add(val):
                    out = np.asarray(self, dtype=np.float32).copy()
                    np.add.at(out, np.asarray(rows), np.asarray(val, dtype=np.float32))
                    return out
                return NS(add=_add)
            return type("_Idx", (), {"__getitem__": lambda _, r: _idx(r)})()

    def zeros(shape, dtype=np.float32):
        return np.zeros(shape, dtype=dtype).view(_ScatterZeros)

    def _ragged_dot(lhs, rhs, group_sizes, *, precision=None, preferred_element_type=None):
        records["ragged_dot"].append((lhs.dtype, rhs.dtype, preferred_element_type))
        a = np.asarray(lhs, dtype=np.float32)
        b = np.asarray(rhs, dtype=np.float32)
        out = np.empty((a.shape[0], b.shape[-1]), dtype=np.float32)
        off = 0
        for e, cnt in enumerate(np.asarray(group_sizes, dtype=np.int64)):
            c = int(cnt)
            if c:
                out[off:off + c] = a[off:off + c] @ b[e]
            off += c
        return out

    def _ragged_dot_general(lhs, rhs, group_sizes, dims, *, precision=None, preferred_element_type=None):
        records["ragged_dot_general"].append((lhs.dtype, rhs.dtype, preferred_element_type))
        a = np.asarray(lhs, dtype=np.float32)
        b = np.asarray(rhs, dtype=np.float32)
        e = len(group_sizes)
        out = np.zeros((e, a.shape[1], b.shape[1]), dtype=np.float32)
        off = 0
        for idx, cnt in enumerate(np.asarray(group_sizes, dtype=np.int64)):
            c = int(cnt)
            if c:
                out[idx] = a[off:off + c].T @ b[off:off + c]
            off += c
        return out

    jnp.zeros = zeros
    jnp.zeros_like = lambda x: zeros(x.shape, x.dtype)
    jnp.argsort = lambda a, stable=True: np.argsort(a, kind="stable" if stable else None)
    jnp.bincount = lambda a, length=None: np.bincount(a, minlength=length)
    lax.ragged_dot = _ragged_dot
    lax.ragged_dot_general = _ragged_dot_general
    lax.RaggedDotDimensionNumbers = lambda *args: args
    sdk_obj.env["jax"].nn = NS(sigmoid=lambda z: 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float32))))
    return tag, records


def test_zero_torch_and_mlx_imports():
    assert "torch" not in sys.modules
    assert "mlx" not in sys.modules


def test_native_bf16_packed_chain(sdk):
    # Use the SDK's narrow dtype as a tag, rounding every operation to
    # actual BF16 precision. These values all fit in the FP16 exponent range.
    def narrow(x):
        return bf16(np.asarray(x, np.float32)).astype(np.float16).view(BF16)

    class BF16(np.ndarray):
        def __array_ufunc__(self, ufunc, method, *args, **kwargs):
            args = [np.asarray(x, np.float32) if isinstance(x, BF16) else x for x in args]
            kwargs.pop("out", None)  # Augmented assignment rebinds the rounded result.
            return narrow(getattr(ufunc, method)(*args, **kwargs))

        def mean(self, *args, **kwargs):
            return narrow(np.asarray(self, np.float32).mean(*args, **kwargs))

    sdk.env["jax"].nn.sigmoid = lambda g: narrow(1 / (1 + np.exp(-np.asarray(g, np.float32))))
    x = narrow([[[1., 1.], [.8125, 1.375]]])
    scale = narrow([1., 1.])
    weights = narrow([[.625, 0.], [0., 1.]])
    rms = dict(dim=2, eps=1e-6, rot128=False)
    lin = dict(segments=(2,), rot128=False, bias=False, softcap=0.)
    mid = train._run_op("RMSNorm", rms, ("x",), ("y",), True, (x,), (scale,))
    pair = train._run_op("Linear", lin, ("y",), ("z",), True, (mid,), (weights,))
    expected = train._run_op("ElementwiseAct", {"op": "swiglu"}, ("z",), ("h",), True, (pair,), ())
    opts = dict(bf16_matmul=True, native_bf16=True)
    projected = train.rms_projection_vjp(x, scale, weights, **opts)
    actual = train.fused_rms_gate_up_swiglu_vjp(x, scale, weights, **opts)
    assert float(actual[0, 0, 0]) == .408203125
    np.testing.assert_array_equal(np.asarray(projected), np.asarray(pair))
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_rms_projection_vjp_drops_redundant_lhs_and_zero_ulp(sdk):
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.4, (8, 16)).astype(np.float32)
    scale = rng.normal(1.0, 0.1, (16,)).astype(np.float32)
    w = rng.normal(0, 0.2, (32, 16)).astype(np.float32)
    dy = rng.normal(0, 0.3, (8, 32)).astype(np.float32)

    calls = mxu(sdk)
    custom_vjp(sdk, dy)
    out, (dx, ds, dw), saved = train.rms_projection_vjp(x, scale, w, bf16_matmul=True, fused_epilogue=True)
    # Saved tuple is strictly (rows, inv, scale, rhs) — no redundant lhs!
    assert len(saved) == 4
    rows, inv, saved_scale, rhs = saved
    assert rows.shape == x.shape
    assert inv.shape == (8, 1)
    assert saved_scale.shape == scale.shape
    assert rhs.shape == w.shape
    assert len(calls) == 3

    # Verify 0.0 ULP reconstruction equality against forward lhs
    unit_ref, inv_ref = train._rms_stats(x, 1e-6)
    lhs_fwd = bf16(unit_ref * scale)
    lhs_rec, unit_rec = train._reconstruct_rms_lhs(rows, inv, saved_scale)
    np.testing.assert_array_equal(bf16(lhs_rec), lhs_fwd)
    np.testing.assert_array_equal(unit_rec, unit_ref)
    assert np.isfinite(out).all() and np.isfinite(dx).all() and np.isfinite(ds).all() and np.isfinite(dw).all()


def test_fused_rms_gate_up_swiglu_vjp_drops_lhs_and_defaults_no_recompute(sdk):
    assert inspect.signature(train.fused_rms_gate_up_swiglu_vjp).parameters["recompute_pair"].default is False

    rng = np.random.default_rng(13)
    x = rng.normal(0, 0.4, (8, 16)).astype(np.float32)
    scale = rng.normal(1.0, 0.1, (16,)).astype(np.float32)
    w = rng.normal(0, 0.2, (32, 16)).astype(np.float32)
    dy = rng.normal(0, 0.3, (8, 16)).astype(np.float32)

    calls = mxu(sdk)
    custom_vjp(sdk, dy)
    out_s, grads_s, saved_s = train.fused_rms_gate_up_swiglu_vjp(x, scale, w, bf16_matmul=True)
    # Saved tuple is strictly (rows, inv, scale, weight, pair) — no redundant lhs!
    assert len(saved_s) == 5
    assert saved_s[-1] is not None
    assert len(calls) == 3

    calls.clear()
    out_r, grads_r, saved_r = train.fused_rms_gate_up_swiglu_vjp(
        x, scale, w, bf16_matmul=True, recompute_pair=True
    )
    assert len(saved_r) == 5
    assert saved_r[-1] is None
    assert len(calls) == 4
    np.testing.assert_array_equal(out_s, out_r)
    for a, b in zip(grads_s, grads_r, strict=True):
        np.testing.assert_array_equal(a, b)


def test_rms_project_inputs_retains_native_bf16_rows(sdk):
    tag, _ = _install_bf16_mock(sdk)
    rng = np.random.default_rng(21)
    x_bf16 = rng.normal(0, 0.3, (4, 8)).astype(tag)
    x_f32 = rng.normal(0, 0.3, (4, 8)).astype(np.float32)
    scale = rng.normal(1.0, 0.1, (8,)).astype(np.float32)
    w_bf16 = rng.normal(0, 0.2, (16, 8)).astype(tag)

    x_out, n_out, w_out, fast = train._rms_project_inputs(x_bf16, scale, w_bf16, True)
    assert fast is True
    assert x_out.dtype == tag
    assert w_out.dtype == tag
    assert n_out.dtype == np.float32

    x_out_f, _, _, fast_f = train._rms_project_inputs(x_f32, scale, w_bf16, True)
    assert fast_f is True
    assert x_out_f.dtype == np.float32


def test_routed_swiglu_vjp_bf16_and_recompute_pair_policy(sdk):
    tag, records = _install_bf16_mock(sdk)
    rng = np.random.default_rng(42)

    sig = inspect.signature(train._routed_swiglu_vjp)
    assert "recompute_pair" in sig.parameters
    assert sig.parameters["recompute_pair"].default is None
    assert "recompute_pair" in inspect.signature(train.ragged_moe_ffn_vjp).parameters

    n, d, f, e = 6, 8, 6, 4
    x = rng.normal(0, 0.3, (n, d)).astype(tag)
    gu = rng.normal(0, 0.2, (e, 2 * f, d)).astype(tag)
    down = rng.normal(0, 0.2, (e, d, f)).astype(tag)
    dy = rng.normal(0, 0.3, (n, d)).astype(tag)
    custom_vjp(sdk, dy)

    for top_k in (1, 2, 3, 4):
        ids = np.stack([np.arange(top_k) % e for _ in range(n)], axis=0).astype(np.int32)
        gates = np.full((n, top_k), 1.0 / top_k, dtype=np.float32)

        records["ragged_dot"].clear()
        records["ragged_dot_general"].clear()
        out_s, grads_s, saved_s = train._routed_swiglu_vjp(
            x, gu, down, ids, gates, recompute_pair=False
        )
        assert saved_s[-1] is not None
        assert saved_s[-1].dtype == tag
        assert out_s.dtype == tag
        assert grads_s[0].dtype == tag
        assert grads_s[1].dtype == tag
        assert grads_s[2].dtype == tag
        assert grads_s[3].dtype == np.float32
        assert all(ld == tag and rd == tag and pref == np.float32 for ld, rd, pref in records["ragged_dot"])
        assert all(ld == tag and rd == tag and pref == np.float32 for ld, rd, pref in records["ragged_dot_general"])
        store_dots = len(records["ragged_dot"])

        records["ragged_dot"].clear()
        records["ragged_dot_general"].clear()
        out_r, grads_r, saved_r = train._routed_swiglu_vjp(
            x, gu, down, ids, gates, recompute_pair=True
        )
        assert saved_r[-1] is None
        assert len(records["ragged_dot"]) == store_dots + 1
        assert all(ld == tag and rd == tag and pref == np.float32 for ld, rd, pref in records["ragged_dot"])
        np.testing.assert_array_equal(out_s, out_r)
        for a, b in zip(grads_s[:4], grads_r[:4], strict=True):
            np.testing.assert_array_equal(a, b)

        # Fallback when recompute_pair=None matches top_k <= 2
        _, _, saved_def = train._routed_swiglu_vjp(x, gu, down, ids, gates)
        assert (saved_def[-1] is None) == (top_k <= 2)


def test_routed_swiglu_vjp_mixed_f32_x_with_bf16_experts(sdk):
    tag, records = _install_bf16_mock(sdk)
    rng = np.random.default_rng(77)
    n, d, f, e, top_k = 4, 8, 6, 4, 2
    x = rng.normal(0, 0.3, (n, d)).astype(np.float32)
    gu = rng.normal(0, 0.2, (e, 2 * f, d)).astype(tag)
    down = rng.normal(0, 0.2, (e, d, f)).astype(tag)
    dy = rng.normal(0, 0.3, (n, d)).astype(np.float32)
    ids = np.stack([np.arange(top_k) % e for _ in range(n)], axis=0).astype(np.int32)
    gates = np.full((n, top_k), 1.0 / top_k, dtype=np.float32)
    custom_vjp(sdk, dy)

    out, grads, saved = train._routed_swiglu_vjp(x, gu, down, ids, gates, recompute_pair=False)
    assert out.dtype == np.float32
    assert saved[-1] is not None and saved[-1].dtype == tag
    assert grads[0].dtype == np.float32
    assert grads[1].dtype == tag
    assert grads[2].dtype == tag
    assert grads[3].dtype == np.float32
    assert all(ld == tag and rd == tag and pref == np.float32 for ld, rd, pref in records["ragged_dot"])
    assert all(ld == tag and rd == tag and pref == np.float32 for ld, rd, pref in records["ragged_dot_general"])


def test_retained_pair_matches_receipt_dtype(sdk):
    _install_bf16_mock(sdk)
    x = np.ones((2, 4), np.float32)
    gu = np.ones((8, 6, 4), np.float32)
    down = np.ones((8, 4, 3), np.float32)
    ids = np.tile(np.arange(8, dtype=np.int32), (2, 1))
    gates = np.full(ids.shape, .125, np.float32)
    custom_vjp(sdk, x)
    args = x, gu, down, ids, gates
    _, _, saved = train._routed_swiglu_vjp(*args, pair_dtype="f32")
    assert saved[-1].dtype == np.float32 and saved[-1].nbytes == 384
    with pytest.raises(ValueError, match="pair dtype"):
        train._routed_swiglu_vjp(*args, pair_dtype="bf16")


def test_standalone_module_contains_new_helpers():
    graph = ad.build_training_graph(_training_decoder(), seq_len=512)
    source = train.emit_jax_training_module(graph, None, ad.ShardingPlan())
    ast.parse(source)
    for symbol in (
        "_reconstruct_rms_lhs",
        "_match_fused_region_ops",
        "_can_fuse_rms_norm",
        "_can_fuse_rms_linear",
        "_can_fuse_swiglu_after_linear",
    ):
        assert f"def {symbol}(" in source
