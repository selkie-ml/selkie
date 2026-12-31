"""Portable regressions for failures observed on Apple silicon."""
import re
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.apple_ane import AppleAneRunner, apple_ane_available, emit_swiglu_block, eval_mil_numpy
from selkie.backends.metal3_simdgroup import qwen4
from selkie.backends.metal_common.runtime import metal_available


class _CaptureMetal:
    """Capture MLX definitions and launch arguments without requiring the Apple SDK."""

    bfloat16 = np.float64  # Distinct dtype tag only. No shader arithmetic is simulated.

    def __init__(self):
        self.fast = SimpleNamespace(metal_kernel=self.kernel)
        self.shaders = {}

    def __getattr__(self, name):
        return getattr(np, name)

    def kernel(self, *, name, source, output_names, **kwargs):
        def launch(*, template, output_shapes, output_dtypes, **kwargs):
            self.shaders[name, tuple(template)] = source, dict(zip(output_names, output_dtypes))
            return [np.zeros(shape, dtype) for shape, dtype in zip(output_shapes, output_dtypes)]
        return launch


def _activation_outputs(mx, dtype):
    rng = np.random.default_rng(3)

    def values(*shape):
        # Exactly representable inputs for comparisons across storage types.
        return mx.array(rng.integers(-8, 9, size=shape) / 32, dtype=dtype)

    x, w = values(1, 32), values(32)
    rms = qwen4.run_qwen4_rmsnorm(mx, x, w, z=x, bf16_before_scale=True)
    h = values(1, 128)
    y, alpha = qwen4.run_qwen4_hyper_connection_read(
        mx, h, w, values(8, 128), values(128, 8), values(4, 128))
    mixed = qwen4.run_qwen4_hyper_connection_inject(mx, h, alpha, y)
    outputs = [rms, y, mixed]
    for act in ("none", "silu"):
        outputs.extend(qwen4.run_qwen4_dilated_conv(mx, x, values(1, 9, 32), values(32, 4), act=act))
    attention, *_ = qwen4.run_qwen4_sparse_indexer_attention(
        mx, values(1, 64), x, x, x, x, w, w, w, w, values(1, 2, 5, 1, 32),
        values(1, 2, 32), values(1, 1, 32), 4, H=1, KV=1, HD=32, index_heads=1,
        index_dim=32, block_size=2, budget=2, rope_dim=0)
    return [*outputs, attention]


@pytest.mark.parametrize("dtype,tol", [("bfloat16", .01), ("float16", .005), ("float32", 1e-4)])
def test_qwen4_metal_live_parity(dtype, tol):
    if not metal_available():
        pytest.skip("Metal unavailable")
    import mlx.core as mx

    actual = _activation_outputs(mx, getattr(mx, dtype))
    expected = _activation_outputs(np, np.float32)
    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == getattr(mx, dtype)
        np.testing.assert_allclose(np.asarray(result.astype(mx.float32)), reference, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [_CaptureMetal.bfloat16, np.float16, np.float32],
                         ids=["bfloat16", "float16", "float32"])
def test_qwen4_metal_output_casts(dtype):
    mx = _CaptureMetal()
    _activation_outputs(mx, dtype)
    state = np.zeros((1, 1, 32, 32), np.float32)
    q, gate, bias = np.zeros((1, 1, 32), dtype), np.zeros((1, 1), dtype), np.zeros(1, dtype)
    qwen4.run_qwen4_gated_deltanet_step(mx, state, q, q, q, gate, gate, bias, bias)
    qwen4.run_qwen4_gated_deltanet_verify_and_commit(
        mx, state, q[:, None], q[:, None], q[:, None], gate[:, None], gate[:, None], bias, bias)
    scales = np.zeros((1, 1), np.float16)
    qwen4.run_qwen4_q4_g64_linear(mx, np.zeros((1, 64), dtype), np.zeros((1, 8), np.uint32), scales, scales)

    assert len(mx.shaders) == 14
    errors = []
    for (name, template), (source, outputs) in mx.shaders.items():
        for output, target in outputs.items():
            if (output == "out" and not name.endswith("q4_g64")) or (
                    output == "history" and name.endswith("_conv")):
                assert target == dtype
                stores = re.findall(rf"\b{output}\[[^]]+\]\s*=\s*([^;]+);", source)
                assert stores, (name, output)
                for expr in stores:
                    cast = re.fullmatch(r"(\w+)\(.*\)", expr, re.S)
                    if not cast or dict(template).get(cast[1]) != target:
                        errors.append((name, output, expr))
            else:
                # DeltaNet state and journal, scores and Q4 sums stay in FP32.
                assert target == (np.int32 if output in {"ids", "history", "chosen"} else np.float32)
    assert not errors


def test_qwen4_metal_conv_mixed_history_dtype():
    mx = _CaptureMetal()
    qwen4.run_qwen4_dilated_conv(mx, np.zeros((1, 32), np.float16), np.zeros((1, 9, 32), mx.bfloat16),
                                  np.zeros((32, 4), np.float16))
    ((_, template), (source, outputs)), = mx.shaders.items()
    assert outputs == {"out": np.float16, "history": mx.bfloat16}
    for output, dtype in outputs.items():
        cast = re.search(rf"\b{output}\[[^]]+\]\s*=\s*(\w+)\(", source)
        assert cast and dict(template).get(cast[1]) == dtype


def _swiglu(limit):
    weights = tuple(np.random.default_rng(i).uniform(-limit, limit, (64, 64)).astype(np.float16)
                    for i in (1, 2, 3))
    return emit_swiglu_block(*weights), weights


@pytest.fixture
def swiglu():
    return _swiglu(.1)


def test_swiglu_avoids_ane_silu_fusion(swiglu):
    artifact, _ = swiglu
    assert all(op.kind != "silu" for op in artifact.ops)
    gate, up, sigmoid, scaled_up, hidden, down = artifact.ops
    assert sigmoid.kind == "sigmoid" and sigmoid.inputs == (gate.name,)
    assert scaled_up.kind == "mul" and set(scaled_up.inputs) == {up.name, sigmoid.name}
    assert hidden.kind == "mul" and set(hidden.inputs) == {gate.name, scaled_up.name}
    assert down.inputs == (hidden.name,)


def test_swiglu_verifier_rejects_wrong_gate(swiglu):
    artifact, weights = swiglu
    gate, up, down = (w.astype(np.float32) for w in weights)

    def project(x, sign):
        x = x[0, :, 0, :].astype(np.float32)
        g = gate @ x
        y = down @ ((g / (1 + np.exp(-sign*g))) * (up @ x))
        return y[None, :, None, :]

    x = np.random.default_rng(0).uniform(-.25, .25, artifact.input_shape).astype(np.float16)
    expected = project(x, 1)
    actual = eval_mil_numpy(artifact, x).astype(np.float32)
    assert np.linalg.norm(actual - expected) <= .005 * np.linalg.norm(expected)
    # Reversing the sigmoid still passes the absolute error limit on these small outputs.
    assert np.max(np.abs(actual - project(x, -1))) < .005
    ext = SimpleNamespace(
        compile_program=lambda *args: object(), unload_program=lambda program: None,
        open_episode=lambda *args: object(), device_info=dict,
        close_episode=lambda ep: dict(wiped_slots=(0,), wiped_bytes=x.nbytes, verified_zero=True,
                                      verify_zero_status=0, residency_detached=True,
                                      quarantine_triggered=False, live_models=0, live_iosurfaces=0),
    )
    runner = AppleAneRunner(ext=ext)
    ext.eval_sync = lambda ep, x: project(x, 1).astype(np.float16)
    assert runner.compile_and_verify(artifact)
    ext.eval_sync = lambda ep, x: project(x, -1).astype(np.float16)
    assert not runner.compile_and_verify(artifact)


@pytest.mark.skipif(not apple_ane_available(), reason="Apple Neural Engine unavailable")
def test_live_ane_swiglu_small_projections():
    # Keep the down projection above the ANE's FP16 rounding floor.
    artifact, _ = _swiglu(.35)
    assert AppleAneRunner().compile_and_verify(artifact)
