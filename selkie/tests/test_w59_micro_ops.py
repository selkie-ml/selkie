import numpy as np
import pytest

from selkie.jit import _native, policy
from selkie.jit.micro_ops import SparsePlan, fused_f32


@pytest.fixture(params=[False, True])
def native(request, monkeypatch):
    if request.param:
        assert _native.load_native() is not None
    else:
        monkeypatch.setattr(_native, "load_native", lambda: None)
    return request.param


def test_native_bindings_preserve_probe_signature():
    from selkie.jit import build_ext

    runtime = build_ext.load_native()
    probe_args = runtime.sj_probe_all.argtypes
    consumers = _native.load_native()
    assert consumers._handle == runtime._handle
    assert consumers.sj_probe_all is not runtime.sj_probe_all
    assert runtime.sj_probe_all.argtypes == probe_args


def test_fused(native):
    rng = np.random.default_rng(3)
    x, r = rng.standard_normal((2, 4099), dtype=np.float32)
    x[:5] = [np.nan, np.inf, -np.inf, np.finfo(np.float32).max, -0.]
    for scale, bias, low, high in ((1.37, -.25, -4., 4.), (-1., .5, -1., 2.)):
        with np.errstate(invalid="ignore", over="ignore"):
            z = x * np.float32(scale) + np.float32(bias)
            ref = np.clip(z*(.5 + .5*z/(1+abs(z))) + r, low, high)
        for out in (None, x.copy(), r.copy()):
            a, b = x.copy(), r.copy()
            if out is not None:
                out = a if np.isnan(out[0]) else b
            actual = fused_f32(a, b, scale=scale, bias=bias, low=low, high=high, out=out)
            assert out is None or out is actual
            np.testing.assert_array_equal(actual, ref)
    for a, b, y in ((x[1:], r[1:], x[:-1]), (x, r[:-1], None), (x.astype(float), r, None)):
        with pytest.raises(ValueError):
            fused_f32(a, b, out=y)
    with pytest.raises(ValueError):
        fused_f32(x, r, low=5)
    if native:
        p = _native.Plan.create(_native.FUSED)
        with pytest.raises(ValueError):
            p.run(x[1:], r[1:], x[:-1])
        with pytest.raises(ValueError):
            p.run(x, r[1:], x)
        p.close()


@pytest.mark.parametrize("shape", [(4096,), (32, 1024), (3, 7), (13,)])
def test_sparse(native, shape):
    rng = np.random.default_rng(59003)
    weights = rng.standard_normal(shape, dtype=np.float32) / np.float32(np.sqrt(shape[-1]))
    weights[rng.random(shape) < .9] = 0
    x = rng.standard_normal(shape[-1], dtype=np.float32)
    ref = weights.astype(float) @ x.astype(float)
    with SparsePlan.compile(weights, expected_reuse=160) as plan:
        assert (plan._plan is not None) == (native and shape in ((4096,), (32, 1024)))
        weights.fill(np.nan)
        y = np.empty(shape[:-1], np.float32)
        assert plan.run(x, out=y) is y
        np.testing.assert_allclose(y, ref, atol=1e-5, rtol=1e-5)
        with pytest.raises(ValueError):
            plan.run(x[1:])
    with pytest.raises(RuntimeError):
        plan.run(x)


def test_invalid_offsets():
    assert _native.load_native() is not None
    for m in ([4, 1, 0, 1, 4], [4, 1, 0, 2, 0], [4, 1, 1, 1, 0]):
        with pytest.raises(ValueError):
            _native.Plan.create(_native.SPARSE_DOT, meta=np.array(m, np.uint32),
                                weights=np.ones(1, np.float32))


def test_admission():
    assert policy.compute_n_star(11, 1, 4, 6) == 6
    assert policy.compute_n_star(12, 1, 4, 6) == 6
    assert policy.compute_n_star(2**53 + 3, 0, 1, 3) == (2**53 + 3) // 2 + 1
    assert policy.compute_n_star(1, 5, 4, 6) == 1
    for t in (3, 4):
        assert policy.compute_n_star(1, 2, 4, t) is None
    assert policy.should_enable_fused(1.05, 1.00001)
    assert not policy.should_enable_fused(1.05, 1)
    assert not policy.should_enable_fused(1.04, 1.01)
    for target in ("linux_aarch64", "macos_arm64"):
        for n, star, ok in [(159, 1, False), (160, 1, True), (160, 161, False), (999, None, False)]:
            assert policy.should_enable_sparse(target=target, expected_reuse=n,
                                               n_star_vs_best_aot=star) is ok
    for dense, packed, ok in [(739, 31, False), (100, 701, False), (700, 690, True), (99, None, False)]:
        assert policy.should_enable_sparse(target="linux_x86_64", expected_reuse=700,
                                           n_star_vs_dense=dense, n_star_vs_packed=packed) is ok
