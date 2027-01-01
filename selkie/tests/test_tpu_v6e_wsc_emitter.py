"""CPU coverage for blocked row kernels and workload-held-out calibration."""
from dataclasses import replace
import json

import numpy as np
import pytest

from selkie.backends.tpu_pallas import xprof_calibrate as calib
from selkie.backends.tpu_pallas.emit import emit_pallas_subgraph, rms_rope_swiglu_quant_program
from selkie.codegen import emit_pallas, schedule_program
from selkie.codegen.common import PALLAS_TPU_V5E, PALLAS_TPU_V6E
from selkie.lower.subgraph_ir import (
    Elementwise, Load, QuantDequant, Store, SubgraphProgram, Tensor, eval_subgraph_fp64,
)
from selkie.tests.test_w35_subgraph_codegen import MockPallas, router


@pytest.mark.parametrize("target,width,rows", [
    (PALLAS_TPU_V5E, 2048, 64), (PALLAS_TPU_V5E, 4096, 32),
    (PALLAS_TPU_V6E, 2048, 128), (PALLAS_TPU_V6E, 4096, 128),
])
def test_auto_blocks(target, width, rows):
    program = rms_rope_swiglu_quant_program(512, width)
    obj = emit_pallas_subgraph(program, target)
    assert obj.metadata["block_m"] == rows
    assert obj.metadata["grid"] == (512 // rows,)
    assert obj.metadata["tile"] == (8, 128)
    assert obj.metadata["aligned_fast"]
    assert 2 * obj.vmem_bytes <= target.vmem_limit_bytes
    assert obj.cache_key == emit_pallas(program, target, block_m=rows).cache_key


def test_block_limits_and_stable_ranks():
    program = rms_rope_swiglu_quant_program(512, 2048)
    plans = [schedule_program(program, "v6e", block_m=n) for n in (8, 16, 32, 64, 128, 256)]
    assert len({p.cache_key for p in plans}) == len(plans)
    for plan, n in zip(plans, (8, 16, 32, 64, 128, 256)):
        obj = emit_pallas_subgraph(program, block_m=n)
        assert plan.block_m == obj.metadata["block_m"] == n
        assert obj.metadata["grid"] == (512 // n,)
        assert obj.metadata["block_shapes"]["packed"] == (n, 2048)
        assert plan.vmem_bytes == obj.vmem_bytes
    tight = replace(PALLAS_TPU_V6E, vmem_limit_bytes=plans[0].vmem_bytes+1)
    assert emit_pallas(program, tight).metadata["block_m"] == 8
    with pytest.raises(ValueError, match="VMEM"):
        emit_pallas(program, replace(tight, vmem_limit_bytes=plans[0].vmem_bytes-1))
    with pytest.raises(ValueError, match="VMEM"):
        emit_pallas(program, PALLAS_TPU_V5E, block_m=128)
    with pytest.raises(ValueError, match="block_m"):
        emit_pallas(program, block_m=24)
    runs = emit_pallas_subgraph(router(37, corrected=True), block_m=16)
    assert runs.metadata["block_m"] == runs.metadata["padded_m"] == 40
    assert runs.metadata["grid"] == (1,)
    assert emit_pallas(rms_rope_swiglu_quant_program(21, 256)).metadata["block_m"] == 16


def _case(m, d):
    rng = np.random.default_rng(101)
    data = {name: rng.normal(size=shape).astype("f") for name, shape in
            dict(x=(m, d), gain=(d,), up=(m, d), cos=(m, d//2), sin=(m, d//2)).items()}
    data["x"][0] = 0
    program = rms_rope_swiglu_quant_program(m, d)
    obj = emit_pallas_subgraph(program, block_m=16)
    scope = {}
    exec(obj.source, scope)
    return program, data, obj, scope[obj.entry_points[0]]


def test_flattened_store_across_blocks():
    program = SubgraphProgram(name="flatten_rows", dims=dict(m=32, h=2, d=128, k=256), ops=(
        Load("v", Tensor("x", "mhd")), Store(Tensor("y", "mk"), "v", flatten=True)))
    data = {"x": np.arange(32*256, dtype="f").reshape(32, 2, 128)}
    obj = emit_pallas_subgraph(program, block_m=16)
    scope = {}
    exec(obj.source, scope)
    for active in (None, 21):
        result = scope[obj.entry_points[0]](data, active_m=active, pl=MockPallas, jnp=np)
        np.testing.assert_array_equal(result["y"], eval_subgraph_fp64(program, data, active_m=active)["y"])


def _check(actual, expected):
    np.testing.assert_array_equal(actual["packed"], expected["packed"])
    scales = np.asarray(actual["scales"])
    assert np.isfinite(scales).all()
    assert np.max(abs(scales - expected["scales"])) <= 1e-6
    x = np.asarray(actual["packed"]) * scales[:, None]
    y = expected["packed"] * expected["scales"][:, None]
    assert np.linalg.norm(x-y) <= 1e-4 * max(np.linalg.norm(y), 1e-12)


@pytest.mark.parametrize("m,d,active", [(32, 256, None), (32, 256, 19), (32, 256, 0),
                                         (35, 256, None), (35, 256, 24), (32, 258, None)])
def test_mock_transfers(monkeypatch, m, d, active):
    program, data, obj, fn = _case(m, d)
    ref = eval_subgraph_fp64(program, data, active_m=active)
    assert obj.metadata["aligned_fast"] == (m == 32 and d == 256)
    inputs, pads, masks = [], [], []
    pad, where = np.pad, np.where

    class Inspect(MockPallas):
        @staticmethod
        def pallas_call(kernel, **kwargs):
            inputs.extend(kwargs["in_specs"])
            return MockPallas.pallas_call(kernel, **kwargs)

    def track_pad(x, *args, **kwargs):
        pads.append(x.shape)
        return pad(x, *args, **kwargs)

    def track_where(cond, *args):
        if cond.dtype == bool and cond.ndim == 2 and cond.shape[1] == 1:
            masks.append(cond.shape)
        return where(cond, *args)

    with monkeypatch.context() as patch:
        patch.setattr(np, "pad", track_pad)
        patch.setattr(np, "where", track_where)
        actual = fn(data, active_m=active, pl=Inspect, jnp=np)
    _check(actual, ref)
    blocks = obj.metadata["grid"][0]
    if obj.metadata["aligned_fast"] and active is None:
        assert len(inputs) == len(data)
        assert pads == [(16, 1)] * blocks  # only the scalar scale store
        assert len(masks) == blocks  # zero-scale guard
    else:
        assert len(inputs) == len(data) + 1
        assert len(masks) > blocks


def _assert_mosaic(jax, fn, data, *, mxu, masked):
    from jax import export

    graph = jax.make_jaxpr(fn)(data).jaxpr
    call, = [eq for eq in graph.eqns if eq.primitive.name == "pallas_call"]
    kernel = call.params["jaxpr"]
    assert not kernel.constvars and len(call.invars) == len(data) + int(masked)
    assert sum(eq.primitive.name == "dot_general" for eq in kernel.eqns) == (9 if mxu else 0)
    if mxu:
        # A trailing pair dimension expands to a whole vector lane tile.
        assert all(v.aval.shape[-1:] != (2,) for eq in kernel.eqns for v in eq.outvars)
    module = export.export(jax.jit(fn), platforms=("tpu",))(data).mlir_module()
    assert "@tpu_custom_call" in module


@pytest.mark.parametrize("m,d,active", [(32, 256, None), (32, 256, 17), (35, 256, None),
                                        (32, 128, None)])
def test_interpreter_and_mosaic(m, d, active):
    jax = pytest.importorskip("jax")
    program, data, obj, fn = _case(m, d)
    _check(fn(data, active_m=active, interpret=True),
           eval_subgraph_fp64(program, data, active_m=active))
    _assert_mosaic(jax, lambda values: fn(values, active_m=active), data, mxu=d == 256,
                   masked=active is not None or not obj.metadata["aligned_fast"])


def test_partial_rotation_with_broadcast_angles():
    jax = pytest.importorskip("jax")
    program = SubgraphProgram(name="partial_rotation", dims=dict(m=32, h=3, d=384, p=128), ops=(
        Load("x", Tensor("x", "mhd")), Load("cos", Tensor("cos", "mp")),
        Load("sin", Tensor("sin", "p")),
        Elementwise("rot", "rope", ("x", "cos", "sin"), width=256),
        Store(Tensor("y", "mhd"), "rot")))
    rng = np.random.default_rng(203)
    data = {key: rng.normal(size=shape).astype("f") for key, shape in
            dict(x=(32, 3, 384), cos=(32, 128), sin=(128,)).items()}
    expected = eval_subgraph_fp64(program, data)["y"]
    obj = emit_pallas_subgraph(program, block_m=16)
    scope = {}
    exec(obj.source, scope)
    fn = scope[obj.entry_points[0]]
    for result in (fn(data, pl=MockPallas, jnp=np), fn(data, interpret=True)):
        np.testing.assert_allclose(result["y"], expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(result["y"][..., 256:], data["x"][..., 256:])
    _assert_mosaic(jax, fn, data, mxu=True, masked=False)


def test_int8_division_at_half_scale():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    program = SubgraphProgram(name="round_row", dims=dict(m=8, d=128), ops=(
        Load("x", Tensor("x", "md")), QuantDequant("q", "x", "i8", "scale"),
        Store(Tensor("packed", "md", "i8"), "q"), Store(Tensor("scales", "m"), "scale")))
    data = {"x": np.zeros((8, 128), dtype="f")}
    # 45.5 / 7 is exactly 6.5, while multiplying by the FP32 reciprocal rounds up.
    data["x"][0, :3] = [7*127, 45.5, -45.5]
    obj = emit_pallas_subgraph(program)
    assert "rope_mxu128" not in obj.source
    scope = {}
    exec(obj.source, scope)
    fn = scope[obj.entry_points[0]]
    _check(fn(data, pl=MockPallas, jnp=np), eval_subgraph_fp64(program, data))

    # CPU XLA may strength-reduce broadcast division to a reciprocal.
    # Compare with the same backend and check division before optimization.
    @jax.jit
    def reference(x):
        scale = jnp.max(jnp.abs(x), axis=-1) / 127
        codes = jnp.rint(x / jnp.where(scale == 0, 1, scale)[:, None])
        return dict(packed=codes.astype(jnp.int8), scales=scale)

    graph = jax.make_jaxpr(fn)(data).jaxpr
    call, = [eq for eq in graph.eqns if eq.primitive.name == "pallas_call"]
    assert any(eq.primitive.name == "div" and eq.invars[0].aval.shape == (8, 128)
               for eq in call.params["jaxpr"].eqns)
    _check(fn(data, interpret=True), reference(data["x"]))


def test_family_split_and_legacy_predictions():
    rows = []
    for op in ("prefill", "backward", "decode", "verify", "commit", "tree"):
        group = f"gdn_{op}_b1"
        family = "gdn_prefill" if op in ("prefill", "backward") else "gdn_decode"
        assert calib.canonical_family("gdn", group) == family
        for other in ("gdn_decode", "gdn_prefill", "other"):
            assert calib.canonical_family(other, group) == other
        rows.append(dict(family="gdn", group_id=group, variant="base",
                         dev_ms=.5 if family == "gdn_prefill" else .1, bytes_accessed=1e6, flops=1e7))
    split = [dict(r, family=calib.canonical_family("gdn", r["group_id"])) for r in rows]
    report = calib.fit_and_evaluate_logo_cv(rows)
    assert report == calib.fit_and_evaluate_logo_cv(split)
    assert set(report["families"]) == {"gdn_prefill", "gdn_decode"}
    for a, b in zip(rows, split):
        assert a["family"] == "gdn"
        assert calib.predict_us(a, report) == calib.predict_us(b, report)
    json.dumps(report, allow_nan=False)


def test_variant_bandwidth_and_held_out_group():
    rows = [dict(family="transfer", group_id=str(size), variant=name,
                 bytes_accessed=size*ratio, flops=0, dev_ms=(40+size*ratio/(bw*1000))/1000)
            for size in (2e6, 16e6, 32e6, 268e6)
            for name, ratio, bw in (("compressed", .5, 300), ("plain", 1., 1000))]
    report = calib.fit_and_evaluate_logo_cv(rows)
    assert report["logo_regret"] == 0 and report["cv_mape"] < .10
    assert report["baseline_logo_regret"] > 0
    family = report["families"]["transfer"]
    factors = family["variant_work_factors"]
    assert factors["compressed"] / factors["plain"] == pytest.approx(1000/300, rel=.1)
    key = rows[-1]["group_id"]
    for r in rows[-2:]:
        r.update(dev_ms=123., sustained_dram_bw_gbs=42., weighted_tensor_unit_pct=1.)
    perturbed = calib.fit_and_evaluate_logo_cv(rows)
    assert report["folds"][key] == perturbed["folds"][key]
    assert report["cv_us"][-2:] == perturbed["cv_us"][-2:]
    assert report["families"] != perturbed["families"]
    json.dumps(report, allow_nan=False)
