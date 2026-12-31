"""Cross-backend decoder contracts, exercised without device libraries."""
from dataclasses import asdict, replace
import math
import subprocess
import sys

import numpy as np
import pytest

from selkie import models
from selkie.backends.cuda_cute import glue_kernels as cuda, stage_open
from selkie.backends.metal4 import compile_model_metal4
from selkie.backends.metal4.glue_kernels import build_post_qkv_glue
from selkie.codegen import emit_program
from selkie.ir import AccessMode
from selkie.lower.execution_plan import BarrierKind, verify_execution_plan
from selkie.lower.glue import (
    PendingKVBinding, PostQKVGlue, build_glue_plan, lower_post_qkv_glue,
)
from selkie.lower.subgraph_ir import make_numcheck_cases
from selkie.models.llama import decoder_fixture, rope_spec_for_model
from selkie.numeric import bf16_fence_np
from selkie.numpy_ref import _commit, _position, eval_op
from selkie.ops import OpKind, rope_spec_from_node
from selkie.rope import RoPESpec, apply_rope_reference, compute_inv_freq_f32
from .test_models_m2 import _fixture
from .test_qwen4_direct_m4 import _HostOracle
from .test_w45_cuda_hip_glue import _checkpoint, _decode
from .test_w45_rope_and_glue import _pallas


BACKENDS = ("msl", "cuda", "hip", "pallas")


@pytest.mark.parametrize("layout", ("neox", "interleaved"))
@pytest.mark.parametrize("r", (64, 128))
def test_rotary_pipeline(layout, r):
    spec = cuda.validate_cuda_rope_config(
        dict(num_attention_heads=6, num_key_value_heads=2, head_dim=128, rotary_dim=r,
             rope_layout=layout, rope_theta=500000), allow_interleaved=True, allow_partial=True)
    site = PostQKVGlue(3, 6, 2, spec, tree_verify=True)
    program = lower_post_qkv_glue(site)
    case, = make_numcheck_cases(program)
    data, _ = case.make_inputs(45, case.default_shape, ())
    data["position"][:] = [7, 8, 8]
    expected = {"pending_v": data["v_in"]}
    for key, src in (("q_out", "q_in"), ("pending_k", "k_in")):
        x = data[src]
        flat = x.reshape(1, 3, -1)
        y = _position([flat, 7, [-1, 0, 0], 3], (), dict(
            mode="rope", head_dim=128, rotary_dim=r, rope_layout=layout, theta=spec.theta))
        np.testing.assert_array_equal(y, apply_rope_reference(flat, data["position"], spec))
        expected[key] = bf16_fence_np(y.reshape(x.shape))
        np.testing.assert_array_equal(expected[key][..., r:], x[..., r:])
    for result in (case.make_reference()(data), case.make_candidate()(data), _pallas(program, data)):
        for key, rows in expected.items():
            np.testing.assert_array_equal(result[key], rows)

    for target in BACKENDS[:-1]:
        kernel = emit_program(program, target)
        assert kernel.stages[0].grid_dims == (3, 3, 1)
        assert f"if (j < {r})" in kernel.source
        assert (f"j + {r//2}" if layout == "neox" else "j ^ 1") in kernel.source
    metal = build_post_qkv_glue(site)
    assert metal.grid == site.grid and "head>=H+2*KV" in metal.source
    assert ("p+R/2" if layout == "neox" else "i=2*p") in metal.source
    assert spec.digest() in metal.source and "if (p<R/2)" in metal.source
    _, source = cuda.emit_post_qkv_glue_cuda(spec, h_q=6, h_kv=2, include_rope_spec=True)
    assert f"post_qkv<128,{r},{int(layout == 'interleaved')},6,2>" in source
    assert "LAYOUT ? 1 : R/2" in source and "if (j>=R/2)" in source
    assert "cache_slot[row]<0 || cache_slot[row]>=cap" in source
    if layout == "neox":
        calls, (record,) = _decode(rotary_dim=r)
        assert record["digest"] == spec.digest() and calls[0][2][2:4] == [128, r]
    else:
        with pytest.raises(ValueError):
            _decode(rope_pairing=layout)
    if r != 128 or layout != "neox":
        with pytest.raises(ValueError):
            _checkpoint(rotary_dim=r, rope_layout=layout)


def test_spec_and_kernel_identity():
    model = models.llama3_8b(layers=1)
    s = rope_spec_for_model(model)
    assert s == RoPESpec(**asdict(s)) == rope_spec_from_node(
        next(n for n in model.ops if n.op is OpKind.PositionalEncode), default_layout="neox")
    near = replace(s, theta=math.nextafter(s.theta, math.inf))
    np.testing.assert_array_equal(compute_inv_freq_f32(s), compute_inv_freq_f32(near))
    specs = [s, near, replace(s, head_dim=256), replace(s, rotary_dim=64),
             replace(s, layout="interleaved"), replace(s, frequency_version=2),
             replace(s, attention_factor=1.1), replace(s, truncate=False),
             replace(s, schedule_params=(4., 1., 4., 8192.)),
             replace(s, trig_mode="step_f32_table")]
    specs.extend(replace(s, schedule_kind="mrope", schedule_params=(), mrope_sections=sections)
                 for sections in ((16, 48), (32, 32)))
    assert len({v.digest() for v in specs}) == len(specs)
    sites = [PostQKVGlue(1, 2, 1, v, qk_norm=True) for v in specs]
    assert build_post_qkv_glue(sites[0]).source != build_post_qkv_glue(sites[1]).source
    for site in sites[-3:]:
        with pytest.raises(ValueError):
            build_post_qkv_glue(site)
        with pytest.raises(ValueError):
            cuda.emit_rope_spec_cuda(site.rope_spec)
    sites.extend((replace(sites[0], eps=1e-5), replace(sites[0], kv_codec="fp8"),
                  replace(sites[0], q_scale=.5), replace(sites[0], h_q=4)))
    keys = {emit_program(lower_post_qkv_glue(site), target).cache_key
            for site in sites for target in BACKENDS}
    assert len(keys) == len(sites) * len(BACKENDS)


@pytest.mark.parametrize("r", (0, 1, 63, 130))
def test_invalid_rotary_width(r):
    with pytest.raises(ValueError):
        _position([np.ones((1, 1, 128)), 0], (), dict(mode="rope", head_dim=128, rotary_dim=r))
    with pytest.raises(ValueError):
        _decode(rotary_dim=r)
    with pytest.raises(ValueError):
        cuda.validate_cuda_rope_config(dict(num_attention_heads=1, head_dim=128, rotary_dim=r),
                                       allow_partial=True)


def test_legacy_position_omission_is_distinct_from_zero_width():
    op = next(n for n in decoder_fixture(layers=1, width=64, max_verify_m=1).ops
              if n.op is OpKind.PositionalEncode)
    inputs = {op.inputs[0]: np.arange(64, dtype="f").reshape(1, 1, 64),
              "position": 3, "ancestors": [-1], "active_M": 1}
    legacy = replace(op, attrs=tuple((k, v) for k, v in op.attrs if k not in ("head_dim", "rotary_dim")))
    key = op.outputs[0].name
    np.testing.assert_array_equal(eval_op(legacy, inputs)[key], eval_op(op, inputs)[key])
    with pytest.raises(ValueError):
        eval_op(replace(op, attrs=tuple(dict(op.attrs, head_dim=0, rotary_dim=0).items())), inputs)


def test_native_guards_and_aliases():
    for fields in (dict(mrope_sections=(32, 32)), dict(schedule_kind="yarn")):
        with pytest.raises(ValueError):
            cuda.validate_cuda_rope_config(dict(num_attention_heads=1, head_dim=128,
                                                rope_parameters=fields))
        with pytest.raises(ValueError):
            _checkpoint(rope_parameters=fields)
    for fields in (dict(head_dim=100, rotary_dim=100), dict(attention_factor=2.),
                   dict(rope_traditional=True)):
        with pytest.raises(ValueError):
            _decode(**fields)
    for alias in ("q_out", "v_in", "q_gamma"):
        site = PostQKVGlue(1, 2, 1, RoPESpec("neox", 64, 32), qk_norm=True,
                           binding=PendingKVBinding(alias, "pending_v"))
        with pytest.raises(ValueError, match="distinct"):
            build_post_qkv_glue(site)
    plan = build_glue_plan(decoder_fixture(layers=1), binding=PendingKVBinding("k", "v"))
    assert any("SSA publication" in r.reason for r in plan.rejections)
    for eps in (True, 0., math.nan):
        with pytest.raises(ValueError):
            PostQKVGlue(1, 2, 1, RoPESpec("neox", 64, 32), qk_norm=True, eps=eps)


@pytest.mark.parametrize("change", (dict(shape=(4096,)), dict(codec="f32")))
def test_unrepresentable_gamma_keeps_standalone_norm(change):
    model = models.qwen3_30b_a3b(layers=1)
    packs = tuple(replace(p, weights=tuple(replace(w, **change) if w.name == "l0.q_norm.weight"
                                           else w for w in p.weights)) for p in model.weight_packs)
    plan = build_glue_plan(replace(model, weight_packs=packs))
    assert "l0.q_norm" in plan.partition.tier2_ops
    assert all(not s.candidate.gamma_folding[0] for s in plan.selections)


def test_strided_projection_cannot_use_a_dense_head_kernel():
    model = decoder_fixture(layers=1)
    visit, = model.visits
    ops = list(visit.ops)
    i = next(i for i, op in enumerate(ops) if op.op_id == "l0.q_proj")
    out, = ops[i].outputs
    padded = replace(out, strides=tuple(2*s for s in out.strides))
    ops[i] = replace(ops[i], outputs=(padded,))
    plan = build_glue_plan(replace(model, visits=(replace(visit, ops=tuple(ops)),)))
    assert "l0.pending_k" in plan.partition.tier2_ops
    assert any("dense row-major" in r.reason for r in plan.rejections)


@pytest.mark.parametrize("builder,cut,epochs", ((models.llama3_8b, 128, 263),
                                                 (models.qwen3_30b_a3b, 288, 487)))
def test_real_tapes_and_pending_ownership(builder, cut, epochs):
    model = builder()
    old = compile_model_metal4(model, buckets=(1,), enable_glue=False).execution_plan
    bundle = compile_model_metal4(model, buckets=(1, 4, 8), schedule_dag_opt=True)
    scheduled = bundle.execution_plan
    assert sum(len(e.ops) for e in old.epochs) - sum(len(e.ops) for e in scheduled.epochs) == cut
    assert len(scheduled.epochs) == epochs
    assert sum(e.pre_barrier is BarrierKind.DEVICE_RAW for e in scheduled.epochs) == epochs - 1
    journals = {bundle.slot_ids[v] for b in model.commit_bindings for v in b.values}
    caches = {bundle.logical_slot_map[b.slot][0] for b in model.commit_bindings}
    assert journals.isdisjoint(caches) and len(journals) == 2 * len(model.visits)
    for kind, plans in bundle.named_plans.items():
        for plan in plans:
            verify_execution_plan(plan, cache_line_bytes=bundle.cache_line_bytes)
            assert journals <= set(plan.wipe_slots)
            produced, consumed, committed = {}, set(), set()
            validated = None
            for i, epoch in enumerate(plan.epochs):
                for op in epoch.ops:
                    reads = {b.slot_id for b in op.bindings if b.access is AccessMode.READ}
                    writes = {b.slot_id for b in op.bindings if b.access is AccessMode.WRITE}
                    if op.op_id.startswith(("q4_validate_commit_", "q4_accept_resolve_")):
                        validated = i
                    if writes & journals:
                        assert op.op_id.startswith("post_qkv_glue_")
                        pair = writes & journals
                        assert len(pair) == 2 and pair.isdisjoint(produced)
                        produced.update(dict.fromkeys(pair, i))
                    if op.op_id.startswith("selkie_gqa_"):
                        pair = reads & journals
                        assert len(pair) == 2 and all(produced[k] < i for k in pair)
                        assert epoch.pre_barrier is BarrierKind.DEVICE_RAW
                        consumed.update(pair)
                    if writes & caches:
                        assert op.op_id.startswith("commit_kv_linear_")
                        assert validated is not None and validated < i
                        committed.update(reads & journals)
            assert produced.keys() == consumed == (set() if kind == "target_commit" else journals)
            assert committed == (set() if kind == "target_verify" else journals)


def test_verify_abort_commit_and_fault(monkeypatch):
    model = decoder_fixture(layers=1, max_len=16)
    ext = _HostOracle()
    bundle = compile_model_metal4(model, weights=_fixture(model), ext=ext)
    with bundle.open_episode() as ep:
        ep.verify_candidates([1, 2, 3], parents=(-1, 0, 0))
        assert ep.pos == 0 and ep.pending.row_pos[:3] == (0, 1, 1)
        with pytest.raises(ValueError, match="connected"):
            ep.commit_candidates([0, 1, 2])
        assert ext.submissions == [("target_verify", 4)]
        assert ep.commit_candidates(()) == ep.pos == 0 and ep.pending is None
        with pytest.raises(RuntimeError, match="No pending"):
            ep.commit_candidates([0])
        ep.verify_candidates([1, 2, 3], parents=(-1, 0, 0))
        assert ep.commit_candidates([0, 2]) == ep.pos == 2
        ep.verify_candidates(range(5))
        assert ep.pending.bucket_M == 8

        def fail(_):
            raise RuntimeError("commit readback failed")

        monkeypatch.setattr(ext, "read_output", fail)
        with pytest.raises(RuntimeError, match="readback"):
            ep.commit_candidates([0])
        assert ep.closed and ep.pending is ep.prepared is None
        assert ep.wipe_receipt.verified_zero and ep.wipe_receipt.wiped_slots == bundle.execution_plan.wipe_slots


def test_invalid_late_journal_leaves_prefix_unchanged():
    model = decoder_fixture(layers=2, max_len=8)
    slots = {s.name: s for s in model.state_slots}
    state = {k: np.full(s.shape, -1, "f") for k, s in slots.items()}
    rows = [np.repeat(np.arange(3, dtype="f")[None, :, None] + 3*i, 64, axis=2) for i in range(4)]
    args = [np.array([[3, 4, 5]]), np.array([[1, 2, 3]]), [-1, 0, 0], 3, 1]
    with pytest.raises(ValueError, match="unsafe dtype"):
        _commit([*args, *rows[:-1], rows[-1].astype("d")], tuple(slots), state, slots, dict(max_M=3))
    assert all(np.all(x == -1) for x in state.values())
    _commit([*args, *rows], tuple(slots), state, slots, dict(max_M=3))
    for i, cache in enumerate(state.values()):
        assert np.all(cache[:, :, :1] == -1) and np.all(cache[:, :, 3:] == -1)
        for stream in (0, 1):
            np.testing.assert_array_equal(cache[:, stream, 1:3, 0], rows[2*i + stream][:, [0, 2]])


def test_cuda_stage_without_historical_rope(tmp_path):
    layout = {"selkie/algebra/layout.py", "selkie/algebra/ring.py"}
    base = stage_open.manifest(numcheck=False, base_leaves=layout)
    assert layout <= base.keys() and "selkie/rope.py" not in base
    receipt, _ = stage_open.build(tmp_path)
    assert all(not section["hits"] for section in receipt.values())
    subprocess.run([sys.executable, "-E", "-B", "-c", """
import sys
from selkie.backends.cuda_cute import open_decode
from selkie.models.llama import llama3_8b, rope_spec_for_model
assert rope_spec_for_model(llama3_8b(layers=1)).digest()
assert 'torch' not in sys.modules
"""], cwd=tmp_path, check=True)


def test_fresh_process_no_accelerator_imports():
    subprocess.run([sys.executable, "-E", "-B", "-c", """
import sys
blocked = {"torch", "jax", "jaxlib", "mlx", "cuda", "cupy", "triton", "hip", "Metal", "pycuda"}
class Sentinel:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Sentinel())
from selkie import models
from selkie.backends.cuda_cute.glue_kernels import emit_rope_spec_cuda
from selkie.backends.metal4 import compile_model_metal4
from selkie.backends.rocm_hip import live_cert, serve_adapter
from selkie.backends.rocm_hip.real_model import MODELS
from selkie.lower.auto_fuse import run_auto_fusion_pipeline
from selkie.lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan
from selkie.models.qwen3 import rope_spec_for_model
from selkie.target import TPU_HARDWARE_PROFILES
model = models.qwen3_30b_a3b(layers=1)
for target in ("msl", "cuda", "hip", "pallas"):
    result = run_auto_fusion_pipeline(model, backend=target)
    assert len(result.emitted_kernels) == 3 and result.glue_plan.islands
assert compile_model_metal4(model, buckets=(1,)).execution_plan
assert emit_rope_spec_cuda(rope_spec_for_model(model))[1]
assert serve_adapter._validate_hip_rope({}, next(iter(MODELS.values())))
profile = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
verify_tpu_execution_plan(lower_tpu_execution_plan(model, profile, glue=True), profile)
assert blocked.isdisjoint(sys.modules)
"""], check=True)
