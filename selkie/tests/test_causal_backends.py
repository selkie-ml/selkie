"""Portable tests for the execution tape, conditional copies and live probe ABI."""
from dataclasses import replace
import os
import platform
from unittest.mock import Mock

import pytest

from selkie.algebra.timeline import lift_execution_plan
from selkie.algebra.verify import verify_formal_ir
from selkie.backends.base import CompiledBuckets
from selkie.backends.cuda_cute.causal_slice_lower import lower_cuda_work_window
from selkie.backends.metal4.causal_slice_lower import (
    _certification_pairs, _projection_case, certify_metal4_causal_slice, lower_metal4_causal_slice,
    _projection_evidence, lower_metal4_work_window,
)
from selkie.backends.metal4.runner import Metal4EpisodeSession, plan_to_ext_specs
from selkie.backends.tpu_pallas.causal_slice_lower import lower_pallas_work_window
from selkie.dsl import ObservableContract, WorkWindow
from selkie.ir import AccessMode
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.lower.execution_plan import (
    BarrierKind, BufferSlot, CopyNode, EpochStep, FillNode, KernelArtifactRef,
    LaunchNode, StorageClass, apply_causal_slice_to_plan, build_execution_plan,
)
from selkie.tests.test_formal_ir_algebra import _opaque_fabrics


@pytest.mark.parametrize("arch, copy_kind", [
    ("sm75", "checked_zero_fill"), ("sm80", "cp_async_zero_fill"),
    ("sm89", "cp_async_zero_fill"), ("sm90", "tma_zero_fill"), ("sm100", "tma_zero_fill"),
])
def test_cuda_windows(arch, copy_kind):
    w = WorkWindow("p", 17, 21, 15 << 17, expert_mask=2)
    c = lower_cuda_work_window(w, arch=arch, bucket_m=64, row_bytes=128, base_ptr=4096)
    assert (c.copy_kind, c.base_ptr, c.bucket_m) == (copy_kind, 4096, 64)
    assert c.tensor_map_range == ((17, 4) if arch in ("sm90", "sm100") else None)
    assert c.clipped_copy(16) == c.clipped_copy(21) == (0, 0)
    assert c.clipped_copy(17) == (17*128, 128)
    assert not c.issue_group(1, 0) and not c.issue_group(0, 1) and c.issue_group(1, 2)
    hole = lower_cuda_work_window(replace(w, mask=9 << 17), arch=arch, bucket_m=64,
                                  row_bytes=128, base_ptr=c.base_ptr)
    assert hole.tensor_map_range is None and hole.clipped_copy(18) == (0, 0)


@pytest.mark.parametrize("arch", ("v5e", "v6e"))
def test_pallas_static_grid(arch):
    def lower(mask):
        w = WorkWindow("block", 63, 300, mask)
        return lower_pallas_work_window(w, arch=arch, bucket_m=384, experts=128,
                                        expert_mask=1 << 127)
    a, b = lower((1 << 63) | (1 << 299)), lower(0)
    assert a.grid == b.grid == (3, 128) and a.compile_key == b.compile_key
    assert a.scalar_operand().shape == b.scalar_operand().shape
    assert a.row_active(a.metadata, 63) and not a.row_active(a.metadata, 64)
    assert not a.row_active(b.metadata, 63)
    assert a.metadata[:2] == (0, 3)
    assert [a.issue_dma(i, 127) for i in range(3)] == [True, False, True]
    assert not a.issue_dma(0, 126) and not b.issue_dma(0, 127)


def test_metal_holey_ranges():
    w = WorkWindow("p", 1, 7, 0b1100110, 100)
    dispatches = lower_metal4_work_window(w, col_off=64, col_w=129)
    assert [(d.window.lo, d.window.hi) for d in dispatches] == [(1, 3), (5, 7)]
    assert dispatches[0].grid == (3, 2, 1)
    assert dispatches[0].panel_offsets(128) == (8192, 256)
    assert dispatches[0].panel_ranges(128) == dispatches[1].panel_ranges(128) == (
        (8192, 192 * 128), (256, 129 * 4))
    assert lower_metal4_work_window(replace(w, mask=0)) == ()


def test_metal_probe_abi():
    cases = {}
    for case, dense, sliced in _certification_pairs():
        for plan in (dense, sliced):
            kernels, buckets = plan_to_ext_specs((plan,))
            assert kernels and len(kernels) == len(buckets[plan.bucket_m]["epochs"])
            assert all(k["source"].lstrip().startswith("#include <metal_stdlib>") for k in kernels.values())
            if case == "production_projection":
                assert all(n.work_window.mask for n in lift_execution_plan(plan).nodes if not n.is_fence)
            assert plan.wipe_slots == tuple(s.slot_id for s in plan.slots if s.wipe_on_exit)
        assert sum(s.nbytes for s in sliced.slots) < sum(s.nbytes for s in dense.slots)
        cases[case] = sliced
    grids = [e.ops[0].grid[1] for e in cases["prefill"].epochs]
    assert grids == [7, 2048, 7, 7, 4, 1]
    panels = [e.ops[0].bindings for e in cases["prefill"].epochs[:3]]
    for arg, start, end in ((1, 0, 8640 * 2304), (2, 8640 * 2304, 8640 * 2304 + 8600 * 4)):
        for bindings in panels:
            view = bindings[arg]
            assert view.byte_offset == start and view.nbytes > 0
            start += view.nbytes
        assert start == end
    assert cases["suffix_kv"].slots[2].nbytes == 16 * 152 * 2048
    assert len(cases["single_shot"].epochs) == 2
    if platform.system() != "Darwin":
        with pytest.raises(RuntimeError, match="Apple Silicon"):
            certify_metal4_causal_slice()


def test_metal_projection_materializes_last_row_and_predicates_partial_tile():
    dense, sliced = _projection_case()
    emitted = lower_metal4_causal_slice(sliced, dense)
    kernels, buckets = plan_to_ext_specs((emitted.tape,))
    original, full = plan_to_ext_specs((dense,))
    assert kernels == original
    source = next(iter(kernels.values()))["source"]
    assert "kernel void selkie_linear" in source and "j>=16400u" in source
    launch = buckets[8]["epochs"][0]["ops"][0]
    before = full[8]["epochs"][0]["ops"][0]
    assert buckets[8]["fixed_rows"] and launch["grid_policy"] == "fixed"
    assert before["grid"] == (257, 8, 1)
    assert launch["grid"] == emitted.dispatches[0].grid == (257, 1, 1)
    assert before["bindings"][0]["byte_offset"] == 0
    assert launch["bindings"][0]["byte_offset"] == 7 * 512 * 4
    assert launch["bindings"][1:] == before["bindings"][1:]
    assert buckets[8]["slots"][dense.out_slot]["nbytes"] == 16400 * 4
    assert full[8]["slots"][dense.out_slot]["nbytes"] == 8 * 16400 * 4
    assert emitted.tape.wipe_slots == dense.wipe_slots
    assert _projection_evidence(dense, emitted.tape)["input_byte_offset"] == 14336
    with pytest.raises(ValueError, match="narrow rows"):
        _projection_evidence(dense, dense)


def test_metal_interior_rows_and_live_diagnostics():
    import numpy as np
    from selkie.backends.metal4.causal_slice_lower import _check_outputs

    dense, tail = _projection_case()
    contract = replace(tail.contract, values=(("y", 0b11100),))
    sliced = specialize_causal_slice(dense.physical.model, contract)
    compact = lower_metal4_causal_slice(sliced, dense).tape
    assert _projection_evidence(dense, compact)["sliced_grid"] == (257, 3, 1)
    left, right = Mock(), Mock()
    full = np.arange(dense.slots[dense.out_slot].nbytes // 4, dtype=np.float32).reshape(8, -1)
    left.read_slot_bytes.return_value = full.tobytes()
    actual = full[2:5].copy()
    right.read_slot_bytes.return_value = actual.tobytes()
    args = (np, "production_projection", (dense, compact), (left, right))
    assert _check_outputs(*args) == (0, 0)
    actual[0, 0] = np.nextafter(actual[0, 0], np.float32(np.inf))
    right.read_slot_bytes.return_value = actual.tobytes()
    with pytest.raises(ValueError, match="max_ulp=1, nonfinite=0"):
        _check_outputs(*args)
    full[0, 0] = np.nan
    left.read_slot_bytes.return_value = full.tobytes()
    with pytest.raises(ValueError, match="nonfinite=1"):
        _check_outputs(*args)


def test_metal_refuses_unmaterialized_windows_and_unsupported_fragmentation():
    from selkie.lower.execution_plan import compute_plan_digest

    dense, sliced = _projection_case()
    epoch, = dense.epochs
    tagged = replace(epoch.ops[0], work_window=sliced.windows[0])
    forged = replace(dense, epochs=(replace(epoch, ops=(tagged,)),))
    with pytest.raises(ValueError, match="unmaterialized"):
        plan_to_ext_specs((replace(forged, plan_digest=compute_plan_digest(forged)),))
    holes = replace(sliced.contract, values=(("y", 129),))
    scattered = specialize_causal_slice(dense.physical.model, holes)
    dispatches = lower_metal4_causal_slice(scattered).dispatches
    assert [d.window.lo for d in dispatches] == [0, 7]
    with pytest.raises(ValueError, match="contiguous"):
        lower_metal4_causal_slice(scattered, dense)


@pytest.mark.parametrize("grid", [(257, 1, 1), (257, 8, 1)])
def test_metal_rejects_rehashed_projection_without_window(grid):
    dense, sliced = _projection_case()
    plan = lower_metal4_causal_slice(sliced, dense).tape
    forged = _replace_last_launch(plan, work_window=None, grid=grid)
    assert forged.epochs[0].ops[0].bindings[0].byte_offset == 14336
    assert forged.slots[forged.out_slot].nbytes == 65600
    with pytest.raises(ValueError, match="missing Metal projection work window"):
        plan_to_ext_specs((forged,))
    with pytest.raises(ValueError, match="unsupported Metal work window"):
        plan_to_ext_specs((replace(forged, physical=None),))


def test_metal_rejects_rehashed_projection_with_short_output():
    dense, sliced = _projection_case()
    plan = lower_metal4_causal_slice(sliced, dense).tape
    # Both the slot and binding claim a smaller extent. The shader still
    # writes 16,400 columns, so generic binding bounds alone cannot suffice.
    slots = list(plan.slots)
    slots[plan.out_slot] = replace(slots[plan.out_slot], shape=(1, 16384), nbytes=65536)
    bindings = tuple(replace(b, nbytes=65536) if b.slot_id == plan.out_slot else b
                     for b in plan.epochs[0].ops[0].bindings)
    forged = _replace_last_launch(replace(plan, slots=tuple(slots)), bindings=bindings)
    with pytest.raises(ValueError, match="incomplete physical output"):
        plan_to_ext_specs((forged,))


def test_metal_rejects_rehashed_replacement_shader():
    from hashlib import sha256
    from selkie.lower.execution_plan import compute_plan_digest

    dense, sliced = _projection_case()
    plan = lower_metal4_causal_slice(sliced, dense).tape
    kernel, = plan.kernels
    source = kernel.msl_source.replace("uint r=tg.y", "uint r=1u+tg.y")
    assert source != kernel.msl_source
    digest = sha256((source + str(kernel.required_threads)).encode()).hexdigest()
    kernel = replace(kernel, kernel_id=kernel.entry_name + "_" + digest[:16],
                     source_key=digest, msl_source=source)
    epoch, = plan.epochs
    launch = replace(epoch.ops[0], kernel_id=kernel.kernel_id)
    forged = replace(plan, kernels=(kernel,), epochs=(replace(epoch, ops=(launch,)),))
    forged = replace(forged, plan_digest=compute_plan_digest(forged))
    with pytest.raises(ValueError, match="projection artifact"):
        plan_to_ext_specs((forged,))


@pytest.mark.parametrize("evidence", [{}, {"wiped_slots": (0,)}, {"wiped_slots": (0, 1, 1)}])
def test_metal_requires_native_wipe_slot_evidence(evidence):
    dense, _ = _projection_case()
    ext = Mock()
    ext.close_episode.return_value = evidence
    session = Metal4EpisodeSession(ext, object(), CompiledBuckets((dense,)))
    with pytest.raises(ValueError, match="wipe slot evidence"):
        session.close()
    assert session.closed and session.wipe_receipt is None


@pytest.mark.skipif(os.environ.get("SELKIE_LIVE_METAL4") != "1",
                    reason="opt in to Apple Silicon GPU execution")
def test_live_metal_causal_slice():
    results = certify_metal4_causal_slice(blocks=4)
    measurement = results["production_projection"]
    assert measurement["production"] and measurement["speedup"] > 1
    assert 0 < measurement["sliced_gpu_ms"] < measurement["dense_gpu_ms"]
    assert 0 < measurement["sliced_allocated_bytes"] < measurement["dense_allocated_bytes"]
    assert measurement["allocated_bytes_saved"] > 0
    for case, result in results.items():
        assert result["production"] == (case == "production_projection")
        assert result["nonfinite_scope"] == ("full_outputs" if result["production"] else "retained_ranges")
        assert result["allocation_scope"] == "owned_metal_buffers"
        assert result["max_ulp"] == result["nonfinite"] == result["verify_zero_u64"] == 0


def _pruning_case(read_dropped=False, n=0):
    """Two independent projections, only the final row of the second observed.

    The first projection owns the staging fills and copies. Surviving scratch
    copies access disjoint ranges and supersede the deleted writes.
    """
    from selkie.backends.metal4.causal_slice_lower import build_metal4_projection_plan
    from selkie.ir import ModelSpec, OpNode, TensorSpec, WeightPack, WeightSpec
    from selkie.lower.plan import lower
    from selkie.ops import OpKind

    attrs = (("bias", False), ("codec", "f32"), ("rot128", False),
             ("segments", (32,)), ("softcap", 0.))
    ops = tuple(OpNode(name, OpKind.Linear, ("x",), (TensorSpec(out, "f32", (1, 8, 32)),),
                       ("w",), attrs=attrs) for name, out in (("discard", "z"), ("project", "y")))
    pack = WeightPack(0, "head_embed", (WeightSpec("w", (32, 32), "f32"),))
    model = ModelSpec("pair", 32, 32, 1, 32, 8, (pack,), (), (), (), ops)
    c = ObservableContract("single_shot_eval_no_kv", 8, last=0, values=(("y", 128),),
                           finite_scope="declared")
    sliced = specialize_causal_slice(model, c)

    def emit(spec, window=None):
        target = spec if window is None else replace(spec, post_ops=spec.post_ops[-1:])
        physical = lower(target)
        base = build_metal4_projection_plan(replace(spec, post_ops=spec.post_ops[-1:]), window=window)
        project = base.epochs[0].ops[0]
        owner = WorkWindow("discard", 0, 8, 255)
        temp = len(base.slots)
        size = 128 * max(1, n)
        slots = (*base.slots, BufferSlot(temp, "scratch", StorageClass.SCRATCH_TEMP, 3 * size + 1024))
        validation = LaunchNode("validation", "k", (1, 1, 1), (32, 1, 1), 0, ())
        steps = []

        def add(op, barrier=BarrierKind.NONE):
            steps.append(EpochStep(len(steps), False, barrier, (), (op,)))

        add(validation)
        if window is None:
            for i in range(max(1, n)):
                add(FillNode(f"stage{i}", temp, 128 * i, 128, work_window=owner))
            for i in range(max(1, n)):
                add(CopyNode(f"copy{i}", temp, 128 * i, temp, size + 128 * i, 128, owner))
            bindings = tuple(replace(b, slot_id=temp, byte_offset=3 * size)
                             if b.access is AccessMode.WRITE else b for b in project.bindings)
            add(replace(project, op_id="discard", bindings=bindings, work_window=owner),
                BarrierKind.DEVICE_RAW)
        for i in range(n or int(read_dropped)):
            start = (1 if read_dropped else 2) * size + 128 * i
            add(CopyNode(f"retained{i}", temp, start, temp, 128 * i, 128))
        add(project)
        return build_execution_plan(8, slots, steps, (*base.kernels, KernelArtifactRef("k", "k", "k")),
                                    rcb_slot=base.rcb_slot, out_slot=base.out_slot, physical=physical)

    dense, emitted = emit(model), emit(model, sliced.windows[0])

    def reconstruct(spec, proof):
        assert spec == model and proof == sliced
        return dense, emitted

    return dense, sliced, reconstruct


def test_pruning_dominating_fence_and_full_wipe():
    plan, sliced, emitter = _pruning_case()
    pruned = apply_causal_slice_to_plan(plan, sliced, _reconstruct=emitter)
    assert len(pruned.epochs) == 2 and len(pruned.segments) == 2
    assert pruned.epochs[-1].pre_barrier is BarrierKind.BLIT_TO_DISPATCH
    assert pruned.slots[-1] == plan.slots[-1] and pruned.wipe_slots == plan.wipe_slots
    graph = lift_execution_plan(pruned)
    assert graph.nodes[-1].work_window == sliced.windows[-1]
    assert any(e.src_op == "validation" for e in graph.edges)
    assert all(s.nbytes > 0 for n in graph.nodes for s in n.slot_slices)
    fabric = _opaque_fabrics()["chip_alpha"]
    assert verify_formal_ir(None, fabric, graph).ok
    empty = WorkWindow("empty", 0, 0, 0)
    invalid = replace(graph, nodes=(replace(graph.nodes[0], work_window=empty), *graph.nodes[1:]))
    assert "empty_work_window" in verify_formal_ir(None, fabric, invalid).codes


def test_reject_live_read_after_removed_copy():
    plan, sliced, emitter = _pruning_case(read_dropped=True)
    with pytest.raises(ValueError, match="live read after deleted write"):
        apply_causal_slice_to_plan(plan, sliced, _reconstruct=emitter)


def _replace_last_launch(plan, **fields):
    from selkie.lower.execution_plan import compute_plan_digest

    epoch = plan.epochs[-1]
    op = replace(epoch.ops[0], **fields)
    plan = replace(plan, epochs=(*plan.epochs[:-1], replace(epoch, ops=(op,))))
    return replace(plan, plan_digest=compute_plan_digest(plan))


def test_pruning_requires_physical_and_verified_emitter_ownership():
    plan, sliced, emitter = _pruning_case()
    with pytest.raises(ValueError, match="missing physical ownership"):
        apply_causal_slice_to_plan(replace(plan, physical=None), sliced, _reconstruct=emitter)
    with pytest.raises(ValueError, match="unsupported executable ownership"):
        apply_causal_slice_to_plan(plan, sliced)
    forged = _replace_last_launch(plan, work_window=WorkWindow("discard", 0, 8, 255))
    with pytest.raises(ValueError, match="ownership mismatch"):
        apply_causal_slice_to_plan(forged, sliced, _reconstruct=emitter)


def test_pruning_rechecks_emitter_output_coverage():
    plan, sliced, emitter = _pruning_case()
    _, materialized = emitter(plan.physical.model, sliced)
    output = materialized.epochs[-1].ops[0]
    for fields, reason in (
        (dict(bindings=tuple(b for b in output.bindings if b.access is AccessMode.READ)),
         "incomplete physical output"),
        (dict(bindings=tuple(replace(b, nbytes=4) if b.access is AccessMode.WRITE else b
                             for b in output.bindings)), "incomplete physical output"),
        (dict(grid=(1, 8, 1)), "unmaterialized output"),
    ):
        def broken_emitter(model, proof):
            return plan, _replace_last_launch(materialized, **fields)

        with pytest.raises(ValueError, match=reason):
            apply_causal_slice_to_plan(plan, sliced, _reconstruct=broken_emitter)


def test_pruning_refuses_missing_safety_action():
    dense, sliced = _projection_case()
    safety = specialize_causal_slice(dense.physical.model,
                                     replace(sliced.contract, safety=sliced.contract.values))
    with pytest.raises(ValueError, match="safety"):
        lower_metal4_causal_slice(safety, dense)


def test_pruning_refuses_missing_state_publication():
    from selkie import dsl, lower_overlay_to_target, resolve_profile
    from selkie.models import sparse_decoder

    model = sparse_decoder(tiny=True)
    contract = ObservableContract("prefill_for_decode", 8, finite_scope="declared")
    sliced = specialize_causal_slice(model, contract)
    assert any(mask for _, mask in sliced.certificate.commits)
    tape = lower_overlay_to_target(model, dsl.DeploymentOverlay(), resolve_profile("m5u"), ctx=8).execution_plan
    with pytest.raises(ValueError, match="unsupported state"):
        apply_causal_slice_to_plan(tape, sliced, _reconstruct=lambda *_: (tape, tape))
