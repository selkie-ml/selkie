"""Small deterministic Metal graph for the overlay ABI, scheduling and teardown."""
from dataclasses import replace
import platform
import sys

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block

from selkie.backends.metal4 import (
    CapturedOp, build_target_draft_synthetic_buckets,
    capture_graph_to_execution_plan, load_metal4_ext, plan_to_ext_specs,
)
from selkie.backends.metal4.dsl_materialize import (
    certification_workload, materialize_dsl_metal4_plan, run_live_dsl_metal4_cert,
)
from selkie.contracts import VerificationError
from selkie.hw_knowledge import reference_hw_knowledge
from selkie.ir import AccessMode
from selkie.lower.dsl import TopologyControlBlock, lower_overlay_to_target
from selkie.lower.execution_plan import (
    BarrierKind, BufferBinding, BufferSlot, EpochStep, FillNode, GridPolicy, KernelArtifactRef,
    LaunchNode, RoundControlBlock, StorageClass, build_execution_plan, verify_execution_plan,
)
from selkie.tests.test_metal4_runner import _Metal


_CTRL = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
         BufferSlot(1, "out", StorageClass.CTRL_IO, 256))
_KERNEL = KernelArtifactRef("k", "k", "k", "kernel void k() {}")
_DIMS = (1, 1, 1)


def _op(name, access=AccessMode.READ, **options):
    return LaunchNode(name, "k", _DIMS, _DIMS, 0, (BufferBinding(0, 1, 0, access),), **options)


def _tape(*epochs):
    return build_execution_plan(1, _CTRL, epochs, (_KERNEL,), rcb_slot=0, out_slot=1,
                                auto_barriers=False)


def test_pdl_visibility_retirement_and_rejections():
    none, pdl = BarrierKind.NONE, BarrierKind.PDL_OVERLAP
    writer = EpochStep(0, False, none, (), (_op("writer", AccessMode.WRITE, pdl_overlap=True),))
    reader = _op("reader", pdl_overlap=True)
    overlap = EpochStep(1, False, pdl, (1,), (reader,))
    # PDL visibility is local to the opted-in consumer: a later ordinary reader
    # still requires DEVICE_RAW, while another opted-in consumer may also use PDL.
    tape = _tape(writer, overlap)
    verify_execution_plan(tape)
    with pytest.raises(VerificationError, match="RAW"):
        _tape(writer, overlap, EpochStep(2, False, none, (), (_op("second"),)))
    verify_execution_plan(_tape(writer, overlap,
                                EpochStep(2, False, BarrierKind.DEVICE_RAW, (1,), (_op("second"),))))
    verify_execution_plan(_tape(writer, overlap,
                                EpochStep(2, False, pdl, (1,), (_op("second", pdl_overlap=True),))))
    with pytest.raises(VerificationError, match="unsupported Metal barrier"):
        plan_to_ext_specs((tape,))
    fill = FillNode("fill", 1, 0, 256)
    for bad in (replace(overlap, ops=(fill,)),
                replace(overlap, ops=(replace(reader, pdl_overlap=False),)),
                replace(overlap, concurrent=True, ops=(reader, replace(reader, op_id="peer")))):
        with pytest.raises(VerificationError, match="PDL"):
            _tape(writer, bad)
    with pytest.raises(VerificationError, match="PDL"):
        _tape(replace(writer, ops=(fill,)), overlap)
    with pytest.raises(VerificationError, match="PDL"):
        _tape(replace(writer, ops=(_op("ordinary", AccessMode.WRITE),)), overlap)
    # PDL must leave nonparticipating writes live, including disjoint byte ranges.
    def region(node, start):
        binding, = node.bindings
        return replace(node, bindings=(replace(binding, byte_offset=start, nbytes=128),))

    first = replace(writer, ops=(region(_op("ordinary", AccessMode.WRITE), 128),))
    second = replace(writer, epoch_id=1, ops=(region(writer.ops[0], 0),))
    third = replace(overlap, epoch_id=2, ops=(region(reader, 0),))
    last = EpochStep(3, False, none, (), (region(_op("other_reader"), 128),))
    with pytest.raises(VerificationError, match="RAW"):
        _tape(first, second, third, last)
    _tape(first, second, third, replace(last, pre_barrier=BarrierKind.DEVICE_RAW, barrier_slots=(1,)))
    with pytest.raises(VerificationError, match="RAW"):
        _tape(writer, replace(overlap, pre_barrier=none))
    # Disjoint PDL writers: PDL consumer of slot 2 must NOT retire unrelated slot 1 write.
    two_slots = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
                 BufferSlot(1, "out", StorageClass.CTRL_IO, 256),
                 BufferSlot(2, "extra", StorageClass.EPISODE_RW, 256))
    w1 = LaunchNode("w1", "k", _DIMS, _DIMS, 0, (BufferBinding(0, 1, 0, AccessMode.WRITE),), pdl_overlap=True)
    w2 = LaunchNode("w2", "k", _DIMS, _DIMS, 0, (BufferBinding(0, 2, 0, AccessMode.WRITE),), pdl_overlap=True)
    r2 = LaunchNode("r2", "k", _DIMS, _DIMS, 0, (BufferBinding(0, 2, 0, AccessMode.READ),), pdl_overlap=True)
    r1 = LaunchNode("r1", "k", _DIMS, _DIMS, 0, (BufferBinding(0, 1, 0, AccessMode.READ),))
    with pytest.raises(VerificationError, match="RAW"):
        build_execution_plan(1, two_slots, (
            EpochStep(0, False, none, (), (w1,)),
            EpochStep(1, False, none, (), (w2,)),
            EpochStep(2, False, pdl, (2,), (r2,)),
            EpochStep(3, False, none, (), (r1,)),
        ), (_KERNEL,), rcb_slot=0, out_slot=1, auto_barriers=False)
    # A dispatch barrier cannot retire dependencies facing a later blit.
    with pytest.raises(VerificationError, match="RAW"):
        _tape(writer, overlap, EpochStep(2, False, none, (), (fill,)))


def test_multiline_ltw_footprint_and_capture():
    for plan in build_target_draft_synthetic_buckets():
        counters = [binding for epoch in plan.epochs for op in epoch.ops if isinstance(op, LaunchNode)
                    for binding in op.bindings if binding.access is AccessMode.ATOMIC_ADD]
        assert counters and all(b.nbytes == plan.bucket_m * 128 for b in counters)

    slots = (*_CTRL, BufferSlot(2, "slab", StorageClass.LTW_SLAB, 1024))
    peer = CapturedOp("peer", "k", "k", "", _DIMS, _DIMS, (), (), sibling_group="join",
                      atomic_slots=(("slab", 896, 0),))

    def capture(offset, size):
        producer = replace(peer, op_id="producer", atomic_slots=(("slab", offset, 0, size),))
        return capture_graph_to_execution_plan(8, (producer, peer), slots, {}, rcb_slot=0,
                                               out_slot=1, ltw_slab_slot=2)

    assert capture(0, 0).epochs[1].concurrent
    assert capture(128, 768).epochs[1].concurrent
    overlap = capture(0, 1024)
    assert not overlap.epochs[1].concurrent and len(overlap.epochs) == 3
    assert overlap.epochs[2].pre_barrier in (BarrierKind.EXEC_WAR, BarrierKind.DEVICE_RAW)
    # Overlapping counter users are placed in disjoint zeroed counter generations.
    p_bind = overlap.epochs[1].ops[0].bindings[0]
    q_bind = overlap.epochs[2].ops[0].bindings[0]
    assert p_bind.slot_id != q_bind.slot_id or q_bind.byte_offset >= p_bind.byte_offset + p_bind.nbytes
    for offset, size in ((0, 127), (0, 129), (0, 255), (64, 256), (128, 1024), (960, 0)):
        with pytest.raises(VerificationError):
            capture(offset, size)


def test_grid_policy_and_hardware_bandwidth_cap():
    hw = reference_hw_knowledge("m5_ultra_80c")
    hw = replace(hw, sync=replace(hw.sync, bw_concurrency_cap=0.5))
    rate = hw.memory.main_level().read_gbs / 4
    a = CapturedOp("a", "k", "k", "kernel void k() {}", _DIMS, _DIMS, (), (),
                   sibling_group="pair", est_bw_gbs=rate)
    b = replace(a, op_id="b")

    def capture(*ops, **kwargs):
        return capture_graph_to_execution_plan(1, ops, _CTRL, {}, rcb_slot=0, out_slot=1,
                                               hw=hw, **kwargs)

    assert capture(a, b).epochs[0].concurrent
    serial = replace(hw, sync=replace(hw.sync, has_concurrent_epochs=False))
    assert not capture_graph_to_execution_plan(1, (a, b), _CTRL, {}, rcb_slot=0, out_slot=1,
                                               hw=serial).epochs[0].concurrent
    assert not capture(a, replace(b, est_bw_gbs=rate + 1)).epochs[0].concurrent
    assert not capture(a, b, peak_bw_gbs=100).epochs[0].concurrent
    with pytest.raises(VerificationError, match="grid policy"):
        capture(replace(a, grid_policy="fixed"))
    digests = set()
    for policy in GridPolicy:
        op = replace(a, grid_policy=policy)
        if policy is GridPolicy.BOUNDED_BMA_GROUPS_Y:
            with pytest.raises(VerificationError, match="bma_ctrl"):
                capture(op)
            plan = capture_graph_to_execution_plan(
                1, (replace(op, inputs=(("bma_ctrl", 0, 2),)),),
                _CTRL + (BufferSlot(2, "bma_ctrl", StorageClass.CTRL_IO, 34944),), {},
                rcb_slot=0, out_slot=1, hw=hw)
        else:
            plan = capture(op)
        digests.add(plan.plan_digest)
        _, specs = plan_to_ext_specs((plan,))
        assert specs[1]["epochs"][0]["ops"][0]["grid_policy"] == policy.value
        if policy not in (GridPolicy.DEFAULT, GridPolicy.FIXED):
            assert plan.segments[0].kind == "direct"
    assert len(digests) == len(GridPolicy)


class _GraphMetal(_Metal):
    """Exercise the serialized tape and leases on a CPU-only host."""

    def _encode(self, *args):
        command = super()._encode(*args)
        for epoch in command.spec["epochs"]:
            for op in epoch["ops"]:
                grid = command.grids.get(op["op_id"])
                if grid is None:
                    continue
                policy, full = op["grid_policy"], op["grid"]
                if policy == "fixed" and grid != full:
                    raise ValueError("fixed grid")
                if policy == "flash_splits_x" and grid[1:] != full[1:]:
                    raise ValueError("flash producer grid")
                if policy.startswith("bounded_active_m"):
                    axis = int(policy.endswith("_y"))
                    if any(n != full[i] for i, n in enumerate(grid) if i != axis):
                        raise ValueError("bounded grid")
        return command

    def _execute(self, ep, command, packed, sync, prepared):
        control = RoundControlBlock.unpack(packed)
        ops = [op for epoch in command.spec["epochs"] for op in epoch["ops"]]
        for op in ops:
            if op["kind"] != "launch":
                continue
            grid = command.grids.get(op["op_id"], op["grid"])
            policy = op["grid_policy"]
            if policy == "flash_splits_x" and grid[0] != control.flash_splits:
                raise ValueError("flash producer grid")
            if policy.startswith("bounded_active_m") and grid[int(policy.endswith("_y"))] < control.active_M:
                raise ValueError("bounded grid omits active_M")
        ep.prepared.pop(command.slot, None)
        ep.slots[command.spec["rcb_slot"]][:] = packed
        for op in ops:
            if op["kind"] == "fill":
                offset, n = op["offset"], op["nbytes"]
                ep.slots[op["slot_id"]][offset:offset+n] = bytes([op["value"]]) * n
                continue
            refs = {b["arg_index"]: (ep.slots[b["slot_id"]], b["byte_offset"]) for b in op["bindings"]}

            def view(arg, dtype, *shape, start=0):
                data, offset = refs[arg]
                return np.frombuffer(data, dtype, count=int(np.prod(shape)), offset=offset+start).reshape(shape)

            def panel(arg, n):
                codes = view(arg, "i1", n//64, 128, 64).transpose(0, 2, 1).reshape(n, 128)
                return codes.astype("<i4") * view(arg, "<f4", n, 1, start=n*128).astype("<i4")

            kernel = op["kernel_id"]
            grid = command.grids.get(op["op_id"], op["grid"])
            if kernel == "chain":
                controls = TopologyControlBlock.unpack(refs[0][0]).streams
                mask = np.array([[[(s.tree_mask[i] >> j) & 1 for j in range(4)]
                                  for i in range(4)] for s in controls], dtype=bool)
                hist = view(2, "<f4", 2, 4, 4) + view(3, "<f4", 2, 4, 4)
                v = np.where(mask, hist, 0).sum(axis=2) + np.array([[s.pos] for s in controls])
                tile = v[:, :, None] + view(1, "<f4", 256, 128)[[s.tokens[:4] for s in controls]]
                tile[~mask.any(axis=2)] = 0
                x = view(4, "i1", 2, 4, 128)
                x[:, :, ::2] = (tile[:, :, ::2] + tile[:, :, 1::2]).clip(-127, 127)
                x[:, :, 1::2] = (tile[:, :, 1::2] - tile[:, :, ::2]).clip(-127, 127)
            elif kernel in ("qkv", "o_gate"):
                weights = panel(2, 512)
                rows = weights[:384] if kernel == "qkv" else weights[384:]
                y = view(1, "i1", 8, 128) @ rows.T
                for i, values in enumerate(np.split(y, len(rows)//128, axis=1), 3):
                    view(i, "<i4", 8, 128)[:grid[1]] = values[:grid[1]]
            elif kernel == "attention":
                assert not view(1, "<i4", 8, 128).any() and not view(2, "<i4", 8, 128).any()
                values = view(3, "<i4", 2, 4, 128)
                parts = view(4, "<i4", 4, 2, 4, 130)
                for s in range(control.flash_splits):
                    rows = slice(s, 4, control.flash_splits)
                    parts[s, :, :, :128] = mask[:, :, rows] @ values[:, rows]
            elif kernel == "attention.merge":
                totals = view(1, "<i4", 4, 2, 4, 130)[:control.flash_splits, :, :, :128].sum(axis=0)
                mean = np.trunc(totals / mask.sum(axis=2, keepdims=True).clip(1))
                gate = view(2, "<i4", 2, 4, 128)
                result = np.where(gate > 0, mean.clip(-127, 127), 0).reshape(8, 128)
                view(3, "i1", 8, 128)[:grid[0]] = result[:grid[0]]
            elif kernel == "join":
                view(5, "<u4", 8, 32)[:, 0] += op["grid"][0]
                x = view(2, "i1", 8, 128).astype("<i4")
                tmp = view(4, "<i4", 8, 128)
                tmp[:] = view(1, "i1", 8, 128) + x
                tmp[~mask.any(axis=2).ravel()] = 0
                view(3, "i1", 8, 128)[:] = (tmp+x).clip(-127, 127)
            elif kernel == "logits":
                hot = panel(2, 128)
                codes = view(2, "u1", 128, 64, start=128*132)
                cold = np.stack((codes & 15, codes >> 4), axis=2).reshape(128, 128).astype("<i4")
                cold[cold >= 8] -= 16
                scales = view(2, "u1", 128, 8, start=128*(132+64))
                w = np.vstack((hot, cold * scales.repeat(16, axis=1)))
                view(3, "<i4", 8, 256)[:] = view(1, "i1", 8, 128) @ w.T
            else:
                assert kernel == "selected"
                view(2, "<i4", 8)[:] = view(1, "<i4", 8, 256).argmax(axis=1)
        ep.next += 1
        ep.done = ep.next
        return dict(ticket_id=ep.next, completed=True, cpu_encode_us=0., allocator_bytes=2048)


@pytest.mark.parametrize("mode", ["direct_m4", "hybrid_icb4"])
def test_materialize_lowered_plan(mode):
    model, overlay = certification_workload()
    hw = reference_hw_knowledge("m5_ultra_80c")
    result = materialize_dsl_metal4_plan(model, overlay, hw, mode=mode)
    actual = result.execution_plan
    symbolic = lower_overlay_to_target(model, overlay, hw, ctx=64).execution_plan
    verify_execution_plan(actual)
    assert actual.epochs == symbolic.epochs and actual.slots == symbolic.slots
    assert actual.physical == symbolic.physical and actual.wipe_slots == symbolic.wipe_slots
    assert any(s.kind == "icb" for s in actual.segments) == (mode == "hybrid_icb4")
    kernels, specs = plan_to_ext_specs((actual,))
    assert all("kernel void " + k["name"] in k["source"] for k in kernels.values())
    assert all(not k.msl_source for k in symbolic.kernels)
    policies = {op["op_id"]: op["grid_policy"] for e in specs[8]["epochs"] for op in e["ops"]
                if op["kind"] == "launch"}
    assert policies["attention"] == "flash_splits_x" and policies["logits"] == "fixed"
    assert policies["qkv"] == policies["o_gate"] == "fixed"
    assert policies["attention.merge"] == policies["selected"] == "fixed"
    # Single-stream dense active prefix preserves bounded active-M policies (while output stays fixed).
    from selkie.models import sparse_decoder
    single = stencil_block(max_batch=1, max_verify_m=4, max_len=128)
    s_tape = lower_overlay_to_target(single, replace(overlay, batch=None, partitions=(),
                                                     projection_splits=(), sync_contracts=(),
                                                     attention_tiles=()), hw, ctx=64).execution_plan
    s_policies = {op.op_id: op.grid_policy for e in s_tape.epochs for op in e.ops
                  if isinstance(op, LaunchNode)}
    assert s_policies["l0.q"] is GridPolicy.BOUNDED_ACTIVE_M_Y
    assert s_policies["l0.attention_norm"] is GridPolicy.BOUNDED_ACTIVE_M_X
    assert s_policies["selected"] is GridPolicy.FIXED
    # Omitting attention_tiles keeps producer grid X equal to report.flash_splits.
    no_tile_report = lower_overlay_to_target(model, replace(overlay, attention_tiles=()), hw, ctx=64)
    attn_op = next(op for e in no_tile_report.execution_plan.epochs for op in e.ops
                   if isinstance(op, LaunchNode) and op.op_id == "attention")
    assert attn_op.grid[0] == no_tile_report.flash_splits
    small = replace(overlay, attention_tiles=(replace(overlay.attention_tiles[0], kv_splits=2),))
    resized = materialize_dsl_metal4_plan(model, small, hw, mode=mode).execution_plan
    assert next(s.nbytes for s in resized.slots if s.name == "$partials.attention") == 2 * 8 * 130 * 4
    with pytest.raises(VerificationError, match="unsupported"):
        materialize_dsl_metal4_plan(model, replace(overlay, partitions=()), hw, mode=mode)


def test_offline_deployment():
    ext = _GraphMetal()
    report = run_live_dsl_metal4_cert(ext=ext)
    assert set(report) == {"direct_m4", "hybrid_icb4"}
    assert ext.compiles == 2 and ext.opens == ext.closes == 4
    assert all(mode["max_u32_error"] == 0 and mode["episodes"] == 2 for mode in report.values())


@pytest.mark.skipif(sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0] or 0) < 26,
                    reason="requires macOS 26 or later")
def test_live_deployment():
    ext = load_metal4_ext()  # Compiler or toolchain failures must fail on the certification host.
    assert not ext.is_quarantined()
    if not ext.device_info()["supports_apple10"]:
        pytest.skip("requires Apple10")
    assert set(run_live_dsl_metal4_cert(ext=ext)) == {"direct_m4", "hybrid_icb4"}
