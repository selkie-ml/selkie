"""CPU checks for speculative Metal source and concurrent buffer ownership."""
from dataclasses import replace
from math import prod
from types import SimpleNamespace

import pytest

from selkie.autodiff import MuonPE6ScheduleSpec
from selkie.backends.metal4.qwen4_kernels import Tape
from selkie.backends.metal4.registry import TapeView
from selkie.backends.metal4.train_emit import (
    Metal4TrainConfig, emit_metal4_training_tape, verify_metal4_rank8_tape,
)
from selkie.contracts import VerificationError
from selkie.lower.execution_plan import (
    BarrierKind, BufferSlot, StorageClass, build_execution_plan, compute_plan_digest,
    verify_execution_plan,
)


_TRAIN = Metal4TrainConfig(batch_size=1, seq_len=8, d_model=64, ffn_dim=128,
                           n_layers=2, n_heads=2, kv_groups=1, vocab_size=128)


def _replace_epoch(plan, index, **changes):
    epochs = list(plan.epochs)
    epochs[index] = replace(epochs[index], **changes)
    changed = replace(plan, epochs=tuple(epochs))
    return replace(changed, plan_digest=compute_plan_digest(changed))


@pytest.mark.parametrize("optimizer,epochs,concurrent,norms,momentum", [
    ("adamw", 136, 18, [15], []),
    ("muon_pe6", 268, 22, [15, 4, 4], [4, 4]),
])
def test_optimizer_epoch_extents(optimizer, epochs, concurrent, norms, momentum):
    tape = emit_metal4_training_tape(_TRAIN, optimizer=optimizer)
    plan = tape.plan
    verify_execution_plan(plan, cache_line_bytes=128)
    verify_metal4_rank8_tape(tape, pe6_spec=MuonPE6ScheduleSpec() if momentum else None)
    assert (len(plan.epochs), sum(e.concurrent for e in plan.epochs)) == (epochs, concurrent)
    sources = {k.kernel_id: k.msl_source for k in plan.kernels}
    partials, updates = [], []
    for i, epoch in enumerate(plan.epochs):
        if epoch.concurrent:
            assert epoch.ops == tuple(sorted(epoch.ops, key=lambda op: (prod(op.grid), op.op_id)))
        tag = epoch.ops[0].op_id.partition("_")[2]
        if tag == "optimizer_partial_norm":
            partials.append(len(epoch.ops))
            assert epoch.concurrent and epoch.pre_barrier is BarrierKind.NONE
            consumer = plan.epochs[i + 1]
            assert consumer.pre_barrier is BarrierKind.DEVICE_RAW
            assert consumer.ops[0].op_id.endswith("optimizer_finite" if len(partials) == 1
                                                  else "muon_frobenius")
            read = consumer.ops[0].bindings[0]
            cursor = read.byte_offset
            for op in sorted(epoch.ops, key=lambda op: op.bindings[1].byte_offset):
                assert op.op_id.endswith(tag)
                write = op.bindings[1]
                assert write.slot_id == read.slot_id == tape.slots["optimizer.partial_norms"]
                assert write.byte_offset == cursor and cursor % 128 == 0
                groups = op.grid[0]
                assert write.nbytes == (groups + 31) // 32 * 128
                if groups % 32:
                    clear = f"tid < {32 - groups % 32}u) parts[{groups}u + tid] = 0.f;"
                    assert clear in sources[op.kernel_id]
                cursor += write.nbytes
            assert cursor == read.byte_offset + read.nbytes
        elif tag == "muon_momentum":
            updates.append(len(epoch.ops))
            assert epoch.concurrent and epoch.pre_barrier is BarrierKind.DEVICE_RAW
            assert plan.epochs[i - 1].ops[0].op_id.endswith("muon_frobenius")
            assert plan.epochs[i + 1].pre_barrier is BarrierKind.DEVICE_RAW
            for k, op in enumerate(epoch.ops):
                assert op.op_id.endswith(tag)
                count = prod(plan.slots[op.bindings[0].slot_id].shape)
                for binding, width in zip(op.bindings[4:], (4, 2, 2), strict=True):
                    assert binding.nbytes == count * width and binding.nbytes % 128 == 0
                    assert binding.byte_offset == k * binding.nbytes
    assert (partials, updates) == (norms, momentum)
    finite = next(i for i, e in enumerate(plan.epochs) if e.ops[0].op_id.endswith("optimizer_finite"))
    broken = _replace_epoch(plan, finite, pre_barrier=BarrierKind.NONE, barrier_slots=())
    with pytest.raises(VerificationError, match="RAW/WAW"):
        verify_execution_plan(broken, cache_line_bytes=128)
    serial = emit_metal4_training_tape(_TRAIN, optimizer=optimizer, concurrent_dx_dw=False)
    assert not any(e.concurrent for e in serial.plan.epochs)


def test_unaligned_muon_planes_stay_serial():
    tape = emit_metal4_training_tape(_TRAIN, optimizer="muon_pe6", d_model=65, ffn_dim=129)
    verify_execution_plan(tape.plan, cache_line_bytes=128)
    unaligned = [e for e in tape.plan.epochs if e.ops[0].op_id.endswith("muon_momentum")
                 and e.ops[0].bindings[-1].nbytes % 128]
    assert unaligned and all(not e.concurrent for e in unaligned)


def _scratch_tape(cls, offset):
    layout = SimpleNamespace(c=None, nd=0, nq=0, ple=None, draft=False, max_len=16,
                             shortlist_size=0, fifo_cap=0, ids={"qwen4_ctrl": 1, "scratch": 2})
    tape = cls(layout, 1, "ar")
    for key, size, off in (("left", 256, offset), ("right", 128, 0), ("reuse", 128, 0)):
        tape.temp(key, size)
        tape.emit(key, (1, 1, 1), (32, 1, 1), [("dst", "float", (key, off), True)],
                  "if (!li) dst[0] = 0.f;")
    tape.concurrent[0] = 2
    return tape


@pytest.mark.parametrize("cls", [Tape, TapeView])
def test_scratch_join_and_cache_lines(cls):
    tape = _scratch_tape(cls, 16)
    assert tape.allocate() == 384
    assert tape.offsets == {"left": 0, "right": 256, "reuse": 0}
    slots = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
             BufferSlot(1, "qwen4_ctrl", StorageClass.CTRL_IO, 128),
             BufferSlot(2, "scratch", StorageClass.SCRATCH_TEMP, 384))
    plan = build_execution_plan(1, slots, tape.epochs(), tape.artifacts.values(),
                                rcb_slot=0, out_slot=1, cache_line_bytes=128)
    verify_execution_plan(plan, cache_line_bytes=128)
    pair, reuse = plan.epochs
    assert pair.concurrent and pair.pre_barrier is BarrierKind.NONE
    assert reuse.pre_barrier is BarrierKind.DEVICE_RAW
    left, right = pair.ops
    assert [(op.bindings[0].byte_offset, op.bindings[0].nbytes) for op in (*pair.ops, *reuse.ops)] == [
        (16, 240), (256, 128), (0, 128)]
    assert all(op.bindings[1].nbytes == 0 for op in pair.ops)
    for length, reason in ((240, "conflicting concurrent"), (236, "share a cache line")):
        a = replace(left, bindings=(replace(left.bindings[0], nbytes=length), left.bindings[1]))
        b = replace(right, bindings=(replace(right.bindings[0], byte_offset=252), right.bindings[1]))
        broken = _replace_epoch(plan, 0, ops=(a, b))
        with pytest.raises(VerificationError, match=reason):
            verify_execution_plan(broken, cache_line_bytes=128)
        with pytest.raises(VerificationError, match=reason):
            build_execution_plan(1, slots, broken.epochs, plan.kernels,
                                 rcb_slot=0, out_slot=1, cache_line_bytes=128)


@pytest.mark.parametrize("off", [-4, 256])
def test_invalid_local_scratch_offset(off):
    tape = _scratch_tape(Tape, off)
    tape.allocate()
    with pytest.raises(ValueError, match="scratch offset"):
        tuple(tape.epochs())
