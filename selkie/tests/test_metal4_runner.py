"""Round runner ABI and CPU orchestration, with native parity on Apple10."""
from collections import Counter
from dataclasses import replace
import platform
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from selkie.backends.base import (
    BackendRunnerBase, EpisodeBindings, EpisodeSession, RoundRunner, WipeReceipt,
)
from selkie.backends.metal4 import Metal4Runner, load_metal4_ext, plan_to_ext_specs
from selkie.backends.metal4.buckets import (
    CapturedOp, ScratchArenaPlanner, SiblingConfig, build_target_draft_synthetic_buckets,
    capture_graph_to_execution_plan, reference_synthetic_round,
)
from selkie.contracts import VerificationError
from selkie.ir import AccessMode
from selkie.lower.execution_plan import (
    BarrierKind, BufferSlot, CopyNode, EpochStep, FillNode, LaunchNode, RoundControlBlock,
    StorageClass, build_execution_plan, compute_plan_digest, make_rcb, verify_execution_plan,
)


def _small(width=1):
    slots = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
             BufferSlot(1, "out", StorageClass.CTRL_IO, 32),
             BufferSlot(2, "weight", StorageClass.WEIGHT_RO, 32, wipe_on_exit=False),
             BufferSlot(3, "slab", StorageClass.LTW_SLAB, 128))
    op = CapturedOp("run", "id", "identity", "kernel void identity() {}", (1, 1, 1),
                    (32, 1, 1), (("weight", 0, 0),), (("tmp", 0, 1),),
                    atomic_slots=(("slab", 0, 2),))
    return capture_graph_to_execution_plan(width, (op,), slots, {"tmp": 32}, rcb_slot=0,
                                           out_slot=1, ltw_slab_slot=3,
                                           copybacks=(("tmp", "out", 0),))


def _change(plan, **kwargs):
    plan = replace(plan, **kwargs)
    return replace(plan, plan_digest=compute_plan_digest(plan))


def test_metal4_mode_defaults_to_direct():
    from selkie import REFERENCE_TARGET_PROFILES
    from selkie.backends.metal4 import select_metal4_mode

    assert select_metal4_mode(REFERENCE_TARGET_PROFILES["m5_ultra_80c"]) == "direct_m4"
    runner = Metal4Runner(ext=_Metal())
    compiled = runner.compile_buckets((_small(),))
    assert runner.mode == compiled.mode == compiled.handle.mode == "direct_m4"


def test_native_dictionary_schema_and_scratch_normalization():
    small, large = _small(), _small(8)
    large = _change(large, slots=(*large.slots[:-1], replace(large.slots[-1], nbytes=4096)))
    kernels, buckets = plan_to_ext_specs((small, large))
    assert kernels == {"id": dict(source="kernel void identity() {}", name="identity",
                                  threads=(32, 1, 1), support_icb=True)}
    assert buckets[1]["slots"] == buckets[8]["slots"]
    assert buckets[1]["slots"][-1]["nbytes"] == 4096 and small.slots[-1].nbytes == 32
    assert [s["storage"] for s in buckets[1]["slots"]] == [4, 4, 0, 3, 2]
    assert buckets[1]["wipe_slots"] == [0, 1, 3, 4]
    clear, run, save = buckets[1]["epochs"]
    assert [clear["pre_barrier"], run["pre_barrier"], save["pre_barrier"]] == [0, 3, 2]
    assert clear["ops"] == [dict(kind="fill", op_id="clear_ltw_slab", slot_id=3,
                                 offset=0, nbytes=128, value=0)]
    assert save["ops"] == [dict(kind="copy", op_id="copyback_0_tmp", src_slot=4,
                                src_off=0, dst_slot=1, dst_off=0, nbytes=32)]
    assert [b["access"] for b in run["ops"][0]["bindings"]] == ["read", "write", "atomic_add"]
    assert [s["kind"] for s in buckets[1]["segments"]] == ["blit", "icb", "blit"]


class _WeightBuffer:
    def __init__(self, nbytes):
        self.nbytes = nbytes
        self.data = bytearray(nbytes)
        self.sealed = False

    def seal(self):
        self.sealed = True


class _Metal:
    """In-memory extension model. Every call gets an explicit program or episode."""

    alloc_weight_buffer = _WeightBuffer

    def __init__(self):
        self.compiles = self.opens = self.waits = self.closes = 0

    def compile_program(self, kernels, buckets, *, mode):
        self.compiles += 1
        return SimpleNamespace(kernels=kernels, buckets=buckets, mode=mode)

    def open_episode(self, program, bindings):
        self.opens += 1
        first = next(iter(program.buckets.values()))
        slots = {}
        for s in first["slots"]:
            i = s["slot_id"]
            kind, storage, initial = bindings[i]
            if kind == "owned":
                assert storage == ("shared" if s["storage"] == 4 else "private")
                slots[i] = bytearray(initial or bytes(s["nbytes"]))
            elif kind == "weight_buf":
                if (s["storage"] != 0 or initial is not None or not isinstance(storage, _WeightBuffer)
                        or not storage.sealed or storage.nbytes != s["nbytes"]):
                    raise ValueError("expected a sealed weight buffer matching slot size")
                slots[i] = storage.data
            else:
                assert kind == "dlpack" and storage is initial.cap
                slots[i] = initial.data
            assert len(slots[i]) == s["nbytes"]
        icbs = sum(s["kind"] == "icb" for p in program.buckets.values() for s in p["segments"])
        return SimpleNamespace(program=program, slots=slots, first=first, bindings=bindings,
                               tickets={}, next=0, done=0, closed=False,
                               prepared={}, slot_tickets=[0, 0, 0],
                               icbs=icbs if program.mode == "hybrid_icb4" else 0)

    def _encode(self, ep, slot, width, profile, grid_overrides, plan_kind, use_rcb_copy):
        if type(slot) is not int or not 0 <= slot < 3:
            raise ValueError("invalid ring slot")
        key = (plan_kind, width) if plan_kind else width
        if key not in ep.program.buckets:
            raise ValueError("unknown bucket_m or plan_kind")
        spec = ep.program.buckets[key]
        direct = {op["op_id"]: op["grid"] for seg in spec["segments"]
                  if seg["kind"] == "direct" or (seg["kind"] == "icb" and ep.program.mode == "direct_m4")
                  for e in spec["epochs"][seg["start_epoch"]:seg["end_epoch"]] for op in e["ops"]}
        grids = {}
        for name, dims in (grid_overrides or {}).items():
            if (name not in direct or len(dims) != 3
                    or any(type(d) is not int or not 0 < d <= lim for d, lim in zip(dims, direct[name]))):
                raise ValueError("invalid grid override or out of bounds")
            if "lm_head" in name and tuple(dims) != direct[name]:
                raise ValueError("fixed lm_head grid")
            grids[name] = tuple(dims)
        flash = {name: dims[0] for name, dims in direct.items()
                 if "global_attn_producer" in name or "flash_decoding_producer" in name}
        return SimpleNamespace(spec=spec, slot=slot, profile=profile, grids=grids,
                               flash=flash, use_rcb_copy=use_rcb_copy)

    def prepare_round(self, ep, ring_slot, width, *, profile, grid_overrides,
                      use_rcb_copy, plan_kind=""):
        command = self._encode(ep, ring_slot, width, profile, grid_overrides, plan_kind, use_rcb_copy)
        ep.done = max(ep.done, ep.slot_tickets[ring_slot])
        ep.prepared[ring_slot] = command
        return dict(ring_slot=ring_slot, bucket_m=width, plan_kind=plan_kind, prepare_encode_us=7.25,
                    allocator_bytes=2048, use_rcb_copy=use_rcb_copy)

    def commit_prepared(self, ep, ring_slot, packed, *, sync):
        if type(ring_slot) is not int or ring_slot not in ep.prepared:
            raise ValueError("ring slot is not prepared")
        return self._execute(ep, ep.prepared[ring_slot], packed, sync, prepared=True)

    def submit(self, ep, width, packed, *, sync, profile, grid_overrides, plan_kind=""):
        command = self._encode(ep, ep.next % 3, width, profile, grid_overrides, plan_kind, not sync)
        return self._execute(ep, command, packed, sync, prepared=False)

    def _execute(self, ep, command, packed, sync, prepared):
        assert isinstance(packed, bytes)
        rcb = RoundControlBlock.unpack(packed)
        spec, slot, profile = command.spec, command.slot, command.profile
        if rcb.bucket_M != spec["bucket_m"]:
            raise ValueError("RCB bucket mismatch")
        for name, limit in command.flash.items():
            if (not 0 < rcb.flash_splits <= limit
                    or name in command.grids and command.grids[name][0] != rcb.flash_splits):
                raise ValueError("flash producer grid mismatch")
        ep.prepared.pop(slot, None)
        ep.done = max(ep.done, ep.slot_tickets[slot]) if command.use_rcb_copy else ep.next
        ep.slots[spec["rcb_slot"]][:] = packed
        ops = [op for e in spec["epochs"] for op in e["ops"]]
        for op in ops:
            if op["kind"] == "fill":
                offset, n = op["offset"], op["nbytes"]
                ep.slots[op["slot_id"]][offset:offset+n] = bytes([op["value"]]) * n
            elif op["kind"] == "copy":
                src, dst = op["src_off"], op["dst_off"]
                ep.slots[op["dst_slot"]][dst:dst+op["nbytes"]] = (
                    ep.slots[op["src_slot"]][src:src+op["nbytes"]])
            elif op["kernel_id"] == "id":
                src, dst, _ = op["bindings"]
                data = ep.slots[src["slot_id"]]
                ep.slots[dst["slot_id"]][:len(data)] = data
        if "id" not in ep.program.kernels:
            _simulate(ep.slots, ops, rcb, command.grids)
        ep.next += 1
        ep.slot_tickets[slot] = ep.next
        result = dict(ticket_id=ep.next, bucket_m=rcb.bucket_M, ring_slot=slot,
                      cpu_encode_us=0.5 if prepared else 7.25, completed=sync,
                      hw_gpu_ms=1.25 if profile in (True, "hw", "full") else None,
                      agx_gpu_ms=1.5 if profile in (True, "full") else None)
        if prepared:
            result["prepare_encode_us"] = 7.25
        if sync:
            ep.done = ep.next
            return result
        ep.tickets[ep.next] = result
        return dict(result, hw_gpu_ms=None, agx_gpu_ms=None)

    def wait(self, ep, seq):
        self.waits += 1
        ep.done = max(ep.done, seq)
        return dict(ep.tickets.pop(seq), completed=True)

    def read_output(self, ep):
        if ep.done < ep.next:
            raise RuntimeError("wait for pending rounds")
        return memoryview(ep.slots[ep.first["out_slot"]]).toreadonly()

    def read_slot_bytes(self, ep, i):
        return self.read_slot_range(ep, i, 0, len(ep.slots[i]))

    def write_slot_bytes(self, ep, i, data):
        if len(data) != len(ep.slots[i]):
            raise ValueError("incorrect slot size")
        self.write_slot_range(ep, i, 0, data)

    def _range(self, ep, i, offset, nbytes):
        if (i not in ep.slots or type(offset) is not int or type(nbytes) is not int
                or nbytes <= 0 or not 0 <= offset <= len(ep.slots[i]) - nbytes):
            raise ValueError("slot range out of bounds")
        ep.done = ep.next
        if ep.bindings[i][:2] == ("owned", "private"):
            ep.prepared.pop(0, None)
        return memoryview(ep.slots[i])[offset:offset + nbytes]

    def read_slot_range(self, ep, i, offset, nbytes):
        return bytes(self._range(ep, i, offset, nbytes))

    def write_slot_range(self, ep, i, offset, data):
        if i not in ep.first["wipe_slots"]:
            raise ValueError("read-only weight")
        if not isinstance(data, bytes):
            raise ValueError("expected bytes")
        self._range(ep, i, offset, len(data))[:] = data

    def episode_stats(self, ep):
        return dict(allocator_bytes=2048, mode=ep.program.mode, closed=ep.closed,
                    next_ticket=ep.next, completed_ticket=ep.done, icb_count=ep.icbs)

    def close_episode(self, ep):
        self.closes += 1
        assert not ep.closed
        ep.done, ep.closed = ep.next, True
        ep.tickets.clear()
        ep.prepared.clear()
        total = 4 * 256  # Native staging ring.
        for i in ep.first["wipe_slots"]:
            total += len(ep.slots[i])
            ep.slots[i][:] = bytes(len(ep.slots[i]))
        ep.bindings.clear()
        return dict(wiped_slots=tuple(ep.first["wipe_slots"]), wipe_verified=True,
                    residency_detached=True, wiped_bytes=total,
                    verify_zero_status=0, allocation_count=0, quarantine_triggered=False)


def test_verify_before_cache_and_reject_incompatible_buckets():
    ext = _Metal()
    runner = Metal4Runner(ext=ext)
    assert isinstance(runner, BackendRunnerBase) and isinstance(runner, RoundRunner)
    a, b = _small(), _small(4)
    compiled = runner.compile_buckets((a, b))
    assert runner.compile_buckets((_small(), b)).handle is compiled.handle
    assert runner.compile_buckets((a, b), mode="hybrid_icb4").handle is not compiled.handle
    assert ext.compiles == 2
    with pytest.raises(ValueError, match="digest"):
        runner.compile_buckets((a, replace(b, bucket_m=8)))
    for bad in ((), (a, a), (a, _change(b, ltw_slab_slot=-1)),
                (a, _change(b, slots=(*b.slots[:2], replace(b.slots[2], nbytes=64), *b.slots[3:]))),
                (a, _change(b, kernels=(replace(b.kernels[0], entry_name="other"),)))):
        with pytest.raises(ValueError):
            runner.compile_buckets(bad)
    assert ext.compiles == 2
    assert runner.compile_and_verify(a)
    assert ext.compiles == 3


def _weight(data):
    return EpisodeBindings(((2, ("owned", "private", data)),))


def test_named_plan_keys_cache_verification_and_shared_resources():
    ext = _Metal()
    runner = Metal4Runner(ext=ext)
    a, b = _small(), _small(4)
    large = _change(a, slots=(*a.slots[:-1], replace(a.slots[-1], nbytes=4096)))
    named = {"β": (b, a), "draft": (large,)}
    kernels, buckets = plan_to_ext_specs((a,), named_plans=named)
    assert list(kernels) == ["id"]
    assert list(buckets) == [1, ("draft", 1), ("β", 4), ("β", 1)]
    assert all(spec["slots"][-1]["nbytes"] == 4096 for spec in buckets.values())
    compiled = runner.compile_buckets((a,), named_plans=named)
    assert compiled.plans == (a, large, b, a)
    reordered = dict(reversed(named.items()))
    assert runner.compile_buckets((a,), named_plans=reordered).handle is compiled.handle
    for changed in ({"β": (b, a), "renamed": (large,)}, {**named, "draft": (a,)}):
        assert runner.compile_buckets((a,), named_plans=changed).handle is not compiled.handle
    # Retain both width and digest to exercise verification on a cache hit.
    stale = replace(large, slots=a.slots)
    with pytest.raises(ValueError, match="digest"):
        runner.compile_buckets((a,), named_plans={**named, "draft": (stale,)})
    incompatible = _change(a, slots=(*a.slots[:2], replace(a.slots[2], nbytes=64), *a.slots[3:]))
    conflict = _change(a, kernels=(replace(a.kernels[0], entry_name="other"),))
    for bad in ({"": (a,)}, {"a\0b": (a,)}, {"\ud800": (a,)}, {1: (a,)}, [a],
                {"x": [a]}, {"x": (a, a)}, {"x": (incompatible,)}, {"x": (conflict,)}):
        with pytest.raises(ValueError):
            runner.compile_buckets((a,), named_plans=bad)
    assert ext.compiles == 3
    with runner.open_episode(compiled, _weight(bytes(32))) as ep:
        assert len(ep.read_slot_bytes(4)) == 4096
    assert ep.wipe_receipt.wiped_bytes == 1024 + 256 + 32 + 128 + 4096


def test_named_only_plans_share_episode_state_and_wipe_once():
    slots = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
             BufferSlot(1, "out", StorageClass.CTRL_IO, 32),
             BufferSlot(2, "state", StorageClass.EPISODE_RW, 32))

    def plan(op):
        epoch = EpochStep(0, False, BarrierKind.NONE, (), (op,))
        return build_execution_plan(1, slots, (epoch,), (), rcb_slot=0, out_slot=1)

    store = plan(FillNode("store", 2, 0, 32, 91))
    load = plan(CopyNode("load", 2, 0, 1, 0, 32))
    ext = _Metal()
    runner = Metal4Runner(ext=ext)
    compiled = runner.compile_buckets((), named_plans={"store": (store,), "load": (load,)})
    assert compiled.plans == (load, store)
    with runner.open_episode(compiled, EpisodeBindings()) as ep:
        with pytest.raises(ValueError):
            ep.submit(1, make_rcb())
        with pytest.raises(ValueError):
            ep.prepare_round(0, 1, plan_kind="unknown")
        ep.prepare_round(2, 1, plan_kind="load")
        ep.submit(1, make_rcb(), plan_kind="store")
        assert not any(ep.read_output())
        ep.commit_prepared(2, make_rcb())
        output = ep.read_output()
        assert bytes(output) == b"[" * 32
        state = ep.episode_capsule.slots[2]
    assert not any(output) and not any(state)
    assert ep.wipe_receipt == WipeReceipt((0, 1, 2), True, True, 1024 + 256 + 64)
    assert ext.opens == ext.closes == 1


@pytest.mark.parametrize("use_copy", [False, True])
def test_prepared_matches_submit_and_wait(plans, use_copy):
    ext = _Metal()
    runner = Metal4Runner(ext=ext)
    plan = plans[1]
    compiled = runner.compile_buckets((), named_plans={"decode": (plan,)})
    control = make_rcb(pos=7, bucket_M=4, active_M=4, anc=(-1, 0, 1, 2), tokens=(4, 5, 6, 7))
    grids = {op.op_id: (20, 1, 1) for e in plan.epochs for op in e.ops
             if isinstance(op, LaunchNode) and op.kernel_id == "global_attn_producer"}
    opts = dict(profile="hw", plan_kind="decode", grid_overrides=grids)
    with runner.open_episode(compiled, _weight(np.arange(8, dtype="<f4").tobytes())) as ep:
        head = next(op for e in plan.epochs for op in e.ops
                    if isinstance(op, LaunchNode) and op.kernel_id == "lm_head")
        with pytest.raises(ValueError, match="lm_head"):
            ep.prepare_round(2, 4, plan_kind="decode", grid_overrides={head.op_id: (1, 1, 1)})
        ref = ep.wait(ep.submit(4, control, **opts))
        expected = bytes(ep.read_output())
        assert any(expected)
        ep.write_slot_bytes(1, bytes(32))
        info = ep.prepare_round(2, 4, use_rcb_copy=use_copy, **opts)
        assert info == dict(ring_slot=2, bucket_m=4, plan_kind="decode", prepare_encode_us=7.25,
                            allocator_bytes=2048, use_rcb_copy=use_copy)
        assert ep.stats()["next_ticket"] == 1 and not any(ep.read_output())
        with pytest.raises(ValueError, match="flash"):
            ep.commit_prepared(2, replace(control, flash_splits=32))
        ticket = ep.commit_prepared(2, control.pack(), sync=False)
        assert not ticket.completed and ticket.sequence == 2 and ticket.ring_slot == 2
        assert ticket.bucket_m == 4 and ticket.cpu_encode_us == 0.5 and ep.last_receipt is ref
        with pytest.raises(RuntimeError, match="wait"):
            ep.read_output()
        receipt = ep.wait(ticket)
        assert receipt is ep.last_receipt is ep.wait(ticket) and ext.waits == 1
        assert receipt.ticket.completed and receipt.gpu_ms == ref.gpu_ms == 1.25
        assert receipt.agx_gpu_ms is None and bytes(ep.read_output()) == expected
        with pytest.raises(ValueError, match="prepared"):
            ep.commit_prepared(2, control)
        ep.prepare_round(0, 4, use_rcb_copy=use_copy, **opts)
        done = ep.commit_prepared(0, control)
        assert done.completed and ep.wait(done) is ep.last_receipt and ext.waits == 1
        assert bytes(ep.read_output()) == expected


def test_prepared_validation_and_slot_reuse():
    runner = Metal4Runner(ext=_Metal())
    compiled = runner.compile_buckets((_small(), _small(4)))
    control = make_rcb()
    with runner.open_episode(compiled, _weight(bytes(32))) as ep:
        for slot in (-1, 3):
            with pytest.raises(ValueError):
                ep.prepare_round(slot, 1)
        for opts in ({"profile": "invalid"}, {"plan_kind": None}, {"plan_kind": "a\0b"},
                     {"grid_overrides": {"run": (2, 1, 1)}}):
            with pytest.raises(ValueError):
                ep.prepare_round(0, 1, **opts)
            with pytest.raises(ValueError):
                ep.submit(1, control, **opts)
        ep.prepare_round(0, 1)
        for bad in (bytes(255), control.pack()[:-1] + b"!", replace(control, bucket_M=4),
                    replace(control, flags=16), replace(control, pos=99).pack(),
                    replace(control, kv_span=4097), replace(control, _rsv0=1).pack()):
            with pytest.raises(ValueError):
                ep.commit_prepared(0, bad)
        assert ep.stats()["next_ticket"] == 0 and ep.last_receipt is None
        ep.prepare_round(2, 1)
        ep.submit(1, control)
        with pytest.raises(ValueError, match="prepared"):
            ep.commit_prepared(0, control)
        ep.prepare_round(0, 1)
        ep.read_slot_range(4, 1, 7)  # Private transfer uses allocator slot zero.
        with pytest.raises(ValueError, match="prepared"):
            ep.commit_prepared(0, control)
        ep.prepare_round(0, 1)
        ep.write_slot_range(1, 1, b"shared")
        assert ep.commit_prepared(0, control).sequence == 2
        assert ep.commit_prepared(2, control).sequence == 3
        ep.prepare_round(1, 4)
    with pytest.raises(RuntimeError, match="closed"):
        ep.commit_prepared(1, make_rcb(bucket_M=4))
    with pytest.raises(RuntimeError, match="closed"):
        ep.prepare_round(1, 1)


def test_slot_ranges_and_sealed_weight_buffer():
    ext = _Metal()
    runner = Metal4Runner(ext=ext)
    compiled = runner.compile_buckets((_small(),))
    weight = ext.alloc_weight_buffer(32)
    weight.data[:] = bytes(range(32))
    short = ext.alloc_weight_buffer(31)
    short.seal()
    binding = ("weight_buf", weight, None)
    for bad in ({2: binding}, {2: ("weight_buf", short, None)}):
        with pytest.raises(ValueError), runner.open_episode(compiled, bad):
            pytest.fail("accepted invalid weight buffer")
    weight.seal()
    for bad in ({2: ("weight_buf", weight, b"")}, {2: binding, 3: binding}):
        with pytest.raises(ValueError), runner.open_episode(compiled, bad):
            pytest.fail("accepted invalid weight binding")
    assert ext.opens == 2
    with runner.open_episode(compiled, {2: binding}) as ep:
        assert ep.read_slot_range(2, 3, 5) == bytes(range(3, 8))
        with pytest.raises(ValueError, match="read-only"):
            ep.write_slot_range(2, 0, b"x")
        for i in (1, 4):
            ep.write_slot_range(i, 3, b"abcde")
            assert ep.read_slot_range(i, 2, 7) == b"\0abcde\0"
            ep.write_slot_range(i, 31, b"!")
            for offset in (-1, 32, 2**64):
                with pytest.raises(ValueError):
                    ep.read_slot_range(i, offset, 1)
                with pytest.raises(ValueError):
                    ep.write_slot_range(i, offset, b"?")
            for size in (-1, 0, 33, 2**64):
                with pytest.raises(ValueError):
                    ep.read_slot_range(i, 0, size)
            with pytest.raises(ValueError):
                ep.write_slot_range(i, 0, b"")
            assert ep.read_slot_bytes(i) == bytes(3) + b"abcde" + bytes(23) + b"!"
        ep.submit(1, make_rcb())
        assert bytes(ep.read_output()) == bytes(range(32))
    assert bytes(weight.data) == bytes(range(32))
    with pytest.raises(RuntimeError, match="closed"):
        ep.read_slot_range(2, 0, 1)
    with pytest.raises(RuntimeError, match="closed"):
        ep.write_slot_range(1, 0, b"x")


def test_binding_and_ticket_guards_and_cleanup():
    ext = _Metal()
    runner = Metal4Runner(ext=ext)
    compiled = runner.compile_buckets((_small(),))
    for bad in (EpisodeBindings(), EpisodeBindings(((2, object()),)),
                EpisodeBindings(_weight(bytes(32)).slots * 2), {5: ("owned", "private", None)}):
        with pytest.raises(ValueError), runner.open_episode(compiled, bad):
            pytest.fail("accepted an invalid binding")
    assert ext.opens == 0
    weights = bytes(range(32))
    with pytest.raises(ArithmeticError), runner.open_episode(compiled, _weight(weights)) as session:
        assert isinstance(session, EpisodeSession)
        assert not session.closed and session.wipe_receipt is session.last_receipt is None
        for bad in (bytes(255), make_rcb(bucket_M=4), make_rcb(bucket_M=4).pack()):
            with pytest.raises(ValueError):
                session.submit(1, bad)
        assert session.stats()["next_ticket"] == 0
        session.write_slot_bytes(3, b"*" * 128)
        with pytest.raises(ValueError):
            session.write_slot_bytes(2, weights)
        ticket = session.submit(1, make_rcb(), profile=True)
        assert ticket.completed and ticket.ring_slot == 0 and ticket.sequence == 1
        receipt = session.wait(ticket)
        assert receipt is session.last_receipt and ext.waits == 0
        assert receipt.ticket == ticket and receipt.gpu_ms == 1.25 and receipt.agx_gpu_ms == 1.5
        assert receipt.cpu_encode_us == 7.25 and receipt.wall_ms >= 0 and receipt.allocator_bytes == 2048
        assert receipt.mlx_queue_crossings == 0 and session.read_slot_bytes(3) == bytes(128)
        later = [session.submit(1, make_rcb(pos=i).pack(), sync=False, profile=True) for i in range(5)]
        assert [t.ring_slot for t in later] == [1, 2, 0, 1, 2]
        with pytest.raises(RuntimeError, match="wait"):
            session.read_output()
        for t in later:
            done = session.wait(t)
            assert not t.completed and done.ticket.completed and done.gpu_ms == 1.25
        assert session.wait(ticket) is receipt
        assert ext.waits == 5 and session.wait(later[-1]) is done
        view = session.read_output()
        assert view.readonly and bytes(view) == weights
        session.submit(1, make_rcb(), sync=False)
        raise ArithmeticError("injected after submission")
    assert session.closed and runner.close_episode(session) is session.wipe_receipt
    assert session.close() == WipeReceipt((0, 1, 3, 4), True, True, 256 + 32 + 128 + 32 + 1024)
    assert ext.closes == 1 and bytes(view) == bytes(32)
    with pytest.raises(RuntimeError, match="closed"):
        session.submit(1, make_rcb())
    with runner.open_episode(compiled, _weight(weights)) as fresh:
        assert fresh.stats()["next_ticket"] == 0
        fresh.submit(1, make_rcb())
        with pytest.raises(ValueError):
            fresh.wait(ticket)
        fresh.close()
    assert ext.closes == 2


def test_single_mlx_fence_and_duck_exports(monkeypatch):
    events = []
    mx = ModuleType("mlx.core")
    mx.eval = lambda *args: events.append(("eval", args))
    mx.synchronize = lambda: events.append("sync")
    mlx = ModuleType("mlx")
    mlx.core = mx
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)

    class Array:
        def __init__(self, n):
            self.cap = object()
            self.data = bytearray([23] * n)

        def __dlpack__(self, *, dl_device, copy):
            assert dl_device == (8, 0) and copy is False
            events.append(self)
            return self.cap

    class MlxArray(Array):
        __module__ = "mlx.core"

    weights, slab, scratch, out = MlxArray(32), MlxArray(128), Array(32), Array(32)
    runner = Metal4Runner(ext=_Metal())
    compiled = runner.compile_buckets((_small(),))
    bindings = EpisodeBindings(((2, weights), (3, slab), (4, scratch), (1, ("dlpack", out.cap, out))))
    with runner.open_episode(compiled, bindings) as session:
        for _ in range(4):
            session.submit(1, make_rcb())
        assert session.mlx_queue_crossings == 0
        assert bytes(out.data) == bytes(weights.data)
    assert events == [("eval", (weights, slab)), "sync", weights, slab, scratch]
    assert not any(out.data + slab.data + scratch.data) and all(weights.data)


def test_abba_mirrors_order_and_profiles_gpu_times():
    ext = _Metal()
    runner = Metal4Runner(ext=ext)
    order = []
    a, b = (lambda: order.append("A") or 3), (lambda: order.append("B") or 2)
    assert runner.benchmark_abba(a, b, blocks=2) == (3, 2)
    assert "".join(order) == "ABBABAAB"
    with runner.open_episode(runner.compile_buckets((_small(),)), _weight(bytes(32))) as ep:
        assert runner.benchmark_abba((ep, 1, make_rcb()), b, blocks=1) == (1.25, 2)
        assert ep.stats()["next_ticket"] == 2 and ext.waits == 0


def test_scratch_reuse_and_inclusive_lifetimes():
    terms = [(i, 130, i, i+1) for i in range(32)]
    planner = ScratchArenaPlanner(terms)
    offsets = planner.offsets
    assert planner.total_bytes < 0.5 * sum(t[1] for t in terms)
    assert all(v % 128 == 0 for v in offsets.values())
    assert all(abs(offsets[i] - offsets[i+1]) >= 130 for i in range(31))
    assert offsets[0] == offsets[2]
    larger = ScratchArenaPlanner([("large", 4096, 1, 1)])
    assert ScratchArenaPlanner.unified_nbytes([planner, larger]) == 4096


def _capture(*ops, temps=None, slab=False, **options):
    slots = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
             BufferSlot(1, "out", StorageClass.CTRL_IO, 256))
    if slab:
        slots += (BufferSlot(2, "slab", StorageClass.LTW_SLAB, 256),)
    return capture_graph_to_execution_plan(1, ops, slots, temps or {}, rcb_slot=0, out_slot=1,
                                           ltw_slab_slot=2 if slab else -1, **options)


def _sibling(name, inputs=(), outputs=(), **options):
    return CapturedOp(name, name, name, "", (1, 1, 1), (32, 1, 1), inputs, outputs,
                      sibling_group="pair", **options)


def test_group_before_packing_extends_lifetimes():
    produce = replace(_sibling("produce", outputs=(("x", 0, 0),)), sibling_group="")
    read = _sibling("consume", inputs=(("x", 12, 0),))
    write = _sibling("produce_y", outputs=(("y", 0, 0, 16),))
    sizes = {"x": 64, "y": 32}
    plan = _capture(produce, read, write, temps=sizes)
    assert plan.slots[-1].nbytes == 160
    assert plan.epochs[1].concurrent
    a, b = (op.bindings[0] for op in plan.epochs[1].ops)
    assert a.slot_id == b.slot_id
    assert (a.byte_offset, a.nbytes, b.byte_offset, b.nbytes) == (12, 52, 128, 16)
    with pytest.raises(VerificationError, match="undersized scratch"):
        _capture(produce, read, write, temps=sizes, scratch_arena_nbytes=64)
    serial = _capture(produce, read, replace(write, sibling_group=""), temps=sizes)
    assert serial.slots[-1].nbytes == 64


@pytest.mark.parametrize("name", ["out", "tmp"])
def test_capture_groups_only_disjoint_writes(name):
    sizes = {"tmp": 256} if name == "tmp" else {}
    a = _sibling("a", outputs=((name, 16, 0, 48),))
    b = _sibling("b", outputs=((name, 64, 0),))
    plan = _capture(a, b, temps=sizes)
    assert plan.epochs[0].concurrent
    assert [op.bindings[0].nbytes for op in plan.epochs[0].ops] == [48, 192 if sizes else 0]
    overlap = replace(b, outputs=((name, 63, 0),))
    serial = _capture(a, overlap, temps=sizes)
    assert len(serial.epochs) == 2
    assert serial.epochs[1].pre_barrier is BarrierKind.DEVICE_RAW


@pytest.mark.parametrize("arg", [("tmp", 48, 0, 17), ("tmp", 64, 0), ("tmp", 0, 0, -1),
                                  ("tmp", 0, 0, False), ("tmp", 0, 0, 1, 2)])
def test_capture_checks_logical_range_before_arena_padding(arg):
    with pytest.raises(VerificationError):
        _capture(_sibling("a", outputs=(arg,)), temps={"tmp": 64}, scratch_arena_nbytes=256)


def test_implicit_control_read_and_counter_lines():
    write = _sibling("patch", outputs=(("rcb", 255, 0, 1),), uses_rcb=False)
    read = _sibling("read")
    assert len(_capture(write, read).epochs) == 2
    assert _capture(write, replace(read, uses_rcb=False)).epochs[0].concurrent
    first = _sibling("a", atomic_slots=(("slab", 0, 0),))
    other = _sibling("b", atomic_slots=(("slab", 128, 0, 128),))
    assert _capture(first, other, slab=True).epochs[1].concurrent
    same = replace(other, atomic_slots=first.atomic_slots)
    assert len(_capture(first, same, slab=True).epochs) == 3
    with pytest.raises(VerificationError, match="LTW"):
        _capture(first, replace(other, atomic_slots=(("slab", 64, 0),)), slab=True)


def test_sibling_bandwidth_cumulative_at_limit_and_oversized_singleton():
    ops = [_sibling(str(i), inputs=(("out", 0, 0),), est_bw_gbs=bw)
           for i, bw in enumerate((40, 45, 1, 90, 5))]
    assert len(_capture(*ops).epochs) == 1
    plan = _capture(*ops, peak_bw_gbs=100.0)
    assert [len(e.ops) for e in plan.epochs] == [2, 1, 1, 1]
    assert plan.plan_digest == _capture(*ops, peak_bw_gbs=100.0).plan_digest
    with pytest.raises(VerificationError, match="bandwidth"):
        _capture(replace(ops[0], est_bw_gbs=-1), peak_bw_gbs=100)
    with pytest.raises(VerificationError, match="bandwidth"):
        _capture(*ops, peak_bw_gbs=0)


def test_relaxed_scratch_reuse_waits_for_the_whole_wave():
    # Ending x early would manufacture a WAR. Ending y early would manufacture a WAW.
    ops = (_sibling("produce", outputs=(("x", 0, 0),)),
           _sibling("read", inputs=(("x", 0, 0),)),
           _sibling("write_y", outputs=(("y", 0, 0),)),
           _sibling("write_z", outputs=(("z", 0, 0),)),
           _sibling("read_z", inputs=(("z", 0, 0),), outputs=(("tail", 0, 1),)))
    plan = _capture(*(replace(op, sibling_group="") for op in ops), relax_barriers=True,
                    temps=dict(x=128, y=128, z=128, tail=128))
    verify_execution_plan(plan)
    assert [e.pre_barrier for e in plan.epochs] == [
        BarrierKind.NONE, BarrierKind.DEVICE_RAW, BarrierKind.NONE,
        BarrierKind.NONE, BarrierKind.DEVICE_RAW]
    assert [e.ops[0].bindings[-1].byte_offset for e in plan.epochs] == [0, 0, 128, 256, 0]
    assert plan.slots[-1].nbytes == 384


def test_relaxed_bandwidth_and_war_keep_earlier_writes_pending():
    ops = (_sibling("first", outputs=(("out", 0, 0, 16),), est_bw_gbs=40),
           _sibling("second", inputs=(("out", 16, 0, 16),), est_bw_gbs=45),
           _sibling("pace", est_bw_gbs=1),
           _sibling("new_read", inputs=(("out", 16, 0, 16),), est_bw_gbs=84),
           _sibling("war", outputs=(("out", 16, 0, 16),)),
           _sibling("read_first", inputs=(("out", 0, 0, 16),)))
    plan = _capture(*(replace(op, sibling_group="") for op in ops), slab=True,
                    relax_barriers=True, peak_bw_gbs=100)
    verify_execution_plan(plan)
    assert [e.pre_barrier for e in plan.epochs] == [
        BarrierKind.NONE, BarrierKind.BLIT_TO_DISPATCH, BarrierKind.NONE,
        BarrierKind.EXEC_WAR, BarrierKind.NONE, BarrierKind.EXEC_WAR, BarrierKind.DEVICE_RAW]
    assert plan.epochs[-1].barrier_slots == (1,)


def test_single_compute_copyback_overlaps_only_disjoint_summary():
    write = _sibling("produce", outputs=(("x", 0, 0),))
    summary = _sibling("pack_round_summary", inputs=(("x", 0, 0),))
    copies = tuple(("x", "out", i * 16) for i in range(4))
    opts = dict(temps={"x": 16}, lower_copybacks_compute=True, relax_barriers=True)
    plan = _capture(write, summary, copybacks=copies, **opts)
    verify_execution_plan(plan)
    assert plan.epochs[-2].ops[0].op_id == "pack_round_summary"
    assert plan.epochs[-1].pre_barrier is BarrierKind.NONE
    assert not plan.epochs[-1].concurrent
    assert len(plan.epochs[-1].ops[0].bindings) == 5
    conflict = replace(summary, outputs=(("out", 32, 1, 16),))
    ordered = _capture(write, conflict, copybacks=copies, **opts)
    assert ordered.epochs[-1].pre_barrier is BarrierKind.DEVICE_RAW
    assert ordered.epochs[-1].barrier_slots == (1,)
    pending = _capture(write, copybacks=copies, **opts)
    assert pending.epochs[-1].pre_barrier is BarrierKind.DEVICE_RAW
    assert pending.epochs[-1].barrier_slots == (2,)
    below = _capture(write, copybacks=(*copies[:3], ("x", "out", 52)), **opts)
    assert all(isinstance(op, CopyNode) for op in below.epochs[-1].ops)
    with pytest.raises(VerificationError, match="overlapping"):
        _capture(write, copybacks=(*copies, ("x", "out", 44)), **opts)
    with pytest.raises(VerificationError, match="destination"):
        _capture(write, copybacks=(*copies, ("x", "out", 256)), **opts)
    with pytest.raises(VerificationError, match="destination"):
        _capture(write, copybacks=(*copies, ("x", "slab", 0)), slab=True, **opts)


def test_tiled_copybacks_bind_arena_once_and_preserve_trailing_blits(ext):
    slots = [BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
             BufferSlot(1, "out", StorageClass.CTRL_IO, 256),
             BufferSlot(2, "slab", StorageClass.LTW_SLAB, 128)]
    temps, ops, copies = {}, [], []
    for i in range(31):
        name, dst = f"tmp{i}", f"state{i}"
        count = 1025 if i == 0 else 1
        temps[name] = count * 16
        slots.append(BufferSlot(3+i, dst, StorageClass.EPISODE_RW, count*16 + 16,
                                align=4 if i == 29 else 16))
        copies.append((name, dst, 4 if i == 30 else 16))
        entry = f"write_{count}"
        source = f"""#include <metal_stdlib>
using namespace metal;
kernel void {entry}(device uint4 *out [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]]) {{
    for (uint j = tid3.x; j < {count}u; j += 32u) out[j] = uint4(j + 1u);
}}"""
        op = _sibling(f"produce_{i}", outputs=((name, 0, 0),), uses_rcb=False)
        ops.append(replace(op, entry_name=entry, kernel_id=entry, msl_source=source))
    plan = capture_graph_to_execution_plan(
        1, ops, slots, temps, rcb_slot=0, out_slot=1, ltw_slab_slot=2, clear_ltw_after=True,
        copybacks=copies, lower_copybacks_compute=True, relax_barriers=True)
    verify_execution_plan(plan)
    _, produce, copy, release = plan.epochs
    assert produce.pre_barrier is BarrierKind.BLIT_TO_DISPATCH
    assert copy.concurrent and copy.pre_barrier is BarrierKind.DEVICE_RAW
    assert copy.barrier_slots == (len(slots),)
    small, large = copy.ops
    kernels = {k.kernel_id: k for k in plan.kernels}
    assert small.grid == (1, 1, 1) and large.grid == (30, 1, 1)
    assert kernels[small.kernel_id].source_key != kernels[large.kernel_id].source_key
    offsets = {op.op_id: op.bindings[0].byte_offset for op in produce.ops}
    for op, first, last in ((large, 0, 28), (small, 29, 29)):
        kernel = kernels[op.kernel_id]
        assert kernel.support_icb and not op.uses_rcb and op.threads == (256, 1, 1)
        src, *dests = op.bindings
        assert src.access is AccessMode.READ and src.slot_id == len(slots)
        assert src.byte_offset == offsets[f"produce_{first}"]
        assert src.byte_offset + src.nbytes == offsets[f"produce_{last}"] + 16
        assert [b.arg_index for b in op.bindings] == list(range(last - first + 2))
        assert [b.slot_id for b in dests] == list(range(3 + first, 4 + last))
        assert all(b.access is AccessMode.WRITE and b.byte_offset == 16 for b in dests)
        assert f"constant uint4 TILES[{op.grid[0]}]" in kernel.msl_source
        assert "uint3 tid3 [[thread_position_in_threadgroup]]" in kernel.msl_source
        assert "uint3 tg3 [[threadgroup_position_in_grid]]" in kernel.msl_source
    assert "uint4(1u, 1024u, 1024u, 1u)" in kernels[large.kernel_id].msl_source
    assert "uint4(1u, 0u, 0u, 1u)" in kernels[small.kernel_id].msl_source
    assert "packed_uint4 *dst1" in kernels[small.kernel_id].msl_source
    tail, clear = release.ops
    assert isinstance(tail, CopyNode) and tail.dst_off == 4 and tail.dst_slot == 33
    assert isinstance(clear, FillNode) and clear.slot_id == 2
    runner = Metal4Runner(ext=ext)
    compiled = runner.compile_buckets((plan,))
    if not isinstance(ext, _Metal):
        with runner.open_episode(compiled, EpisodeBindings()) as ep:
            ep.submit(1, make_rcb())
            for i, (name, _, off) in enumerate(copies):
                values = np.arange(1, 1 + temps[name] // 16, dtype="<u4").repeat(4)
                assert ep.read_slot_range(i + 3, off, temps[name]) == values.tobytes()


def _simulate(slots, ops, control, grids):
    """Execute the scalar synthetic operators using the translated binding offsets."""
    active = (np.arange(8) < control.active_M) & (np.array(control.anc) != -2)
    conv = (control.conv_cursor % 4) * 8
    kv = control.pos % control.max_ctx * 8

    def read(arg):
        return np.frombuffer(slots[arg["slot_id"]], dtype="<f4", offset=arg["byte_offset"])

    def put(target, values):
        target[:8] = np.where(active, values, 0)

    for op in ops:
        if op["kind"] != "launch":
            continue
        name = op["kernel_id"]
        args = sorted(op["bindings"], key=lambda b: b["arg_index"])
        x, y, *tail = map(read, args)
        if name == "embed":
            bias = ((control.pos & 65535) + (control.seed & 255) + (control.ltw_epoch & 255)
                    + control.bucket_M)
            put(tail[0], x[:8] + y[:256:32] + (np.array(control.tokens) & 65535) + bias)
        elif name in ("proj6", "proj6_gemv"):
            put(y, x[:8] + 1)
            put(tail[0], x[:8] + 2)
        elif name == "sliding_attn":
            put(y, x[:8] + control.ring_cursor)
        elif name == "global_attn_producer":
            groups = grids[op["op_id"]][0]
            assert groups == control.flash_splits
            y[:8*groups].reshape(groups, 8)[:] = np.where(active, x[:8] + np.arange(groups)[:, None], 0)
        elif name == "global_attn_merge":
            put(y, x[:8*control.flash_splits].reshape(-1, 8).max(axis=0) + 1)
        elif name == "postconv":
            put(tail[0][conv:], np.maximum(x[:8], y[:8]) + 2)
            put(tail[1][kv:], x[:8])
        elif name == "moe_up":
            put(tail[0], np.maximum(x[conv:conv+8], y[:8]) + 1)
        elif name == "tapmix":
            put(y[conv:], x[:8] + 1)
        elif name == "kv_scatter":
            put(y[kv:], x[conv:conv+8] + 1)
        elif name == "tap_join":
            put(tail[0], np.maximum(x[kv:kv+8], y[:8]) + 1)
        elif name in ("lm_head", "lm_head_gemv", "draft_tap"):
            put(y, x[:8] + 2)  # The last panel wins the head reduction.
        elif name == "finish":
            put(tail[0], np.maximum(x[:8], y[:8]) + 1)
        else:
            assert name in ("router", "moe_down", "draft_kv", "child_logits", "finish_gemv")
            put(y, x[:8] + 1)


@pytest.fixture(scope="module")
def plans():
    return build_target_draft_synthetic_buckets()


def test_bucket_topology_and_controls(plans):
    assert [p.bucket_m for p in plans] == [1, 4, 8]
    assert [p.plan_digest for p in plans] == [
        "2560ee9d41562f40f09b6425c4089365df89d5adc7f19e79acc950a75e3a2fc3",
        "f9151de51110867a9102db6742609a13f825f1f425c76d2af9c3708ee3624e5b",
        "06427007c33cda869b4f74cdb228f89e55273de792484eafced2c11e8471b966",
    ]
    for p in plans:
        ops = [op for e in p.epochs for op in e.ops if isinstance(op, LaunchNode)]
        counts = Counter(op.kernel_id for op in ops)
        assert counts["sliding_attn"] == 40 and counts["global_attn_producer"] == 8
        assert counts["global_attn_merge"] == 8 and counts["o_gate"] == 0
        assert [s.kind for s in p.segments] == ["blit", "icb"] + ["direct", "icb"] * 8
        direct = [op.kernel_id for s in p.segments if s.kind == "direct"
                  for e in p.epochs[s.start_epoch:s.end_epoch] for op in e.ops]
        assert direct == ["global_attn_producer", "global_attn_merge"] * 8
        pairs = Counter(tuple(op.kernel_id for op in e.ops) for e in p.epochs if e.concurrent)
        if p.bucket_m == 1:
            assert not pairs and counts["lm_head_gemv"] == 1 and counts["draft_tap"] == 0
        else:
            assert pairs == {("tapmix", "draft_tap"): 4, ("kv_scatter", "draft_kv"): 4,
                             ("child_logits", "lm_head"): 1}
            head = next(op for op in ops if op.kernel_id == "lm_head")
            assert head.grid == (1563 if p.bucket_m == 4 else 3126, 1, 1)
    serial, = build_target_draft_synthetic_buckets(
        widths=(4,), siblings=SiblingConfig(False, False, False), mode="direct_m4")
    assert not any(e.concurrent for e in serial.epochs)
    assert [s.kind for s in serial.segments] == ["blit", "direct"]
    split, = build_target_draft_synthetic_buckets(
        widths=(4,), siblings=SiblingConfig(split_proj6_ogate_parallel_attn=True,
                                           postconv_parallel_router=True))
    groups = Counter(frozenset(op.kernel_id for op in e.ops) for e in split.epochs if e.concurrent)
    assert groups[frozenset(("postconv", "router"))] == 48
    assert groups[frozenset(("o_gate", "sliding_attn"))] == 40
    assert groups[frozenset(("o_gate", "global_attn_producer"))] == 8


@pytest.fixture(params=["cpu", "native"])
def ext(request):
    if request.param == "cpu":
        return _Metal()
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or int(platform.mac_ver()[0].split(".")[0]) < 26):
        pytest.skip("requires Apple silicon and macOS 26+")
    module = load_metal4_ext()
    if not module.device_info()["supports_apple10"]:
        pytest.skip("requires Apple10")
    return module


@pytest.mark.parametrize("mode", ["hybrid_icb4", "direct_m4"])
def test_round_parity_and_inactive_poison(ext, plans, mode):
    runner = Metal4Runner(mode=mode, ext=ext)
    compiled = runner.compile_buckets(plans)
    producers = {p.bucket_m: [op.op_id for e in p.epochs for op in e.ops
                              if isinstance(op, LaunchNode) and op.kernel_id == "global_attn_producer"]
                 for p in plans}
    poisons = (np.nan, np.inf, -np.inf)
    for limit in (8, 3, 5):
        weights = np.arange(8, dtype="<f4")
        weights[limit:] = np.resize(poisons, 8-limit)
        with runner.open_episode(compiled, _weight(weights.tobytes())) as ep:
            assert ep.stats()["icb_count"] == (27 if mode == "hybrid_icb4" else 0)
            slab = plans[0].ltw_slab_slot
            slab_bytes = plans[0].slots[slab].nbytes
            ep.write_slot_bytes(slab, b"*" * slab_bytes)
            for pos in (0, 7, 1023, 1025, 2049, 4095):
                for step, m in enumerate((8, 1, 4, 8)):
                    active = min(m, limit)
                    rcb = make_rcb(pos=pos, seed=2351, active_M=active, bucket_M=m, ltw_epoch=step,
                                   tokens=range(3, 11), anc=range(-1, 7), conv_cursor=pos % 4,
                                   flash_splits=32 if pos >= 2048 else 20)
                    grids = {key: (rcb.flash_splits, 1, 1) for key in producers[m]}
                    ticket = ep.submit(m, rcb if step % 2 else rcb.pack(), sync=step != 2,
                                       profile=step == 2, grid_overrides=grids)
                    receipt = ep.wait(ticket)
                    assert receipt.ticket.completed and (receipt.gpu_ms is None) == (step != 2)
                    actual = np.frombuffer(ep.read_output(), dtype="<f4")
                    assert np.isfinite(actual).all() and not actual[active:].any()
                    expected = reference_synthetic_round(rcb, weights)
                    np.testing.assert_array_equal(actual.view("<u4"), expected.view("<u4"))
                    assert ep.read_slot_bytes(slab) == bytes(slab_bytes)
            assert ep.mlx_queue_crossings == 0 and ep.stats()["next_ticket"] == 24
        wipe = ep.wipe_receipt
        assert wipe.verified_zero and wipe.residency_detached and not wipe.quarantine_triggered
        assert wipe.allocation_count == wipe.verify_zero_status == 0
        assert wipe.wiped_bytes == 1024 + sum(s.nbytes for s in plans[0].slots if s.wipe_on_exit)
        assert not actual.any()  # Owned output views retain the wiped allocation.
    if isinstance(ext, _Metal):
        assert ext.compiles == 1 and ext.opens == ext.closes == 3


def test_shared_bucket_allocation_delta(ext, plans):
    """Compare hot bound programs after both sets of pipelines are compiled."""
    runner = Metal4Runner(ext=ext, mode="hybrid_icb4")
    single = runner.compile_buckets((plans[-1],))
    multi = runner.compile_buckets(plans)
    assert all(p.slots == single.plans[0].slots for p in plans)
    if isinstance(ext, _Metal):
        with runner.open_episode(multi, _weight(bytes(32))) as ep:
            assert len(ep.episode_capsule.slots) == len(plans[-1].slots)
            assert ep.stats()["icb_count"] == 27
        return

    # The command allocator receipt excludes Metal's private ICB allocations.
    import ctypes as ct
    metal = ct.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    objc = ct.CDLL("/usr/lib/libobjc.A.dylib")
    metal.MTLCreateSystemDefaultDevice.restype = ct.c_void_p
    device = metal.MTLCreateSystemDefaultDevice()
    assert device
    objc.sel_registerName.argtypes = [ct.c_char_p]
    objc.sel_registerName.restype = ct.c_void_p
    selector = objc.sel_registerName(b"currentAllocatedSize")
    objc.objc_msgSend.argtypes = [ct.c_void_p, ct.c_void_p]
    objc.objc_msgSend.restype = ct.c_size_t

    def bytes_bound(program):
        before = objc.objc_msgSend(device, selector)
        with runner.open_episode(program, _weight(bytes(32))) as ep:
            assert ep.stats()["icb_count"] == 9 * len(program.plans)
            return objc.objc_msgSend(device, selector) - before

    try:
        bytes_bound(multi)
        base = bytes_bound(single)
        shared = bytes_bound(multi)
        assert base > 0 and shared > 0 and shared - base < 2 * 1024**2
    finally:
        objc.objc_release.argtypes = [ct.c_void_p]
        objc.objc_release.restype = None
        objc.objc_release(device)


def test_packed_rcb_validation_and_hw_profile_and_bounded_recent():
    import struct
    ext = _Metal()
    runner = Metal4Runner(ext=ext)
    compiled = runner.compile_buckets((_small(),))
    with runner.open_episode(compiled, _weight(bytes(32))) as session:
        # max_ctx == 0 rejected even on raw 256-byte packed RCB
        bad_ctx = struct.pack("<3Q10I8i8i8I8H80x", 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                              0, *([-1] * 7), -1, *([-2] * 7), *([0] * 8), *([0] * 8))
        with pytest.raises(ValueError, match="RCB"):
            session.submit(1, bad_ctx)
        # Nonzero trailing padding rejected
        good = bytearray(make_rcb(bucket_M=1, active_M=1).pack())
        good[-1] = 1
        with pytest.raises(ValueError, match="padding|lane"):
            session.submit(1, bytes(good))
        # profile="hw" yields hw_gpu_ms without agx_gpu_ms feedback
        t_hw = session.submit(1, make_rcb(bucket_M=1, active_M=1).pack(), profile="hw")
        r_hw = session.wait(t_hw)
        assert r_hw.gpu_ms == 1.25 and r_hw.agx_gpu_ms is None
        # Bounded _recent retention (<= 64 entries)
        for i in range(80):
            session.submit(1, make_rcb(pos=i, bucket_M=1, active_M=1).pack())
        assert len(session._recent) <= 64
