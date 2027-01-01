"""Multistream Metal 4 control ABI, plan verification and synthetic device replay."""
from contextlib import contextmanager
from dataclasses import replace
import math
from pathlib import Path
import platform
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from selkie.backends.metal4.build_ext import load_metal4_ext
from selkie.backends.metal4.inkling_ms_plan import (
    InklingMSConfig, InklingMSCtrl, InklingMSWeights, InklingMSWipeCtrl,
    InklingMultiStreamEngine, InklingMultiStreamEpisode, InklingMSOut, build_inkling_ms_plans,
)
from selkie.backends.base import WipeReceipt
from selkie.backends.metal4.runner import Metal4Runner, plan_to_ext_specs
from selkie.lower.execution_plan import BarrierKind, StorageClass
from selkie.sim import MultiStreamSpec, SelkieSim
from selkie.target import SYNTHETIC_M5U_PROFILE


_WIDTHS = (1, 3, 4, 8, 16)
_SPARSE = (0, 2, 7, 13)
_MASK = sum(1 << i for i in _SPARSE)
_STARTS = (0, 1, 15, 16, 31, 32, 33, 17, 3, 14, 19, 30, 35, 47, 52, 59)
_CTX = 64
_WINDOW = 32


def test_control_layout_and_sparse_compaction():
    ctrl = InklingMSCtrl(B_bucket=16, active_mask=_MASK, pos=_STARTS,
                         token=tuple(range(101, 117)), max_ctx=_CTX)
    raw = ctrl.pack()
    assert len(raw) == 640
    assert InklingMSCtrl.unpack(raw) == ctrl
    assert struct.unpack_from("<7I", raw, 4) == (16, 4, _MASK, 0, 0, 0, _CTX)
    assert raw[32:64] == bytes(32)
    assert ctrl.active_count == 4
    assert struct.unpack_from("<16I", raw, 64) == ctrl.compact_to_slot == _SPARSE + (0,) * 12
    for slot in range(16):
        assert struct.unpack_from("<Ii", raw, 128 + 32 * slot) == (_STARTS[slot], 101 + slot)
    for changes in (dict(B_bucket=2), dict(active_mask=1 << 16), dict(active_mask=0),
                    dict(pos=_STARTS[:-1]), dict(token=(1,) * 17)):
        with pytest.raises(ValueError):
            replace(ctrl, **changes).pack()
    with pytest.raises(ValueError):
        InklingMSCtrl.unpack(raw[:-1])


def test_wipe_control_layout():
    ctrl = InklingMSWipeCtrl(wipe_mask=_MASK, wipe_prefix_flag=1, wipe_seq=91)
    raw = ctrl.pack()
    assert len(raw) == 128 and InklingMSWipeCtrl.unpack(raw) == ctrl
    assert raw == struct.pack("<III116x", _MASK, 1, 91)
    promote = InklingMSWipeCtrl(op_code=1, src_slot=13, prefix_len=37)
    assert promote.pack() == struct.pack("<24x4I88x", 1, 13, 0, 37)
    assert InklingMSWipeCtrl.unpack(promote.pack()) == promote
    with pytest.raises(ValueError):
        replace(ctrl, wipe_mask=1 << 16).pack()


@pytest.fixture(scope="module")
def tiny():
    return InklingMSConfig(
        d_model=256, vocab_size=509, n_layers=4, loop_start=1, loop_end=3,
        loop_passes=3, n_heads=6, kv_heads=2, head_dim=128, n_experts=16,
        top_k=8, expert_dim=128, mxfp8_start_layer=3, sliding_window=_WINDOW,
        n_layers_per_attn_res_block=2, layer_types=("hybrid_sliding", "global") * 2,
        dynamic_conv_layers=(1, 3), has_conv_bias=True,
    )


@pytest.fixture(scope="module")
def weights(tiny):
    return InklingMSWeights.synthetic(tiny, seed=1)


def test_synthetic_weights(tiny, weights):
    assert weights.tensors
    assert all(isinstance(a, np.ndarray) and a.size and a.flags.c_contiguous
               for a in weights.tensors.values())
    assert all(np.isfinite(a).all() for a in weights.tensors.values()
               if np.issubdtype(a.dtype, np.floating))
    other = InklingMSWeights.synthetic(tiny, seed=2, force_routes=True)
    assert other.tensors.keys() == weights.tensors.keys()
    assert any(not np.array_equal(a, other.tensors[k]) for k, a in weights.tensors.items())
    assert not other.tensors["0.router"].any()
    with pytest.raises(ValueError, match="limited"):
        InklingMSWeights.synthetic(InklingMSConfig())


@pytest.fixture(scope="module")
def full_plans():
    # Shape-only. Binding this plan would require production-size weights.
    return build_inkling_ms_plans(InklingMSConfig(), max_ctx=4096, shared_prefix_cap=64)


def test_production_tape_counts_in_simulator():
    plans = build_inkling_ms_plans(InklingMSConfig(), max_ctx=4096)
    assert "inkling_ms_prefix_copy" not in plans
    sim = SelkieSim(SYNTHETIC_M5U_PROFILE, runtime="m4_direct")
    for width in _WIDTHS:
        plan, = plans[f"inkling_ms_b{width}"]
        counts = dict(dispatches=sum(len(e.ops) for e in plan.epochs),
                      barriers=sum(e.pre_barrier != BarrierKind.NONE for e in plan.epochs))
        assert counts == dict(dispatches=833, barriers=832)
        spec = MultiStreamSpec(width, max_ctx=4096)
        report = sim.simulate_multistream(spec, tape_counts=counts)
        empty = sim.simulate_multistream(spec, tape_counts=dict(dispatches=0, barriers=0))
        clock = sim.simulate_tape_round(empty.hw_gpu_ms, **counts, segments=0, M=spec.M,
                                        domain=spec.domain, E_L=spec.E_L)
        assert report.wall_ms == pytest.approx(clock["wall_ms_per_round"])
        assert report.wall_ms > empty.wall_ms


def test_all_native_plans_and_slots(full_plans):
    expected = {f"inkling_ms_b{b}{suffix}" for b in _WIDTHS for suffix in ("", "_shared")}
    assert set(full_plans) == expected | {"inkling_ms_wipe_slot", "inkling_ms_prefix_copy"}
    kernels, buckets = plan_to_ext_specs((), named_plans=full_plans)
    assert kernels and len(buckets) == 12
    slots = full_plans["inkling_ms_b1"][0].slots
    assert [s.name for s in slots[1:9]] == [
        "inkling_ms_ctrl", "inkling_ms_wipe_ctrl", "kv_slid", "kv_glob", "conv_hist",
        "scratch", "shared_kv_slid", "shared_kv_glob",
    ]
    assert [s.nbytes for s in slots[:3]] == [256, 640, 128]
    assert slots[3].shape == (16, 40, 2, 8, 1024, 128)
    assert slots[4].shape == (16, 8, 2, 8, 4096, 128)
    assert slots[5].shape == (16, 48, 3, 6656)
    assert slots[6].shape == (slots[6].nbytes,)
    assert slots[6].storage is StorageClass.SCRATCH_TEMP
    hist = slots[9]
    assert hist.name == "shared_conv_hist" and hist.storage is StorageClass.EPISODE_RW
    assert hist.shape == slots[5].shape[1:] and hist.dtype == "float32"
    assert hist.align == 128 and hist.wipe_on_exit
    assert all(s.storage is StorageClass.WEIGHT_RO for s in slots[10:])
    for (plan,) in full_plans.values():
        assert plan.slots == slots
        assert (plan.rcb_slot, plan.out_slot) == (0, 1)
        assert set(plan.wipe_slots) == set(range(10))
        assert all(segment.kind == "direct" for segment in plan.segments)
        assert all(len(op.bindings) <= 30 for epoch in plan.epochs for op in epoch.ops)
    wipe, = full_plans["inkling_ms_wipe_slot"]
    copy, = full_plans["inkling_ms_prefix_copy"]
    assert [op.kernel_id for e in copy.epochs for op in e.ops] == ["ms_prefix_copy"]
    for e in wipe.epochs:
        op, = e.ops
        assert op.grid[1] == 20 and {b.slot_id for b in op.bindings} == set(range(2, 10))
    assert len(wipe.epochs) == 2 and wipe.epochs[1].pre_barrier is BarrierKind.DEVICE_RAW
    for b, sk in zip(_WIDTHS, (6, 4, 4, 4, 2)):
        plan, = full_plans[f"inkling_ms_b{b}"]
        ops = [op for epoch in plan.epochs for op in epoch.ops]
        assert sum(op.kernel_id == "ms_messages" for op in ops) == 2
        assert sum(op.kernel_id == "ms_sliding" for op in ops) == 40
        assert sum(op.kernel_id == "ms_glob_splits" for op in ops) == 8
        sg = 4 if b in (3, 8) else 8
        assert sum(op.kernel_id == f"ms_proj6_sg{sg}" for op in ops) == 48
        assert {op.grid[1] for op in ops if op.kernel_id == f"ms_oproj_sg{sg}"} == {sk}


@pytest.mark.parametrize("production", (False, True))
def test_offline_metal_library(production, tiny, full_plans):
    """Compile the exact program even on headless hosts without a Metal device."""
    if sys.platform != "darwin" or not shutil.which("xcrun"):
        pytest.skip("requires the Apple Metal compiler")
    if subprocess.run(["xcrun", "--find", "metal"], capture_output=True).returncode:
        pytest.skip("Metal compiler toolchain is not installed")
    plans = full_plans if production else build_inkling_ms_plans(tiny, max_ctx=64, shared_prefix_cap=40)
    sources = {k.msl_source for (plan,) in plans.values() for k in plan.kernels}
    source, = sources
    for (plan,) in plans.values():
        for kernel in plan.kernels:
            assert f"kernel void {kernel.entry_name}(" in source
    with tempfile.TemporaryDirectory() as cache:
        subprocess.run(["xcrun", "metal", "-std=metal4.1", "-fno-fast-math", "-fmodules-cache-path="+cache,
                        "-x", "metal", "-c", "-", "-o", "/dev/null"],
                       input=source.encode(), timeout=9, check=True)


class _ControlSession:
    """Exercise host control and error handling without emulating any shader math."""

    def __init__(self):
        self.closed = False
        self.calls = []
        self.data = {}
        self.fail = None
        self.last_receipt = None

    @contextmanager
    def open_episode(self, compiled, bindings):
        plan = compiled.plans[0]
        self.slots = plan.slots
        try:
            yield self
        finally:
            self.closed = True
            ids = plan.wipe_slots
            size = sum(s.nbytes for s in plan.slots if s.slot_id in ids)
            self.wipe_receipt = WipeReceipt(ids[:-1] if self.fail == "coverage" else ids,
                                            True, True, size - int(self.fail == "short"))

    def write_slot_bytes(self, slot, data):
        self.data[slot] = data

    def read_slot_bytes(self, slot):
        return self.data[slot]

    def write_slot_range(self, slot, offset, data):
        if (slot == 1 and self.fail == "clear") or (slot == 4 and self.fail == "import"):
            raise OSError("transfer failed")
        if slot not in self.data:
            self.data[slot] = bytearray(self.slots[slot].nbytes)
        if isinstance(self.data[slot], bytes):
            self.data[slot] = bytearray(self.data[slot])
        self.data[slot][offset:offset+len(data)] = data

    def read_slot_range(self, slot, offset, size):
        return bytes(self.data[slot][offset:offset+size])

    def read_output(self):
        return self.data[1]

    def submit(self, m, rcb, *, plan_kind, sync, profile=False):
        assert m == 1 and sync
        self.calls.append(plan_kind)
        self.last_receipt = SimpleNamespace(profile=profile, kind=plan_kind)
        if plan_kind == "inkling_ms_wipe_slot":
            req = InklingMSWipeCtrl.unpack(self.data[2])
            # Mirror the selection on resident test buffers only.
            for slot in (3, 4, 5, 6, 7, 8, 9):
                if slot not in self.data:
                    continue
                buf = self.data[slot]
                if slot < 6:
                    stride = len(buf) // 16
                    for s in range(16):
                        if req.wipe_mask >> s & 1:
                            buf[s*stride:(s+1)*stride] = bytes(stride)
                elif slot == 6 or req.wipe_prefix_flag:
                    buf[:] = bytes(len(buf))
            self.data[2] = replace(req, wipe_nonzero_u64=(1 << 55) if self.fail == "bits" else 0,
                                   verified_seq=req.wipe_seq - int(self.fail == "stale")).pack()
        elif plan_kind == "inkling_ms_prefix_copy":
            req = InklingMSWipeCtrl.unpack(self.data[2])
            if self.fail == ("promote" if req.op_code == 1 else "clone"):
                raise OSError("transfer failed")
        elif self.fail != "skip":
            ctrl = InklingMSCtrl.unpack(self.data[1])
            tokens = tuple(11 if ctrl.active_mask >> s & 1 else -1 for s in range(16))
            self.data[1] = replace(ctrl, out_token=tokens).pack()


@pytest.fixture(scope="module")
def control_plan(tiny):
    return build_inkling_ms_plans(tiny, max_ctx=_CTX, shared_prefix_cap=40)["inkling_ms_b1"][0]


@pytest.fixture
def ep(tiny, control_plan):
    engine = SimpleNamespace(slots=control_plan.slots, runner=_ControlSession(), bindings={}, rcb=None,
                             compiled=SimpleNamespace(plans=(control_plan,)), shared_prefix_cap=40,
                             config=tiny, max_ctx=_CTX)
    episode = InklingMultiStreamEpisode(engine)
    try:
        yield episode
    finally:
        if not episode.session.closed:
            episode.close()


@pytest.mark.parametrize("failure", ("bits", "stale"))
def test_noop_and_failed_wipe_cannot_release_slot(tiny, ep, failure):
    session = ep.session
    ep.admit_slot(7, pos=32)
    before = (session.calls.copy(), session.data.copy(), ep.positions.copy(), ep.seq)
    assert ep.step(None, active_mask=0) == InklingMSOut()
    assert (session.calls, session.data, ep.positions, ep.seq) == before
    with pytest.raises(ValueError):
        ep.step({7: tiny.vocab_size})
    with pytest.raises(ValueError):
        ep.step({0: 5}, active_mask=1)
    ep.step({7: 1})
    assert session.calls[-1] == "inkling_ms_b1" and ep.positions[7] == 33
    session.fail = failure
    with pytest.raises(RuntimeError, match="wipe failed"):
        ep.retire_slot(7)
    assert session.closed
    with pytest.raises(RuntimeError, match="closed"):
        ep.admit_slot(7)


@pytest.fixture(scope="module")
def adapter():
    # The standalone bridge script lives outside the public Selkie package.
    pytest.skip("standalone monorepo bridge script not present")


def test_terminal_config(tiny):
    assert InklingMSConfig().terminal_tokens == (199998, 199999, 200006)
    assert InklingMSConfig(vocab_size=200006).terminal_tokens == tiny.terminal_tokens == ()
    for bad in (-1, tiny.vocab_size, True, 1.0):
        with pytest.raises(ValueError, match="terminal"):
            replace(tiny, terminal_tokens=(bad,))


@pytest.mark.parametrize("bad", (False, True, 199998, 199999, 200006))
def test_document_boundary_rejected_before_mutation(ep, adapter, bad):
    ep.engine.config = InklingMSConfig()
    ep.admit_slot(2)
    ep.admit_slot(7)
    ep.step({2: 3, 7: 4})

    def snapshot():
        return (ep.positions.copy(), ep.active_mask, ep.seq, ep.session.calls.copy(),
                {s: bytes(data) for s, data in ep.session.data.items()})

    before = snapshot()
    with pytest.raises(ValueError):
        ep.step({2: 1, 7: bad})
    assert snapshot() == before
    with pytest.raises(ValueError):
        adapter._prompt(ep.engine, [1, bad])
    with pytest.raises(ValueError):
        adapter.prefill_to_stream(ep, 9, [1, bad])
    assert snapshot() == before and not ep.session.closed


@pytest.mark.parametrize("failure", ("clear", "promote", "clone"))
def test_failed_maintenance_invalidates_episode(ep, failure):
    ep.admit_slot(7)
    ep.step({7: 1})
    if failure == "clone":
        ep.install_shared_prefix(7, 1, (2,))
    ep.session.fail = failure
    with pytest.raises(OSError, match="transfer failed"):
        if failure == "clear":
            ep.retire_slot(7)
        elif failure == "promote":
            ep.install_shared_prefix(7, 1, (2,))
        else:
            ep.admit_slot(3)
    assert ep.session.closed is True


def test_decode_receipt_survives_maintenance(ep):
    assert ep.last_receipt is None
    ep.admit_slot(3)
    ep.step({3: 42}, profile="hw")
    receipt = ep.last_receipt
    assert receipt.profile == "hw" and receipt.kind == "inkling_ms_b1"
    ep.install_shared_prefix(3, 1, (7,))
    for i in (6, 7, 8, 9):
        ep.session.data[i] = bytearray([1]) * ep.slots[i].nbytes
    ep.retire_slot(7)
    assert not any(ep.session.read_slot_bytes(6))
    assert all(any(ep.session.read_slot_bytes(i)) for i in (7, 8, 9))
    ack = ep.clear_prefix()
    assert ack.wipe_mask == 0 and ack.wipe_prefix_flag == 1
    assert ack.wipe_seq == ack.verified_seq > 0 and ack.wipe_nonzero_u64 == 0
    assert all(not any(ep.session.read_slot_bytes(i)) for i in (7, 8, 9))
    assert ep.last_receipt is receipt and ep.session.last_receipt is not receipt


@pytest.mark.parametrize("failure", ("short", "coverage"))
def test_incomplete_teardown_receipt(ep, failure):
    ep.session.fail = failure
    with pytest.raises(RuntimeError, match="teardown failed"):
        ep.close()


def test_missing_output_write_invalidates_episode(ep):
    ep.admit_slot(7, pos=3)
    ep.session.fail = "skip"
    before = ep.positions.copy()
    with pytest.raises(RuntimeError, match="Invalid native step output"):
        ep.step({7: 1})
    assert ep.session.closed is True and ep.positions == before and ep.seq == 0


@pytest.mark.parametrize(("offset", "fmt", "bad"), (
    (4, "I", 3), (12, "I", 2), (24, "I", 8), (64, "I", 1), (128, "I", 8),
    (148, "i", 509), (152, "f", math.nan), (156, "I", 1), (156, "I", 2),
    (180, "i", 0), (188, "I", 1),
))
def test_corrupt_native_output(ep, monkeypatch, offset, fmt, bad):
    ep.admit_slot(0)

    def corrupt():
        data = bytearray(ep.session.data[1])
        struct.pack_into("<" + fmt, data, offset, bad)
        return data

    monkeypatch.setattr(ep.session, "read_output", corrupt)
    with pytest.raises(RuntimeError, match="Invalid native step output"):
        ep.step([1])
    assert ep.session.closed and ep.seq == ep.positions[0] == 0


@pytest.fixture
def cache(tiny):
    c = tiny
    cfg = SimpleNamespace(layer_types=c.layer_types, loop_layer_index_start=c.loop_start,
                          loop_layer_index_end=c.loop_end, loop_num_passes=c.loop_passes,
                          sliding_window_size=c.sliding_window)
    groups = tuple(tuple(v for v, i in enumerate(c.visits) if c.sliding(i) == sliding)
                   for sliding in (True, False))
    state = []
    for group, capacity in zip(groups, (_WINDOW + 4, 48)):
        slab = np.zeros((len(group), 2, c.kv_heads, capacity, 128), np.uint8)
        for t in range(39):
            slab[..., t % capacity, :] = t + 1
        state.append(slab)
    for i, width in enumerate((c.kv_width, c.kv_width, c.d_model, c.d_model) * len(c.visits)):
        state.append(np.full((1, 7, width), i * 10, np.float32) + np.arange(7, dtype=np.float32)[None, :, None])
    return SimpleNamespace(_use_fp8=True, _closed=False, _pending_verify_m=None, batch_size=1,
                           length=39, max_len=48, max_verify_tokens=4, teacher=SimpleNamespace(config=cfg),
                           _kv_groups=groups, _kv_group_sliding=(True, False), _state=state,
                           _history_indices={3: list(range(2, len(state)))}, _path_history=False,
                           _hist_offset=np.array([2]), _conv_cursor=np.array([1, 4, 6]))


@pytest.mark.parametrize("path", (False, True))
def test_import_wrapped_fp8_cache(ep, adapter, cache, path):
    cache._path_history = path
    adapter.install_prefilled_cache(ep, 13, cache)
    assert ep.positions[13] == 39 and ep.active_mask == 1 << 13
    sliding, glob, hist = ep.read_state(13)
    for data, capacity, start in ((sliding, _WINDOW, 7), (glob, _CTX, 0)):
        expected = np.zeros(capacity, np.uint8)
        for t in range(start, 39):
            expected[t % capacity] = t + 1
        assert (_kv_rows(data, capacity) == expected[None, :, None]).all()
    rows = [1, 4, 6] if path else [2, 3, 4]
    visits = np.frombuffer(hist, np.float32).reshape(-1, 3, ep.engine.config.conv_width)
    for i, visit in enumerate(visits):
        parts = cache._state[2 + 4*i:6 + 4*i]
        np.testing.assert_array_equal(visit, np.concatenate([p[0, rows] for p in parts], axis=1))


def test_cache_promotion(ep, adapter, cache):
    adapter.install_shared_prefix_from_cache(ep, cache, (13, 2))
    assert ep.prefix_len == ep.positions[13] == ep.positions[2] == 39
    assert ep.active_mask == (1 << 13) | (1 << 2)
    assert ep.session.calls.count("inkling_ms_prefix_copy") == 3


def test_cache_validation_and_transfer_failure(ep, adapter, cache):
    for change in (dict(_use_fp8=False), dict(_closed=True), dict(_pending_verify_m=1),
                   dict(batch_size=2), dict(length=0), dict(length=_CTX), dict(_kv_groups=()),
                   dict(_hist_offset=np.array([5])), dict(_state=cache._state[:-1]),
                   dict(_state=[cache._state[0][:, :, :, :-1], *cache._state[1:]])):
        with pytest.raises(ValueError):
            adapter.install_prefilled_cache(ep, 7, SimpleNamespace(**(vars(cache) | change)))
        assert not ep.active_mask and not ep.session.closed and set(ep.session.data) == {2}
    ep.session.fail = "import"
    with pytest.raises(OSError, match="transfer failed") as exc_info:
        adapter.install_prefilled_cache(ep, 7, cache)
    assert ep.session.closed
    tb = exc_info.value.__traceback__
    while tb is not None:
        for name, val in tb.tb_frame.f_locals.items():
            assert not (isinstance(val, bytes) and len(val) > 64 and any(val)), f"unwiped bytes in {name}"
            if name in ("kv_stage", "packed", "buf") and isinstance(val, np.ndarray):
                assert not val.any(), f"unwiped staging array {name}"
        tb = tb.tb_next


def test_loopmix_fallback_requires_exact_bf16(adapter):
    # Dropping the low 16 bits preserves exactly the same set of FP32
    # numbers as BF16 rounding. The test only needs the round-trip check.
    class Tensor(np.ndarray):
        def astype(self, dtype):
            if dtype == np.uint16:
                return (self.view(np.uint32) >> 16).view(np.ndarray).astype(np.uint16).view(Tensor)
            return (self.view(np.ndarray).astype(np.uint32) << 16).view(np.float32)

    mx = SimpleNamespace(bfloat16=np.uint16, float32=np.float32, all=np.all, isfinite=np.isfinite)
    exact = np.array([0., -1.5, 1.0078125], np.float32).view(Tensor)
    packed = adapter._loopmix_bf16(mx, exact)
    assert packed.dtype == mx.bfloat16 and adapter._loopmix_bf16(mx, packed) is packed
    for bad in (1.0001, math.inf, math.nan):
        with pytest.raises(ValueError, match="BF16"):
            adapter._loopmix_bf16(mx, np.array([bad], np.float32).view(Tensor))


@pytest.fixture(scope="module")
def runner():
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or int(platform.mac_ver()[0].split(".")[0]) < 26):
        pytest.skip("requires Apple silicon and macOS 26+")
    ext = load_metal4_ext()
    info = ext.device_info()
    if not (info["supports_metal4"] and info["supports_apple10"]):
        pytest.skip("requires an accessible Apple10 Metal 4 device")
    return Metal4Runner(ext=ext)


@pytest.fixture(scope="module")
def engine(runner, weights):
    return InklingMultiStreamEngine(weights, max_ctx=_CTX, shared_prefix_cap=40, runner=runner)


def _result(out, slot):
    score = out.out_score[slot]
    assert not out.nonfinite[slot] and math.isfinite(score)
    assert 0 <= out.out_token[slot] < 509
    return out.out_token[slot], struct.pack("<f", score)


def _token(slot, step):
    # All inputs are predetermined, independent of sampled tokens.
    return (43 * slot + 71 * step + 19) % 509


def _single(engine, slot, start):
    with engine.open_episode() as ep:
        ep.admit_slot(0, pos=start)
        for step in range(5):
            out = ep.step([_token(slot, step)], bucket=1)
            yield _result(out, 0), ep.read_state(0)


def _compare_batch(engine, active, width, *, poison=False):
    refs = {s: list(_single(engine, s, _STARTS[s])) for s in active}
    mask = sum(1 << s for s in active)
    with engine.open_episode() as ep:
        for s in active:
            ep.admit_slot(s, pos=_STARTS[s])
        inactive = set(range(16)) - set(active)
        if poison:
            for i in (3, 4, 5):
                stride = ep.slots[i].nbytes // 16
                data = b"\xff" * stride if i != 5 else (
                    struct.pack("<ff", math.nan, math.inf) * (stride // 8))
                for s in inactive:
                    ep.session.write_slot_range(i, s * stride, data)
            before = {s: ep.read_state(s) for s in inactive}
        for step in range(5):
            positions = [_STARTS[s] + step if s in active else 0x7fffffff for s in range(16)]
            tokens = [_token(s, step) if s in active else 0x7fffffff for s in range(16)]
            out = ep.step(tokens, positions=positions, active_mask=mask, bucket=width)
            for s in active:
                result, state = refs[s][step]
                assert _result(out, s) == result, (s, step)
                assert ep.read_state(s) == state, (s, step)
                assert ep.positions[s] == positions[s] + 1
            if poison:
                for s in inactive:
                    assert (out.out_token[s], out.out_score[s], out.nonfinite[s]) == (-1, 0., 0)
                    assert ep.read_state(s) == before[s], (s, step)
        assert ep.external_queue_crossings == 0


def _kv_rows(raw, capacity):
    # The private slot contains [visit, K/V, kv_head, position, channel].
    return np.frombuffer(raw, np.uint8).reshape(-1, capacity, 128)


def _compare_shared(shared, private, slot, prefix, step):
    slid, glob, conv = shared.read_state(slot)
    other_slid, other_glob, other_conv = private.read_state(slot)
    assert conv == other_conv
    for a, b, capacity in ((slid, other_slid, _WINDOW), (glob, other_glob, _CTX)):
        np.testing.assert_array_equal(_kv_rows(a, capacity)[:, step % capacity],
                                      _kv_rows(b, capacity)[:, (prefix + step) % capacity])


# The parent project does not register backend-specific pytest markers.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", pytest.PytestUnknownMarkWarning)
    apple10 = pytest.mark.apple10


@apple10
class TestApple10:
    def test_compile_all_production_shapes(self, runner, full_plans):
        compiled = runner.compile_buckets((), mode="direct_m4", named_plans=full_plans)
        assert len(compiled.plans) == 12

    @pytest.mark.parametrize("width", _WIDTHS[1:])
    def test_independent_single_streams(self, engine, width):
        _compare_batch(engine, range(width), width)

    def test_sparse_inactive_poison(self, engine):
        _compare_batch(engine, _SPARSE, 16, poison=True)

    def test_active_nonfinite_is_local(self, engine):
        with engine.open_episode() as ep:
            ep.admit_slot(0)
            ep.admit_slot(1)
            stride = ep.slots[5].nbytes // 16
            ep.session.write_slot_range(5, stride, struct.pack("<f", math.nan)* (stride//4))
            out = ep.step([19, 19], bucket=3)
            assert out.nonfinite[1] == 1 and out.out_token[1] == -1
            actual = _result(out, 0), ep.read_state(0)
        with engine.open_episode() as ep:
            ep.admit_slot(0)
            assert actual == (_result(ep.step([19]), 0), ep.read_state(0))

    @pytest.mark.parametrize("count", range(1, 17))
    def test_repeated_experts(self, engine, count):
        # Equal initial histories and equal tokens force identical routes at
        # every layer, while still exercising the nonconstant router weights.
        with engine.open_episode() as single, engine.open_episode() as batch:
            single.admit_slot(0)
            for s in range(count):
                batch.admit_slot(s)
            reference = _result(single.step([101], bucket=1), 0)
            state = single.read_state(0)
            out = batch.step([101] * count, bucket=16)
            for s in range(count):
                assert _result(out, s) == reference
                assert batch.read_state(s) == state
            runs = batch.route_runs()
            covered = []
            totals = {}
            for expert, start, length in runs:
                assert 0 <= expert < 16 and 1 <= length <= 8
                totals[expert] = totals.get(expert, 0) + length
                covered.extend(range(start, start + length))
            assert sorted(covered) == list(range(8 * count))
            assert list(totals.values()) == [count] * 8

    def test_ties_and_raw_nonfinite(self, runner, tiny):
        tied = InklingMSWeights.synthetic(tiny, seed=3, force_routes=True)
        tied.tensors["head"].fill(0)
        # Fill the padding with nonzero coefficients outside the live vocabulary.
        tied.tensors["head"][-1, :, -3:] = 127
        engine = InklingMultiStreamEngine(tied, max_ctx=_CTX, runner=runner)
        with engine.open_episode() as ep:
            ep.admit_slot(0)
            out = ep.step([77])
            assert _result(out, 0) == (0, struct.pack("<f", 0.))
            assert ep.route_runs() == tuple((e, e, 1) for e in range(8))
        # No nonfinite vocabulary score may disappear inside the softcap.
        tied.tensors["head_scale"][75] = np.inf
        engine = InklingMultiStreamEngine(tied, max_ctx=_CTX, runner=runner)
        with engine.open_episode() as ep:
            ep.admit_slot(0)
            out = ep.step([77])
            assert out.nonfinite[0] and out.out_token[0] == -1

    @pytest.mark.parametrize("width", [4, 16])
    @pytest.mark.parametrize("prefix", [32, 37])
    def test_shared_prefix(self, engine, width, prefix):
        with engine.open_episode() as shared, engine.open_episode() as private:
            shared.admit_slot(0)
            for step in range(prefix):
                shared.step([_token(0, step)], bucket=1)
            initial = shared.read_state(0)
            for s in range(width):
                private.admit_slot(s, pos=prefix)
                for i, data in enumerate(initial, 3):
                    private.session.write_slot_range(i, s * len(data), data)
            shared.install_shared_prefix(0, prefix, tuple(range(width)))
            snapshot = [shared.session.read_slot_bytes(i) for i in (7, 8, 9)]
            assert snapshot[0] == initial[0] and snapshot[2] == initial[2]
            global_rows = _kv_rows(snapshot[1], engine.shared_prefix_cap)
            np.testing.assert_array_equal(global_rows[:, :prefix], _kv_rows(initial[1], _CTX)[:, :prefix])
            assert not global_rows[:, prefix:].any() and all(any(data) for data in snapshot)
            for step in range(5):
                tokens = [_token(s, prefix + step) for s in range(width)]
                actual = shared.step(tokens, bucket=width)
                expected = private.step(tokens, bucket=width)
                for s in range(width):
                    assert _result(actual, s) == _result(expected, s)
                    _compare_shared(shared, private, s, prefix, step)
            assert [shared.session.read_slot_bytes(i) for i in (7, 8, 9)] == snapshot
            shared.retire_slot(0)
            shared.admit_slot(0)
            assert shared.positions[0] == prefix
            assert shared.read_state(0)[2] == initial[2]
            assert [shared.session.read_slot_bytes(i) for i in (7, 8, 9)] == snapshot
            for s in range(width):
                shared.retire_slot(s)
            wipe = shared.clear_prefix()
            assert wipe.wipe_prefix_flag == 1 and wipe.wipe_nonzero_u64 == 0
            assert wipe.verified_seq == wipe.wipe_seq > 0 and shared.prefix_len == 0
            for i in (7, 8, 9):
                assert shared.session.read_slot_bytes(i) == bytes(shared.slots[i].nbytes)

    def test_retire_and_reuse(self, engine):
        with engine.open_episode() as ep:
            for s in range(4):
                ep.admit_slot(s)
            first = ep.step([11, 29, 73, 43], bucket=4)
            old = [ep.read_state(s) for s in range(4)]
            assert all(any(part) for part in old[2])
            assert any(ep.session.read_slot_bytes(6))
            wipe = ep.retire_slot(2)
            assert ep.session.read_slot_bytes(6) == bytes(ep.slots[6].nbytes)
            assert wipe.wipe_nonzero_u64 == 0 and wipe.verified_seq == wipe.wipe_seq > 0
            assert ep.read_state(2) == tuple(bytes(len(part)) for part in old[2])
            for s in (0, 1, 3):
                assert ep.read_state(s) == old[s]
            ep.step([7, 13, 0, 41], bucket=4, active_mask=0b1011)
            ep.admit_slot(2)
            again = ep.step([3, 5, 73, 7], bucket=4)
            assert _result(again, 2) == _result(first, 2)
            assert ep.read_state(2) == old[2]
            assert ep.positions[:4] == [3, 3, 1, 3]
            assert ep.external_queue_crossings == ep.session.external_queue_crossings == 0
            receipt = ep.close()
        assert receipt.verified_zero and receipt.residency_detached
        assert receipt.verify_zero_status == receipt.allocation_count == 0
        assert receipt.wiped_bytes > 0 and not receipt.quarantine_triggered
