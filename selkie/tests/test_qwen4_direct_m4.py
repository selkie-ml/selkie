"""Native Qwen4 plan, checkpoint and optional Apple10 execution tests."""
from dataclasses import replace
import platform
import subprocess
import sys

import numpy as np
import pytest

from selkie.backends.metal4 import qwen4_plan as native
from selkie.backends.metal4.build_ext import load_metal4_ext
from selkie.backends.metal4.runner import plan_to_ext_specs
from selkie.backends.metal4_nax import qwen4_engine as reference
from selkie.lower.execution_plan import (
    BarrierKind, LaunchNode, RoundControlBlock, StorageClass, verify_execution_plan,
)
from selkie.models.qwen4 import Qwen4Config, qwen4_speculative_pair
from selkie.numeric import bf16_fence_np
from selkie.pack import pack_q4_g64, unpack_q4_g64
from selkie.tests.test_qwen4_engine import _write_checkpoint


def _tensors(c):
    rng = np.random.default_rng(51)
    pair = qwen4_speculative_pair(c)

    def build(spec):
        return {w.name: bf16_fence_np(rng.normal(0., .045, w.shape))
                for p in spec.weight_packs for w in p.weights}

    target, draft = build(pair.target), build(pair.draft)
    for _, key in pair.shared_weights:
        del draft[key]
    return target, draft


class _Buffer(bytearray):
    sealed = False

    def seal(self):
        assert not self.sealed
        # An outstanding writable export would prevent the real extension from sealing.
        self.append(0)
        self.pop()
        self.sealed = True


class _Allocator:
    def __init__(self):
        self.sizes = []

    def alloc_weight_buffer(self, n):
        self.sizes.append(n)
        return _Buffer(n)


def test_ctrl_layout():
    c = native.Qwen4Ctrl(3, (0, 2, 4, -1, -1, -1, -1, -1), tuple(range(8)), 9, .875,
                         tuple(range(11, 19)), (.5, .25)*4, 2048, 4, 1, (1, 0, 0, 1),
                         tuple(range(19, 27)), (.125,)*8, 15)
    data = c.pack()
    assert len(data) == 256 and native.Qwen4Ctrl.unpack(data) == c
    assert data[232:] == bytes([15]) + bytes(23)
    assert np.frombuffer(data, "<i4", 8, 168).tolist() == list(c.verify_preds)
    assert np.frombuffer(data, "<f4", 1, 72)[0] == .875
    with pytest.raises(ValueError):
        native.Qwen4Ctrl.unpack(data[:-1]+b"x")
    with pytest.raises(ValueError):
        replace(c, accepted_len=9).pack()


@pytest.fixture(scope="module", params=["bf16", "q4_g64"])
def tiny(request):
    c = Qwen4Config.tiny(codec=request.param)
    arrays = _tensors(c)
    weights = reference.load_qwen4_weights_from_mapping(c, *arrays, xp=np)
    return c, arrays, weights


def test_checkpoint_packing_and_aliases(tiny, tmp_path):
    c, arrays, original = tiny
    _write_checkpoint(tmp_path, c, arrays)
    alloc = _Allocator()
    disk = native.load_qwen4_native_weights(tmp_path, codec=c.codec, ext=alloc)
    packed = native.pack_qwen4_native_weights(original, ext=alloc)
    assert sum(alloc.sizes) == disk.stats.total_bytes + packed.stats.total_bytes
    assert packed.stats.ple_bytes == 0
    assert disk.ple_table is packed.ple_table is None
    assert disk.stats.shards_read == 2 and disk.stats.vision_excluded == 1
    assert disk.stats.total_bytes == packed.stats.total_bytes
    assert disk.stats.quantized_bytes_per_weight == (.5625 if c.codec=="q4_g64" else 0)
    for w in (packed, disk):
        assert w.target["embed_tokens"] is w.draft["embed_tokens"]
        assert w.target["lm_head"] is w.draft["lm_head"]
        assert "l0.qkvz" in w.target and "l0.ab" in w.target
        assert "l3.qkv_idx" in w.target and "l0.shared_gu" in w.draft
        assert not any("ple.table." in name for name in w.target)
    norm = "l0.attn_hc.hc_norm.weight"
    np.testing.assert_allclose(np.frombuffer(packed.target[norm], "<f4"), (arrays[0][norm]+1).ravel())
    ab = np.concatenate([arrays[0]["l0.a.weight"], arrays[0]["l0.b.weight"]])
    for key, value in (("l0.delta_norm.weight", arrays[0]["l0.delta_norm.weight"]), ("l0.ab", ab)):
        np.testing.assert_array_equal(np.frombuffer(packed.target[key], "<u2"),
                                      value.ravel().view(np.uint32) >> 16)
    for side in ("target", "draft"):
        assert getattr(disk, side) == getattr(packed, side)
    bundle = native.build_qwen4_execution_plans(c, packed, max_len=c.max_len)
    _check_bundle(bundle, packed)
    # Cached plans of different lengths share the same sealed weights.
    shorter = native.build_qwen4_execution_plans(c, packed, max_len=c.max_len//2)
    for slot, binding in bundle.bindings.items():
        if bundle.slots[slot].name in {"ple_constants", "shortlist_ids", "shortlist_bitmap", "debug_logits"}:
            continue
        kind, buffer, init = binding
        assert kind == "weight_buf" and buffer.sealed and init is None
        assert shorter.bindings[slot][1] is buffer


def test_production_copy_guards(tiny, tmp_path):
    _, _, weights = tiny
    alloc = _Allocator()
    full = Qwen4Config()
    kinds = native._weight_config(full, None, None, ...)[1]
    oversized = replace(weights, config=full, layer_types=kinds)
    with pytest.raises(ValueError, match="NumPy"):
        native.pack_qwen4_native_weights(oversized, ext=alloc, allow_large_copy=True)
    (tmp_path/"config.json").write_text("{}")
    (tmp_path/"model.safetensors.index.json").write_text('{"weight_map": {}}')
    with pytest.raises(ValueError, match="NumPy"):
        native.load_qwen4_native_weights(tmp_path, ext=object())
    # Both streaming and explicit offline opt-in reach index validation.
    with pytest.raises(ValueError, match="missing Qwen4 tensor"):
        native.load_qwen4_native_weights(tmp_path, ext=alloc)
    with pytest.raises(ValueError, match="missing Qwen4 tensor"):
        native.load_qwen4_native_weights(tmp_path, ext=object(), allow_numpy_fallback=True)
    assert alloc.sizes == []


def test_streaming_uploads(tiny, tmp_path, monkeypatch):
    c, arrays, _ = tiny
    index = _write_checkpoint(tmp_path, c, arrays)
    assert index["l0.a.weight"] != index["l0.b.weight"]
    for name in ("mlx", "mlx.core", "torch"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    events = []
    encode, seal = native._encode_tensor, _Buffer.seal

    def record_encode(c, name, value, xp, quantize_lm_head):
        assert xp is np
        events.append(name)
        return encode(c, name, value, xp, quantize_lm_head)

    def record_seal(buf):
        seal(buf)
        events.append(buf)

    monkeypatch.setattr(native, "_encode_tensor", record_encode)
    monkeypatch.setattr(_Buffer, "seal", record_seal)
    weights = native.load_qwen4_native_weights(tmp_path, ext=_Allocator(), codec=c.codec)
    assert "mlx" not in sys.modules and "torch" not in sys.modules
    # Each completed binding must be sealed before encoding the next tensor.
    for key, members in (("l0.A_log", ("l0.A_log",)),
                         ("l0.ab", ("l0.a.weight", "l0.b.weight")),
                         ("l0.qkvz", ("l0.qkv.weight", "l0.z.weight"))):
        *pending, last = sorted(events.index(name) for name in members)
        for pos in pending:
            assert isinstance(events[pos + 1], str)
        value = weights.target[key]
        for i, buf in enumerate(value if isinstance(value, tuple) else (value,), 1):
            assert events[last + i] is buf


def test_native_checkpoint_without_frameworks(tmp_path):
    c = Qwen4Config.tiny()
    _write_checkpoint(tmp_path, c, _tensors(c))
    subprocess.run([sys.executable, "-B", "-c", """
import sys

class Block:
    attempts = []
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in ("mlx", "torch"):
            self.attempts.append(fullname)
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, Block())
assert "mlx" not in sys.modules and "torch" not in sys.modules
from selkie.backends.metal4 import qwen4_plan, serve_adapter

class Buffer(bytearray):
    def seal(self):
        self.sealed = True

class Ext:
    alloc_weight_buffer = Buffer

ext = Ext()
for codec in ("bf16", "q4_g64"):
    weights = qwen4_plan.load_qwen4_native_weights(sys.argv[1], ext=ext, codec=codec)
    assert weights.target["embed_tokens"].sealed
    assert bool(weights.stats.quantized_bytes) == (codec == "q4_g64")
    assert qwen4_plan.Qwen4NativeMetal4Engine(weights, ext=ext).weights is weights
    offline = qwen4_plan.load_qwen4_native_weights(sys.argv[1], ext=object(), codec=codec)
    assert qwen4_plan.pack_qwen4_native_weights(offline, ext=ext) == weights
    assert not Block.attempts, Block.attempts
    assert "mlx" not in sys.modules and "torch" not in sys.modules
""", str(tmp_path)], check=True, timeout=60)


def _check_bundle(b, weights=None):
    assert {name: tuple(p.bucket_m for p in plans) for name, plans in b.named_plans.items()
            if not name.endswith("_shortlist")} == dict(
                target_ar=(1,), target_verify=(4, 8), target_commit=(4, 8),
                target_vacr=(4, 8), mtp_wave=(4,))
    assert b.slot_ids["qwen4_ctrl"] == 1
    assert {s.name for s in b.slots if s.storage == StorageClass.SCRATCH_TEMP} == {
        "scratch", "draft_scratch"}
    mutable = {s.slot_id for s in b.slots if s.storage != StorageClass.WEIGHT_RO}
    debug = b.slot_ids["debug_logits"]
    assert debug in mutable and b.bindings[debug] == ("owned", "shared", None)
    if weights:
        assert set(b.bindings) == (set(range(len(b.slots))) - mutable) | {debug}
        assert "ple_table" not in b.slot_ids
    for key in ("embed_tokens", "lm_head", "lm_head.words", "lm_head.scales", "lm_head.biases"):
        if key in b.slot_ids:
            assert b.slot_ids[key] == b.slot_ids["mtp."+key]
    for name, plans in b.named_plans.items():
        for plan in plans:
            verify_execution_plan(plan)
            assert plan.slots == b.slots
            assert plan.rcb_slot == 0 and plan.out_slot == 1
            assert set(plan.wipe_slots) == mutable
            assert all(seg.kind == "direct" for seg in plan.segments)
            assert all(isinstance(op, LaunchNode) and op.uses_rcb for e in plan.epochs for op in e.ops)
            assert all("constant RoundControlBlock &rcb [[buffer(30)]]" in k.msl_source
                       and not k.support_icb for k in plan.kernels)
            if name.startswith(("target_commit", "target_vacr")):
                commit, = [e for e in plan.epochs if e.concurrent
                           and any(op.op_id.startswith("q4_misc_commit") for op in e.ops)]
                assert len(commit.ops) == 4
    kernels, buckets = plan_to_ext_specs((), named_plans=b.named_plans)
    assert kernels and len(buckets) == sum(map(len, b.named_plans.values()))
    expected = reference.qwen4_slot_specs(b.config, max_len=b.max_len)
    assert expected.keys() == b.logical_slot_map.keys()
    for key, (shape, dtype) in expected.items():
        slot, start, nbytes = b.logical_slot_map[key]
        assert 0 <= start < start+nbytes <= b.slots[slot].nbytes
        assert nbytes == np.prod(shape)*(2 if dtype=="bf16" else np.dtype(dtype).itemsize)


@pytest.fixture(scope="module")
def full():
    return native.build_qwen4_execution_plans(Qwen4Config(), None)


def test_full_topology_and_shortlist(full):
    _check_bundle(full)
    assert full.logical_slot_count == 99
    assert full.journal_bytes(4) == 2_964_480
    assert "ple_table" not in full.slot_ids
    assert full.slots[full.slot_ids["draft_fifo_ids"]].nbytes == 8192
    assert full.slots[full.slot_ids["scratch"]].nbytes < 4*1024**2
    for suffix, grid in (("", 7760), ("_shortlist", 1088)):
        plan = full.named_plans["target_vacr"+suffix][0]
        panel, = [op for e in plan.epochs for op in e.ops
                  if op.op_id.startswith("q4_draft_lm_head_shortlist_panel")]
        assert panel.grid == (grid, 1, 1)
    ar = full.named_plans["target_ar"][0]
    assert not any("publish" in op.op_id for e in ar.epochs for op in e.ops)
    assert any(e.concurrent for e in full.named_plans["mtp_wave"][0].epochs)
    for plan in (ar, *full.named_plans["target_verify"]):
        ops = [op for e in plan.epochs for op in e.ops]
        for name, grid, threads in (
            ("q4_qsa_sdpa_split", (16, 4, plan.bucket_m), (32, 4, 1)),
            ("q4_qsa_sdpa_merge_ogate", (16, plan.bucket_m, 1), (32, 4, 1)),
            ("q4_delta_conv_silu", (64, plan.bucket_m, 1), (32, 1, 1)),
            ("q4_lm_head_panel_top2", (7760, 1, 1), (32, 4, 1)),
        ):
            matches = [op for op in ops if op.op_id.startswith(name)]
            assert matches and all(op.grid == grid and op.threads == threads for op in matches)
        selection = [op for op in ops if op.op_id.startswith("q4_qsa_index_select")]
        assert selection and all(np.prod(op.threads) == 512 for op in selection)


def test_scratch_and_persistent_views_are_disjoint(full):
    views = sorted(full.logical_slot_map.values())
    for (slot, start, size), (other, offset, _) in zip(views, views[1:]):
        assert slot != other or start + size <= offset
    layout = native._Layout(full.config, None, full.max_len, 32768, 2048)
    for name, width in (("target_vacr", 8), ("target_ar", 1), ("mtp_wave", 4)):
        tape = native.kernels.make_tape(layout, name, width)
        tape.allocate()
        for key, offset in tape.offsets.items():
            slot = full.slots[full.slot_ids[tape.scratch_slot(key)]]
            assert offset % 128 == 0 and offset+tape.sizes[key] <= slot.nbytes
        for *_, bindings in tape.ops:
            used = {key for key, _, _ in bindings if key in tape.offsets}
            spans = sorted((tape.scratch_slot(k), tape.offsets[k], tape.sizes[k]) for k in used)
            for (slot, start, size), (other, offset, _) in zip(spans, spans[1:]):
                assert slot != other or start + size <= offset


def test_sim_reads_tapes(full):
    predict = native.predict_qwen4_native_selkie_sim
    ar = predict(full)
    plan, = full.named_plans["target_ar"]
    assert ar["dispatches"] == sum(len(e.ops) for e in plan.epochs)
    assert ar["barriers"] == sum(e.pre_barrier != BarrierKind.NONE for e in plan.epochs)
    assert 2.79 <= ar["barrier_us"] <= 3.31
    assert ar["serial_drain_ms"] == pytest.approx(ar["barriers"]*ar["barrier_us"]/1000)
    draft = predict(full, m=4, mtp_steps=2)
    short = predict(full, m=4, mtp_steps=2, use_shortlist=True)
    assert draft["active_bytes_per_round"] > short["active_bytes_per_round"]
    assert draft["gpu_ms_per_round"] > short["gpu_ms_per_round"] > ar["gpu_ms_per_round"] > 0
    assert predict(full, m=4, e_l=2, mtp_steps=2)["gpu_tok_s"] > draft["gpu_tok_s"]
    with pytest.raises(ValueError):
        native.build_qwen4_execution_plans(full.config, None, max_len=4097)


def test_sim_prices_each_wave(full, monkeypatch):
    from selkie.sim import SelkieSim

    calls = []
    simulate = SelkieSim.simulate_tape_round

    def trace(sim, payload, **kw):
        result = simulate(sim, payload, **kw)
        calls.append((kw["M"], result))
        return result

    monkeypatch.setattr(SelkieSim, "simulate_tape_round", trace)
    tree = native.predict_qwen4_native_selkie_sim(full, m=8, mtp_steps=3, e_l=3.5)
    assert sorted(width for width, _ in calls) == [2, 3, 8]
    for metric in ("wall", "gpu"):
        ms = sum(result[metric+"_ms_per_round"] for _, result in calls)
        assert tree[metric+"_ms_per_round"] == pytest.approx(ms)
        assert tree[metric+"_tok_s"] == pytest.approx(3500/ms)
    calls.clear()
    native.predict_qwen4_native_selkie_sim(full, m=4, mtp_steps=3, wave_widths=(1, 1))
    assert sorted(width for width, _ in calls) == [1, 1, 4]


def test_target_only(tiny):
    c, arrays, _ = tiny
    weights = reference.load_qwen4_weights_from_mapping(c, arrays[0], xp=np, ple_layer_idx=None)
    b = native.build_qwen4_execution_plans(c, native.pack_qwen4_native_weights(weights),
                                           max_len=c.max_len)
    assert "mtp_wave" not in b.named_plans and "ple_table" not in b.slot_ids
    assert b.logical_slot_map.keys() == reference.qwen4_slot_specs(c, ple_layer_idx=None, mtp=False).keys()


class _HostOracle:
    """Exercise the real runner's ticket protocol with a predictable next-token oracle."""

    def __init__(self):
        self.programs = 0
        self.specs = []
        self.preparations = []
        self.submissions = []
        self.chunks = []

    def compile_program(self, kernels, buckets, mode):
        assert mode == "direct_m4"
        self.programs += 1
        return buckets

    def open_episode(self, program, bindings):
        assert all(i in bindings for i in range(len(next(iter(program.values()))["slots"])))
        return dict(program=program, ticket=0, prepared={}, busy=False)

    def write_slot_range(self, ep, slot, offset, data):
        assert not ep["busy"] and slot == 1 and not offset
        ep["ctrl"] = native.Qwen4Ctrl.unpack(data)

    def prepare_round(self, ep, ring, width, *, plan_kind, **kwargs):
        assert 0 <= ring < 3 and (plan_kind, width) in ep["program"]
        self.specs.append((ring, ep["busy"]))
        self.preparations.append((plan_kind, width))
        ep["prepared"][ring] = plan_kind, width
        return dict(prepare_encode_us=2.)

    def commit_prepared(self, ep, ring, data, *, sync):
        kind, width = ep["prepared"].pop(ring)
        return self.submit(ep, width, data, sync=sync, plan_kind=kind)

    def submit(self, ep, width, data, *, sync, plan_kind, **kwargs):
        r = RoundControlBlock.unpack(data)
        c = ep["ctrl"]
        assert r.bucket_M == width and not ep["busy"]
        assert r.flags in (0, 2)
        self.submissions.append((plan_kind, width))
        ep["ticket"] += 1
        m = r.active_M
        path = [0]
        for i in range(1, m):
            if c.ctrl_flags & 2 or (r.anc[i] == path[-1] and r.tokens[i] == r.tokens[path[-1]]+1):
                path.append(i)
        bonus = r.tokens[path[-1]]+1
        if c.ctrl_flags & 2:
            self.chunks.append((r.pos, m, c.bonus_token))
        if plan_kind.startswith("mtp_wave"):
            top = tuple(v+j for v in r.tokens[:m] for j in (1, 3))
            ep["ctrl"] = replace(c, mtp_top2_id=top+(0,)*(8-2*m), mtp_top2_p=(.75, .25)*4)
        elif plan_kind != "target_commit":
            pad = (0,)*(8-len(path))
            ep["ctrl"] = replace(c, accepted_len=len(path), accept_path=tuple(path)+pad,
                                 bonus_token=bonus, target_p_top1=.875,
                                 emitted_tokens=tuple(r.tokens[i]+1 for i in path)+pad,
                                 mtp_top2_id=(bonus+1, bonus+3)+(0,)*6, mtp_top2_p=(.75, .25)*4)
        ep["busy"] = not sync
        ep["receipt"] = dict(ticket_id=ep["ticket"], completed=sync, cpu_encode_us=1.,
                             hw_gpu_ms=.1, allocator_bytes=0)
        return ep["receipt"]

    def wait(self, ep, seq):
        assert ep["busy"] and seq == ep["ticket"]
        ep["busy"] = False
        return dict(ep["receipt"], completed=True)

    def read_output(self, ep):
        assert not ep["busy"]
        return ep["ctrl"].pack()

    def read_slot_bytes(self, ep, slot):
        return bytes(next(iter(ep["program"].values()))["slots"][slot]["nbytes"])

    def read_slot_range(self, ep, slot, offset, nbytes):
        return self.read_slot_bytes(ep, slot)[offset:offset+nbytes]

    def close_episode(self, ep):
        first = next(iter(ep["program"].values()))
        mutable = sum(s["nbytes"] for s in first["slots"] if s["storage"] != "weight_ro")
        wiped_slots = tuple(first["wipe_slots"])
        ep.clear()
        return dict(wiped_slots=wiped_slots, wipe_verified=True, residency_detached=True,
                    wiped_bytes=mutable,
                    verify_zero_status=0, allocation_count=0, quarantine_triggered=False)


@pytest.fixture(scope="module")
def host(tiny):
    c, _, weights = tiny
    return native.Qwen4NativeMetal4Engine(
        c, native.pack_qwen4_native_weights(weights, ext=_Allocator()), ext=_HostOracle(),
        draft_shortlist_size=32, draft_fifo_cap=8)


def test_capture_logits_preserves_prepared_round_across_ring_wrap(host):
    with host.open_episode(max_len=10) as ep:
        token = host.prefill(ep, [3], init_mtp=False).next_token
        start = len(host.runner.ext.preparations)
        initial = int(ep.prepared != ("target_ar", 1, False))
        for _ in range(8):
            result = host.step_ar(ep, token, capture_logits=True)
            assert result.logits.shape == (1, 1, host.config.vocab)
            assert ep.prepared == ("target_ar", 1, False)
            token = result.next_token
        assert len(host.runner.ext.preparations) - start == initial + 8


def test_validation_preserves_pending(host):
    with host.open_episode(max_len=3) as ep:
        root = host.prefill(ep, [3]).next_token
        assert ep.expected_root == root
        host.verify_candidates(ep, [root, root+1])
        pending, ctrl = ep.pending, ep.ctrl
        cyclic = replace(pending, anc=(-1, 1, *pending.anc[2:]))
        forged = replace(ctrl, accepted_len=2, accept_path=(0, 99)+(0,)*6)
        submitted = len(host.runner.ext.submissions)
        for reject in (
            lambda: ep.dispatch("target_verify", cyclic, native.Qwen4Ctrl(), False),
            lambda: ep.dispatch("target_commit", pending, forged, False),
            lambda: host.step_ar(ep, root, profile="invalid"),
            lambda: host.step_ar(ep, root, capture_logits=1),
            lambda: host.verify_candidates(ep, [root, root+1], parents=(-1, 1)),
            lambda: host.verify_candidates(ep, [-1]),
            lambda: host.draft_mtp_wave(ep, [5], use_shortlist=2),
            lambda: host.step_verify_accept_commit_repair(ep, [root], use_shortlist=2),
            lambda: host.step_verify_accept_commit_repair(ep, [root+1]),
            # A shallow tree still needs room for every candidate.
            lambda: host.step_verify_accept_commit_repair(ep, [root, 5, 6, 7], parents=(-1, 0, 0, 0)),
        ):
            with pytest.raises((TypeError, ValueError)):
                reject()
            assert ep.pending is pending and ep.ctrl is ctrl and ep.pos == 1
            assert len(host.runner.ext.submissions) == submitted
        assert host.commit_candidates(ep, [0, 1]) == 2 and ep.pos == 3


def test_boolean_options(host):
    with host.open_episode() as ep, pytest.raises(TypeError):
        host.prefill(ep, [1], init_mtp=1)
    with pytest.raises(TypeError):
        host.generate_ar([1], 2, pipelined=0)
    with pytest.raises(TypeError):
        host.generate_tree_mtp([1], 2, adaptive=1)
    with pytest.raises(TypeError):
        host.generate_mtp([1], 2, use_shortlist=2)
    with pytest.raises(TypeError):
        native.Qwen4NativeMetal4Engine(host.weights, ext=_HostOracle(), pipelined=1)


@pytest.mark.parametrize("fault", ["anticipate", "wait", "read_output", "logits", "selected", "commit"])
def test_post_submit_failure_closes_episode(host, monkeypatch, fault):
    ext = host.runner.ext
    with host.open_episode() as ep:
        host.verify_candidates(ep, [3, 4])
        error = RuntimeError("injected failure")

        def fail(*args, **kwargs):
            raise error

        if fault == "anticipate":
            prepare = ext.prepare_round

            def fail_while_busy(handle, *args, **kwargs):
                if handle["busy"]:
                    raise error
                return prepare(handle, *args, **kwargs)

            monkeypatch.setattr(ext, "prepare_round", fail_while_busy)
        else:
            method = {"logits": "read_slot_range", "selected": "read_slot_bytes",
                      "commit": "read_output"}.get(fault, fault)
            monkeypatch.setattr(ext, method, fail)
        if fault == "logits":
            ep.pipelined = False
        with pytest.raises(RuntimeError) as caught:
            if fault == "commit":
                host.commit_candidates(ep, [0])
            elif fault == "selected":
                host.verify_candidates(ep, [3])
            else:
                host.step_ar(ep, 3, capture_logits=fault == "logits")
        assert caught.value is error
        assert ep.closed and ep.pending is ep.prepared is None and not ep.session._pending
        _wipe(ep.wipe_receipt)
        with pytest.raises(RuntimeError, match="closed"):
            host.step_ar(ep, 3)


@pytest.mark.parametrize("pipelined", [False, True])
def test_interrupted_multichunk_prefill_closes_episode(host, monkeypatch, pipelined):
    ext = host.runner.ext
    orig_write = ext.write_slot_range
    calls = 0
    error = RuntimeError("chunk-2 ctrl write failed")

    def fail_second_chunk(handle, slot, offset, data):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise error
        return orig_write(handle, slot, offset, data)

    monkeypatch.setattr(ext, "write_slot_range", fail_second_chunk)
    with host.open_episode() as ep:
        ep.pipelined = pipelined
        with pytest.raises(RuntimeError) as caught:
            host.prefill(ep, [0, 1, 2, 3, 4, 5, 6, 7, 42], init_mtp=True)
        assert caught.value is error
        assert ep.closed and ep.pending is ep.prepared is None and not ep.session._pending
        _wipe(ep.wipe_receipt)
        with pytest.raises(RuntimeError, match="closed"):
            host.step_verify_accept_commit_repair(ep, [8, 9])


@pytest.mark.parametrize("tree", [False, True])
def test_deterministic_pipeline(host, tree):
    ext = host.runner.ext
    ext.preparations.clear()
    ext.submissions.clear()
    ext.specs.clear()
    generate, options = ((host.generate_tree_mtp, dict(max_m=8, adaptive=False)) if tree else
                         (host.generate_mtp, dict(num_draft=3)))
    result = generate([3], 20, use_shortlist=True, **options)
    assert result.tokens == list(range(4, 24))
    wave = ("mtp_wave_shortlist", 4)
    verify = ("target_vacr_shortlist", 8 if tree else 4)
    assert ext.submissions[1:7] == [wave, wave, verify]*2
    assert ext.preparations == ext.submissions
    assert all(busy for _, busy in ext.specs[2:7])
    t = result.telemetry
    # One prefill is excluded. The oracle charges 2 us to prepare and 1 us to commit.
    tapes_per_round = (len(ext.submissions)-1)/t["rounds"]
    assert t["mean_prepare_encode_us"] == pytest.approx(2*tapes_per_round)
    assert t["mean_commit_cpu_us"] == pytest.approx(tapes_per_round)
    assert 0 < t["mean_exposed_prepare_us"] < t["mean_prepare_encode_us"]
    assert t["mean_cpu_encode_us"] == pytest.approx(
        t["mean_prepare_encode_us"] + t["mean_commit_cpu_us"])
    assert t["wall_ms_per_round"] > 0


def test_generation_inherits_pipeline_option(host):
    ext = _HostOracle()
    engine = native.Qwen4NativeMetal4Engine(host.weights, ext=ext, pipelined=False)
    for generate in (engine.generate_ar, engine.generate_mtp, engine.generate_tree_mtp):
        result = generate([2], 7)
        assert not ext.specs and result.telemetry["mean_commit_cpu_us"] == 0
        assert result.tokens == generate([2], 7, pipelined=True).tokens
        assert ext.specs
        ext.specs.clear()


def test_host_pipeline_and_chunk_boundaries(tiny):
    c, _, weights = tiny
    ext = _HostOracle()
    engine = native.Qwen4NativeMetal4Engine(
        c, native.pack_qwen4_native_weights(weights, ext=_Allocator()), ext=ext)
    prompt = list(range(11))
    out = engine.generate_tree_mtp(prompt, 11, max_m=8, adaptive=False, profile=True)
    assert out.tokens == list(range(11, 22))
    assert ext.chunks == [(0, 8, 8), (8, 3, -1)]
    assert out.telemetry["avg_mtp_calls"] > 0 and out.telemetry["mlx_queue_crossings"] == 0
    assert {slot for slot, busy in ext.specs if busy} == {0, 1, 2}
    assert engine.generate_ar(prompt, 11, pipelined=False).tokens == out.tokens
    assert engine.generate_mtp(prompt, 11, num_draft=3, eos_ids=[15]).tokens == list(range(11, 16))
    assert ext.programs == 1
    with engine.open_episode() as ep:
        with pytest.raises(ValueError):
            engine.verify_candidates(ep, [1, 2], parents=(-1, 1))
        engine.verify_candidates(ep, [1, 2, 3], parents=(-1, 0, 0))
        with pytest.raises(ValueError):
            engine.commit_candidates(ep, [0, 1, 2])
        assert engine.commit_candidates(ep, [0, 2]) == ep.pos == 2
        with pytest.raises(RuntimeError):
            engine.commit_candidates(ep, [0])
    with pytest.raises(RuntimeError):
        engine.step_ar(ep, 1)


@pytest.fixture(scope="module")
def metal():
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or int(platform.mac_ver()[0].split(".")[0]) < 26):
        pytest.skip("Requires Apple silicon and macOS 26")
    ext = load_metal4_ext()
    if not ext.device_info()["supports_apple10"]:
        pytest.skip("Requires Apple10")
    return ext


@pytest.fixture(scope="module")
def engine(metal, tiny):
    c, _, weights = tiny
    return native.Qwen4NativeMetal4Engine(c, weights, ext=metal, draft_shortlist_size=32,
                                          draft_fifo_cap=8)


def _wipe(receipt):
    assert receipt.verified_zero and receipt.residency_detached
    assert receipt.wiped_bytes > 0 and receipt.verify_zero_status == receipt.allocation_count == 0
    assert not receipt.quarantine_triggered


_PROMPT = [7, 1, 2, 47, 127, 9, 37, 16, 8, 66, 11]


def _decode_bf16(raw):
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)


def _assert_replayed_state(ep, expected):
    for key, raw in expected.items():
        actual = ep.read(key)
        slot, _, _ = ep.bundle.logical_slot_map[key]
        dtype = ep.bundle.slots[slot].dtype
        if dtype == "bf16":
            np.testing.assert_allclose(_decode_bf16(actual), _decode_bf16(raw), err_msg=key,
                                       rtol=.01, atol=.01, equal_nan=False)
        elif dtype == "float32":
            np.testing.assert_allclose(np.frombuffer(actual, "<f4"), np.frombuffer(raw, "<f4"),
                                       err_msg=key, rtol=1e-4, atol=1e-5, equal_nan=False)
        else:
            assert actual == raw, key


class _NumpyQ4Dispatch(reference.MlxMetalDispatch):
    """Match MLX's Q4 input and routed expert precision on the tiny NumPy fixture."""

    def linear_q4(self, xp, x, weight, act_dtype):
        rounded = x.astype(act_dtype).astype(np.float32)
        return super().linear_q4(xp, rounded, weight, act_dtype)

    def moe_grouped(self, xp, x, ids, probs, gu, down, act_dtype):
        # MLX gather_qmm also rounds the projection output before SwiGLU or reduction.
        def gather(a, weight):
            rows = a.astype(act_dtype).astype(np.float32)
            out = np.einsum("...od,...d->...o", unpack_q4_g64(*weight)[ids], rows)
            return out.astype(act_dtype).astype(np.float32)

        g, u = np.split(gather(x[..., None, :], gu), 2, axis=-1)
        hidden = bf16_fence_np(g * reference._sigmoid(np, g) * u)
        values = gather(hidden, down)
        return bf16_fence_np((values * probs[..., None]).sum(axis=-2))


def test_numpy_q4_projection_precision():
    dispatch = _NumpyQ4Dispatch()
    x = np.full((1, 1, 64), 1.0002, np.float32)
    average = np.full((1, 64), 1/64, np.float32)
    linear = dispatch.linear_q4(np, x, pack_q4_g64(average), np.float16)
    np.testing.assert_allclose(linear, 1., rtol=1e-5)

    # Both experts produce SiLU(1). Their down projections differ in magnitude
    # by one FP16 step near 0.73 and would cancel if rounded to BF16.
    gu = pack_q4_g64(np.broadcast_to(average, (2, 128, 64)))
    down = pack_q4_g64(np.stack([average * (1 + 2**-10), -average]))
    values = dispatch.moe_grouped(np, x, np.array([[[0, 1]]]), np.full((1, 1, 2), .5, np.float32),
                                  gu, down, np.float16)
    np.testing.assert_allclose(values, .5 * np.spacing(np.float16(.73)), rtol=1e-5)


@pytest.mark.parametrize("backend", ["numpy", "mlx"])
def test_native_logits_and_wipe(metal, tiny, engine, backend):
    c, arrays, w = tiny
    if backend == "mlx":
        import mlx.core as mx
        w = reference.load_qwen4_weights_from_mapping(c, *arrays, xp=mx)
        engine = native.Qwen4NativeMetal4Engine(c, w, ext=metal)
    dispatch = _NumpyQ4Dispatch() if backend == "numpy" and c.codec == "q4_g64" else None
    ref = reference.Qwen4Engine(c, w, dispatch_hook=dispatch)
    with engine.open_episode() as ep, ref.open_episode() as old:
        actual = engine.prefill(ep, _PROMPT, capture_logits=True)
        expected = ref.prefill(old, _PROMPT)
        for token in (None, 12, 13, 11):
            if token is not None:
                actual = engine.step_ar(ep, token, capture_logits=True)
                expected = ref.step(old, token)
            logits = np.asarray(expected.logits.astype(w.xp.float32))
            assert np.isfinite(actual.logits).all()
            np.testing.assert_allclose(actual.logits, logits, rtol=.02, atol=.02)
            np.testing.assert_array_equal(actual.logits.argmax(-1), logits.argmax(-1))
            assert actual.next_token == int(expected.next_token)
        assert ep.session.mlx_queue_crossings == 0
    _wipe(ep.wipe_receipt)
    with pytest.raises(RuntimeError):
        engine.step_ar(ep, 4)


@pytest.mark.parametrize("parents,path", [
    (None, [0, 1, 2]), ((-1, 0, 0, 2), [0, 2, 3]),
    ((-1, 0, 0, 2, 1, 3, 3, 5), [0, 2, 3, 5, 7]),
])
def test_native_rollback_and_eviction(engine, parents, path):
    tokens = [12, 55, 33, 22, 16, 6, 3, 11][:len(parents) if parents else 4]
    with engine.open_episode() as ep:
        engine.prefill(ep, _PROMPT, init_mtp=False)
        before = {key: ep.read(key) for key in ep.bundle.logical_slot_map}
        pending = engine.verify_candidates(ep, tokens, parents=parents, capture_logits=True)
        assert pending.journal_bytes == ep.bundle.journal_bytes(len(tokens))
        assert before == {key: ep.read(key) for key in before}
        assert engine.commit_candidates(ep, []) == 0
        assert before == {key: ep.read(key) for key in before}
        altered = [v if i in path else 99 for i, v in enumerate(tokens)]
        other = engine.verify_candidates(ep, altered, parents=parents, capture_logits=True)
        np.testing.assert_allclose(pending.logits[:, path], other.logits[:, path],
                                   rtol=.01, atol=.01, equal_nan=False)
        engine.commit_candidates(ep, path)
        final = {key: ep.read(key) for key in before}
    with engine.open_episode() as ep:
        engine.prefill(ep, _PROMPT, init_mtp=False)
        for i in path:
            ar = engine.step_ar(ep, tokens[i], capture_logits=True)
            np.testing.assert_allclose(ar.logits, pending.logits[:, i:i+1],
                                       rtol=.01, atol=.01, equal_nan=False)
            selected = np.frombuffer(ep.read("qsa_selected_blocks"), "<i4").reshape(-1, 8, 2)
            np.testing.assert_array_equal(selected[:, 0], pending.qsa_selected_blocks[:, i])
        _assert_replayed_state(ep, final)
    _wipe(ep.wipe_receipt)


def test_native_greedy_and_timing(engine):
    def run(fn, **kw):
        result = fn(_PROMPT, 14, profile="hw", eos_ids=[], **kw)
        _wipe(result.wipe_receipt)
        assert result.telemetry["mlx_queue_crossings"] == 0
        assert result.telemetry["gpu_ms_per_round"] > 0
        return result

    sync, fast = (run(engine.generate_ar, pipelined=p) for p in (False, True))
    assert sync.tokens == fast.tokens
    for result in (sync, fast):
        t = result.telemetry
        assert t["wall_ms_per_round"] > 0
        assert t["mean_cpu_encode_us"] == pytest.approx(
            t["mean_prepare_encode_us"] + t["mean_commit_cpu_us"])
        assert 0 <= t["mean_exposed_prepare_us"] <= t["mean_prepare_encode_us"]
    for shortlist in (False, True):
        for n in (1, 2, 3):
            assert run(engine.generate_mtp, num_draft=n, use_shortlist=shortlist).tokens == sync.tokens
        for width in (4, 8):
            for adaptive in (False, True):
                assert run(engine.generate_tree_mtp, max_m=width, adaptive=adaptive,
                           use_shortlist=shortlist).tokens == sync.tokens


def _subplan(tape, prefix, *, first_only=False):
    epochs = [e for e in tape.epochs if e.ops[0].op_id.startswith(prefix)]
    assert epochs, f"No epoch starts with {prefix!r}"
    if first_only:
        epochs = epochs[:1]
    ids = {op.kernel_id for e in epochs for op in e.ops}
    return native.build_execution_plan(
        tape.bucket_m, tape.slots, epochs, [k for k in tape.kernels if k.kernel_id in ids],
        rcb_slot=0, out_slot=1, force_direct=True)


def test_device_capacity_guards(engine):
    """Bypass host validation with a two-position limit inside a larger allocation."""
    with engine.open_episode() as ep:
        bundle = ep.bundle
    accept = _subplan(bundle.named_plans["target_vacr"][0], "q4_accept_resolve")
    commit = bundle.named_plans["target_commit"][0]
    runner = engine.runner
    program = runner.compile_buckets((), named_plans={"accept": (accept,), "commit": (commit,)})
    rcb = native.make_rcb(active_M=4, bucket_M=4, tokens=(32, 33, 34, 35), anc=(-1, 0, 0, 0),
                          row_pos=(0, 1, 1, 1), max_ctx=2, kv_span=2)
    with runner.open_episode(program, bundle.bindings) as session:
        # Nonzero sentinels make accidental writes from the empty journals observable.
        slots = [s for s in bundle.slots if s.name in {
            "delta_states", "delta_conv_hists", "qsa_kv", "target_lengths",
            "target_wide_hidden"}]
        before = {s.slot_id: b"\x01"*s.nbytes for s in slots}
        for slot, data in before.items():
            session.write_slot_bytes(slot, data)
        ctrl = native.Qwen4Ctrl(ctrl_flags=native._PREFILL)
        session.write_slot_bytes(1, ctrl.pack())
        session.wait(session.submit(4, rcb, plan_kind="accept"))
        out = native.Qwen4Ctrl.unpack(session.read_output())
        assert out.accepted_len == out.fifo_len == 0
        # Even a forged accepted path must fail independently at publication.
        forged = replace(ctrl, accepted_len=4, accept_path=tuple(range(8)))
        session.write_slot_bytes(1, forged.pack())
        session.wait(session.submit(4, rcb, plan_kind="commit"))
        assert before == {slot: session.read_slot_bytes(slot) for slot in before}
        session.write_slot_bytes(1, ctrl.pack())
        session.wait(session.submit(4, replace(rcb, max_ctx=ep.max_len), plan_kind="accept"))
        assert native.Qwen4Ctrl.unpack(session.read_output()).accepted_len == 4
    _wipe(session.wipe_receipt)


def test_shortlist_static_fifo_ties(metal):
    """Cross a panel boundary with both global ID orders and a BF16 near-tie."""
    c = Qwen4Config.tiny(codec="q4_g64")
    w = reference.load_qwen4_weights_from_mapping(c, *_tensors(c), xp=np)
    words, scales, biases = (np.zeros_like(a) for a in w.target["lm_head"])
    # One nonzero feature in each row. Rows 0 and 1 select static ID 3
    # and FIFO ID 32. Row 2 selects static ID 127 and FIFO ID 32.
    words[3, 0], words[32, 0], words[127, 0] = 0x011, 0x1111, 0x100
    scales[:, 0] = 1
    # Add a small fourth feature to ID 32 in the middle row only.
    x = np.eye(3, c.d_model, dtype=np.float32)
    x[1, 3] = .001
    packed = native.pack_qwen4_native_weights(
        replace(w, target=dict(w.target, lm_head=(words, scales, biases))), ext=metal)
    bundle = native.build_qwen4_execution_plans(c, packed, max_len=c.max_len,
                                                draft_shortlist_size=32, draft_fifo_cap=8)
    runner = native.Metal4Runner(ext=metal)
    control = native.make_rcb(active_M=3, bucket_M=4, tokens=(1, 2, 3), max_ctx=c.max_len)
    for name, prefix in (("mtp_wave_shortlist", "q4_draft_lm_head"), ("target_verify", "q4_lm_head")):
        plan = _subplan(bundle.named_plans[name][0], prefix)
        src = plan.epochs[0].ops[0].bindings[0]
        program = runner.compile_buckets((plan,))
        with runner.open_episode(program, bundle.bindings) as session:
            session.write_slot_range(src.slot_id, src.byte_offset, native._bf16_bits(x).tobytes())
            session.write_slot_range(bundle.slot_ids["draft_fifo_ids"], 0, np.int32(32).tobytes())
            ctrl = native.Qwen4Ctrl(fifo_len=1, mtp_wave_b=3, ctrl_flags=native._SHORTLIST)
            session.write_slot_bytes(1, ctrl.pack())
            session.wait(session.submit(4, control))
            out = native.Qwen4Ctrl.unpack(session.read_output())
            if name == "mtp_wave_shortlist":
                assert out.mtp_top2_id[:6] == (3, 32, 32, 3, 32, 127)
                assert out.mtp_top2_p[2] > out.mtp_top2_p[3]
            else:
                assert out.verify_preds[:3] == (3, 3, 32)
        _wipe(session.wipe_receipt)


def test_dense_selection_replaces_sparse(engine):
    with engine.open_episode() as ep:
        engine.prefill(ep, _PROMPT[:6], init_mtp=False)
        engine.verify_candidates(ep, [4, 5, 6, 7])
        dense = engine.verify_candidates(ep, [4, 5, 6, 7], parents=(-1, 0, 0, 0))
        np.testing.assert_array_equal(dense.qsa_selected_blocks,
                                      [[[0, -1], [0, 1], [0, 1], [0, 1]]])


def test_native_production_sparse_boundary(metal):
    """Run the production index geometry without teacher-forcing 2,051 unrelated rows."""
    c = Qwen4Config.tiny(max_len=4096, budget=2048, head_dim=64, index_heads=4,
                         index_dim=128, rope_dim=64)
    w = reference.load_qwen4_weights_from_mapping(c, *_tensors(c), xp=np)
    packed = native.pack_qwen4_native_weights(w, ext=metal)
    b = native.build_qwen4_execution_plans(c, packed, max_len=c.max_len)
    tape = b.named_plans["target_verify"][0]
    kernel_plan = _subplan(tape, "q4_qsa_")
    epochs = kernel_plan.epochs
    assert len(epochs) == 4
    runner = native.Metal4Runner(ext=metal)
    program = runner.compile_buckets((kernel_plan,))
    rng = np.random.default_rng(42)
    m, r, d = 4, c.index_dim, c.head_dim

    def sample(*shape):
        return bf16_fence_np(rng.normal(0, .1, shape))

    def bf16(x):
        return (x.view(np.uint32) >> 16).astype("<u2").tobytes()

    kv = sample(1, 2, c.max_len, c.kv_heads, d)
    kv[:, 1] *= 32  # Keep the gated weighted average well above the absolute tolerance.
    blocks = np.zeros((1, c.max_len//4, r), np.float32)
    # Exact ties, one strong newly completed block and one evicted old block.
    blocks[:, ::2, -1] = .125
    tail = sample(1, 3, r)
    query = sample(1, m, c.index_heads, r)
    raw = sample(1, m, r)
    for a in (tail, query, raw):
        a[..., -1] = 2
    args = [sample(1, m, 2*c.n_heads*d), sample(1, m, c.kv_heads*d),
            sample(1, m, c.kv_heads*d), query.reshape(1, m, -1), raw]
    gains = [w.target[f"l3.{prefix}_norm.weight"] for prefix in ("q", "k", "index_q", "index_k")]
    with runner.open_episode(program, b.bindings) as session:
        for key, data in (("qsa_kv", kv), ("qsa_index_blocks", blocks), ("qsa_index_raw_tail", tail)):
            session.write_slot_bytes(b.slot_ids[key], bf16(data))
        src = epochs[0].ops[0].bindings[0]
        chain = (-1, 0, 1, 2)
        # Empty splits, dense-to-sparse, sort span 512-to-1024, and the final legal row.
        for position, parents in ((0, chain), (2047, chain), (2051, chain),
                                  (2051, (-1, 0, 0, 2)), (4092, chain)):
            gated, *_, indices = reference.sparse_indexer_attention(
                np, c, *args, *gains, kv, blocks, tail, position, parents=parents)
            session.write_slot_range(src.slot_id, src.byte_offset, bf16(np.concatenate(args, axis=-1)))
            positions = []
            for p in parents:
                positions.append(position if p < 0 else positions[p]+1)
            control = native.make_rcb(pos=position, bucket_M=4, active_M=m, tokens=range(m),
                                      anc=parents, row_pos=positions, max_ctx=c.max_len)
            session.wait(session.submit(4, control))
            data = session.read_slot_bytes(b.slot_ids["qsa_selected_blocks"])
            selected = np.frombuffer(data, "<i4").reshape(8, -1)[:m]
            expected = np.full_like(selected, -1)
            for i, ids in enumerate(indices):
                count = min(ids.shape[1], c.budget)//4
                expected[i, :count] = ids[0, :4*count:4]//4
            if position == 2051:
                assert expected[0, 0] == 512
            np.testing.assert_array_equal(selected, expected)
            dst = epochs[-1].ops[0].bindings[-2]
            out = session.read_slot_range(dst.slot_id, dst.byte_offset, 2*gated.size)
            np.testing.assert_allclose(_decode_bf16(out), gated.ravel(),
                                       rtol=.01, atol=.005, equal_nan=False)
    _wipe(session.wipe_receipt)


def test_native_shifted_prefill_fifo_and_repair(engine):
    # Cross two eight-token boundaries and wrap the small novel-token ring.
    prompt = list(range(40, 58))
    with engine.open_episode() as ep:
        initial = engine.prefill(ep, prompt, capture_logits=True)
        assert ep.draft_pos == ep.pos == len(prompt)
        assert initial.ctrl.fifo_len == 8
        fixed = set(range(31)) | {127}
        novel = []
        for v in prompt+[initial.next_token]:
            if v not in fixed and v not in novel:
                novel = (novel+[v])[-8:]
        fifo = np.frombuffer(ep.read("draft_fifo_ids"), "<i4")
        assert set(fifo) == set(novel)
        bitmap = np.unpackbits(np.frombuffer(ep.read("draft_fifo_bitmap"), np.uint8),
                               bitorder="little")
        assert set(np.flatnonzero(bitmap)) == set(novel)
        prefix = {k: ep.read(k) for k in ep.bundle.logical_slot_map}
        first = engine.draft_mtp_wave(ep, initial.ctrl.mtp_top2_id[:2], use_shortlist=True)
        second = engine.draft_mtp_wave(ep, first.ctrl.mtp_top2_id[:4], depth=1,
                                       src_idx=(0, 0, 1, 1), use_shortlist=True)
        assert set(second.ctrl.mtp_top2_id) <= fixed | set(novel)
        assert prefix == {k: ep.read(k) for k in prefix}
        # Force a rejection and compare repair with a fresh shifted prompt.
        root = initial.next_token
        pred = engine.verify_candidates(ep, [root]).ctrl.verify_preds[0]
        result = engine.step_verify_accept_commit_repair(ep, [root, (pred+1)%128])
        assert result.accepted_path == (0,) and result.next_token == pred
        assert ep.pos == ep.draft_pos == len(prompt)+1
        repaired = {k: ep.read(k) for k in prefix}
    with engine.open_episode() as ep:
        fresh = engine.prefill(ep, [*prompt, root], capture_logits=True)
        np.testing.assert_allclose(initial.logits, fresh.logits[:, :-1],
                                   rtol=.01, atol=.01, equal_nan=False)
        _assert_replayed_state(ep, repaired)
        assert fresh.ctrl.mtp_top2_id[:2] == result.ctrl.mtp_top2_id[:2]
    _wipe(ep.wipe_receipt)


def _moe_compaction_plan(bundle):
    # Each layer emits the same kernel. Run it once because it updates the gate in place.
    plan = _subplan(bundle.named_plans["target_verify"][1], "q4_moe_topk8_compact_",
                    first_only=True)
    assert plan.bucket_m == 8 and len(plan.epochs) == len(plan.epochs[0].ops) == 1
    return plan


def test_moe_bitmap_compaction_plan():
    """Check the router-to-compaction bindings even on hosts without Metal."""
    c = Qwen4Config.tiny(max_len=16, experts=256, top_k=8, expert_dim=64, codec="bf16")
    b = native.build_qwen4_execution_plans(c, None, max_len=c.max_len)
    plan = _moe_compaction_plan(b)
    verify_execution_plan(plan)
    scores, prob, groups, gate, ctrl = plan.epochs[0].ops[0].bindings
    assert ctrl.slot_id == plan.out_slot
    assert {arg.slot_id for arg in (scores, prob, groups, gate)} == {b.slot_ids["scratch"]}
    assert len({arg.byte_offset for arg in (scores, prob, groups, gate)}) == 4
    router = next(op for e in b.named_plans["target_verify"][1].epochs for op in e.ops
                  if op.op_id.startswith("q4_moe_router_shared_gate_"))
    assert [arg.byte_offset for arg in router.bindings[-3:-1]] == [scores.byte_offset, gate.byte_offset]


def test_native_moe_bitmap_compaction_64_pairs(metal):
    """Verify 64 routed pairs and a partially filled eight-row bucket."""
    c = Qwen4Config.tiny(max_len=16, experts=256, top_k=8, expert_dim=64, codec="bf16")
    w = reference.load_qwen4_weights_from_mapping(c, *_tensors(c), xp=np)
    packed = native.pack_qwen4_native_weights(w, ext=metal)
    b = native.build_qwen4_execution_plans(c, packed, max_len=c.max_len)
    plan = _moe_compaction_plan(b)
    scores_b, prob_b, groups_b, gate_b, _ = plan.epochs[0].ops[0].bindings
    logits = np.full((8, c.experts), -10.0, dtype=np.float32)
    gate = .5 * (np.arange(8, dtype=np.float32) - 3)
    # Deliberately mix duplicate experts across rows, exact logit ties, and expert IDs spanning 0..255.
    chosen = [
        [255, 0, 128, 64, 32, 31, 7, 3],
        [0, 3, 255, 199, 100, 64, 15, 1],
        [7, 64, 128, 255, 199, 5, 4, 2],
        [200, 201, 202, 203, 0, 3, 7, 255],
        [10, 11, 12, 13, 14, 15, 16, 17],
        [0, 1, 2, 3, 4, 5, 6, 7],
        [250, 251, 252, 253, 254, 255, 0, 128],
        [64, 65, 66, 67, 68, 69, 70, 71],
    ]
    for m, exps in enumerate(chosen):
        for r_i, e_id in enumerate(exps):
            # Create an exact tie between ranks 2 and 3 on even rows to test lowest-ID tie-break!
            val = 8.0 - float(r_i if not (m % 2 == 0 and r_i == 3) else 2)
            logits[m, e_id] = val
    runner = native.Metal4Runner(ext=metal)
    prog = runner.compile_buckets((plan,))
    cap = plan.bucket_m
    stride = cap + 2  # Expert ID, count, then flattened (row, top-k rank) pairs.
    with runner.open_episode(prog, b.bindings) as sess:
        sess.write_slot_range(scores_b.slot_id, scores_b.byte_offset, logits.tobytes())
        for active in (8, 5):
            rcb = native.make_rcb(active_M=active, bucket_M=cap, tokens=range(active),
                                  anc=range(-1, active-1), row_pos=range(active), max_ctx=c.max_len)
            expected_prob = np.full((cap, c.top_k), -1., dtype=np.float32)
            sess.write_slot_range(prob_b.slot_id, prob_b.byte_offset, expected_prob.tobytes())
            sess.write_slot_range(gate_b.slot_id, gate_b.byte_offset, gate.tobytes())
            sess.wait(sess.submit(cap, rcb))
            probs = sess.read_slot_range(prob_b.slot_id, prob_b.byte_offset, expected_prob.nbytes)
            gates = sess.read_slot_range(gate_b.slot_id, gate_b.byte_offset, gate.nbytes)
            raw = sess.read_slot_range(groups_b.slot_id, groups_b.byte_offset,
                                       (1 + cap*c.top_k*stride)*4)

            exp_ids, exp_probs = reference.run_softmax_topk_router(
                np, logits[:active], c.top_k, norm="softmax_topk")
            expected_prob[:active] = exp_probs
            expected_gate = gate.copy()
            expected_gate[:active] = 1 / (1 + np.exp(-gate[:active]))
            np.testing.assert_allclose(np.frombuffer(probs, "<f4").reshape(cap, c.top_k),
                                       expected_prob, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(np.frombuffer(gates, "<f4"), expected_gate,
                                       rtol=1e-5, atol=1e-6)

            table = np.frombuffer(raw, "<u4")
            exp_uniq = np.unique(exp_ids)
            assert table[0] == len(exp_uniq)
            groups = table[1:].reshape(-1, stride)[:len(exp_uniq)]
            np.testing.assert_array_equal(groups[:, 0], exp_uniq)
            assert groups[:, 1].sum() == active*c.top_k
            for group in groups:
                expert, count = group[:2]
                # Comparing ordered pair indices also checks the rank of each tied expert.
                expected_pairs = np.flatnonzero(exp_ids == expert)
                assert count == len(expected_pairs)
                np.testing.assert_array_equal(group[2:2+int(count)], expected_pairs)
    _wipe(sess.wipe_receipt)
