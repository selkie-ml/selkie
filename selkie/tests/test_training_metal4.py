"""Portable training plan and session tests, plus numerical tests on Apple10."""
from dataclasses import replace
from math import ceil, prod
import platform
import struct
import sys

import numpy as np
import pytest

from selkie import autodiff as ad
from selkie.backends.base import WipeReceipt
from selkie.backends.metal4 import load_metal4_ext
from selkie.backends.metal4.train_emit import (
    Metal4TrainConfig, emit_chunked_ce_v2_tape, emit_metal4_training_tape,
)
from selkie.backends.metal4.train_runner import Metal4TrainingRunner
from selkie.ir import AccessMode
from selkie.lower.execution_plan import GridPolicy, LaunchNode, StorageClass, verify_execution_plan
from selkie.models import training_decoder
from selkie.numeric import bf16_fence_np


def _config(**options):
    return replace(Metal4TrainConfig(
        n_layers=1, loop_passes=2, batch_size=2, seq_len=32, d_model=64,
        n_heads=2, head_dim=32, kv_groups=1, ffn_dim=128, vocab_size=256,
        local_window=9, ce_chunk=32, softcap=30., concurrent_dx_dw=True,
        optimizer="adamw",
    ), **options)


def _launches(plan):
    return [op for epoch in plan.epochs for op in epoch.ops if isinstance(op, LaunchNode)]


@pytest.mark.parametrize("optimizer", ["adamw", "muon_pe6", "hybrid_muon"])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_training_plans(optimizer, checkpoint):
    cfg = _config(optimizer=optimizer, activation_checkpointing=checkpoint)
    tape = emit_metal4_training_tape(cfg)
    for plan in (tape.plan, tape.backward_plan):
        verify_execution_plan(plan)
        assert plan.bucket_m == 1
        assert all(segment.kind != "icb" for segment in plan.segments)
        assert set(plan.wipe_slots) == {
            slot.slot_id for slot in plan.slots if slot.storage is not StorageClass.WEIGHT_RO
        }
        launches = _launches(plan)
        assert max(len(op.bindings) for op in launches) <= 30
        assert all(op.grid_policy is GridPolicy.FIXED for op in launches)
        assert all(plan.slots[b.slot_id].storage is not StorageClass.WEIGHT_RO
                   for op in launches for b in op.bindings if b.access is not AccessMode.READ)
        concurrent = [epoch for epoch in plan.epochs if epoch.concurrent]
        assert concurrent
        for epoch in concurrent:
            sizes = [prod(op.grid) for op in epoch.ops]
            assert sizes == sorted(sizes)
        assert any("recompute" in op.op_id for op in launches) == checkpoint
    assert tape.plan.slots[tape.slots["ctrl"]].storage is StorageClass.CTRL_IO
    for name in tape.param_shapes:
        for prefix in ("live.", "master."):
            assert tape.plan.slots[tape.slots[prefix + name]].storage is StorageClass.EPISODE_RW
        assert tape.plan.slots[tape.slots["grad." + name]].storage is StorageClass.SCRATCH_TEMP
    assert ("layers.0.W_o" in tape.pe6) == (optimizer != "adamw")
    if optimizer == "hybrid_muon":
        assert "lm_head" not in tape.pe6


def test_checkpoint_reuses_pair_and_activation_storage():
    full = emit_metal4_training_tape(_config())
    remat = emit_metal4_training_tape(_config(activation_checkpointing=True))

    def scratch(tape):
        return sum(s.nbytes for s in tape.plan.slots if s.storage is StorageClass.SCRATCH_TEMP)

    assert scratch(remat) < scratch(full)
    assert {"remat.pair", "remat.act"} <= remat.slots.keys()


def test_training_graph_lowering():
    opt = ad.OptimizerSpec(kind="muon_pe6", emb_lr_scale=1., mup_width_scale=False,
                           pe6_steps=3, max_norm=.75)
    graph = ad.build_training_graph(training_decoder(tiny=True), batch_size=2, seq_len=16, opt=opt)
    replay = next(op for op in graph.spec.visits[1].ops if dict(op.attrs).get("op") == "swiglu")
    remat = ad.RematPlan("auto", (), (replay.op_id,), 0, 0, 0, 0.)
    tape = emit_metal4_training_tape(graph, remat, allow_dense_projection=True)
    verify_execution_plan(tape.plan)
    assert (tape.config.batch_size, tape.config.seq_len) == (2, 16)
    assert tape.param_shapes["layers.0.W_gu"] == (512, 64)
    assert tape.param_shapes["layers.1.W_gu"] == (512, 64)
    assert "visit1.ffn.pair" not in tape.slots and "visit0.ffn.pair" in tape.slots
    assert sum("recompute_gu" in op.op_id for op in _launches(tape.plan)) == 1
    assert tape.config.pe6_steps == 3 and tape.config.max_norm == .75
    assert any("0.75f / max(sqrt(sum)" in k.msl_source for k in tape.plan.kernels)
    assert sum("optimizer_clip" in op.op_id for op in _launches(tape.plan)) == len(tape.param_shapes)


@pytest.mark.parametrize("change,reason", [
    (dict(kind="four_clock"), "FourClock"),
    (dict(emb_lr_scale=3.), "emb_lr_scale"),
    (dict(mup_width_scale=True), "mup_width_scale"),
    (dict(param_dtype="f32"), "BF16"),
    (dict(pe6_dtype="fp16"), "BF16"),
])
def test_incompatible_graph_optimizer_rejected(change, reason):
    opt = replace(ad.OptimizerSpec(kind="muon_pe6", emb_lr_scale=1., mup_width_scale=False), **change)
    graph = ad.build_training_graph(training_decoder(tiny=True), batch_size=2, seq_len=16, opt=opt)
    with pytest.raises(ValueError, match=reason):
        emit_metal4_training_tape(graph)


def test_large_matrix_and_attention_offsets():
    # Plan only. The embedding alone contains 2**32 elements.
    tape = emit_metal4_training_tape(_config(d_model=16384, vocab_size=262144,
                                        loop_passes=1, ce_v_tile=4096))
    verify_execution_plan(tape.plan)
    sources = {k.kernel_id: k.msl_source for k in tape.plan.kernels}
    for source in sources.values():
        assert "4294967296u;" not in source and "4294967296u)" not in source
        assert "ulong gid = ulong(group.x)" in source
        assert "for (uint " not in source
    assert any("i < 4294967296ul" in src for src in sources.values())
    assert any("ulong i = u * H + h, q = u * P" in src for src in sources.values())
    assert any("ulong k = t*P" in src for src in sources.values())
    assert any("ulong r = group.x, base = r * L * D" in src for src in sources.values())
    assert any(binding.byte_offset > 2**32 for op in _launches(tape.plan) for binding in op.bindings)


def test_reject_out_of_range_metal_dimensions():
    with pytest.raises(ValueError, match="int32"):
        _config(batch_size=2**16, seq_len=2**16)
    with pytest.raises(ValueError, match="int32"):
        _config(n_heads=2**16, head_dim=2**16)
    with pytest.raises(ValueError, match="int32"):
        emit_chunked_ce_v2_tape(1, 1, 2**31 - 1, v_tile=2**31 - 1)
    with pytest.raises(ValueError, match="byte range"):
        emit_chunked_ce_v2_tape(1, 2**31 - 1, 2**31 - 1)
    with pytest.raises(ValueError, match="grid"):
        emit_metal4_training_tape(_config(d_model=2**22, vocab_size=2**18))


@pytest.mark.parametrize("steps", [0, 7, True, 2.5])
def test_invalid_pe6_steps(steps):
    with pytest.raises(ValueError, match="PE6"):
        _config(pe6_steps=steps)


@pytest.mark.parametrize("steps", range(1, 7))
def test_shared_gradients_and_batched_pe6(steps):
    tape = emit_metal4_training_tape(_config(n_layers=2, optimizer="muon_pe6", pe6_steps=steps))
    sources = {k.kernel_id: k.msl_source for k in tape.plan.kernels}
    launches = _launches(tape.plan)
    for name in ("layers.0.W_gu", "layers.1.W_o", "lm_head"):
        writes = [op for op in _launches(tape.backward_plan) if any(
            b.slot_id == tape.slots["grad." + name] and b.access is AccessMode.WRITE
            for b in op.bindings)]
        assert len(writes) == 2
        assert "get_destination_cooperative_tensor" not in sources[writes[0].kernel_id]
        assert "get_destination_cooperative_tensor" in sources[writes[1].kernel_id]
        assert "+= acc[j]" in sources[writes[1].kernel_id]
    assert all(tape.plan.slots[arg.slot_id].storage is not StorageClass.EPISODE_RW
               for op in _launches(tape.backward_plan) for arg in op.bindings
               if arg.access is not AccessMode.READ)
    hi, index = tape.pe6["layers.0.W_gu"]
    assert index == 0 and tape.pe6["layers.1.W_gu"] == (hi, 1)
    iterations = [op for op in launches if "pe6_iterate" in op.op_id
                  and any(arg.slot_id == tape.slots[hi] for arg in op.bindings)]
    assert len(iterations) == steps
    for op, (a, _, _) in zip(iterations, ad._PE6_COEFFS[:steps], strict=True):
        assert op.grid[2] == 2 and f"{a!r}f" in sources[op.kernel_id]


def test_serial_dense_plan_and_odd_ce_stripes():
    cfg = _config(concurrent_dx_dw=False,
                  null_sink=False, ce_chunk=19, vocab_size=259, ema_poles=0)
    tape = emit_metal4_training_tape(cfg)
    assert not any(e.concurrent for e in tape.plan.epochs)
    assert not any(name.endswith(("_read", "_gain", "fg_bias")) for name in tape.param_shapes)
    assert not any(name.startswith("ema") for name in tape.slots)
    stripes = [op for op in _launches(tape.plan) if "ce_softmax" in op.op_id]
    assert [op.grid[0] for op in stripes] == [19, 19, 19, 7]
    assert tape.plan.slots[tape.slots["ce.z"]].shape == (19, 260)


@pytest.mark.parametrize("v", [256, 200058])
def test_ce_weight_gradient_writes(v):
    n, d, tile = 128, 64, 4096
    tape = emit_chunked_ce_v2_tape(n, d, v, chunk=32, softcap=30., v_tile=tile)
    verify_execution_plan(tape.plan)
    checks = [op for op in _launches(tape.plan) if "gradient_finite" in op.op_id]
    assert {op.bindings[0].slot_id for op in checks} == {tape.slots["dx"], tape.slots["grad.lm_head"]}
    assert all(op.bindings[1].slot_id == tape.slots["loss"] for op in checks)
    dw = tape.slots["grad.lm_head"]
    writes = [(op, b) for op in _launches(tape.plan) for b in op.bindings
              if b.slot_id == dw and b.access is not AccessMode.READ]
    if v > 65536:
        assert len(writes) == ceil(v / tile)
        assert all("acc" not in op.kernel_id for op, _ in writes)
        assert sorted(b.byte_offset for _, b in writes) == [i * d * 4 for i in range(0, v, tile)]
        assert tape.plan.slots[tape.slots["ce.z"]].shape == (n, tile)
        softmax = [op for op in _launches(tape.plan) if "ce_dz" in op.op_id]
        assert len(softmax) == ceil(v / tile) * ceil(n / 32)
        assert all("bfloat4" in k.msl_source for k in tape.plan.kernels if "ce_dz" in k.kernel_id)
    else:
        assert ["acc" in op.kernel_id for op, _ in writes] == [False, True, True, True]


@pytest.mark.parametrize("optimizer", ["adamw", "muon_pe6"])
def test_all_candidate_checks_precede_persistent_writes(optimizer):
    tape = emit_metal4_training_tape(_config(optimizer=optimizer))
    launches = _launches(tape.plan)
    sources = {k.kernel_id: k.msl_source for k in tape.plan.kernels}
    checks = [i for i, op in enumerate(launches) if "_candidate" in op.op_id]
    assert len(checks) == len(tape.param_shapes)
    assert any("optimizer_finite" in op.op_id for op in launches[:min(checks)])
    for idx in checks:
        source = sources[launches[idx].kernel_id]
        assert "finite_f32(w)" in source and "finite_f32(float(bfloat(w)))" in source
        assert "flag_nonfinite(loss)" in source
    written = set()
    for i, op in enumerate(launches):
        for arg in op.bindings:
            slot = tape.plan.slots[arg.slot_id]
            if arg.access is not AccessMode.READ and slot.storage is StorageClass.EPISODE_RW:
                assert i > max(checks)
                assert "loss[1]" in sources[op.kernel_id] and "_commit" in op.op_id
                written.add(slot.name)
    assert written == {s.name for s in tape.plan.slots if s.storage is StorageClass.EPISODE_RW}


def _check_wipe(receipt, plan):
    assert isinstance(receipt, WipeReceipt)
    assert receipt.verified_zero and receipt.residency_detached
    assert receipt.verify_zero_status == 0 and receipt.allocation_count == 0
    assert not receipt.quarantine_triggered
    assert receipt.wiped_slots == plan.wipe_slots
    assert receipt.wiped_bytes >= sum(plan.slots[i].nbytes for i in plan.wipe_slots)


class _MemoryMetal:
    """Exercise native slot ownership and transfer with known output sentinels."""

    def __init__(self, tape):
        self.tape = tape
        self.compiles = self.closes = 0
        self.calls = []

    def compile_program(self, kernels, buckets, *, mode):
        assert mode == "direct_m4"
        assert kernels and set(buckets) == {1, ("forward_backward", 1)}
        self.compiles += 1
        return buckets

    def open_episode(self, buckets, bindings):
        slots = {}
        for desc in buckets[1]["slots"]:
            i = desc["slot_id"]
            kind, _, data = bindings[i]
            assert kind == "owned"
            slots[i] = bytearray(data if data is not None else desc["nbytes"])
            assert len(slots[i]) == desc["nbytes"]
        return slots

    def write_slot_bytes(self, slots, i, data):
        assert i in self.tape.plan.wipe_slots
        memoryview(slots[i])[:] = data

    def read_slot_bytes(self, slots, i):
        return bytes(slots[i])

    def read_slot_range(self, slots, i, offset, nbytes):
        return bytes(slots[i][offset:offset+nbytes])

    def submit(self, slots, width, packed, *, sync, profile, grid_overrides, plan_kind=""):
        assert width == 1 and sync and len(packed) == 256 and not grid_overrides
        ids = self.tape.slots
        self.calls.append((plan_kind, struct.unpack_from("<I6fI", slots[ids["ctrl"]])))
        struct.pack_into("<ff", slots[self.tape.plan.out_slot], 0, 2.75, 0.)
        struct.pack_into("<f", slots[ids["grad.lm_head"]], 0, 1.5)
        return dict(ticket_id=len(self.calls), completed=True, cpu_encode_us=3.,
                    hw_gpu_ms=1.25 if profile else None, allocator_bytes=sum(map(len, slots.values())))

    def close_episode(self, slots):
        self.closes += 1
        total = 0
        for i in self.tape.plan.wipe_slots:
            total += len(slots[i])
            slots[i][:] = bytes(len(slots[i]))
        assert not any(any(slots[i]) for i in self.tape.plan.wipe_slots)
        slots.clear()
        return dict(wiped_slots=self.tape.plan.wipe_slots, wipe_verified=True,
                    residency_detached=True, verify_zero_status=0,
                    allocation_count=0, wiped_bytes=total, quarantine_triggered=False)


def _batch(tape):
    rng = np.random.default_rng(17)
    cfg = tape.config
    weights = {}
    for name, shape in tape.param_shapes.items():
        if name.endswith("_norm"):
            value = np.ones(shape)
        else:
            value = rng.normal(0., .5 / shape[-1] ** .5, shape)
        weights[name] = bf16_fence_np(value.reshape(shape))
    n = cfg.batch_size * cfg.seq_len
    x = bf16_fence_np(rng.normal(size=(n, cfg.d_model)))
    targets = rng.integers(0, cfg.vocab_size, size=n, dtype=np.int32)
    targets[::5] = -100
    targets[1::7] = cfg.vocab_size
    targets[-1] = cfg.vocab_size - 1
    return weights, x, targets


def test_graph_labels_validated_before_submission():
    graph = ad.build_training_graph(
        training_decoder(tiny=True), batch_size=1, seq_len=8, loss=ad.LossSpec(ignore_index=-7),
        opt=ad.OptimizerSpec(kind="adamw", emb_lr_scale=1., mup_width_scale=False))
    with pytest.raises(ValueError, match="ignore_index"):
        emit_metal4_training_tape(graph, ignore_index=-1, allow_dense_projection=True)
    tape = emit_metal4_training_tape(graph, allow_dense_projection=True)
    ext = _MemoryMetal(tape)
    weights, x, _ = _batch(tape)
    with Metal4TrainingRunner(ext=ext).open_session(tape, weights) as session:
        for value in (-100, -1, graph.spec.vocab, 2**32 + 1, 2**32 - 7, 2**64 - 7):
            labels = np.full(8, value, dtype=np.uint64 if value > 0 else np.int64)
            with pytest.raises(ValueError, match="Invalid CE label"):
                session.step(x, labels, lr=.001, wd=.01, step_idx=0)
            with pytest.raises(ValueError, match="Invalid CE label"):
                session.forward_backward(x, labels)
        with pytest.raises(ValueError, match="integer label"):
            session.step(x, np.ones(8), lr=.001, wd=.01, step_idx=0)
        assert not ext.calls
        labels = np.arange(8, dtype=np.int64)
        labels[0], labels[-1] = -7, graph.spec.vocab - 1
        session.step(x, labels, lr=.001, wd=.01, step_idx=0)
        assert len(ext.calls) == 1
        sent = session.read_slot_bytes(tape.slots["targets"])
        np.testing.assert_array_equal(np.frombuffer(sent, dtype="<i4"), labels)
    _check_wipe(session.wipe_receipt, tape.plan)


@pytest.mark.parametrize("ce_only", [False, True])
def test_config_labels_keep_permissive_masking(ce_only):
    tape = emit_chunked_ce_v2_tape(64, 64, 256) if ce_only else emit_metal4_training_tape(_config())
    ext = _MemoryMetal(tape)
    weights, x, _ = _batch(tape)
    with Metal4TrainingRunner(ext=ext).open_session(tape, weights) as session:
        labels = np.full(64, 2**32 + 1, dtype=np.uint64)
        session.step(x, labels, lr=.001, wd=.01, step_idx=0)
        sent = session.read_slot_bytes(tape.slots["targets"])
        assert len(ext.calls) == 1 and np.all(np.frombuffer(sent, dtype="<i4") == -1)
    _check_wipe(session.wipe_receipt, tape.plan)


def test_training_session_cache_and_teardown():
    tape = emit_metal4_training_tape(_config())
    ext = _MemoryMetal(tape)
    runner = Metal4TrainingRunner(ext=ext)
    weights, x, targets = _batch(tape)
    with runner.open_session(runner.compile(tape), weights) as session:
        loss, grads = session.forward_backward(x, targets)
        assert loss == pytest.approx(2.75)
        assert grads["lm_head"][0, 0] == pytest.approx(1.5)
        receipt = session.step(x, targets, lr=.003, wd=.01, step_idx=0, profile=True)
        assert receipt.loss == pytest.approx(loss) and not receipt.nonfinite
        assert receipt.gpu_ms == pytest.approx(1.25)
        assert receipt.cpu_encode_us == pytest.approx(3.)
        assert receipt.mutable_mem_bytes > 0 and receipt.tok_per_s > 0
        assert [kind for kind, _ in ext.calls] == ["forward_backward", ""]
        assert ext.calls[-1][1][1:7] == pytest.approx((.003, .01, .9, .95, .1, .05))
        masters = session.read_weights()
        assert masters.keys() == weights.keys()
        for key, value in masters.items():
            np.testing.assert_allclose(value, weights[key], rtol=1e-5, atol=1e-5)
    _check_wipe(session.wipe_receipt, tape.plan)
    assert session.closed and session.close() == session.wipe_receipt
    with pytest.raises(RuntimeError):
        session.read_weights()
    with pytest.raises(RuntimeError, match="abort"):
        with runner.open_session(tape, weights) as aborted:
            raise RuntimeError("abort")
    _check_wipe(aborted.wipe_receipt, tape.plan)
    assert ext.compiles == 1 and ext.closes == 2


@pytest.mark.parametrize("slot", ["dx", "grad.lm_head"])
def test_ce_rejects_corrupt_gradient_readback(slot):
    tape = emit_chunked_ce_v2_tape(32, 32, 256)

    class CorruptGradient(_MemoryMetal):
        def submit(self, slots, *args, **kwargs):
            result = super().submit(slots, *args, **kwargs)
            struct.pack_into("<f", slots[tape.slots[slot]], 0, np.inf)
            return result

    weights, x, labels = _batch(tape)
    runner = Metal4TrainingRunner(ext=CorruptGradient(tape))
    with runner.open_session(tape, weights) as session:
        with pytest.raises(FloatingPointError, match="gradient"):
            session.forward_backward(x, labels)
    _check_wipe(session.wipe_receipt, tape.plan)


def test_session_tall_pe6_readback_and_failed_wipe():
    tape = emit_metal4_training_tape(_config(n_layers=2, optimizer="hybrid_muon"))
    name = "layers.1.W_gu"
    slot, index = tape.pe6[name]
    matrix = np.arange(prod(tape.param_shapes[name]), dtype=np.float32).reshape(tape.param_shapes[name])
    matrix = bf16_fence_np(matrix)
    packed = (matrix.T.copy().view(np.uint32) >> 16).astype("<u2").tobytes()

    class FaultyWipe(_MemoryMetal):
        def submit(self, slots, *args, **kwargs):
            start = index * len(packed)
            slots[tape.slots[slot]][start:start+len(packed)] = packed
            return super().submit(slots, *args, **kwargs)

        def close_episode(self, slots):
            return dict(super().close_episode(slots), quarantine_triggered=True)

    weights, x, targets = _batch(tape)
    ext = FaultyWipe(tape)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        with Metal4TrainingRunner(ext=ext).open_session(tape, weights) as session:
            session.step(x, targets, lr=.001, wd=0., step_idx=1)
            np.testing.assert_allclose(session.read_pe6(name), matrix, rtol=1e-5, atol=1e-5)
    assert session.closed and ext.closes == 1


@pytest.fixture(scope="module")
def live_runner():
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or int(platform.mac_ver()[0].split(".")[0]) < 26):
        pytest.skip("requires Apple silicon and macOS 26+")
    ext = load_metal4_ext()
    if not ext.device_info()["supports_apple10"]:
        pytest.skip("requires Apple10")
    return Metal4TrainingRunner(ext=ext)


def _assert_relative(got, expected, limit=1e-2):
    assert got.shape == expected.shape
    diff = np.linalg.norm(got.astype(np.float64) - expected)
    error = diff / max(np.linalg.norm(expected), 1e-12)
    assert error < limit


def _attention(cfg, params, x):
    """Causal grouped attention with a null column."""
    b, t, h, kv, d = cfg.batch_size, cfg.seq_len, cfg.n_heads, cfg.kv_groups, cfg.head_dim
    qkv = (x @ params["W_qkv"].T).reshape(b, t, -1)
    q = qkv[..., :h*d].reshape(b, t, h, d).swapaxes(1, 2)
    groups = np.arange(h) // (h // kv)
    k, v = (qkv[..., i:i+kv*d].reshape(b, t, kv, d).swapaxes(1, 2)[:, groups]
            for i in (h*d, (h+kv)*d))
    lag = np.arange(t)[:, None] - np.arange(t)
    mask = np.where((lag >= 0) & (lag < cfg.local_window), 0., -np.inf)
    scores = (q @ k.swapaxes(-1, -2)) / d**.5 + mask
    if cfg.null_sink:
        scores = ad._cat((scores, np.zeros((b, h, t, 1))))
    values = scores.softmax()[..., :t] @ v
    return values.swapaxes(1, 2).reshape(b*t, h*d) @ params["W_o"].T


def _reference(tape, weights, x, targets):
    """Differentiate a separate FP64 forward pass on the exact BF16 inputs."""
    cfg = tape.config
    labels = np.where((targets >= 0) & (targets < cfg.vocab_size), targets, -100)

    def rms(value):
        return value * ((value * value).mean(-1, True) + 1e-6) ** -.5

    def loss(hidden, *arrays):
        params = dict(zip(weights, arrays, strict=True))
        if not tape.ce_only:
            layer = {name.removeprefix("layers.0."): value for name, value in params.items()}
            for _ in range(cfg.loop_passes):
                for branch in ("attn", "ffn"):
                    y = rms(hidden) * layer[branch + "_norm"]
                    if branch == "attn":
                        delta = _attention(cfg, layer, y)
                    else:
                        pair = y @ layer["W_gu"].T
                        gate, up = pair[:, :cfg.ffn_dim], pair[:, cfg.ffn_dim:]
                        delta = (gate * gate.sigmoid() * up) @ layer["W_dn"].T
                    hidden = hidden + delta
            hidden = rms(hidden) * params["final_norm"]
        return ad.linear_ce_numpy(hidden, params["lm_head"], labels, softcap=cfg.softcap)

    value, grads = ad.vjp_numpy(loss, x, *weights.values())
    return value, dict(zip(("x", *weights), grads, strict=True))


def test_fp64_reference_directional_derivative():
    tape = emit_metal4_training_tape(_config())
    weights, x, targets = _batch(tape)
    _, grads = _reference(tape, weights, x, targets)
    direction = np.random.default_rng(45).normal(size=x.shape)
    direction /= np.linalg.norm(direction)
    plus, minus = (_reference(tape, weights, x + delta * direction, targets)[0]
                   for delta in (1e-5, -1e-5))
    np.testing.assert_allclose((plus - minus) / 2e-5, np.sum(direction * grads["x"]),
                               rtol=1e-6, atol=1e-9)


def test_live_looped_gradient_parity(live_runner):
    tape = emit_metal4_training_tape(_config(activation_checkpointing=True))
    weights, x, targets = _batch(tape)
    ref_loss, ref_grads = _reference(tape, weights, x, targets)
    with live_runner.open_session(tape, weights) as session:
        loss, grads = session.forward_backward(x, targets)
        assert loss == pytest.approx(ref_loss, abs=1e-2)
        assert grads.keys() == ref_grads.keys()
        for name in weights:
            assert grads[name].shape == ref_grads[name].shape

        def flat(values):
            return np.concatenate([values[key].ravel() for key in sorted(values)])

        _assert_relative(flat(grads), flat(ref_grads))
        _assert_relative(grads["x"], ref_grads["x"])
    _check_wipe(session.wipe_receipt, tape.plan)


@pytest.mark.parametrize("vocab", [256, 200058])
def test_live_masked_softcap_ce(live_runner, vocab):
    tape = emit_chunked_ce_v2_tape(64, 32, vocab, chunk=32, softcap=2., v_tile=4096)
    weights, x, targets = _batch(tape)
    ref_loss, ref_grads = _reference(tape, weights, x, targets)
    with live_runner.open_session(tape, weights) as session:
        loss, grads = session.forward_backward(x, targets)
        assert loss == pytest.approx(ref_loss, abs=1e-2)
        for key in ("x", "lm_head"):
            _assert_relative(grads[key], ref_grads[key])
        ignored = (targets < 0) | (targets >= vocab)
        np.testing.assert_allclose(grads["x"][ignored], 0., atol=1e-5)
        loss, grads = session.forward_backward(x, np.full_like(targets, -1))
        assert loss == pytest.approx(0., abs=1e-5)
        for grad in grads.values():
            np.testing.assert_allclose(grad, 0., atol=1e-5)
    _check_wipe(session.wipe_receipt, tape.plan)


@pytest.mark.parametrize("steps", [2, 6])
def test_live_muon_pe6(live_runner, steps):
    # Keep the number of valid rows above the matrix rank after masking.
    tape = emit_metal4_training_tape(_config(optimizer="hybrid_muon", batch_size=8, pe6_steps=steps))
    weights, x, targets = _batch(tape)
    name = "layers.0.W_gu"
    with live_runner.open_session(tape, weights) as session:
        _, grads = session.forward_backward(x, targets)
        g = grads[name].astype(np.float64)
        assert np.linalg.norm(g) > 0
        # First Nesterov step starts from zero momentum.
        ref = ad.pe6_orthogonalize_np(g + .95 * g, steps=steps)
        receipt = session.step(x, targets, lr=.003, wd=.01, step_idx=0)
        assert not receipt.nonfinite
        _assert_relative(session.read_pe6(name), ref, 2e-2)
        updated, _, _ = ad.muon_step_np(weights[name], g, 0., 0., lr=.003, weight_decay=.01, steps=steps)
        _assert_relative(session.read_weights()[name] - weights[name], updated - weights[name], 2e-2)
    _check_wipe(session.wipe_receipt, tape.plan)


@pytest.mark.parametrize("optimizer", ["adamw", "muon_pe6"])
def test_live_failed_step_preserves_entire_state(live_runner, optimizer):
    tape = emit_metal4_training_tape(_config(optimizer=optimizer))
    weights, x, labels = _batch(tape)
    weights["layers.0.W_o"][0, 0] = 1.
    mutable = [s.slot_id for s in tape.plan.slots if s.storage is StorageClass.EPISODE_RW]
    with live_runner.open_session(tape, weights) as session:
        before = {slot: session.read_slot_bytes(slot) for slot in mutable}
        receipt = session.step(x, labels, lr=1e20, wd=1e20, step_idx=0)
        assert receipt.nonfinite and np.isfinite(receipt.loss)
        # A failed transaction may not write to any persistent buffer.
        assert before == {slot: session.read_slot_bytes(slot) for slot in mutable}
        # The FP32 candidate is finite but rounds to infinity in BF16.
        receipt = session.step(x, np.full_like(labels, -1), lr=1., wd=3.4e38, step_idx=0)
        assert receipt.nonfinite and np.isfinite(receipt.loss)
        assert before == {slot: session.read_slot_bytes(slot) for slot in mutable}
        assert not session.step(x, labels, lr=.001, wd=.01, step_idx=0).nonfinite
    _check_wipe(session.wipe_receipt, tape.plan)


def test_live_global_grad_clip(live_runner):
    tape = emit_metal4_training_tape(_config(max_norm=.001))
    weights, x, labels = _batch(tape)
    with live_runner.open_session(tape, weights) as session:
        _, gradients = session.forward_backward(x, labels)
        norm = np.sqrt(sum(np.sum(gradients[key].astype(np.float64)**2) for key in weights))
        assert norm > tape.config.max_norm
        assert not session.step(x, labels, lr=.001, wd=0., step_idx=0).nonfinite
        first = np.frombuffer(session.read_slot_bytes(tape.slots["m.lm_head"]), dtype="<f4")
        expected = (1 - tape.config.beta1) * gradients["lm_head"] * tape.config.max_norm / norm
        _assert_relative(first.reshape(expected.shape), expected, 1e-4)
    _check_wipe(session.wipe_receipt, tape.plan)


def test_live_ce_rejects_infinite_hidden_gradient(live_runner):
    tape = emit_chunked_ce_v2_tape(32, 32, 256)
    # A single valid row gives finite uniform logits and dH above FP32 max.
    head = np.full((256, 32), 3.e38, dtype=np.float32)
    head[0] *= -1
    x = np.zeros((32, 32), dtype=np.float32)
    labels = np.full(32, -1, dtype=np.int32)
    labels[0] = 0
    with live_runner.open_session(tape, {"lm_head": head}) as session:
        receipt = session.step(x, labels, lr=0., wd=0., step_idx=0)
        assert receipt.nonfinite and np.isfinite(receipt.loss)
        with pytest.raises(FloatingPointError):
            session.forward_backward(x, labels)
    _check_wipe(session.wipe_receipt, tape.plan)


def test_live_descent_and_two_episode_wipe(live_runner):
    tape = emit_metal4_training_tape(_config())
    weights, _, targets = _batch(tape)
    tokens = np.arange(targets.size, dtype=np.int32) % 23
    with live_runner.open_session(tape, weights) as session:
        losses = []
        for step in range(10):
            receipt = session.step(tokens, targets, lr=.001, wd=.01, step_idx=step, profile=True)
            assert not receipt.nonfinite
            losses.append(receipt.loss)
        assert losses[-1] < losses[0]
        assert np.all(np.diff(losses) <= 1e-3)
        assert np.linalg.norm(session.read_weights()["lm_head"] - weights["lm_head"]) > 0
    _check_wipe(session.wipe_receipt, tape.plan)
    # With a zero head and all labels masked, stale moments would move the
    # fresh master even though both its gradient and weight decay are zero.
    clean = dict(weights, lm_head=np.zeros_like(weights["lm_head"]))
    with live_runner.open_session(tape, clean) as fresh:
        np.testing.assert_allclose(fresh.read_weights()["lm_head"], 0., atol=1e-5)
        fresh.step(tokens, np.full_like(targets, -1), lr=.001, wd=0., step_idx=0)
        np.testing.assert_allclose(fresh.read_weights()["lm_head"], 0., atol=1e-5)
    _check_wipe(fresh.wipe_receipt, tape.plan)
