"""CPU regressions for Metal episode isolation, compilation and generated kernels."""
from dataclasses import replace

import numpy as np
import pytest


@pytest.fixture
def lease_runners():
    from selkie.tests.test_hardening_native_audit import runners

    with_fixture = runners.__wrapped__()
    try:
        single, compiled, pair, _, owner = next(with_fixture)
        slots = [dict(slot_id=s.slot_id, storage=s.storage.value, nbytes=s.nbytes)
                 for s in compiled.plans[0].slots]
        program = pair.compile_custom({}, [], [], slots)
        single.ext.close_episode.return_value.update(wiped_bytes=288, allocation_count=0)
        pair.ext.close_episode.return_value.update(wiped_bytes=288, allocation_count=0)
        yield single, compiled, pair, program, owner
    finally:
        with_fixture.close()


def test_first_single_fence_failure_blocks_first_pair(lease_runners):
    single, compiled, pair, program, owner = lease_runners
    single.ext.close_episode.side_effect = RuntimeError("fence failed")
    single.ext.is_quarantined.return_value = True
    with pytest.raises(RuntimeError, match="fence failed"), single.open_episode(compiled, {1: owner}):
        pass
    with pytest.raises(ValueError, match="quarantin"), pair.open_episode(program, {1: owner}):
        pass
    pair.ext.open_episode.assert_not_called()


def test_rejected_first_pair_still_tracks_buffer_aliases(lease_runners):
    from contextlib import ExitStack

    single, compiled, pair, program, owner = lease_runners
    pair.ext.dlpack_buffer_identity.return_value = 37
    base = np.zeros(8, np.float32)
    view = base.view()
    with ExitStack() as stack:
        with single.open_episode(compiled, {1: owner}):
            with pytest.raises(ValueError), pair.open_episode(program, {1: owner}):
                pass
            stack.enter_context(single.open_episode(compiled, {1: ("dlpack", base.__dlpack__(), base)}))
        with pytest.raises(ValueError, match="alias"), pair.open_episode(
                program, {1: ("dlpack", view.__dlpack__(), view)}):
            pass
    pair.ext.open_episode.assert_not_called()


@pytest.mark.parametrize("paired", [True, False])
def test_wrapper_construction_failure_closes_before_reborrow(lease_runners, monkeypatch, paired):
    from selkie.backends.metal4 import multi_cb_runner, runner

    single, compiled, pair, program, owner = lease_runners
    first, second = ((pair, program), (single, compiled))
    if not paired:
        first, second = second, first

    def fail(*args, **kwargs):
        raise MemoryError("no wrapper")

    module, name = ((multi_cb_runner, "MultiCbEpisodeSession") if paired
                    else (runner, "Metal4EpisodeSession"))
    monkeypatch.setattr(module, name, fail)
    with pytest.raises(MemoryError) as held, first[0].open_episode(first[1], {1: owner}):
        pass
    first[0].ext.close_episode.assert_called_once_with(first[0].ext.open_episode.return_value)
    with second[0].open_episode(second[1], {1: owner}):
        assert held.value.__traceback__ is not None


def test_nax_reject_preserves_committed_storage_through_rebound_view():
    from selkie.tests.test_hardening_metal import engine_model

    model = engine_model.__wrapped__()
    with model.open_episode() as ep:
        model.prefill(ep, [3], init_mtp=False)
        pending = model.verify_candidates(ep, [7])
        owned = pending.wide_hidden
        hidden = ep.slots["target.wide_hidden"]
        before = hidden.copy()
        assert before.any()
        pending.wide_hidden = hidden[:, None]
        assert model.commit_candidates(ep, pending, []) == 0
        assert ep.pos == 1 and not owned.any()
        np.testing.assert_allclose(hidden, before, atol=1e-5)
    assert not hidden.any()


@pytest.mark.parametrize("draft", [True, False])
def test_nax_retired_buffers_are_bounded_and_scrubbed(draft):
    from selkie.tests.test_hardening_metal import engine_model

    model = engine_model.__wrapped__()
    handles = []
    with model.open_episode() as ep:
        model.prefill(ep, [3])
        initial = len(ep._buffers)
        for i in range(6):
            if draft:
                model.draft_mtp(ep, num_draft=2)
                handles.extend(ep.round_temps["tentative"].values())
                model.draft_mtp(ep, num_draft=1)
            else:
                key = "target.wide_hidden"
                handles.append(ep.slots[key])
                model._publish([(ep.slots, key, None, np.full_like(handles[-1], i + 1))])
            assert ep.pos == 1 and not ep.round_temps
        assert len(ep._buffers) <= initial + 1
    assert ep.receipt.all_bitwise_zero and all(not a.any() for a in handles)


def test_nax_sparse_ties_past_16_bit_block_boundary(monkeypatch):
    from types import SimpleNamespace
    from selkie.backends.metal4_nax import qwen4_engine as engine

    # Run the Metal selection branch on the host, with identity projection and SDPA.
    class Backend:
        bfloat16 = np.float32
        fast = SimpleNamespace(scaled_dot_product_attention=lambda q, *a, **kw: q)
        sigmoid = staticmethod(lambda x: np.full_like(x, .5))

        def __getattr__(self, key):
            return getattr(np, key)

    monkeypatch.setattr(engine, "_qsa_rms_rope_kernel", lambda xp: lambda inputs, **kw: inputs[:1])
    cfg = SimpleNamespace(n_heads=1, kv_heads=1, head_dim=1, index_heads=1, index_dim=1,
                          rope_dim=0, budget=8, kv_codec="bf16")
    n = 65537
    row = np.zeros((1, 1, 1), np.float32)
    _, *_, selected = engine.sparse_indexer_attention(
        Backend(), cfg, np.zeros((1, 1, 2), np.float32), row, row, row, row,
        *([np.ones(1, np.float32)] * 4), np.zeros((1, 2, n*4, 1, 1), np.float32),
        np.zeros((1, n, 1), np.float32), row, n*4)
    np.testing.assert_array_equal(selected[0], [list(range(8)) + [n*4]])
    # Finite zeros still outrank an overflowed block with a lower ID.
    blocks = np.array([[[2**65], [0], [0]]], np.float32)
    with np.errstate(over="ignore"):
        _, *_, selected = engine.sparse_indexer_attention(
            Backend(), cfg, np.zeros((1, 1, 2), np.float32), row, row,
            np.full_like(row, 2**65), row, *([np.ones(1, np.float32)] * 4),
            np.zeros((1, 2, 12, 1, 1), np.float32), blocks, row, 12)
    np.testing.assert_array_equal(selected[0], [list(range(4, 13))])


@pytest.mark.parametrize("phase", ["targets", "gradient"])
def test_nax_training_transaction_owns_inputs_through_gradient_copy(monkeypatch, phase):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from selkie.tests.test_training_metal4 import (
        _MemoryMetal, Metal4TrainingRunner, emit_chunked_ce_v2_tape,
    )

    tape = emit_chunked_ce_v2_tape(1, 8, 8)
    runner = Metal4TrainingRunner(ext=_MemoryMetal(tape))
    paused, resume, started, changed = Event(), Event(), Event(), Event()
    with runner.open_session(tape, {"lm_head": np.ones((8, 8), "f")}) as session:
        write = session._episode.write_slot_bytes
        read = session._read_f32

        def pause():
            paused.set()
            assert resume.wait(5)

        def write_slot(slot, data):
            write(slot, data)
            if slot == tape.slots["targets"]:
                if data[0] == 2:
                    changed.set()
                elif phase == "targets":
                    pause()

        def read_gradient(name, shape):
            if phase == "gradient" and name == "grad.lm_head":
                pause()
            return read(name, shape)

        def step():
            started.set()
            session.step(np.full((1, 8), 2, "f"), [2], lr=0., wd=0., step_idx=0)

        monkeypatch.setattr(session._episode, "write_slot_bytes", write_slot)
        monkeypatch.setattr(session, "_read_f32", read_gradient)
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(session.forward_backward, np.ones((1, 8), "f"), [1])
            try:
                assert paused.wait(3)
                second = pool.submit(step)
                assert started.wait(3)
                assert not changed.wait(.15)
            finally:
                resume.set()
            first.result()
            second.result()
            assert changed.is_set()


def test_nax_fp8_cache_preserves_large_finite_query_range():
    from selkie.backends.metal3_simdgroup.emit import (
        emit_flash_decoding_metal3, run_flash_decoding_metal3,
    )

    q = np.zeros((1, 1, 8), "f")
    q[0, 0, 0] = 1e5
    k = np.zeros((1, 2, 8), "u1")
    k[0, :, 0] = [56, 64]
    v = np.full_like(k, 0x60)
    v[:, 1] = 0x68
    np.testing.assert_allclose(run_flash_decoding_metal3(q, k, v), 2., atol=1e-5)
    assert "threadgroup float queries" in emit_flash_decoding_metal3()


def test_nax_q4_ring_widens_activation_and_output_before_multiplication():
    from selkie.backends.metal3_simdgroup.emit import emit_draft_q4_ring_metal3

    src = emit_draft_q4_ring_metal3(linear=True)
    assert "rot[long(m) * D" in src
    assert "out[long(m) * Ring" in src


@pytest.mark.parametrize("packed", [False, True])
def test_nax_generalized_linear_uses_wide_offsets_and_separate_grid_axes(monkeypatch, packed):
    from selkie.backends.metal4_nax import emit_generalized as emit

    m, n, k = 65537, 65536, 64
    captured = {}

    def define(mx, name, header, source, inputs, outputs):
        captured["source"] = source
        return lambda **kw: [kw["grid"]]

    monkeypatch.setattr(emit, "_definition", define)
    monkeypatch.setattr(emit, "metal_available", lambda: True)
    from types import SimpleNamespace
    xp = SimpleNamespace(float32=np.float32, uint32=np.uint32, float16=np.float16,
                         bfloat16=np.float16)
    x = np.zeros((m, k), np.float16)
    if packed:
        scales = np.ones((n, 1), np.float16)
        grid = emit.run_q4_g64_linear(xp, x, np.zeros((n, k//8), np.uint32), scales, scales)
    else:
        grid = emit.run_bf16_linear(xp, x, np.zeros((n, k), np.float16))
    assert max(grid) < 2**32 and np.prod(grid, dtype=np.int64) == m*n*32
    assert "uint cell" not in captured["source"] and "ulong row" in captured["source"]


def test_nax_router_places_nan_after_finite_and_negative_infinity():
    from selkie.backends.metal4_nax.emit_generalized import _route, run_softmax_topk_router

    x = np.array([[np.nan, 2., 1., -np.inf, np.nan]], "f")
    ids, probs = run_softmax_topk_router(np, x, 4)
    np.testing.assert_array_equal(ids, [[1, 2, 3, 0]])
    assert np.isnan(probs).all()
    src = _route(5, 4, "softmax_topk")
    assert "0x7f800000u" in src and "rank[j-1]" in src
    assert "while (j && key > rank[j-1])" not in src


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("bad", [
    dict(wiped_bytes=287), dict(allocation_count=1), dict(verify_zero_status=1),
    dict(residency_detached=False), dict(quarantine_triggered=True),
])
def test_incomplete_external_wipe_rejected_and_pinned(lease_runners, paired, bad):
    single, compiled, pair, program, owner = lease_runners
    first, second = ((pair, program), (single, compiled))
    if not paired:
        first, second = second, first
    first[0].ext.close_episode.return_value.update(bad)
    with pytest.raises(RuntimeError, match="cleanup failed"), first[0].open_episode(
            first[1], {1: owner}) as session:
        pass
    with pytest.raises(RuntimeError):
        session.close()
    with pytest.raises(ValueError, match="quarantin"), second[0].open_episode(second[1], {1: owner}):
        pass
    second[0].ext.open_episode.assert_not_called()


@pytest.mark.parametrize(("config", "expected"), [
    ({}, 2 * 1048576 + 16 * 16 + 2 * (128 + 1024) * 1024 + 4 * 128 * 1024),
    ({"arm_a": dict(kind="moe", layers=3, tgs=2, n_experts=8, n_unique=2, expert_bytes=64),
      "arm_b": dict(kind="prefill", m=16, n=64, k=32)},
     3 * (8 * 64 + 2 * 4) + 2 * 16 + 2 * (16 + 64) * 32 + 4 * 16 * 64),
])
def test_builtin_pair_wipe_covers_both_arms(lease_runners, config, expected):
    _, _, pair, _, _ = lease_runners
    program = pair.compile_builtin(config)
    pair.ext.close_episode.return_value.update(wiped_bytes=expected)
    with pair.open_episode(program):
        pass
    pair.ext.close_episode.return_value.update(wiped_bytes=expected - 1)
    with pytest.raises(RuntimeError, match="cleanup failed"), pair.open_episode(program):
        pass


def test_single_wipe_checks_largest_shared_scratch():
    from selkie.tests.test_metal4_runner import Metal4Runner, _Metal, _small, _change, _weight

    class ShortWipe(_Metal):
        def close_episode(self, ep):
            return dict(super().close_episode(ep), wiped_bytes=256 + 32 + 128 + 32)

    plan = _small(4)
    large = _change(plan, slots=(*plan.slots[:-1], replace(plan.slots[-1], nbytes=4096)))
    runner = Metal4Runner(ext=ShortWipe())
    compiled = runner.compile_buckets((_small(), large))
    with pytest.raises(RuntimeError, match="cleanup failed"), runner.open_episode(compiled, _weight(bytes(32))):
        pass


def test_metal_admission_rechecks_hardware_line_on_cache_hit():
    from selkie.ir import AccessMode
    from selkie.lower.execution_plan import (
        BarrierKind, BufferBinding, BufferSlot, EpochStep, KernelArtifactRef,
        LaunchNode, StorageClass, build_execution_plan,
    )
    from selkie.tests.test_metal4_runner import Metal4Runner, _Metal

    slots = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
             BufferSlot(1, "out", StorageClass.CTRL_IO, 256))
    ops = tuple(LaunchNode(f"write_{i}", "write", (1, 1, 1), (1, 1, 1), 0,
                           (BufferBinding(0, 1, i, AccessMode.WRITE, 4),)) for i in (0, 64))
    kernel = KernelArtifactRef("write", "write", "write", "kernel void write() {}")
    plan = build_execution_plan(1, slots, (EpochStep(0, True, BarrierKind.NONE, (), ops),),
                                (kernel,), rcb_slot=0, out_slot=1)
    runner = Metal4Runner(ext=_Metal())
    runner.compile_buckets((plan,), cache_line_bytes=64)
    with pytest.raises(ValueError, match="cache line"):
        runner.compile_buckets((plan,), cache_line_bytes=128)
    assert runner.ext.compiles == 1


def test_pair_module_initializer_has_all_python_fields():
    from pathlib import Path
    from selkie.backends.metal4 import multi_cb_runner

    src = Path(multi_cb_runner.__file__).with_name("multi_cb_ext.cpp").read_text()
    init = src.split("PyModuleDef module = {", 1)[1].split("};", 1)[0]
    assert len(init.rstrip().rstrip(",").split(",")) == 9


def test_streams_unpack_table_checks_the_emitted_decoder(monkeypatch):
    from selkie.backends.metal4 import fp16_unpack_kernels as unpack

    assert unpack.verify_e2m1_bitexact_fp32_table()
    monkeypatch.setattr(unpack, "_UNPACK", unpack._UNPACK.replace("<< 12", "<< 11"))
    assert not unpack.verify_e2m1_bitexact_fp32_table()


@pytest.mark.parametrize("warmup", [0, 1])
def test_streams_capture_rejects_async_before_restore_or_submit(warmup):
    from unittest.mock import Mock
    from selkie.backends.metal4.counter_capture import capture_session_dispatch_windows
    from selkie.backends.metal4.runner import Metal4EpisodeSession
    from selkie.tests.test_metal4_runner import make_rcb

    ext, restore = Mock(), Mock()
    ext.episode_stats.return_value = {}
    ext.submit.side_effect = [
        dict(ticket_id=1, cpu_encode_us=1, completed=False),
        dict(ticket_id=2, cpu_encode_us=1, completed=True, allocator_bytes=0, hw_gpu_ms=1),
        dict(ticket_id=3, cpu_encode_us=1, completed=True, allocator_bytes=0, hw_gpu_ms=1),
    ]
    session = Metal4EpisodeSession(ext, object(), None)
    session.submit(1, make_rcb(tokens=(1,)), sync=False)
    with pytest.raises(ValueError, match="asynchronous"):
        capture_session_dispatch_windows(session, 1, make_rcb(tokens=(2,)), warmup=warmup,
                                         repeats=1, restore_state_fn=restore)
    ext.submit.assert_called_once()
    restore.assert_not_called()


def test_streams_metal_dispatch_identity_and_malformed_summaries():
    from selkie.backends.metal4.counter_capture import normalize_xctrace_summary

    fields = dict(op_name="proj", kernel_family="proj", gpu_us=10)
    record = normalize_xctrace_summary({}, op_ids=["q", "k"], dispatch_count=2, **fields)
    assert record.op_ids == ("q", "k")
    with pytest.raises(ValueError):
        normalize_xctrace_summary({}, op_ids="query", **fields)
    with pytest.raises(ValueError):
        normalize_xctrace_summary([], **fields)
    with pytest.raises(ValueError):
        normalize_xctrace_summary({}, counter_units=[], **fields)


@pytest.mark.parametrize("direction", ["Read", "Write"])
def test_streams_missing_spill_direction_cannot_prove_improvement(direction):
    from selkie.backends.metal4.counter_capture import normalize_xctrace_summary
    from selkie.tests.test_hardening_counters_conc_audit import _verify

    fields = dict(op_name="target", kernel_family="target")
    key = f"Stack L1 {direction} Bandwidth"
    other = "Write" if direction == "Read" else "Read"
    both = {key: 1., f"Stack L1 {other} Bandwidth": 99.}
    before = normalize_xctrace_summary(both, gpu_us=100, **fields)
    after = normalize_xctrace_summary({key: 1.}, gpu_us=90, **fields)
    verdict = _verify([before], [after], (100, 90))
    assert not verdict.accepted
    assert "missing_counter" in verdict.rejection_reasons


def test_streams_discarded_outlier_cannot_fund_attribution():
    from selkie.backends.metal4.counter_capture import aggregate_dispatch_windows

    windows = [
        dict(total_ops=2, cb_gpu_ms=ms, ops=[
            dict(index=i, op_id=f"op{i}", kernel_id="proj", gpu_us=800)
        ])
        for i, repeats in enumerate(((1, 1, 1.9), (1, 1, 1))) for ms in repeats
    ]
    with pytest.raises(ValueError, match="budget"):
        aggregate_dispatch_windows(windows, baseline_uninst_us=1000)



def _compile_llama(**options):
    from selkie import llama3_8b

    return llama3_8b(layers=1, d_model=64, n_heads=2, head_dim=32, kv_heads=1,
                     ffn_dim=128, max_len=32, **options)


def _compile_live(spec, **options):
    from selkie import compile_model_metal4
    from selkie.tests.test_models_m2 import _fixture
    from selkie.tests.test_qwen4_direct_m4 import _HostOracle

    class Oracle(_HostOracle):
        def close_episode(self, ep):
            slots = next(iter(ep["program"].values()))["slots"]
            size = sum(s["nbytes"] for s in slots if s["storage"])
            return dict(super().close_episode(ep), wiped_bytes=size)

    return compile_model_metal4(spec, weights=_fixture(spec), ext=Oracle(), **options)


def test_compile_checks_final_cache_lines_after_epoch_passes():
    from selkie import VerificationError, compile_model_metal4, register_epoch_pass
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.lower.execution_plan import AccessMode, BufferBinding, StorageClass

    def writers(epochs, ctx):
        slot = next(s for s in ctx.layout.slots if s.storage is StorageClass.SCRATCH_TEMP
                    and s.nbytes >= 68)
        first, *rest = epochs
        ops = tuple(replace(first.ops[0], op_id=f"writer_{off}",
                            bindings=(BufferBinding(0, slot.slot_id, off, AccessMode.WRITE, 4),))
                    for off in (0, 64))
        return (replace(first, ops=ops, concurrent=True), *rest)

    spec = _compile_llama(vocab=96, max_verify_m=1)
    registry = register_epoch_pass("adjacent_writes", writers)
    hw = reference_hw_knowledge("m5_ultra_80c")
    small = replace(hw, memory=replace(hw.memory, cache_line_bytes=64))
    compile_model_metal4(spec, registry=registry, profile_or_hw=small)
    with pytest.raises(VerificationError, match="cache.line"):
        compile_model_metal4(spec, registry=registry, profile_or_hw=hw)


def test_compile_rejects_unsupported_pdl_after_epoch_passes():
    from selkie import VerificationError, compile_model_metal4, register_epoch_pass

    def pdl(epochs, ctx):
        first, *rest = epochs
        return (replace(first, ops=tuple(replace(o, pdl_overlap=True) for o in first.ops)), *rest)

    with pytest.raises(VerificationError, match="(?i)pdl"):
        compile_model_metal4(_compile_llama(vocab=96, max_verify_m=1),
                             registry=register_epoch_pass("unsupported_overlap", pdl))


def test_compile_checks_memory_after_scratch_coloring_and_debug_storage():
    from selkie import VerificationError
    from selkie.hw_knowledge import reference_hw_knowledge

    spec = _compile_llama(vocab=1024, max_verify_m=1)
    hw = reference_hw_knowledge("m5_ultra_80c")
    bare = _compile_live(spec, debug_logits=False)
    budget = max(sum(s.nbytes for s in bare.slots),
                 sum(s.nbytes for s in bare.lowering.execution_plan.slots))
    levels = tuple(replace(s, full_hit_bytes=budget) if s.kind == "main" else s
                   for s in hw.memory.levels)
    constrained = replace(hw, memory=replace(hw.memory, levels=levels))
    _compile_live(spec, profile_or_hw=constrained, debug_logits=False)
    with pytest.raises(VerificationError, match="memory"):
        _compile_live(spec, profile_or_hw=constrained, debug_logits=True)


def test_compile_preserves_batch_specialization():
    from selkie import dsl

    spec = _compile_llama(vocab=96, max_verify_m=4, max_batch=2)
    compiled = _compile_live(spec, overlay=dsl.DeploymentOverlay(batch=dsl.BatchTopology(1, 3)))
    assert (compiled.spec.max_batch, compiled.spec.max_verify_m) == (1, 3)
    with compiled.open_episode() as ep:
        ep.verify_candidates([3, 4, 5])
        assert ep.commit_candidates([0, 1, 2]) == 3


@pytest.mark.parametrize("pipelined", [True, False])
def test_compile_generation_with_only_wide_bucket(pipelined):
    compiled = _compile_live(_compile_llama(vocab=96, max_verify_m=4), buckets=(4,))
    result = compiled.runner().generate_ar([1], 3, pipelined=pipelined)
    assert result.tokens == [2, 3, 4]
    assert all(width == 4 for _, width in compiled.ext.submissions + compiled.ext.preparations)


def test_compile_direct_verify_invalidates_prior_pending():
    from selkie.backends.metal4.qwen4_plan import Qwen4Ctrl, _control

    compiled = _compile_live(_compile_llama(vocab=96, max_verify_m=4))
    with compiled.open_episode() as ep:
        ep.verify_candidates([3, 4, 5])
        ep.dispatch("target_verify", _control(ep, (7,)), Qwen4Ctrl(), False)
        with pytest.raises(RuntimeError, match="pending"):
            ep.commit_candidates([0, 1, 2])
        assert ep.pos == 0


@pytest.mark.parametrize("invalid", ["missing", "row", "token", "mismatch"])
def test_compile_direct_draft_validates_feature_and_token_controls(invalid):
    from selkie import Qwen4Config, qwen4_mtp
    from selkie.backends.metal4.qwen4_plan import Qwen4Ctrl, _control

    spec = qwen4_mtp(Qwen4Config.tiny())
    compiled = _compile_live(spec)
    with compiled.open_episode() as ep:
        rcb = _control(ep, (7, 8, 9))
        ep.feature_rows = 0 if invalid == "missing" else 3
        path = (0, 1, 3 if invalid == "row" else 2) + (0,)*5
        token = {"token": spec.vocab, "mismatch": 6}.get(invalid, 7)
        ctrl = Qwen4Ctrl(accept_path=path, emitted_tokens=(token, *rcb.tokens[1:]))
        with pytest.raises(ValueError, match="(?i)feature|draft|token"):
            ep.dispatch("target_verify", rcb, ctrl, False)
        assert not compiled.ext.submissions


def test_compile_argmax_capture_has_a_debug_writer():
    from selkie import OpKind
    from selkie.ir import OpNode

    spec = _compile_llama(vocab=96, max_verify_m=4)
    *heads, select, commit = spec.post_ops
    arg = OpNode("arg", OpKind.RowReduce, ("logits",), select.outputs,
                 attrs=(("monoid", "argmax_pair"), ("order", "exact")))
    compiled = _compile_live(replace(spec, post_ops=(*heads, arg, commit)))
    plan = compiled.named_plans["target_verify"][0]
    assert any(b.slot_id == compiled.slot_ids["debug_logits"] for e in plan.epochs
               for op in e.ops for b in op.bindings)
    with compiled.open_episode() as ep:
        assert ep.verify_candidates([3, 4], capture_logits=True).logits.shape == (1, 2, 96)


def test_compile_native_draft_rejects_incompatible_q4_scales():
    from selkie import Qwen4Config, VerificationError, compile_model_metal4, qwen4_mtp
    from selkie.backends.metal4.qwen4_plan import pack_qwen4_native_weights
    from selkie.backends.metal4_nax.qwen4_engine import load_qwen4_weights_from_mapping
    from selkie.tests.test_qwen4_direct_m4 import _Allocator, _tensors

    config = Qwen4Config.tiny(codec="q4_g64")
    spec = qwen4_mtp(config)
    weights = load_qwen4_weights_from_mapping(config, *_tensors(config), xp=np)
    native = pack_qwen4_native_weights(weights, ext=_Allocator())
    packs = tuple(replace(p, weights=tuple(replace(w, scale_dtype="float32")
                                            if w.name == "lm_head" else w for w in p.weights))
                  for p in spec.weight_packs)
    with pytest.raises(VerificationError, match="scale|draft proposal"):
        compile_model_metal4(replace(spec, weight_packs=packs), weights=native, buckets=(4,))


def test_compile_native_embedding_offsets_widen_before_multiplication():
    from selkie import Qwen4Config
    from selkie.backends.metal4.qwen4_plan import build_qwen4_execution_plans

    config = Qwen4Config.tiny(layers=1, d_model=4096, vocab=1048577, eos=127)
    plans = build_qwen4_execution_plans(config, max_len=16).named_plans
    src = {k.entry_name: k.msl_source for group in plans.values() for p in group for k in p.kernels}
    assert "ulong(rcb.tokens[m])*4096" in src["q4_embed_init_h"]
    assert "ulong(token)*D" in src["q4_mtp_input_norm"]


def test_compile_native_attention_counts_static_threadgroup_memory():
    from selkie import Qwen4Config
    from selkie.backends.metal4.qwen4_plan import build_qwen4_execution_plans

    config = Qwen4Config.tiny(head_dim=2048, kv_heads=1, n_heads=1)
    with pytest.raises(ValueError, match="threadgroup"):
        build_qwen4_execution_plans(config, max_len=16)


def test_compile_native_sparse_sort_demotes_infinite_scores():
    from selkie import Qwen4Config
    from selkie.backends.metal4.qwen4_plan import build_qwen4_execution_plans

    bundle = build_qwen4_execution_plans(Qwen4Config.tiny(), max_len=16)
    plan = bundle.named_plans["target_verify"][0]
    src = next(k.msl_source for k in plan.kernels if k.entry_name == "q4_qsa_index_select")
    assert "as_type<uint>(score)" in src
    assert "0x7f800000u - bits : 0xffffffffu" in src.split("score *=")[-1]


def test_compile_router_sorts_nan_after_valid_ranks():
    from selkie import compile_model_metal4
    from selkie.tests.test_full_model_dsl_compile import _tiny_decoder

    plan = compile_model_metal4(_tiny_decoder("qwen"), buckets=(4,)).execution_plan
    src = next(k.msl_source for k in plan.kernels if "rank_score" in k.msl_source)
    assert "as_type<uint>(rank_score)" in src and "as_type<uint>(ranked[a-1])" in src


def test_compile_linear_and_act_cover_all_head_axes():
    from selkie import OpKind
    from selkie.contracts import OrderPolicy
    from selkie.ir import OpNode, TensorSpec

    spec = _compile_llama(vocab=96, max_verify_m=4)
    norm, head, select, _ = spec.post_ops
    n = replace(norm, inputs=("features",), weights=(),
                outputs=(TensorSpec("f", "bf16", (1, 4, 96, 64)),))
    h = replace(head, inputs=("f",), outputs=(TensorSpec("y0", "bf16", (1, 4, 96, 96)),))
    act = OpNode("add", OpKind.ElementwiseAct, ("y0", "y0"),
                 (TensorSpec("y", "bf16", (1, 4, 96, 96)),),
                 attrs=(("gate_cap", 0.), ("op", "add"), ("up_cap", 0.)))
    red = OpNode("reduce", OpKind.RowReduce, ("y",), (TensorSpec("logits", "f32", (1, 4, 96)),),
                 order=OrderPolicy.ORDERED, attrs=(("monoid", "sum_sq"), ("order", "ordered")))
    spec = replace(spec, visits=(), state_slots=(), commit_bindings=(), post_ops=(n, h, act, red, select))
    plan = _compile_live(spec, buckets=(4,)).execution_plan
    grids = [op.grid for e in plan.epochs for op in e.ops if op.op_id.startswith(("selkie_linear", "selkie_add"))]
    assert grids == [(96*96//64, 4, 1)]*2


def test_compile_validates_auxiliary_history_before_publishing():
    from selkie import OpKind
    from selkie.ir import OpNode, StateSlot

    spec = _compile_llama(vocab=32, max_verify_m=1)
    norm, head, select, commit = spec.post_ops
    aux = OpNode("aux", OpKind.RowReduce, ("embedding",), (replace(select.outputs[0], name="extra"),),
                 attrs=(("monoid", "argmax_pair"), ("order", "exact")))
    commit = replace(commit, inputs=(*commit.inputs[:5], "extra"), state_writes=("hist",))
    spec = replace(spec, visits=(), commit_bindings=(),
                   state_slots=(StateSlot("hist", (1, 32), "i32", "token_hist", "episode", "append"),),
                   post_ops=(replace(norm, inputs=("embedding",)), head, select, aux, commit))
    plan = _compile_live(spec).execution_plan
    ops = [op.op_id for e in plan.epochs for op in e.ops]
    writer = next(i for i, op in enumerate(ops) if op.startswith("commit_token_hist"))
    assert any(op.startswith("selkie_validate_history") for op in ops[:writer])
    src = next(k.msl_source for k in plan.kernels if "selkie_validate_history" in k.entry_name)
    assert "ctrl->accept_path" in src and "32u" in src and "ctrl->accepted_len=0" in src


def test_xctrace_preserves_separate_cadence_shader_counters():
    from selkie.backends.metal4.counter_capture import parse_xctrace_gpu_counters_xml

    xml = """<node>
    <schema><col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
    <col><mnemonic>name</mnemonic></col><col><mnemonic>value</mnemonic></col></schema>
    <row><t>0</t><d>1000</d><s>GPU Bandwidth</s><v>0.5</v></row>
    <row><t>100</t><d>800</d><s>ALU Utilization</s><v>10.0</v></row>
    <row><t>1000</t><d>2000</d><s>GPU Bandwidth</s><v>200.0</v></row>
    <row><t>1200</t><d>1000</d><s>ALU Utilization</s><v>75.0</v></row>
    <row><t>2200</t><d>1000</d><s>ALU Utilization</s><v>50.0</v></row>
    <row><t>3000</t><d>1000</d><s>GPU Bandwidth</s><v>0.2</v></row>
    </node>"""
    parsed = parse_xctrace_gpu_counters_xml(xml, active_bw_threshold_gbs=1.0)
    assert (parsed["start_ns"], parsed["end_ns"]) == (1000, 3000)
    assert parsed["means"]["GPU Bandwidth"] == pytest.approx(200.0)
    # 1000 ns at 75.0 + 800 ns overlap (2200..3000) at 50.0; idle 100..900 row excluded.
    assert parsed["means"]["ALU Utilization"] == pytest.approx((1000 * 75.0 + 800 * 50.0) / 1800.0)


def test_load_counter_trace_json_preserves_op_ids(tmp_path):
    import json
    from selkie import load_counter_trace

    p = tmp_path / "m4.json"
    p.write_text(json.dumps({
        "op_name": "proj", "kernel_family": "linear", "gpu_us": 50.0,
        "granularity": "dispatch", "op_ids": ["v0.qkv", "v0.o"],
        "counters": {"GPU Bandwidth": 100.0},
    }), encoding="utf-8")
    rec, = load_counter_trace(p)
    assert rec.op_ids == ("v0.qkv", "v0.o")
