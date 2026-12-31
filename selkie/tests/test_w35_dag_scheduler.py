"""CPU checks for byte-level scheduling, verification and HIP graph ownership."""
import ctypes as ct
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import pytest

from selkie import REFERENCE_TARGET_PROFILES, SyncEdgeQuery, SyncStrategy, models, select_sync_strategy
from selkie.backends.metal4 import inkling_ms_spec_plan as ink, qwen4_plan
from selkie.backends.rocm_hip import graph_runner, stage_open
from selkie.backends.metal4.compile_model import compile_model_metal4
from selkie.contracts import VerificationError
from selkie.lower import bytespan_annotator, dag_scheduler as dag, execution_plan as ep
from selkie.sim import OpSpec, SelkieSim


READ, WRITE = ep.AccessMode.READ, ep.AccessMode.WRITE
NONE, RAW, WAR = ep.BarrierKind.NONE, ep.BarrierKind.DEVICE_RAW, ep.BarrierKind.EXEC_WAR
PDL = ep.BarrierKind.PDL_OVERLAP
SLOTS = (
    ep.BufferSlot(0, "rcb", ep.StorageClass.CTRL_IO, 256),
    ep.BufferSlot(1, "out", ep.StorageClass.CTRL_IO, 128),
    ep.BufferSlot(2, "scratch", ep.StorageClass.SCRATCH_TEMP, 1024),
)
KERNELS = (ep.KernelArtifactRef("test", "entry", "source"),)


def _op(name, offset=0, access=WRITE, *, pdl=False):
    binding = ep.BufferBinding(0, 2, offset, access, 64)
    return ep.LaunchNode(name, "test", (40, 1, 1), (32, 1, 1), 0, (binding,),
                         uses_rcb=False, pdl_overlap=pdl)


def _epoch(i, *ops, barrier=NONE):
    return ep.EpochStep(i, len(ops) > 1, barrier, (), ops)


def _build(epochs, slots=SLOTS, kernels=KERNELS, *, rcb=0, out=1):
    return ep.build_execution_plan(1, slots, epochs, kernels, rcb_slot=rcb, out_slot=out,
                                   force_direct=True, cache_line_bytes=128)


def _ops(plan):
    return tuple(op for epoch in plan.epochs for op in epoch.ops)


def _counts(plan, *, epochs, raw, war=0):
    ep.verify_execution_plan(plan, cache_line_bytes=128)
    assert len(plan.epochs) == epochs
    assert Counter(e.pre_barrier for e in plan.epochs) == Counter({
        RAW: raw, WAR: war, NONE: epochs - raw - war,
    })


def _verify(original, scheduled):
    ep.verify_execution_plan(scheduled, cache_line_bytes=128)
    report = dag.verify_dag_schedule(_ops(original), scheduled.epochs, original.slots,
                                     kernels=original.kernels,
                                     rcb_slot=original.rcb_slot, ltw_slab_slot=original.ltw_slab_slot,
                                     cache_line_bytes=128)
    assert report["hazard_violations"] == 0
    assert Counter(_ops(original)) == Counter(_ops(scheduled))


def _scratch_sources(plan, scratch):
    """Compare each read line by producing argument and relative line number."""
    writers, sources = {}, {}
    for op in _ops(plan):
        for b in op.bindings:
            if b.slot_id != scratch.slot_id:
                continue
            assert b.byte_offset % 128 == b.nbytes % 128 == 0 and b.nbytes
            for line in range(b.nbytes // 128):
                key = op.op_id, b.arg_index, line
                address = b.byte_offset + 128 * line
                if b.access is READ:
                    sources[key] = writers[address]
                else:
                    writers[address] = key
    return sources


@pytest.fixture(scope="module")
def qwen3():
    bundle = compile_model_metal4(models.qwen3_30b_a3b(), buckets=(1,), enable_glue=False)
    plan, = bundle.named_plans["target_ar"]
    annotated = bytespan_annotator.annotate_plan_bytespans(plan, layout_map=bundle.logical_slot_map)
    return plan, annotated


def test_qwen3_schedule_and_warm_median(qwen3):
    plan, annotated = qwen3
    _counts(plan, epochs=778, raw=729)
    _counts(annotated, epochs=778, raw=726)
    commits = [b for op in _ops(annotated) if op.op_id.startswith("commit_kv_linear")
               for b in op.bindings if b.access is WRITE]
    assert [len(b.spans) for b in commits] == [14, 14, 14, 6]
    assert sorted((b.byte_offset + s.lo, s.hi - s.lo) for b in commits for s in b.spans) == [
        (layer * (8 << 20), 8 << 20) for layer in range(48)
    ]
    scheduled = dag.reschedule_execution_plan(annotated, cost_guided=False)
    _counts(scheduled, epochs=680, raw=679)
    assert sum(e.concurrent for e in scheduled.epochs) == 96
    _verify(annotated, scheduled)

    # Exclude plan verification and hashing from scheduler timing.
    def schedule():
        return dag.schedule_dag(annotated.epochs, annotated.slots, kernels=annotated.kernels,
                                rcb_slot=annotated.rcb_slot, cache_line_bytes=128, cost_guided=False)

    warm = schedule()
    wall, elapsed = [], []
    for _ in range(11):
        start = perf_counter()
        result = schedule()
        wall.append(1000 * (perf_counter() - start))
        elapsed.append(result.stats.elapsed_ms)
        assert result.scheduled_order == warm.scheduled_order
    assert result.orig_ops == _ops(annotated)
    assert tuple(e.ops for e in result.epochs) == tuple(e.ops for e in scheduled.epochs)
    assert result.stats.critical_path_depth == 680
    assert result.stats.barrier_counts == {"NONE": 1, "DEVICE_RAW": 679}
    assert result.stats.concurrent_epochs == 96
    dag.verify_dag_schedule(result.orig_ops, result.epochs, annotated.slots,
                            rcb_slot=annotated.rcb_slot, fixed_deps=result.dependencies)
    assert median(wall) < 10, wall
    assert 0 < median(elapsed) < 10, elapsed


def test_llama3_rotary_relocation():
    bundle = compile_model_metal4(models.llama3_8b(), buckets=(1,), enable_glue=False)
    plan, = bundle.named_plans["target_ar"]
    _counts(plan, epochs=393, raw=360, war=32)
    annotated = bytespan_annotator.annotate_plan_bytespans(plan, layout_map=bundle.logical_slot_map)
    before = dag.reschedule_execution_plan(annotated, cost_guided=False)
    _counts(before, epochs=391, raw=358, war=32)
    _verify(annotated, before)

    scratch, = (s for s in plan.slots if s.storage is ep.StorageClass.SCRATCH_TEMP)
    assert scratch.nbytes == 56320
    sources = _scratch_sources(plan, scratch)
    assert len(sources) == 31737
    for source, reorder, epochs, raw in ((plan, False, 361, 360), (annotated, True, 359, 358)):
        moved, relocations = dag.eliminate_scratch_war_aliases(source.epochs, source.slots)
        assert len(relocations) == 32
        for i, move in zip(range(4, 388, 12), relocations, strict=True):
            assert (move.old_offset, move.nbytes) == (16384, 2048)
            assert move.new_offset % 128 == 0 and 0 <= move.new_offset <= scratch.nbytes - 2048
            assert move.new_offset != move.old_offset
            for index, access in ((i, WRITE), (i + 1, READ)):
                op, = moved[index].ops
                assert any(b.slot_id == scratch.slot_id and b.access is access and
                           b.byte_offset == move.new_offset and b.nbytes == 2048 for b in op.bindings)
        after = dag.reschedule_execution_plan(source, eliminate_war=True, allow_reorder=reorder,
                                             cost_guided=False)
        assert after.slots == source.slots
        assert _scratch_sources(after, scratch) == sources
        _counts(after, epochs=epochs, raw=raw)
        _verify(replace(source, epochs=moved), after)


def test_qwen4_native_state_views():
    bundle = qwen4_plan.build_qwen4_execution_plans(qwen4_plan.Qwen4Config())
    plan, = bundle.named_plans["target_ar"]
    _counts(plan, epochs=616, raw=615)
    assert not any(b.spans for op in _ops(plan) for b in op.bindings)
    views = {(slot, offset): n for slot, offset, n in bundle.logical_slot_map.values()}
    annotated = bytespan_annotator.annotate_plan_bytespans(plan, layout_map=bundle.logical_slot_map)
    seen = set()
    for op in _ops(annotated):
        for b in op.bindings:
            key = b.slot_id, b.byte_offset
            slot = annotated.slots[b.slot_id]
            if slot.name.startswith(("delta_", "qsa_")):
                seen.add(key)
                size = views.get(key, slot.nbytes // slot.shape[0])
                assert b.spans == (ep.ByteSpan(0, size, b.access),)
    assert len(seen) == 120
    scheduled = dag.reschedule_execution_plan(plan, annotate_spans=True,
                                             layout_map=bundle.logical_slot_map, cost_guided=False)
    _counts(scheduled, epochs=616, raw=615)
    _verify(annotated, scheduled)


@pytest.mark.parametrize("batch,shared,mode,epochs,proofs", [
    (1, False, "scalar", 921, 0),
    (1, True, "scalar", 969, 0),
    (32, True, "map162", 1101, 44),
])
def test_inkling_arena_and_partition_proofs(batch, shared, mode, epochs, proofs):
    config = ink.InklingMSConfig()
    rows = max(16, batch * 4)
    kwargs = dict(max_ctx=4608, shared_prefix_cap=4096, nax_attn=True, attn_suffix_min=256,
                  attn_suffix_max=256, attn_stream_counts=(4,) * batch,
                  use_w32_small_m=False) if shared else {}
    plans = ink.build_inkling_ms_spec_plans(config, max_batch=batch, moe_mode=mode,
                                           certify_moe_partition=True, **kwargs)
    plan, = plans[f"spec_r{rows}" + ("_shared" if shared else "")]
    _counts(plan, epochs=epochs, raw=epochs - 1)
    arena = dict(config=config, max_batch=batch, max_rows=rows, live_rows=batch * 4,
                 shared=shared, moe_mode=mode)
    annotated = bytespan_annotator.annotate_plan_bytespans(plan, arena=arena)
    _counts(annotated, epochs=epochs, raw=epochs - 4, war=2)
    for op in _ops(annotated):
        binding, = (b for b in op.bindings if b.slot_id == 6)
        assert binding.spans, op.op_id
    scheduled = dag.reschedule_execution_plan(annotated, cost_guided=False)
    _counts(scheduled, epochs=epochs - 1, raw=epochs - 4, war=2)
    _verify(annotated, scheduled)

    def certificates(tape):
        return [(tuple(op.op_id for op in e.ops), p) for e in tape.epochs for p in e.partition_proofs]

    assert len(certificates(plan)) == proofs
    assert certificates(plan) == certificates(scheduled)


@pytest.mark.parametrize("offset,reason", [
    (0, "conflicting concurrent bindings"),
    (64, "concurrent writes share a cache line"),
])
def test_quotient_guard_splits_scratch_and_line_aliases(offset, reason):
    a, b = _op("a"), _op("b", offset)
    unsafe = (_epoch(0, a, b),)
    with pytest.raises(VerificationError, match=reason):
        _build(unsafe)
    guarded, count = dag.guard_concurrent_quotient_splits(unsafe, SLOTS, cache_line_bytes=128)
    assert count == 1 and len(guarded) == 2
    fixed = _build(guarded)
    _verify(_build((_epoch(0, a), _epoch(1, b))), fixed)


def test_quotient_guard_real_qwen3_visit_zero(qwen3):
    _, plan = qwen3
    # The key norm overwrites part of the query norm's input. It may only
    # overlap the subsequent query rotation, whose output stops at that byte.
    q_norm, q_rotate, k_norm = _ops(plan)[3:6]
    pair = _epoch(0, q_rotate, k_norm)
    guarded, count = dag.guard_concurrent_quotient_splits((pair,), plan.slots)
    assert count == 0 and guarded[0].concurrent
    unsafe = (_epoch(0, q_norm, k_norm),)
    with pytest.raises(VerificationError, match="conflicting concurrent bindings"):
        _build(unsafe, plan.slots, plan.kernels, rcb=plan.rcb_slot, out=plan.out_slot)
    guarded, count = dag.guard_concurrent_quotient_splits(unsafe, plan.slots)
    assert count == 1 and len(guarded) == 2
    fixed = _build(guarded, plan.slots, plan.kernels, rcb=plan.rcb_slot, out=plan.out_slot)
    _counts(fixed, epochs=2, raw=0, war=1)


def test_independent_verifier_rejects_bad_schedules():
    a, b = _op("produce"), _op("consume", access=READ)
    for epochs in (
        (_epoch(0, a),),
        (_epoch(0, a), _epoch(1, b, barrier=RAW), _epoch(2, b)),
        (_epoch(0, b), _epoch(1, a, barrier=WAR)),
        (_epoch(0, a, b),),
    ):
        with pytest.raises(ValueError):
            dag.verify_dag_schedule((a, b), epochs, SLOTS)


def test_subline_effects_and_fixed_order():
    a, b = _op("a"), _op("b", 64)
    with pytest.raises(ValueError, match="cache line"):
        dag.verify_dag_schedule((a, b), (_epoch(0, a, b),), SLOTS)
    dag.verify_dag_schedule((a, b), (_epoch(0, a, b),), SLOTS, check_cache_lines=False)
    with pytest.raises(ValueError, match="fixed order"):
        dag.verify_dag_schedule((a, b), (_epoch(0, b), _epoch(1, a)), SLOTS, fixed_deps={1: (0,)})
    result = dag.schedule_dag((_epoch(0, a, b),), SLOTS)
    assert result.stats.quotient_splits == 1 and len(result.epochs) == 2
    assert result.dependencies == ((), ())
    for peer in (_op("read", 64, READ), _op("write", 128)):
        paired = dag.schedule_dag((_epoch(0, a), _epoch(1, peer)), SLOTS)
        assert paired.stats.concurrent_epochs == 1
        dag.verify_dag_schedule(paired.orig_ops, paired.epochs, SLOTS)


def test_copy_control_block_and_counter_clears():
    slots = SLOTS + (ep.BufferSlot(3, "counters", ep.StorageClass.LTW_SLAB, 256),)
    bump = replace(_op("bump"), uses_rcb=True, bindings=(
        ep.BufferBinding(0, 3, 0, ep.AccessMode.ATOMIC_ADD),))
    ops = (ep.CopyNode("stage", 2, 0, 0, 0, 256), ep.FillNode("clear", 3, 0, 256),
           bump, ep.FillNode("reset", 3, 0, 128), replace(bump, op_id="again"))
    epochs = tuple(_epoch(i, op) for i, op in enumerate(ops))
    result = dag.schedule_dag(epochs, slots, rcb_slot=0, ltw_slab_slot=3)
    assert result.epochs[2].barrier_slots == (0, 3)
    assert result.epochs[2].pre_barrier is ep.BarrierKind.BLIT_TO_DISPATCH
    assert result.epochs[3].pre_barrier is RAW
    assert result.epochs[4].pre_barrier is ep.BarrierKind.BLIT_TO_DISPATCH
    dag.verify_dag_schedule(ops, result.epochs, slots, rcb_slot=0, ltw_slab_slot=3)
    ep.build_execution_plan(1, slots, result.epochs, KERNELS, rcb_slot=0, out_slot=1,
                            ltw_slab_slot=3, auto_barriers=False, cache_line_bytes=128)
    for broken in (epochs[2:], epochs[:3] + epochs[4:]):
        with pytest.raises(ValueError, match="clear"):
            dag.schedule_dag(broken, slots, rcb_slot=0, ltw_slab_slot=3)


def test_scratch_rename_respects_live_through_values_and_all_consumers():
    ops = (_op("live", 128), _op("prior", access=READ), _op("new"),
           _op("use1", access=READ), _op("use2", access=READ), _op("late", 128, READ))
    plan = _build(tuple(_epoch(i, op) for i, op in enumerate(ops)))
    moved, relocations = dag.eliminate_scratch_war_aliases(plan.epochs, plan.slots)
    move, = relocations
    assert (move.new_offset, move.consumers) == (256, ("use1", "use2"))
    assert [e.ops[0].bindings[0].byte_offset for e in moved] == [128, 0, 256, 256, 256, 128]
    small = SLOTS[:2] + (replace(SLOTS[2], nbytes=256),)
    assert dag.eliminate_scratch_war_aliases(plan.epochs, small) == (plan.epochs, ())


def test_split_preserves_partition_witness():
    proof = ep.PartitionProof("split", 2, 0, 256, 128, (0, 1), (0, 1), source_op_id="classify")

    def owner(i):
        span = ep.ByteSpan(i * 128, (i + 1) * 128, WRITE, (proof.domain, i))
        return replace(_op(f"writer{i}"), bindings=(ep.BufferBinding(0, 2, 0, WRITE, 256, (span,)),))

    a, b = owner(0), owner(1)
    epoch = replace(_epoch(1, a, b, _op("alias")), partition_proofs=(proof,))
    parts, count = dag.split_aliased_quotient_epoch(epoch, SLOTS)
    assert count == 1 and parts[0].ops == (a, b) and parts[0].partition_proofs == (proof,)
    # The classifier is a visibility dependency even without a byte alias.
    source = _epoch(0, _op("classify", 256))
    result = dag.schedule_dag((source, epoch), SLOTS)
    assert result.stats.quotient_splits == 1
    assert result.epochs[1].pre_barrier is RAW
    dag.verify_dag_schedule(result.orig_ops, result.epochs, SLOTS, fixed_deps=result.dependencies)
    _build(result.epochs)


@pytest.mark.parametrize("spec,pack", [
    (OpSpec("norm", 40, 0, latency_us=2), True),
    (OpSpec("moe", 80, 100 << 20), False),
])
def test_cost_gating_sim_and_sync_strategy(spec, pack):
    profile = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
    sim = SelkieSim(profile, runtime="direct_m4")
    cost = sim.op_cost(spec)
    edge = SyncEdgeQuery(has_raw_or_waw=False, combined_bw_gbs=2 * cost.dram_bytes / cost.us / 1000)
    strategy = select_sync_strategy(sim.profile.knowledge, edge).strategy
    assert (strategy is SyncStrategy.NONE_CONCURRENT) == pack
    assert (sim.epoch_net_delta_us((spec, spec), 1, barrier="none") < 0) == pack
    epochs = (_epoch(0, _op("a")), _epoch(1, _op("b", 128)))
    result = dag.schedule_dag(epochs, SLOTS, profile_or_hw=profile, sim=sim, op_specs=(spec, spec))
    assert len(result.epochs) == (1 if pack else 2)
    assert result.epochs[0].concurrent == pack
    _verify(_build(epochs), _build(result.epochs))


def test_pdl_stays_serial():
    a, b = _op("a", pdl=True), _op("b", access=READ, pdl=True)
    plan = _build((_epoch(0, a), _epoch(1, b, barrier=PDL), _epoch(2, _op("independent", 128))))
    scheduled = dag.reschedule_execution_plan(plan, cost_guided=False)
    _verify(plan, scheduled)
    assert len(scheduled.epochs) == 3 and not any(e.concurrent for e in scheduled.epochs)
    assert next(e for e in scheduled.epochs if b in e.ops).pre_barrier is PDL


def test_pdl_preserves_visibility_from_an_ordinary_writer():
    plan = _build((_epoch(0, _op("ordinary")),
                   _epoch(1, _op("opted", 128, pdl=True), barrier=RAW),
                   _epoch(2, _op("consumer", access=READ, pdl=True), barrier=PDL)))
    scheduled = dag.reschedule_execution_plan(plan)
    assert [e.pre_barrier for e in scheduled.epochs] == [NONE, RAW, PDL]
    _verify(plan, scheduled)


def test_source_hygiene():
    for path in (dag.__file__, bytespan_annotator.__file__, graph_runner.__file__, __file__):
        assert not stage_open._has_denied(Path(path).read_text()), Path(path).name


class _Hip(graph_runner.LiveHipGraphDriver):
    """Run the driver capture and teardown code with fake HIP handles."""

    def __init__(self):
        self.stream = ct.c_void_p(1)
        self.graphs = set()
        self.allocations = {}
        self.captures = self.recaptures = 0
        self._capturing = False
        self.trace = []
        self.handles = {1: "hipStreamDestroy"}
        self.next_handle = 2

    def call(self, name, *args):
        create = {"hipStreamCreateWithFlags": "hipStreamDestroy",
                  "hipEventCreate": "hipEventDestroy", "end_capture": "hipGraphExecDestroy"}
        if name in create and (name != "end_capture" or args[1] is not None):
            ptr = args[1] if name == "end_capture" else args[0]
            ct.cast(ptr, ct.POINTER(ct.c_void_p))[0] = self.next_handle
            self.handles[self.next_handle] = create[name]
            self.next_handle += 1
        elif name.endswith("Destroy"):
            assert self.handles.pop(args[0].value) == name
        self.trace.append((name, *(arg.value if isinstance(arg, ct.c_void_p) else arg for arg in args)))

    def emit(self, op, stream):
        assert self._capturing and self.handles[stream.value] == "hipStreamDestroy"
        self.trace.append((op.op_id, stream.value))


@pytest.mark.parametrize("as_plan", [True, False])
def test_hip_capture_edges_and_lifetime(as_plan):
    plan = _build((
        _epoch(0, ep.FillNode("fill", 2, 128, 64)),
        _epoch(1, _op("load", 128, READ)),
        _epoch(2, _op("producer")),
        _epoch(3, _op("a", access=READ), _op("b", access=READ)),
        _epoch(4, _op("reuse")),
    ))
    with _Hip() as driver:
        graph = driver.build_dag(plan if as_plan else plan.epochs, launcher=driver.emit, event_api=driver)
        assert (graph.epoch_count, graph.op_count, graph.concurrent_epochs) == (5, 6, 1)
        assert (graph.streams_used, graph.fork_events, graph.join_events) == (2, 1, 2)
        assert graph.barrier_counts == {"BLIT_TO_DISPATCH": 1, "DEVICE_RAW": 1, "EXEC_WAR": 1}
        assert graph.edges == ((0, 1, "BLIT_TO_DISPATCH"), (2, 3, "DEVICE_RAW"), (3, 4, "EXEC_WAR"))
        assert driver.trace[driver.trace.index(("begin_capture", 1)) + 1:-1] == [
            ("fill", 1), ("load", 1), ("producer", 1),
            ("hipEventRecord", 4, 1), ("hipStreamWaitEvent", 2, 4, 0),
            ("hipStreamWaitEvent", 3, 4, 0), ("a", 2), ("b", 3),
            ("hipEventRecord", 5, 2), ("hipStreamWaitEvent", 1, 5, 0),
            ("hipEventRecord", 6, 3), ("hipStreamWaitEvent", 1, 6, 0), ("reuse", 1),
        ]
        graph.replay(2)
        assert graph.launches == 2 and driver.trace[-1] == ("replay", 7, 1, 2)
        graph.close()
        graph.close()
        with pytest.raises(ValueError):
            graph.replay()
        assert not driver.graphs and not driver.residency_detached
    assert driver.residency_detached and not driver.handles and driver.leaked_bytes == 0


def test_hip_pdl_and_capture_failure_cleanup():
    a, b = _op("a", pdl=True), _op("b", access=READ, pdl=True)
    with _Hip() as driver:
        with pytest.raises(ValueError, match="PDL"):
            driver.build_dag((_epoch(0, a, b, barrier=PDL),), launcher=driver.emit)
        assert not driver.trace
        for preserve, name in ((True, "PDL_OVERLAP"), (False, "DEVICE_RAW")):
            graph = driver.build_dag((_epoch(0, a), _epoch(1, b, barrier=PDL)),
                                     launcher=driver.emit, preserve_pdl=preserve)
            assert graph.edges == ((0, 1, name),)
            assert graph.streams_used == graph.fork_events == graph.join_events == 0
            graph.close()

        def broken(op, stream):
            raise RuntimeError("launch failed")

        with pytest.raises(RuntimeError, match="launch failed"):
            driver.build_dag((_epoch(0, _op("x"), _op("y", 128)),), launcher=broken)
        assert driver.trace[-1] == ("end_capture", 1, None)
        assert not driver._capturing and not driver.graphs
    assert driver.residency_detached and not driver.handles and driver.leaked_bytes == 0


def test_hip_capped_stream_reuse_and_result_input():
    ops = tuple(_op(f"read{i}", 0, READ) for i in range(5))
    result = dag.schedule_dag(tuple(_epoch(i, op) for i, op in enumerate(ops)), SLOTS)
    with _Hip() as driver:
        for _ in range(2):
            graph = driver.build_dag(result, launcher=driver.emit, max_streams=2)
            assert graph.streams_used == graph.join_events == 2
            assert graph.fork_events == 1 and graph.op_count == 5
            graph.close()
        assert [event[1] for event in driver.trace if event[0].startswith("read")] == [2, 3, 2, 3, 2] * 2
        assert sum(event[0] == "hipStreamCreateWithFlags" for event in driver.trace) == 2
    assert driver.residency_detached and not driver.handles


def test_hip_duck_typed_bound_descriptors():
    with _Hip() as driver:
        dispatched = []

        def kernel(name, stream, pointers, dims, floats, variant):
            dispatched.append((name, stream.value, pointers[0], dims[0], variant))
            return 0

        driver.kernels = SimpleNamespace(launch=kernel)
        epochs = (
            SimpleNamespace(ops=[SimpleNamespace(ptr=8, nbytes=32, value=1)]),
            SimpleNamespace(concurrent=True, pre_barrier="BLIT_TO_DISPATCH", ops=[
                SimpleNamespace(kernel_id="bound", pointers=[16], dims=[4], variant=1),
                SimpleNamespace(op="serve", pointers=[24], dims=[8], count=2),
            ]),
        )
        graph = driver.build_dag(epochs)
        assert dispatched == [(b"bound", 2, 16, 4, 1)]
        assert ("hipMemsetAsync", 8, 1, 32, 1) in driver.trace
        assert next(x[2] for x in driver.trace if x[0] == "serve_op") == 3
        assert graph.edges == ((0, 1, "BLIT_TO_DISPATCH"),)
        assert driver._dispatch_stream is driver.stream
    assert driver.residency_detached and not driver.handles
