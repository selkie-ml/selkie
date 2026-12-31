"""CPU-only checks for byte effects, partition certificates and their timeline lift."""
from dataclasses import fields, replace

import pytest

from selkie.algebra.fidelity import SlotSlice
from selkie.algebra.resource_fabric import Scope
from selkie.algebra.timeline import SyncEdge, TimelineGraph, TimelineNode, lift_execution_plan
from selkie.algebra.verify import (
    check_execution_plan_line_aliasing, check_timeline_coherence, verify_formal_ir,
)
from selkie.contracts import VerificationError
from selkie.lower import execution_plan as ep
from selkie.lower.execution_plan import (
    AccessMode, BarrierKind, BufferBinding, BufferSlot, ByteSpan, EpochStep, KernelArtifactRef,
    LaunchNode, PartitionProof, StorageClass, build_execution_plan, compute_plan_digest,
    expand_binding_effects, verify_execution_plan, verify_partition_proof,
)
from selkie.tests.test_hardening_algebra import _timeline_fabric


READ, WRITE, ATOMIC = AccessMode.READ, AccessMode.WRITE, AccessMode.ATOMIC_ADD
NONE, RAW, WAR = BarrierKind.NONE, BarrierKind.DEVICE_RAW, BarrierKind.EXEC_WAR
ARENA = BufferSlot(2, "arena", StorageClass.SCRATCH_TEMP, 65536)
SLOTS = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
         BufferSlot(1, "out", StorageClass.CTRL_IO, 128), ARENA)
FABRIC = _timeline_fabric()


def _op(name, *spans, offset=0, size=0, mode=WRITE):
    binding = BufferBinding(1, 2, offset, mode, size, spans)
    return LaunchNode(name, "kernel", (1, 1, 1), (32, 1, 1), 0, (binding,), uses_rcb=False)


def _epoch(i, *ops, proofs=()):
    return EpochStep(i, len(ops) > 1, NONE, (), ops, proofs)


def _build(*epochs, line=128):
    return build_execution_plan(1, SLOTS, epochs, (KernelArtifactRef("kernel", "entry", "source"),),
                                rcb_slot=0, out_slot=1, cache_line_bytes=line)


def _replace_epoch(plan, index, **changes):
    epochs = list(plan.epochs)
    epochs[index] = replace(epochs[index], **changes)
    plan = replace(plan, epochs=tuple(epochs))
    return replace(plan, plan_digest=compute_plan_digest(plan))


def _verified_graph(plan):
    verify_execution_plan(plan, cache_line_bytes=128)
    assert not check_execution_plan_line_aliasing(plan)
    graph = lift_execution_plan(plan)
    report = verify_formal_ir(None, FABRIC, graph)
    assert report.ok, report.violations
    return graph


def _reject(plan, graph, *, invalid_proof=False):
    with pytest.raises(VerificationError):
        verify_execution_plan(plan, cache_line_bytes=128)
    for errors in (check_execution_plan_line_aliasing(plan), check_timeline_coherence(graph, FABRIC)):
        assert errors
        if invalid_proof:
            assert "invalid_partition_proof" in {e.code for e in errors}


def test_legacy_digest_and_effects():
    op = _op("a", offset=128, size=256)
    plan = _build(_epoch(0, op))
    # Captured from the pre-span encoder.
    assert plan.plan_digest == "575d04f6754cb14f9f1c8552b9a132c717d751a88629d5e10c560229da9404e0"
    effects = ep.BufferEffects()
    effects.add_binding(ARENA, op.bindings[0])
    assert effects.reads == {} and effects.writes == {2: [(128, 384)]}
    slot = SlotSlice(2, "scratch_temp", 128, 256)
    assert _verified_graph(plan) == TimelineGraph((
        TimelineNode("a", 0, "gpu", "lane_0", "queue_0", "cb_0", 0, dram_bytes=256,
                     slot_slices=(slot,), write_slices=(slot,), cross_tg_write=True,
                     write_atomicity=(False,)),
    ), label="execution_plan")
    assert expand_binding_effects(ARENA, replace(op.bindings[0], nbytes=0)) == (
        (128, ARENA.nbytes, WRITE, None),)


def test_multispan_disjoint_adjacent_and_single_byte_race():
    a = _op("a", ByteSpan(0, 128, WRITE), ByteSpan(256, 384, WRITE))
    b = _op("b", ByteSpan(128, 256, WRITE), ByteSpan(384, 512, WRITE))
    plan = _build(_epoch(0, a, b))
    assert plan.epochs[0].pre_barrier is NONE
    graph = _verified_graph(plan)
    assert not graph.edges
    assert [(n.lane_id, n.dram_bytes) for n in graph.nodes] == [("lane_0", 256), ("lane_1", 256)]
    bad = _op("b", ByteSpan(128, 257, WRITE), ByteSpan(384, 512, WRITE))
    left, right = graph.nodes
    changed = (replace(right.write_slices[0], nbytes=129), right.write_slices[1])
    _reject(_replace_epoch(plan, 0, ops=(a, bad)),
            replace(graph, nodes=(left, replace(right, slot_slices=changed, write_slices=changed))))


@pytest.mark.parametrize("mode,conflict", [(ATOMIC, False), (WRITE, True)])
def test_mixed_write_atomicity_and_line_sharing(mode, conflict):
    a = _op("a", ByteSpan(0, 4, WRITE), ByteSpan(256, 260, READ), ByteSpan(128, 132, ATOMIC))
    b = _op("b", ByteSpan(192, 196, mode), ByteSpan(256, 260, READ))
    plan = _build(_epoch(0, a, b), line=None)
    graph = lift_execution_plan(plan)
    assert graph.nodes[0].write_atomicity == (False, True)
    assert graph.nodes[0].dram_bytes == 12
    assert [s.offset for s in graph.nodes[0].slot_slices] == [256, 0, 128]
    if conflict:
        _reject(plan, graph)
        assert not check_execution_plan_line_aliasing(plan, cache_line_bytes=64)
    else:
        _verified_graph(plan)
    # Exact byte overlap still requires a proof even between atomics.
    with pytest.raises(VerificationError, match="conflicting concurrent"):
        _build(_epoch(0, a, _op("b", ByteSpan(128, 132, ATOMIC))))


def test_same_launch_aliases_and_ordinary_false_sharing():
    a = _op("a", ByteSpan(0, 64, WRITE), ByteSpan(0, 64, READ))
    a = replace(a, bindings=a.bindings + (BufferBinding(2, 2, 4, WRITE, 8),))
    _verified_graph(_build(_epoch(0, a, _op("b", ByteSpan(128, 129, WRITE)))))
    plan = _build(_epoch(0, a, _op("b", ByteSpan(64, 65, WRITE))), line=None)
    _reject(plan, lift_execution_plan(plan))


@pytest.mark.parametrize("spans", [
    [], (None,), ((0, 1, READ),), (ByteSpan(-1, 1, READ),), (ByteSpan(1, 1, READ),),
    (ByteSpan(2, 1, READ),), (ByteSpan(False, 1, READ),), (ByteSpan(0, True, READ),),
    (ByteSpan(0, 1, "read"),), (ByteSpan(0, 257, READ),), (ByteSpan(0, 65537, WRITE),),
])
def test_invalid_span_shape_and_bounds(spans):
    b = BufferBinding(1, 2, 128, WRITE, 256, spans)
    with pytest.raises(VerificationError):
        expand_binding_effects(ARENA, b)
    plan = _build(_epoch(0, _op("a", ByteSpan(0, 4, READ)), _op("b", ByteSpan(4, 8, READ))))
    a, other = plan.epochs[0].ops
    malformed = replace(plan.epochs[0], ops=(replace(a, bindings=(b,)), other))
    assert check_execution_plan_line_aliasing(replace(plan, epochs=(malformed,)))


@pytest.mark.parametrize("part", [
    ("", 0), ("  ", 0), (1, 0), ("a", False), ("a", -1), ("a",), ("a", 0, 1), ["a", 0],
])
def test_invalid_partition_shape(part):
    b = BufferBinding(1, 2, 0, WRITE, spans=(ByteSpan(0, 128, WRITE, part),))
    with pytest.raises(VerificationError):
        expand_binding_effects(ARENA, b)
    node, = lift_execution_plan(_build(_epoch(0, _op("a")))).nodes
    for field in ("slot_partitions", "write_partitions"):
        with pytest.raises(ValueError):
            replace(node, **{field: (part,)})


@pytest.mark.parametrize("changes", [
    dict(slot_partitions=[]), dict(write_partitions=[]), dict(partition_proofs=[]),
    dict(slot_partitions=(None, None)), dict(write_partitions=(None, None)),
])
def test_invalid_timeline_metadata(changes):
    node, = lift_execution_plan(_build(_epoch(0, _op("a")))).nodes
    with pytest.raises(ValueError):
        replace(node, **changes)


@pytest.mark.parametrize("mode,span_mode", [(READ, WRITE), (READ, ATOMIC), (ATOMIC, WRITE)])
def test_access_subsumption(mode, span_mode):
    with pytest.raises(VerificationError):
        _build(_epoch(0, _op("a", ByteSpan(0, 1, span_mode), mode=mode)))


def test_offset_weight_and_ltw_rules():
    b = BufferBinding(1, 2, 64, WRITE, 192, (ByteSpan(64, 192, ATOMIC),))
    assert expand_binding_effects(ARENA, b) == ((128, 256, ATOMIC, None),)
    with pytest.raises(VerificationError):
        expand_binding_effects(replace(ARENA, storage=StorageClass.WEIGHT_RO), b)
    slab = replace(ARENA, storage=StorageClass.LTW_SLAB, nbytes=512)
    assert expand_binding_effects(slab, b) == ((128, 256, ATOMIC, None),)
    legacy = BufferBinding(1, 2, 128, ATOMIC)
    assert expand_binding_effects(slab, legacy) == ((128, 256, ATOMIC, None),)
    for bad in (replace(b, nbytes=191), replace(b, nbytes=True), replace(b, byte_offset=False),
                replace(b, byte_offset=63), replace(b, spans=(ByteSpan(64, 191, ATOMIC),)),
                replace(b, nbytes=0, spans=(ByteSpan(64, 576, ATOMIC),)),
                replace(legacy, byte_offset=1)):
        with pytest.raises(VerificationError):
            expand_binding_effects(slab, bad)


@pytest.mark.parametrize("left,right,start,barrier", [
    (WRITE, READ, 0, RAW), (WRITE, READ, 128, NONE), (READ, WRITE, 0, WAR),
    (WRITE, WRITE, 0, RAW), (ATOMIC, READ, 0, RAW),
])
def test_cross_epoch_barriers(left, right, start, barrier):
    plan = _build(_epoch(0, _op("a", ByteSpan(0, 128, left))),
                  _epoch(1, _op("b", ByteSpan(start, start + 128, right))))
    assert plan.epochs[1].pre_barrier is barrier
    _verified_graph(plan)


def test_algebraic_dependency_includes_each_span():
    spans = (ByteSpan(0, 128, READ), ByteSpan(256, 384, ATOMIC), ByteSpan(512, 640, WRITE))
    plan = _build(_epoch(0, _op("a", *spans)))
    old = {s.name: s for s in SLOTS}
    (_, access, inputs), = ep._algebraic_accesses(plan, old)
    assert access.reads == {2: [(0, 128), (256, 384)]}
    assert access.writes == {2: [(256, 384), (512, 640)]}
    assert inputs == {1: ((2, (0, 128), READ, None), (2, (256, 384), ATOMIC, None))}
    ep._check_algebraic_accesses(plan, plan, old, {}, {})
    for i, span in enumerate(spans):
        for change in (dict(lo=span.lo + 1), dict(hi=span.hi - 1), dict(partition=("route", 1)),
                       dict(access=WRITE if span.access is READ else READ)):
            updated = spans[:i] + (replace(span, **change),) + spans[i + 1:]
            other = _build(_epoch(0, _op("a", *updated)))
            assert other.plan_digest != plan.plan_digest
            with pytest.raises(VerificationError):
                ep._check_algebraic_accesses(plan, other, old, {}, {})


def test_multi_read_argument_preserves_order_and_partition():
    old = {s.name: s for s in SLOTS}
    first = ByteSpan(0, 128, READ)
    second = ByteSpan(256, 384, READ, ("routes", 0))
    plan = _build(_epoch(0, _op("a", first, second)))
    ep._check_algebraic_accesses(plan, plan, old, {}, {})
    for spans in ((second, first), (first, replace(second, partition=None))):
        other = _build(_epoch(0, _op("a", *spans)))
        with pytest.raises(VerificationError, match="read dependency"):
            ep._check_algebraic_accesses(plan, other, old, {}, {})


ROUTE_BYTES = 16 * 2304
SMALL, LARGE = ("routes", 0), ("routes", 1)
ROUTES = PartitionProof(
    "routes", 2, 0, ROUTE_BYTES, 2304, (0, 1), (1,) * 9 + (0,) * 7,
    source_op_id="classify", cutoff=8, route_experts=(2,) * 9 + (4,) * 7,
    run_starts=(0, 7), run_lengths=(7, 9), inverse_perm=tuple(reversed(range(16))),
    run_experts=(4, 2),
)
GENERIC = PartitionProof("routes", 2, 0, 512, 128, (0, 1), (0, 1, 1, 0))


def _classified():
    # The separate classification result establishes a real DAG dependency.
    source = _op("classify", ByteSpan(49152, 49216, WRITE))
    result = ByteSpan(49152, 49216, READ)
    boundary = 9 * ROUTES.grain_bytes
    a = _op("a", result, ByteSpan(boundary, ROUTE_BYTES, WRITE, SMALL))
    b = _op("b", result, ByteSpan(0, boundary, WRITE, LARGE))
    return _build(_epoch(0, source), _epoch(1, a, b, proofs=(ROUTES,)),
                  _epoch(2, _op("consume", ByteSpan(0, ROUTE_BYTES, READ))))


def test_classification_and_unpartitioned_consumer():
    plan = _classified()
    broad = tuple(_op(name, ByteSpan(49152, 49216, READ), ByteSpan(0, ROUTE_BYTES, WRITE, part))
                  for name, part in (("a", SMALL), ("b", LARGE)))
    with pytest.raises(VerificationError, match="uncertified span"):
        _build(plan.epochs[0], replace(plan.epochs[1], ops=broad))
    assert [epoch.pre_barrier for epoch in plan.epochs] == [NONE, RAW, RAW]
    graph = _verified_graph(plan)
    nodes = graph.node_map()
    assert nodes["a"].slot_partitions == (None, SMALL)
    assert nodes["b"].write_partitions == (LARGE,)
    assert not any({edge.src_op, edge.dst_op} == {"a", "b"} for edge in graph.edges)
    for edge in graph.edges:
        if edge.src_op == "classify":
            changed = replace(graph, edges=tuple(e for e in graph.edges if e != edge))
            assert "invalid_partition_proof" in verify_formal_ir(None, FABRIC, changed).codes
    with pytest.raises(VerificationError, match="device visibility"):
        verify_execution_plan(_replace_epoch(plan, 2, pre_barrier=NONE))
    with pytest.raises(VerificationError):
        verify_partition_proof(ROUTES, ARENA)
    verify_partition_proof(ROUTES, ARENA, prior_op_ids=frozenset({"classify"}))


def test_generic_proof_aligned_subranges_and_conservative_retirement():
    a = _op("a", ByteSpan(0, 128, WRITE, SMALL))
    b = _op("b", ByteSpan(128, 384, WRITE, LARGE))
    consumer = _op("consume", ByteSpan(256, 384, READ))
    with pytest.raises(VerificationError, match="uncertified span"):
        _build(_epoch(0, _op("a", ByteSpan(0, 256, WRITE, SMALL)),
                      _op("b", ByteSpan(128, 512, WRITE, LARGE)), proofs=(GENERIC,)))
    plan = _build(_epoch(0, a, b, proofs=(GENERIC,)),
                  _epoch(1, _op("unrelated", ByteSpan(512, 640, READ))), _epoch(2, consumer))
    assert [e.pre_barrier for e in plan.epochs] == [NONE, NONE, RAW]
    _verified_graph(plan)
    staged, first = ep.BufferEffects(), ep.BufferEffects()
    for op in (a, b):
        staged.add_binding(ARENA, op.bindings[0])
    first.add_binding(ARENA, _op("read", ByteSpan(0, 128, READ)).bindings[0])
    staged.retire_overlapping(first)
    assert staged.writes == {2: [(128, 384)]}
    # Different partition IDs do not waive a hazard across epochs.
    later = _op("b", ByteSpan(0, 128, WRITE, LARGE))
    changed = replace(GENERIC, element_owners=(1, 0, 0, 1))
    separated = _build(_epoch(0, a, proofs=(GENERIC,)), _epoch(1, later, proofs=(changed,)))
    assert separated.epochs[1].pre_barrier is RAW
    short = _build(_epoch(0, a, _op("b", ByteSpan(128, 256, READ, LARGE)), proofs=(GENERIC,)))
    _verified_graph(short)


def test_read_partition_survives_identical_write_slice_subtraction():
    with pytest.raises(VerificationError, match="uncertified span"):
        _build(_epoch(0, _op("a", ByteSpan(0, 512, READ, LARGE), ByteSpan(0, 512, WRITE, SMALL)),
                      _op("b", ByteSpan(0, 512, READ, LARGE)), proofs=(GENERIC,)))
    a = _op("a", ByteSpan(128, 384, READ, LARGE), ByteSpan(0, 128, WRITE, SMALL))
    b = _op("b", ByteSpan(128, 384, READ, LARGE))
    plan = _build(_epoch(0, a, b, proofs=(GENERIC,)))
    graph = _verified_graph(plan)
    left, right = graph.nodes
    assert left.slot_partitions == (LARGE, SMALL)
    # Reverse the slot order so positional subtraction would drop the read.
    left = replace(left, slot_slices=left.slot_slices[::-1], slot_partitions=(SMALL, LARGE))
    right = replace(right, write_slices=right.slot_slices, write_partitions=(LARGE,))
    assert "concurrent_read_write_race" in verify_formal_ir(
        None, FABRIC, replace(graph, nodes=(left, right))).codes
    with pytest.raises(VerificationError, match="conflicting concurrent"):
        _build(_epoch(0, a, _op("b", ByteSpan(128, 384, WRITE, LARGE)), proofs=(GENERIC,)))


@pytest.mark.parametrize("changes", [
    dict(base_offset=1), dict(grain_bytes=2305, nbytes=16 * 2305), dict(base_offset=32768),
    dict(source_op_id="unknown"), dict(source_op_id="a"), dict(source_op_id="consume"),
    dict(source_op_id=" "), dict(cutoff=0), dict(cutoff=9), dict(cutoff=True), dict(cutoff=None),
    dict(run_starts=(0, 8)), dict(run_starts=(1, 7)), dict(run_lengths=(7, 8)),
    dict(run_lengths=(7, 10)), dict(run_lengths=(0, 16)), dict(run_experts=()),
    dict(run_experts=(4, 3)), dict(route_experts=(4,) * 16),
    dict(inverse_perm=(0,) * 16), dict(inverse_perm=tuple(range(1, 17))),
    dict(element_owners=(0,) + ROUTES.element_owners[1:]), dict(element_owners=(0,) * 16),
    dict(element_owners=(-1,) + ROUTES.element_owners[1:]), dict(partition_ids=(0, 1, 2)),
])
def test_invalid_classification_rejected_by_all_verifiers(changes):
    plan = _classified()
    graph = lift_execution_plan(plan)
    proofs = (replace(ROUTES, **changes),)
    bad = _replace_epoch(plan, 1, partition_proofs=proofs)
    nodes = tuple(replace(n, partition_proofs=proofs) if n.is_concurrent_epoch else n
                  for n in graph.nodes)
    _reject(bad, replace(graph, nodes=nodes), invalid_proof=True)


@pytest.mark.parametrize("changes", [
    dict(domain="  "), dict(domain=2), dict(slot_id=True), dict(slot_id=1),
    dict(base_offset=False), dict(base_offset=-128), dict(grain_bytes=True),
    dict(grain_bytes=0), dict(grain_bytes=384), dict(nbytes=False), dict(nbytes=0),
    dict(partition_ids=(0,)), dict(partition_ids=(0, 0)), dict(partition_ids=(False, 1)),
    dict(partition_ids=(0, -1)), dict(partition_ids=[0, 1]), dict(element_owners=[0, 1, 0, 1]),
    dict(element_owners=(0, 1, 1)), dict(element_owners=(0, 1, False, 0)),
    dict(element_owners=(0, 1, 2, 0)), dict(element_owners=(-2, 0, 0, 1)),
    dict(source_op_id=None), dict(route_experts=[]), dict(run_lengths=(1,)), dict(cutoff=1),
])
def test_strict_proof_validation(changes):
    with pytest.raises(VerificationError):
        verify_partition_proof(replace(GENERIC, **changes), ARENA)


@pytest.mark.parametrize("line", [False, 0, -1, 256])
def test_line_size_must_divide_grain(line):
    with pytest.raises(VerificationError):
        verify_partition_proof(GENERIC, ARENA, line_bytes=line)


def test_custom_line_and_classification_with_one_class():
    proof = PartitionProof("routes", 2, 64, 192, 64, (0, 1), (1, 1, 1), cutoff=2,
                           route_experts=(1, 1, 2), inverse_perm=(1, 0, 2),
                           run_starts=(0, 2), run_lengths=(2, 1), run_experts=(1, 2))
    a = _op("a", ByteSpan(64, 256, WRITE, SMALL))
    b = _op("b", ByteSpan(64, 256, WRITE, LARGE))
    with pytest.raises(VerificationError, match="uncertified span"):
        _build(_epoch(0, a, b, proofs=(proof,)), line=64)
    a = _op("a", ByteSpan(0, 64, WRITE))
    plan = _build(_epoch(0, a, b, proofs=(proof,)), line=64)
    assert not check_execution_plan_line_aliasing(plan, cache_line_bytes=64)
    assert check_execution_plan_line_aliasing(plan, cache_line_bytes=128)
    for field in ("route_experts", "inverse_perm", "run_starts", "run_lengths", "run_experts"):
        with pytest.raises(VerificationError):
            verify_partition_proof(replace(proof, **{field: (True,) + getattr(proof, field)[1:]}),
                                   ARENA, line_bytes=64)


@pytest.mark.parametrize("part,start,end,proofs,invalid_proof", [
    (SMALL, 0, 256, (GENERIC,), False),
    (("other", 1), 0, 256, (GENERIC, replace(GENERIC, domain="other")), False),
    (None, 0, 256, (GENERIC,), False),
    (LARGE, 128, 256, (), True),
    (LARGE, 128, 256, (GENERIC, GENERIC), True),
    (("routes", 2), 128, 256, (GENERIC,), True),
    (LARGE, 512, 640, (GENERIC,), True),
    (LARGE, 129, 256, (GENERIC,), True),
    (LARGE, 128, 255, (GENERIC,), True),
])
def test_forged_partition_claims(part, start, end, proofs, invalid_proof):
    a = _op("a", ByteSpan(0, 128, WRITE, SMALL))
    plan = _build(_epoch(0, a, _op("b", ByteSpan(128, 256, WRITE, LARGE)), proofs=(GENERIC,)))
    graph = lift_execution_plan(plan)
    bad = _replace_epoch(plan, 0, ops=(a, _op("b", ByteSpan(start, end, WRITE, part))),
                         partition_proofs=proofs)
    left, right = graph.nodes
    slices = (replace(right.slot_slices[0], offset=start, nbytes=end - start),)
    changed = replace(right, slot_slices=slices, write_slices=slices, slot_partitions=(part,),
                      write_partitions=(part,), partition_proofs=proofs)
    _reject(bad, replace(graph, nodes=(replace(left, partition_proofs=proofs), changed)),
            invalid_proof=invalid_proof)


def test_both_siblings_must_have_the_same_proof():
    plan = _classified()
    graph = lift_execution_plan(plan)
    overlapping = graph.node_map()["a"].write_slices
    alternate = replace(ROUTES, element_owners=tuple(1 - i for i in ROUTES.element_owners))
    for proofs in ((), (alternate,), (ROUTES, ROUTES), (None,)):
        nodes = tuple(replace(n, partition_proofs=proofs, write_slices=overlapping,
                              slot_slices=n.slot_slices[:1] + overlapping) if n.op_id == "b" else n
                      for n in graph.nodes)
        report = verify_formal_ir(None, FABRIC, replace(graph, nodes=nodes))
        assert {"invalid_partition_proof", "concurrent_write_race"} <= set(report.codes)


def test_sibling_cannot_become_a_producer_via_an_extra_edge():
    a = _op("a", ByteSpan(0, 128, WRITE, SMALL))
    b = _op("b", ByteSpan(128, 256, READ, LARGE))
    graph = _verified_graph(_build(_epoch(0, a, b, proofs=(GENERIC,))))
    left, right = graph.nodes
    forged = replace(right, slot_slices=left.slot_slices,
                     partition_proofs=(replace(GENERIC, source_op_id="a"),))
    graph = replace(graph, nodes=(replace(left, partition_proofs=(), slot_partitions=(),
                                          write_partitions=()), forged),
                    edges=(SyncEdge("a", "b", Scope.DEVICE),))
    codes = verify_formal_ir(None, FABRIC, graph).codes
    assert {"invalid_partition_proof", "concurrent_read_write_race"} <= set(codes)


def test_nonconcurrent_invalid_proofs_and_non_tuple_container():
    plan = _build(_epoch(0, _op("a", ByteSpan(0, 1, READ))))
    for proofs in ((replace(GENERIC, source_op_id="a"),), (GENERIC, GENERIC), (None,), []):
        bad = _replace_epoch(plan, 0, partition_proofs=proofs)
        with pytest.raises(VerificationError):
            verify_execution_plan(bad)
        assert check_execution_plan_line_aliasing(bad)[0].code == "invalid_partition_proof"


def test_review_fixes_vacuous_ownership_and_causal_producer():
    # P0: all-(-1) or single-owner static proofs must be rejected everywhere.
    for owners in ((-1, -1, -1, -1), (0, 0, 0, 0), (0, 1, -1, 0)):
        vacuous = replace(GENERIC, element_owners=owners)
        with pytest.raises(VerificationError):
            verify_partition_proof(vacuous, ARENA)
        a = _op("a", ByteSpan(0, 128, WRITE, SMALL))
        b = _op("b", ByteSpan(128, 256, WRITE, LARGE))
        bad_plan = _replace_epoch(_build(_epoch(0, a, b, proofs=(GENERIC,))), 0,
                                  partition_proofs=(vacuous,))
        with pytest.raises(VerificationError):
            verify_execution_plan(bad_plan, cache_line_bytes=128)
        assert "invalid_partition_proof" in {v.code for v in check_execution_plan_line_aliasing(bad_plan)}
    # Sub-range claim where the claimed partition owns zero elements in that sub-range.
    half = replace(GENERIC, element_owners=(0, 0, 1, 1))
    with pytest.raises(VerificationError):
        _build(_epoch(0, _op("a", ByteSpan(0, 256, WRITE, SMALL)),
                      _op("b", ByteSpan(0, 256, WRITE, LARGE)), proofs=(half,)))
    # P1: unrelated earlier producer with BarrierKind.NONE or EXEC_WAR must fail all 3 checks.
    source = _op("classify", ByteSpan(49152, 49216, WRITE))
    a = _op("a", ByteSpan(9 * ROUTES.grain_bytes, ROUTE_BYTES, WRITE, SMALL))
    b = _op("b", ByteSpan(0, 9 * ROUTES.grain_bytes, WRITE, LARGE))
    for barrier in (NONE, WAR):
        with pytest.raises(VerificationError):
            _build(_epoch(0, source), EpochStep(1, True, barrier, (), (a, b), (ROUTES,)))
    base = _classified()
    stripped = _replace_epoch(base, 1, pre_barrier=NONE, barrier_slots=())
    with pytest.raises(VerificationError):
        verify_execution_plan(stripped, cache_line_bytes=128)
    assert "invalid_partition_proof" in {v.code for v in check_execution_plan_line_aliasing(stripped)}
    war_only = _replace_epoch(base, 1, pre_barrier=WAR, barrier_slots=())
    with pytest.raises(VerificationError):
        verify_execution_plan(war_only, cache_line_bytes=128)
    assert "invalid_partition_proof" in {v.code for v in check_execution_plan_line_aliasing(war_only)}
    graph = lift_execution_plan(base)
    enc_edges = tuple(replace(e, scope=Scope.ENCODER) if e.src_op == "classify" else e
                      for e in graph.edges)
    assert "invalid_partition_proof" in verify_formal_ir(
        None, FABRIC, replace(graph, edges=enc_edges)).codes


def test_review_fixes_ltw_bound_atomic_overlap_maximal_runs_and_alg_proof():
    # P1: zero-length LTW ATOMIC_ADD binding keeps its implicit 128-B bound when spans are given.
    slab = replace(ARENA, storage=StorageClass.LTW_SLAB, nbytes=512)
    with pytest.raises(VerificationError, match="outside binding"):
        expand_binding_effects(slab, BufferBinding(1, 2, 0, ATOMIC, 0, (ByteSpan(128, 256, ATOMIC),)))
    assert expand_binding_effects(slab, BufferBinding(1, 2, 0, ATOMIC, 0, (ByteSpan(0, 128, ATOMIC),))) == (
        (0, 128, ATOMIC, None),)
    # P1: timeline rejects concurrent overlapping atomic byte ranges (disjoint same-line still OK).
    a = _op("a", ByteSpan(128, 132, ATOMIC))
    b = _op("b", ByteSpan(128, 132, ATOMIC))
    s = SlotSlice(2, "scratch_temp", 128, 4)
    atomic_graph = TimelineGraph((
        TimelineNode("a", 0, "gpu", "lane_0", "queue_0", "cb_0", 0, dram_bytes=4,
                     slot_slices=(s,), write_slices=(s,), cross_tg_write=True,
                     is_atomic=True, write_atomicity=(True,), is_concurrent_epoch=True),
        TimelineNode("b", 0, "gpu", "lane_1", "queue_0", "cb_0", 0, dram_bytes=4,
                     slot_slices=(s,), write_slices=(s,), cross_tg_write=True,
                     is_atomic=True, write_atomicity=(True,), is_concurrent_epoch=True),
    ))
    assert "concurrent_write_race" in verify_formal_ir(None, FABRIC, atomic_graph).codes
    # P1: algebraic equivalence detects changed PartitionProof with identical tagged spans.
    old = {sl.name: sl for sl in SLOTS}
    p_a = _op("a", ByteSpan(0, 128, WRITE, SMALL))
    p_b = _op("b", ByteSpan(128, 256, WRITE, LARGE))
    dense = _build(_epoch(0, p_a, p_b, proofs=(GENERIC,)))
    swapped = _build(_epoch(0, p_a, p_b, proofs=(replace(GENERIC, element_owners=(0, 1, 0, 1)),)))
    with pytest.raises(VerificationError, match="partition proof"):
        ep._check_algebraic_accesses(dense, swapped, old, {}, {})
    # P1: classification rejects splitting one expert into multiple runs to dodge cutoff.
    split_expert = replace(ROUTES, run_starts=(0, 7, 11), run_lengths=(7, 4, 5),
                           run_experts=(4, 2, 2), element_owners=(0,) * 16)
    with pytest.raises(VerificationError):
        verify_partition_proof(split_expert, ARENA, prior_op_ids=frozenset({"classify"}))


def test_review_fixes_custom_line_lift_and_standalone_slot_capacities():
    # P2: 64-B grain plan lifts cleanly when cache_line_bytes=64 is propagated.
    proof64 = PartitionProof("routes", 2, 64, 128, 64, (0, 1), (0, 1))
    a = _op("a", ByteSpan(64, 128, WRITE, SMALL))
    b = _op("b", ByteSpan(128, 192, WRITE, LARGE))
    plan64 = _build(_epoch(0, a, b, proofs=(proof64,)), line=64)
    graph64 = lift_execution_plan(plan64, cache_line_bytes=64)
    assert graph64.slot_capacities == ((0, 256), (1, 128), (2, 65536))
    # P2: standalone certified graph can pass explicit slot_capacities for untouched tail bytes.
    sl = SlotSlice(2, "scratch_temp", 0, 128)
    sr = replace(sl, offset=128)
    standalone = TimelineGraph((
        TimelineNode("a", 0, "gpu", "lane_0", "queue_0", "cb_0", 0, dram_bytes=128,
                     slot_slices=(sl,), write_slices=(sl,), cross_tg_write=True,
                     is_concurrent_epoch=True, slot_partitions=(SMALL,),
                     write_partitions=(SMALL,), partition_proofs=(replace(GENERIC, nbytes=1024, element_owners=(0, 1, 0, 1, 0, 1, 0, 1)),)),
        TimelineNode("b", 0, "gpu", "lane_1", "queue_0", "cb_0", 0, dram_bytes=128,
                     slot_slices=(sr,), write_slices=(sr,), cross_tg_write=True,
                     is_concurrent_epoch=True, slot_partitions=(LARGE,),
                     write_partitions=(LARGE,), partition_proofs=(replace(GENERIC, nbytes=1024, element_owners=(0, 1, 0, 1, 0, 1, 0, 1)),)),
    ), slot_capacities=((2, 2048),))
    assert verify_formal_ir(None, FABRIC, standalone).ok
    assert "invalid_partition_proof" in verify_formal_ir(
        None, FABRIC, replace(standalone, slot_capacities=())).codes


def test_digest_covers_every_proof_field():
    plan = _classified()
    for field in fields(ROUTES):
        value = getattr(ROUTES, field.name)
        if isinstance(value, tuple):
            value = value + (0,)
        elif isinstance(value, str):
            value += "_changed"
        else:
            value += 1
        proof = replace(ROUTES, **{field.name: value})
        modified = _replace_epoch(plan, 1, partition_proofs=(proof,))
        assert compute_plan_digest(modified) == modified.plan_digest != plan.plan_digest
