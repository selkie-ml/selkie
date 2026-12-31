"""CPU regressions for physical aliasing, adjacent PDL and NVFP4 scale conventions."""
from dataclasses import replace

import numpy as np
import pytest

from selkie import ir, numpy_ref
from selkie.backends.metal4.compile_model import _encode
from selkie.contracts import VerificationError
from selkie.lower import dag_scheduler as dag, execution_plan as ep, plan, stagger
from selkie.models import qwen4_35b_a3b
from selkie.target import REFERENCE_TARGET_PROFILES


READ, WRITE = ir.AccessMode.READ, ir.AccessMode.WRITE
NONE, RAW, WAR = ep.BarrierKind.NONE, ep.BarrierKind.DEVICE_RAW, ep.BarrierKind.EXEC_WAR
PDL, BLIT = ep.BarrierKind.PDL_OVERLAP, ep.BarrierKind.BLIT_TO_DISPATCH
ALIASES = ((2, 3), (3, 4))
SLOTS = (
    ep.BufferSlot(0, "rcb", ep.StorageClass.CTRL_IO, ep.RCB_SIZE),
    ep.BufferSlot(1, "out", ep.StorageClass.CTRL_IO, 256),
    *(ep.BufferSlot(i, name, ep.StorageClass.SCRATCH_TEMP, 512)
      for i, name in enumerate(("a", "b", "c"), 2)),
    ep.BufferSlot(5, "counter", ep.StorageClass.SCRATCH_TEMP, 128, dtype="uint32"),
)
KERNELS = (ep.KernelArtifactRef("k", "k", "k"),)


@pytest.fixture(scope="module")
def physical():
    states = tuple(ir.StateSlot(name, (128,), "float32", "recurrent", "episode", "overwrite", peer)
                   for name, peer in (("a", "b"), ("b", "c"), ("c", "")))
    return plan.lower(ir.ModelSpec("aliases", 128, 64, 1, 4096, 8, (), states, (), (), ()))


def _op(name, slot=2, mode=WRITE, offset=0, *, pdl=False):
    binding = ep.BufferBinding(0, slot, offset, mode, 64)
    return ep.LaunchNode(name, "k", (1, 1, 1), (32, 1, 1), 0, (binding,),
                         uses_rcb=False, pdl_overlap=pdl)


def _epoch(i, *ops, barrier=NONE, proofs=()):
    return ep.EpochStep(i, len(ops) > 1 and isinstance(ops[0], ep.LaunchNode), barrier, (), ops, proofs)


def _build(*epochs, slots=SLOTS, kernels=KERNELS, **options):
    return ep.build_execution_plan(1, slots, epochs, kernels, rcb_slot=0, out_slot=1, **options)


def _audit(epochs, **options):
    ops = tuple(op for epoch in epochs for op in epoch.ops)
    return dag.verify_dag_schedule(ops, epochs, SLOTS, **options)


@pytest.mark.parametrize("groups", [
    ALIASES, ((4, 3), (3, 2)), ((), (4, 4), (3, 4), (2, 3, 2), (2, 3), ()),
])
def test_transitive_backing(groups):
    assert dag._backing_slots((*groups, (5,), ())) == {2: 2, 3: 2, 4: 2, 5: 5}
    epochs = (_epoch(0, _op("a")), _epoch(1, _op("c", 4, READ)))
    with pytest.raises(ValueError, match="missing device visibility"):
        _audit(epochs, alias_groups=groups)
    result = dag.schedule_dag(epochs, SLOTS, alias_groups=groups)
    assert result.epochs[1].barrier_slots == (2,)
    _audit(result.epochs, alias_groups=groups)


@pytest.mark.parametrize("slot,peer", [(2, 4), (4, 2)])
def test_scratch_relocation_pins_shared_allocations_across_cache_hits(slot, peer):
    ops = (_op("live", peer, offset=128), _op("prior", slot, READ), _op("produce", slot),
           _op("consume", slot, READ), _op("late", peer, READ, 128))
    epochs = tuple(_epoch(i, op) for i, op in enumerate(ops))
    _, (move,) = dag.eliminate_scratch_war_aliases(epochs, SLOTS)
    assert move.new_offset == 128
    assert dag.eliminate_scratch_war_aliases(epochs, SLOTS, alias_groups=ALIASES) == (epochs, ())
    result, moves = dag.schedule_annotated_epochs(epochs, SLOTS, alias_groups=ALIASES,
                                                  annotate_spans=False)
    assert not moves and result.orig_ops == ops


@pytest.mark.parametrize("offset,error", [(0, "conflicting concurrent"), (64, "cache line")])
def test_alias_conflict_sweeps_and_quotient_split(physical, offset, error):
    epoch = _epoch(0, _op("a"), _op("b", 4, offset=offset))
    with pytest.raises(VerificationError, match=error):
        _build(epoch, physical=physical, cache_line_bytes=128)
    pieces, count = dag.guard_concurrent_quotient_splits((epoch,), SLOTS, alias_groups=ALIASES)
    assert count == 1 and tuple(e.ops[0] for e in pieces) == epoch.ops
    result = dag.schedule_dag((epoch,), SLOTS, alias_groups=ALIASES)
    assert result.stats.quotient_splits == 1
    _audit(result.epochs, alias_groups=ALIASES)


def _partition(slot, owner):
    span = ep.ByteSpan(128 * owner, 128 * (owner + 1), WRITE, ("rows", owner))
    return replace(_op(f"owner{owner}"), bindings=(ep.BufferBinding(0, slot, 0, WRITE, 256, (span,)),))


@pytest.mark.parametrize("kernels", [None, KERNELS])
def test_backing_proofs_preserve_logical_scope(physical, kernels):
    proof = ep.PartitionProof("rows", 4, 0, 256, 128, (0, 1), (0, 1))
    writers = (_partition(4, 0), _partition(4, 1))
    epoch = _epoch(0, *writers, proofs=(proof,))
    _build(epoch, physical=physical)
    assert _audit((epoch,), alias_groups=ALIASES, kernels=kernels)["proof_exceptions"] == 1
    unsafe = replace(epoch, ops=(*writers, _op("alias")))
    pieces, count = dag.guard_concurrent_quotient_splits((unsafe,), SLOTS, alias_groups=ALIASES)
    assert count == 1 and pieces[0] == epoch
    for bad, error in (
        (replace(epoch, partition_proofs=(proof, replace(proof, slot_id=2))), "duplicate"),
        (replace(epoch, ops=(writers[0], _partition(2, 1))), "uncertified"),
    ):
        with pytest.raises(ValueError, match=error):
            dag.guard_concurrent_quotient_splits((bad,), SLOTS, alias_groups=ALIASES)
        with pytest.raises(ValueError, match=error):
            _audit((bad,), alias_groups=ALIASES, kernels=kernels)
        with pytest.raises(VerificationError, match=error):
            _build(bad, physical=physical)


@pytest.mark.parametrize("mode,barrier", [(WRITE, RAW), (READ, WAR)])
def test_merged_effects_and_canonical_barrier_slots(physical, mode, barrier):
    first = replace(_op("first"), bindings=(ep.BufferBinding(0, 4, 0, mode, 64),
                                             ep.BufferBinding(1, 3, 128, mode, 64)))
    second = replace(_op("second"), bindings=(ep.BufferBinding(0, 2, 0, WRITE, 64),
                                               ep.BufferBinding(1, 4, 128, WRITE, 64)))
    before = _epoch(0, first)
    after = replace(_epoch(1, second), barrier_slots=(4, 3))
    tape = _build(before, after, physical=physical)
    assert tape.epochs[1] == replace(after, pre_barrier=barrier, barrier_slots=(2,))
    for offset in (0, 128):
        with pytest.raises(VerificationError, match="hazard"):
            _build(before, _epoch(1, _op("overwrite", 2, offset=offset)),
                   physical=physical, auto_barriers=False)


def test_verifier_rejects_missing_alias_raw_even_with_valid_digest(physical):
    epochs = (_epoch(0, _op("write")), _epoch(1, _op("read", 4, READ)))
    tape = _build(*epochs, physical=physical)
    assert tape.epochs[1].pre_barrier is RAW
    broken = replace(tape, epochs=epochs)
    with pytest.raises(VerificationError, match="RAW"):
        ep.verify_execution_plan(replace(broken, plan_digest=ep.compute_plan_digest(broken)))


def test_blit_alias_overlap_and_visibility(physical):
    copy = ep.CopyNode("copy", 2, 0, 4, 32, 64)
    with pytest.raises(VerificationError, match="overlapping copy"):
        _build(_epoch(0, copy), physical=physical)
    copy = replace(copy, dst_off=64)
    with pytest.raises(VerificationError, match="conflicting blit"):
        _build(_epoch(0, copy, ep.FillNode("fill", 3, 0, 64)), physical=physical)
    tape = _build(_epoch(0, copy), _epoch(1, _op("read", 3, READ, 64)), physical=physical)
    assert (tape.epochs[1].pre_barrier, tape.epochs[1].barrier_slots) == (BLIT, (2,))


def test_logical_slot_safety_precedes_remapping(physical):
    def slots(**changes):
        return (*SLOTS[:4], replace(SLOTS[4], **changes), SLOTS[5])

    with pytest.raises(VerificationError, match="read-only weight"):
        _build(_epoch(0, _op("write")), physical=physical,
               slots=slots(storage=ep.StorageClass.WEIGHT_RO, wipe_on_exit=False))
    with pytest.raises(VerificationError, match="LTW slab"):
        _build(_epoch(0, _op("write")), physical=physical, ltw_slab_slot=4,
               slots=slots(storage=ep.StorageClass.LTW_SLAB))
    for op in (_op("write", 4), ep.FillNode("fill", 4, 0, 64), ep.CopyNode("copy", 4, 0, 2, 64, 64)):
        with pytest.raises(VerificationError, match="binding nbytes|blit destination|copy source"):
            _build(_epoch(0, op), physical=physical, slots=slots(nbytes=32))


def test_conditional_initialization_and_clobber_through_alias(physical):
    body = replace(_op("body", 4), uses_rcb=True, conditional=ep.BoundedConditional("IF", 0, 1, 5))
    options = dict(physical=physical, profile=REFERENCE_TARGET_PROFILES["b200_sm100"])
    for init in (_op("init"), ep.FillNode("init", 2, 0, 64)):
        _build(_epoch(0, init), _epoch(1, body), **options)
    with pytest.raises(VerificationError, match="uninitialized conditional"):
        _build(_epoch(0, _op("init", 4)), _epoch(1, ep.CopyNode("clobber", 1, 0, 2, 0, 64)),
               _epoch(2, body), **options)


def test_deleted_write_and_partial_restoration_through_alias():
    def action(slot, lo, hi, *, dead=False, read=False):
        effects = ep.BufferEffects()
        (effects.reads if read else effects.writes)[slot] = [(lo, hi)]
        return dead, effects

    backing = dag._backing_slots(ALIASES)
    actions = (action(4, 0, 128, dead=True), action(3, 0, 64))
    ep._check_deleted_writes((*actions, action(2, 0, 64, read=True)), backing)
    with pytest.raises(VerificationError, match="live read after deleted write"):
        ep._check_deleted_writes((*actions, action(2, 0, 65, read=True)), backing)


@pytest.mark.parametrize("offset", [0, 4])
def test_classifier_invalidated_by_alias_of_input_or_output(physical, offset):
    kernels = (ep.KernelArtifactRef("classify", "k", "k", classify_cutoff=1),
               *(ep.KernelArtifactRef(str(i), "k", "k", run_owner=i) for i in (0, 1)))
    classify = replace(_op("classify"), kernel_id="classify", bindings=(
        ep.BufferBinding(0, 4, 0, READ, 4), ep.BufferBinding(1, 4, 4, WRITE, 4)))
    proof = ep.PartitionProof("rows", 4, 128, 256, 128, (0, 1), (), "classify", 1,
                              run_length_owners=(0, 1))
    writers = tuple(replace(_op(f"w{i}"), kernel_id=str(i), bindings=(
        ep.BufferBinding(0, 4, 4, READ, 4),
        ep.BufferBinding(1, 4, 128, WRITE, 256, (ep.ByteSpan(0, 256, WRITE, ("rows", i)),))))
        for i in (0, 1))
    first, last = _epoch(0, classify), _epoch(1, *writers, barrier=RAW, proofs=(proof,))
    _build(first, last, physical=physical, kernels=kernels)
    _audit((first, last), alias_groups=ALIASES, kernels=kernels)
    epochs = (first, _epoch(1, ep.FillNode("overwrite", 2, offset, 4), barrier=RAW),
              replace(last, epoch_id=2, pre_barrier=BLIT))
    with pytest.raises(VerificationError, match="stale runtime classifier"):
        _build(*epochs, physical=physical, kernels=kernels)
    with pytest.raises(ValueError, match="stale runtime classifier"):
        _audit(epochs, alias_groups=ALIASES, kernels=kernels)


@pytest.mark.parametrize("prefix", [
    (), (_epoch(0, _op("ordinary", 3)),),
    (_epoch(0, _op("first", pdl=True)), _epoch(1, ep.FillNode("fill", 3, 0, 64))),
    (_epoch(0, _op("left", 3), _op("right", 4)),),
    (_epoch(0, _op("first", pdl=True)), _epoch(1, _op("middle", 3, pdl=True))),
])
def test_pdl_requires_adjacent_producer_and_no_older_hazard(prefix):
    epochs = (*prefix, _epoch(len(prefix), _op("end", 2, READ, pdl=True), barrier=PDL))
    with pytest.raises(VerificationError, match="PDL"):
        _build(*epochs)
    with pytest.raises(ValueError, match="PDL|missing device visibility"):
        _audit(epochs)


@pytest.mark.parametrize("before,after,barrier", [
    (READ, WRITE, WAR), (WRITE, WRITE, RAW), (WRITE, READ, RAW), (READ, READ, NONE),
])
def test_adjacent_pdl_only_allows_raw_or_independent_pairs(physical, before, after, barrier):
    first = _epoch(0, _op("first", 2, before, pdl=True))
    last = _epoch(1, _op("last", 4, after, pdl=True), barrier=PDL)
    if after is WRITE:
        with pytest.raises(VerificationError, match="PDL"):
            _build(first, last, physical=physical)
        with pytest.raises(ValueError, match="missing device visibility"):
            _audit((first, last), alias_groups=ALIASES)
    else:
        _build(first, last, physical=physical)
        _audit((first, last), alias_groups=ALIASES)
    tape = _build(first, replace(last, pre_barrier=NONE), physical=physical)
    assert tape.epochs[1].pre_barrier is barrier


def test_stagger_pdl_only_within_pairs():
    report = stagger.lower_stagger_plan(qwen4_35b_a3b(), REFERENCE_TARGET_PROFILES["b200_sm100"],
                                       B=2, force_mode=stagger.StaggerMode.STAGGER_COALESCED,
                                       build_tape=True)
    epochs = iter(report.tape.epochs)
    for stage in report.plan.stages:
        assert next(epochs).pre_barrier is RAW
        if stage.right:
            assert next(epochs).pre_barrier is PDL
        else:
            assert stage.contract.kind == "barrier_device"
    assert next(epochs, None) is None


def _planes(shape):
    # 0x6 is E2M1 4.0 and 0x48 is E4M3FN 4.0.
    return (np.full((*shape[:-1], 8), 0x66, np.uint8),
            np.full((*shape[:-1], 1), 0x48, np.uint8))


@pytest.mark.parametrize("gain,expected", [(None, 16.), (1., 16 / 2688), (1344., 8.), (2688., 16.)])
def test_nvfp4_dense_scale_conventions(gain, expected):
    planes = _planes((2, 16))
    weight = planes if gain is None else (*planes, np.float32(gain))
    np.testing.assert_allclose(numpy_ref._weight(weight, "nvfp4"), np.full((2, 16), expected))


def test_nvfp4_batched_lookup_preserves_dense_scale():
    out = ir.TensorSpec("out", "f32", (1, 2, 16))
    op = ir.OpNode("lookup", ir.OpKind.EmbeddingLookup, ("ids",), (out,), ("table",),
                   attrs=(("vocab", 2), ("d", 16), ("codec", "nvfp4")))
    got = numpy_ref.eval_op(op, {"ids": np.array([[1, 0]])}, {"table": _planes((2, 16))})
    np.testing.assert_equal(got["out"], np.full(out.shape, 16.))


def test_nvfp4_whole_expert_bank_defaults_to_unit_gain():
    planes = _planes((2, 3, 16))
    implicit = numpy_ref._weight(planes, "nvfp4")
    explicit = numpy_ref._weight((*planes, np.ones(2, np.float32)), "nvfp4")
    np.testing.assert_array_equal(implicit, explicit)
    np.testing.assert_allclose(implicit, np.full((2, 3, 16), 16 / 2688))


def test_nvfp4_experts_default_to_normalized_scale():
    weights = (_planes((2, 32, 16)), _planes((2, 16, 16)))
    args = np.ones((1, 16), np.float32), np.array([[1]]), np.ones((1, 1), np.float32)
    params = dict(K=1, E=2, codec="nvfp4")
    implicit = numpy_ref._moe(*args, weights, params)
    explicit = tuple((*w, np.ones(2, np.float32)) for w in weights)
    np.testing.assert_array_equal(implicit, numpy_ref._moe(*args, explicit, params))
    assert np.all((implicit > 0) & (implicit < 1))


@pytest.mark.parametrize("shape,default", [((3, 16), 2688.), ((2, 3, 16), 1.)])
def test_metal_nvfp4_gain_plane(shape, default):
    spec = ir.WeightSpec("w", shape, "nvfp4", 16)
    planes = _planes(shape)
    for weight, gain in ((planes, default), ((*planes, 1344.), 1344.)):
        _, _, parts = _encode(spec, weight)
        suffix, _, _, data = parts[-1]
        assert suffix == ".global_scale"
        np.testing.assert_array_equal(data, np.full(shape[0], gain, np.float32))


def test_nvfp4_dtype_alias_is_canonical_and_codec_specific():
    assert ir.block_scale_dtype("nvfp4", "e4m3fn") == "fp8_e4m3fn"
    spec = ir.WeightSpec("w", (16, 16), "nvfp4", 16, "e4m3fn")
    assert spec == replace(spec, scale_dtype="fp8_e4m3fn")
    for codec, dtype in (("nvfp4", "e4m3fnuz"), ("mxfp8", "e4m3fn")):
        with pytest.raises(VerificationError, match="scale dtype"):
            ir.block_scale_dtype(codec, dtype)
