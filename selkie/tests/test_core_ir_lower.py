"""Static compiler obligations and independent finite numerical fixtures."""
from collections import Counter
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block

from selkie._schedule import Schedule
from selkie.carriers import DeferredCarrier, DeferredReduction, SliceDep, fold_peaks
from selkie.contracts import (CanonicalTarget, DraftKLNeutral, OrderPolicy, StructuralCertificate,
                              VerificationError)
from selkie.ir import (AccessMode, CheckedPlan, KernelSpec, ModelSpec, OpNode, TensorSpec,
                       WeightPack, WeightSpec, kernel_recipe)
from selkie.lower.carriers import CarrierCosts, specialize_carrier_pair
from selkie.lower.counters import (CounterAllocator, CounterReservation, paired_qkv_arrivals,
                                   verify_paired_qkv, verify_reservations)
from selkie.lower.pack import col_panel64, repack_weights
from selkie.lower.plan import lower, verify_plan
from selkie.lower.regions import lower_region
from selkie.models import shortlist_decoder
from selkie.numeric import (bf16_fence_np, conv_clip, finite_bits, fwht128_sign,
                            swar_e4m3fn_pack, swar_e4m3fn_unpack)
from selkie.numpy_ref import blocked_matmul, eval_numpy, eval_op, merge_softmax
from selkie.ops import OP_ATTR_SCHEMAS, OpKind
from selkie.regions import Effect, RegionOpSpec, RegionSpec, View, verify_siblings
from selkie.verifier import verify_static_isolation, verify_model_spec


def test_schedule_contract():
    sched = Schedule()
    assert len(vars(sched)) == 20 and Schedule(**vars(sched)) == sched
    with pytest.raises(FrozenInstanceError):
        sched.tile_k = 0


def test_target_graph_and_counter_plan():
    assert set(OpKind) == OP_ATTR_SCHEMAS.keys() and len(OpKind) == 24
    assert [op.name for op in OpKind] == [
        "EmbeddingLookup", "RMSNorm", "Linear", "PositionalEncode", "CausalConv",
        "KVQuantCommit", "GQAAttention", "CrossBlockMix", "GatedLowRankMix",
        "TopKRouter", "GroupedMoE", "ElementwiseAct", "RowReduce", "RecurrentCell",
        "ShortlistGather", "StochasticSelect", "TreeVerifyCommit", "DeferredCarrier",
        "JoinReduce", "RegionEpoch",
        "GatedDeltaNet", "SparseIndexerAttention", "HyperConnection", "CustomOp",
    ]
    model = stencil_block(shared=True, mixed=True)
    verify_model_spec(model)
    assert hash(model) == hash(stencil_block(shared=True, mixed=True))
    assert len(model.visits) == 4 and len({v.shared_pack_id for v in model.visits}) == 3
    assert all(v.visit_pack_id is None for v in model.visits)
    assert Counter(dict(op.attrs)["window"] for op in model.ops if op.op is OpKind.GQAAttention) == {1024: 4}
    assert Counter(dict(op.attrs)["codec"] for op in model.ops if op.op is OpKind.GroupedMoE) == {
        "nvfp4": 3, "mxfp8": 1}
    histories = {s.name for s in model.state_slots if s.kind == "conv_hist"}
    assert len(histories) == 4 * 4
    assert all(len(histories.intersection(v.state_reads)) == 4 for v in model.visits)
    split = Schedule(split_k=4, sync_mode="ltw_slab")
    choices = tuple(split if op.op is OpKind.Linear and len(op.outputs) == 6 else Schedule()
                    for op in model.ops)
    plan = lower(model, choices=choices)
    assert [s.slots for s in plan.counters] == [14] * 4
    assert verify_plan(plan) == verify_static_isolation(model)
    with pytest.raises(VerificationError):
        verify_plan(replace(plan, counters=plan.counters[1:]))


def test_draft_state_and_proof():
    model = shortlist_decoder()
    assert type(model.contract) is DraftKLNeutral
    assert [dict(op.attrs)["window"] for op in model.ops if op.op is OpKind.GQAAttention] == [1024, 0]
    shortlist, = (dict(op.attrs) for op in model.ops if op.op is OpKind.ShortlistGather)
    assert (shortlist["static_n"], shortlist["ring_n"]) == (32768, 2048)
    slots = {s.kind: s for s in model.state_slots}
    assert slots["cursor"].shape == (1, 1) and slots["ring_fifo"].shape == (1, 2048)
    plan = lower(model)
    proof = verify_static_isolation(model, plan)
    assert proof.ephemeral_only and proof.readonly_weights and proof.complete_wipe_plan
    assert proof.passive_ops_only and proof.zero_persistent_handles and proof.causal_active_m_closed
    assert proof.round_temp_bytes == 256 * 4
    assert proof.episode_slot_bytes == sum(s.nbytes for s in model.state_slots if s.lifetime == "episode")
    assert proof.wipe_manifest == tuple((s.name, 0, s.nbytes) for s in model.state_slots if s.lifetime == "episode")
    for change in (dict(wipe_manifest=plan.wipe_manifest[:-1]), dict(persistent_handles=(object(),)),
                   dict(windows=plan.windows[::-1]),
                   dict(wipe_manifest=(("gru", 0, 1), *plan.wipe_manifest))):
        with pytest.raises(VerificationError):
            verify_static_isolation(model, replace(plan, **change))


def test_reject_non_passive_graphs():
    s = shortlist_decoder()
    p, *packs = s.weight_packs
    w, *weights = p.weights
    first, *rest = s.state_slots
    visit = s.visits[0]
    op, = s.pre_ops
    for change in (dict(op="external_call"), dict(attrs=(*op.attrs, ("unknown", 1))),
                   dict(inputs=("not_defined",)), dict(state_writes=(first.name,)),
                   dict(outputs=(replace(op.outputs[0], name="gru"),))):
        with pytest.raises(VerificationError):
            verify_static_isolation(replace(s, pre_ops=(replace(op, **change),)))
    for change in (dict(state_slots=(replace(first, lifetime="persistent"), *rest)),
                   dict(state_slots=(replace(first, alias_group=w.name), *rest)),
                   dict(state_slots=(replace(first, alias_group="gru"), *rest)),
                   dict(weight_packs=(replace(p, weights=(replace(w, read_only=False), *weights)), *packs)),
                   dict(visits=(visit, *s.visits)), dict(contract=CanonicalTarget(ancestor_only=False))):
        with pytest.raises(VerificationError):
            verify_static_isolation(replace(s, **change))
    commit = s.post_ops[-1]
    with pytest.raises(VerificationError):
        verify_model_spec(replace(s, post_ops=(*s.post_ops[:-1], replace(commit, inputs=commit.inputs[:3]))))


def test_counter_round():
    allocator = CounterAllocator()
    spans = allocator.allocate((11892, 396, 135, 1))
    assert spans == (CounterReservation(0, 0, 11892), CounterReservation(0, 11892 * 32, 396),
                     CounterReservation(1, 0, 135), CounterReservation(1, 135 * 32, 1))
    assert spans[1].end_word == 393216
    assert allocator.allocate((1,)) == (CounterReservation(0, 0, 1),)
    with pytest.raises(VerificationError):
        verify_reservations((spans[0], spans[0]))
    with pytest.raises(VerificationError):
        CounterReservation(0, 1, 1)
    for s in (2, 3, 4, 6):
        counts = paired_qkv_arrivals(s)
        assert len(counts) == 135 and Counter(counts) == {2*s: 40, s: 55, 0: 40}
        assert counts[103:105] == counts[119:121] == (2*s, 0)
        verify_paired_qkv(counts, s)
        with pytest.raises(VerificationError):
            verify_paired_qkv(counts[::-1], s)


def test_carrier_coverage_policy_and_costs():
    edge = DeferredCarrier(3072, 4, 8, tuple(SliceDep(i, i + 256) for i in range(0, 3072, 256)))
    pair = specialize_carrier_pair(edge, n_pan=36)
    assert pair.producer_outputs == pair.consumer_inputs
    assert pair.consumer_inputs[1].shape == (4, 8)
    assert all(r.partials == tuple(range(8)) for r in pair.reads)
    for slices in ((SliceDep(0, 128),), (SliceDep(0, 3072, (0,)),),
                   (SliceDep(0, 32), SliceDep(32, 3072)), (SliceDep(0, 256), SliceDep(128, 3072))):
        with pytest.raises(VerificationError):
            replace(edge, slices=slices)
    with pytest.raises(VerificationError):
        replace(edge, crosses_bf16_fence=True)
    with pytest.raises(VerificationError):
        replace(edge, rot128=False, slices=(SliceDep(0, 7), SliceDep(7, 3072)))
    ordered = DeferredReduction("sum", "sum_sq", ("x",), 1, OrderPolicy.ORDERED)
    with pytest.raises(VerificationError):
        replace(ordered, reassociate=True)
    with pytest.raises(VerificationError):
        replace(ordered, order=OrderPolicy.BOUNDED)
    replace(ordered, order=OrderPolicy.BOUNDED, reassociate=True, bounded_opt_in=True, certificate="validated")
    for knobs in (dict(n_pan=129), dict(n_pan=36, consumer_planes=2),
                  dict(n_pan=36, costs=CarrierCosts(80, 10, 6, 1, 1))):
        with pytest.raises(VerificationError):
            specialize_carrier_pair(edge, **knobs)
    with pytest.raises(VerificationError):
        specialize_carrier_pair(replace(edge, partial_width=33), n_pan=36)
    q, sx = fold_peaks(np.ones((3, 4)), np.array([[0, 0x7f800000], [0x7fc00001, 0], [0, 0x3f800000]], "u4"))
    assert not q[:2].any() and np.isinf(sx[:2]).all() and (q[2] == 127).all()


def _launch():
    x = TensorSpec("x", "float32", (8,))
    y = replace(x, name="y")
    spec = KernelSpec("copy", None, (x,), (y,))
    k = kernel_recipe(spec, Schedule(), grid=(1, 1, 1), sram={}, body=())
    return CheckedPlan(k, (128, 1, 1), (128, 1, 1), (x,), (y,), {}, (),
                       StructuralCertificate(k.contract, ()))


def test_region_races_and_epoch_order():
    plan = _launch()
    def launch(name, src, dst, deps=(), cost=0):
        return RegionOpSpec(name, (("x", View(src, 0, 32)), ("y", View(dst, 0, 32))), deps, cost)
    a = launch("a", "input", "shared")
    for hazard in (launch("b", "shared", "out"), launch("b", "other", "input"),
                   launch("b", "other", "shared")):
        with pytest.raises(VerificationError):
            lower_region(RegionSpec((a, hazard)), (plan, plan))
    region = RegionSpec((a, launch("b", "input", "other", cost=5), launch("c", "shared", "out", ("a",))))
    checked = lower_region(region, (plan,) * 3)
    assert checked.epochs == (("b", "a"), ("c",)) and checked.barriers == (("shared",),)
    atomic = Effect(View("counter", 0, 4, 4, 128, "slab"), AccessMode.ATOMIC_ADD)
    read = Effect(View("alias", 4, 4, 4, 128, "slab"), AccessMode.READ)
    verify_siblings(((atomic,), (read,)))
    with pytest.raises(VerificationError):
        verify_siblings(((atomic,), (replace(read, view=replace(read.view, offset=3)),)))


def test_portable_numeric():
    x = np.eye(128, dtype="f4")
    y = fwht128_sign(x)
    np.testing.assert_allclose(y @ y.T, x, atol=1e-5)
    with pytest.raises(ValueError):
        fwht128_sign(x[:, :-1])
    a = np.array([0x3f808000, 0x3f818000, 0x7f800001, 0xff800000], "u4").view("f4")
    np.testing.assert_array_equal(finite_bits(a), [True, True, False, False])
    np.testing.assert_array_equal(bf16_fence_np(a).view("u4"), [0x3f800000, 0x3f820000, 0x7fc00000, 0xff800000])
    np.testing.assert_allclose(conv_clip(np.array([[3., 4.]]), 2.5), [[1.5, 2]], atol=5e-3)


def test_all_fp8_codes_and_midpoints():
    codes = np.arange(256, dtype="u1")
    mag = (codes & 127).astype(int)
    expected = np.where(mag < 8, mag / 512, (1 + (mag % 8) / 8) * 2.**(mag // 8 - 7))
    expected[mag == 127] = np.nan
    expected[128:] *= -1
    values = swar_e4m3fn_unpack(codes)
    np.testing.assert_array_equal(values, expected)
    assert np.signbit(values[128]) and not np.signbit(values[0])
    np.testing.assert_array_equal(swar_e4m3fn_pack(values), codes)
    mids = (values[:126] + values[1:127]) / 2
    even = codes[:126] + codes[:126] % 2
    np.testing.assert_array_equal(swar_e4m3fn_pack(mids), even)
    np.testing.assert_array_equal(swar_e4m3fn_pack(-mids), even | 128)
    np.testing.assert_array_equal(swar_e4m3fn_pack([np.inf, -np.inf, 449, -449]), [126, 254, 126, 254])


def test_reference_tiles_and_masked_softmax():
    a = np.full((2, 2304), -128, np.int8)
    assert (blocked_matmul(a, a.T, tile_k=256) == 2304 * 128**2).all()
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(2, 517)), rng.normal(size=(517, 3))
    np.testing.assert_allclose(blocked_matmul(a, b), a @ b, atol=1e-4)
    with np.errstate(invalid="raise"):
        m, l, y = merge_softmax((-np.inf, 0., [np.nan]), (1., 1., [4.]))
    assert (m, l, y.item()) == (1., 1., 4.)


def test_reference_graph_and_streaming_pack():
    out = TensorSpec("y", "f32", (1, 65))
    op = OpNode("linear", OpKind.Linear, ("x",), (out,), ("w",), attrs=(
        ("bias", False), ("codec", "w8a8"), ("rot128", False), ("segments", (65,)), ("softcap", 0.)))
    pack = WeightPack(0, "head_embed", (WeightSpec("w", (65, 32), "w8a8"),))
    spec = ModelSpec("tiny", 65, 32, 1, 32, 1, (pack,), (), (), (), (op,))
    w = np.ones((65, 32), np.int8)
    weights = {"w": (w, np.ones(65, "f4"))}
    result = eval_numpy(spec, weights, {"x": np.ones((1, 32), "f4")}, {})
    np.testing.assert_allclose(result["y"], 32, atol=1e-5)
    class Arena(dict):
        sealed = False

        def put(self, key, shard):
            self[key] = shard

        def seal(self):
            self.sealed = True

    arena = Arena()
    repack_weights(spec, weights, None, arena)
    assert arena.sealed and arena["w"][0].shape == (2, 32, 64)
    assert not col_panel64(w)[1, :, 1:].any()
    with pytest.raises(VerificationError):
        repack_weights(spec, {"w": (w, np.ones(64, "f4"))}, None, Arena())


def test_reference_tree_ignores_sibling_and_inactive_rows():
    op = OpNode("attention", OpKind.GQAAttention,
                ("q", "k", "v", "position", "ancestors", "active_M"), (TensorSpec("y", "f32", (1, 4, 1)),),
                attrs=(("H", 1), ("KV", 1), ("HD", 1), ("window", 0), ("tree", True), ("kv_codec", "bf16")))
    inputs = dict(q=np.zeros((1, 4, 1)), k=np.zeros((1, 4, 1)),
                  v=np.array([[[1.], [np.nan], [3.], [np.nan]]]), position=0,
                  ancestors=np.array([-1, 0, 0, 99]), active_M=3)
    y = eval_op(op, inputs)["y"]
    np.testing.assert_allclose(y[0, [0, 2, 3], 0], [1., 2., 0.], atol=1e-5)


def test_rmsnorm_active_m_isolation_and_dim_validation():
    # Finding 1: dim crossing row boundary or 2D (B, M) without feature axis must be rejected.
    bad_out = TensorSpec("y", "f32", (1, 2, 1))
    bad_op = OpNode("norm", OpKind.RMSNorm, ("x",), (bad_out,), (),
                    attrs=(("defer_peak", False), ("dim", 2), ("eps", 1e-6),
                           ("per_head", False), ("rot128", False)))
    bad_spec = ModelSpec("bad_norm", 16, 1, 1, 8, 2, (), (), (), (), (bad_op,))
    with pytest.raises(VerificationError):
        verify_static_isolation(bad_spec)
    with pytest.raises(ValueError):
        eval_op(bad_op, {"x": np.array([[[1.0], [10.0]]], dtype=np.float32)})
    bad_2d_op = OpNode("norm2d", OpKind.RMSNorm, ("tokens",), (TensorSpec("y", "f32", (1, 2)),), (),
                       attrs=(("defer_peak", False), ("dim", 2), ("eps", 1e-6),
                              ("per_head", False), ("rot128", False)))
    bad_2d_spec = ModelSpec("bad_norm_2d", 16, 2, 1, 8, 2, (), (), (), (), (bad_2d_op,))
    with pytest.raises(VerificationError):
        verify_static_isolation(bad_2d_spec)

    # Valid RMSNorm with active_M=1 must be invariant to inactive row value or NaN.
    good_out = TensorSpec("y", "f32", (1, 2, 4))
    good_op = OpNode("norm", OpKind.RMSNorm, ("x",), (good_out,), (),
                     attrs=(("defer_peak", False), ("dim", 4), ("eps", 1e-6),
                            ("per_head", False), ("rot128", False)))
    good_spec = ModelSpec("good_norm", 16, 4, 1, 8, 2, (), (), (), (), (good_op,))
    verify_static_isolation(good_spec)
    x_a = np.array([[[1., 2., 3., 4.], [1., 1., 1., 1.]]], dtype=np.float32)
    x_b = np.array([[[1., 2., 3., 4.], [np.nan, 10., -10., np.inf]]], dtype=np.float32)
    ya = eval_numpy(good_spec, {}, {"x": x_a, "active_M": np.array([1], np.int32)}, {})["y"]
    yb = eval_numpy(good_spec, {}, {"x": x_b, "active_M": np.array([1], np.int32)}, {})["y"]
    np.testing.assert_array_equal(ya, yb)
    assert np.isfinite(yb).all() and (yb[0, 1] == 0).all()


def test_reject_attached_handles_in_descriptors():
    # Finding 2: attaching arrays via vars(...) or subclass __slots__ must fail proof.
    from dataclasses import dataclass
    from selkie.lower.physical_ir import PhysicalPlan
    model = shortlist_decoder()
    plan = lower(model)
    poisoned_tensor = TensorSpec("y", "f32", (1, 2, 4))
    vars(poisoned_tensor)["bound_array"] = np.zeros(4, dtype=np.float32)
    op = OpNode("norm", OpKind.RMSNorm, ("x",), (poisoned_tensor,), (),
                attrs=(("defer_peak", False), ("dim", 4), ("eps", 1e-6),
                       ("per_head", False), ("rot128", False)))
    spec = ModelSpec("poisoned", 16, 4, 1, 8, 2, (), (), (), (), (op,))
    with pytest.raises(VerificationError):
        verify_static_isolation(spec)
    poisoned_sched = Schedule()
    vars(poisoned_sched)["bound_array"] = np.zeros(4, dtype=np.float32)
    with pytest.raises(VerificationError):
        verify_static_isolation(model, replace(plan, choices=(poisoned_sched, *plan.choices[1:])))

    @dataclass(frozen=True, slots=True)
    class SneakyPlan(PhysicalPlan):
        pass

    class SlottedSubclass(PhysicalPlan):
        __slots__ = ("bound_array",)
        def __init__(self, base, arr):
            for f in ("model", "choices", "windows", "counters", "wipe_manifest", "persistent_handles"):
                object.__setattr__(self, f, getattr(base, f))
            object.__setattr__(self, "bound_array", arr)

    with pytest.raises(VerificationError):
        verify_static_isolation(model, SlottedSubclass(plan, np.zeros(4, np.float32)))
    with pytest.raises(VerificationError):
        verify_static_isolation(model, SneakyPlan(plan.model, plan.choices, plan.windows,
                                                plan.counters, plan.wipe_manifest, plan.persistent_handles))


def test_malformed_commit_output_does_not_mutate_state():
    # Finding 5: malformed or zero-output commit rejected statically and atomic at runtime.
    from selkie.ir import StateSlot
    slot = StateSlot("hist", (1, 3), "i32", "token_hist", "episode", "append")
    base_inputs = {
        "x": np.array([[2, 5]], np.int32),
        "tokens": np.array([[1, 2]], np.int32),
        "ancestors": np.array([[-1, 0]], np.int32),
        "active_M": np.array([1], np.int32),
        "position": np.array([0], np.int32),
    }
    for outputs in ((TensorSpec("committed", "i32", (1, 99)),), ()):
        bad_commit = OpNode("commit", OpKind.TreeVerifyCommit,
                            ("x", "tokens", "ancestors", "active_M", "position", "tokens"),
                            outputs, state_writes=("hist",),
                            attrs=(("coupled", False), ("max_M", 2)))
        spec = ModelSpec("bad_commit", 16, 4, 1, 8, 2, (), (slot,), (), (), (bad_commit,))
        with pytest.raises(VerificationError, match="TreeVerifyCommit"):
            verify_model_spec(spec)
        hist = np.zeros((1, 3), dtype=np.int32)
        with pytest.raises(ValueError):
            eval_op(bad_commit, base_inputs, state={"hist": hist}, slots={"hist": slot})
        np.testing.assert_array_equal(hist, np.zeros((1, 3), dtype=np.int32))
