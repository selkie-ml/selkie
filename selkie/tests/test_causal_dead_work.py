"""Logical workload receipts. No models, weights or device SDKs are loaded."""
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block, mixing_block, routed_block

from selkie import models
from selkie.autodiff import build_training_graph
from selkie.dsl import AxisDemand, ObservableContract, SegmentDemand, WorkWindow
from selkie.ir import ModelSpec, OpNode, TensorSpec, WeightPack, WeightSpec
from selkie.lower.causal_slice import _transfer, specialize_causal_slice, specialize_training_causal_slice
from selkie.lower.checkpointing import prune_dead_checkpoint_saves, solve_remat
from selkie.model_sim import price_causal_slice
from selkie.ops import OpKind as K, normalize_op_attrs

BUILDERS = (models.qwen4_35b_a3b, models.qwen4_mtp,
            models.qwen3_30b_a3b, models.llama3_8b)

# Stage 2 all-row logical schedules, in the same order as BUILDERS.
PREFILL_SAVED = {
    2048: (2_376_246_161_408, 2_376_246_161_408,
           1_532_554_641_408, 3_043_644_932_096),
    4096: (4_789_672_275_968, 4_789_672_275_968,
           3_134_560_665_600, 6_157_479_444_480),
}


def observations(n, mode="prefill_for_decode", **options):
    return ObservableContract(mode, n, finite_scope="declared", **options)


@cache
def examples():
    cases = {}
    for build in (*BUILDERS, stencil_block, mixing_block, routed_block, models.shortlist_decoder):
        spec = build()
        for op in spec.ops:
            cases.setdefault(op.op, (op, normalize_op_attrs(op.op, op.attrs, spec.schema_version)))
    for kind in (K.CustomOp, K.JoinReduce, K.DeferredCarrier, K.RegionEpoch):
        op = OpNode("fence", kind, ("x",), (TensorSpec("y", "f32", (1, 8, 1)),))
        cases[kind] = (op, {"disjoint_effects": True})
    assert len(cases) == len(K) == 24
    return cases


def _expected_inputs(op, attrs, outputs, pending, n):
    """Enumerate coordinates independently of the solver's bit operations."""
    kind = op.op
    live = set().union(*outputs)
    all_rows = set(range(n)) if live else set()
    count = len(op.inputs)

    def history(queries, width=n):
        return {k for q in queries for k in range(max(0, q + 1 - width), q + 1)}

    if kind in (K.Linear, K.RMSNorm, K.RowReduce, K.PositionalEncode, K.CrossBlockMix,
                K.GatedLowRankMix, K.TopKRouter, K.GroupedMoE, K.ElementwiseAct,
                K.ShortlistGather, K.StochasticSelect, K.HyperConnection):
        return [live] * count
    if kind in (K.CustomOp, K.JoinReduce, K.DeferredCarrier, K.RegionEpoch):
        return [all_rows] * count
    if kind is K.EmbeddingLookup:
        return [live if len(op.weights) == 1 else history(live)]
    if kind in (K.GatedDeltaNet, K.RecurrentCell):
        return [history(live)] * count
    if kind is K.CausalConv:
        return [history(live, attrs["taps"])] + [live] * (count - 1)
    if kind is K.KVQuantCommit:
        return [*outputs, live, live, live]
    if kind is K.GQAAttention:
        kv = history(live, attrs["window"])
        return [live, kv, kv] + [live] * (count - 3)
    if kind is K.SparseIndexerAttention:
        query, keys, values, blocks, raw = outputs
        prefix = history(query)
        return [query, keys | prefix, values | prefix, query,
                raw | prefix | history(blocks, attrs["block_size"]), live, live, live]
    if kind is K.TreeVerifyCommit:
        return [live] + [live.union(*pending)] * 4 + pending
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", list(K))
def test_transfer(kind):
    op, attrs = examples()[kind]
    c = observations(16)
    if kind is K.GQAAttention:
        attrs = dict(attrs, window=4)

    def words(sets):
        return tuple(sum(1 << row for row in rows) for rows in sets)

    # Demand each output alone, then combine distinct non-contiguous rows.
    sets = [{2 + i, 11 + i % 4} for i in range(len(op.outputs))]
    for target in range(-1, len(sets) + 1):
        outputs = [s if target in (i, len(sets)) else set() for i, s in enumerate(sets)]
        pending = []
        if kind is K.TreeVerifyCommit:
            pending = [{i % 10} if target >= 0 and i % 3 else set()
                       for i in range(len(op.inputs) - 5)]
        expected = _expected_inputs(op, attrs, outputs, pending, c.n)
        assert len(expected) == len(op.inputs)
        assert _transfer(op, attrs, words(outputs), c, words(pending)) == words(expected)


def test_lattice_and_absolute_ring():
    kv = SegmentDemand("kv", 255)
    query = SegmentDemand("query", 128)
    assert AxisDemand((kv,)).join(AxisDemand((query,))) == AxisDemand((kv, query))
    top = AxisDemand((kv, SegmentDemand("query", 255)))
    assert AxisDemand((kv,)).meet(AxisDemand((query,))) == AxisDemand()
    assert AxisDemand((kv,)).widen(AxisDemand((query,)), top, 3) == top
    assert WorkWindow("commit", 7, 8, 128, 100).ring_index(7, 16) == 11


@pytest.mark.parametrize("widths", [(65,), (65, 65), (64, 65)])
def test_projection_dispatch_cost(widths):
    from selkie.backends.metal4.causal_slice_lower import lower_metal4_causal_slice

    weights = tuple(WeightSpec(f"w{i}", (w, 32), "w8a8") for i, w in enumerate(widths))
    weights += (WeightSpec("bias", (sum(widths),), "f32"),)
    outputs = tuple(TensorSpec(f"y{i}", "f32", (1, 8, w)) for i, w in enumerate(widths))
    op = OpNode("linear", K.Linear, ("x",), outputs, tuple(w.name for w in weights), attrs=(
        ("bias", True), ("codec", "w8a8"), ("rot128", False), ("segments", widths), ("softcap", 0.)))
    spec = ModelSpec("projection", 256, 32, 1, 8, 8, (WeightPack(0, "head_embed", weights),),
                     (), (), (), (op,))
    # Two 65-column matrices each need two code panels, even if adjacent.
    # Only aligned boundaries may use asymmetric masks.
    masks = (129, 255) if widths[0] == 64 else (129,) * len(widths)
    c = observations(8, "single_shot_eval_no_kv", last=0,
                     values=tuple((out.name, m) for out, m in zip(outputs, masks, strict=True)))
    for mode in ("channel_first", "row_first"):
        plan = specialize_causal_slice(spec, c, split_mode=mode)
        dispatches = lower_metal4_causal_slice(plan).dispatches
        cost = price_causal_slice(spec, plan)
        scans = streamed = 0
        offset = 0
        for index, width in enumerate(widths):
            size = (64 if width == 64 else 128) * 32 + width * (4 + 4)
            covered = [d for d in dispatches if d.col_off <= offset < d.col_off + d.col_w]
            expected = 1 if mode == "channel_first" else 3
            assert len(covered) == (expected if offset == 64 else 2)
            for d in covered:
                assert (d.matrix_index, d.col_off, d.col_w) == (index, offset, width)
                assert d.panel_ranges(32) == ((0, size - width * 8), (0, width * 4))
            scans += len(covered) * size
            streamed += sum(d.grid[1] for d in covered) * size
            offset += width
        assert getattr(cost, mode + "_scan_bytes") == scans
        assert cost.weight_row_stream_bytes == streamed


def test_projection_adjacent_row_dispatch_cost():
    from selkie.algebra.fidelity import CausalSliceWitness
    from selkie.backends.metal4.causal_slice_lower import _projection_case
    from selkie.verifier import certify_causal_slice

    dense, tail = _projection_case()
    spec = dense.physical.model
    contract = replace(tail.contract, values=(("y", 0xff),))
    plan = specialize_causal_slice(spec, contract, split_mode="row_first")
    panel, = plan.rectangles
    parts = (replace(panel, mask=0x0f), replace(panel, mask=0xf0))
    split = certify_causal_slice(spec, replace(plan, rectangles=parts, witness=CausalSliceWitness()))
    before = price_causal_slice(spec, plan)
    after = price_causal_slice(spec, split)
    assert before.row_first_scan_bytes == 16_400 * 512 * 4
    assert after.row_first_scan_bytes == 2 * before.row_first_scan_bytes
    assert after.unfused_transfer_bytes - before.unfused_transfer_bytes == before.row_first_scan_bytes
    assert after.channel_first_scan_bytes == before.channel_first_scan_bytes
    assert after.weight_row_stream_bytes == before.weight_row_stream_bytes


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("n", (2048, 4096))
def test_real_graphs(build, n):
    spec = build(max_len=n + 1)
    c = observations(n)
    plan = specialize_causal_slice(spec, c)
    price = price_causal_slice(spec, plan)
    assert price.kv_bytes > 0 and 0 < price.scratch_peak_bytes <= price.scratch_pool_bytes
    assert price.channel_first_scan_bytes <= price.row_first_scan_bytes
    assert price.active_flops > 0 and price.flops_saved == PREFILL_SAVED[n][BUILDERS.index(build)]
    once = specialize_causal_slice(spec, observations(n, "single_shot_eval_no_kv"))
    shot = price_causal_slice(spec, once)
    assert not (shot.kv_bytes or shot.conv_bytes or shot.other_state_bytes)
    assert not any(dict(once.certificate.commits).values())
    assert shot.flops_saved >= price.flops_saved
    print(build.__name__, n, price.dense_flops, price.flops_saved, shot.flops_saved,
          price.channel_first_scan_bytes, price.row_first_scan_bytes, price.unfused_transfer_bytes)
    strict = specialize_causal_slice(spec, replace(c, finite_scope="all"))
    assert price_causal_slice(spec, strict).flops_saved == 0


@pytest.mark.parametrize("build", BUILDERS)
def test_shared_prefix(build):
    spec = build(max_len=2112, max_batch=16)
    c = observations(1, "decode_step", prefix=1960, prefix_ro=True, streams=16, compact=True)
    plan = specialize_causal_slice(spec, c)
    assert plan.history
    for h in plan.history:
        assert h.private_length <= 152
        assert h.locate(0, 1959) == h.locate(15, 1959)
        assert h.locate(0, 1960, True) != h.locate(15, 1960, True)
        with pytest.raises(ValueError):
            h.locate(0, 1959, True)
    cost = price_causal_slice(spec, plan)
    full = price_causal_slice(spec, specialize_causal_slice(spec, replace(c, compact=False)))
    assert 0 < cost.kv_bytes < full.kv_bytes
    print(build.__name__, "private KV bytes saved", full.kv_bytes - cost.kv_bytes)


def test_native_tail():
    spec = stencil_block(max_len=2049, vocab=512)
    c = observations(2048)
    plan = specialize_causal_slice(spec, c)
    work = dict(plan.certificate.effects)
    for op in spec.visits[-1].ops:
        if op.op is K.GQAAttention:
            assert work[op.op_id] == c.tail(7)
        if op.op is K.GroupedMoE:
            assert work[op.op_id] == c.tail(4)
    assert work[spec.visits[-1].ops[-1].op_id] == c.tail(1)
    proj = next(o for o in spec.visits[-1].ops if len(o.outputs) == 6)
    panels = [(p.col_off, p.col_w, p.mask) for p in plan.rectangles if p.op_id == proj.op_id]
    assert sorted(panels) == [(0, 256, c.tail(7)), (256, 256, c.all), (512, 290, c.tail(7))]
    cost = price_causal_slice(spec, plan)
    assert cost.native_visit_ops_saved == 2_527_035_904
    assert cost.flops_saved == 2_828_861_952
    other = specialize_causal_slice(spec, c, split_mode="row_first")
    assert other.rectangles != plan.rectangles
    assert cost.row_first_scan_bytes - cost.channel_first_scan_bytes == 256 * (128 + 4)
    assert price_causal_slice(spec, other).unfused_transfer_bytes > cost.unfused_transfer_bytes


def test_single_shot_exports():
    spec = mixing_block()
    x = next(o.inputs[0] for o in spec.post_ops if o.op is K.RecurrentCell)
    c = observations(64, "single_shot_eval_no_kv", last=0, values=((x, 1 << 63),))
    work = dict(specialize_causal_slice(spec, c).certificate.effects)
    assert all(not work[o.op_id] for o in spec.post_ops if o.op is K.RecurrentCell)
    assert dict(specialize_causal_slice(spec, c).certificate.rows)[x] == 1 << 63
    spec = models.training_decoder()
    c = replace(c, last=1, values=())
    standard = specialize_causal_slice(spec, c)
    local = specialize_causal_slice(spec, replace(c, local_scan=True))
    assert price_causal_slice(spec, local).active_flops == price_causal_slice(spec, standard).active_flops


@pytest.mark.parametrize("mode", ("full", "readout", "eval"))
def test_joint_tape(mode):
    spec = models.training_decoder(max_batch=16)
    graph = build_training_graph(spec, batch_size=16, seq_len=2048)
    head = graph.forward_ops[-1]
    c = observations(2048, "eval_loss_only" if mode == "eval" else "train_fwd_bwd",
                     labels=((1 << 1024) - 1) << 1024, streams=16,
                     trainable=head.weights[:2] if mode == "readout" else None)
    plan = specialize_training_causal_slice(spec, c)
    cert = plan.certificate
    cost = price_causal_slice(spec, plan)
    assert cost.training_flops_saved == {
        "full": 549_755_813_888, "readout": 2_078_915_166_208, "eval": 2_353_793_073_152,
    }[mode]
    if mode == "eval":
        assert not cert.saved and not cert.live_vjp
    else:
        assert dict(cert.saved)[head.inputs[0]] == c.active
        assert (len(cert.live_vjp) == 1) == (mode == "readout")
    for policy in ("none", "per_layer"):
        remat = solve_remat(graph, "m5_ultra_80c", policy=policy)
        with pytest.raises(ValueError, match="different tape"):
            prune_dead_checkpoint_saves(replace(remat, graph_fingerprint=""), plan)
        reduced = prune_dead_checkpoint_saves(remat, plan)
        assert set(reduced.checkpoint_tensors) <= set(remat.checkpoint_tensors)
        assert set(reduced.recompute_op_ids) <= set(remat.recompute_op_ids)
        if mode == "eval":
            assert not reduced.checkpoint_tensors and not reduced.recompute_op_ids


def _poison_oracle(spec, n, rows):
    """Small FP64 dependency oracle on the actual tiny graph, with fixed row order.

    FP64 logical weights and activations replace all codecs. Each row uses
    the original feature dimensions, tap indices and ordered route reductions.
    Never consult the compiler's input masks. Unwritten positions remain NaN.
    """
    from selkie.verifier import derive_commit_bindings

    rng = np.random.default_rng(798)
    weights = {w.name: rng.normal(0, .04, w.shape) for p in spec.weight_packs for w in p.weights}

    def dot(w, x):
        return np.einsum("oi,i->o", w, x)

    def softmax(x):
        ex = np.exp(x - x.max(-1, keepdims=True))
        return ex / ex.sum(-1, keepdims=True)

    def evaluate(kind, xs, ws, a, t, j):
        if kind is K.EmbeddingLookup:
            return ws[0][t]
        x = xs[0][t]
        if kind is K.CrossBlockMix:
            sources = np.stack([v[t] for v in xs])
            return (sources * softmax(dot(sources, ws[0]))[:, None]).sum(0)
        if kind is K.GatedLowRankMix:
            gate = np.tanh(dot(ws[1], dot(ws[0], x)))
            return x + gate * (xs[1][t] - x)
        if kind is K.RMSNorm:
            return ws[0] * x / np.sqrt(np.mean(x*x) + a["eps"])
        if kind is K.Linear:
            offset = sum(a["segments"][:j])
            y = dot(ws[0][offset:offset + a["segments"][j]], x)
            cap = a["softcap"]
            return cap * np.tanh(y / cap) if cap else y
        if kind is K.CausalConv:
            taps = a["taps"]
            acc = sum(ws[0][i] * xs[0][t-i] for i in range(min(t+1, taps)))
            return (acc + ws[1] + x) / np.sqrt(taps + 1)
        if kind is K.PositionalEncode:
            return np.einsum("hi,oi->ho", x.reshape(-1, 16), ws[0]).ravel()
        if kind is K.KVQuantCommit:
            return xs[j][t]
        if kind is K.GQAAttention:
            lo = max(0, t + 1 - (a["window"] or n))
            q = x.reshape(a["H"], a["HD"])
            scores = np.einsum("hd,kd->hk", q, xs[1][lo:t+1]) / np.sqrt(a["HD"])
            scores += xs[3][t].reshape(len(q), -1)[:, :scores.shape[1]][:, ::-1]
            probs = softmax(np.column_stack((scores, xs[4][t])))[:, :-1]
            return np.einsum("hk,kd->hd", probs, xs[2][lo:t+1]).ravel() / (1 + np.exp(-xs[5][t]))
        if kind is K.ElementwiseAct:
            return x + xs[1][t]
        if kind is K.TopKRouter:
            scores = 1 / (1 + np.exp(-dot(ws[0], x)))
            ids = np.argsort(-(scores + ws[1]), kind="stable")[:a["K"]]
            return ids if not j else scores[ids] * a["scale"] / (scores[ids].sum() + 1e-20)
        if kind is K.GroupedMoE:
            y = np.zeros_like(x)
            for expert, prob in zip(xs[1][t], xs[2][t], strict=True):
                gate, up = np.split(dot(ws[0][int(expert)], x), 2)
                gate = np.minimum(gate, a["gate_cap"])
                active = gate / (1 + np.exp(-gate)) * np.clip(up, -a["up_cap"], a["up_cap"])
                y += prob * dot(ws[1][int(expert)], active)
            return y
        raise AssertionError(kind)

    values = {}
    for op in spec.ops:
        if op.op in (K.StochasticSelect, K.TreeVerifyCommit):
            continue
        xs = [values[x] for x in op.inputs if x in values]
        ws = [weights[w] for w in op.weights]
        for j, tensor in enumerate(op.outputs):
            y = np.full((n, tensor.shape[-1]), np.nan, dtype=np.float64)
            for t in range(n):
                if rows[tensor.name] >> t & 1:
                    y[t] = evaluate(op.op, xs, ws, dict(op.attrs), t, j)
                    assert np.isfinite(y[t]).all()
            values[tensor.name] = y
    history = {}
    slots = {s.name: s for s in spec.state_slots}
    for b in derive_commit_bindings(spec):
        s = slots[b.slot]
        count = s.shape[1] if s.kind == "conv_hist" else n
        for x in b.values:
            payload = values[x][-count:]
            assert np.isfinite(payload).all()
            history[b.slot, x] = payload.tobytes()
    return values, history


def test_nan_poisoned_tiny_graph():
    spec = stencil_block()
    c = observations(23)
    masks = dict(specialize_causal_slice(spec, c).certificate.rows)
    dense, expected = _poison_oracle(spec, c.n, dict.fromkeys(masks, c.all))
    sliced, actual = _poison_oracle(spec, c.n, masks)
    assert expected == actual and actual
    assert any(np.isnan(y).any() for y in sliced.values())
    for name, y in sliced.items():
        live = [bool(masks[name] >> i & 1) for i in range(c.n)]
        assert y[live].tobytes() == dense[name][live].tobytes()
        assert np.isnan(y[np.logical_not(live)]).all()


def test_long_work_window_digest():
    from selkie.lower.execution_plan import (
        BarrierKind, BufferSlot, EpochStep, FillNode, StorageClass,
        build_execution_plan, compute_plan_digest,
    )

    def build(mask):
        slots = (BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
                 BufferSlot(1, "out", StorageClass.CTRL_IO, 256))
        w = WorkWindow("fill", 0, 16384, mask, expert_mask=1 << 16383)
        op = FillNode("fill", 1, 0, 256, work_window=w)
        epoch = EpochStep(0, False, BarrierKind.NONE, (), (op,))
        return build_execution_plan(1, slots, (epoch,), (), rcb_slot=0, out_slot=1)

    mask = (1 << 16384) - 1
    plan = build(mask)
    assert plan.plan_digest == compute_plan_digest(plan) == build(mask).plan_digest
    assert plan.plan_digest != build(mask ^ 1).plan_digest


def test_deleted_ranges_partial_overwrite_and_reuse():
    from selkie.lower.execution_plan import BufferEffects, _check_deleted_writes

    def action(start, stop, *, delete=False, read=False):
        access = BufferEffects()
        (access.reads if read else access.writes)[2] = [(start, stop)]
        return delete, access

    prefix = (action(0, 1024, delete=True), action(64, 320), action(320, 576))
    _check_deleted_writes((*prefix, action(64, 576, read=True)))
    for start in (63, 576):
        with pytest.raises(ValueError, match="live read after deleted write"):
            _check_deleted_writes((*prefix, action(start, start + 1, read=True)))
    _check_deleted_writes((*prefix, action(0, 1024), action(0, 1024, read=True)))
    with pytest.raises(ValueError, match="live read after deleted write"):
        _check_deleted_writes((*prefix, action(192, 193, delete=True), action(64, 576, read=True)))


def test_deleted_ranges_high_addresses_and_overflow():
    from selkie.lower.execution_plan import BufferEffects, _check_deleted_writes

    end = 1 << 64
    removed, written, read = BufferEffects(), BufferEffects(), BufferEffects()
    removed.writes[2] = [(end - 100, end)]
    written.writes[2] = [(end - 10, end)]
    read.reads[2] = [(end - 8, end)]
    actions = ((True, removed), (False, written), (False, read))
    _check_deleted_writes(actions)
    read.reads[2] = [(end - 11, end)]
    with pytest.raises(ValueError, match="live read after deleted write"):
        _check_deleted_writes(actions)
    read.reads[2] = [(end - 1, end + 1)]
    with pytest.raises(ValueError, match="address space"):
        _check_deleted_writes(actions)


def test_unordered_staging_index_tracks_appends():
    from selkie.lower.execution_plan import BufferEffects

    prior = BufferEffects()
    for i in reversed(range(64)):
        write = BufferEffects()
        write.writes[3] = [(128 * i, 128 * i + 64)]
        prior.extend(write)
        read = BufferEffects()
        read.reads[3] = [(128 * i + 64, 128 * (i + 1))]
        assert prior.hazards(read) == (set(), set())
        read.reads[3] = [(128 * i + 63, 128 * i + 65)]
        assert read.hazards(prior) == ({3}, set())
