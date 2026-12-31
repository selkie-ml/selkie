"""CPU tests for 2-pass cascade prefix-first NAX attention & Track 17 IR lowering."""
from __future__ import annotations

import ctypes
from dataclasses import fields, replace
import re
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.models.synthetic import sparse_decoder
from selkie import dsl
from selkie.backends.metal4 import cascade_schedule as cascade
from selkie.backends.metal4.cascade_schedule import (
    CASCADE_ALLOWED_SKS,
    CASCADE_DEFAULT_SKS,
    CASCADE_PARTIAL_STRIDE,
    CASCADE_Q_MACROS,
    CASCADE_SK_MAX,
    CASCADE_TG_LIMIT_BYTES,
    cascade_arena_fields,
    cascade_attn_launches,
    cascade_launch_specs,
    cascade_partial_bytes,
    cascade_partial_elements,
    cascade_policy,
    cascade_private_attn_tiles,
    cascade_tg_bytes,
    select_cascade_policy,
)
from selkie.backends.metal4.cascade_schedule import SPEC_BUCKETS, spec_private_attn_row_tile
_TINY = SimpleNamespace(n_heads=6, kv_heads=2)
from selkie.contracts import VerificationError
from selkie.ir import WipeSpan
from selkie.lower.dsl import verify_deployment_overlay
from selkie.lower.execution_plan import (
    AccessMode,
    BarrierKind,
    BufferBinding,
    BufferSlot,
    ByteSpan,
    EpochStep,
    KernelArtifactRef,
    LaunchNode,
    StorageClass,
    build_execution_plan,
    verify_execution_plan,
)
from selkie.verifier import verify_codec_provenance_overlay as verify_codec_overlay


def _forged(record, **changes):
    result = object.__new__(type(record))
    for f in fields(record):
        object.__setattr__(result, f.name, getattr(record, f.name))
    for k, v in changes.items():
        object.__setattr__(result, k, v)
    return result


def test_tg_memory_budget_all_configs():
    assert cascade_tg_bytes(pass_num=1, q_macro=16) == 29392 <= CASCADE_TG_LIMIT_BYTES
    assert cascade_tg_bytes(pass_num=1, q_macro=32) == 31120 <= CASCADE_TG_LIMIT_BYTES
    for g, expected in ((1, 29464), (2, 29432), (3, 29420), (4, 29416)):
        assert cascade_tg_bytes(pass_num=2, group=g) == expected <= CASCADE_TG_LIMIT_BYTES
    for bad in (dict(pass_num=0), dict(pass_num=1, q_macro=64), dict(pass_num=2, group=5)):
        with pytest.raises(ValueError):
            cascade_tg_bytes(**bad)


@pytest.mark.parametrize("group", [1, 2, 3, 4])
@pytest.mark.parametrize("max_batch", [1, 5, 8, 16, 32])
@pytest.mark.parametrize("rows_cap", SPEC_BUCKETS)
@pytest.mark.parametrize("sliding", [False, True])
def test_launch_geometry_all_groups_and_batches(group, max_batch, rows_cap, sliding):
    c = SimpleNamespace(n_heads=8 * group, kv_heads=8)
    r_tile = spec_private_attn_row_tile(c)
    assert r_tile == min(16 // group, 16)
    q_macro, sk = cascade_policy(rows_cap, sliding)
    assert q_macro in CASCADE_Q_MACROS and sk in CASCADE_ALLOWED_SKS
    launches = cascade_attn_launches(c, rows_cap, max_batch, sliding)
    assert len(launches) == 2
    (p1_name, p1_grid, p1_thr), (p2_name, p2_grid, p2_thr) = launches
    assert p1_name == f"nax_cascade_p1_q{q_macro}_sk{sk}"
    assert p2_name == f"nax_cascade_p2_sk{sk}"
    assert p1_thr == p2_thr == 128
    # A-P0-2: flattened query rows ceildiv(rows_cap * G, Q_MACRO), NOT rows_cap // 4.
    expected_p1_y = (rows_cap * group + q_macro - 1) // q_macro
    assert p1_grid == (8, expected_p1_y, sk)
    # Tightness of Pass-2 stream-grouped tile bound via exact DP over ragged partitions.
    best = [0] * (rows_cap + 1)
    for _ in range(max_batch):
        best = [max(best[r - n] + (n + r_tile - 1) // r_tile for n in range(min(16, r) + 1))
                for r in range(rows_cap + 1)]
    expected_p2_y = cascade_private_attn_tiles(rows_cap, max_batch, r_tile)
    assert best[rows_cap] <= expected_p2_y <= rows_cap
    assert p2_grid == (8, expected_p2_y, 1)


def test_execution_plan_auto_barriers_on_slot6():
    """Slot-6 tail placement derives DEVICE_RAW across post_qkv -> p1 -> p2 -> rot128."""
    c = _TINY
    src = "// synthetic dispatch metadata"
    slots = (
        BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256, 128, "uint8", (256,), True),
        BufferSlot(1, "ctrl", StorageClass.CTRL_IO, 9024, 128, "uint8", (9024,), True),
        BufferSlot(2, "visits", StorageClass.WEIGHT_RO, 128, 128, "uint8", (128,), False),
        BufferSlot(3, "kv_slid", StorageClass.EPISODE_RW, 4096, 128, "uint8", (4096,), True),
        BufferSlot(4, "shared_slid", StorageClass.EPISODE_RW, 4096, 128, "uint8", (4096,), True),
        BufferSlot(5, "rel_proj", StorageClass.WEIGHT_RO, 1024, 128, "uint8", (1024,), False),
        BufferSlot(6, "arena", StorageClass.EPISODE_RW, 1 << 20, 128, "uint8", (1 << 20,), True),
    )
    (p1_name, p1_grid, p1_thr), (p2_name, p2_grid, p2_thr) = cascade_attn_launches(c, 64, 16, True)
    artifacts = {
        "ms_post_qkv": KernelArtifactRef("ms_post_qkv", "ms_post_qkv", "ms_post_qkv", src, False, (32, 1, 1)),
        f"ms_{p1_name}": KernelArtifactRef(f"ms_{p1_name}", f"ms_{p1_name}", f"ms_{p1_name}", src, False, (p1_thr, 1, 1)),
        f"ms_{p2_name}": KernelArtifactRef(f"ms_{p2_name}", f"ms_{p2_name}", f"ms_{p2_name}", src, False, (p2_thr, 1, 1)),
        "ms_rot128_quant_i8": KernelArtifactRef("ms_rot128_quant_i8", "ms_rot128_quant_i8", "ms_rot128_quant_i8", src, False, (256, 1, 1)),
    }
    attn_binds = (
        BufferBinding(0, 1, 0, AccessMode.READ),
        BufferBinding(1, 6, 0, AccessMode.WRITE),
        BufferBinding(2, 2, 0, AccessMode.READ),
        BufferBinding(3, 3, 0, AccessMode.READ),
        BufferBinding(4, 4, 0, AccessMode.READ),
        BufferBinding(5, 5, 0, AccessMode.READ),
    )
    epochs = (
        EpochStep(0, False, BarrierKind.NONE, (), (
            LaunchNode("v0_post_qkv", "ms_post_qkv", (c.n_heads + 2 * c.kv_heads, 64, 1), (32, 1, 1), 0,
                       (BufferBinding(0, 1, 0, AccessMode.READ), BufferBinding(1, 6, 0, AccessMode.WRITE)), uses_rcb=False),
        )),
        EpochStep(1, False, BarrierKind.NONE, (), (
            LaunchNode("v0_p1", f"ms_{p1_name}", p1_grid, (p1_thr, 1, 1), 0, attn_binds, uses_rcb=False),
        )),
        EpochStep(2, False, BarrierKind.NONE, (), (
            LaunchNode("v0_p2", f"ms_{p2_name}", p2_grid, (p2_thr, 1, 1), 0, attn_binds, uses_rcb=False),
        )),
        EpochStep(3, False, BarrierKind.NONE, (), (
            LaunchNode("v0_rot128", "ms_rot128_quant_i8", (64, 1, 1), (256, 1, 1), 0,
                       (BufferBinding(0, 1, 0, AccessMode.READ), BufferBinding(1, 6, 0, AccessMode.WRITE)), uses_rcb=False),
        )),
    )
    plan = build_execution_plan(1, slots, epochs, artifacts.values(), rcb_slot=0, out_slot=1, force_direct=True)
    verify_execution_plan(plan)
    for idx in (1, 2, 3):
        assert plan.epochs[idx].pre_barrier is BarrierKind.DEVICE_RAW
        assert 6 in plan.epochs[idx].barrier_slots
    # Removing the p1 -> p2 barrier must fail verification.
    broken = list(plan.epochs)
    broken[2] = replace(broken[2], pre_barrier=BarrierKind.NONE, barrier_slots=())
    with pytest.raises(VerificationError, match="device visibility"):
        verify_execution_plan(replace(plan, epochs=tuple(broken)))


@pytest.mark.parametrize("max_rows", SPEC_BUCKETS)
@pytest.mark.parametrize("heads", [1, 6, 24])
def test_split_partial_planes_have_no_growth_or_aliasing(max_rows, heads):
    plane = cascade.cascade_plane_bytes(max_rows, heads)
    assert plane == max_rows * heads * 130 * 4
    assert plane % 128 == 0
    assert cascade_partial_bytes(max_rows, heads) == 8 * plane
    base = 3 * 128
    offset = dict(cascade_partial_offset=base)
    for p1 in (0, 1, 2, 4):
        for priv in (1, 2, 4):
            cascade.validate_cascade_split(p1, priv)
            prefix = cascade.cascade_p1_spans(max_rows, heads, p1, **offset)
            private = cascade.cascade_priv_spans(max_rows, heads, priv, **offset)
            assert prefix == ((ByteSpan(base, base + p1 * plane, AccessMode.WRITE),) if p1 else ())
            assert private == (ByteSpan(base + 4 * plane, base + (4 + priv) * plane, AccessMode.WRITE),)
            assert all(s.hi <= private[0].lo for s in prefix)
            assert private[0].hi <= base + cascade_partial_bytes(max_rows, heads)
            assert p1 + priv <= CASCADE_SK_MAX
            assert cascade.cascade_merge_spans(max_rows, heads, p1, priv, **offset) == tuple(
                replace(s, access=AccessMode.READ) for s in prefix + private
            )
    for p1, priv in ((5, 1), (8, 1), (4, 8)):
        with pytest.raises(ValueError):
            cascade.validate_cascade_split(p1, priv)
        with pytest.raises(ValueError):
            cascade.cascade_merge_spans(max_rows, heads, p1, priv)


def _split_strategy(p1, priv):
    return cascade.AttentionStrategy(
        mode="cascade_conc", q_macro=16, sk_p1=p1, sk_priv=priv, skip_p1=p1 == 0,
        r_part=0.0, estimated_us=0.0, candidate_costs_us=(),
    )


def test_split_launch_requires_allocation_rows_and_aligned_offset():
    args = (_TINY, 32, 16, _split_strategy(4, 4))
    with pytest.raises(TypeError, match="max_rows"):
        cascade.cascade_split_launch_specs(*args)
    for invalid in (16, 40, 128.0, None, True):
        with pytest.raises(ValueError):
            cascade.cascade_split_launch_specs(*args, max_rows=invalid)
    with pytest.raises(ValueError):
        cascade.cascade_split_launch_specs(*args, max_rows=128, cascade_partial_offset=256 + 72)
    with pytest.raises(ValueError):
        cascade.cascade_split_launch_specs(_TINY, 16, 16, _split_strategy(8, 1), max_rows=128)


def test_split_plan_disjoint_writers_then_merge_needs_device_visibility():
    c = _TINY
    src = "// synthetic dispatch metadata"

    # A 16-row dispatch into an arena allocated for 128 rows must use RMAX for the stride.
    def build(base, line_bytes, *, require_aligned_128=True):
        p1, priv, merge = cascade.cascade_split_launch_specs(
            c, 16, 16, _split_strategy(4, 4), max_rows=128,
            cascade_partial_offset=base, require_aligned_128=require_aligned_128,
        )
        assert p1.concurrent_group == priv.concurrent_group != merge.concurrent_group
        assert p1.grid == (2, 3, 4) and priv.grid == (2, 16, 4) and merge.grid == (2, 16, 1)
        assert p1.partial_spans == cascade.cascade_p1_spans(128, c.n_heads, 4, cascade_partial_offset=base)
        assert priv.partial_spans == cascade.cascade_priv_spans(128, c.n_heads, 4, cascade_partial_offset=base)
        assert merge.partial_spans == cascade.cascade_merge_spans(
            128, c.n_heads, 4, 4, cascade_partial_offset=base)
        size = base + cascade_partial_bytes(128, c.n_heads)
        slots = (
            BufferSlot(0, "rcb", StorageClass.CTRL_IO, 256),
            BufferSlot(1, "ctrl", StorageClass.CTRL_IO, 9024),
            BufferSlot(2, "visits", StorageClass.WEIGHT_RO, 128, wipe_on_exit=False),
            BufferSlot(3, "priv", StorageClass.EPISODE_RW, 4096),
            BufferSlot(4, "prefix", StorageClass.EPISODE_RW, 4096),
            BufferSlot(5, "proj", StorageClass.WEIGHT_RO, 1024, wipe_on_exit=False),
            BufferSlot(6, "arena", StorageClass.EPISODE_RW, size),
        )
        kernels, launches = [], []
        for spec in (p1, priv, merge):
            name = f"ms_{spec.kernel_suffix}"
            assert cascade.cascade_kernel_tg_bytes(name) <= CASCADE_TG_LIMIT_BYTES
            threads = (spec.threads, 1, 1)
            kernels.append(KernelArtifactRef(name, name, name, src, False, threads))
            # Model the shared input and final output separately from the partial planes.
            extra = ByteSpan(128, 256, AccessMode.WRITE) if spec is merge else ByteSpan(0, 128, AccessMode.READ)
            binds = (
                BufferBinding(0, 1, 0, AccessMode.READ),
                BufferBinding(1, 6, 0, AccessMode.WRITE, spans=(extra, *spec.partial_spans)),
                *(BufferBinding(i, i, 0, AccessMode.READ) for i in range(2, 6)),
            )
            launches.append(LaunchNode(name, name, spec.grid, threads, 0, binds, uses_rcb=False))
        epochs = (
            EpochStep(0, True, BarrierKind.NONE, (), tuple(launches[:2])),
            EpochStep(1, False, BarrierKind.NONE, (), (launches[2],)),
        )
        return build_execution_plan(1, slots, epochs, kernels, rcb_slot=0, out_slot=1,
                                    force_direct=True, cache_line_bytes=line_bytes)

    plan = build(256, 128)
    verify_execution_plan(plan, cache_line_bytes=128)
    writers, merge = plan.epochs
    assert writers.concurrent and writers.pre_barrier is BarrierKind.NONE
    assert not merge.concurrent and merge.pre_barrier is BarrierKind.DEVICE_RAW
    assert merge.barrier_slots == (6,)
    broken = replace(merge, pre_barrier=BarrierKind.NONE, barrier_slots=())
    with pytest.raises(VerificationError, match="device visibility"):
        verify_execution_plan(replace(plan, epochs=(writers, broken)), cache_line_bytes=128)
    # Byte-disjoint but sharing one writer cache line at the boundary of plane 4.
    misaligned = build(256 + 72, None, require_aligned_128=False)
    with pytest.raises(VerificationError, match="share a cache line"):
        verify_execution_plan(misaligned, cache_line_bytes=128)


def _sim_cascade_row(q, keys, vals, sink_logit, *, prefix, pos, sliding, window, sk, tile_min_lo):
    """Exact FP32 simulation of canonical Split-K + leading-tile skip + mass-guarded monoid."""
    flt_max = np.float32(np.finfo(np.float32).max)
    q_lo = max(0, pos + 1 - window) if sliding else 0
    canon_lo = max(0, prefix + 1 - window) if sliding else 0
    tiles = (prefix - canon_lo + 63) // 64 if prefix > canon_lo else 0
    partials = []
    for sp in range(sk):
        begin = tiles * sp // sk
        end = tiles * (sp + 1) // sk
        acc = np.zeros(q.shape[-1], dtype=np.float32)
        peak = np.float32(-flt_max)
        mass = np.float32(0.0)
        for tile in range(begin, end):
            base = canon_lo + tile * 64
            nc = min(prefix - base, 64)
            if base + nc <= tile_min_lo:
                continue
            valid = [c for c in range(nc) if base + c >= q_lo]
            if not valid:
                continue
            scores = np.array([np.dot(q, keys[base + c]) for c in valid], dtype=np.float32)
            tile_peak = np.max(scores)
            if mass > 0.0:
                nxt = np.maximum(peak, tile_peak)
                alpha = np.exp2((peak - nxt) * np.float32(1.4426950408889634))
            else:
                nxt = tile_peak
                alpha = np.float32(0.0)
            peak = nxt
            w = np.exp2((scores - peak) * np.float32(1.4426950408889634))
            acc = acc * alpha + (w @ vals[[base + c for c in valid]]).astype(np.float32)
            mass = np.float32(mass * alpha + np.sum(w, dtype=np.float32))
        partials.append((acc, peak, mass))
    # Pass 2: mass-guarded merge starting from sink.
    p_num = np.zeros(q.shape[-1], dtype=np.float32)
    p_peak = np.float32(sink_logit)
    p_mass = np.float32(1.0)
    for num, peak, mass in partials:
        if not (mass > 0.0):
            continue
        nxt = np.maximum(p_peak, peak)
        keep = np.exp(p_peak - nxt)
        add = np.exp(peak - nxt)
        p_num = p_num * keep + num * add
        p_mass = np.float32(p_mass * keep + mass * add)
        p_peak = nxt
    return (p_num / p_mass).astype(np.float32)


def test_canonical_splitk_cross_stream_invariance_and_empty_sliding():
    rng = np.random.default_rng(42)
    prefix, window = 1280, 1024
    keys = rng.standard_normal((prefix, 16), dtype=np.float32) * 0.25
    vals = rng.standard_normal((prefix, 16), dtype=np.float32) * 0.25
    q = rng.standard_normal(16, dtype=np.float32) * 0.25
    sink_logit = 0.35
    for sk in (1, 2, 4, 8):
        # Stream A at S=256 (pos=1536, q_lo=513) paired with arbitrary peer Stream B positions.
        pos_a = prefix + 256
        q_lo_a = max(0, pos_a + 1 - window)
        solo = _sim_cascade_row(q, keys, vals, sink_logit, prefix=prefix, pos=pos_a,
                                sliding=True, window=window, sk=sk, tile_min_lo=q_lo_a)
        for peer_pos in (prefix, prefix + 64, prefix + 512, prefix + 1500):
            peer_lo = max(0, peer_pos + 1 - window)
            paired = _sim_cascade_row(q, keys, vals, sink_logit, prefix=prefix, pos=pos_a,
                                      sliding=True, window=window, sk=sk,
                                      tile_min_lo=min(q_lo_a, peer_lo))
            np.testing.assert_allclose(solo, paired, rtol=1e-6, atol=1e-6)
        # All-empty sliding prefix (pos = prefix + window -> q_lo = prefix + 1 > prefix):
        # must stay finite (zero numerator, mass=1 from sink) even with peer seeing prefix.
        empty_pos = prefix + window + 10
        for peer_lo in (prefix, 257):
            out = _sim_cascade_row(q, keys, vals, sink_logit, prefix=prefix, pos=empty_pos,
                                   sliding=True, window=window, sk=sk, tile_min_lo=peer_lo)
            assert np.all(np.isfinite(out)) and np.all(out == 0.0)


def _nax_partial(scores, values, begin, end, *, first=0, tile_min=0, with_sink=False):
    """Simulate one 64-key-tiled NAX pass, with half probabilities and FP32 state."""
    state = np.zeros(130, np.float32)
    state[128] = 0.35 if with_sink else -np.finfo(np.float32).max
    state[129] = float(with_sink)
    log2e = np.float32(1.4426950408889634)
    for base in range(begin, end, 64):
        stop = min(end, base + 64)
        if stop <= tile_min:
            continue
        live = slice(max(base, first), stop)
        logits = scores[live]
        if not logits.size:
            continue
        peak = max(state[128], logits.max())
        keep = np.exp2((state[128] - peak) * log2e) if state[129] > 0 else np.float32(0)
        weight = np.exp2((logits - peak) * log2e)
        prob = weight.astype(np.float16).astype(np.float32)
        state[:128] = state[:128] * keep + np.einsum("i,ij->j", prob, values[live])
        state[128] = peak
        state[129] = state[129] * keep + weight.sum()
    return state


def _finish_split(parts, scores, values, edges, *, initial=None):
    """Single pass already folded the sink into its common span."""
    if initial is None:
        peak, mass = np.float32(0.35), np.float32(1)
        num = np.zeros(128, np.float32)
    else:
        num, peak, mass = initial[:128], initial[128], initial[129]
    for part in parts:
        assert np.isfinite(part).all()
        if part[129] == 0:
            assert part[128] == -np.finfo(np.float32).max and not part[:128].any()
            continue
        nxt = max(peak, part[128])
        keep, add = np.exp(peak - nxt), np.exp(part[128] - nxt)
        num = num * keep + part[:128] * add
        mass = mass * keep + part[129] * add
        peak = nxt
    for key in edges:
        nxt = max(peak, scores[key])
        keep, add = np.exp(peak - nxt), np.exp(scores[key] - nxt)
        num = num * keep + values[key] * add
        mass = mass * keep + add
        peak = nxt
    return num / mass / np.float32(32)


def _dense_attention(scores, values, first, pos):
    """FP64 softmax over all causal keys and one zero-valued sink."""
    logits = np.append(scores[first:pos + 1].astype(np.float64), 0.35)
    weights = np.exp(logits - logits.max())
    return (weights[:-1] @ values[first:pos + 1].astype(np.float64)) / (32 * weights.sum())


def _merge_edges(first, pos, prefix, lo, base):
    return (*range(max(first, prefix), min(lo, base)), *range(max(first, base), pos + 1))


@pytest.mark.parametrize("window", [1, 2, 3, 128])
def test_single_pass_dense_reference_and_short_window_merge_edges(window):
    prefix, base = 72, 140
    positions = range(base, base + 4)  # One tile with depths 0 through 3.
    lo = max(pos + 1 - window for pos in positions)
    hi = max(lo, base)
    rng = np.random.default_rng(73)
    scores = rng.standard_normal(base + 4, dtype=np.float32)
    values = rng.standard_normal((base + 4, 128), dtype=np.float32) * np.float32(8)
    strategy = replace(_split_strategy(0, 1), mode="single_pass", q_macro=0)
    single, = cascade.cascade_split_launch_specs(_TINY, 16, 1, strategy, max_rows=128)
    assert single.kernel_suffix == "nax_cascade_single" and not single.partial_spans
    for pos in positions:
        first = pos + 1 - window
        dense = _dense_attention(scores, values, first, pos)
        common = _nax_partial(scores, values, lo, hi, with_sink=True)
        left = range(first, min(lo, pos + 1))
        right = range(hi, pos + 1)
        assert (*left, *range(lo, hi), *right) == tuple(range(first, pos + 1))
        out = _finish_split((), scores, values, (*left, *right), initial=common)
        np.testing.assert_allclose(out, dense, rtol=1e-4, atol=1e-4)
        if window <= 3:
            # The deepest row pushes the common start beyond the stream base.
            # Even the root must visit every legal key exactly once.
            assert lo == hi > base
            edges = _merge_edges(first, pos, prefix, lo, base)
            assert edges == tuple(range(first, pos + 1))
            private = _nax_partial(scores, values, lo, hi)
            assert private[129] == 0
            merged = _finish_split([private], scores, values, edges)
            np.testing.assert_allclose(merged, dense, rtol=1e-6, atol=1e-6)
        else:
            assert lo < prefix < hi == base


@pytest.mark.parametrize("suffix", [0, 63, 64, 65, 256, 1022, 1023, 1024, 1025])
@pytest.mark.parametrize("rows_cap", SPEC_BUCKETS)
def test_split_fp32_stock_parity_peer_invariance_and_poisoned_bypass(suffix, rows_cap):
    prefix, window = 1280, 1024
    base = prefix + suffix
    # A ragged tree with depths 0, 1, 1, 2. A root may need a left edge before
    # the common private span, while a grandchild has three right-edge keys.
    rng = np.random.default_rng(420 + suffix)
    scores = rng.standard_normal(base + 3, dtype=np.float32)
    values = rng.standard_normal((base + 3, 128), dtype=np.float32) * np.float32(8)
    canon = prefix + 1 - window
    lo = max(prefix, base + 3 - window)
    plane = cascade.cascade_plane_bytes(128, _TINY.n_heads)

    def tiles(begin, end, splits):
        count = (end - begin + 63) // 64
        bounds = [min(end, begin + 64 * (count * i // splits)) for i in range(splits + 1)]
        return zip(bounds, bounds[1:])

    for depth in (0, 2):
        pos = base + depth
        first = pos + 1 - window
        edges = _merge_edges(first, pos, prefix, lo, base)
        # Stock p1 always covers the same four canonical tile ranges. Stock p2
        # consumes a single private accumulator directly, without an arena copy.
        stock_prefix = [_nax_partial(scores, values, start, min(start + 256, prefix), first=first)
                        for start in range(canon, prefix, 256)]
        private = _nax_partial(scores, values, lo, base)
        stock = _finish_split([*stock_prefix, private], scores, values, edges)
        # Independent dense attention catches a missing or double-counted edge.
        dense = _dense_attention(scores, values, first, pos)
        for sk in (1, 2, 4):
            solo = None
            for peer in (suffix, 0, 1025):
                p1 = 0 if min(suffix, peer) >= window - 1 else 4
                specs = cascade.cascade_split_launch_specs(
                    _TINY, rows_cap, 32, _split_strategy(p1, sk), max_rows=128,
                )
                assert len(specs) == (3 if p1 else 2)
                assert specs[-1].kernel_suffix == f"nax_cascade_p2_merge_p{p1}_s{sk}"
                assert specs[-2].kernel_suffix == f"nax_cascade_priv_sk{sk}"
                tiles_y = cascade_private_attn_tiles(rows_cap, 32, spec_private_attn_row_tile(_TINY))
                assert specs[-2].grid == (_TINY.kv_heads, tiles_y, sk)
                assert specs[-1].grid == (_TINY.kv_heads, tiles_y, 1)
                # Simulate one (row, head) at the same offset in each plane. A
                # positive mass prevents a stale read from hiding behind the empty guard.
                arena = np.full((8, 130), np.nan, np.float32)
                arena[:, 129] = np.float32(1e30)
                if p1:
                    tile_min = min(first, prefix + peer + 1 - window)
                    for i, (a, b) in enumerate(tiles(canon, prefix, p1)):
                        arena[i] = _nax_partial(scores, values, a, b, first=first, tile_min=tile_min)
                for i, (a, b) in enumerate(tiles(lo, base, sk)):
                    arena[4 + i] = _nax_partial(scores, values, a, b)
                if not p1:
                    assert np.isnan(arena[:4, :129]).all()
                    assert (arena[:4, 129] == np.float32(1e30)).all()
                reads = [arena[i] for span in specs[-1].partial_spans
                         for i in range(span.lo // plane, span.hi // plane)]
                out = _finish_split(reads, scores, values, edges)
                assert np.isfinite(out).all()
                np.testing.assert_allclose(out, dense, rtol=1e-4, atol=1e-4)
                if sk == 1:
                    np.testing.assert_allclose(out, stock, rtol=1e-6, atol=1e-6)
                if sk == 4 and private[129] > 0:
                    parts = arena[4:]
                    scale = np.exp(parts[:, 128] - parts[:, 128].max())
                    normalized = (parts[:, :128] * scale[:, None]).sum(axis=0)
                    normalized /= np.float32(32) * (parts[:, 129] * scale).sum()
                    expected = private[:128] / private[129] / np.float32(32)
                    assert np.max(np.abs(normalized - expected)) <= 0.001
                if solo is None:
                    solo = out
                else:
                    np.testing.assert_allclose(out, solo, rtol=1e-6, atol=1e-6)


def test_shared_prefix_attn_tile_ir_and_verifier():
    model = sparse_decoder(tiny=True, max_len=128, max_batch=32, max_verify_m=8)
    # Backward-compatible defaults.
    default_tile = dsl.SharedPrefixAttnTile("l0.attn")
    assert default_tile.prefix_kv_splits == 1
    assert default_tile.suffix_mode == "fallback"
    assert default_tile.partial_accum_dtype == "f32"

    # Valid stream_grouped_cascade tile with 32-stream heterogeneous BatchTopology.
    cascade_tile = dsl.SharedPrefixAttnTile(
        "l0.attn",
        shared_only=False,
        kv_tile=64,
        q_rows_per_tile=32,
        require_positive_prefix_span=True,
        prefix_kv_splits=4,
        suffix_mode="stream_grouped_cascade",
        partial_accum_dtype="f32",
    )
    trees_32 = tuple((-1, 0, 1, 2) if s % 2 == 0 else (-1, 0) for s in range(32))
    batch_32 = dsl.BatchTopology(
        max_streams=32,
        verify_width_per_stream=8,
        prefix_mode="shared_prefix_ro",
        stream_isolation="stream_isolated_rw",
        heterogeneous_pos=True,
        parents_per_stream=trees_32,
    )
    obs = dsl.ObservableContract("decode_step", 1, prefix=32, prefix_ro=True, streams=32)
    overlay = dsl.DeploymentOverlay(
        batch=batch_32,
        observable_contract=obs,
        shared_prefix_attn_tiles=(cascade_tile,),
    )
    verify_codec_overlay(overlay, model=model, allow_mixed_private=False)
    verify_deployment_overlay(model, overlay)

    # BatchIsolationProof supports up to 32 streams.
    wipes_32 = tuple((WipeSpan("EPISODE_RW", i * 64, (i + 1) * 64),) for i in range(32))
    proof = dsl.BatchIsolationProof(wipes_32, (WipeSpan("EPISODE_RW", 0, 32 * 64),), 128)
    assert len(proof.stream_wipes) == 32

    # Reject > 32 streams or total rows > 128.
    with pytest.raises(VerificationError):
        dsl.BatchTopology(max_streams=33, verify_width_per_stream=4)
    with pytest.raises(VerificationError):
        dsl.validate_parents_per_stream(((-1, 0, 1, 2, 3),) * 32, 32, 5)  # 160 > 128

    # Adversarial constructor & forged deserialization checks on the 3 new fields.
    for kwargs in (
        dict(prefix_kv_splits=0),
        dict(prefix_kv_splits=33),
        dict(prefix_kv_splits=True),
        dict(suffix_mode="cascade"),
        dict(partial_accum_dtype="bf16"),
        dict(shared_only=True, suffix_mode="stream_grouped_cascade"),
        dict(shared_only=False, suffix_mode="stream_grouped_cascade", require_positive_prefix_span=False),
    ):
        with pytest.raises(VerificationError):
            dsl.SharedPrefixAttnTile("l0.attn", **kwargs)
        forged_tile = _forged(cascade_tile, **kwargs)
        with pytest.raises(VerificationError):
            verify_codec_overlay(replace(overlay, shared_prefix_attn_tiles=(forged_tile,)), model=model)

    # Forged non-isolated batch and forged >128-row batch trees must be rejected.
    bad_batch = _forged(batch_32, stream_isolation="shared_rw")
    with pytest.raises(VerificationError):
        verify_codec_overlay(replace(overlay, batch=bad_batch), model=model)
    oversized_trees = ((-1, 0, 1, 2, 3),) * 32  # 160 > 128
    forged_batch = _forged(batch_32, parents_per_stream=oversized_trees)
    forged_overlay = replace(overlay, batch=forged_batch)
    with pytest.raises(VerificationError):
        verify_codec_overlay(forged_overlay, model=model)
    with pytest.raises(VerificationError):
        verify_deployment_overlay(model, forged_overlay)

    # Speculative observations exceeding 128 aggregate rows (32 * 5 = 160) must be rejected.
    from selkie.verifier import verify_observations
    obs_160 = dsl.ObservableContract(
        "speculative_verify_tree", 5, parents=(-1, 0, 1, 2, 3), streams=32,
    )
    with pytest.raises(VerificationError):
        verify_observations(model, obs_160)
