"""Physical row unions, sparse causal work and common projection costs."""
from dataclasses import replace
from itertools import product

import pytest

from selkie.lower import prefix_tree as pt
from selkie.lower.algebraic_elim import MLARegion, SharedPrefixRegion, plan_prefix_factoring
from selkie.lower.io_floor import (
    account_io, attention_io_floor, hk_gemm_heterogeneous_bytes, tree_attention_io_floor,
)


def floor(**kwargs):
    defaults = dict(batch=1, past_len=0, query_len=1, n_q_heads=1, n_kv_heads=1,
                    head_dim_k=128, head_dim_v=128, fast_memory_bytes=512)
    return attention_io_floor(**(defaults | kwargs))


def check_certified(result):
    assert result.certified and result.hk_bytes is None and result.floor_model == "sound_lower_bound"
    receipt = account_io(result, fast_memory_bytes=result.fast_memory_bytes,
                         materialized_read_bytes=result.compulsory_read_bytes,
                         materialized_write_bytes=result.compulsory_write_bytes)
    assert receipt.excess_io_bytes == 0


def test_default_behavior_and_distinct_override():
    for cache, window, override in product(("latent", "expanded"), (None, 2), (None, 9)):
        opts = dict(batch=2, past_len=20, query_len=3, cache=cache, window_size=window,
                    d_latent=512, distinct_kv_len=override)
        assert floor(**opts) == floor(**opts, shared_prefix_len=0, shared_kv_commit_len=0,
                                     radix_edges=None, tree_ancestor_masks=None)
    with pytest.raises(ValueError):
        floor(batch=3, past_len=5, shared_prefix_len=3, distinct_kv_len=6)
    assert floor(batch=3, past_len=5, shared_prefix_len=3, distinct_kv_len=12) == floor(
        batch=3, past_len=5, shared_prefix_len=3)
    for edit in (dict(shared_prefix_len=1), dict(shared_prefix_len=-1), dict(shared_kv_commit_len=2),
                 dict(tree_ancestor_masks=(2,)), dict(radix_edges=((4, 3, (5,)),))):
        with pytest.raises(ValueError):
            floor(**edit)


def test_sliding_window_physical_union():
    for b, past, q, w in product((0, 1, 2, 5), range(10), (1, 2, 5), (None, 1, 2, 4, 9, 16)):
        for prefix in range(past + 1):
            rows = {(None if t < prefix else owner, t)
                    for owner in range(b) for i in range(past, past + q)
                    for t in range(max(0, i + 1 - w) if w else 0, i + 1)}
            result = floor(batch=b, past_len=past, query_len=q, window_size=w,
                           shared_prefix_len=prefix, certified=True)
            assert result.compulsory_read_bytes == b * q * 256 + len(rows) * 512
            if prefix or w:
                check_certified(result)


def test_qwen_read_conventions_and_commits():
    args = dict(batch=64, n_q_heads=32, n_kv_heads=8, certified=True)
    flat = floor(**args, past_len=4159)
    shared = floor(**args, past_len=4159, shared_prefix_len=4096)
    q = 524_288
    assert flat.compulsory_read_bytes - q == 1_090_519_040
    assert shared.compulsory_read_bytes - q == 33_554_432
    assert (flat.compulsory_read_bytes - q) / (shared.compulsory_read_bytes - q) == 32.5
    check_certified(shared)
    assert floor(**args, past_len=4160).compulsory_read_bytes == 1_091_305_472
    assert floor(**args, past_len=4160, shared_prefix_len=4096).compulsory_read_bytes == 34_340_864
    full = floor(**args, query_len=4160, kv_commit=True)
    once = floor(**args, query_len=4160, kv_commit=True, shared_kv_commit_len=4096)
    assert (full.compulsory_write_bytes - once.compulsory_write_bytes) * 36 == 38_050_725_888
    assert floor(batch=0, kv_commit=True, shared_kv_commit_len=1).compulsory_write_bytes == 0


def sparse_hk(pairs):
    gemm = hk_gemm_heterogeneous_bytes(pairs, 1, 128, beta_a=2, beta_w=2, beta_o=2,
                                       fast_memory_bytes=512)
    return min(max(0, pairs * 256 - 1024), 4 * pairs + 2 * gemm)


def test_radix_edges_union_and_sparse_pairs():
    # The two private edges own different rows at the same depths.
    edges = ((0, 12, (1, 2, 9, 13)), (12, 16, (13, 15)), (12, 16, (15,)))
    args = dict(batch=2, past_len=12, query_len=4, radix_edges=edges, window_size=3)
    spans = [[set(range(lo, hi)) & set(range(depth - 2, depth + 1)) for depth in depths]
             for lo, hi, depths in edges]
    rows = sum(len(set.union(*edge)) for edge in spans)
    pairs = sum(len(span) for edge in spans for span in edge)
    result = floor(**args)
    assert result.compulsory_read_bytes == 8 * 256 + rows * 512
    assert result.hk_bytes == sparse_hk(pairs)
    check_certified(floor(**args, certified=True))
    masked = floor(**args, tree_ancestor_masks=(1, 3, 5, 9))
    assert masked.compulsory_read_bytes == result.compulsory_read_bytes + 8 * 512
    assert masked.hk_bytes == sparse_hk(pairs + 2 * (1 + 2 + 2 + 1))


def forest(widths):
    parents = [-1]
    previous = 0
    for a, b in zip(widths, widths[1:]):
        start = len(parents)
        parents.extend(previous + i % a for i in range(b))
        previous = start
    return tuple(parents)


@pytest.mark.parametrize("parents,pairs", [(forest((1, 4, 11)), 42), (tuple(range(-1, 15)), 136)])
def test_candidate_tree_and_chain(parents, pairs):
    masks = []
    for i, parent in enumerate(parents):
        masks.append((0 if parent < 0 else masks[parent]) | (1 << i))
    plan = pt.plan_tree(parents, [0]*16, range(16), 0, None, 1, profile=pt.L4_SM89, H=1, KV=1, D=128)
    result = tree_attention_io_floor(plan, fast_memory_bytes=512)
    assert result.compulsory_read_bytes == 16 * (256 + 512)
    assert result.hk_bytes == sparse_hk(pairs)
    assert floor(query_len=16, tree_ancestor_masks=masks).hk_bytes == result.hk_bytes
    check_certified(tree_attention_io_floor(plan, fast_memory_bytes=512, certified=True))
    check_certified(floor(query_len=16, tree_ancestor_masks=masks, certified=True))


@pytest.mark.parametrize("window", [None, 1, 3, 6, 12])
def test_ragged_window_and_tied_positions(window):
    ctrl = pt.PrefixTreeControlIO(4, (9, 4, 9), (1, 2, 2), (4, 2, 0),
                                  (1, 3, 5, 13, 1, 3, 0, 0, 0, 0, 0, 0))
    plan = pt.plan_tree([-1, 0, 0, 2], [0]*4, [6, 7, 7, 8], 9, window, 1,
                        H=1, KV=1, D=128, profile=pt.L4_SM89, canon_lo=2, suffix_len=2,
                        control_io=ctrl)
    physical = set()
    pairs = 0
    for b, (p, s, n) in enumerate(zip(ctrl.plen, ctrl.slen_committed, ctrl.active_m)):
        times = [p + s + offset for offset in (0, 1, 1, 2)]
        for i in range(n):
            keys = [(None, j, j) for j in range(2, p)] + [(b, j, p+j) for j in range(s)]
            keys += [(b, s+j, times[j]) for j in range(n) if ctrl.tree_mask[b*4+i] & (1 << j)]
            for owner, index, pos in keys:
                if window is None or times[i] - pos < window:
                    physical.add((owner, index))
                    pairs += 1
    value = tree_attention_io_floor(plan, fast_memory_bytes=512, kv_commit=True)
    assert value.compulsory_read_bytes == 6 * 256 + len(physical) * 512
    assert value.compulsory_write_bytes == 6 * (256 + 512)
    assert value.hk_bytes == sparse_hk(pairs)
    assert value == tree_attention_io_floor(replace(plan, control_io=None), ctrl,
                                            fast_memory_bytes=512, kv_commit=True)


def test_radix_physical_owners():
    bands = (pt.PrefixBand(0, 4, 0, 5, 0), pt.PrefixBand(0, 2, 5, 9, 1), pt.PrefixBand(2, 4, 5, 9, 1))
    plan = pt.plan_tree([-1], [0], [0], 9, None, 1, H=1, KV=1, D=128, profile=pt.L4_SM89,
                        batch_size=4, cascade_levels=3, bands=bands)
    result = tree_attention_io_floor(plan, fast_memory_bytes=512, kv_bytes=.5)
    assert result.compulsory_read_bytes == 4 * 256 + (5 + 2 * 4 + 4) * 128


def test_decode_and_radix_projection_savings():
    region = SharedPrefixRegion(64, 4096, (64,)*64, 32, 8, 128)
    decode = plan_prefix_factoring(region, projection_flops_per_token=500)
    assert (decode.logical_tokens, decode.distinct_tokens) == (266240, 8192)
    assert decode.logical_pairs == decode.distinct_pairs == 266240
    assert decode.kv_write_bytes_saved == 0
    prefill = plan_prefix_factoring(replace(region, kind="radix_prefill"), projection_flops_per_token=500)
    assert prefill.kv_write_bytes_saved * 36 == 38_050_725_888
    assert prefill.projection_flops_saved == decode.projection_flops_saved == 63 * 4096 * 500
    assert prefill.logical_pairs == 64 * 4160 * 4161 // 2
    assert prefill.logical_pairs - prefill.distinct_pairs == 63 * 4096 * 4097 // 2
    assert MLARegion().shared_prefix_streams == 1
    for edit in (dict(prefix_len=-1), dict(kv_heads=3), dict(kv_heads=64), dict(suffix_lens=(1,)),
                 dict(kind="tree", parents=(-1, 1)), dict(kind="tree", parents=(-2,))):
        with pytest.raises(ValueError):
            replace(region, **edit)


@pytest.mark.parametrize("widths,logical,distinct", [
    ((1, 3, 9), 27, 13), ((1, 4, 11), 33, 16), ((1, 4, 8, 19), 76, 32),
])
def test_branch_projection_factoring(widths, logical, distinct):
    region = SharedPrefixRegion(1, 0, (), 32, 8, 128, kind="tree", parents=forest(widths))
    result = plan_prefix_factoring(region, projection_flops_per_token=100)
    assert (result.logical_tokens, result.distinct_tokens) == (logical, distinct)
    assert result.logical_pairs == logical * (len(widths)+1) // 2
    assert result.distinct_pairs == sum(i*n for i, n in enumerate(widths, 1))
    assert result.kv_write_bytes_saved == (logical - distinct) * 4096
    assert result.projection_flops_saved == (logical - distinct) * 100
