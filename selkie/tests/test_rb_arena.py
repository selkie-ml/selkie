"""Independent checks on inclusive, statically allocated replay lifetimes."""
from itertools import product

import pytest

from selkie import autodiff as ad
from selkie.lower import checkpointing as cp
from selkie.models import llama3_8b
from selkie.tests.test_residual_accounting import routed


def _trace(rows):
    offsets, peak = cp.pack_static_arena(rows)
    assert (offsets, peak) == cp.pack_static_arena(rows)
    active = []
    high = 0
    for (start, end, size), lo in sorted(zip(rows, offsets)):
        assert lo >= 0 and lo % 256 == 0
        if not size:
            continue
        hi = lo + cp.align_bytes(size)
        active = [(last, a, b) for last, a, b in active if last >= start]
        assert all(hi <= a or lo >= b for _, a, b in active)
        active.append((end, lo, hi))
        high = max(high, hi)
    assert high == peak
    return high


def test_simultaneous_closure_and_reuse():
    assert [cp.align_bytes(n) for n in (0, 1, 255, 256, 257)] == [0, 256, 256, 256, 512]
    assert _trace(()) == 0
    assert _trace(((0, 2, 257), (1, 2, 513), (2, 3, 1), (4, 4, 1024))) == 512 + 768 + 256
    with pytest.raises(ValueError):
        cp.pack_static_arena(((1, 0, 1),))
    with pytest.raises(ValueError):
        cp.align_bytes(-1)


def _check(graph, sku, fraction):
    tape = cp._Tape(graph, 1, 1, split_protected=bool(cp.resolve_profile(sku).tpu))
    budget = tape.report.peak_act_bytes * fraction // 100
    plan = cp.solve_remat(graph, sku, act_budget_bytes=budget)
    assert plan == cp.solve_remat(graph, sku, act_budget_bytes=budget)
    assert set(plan.op_actions) == {op.op_id for op in graph.forward_ops}
    assert dict(plan.segments)["fits"] == (0 <= plan.arena_peak_bytes <= budget)
    if plan.revolve_actions:
        assert plan.arena_peak_bytes == dict(plan.segments)["modeled_reservation_bytes"]
        return
    path = tuple((i, cp._region(tape, i, j, None)) for i, j in dict(plan.segments)["ranges"])
    assert tuple(tape.ops[k].op_id for _, e in path for k in e.replay) == plan.recompute_op_ids
    arena_trace_peak_bytes = _trace(cp._arena_intervals(tape, path, 1))
    dp_modeled_peak_bytes = plan.peak_act_bytes
    assert dp_modeled_peak_bytes == plan.arena_peak_bytes == arena_trace_peak_bytes
    assert arena_trace_peak_bytes >= plan.saved_act_bytes >= 0


@pytest.mark.parametrize("layers,length", tuple(product((1, 3, 6), (8, 32, 64))))
def test_dense_matrix(layers, length):
    spec = llama3_8b(layers=layers, d_model=128, n_heads=2, kv_heads=1, head_dim=64,
                     ffn_dim=512, vocab=256)
    graph = ad.build_training_graph(spec, seq_len=length)
    for sku, fraction in product(("l4_24gb_sm89", "tpu_v6e_1", "b300_288gb_sm100"), (25, 55, 90, 110)):
        _check(graph, sku, fraction)


@pytest.mark.parametrize("k", (1, 2, 8))
def test_routed_arena(k):
    graph = routed(k, layers=4)
    for fraction in (40, 75, 110):
        _check(graph, "tpu_v6e_1", fraction)
