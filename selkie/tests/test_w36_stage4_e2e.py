"""CPU integration of optimized template fusion, synchronization, layout and ring credits."""
from cProfile import Profile

import pytest

from selkie import models
from selkie.algebra import layout, ring
from selkie.dsl import ObservableContract
from selkie.ir import DTYPE_BYTES
from selkie.lower import fusion, hw_solver, joint_selection as joint, template_compile as tc
from selkie.target import SYNTHETIC_M5U_PROFILE as PROFILE
from selkie.tests.test_rewrite_search import check_source


CONTRACT = ObservableContract("decode_step", 1, finite_scope="declared")


def _verify_tile(tensor):
    # Issue one vector per row down the first 128 bytes of each row.
    rows = min(8, tensor.shape[-2])
    stride = tensor.strides[-2] * DTYPE_BYTES[tensor.dtype]
    assert stride >= 128 and rows > 1
    vector = 16
    phases = tuple(tuple(row * stride + col for row in range(rows)) for col in range(0, 128, vector))
    assert layout.bank_conflict_degree(phases[0]) > 1
    swizzle = layout.solve_swizzle(phases, vector=vector)
    assert swizzle is not None
    for phase in phases:
        starts = [swizzle(addr * 8) // 8 for addr in phase]
        assert len(set(starts)) == rows and all(addr % vector == 0 for addr in starts)
        words = (addr + offset for addr in starts for offset in range(0, vector, 4))
        assert layout.bank_conflict_degree(words) == 1
    ring.verify_ring_credits(ring.RingProtocol(
        stages=3, k_iters=len(phases), tx_bytes=rows * vector,
        arrivals_per_iter=rows, arrival_bytes=(vector,) * rows))


@pytest.mark.parametrize("build", [
    models.llama3_8b, models.qwen3_30b_a3b, models.inkling_2_mini,
    pytest.param(lambda: models.qwen4_35b_a3b(layers=320), id="qwen4-320-layers"),
])
def test_optimized_decode(build):
    spec = build()
    prepared = tc.prepare_fusion(spec, optimize=True, contract=CONTRACT, profile_or_hw=PROFILE)
    program = tc.compile_prepared_fusion(prepared, materialize=False)
    assert not program.used_fallback
    regions = program.compact_graph.ops
    choice = prepared.selection
    assert isinstance(choice, joint.Choice)
    joint.validate_epochs(choice.epochs, len(regions))
    _verify_tile(regions[0].outputs[0])
    graph = tc.compile_prepared_fusion(prepared, materialize=True)
    assert len(graph.model.visits) == len(spec.visits)
    fusion.verify_fused_graph(graph, proof_carrying=True)


def test_default_hardware_without_cost_guidance():
    prepared = tc.prepare_fusion(models.llama3_8b(layers=1), optimize=True, contract=CONTRACT, cost_guided=False)
    program = tc.compile_prepared_fusion(prepared, materialize=False)
    choice = prepared.selection
    assert isinstance(choice, joint.Choice)
    joint.validate_epochs(choice.epochs, len(program.compact_graph.ops))


def test_bare_hardware_uses_solver_during_preparation():
    spec = models.llama3_8b(layers=1)
    with Profile() as trace:
        prepared = tc.prepare_fusion(spec, optimize=True, contract=CONTRACT, profile_or_hw=PROFILE.knowledge)
    assert isinstance(prepared.selection, joint.Choice)
    assert any(call.code is hw_solver.enumerate_sync_strategies.__code__
               for entry in trace.getstats() if entry.code is joint._strategies.__code__
               for call in entry.calls)


@pytest.mark.parametrize("query", [
    hw_solver.SyncEdgeQuery(has_raw_or_waw=False),
    hw_solver.SyncEdgeQuery(can_fuse_sram_chain=True),
])
def test_sync_menu_selection(query):
    menu = hw_solver.enumerate_sync_strategies(PROFILE, query)
    assert len(menu) > 1 and menu == joint._strategies(PROFILE, query)
    assert hw_solver.select_sync_strategy(PROFILE, query) == min(menu, key=lambda d: d.estimated_delta_us)


def test_no_timeline_import():
    for module in (tc, joint, hw_solver, layout, ring):
        check_source(module, ("selkie.algebra.timeline",))
