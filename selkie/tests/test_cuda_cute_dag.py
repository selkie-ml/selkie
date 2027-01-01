"""CPU checks for actual resource edges and the paired decode replay contract."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from selkie.backends.cuda_cute import (
    CudaGraphSession, CudaKernelBinding, MockCudaGraphDriver, build_cuda_graph_plan,
    graph_planning, graph_topology, decode_helpers,
)
from selkie.lower.execution_plan import BarrierKind, BufferBinding
from selkie.lower.plan import lower
from selkie.models.llama import llama3_8b
from .test_execution_plan import STATE, READ, WRITE, _build, _epoch, _launch


def _parents(graph, name):
    return {graph.nodes[e.src_id].op_id: e.kind for e in graph.edges
            if graph.nodes[e.dst_id].op_id == name}


def _fork():
    # Two disjoint partial writers sharing one allocation. A tail binding
    # consumes only the short branch. Neither branch may disappear at a join.
    return (_epoch(0, _launch("long", BufferBinding(0, STATE, 0, WRITE, 128), groups=64),
                   _launch("short", BufferBinding(0, STATE, 128, WRITE, 128))),
            _epoch(1, _launch("consumer", BufferBinding(0, STATE, 128, READ))))


def test_scoped_raw_and_unknown_binding_fence():
    tape = _build(*_fork(), _epoch(2, _launch("opaque")),
                  _epoch(3, _launch("next", BufferBinding(0, STATE, 0, READ))))
    dag = build_cuda_graph_plan(tape)
    assert _parents(dag, "consumer") == {"short": "DEVICE_RAW"}
    assert set(_parents(dag, "opaque")) == {"long", "consumer"}
    assert set(_parents(dag, "next")) == {"opaque"}
    assert graph_topology(dag)["removed_join_edges"] == 1
    legacy = build_cuda_graph_plan(tape, explicit_dag=False)
    assert set(_parents(legacy, "consumer")) == {"long", "short"}


def test_partial_waw_and_outstanding_readers():
    tape = _build(*_fork(), _epoch(2, _launch("read", BufferBinding(0, STATE, 0, READ))),
                  _epoch(3, _launch("rewrite", BufferBinding(0, STATE, 160, WRITE, 32))),
                  _epoch(4, _launch("tail", BufferBinding(0, STATE, 128, READ))))
    dag = build_cuda_graph_plan(tape)
    assert set(_parents(dag, "read")) == {"long", "short"}
    assert _parents(dag, "rewrite") == {"short": "DEVICE_RAW", "consumer": "EXEC_WAR",
                                       "read": "EXEC_WAR"}
    assert set(_parents(dag, "tail")) == {"short", "rewrite"}


def test_live_factory_must_certify_resources_for_exact_graph():
    dag = build_cuda_graph_plan(_build(*_fork()))
    bindings = {n.op_id: CudaKernelBinding(n.grid, n.threads, 0, None, None,
                                          resource_plan_digest=dag.plan_digest)
                for n in dag.nodes if n.kernel_name}

    def topology():
        session = CudaGraphSession(dag, driver=MockCudaGraphDriver(), kernel_bindings=bindings)
        return graph_topology(session.plan)
    assert topology()["max_width"] == 2
    bindings["long"] = replace(bindings["long"], resource_plan_digest="different plan")
    assert topology()["max_width"] == 1


def test_explicit_global_barrier_and_uncertified_descriptors_stay_ordered():
    fork, use = _fork()
    tape = _build(fork, replace(use, pre_barrier=BarrierKind.DEVICE_RAW))
    assert set(_parents(build_cuda_graph_plan(tape), "consumer")) == {"short", "long"}
    # The same epoch records without verification cannot opt into edge elision.
    opaque = SimpleNamespace(slots=tape.slots, wipe_slots=tape.wipe_slots, rcb_slot=tape.rcb_slot,
                             epochs=(fork, use))
    assert set(_parents(build_cuda_graph_plan(opaque), "consumer")) == {"short", "long"}


def test_llama_explicit_siblings_feed_only_their_own_rope():
    model = llama3_8b(layers=1, max_verify_m=4, codec="q4_g64")
    visit = replace(model.visits[0], sibling_epochs=(("l0.q_proj", "l0.k_proj", "l0.v_proj"),))
    graph = build_cuda_graph_plan(lower(replace(model, visits=(visit,))))
    assert graph_topology(graph)["concurrent_windows"] > 0
    assert set(_parents(graph, "l0.q_rope")) == {"l0.q_proj"}
    assert set(_parents(graph, "l0.k_rope")) == {"l0.k_proj"}
    assert set(_parents(graph, "l0.pending_k")) == {"l0.k_rope", "l0.v_proj"}


@pytest.mark.parametrize("m", [1, 4])
def test_full_decode_children_and_scratch_order(m):
    for spec in decode_helpers.models()[:2]:
        receipt = graph_planning.topology(spec, m)
        assert receipt["baseline"]["concurrent_windows"] == 0 < receipt["concurrent_windows"]
        assert receipt["max_width"] == 2 and receipt["removed_join_edges"] > 0
        graph, ops = graph_planning._decode_plan(spec, m, True)
        assert receipt["node_count"] == len(ops) + 1
        assert ops[-1].op_id == "logits"
        previous, producer = {}, {}
        for op in ops:
            parents = _parents(graph, op.op_id)
            lane = graph_planning._lane(op)
            if lane in previous:
                assert previous[lane] in parents
            assert {producer[t] for t in op.inputs if t in producer} <= parents.keys()
            previous[lane] = op.op_id
            producer.update({t.name: op.op_id for t in op.outputs})


def test_abba_uses_only_graph_replay_and_cuda_event_times():
    calls = []

    def session(label, us):
        def replay(rcb):
            calls.append((label, rcb))
            return SimpleNamespace(gpu_us=us)
        return SimpleNamespace(launch_round=replay)
    receipt = graph_planning._abba(session("A", 2000), session("B", 1000), b"controls", 2)
    assert calls == [(letter, b"controls") for letter in "ABBAABBA"]
    assert receipt["speedup"] == 2 and receipt["delta_pct"] == -50
