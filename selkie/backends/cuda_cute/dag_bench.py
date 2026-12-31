"""Replay the same full fixed-input decode children under two edge policies.

Each lane has its own capture stream, private allocator pool and ordered
scratch resource. All child outputs remain live until both graphs close.
The two outer graphs share children and weights and never replay together.
"""
from contextlib import ExitStack
from statistics import median
from types import SimpleNamespace

from . import real_decode
from .graph_runner import (
    CudaGraphSession, CudaKernelBinding, _ChildLaunch, build_cuda_graph_plan, graph_topology,
)
from .real_cuda import episode, errors


def _lane(op):
    # Llama Q / KV and gate / up, Qwen3 key / value. Keep KV packing on
    # the secondary lane so a long relative projection needn't block it.
    return int(op.op_id.endswith((".k_proj", ".k_rope", ".v_proj", ".up_proj",
                                  ".value", ".pending_k")))


def _decode_plan(spec, m, explicit):
    if spec.name not in ("Llama-3-8B", "Qwen3-30B-A3B"):
        raise ValueError("uncertified child graph scratch ownership")
    ops, epochs = [], []
    for op in spec.ops:
        if op.op.value == "StochasticSelect":
            break
        if op.state_writes:
            raise ValueError("fixed-input graph requires immutable history")
        outputs = tuple(t.name for t in op.outputs)
        child = _ChildLaunch(op.op_id, op.inputs, (*outputs, f"__scratch_{_lane(op)}"))
        epochs.append(SimpleNamespace(ops=(child,), pre_barrier="NONE", concurrent=False))
        ops.append(op)
    else:
        raise ValueError("missing logits boundary")
    if op.inputs[0] != ops[-1].outputs[0].name:
        raise ValueError("unexpected logits boundary")
    plan = SimpleNamespace(slots=(), wipe_slots=(), bucket_m=m, epochs=epochs)
    return build_cuda_graph_plan(plan, explicit_dag=explicit), ops


def topology(spec, m):
    serial, ops = _decode_plan(spec, m, False)
    dag, _ = _decode_plan(spec, m, True)
    return dict(baseline=graph_topology(serial), dag=graph_topology(dag),
                **graph_topology(dag), model=spec.name, decode_children=len(ops),
                scope="outer child graph dependencies through logits, empty history")


def _abba(serial, dag, rcb, repeats):
    """Only native graph replay and the driver's CUDA event times enter ABBA."""
    trials = [[session.launch_round(rcb).gpu_us / 1000 for session in (serial, dag, dag, serial)]
              for _ in range(repeats)]
    a, b = (median(t[i] for t in trials for i in indices) for indices in ((0, 3), (1, 2)))
    return dict(abba_ms=trials, serial_ms=a, baseline_ms=a, dag_ms=b, speedup=a/b,
                delta_ms=b-a, delta_pct=100*(b/a-1))


def _capture(stack, ops, pools, streams, weights, state):
    import torch
    values = dict(state)
    children = {}
    for op in ops:
        lane = _lane(op)
        args = [values[key] for key in op.inputs if key in values]
        params = [weights[key] for key in op.weights if key in weights]
        child = torch.cuda.CUDAGraph(keep_graph=True)
        stack.callback(child.reset)
        with torch.cuda.stream(streams[lane]):
            child.capture_begin(pool=pools[lane].id)
            try:
                out = real_decode.dispatch(op, args, params, state)
            finally:
                child.capture_end()
        children[op.op_id] = child
        for desc, tensor in zip(op.outputs, out if isinstance(out, tuple) else (out,), strict=True):
            values[desc.name] = tensor
    return children, values


def _paired_episode(aux, aux_pool, primary_pool, row, spec, repeats):
    import torch
    m = row["m"]
    serial, ops = _decode_plan(spec, m, False)
    dag, _ = _decode_plan(spec, m, True)
    streams = (torch.cuda.current_stream(), torch.cuda.Stream())
    with torch.cuda.use_mem_pool(primary_pool):
        weights, state = real_decode.prepare(spec, m)
        eager = real_decode.decode(spec, weights, state)
        torch.cuda.synchronize()
    # Prime dispatch libraries and workspaces on both streams before capture.
    with torch.cuda.stream(streams[1]), torch.cuda.use_mem_pool(aux_pool):
        real_decode.decode(spec, weights, state)
        torch.cuda.synchronize()
    rcb = real_decode.controls(m)
    sessions = []
    with ExitStack() as stack:
        children, values = _capture(stack, ops, (primary_pool, aux_pool), streams, weights, state)
        output = values[ops[-1].outputs[0].name]

        def factory(node, pointer):
            return children[node.op_id]

        def check(node, session):
            return torch.allclose(output, eager, atol=1e-4, rtol=1e-4)

        for plan in (serial, dag):
            bindings = {n.op_id: CudaKernelBinding(n.grid, n.threads, 0, factory, check,
                                                  resource_plan_digest=plan.plan_digest)
                        for n in plan.nodes if n.op_id in children}
            session = CudaGraphSession(plan, driver=real_decode.ChildDriver(), kernel_bindings=bindings)
            sessions.append(stack.enter_context(session))
            session.launch_round(rcb)
        row.update(_abba(*sessions, rcb, repeats))
        # One untimed validation per policy. Poison the shared output so a
        # missing writer cannot pass by inheriting the other graph's logits.
        row["parity"] = {}
        with torch.cuda.use_mem_pool(primary_pool):
            for name, session in zip(("serial", "dag"), sessions):
                output.zero_()
                torch.cuda.synchronize()
                session.launch_round(rcb)
                row["parity"][name] = dict(errors(output, eager), passed=check(None, session))
        row["recaptures"] = sum(s.recaptures for s in sessions)
        row["nonfinite_count"] = sum(p["nonfinite_count"] for p in row["parity"].values())
        aux["nonfinite_count"] = row["nonfinite_count"]
    row.update(graph_verify_zero_u64=sum(s.wipe_receipt.verify_zero_status for s in sessions),
               graph_leaked_bytes=sum(s.wipe_receipt.leaked_bytes for s in sessions),
               graphs_detached=all(s.wipe_receipt.graph_destroyed and not s.driver.active
                                   for s in sessions))
    if (row["recaptures"] or not row["graphs_detached"]
            or not all(p["passed"] for p in row["parity"].values())):
        raise RuntimeError("decode graph mismatch, recapture or incomplete teardown")


def benchmark(row, pool, spec, repeats):
    """The outer episode owns weights, inputs, outputs and primary scratch.
    Run the secondary pool through the same independent scrub and leak gate.
    """
    if not real_decode.inventory(spec)["fits_vram"]:
        raise ValueError("model exceeds serving weight limit")
    row["auxiliary_pool"] = {}
    episode(row["auxiliary_pool"], _paired_episode, pool, row, spec, repeats, capture=True)
