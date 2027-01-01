"""Decode graph ownership, scheduling and paired timing analysis."""
from statistics import median, quantiles
from types import SimpleNamespace

from .graph_runner import _ChildLaunch, build_cuda_graph_plan, graph_topology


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


def abba(row, a, b):
    blocks = [[fn() for fn in (a, b, b, a)] for _ in range(12)]
    row["blocks_us"] = blocks
    for arm, idx in (("base", 0), ("cand", 1)):
        samples = [(block[idx] + block[3 - idx]) / 2 for block in blocks]
        q1, mid, q3 = quantiles(samples, n=4, method="inclusive")
        row[arm + "_us"] = mid
        row[arm + "_iqr_us"] = q3 - q1
    row["delta_us"] = row["cand_us"] - row["base_us"]
    row["speedup"] = row["base_us"] / row["cand_us"]
    row["paired_speedup"] = median((a + d) / (b + c) for a, b, c, d in blocks)


def child_plan(spec, m, explicit=True):
    """Keep attention state on lane zero. Only pure branches use lane one."""
    epochs, ops = [], []
    for op in spec.ops:
        if op.op.value == "StochasticSelect":
            if op.inputs[0] != ops[-1][0].outputs[0].name:
                raise ValueError("unexpected logits boundary")
            break
        if op.state_writes:
            raise ValueError("mutable history in decode")
        lane = int(
            op.op_id.endswith(
                (
                    ".k_proj",
                    ".k_rope",
                    ".k_norm",
                    ".v_proj",
                    ".up_proj",
                    ".pending_k",
                    ".z",
                    ".index_q",
                )
            )
        )
        outputs = tuple(t.name for t in op.outputs)
        launch = _ChildLaunch(op.op_id, op.inputs, (*outputs, f"scratch_{lane}"))
        epochs.append(SimpleNamespace(ops=(launch,), concurrent=False))
        ops.append((op, lane))
    else:
        raise ValueError("missing logits boundary")
    model = SimpleNamespace(slots=(), wipe_slots=(), bucket_m=m, epochs=epochs)
    return build_cuda_graph_plan(model, arch="sm103", explicit_dag=explicit), ops


def activity_intervals(intervals):
    """Union GPU time so overlapping graph lanes do not hide idle intervals."""
    events = sorted(intervals)
    first = end = events[0][0]
    gaps = []
    for start, stop in events:
        if start > end:
            gaps.append(start - end)
        end = max(end, stop)
    span = end - first
    return {
        "activity_count": len(events),
        "span_us": span,
        "active_us": span - sum(gaps),
        "gap_count": len(gaps),
        "internal_gap_us": sum(gaps),
        "sub_us_gap_us": sum(g for g in gaps if g < 1),
        "max_gap_us": max(gaps, default=0),
    }
