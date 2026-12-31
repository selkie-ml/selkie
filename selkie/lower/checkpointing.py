"""Activation lifetimes, protected replay regions and trunk checkpoint scheduling."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate

from ..autodiff import (RematPlan, ShardingPlan, TrainingGraph, _advance_ids, _internal_residual_map,
                        _revolve_visits, default_protected_remat_ops)
from ..dsl import _tensor_bytes
from ..hw_knowledge import HardwareKnowledge
from ..model_sim import resolve_profile
from ..ops import OpKind
from ..target import TargetProfile
from ..train_sim import (_Ref, _default_activation_budget, _forward_costs, _graph_fingerprint,
                         _layout, _saved_bytes)
from .revolve import (_kv_witness, build_revolve_schedule, select_revolve_slots,
                      verify_revolve_trace)
from .sharding import valid


@dataclass(frozen=True, slots=True)
class LivenessReport:
    """Inclusive intervals on the concatenated forward/VJP tape, indexed from zero."""
    intervals: tuple[tuple[str, int, int], ...]
    live_bytes: tuple[int, ...]
    peak_step: int
    peak_act_bytes: int


class _Tape:
    def __init__(self, graph, cp, data):
        ops = self.ops = graph.forward_ops
        protected = set(default_protected_remat_ops(graph, preserve_routing_exact=True))
        self.protected_idx = frozenset(i for i, op in enumerate(ops) if op.op_id in protected)
        # A stateless K/V alias may be reconstructed from its projections.
        tensors, self.kv_proofs = {}, {}
        no_replay = set(self.protected_idx)
        n = len(ops)
        steps = n + len(graph.backward_ops)
        ids = {op.op_id: i for i, op in enumerate(ops)}
        size = self.size = {}
        born = self.born = {}
        last = self.last = {}
        for i, op in enumerate(ops):
            if op.op is OpKind.KVQuantCommit:
                proof = _kv_witness(op, tensors)
                if proof is None:
                    no_replay.add(i)
                self.kv_proofs[op.op_id] = proof
            for x in op.inputs:
                if x in born:
                    last[x] = i
            for j, t in enumerate(op.outputs):
                tensors[t.name] = t
                # Sizes are in global units until the final division. The
                # vocabulary tower and scalar losses are local to every replica.
                replicated = not t.shape or (op.op is OpKind.EmbeddingLookup and j > 0)
                size[t.name] = _tensor_bytes(t) * (data if replicated else 1)
                born[t.name] = last[t.name] = i
        self.no_replay = frozenset(no_replay)
        # Private buffers have tagged identities even if a primal already
        # uses the conventional display name. Preserve public string labels.
        self.labels = {name: name for name in born}
        labels = set(born)

        def private(kind, name):
            key = (kind, name)
            if key not in self.labels:
                label = kind + "." + name
                while label in labels:
                    label = "_" + label
                labels.add(label)
                self.labels[key] = label
            return key

        self.forward_end = last.copy()
        self.reverse = [None] * n
        self.internal = [[] for _ in ops]
        grad_birth = [0] * steps
        for k, op in enumerate(graph.backward_ops, n):
            self.reverse[ids[op.fwd_op_id]] = k
            for x in op.saved:
                last[x] = k
            # A fan-out has one cotangent buffer, accumulated from its first write.
            for grad in (*op.grad_inputs, *op.grad_outputs):
                primal = grad.removeprefix("d.")
                x = private("d", primal)
                if x not in born:
                    born[x] = k
                    size[x] = size[primal]
                    if primal != "loss":
                        grad_birth[k] += size[x]
                last[x] = k
        # A fused kernel's private saves need not have the lifetime of its output.
        # Regenerate the SwiGLU sigmoid in FP32 from the saved gate and up.
        # The packed MoE pool already includes its expert intermediates.
        pools = _saved_bytes(graph, cp)
        typed = {b.fwd_op_id: b.saved_residuals for b in graph.backward_ops}
        for op_id, label in _internal_residual_map(graph).items():
            i = ids[op_id]
            x = ops[i].outputs[0].name
            count = max(pools.get(x, 0), sum(map(_tensor_bytes, typed[op_id])))
            key = ("internal", x)
            self.labels[key] = label
            size[key], born[key], last[key] = count, i, self.reverse[i]
            self.internal[i].append(key)
        self.saved = tuple(x for x in born if born[x] < n <= last[x])
        delta = [0] * (steps + 1)
        for x, i in born.items():
            delta[i] += size[x]
            delta[last[x] + 1] -= size[x]
        live = tuple(accumulate(delta[:-1]))
        peak = max(live)
        self.report = LivenessReport(tuple((self.labels[x], i, last[x]) for x, i in born.items()),
                                     live, live.index(peak), peak)
        self.grad_birth = grad_birth
        self.trunk = []
        self.loop = set()
        self.carriers = set()
        visits = [v for v in graph.spec.visits if v.ops]
        packs = Counter(v.shared_pack_id for v in visits)
        for v in visits:
            start = ids[v.ops[0].op_id]
            self.trunk.append(start)
            if packs[v.shared_pack_id] > 1:
                self.loop.add(start)
        if visits:
            self.trunk.append(ids[visits[-1].ops[-1].op_id] + 1)
        self.cuts = sorted({0, n, *self.trunk})


@lru_cache(12)
def _tape(ref, cp=1, data=1):
    return _Tape(ref.graph, cp, data)


def analyze_liveness(graph: TrainingGraph) -> LivenessReport:
    """Count SSA values, internal saves and activation gradients in the primal dtype.

    Inputs supplied by the caller and persistent weight/gradient storage are external.
    """
    return _tape(_Ref(graph)).report


_ATTN = {OpKind.GQAAttention, OpKind.SparseIndexerAttention}
_MOE = {OpKind.GroupedMoE}
_SELECT = {"selective_attn": _ATTN, "selective_moe": _MOE, "selective": _ATTN | _MOE}


@dataclass(frozen=True, slots=True)
class _Edge:
    stop: int
    peak: int
    freed: int = 0
    replay: tuple[int, ...] = ()
    dropped: tuple[str | tuple[str, str], ...] = ()


def _region(tape, start, stop, select, keep=()):
    """Replay a closed slice just before its first VJP. Keep all escaping values."""
    ops, size = tape.ops, tape.size
    rev = next((k for k in reversed(tape.reverse[start:stop]) if k is not None), None)
    if rev is None:
        return None
    drop = set()
    for i in range(start, stop):
        op = ops[i]
        if i not in tape.no_replay and (select is None or op.op in select):
            drop.update(t.name for t in op.outputs
                        if tape.forward_end[t.name] < stop and tape.last[t.name] >= rev)
            drop.update(tape.internal[i])
    drop.difference_update(keep)
    if not drop:
        return None
    # Unsaved temporaries (e.g. pre-commit K/V) force their producers into the
    # closure. An input outside the region must still be resident at replay.
    replay = {tape.born[x] for x in drop}
    end = {}
    for i in range(stop - 1, start - 1, -1):
        if i in replay:
            for x in ops[i].inputs:
                if x in tape.born and (x in drop or tape.last[x] < rev):
                    p = tape.born[x]
                    if p < start or p in tape.no_replay:
                        return None
                    replay.add(p)
                    end.setdefault(x, i)
    # Replay happens before the first VJP creates its output gradients.
    live = tape.report.live_bytes
    freed = sum(size[x] for x in drop)
    base = live[rev] - tape.grad_birth[rev] - freed
    delta = [0] * (stop - start + 1)
    for i in replay:
        for t in ops[i].outputs:
            x = t.name
            delta[i - start] += size[x]
            if x not in drop:
                delta[end.get(x, i) + 1 - start] -= size[x]
        for x in tape.internal[i]:
            if x in drop:
                delta[i - start] += size[x]
    peak = base + max(accumulate(delta))
    # Forward frees dropped values at their last forward read. Following replay,
    # original VJP live sets are restored for the entire region.
    release = [0] * (stop - start + 1)
    for x in drop:
        when = tape.forward_end[x] + 1 if x in tape.forward_end else tape.born[x]
        release[when - start] += size[x]
    peak = max(peak, max(live[i] - saving for i, saving in
                         zip(range(start, stop), accumulate(release))))
    peak = max(peak, max(live[k] for k in tape.reverse[start:stop] if k is not None))
    return _Edge(stop, peak, freed, tuple(sorted(replay)), tuple(drop))


def _keep(tape, i):
    live, k = tape.report.live_bytes, tape.reverse[i]
    return _Edge(i + 1, max(live[i], live[k]) if k is not None else live[i])


def _auto_edges(tape, edges):
    """Summarize all cuts with one forward scan per start and one reverse scan per stop.

    A forward save becomes removable immediately after its last forward use,
    regardless of how far the cut will extend. Private saves disappear at birth.
    Only visit boundaries may cross visits.
    """
    ops, size, live = tape.ops, tape.size, tape.report.live_bytes
    n = len(ops)
    trunk = set(tape.trunk)
    peaks = [{} for _ in range(n + 1)]
    internal = [0 if i in tape.no_replay else sum(size[x] for x in row)
                for i, row in enumerate(tape.internal)]
    for left, right in zip(tape.cuts, tape.cuts[1:]):
        for start in range(left, right):
            end = tape.trunk[-1] if start in trunk and start < tape.trunk[-1] else right
            release = Counter()
            peak = freed = 0
            for i in range(start, end):
                freed += release[i] + internal[i]
                peak = max(peak, live[i] - freed)
                for t in ops[i].outputs:
                    if i not in tape.no_replay and tape.last[t.name] >= n:
                        release[tape.forward_end[t.name] + 1] += size[t.name]
                if i < right or i + 1 in trunk:
                    peaks[i + 1][start] = peak

    # Walk each replay backwards. Pending temporaries must be regenerated
    # inside the cut. At each step subtract the bytes of all dropped saves
    # produced *later*, since they have not yet been rebuilt at that step.
    for stop, starts in enumerate(peaks):
        if not starts:
            continue
        rev = None
        pending, added = set(), []
        freed = temporary = replay_peak = backward_peak = 0
        for i in range(stop - 1, min(starts) - 1, -1):
            k = tape.reverse[i]
            if k is not None:
                if rev is None:
                    rev = k
                backward_peak = max(backward_peak, live[k])
            if rev is None:
                continue
            op = ops[i]
            drop = internal[i]
            unused = needed = 0
            for t in op.outputs:
                x = t.name
                if i not in tape.no_replay and tape.forward_end[x] < stop and tape.last[x] >= rev:
                    drop += size[x]
                elif x in pending:
                    pending.remove(x)
                    needed += size[x]
                else:
                    unused += size[x]
            if drop or needed:
                if i in tape.no_replay:
                    # Every earlier start would need this same forbidden producer.
                    break
                added.append(i)
                replay_peak = max(replay_peak, temporary + unused - freed)
                temporary -= needed
                freed += drop
                for x in op.inputs:
                    if x in tape.born and tape.last[x] < rev and x not in pending:
                        pending.add(x)
                        temporary += size[x]
            if i in starts and freed and not pending:
                peak = max(starts[i], backward_peak, live[rev] - tape.grad_birth[rev] + replay_peak)
                # For fixed stop, earlier starts only add producers. Store
                # the delta, then reconstruct the winning regions in full.
                edges[i].append(_Edge(stop, peak, freed, tuple(added)))
                added.clear()


@lru_cache(3)
def _edges(tape, policy):
    """Within a visit consider all operation cuts. Between visits, all trunk cuts."""
    edges = [[_keep(tape, i)] for i in range(len(tape.ops))]
    if policy == "auto":
        _auto_edges(tape, edges)
        return edges
    select = _SELECT.get(policy)
    for left, right in zip(tape.cuts, tape.cuts[1:]):
        for i in range(left, right):
            for j in range(i + 1, right + 1):
                edge = _region(tape, i, j, select)
                if edge:
                    edges[i].append(edge)
    return edges


def _lower_bound(priced, target):
    """Dual lower bound for pruning. Charge a common price per saved byte.

    Ignoring intermediate peak constraints yields a shortest path for each
    price. Intersect successive supporting lines to tighten the bound.
    """
    high = low = None
    rate = 0.
    costs = [0.] * (len(priced) + 1)
    sizes = [0] * (len(priced) + 1)
    # This bound only prunes provably dominated states. Limiting its work
    # cannot change the optimum, even for nearly collinear floating costs.
    for iteration in range(12):
        for i in reversed(range(len(priced))):
            best = float("inf")
            for e, _, ms in priced[i]:
                cost, size = ms + costs[e.stop], e.freed + sizes[e.stop]
                reduced = cost - rate * size
                if reduced < best:
                    best = reduced
                    costs[i], sizes[i] = cost, size
        point = costs[0], sizes[0]
        if sizes[0] == target or point == high or point == low or iteration == 11:
            break
        if sizes[0] < target:
            low = point
        else:
            high = point
        new = (sum(max(x[2] for x in opts) for opts in priced) + 1. if high is None else
               (high[0] - low[0]) / (high[1] - low[1]))
        if abs(new - rate) <= 1e-10 * rate:
            break
        rate = new
    return rate, [ms + rate * (target - size) for ms, size in zip(costs, sizes)]


@lru_cache(12)
def _bounds(tape, policy):
    """A region reduces every step in the nested suffix by exactly freed bytes."""
    edges = _edges(tape, policy)
    n = len(edges)
    floor = [0] * (n + 1)
    baseline = [0] * (n + 1)
    for i in reversed(range(n)):
        floor[i] = min(max(e.peak, floor[e.stop] - e.freed) for e in edges[i])
        baseline[i] = max(edges[i][0].peak, baseline[i + 1])
    return floor, baseline


@lru_cache(64)
def _optimize(tape, policy, budget, times):
    """Exact DP retaining nondominated (prefix savings, replay time) pairs."""
    edges = _edges(tape, policy)
    n = len(edges)
    floor, baseline = _bounds(tape, policy)
    priced = [[] for _ in edges]
    elapsed = [0.] * (n + 1)
    for i in reversed(range(n)):
        for e in edges[i]:
            extra = sum(times[p] for p in e.replay)
            if policy == "auto" and e.freed:
                elapsed[e.stop] += extra
                extra = elapsed[e.stop]
            priced[i].append((e, max(e.peak, floor[e.stop] - e.freed), extra))
    target = max(tape.report.live_bytes[n:]) - budget
    rate, bound = _lower_bound(priced, target) if target > 0 else (0., [0.] * (n + 1))
    # Seed an upper bound using the cheapest relaxed continuation that can
    # still meet the peak constraint at each cut.
    best, result, saved, i = 0., (), 0, 0
    while baseline[i] > budget + saved:
        e, _, extra = min((x for x in priced[i] if x[1] <= budget + saved),
                          key=lambda x: x[2] + max(0., bound[x[0].stop] - rate * (saved + x[0].freed)))
        best += extra
        if e.freed:
            result += ((i, e),)
        saved += e.freed
        i = e.stop
    states = [{} for _ in range(n + 1)]
    states[0][0] = (0., ())
    for i, options in enumerate(priced):
        if not states[i]:
            continue
        prior = best
        for saved, (ms, path) in sorted(states[i].items(), reverse=True):
            if ms >= prior:
                continue
            prior = ms
            if baseline[i] <= budget + saved:
                best, result = ms, path
                continue
            for e, need, extra in options:
                if need > budget + saved or ms + extra >= best:
                    continue
                dst = states[e.stop]
                total = saved + e.freed
                if ms + extra + bound[e.stop] - rate * total > best + 1e-10 * (1 + best):
                    continue
                if total not in dst or ms + extra < dst[total][0]:
                    dst[total] = (ms + extra, path + ((i, e),) if e.freed else path)
        states[i].clear()
    path = min((*states[n].values(), (best, result)), key=lambda x: x[0])[1]
    if policy == "auto":
        return tuple((i, _region(tape, i, e.stop, None)) for i, e in path)
    return path


@lru_cache(32)
def _fixed(tape, policy):
    regions = []
    cuts = tape.trunk
    if policy == "loop_boundary" and tape.carriers:
        # Rebuild shared pages once for the entire loop. Only the pass-entry
        # carriers need to survive the original forward.
        cuts = [i for k, i in enumerate(cuts)
                if not k or i not in tape.loop or cuts[k - 1] not in tape.loop]
    for i, j in zip(cuts, cuts[1:]):
        if policy == "loop_boundary" and i not in tape.loop:
            continue
        edge = _region(tape, i, j, _SELECT.get(policy),
                       tape.carriers if policy == "loop_boundary" else ())
        if edge:
            regions.append((i, edge))
    return tuple(regions)


def _visit_storage(tape, parts):
    """Project inclusive SSA lifetimes onto each local forward and reverse turn.

    The head runs inside the last turn. Protected producers run once on the
    original forward, with their outputs and private saves pinned across turns.
    """
    n = len(tape.ops)
    first, end = tape.trunk[0], tape.trunk[-1]
    pinned = {x for x in tape.size if first <= tape.born[x] < end
              and tape.born[x] in tape.protected_idx}
    boundaries = [{x for x, last in tape.forward_end.items()
                   if tape.born[x] < start <= last and x not in pinned}
                  for start in tape.trunk[:-1]]
    keep = pinned | boundaries[0] | {x for x in tape.saved if not first <= tape.born[x] < end}
    pinned.update(x for x in keep - boundaries[0] if tape.born[x] < first)
    size = {x: (s + parts - 1) // parts for x, s in tape.size.items()}
    boundary = max(sum(size[x] for x in row) for row in boundaries)
    permanent = sum(size[x] for x in pinned)
    live = tape.report.live_bytes
    prefix_reverse = [k for k in tape.reverse[:first] if k is not None]
    prefix_peak = max((*live[:first], *(live[k] for k in prefix_reverse)), default=0)
    workspace = (prefix_peak + parts - 1) // parts
    turns = {}
    for visit, (start, stop) in enumerate(zip(tape.trunk, tape.trunk[1:])):
        if stop == end:
            stop = n
        reverse = [k for k in tape.reverse[start:stop] if k is not None]
        first_vjp = min(reverse, default=len(live))
        last = max(reverse, default=stop - 1)
        row = []
        for x, birth in tape.born.items():
            if x in pinned or x in boundaries[visit]:
                continue
            if start <= birth < stop:
                row.append((birth, min(last, tape.last[x]), size[x]))
            elif n <= birth <= last and tape.last[x] >= first_vjp:
                row.append((max(birth, first_vjp), min(last, tape.last[x]), size[x]))
        # Model a current input boundary even when it aliases a restart.
        inputs = [(start, min(last, tape.last[x]), size[x]) for x in sorted(boundaries[visit])]
        delta = Counter()
        for birth, death, count in row + inputs:
            delta[birth] += count
            delta[death + 1] -= count
        steps = sorted(delta)
        usage = list(accumulate(delta[k] for k in steps))
        workspace = max(workspace, permanent + max(usage, default=0))
        forward = max((s for k, s in zip(steps, usage) if k < stop), default=0)
        turns[visit] = row, inputs, forward
    return keep, boundary, workspace, permanent, turns


def _revolve_plan(ref, tape, costs, budget, parts, sharding):
    graph = ref.graph
    visits = list(zip(tape.trunk, tape.trunk[1:]))
    if not visits:
        return None
    keep, boundary, workspace, permanent, turns = _visit_storage(tape, parts)
    slots = select_revolve_slots(budget, boundary, workspace, len(visits))
    if not slots:
        return None
    proofs = []
    for start, stop in visits:
        for op in tape.ops[start:stop]:
            if op.op is OpKind.KVQuantCommit:
                proof = tape.kv_proofs[op.op_id]
                if proof is None:
                    return None
                proofs.append(proof)
    protected = set(default_protected_remat_ops(graph))
    replay = _revolve_visits(graph, protected)
    forward = [turns[i][2] for i in range(len(visits))]
    while slots:
        actions = build_revolve_schedule(len(visits), slots, turn_recompute_ops_by_visit=replay)
        intervals = {}
        for step, action in enumerate(actions):
            if action.kind == "turn":
                row, inputs, _ = turns[action.visit_start]
                # Only a save or restore supplies the current boundary without a copy.
                shared = actions[step - 1].kind in ("save_slot", "restore_slot")
                intervals[action.visit_start] = row if shared else row + inputs
        report = verify_revolve_trace(
            actions, len(visits), slots, boundary_bytes=boundary, turn_workspace_bytes=workspace,
            visit_intervals=intervals, pinned_bytes=permanent, advance_workspace=forward,
            protected_op_ids=protected, kv_commit_op_ids=tuple(p.op_id for p in proofs),
            kv_identity_proofs=proofs)
        peak = report.modeled_reservation_bytes
        if peak <= budget:
            break
        slots -= 1
    else:
        return None
    extra_flops = extra_ms = 0
    for key in _advance_ids(replay, actions):
        flops, ms = costs[key]
        extra_flops += flops
        extra_ms += ms
    segments = (("fits", peak <= budget), ("tier", "revolve"), ("revolve_slots", slots),
                ("revolve_advances", report.advances), ("modeled_reservation_bytes", peak),
                ("logical_peak_size_desc_bytes", permanent + report.logical_peak_size_desc_bytes),
                ("logical_peak_birth_order_bytes", permanent + report.logical_peak_birth_order_bytes),
                ("kv_identity_proofs", tuple(proofs)), ("ranges", ()))
    checkpoints = tuple(tape.labels[x] for x in tape.born if x in keep)
    saved = sum((tape.size[x] + parts - 1) // parts for x in keep)
    # Outstanding microbatches retain the forward restart stack in addition to the saved root.
    first_turn = next(i for i, a in enumerate(actions) if a.kind == "turn")
    saved += boundary * sum(a.kind == "save_slot" and a.slot_idx != 0 for a in actions[:first_turn])
    return RematPlan("auto", checkpoints, (), peak, saved, extra_flops, extra_ms, segments,
                     _graph_fingerprint(ref), graph.batch_size, graph.seq_len, sharding, budget, report.actions)


def solve_remat(graph: TrainingGraph, profile: TargetProfile | HardwareKnowledge | str, *,
                policy: str = "auto", act_budget_bytes: int | None = None,
                sharding: ShardingPlan | None = None, moe_imbalance: float = .15,
                full_causal_attn: bool = False, registry=None) -> RematPlan:
    """Plan one global microbatch. The budget and returned sizes are per chip."""
    if policy not in {"none", "auto", "loop_boundary", "per_layer", *_SELECT}:
        raise ValueError(f"unknown checkpoint policy {policy!r}")
    s = _layout(graph, sharding or ShardingPlan())
    if not valid(graph, s):
        raise ValueError("illegal training partition for this microbatch, sequence or model")
    if policy == "auto" and act_budget_bytes is None:
        act_budget_bytes = _default_activation_budget(graph, profile, s)
    # The vocabulary tower is replicated over batch and context partitions
    # and retained whole by its owning pipeline stage. Only TP splits it.
    replicas = s.dp * s.fsdp * s.ep * s.cp * s.pp
    parts = replicas * s.tp
    budget = None if act_budget_bytes is None else act_budget_bytes * parts
    ref = _Ref(graph)
    # A context split crossing a chunk adds a boundary state. Other splits
    # can reuse the unpartitioned tape and its replay search.
    partial = s.cp > 1 and any(op.op is OpKind.GatedDeltaNet and
                               graph.seq_len % (s.cp * dict(op.attrs)["chunk_c"])
                               for op in graph.forward_ops)
    tape = _tape(ref, s.cp if partial else 1, replicas)
    peak = tape.report.peak_act_bytes
    path = ()
    optimize = budget is not None and policy not in ("none", "loop_boundary")
    if policy != "none" and (not optimize or peak > budget):
        costs = _forward_costs(graph, resolve_profile(profile), s, moe_imbalance=moe_imbalance,
                               full_causal_attn=full_causal_attn, registry=registry)
        for key, proof in tape.kv_proofs.items():
            if proof is not None:
                costs[key] = (0, 0.)
        if optimize:
            floor = _bounds(tape, policy)[0][0]
            if policy == "auto" and budget < floor:
                plan = _revolve_plan(ref, tape, costs, act_budget_bytes, parts, s)
                if plan is not None:
                    return plan
            # If no legal schedule fits, return the minimum native peak with
            # fits=False against the original budget.
            times = tuple(costs[op.op_id][1] for op in tape.ops)
            path = _optimize(tape, policy, max(budget, floor), times)
        else:
            path = _fixed(tape, policy)
    dropped, ids = set(), []
    if path:
        regions = dict(path)
        peak = freed = i = 0
        while i < len(tape.ops):
            edge = regions.get(i) or _keep(tape, i)
            peak = max(peak, edge.peak - freed)
            freed += edge.freed
            dropped.update(edge.dropped)
            ids.extend(tape.ops[p].op_id for p in edge.replay)
            i = edge.stop
    keep = tuple(x for x in tape.saved if x not in dropped)
    saved = sum(tape.size[x] for x in keep)
    segments = (("fits", budget is None or peak <= budget),
                ("ranges", tuple((i, e.stop) for i, e in path)))
    proofs = tuple(tape.kv_proofs[key] for key in ids if key in tape.kv_proofs)
    if proofs:
        segments += (("kv_identity_proofs", proofs),)
    return RematPlan(policy, tuple(tape.labels[x] for x in keep), tuple(ids), (peak + parts - 1) // parts,
                     (saved + parts - 1) // parts, sum(costs[x][0] for x in ids),
                     sum(costs[x][1] for x in ids), segments, _graph_fingerprint(ref),
                     graph.batch_size, graph.seq_len, s, act_budget_bytes)


def prune_dead_checkpoint_saves(remat_plan: RematPlan, sliced_plan) -> RematPlan:
    """Intersect a fixed checkpoint schedule with the admitted joint cone.

    A retained replay pulls its inputs back to the original checkpoints, even
    if the consuming VJP would not itself have saved those inputs. Keep the
    original resource estimates as upper bounds until the next pricing pass.
    A pruned schedule cannot masquerade as an unsliced training receipt.
    """
    from dataclasses import replace
    from ..contracts import require
    from ..verifier import verify_causal_slice_soundness

    cert = sliced_plan.certificate
    c = sliced_plan.contract
    graph = sliced_plan.training_graph
    require(type(graph) is TrainingGraph and remat_plan.batch_size == c.streams and
            remat_plan.seq_len == c.n, "checkpoint tape dimensions disagree")
    require(cert.training_fingerprint and remat_plan.graph_fingerprint == cert.training_fingerprint,
            "checkpoint schedule belongs to a different tape")
    # A matching fingerprint alone cannot certify a caller-edited save list.
    # Rebuild reachability and residuals against the actual dense training graph.
    verify_causal_slice_soundness(graph.spec, sliced_plan, c, cert)
    tape = _tape(_Ref(graph))
    replay = set(remat_plan.recompute_op_ids)
    live = set(cert.live_vjp)
    checkpoints = set(remat_plan.checkpoint_tensors)
    needed = {x for b in graph.backward_ops if b.fwd_op_id in live for x in b.saved
              if c.active or b.fwd_op_id != graph.forward_ops[-1].op_id
              or x not in (graph.forward_ops[-1].inputs[0], "byte_features")}
    if remat_plan.revolve_actions:
        # The unit of replay is the entire chain. A surviving trunk VJP
        # needs its restart inputs and all pinned producers on that chain.
        from ..autodiff import build_protected_remat_plan
        build_protected_remat_plan(graph, remat_plan)
        if any(op.op_id in live or any(t.name in needed for t in op.outputs)
               for visit in graph.spec.visits for op in visit.ops):
            return replace(remat_plan, graph_fingerprint="")
    require(tuple(op.op_id for op in graph.forward_ops if op.op_id in replay)
            == remat_plan.recompute_op_ids, "unknown or unordered replay")
    keep = set()
    retained = set()
    for i in reversed(range(len(graph.forward_ops))):
        op = graph.forward_ops[i]
        key = op.op_id
        requested = needed.intersection(t.name for t in op.outputs)
        if key in live:
            requested.update(tape.labels[x] for x in tape.internal[i])
        keep.update(requested & checkpoints)
        if requested - checkpoints:
            require(key in replay, "missing checkpoint or replay")
            retained.add(key)
            needed.update(op.inputs)
    ids = tuple(key for key in remat_plan.recompute_op_ids if key in retained)
    saves = tuple(x for x in remat_plan.checkpoint_tensors if x in keep)
    proofs = tuple(p for p in dict(remat_plan.segments).get("kv_identity_proofs", ()) if p.op_id in retained)
    return replace(remat_plan, checkpoint_tensors=saves, recompute_op_ids=ids,
                   graph_fingerprint="", segments=(("kv_identity_proofs", proofs),) if proofs else (),
                   revolve_actions=(),
                   saved_act_bytes=remat_plan.saved_act_bytes if saves else 0,
                   extra_flops=remat_plan.extra_flops if ids else 0,
                   extra_ms=remat_plan.extra_ms if ids else 0.)
