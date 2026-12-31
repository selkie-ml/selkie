"""Finite template alternatives. Only unconditional equalities enter congruence closure."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from marshal import dumps
from math import fsum, isfinite

from ..algebra.fidelity import FidelityTier
from ..contracts import VerificationError, require
from ..dsl import AlgebraicRewriteWitness, ExecutionMode, ObservableContract
from ..ir import OpNode, WeightSpec
from ..ops import OpKind as K
from . import causal_slice
from .prefusion import (PrefusionRewrite, SemanticPrecondition, _canonical, check_rewrite_legality,
                        meet_preconditions, precondition_covers)

MAX_ROUNDS = 4
MAX_NODES = 256
MAX_REALIZATIONS = 64
MAX_PROPOSALS_PER_KEY = 512
MAX_EXACT_SHARED_VARS = 8
MAX_COORDINATED_PASSES = 4


def _limit(n, cap, name, minimum=1):
    require(type(n) is int and minimum <= n <= cap, f"invalid or exceeded {name} limit")


def bounded_proposals(proposals, *, key=None):
    """Count interleaved proposals per source key without changing their order."""
    counts = defaultdict(int)
    for proposal in proposals:
        owner = key(proposal) if key is not None else None
        counts[owner] += 1
        _limit(counts[owner], MAX_PROPOSALS_PER_KEY, "proposal")
        yield proposal


def select_owner_witnesses(admitted, *, key=None, allow_real_exact_bounded_fp=False):
    """Prefer the first locally verified incumbent for each operand and physical owner.

    The enclosing pass still has to reconstruct and certify the complete schedule.
    """
    require(type(allow_real_exact_bounded_fp) is bool, "invalid precision policy")
    operands, owners, selected = set(), set(), []
    for w in bounded_proposals(admitted, key=key):
        require(type(w) is AlgebraicRewriteWitness and w.cost_gate is not None
                and w.cost_gate.admitted, "missing local receipt")
        if not allow_real_exact_bounded_fp:
            require(w.fidelity is FidelityTier.EXACT_0ULP and w.envelope == 0, "inexact witness")
        if w.operand in operands or w.slot and w.slot in owners:
            continue
        operands.add(w.operand)
        owners.add(w.slot)
        selected.append(w)
    return tuple(selected)


def check_exact_witness(rule, *, established, required, fidelity=FidelityTier.EXACT_0ULP,
                        envelope=0., **guards):
    require(fidelity is FidelityTier.EXACT_0ULP and type(envelope) in (float, int)
            and envelope == 0, "exact fidelity and zero envelope required")
    require(type(established) is SemanticPrecondition and type(required) is SemanticPrecondition
            and precondition_covers(established, required), "missing semantic precondition")
    if isinstance(rule, AlgebraicRewriteWitness):
        require(rule.fidelity is FidelityTier.EXACT_0ULP and rule.envelope == 0, "inexact witness")
        rule = rule.rule_id.value
    if isinstance(rule, PrefusionRewrite):
        meta = dict(rule.metadata)
        require(len(meta) == len(rule.metadata) and meta.get("envelope", 0) == 0,
                "ambiguous or inexact metadata")
        require(type(rule.precondition) is SemanticPrecondition
                and precondition_covers(established, rule.precondition), "missing rewrite precondition")
        name = rule.rule
    else:
        meta, name = {}, rule
    require(type(name) is str and name, "missing rewrite rule")
    if "gamma" in name.lower() and "fold" in name.lower():
        group = meta.get("group_size", guards.get("group_size", 1))
        require(type(group) is int and group == 1,
                "gamma folding requires group size one")
        require(all(tag not in str(meta.get(k, guards.get(k, ""))).lower()
                    for k in ("codec", "scale_dtype") for tag in ("mxfp8", "e8m0")),
                "unsupported gamma scale")
    ok, reason = check_rewrite_legality(rule, established=established, required=required, **guards)
    require(ok, reason)


@dataclass(frozen=True, slots=True)
class ENode:
    op: str
    children: tuple[int, ...]
    attrs: tuple[tuple[str, object], ...] = ()
    type_key: str = ""
    effect_key: str = ""
    # Python numeric equality conflates signed zero and also bool/int/float.
    _attr_key: bytes = field(init=False, repr=False)

    def __post_init__(self):
        require(type(self.op) is str and self.op and type(self.children) is tuple
                and all(type(i) is int and i >= 0 for i in self.children)
                and type(self.type_key) is str and type(self.effect_key) is str
                and type(self.attrs) is tuple and all(type(pair) is tuple and len(pair) == 2
                    and type(pair[0]) is str for pair in self.attrs)
                and len(dict(self.attrs)) == len(self.attrs),
                "invalid node")
        object.__setattr__(self, "_attr_key", dumps(_canonical(self.attrs), 2))
        try:
            hash(self)
        except TypeError as exc:
            raise VerificationError("mutable node descriptor") from exc


@dataclass(frozen=True, slots=True)
class EClass:
    parent: int
    nodes: frozenset[ENode]
    users: frozenset[int] = frozenset()
    facts: SemanticPrecondition = SemanticPrecondition()


@dataclass(frozen=True, slots=True)
class Realization:
    outputs: tuple[str, ...]
    requires: SemanticPrecondition
    witness: object | None = None
    footprint: object | None = None
    cost_us: float = 0.
    shared_producers: frozenset[str] = frozenset()
    label: str = ""

    def __post_init__(self):
        require(type(self.requires) is SemanticPrecondition and type(self.outputs) is tuple
                and self.outputs and all(type(x) is str and x for x in self.outputs)
                and len(set(self.outputs)) == len(self.outputs)
                and isfinite(self.cost_us) and self.cost_us >= 0, "invalid realization")


def _order(edges):
    try:
        order = tuple(TopologicalSorter(edges).static_order())
    except CycleError as exc:
        raise VerificationError("cyclic template") from exc
    _limit(len(order), MAX_NODES, "node", 0)
    return order


class TemplateChoiceDAG:
    """One template key. Rebuild affected parents transactionally after each union."""

    def __init__(self, *, max_rounds=MAX_ROUNDS, established=SemanticPrecondition()):
        _limit(max_rounds, MAX_ROUNDS, "round")
        require(type(established) is SemanticPrecondition, "missing established facts")
        self._max_rounds = max_rounds
        self._rounds = self._proposals = 0
        self._classes = []
        self._memo = {}
        self._choices = []
        self._established = established

    @property
    def classes(self):
        return tuple(self._classes)

    @property
    def realizations(self):
        return tuple(self._choices)

    @property
    def incumbent(self):
        return self._choices[0] if self._choices else None

    def next_round(self):
        _limit(self._rounds + 1, self._max_rounds, "round")
        self._rounds += 1

    def _propose(self):
        _limit(self._proposals + 1, MAX_PROPOSALS_PER_KEY, "proposal")
        self._proposals += 1

    def find(self, i):
        _limit(i, len(self._classes) - 1, "class index", 0)
        while self._classes[i].parent != i:
            i = self._classes[i].parent
        return i

    def add(self, node: ENode, *, facts=SemanticPrecondition()):
        self._propose()
        require(type(node) is ENode and type(facts) is SemanticPrecondition, "invalid node or facts")
        # Children must already exist. A forward edge cannot be inserted.
        node = replace(node, children=tuple(map(self.find, node.children)))
        if node in self._memo:
            return self._memo[node]
        i = len(self._classes)
        _limit(i + 1, MAX_NODES, "node")
        self._classes.append(EClass(i, frozenset((node,)), facts=facts))
        self._memo[node] = i
        for child in set(node.children):
            c = self._classes[child]
            self._classes[child] = replace(c, users=c.users | {i})
        return i

    def project(self, source, index, *, type_key=""):
        require(type(index) is int and index >= 0, "invalid output position")
        return self.add(ENode("project", (source,), (("index", index),), type_key))

    def union(self, a, b, *, contextual=False):
        self._propose()
        require(contextual is False, "contextual dead work cannot be unioned")
        classes, memo = self._classes.copy(), self._memo.copy()

        def root(i):
            while classes[i].parent != i:
                i = classes[i].parent
            return i

        pending = [(self.find(a), self.find(b))]
        while pending:
            left, right = sorted(map(root, pending.pop()))
            if left == right:
                continue
            x, y = classes[left], classes[right]
            require(len({(n.type_key, n.effect_key) for n in x.nodes | y.nodes}) == 1,
                    "incompatible type or effect")
            require(len({dict(n.attrs).get("index") for n in x.nodes | y.nodes
                         if n.op == "project"}) <= 1, "incompatible output positions")
            classes[left] = EClass(left, x.nodes | y.nodes, x.users | y.users,
                                   meet_preconditions(x.facts, y.facts))
            classes[right] = EClass(left, frozenset())
            for node in y.nodes:
                memo[node] = left
            # Only parents of the retired root can change their canonical keys.
            for user in sorted(y.users):
                u = root(user)
                dirty = classes[u]
                nodes = set()
                for old in dirty.nodes:
                    node = replace(old, children=tuple(map(root, old.children)))
                    if old != node:
                        memo.pop(old, None)
                        other = memo.setdefault(node, u)
                        if root(other) != u:
                            pending.append((u, other))
                    nodes.add(node)
                classes[u] = replace(dirty, nodes=frozenset(nodes))
        edges = {i: {v for n in c.nodes for v in n.children}
                 for i, c in enumerate(classes) if i == c.parent}
        _order(edges)
        users = defaultdict(set)
        for u, children in edges.items():
            for child in children:
                users[child].add(u)
        for i in edges:
            classes[i] = replace(classes[i], users=frozenset(users[i]))
        self._classes, self._memo = classes, memo
        return root(a)

    def add_realization(self, choice: Realization, **guards):
        """The first legal realization establishes the incumbent and ordered ports."""
        self._propose()
        _limit(len(self._choices) + 1, MAX_REALIZATIONS, "realization")
        require(type(choice) is Realization and (not self.incumbent
                or choice.outputs == self.incumbent.outputs), "incompatible output order")
        witness = choice.witness
        if isinstance(witness, PrefusionRewrite):
            require(witness.outputs == choice.outputs, "wrong witness ports")
        require(witness is None or type(witness) in (PrefusionRewrite, AlgebraicRewriteWitness),
                "unknown witness")
        rule = witness or choice.label or "identity"
        check_exact_witness(rule, established=self._established, required=choice.requires, **guards)
        self._choices.append(choice)

    def select(self, graph_for, seeds, **options):
        """Recompute demand in each alternative's own graph. Ties keep the incumbent."""
        require(self.incumbent is not None, "no verified incumbent")
        if not isinstance(seeds, Mapping):
            seeds = tuple(seeds)
        best = None
        for choice in self._choices:
            demand = propagate_demand_lattice(graph_for(choice), seeds, **options)
            if best is None or choice.cost_us < best[0].cost_us:
                best = choice, demand
        return best


@dataclass(frozen=True, slots=True)
class DemandState:
    row_mask: int = 0
    segment_mask: int = 0
    history_mask: int = 0
    obs_mask: int = 0

    def __post_init__(self):
        require(all(type(x) is int and x >= 0 for x in (
            self.row_mask, self.segment_mask, self.history_mask, self.obs_mask)), "invalid demand")

    def join(self, other):
        return DemandState(self.row_mask | other.row_mask, self.segment_mask | other.segment_mask,
                           self.history_mask | other.history_mask, self.obs_mask | other.obs_mask)

    def meet(self, other):
        return DemandState(self.row_mask & other.row_mask, self.segment_mask & other.segment_mask,
                           self.history_mask & other.history_mask, self.obs_mask & other.obs_mask)


def component_closure(demand, segments=(32, 32, 64), *, channel_align=64, locked_vocab=0,
                      codec="bf16", unproved_panels=False):
    """Close projection rows over connected channel panels using the source transfer."""
    require(len(demand) == len(segments) > 0 and all(type(m) is int and m >= 0 for m in demand)
            and all(type(s) is int and s > 0 for s in segments), "invalid projection")
    c = ObservableContract("prefill_chunk", max(1, max(demand).bit_length()),
                           channel_align=channel_align, unproved_panels=unproved_panels)
    w = WeightSpec("w", (sum(segments), channel_align), codec)
    attrs = dict(segments=segments, codec=codec)
    op = OpNode("projection", K.Linear, ("x",), (), ("w",), attrs=tuple(attrs.items()))
    return causal_slice._writes(op, attrs, tuple(demand), c, {"w": w}, (), locked_vocab)


def propagate_demand_lattice(graph, seeds=(), *, checks=(), scores=(), aliases=(), diagnostics=(),
                             commits=(), full=None, support=None, contract=None, weights=None,
                             locked_vocab=None, pending=None, max_rounds=2):
    """Backward closure for output -> inputs edges or ordered SSA operations.

    An explicit None support on an edge means unknown. A finite top must then
    be supplied. Absent edges transfer all demand. Named roots accept row
    masks or complete demand states. Commit masks follow pending port order.
    """
    _limit(max_rounds, MAX_ROUNDS, "round")
    live = defaultdict(DemandState)
    abstract = isinstance(graph, Mapping)
    _limit(len(graph), MAX_NODES, "node", 0)
    if abstract:
        edges = {x: tuple(xs) for x, xs in graph.items()}
        order = _order(edges)
    else:
        require(type(contract) is ObservableContract and all(type(o) is OpNode for o in graph),
                "expected a contract and SSA nodes")
        c = contract
        outputs = [t.name for o in graph for t in o.outputs]
        defined = set(outputs)
        require(len(defined) == len(outputs), "duplicate SSA definition")
        seen = set()
        for op in graph:
            require(not (defined.intersection(op.inputs) - seen), "cyclic or unordered SSA graph")
            for t in op.outputs:
                seen.add(t.name)
                if c.full or c.finite_scope == "all" and t.dtype.startswith(("f", "bf")):
                    live[t.name] = DemandState(c.all)
            if op.op is K.StochasticSelect and (c.mode != ExecutionMode.PREFILL_CHUNK or c.final):
                mask = c.all if c.parents or c.mode == ExecutionMode.DECODE_STEP else c.tail(c.last)
                for x in op.inputs:
                    live[x] = live[x].join(DemandState(mask))
        if outputs and c.mode in (ExecutionMode.DECODE_STEP, ExecutionMode.SPECULATIVE_VERIFY_TREE):
            live[outputs[-1]] = DemandState(c.all)
        if outputs and c.mode in (ExecutionMode.TRAIN_FWD_BWD, ExecutionMode.EVAL_LOSS_ONLY):
            live[outputs[-1]] = live[outputs[-1]].join(DemandState(c.active))
        coupled = set(c.coupled)
        routes = {t.name for o in graph if o.op is K.TopKRouter
                  and (o.op_id in coupled or dict(o.attrs).get("lpt")) for t in o.outputs}
        coupled.update(o.op_id for o in graph if o.op is K.GroupedMoE and routes.intersection(o.inputs))
        lags = dict(c.max_lags)
    commit_roots = tuple(commits.items() if isinstance(commits, Mapping) else commits)
    for roots in (seeds, checks, scores, aliases, diagnostics, commit_roots,
                  contract.roots if contract else ()):
        for x, value in roots.items() if isinstance(roots, Mapping) else roots:
            d = value if isinstance(value, DemandState) else DemandState(value)
            require(contract is None or not d.row_mask & ~contract.all, "row outside contract")
            require(full is None or full.meet(d) == d, "demand outside lattice")
            live[x] = live[x].join(d)
    if abstract:
        _limit(len(set(order) | live.keys()), MAX_NODES, "node", 0)
    commit_masks = {x: live[x].row_mask for x, _ in commit_roots}

    def sweep():
        if abstract:
            for x in reversed(order):
                d = live[x]
                if d == DemandState():
                    continue
                for child in edges.get(x, ()):
                    mask = support.get((x, child), d) if support is not None else d
                    if mask is None:
                        require(type(full) is DemandState, "unknown support needs finite top")
                        incoming = full
                    else:
                        incoming = d.meet(mask)
                    live[child] = live[child].join(incoming)
            return
        for op in reversed(graph):
            attrs = dict(op.attrs)
            names = tuple(t.name for t in op.outputs)
            d = tuple(live[x].row_mask for x in names)
            if op.op is K.RegionEpoch and not attrs["disjoint_effects"]:
                d = (c.all,) * len(d)
            if op.op is K.Linear and len(d) > 1 and (not weights or op.weights[0] not in weights):
                attrs["lpt"] = True  # Unknown panel support.
            closed = causal_slice._writes(op, attrs, d, c, weights, coupled, locked_vocab)
            combined = DemandState()
            for x, mask in zip(names, closed, strict=True):
                live[x] = live[x].join(DemandState(mask))
                combined = combined.join(live[x])
            ports = ()
            if op.op is K.TreeVerifyCommit:
                ports = (tuple(commit_masks.get(x, c.all) for x in op.inputs[5:])
                         if pending is None else pending)
                require(len(ports) == len(op.inputs) - 5 and all(type(m) is int and
                        0 <= m <= c.all for m in ports), "invalid pending masks")
            try:
                reads = causal_slice._transfer(op, attrs, closed, c, ports, lags.get(op.op_id))
            except ValueError:
                reads = (c.all if any(closed) else 0,) * len(op.inputs)
            for x, mask in zip(op.inputs, reads, strict=True):
                if mask or combined != DemandState():
                    live[x] = live[x].join(replace(combined, row_mask=mask))

    for _ in range(max_rounds):
        previous = live.copy()
        sweep()
        if live == previous:
            break
    # Reverse topological order and idempotent component closure suffice
    # even with a single sweep. A second pass normally only checks stability.
    return dict(live)


def extract_shared_producers(producer_costs, consumers, *, max_exact_vars=MAX_EXACT_SHARED_VARS,
                             max_passes=MAX_COORDINATED_PASSES):
    """Minimize fixed charges plus independent menu costs conditional on each active set."""
    _limit(max_exact_vars, MAX_EXACT_SHARED_VARS, "exact variable", 0)
    _limit(max_passes, MAX_COORDINATED_PASSES, "coordinated pass")
    options = tuple(bounded_proposals(consumers))
    if len(producer_costs) > max_exact_vars:
        # Standalone exposure needs no device cost tables.
        from .fusion_cost import select_coordinated_producers
        return (*select_coordinated_producers(
            producer_costs, options, max_passes=max_passes), "coordinated")
    require(all(isfinite(v) and v >= 0 for v in producer_costs.values()), "invalid producer cost")
    bits = {p: 1 << i for i, p in enumerate(sorted(producer_costs))}
    menus, seen = defaultdict(list), set()
    for o in options:
        key = o.consumer, o.option
        require(key not in seen and isfinite(o.cost_us) and o.cost_us >= 0
                and o.producers <= bits.keys(), "invalid consumer option")
        seen.add(key)
        menus[o.consumer].append((o.cost_us, o.option, sum(bits[p] for p in o.producers)))
    order = sorted(menus)
    rows = [sorted(menus[c]) for c in order]
    best = None
    for mask in range(1 << len(bits)):
        active = frozenset(p for p in bits if mask & bits[p])
        fixed = fsum(producer_costs[p] for p in active)
        if best is not None and fixed >= best[2]:
            continue
        chosen = []
        for row in rows:
            for price, label, need in row:
                if not need & ~mask:
                    chosen.append((price, label))
                    break
            else:
                break
        else:
            total = fixed + fsum(v for v, _ in chosen)
            if best is None or total < best[2]:
                best = active, dict(zip(order, (s for _, s in chosen))), total
    return (*best, "exact")
