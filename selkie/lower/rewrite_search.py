"""Finite template alternatives. Only unconditional equalities enter congruence closure."""
from collections import defaultdict, deque
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
from itertools import product
from marshal import dumps
from math import fsum, isfinite
from typing import Callable, Protocol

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

W53_MAX_ROUNDS = 8
W53_HARD_MAX_ROUNDS = 16
W53_MAX_ECLASSES = 256
W53_MAX_ENODES = 512
W53_HARD_MAX_ENODES = 2048
W53_MAX_APPROX_EDGES = 128
W53_MAX_PROPOSALS = 512
W53_HARD_MAX_PROPOSALS = 1024
W53_MAX_EXACT_SHARED_VARS_PER_CC = 10
W53_HARD_MAX_EXACT_SHARED_VARS_PER_CC = 12
W53_MAX_EXTRACT_STATES = 4096
TOP_DOMAIN = "TOP"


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


def _order(edges, limit=MAX_NODES):
    try:
        order = tuple(TopologicalSorter(edges).static_order())
    except CycleError as exc:
        raise VerificationError("cyclic template") from exc
    _limit(len(order), limit, "node", 0)
    return order


class TemplateChoiceDAG:
    """One template key. By default each union is its own transaction."""

    def __init__(self, *, max_rounds=MAX_ROUNDS, established=SemanticPrecondition(),
                 max_nodes=MAX_NODES, max_proposals=MAX_PROPOSALS_PER_KEY,
                 allow_cycles=False, batch_rebuild=False, max_enodes=None,
                 max_approx_edges=W53_MAX_APPROX_EDGES):
        extended = allow_cycles or batch_rebuild
        _limit(max_rounds, W53_HARD_MAX_ROUNDS if extended else MAX_ROUNDS, "round")
        ceiling = W53_HARD_MAX_ENODES if extended else MAX_NODES
        _limit(max_nodes, ceiling, "node")
        if max_enodes is not None:
            _limit(max_enodes, ceiling, "enode")
        _limit(max_proposals, W53_HARD_MAX_PROPOSALS if extended else MAX_PROPOSALS_PER_KEY,
               "proposal")
        _limit(max_approx_edges, W53_MAX_APPROX_EDGES, "approximate edge", 0)
        self._max_nodes = max_enodes or max_nodes
        self._max_proposals = max_proposals
        self.allow_cycles = allow_cycles
        self.batch_rebuild = batch_rebuild
        self._dirty = set()
        self._checkpoint = None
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
        self.rebuild()
        _limit(self._rounds + 1, self._max_rounds, "round")
        self._rounds += 1

    def _propose(self):
        _limit(self._proposals + 1, self._max_proposals, "proposal")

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
        match = self._memo.get(node)
        if match is None and self._dirty:
            # Only retired children can have invalidated a parent's memo key.
            for u in sorted({self.find(v) for v in self._dirty}):
                if any(replace(n, children=tuple(map(self.find, n.children))) == node
                       for n in self._classes[u].nodes):
                    match = u
                    break
        if match is not None:
            self._proposals += 1
            return self.find(match)
        i = len(self._classes)
        _limit(i + 1, self._max_nodes, "node")
        self._proposals += 1
        self._classes.append(EClass(i, frozenset((node,)), facts=facts))
        self._memo[node] = i
        for child in set(node.children):
            c = self._classes[child]
            self._classes[child] = replace(c, users=c.users | {i})
        return i

    def project(self, source, index, *, type_key=""):
        require(type(index) is int and index >= 0, "invalid output position")
        return self.add(ENode("project", (source,), (("index", index),), type_key))

    def union(self, a, b, *, contextual=False, domain=TOP_DOMAIN):
        self._propose()
        require(contextual is False, "contextual dead work cannot be unioned")
        require(domain == TOP_DOMAIN, "restricted domain")
        if self.batch_rebuild:
            left, right = sorted((self.find(a), self.find(b)))
            if left == right:
                self._proposals += 1
                return left
            x, y = self._classes[left], self._classes[right]
            self._compatible(x, y)
            if self._checkpoint is None:
                self._checkpoint = (self._classes.copy(), self._memo.copy(), self._choices.copy(),
                                    self._proposals, self._rounds, self._dirty.copy())
            self._classes[left] = EClass(left, x.nodes | y.nodes, x.users | y.users,
                                         meet_preconditions(x.facts, y.facts))
            self._classes[right] = EClass(left, frozenset())
            self._dirty.update(y.users)
            self._proposals += 1
            return left
        result = self._close(a, b)
        self._proposals += 1
        return result

    @staticmethod
    def _compatible(x, y):
        require(len({(n.type_key, n.effect_key) for n in x.nodes | y.nodes}) == 1,
                "incompatible type or effect")
        require(len({dict(n.attrs).get("index") for n in x.nodes | y.nodes
                     if n.op == "project"}) <= 1, "incompatible output positions")

    def rebuild(self):
        if self._checkpoint is not None:
            try:
                self._close()
                self._dirty.clear()
            except VerificationError:
                (self._classes, self._memo, self._choices, self._proposals,
                 self._rounds, self._dirty) = self._checkpoint
                raise
            finally:
                self._checkpoint = None

    def _close(self, a=None, b=None):
        if self._checkpoint is None:
            classes, memo = self._classes.copy(), self._memo.copy()
        else:
            classes, memo = self._classes, self._memo

        def root(i):
            while classes[i].parent != i:
                i = classes[i].parent
            return i

        pending = [] if a is None else [(self.find(a), self.find(b))]
        dirty_users = set(self._dirty)
        while pending or dirty_users:
            if dirty_users:
                u = root(dirty_users.pop())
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
                continue
            left, right = sorted(map(root, pending.pop()))
            if left == right:
                continue
            x, y = classes[left], classes[right]
            self._compatible(x, y)
            classes[left] = EClass(left, x.nodes | y.nodes, x.users | y.users,
                                   meet_preconditions(x.facts, y.facts))
            classes[right] = EClass(left, frozenset())
            for node in y.nodes:
                memo[node] = left
            # Only parents of the retired root can change their canonical keys.
            dirty_users.update(y.users)
        edges = {i: {v for n in c.nodes for v in n.children}
                 for i, c in enumerate(classes) if i == c.parent}
        if not self.allow_cycles:
            _order(edges, self._max_nodes)
        users = defaultdict(set)
        for u, children in edges.items():
            for child in children:
                users[child].add(u)
        for i in edges:
            classes[i] = replace(classes[i], users=frozenset(users[i]))
        self._classes, self._memo = classes, memo
        return root(a) if a is not None else None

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
        self._proposals += 1
        self._choices.append(choice)

    def select(self, graph_for, seeds, **options):
        """Recompute demand in each alternative's own graph. Ties keep the incumbent."""
        self.rebuild()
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


# Wave 53. Term identity is independent of the two mutable equivalence relations.
@dataclass(frozen=True, slots=True, eq=False)
class Term:
    op: str
    children: tuple["Term", ...] = ()
    attrs: tuple[tuple[str, object], ...] = ()
    type_key: str = ""
    effect_key: str = ""
    projection: int | None = None
    domain: str = TOP_DOMAIN
    key: str = field(init=False)
    _descriptor: bytes = field(init=False, repr=False)
    unconditional: bool = field(init=False, repr=False)

    def __post_init__(self):
        require(type(self.op) is str and self.op and type(self.children) is tuple
                and all(isinstance(c, Term) for c in self.children)
                and type(self.type_key) is str and type(self.effect_key) is str
                and (self.projection is None or type(self.projection) is int and self.projection >= 0)
                and type(self.attrs) is tuple and all(type(p) is tuple and len(p) == 2
                and type(p[0]) is str for p in self.attrs) and len(dict(self.attrs)) == len(self.attrs)
                and type(self.domain) is str and self.domain, "invalid term")
        attrs = tuple(sorted(self.attrs))
        object.__setattr__(self, "attrs", attrs)
        if self.op == "project":
            index = dict(attrs).get("index", self.projection)
            require(index is not None and self.projection in (None, index), "invalid projection")
            object.__setattr__(self, "projection", index)
        require(self.projection is None or type(self.projection) is int and self.projection >= 0,
                "invalid projection")
        # Marshal v2 includes primitive type tags and IEEE bits, without object references.
        desc = dumps(_canonical((self.op, self.type_key, self.effect_key, self.projection,
                                 self.domain, attrs)), 2)
        object.__setattr__(self, "_descriptor", desc)
        object.__setattr__(self, "unconditional", self.domain == TOP_DOMAIN and
                           all(c.unconditional for c in self.children))
        digest = sha256(desc + b"".join(bytes.fromhex(c.key) for c in self.children))
        object.__setattr__(self, "key", digest.hexdigest())

    def __hash__(self):
        return hash(self.key)

    def __eq__(self, other):
        return isinstance(other, Term) and self.key == other.key


@dataclass(frozen=True, slots=True)
class ProofStep:
    kind: str
    src_term_id: int
    dst_term_id: int
    relation: str = "bit"
    rule_id: str = ""
    premises: tuple[int, ...] = ()
    data: tuple = ()
    domain: str = TOP_DOMAIN
    eps_bound: Fraction = Fraction(0)


@dataclass(frozen=True, slots=True)
class ApproxEdge:
    src_term_id: int
    dst_term_id: int
    rule_id: str
    eps_bound: Fraction
    contract: object
    domain: str
    proof_step_id: int


@dataclass(frozen=True, slots=True)
class RewriteRule:
    rule_id: str
    match: Callable[[Term], Term | None]
    relation: str = "bit"
    eps_bound: Fraction = Fraction(0)
    contract: object = None
    ops: tuple[str, ...] = ()
    domain: str = TOP_DOMAIN

    def __post_init__(self):
        require(type(self.rule_id) is str and self.rule_id and callable(self.match)
                and self.relation in ("bit", "alg", "approx")
                and type(self.domain) is str and self.domain, "invalid rewrite rule")
        if self.relation != "approx":
            require(type(self.eps_bound) in (int, Fraction) and self.eps_bound == 0
                    and self.domain == TOP_DOMAIN, "equality requires unconditional zero error")
        object.__setattr__(self, "eps_bound", _epsilon(self.eps_bound))


def _epsilon(value):
    require(type(value) in (Fraction, int, float) and (type(value) is not float or isfinite(value))
            and value >= 0, "invalid error bound")
    return Fraction(value)


class _Cap(VerificationError):
    pass


class _Journal:
    """An inverse for each write. No path compression or hidden defaultdict writes."""

    def __init__(self):
        self.undo = []

    def put(self, table, key, value):
        if isinstance(table, dict) and key not in table:
            self.undo.append((table.__delitem__, key))
        else:
            self.undo.append((table.__setitem__, key, table[key]))
        table[key] = value

    def append(self, seq, value):
        self.undo.append((seq.pop,))
        seq.append(value)

    def insert(self, values, value):
        if value not in values:
            self.undo.append((values.remove, value))
            values.add(value)

    def rollback(self):
        for fn, *args in reversed(self.undo):
            fn(*args)


class UnionFind:
    def __init__(self):
        self.parent = []
        self.members = []
        self.users = []
        self.facts = []
        self.index = {}
        self.signatures = []
        self.forest = []
        self.dirty = set()
        self.count = 0

    def find(self, i):
        _limit(i, len(self.parent) - 1, "term index", 0)
        while self.parent[i] != i:
            i = self.parent[i]
        return i

    def signature(self, term, children):
        return term._descriptor, tuple(map(self.find, children))


class BoundedEGraph:
    """IDs always address original syntax. Rebuild only changes equivalence indices."""

    def __init__(self, *, max_rounds=W53_MAX_ROUNDS, max_eclasses=W53_MAX_ECLASSES,
                 max_enodes=W53_MAX_ENODES, max_proposals=W53_MAX_PROPOSALS,
                 max_approx_edges=W53_MAX_APPROX_EDGES,
                 max_exact_shared_vars_per_cc=W53_MAX_EXACT_SHARED_VARS_PER_CC):
        _limit(max_rounds, W53_HARD_MAX_ROUNDS, "round")
        _limit(max_eclasses, W53_MAX_ECLASSES, "eclass")
        _limit(max_enodes, W53_HARD_MAX_ENODES, "enode")
        _limit(max_proposals, W53_HARD_MAX_PROPOSALS, "proposal")
        _limit(max_approx_edges, W53_MAX_APPROX_EDGES, "approximate edge", 0)
        _limit(max_exact_shared_vars_per_cc, W53_HARD_MAX_EXACT_SHARED_VARS_PER_CC,
               "shared variable", 0)
        self.max_rounds, self.max_eclasses = max_rounds, max_eclasses
        self.max_enodes, self.max_proposals = max_enodes, max_proposals
        self.max_approx_edges = max_approx_edges
        self.max_exact_shared_vars_per_cc = max_exact_shared_vars_per_cc
        self.terms = {}
        self._ids = {}
        self._children = []
        self.bit, self.alg = UnionFind(), UnionFind()
        self.proof_steps = []
        self.approx_edges = []
        self.restrictions = []
        self._paths = {}
        self._delta = set()
        self.rounds = self.rebuild_count = self.proposals = 0
        self.peak_enodes = self.peak_eclasses = 0
        self.stop_reason = "saturated"

    @contextmanager
    def _transaction(self):
        journal = _Journal()
        try:
            yield journal
        except Exception:
            journal.rollback()
            raise

    def _uf(self, relation):
        require(relation in ("bit", "alg"), "invalid relation")
        return self.bit if relation == "bit" else self.alg

    def _key(self, i):
        return self.terms[i].key

    def equiv_bit(self, a, b):
        return self.bit.find(a) == self.bit.find(b)

    def equiv_alg(self, a, b):
        return self.alg.find(a) == self.alg.find(b)

    def add(self, term, *, facts=SemanticPrecondition(), rng=None):
        """Intern a whole DAG atomically, optionally varying sibling traversal."""
        with self._transaction() as j:
            return self._add(term, facts, rng, j)

    add_term = add

    def _add(self, term, facts, rng, j):
        require(isinstance(term, Term) and type(facts) is SemanticPrecondition, "invalid term")
        stack = [term]
        while stack:
            t = stack.pop()
            if t.key in self._ids:
                continue
            missing = [c for c in t.children if c.key not in self._ids]
            if missing:
                if rng:
                    rng.shuffle(missing)
                stack.append(t)
                stack.extend(missing)
                continue
            i = len(self.terms)
            if i >= self.max_enodes:
                raise _Cap("enode_cap")
            count = max(self.bit.count, self.alg.count) + 1
            if count > self.max_eclasses:
                raise _Cap("eclass_cap")
            children = tuple(self._ids[c.key] for c in t.children)
            j.put(self.terms, i, t)
            j.put(self._ids, t.key, i)
            j.append(self._children, children)
            j.insert(self._delta, i)
            j.put(vars(self), "peak_enodes", i + 1)
            if count > self.peak_eclasses:
                j.put(vars(self), "peak_eclasses", count)
            for uf in (self.bit, self.alg):
                j.put(vars(uf), "count", uf.count + 1)
                j.append(uf.parent, i)
                j.append(uf.members, frozenset((i,)))
                j.append(uf.users, frozenset())
                j.append(uf.facts, facts if t is term else SemanticPrecondition())
                j.append(uf.forest, [])
                sig = uf.signature(t, children)
                j.append(uf.signatures, sig)
                for r in set(sig[1]):
                    j.put(uf.users, r, uf.users[r] | {i})
                if sig not in uf.index:
                    j.put(uf.index, sig, i)
                elif t.unconditional:
                    j.insert(uf.dirty, i)
        return self._ids[term.key]

    def _validate(self, a, b, rule_id):
        self.bit.find(a)
        self.bit.find(b)
        x, y = self.terms[a], self.terms[b]
        require(type(rule_id) is str and rule_id, "missing rule")
        require(dumps(_canonical((x.type_key, x.effect_key, x.projection)), 2) ==
                dumps(_canonical((y.type_key, y.effect_key, y.projection)), 2),
                "incompatible type/effect/projection")

    def _charge(self, j):
        if self.proposals >= self.max_proposals:
            raise _Cap("proposal_cap")
        j.put(vars(self), "proposals", self.proposals + 1)

    def union(self, a, b, *, relation="bit", rule_id, domain=TOP_DOMAIN,
              contextual=False, data=()):
        with self._transaction() as j:
            return self._union(a, b, relation, rule_id, domain, contextual, data, j)

    def _union(self, a, b, relation, rule_id, domain, contextual, data, j):
        uf = self._uf(relation)
        self._validate(a, b, rule_id)
        require(contextual is False, "contextual union")
        require(domain == TOP_DOMAIN and self.terms[a].unconditional and self.terms[b].unconditional
                and rule_id != "RESTRICT", "restricted domain")
        self._charge(j)
        return self._merge(uf, ProofStep("RULE", a, b, relation, rule_id, data=tuple(data)), j)

    def _merge(self, uf, step, j):
        a, b = step.src_term_id, step.dst_term_id
        x, y = uf.find(a), uf.find(b)
        if x == y:
            return x
        # The minimum immutable key is the representative, even after shuffled insertion.
        if self._key(y) < self._key(x):
            x, y = y, x
        sid = len(self.proof_steps)
        j.append(self.proof_steps, step)
        j.append(uf.forest[a], (b, sid))
        j.append(uf.forest[b], (a, sid))
        j.put(uf.parent, y, x)
        j.put(vars(uf), "count", uf.count - 1)
        j.put(uf.members, x, uf.members[x] | uf.members[y])
        j.put(uf.users, x, uf.users[x] | uf.users[y])
        j.put(uf.facts, x, meet_preconditions(uf.facts[x], uf.facts[y]))
        for p in uf.users[y]:
            j.insert(uf.dirty, p)
        for p in uf.users[x] | uf.members[x]:
            j.insert(self._delta, p)
        return x

    def add_approx(self, a, b, *, rule_id, eps_bound, contract=None, domain=TOP_DOMAIN):
        """A destination may be a fresh term. Roll it back with the edge on failure."""
        with self._transaction() as j:
            if isinstance(b, Term):
                b = self._add(b, SemanticPrecondition(), None, j)
            return self._edge(a, b, rule_id, eps_bound, contract, domain, j)

    add_approx_edge = add_approx

    def add_restrict(self, a, b, *, rule_id, domain, contract=None):
        require(domain != TOP_DOMAIN, "missing restriction")
        return self.add_approx(a, b, rule_id=rule_id, eps_bound=0, contract=contract, domain=domain)

    def _edge(self, a, b, rule_id, eps_bound, contract, domain, j):
        self._validate(a, b, rule_id)
        eps = _epsilon(eps_bound)
        require(type(domain) is str and domain and
                all(self.terms[i].domain in (TOP_DOMAIN, domain) for i in (a, b)), "invalid witness")
        if len(self.approx_edges) + len(self.restrictions) >= self.max_approx_edges:
            raise _Cap("approx_edge_cap")
        self._charge(j)
        restricted = domain != TOP_DOMAIN
        if not restricted:
            require(self.terms[a].unconditional and self.terms[b].unconditional, "restricted term")
        edge = ApproxEdge(a, b, rule_id, eps, contract, domain, len(self.proof_steps))
        j.append(self.proof_steps, ProofStep("RESTRICT" if restricted else "APPROX", a, b,
                                           "restrict" if restricted else "approx", rule_id,
                                           data=(contract,), domain=domain, eps_bound=eps))
        j.append(self.restrictions if restricted else self.approx_edges, edge)
        return edge

    def explain(self, a, b, *, relation="bit"):
        with self._transaction() as j:
            return self._explain(a, b, relation, j)

    def _explain(self, a, b, relation, j):
        uf = self._uf(relation)
        require(uf.find(a) == uf.find(b), "unrelated terms")
        key = relation, a, b
        if key in self._paths:
            return self._paths[key]
        # Merge edges form a forest. Extending it never invalidates a cached path.
        prev = {a: None}
        queue = deque([a])
        while b not in prev:
            u = queue.popleft()
            for v, sid in uf.forest[u]:
                if v not in prev:
                    prev[v] = u, sid
                    queue.append(v)
        path = []
        v = b
        while v != a:
            u, sid = prev[v]
            if self.proof_steps[sid].src_term_id != u:
                step = ProofStep("SYM", u, v, relation, premises=(sid,))
                sid = len(self.proof_steps)
                j.append(self.proof_steps, step)
            path.append(sid)
            v = u
        if not path:
            sid = len(self.proof_steps)
            j.append(self.proof_steps, ProofStep("REFL", a, b, relation, domain=self.terms[a].domain))
        else:
            sid = path.pop()
            for nxt in reversed(path):
                dst = self.proof_steps[nxt].dst_term_id
                step = ProofStep("TRANS", a, dst, relation, premises=(sid, nxt))
                sid = len(self.proof_steps)
                j.append(self.proof_steps, step)
        j.put(self._paths, key, sid)
        return sid

    def rebuild(self):
        with self._transaction() as j:
            for relation, uf in (("bit", self.bit), ("alg", self.alg)):
                while uf.dirty:
                    batch = sorted(uf.dirty, key=self._key)
                    j.put(vars(uf), "dirty", set())
                    for i in batch:
                        t = self.terms[i]
                        old = uf.signatures[i]
                        sig = uf.signature(t, self._children[i])
                        if old != sig:
                            if uf.index.get(old) == i:
                                j.undo.append((uf.index.__setitem__, old, i))
                                del uf.index[old]
                            j.put(uf.signatures, i, sig)
                        other = uf.index.get(sig)
                        if other is None:
                            j.put(uf.index, sig, i)
                        elif uf.find(i) != uf.find(other) and t.unconditional:
                            pairs = zip(self._children[i], self._children[other], strict=True)
                            premises = tuple(self._explain(a, b, relation, j) for a, b in pairs)
                            self._merge(uf, ProofStep("CONG", i, other, relation,
                                                      premises=premises), j)
            self.rebuild_count += 1

    def _matches(self, delta, rules, uf):
        # Enumerate substitutions in structural order, independent of the UF's
        # internal storage. A new substitution is itself immutable syntax. Only
        # intern it on a successful match, so CONG can prove the instance.
        substitutions = 0
        for i in sorted(delta, key=lambda v: (self._key(uf.find(v)), self._key(v))):
            t = self.terms[i]
            applicable = [r for r in rules if not r.ops or t.op in r.ops]
            if not t.unconditional or not applicable:
                continue
            menus = []
            for child in self._children[i]:
                r = uf.find(child)
                choices = uf.members[r]
                # Do not unroll a reversible cycle into successively larger terms.
                choices = [v for v in choices if v == child or
                           all(uf.find(d) not in (r, uf.find(i))
                               for d in self._children[v])]
                menus.append(sorted(choices, key=self._key))
            for args in product(*menus):
                if args != self._children[i]:
                    # Bound even a Cartesian product in which no instance fires.
                    substitutions += 1
                    if substitutions > self.max_proposals:
                        raise _Cap("proposal_cap")
                term = t if args == self._children[i] else replace(
                    t, children=tuple(self.terms[v] for v in args))
                for rule in applicable:
                    dst = rule.match(term)
                    if dst is not None and dst != term:
                        key = (term.key, rule.rule_id, dst.key, rule.relation, rule.domain,
                               rule.eps_bound, dumps(_canonical(rule.contract), 2))
                        yield key, (term, dst, rule)

    def saturate(self, rules, *, max_rounds=None):
        limit = self.max_rounds if max_rounds is None else max_rounds
        _limit(limit, self.max_rounds, "round")
        validated = []
        for rule in rules:
            require(type(rule) is RewriteRule, "invalid rewrite rule")
            validated.append(replace(rule))  # Revalidate and snapshot the supplied metadata.
        rules = sorted((r for r in validated if r.rule_id != "A.chain"), key=lambda r: r.rule_id)
        groups = [(uf, [r for r in rules if (r.relation == "alg") == (uf is self.alg)])
                  for uf in (self.bit, self.alg)]
        seen = set()
        self.stop_reason = "round_cap"
        while self.rounds < limit:
            delta, self._delta = self._delta, set()
            proposals = {}
            try:
                for uf, group in groups:
                    if group:
                        for key, candidate in self._matches(delta, group, uf):
                            if key not in seen and key not in proposals:
                                if len(proposals) >= self.max_proposals:
                                    self.stop_reason = "proposal_cap"
                                    worst = max(proposals)
                                    if key < worst:
                                        del proposals[worst]
                                        proposals[key] = candidate
                                else:
                                    proposals[key] = candidate
            except _Cap as exc:
                self.stop_reason = str(exc)
            self.rounds += 1
            try:
                for key in sorted(proposals):
                    src, dst, rule = proposals[key]
                    with self._transaction() as j:
                        i = self._add(src, SemanticPrecondition(), None, j)
                        b = self._add(dst, SemanticPrecondition(), None, j)
                        if rule.relation == "approx":
                            self._edge(i, b, rule.rule_id, rule.eps_bound, rule.contract, rule.domain, j)
                        else:
                            require(rule.eps_bound == 0 and rule.domain == TOP_DOMAIN,
                                    "invalid equality rule")
                            self._union(i, b, rule.relation, rule.rule_id, TOP_DOMAIN, False, (), j)
                    seen.add(key)
            except _Cap as exc:
                self.stop_reason = str(exc)
            self.rebuild()
            if self.stop_reason != "round_cap":
                break
            if not self._delta:
                self.stop_reason = "saturated"
                break
        return self.stop_reason

    def extract_dag_cse(self, root_id, cost_model, *, allow_approx=False, eps_budget=0,
                        max_exact_shared_vars_per_cc=None):
        limit = (self.max_exact_shared_vars_per_cc if max_exact_shared_vars_per_cc is None
                 else max_exact_shared_vars_per_cc)
        _limit(limit, W53_HARD_MAX_EXACT_SHARED_VARS_PER_CC, "shared variable", 0)
        return _Extraction(self, root_id, cost_model, allow_approx, eps_budget).solve(limit)

    def extract_naive_tree(self, root_id, cost_model, *, allow_approx=False, eps_budget=0):
        return _Extraction(self, root_id, cost_model, allow_approx, eps_budget).solve(None)


CostKey = tuple[int, int, int, str]


@dataclass(frozen=True, slots=True)
class PriceResult:
    cost_ps: int
    bytes: int = 0
    flops: int = 0
    sram_bytes: int = 0

    def __post_init__(self):
        require(all(type(x) is int and x >= 0 for x in
                    (self.cost_ps, self.bytes, self.flops, self.sram_bytes)), "invalid price")

    @property
    def metrics(self):
        return self.cost_ps, self.bytes, self.flops


class CostModel(Protocol):
    def price(self, term: Term) -> PriceResult: ...


def _price(model, term):
    p = getattr(model, "price", model)(term)
    if isinstance(p, PriceResult):
        return p
    if isinstance(p, int):
        return PriceResult(p)
    if isinstance(p, tuple):
        return PriceResult(*p)
    ps = getattr(p, "cost_ps", None)
    if ps is None:
        ps = int(round(p.latency_us * 1_000_000))
    return PriceResult(ps, p.bytes, p.flops, getattr(p, "sram_bytes", 0))


def _plus(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def extract_dag_cse_cost(term, cost_model):
    """Price an already materialized DAG once per structural key."""
    seen, pending = set(), [term]
    total, sram = (0, 0, 0), 0
    while pending:
        t = pending.pop()
        if t.key not in seen:
            seen.add(t.key)
            p = _price(cost_model, t)
            total = _plus(total, p.metrics)
            sram = max(sram, p.sram_bytes)
            pending.extend(t.children)
    return PriceResult(*total, sram)


@dataclass(frozen=True, slots=True)
class Extraction:
    extracted: Term
    dag_hash: str
    cost_ps: int
    bytes: int
    flops: int
    sram_bytes: int
    duplicates: int
    exact_search: bool
    eps_bound: Fraction
    terms: tuple[Term, ...]
    proof_steps: tuple[ProofStep, ...]
    conclusion: int
    states: int
    component_sizes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Alt:
    term: int
    deps: tuple[int, ...]
    price: PriceResult
    key: str
    edge: ApproxEdge | None = None

    @property
    def eps(self):
        return self.edge.eps_bound if self.edge else 0


class _Extraction:
    """Directed witnesses are zero-work references to separately priced destinations."""

    def __init__(self, graph, source, model, allow_approx, budget):
        self.g, self.source = graph, source
        self.model = model
        if graph.bit.dirty or graph.alg.dirty:
            graph.rebuild()
        self.root = graph.bit.find(source)
        self.budget = _epsilon(budget)
        self.exact, self.states, self.sizes = True, 0, []
        edges = defaultdict(list)
        if allow_approx:
            for edge in graph.approx_edges:
                if edge.eps_bound <= self.budget:
                    edges[graph.bit.find(edge.src_term_id)].append(edge)
        self.alts = {}
        pending = [self.root]
        while pending:
            r = pending.pop()
            if r in self.alts:
                continue
            choices = []
            for i in sorted(graph.bit.members[r], key=graph._key):
                deps = tuple(map(graph.bit.find, graph._children[i]))
                if r not in deps:
                    choices.append(_Alt(i, deps, _price(model, graph.terms[i]), graph._key(i)))
            for e in edges[r]:
                d = graph.bit.find(e.dst_term_id)
                if d != r:
                    key = sha256(dumps((graph._key(e.src_term_id), graph._key(e.dst_term_id),
                                        e.rule_id, e.eps_bound.as_integer_ratio(),
                                        _canonical(e.contract)), 2)).hexdigest()
                    choices.append(_Alt(e.src_term_id, (d,), PriceResult(0), key, e))
            # Different proofs can reference the same destination class. For
            # equal budgets they have identical materializations in every context.
            aliases = {}
            for c in sorted(choices, key=lambda c: c.key):
                if c.edge:
                    aliases.setdefault((c.deps, c.eps), c)
            self.alts[r] = sorted([c for c in choices if not c.edge] + list(aliases.values()),
                                  key=lambda c: c.key)
            pending.extend(d for c in choices for d in c.deps)
        self.order = sorted(self.alts, key=graph._key)
        self.seed = self._tree_dp(exact_only=True)
        self.tree = self._tree_dp() if edges else self.seed

    def _tree_dp(self, *, exact_only=False):
        # Relax finite trees by rank. A zero-cost cycle cannot improve its own exit.
        best: dict[int, CostKey] = {}
        plans, errors = {}, {}
        for _ in self.order:
            changed = False
            for r in self.order:
                for c in self.alts[r]:
                    if exact_only and c.edge or any(d not in best for d in c.deps):
                        continue
                    cost, eps = c.price.metrics, c.eps
                    for d in c.deps:
                        cost = _plus(cost, best[d])
                        eps += errors[d]
                    if eps > self.budget:
                        continue
                    key = (*cost, c.key)
                    if r not in best or key < best[r]:
                        # Descendants can have changed since the previous relaxation.
                        # Check the live assignment, never a cached path from an older rank.
                        if r in plans:
                            todo, seen = list(c.deps), set()
                            while todo and r not in seen:
                                d = todo.pop()
                                if d not in seen:
                                    seen.add(d)
                                    todo.extend(plans[d].deps)
                            if r in seen:
                                continue
                        best[r], plans[r], errors[r] = key, c, eps
                        changed = True
            if not changed:
                break
        if self.root not in best and not exact_only:
            return self._tree_dp(exact_only=True)
        require(self.root in best, "no finite extraction")
        return plans

    def _components(self):
        # Intersect mandatory descendants over all finite alternatives. Starting at
        # the universe gives the greatest fixed point even for reversible casts.
        universe = set(self.order)
        must = dict.fromkeys(self.order, universe)
        reach = {r: {r} for r in self.order}
        changed = True
        while changed:
            changed = False
            for r in self.order:
                opts = self.alts[r]
                common = set.intersection(*({r}.union(*(must[d] for d in c.deps)) for c in opts))
                if common != must[r]:
                    must[r] = common
                    changed = True
                for c in opts:
                    for d in c.deps:
                        if not reach[d] <= reach[r]:
                            reach[r].update(reach[d])
                            changed = True
        forced = must[self.root]
        links = {r: set() for r in self.order}
        for r in self.order:
            # Forced producers are charged independently unless a return path can
            # couple cycle feasibility. Optional producers couple all their users.
            self.alts[r] = [c for c in self.alts[r] if all(r not in must[d] for d in c.deps)]
            for c in self.alts[r]:
                for d in c.deps:
                    if d not in forced or r in reach[d]:
                        links[r].add(d)
                        links[d].add(r)
        visited = set()
        for r in self.order:
            if r in forced and r not in visited:
                cc, todo = set(), [r]
                while todo:
                    u = todo.pop()
                    if u not in cc:
                        cc.add(u)
                        todo.extend(links[u] - cc)
                visited.update(cc)
                yield cc, forced & cc

    def _can_converge(self):
        """Detect the first possible structural collision above directed aliases.

        Before that first collision, identical children must come from the same
        bit class or from intersecting chains of directed references.
        """
        aliases = {r: {r} for r in self.order}
        edges = [(r, c.deps[0]) for r in self.order for c in self.alts[r] if c.edge]
        if not edges:
            return False
        changed = True
        while changed:
            changed = False
            for r, d in edges:
                if not aliases[d] <= aliases[r]:
                    aliases[r].update(aliases[d])
                    changed = True
        groups = defaultdict(list)
        for r in self.order:
            for c in self.alts[r]:
                if c.edge:
                    continue
                group = groups[self.g.terms[c.term]._descriptor, len(c.deps)]
                for other, deps in group:
                    if r != other and all(aliases[a] & aliases[b] for a, b in zip(c.deps, deps)):
                        return True
                group.append((r, c.deps))
        return False

    def _tick(self):
        if self.states >= W53_MAX_EXTRACT_STATES:
            self.exact = False
            return False
        self.states += 1
        return True

    def _trial(self, picks):
        """Price the substituted syntax, including any newly shared producers."""
        built, active = {}, set()
        pending = [(self.root, False)]
        eps = 0
        while pending:
            r, done = pending.pop()
            if r in built:
                continue
            c = picks[r]
            if done:
                active.remove(r)
                t = self.g.terms[c.term]
                args = tuple(built[d] for d in c.deps)
                built[r] = args[0] if c.edge else t if t.children == args else replace(t, children=args)
            else:
                if r in active:
                    return None
                eps += c.eps
                if eps > self.budget:
                    return None
                active.add(r)
                pending.append((r, True))
                pending.extend((d, False) for d in c.deps)
        out = built[self.root]
        return (*extract_dag_cse_cost(out, self.model).metrics, out.key)

    def _original(self):
        """Retain original syntax wherever it is a consistent assignment of classes."""
        pending, original = [self.source], {}
        while pending:
            i = pending.pop()
            r = self.g.bit.find(i)
            if r in original:
                if original[r].term != i:
                    return self.seed
                continue
            c = next((c for c in self.alts[r] if c.term == i and not c.edge), None)
            if c is None:
                return self.seed
            original[r] = c
            pending.extend(self.g._children[i])
        return self.seed | original

    @staticmethod
    def _retain(frontier, eps, cost, picks):
        # A local digest cannot break a tie under a parent hash. Keep every
        # equal-metric plan until the complete root is available.
        if eps not in frontier or cost < frontier[eps][0]:
            frontier[eps] = cost, [picks]
        elif cost == frontier[eps][0]:
            frontier[eps][1].append(picks)

    def _component(self, cc, roots, limit, structural):
        order = sorted(cc, key=self.g._key)
        menu = {}
        for r in order:
            opts = self.alts[r]
            if not structural:
                local = {}
                for c in opts:
                    k = frozenset(c.deps), c.eps
                    local[k] = min(local.get(k, c.price.metrics), c.price.metrics)
                opts = [c for c in opts if c.price.metrics == local[frozenset(c.deps), c.eps]]
            menu[r] = sorted(opts, key=lambda c: (c != self.tree.get(r), c.key))
        # Optional bundles couple all choices below them through reachability.
        n = sum(len(menu[r]) > 1 for r in order)
        self.sizes.append(n)
        if n > limit:
            self.exact = False
        minimum = {r: min(c.price.metrics for c in menu[r]) for r in order}
        frontier = {}

        def evaluate(picks):
            needed, pending, chosen = set(roots), list(roots), {}
            total, eps = (0, 0, 0), 0
            while pending:
                r = pending.pop()
                if r not in picks and len(menu[r]) > 1:
                    total = _plus(total, minimum[r])
                    continue
                c = picks.get(r, menu[r][0])
                chosen[r] = c
                total = _plus(total, c.price.metrics)
                eps += c.eps
                if eps > self.budget:
                    return
                for d in c.deps:
                    if d in cc and d not in needed:
                        pending.append(d)
                        needed.add(d)
            # Under convergence the sum of local charges is not a lower bound.
            if not structural and any(e <= eps and cost < total
                                      for e, (cost, _) in frontier.items()):
                return
            for r in order:
                if r in needed and r not in chosen:
                    return r
            if structural:
                score = self._trial(chosen)
                if score is not None and score < self.best:
                    self.best, self.incumbent = score, chosen
                return
            try:
                tuple(TopologicalSorter({r: c.deps for r, c in chosen.items()}).static_order())
            except CycleError:
                return
            self._retain(frontier, eps, total, chosen)

        if n > limit:
            # Improve the validated seed before spending the remaining budget on DFS.
            for r in order:
                if len(menu[r]) > 1:
                    for c in menu[r]:
                        if not self._tick():
                            return frontier
                        trial = self.seed | self.incumbent | {r: c}
                        score = self._trial(trial)
                        if score is not None and score < self.best:
                            self.best, self.incumbent = score, trial
        stack = [{}]
        while stack and self._tick():
            picks = stack.pop()
            r = evaluate(picks)
            if r is not None:
                for c in reversed(menu[r]):
                    stack.append({**picks, r: c})
        return frontier

    def solve(self, limit):
        original = self.g.terms[self.source]
        if not original.unconditional:
            # A restricted region is opaque. Its syntax and domain must survive intact.
            p = extract_dag_cse_cost(original, self.model)
            step = ProofStep("REFL", self.source, self.source, domain=original.domain)
            return Extraction(original, original.key, *p.metrics, p.sram_bytes, 0, True, Fraction(0),
                              tuple(self.g.terms.values()), (step,), 0, 0, ())
        if limit is None:
            return self._materialize(self.tree, tree=True)
        self.incumbent = self.seed
        self.best = self._trial(self.seed)
        require(self.best is not None, "invalid zero-error seed")
        original = self._original()
        for candidate in (original, self.tree):
            if candidate == self.seed or candidate is self.tree and candidate == original:
                continue
            score = self._trial(candidate)
            if score is not None and score < self.best:
                self.best, self.incumbent = score, candidate
        components = list(self._components())
        if self._can_converge():
            self._component(set(self.order), {self.root}, limit, True)
            return self._materialize(self.incumbent)

        fixed = {}
        plans = {0: ((0, 0, 0), [{}])}
        for cc, roots in components:
            if len(cc) == 1:
                r, = roots
                if len(self.alts[r]) == 1 and not self.alts[r][0].edge:
                    fixed[r] = self.alts[r][0]
                    continue
            front = self._component(cc, roots, limit, False)
            combined = {}
            for e, (cost, prefixes) in plans.items():
                for f, (part_cost, parts) in front.items():
                    for prefix, part in product(prefixes, parts):
                        if not self._tick():
                            return self._materialize(self.incumbent)
                        if e + f <= self.budget:
                            self._retain(combined, e + f, _plus(cost, part_cost), prefix | part)
            plans, best = {}, None
            for e in sorted(combined):
                if best is None or combined[e][0] <= best:
                    plans[e] = combined[e]
                    best = combined[e][0]
        for cost, candidates in plans.values():
            if cost > self.best[:3]:
                continue
            for candidate in candidates:
                if not self._tick():
                    break
                picks = fixed | candidate
                score = self._trial(picks)
                if score is not None and score < self.best:
                    self.best, self.incumbent = score, picks
        return self._materialize(self.incumbent)

    def _materialize(self, picks, tree=False):
        g = self.g
        active, built, ordered = set(), {}, []
        # Local proof arena includes new parent syntax without modifying saturation.
        steps, terms, ids = list(g.proof_steps), list(g.terms.values()), g._ids.copy()
        charges = {e.proof_step_id: {e.proof_step_id} for e in g.approx_edges}

        def emit(step):
            if step.relation == "approx":
                # Bounds are contributions at the region output. Repeated uses of
                # one shared producer reference the same directed witness.
                edges = set().union(*(charges.get(i, ()) for i in step.premises))
                charges[len(steps)] = edges
                refs = step.premises if tree else edges
                step = replace(step, eps_bound=sum(steps[i].eps_bound for i in refs))
            steps.append(step)
            return len(steps) - 1

        def exact(a, b):
            if a == b:
                return emit(ProofStep("REFL", a, b))
            # Copy only the requested explanation, remapping graph-local indices.
            return copy_step(g.explain(a, b))

        copied = {i: i for i in range(len(steps))}

        def copy_step(i):
            if i not in copied:
                s = g.proof_steps[i]
                copied[i] = emit(replace(s, premises=tuple(map(copy_step, s.premises))))
            return copied[i]

        def connect(a, b, parts):
            if len(parts) == 1:
                return parts[0]
            approx = any(steps[i].relation == "approx" for i in parts)
            return emit(ProofStep("TRANS", a, b, "approx" if approx else "bit", premises=parts))

        def visit(i):
            r = g.bit.find(i)
            require(r not in active, "cyclic extraction")
            c = picks[r]
            if r not in built:
                active.add(r)
                t = terms[c.term]
                require(t.unconditional, "restricted materialization")
                if c.edge:
                    dst, proof = visit(c.edge.dst_term_id)
                    sid = connect(c.term, dst, (c.edge.proof_step_id, proof))
                else:
                    children = [visit(j) for j in g._children[c.term]]
                    args = tuple(terms[j] for j, _ in children)
                    if args == t.children:
                        dst, sid = c.term, exact(c.term, c.term)
                    else:
                        out = replace(t, children=args)
                        dst = ids.setdefault(out.key, len(terms))
                        if dst == len(terms):
                            terms.append(out)
                        premises = tuple(s for _, s in children)
                        approx = any(steps[s].relation == "approx" for s in premises)
                        # A contextual error witness is never an equality inference.
                        sid = emit(ProofStep("APPROX" if approx else "CONG", c.term, dst,
                                             "approx" if approx else "bit", premises=premises))
                active.remove(r)
                built[r] = dst, sid
                ordered.append(r)
            dst, sid = built[r]
            if i != c.term:
                sid = connect(i, dst, (exact(i, c.term), sid))
            return dst, sid

        dst, conclusion = visit(self.source)
        # Break recursive closure cells now. Otherwise each completed extraction
        # keeps both forests and the proof arena alive until cyclic GC runs.
        del visit, copy_step
        count = defaultdict(int, {self.root: 1})
        total, eps, sram, duplicates = (0, 0, 0), Fraction(0), 0, 0
        for r in reversed(ordered):
            c, times = picks[r], count[r] if tree else 1
            for d in c.deps:
                count[d] += times
            total = _plus(total, tuple(times * v for v in c.price.metrics))
            eps += times * c.eps
            sram = max(sram, c.price.sram_bytes)
            if not c.edge:
                duplicates += times - 1
        if tree and eps > self.budget:
            return self._materialize(self._tree_dp(exact_only=True), tree=True)
        require(eps <= self.budget, "error budget exceeded")
        if not tree:
            price = extract_dag_cse_cost(terms[dst], self.model)
            total, sram = price.metrics, price.sram_bytes
        used, todo = set(), [conclusion]
        while todo:
            i = todo.pop()
            if i not in used:
                used.add(i)
                todo.extend(steps[i].premises)
        remap = {i: j for j, i in enumerate(sorted(used))}
        proof = tuple(replace(steps[i], premises=tuple(remap[p] for p in steps[i].premises))
                      for i in remap)
        return Extraction(terms[dst], terms[dst].key, *total, sram, duplicates, self.exact,
                          eps, tuple(terms), proof, remap[conclusion], self.states, tuple(self.sizes))
