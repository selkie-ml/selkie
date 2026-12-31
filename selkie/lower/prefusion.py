"""Immutable, source-bound rewrite decisions before physical scheduling."""
from collections import Counter
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from hashlib import sha256
from marshal import dumps
from math import gcd, isfinite, lcm, prod
from typing import Literal

from ..algebra.fidelity import FidelityTier
from ..contracts import require
from ..dsl import (AlgebraicExposureCertificate, AlgebraicRewriteWitness, AlgebraicRuleId,
                   ObservableContract, STAGE1_ALGEBRAIC_RULES, STAGE2_ALGEBRAIC_RULES,
                   algebraic_certificate_digest)
from ..ir import (DTYPE_BYTES, LayerVisit, ModelSpec, VisitTemplateTable,
                  _index_verified_visits, build_visit_template_table)
from ..model_sim import _ATTENTION
from ..ops import OpKind as K
from ..verifier import (_check_pure_descriptor, derive_commit_bindings,
                        verify_algebraic_exposure_soundness)
from .causal_slice import _verified_quotient, specialize_causal_slice

__all__ = (
    "TemplateCacheKey", "template_family_key", "assignment_seal_key",
    "SemanticPrecondition", "meet_preconditions", "join_preconditions",
    "precondition_covers", "check_rewrite_legality", "PrefusionRewrite",
    "RejectedRewrite", "PrefusionPlan", "build_prefusion_plan",
    "prefusion_digest", "verify_prefusion",
)


def _canonical(x):
    """Protocol 2 preserves signed zero and long bit masks without object IDs."""
    if x is None or type(x) in (str, bytes, bool, int):
        return x
    if type(x) is float:
        require(isfinite(x), "nonfinite descriptor")
        return x
    if type(x) is tuple:
        return tuple(map(_canonical, x))
    if type(x) is frozenset:
        require(all(type(v) is str for v in x), "invalid fact set")
        return sorted(x)
    cls = type(x)
    if isinstance(x, Enum):
        return [cls.__module__, cls.__qualname__, x.name]
    require(is_dataclass(x) and not isinstance(x, type) and cls.__dataclass_params__.frozen,
            "mutable or unsupported descriptor")
    return [cls.__module__, cls.__qualname__, tuple(_canonical(getattr(x, f.name)) for f in fields(x))]


def _hash(*parts):
    return sha256(dumps(_canonical(parts), 2)).digest()


@dataclass(frozen=True, slots=True)
class TemplateCacheKey:
    family_key: bytes
    assignment_key: bytes


def template_family_key(table_or_visit, *, semantic_contract="", rewrite_version=1) -> bytes:
    """Ignore visit multiplicity, placement, and spelling of local SSA names."""
    t = table_or_visit
    if isinstance(t, LayerVisit):
        names = {}

        def port(name):
            return names.setdefault(name, len(names))

        family = tuple((op.op, op.order, op.attrs, tuple(map(port, op.inputs)),
                        tuple((port(o.name), o.dtype, o.shape, o.strides, o.layout, o.space)
                              for o in op.outputs), tuple(map(port, op.weights)),
                        tuple(map(port, op.state_reads)), tuple(map(port, op.state_writes)))
                       for op in t.ops)
    elif isinstance(t, VisitTemplateTable):
        family = tuple(sorted(set(t.template_digests))) or tuple(sorted(set(t.template_ids)))
    else:
        family = tuple(sorted(set(t)))
    return _hash("family", rewrite_version, semantic_contract, family)


def assignment_seal_key(spec, table, *, contract=None, boundary_tags=(), relocation_tags=(),
                        regime="default") -> bytes:
    """Include visit boundaries, packs, bindings and every ordered table column."""
    return _hash("assignment", spec, table, contract, boundary_tags, relocation_tags, regime)


_FACTS = ("observations", "rounding_guards", "exception_safety", "scale_properties",
          "algebraic_laws", "alias_facts")


@dataclass(frozen=True, slots=True)
class SemanticPrecondition:
    observations: frozenset[str] = frozenset()
    rounding_guards: frozenset[str] = frozenset()
    exception_safety: frozenset[str] = frozenset()
    scale_properties: frozenset[str] = frozenset()
    algebraic_laws: frozenset[str] = frozenset()
    alias_facts: frozenset[str] = frozenset()
    max_abs_err: float = 0.0
    max_bf16_ulp: float = 0.0
    divisibility: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        for name in _FACTS:
            facts = getattr(self, name)
            require(type(facts) is frozenset and all(type(x) is str and x for x in facts),
                    "invalid semantic facts")
        require(all(type(x) in (int, float) and isfinite(x) and x >= 0
                    for x in (self.max_abs_err, self.max_bf16_ulp)), "invalid error bound")
        require(type(self.divisibility) is tuple and all(
            type(p) is tuple and len(p) == 2 and type(p[0]) is str and p[0]
            and type(p[1]) is int and p[1] > 0 for p in self.divisibility)
            and len(dict(self.divisibility)) == len(self.divisibility), "invalid divisibility")
        # An absent dimension is unconstrained, exactly like a divisor of one.
        object.__setattr__(self, "divisibility", tuple(sorted(p for p in self.divisibility if p[1] > 1)))


def _combine(a, b, facts, error, divisor):
    left, right = dict(a.divisibility), dict(b.divisibility)
    dims = facts(left.keys(), right.keys())
    return SemanticPrecondition(
        *(facts(getattr(a, k), getattr(b, k)) for k in _FACTS),
        error(a.max_abs_err, b.max_abs_err), error(a.max_bf16_ulp, b.max_bf16_ulp),
        tuple((k, divisor(left.get(k, 1), right.get(k, 1))) for k in sorted(dims)))


def meet_preconditions(a: SemanticPrecondition, b: SemanticPrecondition) -> SemanticPrecondition:
    return _combine(a, b, lambda x, y: x & y, max, gcd)


def join_preconditions(a: SemanticPrecondition, b: SemanticPrecondition) -> SemanticPrecondition:
    return _combine(a, b, lambda x, y: x | y, min, lcm)


def precondition_covers(established: SemanticPrecondition, required: SemanticPrecondition) -> bool:
    dims = dict(established.divisibility)
    return (all(getattr(established, k) >= getattr(required, k) for k in _FACTS)
            and established.max_abs_err <= required.max_abs_err
            and established.max_bf16_ulp <= required.max_bf16_ulp
            and all(dims.get(k, 1) % n == 0 for k, n in required.divisibility))


@dataclass(frozen=True, slots=True)
class PrefusionRewrite:
    rewrite_id: str
    rule: str
    op_ids: tuple[str, ...]
    outputs: tuple[str, ...]
    mode: Literal["commit", "variant"] = "commit"
    fidelity: FidelityTier = FidelityTier.EXACT_0ULP
    acc_dtype: str = "f32"
    sticky_round: bool = False
    precondition: SemanticPrecondition = SemanticPrecondition()
    eliminated_dispatches: int = 0
    eliminated_logical_bytes: int = 0
    metadata: tuple[tuple[str, object], ...] = ()


@dataclass(frozen=True, slots=True)
class RejectedRewrite:
    rule: str
    op_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class PrefusionPlan:
    model_name: str
    assignment_key: bytes
    applied_rewrites: tuple[PrefusionRewrite, ...]
    variant_choices: tuple[PrefusionRewrite, ...]
    rejected_rewrites: tuple[RejectedRewrite, ...]
    consumed_witness_digests: tuple[str, ...]
    consumed_witness_count: int
    policy_version: int = 1
    digest: str = ""
    template_table: VisitTemplateTable | None = None
    contract: ObservableContract | None = None
    regime: str = "decode_m1"
    allow_variants: bool = True


def check_rewrite_legality(rule, *, acc_dtype="f32", sticky_round=False, group_size=1,
                           codec="", scale_dtype="", gain_power_of_two=False,
                           gain_group_constant=False, crosses=(), established=None,
                           required=None) -> tuple[bool, str]:
    """Check the numerical barriers even when a caller opts in to a candidate."""
    if isinstance(rule, PrefusionRewrite):
        rewrite = rule
        rule, acc_dtype, sticky_round = rewrite.rule, rewrite.acc_dtype, rewrite.sticky_round
        required = rewrite.precondition
        meta = dict(rewrite.metadata)
        group_size = meta.get("group_size", group_size)
        codec = meta.get("codec", codec)
        scale_dtype = meta.get("scale_dtype", scale_dtype)
        gain_power_of_two = meta.get("gain_power_of_two", gain_power_of_two)
        gain_group_constant = meta.get("gain_group_constant", gain_group_constant)
        crosses = meta.get("crosses", crosses)
        if rewrite.fidelity is not FidelityTier.EXACT_0ULP:
            return False, "exact fidelity required"
        if rule == "unified_kv_range" and rewrite.mode != "variant":
            return False, "unified KV range is variant only"
    if required is not None and established is not None and not precondition_covers(established, required):
        return False, "missing semantic precondition"
    if acc_dtype != "f32":
        return False, "reductions, norms, softmax and router dots require f32 accumulation"
    name = rule.lower()
    if "gamma" in name and "fold" in name:
        if type(group_size) is not int or group_size < 0:
            return False, "invalid group size"
        if "mxfp8" in codec.lower() or "e8m0" in (codec + scale_dtype).lower():
            return False, "MXFP8 E8M0 scale is not foldable"
        if group_size > 1:
            return False, "group_size > 1 forbids static gamma folding"
        if gain_power_of_two is not True or gain_group_constant is not True:
            return False, "gain must be a group-constant power of two"
    barriers = (crosses,) if type(crosses) is str else crosses
    for barrier in ("tanh", "softmax", "inverse_rms"):
        if any(barrier in x.lower() for x in barriers) or ("reassoc" in name and barrier in name):
            return False, f"cannot reassociate across {barrier}"
    if ("blend" in name or "mix" in name) and (sticky_round is not True or "unpreserved" in name):
        return False, "low precision blend and mix require sticky_round=True"
    return True, ""


def _consume(spec, evidence, table, contract):
    if evidence is None:
        return table, contract, (), 0
    quotient = getattr(evidence, "quotient", None)
    if quotient is not None:
        quotient.checked(spec, contract)
        contract = quotient.contract
        if table is None:
            table = quotient.table
    certs = getattr(evidence, "certificates", (evidence,))
    require(type(certs) is tuple and certs, "missing exposure certificates")
    for cert in certs:
        _check_pure_descriptor(cert)
        require(type(cert) is AlgebraicExposureCertificate and cert.verified is True
                and cert.witness_digest == algebraic_certificate_digest(cert),
                "unverified exposure certificate or stale witness digest")
        policy = cert.policy
        allowed = STAGE1_ALGEBRAIC_RULES if policy.stage else frozenset()
        if policy.stage == 2:
            allowed |= STAGE2_ALGEBRAIC_RULES
        require(all(policy.canonical_kernel and w.rule_id in allowed
                    and w.fidelity is FidelityTier.EXACT_0ULP and w.envelope == 0
                    for w in cert.rewrites), "unproved exposure policy or fidelity")
    # Accessing the public lifted witnesses rechecks the compact proof and
    # its source-addressed relocation seal before exposing any rows.
    rows = evidence.rewrites
    if quotient is None:
        require(rows == tuple(w for cert in certs for w in cert.rewrites),
                "detached exposure witnesses")
        if type(contract) is ObservableContract:
            sliced = specialize_causal_slice(spec, contract)
            for cert in certs:
                verify_algebraic_exposure_soundness(spec, sliced, contract, cert)
    ops = {op.op_id: op for op in spec.ops}
    seen = set()
    exact = SemanticPrecondition(observations=frozenset(("bitwise",)))
    for w in rows:
        require(type(w) is AlgebraicRewriteWitness and w.before_ops and all(k in ops for k in w.before_ops)
                and w.operand not in seen and w.slot
                and w.cost_gate is not None and w.cost_gate.admitted is True
                and w.cost_gate.rule_id is w.rule_id and w.cost_gate.operand == w.operand,
                "invalid exposure witness, ownership or fidelity")
        proof = SemanticPrecondition(
            observations=exact.observations if w.fidelity is FidelityTier.EXACT_0ULP else frozenset(),
            max_abs_err=w.envelope)
        require(precondition_covers(proof, exact), "insufficient exposure fidelity")
        first = ops[w.before_ops[0]]
        ring = w.rule_id is AlgebraicRuleId.WINDOW_RING
        operands = first.state_reads if ring else tuple(t.name for t in first.outputs)
        require(w.operand in operands and w.slot == ("state:" if ring else "ssa:") + w.operand
                and not first.state_writes, "detached witness operand")
        seen.add(w.operand)
    return table, contract, tuple(c.witness_digest for c in certs), len(rows)


_MIX = (K.CrossBlockMix, K.GatedLowRankMix)


def _discover(spec, contract, allow_variants, *, escaped=()):
    """Only adjacent dataflow within a scope can remove an intermediate."""
    weights = {w.name: w for p in spec.weight_packs for w in p.weights}
    users = Counter(x for op in spec.ops for x in op.inputs)
    norms = {op.outputs[0].name: op for op in spec.ops if op.op is K.RMSNorm}
    observed = {x for b in spec.commit_bindings for x in b.values}
    observed.update(escaped)
    observed.update(x for x, mask in getattr(contract, "roots", ()) if mask)
    commits, variants, rejected = [], [], []
    owned = set()

    def emit(rule, nodes, *, variant=False, group=1):
        ids = tuple(n.op_id for n in nodes)
        outputs, saved = [], 0
        for n in nodes:
            for t in n.outputs:
                if (n is not nodes[-1] and t.name in nodes[-1].inputs and users[t.name] == 1
                        and t.name not in observed):
                    saved += 2 * prod(t.shape) * DTYPE_BYTES[t.dtype]
                else:
                    outputs.append(t.name)
        precondition = SemanticPrecondition(
            observations=frozenset(("bitwise", "decoded_value")),
            rounding_guards=frozenset(("sticky_bf16_round", "fp32_accum")),
            scale_properties=frozenset(("no_static_gamma_fold",)),
            alias_facts=frozenset(("no_external_state_mutation",)),
            algebraic_laws=frozenset(("ordered",)) if variant else frozenset(("ordered", "row_local")),
            divisibility=(("width", group),) if group > 1 else ())
        rewrite = PrefusionRewrite(
            rule + ":" + ids[0], rule, ids, tuple(outputs), "variant" if variant else "commit",
            sticky_round=True, precondition=precondition, eliminated_dispatches=len(nodes) - 1,
            eliminated_logical_bytes=saved, metadata=(("group_size", group),))
        if variant:
            variants.append(rewrite)
        else:
            owned.update(ids)
            commits.append(rewrite)

    for scope in (spec.pre_ops, *(v.ops for v in spec.visits), spec.post_ops):
        for i, op in enumerate(scope):
            attrs = dict(op.attrs)
            # A norm may supply several non-adjacent projections. None
            # carries a proof about the values of its learned gain.
            if op.op is K.Linear and op.inputs[0] in norms:
                w = weights[op.weights[0]]
                ids = (norms[op.inputs[0]].op_id, op.op_id)
                _, reason = check_rewrite_legality("static_gamma_fold", codec=w.codec,
                                                   scale_dtype=w.scale_dtype, group_size=w.group_size)
                rejected.append(RejectedRewrite("static_gamma_fold", ids, reason))
            if op.op is K.GatedLowRankMix and attrs.get("rank") == 64:
                rejected.append(RejectedRewrite("mix_reassoc_unpreserved", (op.op_id,),
                                                "rank-64 reassociation crosses tanh and drops sticky_round"))
            if op.op_id in owned or op.state_writes:
                continue
            other = scope[i + 1] if i + 1 < len(scope) else None
            edge = (other is not None and op.outputs and other.inputs and not other.state_writes
                    and op.outputs[0].name == other.inputs[0])
            if op.op.value in _ATTENTION:
                if allow_variants:
                    emit("unified_kv_range", (op,), variant=True)
            elif op.op in _MIX:
                pair = edge and op.op is K.CrossBlockMix and other.op is K.GatedLowRankMix
                emit("mix_down_up_preserved", (op, other) if pair else (op,))
            elif edge and ((op.op is K.HyperConnection and attrs.get("mode") == "read"
                            and other.op is K.RMSNorm) or
                           (op.op is K.RMSNorm and other.op in (K.Linear, K.KVQuantCommit))):
                ids = (op.op_id, other.op_id)
                norm = op if op.op is K.RMSNorm else other
                group = dict(norm.attrs).get("group_size", 0) or 1
                if other.op is K.Linear:
                    w = weights[other.weights[0]]
                    group = lcm(group, w.group_size or 1)
                if op.outputs[0].shape[-1] % group:
                    rejected.append(RejectedRewrite("read_norm_quant", ids, "unaligned group"))
                else:
                    emit("read_norm_quant", (op, other), group=group)
    return tuple(commits), tuple(variants), tuple(rejected)


def _discover_templates(q, contract, allow_variants):
    """Discover once per physical key and relocate only visit-local rewrites."""
    if q.used_fallback:
        return _discover(q.spec, contract, allow_variants)
    table = q.table
    escaped = {p[0] for i in table.representatives for j, p in enumerate(q.visit_args[i].out_ports)
               if q.visit_args[i].escape_mask >> j & 1}
    inventories = _discover(q.compact, contract, allow_variants, escaped=escaped)
    owners = {o.op_id: key for key, i in enumerate(table.representatives)
              for o in q.spec.visits[i].ops}
    pre = {o.op_id for o in q.spec.pre_ops}
    result = []
    for rows in inventories:
        local = [[] for _ in table.representatives]
        lifted, post = [], []
        for row in rows:
            op = row.op_ids[0]
            if op in owners:
                if any(owners.get(x) != owners[op] for x in row.op_ids):
                    return _discover(q.spec, contract, allow_variants)
                local[owners[op]].append(row)
            else:
                (lifted if op in pre else post).append(row)
        for key, visit in zip(table.key_ids, q.spec.visits, strict=True):
            if not local[key]:
                continue
            rep = q.spec.visits[table.representatives[key]]
            ids = {a.op_id: b.op_id for a, b in zip(rep.ops, visit.ops, strict=True)}
            names = {x.name: y.name for a, b in zip(rep.ops, visit.ops)
                     for x, y in zip(a.outputs, b.outputs, strict=True)}
            for row in local[key]:
                ops = tuple(map(ids.__getitem__, row.op_ids))
                if type(row) is RejectedRewrite:
                    lifted.append(replace(row, op_ids=ops))
                else:
                    lifted.append(replace(row, op_ids=ops, rewrite_id=row.rule + ":" + ops[0],
                                          outputs=tuple(map(names.__getitem__, row.outputs))))
        result.append(tuple(lifted + post))
    return tuple(result)


def prefusion_digest(plan: PrefusionPlan) -> str:
    return _hash("prefusion", replace(plan, digest="")).hex()


def _assignment(spec, table, contract, regime, digests, count):
    return assignment_seal_key(spec, table, contract=contract, regime=regime,
                               boundary_tags=digests, relocation_tags=(count,) if digests else ())


def _check_partition(spec, table, bindings=None, contract=None):
    """Domain salts can change digests but never the ordered source partition."""
    require(type(table) is VisitTemplateTable and table.visit_count == len(spec.visits),
            "invalid template table")
    if bindings is None:
        bindings = derive_commit_bindings(spec)
    if table.used_fallback:
        require(table == VisitTemplateTable(len(spec.visits), fallback_reason=table.fallback_reason),
                "fallback carries template assignments")
        return
    source = spec if spec.commit_bindings else replace(spec, commit_bindings=bindings)
    expected = _index_verified_visits(source, b"")
    if table.key_ids != expected.key_ids or table.representatives != expected.representatives:
        expected = _verified_quotient(spec, bindings, contract, table=expected,
                                      allow_pack_closure=True).table
    require(not expected.used_fallback and table.template_count == expected.template_count
            and len(set(table.template_digests)) == table.template_count
            and _hash(replace(table, template_digests=expected.template_digests)) == _hash(expected),
            "stale ordered template assignment")


def build_prefusion_plan(spec: ModelSpec, certificate=None, *, template_table=None, contract=None,
                         regime="decode_m1", allow_variants=True, allow_static_gamma_fold=False,
                         allow_unpreserved_mix_reassoc=False) -> PrefusionPlan:
    """Policy requests cannot override an unproved gain or a rounding barrier."""
    require(all(type(flag) is bool for flag in (allow_variants, allow_static_gamma_fold,
                                                allow_unpreserved_mix_reassoc)), "invalid policy")
    table, contract, digests, count = _consume(spec, certificate, template_table, contract)
    _check_pure_descriptor(contract)
    if table is None:
        table = build_visit_template_table(spec)
    elif template_table is not None:
        _check_partition(spec, table, contract=contract)
    return _make_plan(spec, table, contract, regime, allow_variants, digests, count)


def _make_plan(spec, table, contract, regime, allow_variants, digests, count, *,
               quotient=None, canonical_source=None):
    require(type(table) is VisitTemplateTable and table.visit_count == len(spec.visits)
            and type(regime) is str and regime, "invalid assignment scope")
    if canonical_source is None:
        key = _assignment(spec, table, contract, regime, digests, count)
    else:
        # Same protocol-2 stream as assignment_seal_key, without another source walk.
        rest = _canonical((table, contract, digests, (count,) if digests else (), regime))
        key = sha256(dumps(("assignment", canonical_source, *rest), 2)).digest()
    inventory = (_discover(spec, contract, allow_variants) if quotient is None else
                 _discover_templates(quotient, contract, allow_variants))
    plan = PrefusionPlan(spec.name, key, *inventory, digests, count,
                         template_table=table, contract=contract, regime=regime,
                         allow_variants=allow_variants)
    return replace(plan, digest=prefusion_digest(plan))


def verify_prefusion(spec: ModelSpec, plan: PrefusionPlan) -> None:
    """Replay the legal patterns from source. Rehashing a changed row cannot authorize it."""
    require(type(plan) is PrefusionPlan and plan.model_name == spec.name and type(plan.policy_version) is int
            and plan.policy_version == 1 and type(plan.allow_variants) is bool
            and type(plan.template_table) is VisitTemplateTable
            and plan.template_table.visit_count == len(spec.visits) and type(plan.regime) is str
            and plan.regime and type(plan.digest) is str and plan.digest == prefusion_digest(plan),
            "prefusion plan scope or digest mismatch")
    digests, count = plan.consumed_witness_digests, plan.consumed_witness_count
    _check_pure_descriptor(plan.contract)
    _check_pure_descriptor(plan.template_table)
    require(type(digests) is tuple and all(type(d) is str and len(d) == 64 and
            all(c in "0123456789abcdef" for c in d) for d in digests)
            and type(count) is int and count >= 0 and (digests or not count)
            and plan.assignment_key == _assignment(spec, plan.template_table, plan.contract,
                                                   plan.regime, digests, count), "stale assignment seal")
    _check_partition(spec, plan.template_table, contract=plan.contract)
    ids = {o.op_id for o in spec.ops}
    owned = set()
    expected = _discover(spec, plan.contract, plan.allow_variants)
    for mode, rows, source in (("commit", plan.applied_rewrites, expected[0]),
                               ("variant", plan.variant_choices, expected[1])):
        require(type(rows) is tuple and len(rows) == len(source), "incorrect rewrite inventory")
        for r, ref in zip(rows, source):
            require(type(r) is PrefusionRewrite and r.mode == mode and type(r.rule) is str
                    and type(r.op_ids) is tuple and all(type(k) is str and k in ids for k in r.op_ids)
                    and type(r.precondition) is SemanticPrecondition, "invalid rewrite ownership")
            if mode == "commit":
                require(owned.isdisjoint(r.op_ids), "duplicate commit ownership")
                owned.update(r.op_ids)
            require(r.metadata == ref.metadata, "unproved rewrite metadata")
            ok, reason = check_rewrite_legality(r, established=ref.precondition)
            require(ok, reason)
            require(_hash(r) == _hash(ref), "rewrite does not match source")
    require(_hash(plan.rejected_rewrites) == _hash(expected[2]), "incorrect rejected rewrites")
