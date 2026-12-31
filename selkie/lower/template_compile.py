"""Process-local admission and template compilation for immutable decoder IR.

The handle owns a private snapshot. Neither caller descriptors nor descriptors
returned by the compiler are used as evidence on a subsequent call.
"""
from collections import OrderedDict, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import sha256
from importlib import import_module
from inspect import signature
from marshal import dumps
from secrets import token_bytes
from threading import RLock
from weakref import ref

from ..codegen import BACKEND_TARGETS, TargetSpec
from ..contracts import require
from ..dsl import ObservableContract
from ..hw_knowledge import HardwareKnowledge
from ..ir import CommitBinding, ModelSpec, VisitArguments, VisitTemplateTable, _index_verified_visits
from ..target import SYNTHETIC_M5U_PROFILE, TargetProfile
from ..verifier import _check_pure_descriptor, derive_commit_bindings
from .causal_slice import TemplateQuotient, _verified_quotient
from .fusion import (CachePressureReport, FusedGraph, TemplateFusionResult, _Miss,
                     _expand_partition, _fuse_verified, _rules, _scoped_verified,
                     effective_workload, estimate_model_cache_pressure)
from .fusion_cost import FusionCostProfile, load_fusion_cost_profile
from .physical_pricing import FusionWorkload
from .prefusion import (PrefusionPlan, _canonical, _check_partition, _consume, _make_plan,
                        verify_prefusion)


def _precision_env_key() -> bytes | None:
    from .. import numeric
    fn = getattr(numeric, "precision_env_key", None)
    if callable(fn):
        key = fn()
        if type(key) is bytes:
            return key
    return None


@dataclass(frozen=True, slots=True)
class _Facts:
    quotient: TemplateQuotient
    bindings: tuple[CommitBinding, ...]
    users: tuple[tuple[str, tuple[str, ...]], ...]
    effects: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]
    plan: PrefusionPlan
    partition: TemplateFusionResult
    digest: bytes
    env: bytes | None
    options: tuple[tuple[str, bytes], ...]
    policy: tuple[tuple[str, object], ...]
    selection: object = None


# The live table owns facts only while a handle exists. The bounded LRU holds
# strong references to at most eight such handles, and only with an env key.
_lock = RLock()
_live: dict[bytes, tuple[ref, _Facts]] = {}
_cache: OrderedDict[bytes, tuple[bytes, "PreparedFusion"]] = OrderedDict()
_CACHE_LIMIT = 8


@dataclass(frozen=True, slots=True, weakref_slot=True)
class PreparedFusion:
    """Opaque RAM-only capability. Public descriptor access returns detached copies."""
    _token: bytes = field(repr=False)

    def __reduce__(self):
        raise TypeError("prepared fusion is process-local")

    @property
    def spec_digest(self) -> bytes:
        return _facts(self).digest

    @property
    def spec(self) -> ModelSpec:
        return deepcopy(_facts(self).quotient.spec)

    @property
    def commit_bindings(self) -> tuple[CommitBinding, ...]:
        return deepcopy(_facts(self).bindings)

    @property
    def table(self) -> VisitTemplateTable:
        return replace(_facts(self).quotient.table)

    @property
    def quotient(self) -> TemplateQuotient:
        return deepcopy(_facts(self).quotient)

    @property
    def visit_args(self) -> tuple[VisitArguments, ...]:
        return deepcopy(_facts(self).quotient.visit_args)

    @property
    def users(self):
        return _facts(self).users

    @property
    def effects(self):
        return _facts(self).effects

    @property
    def contract(self) -> ObservableContract | None:
        return deepcopy(_facts(self).plan.contract)

    @property
    def workload(self) -> FusionWorkload | None:
        return deepcopy(dict(_facts(self).policy)["workload"])

    @property
    def cache_pressure(self) -> CachePressureReport | None:
        return deepcopy(_facts(self).partition.compact_graph.cache_pressure)

    @property
    def profile_or_hw(self) -> TargetProfile | HardwareKnowledge | None:
        return deepcopy(dict(_facts(self).policy)["profile_or_hw"])

    @property
    def prefusion_plan(self) -> PrefusionPlan:
        return deepcopy(_facts(self).plan)

    @property
    def selection(self):
        return deepcopy(_facts(self).selection)


@dataclass(frozen=True, slots=True)
class TemplateProgram:
    """Analysis only. Dense source columns are shared immutable scalar tuples."""
    compact_graph: FusedGraph
    region_labels: tuple[int, ...]
    stitch_links: tuple[int, ...]
    table: VisitTemplateTable
    used_fallback: bool
    source_digest: bytes
    _owner: PreparedFusion = field(repr=False, compare=False)

    @property
    def prefusion_plan(self) -> PrefusionPlan:
        # Expanding public rewrite records is linear in source size.
        return self._owner.prefusion_plan


def _facts(handle: PreparedFusion) -> _Facts:
    require(type(handle) is PreparedFusion and type(handle._token) is bytes, "invalid prepared fusion")
    with _lock:
        entry = _live.get(handle._token)
        require(entry is not None and entry[0]() is handle, "detached prepared fusion")
        return entry[1]


def _publish(facts: _Facts, payload: bytes | None) -> PreparedFusion:
    token = token_bytes(32)
    handle = PreparedFusion(token)

    def release(_):
        with _lock:
            _live.pop(token, None)

    with _lock:
        _live[token] = ref(handle, release), facts
        if payload is not None:
            _cache[facts.digest] = payload, handle
            _cache.move_to_end(facts.digest)
            if len(_cache) > _CACHE_LIMIT:
                _cache.popitem(last=False)
    return handle


def _option_bytes(options):
    return tuple((k, dumps(_canonical(v), 2)) for k, v in sorted(options.items()))


def prepare_fusion(spec: ModelSpec, *, contract: ObservableContract | None = None,
                   profile_or_hw: TargetProfile | HardwareKnowledge | None = None, optimize=False,
                   cost_guided=True, allow_sibling_fusion=True,
                   cost_profile: FusionCostProfile | TargetProfile | HardwareKnowledge | None = None,
                   ar_inplace=False, pack_state_slabs=True, enabled_rules=None, disabled_rules=(),
                   certificate=None, regime="decode_m1", allow_variants=True, discover_clusters=None,
                   external_cache_pressure_bytes=None, overlay=None, prefusion=None,
                   workload: FusionWorkload | None = None,
                   template_table=None, allow_static_gamma_fold=False,
                   allow_unpreserved_mix_reassoc=False, target: TargetSpec | None = None) -> PreparedFusion:
    """Admit a source once, bind all policy inputs, and compile the physical keys."""
    require(type(spec) is ModelSpec and all(type(b) is bool for b in
            (optimize, allow_variants, allow_static_gamma_fold, allow_unpreserved_mix_reassoc)),
            "invalid preparation policy")
    require(contract is None or type(contract) is ObservableContract, "invalid observation scope")
    if prefusion is not None:
        require(certificate is None and template_table is None, "conflicting prefusion inputs")
        verify_prefusion(spec, prefusion)
        require(contract is None or contract == prefusion.contract, "detached observation scope")
        contract, regime, allow_variants = prefusion.contract, prefusion.regime, prefusion.allow_variants

    joint = None
    if optimize and contract is not None:
        # This fixed sibling is optional. A static import of an absent sibling
        # resolves to lower.__init__ in the layer checker, creating a cycle.
        try:
            joint = import_module(f"{__package__}.joint_selection")
        except ImportError:
            pass
        if certificate is None and prefusion is None and callable(getattr(joint, "expose", None)):
            certificate = joint.expose(spec, contract, profile=profile_or_hw or SYNTHETIC_M5U_PROFILE)
    table, contract, digests, count = _consume(spec, certificate, template_table, contract)
    _check_pure_descriptor(contract)
    if target is None:
        target = BACKEND_TARGETS["msl"]
    env = _precision_env_key()
    rules = _rules(enabled_rules, disabled_rules)
    policy = dict(profile_or_hw=profile_or_hw, cost_guided=cost_guided, cost_profile=cost_profile,
                  workload=workload,
                  allow_sibling_fusion=allow_sibling_fusion, ar_inplace=ar_inplace,
                  pack_state_slabs=pack_state_slabs, enabled_rules=rules, overlay=overlay,
                  discover_clusters=discover_clusters, external_cache_pressure_bytes=external_cache_pressure_bytes)
    options = _option_bytes(dict(policy, contract=contract, optimize=optimize, regime=regime,
                                 allow_variants=allow_variants, target=target,
                                 allow_static_gamma_fold=allow_static_gamma_fold,
                                 allow_unpreserved_mix_reassoc=allow_unpreserved_mix_reassoc))
    # Authorizations supplied by callers must replay on every submission.
    reusable = env is not None and not optimize and all(
        x is None for x in (certificate, prefusion, table, overlay))
    canonical = _canonical(spec)
    payload = dumps(("fusion-v1", canonical, options, env, digests, count,
                     _canonical(table), prefusion.digest if prefusion else None), 2)
    digest = sha256(payload).digest()
    if reusable:
        with _lock:
            saved = _cache.get(digest)
            if saved and saved[0] == payload:
                _cache.move_to_end(digest)
        if saved and saved[0] == payload:
            # Canonical fields alone cannot detect extra instance attributes.
            _check_pure_descriptor(spec)
            return saved[1]

    bindings = derive_commit_bindings(spec)
    if template_table is not None:
        _check_partition(spec, template_table, bindings, contract)
    spec, contract, bindings, table, policy = deepcopy((spec, contract, bindings, table, policy))
    source = spec if spec.commit_bindings else replace(spec, commit_bindings=bindings)
    base = _index_verified_visits(source, b"")
    q = _verified_quotient(spec, bindings, contract, table=base, allow_pack_closure=True,
                           fallback_reason="deployment overlay" if overlay is not None else "")
    if prefusion is None:
        # Preserve legacy plan bytes. Physical refinements have their own
        # sealed quotient and never substitute for the semantic table.
        if table is None:
            table = base if spec.commit_bindings or not bindings else _index_verified_visits(spec, b"")
        plan = _make_plan(spec, table, contract, regime, allow_variants, digests, count,
                          quotient=q, canonical_source=canonical,
                          allow_static_gamma_fold=allow_static_gamma_fold)
    else:
        plan = deepcopy(prefusion)
    scope = plan.contract or getattr(policy["overlay"], "observable_contract", None)
    policy["workload"] = effective_workload(policy["workload"], scope, external_cache_pressure_bytes)
    result = _scoped_verified(q, bindings, materialize=False, prefusion=plan,
                              proof_carrying_verify=True, **policy)
    selection = None
    if callable(getattr(joint, "select_joint", None)):
        graph = result.compact_graph
        profile = profile_or_hw or SYNTHETIC_M5U_PROFILE
        pressure = graph.cache_pressure or estimate_model_cache_pressure(
            spec, profile, external_cache_pressure_bytes=external_cache_pressure_bytes)
        explicit = ({} if cost_profile is None else
                    {"cost_profile": load_fusion_cost_profile(cost_profile)})
        # Legacy optional selectors accept only the three positional arguments.
        if workload is not None or "workload" in signature(joint.select_joint).parameters:
            explicit["workload"] = policy["workload"]
        selection = joint.select_joint(deepcopy(graph.ops), profile, deepcopy(pressure), **explicit)
    users = defaultdict(list)
    effects = []
    for op in spec.ops:
        for x in dict.fromkeys(op.inputs):
            users[x].append(op.op_id)
        if op.state_reads or op.state_writes:
            effects.append((op.op_id, op.state_reads, op.state_writes))
    facts = _Facts(q, bindings, tuple((x, tuple(ids)) for x, ids in users.items()), tuple(effects),
                   plan, result, digest, env, options, tuple(policy.items()), deepcopy(selection))
    return _publish(facts, payload if reusable else None)


def compile_prepared_fusion(prepared: PreparedFusion, *, materialize=True,
                            **options) -> FusedGraph | TemplateProgram:
    """Return detached representative IR or instantiate and prove the full graph."""
    facts = _facts(prepared)
    require(type(materialize) is bool and facts.env == _precision_env_key(),
            "invalid materialization or stale precision environment")
    if options:
        sealed = dict(facts.options)
        require(all(sealed.get(k) == v for k, v in _option_bytes(options)), "stale fusion policy")
    result = facts.partition
    if not materialize:
        return TemplateProgram(deepcopy(result.compact_graph), result.region_labels, result.stitch_links,
                               prepared.table, result.used_fallback, facts.digest, prepared)
    if result.used_fallback:
        return deepcopy(result.graph)
    spec, bindings = deepcopy((facts.quotient.spec, facts.bindings))
    try:
        return _expand_partition(spec, bindings, replace(result, compact_graph=deepcopy(result.compact_graph)),
                                 facts.plan)
    except _Miss:
        return _fuse_verified(spec, bindings=bindings, prefusion=facts.plan,
                              proof_carrying_verify=True, **deepcopy(dict(facts.policy)))
