"""Layer 1 quality contracts and exact, slice-wise allocation replay."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntFlag
from fractions import Fraction
from typing import Literal


ABI_VERSION = "w62.a0.v1"
W53_ABI_PIN = "w53.a0.v1"
W60_ABI_PIN = "w60.a0.v1"
BPB_PER_NAT = Fraction(37270415, 100000000)
MBPB_PER_NAT = Fraction(37270415, 100000)
KL_QUADRATIC_COEFF = Fraction(37270415, 200000)
MANDATORY_SLICES = ("prose", "code_math", "needle")
DEFAULT_KV_GROUP_COUNT = 288
SKIP_FREE_PRENORM_GAMMA = Fraction(1, 100000)
RESIDUAL_WRITE_GAMMA = Fraction(1)
REQUIRED_SAFETY_MASK = 511
CANONICAL_SAFETY_NAMES = (
    ("NO_OVERFLOW", 1), ("NO_UNMODELED_FTZ", 2), ("SIGNED_ZERO_POLICY", 4),
    ("NAN_PAYLOAD_POLICY", 8), ("ZERO_MUL_NAN_GUARDED", 16),
    ("NO_INDETERMINATE_ARITH", 32), ("NO_CLAMP_SATURATION", 64),
    ("SINGLE_ROUNDING_FIDELITY", 128), ("PADDING_IDENTITY_EXACT", 256),
)
_ZERO = Fraction(0)
_ONE = Fraction(1)


def _index(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected integer >= {minimum}")


def _flags(*values):
    if any(type(x) is not bool for x in values):
        raise ValueError("expected boolean")


def _bounds(*values):
    if any(type(x) is not Fraction or x < 0 for x in values):
        raise ValueError("expected nonnegative Fraction")


def _digest(value):
    if type(value) is not bytes or len(value) != 32 or not any(value):
        raise ValueError("expected nonzero 32-byte digest")


def _name(value):
    if type(value) is not str or not value:
        raise ValueError("expected nonempty name")


def _slices(names):
    if type(names) is not tuple:
        raise ValueError("expected slice tuple")
    for name in names:
        _name(name)
    if len(set(names)) != len(names) or not set(MANDATORY_SLICES).issubset(names):
        raise ValueError("expected unique slices including all mandatory slices")


def _rational(value):
    if type(value) is Fraction:
        return value
    if type(value) is int or type(value) is float and math.isfinite(value):
        return Fraction(value)
    raise ValueError("expected finite real value")


def _float_upper(value: Fraction) -> float:
    try:
        out = float(value)
    except OverflowError:
        return math.inf
    return math.nextafter(out, math.inf) if Fraction(out) < value else out


def kappa_upper(m: int, J: int = 4096, alpha: Fraction | float = Fraction(1, 20)) -> Fraction:
    """Round outward assuming libm exp/log are within four binary64 steps.

    Basic arithmetic and sqrt are assumed correctly rounded.
    """
    _index(m)
    _index(J, 1)
    a = _rational(alpha)
    if not 0 < a < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if m == 0:
        return _ONE
    up = lambda x: math.nextafter(x, math.inf)
    down = lambda x: math.nextafter(x, -math.inf)
    def widen(value, direction):
        for _ in range(4):
            value = direction(value)
        return value

    ratio = down(3 / up(2 + widen(math.exp(-3), up)))
    log_penalty = widen(math.log(_float_upper(J / a)), up)
    if not math.isfinite(log_penalty):
        raise ValueError("nonfinite probe penalty")
    denominator = down(widen(math.log(ratio), down) - _float_upper(Fraction(log_penalty) / m))
    if denominator <= 0:
        raise ValueError("too few probes for simultaneous bound")
    k_upper = up(1 / down(math.sqrt(denominator)))
    return Fraction(math.ceil(up(k_upper * 1_000_000)), 1_000_000)


def _sqrt_fraction(x: Fraction, upper: bool) -> Fraction:
    _bounds(x)
    n, d = x.as_integer_ratio()
    a, b = math.isqrt(n), math.isqrt(d)
    if a * a == n and b * b == d:
        return Fraction(a, b)
    shift = 96 + max(0, (d.bit_length() - n.bit_length() + 1) // 2)
    return Fraction(math.isqrt((n << (2 * shift)) // d) + int(upper), 1 << shift)


def sqrt_upper_fraction(x: Fraction) -> Fraction:
    """Ceiling square root with at least 96 significant binary digits."""
    return _sqrt_fraction(x, True)


def sqrt_lower_fraction(x: Fraction) -> Fraction:
    """Floor square root for admissible ceilings, exact on rational squares."""
    return _sqrt_fraction(x, False)


def kl_upper_mbpb_exact(e_upper: Fraction) -> Fraction:
    _bounds(e_upper)
    return KL_QUADRATIC_COEFF * e_upper * e_upper


def kl_upper_mbpb(e_upper: Fraction | float) -> float:
    return _float_upper(kl_upper_mbpb_exact(_rational(e_upper)))


def strict_outward_margin_pass(margin_lower: float, two_eps_upper: float) -> bool:
    return (all(type(x) in (int, float) and math.isfinite(x)
                for x in (margin_lower, two_eps_upper)) and margin_lower > two_eps_upper)


def clamp_interaction_q(q_ij: Fraction | float, *, canary_trippable: bool = True) -> Fraction:
    _flags(canary_trippable)
    q = _rational(q_ij)
    return max(_ZERO, q) if canary_trippable else q


def assert_safety_mask_pair_compatible(mask_a_cls, mask_b_cls) -> None:
    for cls in (mask_a_cls, mask_b_cls):
        if not isinstance(cls, type) or not issubclass(cls, IntFlag):
            raise ValueError("expected IntFlag mask")
        mapping = {name: int(member) for name, member in cls.__members__.items()}
        if mapping != dict(CANONICAL_SAFETY_NAMES) or sum(mapping.values()) != REQUIRED_SAFETY_MASK:
            raise ValueError("incompatible safety mask mapping")


def bridge_safety_mask(mask: object) -> int:
    if isinstance(mask, IntFlag):
        assert_safety_mask_pair_compatible(type(mask), type(mask))
    elif type(mask) is not int:
        raise ValueError("expected strict integer or canonical IntFlag")
    if int(mask) != REQUIRED_SAFETY_MASK:
        raise ValueError("incomplete safety mask")
    return REQUIRED_SAFETY_MASK


def default_e_max_linf(kl_mbpb: Fraction) -> Fraction:
    return Fraction(65, 100) * sqrt_lower_fraction(kl_mbpb)


@dataclass(frozen=True, slots=True)
class QualityBudget:
    mode: Literal["exact", "zero_flip", "bounded_kl"]
    kl_mbpb: Fraction = _ONE
    e_max_linf: Fraction | None = None
    zero_flip: bool = False
    max_tier: Literal[1, 2] = 2
    canary_alpha: Fraction = Fraction(1, 100)

    def __post_init__(self):
        _bounds(self.kl_mbpb, self.canary_alpha)
        if self.e_max_linf is not None:
            _bounds(self.e_max_linf)
        _flags(self.zero_flip)
        _index(self.max_tier, 1)
        if self.max_tier > 2 or not 0 < self.canary_alpha < 1:
            raise ValueError("invalid tier or canary alpha")
        if self.mode not in ("exact", "zero_flip", "bounded_kl"):
            raise ValueError("invalid budget mode")
        if self.mode == "exact" and self.kl_mbpb or self.mode == "zero_flip" and not self.zero_flip:
            raise ValueError("inconsistent budget mode")

    @property
    def effective_e_max_linf(self) -> Fraction:
        return default_e_max_linf(self.kl_mbpb) if self.e_max_linf is None else self.e_max_linf

    @classmethod
    def exact(cls):
        return cls("exact", _ZERO)

    @classmethod
    def zero_flip_budget(cls, kl_mbpb=_ONE, e_max_linf=None):
        return cls("zero_flip", kl_mbpb, e_max_linf, zero_flip=True)

    @classmethod
    def bounded_kl(cls, kl_mbpb=_ONE, e_max_linf=None):
        return cls("bounded_kl", kl_mbpb, e_max_linf)


@dataclass(frozen=True, slots=True)
class SliceMetrics:
    """Variance is raw probe variance, before the squared inflation factor."""
    variance: Fraction
    bias: Fraction
    l_inf_p95: Fraction
    l_inf_sd: Fraction

    def __post_init__(self):
        _bounds(self.variance, self.bias, self.l_inf_p95, self.l_inf_sd)


@dataclass(frozen=True, slots=True)
class SiteStats:
    """Evaluation scales raw variance by gamma * rho_var * inflation_kappa**2."""
    site: int
    variant: int
    site_class: Literal["U", "B", "KV"]
    skip_free_prenorm: bool
    residual_write: bool
    retrieval_lock: bool
    structural: bool
    slice_metrics: tuple[tuple[str, SliceMetrics], ...]
    probe_count: int = 0
    inflation_kappa: Fraction = _ONE
    probe_j: int = 4096
    probe_alpha: Fraction = Fraction(1, 20)
    rho_var: Fraction = _ONE
    kv_group: int | None = None
    kv_supernode: int | None = None
    soundness_tier: Literal[1, 2, 3] = 2

    def __post_init__(self):
        _index(self.site)
        _index(self.variant)
        _index(self.soundness_tier, 1)
        _flags(self.skip_free_prenorm, self.residual_write, self.retrieval_lock, self.structural)
        if self.site_class not in ("U", "B", "KV") or self.soundness_tier > 3:
            raise ValueError("invalid class or tier")
        if self.skip_free_prenorm and self.residual_write:
            raise ValueError("residual writes cannot be skip-free")
        _bounds(self.rho_var, self.inflation_kappa, self.probe_alpha)
        required = kappa_upper(self.probe_count, self.probe_j, self.probe_alpha)
        if self.rho_var < 1 or self.inflation_kappa < required or (
                not self.probe_count and self.inflation_kappa != 1):
            raise ValueError("invalid variance or probe inflation")
        if self.kv_group is not None:
            _index(self.kv_group)
            if self.kv_group >= DEFAULT_KV_GROUP_COUNT:
                raise ValueError("invalid KV group")
        if self.kv_supernode is not None:
            _index(self.kv_supernode)
        if type(self.slice_metrics) is not tuple or any(
                type(pair) is not tuple or len(pair) != 2 or type(pair[1]) is not SliceMetrics
                for pair in self.slice_metrics):
            raise ValueError("expected immutable slice metrics")
        names = tuple(name for name, _ in self.slice_metrics)
        _slices(names)
        if names != tuple(sorted(names)):
            raise ValueError("unsorted slice metrics")
        if self.site_class == "U" and any(m.bias for _, m in self.slice_metrics):
            raise ValueError("unbiased sites require zero bias on every slice")

    @property
    def gamma(self) -> Fraction:
        return SKIP_FREE_PRENORM_GAMMA if self.skip_free_prenorm else RESIDUAL_WRITE_GAMMA

    @property
    def variance_scale(self) -> Fraction:
        scale = self.gamma * self.rho_var if self.skip_free_prenorm else self.rho_var
        return scale * self.inflation_kappa ** 2 if self.probe_count else scale

    @property
    def bias_scale(self) -> Fraction:
        return sqrt_upper_fraction(self.gamma) if self.skip_free_prenorm else _ONE


@dataclass(frozen=True, slots=True)
class RelaxationOption:
    stat: SiteStats
    latency_ms: Fraction
    safety_mask: int = REQUIRED_SAFETY_MASK
    canary_trippable: bool = True
    is_exact: bool = False
    witness: bytes = hashlib.sha256(ABI_VERSION.encode()).digest()
    _commitment: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.stat) is not SiteStats:
            raise ValueError("expected SiteStats")
        _bounds(self.latency_ms)
        _flags(self.canary_trippable, self.is_exact)
        _digest(self.witness)
        object.__setattr__(self, "safety_mask", bridge_safety_mask(self.safety_mask))
        if self.stat.retrieval_lock and not self.is_exact:
            raise ValueError("retrieval lock requires exact execution")
        if self.is_exact and any(m.variance or m.bias or m.l_inf_p95 or m.l_inf_sd
                                 for _, m in self.stat.slice_metrics):
            raise ValueError("exact options require zero metrics")
        object.__setattr__(self, "_commitment", self._canonical_digest())

    def _canonical_digest(self) -> bytes:
        return _sha((_stat_fields(self.stat), str(self.latency_ms), self.safety_mask,
                     self.is_exact, self.canary_trippable, self.witness.hex()))


def _sha(fields) -> bytes:
    return hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).digest()


def _stat_fields(s):
    return (s.site, s.variant, s.site_class, s.skip_free_prenorm, s.residual_write,
            s.retrieval_lock, s.structural,
            [(name, str(m.variance), str(m.bias), str(m.l_inf_p95), str(m.l_inf_sd))
             for name, m in s.slice_metrics],
            s.probe_count, str(s.inflation_kappa), s.probe_j, str(s.probe_alpha),
            str(s.rho_var), s.kv_group, s.kv_supernode, s.soundness_tier)


@dataclass(frozen=True, slots=True)
class SensitivityProfile:
    checkpoint_digest: bytes
    corpus_digest: bytes
    isa_digest: bytes
    profiler_digest: bytes
    retrieval_slice_hash: bytes
    stats: tuple[SiteStats, ...]
    kv_group_count: int = DEFAULT_KV_GROUP_COUNT
    slices: tuple[str, ...] = MANDATORY_SLICES
    L_user: Literal[0] = 0
    _hash: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        digests = (self.checkpoint_digest, self.corpus_digest, self.isa_digest,
                   self.profiler_digest, self.retrieval_slice_hash)
        for digest in digests:
            _digest(digest)
        _index(self.L_user)
        _index(self.kv_group_count, 1)
        _slices(self.slices)
        if self.L_user or self.kv_group_count > DEFAULT_KV_GROUP_COUNT:
            raise ValueError("invalid profile dimensions")
        if type(self.stats) is not tuple or not self.stats:
            raise ValueError("expected nonempty tuple of stats")
        previous = (-1, -1)
        for s in self.stats:
            if type(s) is not SiteStats or (s.site, s.variant) <= previous:
                raise ValueError("expected unique sorted site variants")
            previous = (s.site, s.variant)
            if s.kv_group is not None and s.kv_group >= self.kv_group_count:
                raise ValueError("KV group outside profile")
            if not set(self.slices).issubset(dict(s.slice_metrics)):
                raise ValueError("missing profile slice")
        fields = ([d.hex() for d in digests], [_stat_fields(s) for s in self.stats],
                  self.kv_group_count, self.slices, self.L_user)
        object.__setattr__(self, "_hash", _sha(fields))

    def digest(self) -> bytes:
        return self._hash


@dataclass(frozen=True, slots=True)
class KVSupernodeQ:
    supernode: int
    slice_name: str
    joint_q: Fraction
    sum_single_k: Fraction
    canary_trippable: bool = True
    _commitment: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _index(self.supernode)
        _name(self.slice_name)
        _bounds(self.joint_q, self.sum_single_k)
        _flags(self.canary_trippable)
        object.__setattr__(self, "_commitment", self._canonical_digest())

    def _canonical_digest(self):
        return _sha((self.supernode, self.slice_name, str(self.joint_q),
                     str(self.sum_single_k), self.canary_trippable))

    @property
    def q_plus(self) -> Fraction:
        return clamp_interaction_q(self.joint_q - self.sum_single_k,
                                   canary_trippable=self.canary_trippable)


@dataclass(frozen=True, slots=True)
class PairwiseQ:
    site_i: int
    site_j: int
    slice_name: str
    q_ij: Fraction
    canary_trippable: bool = True
    _commitment: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _index(self.site_i)
        _index(self.site_j, self.site_i + 1)
        _name(self.slice_name)
        _flags(self.canary_trippable)
        if type(self.q_ij) is not Fraction:
            raise ValueError("expected rational interaction")
        object.__setattr__(self, "_commitment", self._canonical_digest())

    def _canonical_digest(self):
        return _sha((self.site_i, self.site_j, self.slice_name, str(self.q_ij), self.canary_trippable))

    @property
    def q_plus(self) -> Fraction:
        return clamp_interaction_q(self.q_ij, canary_trippable=self.canary_trippable)


@dataclass(frozen=True, slots=True)
class SliceEvalResult:
    slice_name: str
    var_term: Fraction
    bias_sum: Fraction
    bias_term_sq: Fraction
    q_plus_term: Fraction
    factored_kl_mbpb: Fraction
    struct_linf: Fraction
    non_struct_sq: Fraction
    l_inf_margin: Fraction
    kl_ok: bool
    margin_ok: bool

    def __post_init__(self):
        _name(self.slice_name)
        _bounds(self.var_term, self.bias_sum, self.bias_term_sq, self.struct_linf,
                self.non_struct_sq, self.l_inf_margin)
        _flags(self.kl_ok, self.margin_ok)
        if type(self.q_plus_term) is not Fraction or type(self.factored_kl_mbpb) is not Fraction:
            raise ValueError("expected rational terms")
        if self.bias_term_sq != self.bias_sum ** 2 or (
                self.l_inf_margin != self.struct_linf + sqrt_upper_fraction(self.non_struct_sq)):
            raise ValueError("inconsistent slice arithmetic")


@dataclass(frozen=True, slots=True)
class FactoredEvalResult:
    per_slice: tuple[SliceEvalResult, ...]
    tier_ok: bool
    feasible: bool
    kv_supernode_q: tuple[KVSupernodeQ, ...] = ()
    pairwise_q: tuple[PairwiseQ, ...] = ()
    extra_remainder_mbpb: Fraction = _ZERO

    def __post_init__(self):
        _flags(self.tier_ok, self.feasible)
        _bounds(self.extra_remainder_mbpb)
        for items, cls in ((self.per_slice, SliceEvalResult), (self.kv_supernode_q, KVSupernodeQ),
                           (self.pairwise_q, PairwiseQ)):
            if type(items) is not tuple or any(type(item) is not cls for item in items):
                raise ValueError("invalid evaluation tuple")
        _slices(tuple(r.slice_name for r in self.per_slice))
        if self.feasible != (self.tier_ok and all(r.kl_ok and r.margin_ok for r in self.per_slice)):
            raise ValueError("inconsistent feasibility")

    @property
    def max_kl_mbpb(self) -> Fraction:
        return max(r.factored_kl_mbpb for r in self.per_slice)


def _check_picks(picks):
    previous = -1
    for opt in picks:
        if type(opt) is not RelaxationOption or opt.stat.site <= previous:
            raise ValueError("expected unique sorted sites")
        bridge_safety_mask(opt.safety_mask)
        previous = opt.stat.site


def evaluate_factored_budget(
    picks: Sequence[RelaxationOption], budget: QualityBudget, *,
    kv_supernode_q: Sequence[KVSupernodeQ] = (), pairwise_q: Sequence[PairwiseQ] = (),
    extra_remainder_mbpb: Fraction = _ZERO, slices: tuple[str, ...] = MANDATORY_SLICES,
) -> FactoredEvalResult:
    picks = tuple(picks)
    kv, pairs = tuple(kv_supernode_q), tuple(pairwise_q)
    _bounds(extra_remainder_mbpb)
    _slices(slices)
    _check_picks(picks)
    if type(budget) is not QualityBudget:
        raise ValueError("expected QualityBudget")
    if any(type(q) is not KVSupernodeQ for q in kv) or any(type(p) is not PairwiseQ for p in pairs):
        raise ValueError("invalid interaction")
    active = {}
    groups = Counter()
    trippable_sites, trippable_groups = set(), set()
    for opt in picks:
        s = opt.stat
        if opt.is_exact and slices == MANDATORY_SLICES:
            continue
        metrics = dict(s.slice_metrics)
        if not all(name in metrics for name in slices):
            raise ValueError("missing requested slice")
        if not opt.is_exact:
            active[s.site] = (s, metrics, s.variance_scale, s.bias_scale)
            groups[s.kv_supernode] += 1
            if opt.canary_trippable:
                trippable_sites.add(s.site)
                trippable_groups.add(s.kv_supernode)
    tier_ok = all(s.soundness_tier <= budget.max_tier for s, *_ in active.values())
    if budget.mode == "exact" and active:
        tier_ok = False
    wall = budget.effective_e_max_linf
    rows = []
    for name in slices:
        var = bias = structural = noise = interaction = _ZERO
        for s, metrics, scale, root in active.values():
            m = metrics[name]
            if m.variance:
                var += scale * m.variance
            if m.bias:
                bias += root * m.bias
            if s.structural and m.l_inf_p95:
                structural += m.l_inf_p95
            elif not s.structural and m.l_inf_sd:
                noise += m.l_inf_sd ** 2
        for q in kv if active else ():
            if q.slice_name == name and groups[q.supernode] >= 2:
                interaction += clamp_interaction_q(
                    q.q_plus, canary_trippable=q.supernode in trippable_groups)
        for p in pairs if active else ():
            if p.slice_name == name and p.site_i in active and p.site_j in active:
                interaction += clamp_interaction_q(
                    p.q_plus, canary_trippable=p.site_i in trippable_sites or p.site_j in trippable_sites)
        # The all-exact execution bypasses the relaxation, including its remainder.
        remainder = _ZERO if picks and not active else extra_remainder_mbpb
        kl = var + bias ** 2 + interaction + remainder
        margin = structural + sqrt_upper_fraction(noise)
        rows.append(SliceEvalResult(name, var, bias, bias ** 2, interaction, kl,
                                    structural, noise, margin, kl <= budget.kl_mbpb, margin <= wall))
    feasible = tier_ok and all(r.kl_ok and r.margin_ok for r in rows)
    return FactoredEvalResult(tuple(rows), tier_ok, feasible, kv, pairs, extra_remainder_mbpb)


def _sequence_digest(records):
    # Fixed-width leaves make the ordered concatenation unambiguous.
    return hashlib.sha256(b"".join(r._commitment for r in records)).hexdigest()


def compute_proof_replay_digest(
    profile_digest: bytes, budget: QualityBudget, picks: Sequence[RelaxationOption],
    total_kl_mbpb: Fraction, lower_bound_ms: Fraction, upper_bound_ms: Fraction,
    duality_gap_ms: Fraction, L_user: Literal[0] = 0, *,
    kv_supernode_q=(), pairwise_q=(), extra_remainder_mbpb=_ZERO, sink_kl_mbpb=_ZERO,
    sinha_zoltners_bound_ms=None, used_fallback_exact=False, unresolved_nodes=0,
    sku_id="default", b_bucket=1, l_bucket=128, slices=MANDATORY_SLICES,
) -> bytes:
    """Commit immutable option hashes, replay inputs, cache identity and solver claims."""
    _digest(profile_digest)
    _index(L_user)
    if L_user:
        raise ValueError("L_user must be zero")
    _bounds(total_kl_mbpb, lower_bound_ms, upper_bound_ms, duality_gap_ms,
            extra_remainder_mbpb, sink_kl_mbpb)
    _name(sku_id)
    _index(b_bucket, 1)
    _index(l_bucket, 1)
    _slices(slices)
    return _sha((
        ABI_VERSION, W53_ABI_PIN, W60_ABI_PIN, str(KL_QUADRATIC_COEFF), profile_digest.hex(),
        (budget.mode, str(budget.kl_mbpb), str(budget.e_max_linf), budget.zero_flip,
         budget.max_tier, str(budget.canary_alpha)),
        _sequence_digest(picks), _sequence_digest(kv_supernode_q), _sequence_digest(pairwise_q),
        str(extra_remainder_mbpb), str(sink_kl_mbpb), str(sinha_zoltners_bound_ms),
        used_fallback_exact, unresolved_nodes, sku_id, b_bucket, l_bucket, slices,
        str(total_kl_mbpb), str(lower_bound_ms), str(upper_bound_ms), str(duality_gap_ms), L_user,
    ))


@dataclass(frozen=True, slots=True)
class AllocationCertificate:
    profile_digest: bytes
    budget: QualityBudget
    picks: tuple[RelaxationOption, ...]
    eval_result: FactoredEvalResult
    sink_kl_mbpb: Fraction
    total_kl_mbpb: Fraction
    lower_bound_ms: Fraction
    upper_bound_ms: Fraction
    duality_gap_ms: Fraction
    sinha_zoltners_bound_ms: Fraction | None
    soundness_tier: Literal[1, 2, 3]
    used_fallback_exact: bool
    unresolved_nodes: int
    proof_replay_digest: bytes
    L_user: Literal[0] = 0
    kv_supernode_q: tuple[KVSupernodeQ, ...] = ()
    pairwise_q: tuple[PairwiseQ, ...] = ()
    extra_remainder_mbpb: Fraction = _ZERO
    sku_id: str = "default"
    b_bucket: int = 1
    l_bucket: int = 128

    def __post_init__(self):
        _digest(self.proof_replay_digest)
        _flags(self.used_fallback_exact)
        _index(self.soundness_tier, 1)
        _index(self.unresolved_nodes)
        _bounds(self.sink_kl_mbpb, self.total_kl_mbpb, self.lower_bound_ms,
                self.upper_bound_ms, self.duality_gap_ms)
        if self.sinha_zoltners_bound_ms is not None:
            _bounds(self.sinha_zoltners_bound_ms)
        if type(self.picks) is not tuple or not self.picks or type(self.budget) is not QualityBudget:
            raise ValueError("invalid certificate inputs")
        _check_picks(self.picks)
        if type(self.eval_result) is not FactoredEvalResult or not self.eval_result.feasible:
            raise ValueError("infeasible certificate")
        if (type(self.kv_supernode_q) is not tuple or type(self.pairwise_q) is not tuple
                or self.eval_result.kv_supernode_q != self.kv_supernode_q
                or self.eval_result.pairwise_q != self.pairwise_q
                or self.eval_result.extra_remainder_mbpb != self.extra_remainder_mbpb):
            raise ValueError("inconsistent replay inputs")
        relaxed = [o for o in self.picks if not o.is_exact]
        if self.used_fallback_exact and (relaxed or self.total_kl_mbpb):
            raise ValueError("invalid exact fallback")
        tier = max((o.stat.soundness_tier for o in relaxed), default=1)
        if tier != self.soundness_tier or tier > self.budget.max_tier or (
                self.budget.mode == "exact" and relaxed):
            raise ValueError("invalid certified tier or mode")
        charged = max(_ZERO, self.eval_result.max_kl_mbpb)
        if self.total_kl_mbpb != charged + self.sink_kl_mbpb or self.total_kl_mbpb > self.budget.kl_mbpb:
            raise ValueError("inconsistent total KL")
        if self.upper_bound_ms != sum(o.latency_ms for o in self.picks) or (
                self.duality_gap_ms != self.upper_bound_ms - self.lower_bound_ms):
            raise ValueError("inconsistent latency bounds")
        if self.proof_replay_digest != compute_proof_replay_digest(
                self.profile_digest, self.budget, self.picks, self.total_kl_mbpb, self.lower_bound_ms,
                self.upper_bound_ms, self.duality_gap_ms, self.L_user,
                kv_supernode_q=self.kv_supernode_q, pairwise_q=self.pairwise_q,
                extra_remainder_mbpb=self.extra_remainder_mbpb, sink_kl_mbpb=self.sink_kl_mbpb,
                sinha_zoltners_bound_ms=self.sinha_zoltners_bound_ms,
                used_fallback_exact=self.used_fallback_exact, unresolved_nodes=self.unresolved_nodes,
                sku_id=self.sku_id, b_bucket=self.b_bucket, l_bucket=self.l_bucket,
                slices=tuple(r.slice_name for r in self.eval_result.per_slice)):
            raise ValueError("proof replay digest mismatch")


def verify_allocation_certificate(cert: AllocationCertificate, *, profile=None, eps_replay_fn=None) -> bool:
    if type(cert) is not AllocationCertificate:
        return False
    try:
        cert.__post_init__()
        # Rebuild the leaves independently, even if a frozen record was mutated in place.
        for records in (cert.picks, cert.kv_supernode_q, cert.pairwise_q):
            if any(r._canonical_digest() != r._commitment for r in records):
                return False
        result = cert.eval_result
        slices = tuple(row.slice_name for row in result.per_slice)
        if profile is not None:
            if (type(profile) is not SensitivityProfile or profile.digest() != cert.profile_digest
                    or profile.slices != slices):
                return False
            stats = {(s.site, s.variant): s for s in profile.stats}
            if ({o.stat.site for o in cert.picks} != {s.site for s in profile.stats}
                    or any(stats.get((o.stat.site, o.stat.variant)) != o.stat for o in cert.picks)):
                return False
        replay = evaluate_factored_budget(
            cert.picks, cert.budget, kv_supernode_q=cert.kv_supernode_q,
            pairwise_q=cert.pairwise_q, extra_remainder_mbpb=cert.extra_remainder_mbpb,
            slices=slices)
        if replay != result:
            return False
    except (ValueError, TypeError, AttributeError, ArithmeticError):
        return False
    return eps_replay_fn is None or eps_replay_fn(cert) is True
