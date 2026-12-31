"""Immutable, source-bound rewrite decisions before physical scheduling."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from hashlib import blake2b, sha256
from marshal import dumps
from math import gcd, isfinite, lcm, prod
from secrets import token_bytes
from typing import Literal

import numpy as np

from ..algebra.fidelity import FidelityTier
from ..contracts import require
from ..dsl import (AlgebraicExposureCertificate, AlgebraicRewriteWitness, AlgebraicRuleId,
                   ObservableContract, STAGE1_ALGEBRAIC_RULES, STAGE2_ALGEBRAIC_RULES,
                   algebraic_certificate_digest)
from ..ir import (DTYPE_BYTES, LayerVisit, ModelSpec, VisitTemplateTable,
                  _index_verified_visits, block_scale_dtype, build_visit_template_table)
from ..model_sim import _ATTENTION
from ..numeric import bf16_fence_np, swar_e4m3fnuz_unpack
from ..ops import OpKind as K
from ..pack import pack_q4_g64, unpack_q4_g64
from ..verifier import (_check_pure_descriptor, derive_commit_bindings,
                        verify_algebraic_exposure_soundness)
from .causal_slice import _verified_quotient, specialize_causal_slice
from .subgraph_ir import _E2M1, _E4M3, _nearest, decode_codec, encode_codec

__all__ = (
    "TemplateCacheKey", "template_family_key", "assignment_seal_key",
    "SemanticPrecondition", "meet_preconditions", "join_preconditions",
    "precondition_covers", "check_rewrite_legality", "PrefusionRewrite",
    "RejectedRewrite", "PrefusionPlan", "build_prefusion_plan",
    "prefusion_digest", "verify_prefusion",
    "GammaFoldPolicy", "GainFoldSummary", "GammaFoldReport", "GammaFoldResult",
    "GammaMetrics", "BOUNDED_KL_0P1", "BOUNDED_KL_PRECONDITION", "calibrate_gamma", "fold_gamma",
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


BOUNDED_KL_0P1 = FidelityTier.BOUNDED_METRIC
BOUNDED_KL_PRECONDITION = SemanticPrecondition(observations=frozenset({"bounded_kl_0p1"}))
_BITWISE = SemanticPrecondition(observations=frozenset({"bitwise"}))
_ROW_FP8 = ("fp8_e4m3fn", "fp8_e4m3fnuz")
_GAMMA_KEY = token_bytes(32)


@dataclass(frozen=True, slots=True)
class GammaFoldPolicy:
    fmt: str
    group_size: int
    scale_dtype: str
    tensor_scale: float = 1.
    has_master_fp: bool = False


@dataclass(frozen=True, slots=True)
class GainFoldSummary:
    group_constant: bool
    pow2: bool
    max_group_dr: float
    sign_pos: bool
    scale_exp_ok: bool
    has_master_fp: bool
    unit_magnitude: bool = False


@dataclass(frozen=True, slots=True)
class GammaMetrics:
    excess_mbpb: float
    direct_mbpb: float

    @property
    def admitted(self) -> bool:
        return isfinite(self.direct_mbpb) and isfinite(self.excess_mbpb) and self.excess_mbpb <= .1


@dataclass(frozen=True, slots=True)
class GammaFoldReport:
    """Process-local proof for one entire fanout, with metrics in consumer/slice order."""
    norm_id: str
    policy: GammaFoldPolicy
    summary: GainFoldSummary
    precondition: SemanticPrecondition
    metrics: tuple[tuple[str, tuple[GammaMetrics, ...]], ...]
    replacement_digest: bytes
    seal: bytes = b""


@dataclass(frozen=True, slots=True)
class GammaFoldResult:
    replacements: tuple[tuple[str, np.ndarray], ...]
    report: GammaFoldReport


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
    allow_static_gamma_fold: bool = False
    gamma_reports: tuple[GammaFoldReport, ...] = ()


def check_rewrite_legality(rule, *, acc_dtype="f32", sticky_round=False, group_size=1,
                           codec="", scale_dtype="", gain_power_of_two=False,
                           gain_group_constant=False, crosses=(), established=None,
                           required=None, contract=None, scale_exp_ok=False, sign_pos=False,
                           symmetric=False, has_master_fp=False, max_group_dr=None,
                           fidelity=FidelityTier.EXACT_0ULP, mode="commit",
                           metrics=(), unit_magnitude=False) -> tuple[bool, str]:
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
        unit_magnitude = meta.get("unit_magnitude", unit_magnitude)
        crosses = meta.get("crosses", crosses)
        fidelity, mode = rewrite.fidelity, rewrite.mode
        scale_exp_ok = meta.get("scale_exp_ok", scale_exp_ok)
        sign_pos = meta.get("sign_pos", sign_pos)
        symmetric = meta.get("symmetric", symmetric)
        has_master_fp = meta.get("has_master_fp", has_master_fp)
        max_group_dr = meta.get("max_group_dr", max_group_dr)
        metrics = meta.get("metrics", metrics)
        if rule == "unified_kv_range" and rewrite.mode != "variant":
            return False, "unified KV range is variant only"
    if required is not None and established is not None and not precondition_covers(established, required):
        return False, "missing semantic precondition"
    if acc_dtype != "f32":
        return False, "reductions, norms, softmax and router dots require f32 accumulation"
    name = rule.lower()
    bounded = fidelity is BOUNDED_KL_0P1
    if fidelity is not FidelityTier.EXACT_0ULP and not (bounded and name == "static_gamma_fold"):
        return False, "exact fidelity required"
    if "gamma" in name and "fold" in name:
        if type(group_size) is not int or group_size < 1:
            return False, "invalid group size"
        if sticky_round:
            return False, "cannot move a gain across sticky rounding"
        if codec in _ROW_FP8:
            return False, "FP8 weight storage has no row scale plane"
        if bounded:
            if (mode != "variant" or type(contract) is not ObservableContract
                    or contract.finite_scope != "declared" or contract.full or contract.mode == "train_fwd_bwd"
                    or any(type(f) is not SemanticPrecondition or "bitwise" in f.observations
                           or not precondition_covers(f, BOUNDED_KL_PRECONDITION)
                           for f in (established, required))):
                return False, "bounded KL variant requires an explicit observation contract"
            if (has_master_fp is not True or sign_pos is not True or not metrics
                    or not all(type(m) is GammaMetrics and m.admitted for m in metrics)):
                return False, "missing master, positive gain or calibration proof"
            policy = GammaFoldPolicy(codec, group_size, scale_dtype, has_master_fp=True)
            if (not _valid_policy(policy, group_size) or codec in ("q4_g64", "mxfp8")
                    or codec == "nvfp4_e8m0" and not (
                        type(max_group_dr) in (int, float) and 1 <= max_group_dr <= 3)):
                return False, "unsupported requantization or gain spread"
        else:
            # Abstract, untyped scalar witnesses in rewrite search do not
            # transform stored scales. Physical folds always need range proof.
            abstract = (name == "gamma_fold" and not codec and not scale_dtype and group_size == 1
                        and established is not None and required is not None and gain_group_constant is True)
            if not abstract and unit_magnitude is not True:
                return False, "unproved activation rounding across gain"
            scalar = (group_size == 1 and codec != "q4_g64"
                      and scale_dtype in ("float16", "fp16", "float32", "f32", "bf16"))
            if (mode != "commit" or gain_power_of_two is not True
                    or not scalar and gain_group_constant is not True):
                return False, "gain must be a group-constant power of two"
            signed = symmetric is True and codec != "q4_g64"
            if not abstract and (scale_exp_ok is not True or not (scalar or signed or sign_pos is True)):
                return False, "missing scale range or sign proof"
            if "mxfp8" in codec.lower() or "e8m0" in (codec + scale_dtype).lower():
                if not (codec == "mxfp8" and group_size == 32 and scale_dtype in ("e8m0", "ue8m0")
                        and has_master_fp is True):
                    return False, "unproved E8M0 scale transformation"
    barriers = (crosses,) if type(crosses) is str else crosses
    for barrier in ("tanh", "softmax", "inverse_rms"):
        if any(barrier in x.lower() for x in barriers) or ("reassoc" in name and barrier in name):
            return False, f"cannot reassociate across {barrier}"
    if ("blend" in name or "mix" in name) and (sticky_round is not True or "unpreserved" in name):
        return False, "low precision blend and mix require sticky_round=True"
    return True, ""


def _valid_policy(p, width):
    if (type(p) is not GammaFoldPolicy or p.has_master_fp is not True
            or type(p.group_size) is not int or p.group_size <= 0 or width % p.group_size
            or type(p.tensor_scale) not in (float, int) or not isfinite(p.tensor_scale)
            or p.tensor_scale <= 0 or p.fmt != "nvfp4_e4m3fn" and p.tensor_scale != 1):
        return False
    if p.fmt == "bf16":
        return p.group_size == 1 and p.scale_dtype in ("bf16", "float32", "f32")
    if p.fmt in _ROW_FP8:
        return p.group_size == width and p.scale_dtype in ("float32", "f32", "float16", "fp16")
    if p.fmt == "q4_g64":
        return p.group_size == 64 and p.scale_dtype in ("float16", "fp16", "float32", "f32")
    if p.fmt == "mxfp8":
        return p.group_size == 32 and p.scale_dtype in ("e8m0", "ue8m0")
    if p.fmt == "nvfp4_e4m3fn":
        return p.group_size == 16 and p.scale_dtype in ("e4m3fn", "fp8_e4m3fn")
    return p.fmt == "nvfp4_e8m0" and p.group_size == 16 and p.scale_dtype in ("e8m0", "ue8m0")


def _quantized(w, policy, row_scales=None):
    """Offline reference quantization of a floating master, in [output, input] order."""
    fmt = policy.fmt
    dtype = np.float16 if policy.scale_dtype in ("float16", "fp16") else np.float32
    if fmt == "bf16":
        return bf16_fence_np(w).astype(np.float64)
    if fmt == "q4_g64":
        return unpack_q4_g64(*pack_q4_g64(w, scale_dtype=dtype)).astype(np.float64)
    if fmt == "mxfp8":
        return decode_codec(*encode_codec(w, fmt), fmt)
    if fmt == "nvfp4_e4m3fn":
        packed = encode_codec(w, "nvfp4", tensor_scale=policy.tensor_scale)
        return decode_codec(*packed, "nvfp4", tensor_scale=policy.tensor_scale)
    if fmt == "nvfp4_e8m0":
        # Simulation only. Selkie's nvfp4 wire format uses E4M3FN scales.
        groups = w.reshape(-1, 16)
        peak = np.max(abs(groups), axis=1, keepdims=True)
        scale = np.exp2(np.ceil(np.log2(np.where(peak > 0, peak / 6, 1))).clip(-127, 127))
        codes = _nearest(abs(groups) / scale, _E2M1)
        return (np.copysign(_E2M1[codes], groups) * scale).reshape(w.shape)
    grid = (_E4M3 if fmt == "fp8_e4m3fn" else
            swar_e4m3fnuz_unpack(np.arange(128, dtype=np.uint8)).astype(np.float64))
    if row_scales is None:
        peak = np.max(abs(w), axis=1)
        row_scales = np.where(peak > 0, peak / grid[-1], 1).astype(dtype)
    require(isinstance(row_scales, np.ndarray) and row_scales.shape in ((len(w),), (len(w), 1))
            and row_scales.dtype == dtype
            and np.isfinite(row_scales).all() and (row_scales > 0).all(), "invalid FP8 row scales")
    scales = row_scales.astype(np.float64).reshape(-1, 1)
    return np.copysign(grid[_nearest(abs(w) / scales, grid)], w) * scales


def _metrics(x, g, w, original, folded):
    def log_softmax(z):
        z -= np.max(z, axis=-1, keepdims=True)
        return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))

    def kl(a, b):
        return float(np.mean(np.sum(np.exp(a) * (a - b), axis=-1)))

    xg = x * g
    r = log_softmax(xg @ w.T)
    u = log_softmax(xg @ original.T)
    f = log_softmax(x @ folded.T)
    return GammaMetrics(372.70415 * (kl(r, f) - kl(r, u)), 372.70415 * kl(u, f))


def _simulate(policy, x_norm, master, gain, row_scales):
    require(master.ndim == 2 and min(master.shape) > 0 and master.dtype.kind == "f"
            and not master.flags.writeable and _valid_policy(policy, master.shape[1])
            and np.isfinite(master).all(), "expected a read-only floating master and complete groups")
    require(policy.fmt not in _ROW_FP8 or row_scales is not None, "missing FP8 row scales")
    x = np.asarray(x_norm, np.float64)
    g = np.asarray(gain, np.float64)
    require(x.ndim in (2, 3) and x.size and x.shape[-1] == master.shape[1]
            and g.shape == (master.shape[1],) and np.isfinite(x).all() and np.isfinite(g).all()
            and (g != 0).all(), "invalid calibration rows or gain")
    w = master.astype(np.float64, copy=False)
    replacement = w * g
    original = _quantized(w, policy, row_scales)
    folded = _quantized(replacement, policy)
    require(np.isfinite(replacement).all() and np.isfinite(original).all()
            and np.isfinite(folded).all(), "nonfinite folded weights")
    slices = x.reshape(-1, *x.shape[-2:])
    metrics = tuple(_metrics(rows, g, w, original, folded) for rows in slices)
    exact = np.array_equal(folded, original * g)
    return replacement, metrics, exact


def calibrate_gamma(policy: GammaFoldPolicy, x_norm: np.ndarray, master: np.ndarray,
                    gain: np.ndarray, *, row_scales: np.ndarray | None = None
                    ) -> tuple[GammaMetrics, ...]:
    """Measure each [rows, K] slice, including rejected candidates. Grants no rewrite."""
    return _simulate(policy, x_norm, master, gain, row_scales)[1]


class _GammaGraph:
    """Index the full source before any repeated visit is removed."""

    def __init__(self, spec, contract):
        self.weights = {w.name: w for p in spec.weight_packs for w in p.weights}
        self.shared = {w.tied_to for w in self.weights.values() if w.tied_to}
        self.shared.update(w.alias_group for w in self.weights.values() if w.alias_group)
        self.shared.update(contract.trainable or ())
        self.observed = {x for x, mask in contract.roots if mask}
        self.observed.update(x for b in spec.commit_bindings for x in b.values)
        self.observed.update(contract.coupled)
        self.users = defaultdict(list)
        self.weight_users = Counter()
        self.scope = {}
        for i, scope in enumerate((spec.pre_ops, *(v.ops for v in spec.visits), spec.post_ops)):
            for op in scope:
                self.scope[op.op_id] = i
                self.weight_users.update(op.weights)
                for x in op.inputs:
                    self.users[x].append(op)

    def fanout(self, norm, policy):
        if norm.op is not K.RMSNorm or len(norm.outputs) != 1:
            return ()
        u = norm.outputs[0]
        users = self.users[u.name]
        width = u.shape[-1]
        attrs = dict(norm.attrs)
        if (not users or u.name in self.observed or attrs.get("gate", "none") != "none"
                or not _valid_policy(policy, width)):
            return ()
        for op in (norm, *users):
            a = dict(op.attrs)
            if (len(op.weights) != 1 or len(op.inputs) != 1 or op.state_reads or op.state_writes
                    or self.scope[op.op_id] != self.scope[norm.op_id]
                    or any(a.get(k) for k in ("rot128", "defer_peak", "bf16_before_scale",
                                              "sticky_round", "bias", "softcap"))):
                return ()
            w = self.weights.get(op.weights[0])
            if (w is None or not w.read_only or w.tied_to or w.alias_group or w.name in self.shared
                    or w.name in self.observed or self.weight_users[w.name] != 1):
                return ()
            if op is norm:
                d = attrs.get("group_size") or (attrs.get("dim") if attrs.get("per_head") else width)
                if not d or width % d or w.shape not in ((d,), (width,)):
                    return ()
                continue
            segments = a.get("segments", ())
            if (op.op is not K.Linear or len(w.shape) != 2 or w.shape[1] != width
                    or a.get("codec", w.codec) != w.codec or len(op.outputs) != len(segments)
                    or not segments or sum(segments) != w.shape[0]):
                return ()
            if policy.fmt in ("nvfp4_e4m3fn", "mxfp8"):
                codec = "nvfp4" if policy.fmt == "nvfp4_e4m3fn" else "mxfp8"
                if w.codec != codec or w.group_size != policy.group_size:
                    return ()
                try:
                    block_scale_dtype(w.codec, w.scale_dtype)
                except ValueError:
                    return ()
            elif policy.fmt == "nvfp4_e8m0":
                # Only an explicitly labelled offline representation is eligible.
                if w.codec != policy.fmt or w.group_size != 16 or w.scale_dtype != policy.scale_dtype:
                    return ()
            elif w.codec != policy.fmt:
                return ()
            elif policy.fmt != "bf16":
                if w.group_size != (0 if policy.fmt in _ROW_FP8 else policy.group_size):
                    return ()
                if w.scale_dtype != policy.scale_dtype:
                    return ()
        return tuple(users)


def _gamma_seal(source, report):
    return blake2b(_hash(source, replace(report, seal=b"")), key=_GAMMA_KEY, digest_size=32).digest()


def _gamma_rewrite(norm, users, report, contract):
    p, s, facts = report.policy, report.summary, report.precondition
    exact = "bitwise" in facts.observations
    metadata = (("codec", p.fmt), ("group_size", p.group_size), ("scale_dtype", p.scale_dtype),
                ("gain_power_of_two", s.pow2), ("gain_group_constant", s.group_constant),
                ("unit_magnitude", s.unit_magnitude),
                ("sign_pos", s.sign_pos), ("symmetric", p.fmt != "q4_g64"),
                ("scale_exp_ok", s.scale_exp_ok), ("has_master_fp", s.has_master_fp),
                ("max_group_dr", s.max_group_dr), ("metrics", tuple(
                    m for _, rows in report.metrics for m in rows)),
                ("replacement_digest", report.replacement_digest))
    rewrite = PrefusionRewrite(
        "static_gamma_fold:" + norm.op_id, "static_gamma_fold",
        (norm.op_id, *(op.op_id for op in users)), tuple(t.name for op in users for t in op.outputs),
        "commit" if exact else "variant", FidelityTier.EXACT_0ULP if exact else BOUNDED_KL_0P1,
        precondition=facts, metadata=metadata)
    ok, _ = check_rewrite_legality(rewrite, established=facts, contract=contract)
    return rewrite if ok else None


def fold_gamma(spec: ModelSpec, norm_id: str, *, contract: ObservableContract,
               policy: GammaFoldPolicy, masters: Mapping[str, np.ndarray], x_norm: np.ndarray,
               precondition: SemanticPrecondition = _BITWISE,
               row_scales: Mapping[str, np.ndarray] | None = None) -> GammaFoldResult | None:
    """Fold a complete RMSNorm fanout from original, read-only FP masters.

    Supply BOUNDED_KL_PRECONDITION to request offline requantization. Row-scaled
    FP8 is calibration-only until the packer stores scales. Calibration rows are
    normalized before gain and may have a leading slice axis.
    """
    if (type(contract) is not ObservableContract or contract.finite_scope != "declared"
            or contract.full or contract.mode == "train_fwd_bwd" or type(policy) is not GammaFoldPolicy
            or type(precondition) is not SemanticPrecondition or not policy.has_master_fp
            or policy.fmt in _ROW_FP8):
        return None
    bitwise = "bitwise" in precondition.observations
    if not bitwise and (policy.fmt in ("q4_g64", "mxfp8")
                        or not precondition_covers(precondition, BOUNDED_KL_PRECONDITION)):
        return None
    graph = _GammaGraph(spec, contract)
    norm = next((o for o in spec.ops if o.op_id == norm_id), None)
    users = graph.fanout(norm, policy) if norm else ()
    if not users:
        return None
    names = tuple(o.weights[0] for o in (norm, *users))
    for name in names:
        a = masters.get(name)
        if (not isinstance(a, np.ndarray) or a.dtype.kind != "f" or a.flags.writeable
                or a.shape != graph.weights[name].shape or not np.isfinite(a).all()
                or any(np.may_share_memory(a, b) for k, b in masters.items() if k != name)):
            return None
    offset = dict(norm.attrs).get("scale_offset", 0.)
    gamma = masters[names[0]]
    codec = graph.weights[names[0]].codec
    if codec not in ("bf16", "fp16", "f32"):
        return None

    def effective_gain(master):
        # RMSNorm widens the stored weight before adding the offset in FP32.
        stored = bf16_fence_np(master) if codec == "bf16" else master.astype(
            np.float16 if codec == "fp16" else np.float32)
        return stored.astype(np.float32) + np.float32(offset)

    neutral = np.full(gamma.shape, 1. - offset, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        if not np.all(effective_gain(neutral) == 1.):
            return None
        g = np.tile(effective_gain(gamma).astype(np.float64), norm.outputs[0].shape[-1] // gamma.size)
    if (not np.isfinite(g).all() or (g == 0).any()
            or (g < 0).any() and (policy.fmt == "q4_g64" or not bitwise)):
        return None
    groups = g.reshape(-1, policy.group_size)
    dr = float(np.max(abs(groups).max(1) / abs(groups).min(1)))
    constant = bool(np.all(groups == groups[:, :1]))
    pow2 = bool(np.all(np.frexp(abs(g))[0] == .5))
    # Calibration samples cannot bound every activation. Only a sign change
    # commutes with rounding across the entire finite range, including subnormals.
    unit = bool(np.all(abs(g) == 1.))
    if (not isfinite(dr) or bitwise and not (constant and unit)
            or policy.fmt == "nvfp4_e8m0" and dr > 3):
        return None
    replacements = [(names[0], neutral)]
    metrics = []
    representable = True
    for name in names[1:]:
        try:
            replacement, measures, exact = _simulate(
                policy, x_norm, masters[name], g, (row_scales or {}).get(name))
        except ValueError:
            return None
        if not all(m.admitted for m in measures):
            return None
        representable &= exact
        metrics.append((name, measures))
        replacements.append((name, replacement))
    summary = GainFoldSummary(constant, pow2, dr, bool((g > 0).all()), representable, True, unit)
    digest = sha256()
    for name, array in replacements:
        array.flags.writeable = False
        digest.update(_hash(name, array.shape))
        digest.update(array.tobytes())
    report = GammaFoldReport(norm_id, policy, summary, precondition, tuple(metrics), digest.digest())
    if _gamma_rewrite(norm, users, report, contract) is None:
        return None
    report = replace(report, seal=_gamma_seal(_hash(spec, contract), report))
    return GammaFoldResult(tuple(replacements), report)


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


def _discover(spec, contract, allow_variants, *, escaped=(), allow_static_gamma_fold=False,
              gamma_reports=()):
    """Only adjacent dataflow within a scope can remove an intermediate."""
    weights = {w.name: w for p in spec.weight_packs for w in p.weights}
    users = Counter(x for op in spec.ops for x in op.inputs)
    norms = {op.outputs[0].name: op for op in spec.ops if op.op is K.RMSNorm}
    observed = {x for b in spec.commit_bindings for x in b.values}
    observed.update(escaped)
    observed.update(x for x, mask in getattr(contract, "roots", ()) if mask)
    commits, variants, rejected = [], [], []
    owned = set()
    folded = set()
    require(type(gamma_reports) is tuple and (not gamma_reports or allow_static_gamma_fold),
            "gamma reports require static folding opt-in")
    if allow_static_gamma_fold and gamma_reports:
        require(type(contract) is ObservableContract, "missing gamma contract")
        graph = _GammaGraph(spec, contract)
        source = _hash(spec, contract)
        by_id = {o.op_id: o for o in norms.values()}
        for report in gamma_reports:
            require(type(report) is GammaFoldReport and report.norm_id in by_id
                    and report.norm_id not in folded and report.seal == _gamma_seal(source, report),
                    "stale or duplicate gamma proof")
            norm = by_id[report.norm_id]
            consumers = graph.fanout(norm, report.policy)
            require(consumers and norm.outputs[0].name not in observed, "incomplete gamma fanout")
            rewrite = _gamma_rewrite(norm, consumers, report, contract)
            require(rewrite is not None and (allow_variants or rewrite.mode == "commit"),
                    "unauthorized gamma fold")
            if rewrite.mode == "commit":
                commits.append(rewrite)
                owned.update(rewrite.op_ids)
            else:
                variants.append(rewrite)
            folded.add(norm.op_id)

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
            if (op.op is K.Linear and op.inputs[0] in norms
                    and norms[op.inputs[0]].op_id not in folded):
                w = weights[op.weights[0]]
                ids = (norms[op.inputs[0]].op_id, op.op_id)
                _, reason = check_rewrite_legality("static_gamma_fold", codec=w.codec,
                                                   scale_dtype=w.scale_dtype, group_size=w.group_size)
                rejected.append(RejectedRewrite("static_gamma_fold", ids,
                                "missing offline gamma proof" if allow_static_gamma_fold else reason))
            if op.op is K.GatedLowRankMix and attrs.get("rank") == 64:
                rejected.append(RejectedRewrite("mix_reassoc_unpreserved", (op.op_id,),
                                                "rank-64 reassociation crosses tanh and drops sticky_round"))
            if op.op_id in owned or op.state_writes:
                continue
            other = scope[i + 1] if i + 1 < len(scope) else None
            edge = (other is not None and other.op_id not in owned
                    and op.outputs and other.inputs and not other.state_writes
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


def _discover_templates(q, contract, allow_variants, *, allow_static_gamma_fold=False, gamma_reports=()):
    """Discover once per physical key and relocate only visit-local rewrites."""
    # Gains, aliases and calibration evidence belong to individual weights.
    # Never relocate a representative's proof onto a different visit.
    if q.used_fallback or allow_static_gamma_fold or gamma_reports:
        return _discover(q.spec, contract, allow_variants, allow_static_gamma_fold=allow_static_gamma_fold,
                         gamma_reports=gamma_reports)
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
                         gamma_reports: tuple[GammaFoldReport, ...] = (),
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
    return _make_plan(spec, table, contract, regime, allow_variants, digests, count,
                      allow_static_gamma_fold=allow_static_gamma_fold, gamma_reports=gamma_reports)


def _make_plan(spec, table, contract, regime, allow_variants, digests, count, *,
               quotient=None, canonical_source=None, allow_static_gamma_fold=False, gamma_reports=()):
    require(type(table) is VisitTemplateTable and table.visit_count == len(spec.visits)
            and type(regime) is str and regime, "invalid assignment scope")
    if canonical_source is None:
        key = _assignment(spec, table, contract, regime, digests, count)
    else:
        # Same protocol-2 stream as assignment_seal_key, without another source walk.
        rest = _canonical((table, contract, digests, (count,) if digests else (), regime))
        key = sha256(dumps(("assignment", canonical_source, *rest), 2)).digest()
    discover = _discover if quotient is None else _discover_templates
    inventory = discover(spec if quotient is None else quotient, contract, allow_variants,
                         allow_static_gamma_fold=allow_static_gamma_fold, gamma_reports=gamma_reports)
    plan = PrefusionPlan(spec.name, key, *inventory, digests, count,
                         template_table=table, contract=contract, regime=regime,
                         allow_variants=allow_variants, allow_static_gamma_fold=allow_static_gamma_fold,
                         gamma_reports=gamma_reports)
    return replace(plan, digest=prefusion_digest(plan))


def verify_prefusion(spec: ModelSpec, plan: PrefusionPlan) -> None:
    """Replay the legal patterns from source. Rehashing a changed row cannot authorize it."""
    require(type(plan) is PrefusionPlan and plan.model_name == spec.name and type(plan.policy_version) is int
            and plan.policy_version == 1 and type(plan.allow_variants) is bool
            and type(plan.allow_static_gamma_fold) is bool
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
    expected = _discover(spec, plan.contract, plan.allow_variants,
                         allow_static_gamma_fold=plan.allow_static_gamma_fold,
                         gamma_reports=plan.gamma_reports)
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
            ok, reason = check_rewrite_legality(r, established=ref.precondition, contract=plan.contract)
            require(ok, reason)
            require(_hash(r) == _hash(ref), "rewrite does not match source")
    require(_hash(plan.rejected_rewrites) == _hash(expected[2]), "incorrect rejected rewrites")
