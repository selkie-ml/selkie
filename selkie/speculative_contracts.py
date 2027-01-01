"""Frozen speculative contracts and opt-in bindings to the scalar probe ABI."""
from collections.abc import Mapping
import ctypes as ct
from dataclasses import asdict, dataclass
from enum import Enum, IntFlag
from fractions import Fraction
import hashlib
import json
import math
import os
from typing import NamedTuple

from selkie.contracts import OrderPolicy


ABI = "w60.a0.v1"
Fault = tuple[int, int, int, int]
ZERO: Fault = (0, 0, 0, 0)
FAULT_EMPTY = 0xFFFFFFFF


class ClassTier(str, Enum):
    A = "A"
    B = "B"


class SafetyMask9(IntFlag):
    NO_OVERFLOW = 1
    NO_UNMODELED_FTZ = 2
    SIGNED_ZERO_POLICY = 4
    NAN_PAYLOAD_POLICY = 8
    ZERO_MUL_NAN_GUARDED = 16
    NO_INDETERMINATE_ARITH = 32
    NO_CLAMP_SATURATION = 64
    SINGLE_ROUNDING_FIDELITY = 128
    PADDING_IDENTITY_EXACT = 256


ALL_SAFETY_MASK9 = SafetyMask9(511)
BANNED_CANARY_KINDS = frozenset({"sentinel_gap"})
BANNED_GUARD_FLAGS = frozenset({"SPEC_GUARD_OFF"})
ALLOWED_SOUNDNESS_KINDS = frozenset({"ALGEBRAIC_ENVELOPE", "INTERVAL_ROUND_OUT", "EXACT_BITMAP"})
ALLOWED_PHASES = frozenset({"pre", "inline", "post"})
ALLOWED_GRANULARITIES = frozenset({"lane", "tile", "episode"})
ALLOWED_MARGIN_FORMULAS = frozenset({"exact", "gap", "interval", "bound"})
ALLOWED_FALLBACK_CODES = frozenset({"range", "margin", "escape"})
ALLOWED_ERROR_MODES = frozenset({"ABS", "REL", "K"})
ALLOWED_OBSERVER_TIERS = frozenset({"bits", "ids", "metric"})
ALLOWED_RELATION_TAGS = frozenset({
    "exact", "bit", "ordered", "fp", "topk", "argmax", "l2", "tie", "kl", "tail",
})


def _integer(value, lo=0, hi=None):
    if type(value) is not int or value < lo or (hi is not None and value > hi):
        raise ValueError(f"invalid integer {value!r} for range [{lo}, {hi}]")
    return value


def _bools(*values):
    if any(type(v) is not bool for v in values):
        raise ValueError("expected strict booleans")


def _tag(value, allowed):
    if type(value) is not str or value not in allowed:
        raise ValueError(f"invalid tag {value!r}")


def _fraction(value, *, unit=False):
    if type(value) is not Fraction or value < 0 or (unit and value > 1):
        raise ValueError(f"invalid rational bound {value!r}")


def _bytes(value, size):
    if type(value) is not bytes or len(value) != size:
        raise ValueError(f"expected exactly {size} bytes")


@dataclass(frozen=True, slots=True)
class Packed:
    escaped: bool
    payload: bytes

    def __post_init__(self):
        _bools(self.escaped)
        _bytes(self.payload, 32 if self.escaped else 18)


@dataclass(frozen=True, slots=True)
class Decision:
    token_id: int
    certified: bool

    def __post_init__(self):
        _integer(self.token_id)
        _bools(self.certified)


@dataclass(frozen=True, slots=True)
class EpsilonCertRef:
    safety_mask: int
    delta: Fraction
    mode: str
    lipschitz_a: Fraction
    b: Fraction = Fraction(0)

    def __post_init__(self):
        _integer(self.safety_mask, 0, 511)
        _fraction(self.delta, unit=True)
        _tag(self.mode, ALLOWED_ERROR_MODES)
        _fraction(self.lipschitz_a)
        _fraction(self.b)


@dataclass(frozen=True, slots=True)
class CanaryPredicate:
    phase: str
    granularity: str
    soundness_kind: str
    margin_formula: str
    outward_round_eps: Fraction
    cost_hint: Fraction
    side_effect_free: bool
    fallback_code: str
    streaming_safe_cpu: bool = True
    allow_streaming_fp_guard: bool = False
    smt_status: str = "VERIFIED"
    writes_fault_slot: bool = False
    negated_nan_guard: bool = False

    def __post_init__(self):
        for tag in (self.soundness_kind, self.margin_formula):
            if type(tag) is str and tag.strip().lower() in BANNED_CANARY_KINDS:
                raise ValueError("banned canary")
        _tag(self.phase, ALLOWED_PHASES)
        _tag(self.granularity, ALLOWED_GRANULARITIES)
        _tag(self.soundness_kind, ALLOWED_SOUNDNESS_KINDS)
        _tag(self.margin_formula, ALLOWED_MARGIN_FORMULAS)
        _tag(self.fallback_code, ALLOWED_FALLBACK_CODES)
        _tag(self.smt_status, {"VERIFIED"})
        _fraction(self.outward_round_eps)
        _fraction(self.cost_hint)
        _bools(self.streaming_safe_cpu)
        if (self.side_effect_free is not True or self.allow_streaming_fp_guard is not False
                or self.writes_fault_slot is not False or self.negated_nan_guard is not False):
            raise ValueError("unsafe canary effects or comparison")


@dataclass(frozen=True, slots=True)
class BehaviorContract:
    class_tier: ClassTier | str
    order_policy: OrderPolicy
    epsilon_cert: EpsilonCertRef
    approx_firewall: bool
    opt_in_flag: bool
    ad_vjp_safe: bool
    proof_witness_id: bytes
    observer_tier: str = "ids"
    relation_tag: str = "exact"
    bwd_proof_witness_id: bytes | None = None

    def __post_init__(self):
        if type(self.class_tier) not in (str, ClassTier):
            raise ValueError("invalid class tier")
        object.__setattr__(self, "class_tier", ClassTier(self.class_tier))
        if type(self.order_policy) is not OrderPolicy:
            raise ValueError("expected OrderPolicy")
        cert = self.epsilon_cert
        if type(cert) is not EpsilonCertRef or cert.safety_mask != ALL_SAFETY_MASK9:
            raise ValueError("all nine safety proofs required")
        _bools(self.approx_firewall, self.opt_in_flag, self.ad_vjp_safe)
        _tag(self.observer_tier, ALLOWED_OBSERVER_TIERS)
        _tag(self.relation_tag, ALLOWED_RELATION_TAGS)
        _bytes(self.proof_witness_id, 32)
        if self.bwd_proof_witness_id is not None:
            _bytes(self.bwd_proof_witness_id, 32)
        elif self.ad_vjp_safe:
            raise ValueError("missing backward witness")
        if self.class_tier == ClassTier.A:
            if cert.b or cert.delta:
                raise ValueError("class A requires zero error")
        elif self.approx_firewall or self.order_policy != OrderPolicy.BOUNDED or not self.opt_in_flag:
            raise ValueError("class B requires bounded opt-in outside the firewall")

    def can_union_egraph(self) -> bool:
        return self.class_tier == ClassTier.A


@dataclass(frozen=True, slots=True)
class RaggedWorklist:
    capacity_cap_r: int
    transport: str
    overflow_policy: str
    barrier_budget_us: Fraction
    episode_arena_slice: tuple[int, int]
    abort_threshold: Fraction

    def __post_init__(self):
        _integer(self.capacity_cap_r, 1)
        _tag(self.transport, {"local", "ring", "padded"})
        _tag(self.overflow_policy, {"retry_all", "fault"})
        _fraction(self.barrier_budget_us)
        span = self.episode_arena_slice
        if type(span) is not tuple or len(span) != 2:
            raise ValueError("expected (offset, length)")
        _integer(span[0])
        _integer(span[1], 1)
        _fraction(self.abort_threshold, unit=True)


def _json_value(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(type(value))


@dataclass(frozen=True, slots=True)
class SpeculativeFastPath:
    site_id: int
    fast_ref: int
    reference_ref: int
    canary: CanaryPredicate
    behavior: BehaviorContract
    worklist: RaggedWorklist | None = None
    canary_trippable: bool = True
    abi: str = ABI

    def __post_init__(self):
        _integer(self.site_id)
        _integer(self.fast_ref)
        _integer(self.reference_ref)
        if self.fast_ref == self.reference_ref:
            raise ValueError("fast and reference paths must differ")
        _tag(self.abi, {ABI})
        if type(self.canary) is not CanaryPredicate or type(self.behavior) is not BehaviorContract:
            raise ValueError("invalid predicate or behavior")
        if self.worklist is not None and type(self.worklist) is not RaggedWorklist:
            raise ValueError("invalid worklist")
        _bools(self.canary_trippable)

    def abi_digest(self) -> str:
        data = json.dumps(asdict(self), default=_json_value, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


def validate_guard_flag(flag: str) -> str:
    if type(flag) is not str or not flag.strip() or flag.strip().upper() in BANNED_GUARD_FLAGS:
        raise ValueError("invalid guard flag")
    return flag


def _finite(value, *, nonnegative=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (nonnegative and value < 0)):
        raise ValueError("invalid numeric bound")
    return float(value)


def clamp_interaction_q(q_ij: float, *, canary_trippable: bool = True) -> float:
    _bools(canary_trippable)
    q = _finite(q_ij)
    return max(0.0, q) if canary_trippable else q


def stacked_kl_budget_ok(individual_q, pair_q, budget_kl, trippable_sites=None) -> tuple[bool, float]:
    """Pairs are keyed by (i, j). Either endpoint can remove a negative interaction.

    Uses exact rational accumulation over finite inputs so tiny positive
    interactions cannot round away against larger terms.
    """
    budget = _finite(budget_kl, nonnegative=True)
    sites = None if trippable_sites is None else frozenset(trippable_sites)
    values = individual_q.values() if isinstance(individual_q, Mapping) else individual_q
    pairs = pair_q.items() if isinstance(pair_q, Mapping) else pair_q
    singles = sum((Fraction(_finite(q, nonnegative=True)) for q in values), Fraction(0))
    interactions = sum(
        (Fraction(clamp_interaction_q(q, canary_trippable=sites is None or i in sites or j in sites))
         for (i, j), q in pairs),
        Fraction(0),
    )
    total_exact = singles + interactions
    total_outward = float(total_exact)
    if math.isfinite(total_outward) and Fraction(total_outward) < total_exact:
        total_outward = math.nextafter(total_outward, math.inf)
    return total_exact <= Fraction(budget), total_outward


def propagate_epsilon_rel(r_prev: Fraction, lipschitz_a: Fraction, delta: Fraction,
                          delta_rel: Fraction = Fraction(0)) -> Fraction:
    for value in (r_prev, lipschitz_a, delta, delta_rel):
        _fraction(value)
    propagated = lipschitz_a * r_prev
    return propagated + delta + propagated * delta_rel


def kl_upper_mbpb(e_tot: float) -> float:
    e = _finite(e_tot, nonnegative=True)
    return 186.352 * e * e


def strict_outward_margin_pass(margin_lower: float, two_eps_upper: float) -> bool:
    return (math.isfinite(margin_lower) and math.isfinite(two_eps_upper)
            and margin_lower > two_eps_upper)


def pack_fault_word(op_ordinal: int, trap_code: int) -> int:
    """Sort by ordinal then trap, reserving the all-ones combination for empty."""
    _integer(op_ordinal, 0, 0xFFFFFF)
    _integer(trap_code, 1, 0xFF)
    word = (op_ordinal << 8) | trap_code
    if word == FAULT_EMPTY:
        raise ValueError("reserved empty fault word")
    return word


def fault_min_cas(current: int, candidate: int) -> int:
    _integer(current, 0, FAULT_EMPTY)
    _integer(candidate, 1, FAULT_EMPTY - 1)
    return min(current or FAULT_EMPTY, candidate)


def fault_slot_is_clear(slot: Fault) -> bool:
    if type(slot) is not tuple or len(slot) != 4:
        raise ValueError("expected four fault words")
    for value in slot:
        _integer(value, 0, FAULT_EMPTY)
    return slot[0] in (0, FAULT_EMPTY)


def fault_slot_commit_allowed(slot: Fault) -> bool:
    return fault_slot_is_clear(slot)


def merge_fault_slot(slot: Fault, op_ordinal: int, trap_code: int,
                     lane: int = 0, value: int = 0) -> Fault:
    """Keep the first (word, lane, value, reserved) record at the minimum word."""
    fault_slot_is_clear(slot)
    _integer(lane, 0, FAULT_EMPTY)
    _integer(value, 0, FAULT_EMPTY)
    word = fault_min_cas(slot[0], pack_fault_word(op_ordinal, trap_code))
    return slot if word == slot[0] else (word, lane, value, 0)


def validate_bf16_words(words) -> tuple[int, ...]:
    words = tuple(words)
    if len(words) != 16:
        raise ValueError("expected 16 BF16 words")
    return tuple(_integer(w, 0, 65535) for w in words)


def validate_int32_coord(v) -> int:
    return _integer(v, -(1 << 31), (1 << 31) - 1)


class VocabResult(NamedTuple):
    decision: Decision
    retry_ids: tuple[int, ...]
    retry_count: int
    retry_overflow: bool
    staged_scores: tuple[int, ...]


_U8, _U16, _U32 = ct.c_uint8, ct.c_uint16, ct.c_uint32
_I8, _I32, _I64 = ct.c_int8, ct.c_int32, ct.c_int64


def _fault(slot):
    fault_slot_is_clear(slot)
    return (_U32 * 4)(*slot)


def _check(status):
    if status:
        raise ValueError("probe rejected input or encountered an existing fault")


def _signed_bytes(data, size):
    if isinstance(data, (bytes, bytearray)):
        if len(data) != size:
            raise ValueError("incorrect buffer size")
        return (_I8 * size).from_buffer_copy(data)
    values = tuple(data)
    if len(values) != size:
        raise ValueError("incorrect element count")
    return (_I8 * size)(*(_integer(v, -128, 127) for v in values))


def _shape(v, d):
    _integer(v, 1, 0xFFFFFFFF)
    _integer(d, 1, 0xFFFFFFFF)


class W60ProbeLib:
    """Checked value API. Bound *_raw functions accept caller-owned C buffers directly."""

    def __init__(self, so_path: str | os.PathLike[str]):
        self.raw = ct.CDLL(os.fspath(so_path))

        def bind(name, *args, result=ct.c_int):
            func = getattr(self.raw, name)
            func.argtypes = args
            func.restype = result
            return func

        u8, u16, u32 = map(ct.POINTER, (_U8, _U16, _U32))
        i8, i64 = map(ct.POINTER, (_I8, _I64))
        self.abi_raw = bind("w60_probe_abi", result=ct.c_char_p)
        if self.abi() != ABI:
            raise ValueError("probe ABI mismatch")
        self.encode_raw = bind("w60_a_encode_bf16_16", u16, u8, u32, u8, u32)
        self.decode_raw = bind("w60_a_decode_bf16_16", u8, _U32, _U8, u16)
        self.head_raw = bind("w60_b_head_cert_pair", _I32, _I32, u32, u8, u32)
        self.head_ref_raw = bind("w60_b_head_ref_pair", _I32, _I32, u32, u32)
        self.check_margin_i64_raw = bind("w60_b_check_margin_i64", _I64, _I64, _I64, u8)
        self.sdot6_vocab_decide_raw = bind(
            "w60_b_sdot6_vocab_decide", i8, i8, i8, _U32, _U32, _I64, i64, u32,
            _U32, u32, u8, u32, u8, u32,
        )
        self.sdot6_vocab_ref_raw = bind("w60_b_sdot6_vocab_ref", i8, i8, _U32, _U32, u32, u32)
        self.fault_min_cas_u32_raw = bind("w60_b_fault_min_cas_u32", u32, _U32, _U32, _U32, _U32)
        self.wipe_zero_raw = bind("w60_wipe_zero", ct.c_void_p, ct.c_size_t)
        self.verify_zero_raw = bind("w60_verify_zero", ct.c_void_p, ct.c_size_t, result=ct.c_uint64)

    def abi(self) -> str:
        return self.abi_raw().decode("ascii")

    def encode(self, words, fault_slot=ZERO) -> Packed:
        src = (_U16 * 16)(*validate_bf16_words(words))
        dest, length, escaped = (_U8 * 32)(), _U32(), _U8()
        _check(self.encode_raw(src, dest, length, escaped, _fault(fault_slot)))
        return Packed(bool(escaped.value), bytes(dest[:length.value]))

    def decode(self, block: Packed) -> tuple[int, ...]:
        if type(block) is not Packed:
            raise ValueError("expected Packed")
        n = len(block.payload)
        src, dest = (_U8 * n).from_buffer_copy(block.payload), (_U16 * 16)()
        _check(self.decode_raw(src, n, block.escaped, dest))
        return tuple(dest)

    def head(self, x, y, fault_slot=ZERO) -> Decision:
        token, cert = _U32(), _U8()
        _check(self.head_raw(validate_int32_coord(x), validate_int32_coord(y),
                             token, cert, _fault(fault_slot)))
        return Decision(token.value, bool(cert.value))

    def head_ref(self, x, y, fault_slot=ZERO) -> int:
        token = _U32()
        _check(self.head_ref_raw(validate_int32_coord(x), validate_int32_coord(y),
                                 token, _fault(fault_slot)))
        return token.value

    def check_margin_i64(self, top1, top2, eps_abs) -> bool:
        for v in (top1, top2, eps_abs):
            _integer(v, -(1 << 63), (1 << 63) - 1)
        passed = _U8()
        status = self.check_margin_i64_raw(top1, top2, eps_abs, passed)
        return status == 0 and bool(passed.value)

    def sdot6_vocab_decide(self, x_q, w_q6, w_exact, vocab_v, dim_d, eps_abs,
                           cap_r=0, fault_slot=ZERO) -> VocabResult:
        """Use flat row-major weights and a caller-proved absolute score error bound.

        The count covers the entire ambiguity band. Only the first cap_r IDs
        are retained, in vocabulary order. Every replay scans all exact rows.
        """
        _shape(vocab_v, dim_d)
        _integer(eps_abs, 0, (1 << 63) - 1)
        _integer(cap_r, 0, 0xFFFFFFFF)
        x = _signed_bytes(x_q, dim_d)
        approx = _signed_bytes(w_q6, vocab_v * dim_d)
        exact = _signed_bytes(w_exact, vocab_v * dim_d)
        scores = (_I64 * vocab_v)()
        ids = (_U32 * min(cap_r, vocab_v))() if cap_r else None
        count, overflow, token, cert = _U32(), _U8(), _U32(), _U8()
        _check(self.sdot6_vocab_decide_raw(x, approx, exact, vocab_v, dim_d, eps_abs,
                                          scores, ids, cap_r, count, overflow, token, cert,
                                          _fault(fault_slot)))
        recorded = () if ids is None else tuple(ids[:count.value])
        return VocabResult(Decision(token.value, bool(cert.value)), recorded, count.value,
                           bool(overflow.value), tuple(scores))

    def sdot6_vocab_ref(self, x_q, w_exact, vocab_v, dim_d, fault_slot=ZERO) -> int:
        _shape(vocab_v, dim_d)
        token = _U32()
        _check(self.sdot6_vocab_ref_raw(_signed_bytes(x_q, dim_d),
                                       _signed_bytes(w_exact, vocab_v * dim_d),
                                       vocab_v, dim_d, token, _fault(fault_slot)))
        return token.value

    def fault_min_cas_u32(self, slot: Fault, op_ordinal, trap_code, lane=0, value=0) -> Fault:
        buf = _fault(slot)
        pack_fault_word(op_ordinal, trap_code)
        _integer(lane, 0, FAULT_EMPTY)
        _integer(value, 0, FAULT_EMPTY)
        _check(self.fault_min_cas_u32_raw(buf, op_ordinal, trap_code, lane, value))
        return tuple(buf)

    def wipe_and_verify(self, buf) -> bool:
        view = memoryview(buf).cast("B")
        data = (_U8 * len(view)).from_buffer(view)
        _check(self.wipe_zero_raw(data, len(view)))
        return self.verify_zero_raw(data, len(view)) == 0
