"""Public-only sensitivity measurements, retrieval locks and profile seals."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from fractions import Fraction
from hashlib import sha256
import json
import math
from statistics import median
from time import monotonic
from types import MappingProxyType
from typing import Literal

import numpy as np


BPB_PER_NAT = Fraction(37270415, 100000000)
MBPB_PER_NAT = 1000 * BPB_PER_NAT
QUADRATIC_KL_COEFFICIENT = MBPB_PER_NAT / 2
DEFAULT_RADEMACHER_PROBES = 56
DEFAULT_PUBLIC_TARGET_TOKENS = 4
PASSKEY_SLICE_COLS = 32
TOTAL_TOKEN_COLS = DEFAULT_RADEMACHER_PROBES * DEFAULT_PUBLIC_TARGET_TOKENS + PASSKEY_SLICE_COLS
DEFAULT_MAX_SIMULTANEOUS_ESTIMATES = 4096
DEFAULT_WALL_BUDGET_S = 10.0


def _digest(data: object) -> bytes:
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).digest()


def _sha(value: bytes) -> bytes:
    if type(value) is not bytes or len(value) != 32:
        raise ValueError("expected a 32-byte SHA-256 digest")
    return value


def _public(L_user: int) -> None:
    if type(L_user) is not int or L_user != 0:
        raise ValueError("public profiling requires integer L_user == 0")


def _positive(*counts: int) -> None:
    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("expected positive integer counts")


def _nonnegative(x: float | Fraction) -> Fraction:
    if type(x) not in (float, int, Fraction) or x < 0 or (type(x) is float and not math.isfinite(x)):
        raise ValueError("expected a finite nonnegative number")
    return Fraction(x)


def kl_upper_mbpb(e_upper: float | Fraction) -> Fraction:
    return QUADRATIC_KL_COEFFICIENT * _nonnegative(e_upper) ** 2


def kl_upper_mbpb_float(e_upper: float | Fraction) -> float:
    return math.nextafter(float(kl_upper_mbpb(e_upper)), math.inf)


def kappa_upper(m: int, J: int, alpha: float) -> Fraction:
    """Simultaneous Hutchinson MGF inflation, rounded up to millionths.

    At alpha=.05 the (m,J) ceilings are (64,4096) 2.213479 (<2.22),
    (56,2048) 2.286784, (56,4096) 2.364591 and (128,4096) 1.849034.
    """
    _positive(m, J)
    if not 0 < _nonnegative(alpha) < 1:
        raise ValueError("alpha must lie in (0,1)")

    def up(x: float) -> float:
        return math.nextafter(x, math.inf)

    def down(x: float) -> float:
        return math.nextafter(x, -math.inf)

    base = down(math.log(down(3 / up(2 + up(math.exp(-3))))))
    penalty = up(up(up(math.log(J)) - down(math.log(alpha))) / m)
    inner = down(base - penalty)
    if inner <= 0:
        raise ValueError("too few probes for simultaneous coverage")
    hi = up(1 / down(math.sqrt(inner)))
    return Fraction(math.ceil(Fraction(hi) * 10**6), 10**6)


@dataclass(frozen=True, slots=True)
class WeightStats:
    frobenius: float
    spectral: float
    erank: float
    column_norms: tuple[float, ...]
    row_norms: tuple[float, ...]
    mean: float
    variance: float
    excess_kurtosis: float
    max_abs: float
    escape_count: int
    centering_delta: float

    def __post_init__(self) -> None:
        if type(self.escape_count) is not int or self.escape_count < 0:
            raise ValueError("invalid escape count")
        if any(type(v) is not tuple or not v for v in (self.column_norms, self.row_norms)):
            raise ValueError("expected immutable norm vectors")
        for x in (self.frobenius, self.spectral, self.erank, self.variance, self.max_abs,
                  self.centering_delta, *self.column_norms, *self.row_norms):
            if type(x) is not float or not math.isfinite(x) or x < 0:
                raise ValueError("invalid weight magnitude")
        if any(type(x) is not float or not math.isfinite(x) for x in (self.mean, self.excess_kurtosis)):
            raise ValueError("invalid weight moment")


class ProfileMode(StrEnum):
    TIER_A = "analytic_only"
    TIER_B = "rademacher"


@dataclass(frozen=True, slots=True)
class ProfileSiteRecord:
    site: str
    site_class: Literal["U", "B", "KV"]
    bias2: Fraction
    variance: Fraction
    kappa: Fraction = Fraction(1)
    soundness_tier: int = 1
    analytic_only: bool = True
    weight: WeightStats | None = None

    def __post_init__(self) -> None:
        if type(self.site) is not str or not self.site or type(self.site_class) is not str or (
                self.site_class not in ("U", "B", "KV")):
            raise ValueError("invalid site or site class")
        if any(type(x) is not Fraction or x < 0 for x in (self.bias2, self.variance, self.kappa)):
            raise ValueError("site statistics require nonnegative Fractions")
        if (self.bias2 == 0) != (self.site_class == "U") or self.kappa < 1:
            raise ValueError("inconsistent bias class or inflation")
        if type(self.soundness_tier) is not int or self.soundness_tier not in (1, 2, 3):
            raise ValueError("invalid soundness tier")
        if type(self.analytic_only) is not bool or (
                self.weight is not None and type(self.weight) is not WeightStats):
            raise ValueError("invalid site metadata")
        if self.weight is not None:
            self.weight.__post_init__()

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("bias2", "variance", "kappa"):
            data[key] = str(data[key])
        return data


SiteStats = ProfileSiteRecord


def _float_upper(value: Fraction) -> float:
    """Least binary64 upper representation, including positive subnormals."""
    rounded = float(value)
    return math.nextafter(rounded, math.inf) if rounded < value else rounded


def _matrix_stats(a: np.ndarray, scale: float, seed: int, iterations: int, escapes: int) -> WeightStats:
    # Work in max-absolute units. Keep only the smaller Gram matrix.
    x = a if a.shape[0] <= a.shape[1] else a.T
    gram = x @ x.T
    v = np.random.default_rng(seed).standard_normal(len(gram))
    spectral = 0.0
    for _ in range(iterations):
        z = gram @ v
        norm = np.linalg.norm(z)
        if not norm:
            break
        v = z / norm
    if norm:
        spectral = math.sqrt(max(0., float(v @ (gram @ v))))
    sv = np.sqrt(np.maximum(0, np.linalg.eigvalsh(gram)))
    positive = sv[sv > 0]
    p = positive / positive.sum() if positive.size else positive
    erank = math.exp(-float(p @ np.log(p))) if p.size else 0.
    mean, var = float(a.mean()), float(a.var())
    fourth = 0.
    # Limit temporary storage for higher moments on large tensors.
    for start in range(0, len(a), 256):
        block = a[start:start + 256]
        fourth += float(np.sum((block - mean) ** 4))

    def rescale(norm: float) -> float:
        return _float_upper(Fraction(float(norm)) * Fraction(scale))

    return WeightStats(rescale(np.linalg.norm(a)), rescale(spectral), erank,
                       tuple(map(rescale, np.linalg.norm(a, axis=0))),
                       tuple(map(rescale, np.linalg.norm(a, axis=1))),
                       mean * scale, _float_upper(Fraction(var) * Fraction(scale)**2),
                       fourth / a.size / var / var - 3 if var else 0.,
                       scale, escapes, rescale(np.linalg.norm(a.mean(axis=0))))


def profile_tier_a_weights(
    weights: Mapping[str, np.ndarray] | Iterable[tuple[str, np.ndarray]], *,
    site_classes: Mapping[str, str] | None = None, seed: int = 0,
    power_iterations: int = 24, escape_threshold: float = 6., L_user: int = 0,
) -> tuple[ProfileSiteRecord, ...]:
    """Consume one named tensor at a time. Split mean square into column
    bias and centered variance. Explicit U sites charge all energy to variance.
    """
    _public(L_user)
    _positive(power_iterations)
    _nonnegative(escape_threshold)
    records = {}
    for name, tensor in weights.items() if isinstance(weights, Mapping) else weights:
        a = np.asarray(tensor, dtype=np.float64)
        if name in records or not a.ndim or not a.size or not np.isfinite(a).all():
            raise ValueError("duplicate site, empty or nonfinite weight")
        scale = max(abs(float(a.min())), abs(float(a.max())))
        rows = a.reshape(-1, a.shape[-1]) / (scale or 1.)
        escapes = int(np.count_nonzero(np.abs(a) > escape_threshold))
        w = _matrix_stats(rows, scale, seed, power_iterations, escapes)
        kind = (site_classes or {}).get(name, "B" if w.centering_delta else "U")
        # Never form scale**2 in floating point. Even when the display
        # statistic reaches the smallest subnormal the site energy stays exact.
        scale2 = Fraction(scale)**2
        bias = Fraction(float(np.mean(rows.mean(axis=0)**2))) * scale2 if kind != "U" else Fraction(0)
        var = np.mean(rows**2) if kind == "U" else np.var(rows, axis=0).mean()
        records[name] = ProfileSiteRecord(name, kind, bias, Fraction(float(var)) * scale2, weight=w)
    return tuple(records[k] for k in sorted(records))


@dataclass(frozen=True, slots=True)
class PasskeySlice:
    token_ids: tuple[int, ...]
    needle_positions: tuple[int, int]
    answer_positions: tuple[int, int]
    sink: int
    recent: int
    L_user: int = 0
    slice_hash: bytes = field(init=False)

    def __post_init__(self) -> None:
        _public(self.L_user)
        if type(self.token_ids) is not tuple or type(self.needle_positions) is not tuple:
            raise ValueError("expected immutable passkey data")
        n = len(self.token_ids)
        indices = (*self.token_ids, *self.needle_positions, self.sink, self.recent)
        if (any(type(i) is not int or i < 0 for i in indices)
                or self.recent < 2 or type(self.answer_positions) is not tuple
                or any(type(i) is not int for i in self.answer_positions)
                or self.answer_positions != (n - 2, n - 1)
                or len(self.needle_positions) != 2 or len(set(self.needle_positions)) != 2
                or any(not self.sink <= i < n - self.recent for i in self.needle_positions)
                or tuple(self.token_ids[i] for i in self.needle_positions) != self.token_ids[-2:]):
            raise ValueError("invalid passkey layout")
        object.__setattr__(self, "slice_hash", _digest((self.token_ids, self.needle_positions,
                           self.answer_positions, self.sink, self.recent, self.L_user)))

    @property
    def seq_len(self) -> int:
        return len(self.token_ids)


def _validated_passkey(pk: PasskeySlice) -> PasskeySlice:
    if type(pk) is not PasskeySlice:
        raise ValueError("expected a public PasskeySlice")
    copy = replace(pk)
    if copy.slice_hash != _sha(pk.slice_hash):
        raise ValueError("passkey seal mismatch")
    return copy


def build_passkey_slice(seq_len: int = PASSKEY_SLICE_COLS, sink: int = 4, recent: int = 4,
                        seed: int = 0) -> PasskeySlice:
    _positive(seq_len, recent)
    if type(sink) is not int or sink < 0 or recent < 2 or seq_len - recent - sink < 2:
        raise ValueError("need two interior needles and two recent answers")
    rng = np.random.default_rng(seed)
    pos = sorted(rng.choice(np.arange(sink, seq_len - recent), 2, replace=False).tolist())
    ids = rng.integers(0, 1024, seq_len)
    ids[pos] = ids[-2:] = rng.choice(1024, 2, replace=False) + 1024
    return PasskeySlice(tuple(ids.tolist()), tuple(pos), (seq_len - 2, seq_len - 1), sink, recent)


Group = tuple[int, int]


def head_to_kv_group(head_idx: int, heads_per_group: int = 4) -> int:
    _positive(heads_per_group)
    if type(head_idx) is not int or head_idx < 0:
        raise ValueError("invalid head index")
    return head_idx // heads_per_group


@dataclass(frozen=True, slots=True)
class RetrievalGroupStats:
    needle_mass: float
    sensitivity_score: float
    linf_error: float
    prev_adj_attn: float = 0.
    classified: bool = True

    @classmethod
    def from_attention(cls, attention: np.ndarray, passkey: PasskeySlice, sensitivity_score: float,
                       linf_error: float, heads_per_group: int = 4) -> RetrievalGroupStats:
        """Reduce a single group's [query head, answer row, source] attention."""
        a = np.asarray(attention, dtype=np.float64)
        if (a.shape != (heads_per_group, passkey.seq_len, passkey.seq_len)
                or not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1)):
            return cls(0., 0., 0., classified=False)
        pos = np.array(passkey.needle_positions)
        mass = a[:, passkey.answer_positions][:, :, pos].sum(axis=-1).max()
        pos = pos[pos > 0]
        prev = a[:, pos, pos - 1].max(initial=0.)
        return cls(float(mass), sensitivity_score, linf_error, float(prev))

    def covered(self) -> bool:
        return self.classified is True and all(
            isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)
            and math.isfinite(x) and x >= 0 for x in
            (self.needle_mass, self.sensitivity_score, self.linf_error, self.prev_adj_attn))


_LOCK_REASONS = frozenset({"needle_mass", "linf_wall", "sensitivity_spike", "unclassified", "two_hop_relay"})


@dataclass(frozen=True, slots=True)
class RetrievalLockResult:
    num_layers: int
    num_kv_groups: int
    reasons: Mapping[Group, tuple[str, ...]]
    lock_digest: bytes = field(init=False)

    def __post_init__(self) -> None:
        _positive(self.num_layers, self.num_kv_groups)
        pairs = {(l, g) for l in range(self.num_layers) for g in range(self.num_kv_groups)}
        if not isinstance(self.reasons, Mapping) or set(self.reasons) != pairs:
            raise ValueError("incomplete lock coverage")
        for key, why in self.reasons.items():
            if type(key) is not tuple or any(type(i) is not int for i in key):
                raise ValueError("invalid group coordinates")
            if type(why) is not tuple or any(type(s) is not str or s not in _LOCK_REASONS for s in why):
                raise ValueError("invalid lock reasons")
        reasons = {k: self.reasons[k] for k in sorted(pairs)}
        object.__setattr__(self, "reasons", MappingProxyType(reasons))
        object.__setattr__(self, "lock_digest", _digest(self.to_dict()))

    @property
    def locked(self) -> tuple[Group, ...]:
        """All groups requiring EXACT_BF16."""
        return tuple(k for k, why in self.reasons.items() if why)

    @property
    def locked_fraction(self) -> float:
        return len(self.locked) / len(self.reasons)

    @property
    def per_layer_locked_groups(self) -> dict[int, tuple[int, ...]]:
        return {l: tuple(g for g in range(self.num_kv_groups) if self.reasons[l, g])
                for l in range(self.num_layers)}

    def to_dict(self) -> dict:
        return dict(num_layers=self.num_layers, num_kv_groups=self.num_kv_groups,
                    reasons=[(l, g, why) for (l, g), why in self.reasons.items()])


def lock_retrieval_kv_groups(
    groups: Mapping[Group, RetrievalGroupStats], *, num_layers: int = 36, num_kv_groups: int = 8,
    needle_mass_threshold: float = .05, sensitivity_ratio: float = 10., e_max: float = .65,
    tau_relay: float = .05,
    qo_frobenius_to_locked: Mapping[tuple[Group, Group], float] | Callable[[Group, Group], float] | None = None,
) -> RetrievalLockResult:
    """Lock direct risks, then take one relay step into the fixed direct set.

    The sparse matrix is indexed by (source, destination), with omitted edges
    of weight zero. Missing group measurements always require EXACT_BF16.
    """
    _positive(num_layers, num_kv_groups)
    for x in (needle_mass_threshold, sensitivity_ratio, e_max, tau_relay):
        _nonnegative(x)
    keys = [(l, g) for l in range(num_layers) for g in range(num_kv_groups)]
    if set(groups).difference(keys):
        raise ValueError("group outside model")
    valid = {k: v for k, v in groups.items() if v is not None and v.covered()}
    med = median([float(v.sensitivity_score) for v in valid.values()] or [0.])
    reasons = {}
    for key in keys:
        if key not in valid:
            reasons[key] = ("unclassified",)
            continue
        v = valid[key]
        why = []
        if v.needle_mass >= needle_mass_threshold:
            why.append("needle_mass")
        if v.sensitivity_score > 0 and v.sensitivity_score >= sensitivity_ratio * med:
            why.append("sensitivity_spike")
        if v.linf_error >= e_max / 4:
            why.append("linf_wall")
        reasons[key] = tuple(why)
    direct = [k for k in keys if reasons[k]]
    matrix = qo_frobenius_to_locked
    if matrix is not None:
        for src, v in valid.items():
            if not v.prev_adj_attn:
                continue
            terms = []
            for dst in direct:
                norm = matrix(src, dst) if callable(matrix) else matrix.get((src, dst), 0.)
                if norm is None or not math.isfinite(norm) or norm < 0 or (norm and dst not in valid):
                    reasons[src] += ("unclassified",)
                    break
                # A product rounded down at the threshold must never unlock a relay.
                if norm and valid[dst].needle_mass:
                    terms.append(Fraction(float(norm)) * Fraction(float(v.prev_adj_attn))
                                 * Fraction(float(valid[dst].needle_mass)))
            else:
                if sum(terms) >= tau_relay:
                    reasons[src] += ("two_hop_relay",)
    return RetrievalLockResult(num_layers, num_kv_groups, reasons)


def _check_geometry(locks: RetrievalLockResult, num_layers: int, num_kv_groups: int) -> None:
    _positive(num_layers, num_kv_groups)
    if (type(locks) is not RetrievalLockResult
            or (locks.num_layers, locks.num_kv_groups) != (num_layers, num_kv_groups)):
        raise ValueError("retrieval geometry mismatch")


@dataclass(frozen=True, slots=True)
class ProfileMeasurements:
    stats: tuple[ProfileSiteRecord, ...]
    locks: RetrievalLockResult
    passkey_slice: PasskeySlice
    mode: ProfileMode
    m: int
    public_target_tokens: int
    total_token_cols: int
    J: int
    alpha: float
    seed: int

    def __post_init__(self) -> None:
        _positive(self.m, self.public_target_tokens, self.J)
        if (type(self.mode) is not ProfileMode or type(self.locks) is not RetrievalLockResult
                or type(self.passkey_slice) is not PasskeySlice or type(self.stats) is not tuple
                or any(type(s) is not ProfileSiteRecord for s in self.stats)
                or type(self.alpha) is not float or type(self.seed) is not int or self.seed < 0
                or type(self.total_token_cols) is not int):
            raise ValueError("invalid measurements")
        for stat in self.stats:
            stat.__post_init__()
        if len({s.site for s in self.stats}) != len(self.stats):
            raise ValueError("duplicate profile site")
        _validated_passkey(self.passkey_slice)
        if (type(self.locks.reasons) is not MappingProxyType
                or replace(self.locks).lock_digest != _sha(self.locks.lock_digest)):
            raise ValueError("lock seal mismatch")
        n = self.passkey_slice.seq_len
        limit = self.m * self.public_target_tokens + n
        kappa = kappa_upper(self.m, self.J, self.alpha)
        if self.complete:
            if (not 0 < len(self.stats) <= self.J or self.total_token_cols != limit
                    or any(s.analytic_only or s.kappa != kappa for s in self.stats)):
                raise ValueError("inconsistent Tier-B coverage")
        elif not 0 <= self.total_token_cols <= limit or any(not s.analytic_only for s in self.stats):
            raise ValueError("invalid analytic fallback")

    @property
    def complete(self) -> bool:
        return self.mode is ProfileMode.TIER_B

    @property
    def retrieval_slice_hash(self) -> bytes:
        return self.passkey_slice.slice_hash

    def to_dict(self) -> dict:
        return dict(mode=self.mode.value, m=self.m, public_target_tokens=self.public_target_tokens,
                    total_token_cols=self.total_token_cols, J=self.J, alpha=self.alpha, seed=self.seed,
                    stats=[s.to_dict() for s in self.stats], locks=self.locks.to_dict(),
                    lock_digest=self.locks.lock_digest.hex(), retrieval_slice_hash=self.retrieval_slice_hash.hex())


def profile_tier_b_rademacher(
    vjp: Callable[[np.ndarray], Mapping[str, np.ndarray]], *,
    passkey_forward: Callable[[PasskeySlice], RetrievalLockResult],
    tier_a: Iterable[ProfileSiteRecord] = (), passkey_slice: PasskeySlice | None = None,
    m: int = DEFAULT_RADEMACHER_PROBES, public_target_tokens: int = DEFAULT_PUBLIC_TARGET_TOKENS,
    probe_dim: int = 1, J: int = DEFAULT_MAX_SIMULTANEOUS_ESTIMATES, alpha: float = .05,
    seed: int = 0, wall_budget_s: float = DEFAULT_WALL_BUDGET_S, L_user: int = 0,
    num_layers: int = 36, num_kv_groups: int = 8,
) -> ProfileMeasurements:
    """Run one retrieval forward and m VJPs, checking the deadline between calls.

    vjp(r) receives [public_target_tokens, probe_dim] signs and returns each
    site's S.T @ J.T @ sqrt(F_p) @ r. The covariance weighting belongs to the
    caller. A synchronous callback must itself cooperate with a hard deadline.
    Timeout discards every partial estimate, retaining only supplied Tier A.
    """
    _public(L_user)
    _positive(public_target_tokens, probe_dim, num_layers, num_kv_groups)
    _nonnegative(wall_budget_s)
    deadline = monotonic() + wall_budget_s
    kappa = kappa_upper(m, J, alpha)
    pk = build_passkey_slice() if passkey_slice is None else _validated_passkey(passkey_slice)
    baseline = tuple(sorted(tier_a, key=lambda s: s.site))
    sites = {s.site: s for s in baseline}
    if len(sites) != len(baseline) or any(not s.analytic_only for s in baseline):
        raise ValueError("expected unique analytic fallback sites")
    cols = 0
    locks = None

    def result(stats: tuple[ProfileSiteRecord, ...] | None = None) -> ProfileMeasurements:
        mode = ProfileMode.TIER_A if stats is None else ProfileMode.TIER_B
        coverage = locks if locks is not None else lock_retrieval_kv_groups(
            {}, num_layers=num_layers, num_kv_groups=num_kv_groups)
        return ProfileMeasurements(baseline if stats is None else stats, coverage,
                                   pk, mode, m, public_target_tokens, cols, J, alpha, seed)

    if monotonic() >= deadline:
        return result()
    try:
        locks = passkey_forward(pk)
        cols += pk.seq_len
        _check_geometry(locks, num_layers, num_kv_groups)
        rng = np.random.default_rng(seed)
        sums: dict[str, Fraction] = {}
        for _ in range(m):
            if monotonic() >= deadline:
                return result()
            signs = rng.integers(0, 2, (public_target_tokens, probe_dim), dtype=np.int8) * 2 - 1
            values = vjp(signs)
            cols += public_target_tokens
            if monotonic() >= deadline:
                return result()
            if (not 0 < len(values) <= J or (sums and sums.keys() != values.keys())
                    or (sites and sites.keys() != values.keys())):
                raise ValueError("VJP site coverage changed or exceeds J")
            for name, value in values.items():
                if monotonic() >= deadline:
                    return result()
                a = np.asarray(value, dtype=np.float64).ravel()
                if not a.size or not np.isfinite(a).all():
                    raise ValueError("empty or nonfinite VJP")
                # Round squares up, then bound even a sequential reduction
                # of nonnegative terms by n binary64 epsilons.
                with np.errstate(over="ignore", under="ignore"):
                    squares = np.nextafter(a * a, math.inf, where=a != 0, out=np.zeros_like(a))
                    energy = float(squares.sum()) * (1 + a.size * math.ulp(1.))
                    if energy:
                        energy = math.nextafter(energy, math.inf)
                if not math.isfinite(energy):
                    raise ValueError("nonfinite VJP energy")
                sums[name] = sums.get(name, Fraction()) + Fraction(energy)
    except TimeoutError:
        return result()
    stats = []
    for name in sorted(sums):
        original = sites.get(name) or ProfileSiteRecord(name, "U", Fraction(), Fraction())
        stats.append(replace(original, variance=sums[name] * kappa**2 / m, kappa=kappa,
                             soundness_tier=2, analytic_only=False))
    return result() if monotonic() >= deadline else result(tuple(stats))


_DIGEST_NAMES = ("checkpoint_digest", "corpus_digest", "isa_digest", "profiler_digest", "retrieval_slice_hash")


@dataclass(frozen=True, slots=True)
class SensitivityProfile:
    measurements: ProfileMeasurements
    checkpoint_digest: bytes
    corpus_digest: bytes
    isa_digest: bytes
    profiler_digest: bytes
    retrieval_slice_hash: bytes
    L_user: int
    profile_digest: bytes

    @property
    def stats(self) -> tuple[ProfileSiteRecord, ...]:
        return self.measurements.stats

    @property
    def locks(self) -> RetrievalLockResult:
        return self.measurements.locks

    def _payload(self) -> dict:
        _public(self.L_user)
        data = {k: _sha(getattr(self, k)).hex() for k in _DIGEST_NAMES}
        if self.retrieval_slice_hash != self.measurements.retrieval_slice_hash:
            raise ValueError("retrieval slice mismatch")
        return dict(**data, L_user=self.L_user, measurements=self.measurements.to_dict())

    def to_dict(self) -> dict:
        return dict(**self._payload(), profile_digest=self.profile_digest.hex())


def build_sensitivity_profile(
    measurements: ProfileMeasurements, *, checkpoint_digest: bytes, corpus_digest: bytes,
    isa_digest: bytes, profiler_digest: bytes, retrieval_slice_hash: bytes | None = None,
    L_user: int = 0, num_layers: int = 36, num_kv_groups: int = 8,
) -> SensitivityProfile:
    """Bind all public inputs and measurements, excluding elapsed wall time."""
    if type(measurements) is not ProfileMeasurements:
        raise ValueError("invalid profile measurements")
    _check_geometry(measurements.locks, num_layers, num_kv_groups)
    profile = SensitivityProfile(replace(measurements), checkpoint_digest, corpus_digest, isa_digest,
                                 profiler_digest, measurements.retrieval_slice_hash if retrieval_slice_hash is None
                                 else retrieval_slice_hash, L_user, b"")
    return replace(profile, profile_digest=_digest(profile._payload()))


def verify_profile_seal(
    profile: SensitivityProfile, expected_digests: Mapping[str, bytes] | None = None, *,
    expected_profile_digest: bytes | None = None, num_layers: int = 36, num_kv_groups: int = 8,
) -> bool:
    """Verify against a trusted profile pin, provided separately or with the five input digests."""
    if type(profile) is not SensitivityProfile or type(profile.measurements) is not ProfileMeasurements:
        raise ValueError("invalid profile")
    if expected_digests is not None:
        if not set(_DIGEST_NAMES) <= expected_digests.keys() <= {*_DIGEST_NAMES, "profile_digest"}:
            raise ValueError("expected all public digests")
        for name, expected in expected_digests.items():
            if _sha(expected) != _sha(getattr(profile, name)):
                raise ValueError(f"{name} mismatch")
        if expected_profile_digest is None:
            expected_profile_digest = expected_digests.get("profile_digest")
    if expected_profile_digest is None or _sha(expected_profile_digest) != _sha(profile.profile_digest):
        raise ValueError("trusted profile digest required or mismatched")
    _check_geometry(profile.locks, num_layers, num_kv_groups)
    profile.measurements.__post_init__()
    if _digest(profile._payload()) != expected_profile_digest:
        raise ValueError("profile seal mismatch")
    return True


@dataclass(frozen=True, slots=True)
class NormNodeDescriptor:
    node_digest: bytes | str
    op_kind: str
    is_residual_write: bool
    exclusive_ssa_use: bool
    skip_bypass_exposed: bool
    has_alias_escape: bool
    row_uniform_positive_finite_scale: bool
    radial_eps_over_r2: float

    def __post_init__(self) -> None:
        key = self.node_digest
        if type(key) is str and len(key) == 64:
            key = bytes.fromhex(key)
        object.__setattr__(self, "node_digest", _sha(key))
        if any(type(flag) is not bool for flag in (
            self.is_residual_write, self.exclusive_ssa_use, self.skip_bypass_exposed,
            self.has_alias_escape, self.row_uniform_positive_finite_scale
        )):
            raise ValueError("expected boolean SSA facts")


@dataclass(frozen=True, slots=True)
class SkipFreePrenormEntry:
    skip_free_prenorm: bool
    nullspace_tag: Literal["PRE_RMS_RADIAL", "NONE"]
    gamma: float
    reason: str


_PRENORM = {"pre_q_norm", "pre_k_norm", "post_fork_norm_input", "pre_final_rmsnorm"}


def build_skip_free_prenorm_table(nodes: Iterable[NormNodeDescriptor]) -> dict[bytes, SkipFreePrenormEntry]:
    table = {}
    for node in nodes:
        if node.node_digest in table:
            raise ValueError("duplicate node digest")
        checks = (
            (node.is_residual_write, "residual write"),
            (node.op_kind not in _PRENORM, "unsupported op"),
            (not node.exclusive_ssa_use, "shared SSA use"),
            (node.skip_bypass_exposed, "skip bypass"),
            (node.has_alias_escape, "alias escape"),
            (not node.row_uniform_positive_finite_scale, "uncertified scale"),
            (not 0 <= node.radial_eps_over_r2 <= 1e-5, "radial error exceeds gamma"),
        )
        reason = next((reason for failed, reason in checks if failed), None)
        table[node.node_digest] = (SkipFreePrenormEntry(False, "NONE", 1., reason) if reason
                                   else SkipFreePrenormEntry(True, "PRE_RMS_RADIAL", 1e-5, "exclusive pre-norm"))
    return table
