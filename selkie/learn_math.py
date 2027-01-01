"""CPU-only primitives for canonical, prior-anchored local learning."""
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from functools import cached_property
from hashlib import sha256
import json
import math
import re
from types import MappingProxyType
from typing import Iterable
import unicodedata

import numpy as np


RESPONSE_FRAC_BITS = 32
WEIGHT_FRAC_BITS = 24
INTERP_FRAC_BITS = 32
Y_SCALE = 1 << RESPONSE_FRAC_BITS
W_SCALE = 1 << WEIGHT_FRAC_BITS
_STEP = Y_SCALE >> 6
_SCHEMA = "selkie.learn.evidence.v1"
_FRACTIONS = dict(response_fraction_bits=32, weight_fraction_bits=24, interpolation_fraction_bits=32)
FAMILIES = frozenset(("physical", "stream", "dense_stream", "pure_mxu_roof", "gqa_paged_decode",
                      "moe_gather", "fused_epilogue_elemwise", "quant_gemm_w8a8", "dense_gemm",
                      "gdn_prefill", "gdn_decode", "gqa", "moe", "gemm", "flash_attn", "elemwise",
                      "dense", "gather", "f1", "f2"))
PHYSICAL_PARAM_NAMES = ("bw_stream_read_gbs", "bw_write_gbs", "tau_launch_us", "raw_barrier_us")
PHYSICAL_PRIOR_SIGMA = (.15, .15, .45, .45)
PHYSICAL_LOG_BOUNDS = tuple((math.log(a), math.log(b)) for a, b in
                            ((.55, 1.05), (.55, 1.05), (.25, 4.), (.25, 4.)))


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest_json(value) -> str:
    return sha256(canonical_json(value).encode("ascii")).hexdigest()


def check_digest(value):
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("invalid SHA-256 digest")
    return value


def check_version(value):
    if (type(value) is not str or not value.strip() or len(value.encode()) > 128
            or any(unicodedata.category(c).startswith("C") for c in value)):
        raise ValueError("invalid version token")


def canonical_row_sort_key(row) -> tuple:
    data = row if isinstance(row, dict) else row.to_dict()
    return data["kernel_class"], data["group_id"], data["candidate_id"], digest_json(data)


def continuous_shrinkage_lambda(precision, n, *, n0=3.):
    return (1. + n0 / max(int(n), 1)) * np.asarray(precision, dtype=float)


def _round_ratio(num, den):
    q, r = divmod(num, den)
    return q + (2*r > den or (2*r == den and q % 2 == 1))


def quantize(value, bits=RESPONSE_FRAC_BITS):
    """Round the exact ratio once to signed 64-bit fixed point."""
    if isinstance(value, np.integer):
        value = int(value)
    if isinstance(value, (bool, np.bool_)) or not hasattr(value, "as_integer_ratio"):
        raise ValueError("invalid fixed-point input")
    try:
        num, den = value.as_integer_ratio()
    except (ValueError, ArithmeticError) as exc:
        raise ValueError("invalid fixed-point input") from exc
    q = _round_ratio(int(num) << bits, int(den))
    if not -(1 << 63) <= q < 1 << 63:
        raise ValueError("fixed-point input outside domain")
    return q


def split_mass(y_q, weight_q):
    """Sparse (cell, mass) pairs. Cells 0 and 129 are strict tails.

    Interpolate at all 129 knots. In the 128-slot interior registry knots
    127 and 128 share slot 128. Combine their contributions before counting
    n, retaining the actual Q32 response, including at the +1 endpoint.
    """
    if type(y_q) is not int or type(weight_q) is not int or weight_q <= 0:
        raise ValueError("invalid integer contribution")
    if y_q < -Y_SCALE or y_q > Y_SCALE:
        return ((0 if y_q < 0 else 129, weight_q),)
    k, remainder = divmod(y_q + Y_SCALE, _STEP)
    fraction = (remainder << INTERP_FRAC_BITS) // _STEP
    right = _round_ratio(weight_q * fraction, 1 << INTERP_FRAC_BITS)
    if k >= 127:
        return ((128, weight_q),)
    return tuple((i, w) for i, w in ((k+1, weight_q-right), (k+2, right)) if w)


@dataclass(frozen=True, slots=True)
class Moments:
    n: int
    W: int
    M: int
    Q: int

    def __post_init__(self):
        if (any(type(v) is not int or abs(v) >= 10**256 for v in (self.n, self.W, self.M, self.Q))
                or not 0 < self.n <= self.W or self.Q*self.W < self.M**2):
            raise ValueError("invalid moments")

    def __add__(self, other):
        return Moments(self.n+other.n, self.W+other.W, self.M+other.M, self.Q+other.Q)

    @property
    def response(self):
        return self.M / (Y_SCALE * self.W)


@dataclass(frozen=True, slots=True)
class Cell:
    bin_id: int
    moments: Moments


@dataclass(frozen=True, slots=True)
class Bucket:
    bucket_id: str
    group_id: str
    schedule_id: str
    family: str
    design_q: tuple[int, ...]
    base_q: int
    cells: tuple[Cell, ...]

    @property
    def n_eff(self) -> float:
        return sum(c.moments.W for c in self.cells) / W_SCALE


@dataclass(frozen=True, slots=True)
class Observation:
    """One static descriptor and log(observed_us/stock_us). IDs are digests.

    Operational design is local coordinates optionally preceded by four
    physical sensitivities. base is log(stock_us).
    """
    family: str
    group_id: str
    schedule_id: str
    design: tuple[float, ...]
    response: float
    weight: float = 1.
    base: float = 0.
    _fixed: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        response = quantize(self.response)
        weight = quantize(self.weight, WEIGHT_FRAC_BITS)
        if abs(response) > 64*Y_SCALE or weight <= 0:
            raise ValueError("invalid observation response or weight")
        object.__setattr__(self, "_fixed", (_descriptor(self), response, weight))


@dataclass(frozen=True, slots=True)
class FamilySpec:
    family: str
    names: tuple[str, ...] = ("offset",)
    precision: tuple[float, ...] = (1/.35**2,)
    bounds: tuple[tuple[float, float], ...] = ()
    max_norm: float = 8.

    def __post_init__(self):
        if (type(self.family) is not str or self.family not in FAMILIES or not 1 <= len(self.names) <= 64
                or any(type(t) is not tuple for t in (self.names, self.precision, self.bounds, *self.bounds))
                or any(type(s) is not str or not s.isascii() or not s.isidentifier() or len(s) > 64
                       for s in self.names)
                or len(set(self.names)) != len(self.names) or len(self.names) != len(self.precision)
                or not all(math.isfinite(x) and x > 0 for x in self.precision)
                or not math.isfinite(self.max_norm) or self.max_norm <= 0
                or self.bounds and (len(self.bounds) != len(self.names) or
                                    any(not -64 <= a <= 0 <= b <= 64 for a, b in self.bounds))):
            raise ValueError("invalid family specification")

    @property
    def sigma_0(self):
        return tuple(1/p for p in self.precision)


_PHYSICAL = FamilySpec("physical", PHYSICAL_PARAM_NAMES, tuple(1/s**2 for s in PHYSICAL_PRIOR_SIGMA),
                       PHYSICAL_LOG_BOUNDS, 1.)


def _default_spec(family):
    # Coordinate order, SDs and relative bounds of calibrate._regime_model.
    matrix = ("eta_matrix_tops", .15, .55, 1.05)
    wave = ("tau_cta_wave_us", .45, .25, 4.)
    if family in ("gqa_paged_decode", "moe_gather"):
        columns = (("bw_gather_read_gbs", .60, .15/.55, 1.05/.55),
                   ("tau_kv_block_ns", .45, .05, 10.), ("tau_cta_wave_us", .45, .05/1.5, 25/1.5))
    elif family == "fused_epilogue_elemwise":
        columns = (("eta_stream_bw", .15, .55, 1.05), wave)
    elif family == "dense_gemm":
        columns = (matrix, wave)
    elif family == "quant_gemm_w8a8":
        columns = (matrix, ("vpu_unpack_ns_per_elem", .45, .25, 4.), ("tau_dma_ns", .45, .25, 4.))
    else:
        return FamilySpec(family)
    return FamilySpec(family, tuple(c[0] for c in columns), tuple(1/c[1]**2 for c in columns),
                      tuple((math.log(c[2]), math.log(c[3])) for c in columns))


_DEFAULTS = tuple(_default_spec(f) for f in sorted(FAMILIES - {"physical"}))


@dataclass(frozen=True, slots=True)
class RosterEntry:
    family: str
    group_id: str
    schedule_id: str
    design: tuple[float, ...]
    base: float = 0.


def _descriptor(row):
    check_digest(row.group_id)
    check_digest(row.schedule_id)
    base = quantize(row.base)
    if (type(row.family) is not str or row.family not in FAMILIES or not isinstance(row.design, tuple)
            or not 1 <= len(row.design) <= 68 or abs(base) > 64*Y_SCALE):
        raise ValueError("invalid static descriptor")
    return row.family, row.group_id, row.schedule_id, tuple(quantize(x) for x in row.design), base


@dataclass(frozen=True)
class Design:
    """Frozen prior and quota policy. Declare heterogeneous groups in roster.

    Unlisted groups have a single static design shared by all schedules.
    Physical priors are (read GB/s, write GB/s, launch us, RAW us).
    """
    families: tuple[FamilySpec, ...] = _DEFAULTS
    max_groups_per_family: int = 64
    max_schedules_per_group: int = 6
    roster: tuple[RosterEntry, ...] = ()
    key_digest: str = ""
    physical_priors: tuple[float, ...] = ()

    def __post_init__(self):
        if self.key_digest != "":
            check_digest(self.key_digest)
        if (type(self.roster) is not tuple or type(self.physical_priors) is not tuple
                or type(self.max_groups_per_family) is not int or not 1 <= self.max_groups_per_family <= 64
                or type(self.max_schedules_per_group) is not int or not 1 <= self.max_schedules_per_group <= 6
                or self.physical_priors and (len(self.physical_priors) != 4 or
                                             not all(math.isfinite(x) and x > 0 for x in self.physical_priors))):
            raise ValueError("invalid design limits or physical priors")
        specs = tuple(sorted((*self.families, _PHYSICAL), key=lambda s: s.family))
        if len({s.family for s in specs}) != len(specs):
            raise ValueError("duplicate or reserved family")
        object.__setattr__(self, "families", tuple(s for s in specs if s.family != "physical"))
        grouped = defaultdict(dict)
        for entry in self.roster:
            f, g, s, a, base = _descriptor(entry)
            group = grouped[f, g]
            if f == "physical" or s in group or len(group) >= self.max_schedules_per_group:
                raise ValueError("invalid candidate roster")
            group[s] = (a, base, self.score(f, a))
        groups = {k: tuple(sorted(v.items())) for k, v in grouped.items()}
        object.__setattr__(self, "_groups", MappingProxyType(groups))

    @cached_property
    def design_digest(self):
        return digest_json(("wave49.v1", asdict(_PHYSICAL), [asdict(f) for f in self.families],
                            self.max_groups_per_family, self.max_schedules_per_group,
                            sorted(self._groups.items()), self.physical_priors))

    def spec(self, family):
        if family == "physical":
            return _PHYSICAL
        for spec in self.families:
            if spec.family == family:
                return spec
        raise ValueError("undeclared family")

    def group(self, family, group_id):
        return self._groups.get((family, group_id), ())

    def score(self, family, a):
        spec = self.spec(family)
        sig = spec.sigma_0
        if family != "physical" and len(a) == len(sig)+4:
            sig = _PHYSICAL.sigma_0 + sig
        if (len(a) != len(sig) or sum(x*x for x in a) > quantize(spec.max_norm)**2
                or family == "physical" and (a.count(Y_SCALE) != 1 or a.count(0) != 3)):
            raise ValueError("invalid prior design vector")
        return sum(x*x*quantize(v) for x, v in zip(a, sig))


@dataclass(frozen=True, slots=True)
class Evidence:
    key_digest: str
    design_digest: str
    buckets: tuple[Bucket, ...]
    total_weight: tuple[tuple[str, int], ...]

    def evicted_mass(self, family):
        return dict(self.total_weight).get(family, 0) - sum(
            c.moments.W for b in self.buckets if b.family == family for c in b.cells)


def _reduce(parts, totals, design, key):
    if key:
        check_digest(key)
    if design.key_digest and key != design.key_digest:
        raise ValueError("namespace mismatch")
    groups = defaultdict(dict)
    ranks = {}
    schedules = set()
    for (f, g, s, a, base), cells in parts.items():
        score = design.score(f, a)
        roster = design.group(f, g)
        if roster:
            if dict(roster).get(s) != (a, base, score):
                raise ValueError("candidate outside frozen roster")
            score = max(v[2] for _, v in roster)
        if ranks.setdefault((f, g), score) != score:
            raise ValueError("different schedule scores require a frozen roster")
        if (f, g, s) in schedules:
            raise ValueError("conflicting static descriptor")
        schedules.add((f, g, s))
        groups[f].setdefault(g, []).append((f, g, s, a, base))
    buckets = []
    for f, partition in groups.items():
        ids = sorted(partition, key=lambda g: (-ranks[f, g], g))
        if f != "physical":
            ids = ids[:design.max_groups_per_family]
        for g in ids:
            if len(partition[g]) > design.max_schedules_per_group:
                raise ValueError("candidate roster too large")
            for desc in partition[g]:
                _, _, s, a, base = desc
                cells = tuple(Cell(i, m) for i, m in sorted(parts[desc].items()))
                buckets.append(Bucket(digest_json(desc), g, s, f, a, base, cells))
    buckets.sort(key=lambda b: b.bucket_id)
    return Evidence(key, design.design_digest, tuple(buckets), tuple(sorted(totals.items())))


def _accumulate(cells, i, m):
    cells[i] = cells[i] + m if i in cells else m


def summarize(rows: Iterable[Observation], *, design: Design, key_digest: str = "") -> Evidence:
    parts, totals = defaultdict(dict), defaultdict(int)
    for row in rows:
        if type(row) is not Observation:
            raise ValueError("expected a numeric Observation")
        desc, y, w = row._fixed
        # v1 counts contributions per cell. Bucket.n_eff counts observation mass.
        for i, mass in split_mass(y, w):
            _accumulate(parts[desc], i, Moments(1, mass, mass*y, mass*y*y))
        totals[row.family] += w
    return _reduce(parts, totals, design, key_digest or design.key_digest)


def merge(left: Evidence, right: Evidence, *, design: Design) -> Evidence:
    if (left.key_digest != right.key_digest or left.design_digest != design.design_digest
            or right.design_digest != design.design_digest):
        raise ValueError("incompatible evidence")
    parts, totals = defaultdict(dict), defaultdict(int)
    for evidence in (left, right):
        for f, w in evidence.total_weight:
            totals[f] += w
        for b in evidence.buckets:
            cells = parts[b.family, b.group_id, b.schedule_id, b.design_q, b.base_q]
            for c in b.cells:
                _accumulate(cells, c.bin_id, c.moments)
    return _reduce(parts, totals, design, left.key_digest)


class StratifiedBucketCoreset:
    """Mutable accumulator. Snapshots are immutable. Mass is in Q24 ticks."""
    def __init__(self, design: Design, key_digest=""):
        self.design = design
        self._state = summarize((), design=design, key_digest=key_digest)

    def add(self, obs):
        return self.merge(summarize((obs,), design=self.design, key_digest=self._state.key_digest))

    def merge(self, other):
        other = other.to_evidence() if isinstance(other, StratifiedBucketCoreset) else other
        self._state = merge(self._state, other, design=self.design)
        return self

    def to_evidence(self):
        return self._state

    @classmethod
    def from_evidence(cls, evidence, *, design):
        return cls(design, evidence.key_digest).merge(evidence)

    def evicted_mass(self, family):
        return self._state.evicted_mass(family)


def eviction_bound(evidence: Evidence, *, design: Design, delta=.12) -> dict:
    """Per-partition Euclidean displacement bounds in log coordinates."""
    if evidence.design_digest != design.design_digest or not math.isfinite(delta) or delta <= 0:
        raise ValueError("incompatible certificate inputs")
    result = {}
    for f, _ in evidence.total_weight:
        spec = design.spec(f)
        discarded = evidence.evicted_mass(f) / W_SCALE
        errors = []
        for b in evidence.buckets:
            if b.family != f:
                continue
            norm = math.sqrt(sum(x*x for x in b.design_q)) / Y_SCALE
            for c in b.cells:
                m = c.moments
                eta = min(2*delta*m.W, math.sqrt(m.Q*m.W-m.M*m.M)/Y_SCALE)
                errors.append(norm * eta / W_SCALE)
        result[f] = (delta*spec.max_norm*discarded + math.fsum(errors)) / min(spec.precision)
    return result


def orthonormal_lower_bound(d, k, weight, precision, delta=.12):
    """Irreducible displacement for d orthogonal anchors with k retained."""
    if (type(d) is not int or type(k) is not int or min(d, k) < 0
            or not all(math.isfinite(v) and v > 0 for v in (weight, precision, delta))):
        raise ValueError("invalid orthonormal design")
    return weight*delta/(precision+weight)*math.sqrt(max(0, d-k))


def closed(data, names):
    if type(data) is not dict or set(data) != set(names.split()):
        raise ValueError("incorrect JSON fields")
    return data


def _big(value, signed=False):
    if (type(value) is not str or not re.fullmatch(
            r"0|-?[1-9][0-9]{0,255}" if signed else r"0|[1-9][0-9]{0,255}", value)):
        raise ValueError("invalid canonical integer")
    return int(value)


def _key(value):
    data = value.to_dict() if hasattr(value, "to_dict") else value
    closed(data, "selkie_version sku_fingerprint driver_version compiler_hash")
    check_version(data["selkie_version"])
    check_version(data["driver_version"])
    check_digest(data["sku_fingerprint"])
    check_digest(data["compiler_hash"])
    return data


def evidence_to_dict(evidence, key, *, design=None):
    """The wire format carries the full key. L1 accepts its four-field dict."""
    key = _key(key)
    if evidence.key_digest != digest_json(key):
        raise ValueError("namespace mismatch")
    buckets = []
    for b in evidence.buckets:
        cells = [dict(bin_id=c.bin_id, n=c.moments.n, W=str(c.moments.W),
                      M=str(c.moments.M), Q=str(c.moments.Q)) for c in b.cells]
        buckets.append(dict(bucket_id=b.bucket_id, group_id=b.group_id, schedule_id=b.schedule_id,
                            family=b.family, design_q=list(b.design_q), base_q=b.base_q, cells=cells))
    data = dict(schema=_SCHEMA, key=key, design_digest=evidence.design_digest, **_FRACTIONS,
                total_weight=[[f, str(w)] for f, w in evidence.total_weight], buckets=buckets)
    data["payload_sha256"] = digest_json(data)
    if evidence_from_dict(data, design=design) != evidence:
        raise ValueError("noncanonical evidence")
    return data


def _ordered(items):
    if items != sorted(set(items)):
        raise ValueError("duplicate or unsorted identities")


def _array(value):
    if type(value) is not list:
        raise ValueError("expected JSON array")
    return value


def evidence_from_dict(data, *, key=None, design=None):
    closed(data, "schema key design_digest response_fraction_bits weight_fraction_bits "
           "interpolation_fraction_bits total_weight buckets payload_sha256")
    if (data["schema"] != _SCHEMA or any(type(data[k]) is not int or data[k] != v for k, v in _FRACTIONS.items())
            or digest_json({k: v for k, v in data.items() if k != "payload_sha256"}) != data["payload_sha256"]):
        raise ValueError("invalid evidence schema or checksum")
    namespace = digest_json(_key(data["key"]))
    if key is not None and namespace != digest_json(_key(key)):
        raise ValueError("wrong key")
    totals, buckets, schedules = [], [], set()
    for pair in _array(data["total_weight"]):
        f, w = _array(pair)
        if type(f) is not str or f not in FAMILIES or not _big(w):
            raise ValueError("invalid family mass")
        totals.append((f, _big(w)))
    _ordered([f for f, _ in totals])
    for item in _array(data["buckets"]):
        closed(item, "bucket_id group_id schedule_id family design_q base_q cells")
        f, g, s = item["family"], check_digest(item["group_id"]), check_digest(item["schedule_id"])
        a, base = tuple(_array(item["design_q"])), item["base_q"]
        if (type(f) is not str or f not in FAMILIES or (f, g, s) in schedules or not 1 <= len(a) <= 68
                or any(type(x) is not int or abs(x) >= 1 << 63 for x in a)
                or type(base) is not int or abs(base) > 64*Y_SCALE
                or item["bucket_id"] != digest_json((f, g, s, a, base))):
            raise ValueError("invalid or duplicate static descriptor")
        schedules.add((f, g, s))
        cells = []
        for c in _array(item["cells"]):
            closed(c, "bin_id n W M Q")
            i = c["bin_id"]
            m = Moments(c["n"], _big(c["W"]), _big(c["M"], True), _big(c["Q"]))
            if type(i) is not int or not 0 <= i <= 129 or m.Q > m.W*(64*Y_SCALE)**2:
                raise ValueError("invalid cell")
            lo, hi = ((-64*Y_SCALE, -Y_SCALE-1) if i == 0 else (Y_SCALE+1, 64*Y_SCALE) if i == 129
                      else (max(-Y_SCALE, (i-2)*_STEP-Y_SCALE), i*_STEP-Y_SCALE))
            if not lo*m.W <= m.M <= hi*m.W or m.Q > (lo+hi)*m.M-lo*hi*m.W:
                raise ValueError("moments outside cell")
            cells.append(Cell(i, m))
        if not cells:
            raise ValueError("empty bucket")
        _ordered([c.bin_id for c in cells])
        buckets.append(Bucket(item["bucket_id"], g, s, f, a, base, tuple(cells)))
    _ordered([b.bucket_id for b in buckets])
    result = Evidence(namespace, check_digest(data["design_digest"]), tuple(buckets), tuple(totals))
    if ({b.family for b in buckets} != set(dict(totals)) or any(result.evicted_mass(f) < 0 for f, _ in totals)
            or result.evicted_mass("physical")):
        raise ValueError("inconsistent partition mass")
    counts = defaultdict(lambda: defaultdict(int))
    for b in buckets:
        counts[b.family][b.group_id] += 1
        if b.family == "physical":
            if len(b.design_q) != 4 or b.design_q.count(Y_SCALE) != 1 or b.design_q.count(0) != 3:
                raise ValueError("invalid physical coordinate")
    if any(max(groups.values()) > 6 or (f != "physical" and len(groups) > 64)
           for f, groups in counts.items()):
        raise ValueError("invalid retention quotas")
    if design is not None and StratifiedBucketCoreset.from_evidence(result, design=design).to_evidence() != result:
        raise ValueError("invalid design or quota")
    return result


@dataclass(frozen=True, slots=True)
class FitResult:
    u: np.ndarray
    covariance: np.ndarray
    gradient_inf_norm: float
    strong_convexity_mu: float
    eff_dof: float
    certified: bool
    reasons: tuple[str, ...]
    iterations: int


def _solve(matrix, rhs):
    """Small fixed-order SPD solve, with one or more right hand sides."""
    n = len(matrix)
    L = np.zeros_like(matrix)
    for i in range(n):
        for j in range(i+1):
            v = matrix[i, j] - math.fsum(L[i, :j]*L[j, :j])
            L[i, j] = math.sqrt(v) if i == j else v/L[j, j]
    result = rhs.copy().reshape(n, -1)
    for col in result.T:
        for i in range(n):
            col[i] = (col[i] - math.fsum(L[i, :i]*col[:i])) / L[i, i]
        for i in reversed(range(n)):
            col[i] = (col[i] - math.fsum(L[i+1:, i]*col[i+1:])) / L[i, i]
    return result.reshape(rhs.shape)


def fit_affine(design, response, weights, precision, lower, upper, *,
               delta=.12, tolerance=1e-12, max_iter=512) -> FitResult:
    """Box-constrained Huber MAP. Newton uses exact piecewise curvature.

    Report the robust working Gaussian (IRLS) covariance for uncertainty
    propagation, including fractional curvature outside the quadratic core.
    """
    A, y, w, P, lo, hi = (np.asarray(x, dtype=float) for x in
                           (design, response, weights, precision, lower, upper))
    if P.ndim == 1:
        P = np.diag(P)
    n, d = A.shape
    if (not d or P.shape != (d, d) or lo.shape != (d,) or hi.shape != (d,)
            or y.shape != (n,) or w.shape != (n,) or np.any(w <= 0) or np.any(lo > hi)
            or not all(np.isfinite(x).all() for x in (A, y, w, P, lo, hi, delta, tolerance))
            or not np.allclose(P, P.T, rtol=0, atol=1e-12) or delta <= 0 or tolerance < 0
            or type(max_iter) is not int or not 0 <= max_iter <= 512):
        raise ValueError("invalid affine problem")
    P = (P+P.T)*.5
    eig = np.linalg.eigvalsh(P)
    if eig[0] <= 0:
        raise ValueError("prior must be positive definite")
    order = np.lexsort((w, y, *A.T[::-1]))
    A, y, w = A[order], y[order], w[order]
    limit = tolerance * max(1., np.linalg.norm(P, np.inf))
    lipschitz = eig[-1] + math.fsum((w[:, None]*A*A).flat)
    u = np.clip(np.zeros(d), lo, hi)

    def matvec(matrix, x):
        return np.fromiter(map(math.fsum, matrix*x), float, len(matrix))

    def hessian(mass):
        return P + np.array([[math.fsum(mass*a*b) for b in A.T] for a in A.T])

    for iteration in range(max_iter+1):
        r = matvec(A, u)-y
        psi = np.clip(r, -delta, delta)
        grad = matvec(P, u) + matvec(A.T, w*psi)
        norm = float(np.max(np.abs(u-np.clip(u-grad, lo, hi))))
        if norm <= limit or iteration == max_iter:
            break
        free = ~(((u == lo) & (grad >= 0)) | ((u == hi) & (grad <= 0)))
        H = hessian(w*(np.abs(r) <= delta))
        step = np.zeros(d)
        step[free] = _solve(H[np.ix_(free, free)], -grad[free])
        for power in range(41):
            trial = np.clip(u + step*2.**-power, lo, hi)
            change = trial-u
            slope = math.fsum(grad*change)
            if slope >= 0:
                continue
            # Integrate the clipped derivative instead of subtracting nearly
            # equal total objectives at the last Newton step.
            dr = matvec(A, change)
            end = np.clip(r+dr, -delta, delta)
            diff = end-psi
            losses = psi*dr + diff*(r-psi+dr-.5*diff)
            decrease = math.fsum(w*losses) + math.fsum(change*matvec(P, u+.5*change))
            if decrease <= 1e-4*slope:
                u = trial
                break
        else:
            u = np.clip(u-grad/lipschitz, lo, hi)
    certified = bool(norm <= limit)
    H = hessian(w*delta/np.maximum(delta, np.abs(r))) if certified else P
    cov = _solve(H, np.eye(d))
    cov = (cov+cov.T)*.5
    if not np.isfinite(cov).all() or np.linalg.eigvalsh(cov)[0] < -1e-10:
        raise ValueError("invalid posterior covariance")
    dof = math.fsum(((H-P)*cov).flat)
    if not certified:
        u = np.zeros(d)
    u.flags.writeable = cov.flags.writeable = False
    return FitResult(u, cov, norm, float(eig[0]), dof, certified,
                     () if certified else ("FIT_UNCERTIFIED",), iteration)
