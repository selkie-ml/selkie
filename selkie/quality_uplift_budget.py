"""Offline post-Tier-0 profiling and exact discrete quality allocation (Layer 1).

Variant indices refer to increasing (bytes, latency, variant_id) order within
each node. Node order is part of the table. Search keeps the first incumbent
on ties, including at a zero-gap relaxation. No timing affects search order.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from hashlib import sha256
from math import gcd, isfinite, lcm
from time import perf_counter_ns
from typing import Literal, NamedTuple

from .quality_budget import (
    BPB_PER_NAT, KL_QUADRATIC_COEFF, MBPB_PER_NAT, sqrt_upper_fraction,
)

MINIMAX_SLICES = ("prose", "math", "code", "synth_needle")
_Slices = tuple[Fraction, Fraction, Fraction, Fraction]
_Number = Fraction | int | float
_Metric = Literal["bytes", "ms"]
_Mode = Literal["min_distortion", "min_cost"]
_ZERO = Fraction(0)
_HALF = Fraction(1, 2)
_CONSTANTS = (BPB_PER_NAT, MBPB_PER_NAT, KL_QUADRATIC_COEFF, MINIMAX_SLICES)


def _integer(value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}")


def _public(value: int) -> None:
    if type(value) is not int or value != 0:
        raise ValueError("offline profiling requires L_user == 0")


def _name(value: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError("expected a nonempty name")


def _rational(value: _Number) -> Fraction:
    if (type(value) not in (int, Fraction, float)
            or type(value) is float and not isfinite(value) or value < 0):
        raise ValueError("expected a finite nonnegative value")
    return Fraction(value)


def _exact(value: Fraction) -> None:
    if type(value) is not Fraction or value < 0:
        raise ValueError("expected a nonnegative Fraction")


def _slices(values: _Slices) -> None:
    if type(values) is not tuple or len(values) != 4:
        raise ValueError("expected four offline slices")
    for value in values:
        _exact(value)


def _eta(value: Fraction) -> None:
    _exact(value)
    if value > 1:
        raise ValueError("eta must lie in [0, 1]")


_FIELD_NAMES: dict[type, tuple[str, ...]] = {}


def _encode(value, out: list[bytes]) -> None:
    t = type(value)
    if value is None:
        out.append(b"N;")
    elif t is bool:
        out.append(b"B1;" if value else b"B0;")
    elif t is int:
        out.append(b"I" + format(value, "x").encode() + b";")
    elif t is Fraction:
        out.append(b"F" + format(value.numerator, "x").encode() + b"/"
                   + format(value.denominator, "x").encode() + b";")
    elif t is str:
        b = value.encode("utf-8")
        out.append(b"S" + str(len(b)).encode() + b":" + b + b";")
    elif t is bytes:
        out.append(b"Y" + str(len(value)).encode() + b":" + value + b";")
    elif t is tuple:
        out.append(b"T" + str(len(value)).encode() + b"(")
        for item in value:
            _encode(item, out)
        out.append(b")")
    elif hasattr(value, "__dataclass_fields__"):
        names = _FIELD_NAMES.get(t)
        if names is None:
            names = tuple(f.name for f in fields(value) if f.init and f.compare)
            _FIELD_NAMES[t] = names
        name = t.__name__.encode()
        out.append(b"D" + str(len(name)).encode() + b":" + name
                   + b"/" + str(len(names)).encode() + b"(")
        for fname in names:
            fb = fname.encode()
            out.append(str(len(fb)).encode() + b":" + fb + b"=")
            _encode(getattr(value, fname), out)
        out.append(b")")
    else:
        raise TypeError(f"unsupported digest field type: {t.__name__}")


def _digest(record) -> bytes:
    # Typed length-prefixed binary/hex encoding avoids decimal digit limits
    # on large exact Fractions and prevents type/delimiter collisions.
    parts: list[bytes] = [b"wave63.b.v1;"]
    _encode(_CONSTANTS, parts)
    _encode(record, parts)
    return sha256(b"".join(parts)).digest()


def compute_minimax_distortion(slice_kl_mbpb: _Slices, eta: Fraction = _HALF) -> Fraction:
    """Apply the max once, after summing the four effective slice totals."""
    _slices(slice_kl_mbpb)
    _eta(eta)
    prose, math, code, needle = slice_kl_mbpb
    return (1 - eta) * prose + eta * max(math, code, needle)


def kl_from_error_mbpb(e_upper: _Number) -> Fraction:
    return KL_QUADRATIC_COEFF * _rational(e_upper) ** 2


@dataclass(frozen=True, slots=True)
class Tier0TransformState:
    transform_digest: bytes
    smoothquant_clipped: bool
    gamma_dtype: Literal["fp32"]
    lsq_sym_scale_applied: bool
    kv_cache_mode: Literal["kv_int4", "kv_int8"]
    kv_transform: Literal["paired_dyadic_smooth", "kv_fwht_b64"]
    kv_scales_paired_dyadic: bool
    max_abs_kv_scale_log2: int = 4
    kv_scales_log2: tuple[int, ...] = ()
    fwht_block_size: int = 64
    L_user: Literal[0] = 0

    def __post_init__(self) -> None:
        _public(self.L_user)
        d = self.transform_digest
        if type(d) is not bytes or len(d) != 32 or not any(d):
            raise ValueError("expected a nonzero SHA-256 transform digest")
        if (self.smoothquant_clipped is not True or self.gamma_dtype != "fp32"
                or self.lsq_sym_scale_applied is not True):
            raise ValueError("requires clipped SmoothQuant, fp32 gamma and symmetric LSQ")
        if self.kv_cache_mode not in ("kv_int4", "kv_int8"):
            raise ValueError("invalid KV cache mode")
        _integer(self.max_abs_kv_scale_log2)
        _integer(self.fwht_block_size, 1)
        if (self.max_abs_kv_scale_log2 > 4 or type(self.kv_scales_log2) is not tuple
                or any(type(k) is not int or abs(k) > self.max_abs_kv_scale_log2
                       for k in self.kv_scales_log2)):
            raise ValueError("expected dyadic KV scales with integer exponents in [-4, 4]")
        if type(self.kv_scales_paired_dyadic) is not bool:
            raise ValueError("expected a boolean pairing flag")
        if self.kv_transform == "paired_dyadic_smooth":
            if not self.kv_scales_paired_dyadic:
                raise ValueError("KV scales must be paired dyadic")
        elif self.kv_transform != "kv_fwht_b64" or self.fwht_block_size != 64:
            raise ValueError("expected paired dyadic smoothing or 64-wide FWHT")


@dataclass(frozen=True, slots=True)
class MicroPanelSlice:
    """Offline token IDs only. Free-form prompts and metadata are not accepted."""
    name: str
    token_ids: tuple[int, ...]
    L_user: Literal[0] = 0
    contains_user_prompt: bool = False

    def __post_init__(self) -> None:
        _public(self.L_user)
        if self.name not in MINIMAX_SLICES or self.contains_user_prompt is not False:
            raise ValueError("expected a public minimax slice without user prompts")
        if type(self.token_ids) is not tuple or not self.token_ids:
            raise ValueError("expected immutable offline token IDs")
        for token in self.token_ids:
            _integer(token)


@dataclass(frozen=True, slots=True)
class SupernodeVariant:
    variant_id: str
    quant_format: str
    delta_bytes: int
    delta_ms: Fraction
    slice_kl_mbpb: _Slices
    kv_pin_heads: int = 0
    l_inf_struct: Fraction = _ZERO
    l_inf_non_struct_sq: Fraction = _ZERO
    q_pos_mbpb: _Slices = (_ZERO,) * 4

    def __post_init__(self) -> None:
        _name(self.variant_id)
        _name(self.quant_format)
        _integer(self.delta_bytes)
        _integer(self.kv_pin_heads)
        _exact(self.delta_ms)
        _exact(self.l_inf_struct)
        _exact(self.l_inf_non_struct_sq)
        _slices(self.slice_kl_mbpb)
        _slices(self.q_pos_mbpb)

    @classmethod
    def from_errors(cls, variant_id: str, quant_format: str, delta_bytes: int,
                    delta_ms: Fraction, slice_errors: tuple[_Number, ...], **stats) -> SupernodeVariant:
        if type(slice_errors) is not tuple:
            raise ValueError("expected immutable per-slice errors")
        return cls(variant_id, quant_format, delta_bytes, delta_ms,
                   tuple(map(kl_from_error_mbpb, slice_errors)), **stats)

    @property
    def effective_slice_kl_mbpb(self) -> _Slices:
        return tuple(s + q for s, q in zip(self.slice_kl_mbpb, self.q_pos_mbpb))

    @property
    def d_mean_mbpb(self) -> Fraction:
        return sum(self.effective_slice_kl_mbpb) / 4

    @property
    def d_max4slice_mbpb(self) -> Fraction:
        return max(self.effective_slice_kl_mbpb)


def build_coherent_supernode_variants(
    L: int, a: Fraction, *, bytes_per_step: int = 1, ms_per_step: Fraction = _ZERO,
    quant_format: str = "Q8_G64",
) -> tuple[SupernodeVariant, ...]:
    """Encode residual a*(L-k)^2 as self terms plus all ordered cross terms.

    Upgrading k of L coherent sites removes exactly a*(2*L*k-k*k).
    """
    _integer(L, 1)
    _exact(a)
    _integer(bytes_per_step)
    _exact(ms_per_step)
    variants = []
    for k in range(L + 1):
        r = L - k
        variants.append(SupernodeVariant(
            f"k={k}", quant_format, k * bytes_per_step, k * ms_per_step,
            (a * r,) * 4, q_pos_mbpb=(a * r * (r - 1),) * 4,
        ))
    return tuple(variants)


@dataclass(frozen=True, slots=True)
class Supernode:
    supernode_id: str
    kind: Literal["matrix", "kv_group", "lm_head", "other"]
    site_role: str
    layer_idx: int
    variants: tuple[SupernodeVariant, ...]
    kv_heads_represented: int = 0
    wave_group_size: int = 1
    is_o_proj: bool = False
    name: str = ""

    def __post_init__(self) -> None:
        _name(self.supernode_id)
        _name(self.site_role)
        _integer(self.layer_idx)
        _integer(self.kv_heads_represented)
        _integer(self.wave_group_size, 1)
        if (self.kind not in ("matrix", "kv_group", "lm_head", "other")
                or type(self.is_o_proj) is not bool or type(self.name) is not str):
            raise ValueError("invalid site metadata")
        if self.kind != "kv_group" and self.kv_heads_represented:
            raise ValueError("only KV groups represent KV heads")
        vs = self.variants
        if (type(vs) is not tuple or not vs or any(type(v) is not SupernodeVariant for v in vs)
                or len({v.variant_id for v in vs}) != len(vs)):
            raise ValueError("expected immutable variants with unique IDs")
        object.__setattr__(self, "variants", tuple(sorted(
            vs, key=lambda v: (v.delta_bytes, v.delta_ms, v.variant_id))))


def _is_o_proj_label(text: str) -> bool:
    norm = text.strip().lower()
    if norm.endswith(".weight"):
        norm = norm[:-7]
    if norm in ("o", "o_proj"):
        return True
    tail = norm.rsplit(".", 1)[-1]
    return tail in ("o", "o_proj")


def _excluded(node: Supernode, v: SupernodeVariant) -> bool:
    return (node.kind != "kv_group" and v.quant_format.upper() == "BF16"
            and (node.is_o_proj or _is_o_proj_label(node.site_role)
                 or _is_o_proj_label(node.supernode_id) or _is_o_proj_label(node.name)))


def _admit(state: Tier0TransformState, node: Supernode, v: SupernodeVariant, cap: int) -> None:
    if _excluded(node, v):
        raise ValueError("non-Pareto BF16 o_proj")
    if node.kind != "kv_group":
        if v.kv_pin_heads:
            raise ValueError("only KV groups may pin heads")
        return
    fmt = v.quant_format.removeprefix("KV_")
    if fmt not in ("INT4", "INT8"):
        raise ValueError("KV groups allow only INT4/INT8, never BF16")
    if v.kv_pin_heads > min(node.kv_heads_represented, cap):
        raise ValueError("KV pin exceeds represented heads or pin cap")
    if state.kv_cache_mode == "kv_int8":
        if fmt != "INT8" or v.kv_pin_heads:
            raise ValueError("kv_int8 requires unpinned INT8")
    elif (fmt == "INT8") != bool(v.kv_pin_heads):
        raise ValueError("kv_int4 requires INT4 baseline or counted INT8 pins")


@dataclass(frozen=True, slots=True)
class SupernodeTable:
    table_id: str
    tier0_state: Tier0TransformState
    supernodes: tuple[Supernode, ...]
    eta: Fraction = _HALF
    total_kv_heads: int = 0
    max_kv_pin_heads: int | None = None
    L_user: Literal[0] = 0
    slices: tuple[str, str, str, str] = MINIMAX_SLICES
    excluded_variants: tuple[tuple[str, str, str], ...] = ()
    table_digest: bytes = field(init=False)
    _compiled: _Compiled = field(init=False, repr=False, compare=False)
    # Retain the original immutable tuple by identity for O(1) warm-solve checks.
    _compiled_origin: _Compiled = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _name(self.table_id)
        _public(self.L_user)
        _eta(self.eta)
        _integer(self.total_kv_heads)
        if type(self.tier0_state) is not Tier0TransformState or self.slices != MINIMAX_SLICES:
            raise ValueError("expected post-Tier-0 state and canonical slices")
        self.tier0_state.__post_init__()
        nodes = self.supernodes
        if (type(nodes) is not tuple or not nodes or any(type(n) is not Supernode for n in nodes)
                or len({n.supernode_id for n in nodes}) != len(nodes)):
            raise ValueError("expected immutable supernodes with unique IDs")
        if type(self.excluded_variants) is not tuple:
            raise ValueError("expected an immutable exclusion log")
        for entry in self.excluded_variants:
            if type(entry) is not tuple or len(entry) != 3:
                raise ValueError("invalid exclusion entry")
            for text in entry:
                _name(text)
        represented = sum(n.kv_heads_represented for n in nodes)
        total = self.total_kv_heads or represented
        if total < represented:
            raise ValueError("inconsistent total KV head count")
        limit = total * 3 // 100 if self.tier0_state.kv_cache_mode == "kv_int4" else 0
        cap = limit if self.max_kv_pin_heads is None else self.max_kv_pin_heads
        _integer(cap)
        if cap > limit:
            raise ValueError("KV pin cap exceeds statutory limit")
        for node in nodes:
            for v in node.variants:
                _admit(self.tier0_state, node, v, cap)
        object.__setattr__(self, "total_kv_heads", total)
        object.__setattr__(self, "max_kv_pin_heads", cap)
        digest = _digest(self)
        object.__setattr__(self, "table_digest", digest)
        object.__setattr__(self, "_compiled", _compile_table(self, digest))
        object.__setattr__(self, "_compiled_origin", self._compiled)


@dataclass(frozen=True, slots=True)
class PostTier0Profile:
    table: SupernodeTable
    panel: tuple[MicroPanelSlice, ...]
    L_user: Literal[0] = 0
    profile_digest: bytes = field(init=False)

    def __post_init__(self) -> None:
        _public(self.L_user)
        if type(self.table) is not SupernodeTable:
            raise ValueError("expected a supernode table")
        _validate_table_integrity(self.table, full_digest=True)
        _validate_panel(self.panel)
        object.__setattr__(self, "profile_digest", _digest(self))


def _validate_table_integrity(table: SupernodeTable, *, full_digest: bool = False) -> None:
    if type(table) is not SupernodeTable:
        raise ValueError("expected a supernode table")
    _public(table.L_user)
    table.tier0_state.__post_init__()
    if (type(table._compiled) is not _Compiled
            or table._compiled is not table._compiled_origin
            or table._compiled.source_digest != table.table_digest):
        raise ValueError("stale or mismatched compiled table cache")
    if full_digest:
        if _digest(table) != table.table_digest:
            raise ValueError("table digest mismatch")
        if table._compiled != _compile_table(table, table.table_digest):
            raise ValueError("compiled table content mismatch")


def _validate_panel(panel: tuple[MicroPanelSlice, ...]) -> None:
    if (type(panel) is not tuple or any(type(s) is not MicroPanelSlice for s in panel)
            or tuple(s.name for s in panel) != MINIMAX_SLICES):
        raise ValueError("expected the four offline slices in canonical order")
    for s in panel:
        s.__post_init__()


def profile_post_tier0_minimax(
    tier0_state: Tier0TransformState, panel: tuple[MicroPanelSlice, ...],
    supernodes: tuple[Supernode, ...], *, table_id: str = "post-tier0",
    eta: Fraction = _HALF, total_kv_heads: int = 0, max_kv_pin_heads: int | None = None,
    L_user: Literal[0] = 0,
) -> PostTier0Profile:
    """Consume offline KL measurements or SupernodeVariant.from_errors records."""
    _public(L_user)
    _validate_panel(panel)
    if type(supernodes) is not tuple or any(type(n) is not Supernode for n in supernodes):
        raise ValueError("expected immutable supernode measurements")
    excluded = []
    admitted = []
    for node in supernodes:
        keep = []
        for v in node.variants:
            if _excluded(node, v):
                excluded.append((node.supernode_id, v.variant_id, "non-Pareto BF16 o_proj"))
            else:
                keep.append(v)
        admitted.append(replace(node, variants=tuple(keep)))
    table = SupernodeTable(table_id, tier0_state, tuple(admitted), eta, total_kv_heads,
                           max_kv_pin_heads, excluded_variants=tuple(excluded))
    return PostTier0Profile(table, panel)


@dataclass(frozen=True, slots=True)
class AllocationPlan:
    table_digest: bytes
    mode: _Mode
    cost_metric: _Metric
    chosen_variant_indices: tuple[int, ...]
    chosen_variant_ids: tuple[str, ...]
    total_delta_bytes: int
    total_delta_ms: Fraction
    slice_kl_mbpb: _Slices
    d_minimax_mbpb: Fraction
    l_inf_struct: Fraction
    l_inf_non_struct_sq: Fraction
    l_inf_margin: Fraction
    pinned_kv_heads: int
    total_kv_heads: int
    max_kv_pin_heads: int
    max_extra_bytes: int | None
    max_extra_ms: Fraction | None
    max_distortion_mbpb: Fraction | None
    max_linf_margin: Fraction | None
    lower_bound: Fraction
    upper_bound: Fraction
    duality_gap: Fraction
    proven_optimal: bool
    # Optional sampled feasible hull-vertex gap relative to exact optimum
    # (note: depends on vertex tie ordering; not necessarily full dual gap).
    pure_lagrangian_gap: Fraction | None
    nodes_explored: int = field(compare=False)
    solve_ms: float = field(compare=False)
    L_user: Literal[0] = 0
    plan_digest: bytes = field(init=False)

    def __post_init__(self) -> None:
        _public(self.L_user)
        object.__setattr__(self, "plan_digest", _digest(self))


class InfeasibleBudgetError(ValueError):
    """No feasible discrete assignment exists."""


class SearchLimitError(RuntimeError):
    """Search ended before finding any feasible incumbent."""


# All search coordinates are Python integers. The first five are resources,
# followed by the four *effective* KLs. No machine-word or float bounds.
_B, _T, _P, _S, _Q, _PROSE, _MATH, _CODE, _NEEDLE = range(9)
_Row = tuple[int, ...]
_Weights = tuple[int, int, int]
_Moves = list[tuple[int, int, list[tuple[int, int]]]]
_VERTICES = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1))
_EMPTY = (0,) * 9


def _add(x: _Row, y: _Row) -> _Row:
    return tuple(a + b for a, b in zip(x, y))


def _sub(x: _Row, y: _Row) -> _Row:
    return tuple(a - b for a, b in zip(x, y))


def _floor(value: Fraction, scale: int) -> int:
    return value.numerator * scale // value.denominator


def _ceil_div(n: int, d: int) -> int:
    return -(-n // d)


class _Frontier(NamedTuple):
    """Integral vertices of the continuous multiple-choice relaxation."""
    metric: int
    weights: _Weights
    initial: tuple[int, ...]
    changes: tuple[tuple[int, int], ...]
    totals: tuple[_Row, ...]
    costs: tuple[int, ...]
    gains: tuple[int, ...]  # negative weighted D, increasing
    omitted_pin: tuple[int, int]  # first omitted (gain, cost), or zero
    unpinned_step: int


class _Compiled(NamedTuple):
    source_digest: bytes
    rows: tuple[tuple[_Row, ...], ...]
    live: tuple[tuple[int, ...], ...]
    kl: int
    ms: int
    struct: int
    sq: int
    prose: int
    tail: int
    d_scale: int
    steps: tuple[int, int]
    frontiers: tuple[_Frontier, ...]

    def distortion(self, x: _Row) -> int:
        return self.prose * x[_PROSE] + self.tail * max(x[_MATH], x[_CODE], x[_NEEDLE])

    def linear(self, x: _Row, w: _Weights) -> int:
        return (self.prose * sum(w) * x[_PROSE]
                + self.tail * (w[0] * x[_MATH] + w[1] * x[_CODE] + w[2] * x[_NEEDLE]))

    def margin(self, x: _Row) -> Fraction:
        return Fraction(x[_S], self.struct) + sqrt_upper_fraction(Fraction(x[_Q], self.sq))


def _undominated(rows: tuple[_Row, ...], *, preserve_noise: bool = False) -> tuple[int, ...]:
    return tuple(j for j, v in enumerate(rows) if not any(
        (not preserve_noise or u[_Q] == v[_Q])
        and (u != v or i < j) and all(a <= b for a, b in zip(u, v))
        for i, u in enumerate(rows) if i != j))


def _compile_table(table: SupernodeTable, source_digest: bytes) -> _Compiled:
    variants = [v for n in table.supernodes for v in n.variants]
    kl = lcm(*(x.denominator for v in variants for x in (*v.slice_kl_mbpb, *v.q_pos_mbpb)))
    ms = lcm(*(v.delta_ms.denominator for v in variants))
    struct = lcm(*(v.l_inf_struct.denominator for v in variants))
    sq = lcm(*(v.l_inf_non_struct_sq.denominator for v in variants))
    rows = tuple(tuple((
        v.delta_bytes, _floor(v.delta_ms, ms), v.kv_pin_heads,
        _floor(v.l_inf_struct, struct), _floor(v.l_inf_non_struct_sq, sq),
        *(_floor(x, kl) for x in v.effective_slice_kl_mbpb),
    ) for v in n.variants) for n in table.supernodes)
    num, den = table.eta.as_integer_ratio()
    steps = tuple(gcd(*(r[m] - group[0][m] for group in rows for r in group)) or 1
                  for m in (_B, _T))
    c = _Compiled(source_digest, rows, tuple(map(_undominated, rows)), kl, ms, struct, sq,
                  den - num, num, den * kl, steps, ())
    weights = _VERTICES if num else _VERTICES[:1]
    return c._replace(frontiers=tuple(_frontier(c, m, w, table.max_kv_pin_heads)
                                      for m in (_B, _T) for w in weights))


def _frontier(c: _Compiled, metric: int, w: _Weights, pins: int) -> _Frontier:
    """Merge decreasing exact marginal slopes. Never remove primal choices.

    For binary one-head pins of equal positive cost the best p pins form a
    nested chain. Truncate that chain at the pin cap. Other pin geometries
    relax the cap here and enforce it in the discrete search.
    """
    initial, edges, pin_edges = [], [], []
    base = _EMPTY
    can_truncate = True
    for i, (rows, live) in enumerate(zip(c.rows, c.live)):
        points = sorted((rows[j][metric], c.linear(rows[j], w), j) for j in live)
        hull = []
        for x, y, j in points:
            if hull and (x == hull[-1][0] or y >= hull[-1][1]):
                continue
            while len(hull) >= 2:
                a, b, _ = hull[-2]
                u, v, _ = hull[-1]
                if (b - v) * (x - u) > (v - y) * (u - a):
                    break
                hull.pop()
            hull.append((x, y, j))
        first = hull[0][2]
        initial.append(first)
        base = _add(base, rows[first])
        has_pin = any(rows[j][_P] for j in live)
        if has_pin and (len(live) != 2 or rows[first][_P] or
                        any(rows[j][_P] != 1 or rows[j][metric] <= rows[first][metric]
                            for j in live if j != first)):
            can_truncate = False
        for (x, y, j), (u, v, k) in zip(hull, hull[1:]):
            edge = (Fraction(y - v, u - x), i, k, j, y - v, u - x)
            (pin_edges if has_pin else edges).append(edge)
    omitted = (0, 0)
    unpinned_step = 1
    if can_truncate and len(pin_edges) > pins and len({e[-1] for e in pin_edges}) == 1:
        pin_edges.sort(reverse=True)
        omitted = pin_edges[pins][-2:]
        pin_edges = pin_edges[:pins]
        # Use every discrete option, including unsupported interior points.
        unpinned_step = gcd(*(r[metric] - group[0][metric]
                              - omitted[1] * (r[_P] - group[0][_P])
                              for group in c.rows for r in group)) or 1
    edges.extend(pin_edges)
    edges.sort(reverse=True)
    changes = []
    totals = [base]
    gains = [-c.linear(base, w)]
    for _, i, k, j, gain, _ in edges:
        changes.append((i, k))
        totals.append(_add(totals[-1], _sub(c.rows[i][k], c.rows[i][j])))
        gains.append(gains[-1] + gain)
    return _Frontier(metric, w, tuple(initial), tuple(changes), tuple(totals),
                     tuple(r[metric] for r in totals), tuple(gains), omitted, unpinned_step)


class _Dual(NamedTuple):
    frontier: _Frontier
    k: int
    x: int
    y: int
    pin: int
    lower: int
    divisor: int
    numerator: int
    waste: int

    def choices(self) -> list[int]:
        picks = list(self.frontier.initial)
        for i, j in self.frontier.changes[:self.k]:
            picks[i] = j
        return picks


def _relax(c: _Compiled, f: _Frontier, reverse: bool, cap: int) -> _Dual:
    """Support the LP at the capacity breakpoint in either direction.

    For every assignment, x*cost + y*linear_D + pin*heads is at least
    its value at vertex k. A positive pin price occurs only if k saturates
    the cap, so the pin term cancels in the bound. The remaining slack is
    the sum of nonnegative per-row reduced costs (plus unused resources).
    """
    costs, gains = f.costs, f.gains
    step = c.steps[f.metric]
    weight = sum(f.weights)
    if reverse:
        cap *= weight
        k = bisect_right(gains, -cap - 1)
        if k == len(gains):
            raise InfeasibleBudgetError("distortion below the relaxation minimum")
        edge = k
    else:
        cap -= (cap - costs[0]) % step
        k = bisect_right(costs, cap) - 1
        if k < 0:
            raise InfeasibleBudgetError("cost below the relaxation minimum")
        edge = k + 1
    if edge == 0:
        x, y = 1, 0
    elif edge == len(costs):
        x, y = 0, 1
    else:
        x = gains[edge] - gains[edge - 1]
        y = costs[edge] - costs[edge - 1]
        g = gcd(x, y)
        x, y = x // g, y // g
    gain, cost = f.omitted_pin
    pin = max(0, y * gain - x * cost)
    support = x * costs[k] - y * gains[k]
    waste = 0
    if reverse:
        lower = costs[0] + step * _ceil_div(support - y * cap - x * costs[0], x * step)
        divisor = x
    else:
        divisor = y * weight
        if pin:
            # Dropping j pins leaves a cost congruent to costs[k] - j*cost
            # modulo the remaining cost lattice. Charge unavoidable slack.
            waste = min(pin * j + x * ((cap - costs[k] + j * cost) % f.unpinned_step)
                        for j in range(f.totals[k][_P] + 1))
        lower = _ceil_div(support - x * cap + waste, divisor)
    return _Dual(f, k, x, y, pin, lower, divisor, support - (y if reverse else x) * cap, waste)


class _Search:
    """Per-call scratch space. The compiled table is read-only and shareable."""

    def __init__(self, table: SupernodeTable, metric: _Metric, byte_cap: int | None,
                 ms_cap: Fraction | None, d_cap: Fraction | None, wall: Fraction | None):
        self.c = c = table._compiled
        self.metric = _B if metric == "bytes" else _T
        self.reverse = d_cap is not None
        self.pins = table.max_kv_pin_heads
        self.byte_cap = byte_cap
        self.ms_cap = None if ms_cap is None else _floor(ms_cap, c.ms)
        self.d_cap = None if d_cap is None else _floor(d_cap, c.d_scale)
        self.wall = wall
        self.best: int | None = None
        self.choice: tuple[int, ...] = ()
        self.total = _EMPTY
        self.vertex_best: int | None = None
        self.nodes = 0
        self.lower = 0
        self.complete = True

    def _possible(self, r: _Row) -> bool:
        if (r[_P] > self.pins or self.byte_cap is not None and r[_B] > self.byte_cap
                or self.ms_cap is not None and r[_T] > self.ms_cap
                or self.reverse and self.c.distortion(r) > self.d_cap):
            return False
        if self.wall is not None:
            # Prune partial assignments against the true root, not the
            # rounded replay root (rational perfect squares can be exact).
            n, d = self.wall.as_integer_ratio()
            rem = n * self.c.struct - r[_S] * d
            if rem < 0 or rem * rem * self.c.sq < r[_Q] * (d * self.c.struct) ** 2:
                return False
        return True

    def _objective(self, r: _Row) -> int:
        return r[self.metric] if self.reverse else self.c.distortion(r)

    def _consider(self, r: _Row, picks: list[int], *, vertex: bool = False) -> None:
        value = self._objective(r)
        if not vertex and self.best is not None and value >= self.best:
            return
        if not self._possible(r) or self.wall is not None and self.c.margin(r) > self.wall:
            return
        if vertex and (self.vertex_best is None or value < self.vertex_best):
            self.vertex_best = value
        if self.best is None or value < self.best:
            self.best, self.choice, self.total = value, tuple(picks), r

    def _root(self) -> _Dual:
        c = self.c
        both = not self.reverse and self.ms_cap is not None
        trials = [f for f in c.frontiers if both or f.metric == self.metric]
        # Start with the worst baseline slice. A tight vertex often ends
        # the proof immediately without materializing any reduced costs.
        base = trials[0].totals[0]
        if c.tail:
            worst = max(range(3), key=lambda i: base[_MATH + i])
            trials[0], trials[worst] = trials[worst], trials[0]
        best = None
        seen = set()
        for iteration in range(6):
            for f in trials:
                cap = self.d_cap if self.reverse else (
                    self.byte_cap if f.metric == _B else self.ms_cap)
                dual = _relax(c, f, self.reverse, cap)
                seen.add((f.metric, f.weights))
                if best is None or dual.lower > best.lower:
                    best = dual
                    self.lower = dual.lower
                self._consider(f.totals[dual.k], dual.choices(), vertex=True)
                if self.best == self.lower:
                    return best
            if not c.tail or iteration == 5:
                break
            # Frank-Wolfe step towards the worst slice of the current
            # greedy primal. Every trial is independently dual feasible.
            f = best.frontier
            r = f.totals[best.k]
            worst = max(range(3), key=lambda i: r[_MATH + i])
            w = f.weights
            direction = _VERTICES[worst]
            if w == direction:
                break
            mixed = tuple((iteration + 1) * a + sum(w) * b for a, b in zip(w, direction))
            common = gcd(*mixed)
            mixed = tuple(v // common for v in mixed)
            if (f.metric, mixed) in seen:
                break
            trials = [_frontier(c, f.metric, mixed, self.pins)]
        return best

    def _moves(self, dual: _Dual, picks: list[int]) -> _Moves:
        f = dual.frontier

        def price(r: _Row) -> int:
            return (dual.x * r[f.metric] + dual.y * self.c.linear(r, f.weights)
                    + dual.pin * r[_P])

        moves = []
        for i, (rows, live) in enumerate(zip(self.c.rows, self.c.live)):
            # Wave 62 returns rational squares exactly. A slightly smaller
            # irrational root can round *above* that exact value. With a
            # wall, retain distinct noise levels in the primal. The LP
            # ignores noise, so its prices still bound all these choices.
            if self.wall is not None and len(live) < len(rows):
                live = _undominated(rows, preserve_noise=True)
            j = picks[i]
            baseline = price(rows[j])
            options = sorted((price(rows[k]) - baseline, k) for k in live if k != j)
            if options:
                moves.append((options[0][0], i, options))
        # Fractional choices have zero reduced cost. Branch on these first.
        moves.sort()
        return moves

    def _improve(self, moves: _Moves, picks: list[int], base: _Row) -> None:
        """One-opt and pair exchanges near the LP breakpoint."""
        near = []
        for gap, i, options in moves:
            if gap >= self._slack():
                break
            j = picks[i]
            for rc, k in options:
                if rc >= self._slack():
                    break
                delta = _sub(self.c.rows[i][k], self.c.rows[i][j])
                r = _add(base, delta)
                picks[i] = k
                self._consider(r, picks)
                if len(near) < 12:
                    for h, other, change in near:
                        if h != i:
                            picks[h] = other
                            self._consider(_add(r, change), picks)
                            picks[h] = self._greedy[h]
                    near.append((i, k, delta))
                picks[i] = j
                if self.lower == self.best:
                    return

    def _repair(self, moves: _Moves, picks: list[int], base: _Row) -> None:
        """Combine nearby changes when a fractional jump spans many cost units.

        For each exact cost retain the smallest reduced cost. Ignoring the
        other constraints gives a bound only. Replay the witness against all
        constraints before using it as an incumbent. If it fails, DFS still
        has every alternative, including those tied at that cost.
        """
        dual = self.dual
        m = dual.frontier.metric
        cap = self.byte_cap if m == _B else self.ms_cap
        # Track the pin count separately only when it has a dual price.
        states = {(base[m], base[_P] if dual.pin else 0): (0, ())}
        skipped = None
        for pos, (gap, i, options) in enumerate(moves):
            if gap >= self._slack():
                break
            if pos >= 40 or len(states) * len(options) > 512:
                skipped = gap
                break
            rows = self.c.rows[i]
            updated = states.copy()
            for rc, k in options:
                delta = rows[k][m] - rows[picks[i]][m]
                dp = rows[k][_P] - rows[picks[i]][_P] if dual.pin else 0
                for (cost, pins), (penalty, path) in states.items():
                    new = cost + delta, pins + dp
                    price = penalty + rc
                    if new not in updated or price < updated[new][0]:
                        updated[new] = price, path + ((i, k),)
            states = updated

        # At cost z, forward: divisor*D >= support + penalty - x*z.
        # Reverse: x*z >= numerator + penalty. Only a complete cover of
        # the improvement region can certify that no better plan exists.
        candidates = []
        for (cost, pins), (penalty, path) in states.items():
            if pins > self.pins or cap is not None and cost > cap:
                continue
            penalty += dual.pin * (self.pins - pins)
            if self.reverse:
                if dual.x * cost < dual.numerator + penalty:
                    continue
                bound = cost
            else:
                rounded = cap - (cap - base[m]) % self.c.steps[m]
                bound = _ceil_div(dual.numerator + penalty + dual.x * (rounded - cost),
                                  dual.divisor)
            candidates.append((bound, path))
        candidates.sort()
        for bound, path in candidates[:4]:
            if self.best is not None and bound >= self.best:
                break
            r = base
            trial = picks.copy()
            for i, k in path:
                rows = self.c.rows[i]
                r = _add(r, _sub(rows[k], rows[picks[i]]))
                trial[i] = k
            self._consider(r, trial)
        if (self.best is not None and (skipped is None or skipped >= self._slack())
                and (not candidates or candidates[0][0] >= self.best)):
            self.lower = self.best

    def _slack(self) -> int:
        # A strictly better solution costs at most UB - one lattice step.
        if self.best is None:
            return self._all_penalties + 1
        step = self.c.steps[self.metric] if self.reverse else 1
        return (self.best - step) * self.dual.divisor - self.dual.numerator - self.dual.waste + 1

    def run(self, max_nodes: int) -> None:
        self.dual = dual = self._root()
        if self.lower == self.best:
            return
        picks = dual.choices()
        self._greedy = tuple(picks)
        base = dual.frontier.totals[dual.k]
        moves = self._moves(dual, picks)
        self._all_penalties = sum(options[-1][0] for _, _, options in moves)
        self._improve(moves, picks, base)
        if self.lower != self.best and len(moves) > 2:
            self._repair(moves, picks, base)
        if self.lower == self.best:
            return

        # Fix all alternatives whose reduced cost alone closes the gap.
        # Retain every other option, including points above the LP chord.
        slack = self._slack()
        active = []
        fixed = base
        for gap, i, options in moves:
            if gap >= slack:
                break
            rows = self.c.rows[i]
            j = picks[i]
            fixed = _sub(fixed, rows[j])
            choices = [(0, j, rows[j])]
            choices.extend((rc, k, rows[k]) for rc, k in options if rc < slack)
            active.append((i, choices))

        suffix = [_EMPTY] * (len(active) + 1)
        for t in reversed(range(len(active))):
            minimum = tuple(map(min, zip(*(r for _, _, r in active[t][1]))))
            suffix[t] = _add(suffix[t + 1], minimum)

        # Explicit DFS stack avoids recursion limits on wide tables. As
        # siblings share a depth, only the most recent prefix is needed.
        stack = [(0, fixed, 0, -1)]
        while stack:
            depth, r, penalty, j = stack.pop()
            if penalty >= self._slack():
                continue
            optimistic = _add(r, suffix[depth])
            if (not self._possible(optimistic)
                    or self.best is not None and self._objective(optimistic) >= self.best):
                continue
            if self.nodes >= max_nodes:
                self.complete = False
                return
            self.nodes += 1
            if depth:
                picks[active[depth - 1][0]] = j
            if depth == len(active):
                self._consider(r, picks)
            else:
                for rc, k, row in reversed(active[depth][1]):
                    if penalty + rc < self._slack():
                        stack.append((depth + 1, _add(r, row), penalty + rc, k))


def _solve(table: SupernodeTable, metric: _Metric, byte_cap: int | None,
           ms_cap: _Number | None, d_cap: Fraction | None, wall: _Number | None,
           max_nodes: int, diagnostics: bool) -> AllocationPlan:
    start = perf_counter_ns()
    _validate_table_integrity(table)
    _integer(max_nodes)
    if metric not in ("bytes", "ms"):
        raise ValueError("invalid cost metric")
    ms = None if ms_cap is None else _rational(ms_cap)
    limit = None if wall is None else _rational(wall)
    search = _Search(table, metric, byte_cap, ms, d_cap, limit)
    search.run(max_nodes)
    if search.best is None:
        if not search.complete:
            raise SearchLimitError("node limit reached before finding a feasible plan")
        raise InfeasibleBudgetError("no feasible supernode assignment")
    r, c = search.total, search.c
    scale = c.d_scale if not search.reverse else (1 if metric == "bytes" else c.ms)
    upper = Fraction(search.best, scale)
    lower = upper if search.complete else Fraction(search.lower, scale)
    gap = None
    if diagnostics and search.complete and search.vertex_best is not None:
        gap = Fraction(search.vertex_best - search.best, scale)
    ids = tuple(n.variants[j].variant_id for n, j in zip(table.supernodes, search.choice))
    return AllocationPlan(
        table.table_digest, "min_cost" if search.reverse else "min_distortion", metric,
        search.choice, ids, r[_B], Fraction(r[_T], c.ms),
        tuple(Fraction(x, c.kl) for x in r[_PROSE:]), Fraction(c.distortion(r), c.d_scale),
        Fraction(r[_S], c.struct), Fraction(r[_Q], c.sq), c.margin(r),
        r[_P], table.total_kv_heads, table.max_kv_pin_heads, byte_cap, ms, d_cap, limit,
        lower, upper, upper - lower, search.complete, gap, search.nodes,
        (perf_counter_ns() - start) / 1e6,
    )


def solve_min_distortion(
    table: SupernodeTable, max_extra_bytes: int, max_extra_ms: _Number | None = None,
    *, max_linf_margin: _Number | None = None, max_nodes: int = 200_000,
    compute_diagnostics: bool = False,
) -> AllocationPlan:
    """Minimize minimax KL. Optional diagnostics compare sampled hull vertices."""
    _integer(max_extra_bytes)
    return _solve(table, "bytes", max_extra_bytes, max_extra_ms, None, max_linf_margin,
                  max_nodes, compute_diagnostics)


def solve_min_cost(
    table: SupernodeTable, max_distortion_mbpb: _Number, *,
    max_extra_ms: _Number | None = None, max_linf_margin: _Number | None = None,
    cost_metric: _Metric = "bytes", max_nodes: int = 200_000,
    compute_diagnostics: bool = False,
) -> AllocationPlan:
    """Minimize bytes or latency at a specified minimax KL ceiling."""
    return _solve(table, cost_metric, None, max_extra_ms, _rational(max_distortion_mbpb),
                  max_linf_margin, max_nodes, compute_diagnostics)


def check_primal_duality(
    table: SupernodeTable, max_extra_bytes: int, max_distortion_mbpb: _Number, *,
    max_extra_ms: _Number | None = None, max_linf_margin: _Number | None = None,
) -> tuple[bool, AllocationPlan | None, AllocationPlan | None]:
    """Compare feasible sets, treating infeasible objectives as infinity."""
    d = _rational(max_distortion_mbpb)
    try:
        forward = solve_min_distortion(table, max_extra_bytes, max_extra_ms,
                                       max_linf_margin=max_linf_margin)
    except InfeasibleBudgetError:
        forward = None
    try:
        reverse = solve_min_cost(table, d, max_extra_ms=max_extra_ms,
                                 max_linf_margin=max_linf_margin)
    except InfeasibleBudgetError:
        reverse = None
    for plan in (forward, reverse):
        if plan is not None and not plan.proven_optimal:
            raise SearchLimitError("primal duality requires closed bounds")
    left = forward is not None and forward.d_minimax_mbpb <= d
    right = reverse is not None and reverse.total_delta_bytes <= max_extra_bytes
    return left == right, forward, reverse


def verify_allocation_plan(
    table: SupernodeTable, plan: AllocationPlan, *,
    expected_plan_digest: bytes | None = None,
) -> bool:
    """Replay feasibility, digest and bound consistency from public records only.

    Pass ``expected_plan_digest`` to pin an independently trusted optimality
    certificate (replay alone does not re-prove optimality over the search tree).
    """
    try:
        if (type(table) is not SupernodeTable or type(plan) is not AllocationPlan
                or _digest(table) != table.table_digest or table.table_digest != plan.table_digest
                or _digest(plan) != plan.plan_digest):
            return False
        if expected_plan_digest is not None and (
                type(expected_plan_digest) is not bytes or plan.plan_digest != expected_plan_digest):
            return False
        _public(table.L_user)
        _public(plan.L_user)
        table.tier0_state.__post_init__()
        if (type(plan.solve_ms) not in (int, float)
                or not isfinite(plan.solve_ms) or plan.solve_ms < 0):
            return False
        for x in (plan.total_delta_bytes, plan.pinned_kv_heads, plan.total_kv_heads,
                  plan.max_kv_pin_heads, plan.nodes_explored):
            _integer(x)
        for value in (plan.total_delta_ms, plan.d_minimax_mbpb, plan.l_inf_struct,
                      plan.l_inf_non_struct_sq, plan.l_inf_margin, plan.lower_bound,
                      plan.upper_bound, plan.duality_gap):
            _exact(value)
        _slices(plan.slice_kl_mbpb)
        for cap in (plan.max_extra_ms, plan.max_linf_margin, plan.pure_lagrangian_gap):
            if cap is not None:
                _exact(cap)
        indices = plan.chosen_variant_indices
        if (type(indices) is not tuple or len(indices) != len(table.supernodes)
                or any(type(j) is not int or j < 0 for j in indices)
                or plan.total_kv_heads != table.total_kv_heads
                or plan.max_kv_pin_heads != table.max_kv_pin_heads):
            return False
        vs = tuple(n.variants[j] for n, j in zip(table.supernodes, indices))
        slices = tuple(sum(v.slice_kl_mbpb[i] + v.q_pos_mbpb[i] for v in vs) for i in range(4))
        d = compute_minimax_distortion(slices, table.eta)
        size = sum(v.delta_bytes for v in vs)
        ms = sum(v.delta_ms for v in vs)
        pinned = sum(v.kv_pin_heads for v in vs)
        struct = sum(v.l_inf_struct for v in vs)
        sq = sum(v.l_inf_non_struct_sq for v in vs)
        margin = struct + sqrt_upper_fraction(sq)
        if (tuple(v.variant_id for v in vs) != plan.chosen_variant_ids
                or (size, ms, slices, d, struct, sq, margin, pinned) != (
                    plan.total_delta_bytes, plan.total_delta_ms, plan.slice_kl_mbpb,
                    plan.d_minimax_mbpb, plan.l_inf_struct, plan.l_inf_non_struct_sq,
                    plan.l_inf_margin, plan.pinned_kv_heads)
                or pinned > table.max_kv_pin_heads
                or plan.max_extra_ms is not None and ms > plan.max_extra_ms
                or plan.max_linf_margin is not None and margin > plan.max_linf_margin):
            return False
        if plan.mode == "min_distortion":
            _integer(plan.max_extra_bytes)
            if (size > plan.max_extra_bytes or plan.max_distortion_mbpb is not None
                    or plan.cost_metric != "bytes"):
                return False
            objective = d
        elif plan.mode == "min_cost" and plan.cost_metric in ("bytes", "ms"):
            _exact(plan.max_distortion_mbpb)
            if d > plan.max_distortion_mbpb or plan.max_extra_bytes is not None:
                return False
            objective = size if plan.cost_metric == "bytes" else ms
        else:
            return False
        return (plan.upper_bound == objective and type(plan.proven_optimal) is bool
                and plan.duality_gap == plan.upper_bound - plan.lower_bound
                and (not plan.proven_optimal or plan.duality_gap == 0))
    except (TypeError, ValueError, AttributeError, IndexError, OverflowError):
        return False
