"""Analytical byte traffic at a specified memory boundary.

Compulsory traffic counts distinct external bytes. A Hong–Kung (HK) bound
can account for reloads of those same bytes, so the two bounds combine by
maximum. Certification and comparability belong to the caller's scope.
"""
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, comb, expm1, isfinite, isqrt, log1p
from typing import Literal

from ..contracts import require

__all__ = (
    "IOAccounting", "IOAccess", "ClassicalGemm", "QuantizedGemm", "IOFloor", "RematIOFloor",
    "dram_cut_fast_memory_bytes", "packed_weight_bytes", "hk_gemm_bytes",
    "hk_gemm_heterogeneous_bytes", "quantized_gemm_io_floor", "attention_io_floor",
    "tree_attention_io_floor", "moe_io_floor", "elementwise_chain_io_floor", "remat_knapsack_io_floor",
    "compute_io_floor", "account_io", "revolve_min_repetitions", "revolve_min_fwd_steps",
)


def _counts(*values: int, minimum: int = 0) -> None:
    if any(type(x) is not int or x < minimum for x in values):
        raise ValueError("invalid physical extent")


def _rate(value: float) -> Fraction:
    """Keep fractional byte sizes exact through the final ceiling."""
    if type(value) not in (int, float) or value <= 0 or not isfinite(value):
        raise ValueError("expected a positive finite byte size")
    return Fraction(str(value))


@dataclass(frozen=True, slots=True)
class IOAccounting:
    """Materialized traffic and, when available, a floor at the same cut."""
    fast_memory_bytes: int
    compulsory_read_bytes: int
    compulsory_write_bytes: int
    materialized_read_bytes: int
    materialized_write_bytes: int
    io_floor_bytes: int | None = None
    floor_model: str | None = None
    floor_underflow_reason: str | None = None

    def __post_init__(self) -> None:
        _counts(self.fast_memory_bytes, self.compulsory_read_bytes, self.compulsory_write_bytes,
                self.materialized_read_bytes, self.materialized_write_bytes)
        if self.io_floor_bytes is not None:
            _counts(self.io_floor_bytes)

    @property
    def actual_io_bytes(self) -> int:
        return self.materialized_read_bytes + self.materialized_write_bytes

    @property
    def excess_io_bytes(self) -> int | None:
        return None if self.io_floor_bytes is None else self.actual_io_bytes - self.io_floor_bytes

    @property
    def excess_io_ratio(self) -> float | None:
        if not self.io_floor_bytes:
            return None
        return (self.actual_io_bytes - self.io_floor_bytes) / self.io_floor_bytes

    @property
    def actual_over_floor(self) -> float | None:
        return self.actual_io_bytes / self.io_floor_bytes if self.io_floor_bytes else None


@dataclass(frozen=True, slots=True)
class IOAccess:
    """Half-open byte interval in one version of a physical owner."""
    owner: str
    version: int
    lo: int
    hi: int
    mode: Literal["read", "write"]
    compulsory: bool = True

    def __post_init__(self) -> None:
        _counts(self.version, self.lo, self.hi)
        if not isinstance(self.owner, str) or not self.owner or self.hi < self.lo:
            raise ValueError("invalid owner or byte interval")
        if self.mode not in ("read", "write") or type(self.compulsory) is not bool:
            raise ValueError("invalid access mode or compulsory flag")


@dataclass(frozen=True, slots=True)
class ClassicalGemm:
    m: int
    n: int
    k: int
    element_bytes: int

    def __post_init__(self) -> None:
        _counts(self.m, self.n, self.k)
        _counts(self.element_bytes, minimum=1)


def packed_weight_bytes(n: int, k: int, weight_bits: int, *,
                        group_size: int | None = None, scale_bits: int = 0) -> int:
    """Pack codes and metadata separately. Groups restart at each row.

    scale_bits counts all metadata bits per group. For affine Q4, an FP16
    scale and FP16 bias together take 32 bits per group of 64 weights.
    """
    _counts(n, k, scale_bits)
    _counts(weight_bits, minimum=1)
    groups = 0
    if group_size is not None:
        _counts(group_size, minimum=1)
        groups = n * ((k + group_size - 1) // group_size)
    return (n * k * weight_bits + 7) // 8 + (groups * scale_bits + 7) // 8


@dataclass(frozen=True, slots=True)
class QuantizedGemm:
    m: int
    n: int
    k: int
    activation_bytes: float
    output_bytes: float
    weight_bits: int
    group_size: int | None = None
    scale_bits: int = 0

    def __post_init__(self) -> None:
        _counts(self.m)
        _rate(self.activation_bytes)
        _rate(self.output_bytes)
        packed_weight_bytes(self.n, self.k, self.weight_bits,
                            group_size=self.group_size, scale_bits=self.scale_bits)


@dataclass(frozen=True, slots=True)
class IOFloor:
    """One boundary's compulsory traffic and optional capacity bound."""
    compulsory_read_bytes: int
    compulsory_write_bytes: int
    hk_bytes: int | None
    io_floor_bytes: int
    floor_model: str
    tier: str
    certified: bool
    fast_memory_bytes: int = 0

    def __post_init__(self) -> None:
        _counts(self.compulsory_read_bytes, self.compulsory_write_bytes,
                self.io_floor_bytes, self.fast_memory_bytes)
        if self.hk_bytes is not None:
            _counts(self.hk_bytes)
        if type(self.certified) is not bool:
            raise ValueError("expected a boolean certification flag")

    @property
    def compulsory_bytes(self) -> int:
        return self.compulsory_read_bytes + self.compulsory_write_bytes


def _floor(read: int, write: int, hk: int | None, model: str,
           tier: str, certified: bool, fast: int = 0) -> IOFloor:
    return IOFloor(read, write, hk, max(read + write, hk or 0), model, tier, certified, fast)


def dram_cut_fast_memory_bytes(profile: object, *, tier: str = "dram",
                               vmem_bytes: int = 0) -> int:
    """Resolve capacity from a target, hardware knowledge or fusion cost profile.

    DRAM sees the outer cache and all cores' scratchpads. A TPU target
    exposes physical VMEM, whereas a bare fusion profile may only expose
    the pin limit. Pass vmem_bytes to restore the full capacity in that case.
    """
    if tier not in ("dram", "sram", "pin", "tg"):
        raise ValueError(f"unknown memory tier {tier!r}")
    _counts(vmem_bytes)
    if tier == "dram":
        if vmem_bytes:
            return vmem_bytes
        tpu = getattr(profile, "tpu", None)
        if tpu is not None:
            return int(tpu.vmem_bytes)

    hw = getattr(profile, "knowledge", profile)
    if hasattr(hw, "memory"):
        scratch = hw.memory.scratchpad()
        pin = (scratch.alloc_cap_bytes or scratch.full_hit_bytes) if scratch else 0
        if tier != "dram":
            return pin
        cache = hw.memory.outer_cache()
        is_tpu = any(str(getattr(hw, key, "")).lower().startswith("tpu")
                     for key in ("sku", "name", "schedule_arch"))
        if scratch and (is_tpu or cache is None) and scratch.full_hit_bytes > pin:
            return scratch.full_hit_bytes
        return (cache.full_hit_bytes if cache else 0) + hw.execution.cores * pin

    if hasattr(profile, "tg_mem_bytes"):
        if tier != "dram":
            return profile.tg_mem_bytes
        return max(getattr(profile, "vmem_bytes", 0),
                   profile.l2_bytes + profile.n_cores * profile.tg_mem_bytes)
    raise TypeError("expected a target, hardware knowledge or fusion cost profile")


def _ceil_sqrt_ratio(numerator: int, denominator: int) -> int:
    """Smallest integer whose square times denominator reaches numerator."""
    return 0 if not numerator else 1 + isqrt((numerator - 1) // denominator)


def hk_gemm_bytes(gemm: ClassicalGemm, *, fast_memory_bytes: int) -> int:
    """Tiled c=2 bound in whole elements of b bytes, z = floor(M_fast / b).

    Return 2b max(0, ceil(mnk / sqrt(z)) - 2z). The conservative
    endpoint deduction is 4bz bytes, with rounding before multiplication.
    """
    work = gemm.m * gemm.n * gemm.k
    if not work:
        return 0
    _counts(fast_memory_bytes, minimum=1)
    z = fast_memory_bytes // gemm.element_bytes
    if not z:
        raise ValueError("fast memory smaller than one element")
    return 2 * gemm.element_bytes * max(0, _ceil_sqrt_ratio(work * work, z) - 2 * z)


def _heterogeneous_hk(work: int, a: Fraction, w: Fraction, o: Fraction, fast: int) -> int:
    _counts(fast, minimum=1)
    squared = 4 * work * work * a * w * o / fast
    return max(0, _ceil_sqrt_ratio(squared.numerator, squared.denominator) - 2 * fast)


def hk_gemm_heterogeneous_bytes(m: int, n: int, k: int, *, beta_a: float, beta_w: float,
                                beta_o: float, fast_memory_bytes: int) -> int:
    """Byte-level c=2 bound, max(0, ceil(2mnk sqrt(a*w*o / M_fast) - 2M_fast)).

    Each resident endpoint discounts M_fast bytes. Even for equal operand
    sizes this differs from the tiled bound's 4bz deduction and rounding.
    """
    _counts(m, n, k)
    return _heterogeneous_hk(m * n * k, _rate(beta_a), _rate(beta_w), _rate(beta_o),
                             fast_memory_bytes)


def quantized_gemm_io_floor(gemm: QuantizedGemm, *, fast_memory_bytes: int,
                            tier: str = "dram", certified: bool = False) -> IOFloor:
    """Use the actual packed weight size, including partial groups and padding."""
    m, n, k = gemm.m, gemm.n, gemm.k
    weights = packed_weight_bytes(n, k, gemm.weight_bits,
                                  group_size=gemm.group_size, scale_bits=gemm.scale_bits)
    a, o = _rate(gemm.activation_bytes), _rate(gemm.output_bytes)
    w = Fraction(weights, n * k) if n * k else Fraction(0)
    hk = _heterogeneous_hk(m * n * k, a, w, o, fast_memory_bytes)
    model = "sound_lower_bound" if certified else "compulsory+hk_het:v1"
    return _floor(ceil(m * k * a) + weights, ceil(m * n * o), hk, model,
                  tier, certified, fast_memory_bytes)


def attention_io_floor(
    *, batch: int, query_len: int, past_len: int, n_q_heads: int, n_kv_heads: int,
    head_dim_k: int, head_dim_v: int, fast_memory_bytes: int, window_size: int | None = None,
    distinct_kv_len: int | None = None, q_bytes: float = 2.0, kv_bytes: float = 2.0,
    o_bytes: float = 2.0, p_bytes: float = 2.0, kv_commit: bool = False,
    cache: Literal["expanded", "latent"] = "expanded", d_latent: int = 0,
    d_rope: int = 0, d_nope: int = 0, w_uk_bytes: int = 0, w_uv_bytes: int = 0,
    tier: str = "dram", certified: bool = False,
    shared_prefix_len: int = 0,
    radix_edges: Sequence[tuple[int, int, tuple[int, ...]]] | None = None,
    tree_ancestor_masks: Sequence[int] | None = None,
    shared_kv_commit_len: int = 0,
) -> IOFloor:
    """Causal attention over expanded GQA or a shared MLA latent cache.

    The union of distinct KV rows controls compulsory reads. The causal
    pair count controls Flash traffic and materialized probability bytes.
    Take the cheaper capacity bound to allow either implementation.
    Windowed attention and memories too small for a complete row pair
    can stream channels outside this tiling model.

    shared_prefix_len aliases past rows. shared_kv_commit_len counts new
    rows committed once across streams. Each radix edge owns a separate
    interval and lists the depths of its descendant queries. Edges cover
    all keys except candidates explicitly described by stream-local masks.
    Masks use consecutive positions and can describe one template or the
    whole batch. Use tree_attention_io_floor for ragged or tied positions.
    """
    _counts(batch, query_len, past_len, d_latent, d_rope, d_nope, w_uk_bytes, w_uv_bytes)
    _counts(n_q_heads, n_kv_heads, head_dim_k, head_dim_v, fast_memory_bytes, minimum=1)
    if type(kv_commit) is not bool:
        raise ValueError("expected a boolean KV commit flag")
    _counts(shared_prefix_len, shared_kv_commit_len)
    if shared_prefix_len > past_len or shared_kv_commit_len > query_len:
        raise ValueError("shared rows exceed the corresponding extent")
    q, kv, o, p = map(_rate, (q_bytes, kv_bytes, o_bytes, p_bytes))

    # A rising arithmetic progression followed by a constant-width tail.
    distinct = past_len + query_len
    rising = query_len
    if window_size is not None:
        _counts(window_size, minimum=1)
        distinct = min(distinct, window_size + query_len - 1)
        rising = min(query_len, max(0, window_size - past_len))
    irregular = radix_edges is not None or tree_ancestor_masks is not None
    if distinct_kv_len is not None:
        _counts(distinct_kv_len)
        if not shared_prefix_len and not irregular:
            distinct = distinct_kv_len
    pairs = rising * past_len + rising * (rising + 1) // 2
    pairs += (query_len - rising) * (window_size or 0)
    pairs *= batch * n_q_heads
    n_kv = batch * distinct if batch and query_len else 0
    if shared_prefix_len or irregular:
        left = max(0, past_len + 1 - window_size) if window_size is not None else 0
        shared = max(0, shared_prefix_len - left)
        n_kv = batch * (past_len - left) - (batch - 1) * shared if batch and query_len else 0
        if radix_edges is not None:
            n_kv = pairs = 0
            for lo, hi, depths in radix_edges:
                _counts(lo, hi, *depths)
                if lo >= hi or (depths and (not batch or not query_len)):
                    raise ValueError("invalid radix edge")
                end = lo
                for depth in sorted(depths):
                    start = max(lo, depth + 1 - window_size) if window_size is not None else lo
                    stop = min(hi, depth + 1)
                    n_kv += max(0, stop - max(end, start))
                    pairs += n_q_heads * max(0, stop - start)
                    end = max(end, stop)
        elif tree_ancestor_masks is not None:
            pairs = batch * n_q_heads * sum(
                past_len if window_size is None else min(past_len, max(0, window_size - i - 1))
                for i in range(query_len))
        else:
            n_kv += batch * query_len
        if tree_ancestor_masks is not None:
            masks = tree_ancestor_masks
            if len(masks) not in (query_len, batch * query_len):
                raise ValueError("invalid candidate mask count")
            for b in range(batch):
                union = 0
                for i in range(query_len):
                    mask = masks[i if len(masks) == query_len else b * query_len + i]
                    _counts(mask)
                    if mask.bit_length() > i + 1:
                        raise ValueError("noncausal candidate mask")
                    if window_size is not None:
                        mask &= -1 << max(0, i + 1 - window_size)
                    union |= mask
                    pairs += n_q_heads * mask.bit_count()
                n_kv += union.bit_count()
        if distinct_kv_len is not None and distinct_kv_len != n_kv:
            raise ValueError("distinct_kv_len disagrees with the physical union")

    if cache == "expanded":
        q_width = head_dim_k
        kv_width = head_dim_k + head_dim_v
        kv_heads = n_kv_heads
        weights = 0
    elif cache == "latent":
        _counts(d_latent, minimum=1)
        q_width = (d_nope or head_dim_k) + d_rope
        kv_width = d_latent + d_rope
        kv_heads = 1
        weights = w_uk_bytes + w_uv_bytes
    else:
        raise ValueError(f"unknown cache representation {cache!r}")

    rows = batch * n_q_heads * query_len
    kv_row = kv_width * kv
    read = ceil(rows * q_width * q) + ceil(n_kv * kv_heads * kv_row) + weights
    write = ceil(rows * head_dim_v * o)
    if kv_commit:
        commits = batch * query_len - max(0, batch - 1) * shared_kv_commit_len
        write += ceil(commits * kv_heads * kv_row)

    fast = fast_memory_bytes
    qo_row = q_width * q + head_dim_v * o
    model = "sound_lower_bound" if certified else f"attention_{cache}:v1"
    if certified and (shared_prefix_len or irregular or window_size is not None or fast < qo_row + kv_row):
        return _floor(read, write, None, model, tier, certified, fast)
    flash = max(0, ceil(pairs * qo_row * kv_row / (2 * fast)) - 2 * fast)
    # Dense materialization computes QK and PV over the distinct key set.
    work = pairs if irregular else rows * distinct
    qk = _heterogeneous_hk(work * q_width, q, kv, p, fast)
    pv = _heterogeneous_hk(work * head_dim_v, p, kv, o, fast)
    materialized = 2 * ceil(pairs * p) + qk + pv
    return _floor(read, write, min(flash, materialized), model, tier, certified, fast)


def expected_active_experts(tokens: int, num_experts: int, top_k: int) -> float:
    """Expected distinct experts for independent, uniform top-k token routes."""
    _counts(tokens, top_k)
    _counts(num_experts, minimum=1)
    if top_k > num_experts:
        raise ValueError("top_k exceeds the expert count")
    if not tokens or not top_k:
        return 0.0
    if tokens == 1:
        return float(top_k)
    if tokens == 2:
        return top_k * (2 * num_experts - top_k) / num_experts
    if top_k == num_experts:
        return float(num_experts)
    return -num_experts * expm1(tokens * log1p(-top_k / num_experts))


def tree_attention_io_floor(plan, ctrl=None, *, fast_memory_bytes: int, q_bytes: float = 2.0,
                            kv_bytes: float = 2.0, o_bytes: float = 2.0, p_bytes: float = 2.0,
                            kv_commit: bool = False, tier: str = "dram",
                            certified: bool = False) -> IOFloor:
    """Count live queries and their physical KV union without expanding long prefixes."""
    _counts(fast_memory_bytes, minimum=1)
    if type(kv_commit) is not bool:
        raise ValueError("expected a boolean KV commit flag")
    q, kv, o, p = map(_rate, (q_bytes, kv_bytes, o_bytes, p_bytes))
    h, d, fast = plan.n_heads, plan.head_dim, fast_memory_bytes
    committed = [0] * plan.batch_size
    candidates = [0] * plan.batch_size
    # All queries in a stream share the same prefix and committed endpoints.
    # Their interval union is the longest visible tail at each endpoint.
    prefixes = [(0, 0)] * plan.batch_size
    live = pairs = 0
    for b, lo, hi, count, mask in plan.visible_rows(ctrl):
        live += 1
        pairs += h * (hi - lo + count + mask.bit_count())
        committed[b] = max(committed[b], count)
        candidates[b] |= mask
        if hi - lo > prefixes[b][1] - prefixes[b][0]:
            prefixes[b] = lo, hi
    if plan.bands:
        spans = (IOAccess("band", index, max(lo, band.lo), min(hi, band.hi), "read")
                 for index, band in enumerate(plan.bands)
                 for lo, hi in prefixes[band.first_stream:band.stop_stream]
                 if lo < band.hi and hi > band.lo)
    else:
        spans = (IOAccess("prefix", 0, lo, hi, "read") for lo, hi in prefixes)
    # One unit per row until the union is complete, including fractional KV sizes.
    prefix = compute_io_floor(tuple(spans), fast_memory_bytes=fast).compulsory_read_bytes
    n_kv = prefix + sum(committed) + sum(mask.bit_count() for mask in candidates)
    kv_row = 2 * d * kv
    read = ceil(live * h * d * q) + ceil(n_kv * plan.kv_heads * kv_row)
    write = ceil(live * h * d * o)
    if kv_commit:
        write += ceil(live * plan.kv_heads * kv_row)
    if certified:
        return _floor(read, write, None, "sound_lower_bound", tier, certified, fast)
    flash = max(0, ceil(pairs * d * (q + o) * kv_row / (2 * fast)) - 2 * fast)
    qk = _heterogeneous_hk(pairs * d, q, kv, p, fast)
    pv = _heterogeneous_hk(pairs * d, p, kv, o, fast)
    return _floor(read, write, min(flash, 2 * ceil(pairs * p) + qk + pv),
                  "attention_tree:v1", tier, certified, fast)


def moe_io_floor(
    *, tokens: int, hidden: int, expert_ffn_bytes: int, num_experts: int, top_k: int,
    fast_memory_bytes: int,
    mode: Literal["sound_lower_bound", "exact_routed", "static_balanced"] = "sound_lower_bound",
    expert_counts: Sequence[int] | None = None, activation_bytes: float = 2.0,
    output_bytes: float = 2.0, tier: str = "dram", certified: bool | None = None,
    hk_bytes: int | None = None,
) -> IOFloor:
    """Fused routed block, with an optional caller-supplied capacity bound.

    A bank's byte size alone does not identify its matrix shapes. Dispatch
    and gather buffers are internal. Expected occupancy is never certified.
    """
    _counts(tokens, hidden, expert_ffn_bytes, top_k)
    _counts(num_experts, minimum=1)
    if mode == "sound_lower_bound":
        active = min(num_experts, top_k) if tokens else 0
    elif mode == "exact_routed":
        if expert_counts is None or len(expert_counts) != num_experts:
            raise ValueError("expected one route count per expert")
        _counts(*expert_counts)
        if sum(expert_counts) != tokens * top_k or any(c > tokens for c in expert_counts):
            raise ValueError("invalid without-replacement routing histogram")
        active = sum(c > 0 for c in expert_counts)
    elif mode == "static_balanced":
        expected = expected_active_experts(tokens, num_experts, top_k)
        active = min(num_experts, tokens * top_k, ceil(expected))
        certified = False
    else:
        raise ValueError(f"unknown MoE floor model {mode!r}")
    read = ceil(tokens * hidden * _rate(activation_bytes)) + active * expert_ffn_bytes
    write = ceil(tokens * hidden * _rate(output_bytes))
    return _floor(read, write, hk_bytes, mode, tier,
                  True if certified is None else certified, fast_memory_bytes)


def elementwise_chain_io_floor(input_bytes: int, output_bytes: int, *, param_bytes: int = 0,
                               unfused_cut_bytes: tuple[int, ...] = (), tier: str = "dram",
                               certified: bool = False) -> IOFloor:
    """Each materialized internal edge incurs one store and one reload."""
    _counts(input_bytes, output_bytes, param_bytes, *unfused_cut_bytes)
    cuts = sum(unfused_cut_bytes)
    model = "sound_lower_bound" if certified else "compulsory:v1"
    return _floor(input_bytes + param_bytes + cuts, output_bytes + cuts, None, model, tier, certified)


@dataclass(frozen=True, slots=True)
class RematIOFloor:
    """Training traffic with the replay depth reported separately from bytes."""
    fits_memory: bool
    io_floor_bytes: int
    weight_read_bytes: int
    grad_write_bytes: int
    activation_io_bytes: int
    extra_weight_read_bytes: int
    revolve_extra_fwds: int
    tier: str
    reason: str | None = None
    revolve_slots: int = 0
    revolve_fwd_steps: int = 0
    revolve_excess_read_bytes: int = 0


def revolve_min_repetitions(n: int, c: int) -> int:
    """Least binomial repetition depth covering n layers with c slots."""
    _counts(n, c)
    if n <= 1:
        return 0
    _counts(c, minimum=1)
    lo, hi = 0, 1
    while comb(c + hi, c) < n:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if comb(c + mid, c) < n:
            lo = mid
        else:
            hi = mid
    return hi


def revolve_min_fwd_steps(n: int, c: int) -> int:
    """Griewank–Walther optimal additional forward steps."""
    _counts(n, c)
    if n <= 1:
        return 0
    if c <= 1:
        return n * (n - 1) // 2
    r = revolve_min_repetitions(n, c)
    return r * n - comb(c + r, c + 1)


def remat_knapsack_io_floor(
    layer_weight_bytes: Sequence[int], layer_save_bytes: Sequence[int], *,
    activation_budget_bytes: int, grad_accum_extra: bool = False, tier: str = "dram",
    layer_grad_bytes: Sequence[int] | None = None,
) -> RematIOFloor:
    """Fractional checkpoint relaxation for forward and backward passes.

    Saving s bytes avoids a weight reread of w bytes at a cost of 2s.
    Rank profitable saves by w/s (equivalently (w-2s)/s), excluding the
    final layer. Round the aggregate reread once. For compatibility,
    revolve_extra_fwds retains the legacy uniform-minimum-slot depth r
    including the terminal save. Heterogeneous capacity and optimal steps
    are separate. io_floor_bytes excludes revolve_excess_read_bytes since
    this model cannot prove that every replay crosses the memory boundary.
    """
    layers = len(layer_weight_bytes)
    if len(layer_save_bytes) != layers:
        raise ValueError("expected one checkpoint size per layer")
    _counts(activation_budget_bytes, *layer_weight_bytes, *layer_save_bytes)
    gradients = layer_weight_bytes if layer_grad_bytes is None else layer_grad_bytes
    if len(gradients) != layers:
        raise ValueError("expected one gradient size per layer")
    _counts(*gradients)
    if type(grad_accum_extra) is not bool:
        raise ValueError("expected a boolean gradient accumulation flag")
    if not layers:
        return RematIOFloor(True, 0, 0, 0, 0, 0, 0, tier)
    eligible_saves = layer_save_bytes[:-1]
    nonzero = sorted(s for s in eligible_saves if s)
    slots = used = depth = steps = excess = 0
    for size in nonzero:
        if used + size > activation_budget_bytes:
            break
        used += size
        slots += 1
    legacy_size = min((s for s in layer_save_bytes if s), default=0)
    if legacy_size and activation_budget_bytes < sum(layer_save_bytes):
        depth = revolve_min_repetitions(layers, max(1, activation_budget_bytes // legacy_size))
    if activation_budget_bytes < sum(eligible_saves):
        steps = revolve_min_fwd_steps(layers, slots)
        if slots:
            excess = max(0, steps - (layers - 1 - slots)) * min(layer_weight_bytes)
    if layers > 1 and activation_budget_bytes < min(eligible_saves):
        return RematIOFloor(False, 0, 0, 0, 0, 0, depth, tier,
                            "activation_budget_below_single_layer_checkpoint",
                            revolve_fwd_steps=steps)

    remaining = activation_budget_bytes
    saved = 0
    reread_exact = Fraction(0)
    candidates = []
    for w, s in zip(layer_weight_bytes[:-1], eligible_saves):
        if s:
            candidates.append((Fraction(w, s), s))
        else:
            reread_exact += w
    for density, size in sorted(candidates, reverse=True):
        take = min(remaining, size) if density > 2 else 0
        saved += take
        remaining -= take
        reread_exact += density * (size - take)

    rereads = ceil(reread_exact)
    weights = sum(layer_weight_bytes)
    grad = sum(gradients) * (2 if grad_accum_extra else 1)
    total = 2 * weights + grad + 2 * saved + rereads
    return RematIOFloor(True, total, 2 * weights, grad, 2 * saved, rereads, depth, tier,
                        revolve_slots=slots, revolve_fwd_steps=steps, revolve_excess_read_bytes=excess)


def compute_io_floor(accesses: tuple[IOAccess, ...], *, fast_memory_bytes: int,
                     tier: str = "dram", gemm: ClassicalGemm | None = None,
                     floor_model: str | None = None, certified: bool = False) -> IOFloor:
    """Union compulsory ranges by owner, version and direction at the chosen scope."""
    groups: dict[tuple[str, int, str], list[tuple[int, int]]] = defaultdict(list)
    for access in accesses:
        if access.compulsory:
            groups[access.owner, access.version, access.mode].append((access.lo, access.hi))
    sizes = {"read": 0, "write": 0}
    for (_, _, mode), spans in groups.items():
        end = 0
        for lo, hi in sorted(spans):
            sizes[mode] += max(0, hi - max(lo, end))
            end = max(end, hi)
    hk = None if gemm is None else hk_gemm_bytes(gemm, fast_memory_bytes=fast_memory_bytes)
    if floor_model is None:
        floor_model = "compulsory:v1" if gemm is None else (
            "sound_lower_bound" if certified else "compulsory+hk:v1")
    return _floor(sizes["read"], sizes["write"], hk, floor_model, tier, certified, fast_memory_bytes)


def account_io(floor: IOFloor, *, fast_memory_bytes: int, materialized_read_bytes: int,
               materialized_write_bytes: int, comparable: bool = True,
               underflow_reason: str | None = None) -> IOAccounting:
    """Reject only comparable underflows of a certified sound lower bound."""
    _counts(fast_memory_bytes, materialized_read_bytes, materialized_write_bytes)
    actual = materialized_read_bytes + materialized_write_bytes
    reason = None
    if not comparable:
        reason = underflow_reason
        if reason is None and actual < floor.io_floor_bytes:
            reason = "incomparable_io_accounting"
    elif actual < floor.io_floor_bytes:
        if floor.certified and floor.floor_model == "sound_lower_bound":
            require(False, f"certified sound_lower_bound IO underflow on tier={floor.tier!r}: "
                           f"actual={actual} < floor={floor.io_floor_bytes}")
        reason = underflow_reason or (
            f"underflow:{floor.floor_model}:actual={actual}<floor={floor.io_floor_bytes}:tier={floor.tier}")
    return IOAccounting(fast_memory_bytes, floor.compulsory_read_bytes, floor.compulsory_write_bytes,
                        materialized_read_bytes, materialized_write_bytes, floor.io_floor_bytes,
                        floor.floor_model, reason)
