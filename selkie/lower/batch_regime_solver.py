"""Static capability search for projections, routed experts and decode attention.

Rates are decimal GB/s and TFLOP/s. All service times are microseconds.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from itertools import product
from math import ceil, comb, isfinite, lcm, prod

from ..representation_contracts import digest_json
from .io_floor import _counts, expected_active_experts
from .kink_detector import KinkReport, ParetoPoint, RooflineParams, detect_pareto_kinks


class MissingRegimeError(RuntimeError):
    """No legal launch or no smooth independently optimized batch curve."""


@dataclass(frozen=True, slots=True)
class RegimeQuery:
    op: str
    batch: int
    n_dims: tuple[int, ...]
    k: int
    quant: str
    layout: str = "row_major"
    head_dim: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    seq_len: int = 0
    num_experts: int = 0
    top_k: int = 0
    expert_hist: tuple[int, ...] = ()
    residual_fused: bool = False
    overflow_sensitive: bool = False

    def __post_init__(self):
        if self.op not in ("dense_proj", "lm_head", "moe_proj", "gqa_decode"):
            raise ValueError(f"unknown operation {self.op!r}")
        _counts(self.batch, *self.n_dims, minimum=1)
        if self.op == "gqa_decode":
            _counts(self.head_dim, self.num_heads, self.num_kv_heads, self.seq_len, minimum=1)
            if self.num_heads % self.num_kv_heads:
                raise ValueError("expected integral GQA ratio")
        else:
            _counts(self.k, minimum=1)
            if not self.n_dims:
                raise ValueError("projection requires output dimensions")
        if self.op == "moe_proj":
            _counts(self.num_experts, self.top_k, minimum=1)
            _counts(*self.expert_hist)
            if self.top_k > self.num_experts:
                raise ValueError("invalid expert routing")
            if self.expert_hist and (
                len(self.expert_hist) != self.num_experts
                or sum(self.expert_hist) != self.batch * self.top_k
                or max(self.expert_hist) > self.batch
            ):
                raise ValueError("invalid expert histogram")


@dataclass(frozen=True, slots=True)
class KernelCapability:
    symbol: str
    op_kinds: tuple[str, ...]
    engine_family: str
    bm_choices: tuple[int, ...]
    bn_choices: tuple[int, ...]
    bk_choices: tuple[int, ...]
    split_k_choices: tuple[int, ...]
    n_align: int = 1
    k_align: int = 1
    quants: tuple[str, ...] = ()
    supports_dual: bool = False
    supports_qkv: bool = False
    requires_finite_proof: bool = False
    max_vgpr_per_thread: int = 0
    barriers_per_k_group: int = 0
    has_k_prefetch: bool = True
    overflow_safe_fp16: bool = True
    max_coop_grid: int = 0
    priority_bias_us: float = 0.0
    max_n: int = 0

    def __post_init__(self):
        _counts(self.n_align, self.k_align, *self.bm_choices, *self.bn_choices,
                *self.bk_choices, *self.split_k_choices, minimum=1)
        _counts(self.barriers_per_k_group, self.max_coop_grid, self.max_vgpr_per_thread, self.max_n)
        if not isfinite(self.priority_bias_us):
            raise ValueError("expected finite priority bias")


@dataclass(frozen=True, slots=True)
class BackendCaps:
    arch: str
    profile: str
    cores: int
    hbm_gbs: float
    compute_tflops_simt: float
    compute_tflops_mma: float
    launch_us: float
    barrier_us: float
    max_workspace_bytes: int
    l2_bytes: int
    kernels: tuple[KernelCapability, ...]
    supports_domain_swizzle: bool = False
    warp_width: int = 32
    n_cache_domains: int = 1
    allow_hybrid_cut: bool = False

    def __post_init__(self):
        _counts(self.cores, self.warp_width, self.n_cache_domains, minimum=1)
        _counts(self.max_workspace_bytes, self.l2_bytes)
        rates = (self.hbm_gbs, self.compute_tflops_simt, self.compute_tflops_mma)
        if not all(isfinite(rate) and rate > 0 for rate in rates):
            raise ValueError("expected positive finite hardware rates")
        if not all(isfinite(t) and t >= 0 for t in (self.launch_us, self.barrier_us)):
            raise ValueError("expected non-negative finite overheads")


def calibrated_backend_caps(base_caps: BackendCaps, calibrated_profile=None, calibration_fit=None) -> BackendCaps:
    """Overlay accepted graph replay measurements from a calibration fit; no-op on cache miss."""
    if calibration_fit is None:
        return base_caps
    changes = {}
    if getattr(calibration_fit, "bw_accepted", False):
        for name in ("dram_read_gbs", "dram_rw_gbs"):
            value = getattr(calibration_fit, name, None)
            if type(value) in (int, float) and value > 0 and isfinite(value):
                changes["hbm_gbs"] = float(value)
                break
    if getattr(calibration_fit, "graphed_issue_accepted", False):
        for name in ("graphed_issue_us", "issue_us"):
            value = getattr(calibration_fit, name, None)
            if type(value) in (int, float) and value > 0 and isfinite(value):
                changes["launch_us"] = float(value)
                break
    drain_mode = getattr(calibration_fit, "drain_mode", None)
    if getattr(calibration_fit, "drain_accepted", False) and drain_mode in (None, "graphed"):
        value = getattr(calibration_fit, "serial_drain_us", None)
        if type(value) in (int, float) and value > 0 and isfinite(value):
            effective = float(value)
            if getattr(calibration_fit, "drain_kind", None) == "total_step":
                issue_ref = changes.get("launch_us", base_caps.launch_us)
                effective = effective - issue_ref
            if effective > 0 and isfinite(effective):
                changes["barrier_us"] = effective
    return replace(base_caps, **changes) if changes else base_caps


@dataclass(frozen=True, slots=True)
class BoundRun:
    symbol: str
    engine_family: str
    bm: int
    bn: int
    bk: int
    split_k: int
    split_kv: int
    grid: tuple[int, int, int]
    workspace_bytes: int
    cache_policy: str
    domain_swizzle: bool
    use_coop_reduce: bool
    use_finite_math: bool
    estimated_us: float


@dataclass(frozen=True, slots=True)
class RegimePlan:
    mode: str
    cut: int
    runs: tuple[BoundRun, ...]
    peak_workspace_bytes: int
    estimated_us: float
    expected_unique_experts: float
    expected_m_per_expert: float
    reason: str


@dataclass(frozen=True, slots=True)
class BatchCurveResult:
    plans_by_batch: tuple[tuple[int, RegimePlan], ...]
    points: tuple[ParetoPoint, ...]
    kink_report: KinkReport
    smooth: bool


_WEIGHT_BYTES = {
    "q4": .5625, "q4_g64": .5625, "q4_g128": .53125,
    "awq": .52, "awq_u4": .52, "awq_g128": .52,
    "gptq": .52, "gptq_g128": .52, "gptq_sym": .52, "gptq_asym": .52,
    "compressed_tensors": .52, "compressed-tensors": .52,
    "ct_sym_g128": .52, "ct_asym_g128": .52,
    "gguf": .5625,
    "q4_0": .5625, "q4_1": .625, "q4_k": .5625, "q4_k_m": .5625,
    "q5_0": .6875, "q5_1": .75, "q5_k": .6875, "q6_k": .8203125,
    "nvfp4": .5625, "nvfp4_g16": .5625, "mxfp4": .53125, "mxfp4_g32": .53125,
    "fp8": 1., "fp8_e4m3fn": 1., "fp8_e4m3fnuz": 1., "fp8_e5m2": 1.,
    "int8": 1., "w8a8": 1., "q8": 1.0625, "q8_0": 1.0625,
    "bf16": 2., "fp16": 2., "f16": 2.,
    "fp32": 4., "f32": 4.,
}
_QUANT_K_ALIGN = {
    "q4": 64, "q4_g64": 64, "q4_g128": 128,
    "awq": 128, "awq_u4": 128, "awq_g128": 128,
    "gptq": 128, "gptq_g128": 128, "gptq_sym": 128, "gptq_asym": 128,
    "compressed_tensors": 128, "compressed-tensors": 128,
    "ct_sym_g128": 128, "ct_asym_g128": 128,
    "gguf": 32,
    "q4_0": 32, "q4_1": 32, "q4_k": 32, "q4_k_m": 32,
    "q5_0": 32, "q5_1": 32, "q5_k": 32, "q6_k": 32,
    "nvfp4": 16, "nvfp4_g16": 16, "mxfp4": 32, "mxfp4_g32": 32,
    "fp8": 1, "fp8_e4m3fn": 1, "fp8_e4m3fnuz": 1, "fp8_e5m2": 1,
    "int8": 1, "w8a8": 1, "q8": 1, "q8_0": 32,
    "bf16": 1, "fp16": 1, "f16": 1,
    "fp32": 1, "f32": 1,
}
_MATRIX = ("simd_mat", "tensor_mma")
_HEAVY = 16


def _normalize_quant(quant: str) -> str:
    key = quant.lower()
    if key.startswith("gguf_") and key[5:] in _WEIGHT_BYTES:
        return key[5:]
    return key


def weight_bytes_per_element(quant: str) -> float:
    try:
        return _WEIGHT_BYTES[_normalize_quant(quant)]
    except KeyError:
        raise ValueError(f"unknown weight format {quant!r}") from None


def _quant_k_align(quant: str) -> int:
    return _QUANT_K_ALIGN.get(_normalize_quant(quant), 1)


def _gfx942_kernels():
    projections = ("dense_proj", "lm_head")
    # Unsplit SIMT GEMV supports dual/QKV and BM in {1,2,4,8}; native split-K M4
    # (q4_g64_gemv_m4_split) requires M=4, N<=4096, split_k in (2, 4).
    vec = KernelCapability("q4_g64_gemv_bf16", projections, "simt_vec", (1, 2, 4, 8), (8,), (64,),
                           (1,), k_align=64, supports_dual=True, supports_qkv=True)
    vec_split = KernelCapability("q4_g64_gemv_m4_split", projections, "simt_vec", (4,), (8,), (64,),
                                 (2, 4), k_align=64, supports_dual=False, supports_qkv=False,
                                 max_n=4096)
    mat = KernelCapability("q4_g64_mfma_gemm", projections, "tensor_mma", (16, 32, 64), (16, 32, 64, 128),
                           (64,), (1, 2, 4, 8), k_align=64, supports_dual=True, supports_qkv=True)
    direct = KernelCapability("moe_bf16_decode", ("moe_proj",), "simt_vec", (1,), (8,),
                              (64,), (1,), k_align=64, supports_dual=True)
    grouped = KernelCapability("moe_bf16_grouped", ("moe_proj",), "tensor_mma", (16, 32), (32, 64),
                               (64,), (1,), k_align=64, supports_dual=True)
    # transformer.hip SIMT attn_split_v2 implements 1/2/4 heads/CTA; MFMA supports 4/8 without coop reduce.
    attention = KernelCapability("gqa_decode_attn_bf16", ("gqa_decode",), "simt", (1, 2, 4),
                                 (16,), (16,), (1,), k_align=8, max_coop_grid=128)
    attention_mfma = KernelCapability("gqa_decode_mfma_bf16", ("gqa_decode",), "gqa_mma", (4, 8),
                                      (16,), (16,), (1,), k_align=8, max_coop_grid=0)
    return vec, vec_split, mat, direct, grouped, attention, attention_mfma


def _cuda_kernels(*, coop=0):
    projections = ("dense_proj", "lm_head")
    vec = KernelCapability("gemv", projections, "simt_vec", (1, 2, 4, 8), (8,), (64,),
                           (1, 2, 4, 8), k_align=64, supports_dual=True, supports_qkv=True)
    mat = KernelCapability("matmul", projections, "tensor_mma", (16, 32, 64), (16, 32, 64, 128),
                           (64,), (1, 2, 4, 8), k_align=16, supports_dual=True, supports_qkv=True)
    direct = KernelCapability("indexed_gemv", ("moe_proj",), "simt_vec", (1,), (8,),
                              (64,), (1,), k_align=16, supports_dual=True)
    grouped = KernelCapability("grouped_matmul", ("moe_proj",), "tensor_mma", (16, 32), (32, 64),
                               (64,), (1,), k_align=16, supports_dual=True)
    attention = KernelCapability("gqa_decode", ("gqa_decode",), "simt", (1, 2, 4, 8),
                                 (16,), (16,), (1,), k_align=8, max_coop_grid=coop)
    return vec, mat, direct, grouped, attention


def _metal4_kernels():
    projections = ("dense_proj", "lm_head")
    # Fast half4 M4 dot (_Q4_DOT_M4_H4) is not FP16-overflow-safe; full FP32-dot SIMT
    # (_Q4_DOT_M4 / _Q4_DOT_ROWS) is overflow-safe. _SIMD_TILE narrows activations to half4.
    vec_h4 = KernelCapability("hf_gemv_m4_h4", projections, "simt_vec", (4,), (8,), (64,),
                              (1,), n_align=4, k_align=64, supports_dual=True, supports_qkv=True,
                              overflow_safe_fp16=False, priority_bias_us=-0.2)
    vec_f32 = KernelCapability("hf_gemv_m4_f32", projections, "simt_vec", (1, 2, 4, 8), (8,), (64,),
                               (1,), n_align=4, k_align=64, supports_dual=True, supports_qkv=True,
                               overflow_safe_fp16=True)
    mat = KernelCapability("hf_simd_nax", projections, "simd_mat", (16, 32, 64), (16, 32, 64, 128),
                           (64, 128, 256, 512), (1, 2, 4, 8), k_align=64, supports_dual=True, supports_qkv=True,
                           barriers_per_k_group=1, overflow_safe_fp16=False)
    direct = KernelCapability("hf_moe_indexed_vec", ("moe_proj",), "simt_vec", (1,), (8,),
                              (64,), (1,), k_align=64, supports_dual=True, overflow_safe_fp16=True)
    grouped = KernelCapability("hf_moe_grouped_nax", ("moe_proj",), "simd_mat", (16, 32), (32, 64),
                               (64,), (1,), k_align=64, supports_dual=True,
                               barriers_per_k_group=1, overflow_safe_fp16=False)
    attention = KernelCapability("hf_gqa_decode", ("gqa_decode",), "simt", (1, 2, 4, 8),
                                 (16,), (16,), (1,), k_align=8)
    return vec_h4, vec_f32, mat, direct, grouped, attention


# Analytical presets. Issue costs refer to amortized graph replay, including
# the incremental cost of a second launch for partial-sum reduction.
def gfx942_caps() -> BackendCaps:
    return BackendCaps("gfx942", "mi300x_gfx942", 304, 4525., 130., 600., .12, .08,
                       256 << 20, 32 << 20, _gfx942_kernels(), True, 64, n_cache_domains=8)


def sm103a_mig_caps() -> BackendCaps:
    return BackendCaps("sm103a_mig", "b300_mig_1g.34gb", 18, 917., 32., 240., 1.8, 1.,
                       128 << 20, 16 << 20, _cuda_kernels(coop=128))


def sm89_caps() -> BackendCaps:
    return BackendCaps("sm89", "l4", 58, 300., 30., 108., 1.5, .8,
                       128 << 20, 48 << 20, _cuda_kernels())


def apple10_m5u_caps() -> BackendCaps:
    return BackendCaps("apple10_m5u", "m5_ultra", 80, 819., 32., 132., .5, .25,
                       256 << 20, 64 << 20, _metal4_kernels(), n_cache_domains=2)


def resolve_backend_caps(caps_or_name: BackendCaps | str) -> BackendCaps:
    if isinstance(caps_or_name, BackendCaps):
        return caps_or_name
    for factory in (gfx942_caps, sm103a_mig_caps, sm89_caps, apple10_m5u_caps):
        caps = factory()
        if caps_or_name in (caps.arch, caps.profile):
            return caps
    raise ValueError(f"unsupported backend {caps_or_name!r}")


def _eligible(q, cap, finite_certified):
    width = len(q.n_dims)
    total_n = sum(q.n_dims)
    k = q.head_dim if q.op == "gqa_decode" else q.k
    return (q.op in cap.op_kinds and (not cap.quants or q.quant in cap.quants)
            and (width == 1 or width == 0 and q.op == "gqa_decode"
                 or width == 2 and cap.supports_dual or width == 3 and cap.supports_qkv)
            and total_n % cap.n_align == 0 and k % cap.k_align == 0
            and (not cap.max_n or total_n <= cap.max_n)
            and (not cap.requires_finite_proof or finite_certified)
            and (not q.overflow_sensitive or cap.overflow_safe_fp16))


def _waves(ctas, cores):
    waves = ceil(ctas / cores)
    return waves, ctas / (waves * cores), ctas / (ctas + .35 * cores)


def _join_us(caps, workspace, elements, split):
    if split == 1:
        return 0.
    bw = caps.hbm_gbs
    if workspace <= caps.l2_bytes // 2:
        bw = min(4 * bw, max(2 * bw, 2000.))
    return (2 * workspace / (bw * 1e3) + caps.launch_us + caps.barrier_us
            + elements * (split - 1) / (caps.compute_tflops_simt * 1e6))


def _run_cost(caps, cap, grid, data_bytes, ops, k_groups):
    waves, eta_wave, eta_mem = _waves(prod(grid), caps.cores)
    memory = data_bytes / (caps.hbm_gbs * 1e3 * eta_mem)
    rate = caps.compute_tflops_mma if cap.engine_family in _MATRIX else caps.compute_tflops_simt
    compute = ops / (rate * 1e6 * eta_wave)
    barriers = cap.barriers_per_k_group * k_groups * .025 * waves
    prefetch = 0. if cap.has_k_prefetch else .12 * memory
    return caps.launch_us + max(memory, compute) + barriers + prefetch + cap.priority_bias_us


def _dense_runs(q, caps, cap):
    m, n, k = q.batch, sum(q.n_dims), q.k
    weights = n * k * weight_bytes_per_element(q.quant)
    q_align = _quant_k_align(q.quant)
    matrix = cap.engine_family in _MATRIX
    stream = cap.engine_family == "simt_vec" and m <= 4 and weights > caps.l2_bytes
    for bm, bn, bk, split in product(cap.bm_choices, cap.bn_choices, cap.bk_choices, cap.split_k_choices):
        k_unit = lcm(cap.k_align, q_align, bk if split > 1 else 1)
        if k % (k_unit * split) or (split > 1 and k < bk * split):
            continue
        workspace = 4 * m * n * split if split > 1 else 0
        if workspace > caps.max_workspace_bytes:
            continue
        mt, nt = ceil(m / bm), ceil(n / bn)
        grid = (nt, mt, split)
        padded_m = mt * bm if matrix else max(m, bm)
        traffic = weights + 2 * m * (k + n)
        if not matrix:
            # Independent vector tiles reread weights, at L2 bandwidth when
            # resident. Unused vector lanes reduce effective bandwidth.
            traffic += weights * (mt - 1) * (.25 if weights <= caps.l2_bytes else 1.)
            traffic *= max(1., bm / m)
        cost = _run_cost(caps, cap, grid, traffic, 2 * padded_m * nt * bn * k, ceil(k / (bk * split)))
        cost += _join_us(caps, workspace, m * n, split)
        swizzle = caps.supports_domain_swizzle and matrix and prod(grid) >= caps.cores
        yield BoundRun(cap.symbol, cap.engine_family, bm, bn, bk, split, 1, grid, workspace,
                       "stream_cs_nt" if stream else "default", swizzle, False,
                       cap.requires_finite_proof, cost)


def _kv_splits(caps, base, length):
    limit = min(64, max(1, length // 16))
    for split in range(1, limit + 1):
        if split & (split - 1):
            if caps.arch == "gfx942":
                continue
            # Either neighbor of an exact device wave is a candidate.
            remainder = base * split % caps.cores
            if min(remainder, caps.cores - remainder) >= base:
                continue
        yield split


def _attention_runs(q, caps, cap):
    ratio = q.num_heads // q.num_kv_heads
    h = max((h for h in (1, 2, 4, 8) if ratio % h == 0 and
             (not cap.bm_choices or h in cap.bm_choices)), default=0)
    if not h:
        return
    heads = q.batch * q.num_heads
    base = heads // h
    d = q.head_dim
    data = 4 * d * (q.batch * q.num_kv_heads * q.seq_len + heads)
    for split in _kv_splits(caps, base, q.seq_len):
        workspace = 4 * heads * split * (d + 4) if split > 1 else 0
        if workspace > caps.max_workspace_bytes:
            continue
        grid = (base, split, 1)
        coop = split > 1 and 0 < heads <= cap.max_coop_grid
        swizzle = caps.supports_domain_swizzle and split == 1 and base >= 2 * caps.cores
        cost = _run_cost(caps, cap, grid, data, 4 * heads * d * q.seq_len, 0)
        cost += _join_us(caps, workspace, heads * (d + 4), split) * (.5 if coop else 1.)
        yield BoundRun(cap.symbol, cap.engine_family, h, ceil(q.seq_len / split), d, 1, split,
                       grid, workspace, "default", swizzle, coop, cap.requires_finite_proof, cost)


def _routing(q):
    if q.expert_hist:
        return float(sum(c > 0 for c in q.expert_hist)), sum(q.expert_hist)
    return expected_active_experts(q.batch, q.num_experts, q.top_k), q.batch * q.top_k


def _heavy_partition(q, unique, routes):
    if q.expert_hist:
        counts = tuple(c for c in q.expert_hist if c >= _HEAVY)
        return len(counts), sum(counts), counts
    if q.batch < _HEAVY:
        return 0., 0., ()
    # Each expert is chosen at most once per token. Subtract the finite
    # light tail of the binomial to obtain both heavy count and volume.
    p = q.top_k / q.num_experts
    heavy, volume = unique, float(routes)
    for c in range(1, _HEAVY):
        count = q.num_experts * comb(q.batch, c) * p**c * (1 - p)**(q.batch - c)
        heavy -= count
        volume -= count * c
    return heavy, volume, ()


def _moe_runs(q, caps, cap, unique, routes, counts, *, worst_tiles_cap=None):
    n, k = sum(q.n_dims), q.k
    weight = n * k * weight_bytes_per_element(q.quant)
    matrix = cap.engine_family in _MATRIX
    data = unique * weight + 2 * routes * (n + k)
    if not matrix:
        hit = min(1., caps.l2_bytes / max(1., unique * weight))
        data += (routes - unique) * weight * (1 - hit)
    if 1 not in cap.split_k_choices:
        return
    for bm, bn, bk in product(cap.bm_choices, cap.bn_choices, cap.bk_choices):
        if matrix:
            if counts:
                expected_tiles = sum(ceil(c / bm) for c in counts if c > 0)
                launch_tiles = expected_tiles
            else:
                expected_tiles = unique * ceil(routes / max(unique, 1e-9) / bm)
                total_routes = q.batch * q.top_k
                bound = min(total_routes, q.num_experts + 1 + total_routes // bm)
                launch_tiles = bound if worst_tiles_cap is None else min(bound, worst_tiles_cap)
            rows = expected_tiles * bm
        else:
            expected_tiles = rows = routes
            launch_tiles = ceil(routes) if counts else (q.batch * q.top_k if worst_tiles_cap is None else worst_tiles_cap)
        n_tiles = ceil(n / bn)
        pricing_grid = (n_tiles, max(1, ceil(expected_tiles)), 1)
        launch_grid = (n_tiles, max(1, launch_tiles), 1)
        cost = _run_cost(caps, cap, pricing_grid, data, 2 * rows * n_tiles * bn * k, ceil(k / bk))
        yield BoundRun(cap.symbol, cap.engine_family, bm, bn, bk, 1, 1, launch_grid, 0,
                       "default", False, False, cap.requires_finite_proof, cost)


def _moe_plans(q, caps, kernels):
    unique, routes = _routing(q)
    mean = routes / max(unique, 1e-9)
    # Counts, offsets, order and aligned four-word tile descriptors.
    descriptors = min(routes, q.num_experts + 1 + routes // _HEAVY)
    words = sum((x + 3) & ~3 for x in (q.num_experts + 1, q.num_experts + 2, routes))
    workspace = 4 * (words + 4 + 4 * descriptors)
    sched = 2 * caps.launch_us + 1.5 * caps.barrier_us + workspace / (caps.hbm_gbs * 1e3)
    for cap in kernels:
        grouped = cap.engine_family in _MATRIX
        if grouped and workspace > caps.max_workspace_bytes:
            continue
        for run in _moe_runs(q, caps, cap, unique, routes, q.expert_hist):
            if grouped:
                yield RegimePlan("grouped_mma", 0, (run,), workspace, run.estimated_us + sched,
                                 unique, mean, "reuse weights within each expert group")
            else:
                yield RegimePlan("direct_indexed_simt", 0, (run,), 0, run.estimated_us,
                                 unique, mean, "index routes without building a schedule")

    if not caps.allow_hybrid_cut:
        return
    heavy, volume, counts = _heavy_partition(q, unique, routes)
    if (workspace > caps.max_workspace_bytes or volume < _HEAVY or volume >= routes
            or not 0 < heavy < unique):
        return
    light_counts = tuple(c for c in q.expert_hist if 0 < c < _HEAVY) if q.expert_hist else ()
    matrices = (run for cap in kernels if cap.engine_family in _MATRIX
                for run in _moe_runs(q, caps, cap, heavy, volume, counts))
    vectors = (run for cap in kernels if cap.engine_family == "simt_vec"
               for run in _moe_runs(q, caps, cap, unique - heavy, routes - volume, light_counts))
    for mat, vec in product(matrices, vectors):
        yield RegimePlan("hybrid_cut", _HEAVY, (mat, vec), workspace,
                         sched + mat.estimated_us + vec.estimated_us, unique, mean,
                         "group heavy experts and index light routes")


class BatchRegimeSolver:
    def __init__(self, caps: BackendCaps | str):
        self.caps = resolve_backend_caps(caps)

    def enumerate_plans(self, query: RegimeQuery, *, finite_certified: bool = True) -> Iterable[RegimePlan]:
        kernels = tuple(cap for cap in self.caps.kernels if _eligible(query, cap, finite_certified))
        if query.op == "moe_proj":
            yield from _moe_plans(query, self.caps, kernels)
            return
        runs = _attention_runs if query.op == "gqa_decode" else _dense_runs
        for cap in kernels:
            for run in runs(query, self.caps, cap):
                yield RegimePlan(query.op, 0, (run,), run.workspace_bytes, run.estimated_us,
                                 0., 0., f"{cap.symbol} on {self.caps.arch}")

    def solve(self, query: RegimeQuery, *, finite_certified: bool = True) -> RegimePlan:
        plans = self.enumerate_plans(query, finite_certified=finite_certified)
        # Only serialize candidates tied on price and peak storage.
        best, ties = None, []
        for plan in plans:
            key = round(plan.estimated_us, 9), plan.peak_workspace_bytes
            if best is None or key < best:
                best, ties = key, [plan]
            elif key == best:
                ties.append(plan)
        if not ties:
            raise MissingRegimeError(f"{self.caps.arch}: no legal {query.op} at batch={query.batch} "
                                     f"for {query.n_dims}, K={query.k}, {query.quant}")
        return ties[0] if len(ties) == 1 else min(ties, key=lambda p: digest_json(asdict(p)))


def _operation_roof(q, caps):
    """Compulsory traffic and useful work, independent of candidate selection."""
    if q.op == "gqa_decode":
        data = 4 * q.head_dim * (q.num_kv_heads * q.seq_len + q.num_heads)
        ops = 4 * q.num_heads * q.head_dim * q.seq_len
        return RooflineParams(caps.hbm_gbs, caps.compute_tflops_simt, bytes_per_token=data,
                              flops_per_token=ops, overhead_ms=caps.launch_us / 1e3)
    n = sum(q.n_dims)
    weights = n * q.k * weight_bytes_per_element(q.quant)
    moe = q.op == "moe_proj"
    routes = _routing(q)[1] / q.batch if moe else 1
    return RooflineParams(caps.hbm_gbs, caps.compute_tflops_mma, 0 if moe else weights,
                          2 * routes * (n + q.k), 2 * routes * n * q.k, caps.launch_us / 1e3,
                          num_experts=q.num_experts, top_k=q.top_k,
                          routing_mode="static_balanced" if moe else "dense",
                          expert_ffn_bytes=weights if moe else 0)


def solve_batch_curve(queries_by_batch: Mapping[int, RegimeQuery] | Iterable[RegimeQuery],
                      caps: BackendCaps | str, roofline: RooflineParams | None = None, *,
                      strict=False, finite_certified=True, kink_threshold=1.0) -> BatchCurveResult:
    """Independently minimize each batch, then diagnose the resulting sweep."""
    solver = BatchRegimeSolver(caps)
    if isinstance(queries_by_batch, Mapping):
        if any(b != q.batch for b, q in queries_by_batch.items()):
            raise ValueError("batch key does not match query")
        queries_by_batch = queries_by_batch.values()
    plans, points = [], []
    for q in sorted(queries_by_batch, key=lambda q: q.batch):
        plan = solver.solve(q, finite_certified=finite_certified)
        plans.append((q.batch, plan))
        model = roofline or _operation_roof(q, solver.caps)
        observed = plan.expected_unique_experts if q.expert_hist else None
        traffic = model.traffic_bytes(q.batch, observed_active_experts=observed)
        ms = plan.estimated_us / 1e3
        explicit = None if roofline else model.smooth_latency_ms(q.batch, observed_active_experts=observed)
        points.append(ParetoPoint(q.batch, ms, (traffic or 1.) / (ms * 1e6),
                                  model.flops_per_token, explicit, q.op, observed,
                                  traffic_bytes=traffic))
    report = detect_pareto_kinks(points, roofline=roofline, policy="traffic_chord",
                                 threshold=kink_threshold)
    if strict and report.flagged_batches:
        details = ", ".join(f"batch={f.batch} {f.reason} score={f.score:.3f}"
                            for f in report.findings if f.flagged)
        raise MissingRegimeError(f"{solver.caps.arch} {report.label}: {details}")
    return BatchCurveResult(tuple(plans), tuple(points), report, not report.flagged_batches)
