"""Host proofs and immutable launch bindings for packed projections and decode."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import ceil
from numbers import Integral
import os

import numpy as np

from selkie.representation_contracts import (
    CachePolicy, Q4LaunchV1, digest_json, moe_group_workspace_bytes,
)
from .launch_geometry import (
    SUBBYTE_FINITE_ENDPOINT_LIMIT, ChipletTopology, FusionDecisionV1, LaunchGeometryV1,
    SubbyteDequantContractV1, validate_launch_geometry,
)

MI300X_CHIPLET_TOPOLOGY = ChipletTopology(
    n_cache_domains=8, domain_l2_bytes=4 << 20, slc_bytes=256 << 20,
    wg_dispatch_chunk=1, supports_domain_swizzle=True,
)


def resolve_cu_count(driver=None, *, fallback=304) -> int:
    try:
        count = driver.info()["multiProcessorCount"]
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, OSError):
        return fallback
    return int(count) if isinstance(count, Integral) and not isinstance(count, bool) and count > 0 else fallback


@dataclass(frozen=True, slots=True)
class Q4FiniteCertificate:
    certified: bool
    quant_codec: str
    group_count: int
    max_endpoint_magnitude: float
    worst_bias_f16: float
    worst_scale_f16: float
    endpoint_limit: float
    metadata_digest: str
    contract: SubbyteDequantContractV1 | None
    reason: str = ""


def _certify(chunks, q_max, limit, quant_codec, arch, strict):
    if q_max != 15 or not 0 < limit <= SUBBYTE_FINITE_ENDPOINT_LIMIT:
        raise ValueError("invalid Q4 range or endpoint limit")
    digest = sha256()
    count, peak, bias, scale = 0, -1., 0., 0.
    for scales, biases in chunks:
        # Canonical little-endian pairs make the proof independent of chunking,
        # strides and whether the caller supplied separate arrays.
        pairs = np.column_stack((scales, biases)).astype("<f8", copy=False)
        digest.update(pairs.tobytes())
        count += len(pairs)
        s, b = pairs.T
        with np.errstate(invalid="ignore", over="ignore"):
            magnitude = np.maximum(np.abs(b), np.abs(b + q_max * s))
        magnitude[~np.isfinite(magnitude)] = np.inf
        if not magnitude.size:
            continue
        i = magnitude.argmax()
        if magnitude[i] > peak:
            peak, bias, scale = float(magnitude[i]), float(b[i]), float(s[i])
    reason = ""
    if not count:
        reason, peak = "empty metadata", 0.
    elif not np.isfinite(peak):
        reason = "non-finite Q4 metadata"
    elif peak > limit:
        reason = "Q4 endpoint exceeds limit"
    if reason and strict:
        raise ValueError(reason)
    key = digest.hexdigest()
    contract = None if reason else SubbyteDequantContractV1(
        quant_codec=quant_codec, q_max=q_max, bias_f16=bias, scale_f16=scale,
        endpoint_limit=float(limit), extraction_kind="native_cvt", admit_branchless_finite=True,
        provenance_digest=key, arch=arch)
    return Q4FiniteCertificate(not reason, quant_codec, count, peak, bias, scale,
                               float(limit), key, contract, reason)


def verify_q4_finite_endpoints(scales, biases=None, *, q_max=15, limit=SUBBYTE_FINITE_ENDPOINT_LIMIT,
                               quant_codec="q4_g64", arch="gfx942", strict=False,
                               round_fp16: bool | None = None) -> Q4FiniteCertificate:
    """Check both affine endpoints, matching FP16 device metadata for q4_g64."""
    if biases is None:
        pairs = np.asarray(scales)
        if pairs.shape[-1:] != (2,):
            raise ValueError("expected interleaved scale and bias pairs")
        scales, biases = pairs[..., 0], pairs[..., 1]
    s, b = np.broadcast_arrays(scales, biases)
    if round_fp16 is None:
        round_fp16 = quant_codec == "q4_g64"
    if round_fp16:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            s = np.asarray(s, dtype=np.float16)
            b = np.asarray(b, dtype=np.float16)
    return _certify([(s.ravel(), b.ravel())], q_max, limit, quant_codec, arch, strict)


def verify_bf16_pack_finite_endpoints(bf16_u16, *, group_size=64, q_max=15,
                                      limit=SUBBYTE_FINITE_ENDPOINT_LIMIT,
                                      quant_codec="q4_g64", arch="gfx942") -> Q4FiniteCertificate:
    """Mirror the FP32 min/max and FP16 rounding of the packer in bounded host space."""
    raw = np.asarray(bf16_u16)
    if raw.dtype != np.uint16 or group_size < 1 or raw.size % group_size:
        raise ValueError("expected complete BF16 uint16 groups")
    groups = raw.reshape(-1, group_size)

    def chunks():
        for first in range(0, len(groups), 65536):
            words = groups[first:first + 65536].astype(np.uint32)
            words <<= 16
            values = words.view(np.float32)
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                low, high = values.min(axis=1), values.max(axis=1)
                scale = ((high - low) / np.float32(q_max)).astype(np.float16)
                scale[(high > low) & (scale == 0)] = 2.**-24
                yield scale, low.astype(np.float16)

    return _certify(chunks(), q_max, limit, quant_codec, arch, False)


@dataclass(frozen=True, slots=True)
class W71BindingConfig:
    enabled: bool = True
    use_finite_dequant: bool = True
    use_unified_split_k: bool = True
    use_b16_v2h4_s8: bool = True
    use_b64_cta_xcd: bool = True
    use_b1_fast_attn_reduce: bool = True
    use_mfma_flash_decode: bool = False
    use_fused_moe_router: bool = False
    use_b1_b4_stream_nt: bool = False
    arch: str = "gfx942"
    topology: ChipletTopology = MI300X_CHIPLET_TOPOLOGY
    max_coop_grid: int = 128


@dataclass(frozen=True, slots=True)
class BoundQ4Projection:
    op: str
    q4_launch: Q4LaunchV1
    geometry: LaunchGeometryV1
    dispatch_kernel: str
    dispatch_flags: frozenset[str]
    workspace_bytes: int

    @property
    def finite_dequant_active(self) -> bool:
        return "mat_bf16_finite" in self.dispatch_flags


@dataclass(frozen=True, slots=True)
class BoundMoERegion(BoundQ4Projection):
    group_build_kernel: str
    router_kernel: str
    fusion: FusionDecisionV1


@dataclass(frozen=True, slots=True)
class BoundFlashDecode:
    op: str
    geometry: LaunchGeometryV1
    gqa_heads: int
    attn_kernel: str
    reduce_kernel: str
    workspace_bytes: int
    dispatch_kernel: str
    dispatch_flags: int

    @property
    def split_kv(self) -> int:
        return self.geometry.split_kv


def _geometry(op, config, batch, cu_count, grid, swizzle, provenance_digest, *,
              dispatch_tag=None, **fields):
    if cu_count < 1 or grid < 1:
        raise ValueError("expected positive grid and CU count")
    # One workgroup per CU in the absence of specialization occupancy evidence.
    waves = ceil(grid / cu_count)
    topo = config.topology
    if provenance_digest is None:
        key = digest_json((op, config.arch, topo.to_dict(), batch, cu_count, grid,
                           swizzle, dispatch_tag, fields))
    elif dispatch_tag is not None:
        key = digest_json((provenance_digest, dispatch_tag))
    else:
        key = provenance_digest
    geom = LaunchGeometryV1(
        batch=batch, arch=config.arch, waves=waves, cu_fill_fraction=grid / (waves * cu_count),
        domain_swizzle=swizzle, swizzle_group=topo.n_cache_domains if swizzle else 1,
        provenance_digest=key, **fields)
    validate_launch_geometry(geom, topology=topo)
    return geom


def _solve(op, launch, config, cu_count, fallback, **attention):
    # Stripped deployments have only the wire contracts and local selector.
    try:
        from .hw_solver import solve_launch_geometry_v1
        geom = solve_launch_geometry_v1(op=op, q4_launch=launch, cu_count=cu_count,
                                        fallback=fallback, **attention)
    except ModuleNotFoundError as exc:
        if exc.name not in ("selkie.lower.hw_solver", "selkie.lower.w71a_solver",
                            "selkie.lower.batch_regime_solver"):
            raise
        return fallback
    validate_launch_geometry(geom, topology=config.topology)
    if (geom.finite_certified != fallback.finite_certified or geom.batch != fallback.batch
            or geom.arch != config.arch or geom.atom_kind != fallback.atom_kind
            or geom.cache_policy != fallback.cache_policy or geom.domain_swizzle != fallback.domain_swizzle
            or geom.split_kv != fallback.split_kv or geom.bm != fallback.bm):
        raise ValueError("solver geometry changed dispatch constraints")
    return geom


def _dispatch(launch, config, certified, capabilities):
    kernel = launch.kernel_key
    if config.enabled and config.use_finite_dequant and certified:
        flags = frozenset({"mat_bf16_finite"})
        if "_mfma_" in kernel:
            specialized = kernel.replace("_mfma_", "_mfma_finite_")
            if specialized in capabilities:
                return specialized, flags
        if kernel == "moe_bf16_grouped" and kernel + "_finite" in capabilities:
            return kernel + "_finite", flags
    return kernel, frozenset()


def bind_dense_q4_launch(op: str, q4_launch: Q4LaunchV1, *, batch: int, cu_count: int,
                         finite_certified=False, config: W71BindingConfig | None = None,
                         capabilities=frozenset(), provenance_digest=None,
                         extra_n: int = 0, variant: int = 2) -> BoundQ4Projection:
    cfg = config or W71BindingConfig()
    q = q4_launch
    if q.workspace_bytes != (4 * q.m * q.n * q.split_k if q.split_k > 1 else 0):
        raise ValueError("inconsistent projection workspace")
    if type(extra_n) is not int or extra_n < 0:
        raise ValueError("expected non-negative extra_n")
    mfma = "mfma" in q.kernel_key
    total_n = q.n + extra_n
    if mfma:
        grid = ceil(q.m / q.bm) * ceil(total_n / q.bn) * q.split_k
    else:
        cols_per_cta = q.bn * 4
        if variant == 2 and q.m == 1 and q.kernel_key.startswith("q4_g64_gemv_"):
            one_col = (q.kernel_key.endswith("_bf16") and q.n <= 4096 and q.n % 4 == 0
                       and q.k >= 4096 and os.getenv("GFX942_Q4_M1_1COL", "").startswith("1"))
            if not one_col and not q.kernel_key.endswith("_qkv"):
                cols_per_cta = 8
        if variant == 2 and q.m == 4 and os.getenv("GFX942_Q4_M4_MODE") == "w32":
            cols_per_cta = 8
        grid = ceil(q.m / q.bm) * ceil(total_n / cols_per_cta) * q.split_k
    reuse = min(q.m, q.bm) if mfma else 1
    kernel, flags = _dispatch(q, cfg, finite_certified, capabilities)
    streamable = batch in (1, 4) and reuse == 1
    # HIP explicit *_stream symbols enforce d[0] == 1; B=4 uses the M4 streaming load policy.
    if cfg.enabled and cfg.use_b1_b4_stream_nt and batch == 1 and reuse == 1 and kernel + "_stream" in capabilities:
        kernel += "_stream"
    stream = (streamable and variant == 2 and kernel.startswith("q4_g64_gemv_") and (
        kernel.endswith("_stream")
        or batch == 4 and os.getenv("GFX942_Q4_M4_STREAM") != "0"
        or batch == 1 and os.getenv("GFX942_Q4_B1_STREAM") == "1"))
    dispatch_tag = (kernel, sorted(flags)) if (kernel != q.kernel_key or flags) else None
    geom = _geometry(
        op, cfg, batch, cu_count, grid, mfma and cfg.topology.supports_domain_swizzle,
        provenance_digest, dispatch_tag=dispatch_tag, op_kind="dense_gemm",
        q4_launch_key=q.cache_key(), bm=q.bm, bn=q.bn, bk=q.bk, split_k=q.split_k,
        split_kv=1, r_intra=reuse,
        cache_policy=CachePolicy.STREAM_CS_NT if stream else CachePolicy.DEFAULT,
        finite_certified=finite_certified, atom_kind="mfma_16x16x16" if mfma else "gemv")
    if cfg.enabled:
        extra = {"extra_n": extra_n} if extra_n else {}
        geom = _solve(op, q, cfg, cu_count, geom, **extra)
    geom.validate_q4_launch_match(q)
    return BoundQ4Projection(op, q, geom, kernel, flags, q.workspace_bytes)


def bind_moe_grouped_launch(op: str, q4_launch: Q4LaunchV1, *, batch: int, experts: int,
                            top: int, d_model: int, f_dim: int, cu_count: int,
                            finite_certified=False, config: W71BindingConfig | None = None,
                            capabilities=frozenset(), provenance_digest=None) -> BoundMoERegion:
    cfg = config or W71BindingConfig()
    q, routes = q4_launch, batch * top
    if (q.expert_count != experts or q.m != routes or not 1 <= top <= experts
            or (q.n, q.k) not in ((d_model, f_dim), (f_dim, d_model))):
        raise ValueError("inconsistent expert projection")
    workspace = moe_group_workspace_bytes(routes, experts) if q.grouped else 0
    if workspace != q.workspace_bytes:
        raise ValueError("inconsistent expert workspace")
    # HIP launch_experts_grouped executes MFMA for m >= 16 and experts_grouped_vec below 16,
    # while moe_group_build binds unconditionally whenever q.grouped is True.
    mfma = q.grouped and batch >= 16
    # Captured grouped grids include the bounded tail of inactive descriptors.
    grid = (min(routes, experts + 1 + routes // 16) * ceil(q.n / q.bn)
            if q.grouped else routes * ceil(q.n / 8))
    parallel = q.grouped and "moe_group_build_warp_lds" in capabilities
    fused = (cfg.enabled and cfg.use_fused_moe_router and batch <= 65535
             and "moe_router_topk_fused" in capabilities)
    group_build_kernel = ("moe_group_build_warp_lds" if parallel else
                          "moe_group_build" if q.grouped else "none")
    router_kernel = "moe_router_topk_fused" if fused else "moe_router_topk"
    kernel, flags = _dispatch(q, cfg, finite_certified, capabilities)
    specialized = (kernel != q.kernel_key or bool(flags) or parallel or fused)
    dispatch_tag = (kernel, sorted(flags), group_build_kernel, router_kernel) if specialized else None
    geom = _geometry(
        op, cfg, batch, cu_count, grid, False, provenance_digest, dispatch_tag=dispatch_tag,
        op_kind="moe_grouped_gemm", q4_launch_key=q.cache_key(), bm=q.bm, bn=q.bn, bk=q.bk,
        split_k=q.split_k, split_kv=1, cache_policy=CachePolicy.DEFAULT,
        finite_certified=finite_certified, atom_kind="mfma_16x16x16" if mfma else "gemv",
        r_intra=q.bm if mfma else 1)
    if cfg.enabled:
        geom = _solve(op, q, cfg, cu_count, geom, is_moe=True)
    geom.validate_q4_launch_match(q)
    # Only scores + select collapse into one launch. Group building stays separate.
    costs = dict(fusion_id=op + ".router_topk", order_policy="EXACT",
                 alpha_drain=1.727 if batch >= 64 else 1.653,
                 intermediate_bytes=8 * batch * experts if fused else 0,
                 dram_bw_gbs=4524.866499920121, reg_pressure_cost_us=0.,
                 provenance_digest=geom.provenance_digest)
    try:
        from .w71a_fusion import FusionCandidateSpec, price_fusion_candidate
    except ModuleNotFoundError as exc:
        if exc.name != "selkie.lower.w71a_fusion":
            raise
        fusion = FusionDecisionV1(**costs, serial_drain_us=1.0005 if fused else 0.)
    else:
        spec = FusionCandidateSpec(**costs, launches_removed=int(fused), serial_drain_us=1.0005)
        fusion = price_fusion_candidate(spec, strict=True).decision
    return BoundMoERegion(op, q, geom, kernel, flags, workspace,
                          group_build_kernel, router_kernel, fusion)


def bind_flash_decode_launch(op: str, *, batch: int, heads: int, kv_heads: int, head_dim: int,
                             prefix: int, capacity: int, experts: int, cu_count: int, variant=2,
                             default_splits: int, default_gqa_heads: int,
                             config: W71BindingConfig | None = None, capabilities=frozenset(),
                             provenance_digest=None) -> BoundFlashDecode:
    cfg = config or W71BindingConfig()
    if (min(batch, heads, kv_heads, head_dim, prefix, default_splits, default_gqa_heads) < 1
            or heads % kv_heads or capacity < prefix):
        raise ValueError("invalid decode dimensions")
    active = cfg.enabled and variant == 2
    gqa, splits = default_gqa_heads, default_splits
    has_w71b_attn = "gqa_decode_attn_w71b_bf16" in capabilities
    total_heads = batch * heads
    v2h4 = (active and splits > 1 and cfg.max_coop_grid < total_heads < 1536
            and cfg.use_b16_v2h4_s8 and (heads // kv_heads) % 4 == 0
            and ("gqa_v2h4_s8" in capabilities or has_w71b_attn))
    if v2h4:
        gqa, splits = 4, 8
    if cfg.arch == "gfx942" and splits & (splits - 1):
        splits = 1 << (splits - 1).bit_length()
    large = active and total_heads >= 1536 and splits == 1
    has_cta_xcd = "gqa_cta_xcd" in capabilities or has_w71b_attn
    swizzle = (large and experts > 0 and cfg.use_b64_cta_xcd
               and cfg.topology.supports_domain_swizzle and has_cta_xcd)
    mfma = (large and cfg.use_mfma_flash_decode and (heads // kv_heads) % 4 == 0
            and ("gqa_decode_mfma_bf16" in capabilities or has_w71b_attn))
    kernel = "gqa_decode_attn_bf16"
    if mfma:
        kernel = "gqa_decode_mfma_bf16"
        gqa = 8 if (heads // kv_heads) % 8 == 0 else 4
    elif swizzle and "gqa_cta_xcd" in capabilities:
        kernel = "gqa_decode_attn_cta_xcd_bf16"
    fast = (active and splits > 1 and total_heads <= cfg.max_coop_grid and cfg.use_b1_fast_attn_reduce
            and ("attn_reduce_fast" in capabilities or has_w71b_attn))
    # W71bAttnFlags uses one parent launch for all producer/reducer pairs.
    combined = has_w71b_attn and (fast or v2h4 or mfma or swizzle)
    dispatch = "gqa_decode_attn_w71b_bf16" if combined else kernel
    flags = (int(mfma) | (int(swizzle) << 1) | (int(v2h4) << 2)) if combined else 0
    grid = batch * kv_heads * ceil((heads // kv_heads) / gqa) * splits
    if provenance_digest is None:
        provenance_digest = digest_json((op, batch, heads, kv_heads, head_dim, prefix, capacity,
                                         variant, gqa, splits, dispatch, flags, fast, cu_count, cfg.topology.to_dict()))
    geom = _geometry(
        op, cfg, batch, cu_count, grid, swizzle, provenance_digest, op_kind="flash_decode",
        bm=gqa, bn=ceil(capacity / splits), bk=head_dim, split_k=1, split_kv=splits,
        cache_policy=CachePolicy.DEFAULT, finite_certified=False, r_intra=gqa,
        atom_kind="mfma_16x16x16" if mfma else "simt")
    if active:
        geom = _solve(op, None, cfg, cu_count, geom, heads=heads, kv_heads=kv_heads,
                      prefix=prefix, is_moe=bool(experts))
    reducer = "none" if splits == 1 else "attn_reduce_coop" if combined else "attn_reduce"
    return BoundFlashDecode(op, geom, gqa, kernel, reducer,
                            4 * batch * heads * splits * (head_dim + 4) if splits > 1 else 0,
                            dispatch, flags)


@dataclass(frozen=True, slots=True)
class Q4ResourceQuerySpec:
    op: str
    variant: int
    dims: tuple[int, ...]
    interleaved: bool
    null_ptr_mask: int
    specialization_id: str


def normalize_q4_resource_query(op: str, variant: int, dims, *, interleaved=None,
                                null_ptr_mask=None, m4_mode="2col") -> Q4ResourceQuerySpec:
    """Encode nullable metadata offsets without changing dispatch index word 15."""
    if len(dims) > 16 or variant not in (0, 1, 2):
        raise ValueError("invalid query ABI")
    words = list(dims) + [0] * (16 - len(dims))
    m, n, k, mode = words[:4]
    base = op.replace("_mfma_finite_", "_mfma_").removesuffix("_finite").removesuffix("_stream")
    dual = base in ("q4_g64_gemv_dual", "q4_g64_mfma_dual")
    vec = dual or base in ("q4_g64_gemv_bf16", "q4_g64_gemv_m4_split", "q4_g64_2col")
    mat = base in ("q4_g64_mfma_gemm", "q4_g64_mfma_split")
    offsets = (1 << 3) | ((1 << 6) if dual else 0)
    if null_ptr_mask is None:
        null_ptr_mask = words[14] or None
    if interleaved is None:
        interleaved = (bool(null_ptr_mask & 8) if null_ptr_mask is not None
                       else (vec and variant == 2 and mode == 1) or (mat and mode == 2))
    mask = (offsets if interleaved else 0) if null_ptr_mask is None else null_ptr_mask
    if (type(mask) is not int or not 0 <= mask < 1 << 16 or
            (vec or mat) and mask & offsets != (offsets if interleaved else 0)
            or mat and interleaved != (mode == 2)):
        raise ValueError("invalid query pointer mask")
    words[14] = mask
    layout = "interleaved" if interleaved else "noninterleaved"
    spec = op
    if vec and "mfma" not in op:
        spec = f"q4_g64_gemv_m{m}_{layout}"
        if interleaved and variant == 2 and m == 4:
            cols = 4 if not dual and k >= 8192 and n % 4 == 0 else 2 if n % 2 == 0 else 1
            spec += "_" + (f"{cols}col" if m4_mode == "2col" else m4_mode)
        if dual:
            spec += "_dual"
        if op.endswith("_split"):
            spec += f"_s{words[6]}"
    elif mat or dual:
        spec = f"{op}_{layout}"
    return Q4ResourceQuerySpec(op, variant, tuple(words), interleaved, mask, spec)
