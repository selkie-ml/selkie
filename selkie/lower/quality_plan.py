"""Plan authenticated Tier-0 transforms, optional post-transform allocation and R1."""
from dataclasses import asdict, dataclass, field, fields, replace
from hashlib import sha256
import json
from math import frexp, isfinite

import numpy as np

from ..codegen.common import EmittedKernel
from ..codegen.quality_emit import emit_quality_epilogues
from ..contracts import require
from ..core_ir.ir import CoreGraph
from ..core_ir.quality_epilogue import (
    MAX_RES_FP32_CHUNK, MAX_RES_FP32_SCRATCH_BYTES, PrecisionContract, QualityEpilogueReport,
    R1TopKEpilogueSpec, attach_quality_epilogue, verify_quality_epilogue,
)
from ..quality_uplift import (
    EpilogueAttrs, TransformManifest, epilogue_attrs_from_manifest, validate_quality_policy,
)
from ..quality_uplift_budget import (
    AllocationPlan, PostTier0Profile, SupernodeTable, Tier0TransformState,
    _rational, _validate_table_integrity, solve_min_cost, solve_min_distortion, verify_allocation_plan,
)

# Use the Core IR limits for both planning and verification (2048 rows, 32 MiB).
DEFAULT_RES_FP32_CHUNK = MAX_RES_FP32_CHUNK
R1_TOPK_DEFAULT_K = 8
# Measured Q8_G64 reference at K=8, D=4096, including two scale bytes per group.
R1_TOPK_REF_LATENCY_US = 12.3
R1_TOPK_REF_READ_BYTES = 33792  # 8 * (4096 + 64 * 2)

# Planning assumptions, in microseconds. Serialize 64-lane register operations
# at four cycles per operation on a nominal 1 GHz clock, with no overlap credit.
# Dyadic scaling shifts Q and K once each. Each FWHT stage exchanges lanes
# and adds/subtracts, with pre-scaling on alternate stages of both Q and K.
_REGISTER_OP_US = 0.004
_DYADIC_US_PER_64 = 2 * _REGISTER_OP_US
_FWHT_US_PER_64 = 2 * (6 * 2 + 3) * _REGISTER_OP_US


@dataclass(frozen=True, slots=True)
class QualityEpilogueCost:
    """Per-call workspace and latency. Resident R1 weights are reported separately."""
    res_fp32_scratch_bytes: int
    r1_topk_read_bytes: int
    r1_topk_latency_us: float
    kv_epilogue_latency_us: float
    q_rope_mul_s: bool
    k_pack_op: str
    flash_attn_vgpr_delta: int
    total_extra_bytes: int
    total_extra_us: float
    r1_extra_resident_bytes: int = 0


@dataclass(frozen=True, slots=True)
class Tier0QualityPlan:
    manifest: TransformManifest
    tier0_state: Tier0TransformState
    attrs: EpilogueAttrs
    precision: PrecisionContract
    r1_topk: R1TopKEpilogueSpec | None
    cost: QualityEpilogueCost
    allocation_plan: AllocationPlan | None
    verified_table_digest: bytes | None
    head_q4_active: bool
    r1_auto_selected: bool
    head_dim: int
    rotary_dim: int
    layout: str
    kv_heads: int
    kv_rows: int
    vocab_size: int
    a8_all_rfwht128: bool
    kv_cache_mode: str
    r1_extra_resident_bytes: int
    # Keep the original inputs across dataclasses.replace, even where two
    # geometries have the same cost (e.g. NeoX and interleaved layouts).
    _input_digest: bytes = field(repr=False)

    def _digest_inputs(self):
        inputs = (self.tier0_state.transform_digest.hex(), self.precision.hidden_dim,
                  self.head_dim, self.rotary_dim, self.layout, self.kv_heads, self.kv_rows,
                  self.vocab_size, self.a8_all_rfwht128, self.kv_cache_mode, self.head_q4_active,
                  self.r1_auto_selected, self.r1_extra_resident_bytes,
                  asdict(self.r1_topk) if self.r1_topk is not None else None,
                  self.allocation_plan.plan_digest.hex() if self.allocation_plan is not None else None)
        return sha256(json.dumps(inputs, sort_keys=True, allow_nan=False).encode()).digest()


def r1_resident_bytes(r1_topk: R1TopKEpilogueSpec | None) -> int:
    """Exact HBM resident bytes for a separate Q8_G64 table (641,777,664 B at V=151936, D=4096, G=64)."""
    if r1_topk is None or not r1_topk.enabled:
        return 0
    return r1_topk.separate_q8_resident_bytes


def estimate_quality_epilogue_cost(
    attrs: EpilogueAttrs, *, hidden_dim: int = 4096, r1_topk: R1TopKEpilogueSpec | None = None,
    kv_rows: int = 1, kv_heads: int = 8, head_dim: int = 128,
    r1_extra_resident_bytes: int | None = None,
    r1_rows: int = 1,
) -> QualityEpilogueCost:
    """Price the specified R1 and KV rows outside FlashAttention.

    Plans store one token's R1 cost. The SKU planner scales it by active rows.
    Separate Q8_G64 resident bytes default to V * (D + (D // G) * 2)
    (641,777,664 B at V=151,936, D=4096, G=64) when r1_topk is enabled.
    Only R1 has a measured latency, extrapolated in proportion to bytes read.
    """
    precision = PrecisionContract(hidden_dim=hidden_dim)
    require(precision.flash_attn_vgpr_delta == 0, "expected zero FlashAttention VGPR delta")
    require(1 <= attrs.res_fp32_chunk <= MAX_RES_FP32_CHUNK, "invalid res_fp32_chunk")
    scratch = precision.scratch_bytes(attrs.res_fp32_chunk)
    require(scratch <= MAX_RES_FP32_SCRATCH_BYTES, "FP32 residual scratch exceeds 32 MiB")
    require(all(type(n) is int and n > 0 for n in (kv_rows, kv_heads, head_dim, r1_rows)),
            "expected positive integer KV dimensions and r1_rows")
    if r1_extra_resident_bytes is None:
        r1_extra_resident_bytes = r1_resident_bytes(r1_topk)
    require(type(r1_extra_resident_bytes) is int and r1_extra_resident_bytes >= 0,
            "invalid R1 resident bytes")
    if r1_topk is not None and r1_topk.enabled:
        require(r1_topk.hidden_dim == hidden_dim, "R1_topK hidden_dim mismatch")
    read = r1_rows * r1_topk.topk_read_bytes if r1_topk is not None else 0
    r1_us = R1_TOPK_REF_LATENCY_US * (read / R1_TOPK_REF_READ_BYTES)
    kv_us = 0.0
    if attrs.k_pack_op == "fwht_b64":
        require(head_dim % 64 == 0, "fwht_b64 requires head_dim divisible by 64")
        kv_us = kv_rows * kv_heads * (head_dim // 64) * _FWHT_US_PER_64
    elif attrs.k_pack_op == "paired_dyadic_div":
        require(head_dim % 2 == 0, "paired RoPE requires even head_dim")
        kv_us = kv_rows * kv_heads * ((head_dim + 63) // 64) * _DYADIC_US_PER_64
    require(isfinite(kv_us + r1_us), "invalid quality epilogue latency")
    return QualityEpilogueCost(
        res_fp32_scratch_bytes=scratch, r1_topk_read_bytes=read, r1_topk_latency_us=r1_us,
        kv_epilogue_latency_us=kv_us, q_rope_mul_s=attrs.q_rope_mul_s, k_pack_op=attrs.k_pack_op,
        flash_attn_vgpr_delta=precision.flash_attn_vgpr_delta, total_extra_bytes=scratch + read,
        total_extra_us=kv_us + r1_us, r1_extra_resident_bytes=r1_extra_resident_bytes,
    )


def tier0_state_from_manifest(manifest: TransformManifest, *, kv_cache_mode: str = "kv_int4",
                              l_user: int = 0) -> Tier0TransformState:
    """Bind the offline profile to the full manifest, including the scale tensors."""
    paired = manifest.kv_mode == "paired_smooth"
    exponents = []
    if paired:
        for scale in np.unique(manifest.kv_s_paired):
            mantissa, power = frexp(float(scale))
            require(mantissa == 0.5 and -4 <= power - 1 <= 4,
                    "expected exact dyadic KV scales with exponents in [-4, 4]")
            exponents.append(power - 1)
    return Tier0TransformState(
        transform_digest=bytes.fromhex(manifest.content_sha256), smoothquant_clipped=True,
        gamma_dtype="fp32", lsq_sym_scale_applied=manifest.lsq_enabled, kv_cache_mode=kv_cache_mode,
        kv_transform="paired_dyadic_smooth" if paired else "kv_fwht_b64",
        kv_scales_paired_dyadic=paired, kv_scales_log2=tuple(exponents), fwht_block_size=64,
        L_user=l_user,
    )


def build_default_transform_manifest(
    *, bundle_sha256: str, cal_sha256: str, spec_sha256: str, smooth_s=None, gamma_fp32=None,
    kv_s_paired=None, res_fp32_chunk: int = DEFAULT_RES_FP32_CHUNK, quant_regime: str = "W4A16",
    lsq_enabled: bool = True,
) -> TransformManifest:
    """Use paired smoothing when calibrated and 64-wide FWHT otherwise."""
    return TransformManifest(
        bundle_sha256=bundle_sha256, cal_sha256=cal_sha256, spec_sha256=spec_sha256,
        smooth_s=smooth_s, gamma_fp32=gamma_fp32, kv_s_paired=kv_s_paired,
        kv_mode="paired_smooth" if kv_s_paired is not None else "fwht_b64",
        res_fp32_chunk=res_fp32_chunk, fp32_master_residual=True,
        quant_regime=quant_regime, lsq_enabled=lsq_enabled,
    )


def maybe_select_r1_topk(
    *, head_q4_active: bool, hidden_dim: int, vocab_size: int,
    r1_topk: R1TopKEpilogueSpec | bool | None = None, available_bytes: int | None = None,
    top_k: int = R1_TOPK_DEFAULT_K, mode: str = "overwrite_q8", group_size: int = 64,
) -> tuple[R1TopKEpilogueSpec | None, bool]:
    """Return the R1 spec and whether the planner selected it automatically."""
    require(type(head_q4_active) is bool, "head_q4_active must be boolean")
    require(all(type(n) is int and n > 0 for n in (hidden_dim, vocab_size)),
            "expected positive integer hidden_dim and vocab_size")
    if available_bytes is not None:
        require(type(available_bytes) is int and available_bytes >= 0, "invalid R1 byte budget")
    if r1_topk is False or (r1_topk is None and not head_q4_active):
        return None, False
    if type(r1_topk) is R1TopKEpilogueSpec:
        r1_topk.__post_init__()
        if not r1_topk.enabled:
            return None, False
        require(r1_topk.hidden_dim == hidden_dim and r1_topk.vocab_size == vocab_size,
                "R1_topK hidden_dim or vocab_size mismatch")
        spec = r1_topk
    else:
        require(r1_topk is None or r1_topk is True, "expected an R1_topK spec, boolean or None")
        spec = R1TopKEpilogueSpec(top_k=top_k, hidden_dim=hidden_dim, vocab_size=vocab_size,
                                  mode=mode, group_size=group_size)
    if available_bytes is not None and spec.topk_read_bytes > available_bytes:
        require(r1_topk is None, "insufficient R1 byte budget")
        return None, False
    return spec, r1_topk is None


def _derive_transform(manifest, *, hidden_dim, vocab_size, head_dim, rotary_dim, layout,
                      kv_heads, kv_rows, a8_all_rfwht128, kv_cache_mode):
    require(type(manifest) is TransformManifest, "expected a TransformManifest")
    require(manifest.fp32_master_residual is True, "Tier-0 requires fp32_master_residual")
    require(type(manifest.res_fp32_chunk) is int and 1 <= manifest.res_fp32_chunk <= MAX_RES_FP32_CHUNK,
            "invalid res_fp32_chunk")
    require(all(type(n) is int and n > 0 for n in
                (hidden_dim, vocab_size, head_dim, rotary_dim, kv_heads, kv_rows)),
            "expected positive integer quality dimensions")
    require(rotary_dim <= head_dim and rotary_dim % 2 == head_dim % 2 == 0,
            "expected even rotary_dim <= head_dim")
    require(type(layout) is str and layout in ("neox", "interleaved"), "invalid RoPE layout")
    require(type(kv_cache_mode) is str and kv_cache_mode in ("kv_int4", "kv_int8"),
            "invalid KV cache mode")
    for name in ("smooth_s", "gamma_fp32"):
        tensor = getattr(manifest, name)
        require(tensor is None or tensor.shape[2] == hidden_dim, f"{name} hidden_dim mismatch")
    paired = manifest.kv_s_paired
    require((manifest.kv_mode == "paired_smooth") == (paired is not None),
            "kv_mode inconsistent with kv_s_paired")
    if paired is not None:
        require(paired.shape[1:] == (kv_heads, rotary_dim // 2), "kv_s_paired geometry mismatch")
    else:
        require(manifest.kv_mode == "fwht_b64" and head_dim % 64 == 0,
                "fwht_b64 requires head_dim divisible by 64")
    attrs = epilogue_attrs_from_manifest(manifest, a8_all_rfwht128=a8_all_rfwht128)
    validate_quality_policy(quant_regime=attrs.quant_regime, transform_op=manifest.kv_mode)
    if attrs.a8_all_rfwht128:
        validate_quality_policy(quant_regime=attrs.quant_regime, transform_op="rfwht_b128")
    return attrs, tier0_state_from_manifest(manifest, kv_cache_mode=kv_cache_mode)


def _validate_table(table, state):
    _validate_table_integrity(table, full_digest=True)
    require(table.tier0_state.transform_digest == state.transform_digest, "Tier-0 transform digest mismatch")
    require(table.tier0_state == state, "Tier-0 KV mode or transform state mismatch")


def validate_quality_plan(plan: Tier0QualityPlan, *, table: SupernodeTable | None = None,
                          model_spec=None) -> None:
    """Reconstruct all derived contracts before consuming a plan."""
    require(type(plan) is Tier0QualityPlan, "expected a Tier0QualityPlan")
    require(type(plan.precision) is PrecisionContract, "invalid precision contract")
    require(type(plan.head_q4_active) is bool and type(plan.r1_auto_selected) is bool,
            "expected boolean R1 flags")
    hidden = plan.precision.hidden_dim
    attrs, state = _derive_transform(
        plan.manifest, hidden_dim=hidden, vocab_size=plan.vocab_size, head_dim=plan.head_dim,
        rotary_dim=plan.rotary_dim, layout=plan.layout, kv_heads=plan.kv_heads, kv_rows=plan.kv_rows,
        a8_all_rfwht128=plan.a8_all_rfwht128, kv_cache_mode=plan.kv_cache_mode)
    require(type(plan.tier0_state) is Tier0TransformState and plan.tier0_state == state,
            "Tier-0 transform state mismatch")
    plan.tier0_state.__post_init__()
    require(type(plan.attrs) is EpilogueAttrs and plan.attrs == attrs, "epilogue attrs mismatch")
    plan.attrs.__post_init__()
    plan.precision.__post_init__()
    require(plan.precision == PrecisionContract(hidden_dim=hidden), "precision or FlashAttention VGPR mismatch")
    spec = plan.r1_topk
    if spec is not None:
        require(type(spec) is R1TopKEpilogueSpec, "invalid R1_topK spec")
        spec.__post_init__()
        if spec.enabled:
            require(spec.hidden_dim == hidden and spec.vocab_size == plan.vocab_size,
                    "R1_topK hidden_dim or vocab_size mismatch")
    require(not plan.r1_auto_selected or (plan.head_q4_active and spec is not None and spec.enabled),
            "inconsistent automatic R1 selection")
    expected = estimate_quality_epilogue_cost(
        attrs, hidden_dim=hidden, r1_topk=spec, kv_rows=plan.kv_rows, kv_heads=plan.kv_heads,
        head_dim=plan.head_dim, r1_extra_resident_bytes=plan.r1_extra_resident_bytes)
    cost = plan.cost
    require(type(cost) is QualityEpilogueCost, "invalid quality cost")
    require(cost.flash_attn_vgpr_delta == 0, "quality epilogues must preserve FlashAttention VGPRs")
    require(cost.total_extra_us == expected.total_extra_us, "quality epilogue latency mismatch")
    require(all(type(getattr(cost, f.name)) is type(getattr(expected, f.name)) for f in fields(expected))
            and cost == expected, "quality epilogue cost mismatch")
    allocation = plan.allocation_plan
    if allocation is None:
        require(plan.verified_table_digest is None and table is None, "missing allocation plan")
    else:
        require(type(allocation) is AllocationPlan and type(plan.verified_table_digest) is bytes
                and plan.verified_table_digest == allocation.table_digest
                and allocation.plan_digest == replace(allocation).plan_digest, "allocation digest mismatch")
        require(allocation.proven_optimal is True and allocation.duality_gap == 0,
                "allocation is not proven optimal")
        if table is not None:
            _validate_table(table, state)
            require(verify_allocation_plan(table, allocation), "allocation verification failed")
    require(type(plan._input_digest) is bytes and plan._input_digest == plan._digest_inputs(),
            "quality plan input digest mismatch")
    if model_spec is not None:
        model_hidden = getattr(model_spec, "d_model", getattr(model_spec, "hidden_dim", None))
        model_vocab = getattr(model_spec, "vocab", getattr(model_spec, "vocab_size", None))
        require(type(model_hidden) is int and model_hidden == hidden, "model hidden_dim mismatch")
        require(type(model_vocab) is int and model_vocab == plan.vocab_size, "model vocab_size mismatch")
        if plan.head_q4_active or (spec is not None and spec.enabled):
            for pack in getattr(model_spec, "weight_packs", ()):
                for weight in pack.weights:
                    name = weight.name.removesuffix(".weight").rsplit(".", 1)[-1]
                    if getattr(weight, "repack_role", None) == "lm_head" or name == "lm_head":
                        require(type(weight.codec) is str and weight.codec.lower() == "q4_g64",
                                "R1 requires a Q4_G64 lm_head codec")


def build_tier0_quality_plan(
    manifest: TransformManifest, *, hidden_dim: int = 4096, vocab_size: int = 151936,
    head_dim: int = 128, rotary_dim: int = 128, layout: str = "neox",
    kv_heads: int = 8, kv_rows: int = 1, head_q4_active: bool = False,
    r1_topk: R1TopKEpilogueSpec | bool | None = None, r1_byte_budget: int | None = None,
    r1_extra_resident_bytes: int | None = None,
    a8_all_rfwht128: bool = False, kv_cache_mode: str = "kv_int4",
    profile: PostTier0Profile | None = None, supernode_table: SupernodeTable | None = None,
    max_extra_bytes: int | None = None, max_extra_ms=None, max_distortion_mbpb=None,
    max_linf_margin=None, cost_metric: str = "bytes",
) -> Tier0QualityPlan:
    """Solve the post-Tier-0 allocation before admitting optional R1 reads.

    A dedicated R1 budget is independent. Otherwise the allocator gets first
    priority and automatic R1 uses only unspent max_extra_bytes. The fixed
    Tier-0 workspace is admitted separately by the SKU planner.
    """
    for name, value in (("max_extra_bytes", max_extra_bytes), ("R1 byte budget", r1_byte_budget)):
        require(value is None or type(value) is int and value >= 0, f"invalid {name}")
    attrs, state = _derive_transform(
        manifest, hidden_dim=hidden_dim, vocab_size=vocab_size, head_dim=head_dim,
        rotary_dim=rotary_dim, layout=layout, kv_heads=kv_heads, kv_rows=kv_rows,
        a8_all_rfwht128=a8_all_rfwht128, kv_cache_mode=kv_cache_mode)
    precision = PrecisionContract(hidden_dim=hidden_dim, flash_attn_inner_loop_modified=False,
                                  flash_attn_vgpr_delta=0)
    require(profile is None or supernode_table is None, "pass either profile or supernode_table")
    table = profile.table if profile is not None else supernode_table
    allocation = None
    if max_extra_bytes is not None and max_distortion_mbpb is not None:
        raise ValueError("max_extra_bytes and max_distortion_mbpb are mutually exclusive")
    if table is not None:
        _validate_table(table, state)
        if max_extra_bytes is not None:
            allocation = solve_min_distortion(table, max_extra_bytes, max_extra_ms=max_extra_ms,
                                              max_linf_margin=max_linf_margin)
        elif max_distortion_mbpb is not None:
            allocation = solve_min_cost(table, max_distortion_mbpb, max_extra_ms=max_extra_ms,
                                       max_linf_margin=max_linf_margin, cost_metric=cost_metric)
        else:
            raise ValueError("provide max_extra_bytes or max_distortion_mbpb for allocation")
        require(verify_allocation_plan(table, allocation), "allocation verification failed")
        require(allocation.proven_optimal is True, "allocation is not proven optimal")
        forward = max_extra_bytes is not None
        requested = tuple(None if v is None else _rational(v)
                          for v in (max_distortion_mbpb, max_extra_ms, max_linf_margin))
        # Replay above establishes feasibility for these exact bounds.
        require(allocation.mode == ("min_distortion" if forward else "min_cost")
                and allocation.cost_metric == ("bytes" if forward else cost_metric)
                and allocation.max_extra_bytes == max_extra_bytes
                and (allocation.max_distortion_mbpb, allocation.max_extra_ms,
                     allocation.max_linf_margin) == requested, "allocation budget mismatch")

    if r1_byte_budget is None and max_extra_bytes is not None:
        r1_byte_budget = max_extra_bytes - (allocation.total_delta_bytes if allocation else 0)
    spec, auto = maybe_select_r1_topk(head_q4_active=head_q4_active, hidden_dim=hidden_dim,
                                      vocab_size=vocab_size, r1_topk=r1_topk,
                                      available_bytes=r1_byte_budget)
    if r1_extra_resident_bytes is None:
        r1_extra_resident_bytes = r1_resident_bytes(spec)
    require(type(r1_extra_resident_bytes) is int and r1_extra_resident_bytes >= 0,
            "invalid R1 resident bytes")
    cost = estimate_quality_epilogue_cost(attrs, hidden_dim=hidden_dim, r1_topk=spec,
                                          kv_rows=kv_rows, kv_heads=kv_heads, head_dim=head_dim,
                                          r1_extra_resident_bytes=r1_extra_resident_bytes)
    plan = Tier0QualityPlan(
        manifest=manifest, tier0_state=state, attrs=attrs, precision=precision, r1_topk=spec,
        cost=cost, allocation_plan=allocation, verified_table_digest=table.table_digest if table else None,
        head_q4_active=head_q4_active, r1_auto_selected=auto,
        head_dim=head_dim, rotary_dim=rotary_dim, layout=layout, kv_heads=kv_heads, kv_rows=kv_rows,
        vocab_size=vocab_size, a8_all_rfwht128=a8_all_rfwht128, kv_cache_mode=kv_cache_mode,
        r1_extra_resident_bytes=r1_extra_resident_bytes, _input_digest=b"",
    )
    return replace(plan, _input_digest=plan._digest_inputs())


def attach_and_verify_quality_plan(
    graph: CoreGraph, plan: Tier0QualityPlan, *, max_scratch_bytes: int = MAX_RES_FP32_SCRATCH_BYTES,
    require_r1_topk: bool = False, overwrite: bool = False,
) -> tuple[CoreGraph, QualityEpilogueReport]:
    validate_quality_plan(plan)
    bounds = dict(graph.annotations).get("model_bounds")
    if bounds is not None:
        require(bounds[:2] == (plan.vocab_size, plan.precision.hidden_dim),
                "graph vocab_size or hidden_dim mismatch")
    attached = attach_quality_epilogue(graph, plan.manifest, plan.attrs, precision=plan.precision,
                                       r1_topk=plan.r1_topk, overwrite=overwrite)
    report = verify_quality_epilogue(attached, manifest=plan.manifest, max_scratch_bytes=max_scratch_bytes,
                                     require_r1_topk=require_r1_topk, raise_on_error=True)
    return attached, report


def emit_quality_plan_kernels(target, plan: Tier0QualityPlan, *, head_dim: int | None = None,
                              rotary_dim: int | None = None, layout: str | None = None) -> EmittedKernel:
    validate_quality_plan(plan)
    for override, expected in ((head_dim, plan.head_dim), (rotary_dim, plan.rotary_dim), (layout, plan.layout)):
        if override is not None and (type(override) is not type(expected) or override != expected):
            raise ValueError("emission geometry mismatch")
    return emit_quality_epilogues(target, plan.attrs, hidden_dim=plan.precision.hidden_dim,
                                  head_dim=plan.head_dim, rotary_dim=plan.rotary_dim, layout=plan.layout,
                                  r1_topk=plan.r1_topk)
