"""Offline fusion economics. Times are microseconds, bandwidth is decimal GB/s."""
from dataclasses import dataclass
from math import inf, isfinite
from typing import Literal

from ..hw_knowledge import _ints, _numbers
from .fusion_cost import FusionCostProfile, compute_occupancy, load_fusion_cost_profile
from .launch_geometry import FusionDecisionV1
from .physical_pricing import KernelFootprint
from .w71a_insights import WAVE71_FALSIFIER_PROVENANCE_DIGEST, resolve_target_hardware

ALPHA_DRAIN_SYNTHETIC = 1.000
ALPHA_DRAIN_DENSE_B64 = 1.043
ALPHA_DRAIN_MOE_B1 = 1.653
ALPHA_DRAIN_MOE_B64 = 1.727
WAVE67_MI300X_SERIAL_DRAIN_US = 1.0005

# Verbatim F1a / F3 MI300X adjusted stage totals (µs) by batch size.
_MOE_ATTN_REDUCE_US = ((1, 1208.36), (4, 609.80), (16, 164.07))
_DENSE_ATTN_REDUCE_US = ((1, 802.73), (16, 210.36))
_MOE_ROUTER_US = ((1, 702.15), (4, 690.88), (16, 732.91), (64, 761.97))
_MOE_GROUP_BUILD_US = ((16, 692.27), (64, 1917.13))
_MOE_COMBINE_US = ((1, 95.88), (4, 100.13), (16, 98.37), (64, 100.53))


def _interp_batch(batch: int, knots: tuple[tuple[int, float], ...]) -> float:
    if batch <= knots[0][0]:
        return knots[0][1]
    for (b0, v0), (b1, v1) in zip(knots, knots[1:]):
        if batch <= b1:
            return v0 + (batch - b0) / (b1 - b0) * (v1 - v0)
    return knots[-1][1]


def _attn_splits_for_batch(batch: int) -> int:
    if batch <= 1:
        return 64
    if batch <= 4:
        return 32
    if batch < 64:
        return 8
    return 1


@dataclass(frozen=True, slots=True)
class FusionCandidateSpec:
    fusion_id: str
    order_policy: Literal["EXACT", "BOUNDED"]
    launches_removed: int
    serial_drain_us: float
    alpha_drain: float
    intermediate_bytes: int
    dram_bw_gbs: float
    reg_pressure_cost_us: float = 0.
    delta_vgpr: int = 0
    uses_fp32_atomic_add: bool = False
    extra_body_savings_us: float = 0.
    layers: int = 1
    description: str = ""
    provenance_digest: str = WAVE71_FALSIFIER_PROVENANCE_DIGEST

    def __post_init__(self):
        _ints(self.layers)
        _ints(self.launches_removed, minimum=0)
        _numbers(self.serial_drain_us)
        _numbers(self.extra_body_savings_us, minimum=None)


@dataclass(frozen=True, slots=True)
class FusionEvaluation:
    fusion_id: str
    decision: FusionDecisionV1 | None
    admitted: bool
    should_fuse: bool
    rejection_reason: str | None
    per_layer_net_us: float
    total_step_savings_us: float
    roi_rank_score: float


def estimate_reg_pressure_cost_us(delta_vgpr: int, base_vgprs: int, body_us: float,
                                  profile: FusionCostProfile) -> float:
    """Estimate exposed body time after a change in resident workgroups."""
    _ints(base_vgprs, base_vgprs + delta_vgpr)
    _numbers(body_us)
    p = load_fusion_cost_profile(profile)
    threads = min(4 * p.wave_size, p.max_threads_per_group)
    # Enough groups for full residency even in the single-wave case.
    grid = p.n_cores * p.max_threads_per_core // p.wave_size

    def occupancy(regs):
        fp = KernelFootprint(grid, threads, 0, regs, 0, 0, 0, 0., False)
        return compute_occupancy(fp, p)

    base, fused = occupancy(base_vgprs), occupancy(base_vgprs + delta_vgpr)
    if not base.feasible:
        raise ValueError("infeasible baseline footprint")
    if not fused.feasible:
        return inf
    return body_us * max(0., base.occupancy_fraction / fused.occupancy_fraction - 1.)


def price_fusion_candidate(spec: FusionCandidateSpec, *, min_margin_us: float = 0.5,
                           strict: bool = False) -> FusionEvaluation:
    _numbers(min_margin_us)
    if not strict and spec.order_policy == "EXACT" and spec.uses_fp32_atomic_add:
        return FusionEvaluation(spec.fusion_id, None, False, False, "EXACT forbids FP32 atomicAdd",
                                0., 0., 0.)
    if not strict and (type(spec.reg_pressure_cost_us) in (int, float)
                       and not isfinite(spec.reg_pressure_cost_us)):
        return FusionEvaluation(spec.fusion_id, None, False, False, "infeasible register pressure",
                                0., 0., 0.)
    decision = FusionDecisionV1(
        fusion_id=spec.fusion_id, order_policy=spec.order_policy,
        serial_drain_us=spec.launches_removed * spec.serial_drain_us,
        alpha_drain=spec.alpha_drain, intermediate_bytes=spec.intermediate_bytes,
        dram_bw_gbs=spec.dram_bw_gbs, reg_pressure_cost_us=spec.reg_pressure_cost_us,
        delta_vgpr=spec.delta_vgpr, uses_fp32_atomic_add=spec.uses_fp32_atomic_add,
        provenance_digest=spec.provenance_digest)
    net = decision.net_savings_us + spec.extra_body_savings_us
    total = net * spec.layers
    return FusionEvaluation(spec.fusion_id, decision, True, net > min_margin_us, None,
                            net, total, total)


def recommend_wave71_fusions(
    target, *, batch: int = 64, is_moe: bool = True, layers: int = 48,
    order_policy: Literal["EXACT", "BOUNDED"] = "EXACT", include_atomic_candidate: bool = False,
    min_margin_us: float = 0.5,
) -> tuple[FusionEvaluation, ...]:
    """Rank opportunity estimates, using F1a stage times as removable budgets.

    The measured step times include drain and traffic. Subtract their reference
    costs once before repricing them. For other targets only credit modeled
    drain and traffic. No measured fused body exists there.
    """
    _ints(batch, layers)
    _numbers(min_margin_us)
    hw = resolve_target_hardware(target)
    mi = hw.arch == "gfx942" and hw.cores == 304
    drain = WAVE67_MI300X_SERIAL_DRAIN_US if mi else max(0., hw.serial_drain_us)
    alpha = ALPHA_DRAIN_SYNTHETIC
    if mi:
        if is_moe:
            alpha = ALPHA_DRAIN_MOE_B1 if batch == 1 else ALPHA_DRAIN_MOE_B64
        elif batch == 64:
            alpha = ALPHA_DRAIN_DENSE_B64
    results = []

    def add(name, launches, traffic, budget_us, reference_layers=48, *, atomic=False):
        body = 0.
        if mi:
            ref_bw = resolve_target_hardware("mi300x_gfx942").dram_read_gbs
            body = max(0., budget_us / reference_layers - launches * drain * alpha
                       - traffic / (1000 * ref_bw))
        spec = FusionCandidateSpec(name, order_policy, launches, drain, alpha, traffic,
                                   hw.dram_read_gbs, uses_fp32_atomic_add=atomic,
                                   extra_body_savings_us=body, layers=layers)
        results.append(price_fusion_candidate(spec, min_margin_us=min_margin_us))

    splits = _attn_splits_for_batch(batch)
    if splits > 1:
        # FP32 softmax state and value vector, written then read, across active splits.
        attn_budget = (_interp_batch(batch, _MOE_ATTN_REDUCE_US) if is_moe
                       else _interp_batch(batch, _DENSE_ATTN_REDUCE_US))
        add("attn_reduce_single_pass", 1, 2 * 528 * batch * 32 * splits,
            attn_budget, 48 if is_moe else 32)
    if is_moe:
        # moe_group_build only runs in the grouped MFMA path (batch >= 16).
        # For batch < 16 only router_scores + router_select fusion removes a launch.
        has_group_build = batch >= 16
        router_budget = _interp_batch(batch, _MOE_ROUTER_US)
        if has_group_build:
            router_budget += _interp_batch(batch, _MOE_GROUP_BUILD_US)
        add("router_topk_parallel_group_build", 2 if has_group_build else 1,
            2 * 4 * batch * 128, router_budget)
        combine = _interp_batch(batch, _MOE_COMBINE_US)
        add("moe_combine_only", 1, 2 * 4 * batch * 2048, combine)
        if include_atomic_candidate:
            add("moe_down_atomic_combine", 1, 2 * 4 * batch * 2048 * 8, combine, atomic=True)
    return tuple(sorted(results, key=lambda r: (r.admitted, r.roi_rank_score), reverse=True))
