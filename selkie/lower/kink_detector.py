"""Detect latency and bandwidth anomalies along a batch-size sweep."""
from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from math import isfinite, log
from typing import Iterable

from .io_floor import _counts, expected_active_experts


def _check(value, name, *, positive=False):
    if (type(value) not in (int, float) or not isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"invalid {name}")


def _batch(batch):
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive integer")


@dataclass(frozen=True, slots=True)
class ParetoPoint:
    batch: int
    latency_ms: float
    bandwidth_gbs: float
    flops_per_token: float | None = None
    roof_latency_ms: float | None = None
    label: str = ""


@dataclass(frozen=True, slots=True)
class RooflineParams:
    dram_gbs: float
    tops_sust: float
    base_bytes: float = 0.0
    bytes_per_token: float = 0.0
    flops_per_token: float = 0.0
    overhead_ms: float = 0.0
    _: KW_ONLY
    num_experts: int = 0
    top_k: int = 0
    expert_ffn_bytes: float = 0.0
    shared_expert_bytes: float = 0.0
    kv_bytes_per_token: float = 0.0
    context: int = 0
    routing_mode: str = "dense"

    def __post_init__(self):
        _check(self.dram_gbs, "dram_gbs", positive=True)
        _check(self.tops_sust, "tops_sust", positive=True)
        _counts(self.num_experts, self.top_k, self.context)
        if self.top_k > self.num_experts or self.routing_mode not in ("dense", "static_balanced", "upper_bound"):
            raise ValueError("invalid expert routing")
        for name in ("base_bytes", "bytes_per_token", "flops_per_token", "overhead_ms",
                     "expert_ffn_bytes", "shared_expert_bytes", "kv_bytes_per_token"):
            _check(getattr(self, name), name)

    @property
    def traffic_aware(self) -> bool:
        return self.routing_mode != "dense" or any((
            self.num_experts, self.expert_ffn_bytes, self.shared_expert_bytes,
            self.kv_bytes_per_token, self.context))

    def traffic_bytes(self, batch: int) -> float:
        _batch(batch)
        active = 0
        if self.routing_mode == "static_balanced" and self.num_experts:
            active = expected_active_experts(batch, self.num_experts, self.top_k)
        elif self.routing_mode == "upper_bound":
            active = min(self.num_experts, batch * self.top_k)
        return (self.base_bytes + self.shared_expert_bytes + active * self.expert_ffn_bytes
                + batch * (self.bytes_per_token + self.context * self.kv_bytes_per_token))

    _traffic = traffic_bytes

    def memory_ms(self, batch: int) -> float:
        return self.traffic_bytes(batch) / (self.dram_gbs * 1e6)

    def compute_ms(self, batch: int) -> float:
        _batch(batch)
        return self.flops_per_token * batch / (self.tops_sust * 1e9)

    def latency_ms(self, batch: int) -> float:
        """Return the slower of memory and compute time plus fixed overhead."""
        return max(self.memory_ms(batch), self.compute_ms(batch)) + self.overhead_ms


@dataclass(frozen=True, slots=True)
class KinkFinding:
    batch: int
    index: int
    score: float
    flagged: bool
    excess_slope: float
    meas_slope: float | None
    roof_slope: float | None
    bw_drop: float | None
    rebound: float | None
    reason: str
    normalized_bw_drop: float | None = None
    excess_ratio: float | None = None
    delta_ms: float | None = None
    regime: str = "SUB_RIDGE"
    excess_env: float | None = None


@dataclass(frozen=True, slots=True)
class KinkReport:
    label: str
    findings: tuple[KinkFinding, ...]
    flagged_batches: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StructuralKnobs:
    atom_tag: str
    family: str
    bm: int
    bn: int
    bk: int
    split_k: int
    simdgroups: int
    transpose_mn: bool
    hoist_zero_point: bool
    cache_policy: str
    sync_mode: str
    coissue_mode: str
    coissue_overlap_frac: float


@dataclass(frozen=True, slots=True)
class Wave49KinkRecord:
    sku_id: str
    workload_digest: str
    kink_report: KinkReport
    knobs_by_batch: tuple[tuple[int, StructuralKnobs], ...]
    excess_us_by_batch: tuple[tuple[int, float], ...]


def detect_pareto_kinks(points: Iterable[ParetoPoint], *, roofline: RooflineParams | None = None,
                        threshold=1.0, excess_slope_scale=0.50, vnotch_drop_scale=0.30,
                        vnotch_rebound_min=0.10, bmax_cliff_drop=0.35,
                        bmax_cliff_scale=0.35, use_anchored_roof=True, policy: str = "auto",
                        excess_step_scale=0.12, env_excess_scale=0.15) -> KinkReport:
    """Score excess log-latency slope, interior bandwidth notches and terminal cliffs.

    Paired explicit roofs take precedence. The modeled roof can be scaled to
    the first latency, preserving its compute knee and all slope ratios.
    Without either roof, assume a flat memory floor and constant traffic.

    Auto retains legacy slope scoring for affine dense roofs. Envelope
    scoring also compares every interval to its local and best prior efficiency.
    """
    points = tuple(points)
    if len(points) < 2:
        raise ValueError("at least two points required")
    for p in points:
        _batch(p.batch)
        _check(p.latency_ms, "latency_ms", positive=True)
        _check(p.bandwidth_gbs, "bandwidth_gbs", positive=True)
        if p.roof_latency_ms is not None:
            _check(p.roof_latency_ms, "roof_latency_ms", positive=True)
        if p.flops_per_token is not None:
            _check(p.flops_per_token, "flops_per_token")
    if any(a.batch >= b.batch for a, b in zip(points, points[1:])):
        raise ValueError("batches must be strictly increasing")
    if policy not in ("auto", "legacy", "envelope"):
        raise ValueError("invalid kink policy")
    envelope = policy == "envelope" or (
        policy == "auto" and roofline is not None and roofline.traffic_aware)
    for scale in (threshold, excess_slope_scale, vnotch_drop_scale, bmax_cliff_scale,
                  excess_step_scale, env_excess_scale):
        _check(scale, "threshold or score scale", positive=True)
    _check(vnotch_rebound_min, "vnotch_rebound_min")
    _check(bmax_cliff_drop, "bmax_cliff_drop")

    first = points[0]
    model = [roofline.latency_ms(p.batch) for p in points] if roofline else []
    if not envelope and model and model[0] and use_anchored_roof:
        factor = first.latency_ms / model[0]
        model = [t * factor for t in model]

    def ratios(i):
        prev, p = points[i - 1], points[i]
        if p.roof_latency_ms is not None and prev.roof_latency_ms is not None:
            ratio = p.roof_latency_ms / prev.roof_latency_ms
        else:
            ratio = model[i] / model[i - 1] if model and model[i - 1] else 1.0
        traffic = 1.0
        if roofline and (before := roofline.traffic_bytes(prev.batch)):
            traffic = roofline.traffic_bytes(p.batch) / before
        return ratio, traffic / ratio

    findings = [KinkFinding(first.batch, 0, 0.0, False, 0.0, None, None, None, None, "baseline")]
    # Compound paired ratios so even a partially explicit roof has one scale.
    relative_roof = 1.0
    best_eta = 1.0 / first.latency_ms
    for i, p in enumerate(points[1:], 1):
        prev = points[i - 1]
        step = log(p.batch / prev.batch)
        measured = log(p.latency_ms / prev.latency_ms) / step
        ratio, expected_bw_ratio = ratios(i)
        roof = log(ratio) / step
        excess = max(0.0, measured - roof)

        if not envelope:
            expected_bw_ratio = min(1.0, expected_bw_ratio)
        bw_ratio = p.bandwidth_gbs / prev.bandwidth_gbs
        loss = max(0.0, 1 - bw_ratio / expected_bw_ratio)
        rebound = points[i + 1].bandwidth_gbs / p.bandwidth_gbs - 1 if i + 1 < len(points) else None

        scores = {"steady": 0.0}
        details = {}
        corrected_rebound = rebound
        if envelope:
            expected = prev.latency_ms * ratio
            eps = p.latency_ms / expected - 1
            relative_roof *= ratio
            eta = relative_roof / p.latency_ms
            env = best_eta / eta - 1
            best_eta = max(best_eta, eta)
            regime = "SUB_RIDGE"
            if roofline and roofline.compute_ms(p.batch) > roofline.memory_ms(p.batch):
                regime = ("RIDGE_CROSSING" if roofline.compute_ms(prev.batch) < roofline.memory_ms(prev.batch)
                          else "COMPUTE_BOUND")
            details = dict(normalized_bw_drop=loss, excess_ratio=eps, delta_ms=p.latency_ms - expected,
                           regime=regime, excess_env=env)
            reason = "subridge_excess" if regime == "SUB_RIDGE" else "excess_step"
            scores["first_interval" if i == 1 else reason] = max(0., eps) / excess_step_scale
            if regime == "SUB_RIDGE":
                scores["envelope_excess"] = max(0., env) / env_excess_scale
            if rebound is not None:
                corrected_rebound = (1 + rebound) / ratios(i + 1)[1] - 1
        if i >= 2:
            jump = excess - findings[-1].excess_slope
            scores["slope_jump"] = jump / excess_slope_scale
            if not envelope and loss > 0 and findings[-1].bw_drop > 0:
                scores["excess_slope"] = excess / excess_slope_scale
        if corrected_rebound is not None and corrected_rebound > vnotch_rebound_min:
            scores["v_notch"] = loss / vnotch_drop_scale
        if rebound is None and loss > bmax_cliff_drop:
            scores["bmax_cliff"] = loss / bmax_cliff_scale
        reason = max(scores, key=scores.get)
        score = scores[reason]
        findings.append(KinkFinding(p.batch, i, score, score >= threshold, excess,
                                    measured, roof, 1 - bw_ratio, rebound, reason, **details))
    return KinkReport(first.label, tuple(findings), tuple(f.batch for f in findings if f.flagged))
