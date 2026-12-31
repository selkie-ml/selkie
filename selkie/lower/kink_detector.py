"""Detect latency and bandwidth anomalies along a batch-size sweep."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log
from typing import Iterable


def _check(value, name, *, positive=False):
    if not isfinite(value) or value < 0 or (positive and value == 0):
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

    def __post_init__(self):
        _check(self.dram_gbs, "dram_gbs", positive=True)
        _check(self.tops_sust, "tops_sust", positive=True)
        for name in ("base_bytes", "bytes_per_token", "flops_per_token", "overhead_ms"):
            _check(getattr(self, name), name)

    def _traffic(self, batch):
        return self.base_bytes + self.bytes_per_token * batch

    def latency_ms(self, batch: int) -> float:
        """Return the slower of memory and compute time plus fixed overhead."""
        _batch(batch)
        memory = self._traffic(batch) / (self.dram_gbs * 1e6)
        compute = self.flops_per_token * batch / (self.tops_sust * 1e9)
        return max(memory, compute) + self.overhead_ms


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


@dataclass(frozen=True, slots=True)
class KinkReport:
    label: str
    findings: tuple[KinkFinding, ...]
    flagged_batches: tuple[int, ...]


def detect_pareto_kinks(points: Iterable[ParetoPoint], *, roofline: RooflineParams | None = None,
                        threshold=1.0, excess_slope_scale=0.50, vnotch_drop_scale=0.30,
                        vnotch_rebound_min=0.10, bmax_cliff_drop=0.35,
                        bmax_cliff_scale=0.35, use_anchored_roof=True) -> KinkReport:
    """Score excess log-latency slope, interior bandwidth notches and terminal cliffs.

    Paired explicit roofs take precedence. The modeled roof can be scaled to
    the first latency, preserving its compute knee and all slope ratios.
    Without either roof, assume a flat memory floor and constant traffic.

    A slope anomaly needs two intervals of evidence. Score a jump in excess
    slope directly, or excess during consecutive bandwidth declines.
    A rebound or a terminal cliff can independently flag even the first interval.
    Findings report raw bandwidth changes. Scoring discounts the part of a
    decline explained by the roof's expected bytes per millisecond.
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
    for scale in (threshold, excess_slope_scale, vnotch_drop_scale, bmax_cliff_scale):
        _check(scale, "threshold or score scale", positive=True)
    _check(vnotch_rebound_min, "vnotch_rebound_min")
    _check(bmax_cliff_drop, "bmax_cliff_drop")

    first = points[0]
    model = [roofline.latency_ms(p.batch) for p in points] if roofline else []
    if model and model[0] and use_anchored_roof:
        factor = first.latency_ms / model[0]
        model = [t * factor for t in model]
    findings = [KinkFinding(first.batch, 0, 0.0, False, 0.0, None, None, None, None, "baseline")]
    for i, p in enumerate(points[1:], 1):
        prev = points[i - 1]
        step = log(p.batch / prev.batch)
        measured = log(p.latency_ms / prev.latency_ms) / step
        if p.roof_latency_ms is not None and prev.roof_latency_ms is not None:
            ratio = p.roof_latency_ms / prev.roof_latency_ms
        elif model and model[i - 1]:
            ratio = model[i] / model[i - 1]
        else:
            ratio = 1.0
        roof = log(ratio) / step
        excess = max(0.0, measured - roof)

        traffic = 1.0
        if roofline and roofline._traffic(prev.batch):
            traffic = roofline._traffic(p.batch) / roofline._traffic(prev.batch)
        expected_bw_ratio = min(1.0, traffic / ratio)
        bw_ratio = p.bandwidth_gbs / prev.bandwidth_gbs
        loss = max(0.0, 1 - bw_ratio / expected_bw_ratio)
        rebound = points[i + 1].bandwidth_gbs / p.bandwidth_gbs - 1 if i + 1 < len(points) else None

        scores = {"steady": 0.0}
        if i >= 2:
            jump = excess - findings[-1].excess_slope
            scores["slope_jump"] = jump / excess_slope_scale
            if loss > 0 and findings[-1].bw_drop > 0:
                scores["excess_slope"] = excess / excess_slope_scale
        if rebound is not None and rebound > vnotch_rebound_min:
            scores["v_notch"] = loss / vnotch_drop_scale
        if rebound is None and loss > bmax_cliff_drop:
            scores["bmax_cliff"] = loss / bmax_cliff_scale
        reason = max(scores, key=scores.get)
        score = scores[reason]
        findings.append(KinkFinding(p.batch, i, score, score >= threshold, excess,
                                    measured, roof, 1 - bw_ratio, rebound, reason))
    return KinkReport(first.label, tuple(findings), tuple(f.batch for f in findings if f.flagged))
