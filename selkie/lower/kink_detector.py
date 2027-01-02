"""Detect latency and bandwidth anomalies along a batch-size sweep."""
from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
import json
from math import exp, expm1, isfinite, log, log1p
from pathlib import Path
from typing import Iterable

from .io_floor import _counts, expected_active_experts

DEFAULT_SMOOTH_RIDGE_RHO = 0.90


def _check(value, name, *, positive=False):
    if (type(value) not in (int, float) or not isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"invalid {name}")


def _batch(batch):
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive integer")


def _check_rho(rho):
    _check(rho, "smooth_ridge_rho", positive=True)
    if rho > 1:
        raise ValueError("smooth_ridge_rho must be at most 1")


@dataclass(frozen=True, slots=True)
class ParetoPoint:
    batch: int
    latency_ms: float
    bandwidth_gbs: float
    flops_per_token: float | None = None
    roof_latency_ms: float | None = None
    label: str = ""
    observed_active_experts: float | None = None
    traffic_bytes: float | None = None

    def __post_init__(self):
        if self.observed_active_experts is not None:
            _check(self.observed_active_experts, "observed_active_experts")
        if self.traffic_bytes is not None:
            _check(self.traffic_bytes, "traffic_bytes")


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
    smooth_ridge_rho: float | None = None

    def __post_init__(self):
        _check(self.dram_gbs, "dram_gbs", positive=True)
        _check(self.tops_sust, "tops_sust", positive=True)
        if self.smooth_ridge_rho is not None:
            _check_rho(self.smooth_ridge_rho)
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

    def traffic_bytes(self, batch: int, *, observed_active_experts: float | None = None) -> float:
        _batch(batch)
        active = 0
        if observed_active_experts is not None:
            _check(observed_active_experts, "observed_active_experts")
            active = observed_active_experts
        elif self.routing_mode == "static_balanced" and self.num_experts:
            active = expected_active_experts(batch, self.num_experts, self.top_k)
        elif self.routing_mode == "upper_bound":
            active = min(self.num_experts, batch * self.top_k)
        return (self.base_bytes + self.shared_expert_bytes + active * self.expert_ffn_bytes
                + batch * (self.bytes_per_token + self.context * self.kv_bytes_per_token))

    _traffic = traffic_bytes

    def memory_ms(self, batch: int, *, observed_active_experts: float | None = None) -> float:
        traffic = self.traffic_bytes(batch, observed_active_experts=observed_active_experts)
        value = traffic / (self.dram_gbs * 1e6)
        if not isfinite(value):
            raise ValueError("roofline memory_ms overflow")
        return value

    def compute_ms(self, batch: int) -> float:
        _batch(batch)
        value = self.flops_per_token * batch / (self.tops_sust * 1e9)
        if not isfinite(value):
            raise ValueError("roofline compute_ms overflow")
        return value

    def smooth_latency_ms(self, batch: int, *, rho: float | None = None,
                          observed_active_experts: float | None = None) -> float:
        """A scaled p-norm with a (2 - rho) multiplier at the ridge."""
        r = self.smooth_ridge_rho if rho is None else rho
        if r is None:
            r = DEFAULT_SMOOTH_RIDGE_RHO
        _check_rho(r)
        mem = self.memory_ms(batch, observed_active_experts=observed_active_experts)
        comp = self.compute_ms(batch)
        m = max(mem, comp)
        if r >= 1 or min(mem, comp) <= 0:
            res = m + self.overhead_ms
        else:
            # 2 - r can round to exactly one for the largest float below one.
            p = log(2.0) / log1p(1.0 - r)
            ratio = min(mem, comp) / m
            res = self.overhead_ms + m * (1.0 + ratio ** p) ** (1.0 / p)
        if not isfinite(res):
            raise ValueError("roofline latency_ms overflow")
        return res

    def latency_ms(self, batch: int, *, observed_active_experts: float | None = None) -> float:
        if self.smooth_ridge_rho is not None:
            return self.smooth_latency_ms(batch, rho=self.smooth_ridge_rho,
                                          observed_active_experts=observed_active_experts)
        mem = self.memory_ms(batch, observed_active_experts=observed_active_experts)
        res = max(mem, self.compute_ms(batch)) + self.overhead_ms
        if not isfinite(res):
            raise ValueError("roofline latency_ms overflow")
        return res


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
    chord_excess: float | None = None
    chord_score: float | None = None
    tau: float | None = None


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
                        excess_step_scale=0.12, env_excess_scale=0.15,
                        chord_scale: float = 0.12) -> KinkReport:
    """Score excess log-latency slope, interior bandwidth notches and terminal cliffs.

    Paired explicit roofs take precedence. The modeled roof can be scaled to
    the first latency, preserving its compute knee and all slope ratios.
    Without either roof, assume a flat memory floor and constant traffic.

    Auto retains legacy scoring for affine dense roofs and selects the
    traffic chord policy for smooth roofs. Both envelope policies compare
    local efficiency to its neighbors on the log-batch axis.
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
    if policy not in ("auto", "legacy", "envelope", "traffic_chord"):
        raise ValueError("invalid kink policy")
    traffic_chord = policy == "traffic_chord" or (
        policy == "auto" and roofline is not None and roofline.smooth_ridge_rho is not None)
    envelope = policy == "envelope" or (
        policy == "auto" and roofline is not None and roofline.traffic_aware and not traffic_chord)
    legacy = not (traffic_chord or envelope)
    for scale in (threshold, excess_slope_scale, vnotch_drop_scale, bmax_cliff_scale,
                  excess_step_scale, env_excess_scale, chord_scale):
        _check(scale, "threshold or score scale", positive=True)
    _check(vnotch_rebound_min, "vnotch_rebound_min")
    _check(bmax_cliff_drop, "bmax_cliff_drop")

    first = points[0]
    model = []
    traffic = [p.traffic_bytes if p.traffic_bytes is not None else 1. for p in points]
    if roofline:
        latency = roofline.smooth_latency_ms if traffic_chord else roofline.latency_ms
        model = [latency(p.batch, observed_active_experts=p.observed_active_experts) for p in points]
        traffic = [
            p.traffic_bytes if p.traffic_bytes is not None
            else roofline.traffic_bytes(p.batch, observed_active_experts=p.observed_active_experts)
            for p in points
        ]
    if legacy and model and model[0] and use_anchored_roof:
        factor = first.latency_ms / model[0]
        model = [t * factor for t in model]

    def _exp_finite(x, name):
        try:
            v = exp(x)
        except OverflowError as exc:
            raise ValueError(f"overflow in {name}") from exc
        if not isfinite(v):
            raise ValueError(f"non-finite {name}")
        return v

    def _expm1_finite(x, name):
        try:
            v = expm1(x)
        except OverflowError as exc:
            raise ValueError(f"overflow in {name}") from exc
        if not isfinite(v):
            raise ValueError(f"non-finite {name}")
        return v

    def log_ratios(i):
        prev, p = points[i - 1], points[i]
        if p.roof_latency_ms is not None and prev.roof_latency_ms is not None:
            log_ratio = log(p.roof_latency_ms) - log(prev.roof_latency_ms)
        else:
            log_ratio = (log(model[i]) - log(model[i - 1])
                         if model and model[i - 1] > 0 and model[i] > 0 else 0.0)
        if (p.traffic_bytes is not None and prev.traffic_bytes is not None
                and prev.traffic_bytes > 0 and p.traffic_bytes > 0):
            log_growth = log(p.traffic_bytes) - log(prev.traffic_bytes)
        else:
            log_growth = (log(traffic[i]) - log(traffic[i - 1])
                          if traffic[i - 1] > 0 and traffic[i] > 0 else 0.0)
        return log_ratio, log_growth - log_ratio

    # Chain adjacent explicit pairs across gaps in log-space to avoid overflow/underflow.
    intervals = [(0.0, 0.0)] + [log_ratios(i) for i in range(1, len(points))]
    relative_roof = model[0] if model and model[0] > 0 else 1.0
    if first.roof_latency_ms is not None and points[1].roof_latency_ms is not None:
        relative_roof = first.roof_latency_ms
    log_roof = log(relative_roof)
    log_tau = [log(first.latency_ms) - log_roof]
    if not legacy:
        for p, (log_ratio, _) in zip(points[1:], intervals[1:]):
            log_roof += log_ratio
            log_tau.append(log(p.latency_ms) - log_roof)
    tau0 = None if legacy else _exp_finite(log_tau[0], "tau")
    best_log_tau = log_tau[0]
    findings = [KinkFinding(first.batch, 0, 0.0, False, 0.0, None, None, None, None,
                            "baseline", tau=tau0)]
    for i, p in enumerate(points[1:], 1):
        prev = points[i - 1]
        step = log(p.batch) - log(prev.batch)
        measured = (log(p.latency_ms) - log(prev.latency_ms)) / step
        log_ratio, log_expected_bw_ratio = intervals[i]
        roof = log_ratio / step
        excess = max(0.0, measured - roof)

        if legacy:
            log_expected_bw_ratio = min(0.0, log_expected_bw_ratio)
        log_bw_ratio = log(p.bandwidth_gbs) - log(prev.bandwidth_gbs)
        bw_ratio_direct = p.bandwidth_gbs / prev.bandwidth_gbs
        bw_drop = (1.0 - bw_ratio_direct if isfinite(bw_ratio_direct)
                   else -_expm1_finite(log_bw_ratio, "bw_drop"))
        log_norm_bw = log_bw_ratio - log_expected_bw_ratio
        if log_norm_bw >= 0.0:
            loss = 0.0
        elif isfinite(bw_ratio_direct) and abs(log_expected_bw_ratio) < 700.0:
            expected_bw_val = 1.0 if log_expected_bw_ratio == 0.0 else exp(log_expected_bw_ratio)
            loss = max(0.0, 1.0 - bw_ratio_direct / expected_bw_val)
        else:
            loss = -expm1(log_norm_bw)
        if i + 1 < len(points):
            log_rebound_ratio = log(points[i + 1].bandwidth_gbs) - log(p.bandwidth_gbs)
            rebound = _expm1_finite(log_rebound_ratio, "rebound")
        else:
            log_rebound_ratio = None
            rebound = None

        scores = {"steady": 0.0}
        details = {}
        corrected_rebound = rebound
        if not legacy:
            expected = _exp_finite(log(prev.latency_ms) + log_ratio, "expected_latency")
            tau_val = _exp_finite(log_tau[i], "tau")
            eps = _expm1_finite(log_tau[i] - log_tau[i - 1], "excess_ratio")
            env = _expm1_finite(log_tau[i] - best_log_tau, "excess_env")
            best_log_tau = min(best_log_tau, log_tau[i])
            regime = "SUB_RIDGE"
            if roofline and roofline.compute_ms(p.batch) > traffic[i] / (roofline.dram_gbs * 1e6):
                prev_memory = traffic[i - 1] / (roofline.dram_gbs * 1e6)
                regime = "RIDGE_CROSSING" if roofline.compute_ms(prev.batch) < prev_memory else "COMPUTE_BOUND"
            delta_ms = p.latency_ms - expected
            if not isfinite(delta_ms):
                raise ValueError("non-finite delta_ms")
            details = dict(normalized_bw_drop=loss, excess_ratio=eps, delta_ms=delta_ms,
                           regime=regime, excess_env=env, tau=tau_val)
            reason = "subridge_excess" if regime == "SUB_RIDGE" else "excess_step"
            scores["first_interval" if i == 1 else reason] = max(0., eps) / excess_step_scale
            if traffic_chord or regime == "SUB_RIDGE":
                scores["envelope_excess"] = max(0., env) / env_excess_scale
            if rebound is not None:
                corrected_rebound = _expm1_finite(log_rebound_ratio - intervals[i + 1][1], "corrected_rebound")
                alpha = step / (log(points[i + 1].batch) - log(prev.batch))
                chord = (log_tau[i] - (1 - alpha) * log_tau[i - 1]
                         - alpha * log_tau[i + 1])
                scores["chord_excess"] = max(0., chord) / chord_scale
                details.update(chord_excess=chord, chord_score=scores["chord_excess"])
        if i >= 2:
            jump = excess - findings[-1].excess_slope
            scores["slope_jump"] = jump / excess_slope_scale
            if legacy and loss > 0 and findings[-1].bw_drop > 0:
                scores["excess_slope"] = excess / excess_slope_scale
        if corrected_rebound is not None and corrected_rebound > vnotch_rebound_min:
            scores["v_notch"] = loss / vnotch_drop_scale
        if rebound is None and loss > bmax_cliff_drop:
            scores["bmax_cliff"] = loss / bmax_cliff_scale
        reason = max(scores, key=scores.get)
        score = scores[reason]
        if not isfinite(score):
            raise ValueError("non-finite kink score")
        findings.append(KinkFinding(p.batch, i, score, score >= threshold, excess,
                                    measured, roof, bw_drop, rebound, reason, **details))
    return KinkReport(first.label, tuple(findings), tuple(f.batch for f in findings if f.flagged))


@dataclass(frozen=True, slots=True)
class BenchmarkTabAudit:
    platform_id: str
    hardware: str
    tab_label: str
    precision: str
    context: str
    skipped: bool
    skip_reason: str
    batches: tuple[int, ...]
    latencies_ms: tuple[float, ...]
    report: KinkReport | None
    max_score: float
    flagged_batches: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BenchmarkAuditSummary:
    path: str
    total_tabs: int
    audited_tabs: int
    skipped_tabs: int
    flagged_tabs: int
    tabs: tuple[BenchmarkTabAudit, ...]


# Sustained GB/s, TOP/s, fixed decode overhead in ms. These snapshots
# deliberately do not depend on the installed backend or calibration tables.
_AUDIT_HARDWARE = {
    "amd": (4525., 600., .25),
    "blackwell": (917., 240., .35),
    "ada": (300., 108., .40),
    "apple": (819., 132., .35),
    "tpu": (1600., 459., .20),
}

# Executed layers, hidden width, FFN width, Q/KV heads, head width,
# vocabulary, routed experts, experts per token.
_AUDIT_DIMS = {
    "Qwen3-8B": (36, 4096, 12288, 32, 8, 128, 151936, 0, 0),
    "Qwen3-30B-A3B": (48, 2048, 768, 32, 4, 128, 151936, 128, 8),
    "Llama-3-8B": (32, 4096, 14336, 32, 8, 128, 128256, 0, 0),
    "Mistral-Small-3.1-24B": (40, 5120, 32768, 32, 8, 128, 131072, 0, 0),
    "GPT-OSS-20B": (24, 2880, 2880, 64, 8, 64, 201088, 32, 4),
    "Inkling-2-Mini": (48, 2304, 1152, 24, 8, 128, 200058, 128, 8),
    "Gemma-3-12B-IT": (48, 3840, 15360, 16, 8, 256, 262208, 0, 0),
}


def _benchmark_roof(platform, label, precision, context):
    bw, tops, overhead = _AUDIT_HARDWARE.get(platform, (1000., 100., .30))
    hardware = dict(dram_gbs=bw, tops_sust=tops, overhead_ms=overhead,
                    smooth_ridge_rho=DEFAULT_SMOOTH_RIDGE_RHO)
    model = label.split(" (")[0]
    bpe = {"BF16": 2., "AWQ": .52, "MXFP4": .53125}.get(precision, .5625)
    length = 64 if "short ctx" in context else 1024
    shared = expert = experts = top = extra_bytes = 0
    if model in _AUDIT_DIMS:
        layers, d, f, heads, kv, hd, vocab, experts, top = _AUDIT_DIMS[model]
        attn = 2 * d * hd * (heads + kv) * layers
        ffn = 3 * d * f * layers
        base = attn + vocab * d + layers * d * experts
        if experts:
            expert = ffn
        else:
            base += ffn
        if model == "GPT-OSS-20B":
            # Only the expert matrices are MXFP4. Every other layer
            # attends within a 128-token window.
            extra_bytes = base * (2 - bpe)
            length = (length + min(length, 128)) // 2
        if model == "Inkling-2-Mini":
            # Dense attn & head panels are INT8 (1.03125 B/elem), routers BF16,
            # and layers 20..23 (4 of 48 executed layers) use MXFP8 experts (1.03125 B/elem).
            dense_i8 = attn + vocab * d
            routers_bf16 = layers * d * experts
            exp_bpe = (44 * .5625 + 4 * 1.03125) / 48.0
            kv_bytes = 4 * layers * kv * hd
            attn_ops = 4 * layers * heads * hd * length
            return RooflineParams(
                **hardware,
                base_bytes=dense_i8 * 1.03125 + routers_bf16 * 2.0,
                expert_ffn_bytes=ffn * exp_bpe,
                num_experts=experts, top_k=top, routing_mode="static_balanced",
                context=length, kv_bytes_per_token=kv_bytes,
                flops_per_token=2 * (base + top * ffn) + attn_ops)
        if "FP32 routers" in label:
            extra_bytes += layers * d * experts * (4 - bpe)
        kv_bytes = 4 * layers * kv * hd
        attn_ops = 4 * layers * heads * hd * length
    elif model == "DeepSeek-V2-Lite-Chat":
        # MLA stores the latent plus the shared rotary key. Layer zero
        # has a dense FFN, followed by 26 routed layers with two shared experts.
        d, layers, heads, latent, rope = 2048, 27, 16, 512, 64
        experts, top = 64, 6
        attn = d * heads * (192 + 128) + d * (latent + rope) + latent * heads * 256
        base = layers * attn + d * 102400 + 3 * d * 10944 + 26 * d * experts
        expert = 26 * 3 * d * 1408
        shared = 2 * expert
        kv_bytes = 2 * layers * (latent + rope)
        attn_ops = 2 * layers * heads * (2 * latent + rope) * length
    elif model == "Codestral-Mamba-7B":
        # Mamba-2 has fixed-size recurrent and causal convolution state.
        layers, d, inner, groups, state = 64, 4096, 8192, 8, 128
        conv = inner + 2 * groups * state
        base = layers * (d * (2 * inner + conv + 128) + 4 * conv) + d * 32768
        return RooflineParams(**hardware, base_bytes=2 * base, flops_per_token=2 * base,
                              bytes_per_token=4 * layers * (inner * state + 4 * conv))
    else:
        # Unknown dimensions give no evidence for a non-flat roof.
        return RooflineParams(**hardware, base_bytes=1.)
    return RooflineParams(
        **hardware, base_bytes=base * bpe + extra_bytes, expert_ffn_bytes=expert * bpe,
        shared_expert_bytes=shared * bpe, num_experts=experts, top_k=top,
        routing_mode="static_balanced" if experts else "dense",
        context=length, kv_bytes_per_token=kv_bytes,
        flops_per_token=2 * (base + shared + top * expert) + attn_ops)


def _point_latency_ms(pt) -> float | None:
    ms = pt.get("ms")
    if ms is not None:
        if type(ms) not in (int, float) or not isfinite(ms) or ms <= 0:
            return None
        return float(ms)
    x = pt.get("x")
    if type(x) not in (int, float) or not isfinite(x) or x <= 0:
        return None
    return 1000.0 / float(x)


def audit_benchmarks_json(path: str | Path) -> BenchmarkAuditSummary:
    """Score Selkie series using a common physical bandwidth definition."""
    tabs = []
    for platform in json.loads(Path(path).read_text(encoding="utf-8"))["pareto_platforms"]:
        for tab in platform["tabs"]:
            series = next((s for s in tab["series"] if s.get("style") == "selkie"), None)
            label = tab["label"]
            if series is None:
                tabs.append(BenchmarkTabAudit(
                    platform["id"], platform["hardware"], label, "", "",
                    True, "missing_selkie_series", (), (), None, 0., ()))
                continue
            precision, context = series.get("precision", ""), series.get("context", "")
            raw_rows = series.get("points", ())
            if any(type(p.get("c")) is not int or p.get("c", 0) < 1 for p in raw_rows):
                tabs.append(BenchmarkTabAudit(
                    platform["id"], platform["hardware"], label, precision, context,
                    True, "invalid_measurements", (), (), None, 0., ()))
                continue
            rows = sorted(raw_rows, key=lambda p: p["c"])
            batches = tuple(p["c"] for p in rows)
            raw_times = tuple(_point_latency_ms(p) for p in rows)
            if any(t is None for t in raw_times):
                tabs.append(BenchmarkTabAudit(
                    platform["id"], platform["hardware"], label, precision, context,
                    True, "invalid_measurements", batches, (), None, 0., ()))
                continue
            times = tuple(t for t in raw_times if t is not None)
            report = None
            skip_reason = ""
            if len(rows) < 2:
                skip_reason = "single_point"
            elif len(set(batches)) != len(batches):
                skip_reason = "invalid_measurements"
            else:
                roof = _benchmark_roof(platform["id"], label, precision, context)
                points = [ParetoPoint(b, t, roof.traffic_bytes(b) / (t * 1e6), label=label)
                          for b, t in zip(batches, times)]
                report = detect_pareto_kinks(points, roofline=roof, policy="traffic_chord")
            tabs.append(BenchmarkTabAudit(
                platform["id"], platform["hardware"], label, precision, context,
                report is None, skip_reason, batches, times, report,
                max(f.score for f in report.findings) if report else 0.,
                report.flagged_batches if report else ()))
    skipped = sum(t.skipped for t in tabs)
    return BenchmarkAuditSummary(str(path), len(tabs), len(tabs) - skipped, skipped,
                                 sum(bool(t.flagged_batches) for t in tabs), tuple(tabs))
