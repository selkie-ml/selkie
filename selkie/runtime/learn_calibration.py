"""Tier-0 physical calibration. Absolute centers never enter the v1 Huber coreset."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import math
from statistics import mean, median
import time

import numpy as np

from ..counters import _record_failures, counter_dram_ceiling, timing_quality, update_cusum_drift
from ..learn_math import check_digest, digest_json
from ..representation_contracts import RepresentationFit, RepresentationRegime
from ..target import CusumDriftState, TargetProfile, directional_memory_us, replace_profile_consistent
from .learn_artifacts import physical_roof_plan
from .learn_contracts import (Admission, CHANNELS, CHANNEL_FIELDS, DAY_NS, EXPIRE_NS,
                              CalibrationProvenance, ChannelDecision, channel_digest, channel_freshness,
                              PhysicalCache, PhysicalCeilings, PhysicalFit, PhysicalGeneration,
                              RoofPacket, model_digest, physical_regime_digest, validate_regime_payload)
from .learn_fit import (_safe, apply_physical, nuisance_adjusted_fisher, physical_priors,
                        roof_environment, stock_digest)
from .learn_store import LearnStore


_RATES = CHANNEL_FIELDS["bw"][:2]
_TURNAROUND = CHANNEL_FIELDS["bw"][2]
CalibrationProfile = PhysicalFit


def v2_topology_digest(device, *, parent_uuid=None, mig_uuid=None, partition_profile=None,
                       l2_bytes=None, ram_bytes=None, topology=None, clock_policy=None,
                       power_limit_bucket=None):
    if isinstance(device, TargetProfile):
        l2_bytes = device.cache_bytes if l2_bytes is None else l2_bytes
        ram_bytes = device.ram_bytes if ram_bytes is None else ram_bytes
        device = device.key
    arch = device.arch.lower()
    if arch.startswith("sm"):
        arch = arch.replace("_", "").removesuffix("a")
    return digest_json(dict(schema=2, backend=device.backend, device_uuid=device.device_uuid,
        parent_uuid=parent_uuid, mig_uuid=mig_uuid, partition=device.partition,
        partition_profile=partition_profile, arch=arch, cores=device.cores, dies=device.dies,
        l2_bytes=l2_bytes, ram_bytes=ram_bytes, os_build=device.os_build, topology=topology,
        clock_policy=clock_policy, power_limit_bucket=power_limit_bucket))


def resolve_physical_ceilings(profile, *, identity=None, sku=None, device_ceilings=None) -> PhysicalCeilings:
    topo = v2_topology_digest(identity.profile if identity else profile)
    if device_ceilings is not None:
        if (not isinstance(device_ceilings, PhysicalCeilings) or device_ceilings.source != "device"
                or device_ceilings.topology_digest != topo):
            raise ValueError("unverified device ceiling")
        return device_ceilings
    name = sku if isinstance(sku, str) else profile.key.sku
    read, write, source = counter_dram_ceiling(name, profile.key.partition)
    return PhysicalCeilings(read, write, source, topo, digest_json((name, read, write, source)))


def physical_bounds_v2(profile, ceilings=None, *, backend=None, regime=None):
    """Absolute bounds. A missing BW interval disables that channel."""
    ceilings = ceilings or resolve_physical_ceilings(profile)
    backend = backend or ("tpu_pallas" if profile.tpu else profile.key.backend)
    scale = 1.03
    graph, direct, drain = (.005, 20.), (.05, 200.), (.005, 100.)
    if backend == "tpu_pallas":
        graph, direct, drain = (.005, 500.), (.05, 5000.), (.005, 1000.)
        if (regime or {}).get("dma_slots") == 4 and profile.key.arch == "v6e":
            scale = 1.10
    elif backend in ("cpu_sme", "host_cpu"):
        graph, direct, drain = (.0001, 50.), (.0001, 1000.), (.0001, 200.)
    bounds = dict(graphed_issue_us=graph, direct_launch_us=direct, serial_drain_us=drain)
    for field in _RATES:
        ceiling = getattr(ceilings, field)
        bounds[field] = None if ceiling is None else (.20 * ceiling, scale * ceiling)
    return bounds


def calibration_regime(identity, implementation_digest, payload=None, *, device_ceilings=None):
    ceiling = resolve_physical_ceilings(identity.profile, identity=identity, device_ceilings=device_ceilings)
    attrs = validate_regime_payload(payload or {}, identity.profile.key.backend)
    return physical_regime_digest(identity.key.digest, digest_json(identity.sku.to_dict()),
                                  stock_digest(identity.profile), ceiling, implementation_digest, attrs)


def representation_regime(regime: RepresentationRegime) -> str:
    """Identity for representation evidence, downstream of physical admission."""
    return regime.canonical_digest()


def admit_representation_fit(fit: RepresentationFit, *, regime: RepresentationRegime,
                             implementation_digest: str, now_ns=None) -> RepresentationFit:
    fit.to_dict()
    if (fit.regime_digest != representation_regime(regime)
            or fit.implementation_digest != implementation_digest or not fit.evidence_digest
            or fit.expires_ns <= (time.time_ns() if now_ns is None else now_ns)
            or len(dict(fit.params)) != len(fit.params)
            or fit.decision == "enabled" and not (fit.train_groups and fit.holdout_groups)):
        raise ValueError("invalid or stale representation evidence")
    return fit


def predict_memory_us(profile, read_bytes, write_bytes, *, intercept_us=0.):
    """Price the held-out byte counts using the deployed profile and fitted timer intercept."""
    return intercept_us + directional_memory_us(read_bytes, write_bytes, profile.dram_read_gbs,
                                                profile.dram_write_gbs, profile.rw_turnaround_us_per_gb)


def build_provenance(fit=None, *, namespace_digest=None, stale=False, reasons=(), env_flags=()):
    channels = fit.channels if fit else ()
    state = ("PRIOR_FALLBACK_DEGRADED" if not channels else "STALE_CACHED" if stale else
             "FULL_CALIBRATED" if channels == CHANNELS else "PARTIAL_CALIBRATED")
    if fit:
        namespace_digest = fit.key_digest
        reasons = (*reasons, *(r for d in fit.decisions for r in d.reasons))
        if not fit.persistable:
            env_flags = (*env_flags, "EPHEMERAL")
    return CalibrationProvenance(state, channels, tuple(dict.fromkeys(env_flags)),
                                 namespace_digest or digest_json(None), tuple(dict.fromkeys(reasons)))


@dataclass(frozen=True)
class _Row:
    sample: object
    block: str
    mode: str
    read: int
    write: int
    launches: int
    barriers: int
    sigma: float
    quality: str | None

    @property
    def y(self):
        return self.sample.duration_us

    @property
    def traffic(self):
        return self.read + self.write


def _cold_rotation(request, attrs, read, write, minimum):
    """Check reuse distance for round-robin slots in separate read/write arenas."""
    arena = attrs.get("arena_bytes")
    slots = attrs.get("rotation_slots")
    stride = max(read, write)
    return (attrs.get("streaming_proof") is True and minimum > 0 and
            type(arena) is int and arena == request.arena_bytes and type(slots) is int and slots >= 2 and
            slots == (request.rotation_slots or arena // stride) and
            slots * stride <= arena and (slots - 1) * stride >= minimum)


def _row(sample, identity, regime, request, v2):
    a = sample.static_attrs
    if (not sample.sku.matches(identity.sku) or sample.tier != "tier0_calibration" or
            sample.diagnostic_only or sample.parity_ok is not True or a.get("diagnostic_only") or
            a.get("provenance") == "diagnostic_only_synthetic_sync" or any(_record_failures(sample))):
        raise ValueError("INVALID_TIER0")
    if (sample.kernel_class not in ("stream", "dense_stream") or
            any(a.get(k) is not True for k in ("pure", "synthetic", "flush_ok")) or
            any(a.get(k, 0) for k in ("ops", "flops", "matrix_ops", "gather_bytes", "kv_bytes")) or
            a.get("regime_digest", regime) != regime or not sample.duration_us or
            sample.anchor_drift_pct is None or sample.perturbation_pct is None or len(sample.raw_us) < 3):
        raise ValueError("INCOMPLETE_PROOF")
    stats = timing_quality(sample.raw_us)
    if (not math.isclose(median(sample.raw_us), sample.duration_us, rel_tol=1e-6) or
            any(getattr(sample, k) is not None and not math.isclose(getattr(sample, k), v, abs_tol=1e-5)
                for k, v in stats.items())):
        raise ValueError("INCONSISTENT_TIMING")
    default = "direct" if identity.sku.vendor in ("nvidia", "amd") else "device"
    mode = a.get("dispatch_mode", default)
    if (mode not in ("direct", "graphed", "device")
            or a.get("timer_domain", "device") not in ("device", "host_wall")):
        raise ValueError("INVALID_DISPATCH")
    launches = a.get("launches", a.get(mode + "_launches"))
    read, write, barriers, flush = (a.get(k, 0) for k in ("read_bytes", "write_bytes", "barriers", "flush_bytes"))
    if (any(type(v) is not int or v < 0 for v in (launches, read, write, barriers, flush)) or
            not launches or any(a.get(m + "_launches", n) != n for m, n in (
                ("direct", launches if mode == "direct" else 0), ("graphed", launches if mode == "graphed" else 0)))):
        raise ValueError("INVALID_WORK")
    channel = ("bw" if read + write else "drain" if barriers else
               "direct_launch" if mode == "direct" else "graphed_issue")
    if a.get("channel", channel) != channel and not (not barriers and not read + write and a.get("channel") == "drain"):
        raise ValueError("INVALID_CHANNEL")
    drift = abs(sample.anchor_drift_pct) / 100
    if drift > .10:
        raise ValueError("ANCHOR_DRIFT")
    iqr, tail = stats["iqr_over_median"], stats["p95_over_median"]
    bw = channel == "bw"
    sigma = math.sqrt((.01 if bw else .03)**2 + (iqr/1.349)**2 + .5*max(0., tail-1.04)**2 + drift**2)
    quality = None
    if abs(sample.perturbation_pct) > 2 or len(sample.raw_us) < (9 if v2 else 5):
        quality = "INSUFFICIENT_QUALITY"
    elif iqr > (.12 if bw else .25) or tail > (1.20 if bw else 1.45):
        quality = "NOISY_CHANNEL"
    elif bw:
        size = 2 * sample.sku.l2_bytes
        if v2 and request.cold_proof == "rotating_arena":
            cold = _cold_rotation(request, a, read, write, size)
        elif v2 and request.cold_proof == "streaming":
            span = a.get("streaming_bytes")
            cold = (identity.profile.tpu and a.get("streaming_proof") is True and
                    type(span) is int and span >= max(size, read + write))
        else:
            cold = size and min(read + write, flush) >= size
        if not cold:
            quality = "INSUFFICIENT_FLUSH"
    if a.get("graph_kind") in ("forkjoin_4lane", "serial_1x1_cap"):
        serial = a["graph_kind"] == "serial_1x1_cap"
        lanes = 1 if serial else 4
        if (mode != "graphed" or bw or launches <= lanes or a.get("lanes") != lanes or
                a.get("nodes") != launches or a.get("edges") != launches - lanes or
                barriers != (launches - 1 if serial else 0)):
            quality = "INVALID_GRAPH_GEOMETRY"
    block = a.get("block_id", "0")
    if type(block) not in (str, int) or not str(block).strip():
        raise ValueError("INVALID_BLOCK")
    return _Row(sample, str(block), mode, read, write, launches, barriers, sigma, quality)


def _wls(rows, x, *, intercept=True, offset=0., offset_sigma=0.):
    """Fit in column-normalized units and test information after removing nuisance."""
    X = np.array(x, float)
    y = np.array([r.y for r in rows])
    noise = np.hypot(np.array([r.sigma for r in rows]) * y, offset_sigma)
    nuisance = np.ones((len(rows), int(intercept)))
    A = np.column_stack((X, nuisance))
    scales = np.maximum(1., np.linalg.norm(A, axis=0))
    beta, _, rank, _ = np.linalg.lstsq(A / scales / noise[:, None], (y-offset) / noise, rcond=1e-10)
    beta /= scales
    slopes = beta[:X.shape[1]]
    if rank != len(beta) or not np.isfinite(beta).all() or min(slopes) <= 0:
        raise ValueError("UNIDENTIFIABLE_ROOF")
    _, info = nuisance_adjusted_fisher(X * slopes, nuisance, noise**2, np.ones(len(slopes)))
    if not math.isfinite(info) or info < 1:
        raise ValueError("INSUFFICIENT_INFORMATION")
    return slopes, float(beta[-1]) if intercept else offset, info


def _bw_design(rows, *, turnaround=False):
    rates = [(r.read / 1000, r.write / 1000) for r in rows]
    if turnaround:
        return [(*pair, min(r.read, r.write) / 1e9) for pair, r in zip(rates, rows)]
    return rates


def _turnaround_fits(rows, blocks):
    """Use one identifiable model across blocks, selected on training data alone."""
    fits = {}
    for block in blocks:
        part = [r for r in rows if r.block == block]
        if len(part) < 4 or not any(r.read and r.write for r in part):
            return {}
        try:
            result = _wls(part, _bw_design(part, turnaround=True))
        except (ValueError, np.linalg.LinAlgError):
            return {}
        slopes, _, _ = result
        if slopes[2] > 1e5 or not np.isfinite(1 / slopes[:2]).all():
            return {}
        fits[block] = result
    return fits


def _issue(rows):
    return _wls(rows, [(r.launches,) for r in rows])


def _tight(row):
    stats = timing_quality(row.sample.raw_us)
    return not row.quality and stats["iqr_over_median"] <= .03 and stats["p95_over_median"] <= 1.06


def _stream_anchor(rows, controls, held, profile):
    # Only the fixed P0..P6 plan can borrow the separately measured time
    # offset. Never use a validation row to complete a deficient design.
    if not rows:
        raise ValueError("NO_HOLDOUT")
    plan = physical_roof_plan(rows[0].sample.sku.l2_bytes)
    def signature(r):
        return r.launches, r.barriers, r.read, r.write
    for actual, expected in ((controls, plan[:2]), (rows, plan[3:5]), (held, plan[5:])):
        if sorted(map(signature, actual)) != sorted((p.launches, p.barriers, p.read_bytes, p.write_bytes)
                                                     for p in expected):
            raise ValueError("UNIDENTIFIABLE_ROOF")
    fastest = min(r.y for r in rows)
    if all(map(_tight, controls)):
        try:
            slopes, header, _ = _issue(controls)
            offset = float(header + rows[0].launches * slopes[0])
            if 0 <= offset <= .1 * fastest:
                return offset, header, 0.
        except (ValueError, np.linalg.LinAlgError):
            pass  # The independent stream estimate can still use the stock launch.
    launch = ((profile.direct_launch_us or profile.knowledge.sync.eager_dispatch_us)
              if rows[0].mode == "direct" else profile.issue_us)
    offset = min(rows[0].launches * launch, .1 * fastest)
    return offset, None, max(offset, .01 * fastest)


def _matched(rows, controls):
    def key(r):
        return r.launches, r.sample.static_attrs.get("anchor_id"), r.sample.static_attrs.get("timer_domain")
    result = []
    for r in rows:
        matches = [c for c in controls if key(c) == key(r)]
        if len(matches) != 1 or matches[0].quality:
            raise ValueError("UNMATCHED_DRAIN")
        serial = r.sample.static_attrs.get("graph_kind") == "serial_1x1_cap"
        fork = matches[0].sample.static_attrs.get("graph_kind") == "forkjoin_4lane"
        if serial != fork:
            raise ValueError("UNMATCHED_GRAPH")
        result.append(matches[0].y)
    return result


def _groups(rows, predictions):
    errors = defaultdict(list)
    for r, predicted in zip(rows, predictions, strict=True):
        errors[r.sample.group_id].append(abs(float(predicted) / r.y - 1))
    return [mean(values) for values in errors.values()]


def _fit_channel(channel, train, held, profile, incumbent, bounds, evidence, now, packet, drift, contention,
                 *, strict_v2=None):
    bw, drain = channel == "bw", channel == "drain"
    def member(r):
        if bw:
            return bool(r.traffic)
        if drain:
            return not r.traffic and bool(r.barriers)
        return not r.traffic and not r.barriers and r.mode == (
            "direct" if channel == "direct_launch" else "graphed")
    rows = [r for r in train if member(r)]
    valid = [r for r in held if member(r)]
    if not rows:
        raise ValueError("MISSING_" + channel.upper())
    modes = {r.mode for r in rows + valid}
    if len(modes) != 1 or bw and len({(r.launches, r.barriers) for r in rows + valid}) != 1:
        raise ValueError("INCONSISTENT_GEOMETRY")
    mode = modes.pop()
    if len({r.sample.static_attrs.get("timer_domain", "device") for r in rows + valid}) != 1:
        raise ValueError("INCONSISTENT_TIMER")
    kind = None
    if drain:
        diagnostics = packet.launch_diagnostics
        kinds = {r.sample.static_attrs.get("drain_kind") or
                 (diagnostics and diagnostics.drain_kind) or "incremental" for r in rows + valid}
        if len(kinds) != 1 or not kinds <= {"incremental", "total_step"}:
            raise ValueError("DRAIN_CONVENTION")
        kind = kinds.pop()
    blocks = sorted({r.block for r in rows})
    if any(r.block not in blocks for r in valid):
        raise ValueError("UNMATCHED_HOLDOUT")
    v2 = packet.schema.endswith(".v2") if strict_v2 is None else bool(strict_v2)
    if v2 and len({r.sample.group_id for r in rows + valid}) != len(rows + valid):
        raise ValueError("DUPLICATE_GROUP")
    durable = not v2 or len(blocks) >= 3
    estimates, infos, checks = [], [], []
    turnaround = _turnaround_fits(rows, blocks) if bw else {}
    for block in blocks:
        part = [r for r in rows if r.block == block]
        test = [r for r in valid if r.block == block]
        controls = [r for r in train if r.block == block and not r.traffic and not r.barriers and r.mode == mode]
        streams = [r for r in train if r.block == block and r.traffic and r.mode == mode]
        mixed = [r for r in held if r.block == block and r.traffic and r.mode == mode]
        if drain and not test:
            raise ValueError("NO_BARRIER_HOLDOUT")
        contrast = not test and not bw and not drain and bool(mixed)
        if contrast:
            test = mixed
        if not test:
            raise ValueError("NO_HOLDOUT")
        held_controls = [r for r in held if r.block == block and r.mode == mode
                         and not r.traffic and not r.barriers]
        used = part + test
        if drain:
            used += controls + held_controls
        elif contrast:
            used += streams
        elif bw and len(part) == 2 and all(map(_tight, controls)):
            used += controls
        for r in used:
            if r.quality:
                raise ValueError(r.quality)
            if v2 and (len(r.sample.raw_us) < 15 or not _tight(r)):
                durable = False
        if bw:
            if turnaround:
                slopes, base, info = turnaround[block]
            else:
                anchored = len(part) == 2
                offset, _, sigma = _stream_anchor(part, controls, test, profile) if anchored else (0., None, 0.)
                slopes, base, info = _wls(part, _bw_design(part), intercept=not anchored,
                                          offset=offset, offset_sigma=sigma)
            values = np.r_[1 / slopes[:2], slopes[2:]]
            design = None
        elif drain:
            matched = np.asarray(_matched(part, controls))
            base = np.asarray(_matched(test, held_controls))
            if kind == "total_step":
                issue = _issue(controls)[0][0]
                matched -= issue * np.array([r.barriers for r in part])
                base -= issue * np.array([r.barriers for r in test])
            # Serial and fork/join graphs can have different fixed replay costs.
            differential = mode == "graphed" and kind == "incremental" and (
                len({r.barriers for r in part}) > 1 or
                any(r.sample.static_attrs.get("graph_kind") == "serial_1x1_cap" for r in part))
            values, delta, info = _wls(part, [(r.barriers,) for r in part],
                                       intercept=differential, offset=matched)
            if differential:
                base += delta
            design = np.array([(r.barriers,) for r in test])
        else:
            values, base, info = _issue(part)
            design = np.array([(r.launches,) for r in test])
        if contrast:
            if any(r.quality for r in streams):
                raise ValueError("INVALID_HOLDOUT")
            offset, header, _ = _stream_anchor(streams, controls, mixed, profile)
            if header is None:
                raise ValueError("NOISY_CONTROLS")
            rates, _, _ = _wls(streams, _bw_design(streams), intercept=False, offset=offset)
            base = np.asarray(_bw_design(test)) @ rates + header
            design = np.array([(r.launches,) for r in test])
        estimates.append(values)
        infos.append(info)
        checks.append((test, design, base))
    logs = np.log(estimates)
    spread_logs = logs
    if bw and turnaround:
        # Turnaround is a small residual. Check stability of the implied RW bandwidth.
        read, write, tau = np.asarray(estimates).T
        rw = 2.0 / (1.0 / read + 1.0 / write + tau / 1e6)
        spread_logs = np.log(np.column_stack((read, write, rw)))
    if np.max(np.ptp(spread_logs, axis=0)) > .06:
        raise ValueError("BLOCK_SPREAD")
    center = np.exp(np.median(logs, axis=0))
    names = _RATES if bw else CHANNEL_FIELDS[channel]
    stock = tuple(getattr(profile, k) for k in names)
    if drain and kind == "total_step":
        stock = (profile.serial_drain_us + (profile.knowledge.sync.eager_dispatch_us
                                          if mode == "direct" else profile.issue_us),)
    if channel == "graphed_issue" and center[0] + profile.knowledge.sync.serial_drain_us <= 0:
        raise ValueError("INCOMPATIBLE_SIGNED_DRAIN")
    prior = tuple(getattr(incumbent, k) for k in names) if incumbent and channel in incumbent.channels else None
    if drain and prior and (incumbent.drain_mode, incumbent.drain_kind) != (mode, kind):
        raise ValueError("DRAIN_CONVENTION")
    downshift = contention and any(old is not None and new < .95 * old
                                   for new, old in zip(center, prior or stock))
    for j, name in enumerate(names):
        if bounds[name] is None:
            raise ValueError("UNKNOWN_CEILING")
        lo, hi = bounds[name]
        if any(not lo <= v[j] <= hi for v in estimates):
            raise ValueError("OUT_OF_BOUNDS")
        if prior and not (drift or downshift) and abs(math.log(center[j] / prior[j])) > .06:
            raise ValueError("REFRESH_TRUST_REGION")
    old_turnaround = incumbent.rw_turnaround_us_per_gb if bw and prior else None
    if (turnaround and old_turnaround and not (drift or downshift) and
            abs(math.log(center[2] / old_turnaround)) > .06):
        raise ValueError("REFRESH_TRUST_REGION")

    def evaluate(vector, penalty=None):
        if vector is None or None in vector:
            return None
        if bw:
            deployed = replace_profile_consistent(
                profile, dram_read_gbs=float(vector[0]), dram_write_gbs=float(vector[1]),
                rw_turnaround_us_per_gb=penalty)
            return [err for group, _, base in checks for err in _groups(group, (
                predict_memory_us(deployed, r.read, r.write, intercept_us=base) for r in group))]
        return [err for group, x, base in checks for err in _groups(group, x @ vector + base)]

    penalty = float(center[2]) if turnaround else None
    errors = evaluate(center, penalty)
    previous = evaluate(prior, old_turnaround)
    baseline = evaluate(stock, profile.rw_turnaround_us_per_gb)
    if mean(errors) > .03 or max(errors) > .05:
        raise ValueError("HOLDOUT_ERROR")
    if baseline and mean(old - new for old, new in zip(baseline, errors)) <= 1e-9:
        raise ValueError("NO_VALIDATED_IMPROVEMENT")
    if old_turnaround is not None and not turnaround and not any(
            r.read and r.write for r in valid):
        raise ValueError("NO_TURNAROUND_HOLDOUT")
    if previous:
        diffs = [old - new for old, new in zip(previous, errors)]
        gain = mean(diffs)
        se = (math.sqrt(sum((d - gain) ** 2 for d in diffs) / (len(diffs) * (len(diffs) - 1)))
              if len(diffs) > 1 else 0.0)
        if gain <= max(1e-4, 1.645 * se) or any(e > old + .01 for e, old in zip(errors, previous)):
            raise ValueError("HOLDOUT_REGRESSION")
    reasons = tuple(reason for condition, reason in ((not durable, "DIAGNOSTIC_QUALITY"),
                    (drift, "ANCHOR_DRIFT"), (contention, "CONTENTION"),
                    (downshift, "CONTENDED_DOWNSHIFT")) if condition)
    decision = ChannelDecision(channel, True, reasons,
        len({r.sample.group_id for r in rows}), len(errors), min(infos),
        mean(baseline) if baseline else None, mean(previous) if previous else None,
        mean(errors), max(errors), evidence, now, now + EXPIRE_NS,
        packet.clock_core_mhz, packet.clock_memory_mhz,
        channel_digest(incumbent, channel) if prior else None)
    changes = dict(zip(names, map(float, center)))
    if bw:
        changes[_TURNAROUND] = penalty
    if drain:
        changes.update(drain_mode=mode, drain_kind=kind)
    return replace(decision, validated_model_digest=model_digest(decision, changes)), changes


def _reject(channel, reason):
    return ChannelDecision(channel, False, (reason,), 0, 0, None, None, None, None, None, None)


def admit_roof_channels(packet, *, identity, request, design, incumbent=None, now_ns=None) -> PhysicalFit:
    """Reject proof failures globally, then fit each declared channel independently."""
    profile = identity.profile
    key = identity.key.digest
    now = time.time_ns() if now_ns is None else now_ns
    regime = digest_json(None)
    evidence = digest_json(None)
    values = dict.fromkeys([name for fields in CHANNEL_FIELDS.values() for name in fields] + ["drain_mode", "drain_kind"])
    decisions = []
    persistable = True
    payload = ceilings = None
    try:
        if type(packet) is not RoofPacket or not _safe(packet.safety):
            raise ValueError("SAFETY_FAILED")
        device = packet.ceilings if packet.ceilings and packet.ceilings.source == "device" else None
        ceilings = resolve_physical_ceilings(profile, identity=identity, device_ceilings=device)
        if packet.ceilings and packet.ceilings != ceilings:
            raise ValueError("CEILING_MISMATCH")
        regime = calibration_regime(identity, request.implementation_digest, packet.regime_payload,
                                    device_ceilings=device)
        payload = {**(packet.regime_payload or {}), "implementation_digest": request.implementation_digest}
        if (identity.sku.n_cores != profile.key.cores or identity.sku.l2_bytes != (profile.cache_bytes or 0)
                or identity.sku.arch.replace("_", "").removesuffix("a") !=
                profile.key.arch.replace("_", "").removesuffix("a")):
            raise ValueError("DEVICE_MISMATCH")
        if (not key == packet.key_digest == packet.safety.context_digest == request.key_digest == design.key_digest
                or not design.design_digest == packet.design_digest == request.design_digest
                or design.physical_priors != physical_priors(profile)
                or packet.implementation_digest != check_digest(request.implementation_digest)
                or request.regime_digest not in (None, regime)
                or packet.regime_digest not in (None, regime)
                or packet.schema.endswith(".v2") and request.regime_digest and packet.regime_digest != regime):
            raise ValueError("IDENTITY_MISMATCH")
        if not packet.training or not packet.validation or (
                {r.group_id for r in packet.training} & {r.group_id for r in packet.validation}):
            raise ValueError("INCOMPLETE_OR_OVERLAPPING_GROUPS")
        if incumbent and (incumbent.key_digest != key or incumbent.design_digest != design.design_digest or
                          incumbent.stock_profile_digest != stock_digest(profile)):
            raise ValueError("INCUMBENT_MISMATCH")
        if incumbent and incumbent.regime_digest != regime:
            incumbent = None
        bounds = physical_bounds_v2(profile, ceilings, regime=payload)
        strict_v2 = request.schema.endswith(".v2") or packet.schema.endswith(".v2")
        samples = packet.training + packet.validation
        rows = [_row(s, identity, regime, request, strict_v2) for s in samples]
        train, held = rows[:len(packet.training)], rows[len(packet.training):]
        evidence = digest_json((regime, ceilings.to_dict(), len(train), [s.to_dict() for s in samples]))
        drift, contention = roof_environment(packet)
        # Throttled observations can describe the current session but cannot
        # establish a durable center or constrain the next clean acquisition.
        persistable = not drift and not contention and profile.key.backend != "synthetic"
        for channel in CHANNELS:
            if any(channels and channel not in channels for channels in (request.channels, packet.channels)):
                decisions.append(_reject(channel, "NOT_REQUESTED"))
                continue
            try:
                decision, updates = _fit_channel(channel, train, held, profile, incumbent, bounds,
                                                  evidence, now, packet, drift, contention,
                                                  strict_v2=strict_v2)
                values.update(updates)
                decisions.append(decision)
                if decision.reasons:
                    persistable = False
            except (ValueError, np.linalg.LinAlgError) as exc:
                decisions.append(_reject(channel, str(exc)))
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as exc:
        decisions = [_reject(c, str(exc) or "INVALID_PACKET") for c in CHANNELS]
        persistable = False
    fit = PhysicalFit(key, design.design_digest, stock_digest(profile), regime, evidence,
                      **values, **{d.channel + "_accepted": d.accepted for d in decisions},
                      decisions=tuple(decisions), regime_payload=payload, ceilings=ceilings,
                      regime_identity_digest=digest_json(identity.sku.to_dict()),
                      persistable=persistable and any(d.accepted for d in decisions))
    return replace(fit, provenance=build_provenance(fit))


def admit_calibration(packet, *, identity, request, design) -> Admission:
    fit = admit_roof_channels(packet, identity=identity, request=request, design=design)
    info = min((d.information_min for d in fit.decisions if d.accepted), default=None)
    return Admission(bool(fit.channels), "physical" if fit.channels else "diagnostic",
                     fit.provenance.reasons, info, None)


def apply_calibration(target_profile, calibration) -> TargetProfile:
    return apply_physical(target_profile, calibration)


_ENV_NON_DURABLE = frozenset(("ANCHOR_DRIFT", "CONTENTION", "CONTENDED_DOWNSHIFT", "PROVIDER_DIAGNOSTIC"))


def durable_fit(fit: PhysicalFit | None) -> PhysicalFit | None:
    """Extract only clean durable channels so diagnostic-only sibling channels cannot block disk persistence."""
    if fit is None or not fit.channels:
        return None
    if fit.persistable:
        return fit
    if fit.provenance and any(r in _ENV_NON_DURABLE for r in fit.provenance.reasons):
        return None
    if any(r in _ENV_NON_DURABLE for d in fit.decisions for r in d.reasons):
        return None
    changes, decisions = {}, []
    for d in fit.decisions:
        if d.accepted and d.reasons:
            changes[d.channel + "_accepted"] = False
            changes.update(dict.fromkeys(CHANNEL_FIELDS[d.channel]))
            if d.channel == "drain":
                changes.update(drain_kind=None, drain_mode=None)
            d = _reject(d.channel, d.reasons[0])
        decisions.append(d)
    if not any(d.accepted for d in decisions):
        return None
    cleaned = replace(fit, provenance=None, decisions=tuple(decisions), persistable=True, **changes)
    return replace(cleaned, provenance=build_provenance(cleaned))


def apply_provider_decision(fit: PhysicalFit, diagnostics: dict | None) -> PhysicalFit:
    """Honor provider-side vetoes/downgrades while keeping core admission authoritative for acceptance."""
    if not diagnostics:
        return fit
    decision = diagnostics.get("decision")
    if decision is not None and decision not in ("enabled", "prediction_only", "diagnostic"):
        raise ValueError("invalid provider calibration decision")
    changes, decisions = {}, []
    for d in fit.decisions:
        if d.accepted and diagnostics.get(d.channel + "_accepted") is False:
            changes[d.channel + "_accepted"] = False
            changes.update(dict.fromkeys(CHANNEL_FIELDS[d.channel]))
            if d.channel == "drain":
                changes.update(drain_kind=None, drain_mode=None)
            d = _reject(d.channel, "PROVIDER_REJECTED")
        elif d.accepted and decision == "diagnostic" and "PROVIDER_DIAGNOSTIC" not in d.reasons:
            d = replace(d, reasons=(*d.reasons, "PROVIDER_DIAGNOSTIC"))
        elif d.accepted and decision == "prediction_only" and "PROVIDER_PREDICTION_ONLY" not in d.reasons:
            d = replace(d, reasons=(*d.reasons, "PROVIDER_PREDICTION_ONLY"))
        decisions.append(d)
    persistable = fit.persistable and diagnostics.get("persistable") is not False and decision != "diagnostic"
    updated = replace(fit, provenance=None, decisions=tuple(decisions),
                      persistable=persistable and any(d.accepted for d in decisions), **changes)
    return replace(updated, provenance=build_provenance(updated))


def merge_channels(incumbent, candidate):
    """Overlay only accepted channels, preserving unrelated acquisition clocks."""
    if not incumbent or incumbent.regime_digest != candidate.regime_digest:
        return candidate
    if any(getattr(incumbent, k) != getattr(candidate, k) for k in
           ("key_digest", "design_digest", "stock_profile_digest")):
        raise ValueError("physical identity mismatch")
    if not candidate.channels:
        return incumbent
    decisions, values = [], {}
    for old, new in zip(incumbent.decisions, candidate.decisions):
        decisions.append(new if new.accepted else old)
        if old.accepted and not new.accepted:
            values[old.channel + "_accepted"] = True
            for field in CHANNEL_FIELDS[old.channel]:
                values[field] = getattr(incumbent, field)
            if old.channel == "drain":
                values.update(drain_kind=incumbent.drain_kind, drain_mode=incumbent.drain_mode)
    merged = replace(candidate, decisions=tuple(decisions), provenance=None,
                     persistable=candidate.persistable and incumbent.persistable, **values)
    stale = any(d.accepted and d.acquired_unix_ns is not None and
                time.time_ns() - d.acquired_unix_ns >= DAY_NS for d in merged.decisions)
    return replace(merged, provenance=build_provenance(merged, stale=stale))


def active_fit(cache, *, now_ns=None, clock_core_mhz=None, clock_memory_mhz=None):
    if not cache or not cache.current:
        return None
    fit = cache.current.fit
    states = channel_freshness(cache.current, now_ns=now_ns, clock_core_mhz=clock_core_mhz,
                               clock_memory_mhz=clock_memory_mhz)
    for channel, state in cache.drift:
        if state.status == "REGIME_RECALIBRATE":
            states[channel] = "expired"
    return _filter_fit(fit, states)


def active_overlay(fit, **clocks):
    """Check a RAM fit without constructing a persistable generation."""
    if fit is None:
        return None
    return _filter_fit(fit, channel_freshness(fit, **clocks))


def _filter_fit(fit, states):
    changes, decisions = {}, []
    for d in fit.decisions:
        if d.accepted and states[d.channel] == "expired":
            changes[d.channel + "_accepted"] = False
            changes.update(dict.fromkeys(CHANNEL_FIELDS[d.channel]))
            if d.channel == "drain":
                changes.update(drain_kind=None, drain_mode=None)
            d = _reject(d.channel, "STALE_REGIME")
        decisions.append(d)
    if changes:
        fit = replace(fit, provenance=None, decisions=tuple(decisions), **changes)
    if not fit.channels:
        return None
    provenance = build_provenance(fit, stale="stale" in states.values())
    return fit if provenance == fit.provenance else replace(fit, provenance=provenance)


def update_channel_drift(cache, channel, z_scores, **options):
    """Return the next CAS value. Drift-only updates preserve the rollback target."""
    states = dict(cache.drift)
    state = states.get(channel, CusumDriftState())
    if state.status == "REGIME_RECALIBRATE":
        raise ValueError("channel requires fresh calibration")
    states[channel] = update_cusum_drift(state, z_scores, **options).state
    generation = cache.generation + 1
    return replace(cache, generation=generation, current=replace(cache.current, generation=generation),
                   drift=tuple(sorted(states.items())))


def next_cache(old, fit, implementation_digest, *, packet=None, now_ns=None):
    now = time.time_ns() if now_ns is None else now_ns
    generation = old.generation + 1 if old else 1
    previous = old.current if old else None
    if previous and previous.fit.regime_digest != fit.regime_digest:
        previous = None
    telemetry = [getattr(packet, k, None) or getattr(previous, k, None)
                 for k in ("clock_core_mhz", "clock_memory_mhz", "temperature_c", "power_limit_w")]
    current = PhysicalGeneration(generation, fit, now, now + EXPIRE_NS, *telemetry,
                                 fit.evidence_digest, implementation_digest)
    drift = dict(old.drift) if old and previous else {}
    for decision in fit.decisions:
        if decision.accepted and decision.evidence_digest == fit.evidence_digest:
            drift[decision.channel] = CusumDriftState()
    previous_drift = old.drift if previous else ()
    if previous and previous.fit.evidence_digest == fit.evidence_digest:
        previous = old.previous
        previous_drift = old.previous_drift
    return PhysicalCache(fit.key_digest, generation, current, previous,
                         old.quarantined_digests if old else (), tuple(sorted(drift.items())),
                         previous_drift=previous_drift)


def load_calibration(identity, *, root, design_digest, implementation_digest,
                     device_ceilings=None) -> CalibrationProfile | None:
    with LearnStore.open(identity.key, root=root, readonly=True) as store:
        cache = store.read_physical()
    if cache and cache.current and cache.current.measurement_contract_digest == implementation_digest:
        fit = cache.current.fit
        if device_ceilings is None and fit.ceilings and fit.ceilings.source == "device":
            device_ceilings = fit.ceilings
        if (fit.design_digest == design_digest and fit.stock_profile_digest == stock_digest(identity.profile)
                and fit.regime_digest == calibration_regime(identity, implementation_digest, fit.regime_payload,
                                                             device_ceilings=device_ceilings)):
            return active_fit(cache)
    return None


def save_calibration(profile, *, root) -> None:
    """Publish a generation or an admitted fit carrying its probe digest."""
    if isinstance(profile, PhysicalGeneration):
        fit, implementation = profile.fit, profile.measurement_contract_digest
    else:
        fit = profile
        if not fit.persistable or not fit.channels:
            return
        implementation = check_digest((fit.regime_payload or {}).get("implementation_digest"))
    with LearnStore.open_physical(fit.key_digest, root=root) as store:
        old = store.read_physical()
        if isinstance(profile, PhysicalGeneration) and profile.generation != (old.generation if old else 0) + 1:
            raise ValueError("GENERATION_CHANGED")
        merged = merge_channels(active_fit(old), fit)
        new = next_cache(old, merged, implementation)
        if not store.compare_exchange_physical(new.generation - 1, new):
            raise RuntimeError("physical generation changed")
