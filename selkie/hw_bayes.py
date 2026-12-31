"""Log-normal hardware estimates, predictive checks and local profile resolution."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from .hw_catalog import PARAM_NAMES, CatalogMatch, HardwareCatalog, HardwarePrior
from .hw_characterize import CharacterizationResult, auto_characterize
from .hw_detect import HardwareProbeResult, detect_hardware
from .target import DeviceKey, TargetProfile, TPU_HARDWARE_PROFILES


_Noise = float | Mapping[str, float]
_Observations = Mapping[str, float]
_DEFAULT_NOISE = 0.05
_Z95 = 1.6448536269514722
_RESET = "auto_characterized_fallback"


@dataclass(frozen=True, slots=True)
class ParamPosterior:
    """Marginal in physical units. n_eff counts independent direct observations."""

    median: float
    mean: float
    sigma_log: float
    ci90: tuple[float, float]
    n_eff: int
    provenance: str

    def to_dict(self):
        return asdict(self) | {"ci90": list(self.ci90)}


@dataclass(frozen=True, slots=True)
class HardwarePosterior:
    params: dict[str, ParamPosterior]
    provenance: str

    def __getitem__(self, name: str) -> ParamPosterior:
        return self.params[name]

    def to_dict(self):
        return {"params": {k: p.to_dict() for k, p in self.params.items()},
                "provenance": self.provenance}


@dataclass(frozen=True, slots=True)
class OODVerdict:
    wildly_off: bool
    reason: str
    mahalanobis_d2: float
    chi2_tail_p: float
    df: int
    max_abs_z: float
    max_ratio: float
    worst_metric: str | None

    def to_dict(self):
        return asdict(self)


def chi2_sf(x: float, df: int) -> float:
    """Upper chi-square tail via the incomplete gamma recurrence for integer df."""
    if not isinstance(df, int) or df < 1 or math.isnan(x):
        raise ValueError("expected a positive integer df and a valid statistic")
    if x <= 0:
        return 1.0
    if math.isinf(x):
        return 0.0
    t = x / 2
    if t == 0:
        return 1.0
    # Q(a+1,t) = Q(a,t) + t**a exp(-t) / Gamma(a+1).
    a = 0.5 if df % 2 else 1.0
    tail = math.erfc(math.sqrt(t)) if df % 2 else math.exp(-t)
    while a < df / 2:
        tail += math.exp(a * math.log(t) - t - math.lgamma(a + 1))
        a += 1
    return min(1.0, tail)


def _positive(value, name):
    if (not isinstance(value, Real) or isinstance(value, bool)
            or value <= 0 or not math.isfinite(value)):
        raise ValueError(f"expected positive finite {name}")
    return float(value)


def _marginal(mu, sigma, count, provenance):
    return ParamPosterior(math.exp(mu), math.exp(mu + sigma**2 / 2), sigma,
                          (math.exp(mu - _Z95 * sigma), math.exp(mu + _Z95 * sigma)),
                          count, provenance)


class BayesianHardwareModel:
    """A multivariate Gaussian on supported log rates and durations.

    Each observation directly measures one coordinate with independent Gaussian
    noise in log space. Precision and information accumulate across calls.
    """

    def __init__(self, prior: HardwarePrior, correlated: bool = True):
        self.names = tuple(k for k in PARAM_NAMES if prior.params.get(k) is not None)
        moments = [prior.params[k].to_log_normal() for k in self.names]
        self.mu = np.array([m for m, _ in moments], dtype=float)
        sigma = np.array([_positive(s, "prior sigma_log") for _, s in moments])
        corr = np.eye(len(self.names))
        if correlated:
            for group, rho in ((PARAM_NAMES[:3], 0.85), (PARAM_NAMES[4:7], 0.90)):
                indices = [i for i, k in enumerate(self.names) if k in group]
                corr[np.ix_(indices, indices)] = rho
            np.fill_diagonal(corr, 1.0)
        self.cov = corr * np.outer(sigma, sigma)
        self._precision = np.linalg.solve(self.cov, np.eye(len(self.names)))
        self._info = self._precision @ self.mu
        self._counts = np.zeros(len(self.names), dtype=int)
        self._source = "calibrated_table" if prior.calibrated else "catalog_prior"

    def _measurements(self, observations, noise):
        idx = [i for i, k in enumerate(self.names) if observations.get(k) is not None]
        names = [self.names[i] for i in idx]
        y = np.array([math.log(_positive(observations[k], k)) for k in names])
        sd = np.array([_positive(noise[k] if isinstance(noise, Mapping) else noise,
                                 "obs_sigma_log") for k in names])
        with np.errstate(over="ignore", under="ignore"):
            variance = sd**2
        if not np.all(np.isfinite(variance) & (variance >= np.finfo(float).tiny)):
            raise ValueError("obs_sigma_log must yield a finite, positive variance")
        return idx, y, variance

    def update(self, observations: _Observations, obs_sigma_log: _Noise = _DEFAULT_NOISE):
        idx, y, variance = self._measurements(observations, obs_sigma_log)
        if idx:
            # H selects distinct coordinates, so H.T R^-1 H is diagonal.
            self._precision[idx, idx] += 1 / variance
            self._info[idx] += y / variance
            self.mu = np.linalg.solve(self._precision, self._info)
            self.cov = np.linalg.solve(self._precision, np.eye(len(self.names)))
            self._counts[idx] += 1
        return self

    def posterior(self) -> HardwarePosterior:
        source = "bayesian_updated" if self._counts.any() else self._source
        return HardwarePosterior({
            k: _marginal(float(self.mu[i]), math.sqrt(self.cov[i, i]),
                         int(self._counts[i]), source)
            for i, k in enumerate(self.names)
        }, source)

    def check_ood(self, observations: _Observations,
                  obs_sigma_log: _Noise = _DEFAULT_NOISE) -> OODVerdict:
        """Test a fresh measurement against the current predictive distribution."""
        idx, y, variance = self._measurements(observations, obs_sigma_log)
        if not idx:
            return OODVerdict(False, "no_shared_metrics", 0.0, 1.0, 0, 0.0, 1.0, None)
        residual = y - self.mu[idx]
        predictive = self.cov[np.ix_(idx, idx)] + np.diag(variance)
        d2 = float(residual @ np.linalg.solve(predictive, residual))
        p = chi2_sf(d2, len(idx))
        z = abs(residual) / np.sqrt(np.diag(predictive))
        worst = int(z.argmax())
        max_z = float(z[worst])
        # Throughput can be implausible even under a very broad prior. Ratios
        # compare against the log-space center and are symmetric under inversion.
        rates = [j for j, i in enumerate(idx) if self.names[i] in PARAM_NAMES[:7]]
        max_ratio = math.exp(min(float(abs(residual).max()), math.log(np.finfo(float).max)))
        off_rates = [j for j in rates if abs(residual[j]) > math.log(1.45)]
        if off_rates:
            worst = max(off_rates, key=lambda j: abs(residual[j]))
        reasons = [label for label, tripped in (("chi2_tail", p < 0.001),
                                                ("max_abs_z", max_z > 3.5),
                                                ("rate_ratio", bool(off_rates))) if tripped]
        return OODVerdict(bool(reasons), ", ".join(reasons) or "consistent", d2, p,
                          len(idx), max_z, max_ratio, self.names[idx[worst]])


def _reset_posterior(live: CharacterizationResult) -> HardwarePosterior:
    # A diagonal prior centered at each live log observation leaves its center
    # unchanged under the conjugate update. Only measured coordinates exist.
    noise = _positive(live.obs_sigma_log, "obs_sigma_log")
    sigma = noise / math.hypot(1, noise / 2.5)
    params = {
        k: _marginal(math.log(_positive(live.observations[k], k)), sigma, 1, _RESET)
        for k in PARAM_NAMES if live.observations.get(k) is not None
    }
    if not params:
        raise ValueError("characterization produced no supported measurements")
    return HardwarePosterior(params, _RESET)


@dataclass(frozen=True, slots=True)
class ResolvedHardwareProfile:
    provenance: str
    fallback_reason: str | None
    ood_verdict: OODVerdict | None
    prior_discarded: bool
    probe: HardwareProbeResult
    match: CatalogMatch | None
    posterior: HardwarePosterior
    characterization: CharacterizationResult | None = None

    def to_dict(self):
        return {
            "provenance": self.provenance, "fallback_reason": self.fallback_reason,
            "ood_verdict": self.ood_verdict.to_dict() if self.ood_verdict else None,
            "prior_discarded": self.prior_discarded, "probe": self.probe.to_dict(),
            "match": self.match.to_dict() if self.match else None,
            "posterior": self.posterior.to_dict(),
            "characterization": self.characterization.to_dict() if self.characterization else None,
        }


def _cache_path(probe, cache_dir):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", probe.fingerprint or ""):
        return None
    try:
        root = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache/selkie/hw_profiles"
        return root / f"{probe.fingerprint}.json"
    except (RuntimeError, OSError):
        return None


def _read_profile(path, probe, match):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        expected = match.to_dict() if match else None
        if (data["version"] != 1 or data["probe"]["fingerprint"] != probe.fingerprint
                or data["probe"]["platform"] != probe.platform
                or data["probe"]["detection_failed"] != probe.detection_failed
                or data["match"] != expected):
            return None
        verdict = OODVerdict(**data["ood_verdict"]) if data["ood_verdict"] else None
        live = CharacterizationResult(**data["characterization"]) if data["characterization"] else None
        source = data["provenance"]
        if data["prior_discarded"]:
            posterior = _reset_posterior(live)
        else:
            params = {k: ParamPosterior(**(v | {"ci90": tuple(v["ci90"])}))
                      for k, v in data["posterior"]["params"].items()}
            if not match or source not in ("bayesian_updated", "catalog_prior", "calibrated_table"):
                return None
            if set(params) != {k for k in PARAM_NAMES if match.prior.params.get(k) is not None}:
                return None
            for p in params.values():
                for value in (p.median, p.mean, p.sigma_log, *p.ci90):
                    _positive(value, "cached estimate")
                if (type(p.n_eff) is not int or p.n_eff < 0 or len(p.ci90) != 2
                        or not p.ci90[0] <= p.median <= p.ci90[1] or p.mean < p.median):
                    return None
            posterior = HardwarePosterior(params, source)
        if source != posterior.provenance or posterior.to_dict() != data["posterior"]:
            return None
        return ResolvedHardwareProfile(source, data["fallback_reason"], verdict,
                                       data["prior_discarded"], probe, match, posterior, live)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError):
        return None


def _save_profile(path, profile):
    temp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                         encoding="utf-8") as stream:
            temp = Path(stream.name)
            json.dump(profile.to_dict() | {"version": 1}, stream, allow_nan=False)
        temp.replace(path)
    except (OSError, ValueError, TypeError):
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


def resolve_hardware(
    probe: HardwareProbeResult | None = None, *, catalog: HardwareCatalog | None = None,
    observations: _Observations | None = None, obs_sigma_log: _Noise = _DEFAULT_NOISE,
    probe_fn: Callable[[HardwareProbeResult], _Observations | CharacterizationResult] | None = None,
    probe_runner=None, force_characterize: bool = False, use_cache: bool = True,
    read_only: bool = False, cache_dir: str | Path | None = None,
) -> ResolvedHardwareProfile:
    """Resolve the current device, checking fresh evidence before conditioning.

    Explicit measurements, probe hooks and forced characterization bypass cache
    reads. read_only and SELKIE_HW_CACHE=off disable all cache access.
    """
    probe = detect_hardware() if probe is None else probe
    if probe is None:
        probe = HardwareProbeResult(detection_failed=True)
    match = None
    if not probe.detection_failed:
        catalog = HardwareCatalog.load_default() if catalog is None else catalog
        match = catalog.match_hardware(probe)
    path = None
    if use_cache and not read_only and os.getenv("SELKIE_HW_CACHE", "").strip().lower() not in (
            "off", "0", "false", "no"):
        path = _cache_path(probe, cache_dir)
    if (path and not force_characterize and observations is None
            and probe_fn is None and probe_runner is None):
        cached = _read_profile(path, probe, match)
        if cached:
            return cached

    live = verdict = reason = None
    if force_characterize:
        reason = "forced"
    elif probe.detection_failed:
        reason = "detection_failed"
    elif match is None:
        reason = "no_match"
    else:
        model = BayesianHardwareModel(match.prior)
        if observations is None and probe_fn is not None:
            sample = probe_fn(probe)
            if isinstance(sample, CharacterizationResult):
                live = sample
                if live.backend == "host_cpu" and probe.platform not in ("cpu", "host_cpu"):
                    reason = "host_cpu_fallback"
                else:
                    observations, obs_sigma_log = live.observations, live.obs_sigma_log
            else:
                observations = sample
        if observations is not None:
            verdict = model.check_ood(observations, obs_sigma_log)
            if verdict.wildly_off:
                reason = "out_of_distribution"
            else:
                model.update(observations, obs_sigma_log)
        posterior = model.posterior()
    if reason:
        if live is None or probe_runner is not None:
            live = auto_characterize(probe, probe_runner=probe_runner)
        posterior = _reset_posterior(live)
    profile = ResolvedHardwareProfile(posterior.provenance, reason, verdict, bool(reason),
                                      probe, match, posterior, live)
    if path and not (live and live.backend == "host_cpu" and probe.platform != "host_cpu"):
        _save_profile(path, profile)
    return profile


def target_from_resolved_profile(resolved: ResolvedHardwareProfile) -> TargetProfile:
    """Project posterior arithmetic means into the flat simulator contract.

    Required fields without observations use conservative simulation defaults.
    Missing stream directions share the measured rate, FP32 uses one operation
    per four streamed bytes, and unknown capacity gets a 1 GiB planning budget.
    These projections never enter the posterior or become calibration data.
    """
    live = resolved.characterization
    probe = resolved.probe
    if live and live.backend == "host_cpu" and probe.platform != "host_cpu":
        probe = detect_hardware("host_cpu", allow_subprocess=False)
    prior = resolved.match.prior if resolved.match and not resolved.prior_discarded else None
    platform = probe.platform or (live.backend if live else "unknown")
    arch = prior.arch if prior else probe.arch or platform
    if platform == "nvidia_cuda":
        arch = arch.replace("sm_", "sm").removesuffix("a")
    meta = prior.metadata if prior else {}
    sku = prior.id if prior else probe.raw_name or arch
    units = probe.compute_units or (prior.compute_units if prior else None) or 1
    ram = probe.memory_gib or (prior.memory_gib if prior else None)
    partition = probe.partition_label or "full"
    if prior and resolved.match.partition_kind:
        units = prior.compute_units or units
        ram = prior.memory_gib or ram
        partition = probe.partition_label or resolved.match.partition_kind
    dies = meta.get("dies", meta.get("xcds", 1))
    key = DeviceKey(platform, probe.fingerprint or "projection-" + sku, sku, arch,
                    units, min(units, dies), partition, "unknown", "unknown", "unknown",
                    "unknown", "unknown", (resolved.provenance,), 1, 1)

    rates = {k: p.mean for k, p in resolved.posterior.params.items()}
    stream = next((rates[k] for k in PARAM_NAMES[:3] if k in rates), None)
    if stream is None:
        raise ValueError("a simulator target requires a measured or modeled DRAM rate")
    read, write, rw = (rates.get(k, stream) for k in PARAM_NAMES[:3])
    cache = rates.get("l2_gbs")
    size = probe.l2_mib or (prior.l2_mib if prior else None)
    shared = probe.shared_bytes or (prior.shared_bytes if prior else None)
    fp32 = live.metadata.get("cpu_fp32_gflops") if live else None
    scalar = platform in ("host_cpu", "google_tpu")
    tpu = None
    suffix = ""
    if platform == "google_tpu":
        # Use the existing portable VMEM projection for the same MXU tile size.
        dim = meta.get("mxu_dim", 256 if arch == "v6e" else 128)
        tpu = TPU_HARDWARE_PROFILES["tpu_v6e_1" if dim == 256 else "tpu_v5e_1"].tpu
        shared = tpu.mosaic_limit_bytes
        suffix = f"_issued_{dim}x{dim}x{dim}"
        size = cache = None
    matrix = tuple((k.removesuffix("_tops") + suffix, rates[k])
                   for k in PARAM_NAMES[4:7] if k in rates)
    issue = rates.get("issue_us", 1.)
    return TargetProfile(
        key=key, warp_size=1 if scalar else meta.get("wave_size", 32),
        max_threads=1 if scalar else 1024, shared_bytes=shared or 1,
        max_vgprs=1 if scalar else 128, max_bindings=31 if platform == "apple_silicon" else 64,
        ram_bytes=int((ram or 1) * 2**30), has_pdl="pdl_us" in meta,
        dram_read_gbs=read, dram_write_gbs=write, dram_rw_gbs=rw,
        cache_bytes=int(size * 2**20) if size and cache else None, cache_gbs=cache,
        cache_sweep=(), alu_f32_tops=fp32 / 1000 if fp32 else rw / 4000,
        matrix_tops=matrix, bw_coh_1tg_gbs=rw / units, issue_us=issue,
        serial_drain_us=rates.get("barrier_us", issue), scope_us=0., enc_switch_us=None,
        graph_us=rates.get("handoff_us", 0.), event_us=0., residency=(("heavy", 1),),
        joins=(), tpu=tpu, projection_fixture="hardware_estimate")
