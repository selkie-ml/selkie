"""Immutable CPU contracts shared by local learning, promotion and export."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
import time
from types import MappingProxyType
from typing import Any, Literal, Mapping, Protocol

import numpy as np

from ..learn_math import (FAMILIES, Observation, canonical_json, check_digest,
                          closed, digest_json)
from ..target import (CounterSample, LearnKey, PhysicalCalibrationOverlay, SkuFingerprint,
                      TargetProfile, CusumDriftState, _json_tree)

Channel = Literal["bw", "graphed_issue", "direct_launch", "drain"]
CHANNELS: tuple[Channel, ...] = ("bw", "graphed_issue", "direct_launch", "drain")
DAY_NS = 86_400_000_000_000
EXPIRE_NS = 7 * DAY_NS
CHANNEL_FIELDS = {
    "bw": ("dram_read_gbs", "dram_write_gbs", "rw_turnaround_us_per_gb"),
    "graphed_issue": ("graphed_issue_us",),
    "direct_launch": ("direct_launch_us",),
    "drain": ("serial_drain_us",),
}
DispatchMode = Literal["graphed", "direct", "device"]
DrainKind = Literal["total_step", "incremental"]
CalibrationState = Literal["FULL_CALIBRATED", "PARTIAL_CALIBRATED", "STALE_CACHED",
                           "PRIOR_FALLBACK_DEGRADED"]


class CalibrationDegradedError(RuntimeError):
    """Live calibration was required and no usable channel was available."""


@dataclass(frozen=True, slots=True)
class CandidateRef:
    context_digest: str
    schedule_digest: str
    artifact_digest: str
    executable: bool


@dataclass(frozen=True, slots=True)
class LiveIdentity:
    key: LearnKey
    profile: TargetProfile
    sku: SkuFingerprint


@dataclass(frozen=True, slots=True)
class SafetyProof:
    finite: bool
    parity_ok: bool
    max_ulp: int
    kl_mbpb: float | None
    wipe_ok: bool
    leaked_bytes: int
    resources_ok: bool
    isolation_ok: bool
    coverage_ok: bool
    real_bindings: bool
    context_digest: str


@dataclass(frozen=True, slots=True)
class MatchedBlock:
    order: Literal["ABBA", "BAAB"]
    slot_ns: tuple[int, int, int, int]
    start_ns: tuple[int, int, int, int]
    context_digest: str
    state_matched: bool
    telemetry_ok: bool
    proofs: tuple[SafetyProof, ...]


@dataclass(frozen=True, slots=True)
class EState:
    comparison_index: int
    comparison_digest: str
    tau: float
    envelope: float
    n_blocks: int
    log_wealth: tuple[float, ...]
    status: str


@dataclass(frozen=True, slots=True)
class ComparisonRequest:
    baseline: CandidateRef
    candidate: CandidateRef
    measurement_contract_digest: str
    tau: float
    envelope: float
    comparison_index: int


@dataclass(frozen=True, slots=True)
class RoofPacket:
    key_digest: str
    design_digest: str
    implementation_digest: str
    training: tuple[CounterSample, ...]
    validation: tuple[CounterSample, ...]
    safety: SafetyProof
    schema: str = "selkie.learn.roof.v1"
    channels: tuple[Channel, ...] = ()
    regime_digest: str | None = None
    regime_payload: dict[str, Any] | None = None
    ceilings: PhysicalCeilings | None = None
    launch_diagnostics: LaunchDiagnosticsV1 | None = None
    clock_core_mhz: float | None = None
    clock_memory_mhz: float | None = None
    temperature_c: float | None = None
    power_limit_w: float | None = None
    throttled: bool = False

    def __post_init__(self):
        _roof_metadata(self)
        _telemetry(self)
        _freeze_payload(self)
        if (type(self.throttled) is not bool or
                self.ceilings is not None and type(self.ceilings) is not PhysicalCeilings or
                self.launch_diagnostics is not None and type(self.launch_diagnostics) is not LaunchDiagnosticsV1):
            raise ValueError("invalid roof metadata")

    def to_dict(self):
        return {f.name: _wire(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data):
        closed(data, " ".join(f.name for f in fields(cls)))
        values = dict(data)
        values["channels"] = _tuple(values["channels"])
        for name in ("training", "validation"):
            values[name] = tuple(CounterSample.from_dict(v) for v in _tuple(values[name]))
        proof = values["safety"]
        closed(proof, " ".join(f.name for f in fields(SafetyProof)))
        values["safety"] = SafetyProof(**proof)
        for name, kind in (("ceilings", PhysicalCeilings), ("launch_diagnostics", LaunchDiagnosticsV1)):
            if values[name] is not None:
                values[name] = kind.from_dict(values[name])
        return cls(**values)


@dataclass(frozen=True, slots=True)
class Admission:
    accepted: bool
    scope: Literal["physical", "family", "diagnostic"]
    reasons: tuple[str, ...]
    information_min: float | None
    influence_bound: float | None
    observations: tuple[Observation, ...] = ()


@dataclass(frozen=True, slots=True)
class Monitor:
    context_digest: str
    checkpoint_digest: str
    selected_digest: str
    mu0: float
    nu: float
    sigma: float
    h: float
    u: float
    n: int
    status: Literal["active", "rollback", "quarantined"]


@dataclass(frozen=True, slots=True)
class Experiment:
    experiment_id: str
    context_digest: str
    schedule_digest: str
    family: str
    batch: int
    executable_ids: tuple[str, ...]
    features: tuple[float, ...]
    noise_variance: float
    predicted_us: float
    invocation_cost_s: float
    verification_cost_s: float
    legal: bool


@dataclass(frozen=True, slots=True)
class CompileGroup:
    digest: str
    compile_cost_s: float
    load_cost_s: float
    cached: bool


@dataclass(frozen=True, slots=True)
class Bundle:
    experiments: tuple[str, ...]
    executables: tuple[str, ...]
    predicted_cost_s: float
    expected_gain: float
    density: float


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    key_digest: str
    schedule_digest: str
    source_digest: str
    abi_digest: str
    executable_digest: str
    backend: str
    format: str
    byte_count: int

    def __post_init__(self):
        for value in (self.key_digest, self.schedule_digest, self.source_digest, self.abi_digest,
                      self.executable_digest):
            check_digest(value)
        _uint(self.byte_count)
        formats = {"cuda_cute": ("cubin",), "rocm_hip": ("hip_so",),
                   "tpu_pallas": ("xla", "xla_cache"),
                   **dict.fromkeys(("host_cpu", "cpu_sme"), ("cpu_so", "shared_lib")),
                   **dict.fromkeys(("metal4", "metal4_nax", "metal3_simdgroup"), ("metallib", "metal_archive"))}
        if self.format not in formats.get(self.backend, ()):
            raise ValueError("unsupported learning artifact")

    def to_dict(self):
        return _seal("selkie.learn.artifact.v1", **asdict(self))

    @classmethod
    def from_dict(cls, data):
        names = [f.name for f in fields(cls)]
        _checked(data, "selkie.learn.artifact.v1", " ".join(names))
        return cls(**{name: data[name] for name in names})


class KinkRecordLike(Protocol):
    sku_id: str
    workload_digest: str
    kink_report: object
    knobs_by_batch: tuple[tuple[int, object], ...]
    excess_us_by_batch: tuple[tuple[int, float], ...]


class CalibrationBackend(Protocol):
    """Common lifetime. Providers implement calibration_packet or legacy roof_packet."""
    def identity(self) -> LiveIdentity: ...
    def roof_packet(self, request: RoofRequest, *, deadline_ns: int) -> RoofPacket | None: ...

    def calibration_packet(self, request: RoofRequest, *, deadline_ns: int) -> RoofPacket | None:
        return self.roof_packet(request, deadline_ns=deadline_ns)

    def fit_calibration(self, packet: RoofPacket, *, records=(), anchors=()) -> dict:
        """Optional provider diagnostics. Core admission remains authoritative."""
        return {}

    def close(self) -> None: ...


class LearningBackend(CalibrationBackend, Protocol):
    def compile_group(
        self, request: CompileRequest, *, deadline_ns: int,
    ) -> CompiledGroup: ...

    def verify(
        self, candidate: CandidateRef,
    ) -> SafetyProof: ...

    def measure_block(
        self, baseline: CandidateRef,
        candidate: CandidateRef,
        *, order: str, deadline_ns: int,
    ) -> MatchedBlock: ...

    def activate(
        self, candidate: CandidateRef,
        *, checkpoint: CandidateRef,
    ) -> bool | None: ...

    def restore(self, checkpoint: CandidateRef) -> None: ...
    def close(self) -> None: ...


class EvidenceService(Protocol):
    def snapshot(self) -> Posterior: ...
    def ingest_roof(self, packet: RoofPacket) -> Admission: ...
    def ingest_operational(
        self, rows: tuple[OperationalRow, ...],
    ) -> Admission: ...


class PromotionService(Protocol):
    def begin(self, request: ComparisonRequest) -> EState: ...
    def observe(
        self, state: EState, block: MatchedBlock,
    ) -> EState: ...


class SchedulerService(Protocol):
    def select(
        self, request: AcquisitionRequest,
    ) -> Bundle | None: ...


@dataclass(frozen=True, slots=True)
class RoofRequest:
    key_digest: str
    design_digest: str
    implementation_digest: str
    schema: str = "selkie.learn.roof.v1"
    channels: tuple[Channel, ...] = ()
    regime_digest: str | None = None
    cold_proof: Literal["flush", "rotating_arena", "streaming"] = "flush"
    arena_bytes: int | None = None
    rotation_slots: int | None = None

    def __post_init__(self):
        _roof_metadata(self)
        if self.cold_proof not in ("flush", "rotating_arena", "streaming"):
            raise ValueError("unknown cold proof")
        if self.cold_proof == "rotating_arena":
            if (type(self.arena_bytes) is not int or self.arena_bytes < 1 or
                    self.rotation_slots is not None and
                    (type(self.rotation_slots) is not int or self.rotation_slots < 2)):
                raise ValueError("invalid rotation geometry")
        elif self.arena_bytes is not None or self.rotation_slots is not None:
            raise ValueError("unexpected rotation geometry")

    def to_dict(self):
        return {f.name: _wire(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data):
        data = dict({"cold_proof": "flush", "arena_bytes": None, "rotation_slots": None}, **data)
        closed(data, " ".join(f.name for f in fields(cls)))
        return cls(**dict(data, channels=_tuple(data["channels"])))


@dataclass(frozen=True, slots=True)
class StaticDesignRow:
    family: str
    physical: tuple[float, ...] = (0., 0., 0., 0.)
    local: tuple[float, ...] = (1.,)

    def __post_init__(self):
        if type(self.physical) is not tuple or len(self.physical) != 4 or type(self.local) is not tuple:
            raise ValueError("invalid static design dimensions")
        _finite(*self.physical, *self.local)


@dataclass(frozen=True, slots=True)
class OperationalRow:
    key_digest: str
    group_id: str
    schedule_id: str
    design: StaticDesignRow
    stock_us: float
    sample: CounterSample
    safety: SafetyProof


@dataclass(frozen=True, slots=True)
class CompileRequest:
    key: LearnKey
    schedule_digest: str
    source_digest: str
    abi_digest: str
    backend: str
    experiments: tuple[Experiment, ...] = ()


@dataclass(frozen=True, slots=True)
class CompiledGroup:
    manifest: ArtifactManifest
    candidates: tuple[CandidateRef, ...]
    cached: bool


@dataclass(frozen=True, slots=True)
class AcquisitionRequest:
    experiments: tuple[Experiment, ...]
    groups: tuple[CompileGroup, ...]
    posterior: Posterior
    remaining_s: float
    completed: frozenset[str]
    kink_record: KinkRecordLike | None = None
    seed: int = 4904


def _uint(*values):
    if any(type(v) is not int or not 0 <= v < 10**256 for v in values):
        raise ValueError("expected unsigned integer")


def _finite(*values):
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in values):
        raise ValueError("expected finite number")


def _sorted(ids):
    if ids != sorted(set(ids)):
        raise ValueError("unsorted or duplicate identities")


def _tuple(items):
    if type(items) is not list:
        raise ValueError("expected JSON array")
    return tuple(items)


def _matrix(rows, n, m, *, covariance=False):
    if type(rows) is not tuple or len(rows) != n or any(type(r) is not tuple or len(r) != m for r in rows):
        raise ValueError("matrix dimension mismatch")
    for row in rows:
        _finite(*row)
    if covariance:
        a = np.asarray(rows, float)
        if np.max(abs(a-a.T)) > 1e-12 or np.linalg.eigvalsh(a)[0] < -1e-10:
            raise ValueError("invalid covariance")


def _wire_matrix(data):
    return tuple(_tuple(r) for r in _tuple(data))


def _checked(data, schema, names):
    closed(data, names + " schema payload_sha256")
    body = {k: v for k, v in data.items() if k != "payload_sha256"}
    if body["schema"] != schema or digest_json(body) != data["payload_sha256"]:
        raise ValueError("invalid schema or payload digest")


def _seal(schema, **values):
    data = dict(schema=schema, **values)
    data["payload_sha256"] = digest_json(data)
    return data


class _Record:
    __slots__ = ()

    def to_dict(self):
        return json.loads(canonical_json(asdict(self)))

    @classmethod
    def from_dict(cls, data):
        closed(data, " ".join(f.name for f in fields(cls)))
        return cls(**data)


@dataclass(frozen=True, slots=True)
class GaussianBlock(_Record):
    names: tuple[str, ...]
    mean: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        n = len(self.names)
        if (not 1 <= n <= 64 or type(self.names) is not tuple or type(self.mean) is not tuple
                or len(self.mean) != n or len(set(self.names)) != n
                or any(type(name) is not str or not name.isascii() or not name.isidentifier()
                       or len(name) > 64 for name in self.names)):
            raise ValueError("invalid Gaussian coordinates")
        _finite(*self.mean)
        _matrix(self.covariance, n, n, covariance=True)

    @classmethod
    def from_dict(cls, data):
        closed(data, "names mean covariance")
        return cls(_tuple(data["names"]), _tuple(data["mean"]), _wire_matrix(data["covariance"]))


@dataclass(frozen=True, slots=True)
class FamilyFit:
    family: str
    posterior: GaussianBlock
    decision: Literal["enabled", "prediction_only", "diagnostic"]
    n_groups: int
    logo_smape: float | None
    logo_regret: float | None
    worst_regret: float | None
    marginal_covariance: tuple[tuple[float, ...], ...]
    physical_jacobian: tuple[tuple[float, ...], ...]

    @property
    def conditional(self):
        return self.posterior

    def __post_init__(self):
        if self.family not in FAMILIES - {"physical"} or self.decision not in (
                "enabled", "prediction_only", "diagnostic"):
            raise ValueError("invalid family or decision")
        _uint(self.n_groups)
        _finite(*(x for x in (self.logo_smape, self.logo_regret, self.worst_regret) if x is not None))
        n = len(self.posterior.mean)
        _matrix(self.marginal_covariance, n, n, covariance=True)
        _matrix(self.physical_jacobian, n, 4)


@dataclass(frozen=True, slots=True)
class Posterior:
    key: LearnKey
    evidence_digest: str
    physical: GaussianBlock
    families: tuple[FamilyFit, ...]
    physical_accepted: bool
    reasons: tuple[str, ...]

    def __post_init__(self):
        check_digest(self.evidence_digest)
        _sorted([f.family for f in self.families])
        if len(self.physical.mean) != 4 or type(self.physical_accepted) is not bool:
            raise ValueError("invalid physical posterior")


@dataclass(frozen=True, slots=True)
class RegimePosterior:
    param_names: tuple[str, ...]
    u_mean: tuple[float, ...]
    theta_map: tuple[float, ...]
    u_cov_spd: tuple[tuple[float, ...], ...]
    marginal_ci90: tuple[tuple[float, float], ...]
    eff_dof: float | None = None
    min_eig_phys: float | None = None
    cond_num: float | None = None
    active_pipe_weights: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class RegretCertificate:
    evpi_by_group: tuple[tuple[str, float], ...] = ()
    weighted_evpi_upper_bound: float | None = None
    logo_realized_regret: float | None = None
    max_group_regret: float | None = None
    promoted_abba_log_ratio_ci95: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class LocalPhysicsPosterior:
    key: LearnKey
    overlay: PhysicalCalibrationOverlay | None
    posteriors: Mapping[str, RegimePosterior]
    regret_certificate: RegretCertificate

    def __post_init__(self):
        object.__setattr__(self, "posteriors", MappingProxyType(dict(self.posteriors)))

    @classmethod
    def from_posterior(cls, posterior, *, overlay=None, regret_certificate=None, priors=None):
        """Export marginal CIs. Unspecified prior scales yield dimensionless ratios."""
        blocks = [("physical", posterior.physical, posterior.physical.covariance)]
        blocks.extend((f.family, f.conditional, f.marginal_covariance) for f in posterior.families)
        regimes = {}
        for name, block, cov in blocks:
            scales = (priors or {}).get(name, (1.,)*len(block.mean))
            theta = tuple(s*math.exp(x) for s, x in zip(scales, block.mean, strict=True))
            widths = [math.exp(1.6448536269514722 * math.sqrt(max(0., v))) for v in np.diag(cov)]
            ci = tuple((x/w, x*w) for x, w in zip(theta, widths))
            regimes[name] = RegimePosterior(block.names, block.mean, theta, cov, ci,
                                            cond_num=float(np.linalg.cond(cov)))
        return cls(posterior.key, overlay, regimes, regret_certificate or RegretCertificate())


@dataclass(frozen=True, slots=True)
class DecisionRecord(_Record):
    index: int
    context_digest: str
    selected_digest: str
    comparator_digest: str | None
    selected_us: float | None
    comparator_us: float | None
    regret: float | None
    comparison_kind: Literal["measured", "counterfactual", "unavailable"]
    kink_digest: str | None
    e_outcome: Literal["pending", "promoted", "rejected", "aborted", "rolled_back", "unavailable"]
    comparison_index: int | None
    log_e: float | None

    def __post_init__(self):
        _uint(self.index)
        if self.comparison_index is not None:
            _uint(self.comparison_index)
        check_digest(self.context_digest)
        check_digest(self.selected_digest)
        for value in (self.comparator_digest, self.kink_digest):
            if value is not None:
                check_digest(value)
        _finite(*(x for x in (self.selected_us, self.comparator_us, self.regret, self.log_e) if x is not None))
        if (self.comparison_kind not in ("measured", "counterfactual", "unavailable")
                or self.e_outcome not in ("pending", "promoted", "rejected", "aborted", "rolled_back", "unavailable")
                or any(t is not None and t <= 0 for t in (self.selected_us, self.comparator_us))
                or self.regret is not None and (self.regret < 0 or self.comparison_kind == "unavailable"
                    or None in (self.comparator_digest, self.comparator_us, self.selected_us))):
            raise ValueError("invalid decision or missing comparator")


@dataclass(frozen=True, slots=True)
class Wave56Snapshot:
    schema: str
    key_digest: str
    evidence_digest: str
    coordinate_system: str
    covariance_method: str
    physical: GaussianBlock
    families: tuple[FamilyFit, ...]
    decisions: tuple[DecisionRecord, ...]

    def __post_init__(self):
        check_digest(self.key_digest)
        check_digest(self.evidence_digest)
        if (self.schema != "selkie.learn.wave56.v1" or self.coordinate_system != "log_ratio_to_shipped_prior"
                or self.covariance_method != "affine_huber_working_gaussian_v1"
                or type(self.physical) is not GaussianBlock or len(self.physical.mean) != 4
                or type(self.decisions) is not tuple or type(self.families) is not tuple
                or any(type(f) is not FamilyFit for f in self.families)
                or any(type(r) is not DecisionRecord for r in self.decisions)):
            raise ValueError("invalid Wave 56 snapshot")
        _sorted([f.family for f in self.families])
        _sorted([r.index for r in self.decisions])
        # C7 FamilyExport carries Gaussian blocks and decisions only.
        exported = tuple(FamilyFit(f.family, f.conditional, f.decision, 0, None, None, None,
                                   f.marginal_covariance, f.physical_jacobian) for f in self.families)
        object.__setattr__(self, "families", exported)

    @classmethod
    def from_posterior(cls, posterior, decisions=()):
        return cls("selkie.learn.wave56.v1", posterior.key.digest, posterior.evidence_digest,
                   "log_ratio_to_shipped_prior", "affine_huber_working_gaussian_v1",
                   posterior.physical, posterior.families, tuple(decisions))

    def to_dict(self):
        families = [dict(family=f.family, decision=f.decision, conditional=f.conditional.to_dict(),
                         marginal_covariance=list(map(list, f.marginal_covariance)),
                         physical_jacobian=list(map(list, f.physical_jacobian))) for f in self.families]
        return dict(schema=self.schema, key_digest=self.key_digest, evidence_digest=self.evidence_digest,
                    coordinate_system=self.coordinate_system, covariance_method=self.covariance_method,
                    physical=self.physical.to_dict(), families=families, decisions=[r.to_dict() for r in self.decisions])

    @classmethod
    def from_dict(cls, data):
        closed(data, "schema key_digest evidence_digest coordinate_system covariance_method physical families decisions")
        families = []
        for f in _tuple(data["families"]):
            closed(f, "family decision conditional marginal_covariance physical_jacobian")
            families.append(FamilyFit(f["family"], GaussianBlock.from_dict(f["conditional"]), f["decision"],
                                      0, None, None, None, _wire_matrix(f["marginal_covariance"]),
                                      _wire_matrix(f["physical_jacobian"])))
        return cls(data["schema"], data["key_digest"], data["evidence_digest"], data["coordinate_system"],
                   data["covariance_method"], GaussianBlock.from_dict(data["physical"]), tuple(families),
                   tuple(DecisionRecord.from_dict(x) for x in _tuple(data["decisions"])))


@dataclass(frozen=True, slots=True)
class Campaign(_Record):
    comparison_index: int
    comparison_digest: str
    context_digest: str
    baseline_digest: str
    candidate_digest: str
    measurement_contract_digest: str
    tau: float
    envelope: float
    n_blocks: int
    log_wealth: tuple[float, ...]
    status: Literal["pending", "crossed", "aborted", "expired", "superseded"]
    abba_contrasts: tuple[float, ...] = ()
    baab_contrasts: tuple[float, ...] = ()
    u_mean: float = 0.
    u_m2: float = 0.
    baseline_log_us: float = 0.
    candidate_log_us: float = 0.
    activation_reserved: bool = False
    arm_timing_blocks: int = 0
    reservation_owner: str | None = None
    reservation_expires_ns: int | None = None
    baseline_artifact: str | None = None

    @property
    def arm_times_us(self):
        if not self.n_blocks or self.arm_timing_blocks != self.n_blocks:
            return None
        return (math.exp(self.baseline_log_us / self.n_blocks),
                math.exp(self.candidate_log_us / self.n_blocks))

    def __post_init__(self):
        for d in (self.comparison_digest, self.context_digest, self.baseline_digest,
                  self.candidate_digest, self.measurement_contract_digest):
            check_digest(d)
        _uint(self.comparison_index, self.n_blocks, self.arm_timing_blocks)
        if (not self.comparison_index or self.status not in ("pending", "crossed", "aborted", "expired", "superseded")
                or self.arm_timing_blocks > self.n_blocks
                or type(self.log_wealth) is not tuple or len(self.log_wealth) not in (4, 5)
                or type(self.abba_contrasts) is not tuple or type(self.baab_contrasts) is not tuple
                or len(self.abba_contrasts) + len(self.baab_contrasts) not in (0, self.n_blocks)):
            raise ValueError("invalid campaign")
        if type(self.activation_reserved) is not bool or self.activation_reserved and self.status != "crossed":
            raise ValueError("invalid activation reservation")
        if self.baseline_artifact is not None:
            check_digest(self.baseline_artifact)
        if self.reservation_owner is not None or self.reservation_expires_ns is not None:
            if not self.activation_reserved or not isinstance(self.reservation_owner, str) or not self.reservation_owner:
                raise ValueError("invalid reservation owner")
            _uint(self.reservation_expires_ns)
        _finite(self.tau, self.envelope, *self.log_wealth, self.u_mean, self.u_m2,
                self.baseline_log_us, self.candidate_log_us,
                *self.abba_contrasts, *self.baab_contrasts)

    @classmethod
    def from_dict(cls, data):
        if type(data) is not dict or "log_wealth" not in data:
            raise ValueError("invalid campaign")
        # Older v1 records predate resumable order statistics.
        recorded = data.get("n_blocks", 0) if {"baseline_log_us", "candidate_log_us"} <= data.keys() else 0
        values = dict(abba_contrasts=[], baab_contrasts=[], u_mean=0., u_m2=0.,
                      baseline_log_us=0., candidate_log_us=0., activation_reserved=False,
                      arm_timing_blocks=recorded, reservation_owner=None, reservation_expires_ns=None,
                      baseline_artifact=None) | data
        for name in ("log_wealth", "abba_contrasts", "baab_contrasts"):
            values[name] = _tuple(values[name])
        return super(Campaign, cls).from_dict(values)


@dataclass(frozen=True, slots=True)
class MonitorRecord(Monitor, _Record):
    comparison_index: int | None = None
    trigger_digest: str | None = None
    max_kl: float | None = None
    require_exact: bool = False
    checkpoint_artifact: str | None = None
    selected_artifact: str | None = None
    tau: float = math.log(1.02)
    trigger_end_ns: int | None = None
    relative_clock: bool = False
    recent_block_digests: tuple[str, ...] = ()
    initial_digest: str | None = None
    initial_artifact: str | None = None

    @classmethod
    def from_dict(cls, data):
        defaults = dict(comparison_index=None, trigger_digest=None, max_kl=None, require_exact=False,
                        checkpoint_artifact=None, selected_artifact=None, tau=math.log(1.02),
                        trigger_end_ns=None, relative_clock=False, recent_block_digests=[],
                        initial_digest=None, initial_artifact=None)
        values = defaults | data
        values["recent_block_digests"] = _tuple(values["recent_block_digests"])
        return super(MonitorRecord, cls).from_dict(values)

    def __post_init__(self):
        for d in (self.context_digest, self.checkpoint_digest, self.selected_digest):
            check_digest(d)
        _uint(self.n)
        if type(self.relative_clock) is not bool:
            raise ValueError("invalid clock flag")
        if self.trigger_end_ns is not None:
            _uint(self.trigger_end_ns)
        if type(self.recent_block_digests) is not tuple or len(self.recent_block_digests) > 64:
            raise ValueError("invalid recent block history")
        for fingerprint in self.recent_block_digests:
            check_digest(fingerprint)
        for artifact in (self.checkpoint_artifact, self.selected_artifact, self.initial_digest, self.initial_artifact):
            if artifact is not None:
                check_digest(artifact)
        _finite(self.tau)
        if self.tau <= 0:
            raise ValueError("invalid monitor deadband")
        if self.comparison_index is not None:
            _uint(self.comparison_index)
        if self.trigger_digest is not None:
            check_digest(self.trigger_digest)
            if self.status != "rollback":
                raise ValueError("invalid confirmation state")
        if self.max_kl is not None:
            _finite(self.max_kl)
        if type(self.require_exact) is not bool:
            raise ValueError("invalid parity policy")
        _finite(self.mu0, self.nu, self.sigma, self.h, self.u)
        if self.status not in ("active", "rollback", "quarantined") or min(self.nu, self.sigma, self.h, self.u) < 0:
            raise ValueError("invalid monitor")


REASON_CODES = frozenset(("CORRUPT_EVIDENCE", "CORRUPT_CONTROL", "CORRUPT_PHYSICAL", "CHECKSUM_MISMATCH", "INVALID_CHECKPOINT",
                          "INVALID_EVIDENCE", "INVALID_CONTROL", "SAFETY_FAILED", "PARITY_FAILED",
                          "WIPE_FAILED", "RESOURCE_FAILURE", "TELEMETRY_FAILED", "STATE_MISMATCH",
                          "CONTEXT_MISMATCH", "DRIFT", "ROLLBACK", "CAMPAIGN_ABORTED", "FIT_UNCERTIFIED"))


@dataclass(frozen=True, slots=True)
class Control:
    key_digest: str
    generation: int = 0
    campaigns: tuple[Campaign, ...] = ()
    monitors: tuple[MonitorRecord, ...] = ()
    quarantine: tuple[tuple[str, str, str, int], ...] = ()
    decisions: tuple[DecisionRecord, ...] = ()

    def __post_init__(self):
        check_digest(self.key_digest)
        _uint(self.generation)
        if (any(type(c) is not Campaign for c in self.campaigns)
                or any(type(m) is not MonitorRecord for m in self.monitors)
                or any(type(r) is not DecisionRecord for r in self.decisions)
                or sum(c.status == "pending" for c in self.campaigns) > 32 or len(self.decisions) > 256
                or any(type(x) is not tuple for x in
                       (self.campaigns, self.monitors, self.quarantine, self.decisions))):
            raise ValueError("invalid control capacity")
        _sorted([c.comparison_index for c in self.campaigns])
        _sorted([m.context_digest for m in self.monitors])
        _sorted([r.index for r in self.decisions])
        for context, candidate, reason, index in self.quarantine:
            check_digest(context)
            check_digest(candidate)
            _uint(index)
            if reason not in REASON_CODES:
                raise ValueError("unknown quarantine reason")
        _sorted(list(self.quarantine))

    def to_dict(self):
        return _seal("selkie.learn.control.v1", key_digest=self.key_digest, generation=self.generation,
                     campaigns=[x.to_dict() for x in self.campaigns], monitors=[x.to_dict() for x in self.monitors],
                     quarantine=list(map(list, self.quarantine)), decisions=[x.to_dict() for x in self.decisions])

    @classmethod
    def from_dict(cls, data):
        _checked(data, "selkie.learn.control.v1", "key_digest generation campaigns monitors quarantine decisions")
        return cls(data["key_digest"], data["generation"],
                   tuple(Campaign.from_dict(x) for x in _tuple(data["campaigns"])),
                   tuple(MonitorRecord.from_dict(x) for x in _tuple(data["monitors"])),
                   _wire_matrix(data["quarantine"]),
                   tuple(DecisionRecord.from_dict(x) for x in _tuple(data["decisions"])))


@dataclass(frozen=True, slots=True)
class LifetimeLedger:
    last_reserved: int = 0
    policy_revision: int = 1

    def __post_init__(self):
        _uint(self.last_reserved, self.policy_revision)
        if self.policy_revision != 1:
            raise ValueError("unsupported lifetime policy")

    def to_dict(self):
        return _seal("selkie.learn.lifetime.v1", **asdict(self))

    @classmethod
    def from_dict(cls, data):
        _checked(data, "selkie.learn.lifetime.v1", "last_reserved policy_revision")
        return cls(data["last_reserved"], data["policy_revision"])


# Physical calibration is a separate wire contract from the four-axis posterior.
def _tokens(*values):
    if any(type(x) is not str or not x.strip() for x in values):
        raise ValueError("expected nonempty tokens")


def _positive_values(*values):
    for value in values:
        if value is not None:
            _finite(value)
            if value <= 0:
                raise ValueError("expected positive measurement")


def _strings_tuple(values):
    if type(values) is not tuple or any(type(x) is not str for x in values) or len(set(values)) != len(values):
        raise ValueError("expected unique tuple")
    _tokens(*values)


def _channels(values):
    _strings_tuple(values)
    if not set(values) <= set(CHANNELS):
        raise ValueError("unknown channel")


def _roof_metadata(record):
    if record.schema not in ("selkie.learn.roof.v1", "selkie.learn.roof.v2"):
        raise ValueError("unsupported roof schema")
    _channels(record.channels)
    if record.regime_digest is not None:
        check_digest(record.regime_digest)


def _telemetry(record):
    _positive_values(record.clock_core_mhz, record.clock_memory_mhz, record.power_limit_w)
    if record.temperature_c is not None:
        _finite(record.temperature_c)


def validate_regime_payload(payload, backend=None):
    common = {"implementation_digest", "contention", "clock_policy", "power_limit_bucket", "timer_domain"}
    allowed = {"cuda_cute": {"dma_slots", "graph_kind", "dispatch_mode", "mig_uuid", "parent_uuid"},
               "rocm_hip": {"dispatch_mode", "graph_kind", "wave_size"},
               "tpu_pallas": {"dma_slots", "double_buffer", "mesh", "vmem_bytes"},
               "metal4": {"dispatch_mode", "graph_kind", "storage_mode"},
               "cpu_sme": {"threads", "numa_node", "affinity"}}
    aliases = {"metal4_nax": "metal4", "metal3_simdgroup": "metal4", "host_cpu": "cpu_sme"}
    extra = (set.union(*allowed.values()) if backend is None else
             allowed.get(aliases.get(backend, backend), set()))
    if not isinstance(payload, Mapping) or set(payload) - common - extra:
        raise ValueError("invalid regime payload")
    for k, v in payload.items():
        if k == "implementation_digest":
            check_digest(v)
        elif k in ("contention", "double_buffer"):
            if type(v) is not bool:
                raise ValueError("invalid regime flag")
        elif k in ("dma_slots", "threads", "numa_node", "wave_size", "vmem_bytes"):
            if type(v) is not int or v < (0 if k == "numa_node" else 1) or k == "dma_slots" and v not in (1, 2, 4):
                raise ValueError("invalid regime dimensions")
        elif k == "power_limit_bucket" and type(v) in (int, float):
            _positive_values(v)
        else:
            _tokens(v)
    return _json_tree(payload, freeze=False)


def physical_regime_digest(key, sku_digest, stock, ceiling, implementation, payload):
    attrs = validate_regime_payload(payload or {})
    if attrs.pop("implementation_digest", implementation) != check_digest(implementation):
        raise ValueError("IMPLEMENTATION_MISMATCH")
    return digest_json(("wave67.physical.v2", key, sku_digest, stock, ceiling.to_dict(), implementation, attrs))


def _freeze_payload(record):
    if record.regime_payload is not None:
        validate_regime_payload(record.regime_payload)
        object.__setattr__(record, "regime_payload", _json_tree(record.regime_payload, freeze=True))


def _wire(value):
    if isinstance(value, SafetyProof):
        return asdict(value)
    if isinstance(value, _PhysicalRecord | CusumDriftState | CounterSample):
        return value.to_dict()
    if isinstance(value, (tuple, list, frozenset)):
        return [_wire(v) for v in (sorted(value) if isinstance(value, frozenset) else value)]
    if isinstance(value, Mapping):
        return _json_tree(value, freeze=False)
    return value


class _PhysicalRecord:
    __slots__ = ()
    _arrays = ()
    _records = {}

    def to_dict(self):
        return {f.name: _wire(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data):
        closed(data, " ".join(f.name for f in fields(cls)))
        values = dict(data)
        for name in cls._arrays:
            values[name] = _tuple(values[name])
        for name, kind in cls._records.items():
            if values[name] is not None:
                values[name] = kind.from_dict(values[name])
        return cls(**values)


@dataclass(frozen=True, slots=True)
class CalibrationProvenance(_PhysicalRecord):
    state: CalibrationState
    channels: tuple[Channel, ...]
    env_flags: tuple[str, ...]
    namespace_digest: str
    reasons: tuple[str, ...] = ()
    _arrays = ("channels", "env_flags", "reasons")

    def __post_init__(self):
        _channels(self.channels)
        _strings_tuple(self.env_flags)
        _strings_tuple(self.reasons)
        check_digest(self.namespace_digest)
        if self.state not in ("FULL_CALIBRATED", "PARTIAL_CALIBRATED", "STALE_CACHED",
                              "PRIOR_FALLBACK_DEGRADED") or (
                (self.state == "PRIOR_FALLBACK_DEGRADED") != (not self.channels)):
            raise ValueError("inconsistent calibration provenance")


@dataclass(frozen=True, slots=True)
class PhysicalCeilings(_PhysicalRecord):
    dram_read_gbs: float | None
    dram_write_gbs: float | None
    source: Literal["device", "catalog_exact", "partition_exact", "documented_port", "unknown"]
    topology_digest: str
    source_digest: str

    def __post_init__(self):
        check_digest(self.topology_digest)
        check_digest(self.source_digest)
        _positive_values(self.dram_read_gbs, self.dram_write_gbs)
        if (self.source not in ("device", "catalog_exact", "partition_exact", "documented_port", "unknown")
                or any((x is None) != (self.source == "unknown")
                       for x in (self.dram_read_gbs, self.dram_write_gbs))):
            raise ValueError("invalid ceiling provenance")


@dataclass(frozen=True, slots=True)
class ChannelDecision(_PhysicalRecord):
    channel: Channel
    accepted: bool
    reasons: tuple[str, ...]
    training_groups: int
    validation_groups: int
    information_min: float | None
    stock_mape: float | None
    incumbent_mape: float | None
    candidate_mape: float | None
    worst_group_error: float | None
    evidence_digest: str | None
    acquired_unix_ns: int | None = None
    expires_unix_ns: int | None = None
    clock_core_mhz: float | None = None
    clock_memory_mhz: float | None = None
    incumbent_digest: str | None = None
    validated_model_digest: str | None = None
    _arrays = ("reasons",)

    def __post_init__(self):
        _channels((self.channel,))
        _strings_tuple(self.reasons)
        _uint(self.training_groups, self.validation_groups)
        if type(self.accepted) is not bool:
            raise ValueError("invalid acceptance")
        _positive_values(self.clock_core_mhz, self.clock_memory_mhz)
        if self.incumbent_digest is not None:
            check_digest(self.incumbent_digest)
        if self.validated_model_digest is not None:
            check_digest(self.validated_model_digest)
        if self.accepted and (not self.validation_groups or self.information_min is None or
                              self.information_min < 1 or self.candidate_mape is None or
                              self.candidate_mape > .03 or self.worst_group_error is None or
                              self.worst_group_error > .05 or self.stock_mape is not None and
                              self.candidate_mape >= self.stock_mape):
            raise ValueError("unvalidated channel")
        if self.evidence_digest is not None:
            check_digest(self.evidence_digest)
        for value in (self.information_min, self.stock_mape, self.incumbent_mape,
                      self.candidate_mape, self.worst_group_error):
            if value is not None:
                _finite(value)
                if value < 0:
                    raise ValueError("negative fit metric")
        if self.acquired_unix_ns is not None or self.expires_unix_ns is not None:
            _uint(self.acquired_unix_ns, self.expires_unix_ns)
            if self.acquired_unix_ns >= self.expires_unix_ns:
                raise ValueError("invalid channel lifetime")

    @classmethod
    def from_dict(cls, data):
        return super(ChannelDecision, cls).from_dict(
            dict({"clock_core_mhz": None, "clock_memory_mhz": None, "incumbent_digest": None,
                  "validated_model_digest": None}, **data))


@dataclass(frozen=True, slots=True)
class PhysicalFit(_PhysicalRecord):
    key_digest: str
    design_digest: str
    stock_profile_digest: str
    regime_digest: str
    evidence_digest: str
    dram_read_gbs: float | None
    dram_write_gbs: float | None
    graphed_issue_us: float | None
    direct_launch_us: float | None
    serial_drain_us: float | None
    drain_mode: DispatchMode | None
    drain_kind: DrainKind | None
    bw_accepted: bool
    graphed_issue_accepted: bool
    direct_launch_accepted: bool
    drain_accepted: bool
    decisions: tuple[ChannelDecision, ...]
    regime_payload: dict[str, Any] | None = None
    provenance: CalibrationProvenance | None = None
    schema: str = "selkie.learn.physical.v2"
    persistable: bool = True
    rw_turnaround_us_per_gb: float | None = None
    ceilings: PhysicalCeilings | None = None
    regime_identity_digest: str | None = None
    _records = {"provenance": CalibrationProvenance, "ceilings": PhysicalCeilings}

    def __post_init__(self):
        for value in (self.key_digest, self.design_digest, self.stock_profile_digest,
                      self.regime_digest, self.evidence_digest):
            check_digest(value)
        if (self.schema != "selkie.learn.physical.v2" or type(self.persistable) is not bool or
                type(self.decisions) is not tuple or any(type(d) is not ChannelDecision for d in self.decisions)
                or tuple(d.channel for d in self.decisions) != CHANNELS):
            raise ValueError("invalid physical schema or decision order")
        for d, values in zip(self.decisions, ((self.dram_read_gbs, self.dram_write_gbs),
                                             (self.graphed_issue_us,), (self.direct_launch_us,),
                                             (self.serial_drain_us,)), strict=True):
            _positive_values(*values)
            if (d.accepted is not getattr(self, d.channel + "_accepted")
                    or any((v is not None) != d.accepted for v in values)):
                raise ValueError("inconsistent active channel")
        if self.rw_turnaround_us_per_gb is not None:
            _finite(self.rw_turnaround_us_per_gb)
            if not self.bw_accepted or self.rw_turnaround_us_per_gb < 0:
                raise ValueError("invalid read/write turnaround")
        if self.drain_accepted:
            if self.drain_mode not in ("direct", "graphed", "device") or self.drain_kind not in (
                    "incremental", "total_step"):
                raise ValueError("missing drain convention")
        elif self.drain_mode is not None or self.drain_kind is not None:
            raise ValueError("inactive drain")
        if self.provenance is not None and (type(self.provenance) is not CalibrationProvenance or
                self.provenance.channels != self.channels or self.provenance.namespace_digest != self.key_digest):
            raise ValueError("inconsistent provenance")
        _freeze_payload(self)
        if self.regime_identity_digest is not None:
            check_digest(self.regime_identity_digest)
        if self.persistable and (any(d.accepted and d.reasons for d in self.decisions) or
                                 (self.regime_payload or {}).get("contention")):
            raise ValueError("nonpersistent calibration evidence")

    @property
    def channels(self):
        return tuple(d.channel for d in self.decisions if d.accepted)

    @classmethod
    def from_dict(cls, data):
        values = dict(data)
        values.setdefault("rw_turnaround_us_per_gb", None)  # Initial v2 snapshots.
        values.setdefault("ceilings", None)
        values.setdefault("regime_identity_digest", None)
        values["decisions"] = tuple(ChannelDecision.from_dict(d) for d in _tuple(values.get("decisions")))
        return super(PhysicalFit, cls).from_dict(values)


def model_digest(decision, values):
    """Bind the channel's validation and incumbent to the coefficients actually scored."""
    metrics = decision.to_dict()
    del metrics["validated_model_digest"]
    return digest_json((metrics, values))


def channel_digest(fit, channel):
    decision = next(d for d in fit.decisions if d.channel == channel)
    values = {field: getattr(fit, field) for field in CHANNEL_FIELDS[channel]}
    if channel == "drain":
        values.update(drain_kind=fit.drain_kind, drain_mode=fit.drain_mode)
    return model_digest(decision, values)


def channel_freshness(generation, *, now_ns=None, clock_core_mhz=None, clock_memory_mhz=None):
    """Clock inputs must be sustained active measurements, never idle samples."""
    now = time.time_ns() if now_ns is None else now_ns
    result = {}
    fit = generation if isinstance(generation, PhysicalFit) else generation.fit
    for decision in fit.decisions:
        c = decision.channel
        start = decision.acquired_unix_ns
        expiry = decision.expires_unix_ns
        cur, old, threshold = ((clock_memory_mhz, decision.clock_memory_mhz, .05) if c == "bw" else
                               (clock_core_mhz, decision.clock_core_mhz, .10))
        shifted = cur is not None and old and abs(cur / old - 1) > threshold + 1e-12
        if (not decision.accepted or start is None or expiry is None or now < start or
                now >= min(expiry, start + EXPIRE_NS) or shifted):
            result[c] = "expired"
        else:
            result[c] = "stale" if now - start >= DAY_NS else "fresh"
    return result


@dataclass(frozen=True, slots=True)
class PhysicalGeneration(_PhysicalRecord):
    generation: int
    fit: PhysicalFit
    created_unix_ns: int
    expires_unix_ns: int
    clock_core_mhz: float | None
    clock_memory_mhz: float | None
    temperature_c: float | None
    power_limit_w: float | None
    validation_digest: str
    measurement_contract_digest: str
    _records = {"fit": PhysicalFit}

    def __post_init__(self):
        _uint(self.generation, self.created_unix_ns, self.expires_unix_ns)
        if (not self.generation or self.created_unix_ns >= self.expires_unix_ns or
                type(self.fit) is not PhysicalFit or not self.fit.persistable or not self.fit.channels):
            raise ValueError("invalid physical generation")
        check_digest(self.validation_digest)
        check_digest(self.measurement_contract_digest)
        _telemetry(self)


@dataclass(frozen=True, slots=True)
class PhysicalCache(_PhysicalRecord):
    key_digest: str
    generation: int
    current: PhysicalGeneration | None
    previous: PhysicalGeneration | None = None
    quarantined_digests: tuple[str, ...] = ()
    drift: tuple[tuple[Channel, CusumDriftState], ...] = ()
    schema: str = "selkie.learn.physical_cache.v2"
    previous_drift: tuple[tuple[Channel, CusumDriftState], ...] = ()
    _arrays = ("quarantined_digests",)
    _records = {"current": PhysicalGeneration, "previous": PhysicalGeneration}

    def __post_init__(self):
        check_digest(self.key_digest)
        _uint(self.generation)
        _strings_tuple(self.quarantined_digests)
        for digest in self.quarantined_digests:
            check_digest(digest)
        if self.schema != "selkie.learn.physical_cache.v2" or type(self.drift) is not tuple:
            raise ValueError("invalid cache schema")
        for states in (self.drift, self.previous_drift):
            if type(states) is not tuple or any(type(pair) is not tuple or len(pair) != 2 or
                                               type(pair[1]) is not CusumDriftState for pair in states):
                raise ValueError("invalid drift")
            _channels(tuple(c for c, _ in states))
        for item in (self.current, self.previous):
            if item is not None and (type(item) is not PhysicalGeneration or item.fit.key_digest != self.key_digest
                                     or item.fit.evidence_digest in self.quarantined_digests):
                raise ValueError("invalid physical cache identity")
        if (self.current and self.current.generation != self.generation or
                self.previous and self.previous.generation >= self.generation):
            raise ValueError("invalid generation ordering")

    def to_dict(self):
        return _seal(**super(PhysicalCache, self).to_dict())

    @classmethod
    def from_dict(cls, data):
        _checked(data, "selkie.learn.physical_cache.v2",
                 "key_digest generation current previous quarantined_digests drift" +
                 (" previous_drift" if "previous_drift" in data else ""))
        values = dict(data)
        del values["payload_sha256"]
        for name in ("drift", "previous_drift"):
            values[name] = tuple((c, CusumDriftState.from_dict(state))
                                 for c, state in map(_tuple, _tuple(values.get(name, []))))
        return super(PhysicalCache, cls).from_dict(values)


@dataclass(frozen=True, slots=True, kw_only=True)
class KernelResourceFacts(_PhysicalRecord):
    key_digest: str
    schedule_digest: str
    executable_digest: str
    threads_per_group: int
    registers_per_thread: int | None = None
    local_bytes_per_thread: int | None = None
    scratch_bytes_per_thread: int | None = None
    shared_bytes_per_group: int | None = None
    resident_groups_per_core: int | None = None
    theoretical_occupancy: float | None = None
    source: Literal["compiler", "driver", "runtime"]

    def __post_init__(self):
        for digest in (self.key_digest, self.schedule_digest, self.executable_digest):
            check_digest(digest)
        _uint(self.threads_per_group, *(v for v in (self.registers_per_thread, self.local_bytes_per_thread,
              self.scratch_bytes_per_thread, self.shared_bytes_per_group, self.resident_groups_per_core)
              if v is not None))
        if not self.threads_per_group or self.source not in ("compiler", "driver", "runtime"):
            raise ValueError("invalid kernel resource source or geometry")
        if self.theoretical_occupancy is not None:
            _finite(self.theoretical_occupancy)
            if not 0 <= self.theoretical_occupancy <= 1:
                raise ValueError("invalid occupancy")


@dataclass(frozen=True, slots=True)
class KernelAttrsV1(_PhysicalRecord):
    backend: str
    symbol: str
    image_digest: str
    block_threads: int
    dynamic_smem_bytes: int
    regs: int | None
    local_bytes: int | None
    static_smem_bytes: int | None
    max_threads_per_block: int | None
    occupancy_blocks_per_sm: int | None
    max_threads_per_sm: int | None
    warp_size: int
    core_kind: Literal["sm", "cu", "apple_gpu_core"]

    def __post_init__(self):
        _tokens(self.backend, self.symbol)
        check_digest(self.image_digest)
        _uint(self.block_threads, self.dynamic_smem_bytes, self.warp_size,
              *(v for v in (self.regs, self.local_bytes, self.static_smem_bytes, self.max_threads_per_block,
                             self.occupancy_blocks_per_sm, self.max_threads_per_sm) if v is not None))
        if (self.core_kind not in ("sm", "cu", "apple_gpu_core") or not self.warp_size or
                not self.block_threads or self.max_threads_per_sm == 0 or
                self.max_threads_per_block is not None and self.block_threads > self.max_threads_per_block):
            raise ValueError("invalid kernel geometry")

    def to_resource_facts(self, *, key_digest, schedule_digest, source="driver"):
        occ = None
        if self.occupancy_blocks_per_sm is not None and self.max_threads_per_sm:
            occ = self.block_threads * self.occupancy_blocks_per_sm / self.max_threads_per_sm
        return KernelResourceFacts(key_digest=key_digest, schedule_digest=schedule_digest,
            executable_digest=self.image_digest, threads_per_group=self.block_threads,
            registers_per_thread=self.regs, local_bytes_per_thread=self.local_bytes,
            shared_bytes_per_group=(None if self.static_smem_bytes is None else
                                    self.static_smem_bytes + self.dynamic_smem_bytes),
            resident_groups_per_core=self.occupancy_blocks_per_sm, theoretical_occupancy=occ, source=source)


def to_resource_facts(attrs: KernelAttrsV1, *, key_digest: str, schedule_digest: str,
                      source="driver") -> KernelResourceFacts:
    return attrs.to_resource_facts(key_digest=key_digest, schedule_digest=schedule_digest, source=source)


@dataclass(frozen=True, slots=True)
class BatchTimingV1(_PhysicalRecord):
    timer: Literal["cuda_event", "hip_event", "metal4_timestamp"]
    mode: Literal["graph_chain", "graph_parallel", "metal_batch"]
    inner_rows: int
    launches_per_row: int
    batch_us: tuple[float, ...]
    raw_us: tuple[float, ...]
    perturbation_pct: float | None
    anchor_drift_pct: float | None
    _arrays = ("batch_us", "raw_us")

    def __post_init__(self):
        _uint(self.inner_rows, self.launches_per_row)
        if (self.timer not in ("cuda_event", "hip_event", "metal4_timestamp") or
                self.mode not in ("graph_chain", "graph_parallel", "metal_batch") or
                not self.inner_rows or not self.launches_per_row or type(self.batch_us) is not tuple or
                type(self.raw_us) is not tuple or not self.raw_us or len(self.batch_us) != len(self.raw_us)):
            raise ValueError("invalid batch timing")
        _finite(*self.batch_us, *self.raw_us, *(v for v in (self.perturbation_pct, self.anchor_drift_pct)
                                             if v is not None))
        if any(r <= 0 or not math.isclose(b / self.inner_rows, r, rel_tol=1e-6)
               for b, r in zip(self.batch_us, self.raw_us)):
            raise ValueError("inconsistent normalization")


@dataclass(frozen=True, slots=True)
class LaunchDiagnosticsV1(_PhysicalRecord):
    direct_launch_us: float | None
    graphed_issue_us: float | None
    serial_step_us: float | None
    serial_drain_us: float | None
    graph_launch_us: float | None
    raw_barrier_us: float | None
    drain_kind: DrainKind | None

    def __post_init__(self):
        _positive_values(self.direct_launch_us, self.graphed_issue_us, self.serial_step_us,
                         self.serial_drain_us, self.graph_launch_us)
        if self.raw_barrier_us is not None:
            _finite(self.raw_barrier_us)
        if self.drain_kind not in ("incremental", "total_step", None) or (
                self.serial_drain_us is not None and self.drain_kind is None):
            raise ValueError("invalid drain convention")


@dataclass(frozen=True, slots=True)
class LearningCapabilities(_PhysicalRecord):
    roof_channels: frozenset[Channel]
    workload_compile: bool
    workload_verify: bool
    matched_measurement: bool
    activation: bool
    rollback: bool
    static_resources: bool
    diagnostics: bool

    def __post_init__(self):
        if type(self.roof_channels) is not frozenset or any(type(getattr(self, f.name)) is not bool
                for f in fields(self) if f.name != "roof_channels"):
            raise ValueError("invalid capability declaration")
        _channels(tuple(self.roof_channels))

    @classmethod
    def from_dict(cls, data):
        values = dict(data)
        channels = _tuple(values.get("roof_channels"))
        _channels(channels)
        values["roof_channels"] = frozenset(channels)
        return super(LearningCapabilities, cls).from_dict(values)
