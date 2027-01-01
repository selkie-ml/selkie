"""Immutable CPU contracts shared by local learning, promotion and export."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
from types import MappingProxyType
from typing import Literal, Mapping, Protocol

import numpy as np

from ..learn_math import (FAMILIES, Observation, canonical_json, check_digest,
                          closed, digest_json)
from ..target import (CounterSample, LearnKey, PhysicalCalibrationOverlay, SkuFingerprint,
                      TargetProfile)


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
        if self.backend not in ("cuda_cute", "metal4", "metal4_nax", "metal3_simdgroup", "tpu_pallas") or self.format not in (
                "cubin", "metallib", "metal_archive", "xla", "xla_cache"):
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


class LearningBackend(Protocol):
    def identity(self) -> LiveIdentity: ...

    def roof_packet(
        self, request: RoofRequest, *, deadline_ns: int,
    ) -> RoofPacket: ...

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
    status: Literal["pending", "crossed", "aborted", "expired"]
    abba_contrasts: tuple[float, ...] = ()
    baab_contrasts: tuple[float, ...] = ()
    u_mean: float = 0.
    u_m2: float = 0.

    def __post_init__(self):
        for d in (self.comparison_digest, self.context_digest, self.baseline_digest,
                  self.candidate_digest, self.measurement_contract_digest):
            check_digest(d)
        _uint(self.comparison_index, self.n_blocks)
        if (not self.comparison_index or self.status not in ("pending", "crossed", "aborted", "expired")
                or type(self.log_wealth) is not tuple or len(self.log_wealth) not in (4, 5)
                or type(self.abba_contrasts) is not tuple or type(self.baab_contrasts) is not tuple
                or len(self.abba_contrasts) + len(self.baab_contrasts) not in (0, self.n_blocks)):
            raise ValueError("invalid campaign")
        _finite(self.tau, self.envelope, *self.log_wealth, self.u_mean, self.u_m2,
                *self.abba_contrasts, *self.baab_contrasts)

    @classmethod
    def from_dict(cls, data):
        if type(data) is not dict or "log_wealth" not in data:
            raise ValueError("invalid campaign")
        # Older v1 records predate resumable order statistics.
        values = dict(abba_contrasts=[], baab_contrasts=[], u_mean=0., u_m2=0.) | data
        for name in ("log_wealth", "abba_contrasts", "baab_contrasts"):
            values[name] = _tuple(values[name])
        return super(Campaign, cls).from_dict(values)


@dataclass(frozen=True, slots=True)
class MonitorRecord(Monitor, _Record):
    comparison_index: int | None = None
    trigger_digest: str | None = None
    max_kl: float | None = None
    require_exact: bool = False

    @classmethod
    def from_dict(cls, data):
        defaults = dict(comparison_index=None, trigger_digest=None, max_kl=None, require_exact=False)
        return super(MonitorRecord, cls).from_dict(defaults | data)

    def __post_init__(self):
        for d in (self.context_digest, self.checkpoint_digest, self.selected_digest):
            check_digest(d)
        _uint(self.n)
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


REASON_CODES = frozenset(("CORRUPT_EVIDENCE", "CORRUPT_CONTROL", "CHECKSUM_MISMATCH", "INVALID_CHECKPOINT",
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
