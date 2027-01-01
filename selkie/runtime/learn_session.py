"""Synchronous, opt-in learning. Hardware work runs only through explicit services."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from functools import wraps
from itertools import product
import math
import random
import secrets
from statistics import median
import time
from typing import Callable, Literal

from ..counters import KernelCounterRecord, ResidualCalibrator, validate_counter_batch
from ..learn_math import Design, FAMILIES, canonical_json, check_digest, digest_json, summarize
from ..lower.counter_guided import RewriteProposal, RewriteRuleId
from ..lower.learn_verify import (ALPHA_LIFETIME_DEFAULT, EmpiricalKellyState, PairedPromotionService,
                                  block_log_contrast,
                                  compare_digest_for, draw_block_order, dvfs_order_consistent,
                                  verify_learning_rewrite)
from ..model_sim import backend_for_profile, resolve_profile, simulate_model
from ..models import Qwen4Config, build_model_spec, qwen4_speculative_pair
from ..optimize import _plan_for_learning
from ..representation_contracts import PROBE_MAX_BUDGET_MS, RepresentationRegime
from ..target import CounterSample, LearnKey, SYNTHETIC_M5U_PROFILE, TargetProfile
from ..verifier import verify_speculative_pair, verify_static_isolation
from .learn_artifacts import artifact_key
from .learn_contracts import (AcquisitionRequest, Bundle, Campaign, CandidateRef, ComparisonRequest, CompileGroup,
                              CompileRequest, DecisionRecord, EState, EvidenceService, Experiment, KinkRecordLike,
                              LiveIdentity, MatchedBlock, Monitor, MonitorRecord, OperationalRow,
                              Posterior, PromotionService, RoofRequest, SafetyProof, SchedulerService,
                              StaticDesignRow, Wave56Snapshot)
from .learn_export import measured_regret
from .learn_fit import (admit_roof_packet, apply_physical, fit_posterior, physical_priors,
                        predict_local_us, sample_environment, stock_digest)
from .learn_monitor import PromotionRollbackSentinel, start_monitor
from .learn_store import LearnStore, IncompatibleSchema, lock_budget
from .learn_calibration import (active_fit, active_overlay, admit_roof_channels, apply_provider_decision,
                                build_provenance, calibration_regime, channel_freshness, durable_fit,
                                merge_channels, next_cache, update_channel_drift)
from .learn_contracts import (CHANNELS, CalibrationBackend, CalibrationDegradedError,
                              CalibrationProvenance, Channel, PhysicalFit)
from .learn_registry import inspect_capabilities, packet_method, post_admission_translation


PASSIVE_DEADLINE_S = 4.8
PASSIVE_RESERVE_S = 0.2
MAX_VRAM_FRACTION = 0.90
# Predeclared absolute log(B/A) bound. A violation voids the entire campaign.
MATCHED_ENVELOPE = .25
MAX_CAMPAIGN_BLOCKS = 256
LEARN_REPORT_SCHEMA = "selkie.learn.report.v1"
LOSSY_KV_DTYPES = frozenset({"fp8", "fp8_e4m3fn", "fp8_e5m2", "q4", "q4_g64", "int4", "nvfp4", "fp4"})
KV_DTYPE_ALIASES = {"fp8": "fp8_e4m3fn"}


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


@dataclass(frozen=True, slots=True)
class TuneConfig:
    batch_sizes: tuple[int, ...] = (1,)
    tune_batch: bool = False
    draft_ms: tuple[int, ...] = (0, 1, 2, 3)
    burst_ks: tuple[int, ...] = (1,)
    kv_dtypes: tuple[str, ...] | None = None
    allow_kv_quant: bool = False
    max_kl: float | None = None
    sla_ms: float | None = None
    ctx: int = 2048
    budget_s: float = 30.
    max_ram_bytes: int | None = None
    baseline_kv_dtype: str = "bf16"
    max_ram_fraction: float = MAX_VRAM_FRACTION
    phase: Literal["decode", "prefill", "verify"] = "decode"
    representation_regime: RepresentationRegime | None = None
    blocks_per_call: int | None = None

    def __post_init__(self):
        if self.blocks_per_call is not None and (type(self.blocks_per_call) is not int or self.blocks_per_call < 1):
            raise ValueError("invalid block budget")
        if self.phase not in ("decode", "prefill", "verify"):
            raise ValueError("invalid tuning phase")
        if self.representation_regime is not None:
            self.representation_regime.to_dict()
        if type(self.tune_batch) is not bool or type(self.allow_kv_quant) is not bool:
            raise ValueError("tune_batch and allow_kv_quant require booleans")
        for name, minimum in (("batch_sizes", 1), ("draft_ms", 0), ("burst_ks", 1)):
            values = getattr(self, name)
            if (type(values) is not tuple or not values or any(type(v) is not int or v < minimum for v in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f"{name} must contain unique integers >= {minimum}")
        if not self.tune_batch and len(self.batch_sizes) > 1:
            raise ValueError("Sweeping multiple batch_sizes requires tune_batch=True")
        if self.allow_kv_quant:
            if not _positive(self.max_kl):
                raise ValueError("--allow-kv-quant requires a positive finite --max-kl")
        elif self.max_kl is not None:
            raise ValueError("--max-kl requires --allow-kv-quant")
        if self.baseline_kv_dtype not in ("bf16", "fp16"):
            raise ValueError("expected a lossless baseline KV dtype")
        if self.kv_dtypes is not None:
            if (type(self.kv_dtypes) is not tuple or not self.kv_dtypes or
                    any(type(v) is not str or v not in LOSSY_KV_DTYPES | {self.baseline_kv_dtype}
                        for v in self.kv_dtypes)):
                raise ValueError("invalid KV dtypes")
            normalized = tuple(KV_DTYPE_ALIASES.get(v, v) for v in self.kv_dtypes)
            if len(set(normalized)) != len(normalized):
                raise ValueError("duplicate KV dtype")
            if not self.allow_kv_quant and LOSSY_KV_DTYPES.intersection(normalized):
                raise ValueError("lossy KV requires --allow-kv-quant and --max-kl")
            object.__setattr__(self, "kv_dtypes", normalized)
        for name in ("ctx", "max_ram_bytes"):
            value = getattr(self, name)
            if name == "max_ram_bytes" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not _positive(self.budget_s):
            raise ValueError("--budget-s must be positive and finite")
        if self.sla_ms is not None and not _positive(self.sla_ms):
            raise ValueError("--sla-ms must be positive and finite")
        if not _positive(self.max_ram_fraction) or self.max_ram_fraction > MAX_VRAM_FRACTION:
            raise ValueError("max_ram_fraction must be in (0, 0.90]")


@dataclass(frozen=True, slots=True)
class TuneCell:
    batch_size: int
    draft_m: int
    verify_m: int
    kv_dtype: str
    burst_k: int
    status: Literal["measured", "promoted", "prediction_only", "unsupported", "rejected", "budget_exhausted"]
    executable: bool
    lossless: bool
    max_ulp: int | None = None
    kl_mbpb: float | None = None
    predicted_ms: float | None = None
    measured_ms: float | None = None
    ms_per_accepted_tok: float | None = None
    peak_ram_bytes: int | None = None
    compile_cost_s: float = 0.
    exec_cost_s: float = 0.
    candidate_digest: str | None = None
    comparison_index: int | None = None
    log_e: float | None = None
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class _CalibrationReport:
    calibration_status: str = "stock"
    calibration_generation: int | None = None
    calibrated_channels: tuple[Channel, ...] = ()
    calibration_reasons: tuple[str, ...] = ()
    calibration_provenance: CalibrationProvenance | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TuneReport(_CalibrationReport):
    schema: str = LEARN_REPORT_SCHEMA
    key_digest: str | None
    status: str
    selected_cell: TuneCell | None
    selection: str
    cells: tuple[TuneCell, ...]
    batch_pinned: bool
    kv_locked: bool
    budget_s: float
    elapsed_s: float
    remaining_s: float
    initial_gain: bool
    certified_gain: bool
    physical_accepted: bool
    compile_cache_hits: int
    compile_cache_misses: int
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class LearnResult(_CalibrationReport):
    schema: str = LEARN_REPORT_SCHEMA
    enabled: bool = True
    key_digest: str | None = None
    status: str = "prediction_only"
    physical_accepted: bool = False
    active_families: tuple[str, ...] = ()
    prediction_only_families: tuple[str, ...] = ()
    selection: str = "safe_incumbent"
    candidate_digest: str | None = None
    comparison_index: int | None = None
    blocks: int = 0
    log_e: float | None = None
    monitor_status: str | None = None
    compile_cache_hits: int = 0
    compile_cache_misses: int = 0
    wall_s: float = 0.
    reasons: tuple[str, ...] = ()
    initial_gain: bool = False
    certified_gain: bool = False
    optimize_result: object | None = None
    sim_report: object | None = None
    posterior: Posterior | None = None

    def to_learning_dict(self) -> dict:
        result = {f.name: getattr(self, f.name) for f in fields(self)
                  if f.name not in ("optimize_result", "sim_report", "posterior")}
        if self.calibration_provenance:
            result["calibration_provenance"] = self.calibration_provenance.to_dict()
        canonical_json(result)  # Fail closed on nonfinite metrics.
        return result


class _BudgetExhausted(Exception):
    pass


def _offline_target(name):
    # resolve_profile normally falls back to a registered live probe. A
    # learning session can only obtain a live profile through identity().
    if name in ("auto", "synthetic"):
        return SYNTHETIC_M5U_PROFILE
    if name in ("cuda_cute", "metal4", "metal4_nax", "metal3_simdgroup", "tpu_pallas", "rocm_hip", "cpu_sme", "host_cpu"):
        return None
    raise ValueError(f"unknown offline target {name!r}")


def _safety_error(proof, context, max_kl=None, require_exact=False):
    if (type(proof) is not SafetyProof or proof.context_digest != context
            or type(proof.leaked_bytes) is not int or proof.leaked_bytes != 0
            or type(proof.max_ulp) is not int or proof.max_ulp < 0
            or not all(v is True for v in (proof.finite, proof.parity_ok, proof.wipe_ok,
                                           proof.resources_ok, proof.isolation_ok,
                                           proof.coverage_ok, proof.real_bindings))):
        return "safety_failed"
    if (max_kl is None or require_exact) and proof.max_ulp != 0:
        return "lossless_parity_failed"
    kl = proof.kl_mbpb
    if (max_kl is not None or kl is not None) and (
            type(kl) not in (int, float) or not math.isfinite(kl) or kl < 0
            or max_kl is not None and kl > max_kl):
        return "kv_kl_exceeded"
    return None


def _safe_block(block, context, max_kl, require_exact=False):
    if (type(block) is not MatchedBlock or block.context_digest != context
            or block.state_matched is not True or block.telemetry_ok is not True
            or block.order not in ("ABBA", "BAAB") or type(block.proofs) is not tuple or not block.proofs
            or type(block.slot_ns) is not tuple or type(block.start_ns) is not tuple
            or len(block.slot_ns) != 4 or len(block.start_ns) != 4
            or any(type(x) is not int or x <= 0 for x in block.slot_ns)
            or any(type(x) is not int or x < 0 for x in block.start_ns)):
        return False
    # With a proof per slot, the A slots attest the lossless checkpoint.
    arms = block.order if len(block.proofs) == 4 else "B" * len(block.proofs)
    return all(_safety_error(p, context, max_kl if arm == "B" else None, require_exact) is None
               for arm, p in zip(arms, block.proofs, strict=True))


def _reference(key: LearnKey, context, schedule, *, executable: bool = True):
    # Address a prebound schedule by content. Only the backend can attest
    # that it has a real binding for this reference.
    digest = digest_json((context, schedule))
    return CandidateRef(context, digest, digest_json((key.compiler_hash, digest)), executable)


def _schedule(plan):
    return (plan.codec, plan.kv_codec, plan.speculative_m, plan.flash_splits, plan.split_k_qkv,
            plan.split_k_oproj, plan.weight_layout, plan.operand_staging, plan.swizzle_2d,
            plan.simdgroups, plan.concurrent_pairs, repr(plan.choices))


def _log_e(state):
    if not state.log_wealth:
        return None
    peak = max(state.log_wealth)
    return peak + math.log(math.fsum(math.exp(x - peak) for x in state.log_wealth) / len(state.log_wealth))


def _arm_times(block):
    return tuple(median(ns for label, ns in zip(block.order, block.slot_ns) if label == arm) / 1000
                 for arm in "AB")


def _decision(index, outcome, campaign, monitor, times):
    context = monitor.context_digest if monitor else campaign.context_digest
    candidate = monitor.selected_digest if monitor else campaign.candidate_digest
    baseline = monitor.checkpoint_digest if monitor else campaign.baseline_digest
    # Rollback measures regret for the deployed candidate that triggered it.
    use_candidate = outcome in ("promoted", "rolled_back")
    selected, comparator = (candidate, baseline) if use_candidate else (baseline, candidate)
    selected_us, comparator_us = (times[::-1] if use_candidate else times) if times else (None, None)
    return DecisionRecord(
        index, context, selected, comparator, selected_us, comparator_us,
        measured_regret(selected_us, times) if times else None, "measured" if times else "unavailable",
        None, outcome, campaign.comparison_index if campaign else monitor.comparison_index,
        _log_e(campaign) if campaign else None)


@dataclass(frozen=True, slots=True)
class _Trial:
    request: ComparisonRequest
    state: EState
    proof: SafetyProof
    times: tuple[float, float]
    max_kl: float | None
    require_exact: bool


def _bounded_io(operation):
    """Impose the same outer limit on indirect calls into the private store."""
    @wraps(operation)
    def run(self, *args, **kwargs):
        if operation.__name__ == "tune":
            budget = (args[1] if len(args) > 1 else kwargs["config"]).budget_s
        else:
            budget = self.passive_deadline_s - self.passive_reserve_s
        with lock_budget(time.monotonic_ns() + round(budget * 1e9) - self._discovery_ns):
            return operation(self, *args, **kwargs)
    return run


class LearningSession:
    def __init__(self, target="auto", *, root=None, kink_record: KinkRecordLike | None = None,
                 backend: CalibrationBackend | None = None, evidence: EvidenceService | None = None,
                 promotion: PromotionService | None = None, scheduler: SchedulerService | None = None,
                 clock_ns: Callable[[], int] | None = None, passive_deadline_s: float = PASSIVE_DEADLINE_S,
                 passive_reserve_s: float = PASSIVE_RESERVE_S,
                 learning_mode: Literal["auto", "prediction_only"] = "auto", strict_calibration: bool = False):
        if learning_mode not in ("auto", "prediction_only") or type(strict_calibration) is not bool:
            raise ValueError("invalid learning options")
        self.learning_mode, self.strict_calibration = learning_mode, strict_calibration
        if learning_mode == "prediction_only":
            backend = evidence = scheduler = promotion = None
        self._fit: PhysicalFit | None = None
        self.translation = None
        self._translation_generation = None
        self._reservation_owner = secrets.token_hex(16)
        self._legacy_aliases = {}
        self._generation = None
        self._effective = self._effective_key = None
        self._calibration_reasons = ()
        self._cache_hit = False
        self._reader = None
        self._design_cache = None
        self._refresh = False
        self._caps = None
        if (not _positive(passive_deadline_s) or type(passive_reserve_s) not in (int, float)
                or not math.isfinite(passive_reserve_s) or passive_reserve_s < 0):
            raise ValueError("invalid passive time limits")
        self.target, self.root, self.kink_record = target, root, kink_record
        self.backend, self.evidence, self.promotion, self.scheduler = backend, evidence, promotion, scheduler
        self._clock_ns = clock_ns or time.monotonic_ns
        self._discovery_ns = 0
        self._clock_origin = time.time_ns() - clock_ns() if clock_ns else None
        self.provider_diagnostics = {}
        self.passive_deadline_s, self.passive_reserve_s = passive_deadline_s, passive_reserve_s
        self._identity: LiveIdentity | None = None
        self._store: LearnStore | None = None
        self._posterior: Posterior | None = None
        self._monitor: MonitorRecord | None = None
        self._monitors: dict[str, MonitorRecord] = {}
        self.incumbent_by_context: dict[str, CandidateRef] = {}
        self._control_generation = 0
        self._pending_confirm = False
        self._trigger_block = None
        self._trigger_end_ns: dict[str, int] = {}
        self._seen_blocks: dict[str, set[str]] = {}
        self._sentinels: dict[str, PromotionRollbackSentinel] = {}
        self._sentinel: PromotionRollbackSentinel | None = None
        self._campaigns: dict[str, Campaign] = {}
        self._states: dict[str, EState] = {}
        self._completed_experiments: set[str] = set()
        self._quarantined: set[tuple[str, str]] = set()
        self._rng = random.Random(4904)
        self._checkpoint: CandidateRef | None = None
        self._max_kl = None
        self._require_exact = False
        self._closed = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError("closed learning session")
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                if self.backend is not None:
                    self.backend.close()
            finally:
                if self._reader is not None:
                    self._reader.close()
                if self._store is not None:
                    self._store.close()

    def _check(self, deadline):
        if deadline is not None and self._clock_ns() >= deadline:
            raise _BudgetExhausted

    def _elapsed(self, start):
        return max(0., (self._clock_ns() - start) / 1e9)

    def _snapshot(self, deadline=None):
        if self._closed:
            raise RuntimeError("closed learning session")
        if self.evidence is not None:
            self._posterior = self.evidence.snapshot()
        self._check(deadline)
        if self.backend is not None:
            if self._identity is None:
                identity = self.backend.identity()
                if type(identity) is not LiveIdentity:
                    raise ValueError("expected live identity")
                self._identity = identity
            key = self._identity.key
            if self._posterior is not None and self._posterior.key != key:
                raise ValueError("posterior namespace mismatch")
            self._check(deadline)
            if self._store is None:
                self._store = LearnStore.open(key, root=self.root, deadline_ns=self._io_deadline(deadline))
            self._hydrate(self._store.read_control(deadline_ns=self._io_deadline(deadline)))
            if self.evidence is None and self._posterior is None and not self._fit:
                self._check(deadline)
                design = self._design()
                self._posterior = fit_posterior(self._store.read_evidence(design=design, deadline_ns=self._io_deadline(deadline)),
                                                profile=self._identity.profile, key=key, design=design)
        return self._posterior

    def _durable_ref(self, ctx, m, blocked, fallback=None):
        """Resolve a checkpoint by direct lookup in one durable control snapshot."""
        if m:
            if (m.status == "active" or m.trigger_digest) and (ctx, m.selected_digest) not in blocked:
                return self._monitor_ref(m, checkpoint=False)
            if (ctx, m.checkpoint_digest) not in blocked:
                return self._monitor_ref(m, checkpoint=True)
            if m.initial_digest and (ctx, m.initial_digest) not in blocked:
                return self._stored_ref(ctx, m.initial_digest, m.initial_artifact)
        if fallback and (ctx, fallback.schedule_digest) not in blocked:
            return fallback
        raise RuntimeError("no safe durable checkpoint")

    def _recover_reservations(self, control):
        for c in control.campaigns:
            if not c.activation_reserved or (c.reservation_expires_ns or 0) > self._now():
                continue
            ctx = c.context_digest
            with self._store.deployment_lock(ctx, recovery=True):
                control = self._store.read_control()
                if c not in control.campaigns:
                    continue
                base = self._stored_ref(ctx, c.baseline_digest, c.baseline_artifact)
                monitor = next((m for m in control.monitors if m.context_digest == ctx), None)
                self.backend.restore(self._durable_ref(ctx, monitor, {q[:2] for q in control.quarantine}, base))
                released = replace(c, activation_reserved=False, reservation_owner=None, reservation_expires_ns=None)
                def release(current):
                    return replace(current, generation=current.generation + 1,
                                   campaigns=tuple(released if item == c else item for item in current.campaigns))
                control = self._store.update_control(release)
        return control

    def _hydrate(self, control, *, recover=True):
        if recover:
            control = self._recover_reservations(control)
        self._control_generation = control.generation
        self._campaigns = {c.candidate_digest: c for c in control.campaigns}
        for c in self._campaigns.values():
            if c.status in ("pending", "superseded"):
                self._completed_experiments.discard(c.candidate_digest)
            else:
                self._completed_experiments.add(c.candidate_digest)
        self._quarantined.update((ctx, ref) for ctx, ref, _, _ in control.quarantine)
        for m in control.monitors:
            if self._monitors.get(m.context_digest) != m:
                self._sentinels.pop(m.context_digest, None)
        self._monitors = {m.context_digest: m for m in control.monitors}
        self._trigger_end_ns = {m.context_digest: m.trigger_end_ns for m in control.monitors
                                if m.trigger_end_ns is not None}
        self._seen_blocks = {m.context_digest: set(m.recent_block_digests) for m in control.monitors}
        self.incumbent_by_context = {ctx: self._durable_ref(ctx, m, self._quarantined)
                                     for ctx, m in self._monitors.items()}
        active = [m for m in control.monitors if (m.status == "active" or m.trigger_digest)
                  and self.incumbent_by_context[m.context_digest].schedule_digest == m.selected_digest]
        if active:
            monitor = max(active, key=lambda m: (m.trigger_digest is not None, m.comparison_index or 0))
            if monitor != self._monitor:
                self._set_monitor(monitor)
        elif self._monitor is not None:
            self._monitor = next((m for m in control.monitors if m.context_digest == self._monitor.context_digest), None)
            self._pending_confirm = False

    def _monitor_ref(self, m, *, checkpoint):
        digest = m.checkpoint_digest if checkpoint else m.selected_digest
        artifact = m.checkpoint_artifact if checkpoint else m.selected_artifact
        return self._stored_ref(m.context_digest, digest, artifact)

    def _stored_ref(self, ctx, digest, artifact):
        # Legacy v1 monitors predate compiled artifact identity.
        return CandidateRef(ctx, digest, artifact or digest_json(
            (self._identity.key.compiler_hash, digest)), True)

    def _confirming(self, context):
        monitor = self._monitors.get(context)
        return monitor is not None and monitor.trigger_digest is not None

    def _set_monitor(self, monitor):
        ctx = monitor.context_digest
        self._monitor = monitor
        self._monitors[ctx] = monitor
        sentinel = PromotionRollbackSentinel(replace(monitor, trigger_digest=None), tau=monitor.tau)
        self._sentinels[ctx] = sentinel
        self._sentinel = sentinel
        self._pending_confirm = monitor.trigger_digest is not None
        self._trigger_block = None
        self._max_kl, self._require_exact = monitor.max_kl, monitor.require_exact
        self._checkpoint = self._monitor_ref(monitor, checkpoint=True)
        self.incumbent_by_context[ctx] = self._monitor_ref(monitor, checkpoint=False)

    def _design(self):
        if self._design_cache is None:
            self._design_cache = Design(key_digest=self._identity.key.digest,
                                        physical_priors=physical_priors(self._identity.profile))
        return self._design_cache

    def _io_deadline(self, deadline):
        # Injected test clocks can have a different epoch from POSIX monotonic.
        if deadline is not None:
            return time.monotonic_ns() + max(0, deadline - self._clock_ns())

    @property
    def _executable(self):
        c = self._caps
        return bool(c and c.workload_compile and c.workload_verify and c.matched_measurement
                    and c.activation and c.rollback)

    def _calibration_report(self):
        reasons = self._calibration_reasons
        if not self._physical and not reasons:
            reasons = ("PREDICTION_ONLY" if self.learning_mode == "prediction_only" else "NO_CALIBRATION",)
        prov = build_provenance(self._fit, namespace_digest=self._identity.key.digest if self._identity else None,
                                stale=bool(self._fit and self._fit.provenance.state == "STALE_CACHED"),
                                reasons=reasons)
        if self._physical and not self._fit:
            prov = CalibrationProvenance("PARTIAL_CALIBRATED", ("bw", "graphed_issue", "drain"),
                                         ("V1",), self._posterior.key.digest)
        status = ("stale" if prov.state == "STALE_CACHED" else "cached" if self._cache_hit else
                  "complete" if prov.state == "FULL_CALIBRATED" else "partial" if self._physical else
                  "rejected" if self._calibration_reasons else "stock")
        return dict(calibration_status=status, calibration_generation=self._generation,
                    calibrated_channels=prov.channels, calibration_reasons=prov.reasons,
                    calibration_provenance=prov)

    @property
    def calibration_provenance(self):
        return self._calibration_report()["calibration_provenance"]

    def _start(self):
        start = self._clock_ns() - self._discovery_ns
        self._discovery_ns = 0
        return start

    def _now(self):
        # An injected monotonic clock can advance independently of wall time.
        if self._clock_origin is None:
            return time.time_ns()
        return max(time.time_ns(), self._clock_origin + self._clock_ns())

    def _clocks(self):
        return dict(clock_core_mhz=getattr(self.backend, "sustained_clock_core_mhz", None),
                    clock_memory_mhz=getattr(self.backend, "sustained_clock_memory_mhz", None))

    def _expire(self):
        if self._fit:
            self._fit = active_overlay(self._fit, now_ns=self._now(), **self._clocks())
            if not self._fit:
                self._generation = self._effective_key = self._effective = None
                self._cache_hit = False
        if not self._fit or self._generation != self._translation_generation:
            self.translation = self._translation_generation = None

    def _collect_packet(self, request, deadline):
        acquire = packet_method(self.backend)
        if acquire is None:
            return None
        self._check(deadline)
        try:
            packet = acquire(request, deadline_ns=deadline)
        except (OSError, RuntimeError) as exc:
            if type(exc).__name__ == "TeardownWipeError" or "wipe" in str(exc).lower():
                self.close()
            raise
        proof = getattr(packet, "safety", None)
        if proof is not None and (not getattr(proof, "wipe_ok", True) or getattr(proof, "leaked_bytes", 0)):
            self.close()
            raise RuntimeError("calibration wipe failed")
        if packet is not None and (type(proof) is not SafetyProof or proof.isolation_ok is not True):
            self._calibration_reasons = ("SAFETY_FAILED",)
            return None
        self._check(deadline)
        if packet is None:
            self._calibration_reasons = ("NO_PACKET",)
        return packet

    def _provider_fit(self, packet, deadline):
        fit = getattr(self.backend, "fit_calibration", None)
        if callable(fit):
            self._check(deadline)
            diagnostics = fit(packet, records=(), anchors=())
            if not isinstance(diagnostics, dict):
                raise ValueError("invalid provider diagnostics")
            self.provider_diagnostics = diagnostics
            self._check(deadline)
            return diagnostics
        return None

    def _require_calibration(self):
        self._expire()
        if self.strict_calibration and not self._physical:
            raise CalibrationDegradedError(", ".join(self.calibration_provenance.reasons))

    def _ensure_physical(self, deadline_ns: int, *, cache_only=False) -> None:
        if self._closed:
            raise RuntimeError("closed learning session")
        self._calibration_reasons = ()
        try:
            self._acquire_physical(deadline_ns, cache_only=cache_only)
        except IncompatibleSchema:
            self._calibration_reasons = ("INCOMPATIBLE_SCHEMA",)
        except (OSError, ValueError, RuntimeError) as exc:
            if self._closed or isinstance(exc, TimeoutError):
                raise
            self._calibration_reasons = (str(exc) or type(exc).__name__,)
        self._require_calibration()
        if self._fit and self._fit.channels and self._generation is not None:
            self._attach_translation(deadline_ns, cache_only=cache_only)

    def _attach_translation(self, deadline, *, cache_only):
        self.translation = self._translation_generation = None
        # Revalidate even on a generation hit. Telemetry expires independently.
        end = self._io_deadline(deadline)
        if time.monotonic_ns() >= end:
            return
        try:
            with LearnStore.open(self._identity.key, root=self.root, readonly=cache_only, deadline_ns=end) as store:
                self.translation = post_admission_translation(
                    self.backend, store, deadline_ns=min(end, time.monotonic_ns() + int(PROBE_MAX_BUDGET_MS * 1e6)),
                    expected_generation=self._generation, cache_only=cache_only)
        except Exception:
            # Optional telemetry cannot invalidate an already admitted fit.
            return
        if self.translation is not None:
            self._translation_generation = self._generation

    def acquire_physical(self, *, cache_only=False):
        self._ensure_physical(self._start() + round(self.passive_deadline_s * 1e9), cache_only=cache_only)
        return self._fit

    def solve_hardware_plan(self, *args, use_coupled_pricing=False, **kwargs):
        from ..lower.hw_solver import solve_hardware_plan
        self.acquire_physical(cache_only=True)
        return solve_hardware_plan(self._profile(), *args, translation=self.translation,
                                   use_coupled_pricing=use_coupled_pricing, **kwargs)

    def whole_chip_fabric(self, *, translation_enabled=False, **kwargs):
        from .whole_chip_conc import fabric_from_hardware_knowledge
        self.acquire_physical(cache_only=True)
        return fabric_from_hardware_knowledge(self._profile().knowledge, translation=self.translation,
                                               translation_enabled=translation_enabled, **kwargs)

    def _acquire_physical(self, deadline, *, cache_only=False):
        self._expire()
        if self.learning_mode == "prediction_only":
            return
        if self.backend is None:
            self._snapshot(deadline)
            return
        self._check(deadline)
        if self._caps is None:
            self._caps = inspect_capabilities(self.backend)
        probe = getattr(self.backend, "probe_source_digest", None)
        # Preserve the explicit Wave 49 evidence service and its fixed ABI.
        acquire = packet_method(self.backend)
        legacy = acquire is not None and acquire == getattr(self.backend, "roof_packet", None)
        if (not probe and acquire is not None) or (legacy and self.evidence is not None):
            self._snapshot(deadline)
            if not cache_only and (not self._physical or self._refresh):
                self._roof(deadline)
            return
        if self._identity is None:
            self._identity = self.backend.identity()
            if type(self._identity) is not LiveIdentity:
                self._identity = None
                raise ValueError("expected live identity")
        if not probe or not self._caps.roof_channels:
            self._calibration_reasons = ("NO_ROOF_CHANNELS",)
            return
        check_digest(probe)
        identity = self._identity
        payload = getattr(self.backend, "regime_payload", None)
        regime = calibration_regime(identity, probe, payload,
                                    device_ceilings=getattr(self.backend, "device_ceilings", None))
        if self._fit and self._fit.regime_digest != regime:
            self._fit = self._generation = self._effective_key = self._effective = None
            self._cache_hit = False
        overlay = self._fit if self._fit and not self._fit.persistable else None
        if overlay and not self._refresh:
            return
        design = self._design()
        if self._reader is None:
            self._reader = LearnStore.open(identity.key, root=self.root, readonly=True,
                                           deadline_ns=self._io_deadline(deadline))
        try:
            cache = self._reader.read_physical(deadline_ns=self._io_deadline(deadline))
        except IncompatibleSchema:
            raise
        except ValueError:
            if cache_only:
                raise
            # Recheck under the exclusive lock before quarantining. A racing
            # writer might already have replaced the damaged generation.
            with LearnStore.open(identity.key, root=self.root, deadline_ns=self._io_deadline(deadline)) as store:
                try:
                    cache = store.read_physical(deadline_ns=self._io_deadline(deadline))
                except IncompatibleSchema:
                    raise
                except ValueError:
                    cache = None
        clocks = self._clocks()
        self._cache_hit = False
        self._generation = None
        self._fit = overlay
        durable = None
        pending = self._caps.roof_channels
        if cache and cache.current:
            current = cache.current
            if (current.measurement_contract_digest == probe and current.fit.regime_digest == regime
                    and current.fit.stock_profile_digest == stock_digest(identity.profile)
                    and current.fit.design_digest == design.design_digest):
                durable = active_fit(cache, now_ns=self._now(), **clocks)
                if not overlay:
                    self._fit = durable
                if durable and not overlay:
                    self._generation = current.generation
                    self._cache_hit = True
                    states = channel_freshness(current, now_ns=self._now(), **clocks)
                    # A failed channel must not turn every fresh partial hit
                    # into a probe. Retry it at the next scheduled refresh.
                    missing = {d.channel for d in current.fit.decisions if not d.accepted}
                    pending = {c for c in pending - missing
                               if states[c] != "fresh" or c not in self._fit.channels}
                    if pending:
                        pending.update(missing & self._caps.roof_channels)
                    elif getattr(self.backend, "capabilities", None) is not None:
                        pending.update(d.channel for d in current.fit.decisions
                                       if d.channel in self._caps.roof_channels and
                                       "NOT_REQUESTED" in d.reasons)
                    if not pending and not self._refresh:
                        return
        if cache_only:
            return
        if self._refresh:
            pending = self._caps.roof_channels
        cold_proof = getattr(self.backend, "cold_proof", "flush")
        rotating = cold_proof == "rotating_arena"
        request = RoofRequest(design.key_digest, design.design_digest, probe, "selkie.learn.roof.v2",
                              tuple(c for c in CHANNELS if c in pending), regime,
                              cold_proof=cold_proof,
                              arena_bytes=getattr(self.backend, "arena_bytes", None) if rotating else None,
                              rotation_slots=getattr(self.backend, "rotation_slots", None) if rotating else None)
        packet = self._collect_packet(request, deadline)
        if packet is None:
            return
        candidate = admit_roof_channels(packet, identity=identity, request=request, design=design,
                                         incumbent=durable, now_ns=self._now())
        provider_diag = self._provider_fit(packet, deadline)
        candidate = apply_provider_decision(candidate, provider_diag)
        self._calibration_reasons = candidate.provenance.reasons
        if not candidate.channels:
            return
        if cache and candidate.evidence_digest in cache.quarantined_digests:
            self._calibration_reasons = ("QUARANTINED",)
            return
        self._check(deadline)
        durable_cand = durable_fit(candidate)
        if durable_cand is not None:
            persisted = merge_channels(durable, durable_cand)
            new = next_cache(cache, persisted, probe, packet=packet, now_ns=self._now())
            with LearnStore.open(identity.key, root=self.root, deadline_ns=self._io_deadline(deadline)) as store:
                if not store.compare_exchange_physical(new.generation - 1, new,
                                                       deadline_ns=self._io_deadline(deadline)):
                    self._calibration_reasons = ("GENERATION_CHANGED",)
                    self._acquire_physical(deadline, cache_only=True)
                    return
            self._generation = new.generation
            merged = persisted
            if set(candidate.channels) - set(durable_cand.channels):
                merged = merge_channels(merged, candidate)
            if overlay and set(overlay.channels) - set(candidate.channels):
                # A partial refresh may update disk while other channels still
                # have eligible session-only measurements.
                merged = merge_channels(merged, merge_channels(overlay, candidate))
        else:
            merged = merge_channels(self._fit, candidate)
        self._fit = merged
        self._cache_hit = False

    def calibrate(self, *, budget_s: float | None = None, refresh: bool = False) -> PhysicalFit | None:
        budget = self.passive_deadline_s if budget_s is None else budget_s
        if not _positive(budget) or type(refresh) is not bool:
            raise ValueError("invalid calibration budget or refresh flag")
        self._refresh = refresh
        try:
            self._ensure_physical(self._start() + round(budget * 1e9))
        except (_BudgetExhausted, TimeoutError):
            self._calibration_reasons = ("BUDGET_EXHAUSTED",)
            self._require_calibration()
        finally:
            self._refresh = False
        return self._fit

    def _roof(self, deadline):
        if self.backend is None:
            return
        design = self._design()
        probe_digest = getattr(self.backend, "probe_source_digest", None) or self._identity.key.compiler_hash
        request = RoofRequest(design.key_digest, design.design_digest, probe_digest)
        packet = self._collect_packet(request, deadline)
        if packet is None:
            return
        admission = admit_roof_packet(packet, design=design, expected_sku=self._identity.sku,
                                      expected_context_digest=request.key_digest,
                                      allowlisted_probe_digests=frozenset({request.implementation_digest}))
        if not admission.accepted:
            return
        self._provider_fit(packet, deadline)
        self._check(deadline)
        if self.evidence is not None:
            self.evidence.ingest_roof(packet)
        else:
            self._store.merge_evidence(summarize(admission.observations, design=design), design=design,
                                       deadline_ns=self._io_deadline(deadline))
            self._posterior = None
        self._check(deadline)
        self._snapshot(deadline)

    @property
    def _physical(self):
        return self._fit is not None or self._posterior is not None and self._posterior.physical_accepted

    @property
    def _initial_gain(self):
        return self._physical or (self._posterior is not None and
                                  any(f.decision == "enabled" for f in self._posterior.families))

    def _profile(self):
        self._expire()
        profile = (self.target if isinstance(self.target, TargetProfile) else
                   self._identity.profile if self._identity else resolve_profile(self.target, probe_fn=_offline_target))
        if profile is None:
            return None
        if self._fit:
            token = (self._fit.key_digest, self._generation, self._fit.regime_digest,
                     self._fit.evidence_digest, self._fit.channels)
            if token != self._effective_key:
                fit = self._fit
                mode = fit.drain_mode
                if mode == "graphed" and not profile.knowledge.sync.has_graph:
                    mode = "direct"
                self._effective = apply_physical(profile, fit, mode=mode, stock_profile=self._identity.profile)
                self._effective_key = token
            return self._effective
        return apply_physical(profile, self._posterior) if self._physical else profile

    def _result(self, start, *, reasons=(), initial_gain=False, **values):
        posterior = self._posterior
        families = posterior.families if posterior else ()
        if self.backend is None and self.evidence is None:
            reasons = (*reasons, "no_live_identity")
        self._require_calibration()
        key = self._identity.key if self._identity else posterior.key if posterior else None
        return LearnResult(key_digest=key.digest if key else None, posterior=posterior, **self._calibration_report(),
                           physical_accepted=self._physical, initial_gain=initial_gain or self._initial_gain,
                           active_families=tuple(f.family for f in families if f.decision == "enabled"),
                           prediction_only_families=tuple(f.family for f in families if f.decision == "prediction_only"),
                           monitor_status=self._monitor.status if self._monitor else None,
                           wall_s=self._elapsed(start), reasons=reasons, **values)

    def simulate(self, spec, *, m=1, ctx=2048, e_l=1., codec_override=None, kv_codec_override=None,
                 allow_extrapolation=False, runtime="auto") -> LearnResult:
        start = self._start()
        if self.backend and getattr(self.backend, "probe_source_digest", None):
            if self._closed:
                raise RuntimeError("closed learning session")
            try:
                self._ensure_physical(start + round(self.passive_deadline_s * 1e9), cache_only=True)
            except (OSError, ValueError, _BudgetExhausted):
                self._calibration_reasons = ("CACHE_UNAVAILABLE",)
        else:
            self._snapshot()
        profile = self._profile()
        if profile is None:
            return self._result(start, status="unavailable")
        report = simulate_model(spec, profile, m=m, ctx=ctx, e_l=e_l, codec_override=codec_override,
                                kv_codec_override=kv_codec_override, allow_extrapolation=allow_extrapolation,
                                runtime=runtime, calibration_provenance=self.calibration_provenance if self._fit else None)
        return self._result(start, sim_report=report)

    def ingest_profile(self, records, *, spec=None, m=16, ctx=2048, runtime="auto") -> LearnResult:
        start = self._clock_ns()
        rows = tuple(records)
        if not rows:
            raise ValueError("empty profile")
        self._snapshot()
        if all(self._valid_row(row) for row in rows):
            validation = validate_counter_batch((row.sample for row in rows),
                                                expected_sku=self._identity.sku if self._identity else None)
            if validation.accepted and not any(sample_environment(validation.accepted_samples)):
                self._monitor_physical(rows)
                if self.evidence is not None and self.evidence.ingest_operational(rows).accepted:
                    self._snapshot()
                    return self._result(start)
        return self._result(start, status="diagnostic")

    def _monitor_physical(self, rows):
        """Score independent operational rows before ingesting their residuals."""
        self._expire()
        if not self._fit or not self._fit.persistable or self._generation is None:
            return
        stock, live = self._identity.profile, self._profile()
        batches = {}

        def rates(p, mode):
            issue = p.knowledge.sync.eager_dispatch_us if mode == "direct" else p.issue_us
            return p.dram_read_gbs, p.dram_write_gbs, issue, p.serial_drain_us

        for row in rows:
            sample = row.sample
            mode = sample.static_attrs.get("dispatch_mode", "graphed")
            launch = "direct_launch" if mode == "direct" else "graphed_issue"
            axes = ("bw", "bw", launch, "drain")
            active = {c for c, weight in zip(axes, row.design.physical) if weight}
            if len(active) != 1 or not active.issubset(self._fit.channels):
                continue
            channel, = active
            if channel == "drain" and mode != self._fit.drain_mode:
                continue
            shift = math.fsum(w * math.log(b/a) for w, a, b in
                              zip(row.design.physical, rates(stock, mode), rates(live, mode)))
            sigma = max(.01 if channel == "bw" else .03, (sample.iqr_over_median or 0.) / 1.349)
            z = (math.log(sample.duration_us / row.stock_us) - shift) / sigma
            batches.setdefault(channel, []).append(z)
        for channel, scores in batches.items():
            self.observe_calibration(channel, scores, generation=self._generation)

    def observe_calibration(self, channel, z_scores, *, generation):
        """Record one out-of-sample residual batch against its acquisition generation."""
        if self._closed:
            raise RuntimeError("closed learning session")
        self._expire()
        if (not self._fit or not self._fit.persistable or channel not in self._fit.channels or
                not generation or generation != self._generation):
            return False
        with LearnStore.open(self._identity.key, root=self.root) as store:
            cache = store.read_physical()
            if not cache or cache.generation != generation:
                return False
            updated = update_channel_drift(cache, channel, z_scores)
            if not store.compare_exchange_physical(generation, updated):
                return False
        self._fit = active_fit(updated, now_ns=self._now(), **self._clocks())
        self._generation = updated.generation if self._fit else None
        if not self._fit:
            self.translation = self._translation_generation = None
        return True

    def _valid_row(self, row):
        key = self._identity.key if self._identity else self._posterior.key if self._posterior else None
        if (type(row) is not OperationalRow or type(row.sample) is not CounterSample
                or type(row.design) is not StaticDesignRow or key is None
                or row.key_digest != key.digest or row.sample.parity_ok is not True
                or not _positive(row.stock_us) or row.design.family != row.sample.kernel_class
                or row.design.family not in FAMILIES - {"physical"}
                or (row.group_id, row.schedule_id) != (row.sample.group_id, row.sample.candidate_id)
                or type(row.safety) is not SafetyProof or _safety_error(row.safety, row.safety.context_digest)):
            return False
        try:
            for digest in (row.group_id, row.schedule_id, row.safety.context_digest):
                check_digest(digest)
        except ValueError:
            return False
        return True

    def _experiment(self, ref, batch, predicted_us, family):
        return Experiment(ref.schedule_digest, ref.context_digest, ref.schedule_digest, family, batch,
                          (ref.artifact_digest,), (1.,), 1., predicted_us, predicted_us / 1e6, 0., bool(ref.executable))

    def _compile_request(self, ref, experiment):
        key = self._identity.key
        digest_fn = getattr(self.backend, "source_digest_for", None)
        source = digest_fn(ref, experiment) if callable(digest_fn) else ref.context_digest
        backend = getattr(self.backend, "backend", None) or backend_for_profile(self._identity.profile)
        return CompileRequest(key, ref.schedule_digest, source, key.compiler_hash, backend, (experiment,))

    def _compile_cost(self, ref, experiment):
        cache = getattr(self.backend, "cache", None)
        cached = not callable(getattr(self.backend, "compile_group", None))
        if cache is not None:
            request = self._compile_request(ref, experiment)
            digest = artifact_key(request.key, schedule_digest=request.schedule_digest,
                                  source_digest=request.source_digest, abi_digest=request.abi_digest,
                                  backend=request.backend)
            hit = cache.load(request.key, digest)
            cached = hit is not None and any(
                c.executable and (c.context_digest, c.schedule_digest) == (ref.context_digest, ref.schedule_digest)
                for c in cache.load_bindings(hit[0]))
        estimate = getattr(self.backend, "estimate_compile_cost_s", None)
        if cached:
            return CompileGroup(ref.artifact_digest, 0., .001, True)
        cost = estimate(ref, experiment) if callable(estimate) else None
        return CompileGroup(ref.artifact_digest, cost if _positive(cost) else .05, 0., False)

    def _compile(self, ref, experiment, deadline):
        # A prebound backend can verify the reference directly. A compiler
        # must return the very schedule, context and ABI requested.
        compile_group = getattr(self.backend, "compile_group", None)
        if compile_group is None:
            return ref, None
        key = self._identity.key
        request = self._compile_request(ref, experiment)
        self._check(deadline)
        try:
            group = compile_group(request, deadline_ns=deadline)
        except NotImplementedError:
            return ref, None
        if group is None:
            return None, None
        manifest = group.manifest
        if (manifest.key_digest != key.digest or manifest.schedule_digest != request.schedule_digest
                or manifest.source_digest != request.source_digest or manifest.abi_digest != request.abi_digest
                or manifest.backend != request.backend):
            return None, None
        cache_key = artifact_key(key, schedule_digest=request.schedule_digest, source_digest=request.source_digest,
                                 abi_digest=request.abi_digest, backend=request.backend)
        candidate = next((c for c in group.candidates if c.executable is True
                          and c.context_digest == ref.context_digest and c.schedule_digest == ref.schedule_digest
                          and c.artifact_digest in (manifest.executable_digest, cache_key)), None)
        return candidate, group.cached

    def _persist(self, *, campaign=None, monitor=None, outcome=None, times=None, quarantine=None,
                 reservation=None):
        """Merge independent transitions, refusing to overwrite a concurrent observation."""
        prior = self._campaigns.get(campaign.candidate_digest) if campaign else None

        def transition(current):
            nonlocal campaign, monitor
            campaigns = list(current.campaigns)
            monitors = {m.context_digest: m for m in current.monitors}
            decisions = current.decisions
            blocked = set(current.quarantine)
            effective_campaign = campaign
            if campaign is not None:
                previous = next((c for c in reversed(campaigns)
                                 if c.candidate_digest == campaign.candidate_digest), None)
                if campaign.status == "aborted" and previous is not None and previous != prior:
                    # Never drop a safety/unsafe-block abort under CAS contention.
                    if previous.status == "pending":
                        effective_campaign = replace(previous, status="aborted")
                        campaigns.remove(previous)
                        campaigns.append(effective_campaign)
                        campaigns.sort(key=lambda c: c.comparison_index)
                    else:
                        effective_campaign = previous
                elif previous != prior:
                    raise RuntimeError("stale learning campaign")
                else:
                    if prior is not None and prior.comparison_index == campaign.comparison_index:
                        campaigns.remove(prior)
                    campaigns.append(campaign)
                    campaigns.sort(key=lambda c: c.comparison_index)
                # Retain pending comparisons and a bounded history of terminal ones.
                terminal = [c for c in campaigns if c.status != "pending" and not c.activation_reserved]
                for old in terminal[:-64]:
                    campaigns.remove(old)
            effective_monitor = monitor
            if monitor is not None:
                previous = monitors.get(monitor.context_digest)
                if outcome == "promoted":
                    if (any(q[:2] == (monitor.context_digest, monitor.selected_digest) for q in blocked)
                            or previous and previous.trigger_digest):
                        raise RuntimeError("candidate no longer admissible")
                    monitors[monitor.context_digest] = monitor
                elif quarantine:
                    # Never lose a safety/drift rollback & quarantine under CAS contention.
                    if previous and (previous.selected_digest, previous.comparison_index) == (
                            monitor.selected_digest, monitor.comparison_index):
                        monitors[monitor.context_digest] = monitor
                    blocked.add((monitor.context_digest, monitor.selected_digest, quarantine,
                                 monitor.comparison_index or 0))
                elif previous != self._monitors.get(monitor.context_digest):
                    raise RuntimeError("stale learning monitor")
                else:
                    monitors[monitor.context_digest] = monitor
            if outcome:
                record = effective_campaign or self._campaigns.get(monitor.selected_digest)
                index = decisions[-1].index + 1 if decisions else 1
                decision = _decision(index, outcome, record, effective_monitor, times)
                decisions = (*decisions[-255:], decision)
            return replace(current, generation=current.generation + 1, campaigns=tuple(campaigns),
                           monitors=tuple(monitors[k] for k in sorted(monitors)),
                           quarantine=tuple(sorted(blocked)), decisions=decisions)

        if reservation is None:
            final_control = self._store.update_control(transition)
        else:
            final_control = transition(reservation)
            if not self._store.compare_exchange_control(reservation.generation, final_control):
                raise RuntimeError("stale activation reservation")
        self._control_generation = final_control.generation
        if campaign is not None:
            persisted = next((c for c in reversed(final_control.campaigns)
                              if c.candidate_digest == campaign.candidate_digest), campaign)
            self._campaigns[campaign.candidate_digest] = persisted
            if persisted.status == "superseded":
                self._completed_experiments.discard(persisted.candidate_digest)
                self._states.pop(persisted.comparison_digest, None)
            elif persisted.status != "pending":
                self._completed_experiments.add(persisted.candidate_digest)
                self._states.pop(persisted.comparison_digest, None)
        # Leave the prior monitor intact until _hydrate can invalidate its
        # sentinel, or _set_monitor installs a newly published winner.
        return final_control

    def _compare(self, baseline, candidate, deadline, proof, max_kl=None, require_exact=False):
        """Advance exactly one matched block, including across passive opportunities."""
        if self._blocked(candidate.context_digest, candidate.schedule_digest, self._quarantined):
            return None, "quarantined"
        paired = isinstance(self.promotion, PairedPromotionService)
        tau, envelope = (self.promotion.tau, self.promotion.envelope) if paired else (.01, MATCHED_ENVELOPE)
        policy = self.promotion.measurement_policy if paired else ("matched.v2", tau, envelope)
        contract = digest_json((policy, baseline.context_digest, baseline.artifact_digest,
                                candidate.artifact_digest, max_kl, require_exact))
        campaign = self._campaigns.get(candidate.schedule_digest)
        if campaign and campaign.status == "pending" and (
                campaign.measurement_contract_digest != contract or campaign.arm_timing_blocks != campaign.n_blocks
                or campaign.baseline_digest != baseline.schedule_digest):
            self._persist(campaign=replace(campaign, status="superseded"), outcome="unavailable")
            campaign = None
        if campaign and campaign.status == "superseded":
            campaign = None
        if campaign is None:
            if sum(c.status == "pending" for c in self._campaigns.values()) >= 32:
                return None, "campaign_capacity"
            self._check(deadline)
            index = self._store.reserve_comparison(digest_json((contract, baseline.schedule_digest,
                                                                candidate.schedule_digest)))
        elif campaign.status != "pending":
            return None, "comparison_completed"
        else:
            index = campaign.comparison_index
        request = ComparisonRequest(baseline, candidate, contract, tau, envelope, index)
        comparison = compare_digest_for(request)
        self._check(deadline)
        state = self._states.get(comparison)
        if state is None or campaign is None or state.n_blocks != campaign.n_blocks:
            state = self.promotion.begin(request)
            if (not isinstance(state, EState) or state.status != "pending" or state.comparison_index != index
                    or state.comparison_digest != comparison or state.n_blocks != 0
                    or (state.tau, state.envelope) != (request.tau, request.envelope)
                    or type(state.log_wealth) is not tuple or len(state.log_wealth) not in (4, 5)
                    or any(type(w) not in (float, int) or w != 0 for w in state.log_wealth)):
                return None, "comparison_unavailable"
            if campaign is None:
                campaign = Campaign(index, comparison, candidate.context_digest, baseline.schedule_digest,
                                    candidate.schedule_digest, contract, state.tau, state.envelope,
                                    0, state.log_wealth, "pending", baseline_artifact=baseline.artifact_digest)
                self._persist(campaign=campaign)
            else:
                a, b = campaign.abba_contrasts, campaign.baab_contrasts
                if (campaign.comparison_digest != comparison or len(state.log_wealth) != len(campaign.log_wealth)
                        or (campaign.tau, campaign.envelope) != (state.tau, state.envelope)
                        or campaign.context_digest != candidate.context_digest
                        or campaign.measurement_contract_digest != contract
                        or campaign.baseline_digest != baseline.schedule_digest
                        or len(a) + len(b) != campaign.n_blocks or any(abs(x) > state.envelope for x in a + b)):
                    self._persist(campaign=replace(campaign, status="aborted"), outcome="aborted")
                    return None, "invalid_comparison"
                state = replace(state, log_wealth=campaign.log_wealth, n_blocks=campaign.n_blocks)
                if isinstance(state, EmpiricalKellyState):
                    state = replace(state, abba_contrasts=a, baab_contrasts=b, u_mean=campaign.u_mean,
                                    u_m2=campaign.u_m2, max_x=max((*a, *b), default=-math.inf))
                resume = getattr(self.promotion, "resume_orders", None)
                if callable(resume):
                    resume(state, candidate.context_digest, a, b)
        # Randomize the first order in each pair and balance its complement.
        a, b = campaign.abba_contrasts, campaign.baab_contrasts
        order = draw_block_order(self._rng) if len(a) == len(b) else ("ABBA" if len(a) < len(b) else "BAAB")
        self._check(deadline)
        block = self.backend.measure_block(baseline, candidate, order=order, deadline_ns=deadline)

        def abort(reason):
            self._persist(campaign=replace(campaign, status="aborted"), outcome="aborted")
            self._fail_candidate(candidate, index)
            return None, reason

        if not _safe_block(block, candidate.context_digest, max_kl, require_exact) or block.order != order:
            return abort("unsafe_block")
        try:
            x = block_log_contrast(block, timer_domain_us=self.promotion.timer_domain_us if paired else None)
        except (ArithmeticError, ValueError, TypeError):
            return abort("unsafe_block")
        if not math.isfinite(x) or abs(x) > request.envelope:
            return abort("comparison_aborted")
        self._check(deadline)
        updated = self.promotion.observe(state, block)
        if (not isinstance(updated, EState) or updated.comparison_index != index
                or updated.comparison_digest != comparison or updated.tau != request.tau
                or updated.envelope != request.envelope or updated.status not in ("pending", "crossed", "expired")
                or type(updated.n_blocks) is not int or updated.n_blocks != state.n_blocks + 1
                or type(updated.log_wealth) is not tuple or len(updated.log_wealth) != len(state.log_wealth)
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in updated.log_wealth)):
            return abort("comparison_aborted")
        limit = self.promotion.max_blocks if paired else MAX_CAMPAIGN_BLOCKS
        if updated.status == "pending" and updated.n_blocks >= limit:
            updated = replace(updated, status="expired")
        log_a = math.fsum(math.log(t / 1000) for arm, t in zip(order, block.slot_ns) if arm == "A") / 2
        campaign = replace(campaign, status=updated.status, n_blocks=updated.n_blocks, log_wealth=updated.log_wealth,
                           arm_timing_blocks=updated.n_blocks,
                           baseline_log_us=campaign.baseline_log_us + log_a,
                           candidate_log_us=campaign.candidate_log_us + log_a + x,
                           abba_contrasts=a + ((x,) if order == "ABBA" else ()),
                           baab_contrasts=b + ((x,) if order == "BAAB" else ()),
                           u_mean=getattr(updated, "u_mean", 0.), u_m2=getattr(updated, "u_m2", 0.))
        times = campaign.arm_times_us
        self._persist(campaign=campaign, outcome="rejected" if updated.status == "expired" else None, times=times)
        if updated.status == "pending":
            self._states[comparison] = updated
        return _Trial(request, updated, proof, times, max_kl, require_exact), None

    def _certified(self, trial):
        request, state = trial.request, trial.state
        candidate = request.candidate
        campaign = self._campaigns[candidate.schedule_digest]
        if (campaign.arm_times_us is None or campaign.comparison_digest != state.comparison_digest or campaign.status != "crossed"
                or campaign.n_blocks != state.n_blocks or campaign.log_wealth != state.log_wealth):
            return False
        baseline_us, candidate_us = campaign.arm_times_us
        guard = getattr(self.promotion, "dvfs_ok", None)
        dvfs_ok = dvfs_order_consistent(campaign.abba_contrasts, campaign.baab_contrasts, tau=state.tau)
        if callable(guard):
            dvfs_ok = dvfs_ok and guard(state) is True
        profile = self._profile()
        calibrator = ResidualCalibrator(profile)

        def report(us):
            row = KernelCounterRecord("graph", "graph", "in_situ_whole_graph", us, granularity="whole_graph",
                                      vendor=self._identity.sku.vendor, sample_count=2)
            return calibrator.attribute([row], total_obs_us=us)

        proposal = RewriteProposal(RewriteRuleId.MATCHED_GRAPH_TIMING, 1., "graph", "graph",
                                   "Matched whole-graph schedule latency", {"gpu_us": baseline_us},
                                   {"schedule_digest": candidate.schedule_digest}, "gpu_us", ())
        return verify_learning_rewrite(
            report(baseline_us), report(candidate_us), proposal, profile, proof=trial.proof,
            evidence=state, checkpoint_digest=request.baseline.schedule_digest,
            expected_comparison_digest=compare_digest_for(request), expected_context_digest=candidate.context_digest,
            dvfs_ok=dvfs_ok, alpha_lifetime=getattr(self.promotion, "alpha_lifetime", ALPHA_LIFETIME_DEFAULT),
            require_zero_ulp=trial.require_exact or trial.max_kl is None, max_kl_mbpb=trial.max_kl,
            min_counter_drop_pct=100 * (1 - math.exp(-state.tau))).accepted

    def _blocked(self, context, digest, blocked):
        return (context, digest) in blocked or self._legacy_aliases.get((context, digest)) in blocked

    def _fail_candidate(self, candidate, index=0, reason="SAFETY_FAILED", prior_monitor=None, restore=None):
        ctx = candidate.context_digest
        with self._store.deployment_lock(ctx, recovery=True):
            control = self._store.fail_candidate(candidate, comparison_index=index, reason=reason,
                                                   prior_monitor=prior_monitor)
            self._hydrate(control, recover=False)
            if restore is not None:
                live = self._durable_ref(ctx, self._monitors.get(ctx), self._quarantined, restore)
                self.backend.restore(live)
                self.incumbent_by_context[ctx] = live

    def _reserve_activation(self, campaign, baseline, deadline):
        current = self._store.read_control()
        recovered = self._recover_reservations(current)
        if recovered != current:
            self._hydrate(recovered, recover=False)
        with self._store.deployment_lock(baseline.context_digest):
            return self._reserve_locked(campaign, baseline, deadline)

    def _reserve_locked(self, campaign, baseline, deadline):
        current = self._store.read_control()
        ctx = baseline.context_digest
        blocked = {q[:2] for q in current.quarantine}
        previous = next((m for m in current.monitors if m.context_digest == ctx), None)
        if (current.generation != self._control_generation or campaign not in current.campaigns
                or previous != self._monitors.get(ctx) or self._confirming(ctx)
                or self.incumbent_by_context.get(ctx, baseline) != baseline
                or campaign.baseline_digest != baseline.schedule_digest
                or any(c.activation_reserved and c.context_digest == ctx for c in current.campaigns)
                or self._blocked(ctx, campaign.candidate_digest, blocked)
                or self._blocked(ctx, baseline.schedule_digest, blocked)):
            return None
        self._check(deadline)
        expires = self._now() + min(30_000_000_000, max(0, deadline - self._clock_ns()))
        reserved = replace(campaign, activation_reserved=True, reservation_owner=self._reservation_owner,
                           reservation_expires_ns=expires, baseline_artifact=baseline.artifact_digest)
        new = replace(current, generation=current.generation + 1,
                      campaigns=tuple(reserved if c == campaign else c for c in current.campaigns))
        if not self._store.compare_exchange_control(current.generation, new):
            return None
        self._campaigns[campaign.candidate_digest] = reserved
        return new

    def _finish_trials(self, trials, deadline):
        """Certify against one incumbent, reserve its generation, then publish once."""
        if len({t.request.baseline for t in trials}) > 1:
            raise ValueError("mixed comparison contexts or checkpoints")
        eligible = [t for t in trials if self._certified(t)]
        def times(t):
            return self._campaigns[t.request.candidate.schedule_digest].arm_times_us

        winner = min(eligible, key=lambda t: times(t)[1], default=None)
        for trial in trials:
            if trial is not winner:
                self._persist(campaign=self._campaigns[trial.request.candidate.schedule_digest],
                              outcome="rejected", times=times(trial))
        if winner is None:
            return None
        candidate, baseline = winner.request.candidate, winner.request.baseline
        campaign = self._campaigns[candidate.schedule_digest]
        prior_monitor = self._monitors.get(candidate.context_digest)
        monitor = start_monitor(context_digest=candidate.context_digest, checkpoint_digest=baseline.schedule_digest,
                                selected_digest=candidate.schedule_digest, mu0=-.02, sigma=.05, nu=.01)
        monitor = replace(monitor, comparison_index=campaign.comparison_index, tau=campaign.tau,
                          checkpoint_artifact=baseline.artifact_digest, selected_artifact=candidate.artifact_digest,
                          initial_digest=(prior_monitor.initial_digest or prior_monitor.checkpoint_digest
                                          if prior_monitor else baseline.schedule_digest),
                          initial_artifact=(prior_monitor.initial_artifact or prior_monitor.checkpoint_artifact
                                            if prior_monitor else baseline.artifact_digest),
                          max_kl=winner.max_kl, require_exact=winner.require_exact)
        attempted = published = False
        reservation = None
        try:
            self._check(deadline)
            reservation = self._reserve_activation(campaign, baseline, deadline)
            if reservation is None:
                return None
            self._check(deadline)
            attempted = True
            if self.backend.activate(candidate, checkpoint=baseline) is False:
                return None
            self._check(deadline)
            with self._store.deployment_lock(candidate.context_digest):
                lease = self._campaigns[candidate.schedule_digest]
                if (lease.reservation_owner != self._reservation_owner
                        or lease.reservation_expires_ns <= self._now()):
                    return None
                self._persist(campaign=campaign, monitor=monitor, outcome="promoted",
                              times=times(winner), reservation=reservation)
                self._check(deadline)
                self._set_monitor(monitor)
                published = True
        except (ValueError, RuntimeError, OSError):
            if self._clock_ns() >= deadline:
                raise _BudgetExhausted
            return None
        finally:
            if reservation is not None and not published:
                self._fail_candidate(candidate, campaign.comparison_index, "ROLLBACK", prior_monitor,
                                     restore=baseline if attempted else None)
        return winner

    def _recommend(self, plan, spec, m, ctx, deadline):
        key = self._identity.key
        if plan.incumbent.executable is not True:
            return None
        context = digest_json((key.digest, repr(spec), m or spec.max_verify_m, ctx or spec.max_len))
        if self._confirming(context):
            return None
        baseline = self.incumbent_by_context.get(context) or _reference(
            key, context, ("incumbent", _schedule(plan.incumbent)))
        proposals = {}
        for item in (plan.best, *plan.candidates):
            if item == plan.incumbent or item.executable is not True or not _positive(item.gpu_ms_per_round):
                continue
            # Require matching workload semantics (verify width / speculative_m) before competing.
            if item.speculative_m != plan.incumbent.speculative_m:
                continue
            candidate = _reference(key, context, _schedule(item), executable=item.executable)
            if (candidate.schedule_digest == baseline.schedule_digest
                    or (context, candidate.schedule_digest) in self._quarantined):
                continue
            us = item.gpu_ms_per_round * 1000
            for family, ms in item.breakdown:
                if ms > 0 and self._posterior and not self._fit and any(f.family == family and len(f.posterior.mean) == 1
                                  for f in self._posterior.families):
                    us += predict_local_us(ms * 1000, StaticDesignRow(family), self._posterior, physical_applied=True) - ms * 1000
            supported = ((f, ms) for f, ms in item.breakdown if f in FAMILIES)
            family = max(supported, key=lambda pair: pair[1], default=("dense", 0.))[0]
            experiment = self._experiment(candidate, spec.max_batch, us, family)
            proposals[experiment.experiment_id] = (candidate, experiment)
        if not proposals:
            return None
        experiments = tuple(e for _, e in proposals.values())
        completed = frozenset(self._completed_experiments)
        if self.scheduler is None or self._posterior is None:
            first = next((e for e in experiments if e.experiment_id not in completed), None)
            if first is None:
                return None
            bundle = Bundle((first.experiment_id,), first.executable_ids, first.invocation_cost_s, 0., 0.)
        else:
            groups = tuple(self._compile_cost(ref, e) for ref, e in proposals.values())
            remaining = (deadline - self._clock_ns()) / 1e9
            if remaining <= 0:
                raise _BudgetExhausted
            bundle = self.scheduler.select(AcquisitionRequest(experiments, groups, self._posterior, remaining,
                                                             completed, self.kink_record))
        if bundle is None or not 0 <= bundle.predicted_cost_s <= (deadline - self._clock_ns()) / 1e9:
            return None
        selected = tuple(proposals[i] for i in dict.fromkeys(bundle.experiments)
                         if i in proposals and i not in completed)
        return (baseline, bundle, selected) if selected else None

    def _try_bundle(self, proposal, deadline, values):
        baseline, bundle, selected = proposal
        values.update(initial_gain=bundle.expected_gain > 0, candidate_digest=selected[0][0].schedule_digest,
                      compile_cache_hits=0, compile_cache_misses=0)
        if self.promotion is None:
            return ()
        trials, errors = [], []

        def report(trial):
            state = trial.state
            values.update(candidate_digest=trial.request.candidate.schedule_digest,
                          comparison_index=state.comparison_index, blocks=state.n_blocks, log_e=_log_e(state))

        try:
            for ref, experiment in selected:
                self._check(deadline)
                candidate, cached = self._compile(ref, experiment, deadline)
                values["compile_cache_hits"] += int(cached is True)
                values["compile_cache_misses"] += int(cached is False)
                self._check(deadline)
                if candidate is None:
                    errors.append("not_executable")
                    continue
                try:
                    proof = self.backend.verify(candidate)
                except NotImplementedError:
                    errors.append("not_executable")
                    continue
                error = _safety_error(proof, candidate.context_digest)
                if error:
                    self._fail_candidate(candidate)
                    errors.append(error)
                    continue
                trial, error = self._compare(baseline, candidate, deadline, proof)
                if error:
                    errors.append(error)
                    continue
                report(trial)
                if trial.state.status == "crossed":
                    trials.append(trial)
        except Exception:
            for trial in trials:
                self._persist(campaign=self._campaigns[trial.request.candidate.schedule_digest],
                              outcome="unavailable", times=trial.times)
            raise
        if trials:
            winner = self._finish_trials(trials, deadline)
            if winner is None:
                errors.append("activation_failed")
            else:
                report(winner)
                values.update(certified_gain=True, selection="certified_candidate", status="qualified")
        return tuple(errors)

    @_bounded_io
    def optimize(self, spec, *, max_ram_bytes=None, allow_bounded_reassoc=False, top_k=4, m=None,
                 ctx=None, e_l=None, codecs=None, speculative_ms=None, allow_codec_search=True) -> LearnResult:
        start = self._start()
        deadline = start + round(self.passive_deadline_s * 1e9) - round(self.passive_reserve_s * 1e9)
        values = {}
        reasons = ()
        try:
            self._ensure_physical(deadline)
            if self._executable and (self.promotion or self.scheduler) and self._store is None:
                self._snapshot(deadline)
            self._check(deadline)
            profile = self._profile()
            if profile is None:
                return self._result(start, status="unavailable")
            self._check(deadline)
            plan = _plan_for_learning(spec, profile, max_ram_bytes=max_ram_bytes,
                                      allow_bounded_reassoc=allow_bounded_reassoc, top_k=top_k, m=m, ctx=ctx,
                                      e_l=e_l, codecs=codecs, speculative_ms=speculative_ms,
                                      allow_codec_search=allow_codec_search, residual_log_path=None)
            values["optimize_result"] = replace(plan, calibration_provenance=self.calibration_provenance)
            self._check(deadline)
            if self._executable and (self.scheduler is not None or self.promotion is not None):
                proposal = self._recommend(plan, spec, m, ctx, deadline)
                if proposal is not None:
                    reasons = self._try_bundle(proposal, deadline, values)
            self._check(deadline)
        except (_BudgetExhausted, TimeoutError):
            values["status"] = "budget_exhausted"
            reasons += ("budget_exhausted",)
        return self._result(start, reasons=reasons, **values)

    def _rollback(self, monitor, *, reason, times=None):
        ctx = monitor.context_digest
        rolled = replace(monitor, status="quarantined" if reason == "DRIFT" else "rollback",
                         trigger_digest=None, trigger_end_ns=None)
        with self._store.deployment_lock(ctx, recovery=True):
            control = self._persist(monitor=rolled, outcome="rolled_back", times=times, quarantine=reason)
            self._hydrate(control, recover=False)
            self.backend.restore(self.incumbent_by_context[ctx])
        return self._monitors[ctx]

    def _fresh_relative_confirmation(self, monitor, order):
        """Legacy relative timers cannot attest cross-block ordering.

        Discard the offered timing and bracket a new complementary measurement
        with the host clock. Only its own four proofs and timings can confirm.
        """
        start = self._clock_ns()
        if start < monitor.trigger_end_ns:
            return None
        try:
            measured = self.backend.measure_block(
                self._monitor_ref(monitor, checkpoint=True), self._monitor_ref(monitor, checkpoint=False),
                order="ABBA" if order == "BAAB" else "BAAB",
                deadline_ns=start + round(self.passive_deadline_s * 1e9))
        except (AttributeError, RuntimeError, ValueError, OSError):
            return None
        if (not _safe_block(measured, monitor.context_digest, monitor.max_kl, monitor.require_exact)
                or measured.order == order or measured.start_ns[0] != 0):
            return None
        return replace(measured, start_ns=tuple(start + offset for offset in measured.start_ns))

    def observe(self, block: MatchedBlock) -> Monitor | None:
        if self._closed:
            raise RuntimeError("closed learning session")
        ctx = getattr(block, "context_digest", None)
        monitor = self._monitors.get(ctx)
        if monitor is None:
            return None
        pending = monitor.trigger_digest is not None
        if monitor.status != "active" and not pending:
            return monitor
        sentinel = self._sentinels.get(ctx)
        if sentinel is None:
            sentinel = PromotionRollbackSentinel(replace(monitor, trigger_digest=None), tau=monitor.tau)
            self._sentinels[ctx] = sentinel
        safe = _safe_block(block, monitor.context_digest, monitor.max_kl, monitor.require_exact)
        seen = self._seen_blocks.setdefault(ctx, set())
        times = None
        fingerprint = None
        if not safe:
            decision = sentinel.force_fallback(("safety_or_block_breach",))
        else:
            fingerprint = digest_json((block.order, block.start_ns, block.slot_ns))
            if pending:
                trigger_end = self._trigger_end_ns.get(ctx)
                if fingerprint == monitor.trigger_digest or fingerprint in seen or trigger_end is None:
                    return monitor
                if block.start_ns[0] < trigger_end:
                    if not monitor.relative_clock or block.start_ns[0] != 0:
                        return monitor
                    block = self._fresh_relative_confirmation(monitor, block.order)
                    if block is None:
                        return monitor
                    fingerprint = digest_json((block.order, block.start_ns, block.slot_ns))
                decision = sentinel.disambiguate_with_abba(block)
                if decision.reasons in (("regression",), ("ambiguous_confirm",)):
                    times = _arm_times(block)
            else:
                try:
                    z = block_log_contrast(block)
                except (ValueError, TypeError, ArithmeticError):
                    # A malformed timing cannot count towards a drift decision.
                    return monitor
                decision = sentinel.observe_timing(z)
        updated = decision.monitor
        if fingerprint is not None:
            recent = (*monitor.recent_block_digests[-63:], fingerprint)
            updated = replace(updated, recent_block_digests=recent)
        if decision.quarantined:
            return self._rollback(updated, times=times, reason="DRIFT" if times else "SAFETY_FAILED")
        if decision.action == "confirm_needed":
            # Some legacy fixed-grid adapters report zero-origin offsets with
            # slot durations longer than the interval between starts.
            campaign = self._campaigns.get(monitor.selected_digest)
            relative = bool(campaign and campaign.envelope == MATCHED_ENVELOPE
                            and block.start_ns[0] == 0 and any(
                                block.start_ns[i] + block.slot_ns[i] > block.start_ns[i + 1] for i in range(3)))
            updated = replace(updated, trigger_digest=fingerprint,
                              relative_clock=relative,
                              trigger_end_ns=block.start_ns[3] + block.slot_ns[3])
        elif pending:
            updated = replace(updated, trigger_end_ns=None, relative_clock=False)
        self._hydrate(self._persist(monitor=updated), recover=False)
        return self._monitors[ctx]

    def export_snapshot(self) -> Wave56Snapshot:
        from .learn_export import export_wave56

        if self._closed or self._store is None or self._posterior is None:
            raise RuntimeError("no open learning store and posterior")
        return export_wave56(self._store, self._posterior)

    def _price(self, spec, profile, config, cell, cap, deadline):
        if profile is None:
            return replace(cell, status="unsupported", reasons=("no_live_identity",))
        batch, width = cell.batch_size, cell.verify_m
        draft = None
        options = {}
        if spec.name.startswith("Qwen4"):
            tiny = Qwen4Config.tiny()
            if (spec.vocab, spec.d_model) == (tiny.vocab, tiny.d_model):
                options["config"] = tiny
            if spec.max_len != Qwen4Config().max_len or options:
                options["max_len"] = spec.max_len
        if cell.draft_m:
            try:
                if not spec.name.startswith("Qwen4"):
                    raise ValueError("missing draft")
                pair = qwen4_speculative_pair(max_batch=batch, max_verify_m=width,
                                              max_draft_tokens=cell.draft_m, **options)
                if pair.target.name != spec.name or pair.target.weight_packs != spec.weight_packs:
                    raise ValueError("incompatible target")
                verify_speculative_pair(pair)
                target, draft = pair.target, pair.draft
            except (ValueError, TypeError):
                return replace(cell, status="unsupported", reasons=("unsupported_speculative_pair",))
        else:
            target = spec
            try:
                if batch != spec.max_batch:
                    name = "decoder_fixture" if spec.name == "Synthetic-Decoder" else spec.name
                    options["max_len"] = spec.max_len
                    target = build_model_spec(name, max_batch=batch, max_verify_m=spec.max_verify_m, **options)
                    if target.weight_packs != spec.weight_packs:
                        raise ValueError("batch rebuild changed model")
                verify_static_isolation(target)
            except (TypeError, ValueError):
                return replace(cell, status="unsupported", reasons=("unsupported_batch",))
        self._check(deadline)
        native = {KV_DTYPE_ALIASES.get(s.dtype, s.dtype) for s in target.state_slots if s.kind.startswith("kv_")}
        override = None if native == {cell.kv_dtype} else cell.kv_dtype
        try:
            report = simulate_model(target, profile, m=width, ctx=config.ctx, kv_codec_override=override)
            peak, predicted = report.peak_ram_bytes, report.wall_ms_per_round
            if draft is not None:
                self._check(deadline)
                proposal = simulate_model(draft, profile, m=1, ctx=config.ctx, kv_codec_override=override)
                # Conservative upper bound includes both working sets. Do
                # not infer acceptance rates from a speculative window.
                peak += proposal.peak_ram_bytes
                predicted += cell.draft_m * proposal.wall_ms_per_round
        except ValueError:
            return replace(cell, status="unsupported", reasons=("unsupported_context_or_codec",))
        cell = replace(cell, predicted_ms=predicted, peak_ram_bytes=peak)
        if peak > cap:
            return replace(cell, status="rejected", reasons=("ram_limit_exceeded",))
        if config.sla_ms is not None and predicted > config.sla_ms:
            return replace(cell, status="rejected", reasons=("sla_exceeded",))
        if self.backend is None or override is not None and cell.lossless:
            return replace(cell, reasons=("kv_simulation_only" if override is not None else "no_live_identity",))
        if not self._executable or not self.promotion:
            return replace(cell, reasons=("calibration_only",))
        return cell

    def _run_cell(self, cell, config, workload, deadline, cache):
        if not self._executable or not self.promotion:
            return replace(cell, reasons=("calibration_only",))
        key = self._identity.key
        regime = config.representation_regime
        if regime and (regime.learn_key_digest, regime.seq_len, regime.batch, regime.phase,
                       regime.draft_m, regime.burst_k, regime.kv_codec) != (
                key.digest, config.ctx, cell.batch_size, config.phase, cell.draft_m, cell.burst_k, cell.kv_dtype):
            return replace(cell, status="rejected", reasons=("regime_mismatch",))
        context = digest_json((key.digest, workload, config.ctx, cell.batch_size, config.phase,
                               cell.draft_m, cell.burst_k, cell.kv_dtype, config.baseline_kv_dtype,
                               regime.canonical_digest() if regime else None))
        baseline = self.incumbent_by_context.get(context) or _reference(
            key, context, ("incumbent", config.baseline_kv_dtype))
        schedule = (cell.draft_m, cell.verify_m, cell.kv_dtype, cell.burst_k)
        ref = _reference(key, context, schedule)
        if config.phase == "decode":
            legacy = digest_json((key.digest, workload, config.ctx, cell.batch_size))
            self._legacy_aliases[context, ref.schedule_digest] = legacy, _reference(key, legacy, schedule).schedule_digest
        active = self._monitors.get(context)
        if self._blocked(context, ref.schedule_digest, self._quarantined):
            if active and active.selected_digest == ref.schedule_digest and (active.status == "active" or active.trigger_digest):
                self._rollback(active, reason="SAFETY_FAILED")
            return replace(cell, status="rejected", reasons=("quarantined",))
        max_kl = None if cell.lossless else config.max_kl
        require_exact = cell.draft_m > 0 or cell.burst_k > 1
        if ref.schedule_digest == baseline.schedule_digest:
            if not active or active.selected_digest != ref.schedule_digest:
                return replace(cell, status="rejected", reasons=("unverified_checkpoint",))
            require_exact |= active.require_exact
            if active.max_kl is not None and max_kl is not None:
                max_kl = min(active.max_kl, max_kl)
            else:
                max_kl = None
            try:
                proof = self.backend.verify(baseline)
                error = _safety_error(proof, context, max_kl, require_exact)
            except (RuntimeError, OSError, ValueError):
                error = "safety_failed"
            if error:
                self._rollback(active, reason="SAFETY_FAILED")
                return replace(cell, status="rejected", reasons=(error,))
            if (active.max_kl, active.require_exact) != (max_kl, require_exact):
                tighter = replace(active, max_kl=max_kl, require_exact=require_exact)
                self._hydrate(self._persist(monitor=tighter), recover=False)
            if self._confirming(context):
                return replace(cell, reasons=("confirmation_pending",))
            return replace(cell, status="measured", executable=True, candidate_digest=ref.schedule_digest,
                           reasons=("already_active",))
        if self._confirming(context):
            return replace(cell, reasons=("confirmation_pending",))
        experiment = self._experiment(ref, cell.batch_size, cell.predicted_ms * 1000, "dense")
        start = self._clock_ns()
        candidate, cached = self._compile(ref, experiment, deadline)
        if cached is not None:
            cache[cached] += 1
        cell = replace(cell, compile_cost_s=self._elapsed(start), candidate_digest=ref.schedule_digest)
        self._check(deadline)
        if candidate is None:
            return replace(cell, reasons=("not_executable" if cell.lossless else "kv_simulation_only",))
        start = self._clock_ns()
        self._check(deadline)
        try:
            proof = self.backend.verify(candidate)
        except NotImplementedError:
            return replace(cell, reasons=("not_executable" if cell.lossless else "kv_simulation_only",))
        error = _safety_error(proof, context, max_kl, require_exact)
        if type(proof) is SafetyProof:
            kl = proof.kl_mbpb
            cell = replace(cell, max_ulp=proof.max_ulp if type(proof.max_ulp) is int else None,
                           kl_mbpb=kl if type(kl) in (int, float) and math.isfinite(kl) else None)
        if error:
            self._fail_candidate(candidate)
            return replace(cell, status="rejected", reasons=(error,), exec_cost_s=self._elapsed(start))
        cell = replace(cell, executable=True)
        if self.promotion is None:
            return replace(cell, exec_cost_s=self._elapsed(start), reasons=("no_promotion_service",))
        # An explicit sweep can spend up to one Kelly campaign per cell. Longer
        # sequential comparisons remain resumable on the next opportunity.
        limit = self.promotion.max_blocks if isinstance(self.promotion, PairedPromotionService) else 24
        for _ in range(min(config.blocks_per_call or limit, limit)):
            trial, error = self._compare(baseline, candidate, deadline, proof, max_kl, require_exact)
            if error:
                return replace(cell, status="rejected", reasons=(error,), exec_cost_s=self._elapsed(start))
            if trial.state.status != "pending":
                break
        state, measured_ms = trial.state, trial.times[1] / 1000
        # Only non-speculative single rounds have a known accepted token count.
        per_token = measured_ms / cell.batch_size if not cell.draft_m and cell.burst_k == 1 else None
        cell = replace(cell, status="measured", comparison_index=state.comparison_index, log_e=_log_e(state),
                       measured_ms=measured_ms, ms_per_accepted_tok=per_token, exec_cost_s=self._elapsed(start))
        over_sla = config.sla_ms is not None and measured_ms > config.sla_ms
        if state.status == "crossed" and over_sla:
            self._persist(campaign=self._campaigns[candidate.schedule_digest], outcome="rejected", times=trial.times)
        if over_sla:
            return replace(cell, status="rejected", reasons=("sla_exceeded",))
        if state.status == "crossed":
            if self._finish_trials([trial], deadline) is not None:
                return replace(cell, status="promoted")
            return replace(cell, reasons=("activation_failed",))
        return cell

    @_bounded_io
    def tune(self, spec, config: TuneConfig) -> TuneReport:
        start = self._start()
        deadline = start + round(config.budget_s * 1e9)
        exhausted = False
        try:
            self._ensure_physical(deadline)
            if self._executable and self.promotion:
                if self._store is None:
                    self._snapshot(deadline)
                else:
                    self._hydrate(self._store.read_control(deadline_ns=self._io_deadline(deadline)))
            profile = self._profile()
            cap = 0 if profile is None else min(config.max_ram_bytes or profile.ram_bytes,
                                                int(profile.ram_bytes * config.max_ram_fraction))
            workload = digest_json(repr(spec))
        except (_BudgetExhausted, TimeoutError):
            exhausted = True
        cells, best = [], None
        cache = {True: 0, False: 0}
        dtypes = config.kv_dtypes or (config.baseline_kv_dtype,)
        for batch, draft, dtype, burst in product(config.batch_sizes, config.draft_ms, dtypes, config.burst_ks):
            cell = TuneCell(batch, draft, draft + 1, dtype, burst, "prediction_only", False,
                            dtype == config.baseline_kv_dtype)
            if not exhausted:
                try:
                    self._check(deadline)
                    cell = self._price(spec, profile, config, cell, cap, deadline)
                    self._check(deadline)
                    if not cell.reasons:
                        cell = self._run_cell(cell, config, workload, deadline, cache)
                    if cell.status == "promoted":
                        # Global throughput is only a report summary. It never gates another context.
                        if best is None or cell.measured_ms / cell.batch_size < best.measured_ms / best.batch_size:
                            best = cell
                    else:
                        self._check(deadline)
                except (_BudgetExhausted, TimeoutError):
                    exhausted = True
            if exhausted:
                cell = replace(cell, status="budget_exhausted", executable=False, reasons=("budget_exhausted",))
            cells.append(cell)
            if (best is not None and cell.reasons == ("activation_failed",)
                    and not isinstance(self.promotion, PairedPromotionService)):
                # Preserve the legacy sweep's conservative report on partial failure.
                # Other contexts retain their active monitors and deployed artifacts.
                cells[cells.index(best)] = replace(best, status="measured", reasons=("rollback",))
                best = None
        incumbent = next((c for c in cells if c.lossless and not c.draft_m and c.burst_k == 1
                          and c.status in ("prediction_only", "measured")), None)
        elapsed = self._elapsed(start)
        reasons = () if self.backend is not None else ("no_live_identity",)
        if exhausted or elapsed >= config.budget_s:
            status = "budget_exhausted"
            reasons += ("budget_exhausted",)
        elif profile is None:
            status = "unavailable"
        elif not self._executable or not self.promotion:
            status = "prediction_only"
        elif not any(c.executable and c.status != "rejected" for c in cells):
            status = "unavailable"
            reasons += ("no_feasible_context",)
        else:
            status = "completed"
        self._require_calibration()
        key = self._identity.key if self._identity else self._posterior.key if self._posterior else None
        return TuneReport(key_digest=key.digest if key else None, **self._calibration_report(),
                          status=status, selected_cell=best or incumbent,
                          selection="certified_candidate" if best else "safe_incumbent", cells=tuple(cells),
                          batch_pinned=not config.tune_batch, kv_locked=not config.allow_kv_quant,
                          budget_s=config.budget_s, elapsed_s=elapsed, remaining_s=max(0., config.budget_s - elapsed),
                          initial_gain=self._initial_gain, certified_gain=best is not None,
                          physical_accepted=self._physical, compile_cache_hits=cache[True],
                          compile_cache_misses=cache[False], reasons=reasons)
