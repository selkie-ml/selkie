"""Synchronous, opt-in learning. Hardware work runs only through explicit services."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from itertools import product
import math
import random
from statistics import median
import time
from typing import Callable, Literal

from ..counters import KernelCounterRecord, ResidualCalibrator, validate_counter_batch
from ..learn_math import Design, FAMILIES, canonical_json, check_digest, digest_json, summarize
from ..lower.counter_guided import RewriteProposal, RewriteRuleId
from ..lower.learn_verify import (ALPHA_LIFETIME_DEFAULT, EmpiricalKellyState, block_log_contrast,
                                  compare_digest_for, draw_block_order, dvfs_order_consistent,
                                  verify_learning_rewrite)
from ..model_sim import backend_for_profile, resolve_profile, simulate_model
from ..models import Qwen4Config, build_model_spec, qwen4_speculative_pair
from ..optimize import _plan_for_learning
from ..target import CounterSample, LearnKey, SYNTHETIC_M5U_PROFILE
from ..verifier import verify_speculative_pair, verify_static_isolation
from .learn_artifacts import artifact_key
from .learn_contracts import (AcquisitionRequest, Bundle, Campaign, CandidateRef, ComparisonRequest, CompileGroup,
                              CompileRequest, DecisionRecord, EState, EvidenceService, Experiment, KinkRecordLike,
                              LearningBackend, LiveIdentity, MatchedBlock, Monitor, MonitorRecord, OperationalRow,
                              Posterior, PromotionService, RoofRequest, SafetyProof, SchedulerService,
                              StaticDesignRow, Wave56Snapshot)
from .learn_export import measured_regret
from .learn_fit import admit_roof_packet, apply_physical, fit_posterior, physical_priors, predict_local_us
from .learn_monitor import PromotionRollbackSentinel, start_monitor
from .learn_store import LearnStore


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

    def __post_init__(self):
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
class TuneReport:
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
class LearnResult:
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
        canonical_json(result)  # Fail closed on nonfinite metrics.
        return result


class _BudgetExhausted(Exception):
    pass


def _offline_target(name):
    # resolve_profile normally falls back to a registered live probe. A
    # learning session can only obtain a live profile through identity().
    if name in ("auto", "synthetic"):
        return SYNTHETIC_M5U_PROFILE
    if name in ("cuda_cute", "metal4", "metal4_nax", "metal3_simdgroup", "tpu_pallas"):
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


class LearningSession:
    def __init__(self, target="auto", *, root=None, kink_record: KinkRecordLike | None = None,
                 backend: LearningBackend | None = None, evidence: EvidenceService | None = None,
                 promotion: PromotionService | None = None, scheduler: SchedulerService | None = None,
                 clock_ns: Callable[[], int] | None = None, passive_deadline_s: float = PASSIVE_DEADLINE_S,
                 passive_reserve_s: float = PASSIVE_RESERVE_S):
        if (not _positive(passive_deadline_s) or type(passive_reserve_s) not in (int, float)
                or not math.isfinite(passive_reserve_s) or passive_reserve_s < 0):
            raise ValueError("invalid passive time limits")
        self.target, self.root, self.kink_record = target, root, kink_record
        self.backend, self.evidence, self.promotion, self.scheduler = backend, evidence, promotion, scheduler
        self._clock_ns = clock_ns or time.monotonic_ns
        self.passive_deadline_s, self.passive_reserve_s = passive_deadline_s, passive_reserve_s
        self._identity: LiveIdentity | None = None
        self._store: LearnStore | None = None
        self._posterior: Posterior | None = None
        self._monitor: MonitorRecord | None = None
        self._monitors: dict[str, MonitorRecord] = {}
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
                self._store = LearnStore.open(key, root=self.root)
            self._hydrate(self._store.read_control())
            if self.evidence is None and self._posterior is None:
                self._check(deadline)
                design = self._design()
                self._posterior = fit_posterior(self._store.read_evidence(design=design),
                                                profile=self._identity.profile, key=key, design=design)
        return self._posterior

    def _hydrate(self, control):
        self._campaigns = {c.candidate_digest: c for c in control.campaigns}
        self._completed_experiments.update(c.candidate_digest for c in control.campaigns if c.status != "pending")
        self._quarantined.update((ctx, ref) for ctx, ref, _, _ in control.quarantine)
        self._monitors = {m.context_digest: m for m in control.monitors}
        active = [m for m in control.monitors if m.status == "active" or m.trigger_digest]
        if active:
            monitor = max(active, key=lambda m: (m.trigger_digest is not None, m.comparison_index or 0))
            if monitor != self._monitor:
                self._set_monitor(monitor)
        elif self._monitor is not None:
            self._monitor = next((m for m in control.monitors if m.context_digest == self._monitor.context_digest), None)
            self._pending_confirm = False

    def _set_monitor(self, monitor):
        ctx = monitor.context_digest
        self._monitor = monitor
        self._monitors[ctx] = monitor
        sentinel = PromotionRollbackSentinel(replace(monitor, trigger_digest=None))
        self._sentinels[ctx] = sentinel
        self._sentinel = sentinel
        self._pending_confirm = monitor.trigger_digest is not None
        self._trigger_block = None
        self._max_kl, self._require_exact = monitor.max_kl, monitor.require_exact
        digest = monitor.checkpoint_digest
        self._checkpoint = CandidateRef(ctx, digest, digest_json((self._identity.key.compiler_hash, digest)), True)

    def _design(self):
        return Design(key_digest=self._identity.key.digest, physical_priors=physical_priors(self._identity.profile))

    def _roof(self, deadline):
        if self.backend is None or self._physical:
            return
        design = self._design()
        probe_digest = getattr(self.backend, "probe_source_digest", None) or self._identity.key.compiler_hash
        request = RoofRequest(design.key_digest, design.design_digest, probe_digest)
        self._check(deadline)
        try:
            packet = self.backend.roof_packet(request, deadline_ns=deadline)
        except TimeoutError:
            raise
        except (OSError, RuntimeError) as exc:
            # Never swallow failed wipe/teardown attestation — terminate the session immediately.
            if type(exc).__name__ == "TeardownWipeError" or "wipe" in str(exc).lower():
                self.close()
                raise
            return
        self._check(deadline)
        if packet is None:
            return
        admission = admit_roof_packet(packet, design=design, expected_sku=self._identity.sku,
                                      expected_context_digest=request.key_digest,
                                      allowlisted_probe_digests=frozenset({request.implementation_digest}))
        if not admission.accepted:
            return
        self._check(deadline)
        if self.evidence is not None:
            self.evidence.ingest_roof(packet)
        else:
            self._store.merge_evidence(summarize(admission.observations, design=design), design=design)
            self._posterior = None
        self._check(deadline)
        self._snapshot(deadline)

    @property
    def _physical(self):
        return self._posterior is not None and self._posterior.physical_accepted

    @property
    def _initial_gain(self):
        return self._physical or (self._posterior is not None and
                                  any(f.decision == "enabled" for f in self._posterior.families))

    def _profile(self):
        profile = self._identity.profile if self._identity else resolve_profile(self.target, probe_fn=_offline_target)
        if profile is None:
            return None
        return apply_physical(profile, self._posterior) if self._physical else profile

    def _result(self, start, *, reasons=(), initial_gain=False, **values):
        posterior = self._posterior
        families = posterior.families if posterior else ()
        if self.backend is None and self.evidence is None:
            reasons = (*reasons, "no_live_identity")
        return LearnResult(key_digest=posterior.key.digest if posterior else None, posterior=posterior,
                           physical_accepted=self._physical, initial_gain=initial_gain or self._initial_gain,
                           active_families=tuple(f.family for f in families if f.decision == "enabled"),
                           prediction_only_families=tuple(f.family for f in families if f.decision == "prediction_only"),
                           monitor_status=self._monitor.status if self._monitor else None,
                           wall_s=self._elapsed(start), reasons=reasons, **values)

    def simulate(self, spec, *, m=1, ctx=2048, e_l=1., codec_override=None, kv_codec_override=None,
                 allow_extrapolation=False, runtime="auto") -> LearnResult:
        start = self._clock_ns()
        self._snapshot()
        profile = self._profile()
        if profile is None:
            return self._result(start, status="unavailable")
        report = simulate_model(spec, profile, m=m, ctx=ctx, e_l=e_l, codec_override=codec_override,
                                kv_codec_override=kv_codec_override, allow_extrapolation=allow_extrapolation,
                                runtime=runtime)
        return self._result(start, sim_report=report)

    def ingest_profile(self, records, *, spec=None, m=16, ctx=2048, runtime="auto") -> LearnResult:
        start = self._clock_ns()
        rows = tuple(records)
        if not rows:
            raise ValueError("empty profile")
        self._snapshot()
        if self.evidence is not None and all(self._valid_row(row) for row in rows):
            validation = validate_counter_batch((row.sample for row in rows),
                                                expected_sku=self._identity.sku if self._identity else None)
            if validation.accepted and self.evidence.ingest_operational(rows).accepted:
                self._snapshot()
                return self._result(start)
        return self._result(start, status="diagnostic")

    def _valid_row(self, row):
        if (type(row) is not OperationalRow or type(row.sample) is not CounterSample
                or type(row.design) is not StaticDesignRow or self._posterior is None
                or row.key_digest != self._posterior.key.digest or row.sample.parity_ok is not True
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

    def _persist(self, *, campaign=None, monitor=None, outcome=None, times=None, quarantine=None):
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
                    if prior is not None:
                        campaigns.remove(prior)
                    campaigns.append(campaign)
                    campaigns.sort(key=lambda c: c.comparison_index)
                # Retain pending comparisons and a bounded history of terminal ones.
                terminal = [c for c in campaigns if c.status != "pending"]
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
                    if previous is not None and previous.status == "quarantined":
                        effective_monitor = previous
                    else:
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

        final_control = self._store.update_control(transition)
        if campaign is not None:
            persisted = next((c for c in final_control.campaigns
                              if c.candidate_digest == campaign.candidate_digest), campaign)
            self._campaigns[campaign.candidate_digest] = persisted
            if persisted.status != "pending":
                self._completed_experiments.add(persisted.candidate_digest)
                self._states.pop(persisted.comparison_digest, None)
        if monitor is not None:
            persisted_m = next((m for m in final_control.monitors
                                if m.context_digest == monitor.context_digest), monitor)
            self._monitors[monitor.context_digest] = persisted_m

    def _compare(self, baseline, candidate, deadline, proof, max_kl=None, require_exact=False):
        """Advance exactly one matched block, including across passive opportunities."""
        if (candidate.context_digest, candidate.schedule_digest) in self._quarantined:
            return None, "quarantined"
        contract = digest_json(("matched.v1", baseline.context_digest, max_kl, require_exact))
        campaign = self._campaigns.get(candidate.schedule_digest)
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
        request = ComparisonRequest(baseline, candidate, contract, .01, MATCHED_ENVELOPE, index)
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
                                    0, state.log_wealth, "pending")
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
            return None, reason

        if not _safe_block(block, candidate.context_digest, max_kl, require_exact) or block.order != order:
            return abort("unsafe_block")
        try:
            x = block_log_contrast(block)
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
        if updated.status == "pending" and updated.n_blocks >= MAX_CAMPAIGN_BLOCKS:
            updated = replace(updated, status="expired")
        campaign = replace(campaign, status=updated.status, n_blocks=updated.n_blocks, log_wealth=updated.log_wealth,
                           abba_contrasts=a + ((x,) if order == "ABBA" else ()),
                           baab_contrasts=b + ((x,) if order == "BAAB" else ()),
                           u_mean=getattr(updated, "u_mean", 0.), u_m2=getattr(updated, "u_m2", 0.))
        times = _arm_times(block)
        self._persist(campaign=campaign, outcome="rejected" if updated.status == "expired" else None, times=times)
        if updated.status == "pending":
            self._states[comparison] = updated
        return _Trial(request, updated, proof, times, max_kl, require_exact), None

    def _certified(self, trial):
        request, state = trial.request, trial.state
        candidate = request.candidate
        campaign = self._campaigns[candidate.schedule_digest]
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
                                   "Matched whole-graph schedule latency", {"gpu_us": trial.times[0]},
                                   {"schedule_digest": candidate.schedule_digest}, "gpu_us", ())
        return verify_learning_rewrite(
            report(trial.times[0]), report(trial.times[1]), proposal, profile, proof=trial.proof,
            evidence=state, checkpoint_digest=request.baseline.schedule_digest,
            expected_comparison_digest=compare_digest_for(request), expected_context_digest=candidate.context_digest,
            dvfs_ok=dvfs_ok, alpha_lifetime=getattr(self.promotion, "alpha_lifetime", ALPHA_LIFETIME_DEFAULT),
            require_zero_ulp=trial.require_exact or trial.max_kl is None, max_kl_mbpb=trial.max_kl,
            min_counter_drop_pct=100 * (1 - math.exp(-state.tau))).accepted

    def _finish_trials(self, trials, deadline):
        """Resolve all crossings, activating at most one certified schedule."""
        eligible = []
        for trial in trials:
            if self._certified(trial):
                eligible.append(trial)
        winner = min(eligible, key=lambda t: t.times[1], default=None)
        for trial in trials:
            if trial is not winner:
                self._persist(campaign=self._campaigns[trial.request.candidate.schedule_digest],
                              outcome="rejected", times=trial.times)
        if winner is None:
            return None
        candidate, baseline = winner.request.candidate, winner.request.baseline
        campaign = self._campaigns[candidate.schedule_digest]
        if self._clock_ns() >= deadline:
            self._persist(campaign=campaign, outcome="unavailable", times=winner.times)
            raise _BudgetExhausted
        try:
            activated = self.backend.activate(candidate, checkpoint=baseline) is not False
        except (ValueError, RuntimeError, OSError):
            activated = False
        late = self._clock_ns() >= deadline
        if late or not activated:
            self.backend.restore(baseline)
            if self._monitor is not None and self._monitor.status == "active":
                rolled = replace(self._monitor, status="rollback")
                self._persist(monitor=rolled, outcome="rolled_back")
                self._monitor = rolled
            self._persist(campaign=campaign, outcome="unavailable", times=winner.times)
            if late:
                raise _BudgetExhausted
            return None
        monitor = start_monitor(context_digest=candidate.context_digest, checkpoint_digest=baseline.schedule_digest,
                                selected_digest=candidate.schedule_digest, mu0=-.02, sigma=.05, nu=.01)
        monitor = replace(monitor, comparison_index=campaign.comparison_index,
                          max_kl=winner.max_kl, require_exact=winner.require_exact)
        try:
            self._persist(monitor=monitor, outcome="promoted", times=winner.times)
        except Exception:
            self.backend.restore(baseline)
            raise
        self._set_monitor(monitor)
        self._checkpoint = baseline
        return winner

    def _recommend(self, plan, spec, m, ctx, deadline):
        key = self._identity.key
        if plan.incumbent.executable is not True or self._pending_confirm:
            return None
        context = digest_json((key.digest, repr(spec), m or spec.max_verify_m, ctx or spec.max_len))
        baseline = _reference(key, context, ("incumbent", _schedule(plan.incumbent)))
        proposals = {}
        for item in (plan.best, *plan.candidates):
            if item == plan.incumbent or item.executable is not True or not _positive(item.gpu_ms_per_round):
                continue
            # Require matching workload semantics (verify width / speculative_m) before competing.
            if item.speculative_m != plan.incumbent.speculative_m:
                continue
            candidate = _reference(key, context, _schedule(item), executable=item.executable)
            if (context, candidate.schedule_digest) in self._quarantined:
                continue
            us = item.gpu_ms_per_round * 1000
            for family, ms in item.breakdown:
                if ms > 0 and any(f.family == family and len(f.posterior.mean) == 1
                                  for f in self._posterior.families):
                    us += predict_local_us(ms * 1000, StaticDesignRow(family), self._posterior) - ms * 1000
            supported = ((f, ms) for f, ms in item.breakdown if f in FAMILIES)
            family = max(supported, key=lambda pair: pair[1], default=("dense", 0.))[0]
            experiment = self._experiment(candidate, spec.max_batch, us, family)
            proposals[experiment.experiment_id] = (candidate, experiment)
        if not proposals:
            return None
        experiments = tuple(e for _, e in proposals.values())
        completed = frozenset(self._completed_experiments)
        if self.scheduler is None:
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

    def optimize(self, spec, *, max_ram_bytes=None, allow_bounded_reassoc=False, top_k=4, m=None,
                 ctx=None, e_l=None, codecs=None, speculative_ms=None, allow_codec_search=True) -> LearnResult:
        start = self._clock_ns()
        deadline = start + round(self.passive_deadline_s * 1e9) - round(self.passive_reserve_s * 1e9)
        values = {}
        reasons = ()
        try:
            self._snapshot(deadline)
            self._roof(deadline)
            self._check(deadline)
            profile = self._profile()
            if profile is None:
                return self._result(start, status="unavailable")
            self._check(deadline)
            plan = _plan_for_learning(spec, profile, max_ram_bytes=max_ram_bytes,
                                      allow_bounded_reassoc=allow_bounded_reassoc, top_k=top_k, m=m, ctx=ctx,
                                      e_l=e_l, codecs=codecs, speculative_ms=speculative_ms,
                                      allow_codec_search=allow_codec_search, residual_log_path=None)
            values["optimize_result"] = plan
            self._check(deadline)
            if self.backend is not None and (self.scheduler is not None or self.promotion is not None):
                proposal = self._recommend(plan, spec, m, ctx, deadline)
                if proposal is not None:
                    reasons = self._try_bundle(proposal, deadline, values)
            self._check(deadline)
        except (_BudgetExhausted, TimeoutError):
            values["status"] = "budget_exhausted"
            reasons += ("budget_exhausted",)
        return self._result(start, reasons=reasons, **values)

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
            sentinel = PromotionRollbackSentinel(replace(monitor, trigger_digest=None))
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
                if (block is self._trigger_block or fingerprint == monitor.trigger_digest
                        or fingerprint in seen
                        or (trigger_end is not None and block.start_ns[0] < trigger_end)):
                    return monitor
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
            seen.add(fingerprint)
        updated = decision.monitor
        checkpoint = CandidateRef(ctx, monitor.checkpoint_digest,
                                  digest_json((self._identity.key.compiler_hash, monitor.checkpoint_digest)), True)
        if decision.quarantined:
            self._quarantined.add((ctx, monitor.selected_digest))
            self._trigger_end_ns.pop(ctx, None)
            if self._monitor is not None and self._monitor.context_digest == ctx:
                self._pending_confirm = False
                self._trigger_block = None
            if not safe:
                updated = replace(updated, status="rollback")
            try:
                self._persist(monitor=updated, outcome="rolled_back", times=times,
                              quarantine="DRIFT" if times else "SAFETY_FAILED")
            finally:
                self._monitors[ctx] = updated
                if self._monitor is None or self._monitor.context_digest == ctx:
                    self._monitor = updated
                self.backend.restore(checkpoint)
        else:
            if decision.action == "confirm_needed":
                updated = replace(updated, trigger_digest=fingerprint)
                self._trigger_end_ns[ctx] = block.start_ns[3] + block.slot_ns[3]
            elif pending:
                self._trigger_end_ns.pop(ctx, None)
            self._persist(monitor=updated)
            self._monitors[ctx] = updated
            if self._monitor is None or self._monitor.context_digest == ctx:
                self._pending_confirm = decision.action == "confirm_needed"
                self._trigger_block = block if self._pending_confirm else None
                self._monitor = updated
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
        return cell

    def _run_cell(self, cell, config, workload, deadline, cache, best):
        if self._pending_confirm:
            return replace(cell, reasons=("confirmation_pending",))
        key = self._identity.key
        context = digest_json((key.digest, workload, config.ctx, cell.batch_size))
        baseline = _reference(key, context, ("incumbent", config.baseline_kv_dtype))
        ref = _reference(key, context, (cell.draft_m, cell.verify_m, cell.kv_dtype, cell.burst_k))
        max_kl = None if cell.lossless else config.max_kl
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
        require_exact = cell.draft_m > 0 or cell.burst_k > 1
        error = _safety_error(proof, context, max_kl, require_exact)
        if type(proof) is SafetyProof:
            kl = proof.kl_mbpb
            cell = replace(cell, max_ulp=proof.max_ulp if type(proof.max_ulp) is int else None,
                           kl_mbpb=kl if type(kl) in (int, float) and math.isfinite(kl) else None)
        if error:
            return replace(cell, status="rejected", reasons=(error,), exec_cost_s=self._elapsed(start))
        cell = replace(cell, executable=True)
        if self.promotion is None:
            return replace(cell, exec_cost_s=self._elapsed(start), reasons=("no_promotion_service",))
        # An explicit sweep can spend up to one Kelly campaign per cell. Longer
        # sequential comparisons remain resumable on the next opportunity.
        for _ in range(24):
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
        better = best is None or measured_ms / cell.batch_size < best.measured_ms / best.batch_size
        if state.status == "crossed" and (over_sla or not better):
            self._persist(campaign=self._campaigns[candidate.schedule_digest], outcome="rejected", times=trial.times)
        if over_sla:
            return replace(cell, status="rejected", reasons=("sla_exceeded",))
        if state.status == "crossed" and better:
            if self._finish_trials([trial], deadline) is not None:
                return replace(cell, status="promoted")
            return replace(cell, reasons=("activation_failed",))
        return cell

    def tune(self, spec, config: TuneConfig) -> TuneReport:
        start = self._clock_ns()
        deadline = start + round(config.budget_s * 1e9)
        exhausted = False
        try:
            self._snapshot(deadline)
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
                        cell = self._run_cell(cell, config, workload, deadline, cache, best)
                    if cell.status == "promoted":
                        best = cell
                    else:
                        self._check(deadline)
                except (_BudgetExhausted, TimeoutError):
                    exhausted = True
            if exhausted:
                cell = replace(cell, status="budget_exhausted", executable=False, reasons=("budget_exhausted",))
            cells.append(cell)
            if best is not None and self._monitor.status == "rollback":
                # Restoring the safe checkpoint supersedes an earlier win.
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
        elif self.backend is None:
            status = "prediction_only"
        elif not any(c.executable and c.status != "rejected" for c in cells):
            status = "unavailable"
            reasons += ("no_feasible_context",)
        else:
            status = "completed"
        return TuneReport(key_digest=self._posterior.key.digest if self._posterior else None,
                          status=status, selected_cell=best or incumbent,
                          selection="certified_candidate" if best else "safe_incumbent", cells=tuple(cells),
                          batch_pinned=not config.tune_batch, kv_locked=not config.allow_kv_quant,
                          budget_s=config.budget_s, elapsed_s=elapsed, remaining_s=max(0., config.budget_s - elapsed),
                          initial_gain=self._initial_gain, certified_gain=best is not None,
                          physical_accepted=self._physical, compile_cache_hits=cache[True],
                          compile_cache_misses=cache[False], reasons=reasons)
