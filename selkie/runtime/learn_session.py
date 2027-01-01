"""Synchronous, opt-in learning. Hardware work runs only through explicit services."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from itertools import product
import math
import random
import time
from typing import Callable, Literal

from ..counters import validate_counter_batch
from ..learn_math import Design, FAMILIES, canonical_json, check_digest, digest_json, summarize
from ..lower.learn_verify import block_log_contrast, draw_block_order
from ..model_sim import backend_for_profile, resolve_profile, simulate_model
from ..models import Qwen4Config, build_model_spec, qwen4_speculative_pair
from ..optimize import _plan_for_learning
from ..target import CounterSample, LearnKey, SYNTHETIC_M5U_PROFILE
from ..verifier import verify_speculative_pair, verify_static_isolation
from .learn_contracts import (AcquisitionRequest, CandidateRef, ComparisonRequest, CompileGroup,
                              CompileRequest, EState, EvidenceService, Experiment, KinkRecordLike,
                              LearningBackend, LiveIdentity, MatchedBlock, Monitor, OperationalRow,
                              Posterior, PromotionService, RoofRequest, SafetyProof, SchedulerService,
                              StaticDesignRow, Wave56Snapshot)
from .learn_fit import admit_roof_packet, apply_physical, fit_posterior, physical_priors, predict_local_us
from .learn_monitor import PromotionRollbackSentinel, start_monitor
from .learn_store import LearnStore


PASSIVE_DEADLINE_S = 4.8
PASSIVE_RESERVE_S = 0.2
MAX_VRAM_FRACTION = 0.90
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
            or block.order not in ("ABBA", "BAAB") or not block.proofs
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
        self._monitor: Monitor | None = None
        self._sentinel: PromotionRollbackSentinel | None = None
        self._campaigns: dict[str, EState] = {}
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
            if self.evidence is None and self._posterior is None:
                self._check(deadline)
                design = self._design()
                self._posterior = fit_posterior(self._store.read_evidence(design=design),
                                                profile=self._identity.profile, key=key, design=design)
        return self._posterior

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
        if self.evidence is not None:
            self.evidence.ingest_roof(packet)
        else:
            admission = admit_roof_packet(packet, design=design, expected_sku=self._identity.sku,
                                          expected_context_digest=request.key_digest,
                                          allowlisted_probe_digests=frozenset({request.implementation_digest}))
            if not admission.accepted:
                return
            self._check(deadline)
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
                 allow_extrapolation=False, runtime="mlx") -> LearnResult:
        start = self._clock_ns()
        self._snapshot()
        profile = self._profile()
        if profile is None:
            return self._result(start, status="unavailable")
        report = simulate_model(spec, profile, m=m, ctx=ctx, e_l=e_l, codec_override=codec_override,
                                kv_codec_override=kv_codec_override, allow_extrapolation=allow_extrapolation,
                                runtime=runtime)
        return self._result(start, sim_report=report)

    def ingest_profile(self, records, *, spec=None, m=16, ctx=2048, runtime="mlx") -> LearnResult:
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
                          (ref.artifact_digest,), (1.,), 1., predicted_us, predicted_us / 1e6, 0., True)

    def _compile(self, ref, experiment, deadline):
        # A prebound backend can verify the reference directly. A compiler
        # must return the very schedule, context and ABI requested.
        compile_group = getattr(self.backend, "compile_group", None)
        if compile_group is None:
            return ref, None
        key = self._identity.key
        source_digest = ref.context_digest
        digest_fn = getattr(self.backend, "source_digest_for", None)
        if callable(digest_fn):
            source_digest = digest_fn(ref, experiment)
        backend_name = getattr(self.backend, "backend", None) or backend_for_profile(self._identity.profile)
        request = CompileRequest(key, ref.schedule_digest, source_digest, key.compiler_hash,
                                 backend_name, (experiment,))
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
        from .learn_artifacts import artifact_key

        cache_key = artifact_key(key, schedule_digest=request.schedule_digest, source_digest=request.source_digest,
                                 abi_digest=request.abi_digest, backend=request.backend)
        candidate = next((c for c in group.candidates if c.executable is True
                          and c.context_digest == ref.context_digest and c.schedule_digest == ref.schedule_digest
                          and c.artifact_digest in (manifest.executable_digest, cache_key)), None)
        return candidate, group.cached

    def _compare(self, baseline, candidate, deadline, max_kl, require_exact=False):
        """Retain campaign state across opportunities and randomize block order."""
        if (candidate.context_digest, candidate.schedule_digest) in self._quarantined:
            return None, None, "quarantined"
        contract = digest_json(("matched.v1", baseline.context_digest, max_kl))
        comparison = digest_json((contract, baseline.schedule_digest, candidate.schedule_digest))
        state = self._campaigns.get(comparison)
        if state is None or state.status != "pending":
            self._check(deadline)
            index = self._store.reserve_comparison(comparison)
            request = ComparisonRequest(baseline, candidate, contract, .01, .25, index)
            self._check(deadline)
            state = self.promotion.begin(request)
            if not isinstance(state, EState) or state.status != "pending" or state.comparison_index != index:
                return None, None, "comparison_unavailable"
            self._campaigns[comparison] = state
        index = state.comparison_index
        order = "ABBA" if state.n_blocks == 0 else draw_block_order(self._rng)
        self._check(deadline)
        block = self.backend.measure_block(baseline, candidate, order=order, deadline_ns=deadline)
        if not _safe_block(block, candidate.context_digest, max_kl, require_exact) or block.order != order:
            self._campaigns[comparison] = replace(state, status="aborted")
            return None, None, "unsafe_block"
        self._check(deadline)
        updated = self.promotion.observe(state, block)
        if not isinstance(updated, EState) or updated.comparison_index != index or updated.comparison_digest != state.comparison_digest:
            return None, None, "invalid_comparison"
        if updated.status == "aborted":
            self._campaigns[comparison] = updated
            return None, None, "comparison_aborted"
        if updated.n_blocks <= state.n_blocks or any(not math.isfinite(v) for v in updated.log_wealth):
            return None, None, "invalid_comparison"
        self._campaigns[comparison] = updated
        slots = [ns for label, ns in zip(block.order, block.slot_ns) if label == "B"]
        return updated, sum(slots) / 2e6, None

    def _activate(self, candidate, baseline, deadline, max_kl=None, require_exact=False):
        self._check(deadline)
        try:
            activated = self.backend.activate(candidate, checkpoint=baseline) is not False
        except (ValueError, RuntimeError, OSError):
            activated = False
        late = self._clock_ns() >= deadline
        if late or not activated:
            if self._monitor is not None:
                self._monitor = replace(self._monitor, status="rollback")
            self.backend.restore(baseline)
            if late:
                raise _BudgetExhausted
            return False
        self._checkpoint, self._max_kl, self._require_exact = baseline, max_kl, require_exact
        # Wire real Page-Hinkley post-promotion rollback sentinel.
        monitor = start_monitor(
            context_digest=candidate.context_digest,
            checkpoint_digest=baseline.schedule_digest,
            selected_digest=candidate.schedule_digest,
            mu0=-0.02, sigma=0.05, nu=0.01, arl0=10_000,
        )
        self._sentinel = PromotionRollbackSentinel(monitor)
        self._monitor = monitor
        return True

    def _recommend(self, plan, spec, m, ctx, deadline):
        key = self._identity.key
        context = digest_json((key.digest, repr(spec), m or spec.max_verify_m, ctx or spec.max_len))
        baseline = _reference(key, context, ("incumbent", _schedule(plan.incumbent)))
        proposals = {}
        for item in (plan.best, *plan.candidates):
            if item == plan.incumbent or item.gpu_ms_per_round <= 0:
                continue
            # Require matching workload semantics (verify width / speculative_m) before competing.
            if item.speculative_m != plan.incumbent.speculative_m:
                continue
            candidate = _reference(key, context, _schedule(item), executable=False)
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
        if self.scheduler is None:
            return baseline, *next(iter(proposals.values())), False
        groups = tuple(CompileGroup(ref.artifact_digest, 0., 0., False) for ref, _ in proposals.values())
        experiments = tuple(e for _, e in proposals.values())
        remaining = (deadline - self._clock_ns()) / 1e9
        if remaining <= 0:
            raise _BudgetExhausted
        bundle = self.scheduler.select(AcquisitionRequest(experiments, groups, self._posterior, remaining,
                                                         frozenset(self._completed_experiments), self.kink_record))
        if bundle is None or not 0 <= bundle.predicted_cost_s <= remaining:
            return None
        for experiment_id in bundle.experiments:
            if experiment_id in proposals:
                return baseline, *proposals[experiment_id], bundle.expected_gain > 0
        return None

    def _try_recommendation(self, proposal, deadline, values):
        baseline, ref, experiment, gain = proposal
        values.update(initial_gain=gain, candidate_digest=ref.schedule_digest)
        if self.promotion is None:
            return ()
        candidate, cached = self._compile(ref, experiment, deadline)
        values.update(compile_cache_hits=int(cached is True), compile_cache_misses=int(cached is False))
        self._check(deadline)
        if candidate is None:
            return ("not_executable",)
        try:
            proof = self.backend.verify(candidate)
        except NotImplementedError:
            return ("not_executable",)
        error = _safety_error(proof, candidate.context_digest)
        if error:
            return (error,)
        state, _, error = self._compare(baseline, candidate, deadline, None)
        if error:
            return (error,)
        if state.status != "pending":
            self._completed_experiments.add(experiment.experiment_id)
        values.update(comparison_index=state.comparison_index, blocks=state.n_blocks, log_e=_log_e(state))
        if state.status == "crossed":
            if not self._activate(candidate, baseline, deadline):
                return ("activation_failed",)
            values.update(certified_gain=True, selection="certified_candidate", status="qualified")
        return ()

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
                    reasons = self._try_recommendation(proposal, deadline, values)
            self._check(deadline)
        except (_BudgetExhausted, TimeoutError):
            values["status"] = "budget_exhausted"
            reasons += ("budget_exhausted",)
        return self._result(start, reasons=reasons, **values)

    def observe(self, block: MatchedBlock) -> Monitor | None:
        if self._closed:
            raise RuntimeError("closed learning session")
        monitor = self._monitor
        if monitor is None or monitor.status != "active":
            return monitor
        if not _safe_block(block, monitor.context_digest, self._max_kl, self._require_exact):
            self._quarantined.add((monitor.context_digest, monitor.selected_digest))
            self._monitor = replace(monitor, status="rollback")
            if self._sentinel is not None:
                self._sentinel.force_fallback(("safety_or_block_breach",))
            self.backend.restore(self._checkpoint)
            return self._monitor
        if self._sentinel is not None:
            try:
                z = block_log_contrast(block)
            except ValueError as exc:
                # Ignore timestamp-asymmetric timing samples instead of falsely quarantining.
                if "asymmetric" in str(exc):
                    return replace(monitor, n=monitor.n + 1)
                z = math.nan
            except (TypeError, ArithmeticError):
                z = math.nan
            decision = self._sentinel.observe_timing(z)
            if decision.action == "confirm_needed":
                decision = self._sentinel.disambiguate_with_abba(block)
            self._monitor = decision.monitor
            if decision.action == "rollback" or decision.quarantined:
                self._quarantined |= self._sentinel.quarantined_candidates
                self._monitor = replace(self._monitor, status="rollback")
                self.backend.restore(self._checkpoint)
            return self._monitor
        self._monitor = replace(monitor, n=monitor.n + 1)
        return self._monitor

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
        state, measured_ms, error = self._compare(baseline, candidate, deadline, max_kl, require_exact)
        if error:
            return replace(cell, status="rejected", reasons=(error,), exec_cost_s=self._elapsed(start))
        # Only non-speculative single rounds have a known accepted token count.
        per_token = measured_ms / cell.batch_size if not cell.draft_m and cell.burst_k == 1 else None
        cell = replace(cell, status="measured", comparison_index=state.comparison_index, log_e=_log_e(state),
                       measured_ms=measured_ms, ms_per_accepted_tok=per_token, exec_cost_s=self._elapsed(start))
        if config.sla_ms is not None and measured_ms > config.sla_ms:
            return replace(cell, status="rejected", reasons=("sla_exceeded",))
        if state.status == "crossed" and (best is None or
                measured_ms / cell.batch_size < best.measured_ms / best.batch_size):
            if self._activate(candidate, baseline, deadline, max_kl, require_exact):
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
