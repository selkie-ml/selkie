"""Offline batch prices and scalar lookups for choosing a static replay bucket."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from math import inf, prod

from ..dsl import BatchTopology, DeploymentOverlay
from ..lower.stagger import (
    StaggerMode, compute_cache_eviction_pressure, extract_weight_split, lower_stagger_plan,
)
from ..model_sim import ModelSpec, dtype_pair_tiers, resolve_profile, simulate_model, state_slot_bytes
from ..sim import SelkieSim
from .bucket_dp import BucketPlan, select_buckets
from .cohorts import cohort_cache_delta
from .fairness import pack_prefill_chunks
from .types import (
    BATCH_SIZES as BUCKETS_B, CTX_BUCKETS as BUCKETS_CTX,
    PREFILL_CHUNKS as BUCKETS_PREFILL, VERIFY_WIDTHS as BUCKETS_M,
    CostPoint, Job, SharedMemoryBus, StaticBucketKey,
)

_LOWER_CTX = {hi: (lo, 1 / (hi - lo)) for lo, hi in zip(BUCKETS_CTX, BUCKETS_CTX[1:])}


def _index(model_id, b, m, ctx, *, allow_extrapolation=False):
    if (type(allow_extrapolation) is not bool or type(b) is not int or type(m) is not int
            or type(ctx) is not int or b < 1 or m < 1 or ctx < 0):
        raise ValueError("invalid batch, width, context or extrapolation flag")
    if not allow_extrapolation and (b > 16 or m > 8 or ctx > 32768):
        raise ValueError("request exceeds static batch, verification or context capacity")
    return (model_id, 1 if b <= 1 else 2 if b <= 2 else 4 if b <= 4 else 8 if b <= 8 else 16,
            1 if m == 1 else 4 if m <= 4 else 8,
            1024 if ctx <= 1024 else 4096 if ctx <= 4096 else 16384 if ctx <= 16384 else 32768)


def _prefill(n, allow_extrapolation=False):
    if type(n) is not int or n < 0 or n > 64 and not allow_extrapolation:
        raise ValueError("invalid prefill chunk")
    return 0 if n <= 0 else 8 if n <= 8 else 16 if n <= 16 else 32 if n <= 32 else 64


@lru_cache(maxsize=1024)
def _allocations(curves, budget):
    """Best allocation at each padded width and parallel draft time.

    Each next accepted position requires accepting all its predecessors. Its
    probability therefore never increases. At fixed caps the largest remaining
    marginal probabilities give optimal prefix lengths under a row budget.
    """
    extra = budget - len(curves)
    if extra < 0:
        raise ValueError("token budget must cover every stream's root")
    increments = []
    for i, curve in enumerate(curves):
        # Multiplying survival probabilities preserves the prefix order even
        # when subtracting consecutive rounded expectations would invert it.
        survival = 1.
        rates = curve.accept_rates
        for m in range(2, min(8, curve.max_m, extra + 1) + 1):
            survival *= rates[m - 2] if m - 2 < len(rates) else curve.alpha
            if not survival:
                break
            increments.append((survival, i, m, (m - 1) * curve.draft_ms_per_token))
    increments.sort(key=lambda x: -x[0])
    candidates = [(1, (1,) * len(curves), float(len(curves)), 0.)]
    for cap in BUCKETS_M[1:]:
        eligible = [item for item in increments if item[2] <= cap]
        for delay in sorted({item[3] for item in eligible}):
            widths = [1] * len(curves)
            gain = float(len(curves))
            used = 0
            for delta, i, m, draft in eligible:
                if draft <= delay:
                    widths[i] = m
                    gain += delta
                    used += 1
                    if used == extra:
                        break
            if max(widths) > (1 if cap == 4 else 4):
                candidates.append((cap, tuple(widths), gain, delay))
    return tuple(candidates)


class CostSurface:
    """Price each model once. The dispatch path never calls either simulator."""

    @classmethod
    def from_models(cls, target, specs: Mapping[str, ModelSpec], *, runtime: str = "mlx",
                    max_t: int = 32, shared_bus: SharedMemoryBus | None = None) -> CostSurface:
        if not specs or type(max_t) is not int or max_t < 1:
            raise ValueError("expected at least one model and a positive token budget")
        profile = resolve_profile(target)
        sim = SelkieSim(profile, runtime=runtime)
        hw = sim.profile.knowledge
        self = cls()
        self.target = target if isinstance(target, str) else profile.key.sku
        self.max_t = max_t
        self.shared_bus = shared_bus or SharedMemoryBus.from_hardware(hw)
        self._hw = hw
        self._peak = hw.memory.main_level().read_gbs
        self._points = {}
        self._prefill_fits = {}
        self._prices = {}
        self._keys = {}
        self._history = {}
        self._stagger_bytes = {}
        self._partials = {}
        self._switch = {}
        self._cold = {}
        self._cache_bytes = {}
        self.t_knee = {}
        self.kv_sensitivity = {}
        self.min_step_ms = {}
        self.weight_bytes = {}
        self.marginal_prefill_ms_per_tok = {}
        populated = {}
        for name, spec in specs.items():
            if id(spec) in populated:
                source, compute_ms = populated[id(spec)]
                self._copy_model(source, name)
            else:
                compute_ms = self._populate(name, spec, profile, sim, runtime)
                populated[id(spec)] = name, compute_ms
            self._prepare_prices(name, compute_ms, self._peak)
        self.model_switch_ms = max(self._switch.values())
        self.compiled_buckets = frozenset(
            key for (idx, _, chunk, _), key in self._keys.items()
            if self._points[idx].fits_ram and self._prefill_fits[idx, chunk])
        return self

    def switch_cost_ms(self, model_id, burst_k=1, bucket=None):
        """Reserve one cold return per burst, worst case until the bucket is known."""
        if type(burst_k) is not int or burst_k < 1:
            raise ValueError("a burst must contain at least one step")
        if bucket is not None:
            if bucket.model_id != model_id or bucket not in self.compiled_buckets:
                raise ValueError("invalid replay bucket for model switch")
            return self._cold[model_id, bucket.batch_size, bucket.replay_bucket_m,
                              bucket.ctx_bucket] / burst_k
        return self._switch[model_id] / burst_k

    def cache_footprint_bytes(self, bucket):
        """Resident foreground bytes at the next whole-graph reuse."""
        return self._cache_bytes[bucket.model_id, bucket.batch_size,
                                 bucket.replay_bucket_m, bucket.ctx_bucket]

    def _copy_model(self, source, name):
        """Aliases of an immutable model reuse its verified physical shapes."""
        for table in (self.weight_bytes, self._partials, self._switch):
            table[name] = table[source]
        for b in BUCKETS_B:
            for m in BUCKETS_M:
                for ctx in BUCKETS_CTX:
                    old, new = (source, b, m, ctx), (name, b, m, ctx)
                    point = self._points[old]
                    self._points[new] = replace(point, bucket=replace(point.bucket, model_id=name))
                    for table in (self._history, self._stagger_bytes, self._cache_bytes, self._cold):
                        table[new] = table[old]
                    for chunk in BUCKETS_PREFILL:
                        self._prefill_fits[new, chunk] = self._prefill_fits[old, chunk]

    def _populate(self, name, spec, profile, sim, runtime):
        hw = sim.profile.knowledge
        peak = hw.memory.main_level().read_gbs
        split = extract_weight_split(spec)
        dense = split.head_embed_bytes + split.dense_layer_bytes
        self.weight_bytes[name] = size = dense + split.moe_bytes
        # Estimate active matrix work per row from the packed parameter mix.
        params = sum(prod(w.shape) for pack in spec.weight_packs for w in pack.weights
                     if not w.tied_to and w.placement == "device")
        active = (dense + split.moe_bytes * split.top_k / split.experts) / max(1, size)
        # Use the same projected matrix rate tiers as the full model simulation.
        compute_ms = 2 * params * active / (max(dtype_pair_tiers(profile).values()) * 1e9)
        fixed = state_slot_bytes(spec, ctx=0)
        history = {c: (state_slot_bytes(spec, ctx=c) - fixed) / spec.max_batch
                   for c in BUCKETS_CTX}
        self._partials[name] = split.n_visits, 2 * spec.d_model
        external = self.shared_bus.outer_cache_bytes - self.shared_bus.effective_outer_cache_bytes()
        scratch_cap = (hw.memory.scratchpad().alloc_cap_bytes
                       if hw.execution.requires_explicit_staging and hw.memory.scratchpad() else 0)
        self._switch[name] = 0.
        for b in BUCKETS_B:
            for prior_m, m in zip((0, *BUCKETS_M), BUCKETS_M):
                overlay = DeploymentOverlay(batch=BatchTopology(b, m))
                for ctx in BUCKETS_CTX:
                    idx = name, b, m, ctx
                    # Materialize the replay's static KV/index slots, stream ownership
                    # and tape before pricing. Pass the same partial size used at runtime.
                    options = dict(B=b, M=m, ctx=ctx, runtime=runtime, build_tape=True,
                                   allow_extrapolation=ctx > spec.max_len,
                                   partials_per_layer_bytes=b * m * 2 * spec.d_model,
                                   external_cache_pressure_bytes=external)
                    lowered = lower_stagger_plan(spec, sim.profile, **options)
                    cost = lowered.cost
                    report = simulate_model(lowered.model, profile, m=m, ctx=ctx,
                                            runtime=runtime, overlay=overlay)
                    allocated_peak = (report.peak_ram_bytes - report.state_bytes
                                      + state_slot_bytes(lowered.model))
                    fits_ram = bool(report.fits_ram and allocated_peak <= report.ram_budget_bytes)
                    per_row_scratch = (report.scratch_bytes + b * m - 1) // (b * m)
                    for chunk in BUCKETS_PREFILL:
                        if not fits_ram:
                            self._prefill_fits[idx, chunk] = False
                        elif chunk == 0:
                            self._prefill_fits[idx, chunk] = True
                        else:
                            prefill_peak = allocated_peak + chunk * per_row_scratch
                            staged_ok = (not scratch_cap
                                         or (b * m + chunk) * (2 + 2 + 4) * spec.d_model <= scratch_cap)
                            self._prefill_fits[idx, chunk] = bool(
                                prefill_peak <= report.ram_budget_bytes and staged_ok)
                    if cost.selected_mode != StaggerMode.LOCKSTEP and fits_ram:
                        lower_stagger_plan(spec, sim.profile, **options, force_mode=StaggerMode.LOCKSTEP)
                    # Sparse attention may scan only a subset of the stored history.
                    kv = min(history[ctx] * b, report.attention * peak * 1e6)
                    self._history[idx] = kv
                    dram = cost.lockstep_dram_bytes + kv
                    mode = cost.selected_mode
                    stagger_dram = dram
                    if mode in (StaggerMode.STAGGER_FULL, StaggerMode.MULTI_CB_ISOLATED):
                        stagger_dram = cost.full_stagger_dram_bytes + kv
                    elif mode == StaggerMode.BATCH_SEQ and cost.h_slc < 1:
                        reused = (cost.full_stagger_dram_bytes - cost.lockstep_dram_bytes) / (1 - cost.h_slc)
                        stagger_dram += reused * (1 - cost.batch_seq_cache_pressure.direct_hit_rate)
                    if mode in (StaggerMode.STAGGER_FULL, StaggerMode.MULTI_CB_ISOLATED, StaggerMode.BATCH_SEQ):
                        pressure = (cost.batch_seq_cache_pressure if mode == StaggerMode.BATCH_SEQ
                                    else cost.cache_pressure)
                        stagger_dram += max(0., pressure.baseline_victim_hit_rate
                                            - pressure.post_victim_hit_rate) * round(history[ctx] * b)

                    host = max(0., report.wall_ms_per_round - report.gpu_ms_per_round)
                    floor = compute_ms * b * m
                    gpu = max(report.gpu_ms_per_round, dram / (peak * 1e6), floor)
                    # Overlap only saves the modeled launch and memory time.
                    stagger = max(floor, stagger_dram / (peak * 1e6),
                                  gpu - (cost.lockstep_ms - cost.best_ms))
                    for prev in (self._points.get((name, b // 2, m, ctx)),
                                 self._points.get((name, b, prior_m, ctx)),
                                 self._points.get((name, b, m, _LOWER_CTX.get(ctx, (0,))[0]))):
                        if prev:
                            gpu = max(gpu, prev.gpu_ms, prev.wall_ms - host)
                            stagger = max(stagger, prev.stagger_gpu_ms, prev.stagger_wall_ms - host)
                    if mode == StaggerMode.LOCKSTEP or stagger >= gpu:
                        mode, stagger, stagger_dram = StaggerMode.LOCKSTEP, gpu, dram
                    self._stagger_bytes[idx] = stagger_dram
                    # A hot partial must survive a complete traversal of the graph.
                    pressure = self._pressure(idx, round(history[ctx] * b), 0,
                                              round(cost.lockstep_dram_bytes))
                    live = 2 * split.n_visits * b * m * 2 * spec.d_model
                    hot = round((live + history[ctx] * b) * pressure.direct_hit_rate)
                    self._cache_bytes[idx] = hot
                    self._cold[idx] = 0.
                    if fits_ram:
                        # One cold return refills resident data and displaces the
                        # previous model's hot data. Exclude already cold weights.
                        cold = compute_cache_eviction_pressure(
                            hw, live_buffer_bytes=hot, victim_hot_bytes=hot,
                            reuse_dist_bytes=round(dram), external_cache_pressure_bytes=external)
                        self._cold[idx] = cold.total_eviction_tax_ms
                        self._switch[name] = max(self._switch[name], self._cold[idx])
                    rate = dram / (gpu * 1e6)
                    self._points[idx] = CostPoint(
                        StaticBucketKey(name, b, m, ctx), gpu, gpu + host, dram, rate,
                        rate / peak, floor / gpu, 1 - pressure.direct_hit_rate, fits_ram,
                        mode, stagger + host, stagger)
        return compute_ms

    def _pressure(self, idx, kv, victim, distance):
        name, b, m, _ = idx
        layers, row = self._partials[name]
        partial = b * m * row
        bus = self.shared_bus
        return compute_cache_eviction_pressure(
            self._hw, live_buffer_bytes=2 * layers * partial,
            reuse_dist_bytes=distance, victim_hot_bytes=victim, total_kv_bytes=kv,
            layers=layers, partials_per_layer_bytes=partial,
            external_cache_pressure_bytes=bus.outer_cache_bytes - bus.effective_outer_cache_bytes())

    def _prepare_prices(self, name, compute_ms, peak):
        pts = self._points
        self.min_step_ms[name] = base = pts[name, 1, 1, 1024].wall_ms
        self.kv_sensitivity[name] = pts[name, 8, 1, 32768].wall_ms / pts[name, 8, 1, 1024].wall_ms
        self.t_knee[name] = max((b * m for b in BUCKETS_B for m in BUCKETS_M
                                 if b * m <= self.max_t and pts[name, b, m, 1024].fits_ram
                                 and pts[name, b, m, 1024].wall_ms <= 2 * base), default=1)
        # Price marginal prefill work from the sustained 32-to-64 row slope.
        # KV history belongs to the existing streams. Only fresh KV writes and
        # additional active weights contribute to the prefill traffic slope.
        marginal = compute_ms
        for ctx in BUCKETS_CTX:
            full = pts[name, 8, 8, ctx]
            smaller = pts[name, 4, 8, ctx]
            marginal = max(marginal, (full.gpu_ms - smaller.gpu_ms) / 32,
                           (full.gpu_ms - pts[name, 1, 1, ctx].gpu_ms) / 64)
            new_weights = (full.dram_bytes - self._history[name, 8, 8, ctx]
                           - smaller.dram_bytes + self._history[name, 4, 8, ctx])
            row_bytes = max(0., new_weights / 32) + self._history[name, 1, 1, ctx] / ctx
            for b in BUCKETS_B:
                for prior, m in zip((0, *BUCKETS_M), BUCKETS_M):
                    idx = name, b, m, ctx
                    p = pts[idx]
                    self.marginal_prefill_ms_per_tok[idx] = marginal
                    for allow in (False, True):
                        mode = p.best_stagger_mode if allow else StaggerMode.LOCKSTEP
                        wall = p.stagger_wall_ms if allow else p.wall_ms
                        gpu = p.stagger_gpu_ms if allow else p.gpu_ms
                        dram = self._stagger_bytes[idx] if allow else p.dram_bytes
                        for chunk in BUCKETS_PREFILL:
                            total = dram + chunk * row_bytes
                            extra = max(chunk * marginal, total / (peak * 1e6) - gpu)
                            self._prices[idx, allow, chunk] = wall + extra, gpu + extra, total
                            # Logical widths share their padded tape, including
                            # all masked prefill tails of the same static size.
                            for width in range(prior + 1, m + 1):
                                self._keys[idx, allow, chunk, width] = replace(
                                    p.bucket, verify_m=width, prefill_chunk=chunk, stagger_mode=mode)

    def lookup_point(self, model_id, batch_size, verify_m, ctx_len, *,
                     allow_extrapolation=False) -> CostPoint:
        """Inspect a physical point, including its RAM verdict, without dispatch."""
        return self._points[_index(model_id, batch_size, verify_m, ctx_len,
                                   allow_extrapolation=allow_extrapolation)]

    def plan_ctx_buckets(self, model_id, batch_size, verify_m, k, *, p=None, transitions=None,
                         fixed=0.0, switch_cost=0.0, allow_stagger=True, prefill_tokens=0,
                         exact_k=False) -> BucketPlan:
        """Recommend context buckets from the offline wall-time grid in ms.

        Defaults to uniform context probabilities and zero transition mass.
        Prices hold batch and width fixed even at nonresident grid points.
        The plan neither admits requests nor changes executable replay keys.
        """
        if type(allow_stagger) is not bool or model_id not in self.min_step_ms:
            raise ValueError("invalid stagger flag or unknown model")
        chunk = _prefill(prefill_tokens)
        n = len(BUCKETS_CTX)
        if p is None:
            p = (1 / n,) * n
        if transitions is None:
            transitions = ((0.,) * n,) * n
        latency = []
        for ctx in BUCKETS_CTX:
            idx = _index(model_id, batch_size, verify_m, ctx)
            latency.append((self._prices[idx, allow_stagger, chunk][0],) * n)
        return select_buckets(BUCKETS_CTX, p, latency, fixed, transitions, switch_cost, k,
                              exact_k=exact_k, rcb_lane_cap=None)

    def admit(self, model_id, batch_size, verify_m, ctx, prefill_tokens=0) -> tuple[int, int]:
        """Keep the largest stream count, then the largest resident logical width."""
        idx = _index(model_id, batch_size, verify_m, ctx)
        chunk = _prefill(prefill_tokens)
        if model_id not in self.min_step_ms:
            raise ValueError("unknown model")
        if self._points[idx].fits_ram and self._prefill_fits[idx, chunk]:
            return batch_size, verify_m
        for b in reversed(BUCKETS_B):
            if b <= idx[1]:
                for m in reversed(BUCKETS_M):
                    cand = (model_id, b, m, idx[3])
                    if m <= idx[2] and self._points[cand].fits_ram and self._prefill_fits[cand, chunk]:
                        return min(b, batch_size), min(m, verify_m)
        raise ValueError("no resident replay bucket fits RAM at this context")

    def snap_bucket(self, model_id, batch_size, verify_m, ctx_len, prefill_tokens=0, *,
                    allow_stagger=True, allow_extrapolation=False) -> StaticBucketKey:
        return self.estimate_step(model_id, batch_size, verify_m, ctx_len, prefill_tokens,
                                  allow_stagger=allow_stagger, interpolate_ctx=False,
                                  allow_extrapolation=allow_extrapolation)[-1]

    def estimate_step(self, model_id, batch_size, verify_m, ctx_len, prefill_tokens=0, *,
                      allow_stagger=True, shared_prefix_len=0, interpolate_ctx=True,
                      stream_contexts=(), allow_extrapolation=False):
        """Return wall ms, GPU ms, GB/s, bandwidth utilization and the admitted key.

        Explicit extrapolation reports the edge of the diagnostic grid, which
        may be nonresident. It never adds entries to the executable registry.
        """
        if type(allow_extrapolation) is not bool:
            raise ValueError("invalid extrapolation flag")
        if type(shared_prefix_len) is not int or shared_prefix_len < 0:
            raise ValueError("invalid shared prefix length")
        if allow_extrapolation:
            _index(model_id, batch_size, verify_m, ctx_len, allow_extrapolation=True)
            batch_size, verify_m, ctx_len = min(16, batch_size), min(8, verify_m), min(32768, ctx_len)
        else:
            batch_size, verify_m = self.admit(model_id, batch_size, verify_m, ctx_len, prefill_tokens)
        idx = _index(model_id, batch_size, verify_m, ctx_len)
        chunk = _prefill(prefill_tokens, allow_extrapolation)
        key = self._keys[idx, allow_stagger, chunk, verify_m]
        if not allow_extrapolation and key not in self.compiled_buckets:
            raise ValueError("unverified replay key")
        wall, gpu, dram = self._prices[idx, allow_stagger, chunk]
        ctx = max(1024, ctx_len) if interpolate_ctx else idx[3]
        history = self._history[idx]
        if ctx != idx[3]:
            lo, inverse = _LOWER_CTX[idx[3]]
            below = model_id, idx[1], idx[2], lo
            lw, lg, ld = self._prices[below, allow_stagger, chunk]
            fraction = (idx[3] - ctx) * inverse
            wall += fraction * (lw - wall)
            gpu += fraction * (lg - gpu)
            dram += fraction * (ld - dram)
            history += fraction * (self._history[below] - history)
        contexts = stream_contexts[:batch_size]
        mixed = contexts and min(contexts) <= 4096 < max(contexts)
        if batch_size > 1 and (mixed or shared_prefix_len > 0):
            layers, row = self._partials[model_id]
            bus = self.shared_bus
            delta, tax = cohort_cache_delta(
                self._hw, contexts=contexts, shared_prefix=min(shared_prefix_len, ctx_len),
                streams=batch_size, bytes_per_token=history / (ctx * idx[1]),
                history_bytes=history, reuse_dist_bytes=round(dram - history),
                layers=layers, partials_per_layer=idx[1] * idx[2] * row,
                external_bytes=bus.outer_cache_bytes - bus.effective_outer_cache_bytes())
            dram += delta
            before = gpu
            gpu = max(dram / (self._peak * 1e6), gpu + tax)
            wall += gpu - before
        rate = dram / (gpu * 1e6)
        return wall, gpu, rate, rate / self._peak, key

    def _optimum(self, model_id, jobs, max_ctx, t_budget, allow_stagger, prefill_tokens=0, *,
                 now_ms=None, total_streams=None):
        if not jobs:
            raise ValueError("expected at least one stream")
        streams = len(jobs) if total_streams is None else total_streams
        if streams < len(jobs):
            raise ValueError("total streams cannot be smaller than decode jobs")
        curves = []
        for j in jobs:
            avail = j.available_tokens(now_ms) if now_ms is not None else 8
            cap_m = max(1, min(j.spec_curve.max_m, j.gen_target - j.generated, avail))
            curves.append(j.spec_curve if cap_m == j.spec_curve.max_m
                          else replace(j.spec_curve, max_m=cap_m))
        curves = tuple(curves)
        base_ctx = max(max_ctx, max(j.ctx_len + 1 for j in jobs))
        admitted, max_width = self.admit(model_id, streams, 8, base_ctx, prefill_tokens)
        if admitted < streams:
            raise ValueError("reduce the cohort to the admitted batch size before optimizing")
        chunk = _prefill(prefill_tokens)
        prefix = min(job.shared_prefix_len for job in jobs)
        contexts = tuple(job.ctx_len for job in jobs)
        budget = self.max_t if t_budget is None else t_budget
        winner = None
        best_gain, best_tau = 0., 1.
        prior_key = None
        wall = 0.
        for cap, widths, gain, delay in _allocations(curves, budget):
            if cap > max_width:
                break
            step_ctx = max(max_ctx, max(j.ctx_len + w for j, w in zip(jobs, widths)))
            if step_ctx > 32768:
                continue
            cand_idx = _index(model_id, streams, cap, step_ctx)
            if not (self._points[cand_idx].fits_ram and self._prefill_fits[cand_idx, chunk]):
                continue
            key = (cap, step_ctx)
            if key != prior_key:
                wall = self.estimate_step(model_id, streams, cap, step_ctx, prefill_tokens,
                                          allow_stagger=allow_stagger, shared_prefix_len=prefix,
                                          stream_contexts=contexts)[0]
                prior_key = key
            tau = wall + delay
            if gain * best_tau > best_gain * tau:
                best_gain, best_tau = gain, tau
                winner = cap, widths, gain, tau
        if winner is None:
            raise ValueError("no resident replay bucket fits RAM at this context")
        return winner

    def optimize_stream_m(self, model_id, jobs: Sequence[Job], max_ctx, *, t_budget=None,
                          allow_stagger=True, prefill_tokens=0, now_ms=None,
                          total_streams=None) -> tuple[int, tuple[int, ...]]:
        return self._optimum(model_id, jobs, max_ctx, t_budget, allow_stagger, prefill_tokens,
                             now_ms=now_ms, total_streams=total_streams)[:2]

    def should_split_cohort(self, model_id, short_jobs, long_jobs, *, allow_stagger=True,
                            int_cap_ms=None, min_gain=0.02, now_ms=0., prefill_jobs=()) -> bool:
        """Compare total goodput, separately considering both deadline orders."""
        if not short_jobs or not long_jobs:
            return False
        merged = (*short_jobs, *long_jobs)
        if len(merged) > min(16, self.max_t):
            return True

        def deadline(j):
            stall = max(j.arrival_ms, j.last_step_ms) + j.sla.max_stall_ms
            if j.sla.tier == "interactive":
                due = (j.arrival_ms + j.sla.ttft_cap_ms if j.first_token_ms is None
                       else j.client_drain_ms + j.sla.p99_itl_cap_ms)
                stall = min(stall, due)
                if int_cap_ms is not None:
                    stall = min(stall, now_ms + int_cap_ms)
            return stall - now_ms

        def metrics(jobs, prompts):
            alloc = pack_prefill_chunks(prompts, 64, now_ms) if prompts else ()
            tokens = sum(n for _, n in alloc)
            by_id = {j.job_id: j for j in prompts}
            prompt_ctx = max((by_id[k].ctx_len + n for k, n in alloc), default=0)
            base_ctx = max(prompt_ctx, max((j.ctx_len + 1 for j in jobs), default=0))
            streams = len(jobs) + len(alloc)
            if streams > min(16, self.max_t) or base_ctx > 32768:
                return 0., inf, 0.
            try:
                if self.admit(model_id, streams, 1, base_ctx, tokens)[0] < streams:
                    return 0., inf, 0.
                gain, tau = self._optimum(model_id, jobs, prompt_ctx, None, allow_stagger, tokens,
                                          now_ms=now_ms, total_streams=streams)[2:]
            except ValueError:
                return 0., inf, 0.
            return gain, tau, min(map(deadline, (*jobs, *prompts)))

        gain_ab, tau_ab, due_ab = metrics(merged, prefill_jobs)
        if tau_ab == inf:
            return True
        gain_a, tau_a, due_a = metrics(short_jobs, [j for j in prefill_jobs if j.ctx_len <= 4096])
        gain_b, tau_b, due_b = metrics(long_jobs, [j for j in prefill_jobs if j.ctx_len > 4096])
        if int_cap_ms is not None and not any(
                j.sla.tier == "interactive" for j in (*merged, *prefill_jobs)):
            # A standalone cap with no tagged streams applies to the first group.
            due_a = min(due_a, int_cap_ms)
            due_ab = min(due_ab, int_cap_ms)
        # Both passes use the same resident model. Each already includes its
        # own dispatch overhead, so there is no cold model transition.
        total = tau_a + tau_b
        split_feasible = ((tau_a <= due_a and total <= due_b)
                          or (tau_b <= due_b and total <= due_a))
        if split_feasible != (tau_ab <= due_ab):
            return split_feasible
        return (gain_a + gain_b) * tau_ab >= (1 + min_gain) * gain_ab * total
