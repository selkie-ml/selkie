"""Finite schedule search and optional, paired verification on a trusted runner.

The Sparse MoE Apple overlay varies two integer projections. Whole-model searches
also price alternatives that cannot be lowered to a verified portable plan.
Only the runner can establish parity or report measured timings.
"""
from dataclasses import dataclass, field, replace
from inspect import signature
from itertools import product
from math import ceil, isfinite
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol, runtime_checkable

from . import model_sim
from .calibrate import Observation, ResidualRecord, check_physics_gap, log_residual
from .contracts import OrderPolicy
from .probe import probe
from .schedule import (NVIDIA_ARCHES, PROJECTION_WIDTHS, ProjectionPair, Schedule,
                       canonical_model_name, load_v4, schedule_arch)
from .sim import SelkieSim, pareto_front
from .sim import TransformerLayerCost, TransformerLayerSpec
from .target import PhysicsGapAlert, TargetProfile


@dataclass(frozen=True, slots=True)
class Candidate:
    """One immutable schedule vector. Each class indexes positions in spec.visits."""
    visit_classes: tuple[tuple[int, ...], ...]
    choices: tuple[ProjectionPair, ...]
    flash_splits: int
    gpu_ms_per_round: float
    gpu_ms_per_tok: float
    peak_ram_bytes: int
    numeric_tier: int
    breakdown: tuple[tuple[str, float], ...]
    physical_plan: object | None = field(default=None, repr=False, compare=False)
    codec: str = "model_default"
    kv_codec: str = "model_default"
    speculative_m: int = 0
    concurrent_pairs: tuple[tuple[str, ...], ...] = ()
    split_k_qkv: int = 1
    split_k_oproj: int = 1
    backend: str = ""
    weight_layout: str = "auto"
    operand_staging: str = "auto"
    swizzle_2d: bool = False
    simdgroups: int = 0
    g9_passed: bool = True
    g10_passed: bool = True
    arch_notes: tuple[str, ...] = ()
    executable: bool = True
    ctx: int = 0
    scratch_bytes: int = 0


@runtime_checkable
class BackendRunner(Protocol):
    def compile_and_verify(self, plan: Candidate) -> bool:
        """Accept only checked kernels with parity, poison, memory and wipe checks."""
        ...

    def benchmark_abba(self, incumbent: Candidate, candidate: Candidate, *,
                       blocks: int = 8) -> tuple[float, float]:
        """Return paired incumbent and challenger GPU milliseconds per round."""
        ...


_runners: dict[str, BackendRunner] = {}
_PREDICT_ONLY = object()
_resolve_calibration = None  # Installed by the package composition root.


def _plan_for_learning(model_spec, profile, **options):
    return optimize(model_spec, profile, runner=_PREDICT_ONLY, **options)


def _validate_runner(runner):
    """Check the candidate protocol before offering a plan to a native runner."""
    if not isinstance(runner, BackendRunner):
        raise TypeError("Expected a BackendRunner")
    try:
        verify = signature(runner.compile_and_verify)
        verify.bind(None)
        signature(runner.benchmark_abba).bind(None, None, blocks=8)
    except (TypeError, ValueError) as error:
        raise TypeError("Expected a BackendRunner accepting Candidate plans") from error
    annotation = next(iter(verify.parameters.values())).annotation
    if (annotation is not verify.empty and isinstance(annotation, type)
            and not issubclass(Candidate, annotation)):
        raise TypeError("Expected a BackendRunner accepting Candidate plans")


def register_runner(backend: str, runner: BackendRunner | None) -> None:
    """Backend composition hook. Pass None to remove the registration."""
    if runner is None:
        _runners.pop(backend, None)
    else:
        _validate_runner(runner)
        _runners[backend] = runner


@dataclass(frozen=True, slots=True)
class OptimizeResult:
    profile: TargetProfile
    incumbent: Candidate
    best: Candidate
    candidates: tuple[Candidate, ...]
    pareto_frontier: tuple[Candidate, ...]
    residuals: tuple[ResidualRecord, ...]
    alerts: tuple[PhysicsGapAlert, ...]
    probe_s: float
    search_ms: float
    verify_s: float
    calibration_provenance: object | None = None


def plan_for_target(profile: TargetProfile, layer: TransformerLayerSpec, *,
                    use_graph: bool | None = None) -> TransformerLayerCost:
    """Predict a general decoder stack offline, choosing the cheaper supported
    dispatch mode unless the caller requests graph replay or eager execution.
    """
    sim = SelkieSim(profile)
    if use_graph is not None:
        return sim.predict_transformer_layer(layer, use_graph=use_graph)
    eager = sim.predict_transformer_layer(layer, use_graph=False)
    if not profile.knowledge.sync.has_graph:
        return eager
    graph = sim.predict_transformer_layer(layer, use_graph=True)
    return min(eager, graph, key=lambda cost: cost.total_ms)


def visit_classes(spec):
    """Group by operation, attributes and shape, ignoring local SSA spelling.

    CrossBlockMix source count is irrelevant to the two tunable projections.
    The remaining Sparse MoE signature distinguishes sliding/global attention,
    first/repeated traversal and the expert weight codec.
    """
    groups = {}
    for i, visit in enumerate(spec.visits):
        ops = []
        for op in getattr(visit, "ops", ()):
            kind = getattr(op.op, "value", op.op)
            attrs = tuple((k, v) for k, v in op.attrs if (kind, k) != ("CrossBlockMix", "S"))
            ops.append((kind, attrs, op.order, tuple((t.shape, t.dtype) for t in op.outputs)))
        key = getattr(visit, "visit_class", None), tuple(ops)
        groups.setdefault(key, []).append(i)
    if not groups:
        raise ValueError("Expected at least one model visit")
    return tuple(tuple(indices) for indices in groups.values())


def _logical(spec):
    """Shape-only fixtures are usable even in a simulator-only installation."""
    try:
        from .ir import ModelSpec
    except ModuleNotFoundError as error:
        if error.name != "selkie.ir":
            raise
        return False
    return isinstance(spec, ModelSpec)


def _validate(spec, allow_bounded, *, serial_overlay=False):
    if _logical(spec):
        from .verifier import verify_static_isolation

        verify_static_isolation(spec)
    if serial_overlay and _logical(spec):
        if any(visit.sibling_epochs for visit in spec.visits):
            raise ValueError("Serial overlays cannot certify concurrent sibling epochs")
        if any(op.op.value in ("DeferredCarrier", "RegionEpoch") for op in spec.ops):
            raise ValueError("Missing measured carrier or region guardrail evidence")
    if not getattr(spec, "visits", ()):
        raise ValueError("Expected a nonempty model specification")
    orders = [getattr(spec, "order", OrderPolicy.EXACT)]
    for section in (getattr(spec, "pre_ops", ()), getattr(spec, "post_ops", ()),
                    *(getattr(v, "ops", ()) for v in spec.visits)):
        orders.extend(op.order for op in section)
    tier = max((OrderPolicy.EXACT, OrderPolicy.ORDERED, OrderPolicy.BOUNDED).index(o)
               for o in orders)
    if tier == 2:
        if not allow_bounded:
            raise ValueError("BOUNDED order requires explicit opt-in")
        if getattr(getattr(spec, "certificate", None), "empirical_verified", False) is not True:
            raise ValueError("BOUNDED order requires an independent numerical certificate")
    return tier


def _admit_physical(spec, profile, candidate, choices, cap):
    """Check the actual whole-episode allocation independently of the prediction."""
    from .lower.plan import cuda_row_positions, cuda_storage, lower, verify_plan
    from .pack import nvfp4_packable

    unavailable = replace(candidate, executable=False, physical_plan=None)
    if any(w.codec == "nvfp4" and not nvfp4_packable(w)
           for pack in spec.weight_packs for w in pack.weights):
        return unavailable
    device, host = model_sim.weight_pack_bytes(spec)
    if profile.tpu is not None and host > 9 * profile.tpu.host_ram_bytes // 10:
        return unavailable
    try:
        cuda = model_sim.backend_for_profile(profile) == "cuda_cute"
        if cuda:
            cuda_row_positions(candidate.speculative_m, spec.max_verify_m, candidate.ctx, spec.max_len)
        physical = lower(spec, profile, choices, flash_splits=candidate.flash_splits)
        proof = verify_plan(physical, profile)
        if cuda:
            spans, _, _ = cuda_storage(physical)
            # The simulator's workspace includes the rank-one journals. CUDA
            # already allocates these as round-wiped slots, even at ctx=1.
            journals = {op.outputs[1].name for op in spec.ops if op.op.value == "GatedDeltaNet"}
            journal_bytes = sum(size for name, _, size in spans if name in journals)
            resident = device + sum(size for _, _, size in spans)
            resident += max(0, candidate.scratch_bytes - journal_bytes)
        elif profile.tpu is not None:
            from .lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan

            tpu_exec = lower_tpu_execution_plan(spec, profile, physical.choices)
            verify_tpu_execution_plan(tpu_exec, profile)
            # The lowered scratch allocation already includes round-temporary slots.
            resident = device + proof.episode_slot_bytes + tpu_exec.scratch_bytes
            candidate = replace(candidate, scratch_bytes=tpu_exec.scratch_bytes)
        else:
            resident = device + model_sim.state_slot_bytes(spec) + candidate.scratch_bytes
            if profile.knowledge.memory.unified_host_memory:
                resident += host
            # The specialized search also reserves non-reusable counter slabs.
            resident = max(resident, candidate.peak_ram_bytes)
        if cap is not None and resident > cap:
            return unavailable
    except ValueError:
        # Keep the prediction, but never substitute an unrelated default plan.
        return unavailable
    return replace(candidate, executable=True, physical_plan=physical, peak_ram_bytes=resident)


def _physical_plan(spec, profile, candidate, cap=None):
    """Map class choices to per-operation schedules in the canonical SSA order."""
    if not _logical(spec):
        return replace(candidate, executable=False)
    pairs = {i: pair for group, pair in zip(candidate.visit_classes, candidate.choices)
             for i in group}
    default = Schedule()
    choices = [default] * len(spec.pre_ops)
    for i, visit in enumerate(spec.visits):
        for op in visit.ops:
            schedule = default
            if op.op.value == "Linear":
                segments = dict(op.attrs)["segments"]
                if segments == (3072, 1024, 1024, 384, 24, 3072):
                    schedule = pairs[i].proj6
                elif segments == (2304,):
                    schedule = pairs[i].o_proj
            choices.append(schedule)
    choices.extend([default] * len(spec.post_ops))
    return _admit_physical(spec, profile, candidate, tuple(choices), cap)


def _resident_bytes(spec, m, *, nvfp4_global_scales=False):
    """Unique packed weights, state, retained logits, and non-reused counter slabs."""
    weights = 0
    for pack in getattr(spec, "weight_packs", ()):
        for w in pack.weights:
            if not w.read_only:
                raise ValueError("Mutable weights are forbidden")
            weights += model_sim.weight_nbytes(w, nvfp4_global_scales=nvfp4_global_scales)
    state = sum(slot.nbytes for slot in getattr(spec, "state_slots", ()))
    logits = m * getattr(spec, "vocab", 200058) * 4
    # Padded 128-byte counters. Reserve paired projection, output, router and KV slots.
    slots = len(spec.visits) * (135 + 36 + 1 + 8*m)
    counters = ceil(slots / 12288) * 393217 * 4
    return max(getattr(spec, "peak_ram_bytes", 0), weights + state + logits + counters)


def _legal(sim, pair, m):
    """Only serial, prequantized W8A8 plans with exact INT32 split sums.

    These pairs have no deferred single-SIMD folds, region siblings or producer
    splits for overlap. Check both endpoints against the measured ABI limits.
    """
    # Apple9 uses the 80-register SIMD-group overlay.
    q_vgprs = 80 if pair.proj6.matmul_engine == "simdgroup" else 88
    for schedule, k, bindings, vgprs, width in (
        (pair.proj6, 2304, 30, q_vgprs, 128), (pair.o_proj, 3072, 16, 72, 64)
    ):
        if k % (32 * schedule.split_k) or schedule.sync_mode != "ltw_slab":
            return False
        guards = sim.guardrails(single_simd=False, bindings=bindings, vgprs=vgprs,
                                shared_bytes=16 + 2*m*width,
                                threads=sim.profile.warp_size * schedule.simdgroups)
        if not all(guards.values()):
            return False
    return True


def _vectors(classes, costs):
    """Dynamic programming over serial visits with a reusable scratch allocation.

    For a fixed peak and final choice a slower prefix can never improve a
    continuation. Keep homogeneous vectors as controls, including the incumbent.
    """
    states = {(0, 0): (0., ())}
    for group in classes:
        next_states = {}
        for (peak, _), (total, prefix) in states.items():
            for i, (us, scratch) in enumerate(costs):
                key = max(peak, scratch), i
                candidate = total + len(group)*us, prefix + (i,)
                if key not in next_states or candidate < next_states[key]:
                    next_states[key] = candidate
        states = next_states
    vectors = dict.fromkeys((i,) * len(classes) for i in range(len(costs)))
    vectors.update((vector, None) for _, vector in states.values())
    return tuple(vectors)[:512]


def _search(spec, profile, cap, tier, top_k, m, ctx, domain, accepted):
    groups = visit_classes(spec)
    table = load_v4(profile, "sparse_moe_decode" if _logical(spec) else spec.name)
    flash = table.flash_splits if ctx <= 2048 else table.long_flash_splits
    if any(getattr(op.op, "value", op.op) in model_sim._ATTENTION and op.order is OrderPolicy.EXACT
           for visit in spec.visits for op in getattr(visit, "ops", ())):
        flash = 1
    if tier == 0:
        # Shape-only fixtures need evidence that both split sums are integer.
        flash = 1
        expected = (("w8a8", (3072, 1024, 1024, 384, 24, 3072)), ("w8a8", (2304,)))
        for visit in spec.visits:
            linear = (dict(op.attrs) for op in getattr(visit, "ops", ())
                      if getattr(op.op, "value", op.op) == "Linear")
            projections = tuple((a.get("codec"), a.get("segments")) for a in linear)
            if table.model_name != "sparse_moe_decode" or projections != expected:
                raise ValueError("EXACT overlay requires the two Sparse MoE W8A8 projections")
    sim = SelkieSim(profile)
    base = _resident_bytes(spec, m, nvfp4_global_scales=True)
    options, costs = [], []
    for pair in table.choices:
        q, o = pair.proj6, pair.o_proj
        scratch = 4*m*max(q.split_k * 135*64, o.split_k * 2304)
        if base + scratch > cap or not _legal(sim, pair, m):
            continue
        us = (sim.projection_us(m, 2304, 135*64, q.split_k, schedule=q)
              + sim.projection_us(m, 3072, 2304, o.split_k, schedule=o))
        options.append(pair)
        costs.append((us, scratch))
    if not options:
        raise ValueError("No legal schedule within the RAM and device limits")

    # A projection_us includes issue, RAW and signed LTW delta. Remove every
    # corresponding stock term once, retaining dependencies between visits.
    fixed = sim.breakdown("full", m, ctx, domain, accepted, flash_splits=flash)
    for key, value in sim.breakdown("iso_dense_indep", m, ctx, domain, accepted).items():
        fixed[key] -= value
    backend = model_sim.backend_for_profile(profile)
    laws_staging = model_sim.arch_laws(profile).staging_policy
    tile_m = model_sim.matrix_tile_m(profile, m)
    plans = []
    for vector in _vectors(groups, costs):
        dense = sum(len(group)*costs[i][0] for group, i in zip(groups, vector)) / 1000
        parts = dict(fixed, dense=dense)
        gpu = sum(parts.values())
        peak = base + max(costs[i][1] for i in vector)
        guards = model_sim.check_arch_guardrails(
            profile, tile_m=tile_m, tile_n=64,
            simdgroups=max(options[i].proj6.simdgroups for i in vector))
        checks = dict(guards.checks)
        uses_sram = any(options[i].proj6.sram_stage or options[i].o_proj.sram_stage for i in vector)
        staging = "threadgroup_sram" if uses_sram else laws_staging
        first = options[vector[0]]
        plans.append(Candidate(groups, tuple(options[i] for i in vector), flash,
                               gpu, gpu/accepted, peak, tier, tuple(parts.items()),
                               backend=backend, weight_layout="col_panel64", operand_staging=staging,
                               split_k_qkv=first.proj6.split_k, split_k_oproj=first.o_proj.split_k,
                               simdgroups=first.proj6.simdgroups, executable=False,
                               speculative_m=m if backend == "cuda_cute" else 0, ctx=ctx,
                               scratch_bytes=peak-base + 4*m*getattr(spec, "vocab", 200058),
                               g9_passed=checks["G9"], g10_passed=checks["G10"]))

    scores = [(p.gpu_ms_per_tok, p.peak_ram_bytes, p.numeric_tier) for p in plans]
    frontier = pareto_front(scores)
    selected = [0]
    ranked = sorted(range(len(plans)), key=scores.__getitem__)
    for pool in (frontier, ranked):
        while len(selected) < top_k:
            remaining = [i for i in pool if i not in selected]
            if not remaining:
                break
            if len(selected) == 1:
                selected.append(remaining[0])
                continue
            # Prefer alternatives that change schedules on many actual visits,
            # resolving equal distances by Pareto order and then speed.
            def diversity(i):
                return min(sum(len(g) for g, a, b in zip(groups, plans[i].choices, plans[j].choices)
                               if a != b) for j in selected)

            selected.append(max(remaining, key=diversity))
    return tuple(plans[i] for i in selected), tuple(plans[i] for i in frontier)


def _physical_plan_general(spec, profile, candidate, cap=None, *, allow_concurrent=False):
    """Runner admission defaults to full-width native serial schedules."""
    if (candidate.codec != "model_default" or candidate.kv_codec != "model_default"
            or candidate.speculative_m != spec.max_verify_m
            or (candidate.concurrent_pairs and not allow_concurrent)):
        return replace(candidate, executable=False, physical_plan=None)
    if candidate.concurrent_pairs:
        spec = _concurrent_spec(spec, profile, candidate)
    # General search uses one projection pair across all visit classes.
    pair = candidate.choices[0]
    if profile.tpu is not None:
        choices = (pair.proj6,) * len(spec.ops)
    else:
        default = Schedule()

        def schedule(op):
            if op.op.value == "Linear":
                role = dict(op.attrs).get("role", op.op_id.rsplit(".", 1)[-1])
                if role in model_sim._QKV:
                    return pair.proj6
                if role in ("o_proj", "projected"):
                    return pair.o_proj
            return default

        choices = tuple(map(schedule, spec.ops))
    return _admit_physical(spec, profile, candidate, choices, cap)


def _concurrent_spec(spec, profile, candidate):
    from .ir import discover_sibling_epochs

    if not profile.knowledge.sync.effective_has_intra_encoder_concurrency:
        raise ValueError("target lacks intra-encoder concurrency")
    requested = set(candidate.concurrent_pairs)
    matched = set()
    visits = []
    for visit, groups in zip(spec.visits, discover_sibling_epochs(spec), strict=True):
        roles = {op.op_id: dict(op.attrs).get("role", op.op_id.rsplit(".", 1)[-1])
                 for op in visit.ops}
        selected = []
        for group in groups:
            aliases = {group, tuple(roles[name] for name in group)} & requested
            if aliases:
                selected.append(group)
                matched.update(aliases)
        visits.append(replace(visit, sibling_epochs=tuple(selected)))
    if matched != requested:
        raise ValueError("expected discovered sibling groups")
    return replace(spec, visits=tuple(visits))


def materialize_concurrent_plan(spec, profile, candidate, cap=None):
    """Opt into verified native encoder windows without changing runner admission."""
    if not candidate.concurrent_pairs:
        raise ValueError("expected discovered sibling groups")
    profile = model_sim.resolve_profile(profile)
    admitted = _physical_plan_general(spec, profile, candidate, cap, allow_concurrent=True)
    if admitted.physical_plan is None:
        raise ValueError("concurrent plan requires a legal full-width native schedule")
    return admitted.physical_plan


def _general_schedules(spec, profile, name, ctx, tier, summary):
    """Use the actual attention width and enforce per-op OrderPolicy.EXACT limits."""
    if profile.tpu is not None:
        d = profile.tpu.mxu_dim
        mxu = Schedule(tile_m=8, tile_n=d, tile_k=d, matmul_engine="mxu")
        return ((ProjectionPair(mxu, mxu), 1),)
    unified = profile.knowledge.memory.unified_host_memory
    cuda = model_sim.backend_for_profile(profile) == "cuda_cute"

    def needs_unsplit(roles):
        return any(
            op.kind == "Linear" and op.role in roles and (
                (cuda and op.attrs["codec"] == "q4_g64")
                or (op.attrs["codec"] != "w8a8" and op.node.order is OrderPolicy.EXACT))
            for _, ops in summary.sections for op in ops
        )

    exact_qkv = needs_unsplit(model_sim._QKV)
    exact_oproj = needs_unsplit(("o_proj", "projected"))
    exact_attn = tier == 0 or any(
        op.kind in model_sim._ATTENTION and op.node.order is OrderPolicy.EXACT
        for _, ops in summary.sections for op in ops
    )
    width = next((op.outputs[0].shape[-1] for visit in spec.visits for op in visit.ops
                  if op.op.value in ("GQAAttention", "SparseIndexerAttention")), spec.d_model)
    if ((unified or cuda and schedule_arch(profile) in NVIDIA_ARCHES)
            and PROJECTION_WIDTHS.get(name) == (spec.d_model, width)):
        try:
            table = load_v4(profile, spec.name)
        except ValueError:
            if cuda or profile.key.sku in model_sim.EXTENDED_HARDWARE_PROFILES:
                raise
            raw_pairs = ()
            flashes = (1,) if exact_attn else (8, 16)
        else:
            raw_pairs = table.choices
            if exact_attn:
                flashes = (1,)
            elif cuda:
                # The graph and its flash kernels share one context-specific split count.
                flashes = (table.flash_splits if ctx <= 2048 else table.long_flash_splits,)
            else:
                flashes = (table.flash_splits, table.long_flash_splits)
                if ctx > 2048:
                    flashes = flashes[::-1]
    else:
        flashes = (1,) if exact_attn else ((8, 16) if unified else (1, 8, 16))
        raw_pairs = tuple(
            ProjectionPair(Schedule(split_k=s), Schedule(split_k=s)) for s in (1, 2, 4)
            if s == 1 or spec.d_model % (32*s) == width % (32*s) == 0
        )
    if exact_qkv or exact_oproj:
        constrained = []
        for pair in raw_pairs:
            p6 = replace(pair.proj6, split_k=1, sync_mode="none") if exact_qkv else pair.proj6
            op = replace(pair.o_proj, split_k=1, sync_mode="none") if exact_oproj else pair.o_proj
            constrained.append(ProjectionPair(p6, op))
        raw_pairs = tuple(dict.fromkeys(constrained)) or (ProjectionPair(Schedule(), Schedule()),)
    return tuple(product(raw_pairs, dict.fromkeys(flashes)))


def _accepted(m, eff_m, eff_el):
    if m == eff_m:
        return eff_el
    if m == 1:
        return 1.
    return min(m, max(1., eff_el * (m / eff_m) ** .55))


def _default_codecs(profile):
    # Include native FP formats even when their projected rate trails BF16.
    codecs = ("model_default", "w8a8", "w4a8", "q4_g64")
    hw = model_sim._geometry_hw(model_sim.resolve_profile(profile))
    native = {a.a_dtype for a in hw.atoms if a.atom_k > 1 and not a.is_emulated}
    if "fp8" in native:
        codecs += ("mxfp8",)
    if "fp4" in native or (hw.memory.unified_host_memory and any(
            a.b_bits == 4 and not a.is_emulated for a in hw.atoms)):
        codecs += ("nvfp4",)
    return codecs


def _weight_layouts(profile, width):
    profile = model_sim.resolve_profile(profile)
    if profile.knowledge.memory.unified_host_memory:
        if width >= 4 and model_sim.arch_laws(profile).direct_device_preferred:
            return ("col_panel64", "nt")  # retain the table layout as the incumbent
        return ("col_panel64",)
    if profile.tpu is not None:
        return ("mxu_tiled",)
    return ("nt",)


def _arch_notes(profile, codec, width, layout, staging):
    if profile.tpu is not None:
        return ("TPU VMEM async DMA (0 LTW)",)
    if profile.knowledge.memory.unified_host_memory and model_sim.arch_laws(profile).direct_device_preferred:
        notes = ["G9/G10 pass", f"{staging} (0B SRAM)"]
        if layout == "nt":
            for fused in (False, True):
                if fused and codec not in ("model_default", "w8a8"):
                    continue
                ratio = model_sim.col_panel64_penalty(profile, width, fused_epilogue=fused)
                path = "fused" if fused else "unfused"
                notes.append(f"NT layout ({1 / ratio - 1:+.1%} projected {path} matrix time vs col64 @ M={width})")
        if codec == "w4a8":
            tops = model_sim.dtype_pair_tops(profile, codec)
            gain = tops / model_sim.dtype_pair_tops(profile, "q4_g64") - 1
            notes.append(f"s8xint4b w4a8 projected ~{tops:g} TOP/s ({gain:+.0%} vs BF16 q4)")
    else:
        notes = [staging]
        if codec in ("nvfp4", "mxfp8") and codec in _default_codecs(profile):
            fmt = "FP4" if codec == "nvfp4" else "FP8"
            rate = model_sim.dtype_pair_tops(profile, codec) / model_sim.dtype_pair_tops(profile, "bf16")
            notes.append(f"Native {fmt} projected ~{rate:.2g}x BF16")
    return tuple(notes)


def _general_shortlist(plans, top_k, *, runner_width=None):
    scores = [(c.gpu_ms_per_tok, c.peak_ram_bytes, c.numeric_tier) for c in plans]
    frontier = pareto_front(scores)
    selected = [0]
    # Keep the fastest feasible plan, then maximize distance on independent axes.
    vectors = [(p.codec, p.speculative_m, p.concurrent_pairs, p.weight_layout,
                p.split_k_qkv, p.split_k_oproj, p.flash_splits) for p in plans]

    def diversity(i):
        return min(sum(a != b for a, b in zip(vectors[i], vectors[j])) for j in selected)

    ranked = sorted(range(len(plans)), key=scores.__getitem__)
    for pool in (frontier, ranked):
        remaining = [i for i in pool if i not in selected]
        while remaining and len(selected) < top_k:
            i = remaining[0] if len(selected) == 1 else max(remaining, key=diversity)
            selected.append(i)
            remaining.remove(i)
    if runner_width is not None:
        # Concurrent predictions can dominate the frontier but cannot be
        # submitted. Keep a serial alternative in case verification rejects
        # the incumbent. Physical admission still checks both plans below.
        serial = [i for i in ranked if plans[i].speculative_m == runner_width
                  and plans[i].codec == plans[i].kv_codec == "model_default"
                  and not plans[i].concurrent_pairs]
        needed = 2 - len(set(selected).intersection(serial))
        if needed > 0:
            spare = [i for i in serial if i not in selected][:needed]
            slots = (j for j in range(len(selected) - 1, 0, -1) if selected[j] not in serial)
            for j, i in zip(slots, spare):
                selected[j] = i
    return tuple(plans[i] for i in selected), tuple(plans[i] for i in frontier)


def _general_launches(profile, laws, schedules, speculative_ms, budget, loop):
    """Retain each width/layout control, then spend spare samples on NT first."""
    geometries = tuple((w, layout) for w in speculative_ms for layout in _weight_layouts(profile, w))
    per_layout, spare = divmod(max(budget, len(geometries)), len(geometries))
    extra = sorted(geometries, key=lambda g: g[1] != "nt")[:spare]
    for width, layout in geometries:
        tile_m = model_sim.matrix_tile_m(profile, width)
        swizzle = bool(laws.swizzle_rows > 0 and width >= 64)
        count = min(len(schedules), per_layout + ((width, layout) in extra))
        for i in range(count):
            pair, flash = schedules[round(i * (len(schedules)-1) / max(1, count-1))]
            sg = pair.proj6.simdgroups
            if laws.min_atoms_per_simdgroup:
                atoms = max(1, (tile_m // laws.atom_m) * (64 // laws.atom_n))
                sg = min(sg, max(1, atoms // laws.min_atoms_per_simdgroup))
            guards = model_sim.check_arch_guardrails(
                profile, tile_m=tile_m, tile_n=64, simdgroups=sg, **loop)
            if not guards.passed:
                continue
            # Keep both projections consistent with the priced launch.
            if profile.tpu is None:
                launch = dict(tile_m=tile_m, layout=layout, simdgroups=sg,
                              sram_stage=not laws.direct_device_preferred)
                pair = ProjectionPair(replace(pair.proj6, **launch), replace(pair.o_proj, **launch))
            yield width, layout, swizzle, pair, flash


def _search_general(spec, token, profile, cap, tier, top_k, m, ctx, accepted, codecs, speculative_ms,
                    *, serial_only=False, for_runner=False):
    try:
        name = canonical_model_name(spec.name)
    except ValueError:
        name = None
    groups = visit_classes(spec)
    backend = model_sim.backend_for_profile(profile)
    summary = model_sim._summary(spec, token)
    schedules = _general_schedules(spec, profile, name, ctx, tier, summary)
    from .ir import discover_sibling_epochs

    sync = profile.knowledge.sync
    siblings = ()
    if tier and profile.tpu is None and not serial_only and (
            sync.effective_has_intra_encoder_concurrency or sync.has_graph_fork_join):
        siblings = tuple(group for visit in discover_sibling_epochs(spec) for group in visit)
    # Repeated visits with identical dispatch representatives have the same
    # marginal cost. Keep their concrete IDs for the combined simulation.
    representatives = {}
    if siblings and spec.max_batch == 1:
        for (_, section), visits in zip(model_sim._gpu_layout(summary)[1], summary.section_nodes, strict=True):
            for nodes in visits:
                representatives.update((node.op_id, op) for node, op in zip(nodes, section, strict=True))
    trials = {}
    for group in siblings:
        key = tuple(representatives.get(name, name) for name in group)
        trials.setdefault(key, []).append(group)
    laws = model_sim.arch_laws(profile)
    loop = dict(accum_ilp=1, manual_k_loop=False, k_per_call=256, dynamic_k_in_loop=False)
    budget = 48 // (len(codecs) * (1 + len(trials) + int(len(siblings) > 1)))
    launches = tuple(_general_launches(profile, laws, schedules, speculative_ms, budget, loop))
    plans = []
    for codec in codecs:
        numeric = tier if codec == "model_default" else max(tier, 2)
        for width, layout, swizzle, pair, flash in launches:
            el = _accepted(width, m, accepted)
            sg = pair.proj6.simdgroups
            q, o = pair.proj6.split_k, pair.o_proj.split_k
            options = dict(
                m=width, ctx=ctx, e_l=el,
                codec_override=None if codec == "model_default" else codec,
                split_k_qkv=q, split_k_oproj=o, flash_splits=flash,
                weight_layout=layout, operand_staging=laws.staging_policy,
                swizzle_2d=swizzle, simdgroups=sg, _summary_token=token, **loop,
            )
            serial = model_sim.simulate_model(spec, profile, concurrent_pairs=(), **options)
            if (not serial.fits_ram or serial.peak_ram_bytes > cap
                    or not (serial.g9_passed and serial.g10_passed)):
                continue
            profitable = {}
            for equivalent in trials.values():
                trial = model_sim.simulate_model(spec, profile, concurrent_pairs=(equivalent[0],), **options)
                if trial.gpu_ms_per_round < serial.gpu_ms_per_round:
                    profitable.update(dict.fromkeys(equivalent, trial))
            reports = [serial]
            if profitable:
                pairs = tuple(group for group in siblings if group in profitable)
                combined = (profitable[pairs[0]] if len(pairs) == 1 else
                            model_sim.simulate_model(spec, profile, concurrent_pairs=pairs, **options))
                if combined.gpu_ms_per_round < serial.gpu_ms_per_round:
                    reports.append(combined)
            for report in reports:
                gpu = report.gpu_ms_per_round
                accepted_tokens = el * spec.max_batch
                plans.append(Candidate(
                    groups, (pair,) * len(groups), flash, gpu, gpu/accepted_tokens, report.peak_ram_bytes,
                    numeric, report.breakdown, codec=codec, speculative_m=width,
                    concurrent_pairs=report.concurrent_pairs, split_k_qkv=q, split_k_oproj=o, backend=backend,
                    weight_layout=layout, operand_staging=laws.staging_policy,
                    swizzle_2d=swizzle, simdgroups=sg,
                    g9_passed=report.g9_passed, g10_passed=report.g10_passed,
                    arch_notes=_arch_notes(profile, report.codec, width, layout, laws.staging_policy),
                    executable=False, ctx=ctx, scratch_bytes=report.scratch_bytes,
                ))
    if not plans:
        raise ValueError("No legal schedule within the RAM and device limits")
    return _general_shortlist(plans, top_k, runner_width=spec.max_verify_m if for_runner else None)


def optimize(model_spec, target="auto", *, max_ram_bytes: int | None = None,
             allow_bounded_reassoc: bool = False, top_k: int = 4,
             residual_log_path: Path | None = None,
             runner: BackendRunner | None = None, m: int | None = None,
             ctx: int | None = None, e_l: float | None = None,
             codecs: tuple[str, ...] | None = None, speculative_ms: tuple[int, ...] | None = None,
             allow_codec_search: bool = True,
             learning_mode: Literal["auto", "prediction_only"] = "auto",
             strict_calibration: bool = False) -> OptimizeResult:
    """Rank plans by prediction, or by paired GPU time when a runner is present.

    The first legal table entry is the incumbent. The offline result is a
    prediction only. No timing outcome grants a numerical certificate.
    """
    if type(top_k) is not int or not 3 <= top_k <= 5:
        raise ValueError("top_k must be in [3, 5]")
    if max_ram_bytes is not None and (type(max_ram_bytes) is not int or max_ram_bytes <= 0):
        raise ValueError("Expected a positive RAM budget in bytes")
    if type(allow_bounded_reassoc) is not bool or type(allow_codec_search) is not bool:
        raise TypeError("Expected an explicit boolean opt-in")
    start = perf_counter()
    if learning_mode not in ("auto", "prediction_only"):
        raise ValueError("invalid learning mode")
    calibration_provenance = None
    if runner is not _PREDICT_ONLY and _resolve_calibration is not None:
        target, calibration_provenance = _resolve_calibration(target, learning_mode, strict_calibration)
    if learning_mode == "prediction_only":
        runner = _PREDICT_ONLY
        def offline(name):
            if name in ("auto", "synthetic"):
                return model_sim.resolve_profile("m5u")
            raise ValueError("prediction_only requires a catalog target or profile")
        profile = model_sim.resolve_profile(target, probe_fn=offline)
    else:
        profile = model_sim.resolve_profile(target, probe_fn=probe)
    probe_s = perf_counter() - start
    if runner is _PREDICT_ONLY:
        runner = None
    elif runner is None:
        runner = _runners.get(profile.key.backend)
    if runner is not None:
        _validate_runner(runner)
    logical = _logical(model_spec)
    overlay = not logical or (
        profile.knowledge.memory.unified_host_memory and model_sim.is_calibrated_draft_spec(model_spec)
        and allow_codec_search and all(x is None for x in (m, ctx, e_l, codecs, speculative_ms))
    )
    if logical and overlay:
        try:
            load_v4(profile, "sparse_moe_decode")
        except ValueError:
            overlay = False
    tier = _validate(model_spec, allow_bounded_reassoc, serial_overlay=overlay)
    if logical and tier == 0:
        overlay = False  # The legacy table requires split attention.
    m = model_spec.max_verify_m if m is None else m
    ctx = model_spec.max_len if ctx is None else ctx
    if type(m) is not int or not 0 < m <= model_spec.max_verify_m:
        raise ValueError("Expected positive verification width m <= max_verify_m")
    if type(ctx) is not int or not 0 < ctx <= model_spec.max_len:
        raise ValueError("Expected positive context ctx <= max_len")
    # A CUDA runner can compare only serial graphs at the declared verification width.
    # Reserve its default shortlist for those graphs, keeping explicit width sweeps.
    serial_graphs = (runner is not None and model_sim.backend_for_profile(profile) == "cuda_cute"
                     and speculative_ms is None and m == model_spec.max_verify_m)
    if speculative_ms is None:
        speculative_ms = (m,) if serial_graphs or m == 1 else (m, 1)
    if (type(speculative_ms) is not tuple or not speculative_ms or
            any(type(w) is not int or not 0 < w <= model_spec.max_verify_m for w in speculative_ms)):
        raise ValueError("Expected positive speculative widths <= max_verify_m")
    if codecs is None:
        codecs = (_default_codecs(profile)
                  if allow_codec_search and allow_bounded_reassoc and tier >= 1
                  else ("model_default",))
    if (type(codecs) is not tuple or not codecs or
            any(c not in ("model_default", *model_sim.SUPPORTED_CODECS) for c in codecs)):
        raise ValueError("Expected supported weight codecs")
    if not allow_bounded_reassoc and any(c != "model_default" for c in codecs):
        raise ValueError("Lossy codec conversion requires allow_bounded_reassoc=True")
    if tier == 0 or not allow_codec_search:
        codecs = ("model_default",)
    elif "model_default" in codecs:
        codecs = ("model_default", *codecs)
    domain = getattr(model_spec, "domain", "greedy")
    accepted = getattr(model_spec, "E_L", 1.) if e_l is None else e_l
    if type(accepted) not in (int, float) or not isfinite(accepted) or not 0 < accepted <= m:
        raise ValueError("Invalid mean accepted tokens per round")
    after_probe = perf_counter()
    cap = min(max_ram_bytes or profile.ram_bytes, 9*profile.ram_bytes//10)
    if overlay:
        candidates, frontier = _search(model_spec, profile, cap, tier, top_k, m, ctx, domain, accepted)
    else:
        token = model_sim.summary_token(model_spec)
        candidates, frontier = _search_general(
            model_spec, token, profile, cap, tier, top_k, m, ctx, accepted,
            tuple(dict.fromkeys(codecs)), tuple(dict.fromkeys(speculative_ms)),
            serial_only=serial_graphs, for_runner=runner is not None,
        )
    after_search = perf_counter()
    # A candidate can occur in both lists. Verify each distinct plan this call.
    if overlay:
        checked = {c: _physical_plan(model_spec, profile, c, cap)
                   for c in dict.fromkeys((*candidates, *frontier))}
    else:
        checked = {c: _physical_plan_general(model_spec, profile, c, cap)
                   for c in dict.fromkeys((*candidates, *frontier))}
    candidates = tuple(map(checked.__getitem__, candidates))
    frontier = tuple(map(checked.__getitem__, frontier))
    incumbent = candidates[0]
    best = frontier[0]
    residuals, alerts = [], []
    if runner is not None:
        verified = set()
        reference, ratio = None, 1.
        for i, plan in enumerate(candidates):
            if perf_counter() - after_search >= 10.:
                break
            if not plan.executable or plan.physical_plan is None:
                continue
            if runner.compile_and_verify(plan) is not True:
                continue
            verified.add(plan)
            if reference is None:
                reference = best = plan
                continue
            a, b = runner.benchmark_abba(reference, plan, blocks=8)
            if not all(isfinite(t) and t > 0 for t in (a, b)):
                continue
            relative = b/a
            width, el = m, accepted
            if not overlay:
                width = plan.speculative_m
                el = _accepted(width, m, accepted)
                relative *= _accepted(reference.speculative_m, m, accepted) / el
            if relative < ratio:
                best, ratio = plan, relative
            if getattr(runner, "allow_mock", False):
                continue
            obs = Observation(f"abba-{i}", "full", width, ctx, domain, el, b)
            record = ResidualRecord.from_observation(obs, plan.gpu_ms_per_round)
            residuals.append(record)
            if residual_log_path is not None:
                log_residual(residual_log_path, record)
            alert = check_physics_gap(obs, plan.gpu_ms_per_round, dict(plan.breakdown))
            if alert is not None:
                alerts.append(alert)

        def admitted(plan):
            if plan in verified:
                return plan
            return replace(plan, executable=False, physical_plan=None)

        candidates = tuple(map(admitted, candidates))
        frontier = tuple(map(admitted, frontier))
        incumbent = candidates[0]
        if reference is None:
            best = incumbent
    verify_s = perf_counter() - after_search
    return OptimizeResult(profile, incumbent, best, candidates, frontier, tuple(residuals),
                          tuple(alerts), probe_s, 1000*(after_search-after_probe), verify_s, calibration_provenance)
