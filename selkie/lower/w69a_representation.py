"""External realization and CPU-only pricing. No schedule or CoreIR mutations.

Times are microseconds except for explicitly named walker service times. Prices
are search priors, never deployment evidence.
"""
from dataclasses import dataclass, replace
from math import ceil, isfinite, log2

from ..core_ir.executable_refinement import ExecutionPolicy, verify_refined_plan
from ..core_ir.ir import graph_digest
from ..representation_contracts import (
    BindingTime, CachePolicy, ControlCarrier, MapRealization, PricedLowering, Q4LaunchV1,
    RepresentationChoice, RepresentationFit, RepresentationPlan, RepresentationRegime, SjGatherPlanSpec,
    SJ_GATHER_MAX_L1I_FRACTION, StorageLayout, TAPE_MAX_BYTES, TAPE_OP_BYTES, TranslationHierarchy,
    digest_json, validate_representation_plan, validate_sj_gather_plan_spec,
    validate_translation_hierarchy,
)
from ..target import TargetProfile, cuda_conditional_graph_supported, representation_capability_digest


def _hardware(profile_or_hw):
    return profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw


def beats_baseline(estimated_us, baseline_us, *, uncertainty_us=0., kappa=2., min_margin_us=0.):
    """One-sided decision rule, with ties always retained by the incumbent."""
    if not all(isfinite(x) and x >= 0 for x in (uncertainty_us, kappa, min_margin_us)):
        raise ValueError("invalid confidence policy")
    return (0 <= estimated_us < baseline_us and isfinite(baseline_us)
            and estimated_us + kappa * uncertainty_us <= baseline_us - min_margin_us)


@dataclass(frozen=True, slots=True)
class EpochStream:
    working_set_bytes: int
    traffic_bytes: int | None = None
    stride_bytes: int = 64
    accesses: int | None = None
    # Cold traffic always traverses DRAM, even when the panel fits on reuse.
    compulsory_bytes: int = 0
    streamable: bool = False  # caller attests immutable, 16-byte aligned, single-use
    span_bytes: int | None = None

    def __post_init__(self):
        if (any(type(x) is not int or x < 0 for x in
                (self.working_set_bytes, self.stride_bytes, self.compulsory_bytes,
                 self.volume, self.span, self.count)) or not self.stride_bytes
                or self.span < self.working_set_bytes or self.compulsory_bytes > self.volume):
            raise ValueError("invalid stream geometry")

    @property
    def volume(self):
        return self.working_set_bytes if self.traffic_bytes is None else self.traffic_bytes

    @property
    def span(self):
        return self.working_set_bytes if self.span_bytes is None else self.span_bytes

    @property
    def count(self):
        return ceil(self.volume / 64) if self.accesses is None else self.accesses


@dataclass(frozen=True, slots=True)
class CoupledCostBreakdown:
    estimated_us: float
    outer_alloc_bytes: float
    outer_hit: float
    code_miss_bytes: float
    pte_bytes: float
    pages: int
    walker_limit: float
    cliff_guard: bool
    tlb_us: float
    outer_us: float
    dram_us: float
    memory_us: float
    schedule_us: float
    compute_us: float


def _hint(h):
    if h.supports_cuda_cs:
        return "cs"
    if h.supports_arm_ldnp:
        return "ldnp"
    return None


def _allocation(h, stream, policy):
    if policy != CachePolicy.STREAM_CS_NT or not stream.streamable:
        return 1.
    hint = _hint(h)
    if hint is None:
        return 1.
    samples = [s for s in h.stream_protection if s.hint == hint and s.direction == "read"
               and s.eta_nt is not None]
    if samples:
        sample = min(samples, key=lambda s: abs(s.stream_bytes - stream.volume))
        return 1. - sample.eta_nt
    return .25 if hint == "cs" else .5


def _schedule_us(arch, carrier, ops, barriers):
    # F1B per-iteration priors and isolated instruction dispatch slopes.
    ada = arch in ("sm89", "sm_89")
    if carrier is None:
        return 0.
    if carrier == ControlCarrier.HOST_LOOP:
        return (17.035 if ada else 10.895) + (ops - 1)
    if carrier == ControlCarrier.COND_GRAPH:
        return (3.48 if ada else 3.15) + .99 * ops
    if carrier == ControlCarrier.COOP_TAPE:
        return (4.914 if ada else 5.450) + .1 * barriers + .05 * (ops - 1)
    if carrier == ControlCarrier.CTA_TAPE_CONST:
        return .8 + ops * (.084 if ada else .03687)
    if carrier == ControlCarrier.CTA_TAPE_GLOBAL:
        return .8 + ops * (.050 if ada else .04613)
    raise ValueError("unknown control carrier")


def price_coupled_epoch(profile_or_hw=None, *, streams=(), translation: TranslationHierarchy | None = None,
                        code_bytes=0, cache_policy=CachePolicy.DEFAULT, m_flight=1,
                        dram_gbs=None, outer_gbs=None, outer_bytes=None, tlb_l2_ns=None,
                        control_carrier=None, schedule_arch=None, ops=1, barriers=0,
                        compute_us=0., overlap=1., iterations=1, setup_us=0., reuse=1):
    """Joint cyclic I/D/PTE footprint, translation service and bandwidth roofline.

    Supply distinct access counts for scattered chains. For contiguous streams
    callers can count exposed translations once per page. Unknown walker
    capacity conservatively serializes walks. A cliff vetoes switching.
    """
    hw = _hardware(profile_or_hw)
    cache = hw.memory.outer_cache() if hw else None
    h = translation or TranslationHierarchy(key_digest="")
    validate_translation_hierarchy(h)
    if dram_gbs is None:
        dram_gbs = hw.memory.main_level().read_gbs if hw else 100.
    if outer_gbs is None:
        outer_gbs = cache.read_gbs if cache else dram_gbs
    if outer_bytes is None:
        outer_bytes = h.l2_bytes or (cache.full_hit_bytes if cache else 0)
    if tlb_l2_ns is None:
        tlb_l2_ns = h.walk_hit_ns or 0.
    if (not all(isfinite(v) and v >= 0 for v in (outer_bytes, tlb_l2_ns, compute_us, code_bytes,
                 barriers, setup_us, overlap)) or overlap > 1
            or not all(isfinite(v) and v > 0 for v in (dram_gbs, outer_gbs, m_flight, iterations, ops, reuse))):
        raise ValueError("invalid epoch")
    superpage = cache_policy == CachePolicy.SUPERPAGE_ARENA
    if superpage and not (h.va_preserves_superpage and h.page_bytes and h.superpage_bytes
                          and h.superpage_bytes > h.page_bytes):
        raise ValueError("unverified superpage backing")
    page = h.superpage_bytes if superpage else h.page_bytes
    miss = min(1., max(0., code_bytes / h.l1i_bytes - 1)) if h.l1i_bytes else 1.
    code = code_bytes * miss
    pages = span_pages = requests = 0
    allocation = code if h.ifetch_shares_cache is not False else 0.
    traffic = reusable = 0.
    streams = tuple(streams)
    working_set = sum(s.working_set_bytes for s in streams)
    phi = max(0., 1. - (h.l1d_bytes or 0) / max(1, working_set))
    for s in streams:
        alpha = _allocation(h, s, cache_policy)
        allocation += alpha * phi * s.working_set_bytes
        traffic += s.compulsory_bytes + phi * (s.volume - s.compulsory_bytes)
        reusable += phi * alpha * (s.volume - s.compulsory_bytes)
        if page:
            span = ceil(s.span / page)
            span_pages += span
            pages += min(span, ceil(s.count * min(1., max(64, s.stride_bytes) / page)))
            requests += s.count
    pte = min(64 * pages, 8 * span_pages)
    if h.pte_shares_cache is not False:
        allocation += pte
    hit = min(1., outer_bytes / max(1., allocation))
    m1 = max(0., 1 - (h.tlb_l1_entries or 0) / max(1, pages))
    m2 = max(0., 1 - (h.tlb_l2_entries or 0) / max(1, pages))
    mode = _hint(h) if cache_policy == CachePolicy.STREAM_CS_NT else "normal"
    knees = [k for k in h.walker_knees if k.mode == mode] or [
        k for k in h.walker_knees if k.mode in ("solo", "normal")]
    service = max((k.service_ns or k.per_chain_ns[0] for k in knees), default=0.)
    hit_ns = h.walk_hit_ns if h.walk_hit_ns is not None else service
    miss_ns = h.walk_miss_ns if h.walk_miss_ns is not None else hit_ns
    latency = hit * hit_ns + (1 - hit) * miss_ns
    limits = []
    cliff = False
    for k in knees:
        if k.cliff_detected:
            limits.append(k.safe_max_level)
            cliff |= m_flight > k.safe_max_level
        if k.knee and not k.censored:
            limits.append(k.knee)
            if k.capacity_walks_per_ns:
                limits.append(k.capacity_walks_per_ns * (k.service_ns or latency or k.per_chain_ns[0]))
    walkers = min(limits, default=1.)
    if walkers <= 0:
        walkers = 1.
    walks = requests * m1 * m2
    tlb = (requests * m1 * (1 - m2) * tlb_l2_ns / m_flight
           + walks * latency * max(1 / m_flight, 1 / walkers)) / 1000
    pte_traffic = 64 * walks
    outer = (code + hit * traffic + pte_traffic) / (1000 * outer_gbs)
    dram = (traffic - hit * reusable + (1 - hit) * (pte_traffic + code)) / (1000 * dram_gbs)
    memory = max(outer, dram) + tlb
    sched = _schedule_us(schedule_arch or getattr(profile_or_hw, "schedule_arch", None),
                         control_carrier, ops, barriers)
    body = max(memory, compute_us) + (1 - overlap) * min(memory, compute_us)
    return CoupledCostBreakdown(setup_us / reuse + iterations * (sched + body), allocation, hit,
                                code, pte, pages, walkers, cliff, tlb, outer, dram, memory, sched, compute_us)


def verify_sj_gather(spec: SjGatherPlanSpec, *, l1i_bytes, expected_reuse_tokens, other_code_bytes=0):
    validate_sj_gather_plan_spec(spec, l1i_bytes=l1i_bytes, expected_reuse_tokens=expected_reuse_tokens)
    if (not l1i_bytes or expected_reuse_tokens is None or other_code_bytes < 0
            or spec.max_code_bytes + other_code_bytes > SJ_GATHER_MAX_L1I_FRACTION * l1i_bytes):
        raise ValueError("unknown reuse or cyclic L1I overflow")


def representation_to_obj(plan: RepresentationPlan) -> dict:
    validate_representation_plan(plan)
    if sum(c.is_canonical_baseline for c in plan.choices) != 1:
        raise ValueError("ambiguous canonical baseline")
    return plan.to_dict()


def representation_from_obj(obj, **verification) -> RepresentationPlan:
    plan = RepresentationPlan.from_dict(obj)
    representation_to_obj(plan)
    if verification:
        verify_representation_plan(plan, **verification)
    return plan


def representation_digest(plan: RepresentationPlan) -> str:
    return digest_json(representation_to_obj(plan))


def _choice_guards(c, regime, *, translation=None, conditional_graph=False, max_coop_ctas=0,
                   max_error_bound=0., gather_spec=None, other_code_bytes=0, max_threads=1024,
                   max_workspace_bytes=None):
    carrier, mapping = c.control_carrier, c.map_realization
    flat = carrier in (ControlCarrier.CTA_TAPE_GLOBAL, ControlCarrier.CTA_TAPE_CONST)
    tape = flat or carrier == ControlCarrier.COOP_TAPE or c.binding_time == BindingTime.CONST_TAPE
    stencil = c.binding_time == BindingTime.STENCIL_IMM
    h = translation or TranslationHierarchy(key_digest="")
    if translation:
        validate_translation_hierarchy(h)
        if h.key_digest != regime.learn_key_digest:
            raise ValueError("translation namespace mismatch")
    gather_ok = True
    if stencil:
        gather_ok = (gather_spec is not None and gather_spec.pattern_digest == regime.pattern_digest
                     and 0 < c.code_bytes <= gather_spec.max_code_bytes and h.engine == "cpu")
        if gather_ok:
            try:
                verify_sj_gather(gather_spec, l1i_bytes=h.l1i_bytes,
                                 expected_reuse_tokens=regime.expected_reuse, other_code_bytes=other_code_bytes)
            except ValueError:
                gather_ok = False
    return (
        ("exactness", c.exactness == "bit_exact" or 0 < c.max_error_bound <= max_error_bound),
        ("polynomial", mapping != MapRealization.ALU_POLY or c.exactness == "bounded_approx"),
        ("table", (mapping != MapRealization.INREG_LUT or 0 < c.table_bytes <= 64)
         and (mapping != MapRealization.MEM_TABLE or c.table_bytes > 0)),
        ("conditional_graph", carrier != ControlCarrier.COND_GRAPH or conditional_graph),
        ("cta_scope", not flat or c.grid_ctas == 1),
        ("resident_grid", carrier != ControlCarrier.COOP_TAPE or 0 < c.grid_ctas <= max_coop_ctas),
        ("tape", not tape or (0 < c.tape_bytes <= TAPE_MAX_BYTES and c.tape_bytes % TAPE_OP_BYTES == 0
                              and 0 < c.cta_threads <= max_threads)),
        ("stream_hint", c.cache_policy != CachePolicy.STREAM_CS_NT or _hint(h) is not None),
        ("superpage", c.cache_policy != CachePolicy.SUPERPAGE_ARENA or bool(h.va_preserves_superpage
         and h.page_bytes and h.superpage_bytes and h.superpage_bytes > h.page_bytes
         and c.storage_layout == StorageLayout.SLAB)),
        ("stencil", gather_ok),
        ("workspace", max_workspace_bytes is None or c.workspace_bytes <= max_workspace_bytes),
    )


def verify_representation_plan(plan, graph, *, refined, bindings_digest, regime=None, **capabilities):
    """Check attachment provenance and the selected realization against caller facts."""
    representation_to_obj(plan)
    verify_refined_plan(refined, graph)
    if (plan.regime.graph_digest != graph_digest(graph) or plan.refinement_digest != refined.plan_digest
            or bindings_digest != plan.regime.bindings_digest or regime is not None and regime != plan.regime):
        raise ValueError("representation binding mismatch")
    if refined.policy == ExecutionPolicy.EXACT:
        capabilities["max_error_bound"] = 0.
    baseline = next(c for c in plan.choices if c.is_canonical_baseline)
    if not all(ok for _, ok in _choice_guards(baseline, plan.regime, **capabilities)):
        raise ValueError("infeasible baseline")
    guards = _choice_guards(plan.choices[plan.selected_index], plan.regime, **capabilities)
    failed = [name for name, ok in guards if not ok]
    if failed:
        raise ValueError(f"infeasible representation: {failed}")
    return guards


def solve_representation_plans(profile_or_hw, graph, *, refined, regime: RepresentationRegime,
                               bindings_digest, choices: tuple[RepresentationChoice, ...],
                               backend, implementation_digest, translation=None, driver_cuda_version=None,
                               streams=(), compute_us=0., ops=1, m_flight=1, uncertainty_us=0.,
                               calibration: RepresentationFit | None = None, now_ns=None,
                               kappa=2., min_margin_us=0., setup_us=0., **capabilities) -> tuple[PricedLowering, ...]:
    """Return admissible selections in conservative cost order, always including the anchor."""
    if regime.capability_digest != representation_capability_digest(
            profile_or_hw, translation=translation, driver_cuda_version=driver_cuda_version):
        raise ValueError("representation capability mismatch")
    evidence = None
    if calibration is not None:
        from ..runtime.learn_calibration import admit_representation_fit
        fit = admit_representation_fit(calibration, regime=regime, implementation_digest=implementation_digest,
                                       now_ns=now_ns)
        if fit.decision != "diagnostic":
            evidence = fit.evidence_digest
            setup_us = dict(fit.params).get("setup_us", setup_us)
            uncertainty_us = max(uncertainty_us, fit.uncertainty_us)
    if not all(isfinite(v) and v >= 0 for v in (uncertainty_us, kappa, min_margin_us, setup_us)):
        raise ValueError("invalid cost or uncertainty")
    if not choices:
        raise ValueError("missing baseline")
    base = next((i for i, c in enumerate(choices) if c.is_canonical_baseline), 0)
    plan = RepresentationPlan(regime=regime, refinement_digest=refined.plan_digest,
                              choices=choices, selected_index=base, backend=backend,
                              implementation_digest=implementation_digest)
    hw = _hardware(profile_or_hw)
    capabilities.update(translation=translation, max_threads=hw.execution.max_threads_per_group,
                        conditional_graph=cuda_conditional_graph_supported(
                            profile_or_hw, driver_cuda_version=driver_cuda_version))
    if refined.policy == ExecutionPolicy.EXACT:
        capabilities["max_error_bound"] = 0.
    verify_representation_plan(plan, graph, refined=refined, bindings_digest=bindings_digest, **capabilities)
    prices = []
    streams = tuple(streams)
    for i, c in enumerate(choices):
        guards = _choice_guards(c, regime, **capabilities)
        if not all(ok for _, ok in guards):
            continue
        data = streams
        if c.cache_policy == CachePolicy.STREAM_CS_NT and not any(s.streamable for s in data):
            if i == base:
                raise ValueError("baseline requires a verified single-use stream")
            continue
        if c.map_realization == MapRealization.MEM_TABLE:
            data += (EpochStream(c.table_bytes),)
        if c.control_carrier == ControlCarrier.CTA_TAPE_GLOBAL:
            data += (EpochStream(c.tape_bytes),)
        scale = {MapRealization.ALU_EXACT: 1., MapRealization.ALU_POLY: .6,
                 MapRealization.INREG_LUT: .25, MapRealization.MEM_TABLE: .1}[c.map_realization]
        cost = price_coupled_epoch(profile_or_hw, streams=data, translation=translation, code_bytes=c.code_bytes,
                                   compute_us=compute_us * scale, control_carrier=c.control_carrier,
                                   cache_policy=c.cache_policy, m_flight=m_flight, ops=ops,
                                   setup_us=0. if i == base else setup_us, reuse=regime.expected_reuse or 1)
        if cost.cliff_guard and i != base:
            continue
        tape = c.tape_bytes if c.control_carrier in (ControlCarrier.CTA_TAPE_GLOBAL,
            ControlCarrier.CTA_TAPE_CONST, ControlCarrier.COOP_TAPE) else 0
        candidate = replace(plan, selected_index=i, peak_device_bytes=c.workspace_bytes + c.table_bytes + tape,
                            peak_host_bytes=c.code_bytes)
        components = (("schedule", cost.schedule_us), ("compute", cost.compute_us),
                      ("bandwidth", max(cost.outer_us, cost.dram_us)), ("translation", cost.tlb_us),
                      ("setup", 0. if i == base else setup_us / (regime.expected_reuse or 1)))
        prices.append(PricedLowering(candidate, cost.estimated_us, uncertainty_us, components, guards,
                                     digest_json((regime.canonical_digest(), evidence, components)), True))
    anchor = next(p for p in prices if p.representation.selected_index == base)
    viable = [p for p in prices if beats_baseline(p.estimated_us, anchor.estimated_us,
              uncertainty_us=p.uncertainty_us, kappa=kappa, min_margin_us=min_margin_us)]
    return (*sorted(viable, key=lambda p: p.estimated_us + kappa * p.uncertainty_us), anchor)


# Explicit native MFMA hint -> (BM, BN). K metadata groups are 64 elements.
_Q4_TILES = {16: (16, 16), 32: (16, 32), 64: (64, 16), 6432: (64, 32),
             6464: (64, 64), 128: (64, 128)}


def moe_group_workspace_bytes(routes: int, experts: int) -> int:
    """HIP counts, offsets, route order and four-word tile descriptors, aligned to 16 bytes."""
    if type(routes) is not int or type(experts) is not int or routes < 1 or not 1 <= experts <= 128:
        raise ValueError("invalid MoE grouping shape")
    max_tiles = min(routes, experts + 1 + routes // 16)
    arrays = sum((size + 3) & ~3 for size in (experts + 1, experts + 2, routes))
    return 4 * (arrays + 4 + 4 * max_tiles)


def enumerate_q4_launches(*, m, n, k, bindings_digest, expert_count=0, split_k_candidates=(1, 2, 4, 8),
                          max_workspace_bytes=None, weight_layout="interleaved", quant_codec="q4_g64"):
    """Inventory explicit launches. m is the total route count for MoE."""
    if min(m, n, k) < 1 or k % 64 or expert_count < 0 or quant_codec != "q4_g64":
        raise ValueError("invalid Q4 dimensions or codec")
    if weight_layout not in ("interleaved", "row_major", "packed"):
        raise ValueError("unsupported Q4 weight layout")
    launches = []
    for hint, (bm, bn) in _Q4_TILES.items():
        for grouped in ((False, True) if 1 <= expert_count <= 128 and bm == 16 else (False,)):
            for split in split_k_candidates:
                if (split not in (1, 2, 4, 8) or k % (64 * split)
                        or split > 1 and (weight_layout != "interleaved" or expert_count)):
                    continue
                workspace = 4 * m * n * split if split > 1 else 0
                if grouped:
                    workspace += moe_group_workspace_bytes(m, expert_count)
                if max_workspace_bytes is not None and workspace > max_workspace_bytes:
                    continue
                kernel = ("grouped_gemm" if grouped else "independent_routes" if expert_count else
                          "q4_g64_mfma_split" if split > 1 else "q4_g64_mfma_gemm")
                launch = Q4LaunchV1(op="GroupedMoE" if expert_count else "Linear", kernel_key=kernel,
                                    m=m, n=n, k=k, bm=bm, bn=bn, bk=64, tile_hint=hint, split_k=split,
                                    workspace_bytes=workspace, weight_layout=weight_layout,
                                    bindings_digest=bindings_digest, quant_codec=quant_codec,
                                    expert_count=expert_count, grouped=grouped)
                launch.to_dict()
                launches.append(launch)
    return tuple(launches)


@dataclass(frozen=True, slots=True)
class Q4Price:
    launch: Q4LaunchV1
    estimated_us: float
    uncertainty_us: float
    weight_reads: int
    reduction_bytes: int
    routing_us: float
    epoch: CoupledCostBreakdown


def price_q4_launch(launch: Q4LaunchV1, *, profile_or_hw=None, translation=None, histogram=None,
                    uncertainty_us=0., m_flight=16, bit_exact=False):
    launch.to_dict()
    q = launch
    if (q not in enumerate_q4_launches(m=q.m, n=q.n, k=q.k, bindings_digest=q.bindings_digest,
                                      expert_count=q.expert_count, split_k_candidates=(q.split_k,),
                                      weight_layout=q.weight_layout, quant_codec=q.quant_codec)
            or bit_exact and q.split_k > 1 or not isfinite(uncertainty_us) or uncertainty_us < 0):
        raise ValueError("illegal Q4 launch or reduction order")
    hw = _hardware(profile_or_hw)
    cores = hw.execution.cores if hw else 120
    bw = hw.memory.main_level().read_gbs if hw else 1000.
    tops = max((a.sustained_tops for a in hw.atoms if not a.is_emulated), default=1.) if hw else 120.
    issue = hw.sync.issue_us if hw else 1.
    if histogram is None:
        experts = min(q.m, q.expert_count or 1)
        rows, tail = divmod(q.m, experts)
        counts = (rows + 1,) * tail + (rows,) * (experts - tail)
    else:
        if (len(histogram) != q.expert_count or sum(histogram) != q.m
                or any(type(r) is not int or r < 0 for r in histogram)):
            raise ValueError("invalid route histogram")
        counts = tuple(r for r in histogram if r)
    independent = q.expert_count and not q.grouped
    tiles = q.m if independent else sum(ceil(r / q.bm) for r in counts)
    columns = ceil(q.n / q.bn)
    issued = q.m if independent else tiles * q.bm
    grid = tiles * columns * q.split_k
    occupancy = min(1., grid / cores)
    panel = q.n * q.k * 9 // 16  # packed nibbles plus scale and offset
    weights = panel * len(counts)
    inputs = 2 * q.m * q.k
    output = 2 * q.m * q.n
    partials = 2 * q.workspace_bytes if q.split_k > 1 else 0
    streams = (EpochStream(weights, panel * tiles, compulsory_bytes=weights),
               EpochStream(inputs, inputs * columns, compulsory_bytes=inputs),
               EpochStream(output, compulsory_bytes=output))
    if partials:
        streams += (EpochStream(q.workspace_bytes, partials, compulsory_bytes=q.workspace_bytes),)
    routing = 0.
    if q.grouped:
        # Histogram, sort, gather and scatter plus the unbalanced final wave.
        routing = (5 * issue + (4 * q.expert_count + 8 * q.m * log2(q.m + 1)
                   + 2 * (inputs + output)) / (1000 * bw))
        routing += issue * (max(counts) - q.m / len(counts)) / q.m
    compute = 2 * issued * columns * q.bn * q.k / (tops * occupancy * 1e6)
    epoch = price_coupled_epoch(hw, streams=streams, translation=translation, m_flight=m_flight,
                                outer_bytes=None if hw or translation else 32 << 20,
                                dram_gbs=bw * occupancy ** .5, outer_gbs=None if hw else 4000., compute_us=compute,
                                overlap=.8)
    # Exposed K loop and launch costs include the second reduction kernel.
    step_us = .001 * ceil(grid / cores) * (q.k // (q.bk * q.split_k))
    total = epoch.estimated_us + step_us + routing + issue * (1 + (q.split_k > 1))
    return Q4Price(q, total, uncertainty_us, tiles, partials, routing, epoch)


def select_q4_launch(launches, *, baseline=None, kappa=2., min_margin_us=0., bit_exact=True, **options):
    launches = tuple(launches)
    if baseline is None:
        baseline = next((q for q in launches if not q.grouped and q.split_k == 1
                         and q.tile_hint == (16 if q.expert_count or q.m <= 16 else 64)), None)
    if baseline is None or baseline not in launches:
        raise ValueError("missing canonical Q4 baseline")
    anchor = price_q4_launch(baseline, bit_exact=bit_exact, **options)
    best = anchor
    for q in launches:
        if (q.m, q.n, q.k, q.expert_count, q.weight_layout, q.quant_codec, q.bindings_digest) != (
                baseline.m, baseline.n, baseline.k, baseline.expert_count, baseline.weight_layout,
                baseline.quant_codec, baseline.bindings_digest):
            raise ValueError("inconsistent Q4 binding")
        if bit_exact and q.split_k != 1:
            continue
        p = price_q4_launch(q, bit_exact=bit_exact, **options)
        if (not p.epoch.cliff_guard and p.estimated_us < best.estimated_us
                and beats_baseline(p.estimated_us, anchor.estimated_us, uncertainty_us=p.uncertainty_us,
                                   kappa=kappa, min_margin_us=min_margin_us)):
            best = p
    return best.launch
