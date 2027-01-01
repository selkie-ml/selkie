"""Bounded, offline selection for a template of ordered fused regions.

Epochs index regions, not physical dispatches. Backend reconstruction and
execution-plan verification remain necessary before using a schedule.
"""
from dataclasses import dataclass, replace
from math import ceil, fsum, isfinite, prod

from ..contracts import OrderPolicy, require
from ..dsl import ObservableContract
from ..hw_knowledge import HardwareKnowledge
from ..ir import DTYPE_BYTES, ModelSpec
from ..model_sim import resolve_profile
from ..ops import OpKind as K
from ..schedule import schedule_backend
from ..target import SYNTHETIC_M5U_PROFILE, TargetProfile
from . import algebraic_exposure, fusion_cost as cost, hw_solver
from .hw_solver import (SyncEdgeQuery, SyncStrategy, SyncStrategyDecision,
                        enumerate_sync_strategies as _fallback_sync_strategies)
from .physical_pricing import FusionWorkload, physical_footprint, roundtrip_us
from .rewrite_search import MAX_NODES, MAX_PROPOSALS_PER_KEY

__all__ = ("Choice", "expose", "select_joint", "ParetoPoint", "merge_template_pareto",
           "validate_epochs")

_SPLITS = (1, 2, 4, 8, 12, 16)
_BARRIER = SyncStrategy.DEVICE_BARRIER
_CONCURRENT = SyncStrategy.NONE_CONCURRENT
_FUSED_KERNELS = frozenset((
    "mtp_input", "embed_init_hc", "routed_shared_moe", "delta_block",
    "qsa_block", "hc_inject_norm", "hc_read", "shortlist_lm_head", "lm_head_select",
    "dense_swiglu", "fanout_linear", "batched_state_commit", "read_norm_quant", "post_qkv",
    "router_topk", "merge_quant", "conv_res", "reduction_elementwise", "elementwise_chain",
))


def validate_epochs(epochs, count):
    """Require an ordered, exhaustive partition before mapping indices to launches."""
    require(type(count) is int and count > 0 and type(epochs) is tuple
            and all(type(e) is tuple and e and all(type(i) is int for i in e) for e in epochs)
            and tuple(i for e in epochs for i in e) == tuple(range(count)), "invalid region epochs")


@dataclass(frozen=True, slots=True)
class Choice:
    split: int
    sync: SyncStrategy
    epochs: tuple[tuple[int, ...], ...]
    estimated_us: float

    def __post_init__(self):
        require(type(self.split) is int and self.split in _SPLITS and type(self.sync) is SyncStrategy
                and isfinite(self.estimated_us) and self.estimated_us >= 0, "invalid joint choice")
        validate_epochs(self.epochs, sum(map(len, self.epochs)))


def expose(spec: ModelSpec, contract: ObservableContract, *, profile: TargetProfile | HardwareKnowledge
           ) -> algebraic_exposure.TemplateExposureResult:
    if isinstance(profile, HardwareKnowledge):
        profile = resolve_profile(profile)
    return algebraic_exposure.expose_algebraic_dead_work_templates(
        spec, contract, cost_profile=algebraic_exposure.cost_profile_from_target(profile))


def _strategies(profile, query):
    enumerate_sync = getattr(hw_solver, "enumerate_sync_strategies", _fallback_sync_strategies)
    decisions = tuple(enumerate_sync(profile, query))
    require(len(decisions) <= 5 and all(type(d) is SyncStrategyDecision
            and type(d.strategy) is SyncStrategy and isfinite(d.estimated_delta_us) for d in decisions),
            "invalid synchronization menu")
    by_kind = {d.strategy: d for d in decisions}
    if _BARRIER not in by_kind or by_kind[_BARRIER].estimated_delta_us != 0.:
        by_kind[_BARRIER] = SyncStrategyDecision(_BARRIER, 0., 0, "Device barrier")
    return tuple(by_kind.values())


def _traffic_us(traffic, pressure, hw):
    """One cumulative read/write charge including displacement of already hot lines."""
    main, outer = hw.memory.main_level(), hw.memory.outer_cache()
    if not traffic or not outer:
        return traffic / (1000 * main.rw_gbs)
    base = pressure.total_kv_bytes + pressure.external_cache_pressure_bytes
    cap = min(outer.full_hit_bytes, pressure.outer_cache_bytes)
    free = min(pressure.headroom_bytes, max(0, cap - base))
    hit = min(traffic, free)
    tail = (min(traffic - hit, max(0, outer.partial_hit_tail_bytes - max(outer.full_hit_bytes, base)))
            if outer.tail_gbs else 0)
    spill = traffic - hit - tail
    displaced = min(spill, base)
    refill = max(0., 1 / main.read_gbs - 1 / outer.read_gbs)
    writeback = max(0., 1 / main.write_gbs - 1 / outer.write_gbs)
    return (hit / outer.rw_gbs + (tail / outer.tail_gbs if tail else 0.)
            + spill / main.rw_gbs + displaced * (refill + .5 * writeback)) / 1000


@dataclass(frozen=True, slots=True)
class ParetoPoint:
    """Per-visit body time excluding partials and one-way partial storage."""
    estimated_us: float
    partial_bytes: int = 0
    choices: tuple[Choice, ...] = ()

    def __post_init__(self):
        require(isfinite(self.estimated_us) and self.estimated_us >= 0
                and type(self.partial_bytes) is int and self.partial_bytes >= 0,
                "invalid template cost")


def _front(points, limit):
    frontier = []
    for point in sorted(points, key=lambda x: (x.partial_bytes, x.estimated_us)):
        if not frontier or point.estimated_us < frontier[-1].estimated_us:
            frontier.append(point)
    if len(frontier) <= limit:
        return frontier
    if limit == 1:
        return [frontier[-1]]
    return [frontier[i * (len(frontier) - 1) // (limit - 1)] for i in range(limit)]


def merge_template_pareto(curves, multiplicities, *, pressure=None, max_points=64,
                          profile=SYNTHETIC_M5U_PROFILE):
    """Merge up to four visit families. Charge global eviction once after summing visits."""
    require(0 < len(curves) == len(multiplicities) <= 4
            and type(max_points) is int and 1 <= max_points <= 64, "invalid Pareto bounds")
    front = [ParetoPoint(0.)]
    for curve, visits in zip(curves, multiplicities):
        require(type(visits) is int and visits > 0 and 0 < len(curve) <= MAX_PROPOSALS_PER_KEY,
                "invalid visit menu")
        local = _front(curve, 64)
        front = _front((ParetoPoint(a.estimated_us + visits * b.estimated_us,
                                    a.partial_bytes + visits * b.partial_bytes, a.choices + b.choices)
                        for a in front for b in local), 64)
    if pressure is not None:
        hw = profile.knowledge
        front = [replace(x, estimated_us=x.estimated_us + _traffic_us(2 * x.partial_bytes, pressure, hw))
                 for x in front]
    return tuple(_front(front, max_points))


@dataclass(frozen=True, slots=True)
class _Stage:
    fp: cost.KernelFootprint
    body: float
    reads: frozenset
    writes: frozenset
    extent: int = 1
    partial: int = 0
    limit: int = 1
    chain: bool = False
    overlap: bool = True
    partial_traffic: int = 0

    @property
    def bandwidth(self):
        return ((self.fp.dram_read_bytes + self.fp.dram_write_bytes + self.partial_traffic)
                / (1000 * max(self.body, 1e-12)))


def _stage(region, p, pressure, row_bytes, workload=None):
    """An explicit footprint overrides inferred tile resources and issued work."""
    attrs = dict(region.attrs)
    ops = region.ops
    require(ops and all(isinstance(o.op, K) for o in ops)
            and (region.pattern in _FUSED_KERNELS or
                 len(ops) == 1 and region.pattern == "op:" + ops[0].op.value)
            and attrs.get("supported", True) is True, "unsupported kernel")
    require(attrs.get("ownership_compatible", True) is True, "incompatible ownership")
    require(isinstance(region.order, OrderPolicy), "invalid region order")
    produced = {t.name for op in ops for t in op.outputs}
    inputs = {x for op in ops for x in op.inputs if x not in produced}
    require(inputs.issubset(region.inputs) and all(t.name in produced for t in region.outputs)
            and all(set(op.state_reads).issubset(region.state_reads)
                    and set(op.state_writes).issubset(region.state_writes) for op in ops),
            "missing region ports or effects")
    reads = frozenset((*region.inputs, *region.weights, *region.state_reads))
    writes = frozenset((*(t.name for t in region.outputs), *region.state_writes))
    inputs = sum(row_bytes.get(x, 0) for x in region.inputs)
    if workload is not None:
        fp, = physical_footprint(region, workload, None, p, input_row_bytes=inputs).kernels
    else:
        size = sum(row_bytes[t.name] for t in region.outputs)
        columns = sum(sum(dict(o.attrs)["segments"]) for o in ops if o.op is K.Linear)
        grid = max(1, ceil(columns / 128))
        flops = 4 * sum(prod(t.shape[2:]) for o in ops for t in o.outputs)
        weight_bytes, weight_flops = region.weight_cost
        threads = min(4 * p.wave_size, p.max_threads_per_group)
        dtype = next((o.outputs[0].dtype for o in ops if o.op is K.Linear), "bf16")
        fp = cost.KernelFootprint(grid, threads, 0, (32 if columns else 16) if p.regs_per_core else 0,
                                  inputs + weight_bytes, size, 0, flops + weight_flops, bool(columns),
                                  name=region.fused_id, math_dtype=dtype)
    extent, partial = 1, 0
    if len(ops) == 1 and ops[0].op is K.GQAAttention:
        a = dict(ops[0].attrs)
        grid, dim, kv = a["H"] * (workload.rows if workload else 1), a["HD"], a["KV"]
        # Use the average resident KV span only as a cost estimate.
        per_row = 4 * dim * kv
        rows = max(1, pressure.total_kv_bytes // max(1, pressure.attention_layers) // per_row)
        if workload and workload.context:
            rows = workload.context
        extent = a["window"] or rows
        span = min(rows, extent)
        fp = replace(fp, grid_tgs=grid, flops=fp.flops + 4 * dim * grid * span,
                     dram_read_bytes=fp.dram_read_bytes + per_row * span * (workload.batch if workload else 1))
        partial = 4 * (dim + 2) * grid
    fp = attrs.get("footprint", fp)
    base = attrs.get("base_footprint", fp)
    overrides = {k: attrs[k] for k in ("tg_mem_bytes", "regs_per_thread", "tmem_cols",
                                       "threads_per_tg", "grid_tgs") if k in attrs}
    if overrides:
        fp = replace(fp, **overrides)
    require(type(base) is cost.KernelFootprint and type(fp) is cost.KernelFootprint
            and min(fp.tg_mem_bytes, fp.tmem_cols, fp.regs_per_thread, fp.flops,
                    fp.dram_read_bytes, fp.dram_write_bytes, fp.l2_bytes) >= 0
            and fp.tmem_cols <= p.tmem_cols, "invalid kernel footprint")
    cliff = cost.check_residency_cliff(base, fp, p)
    require(cliff.base_occ.feasible and not cliff.crossed_cliff, "residency: " + cliff.reason)
    body = cost.estimate_kernel_body_us(fp, p)
    require(isfinite(body), "infeasible launch")
    extent = attrs.get("split_extent", extent)
    partial = attrs.get("partial_bytes_per_split", partial)
    limit = attrs.get("max_split", 16)
    require(all(type(n) is int and n > 0 for n in (extent, limit))
            and type(partial) is int and partial >= 0, "invalid split geometry")
    if (region.order is OrderPolicy.EXACT or any(o.order is OrderPolicy.EXACT for o in ops)
            or not partial or region.state_writes or len(ops) != 1
            or ops[0].op not in (K.GQAAttention, K.Linear)):
        limit = 1
    return _Stage(fp, body, reads, writes, extent, partial, limit,
                  attrs.get("can_fuse_sram_chain", False) is True,
                  not region.commit_bindings and attrs.get("allow_overlap", True) is True)


def _overlap(stages, profile, p, hot):
    """Pack consecutive independent stages. Never move work across a dependency."""
    groups, delta = [], 0.
    cap = profile.knowledge.sync.bw_concurrency_cap * p.dram_rw_gbs
    start = 0
    while start < len(stages):
        first = stages[start]
        reads, writes = set(first.reads), set(first.writes)
        end = start + 1
        fps = [first.fp]
        bw = first.bandwidth
        while first.overlap and end < len(stages):
            other = stages[end]
            if (not other.overlap or writes.intersection(other.reads | other.writes)
                    or reads.intersection(other.writes)):
                break
            trial = [*fps, other.fp]
            if (bw + other.bandwidth > cap or sum(x.tg_mem_bytes for x in trial) > p.tg_mem_bytes
                    or sum(x.tmem_cols for x in trial) > p.tmem_cols
                    or sum(ceil(x.threads_per_tg / p.wave_size) * p.wave_size * x.regs_per_thread
                           for x in trial) > p.regs_per_core
                    or sum(x.threads_per_tg for x in trial) > p.max_threads_per_core):
                break
            fps = trial
            bw += other.bandwidth
            reads.update(other.reads)
            writes.update(other.writes)
            end += 1
        if len(fps) > 1:
            q = SyncEdgeQuery(has_raw_or_waw=False, combined_bw_gbs=bw,
                              barriers_saved=len(fps) - 1)
            decision = next((d for d in _strategies(profile, q) if d.strategy is _CONCURRENT), None)
            if decision is None:
                end = start + 1
            else:
                delta += decision.estimated_delta_us + cost.delta_coschedule_us(fps, p, base_hot_bytes=hot)
        groups.append(tuple(range(start, end)))
        start = end
    return tuple(groups), delta


def _edge(stages, index, split, p):
    stage = stages[index]
    grid = stage.fp.grid_tgs
    if split > 1:
        return SyncEdgeQuery(producer_grid=grid * split, consumer_grid=grid, fan_in=split,
                             n_winners=grid, coherent_bytes_per_tg=ceil(stage.partial / grid),
                             can_fuse_ltw=True)
    if index + 1 == len(stages):
        return None
    other = stages[index + 1]
    raw = bool(stage.writes & other.reads)
    waw = bool(stage.writes & other.writes)
    war = bool(stage.reads & other.writes)
    if not (raw or waw or war):
        return None
    local = raw and not (war or waw) and other.chain and grid == other.fp.grid_tgs
    if local:
        chained = replace(stage.fp, tg_mem_bytes=stage.fp.tg_mem_bytes + other.fp.tg_mem_bytes,
                          regs_per_thread=max(stage.fp.regs_per_thread, other.fp.regs_per_thread),
                          tmem_cols=stage.fp.tmem_cols + other.fp.tmem_cols)
        local = (stage.fp.threads_per_tg == other.fp.threads_per_tg and
                 not cost.check_residency_cliff(stage.fp, chained, p).crossed_cliff)
    return SyncEdgeQuery(has_raw_or_waw=raw or waw, has_war=war, producer_grid=grid,
                         consumer_grid=other.fp.grid_tgs, consumer_sram_bytes=other.fp.tg_mem_bytes,
                         consumer_weight_bytes=other.fp.dram_read_bytes,
                         can_fuse_sram_chain=local)


def select_joint(regions: tuple, profile: TargetProfile | HardwareKnowledge, pressure, *,
                 cost_profile: cost.FusionCostProfile | None = None,
                 workload: FusionWorkload | None = None, quality_plan=None) -> Choice | None:
    """Choose a shared split factor for eligible regions and a sync for their reduction.

    Unsplit templates consider the first dependent edge. Other ordered boundaries
    retain their drains. Independent runs may occupy a single concurrent epoch.
    """
    if quality_plan is not None:
        from .quality_plan import validate_quality_plan
        validate_quality_plan(quality_plan)
        extra_us = quality_plan.cost.total_extra_us
    if not regions:
        return None
    require(len(regions) <= MAX_NODES, "too many regions in template")
    if isinstance(profile, HardwareKnowledge):
        profile = resolve_profile(profile)
    p = cost_profile or cost.load_fusion_cost_profile(profile)
    hw = profile.knowledge
    rows, members, names = {}, set(), set()
    readers, writers = {}, {}
    for r in regions:
        require(r.fused_id not in names and len(r.ops) == len(r.member_indices)
                and r.member_indices and all(type(i) is int and i >= 0 for i in r.member_indices)
                and tuple(sorted(set(r.member_indices))) == r.member_indices
                and members.isdisjoint(r.member_indices), "incompatible region ownership")
        members.update(r.member_indices)
        names.add(r.fused_id)
        first, last = r.member_indices[0], r.member_indices[-1]
        require(all(writers.get(slot, -1) < first for slot in (*r.state_reads, *r.state_writes))
                and all(readers.get(slot, -1) < first for slot in r.state_writes),
                "reordered state effect")
        for slot in r.state_reads:
            readers[slot] = max(last, readers.get(slot, -1))
        for slot in r.state_writes:
            writers[slot] = last
        for t in r.outputs:
            require(t.name not in rows and t.dtype in DTYPE_BYTES, "invalid or duplicate SSA owner")
            rows[t.name] = prod(t.shape[2:]) * DTYPE_BYTES[t.dtype]
    unseen = set(rows)
    for r in regions:
        require(unseen.isdisjoint(r.inputs), "unordered SSA input")
        unseen.difference_update(t.name for t in r.outputs)
    stages = tuple(_stage(r, p, pressure, rows, workload) for r in regions)
    sequential = tuple((i,) for i in range(len(stages)))
    eligible = [i for i, s in enumerate(stages) if s.limit > 1 and s.extent > 1]
    # CUDA Flash partitions [s*L/S, (s+1)*L/S). Other launch ABIs
    # and linear split-K still require equal partitions.
    uneven = {i for i in eligible if regions[i].ops[0].op is K.GQAAttention
              and schedule_backend(profile) == "cuda_cute"}
    layers = max(1, pressure.attention_layers)
    hot = max(0, p.l2_bytes - pressure.headroom_bytes)
    if workload:
        hot = pressure.total_kv_bytes + (workload.external_pressure_bytes or pressure.external_cache_pressure_bytes)
    # A split reduction is priced as an explicit launch and drain. Pass zero
    # partials to split_cost_us because cumulative traffic is priced below.
    drains = sum(p.raw_barrier_us if a.writes & (b.reads | b.writes) else p.war_barrier_us
                 for a, b in zip(stages, stages[1:]))
    baseline = fsum(s.body + p.issue_us for s in stages) + drains
    best = None
    for split in _SPLITS:
        if split > 1 and (not eligible or any(
                split > min(stages[i].limit, stages[i].extent)
                or (i not in uneven and stages[i].extent % split) for i in eligible)):
            continue
        trial, total, partials = list(stages), baseline, 0
        traffic_us = 0.
        if split > 1:
            for i in eligible:
                s = stages[i]
                fp = replace(s.fp, grid_tgs=s.fp.grid_tgs * split)
                occ = cost.compute_occupancy(fp, p)
                require(occ.feasible, "infeasible split launch")
                ideal = s.body * cost.compute_occupancy(s.fp, p).occupancy_fraction
                body = cost.split_cost_us(ideal, fp.grid_tgs, 0, 0., p, waves_per_tg=occ.waves_per_tg)
                body = max(body, cost.estimate_kernel_body_us(fp, p))
                if s.extent % split:
                    body *= (ceil(s.extent / split) * split) / s.extent
                trial[i] = replace(s, fp=fp, body=body, partial_traffic=2 * split * s.partial)
                partials += split * s.partial
                reduction = split * s.partial / (4e6 * max(p.vector_tflops, 1e-9))
                total += body - s.body + p.issue_us + p.raw_barrier_us + reduction
            traffic_us = (roundtrip_us(layers * partials, p, pressure_bytes=hot) if workload else
                          _traffic_us(2 * layers * partials, pressure, hw)) / layers
            total += traffic_us
        menus = [{_BARRIER: 0.}]
        if split > 1:
            queries = [_edge(stages, i, split, p) for i in eligible]
        else:
            queries = [q for i in range(len(stages)) if (q := _edge(stages, i, split, p))][:1]
        if queries:
            menus = [{d.strategy: d.estimated_delta_us for d in _strategies(profile, q)}
                     for q in queries]
        arrangements = [(sequential, 0.)]
        if p.has_intra_encoder_concurrency and len(trial) > 1:
            overlap, delta = _overlap(trial, profile, p, hot + partials)
            if overlap != sequential:
                arrangements.append((overlap, delta))
        for epochs, correction in arrangements:
            for strategy in (_BARRIER, SyncStrategy.SINGLE_TG_SRAM_CHAIN,
                             SyncStrategy.LTW_CONTINUATION, SyncStrategy.PDL_OVERLAP):
                if any(strategy not in menu for menu in menus):
                    continue
                if epochs != sequential and split == 1 and strategy is not _BARRIER:
                    continue  # A fused boundary cannot also participate in an independent group.
                price = total + correction + sum(menu[strategy] for menu in menus)
                if strategy is SyncStrategy.LTW_CONTINUATION:
                    # The winner's coherent reads are the same reads already
                    # included in the round trip. Only excess latency serializes.
                    coherent = fsum(ceil(q.n_winners / p.n_cores) * q.fan_in * q.coherent_bytes_per_tg
                                    for q in queries) / (1000 * hw.memory.coherent_1tg_gbs)
                    price -= min(coherent, traffic_us / 2)
                if isfinite(price) and price >= 0 and (best is None or price < best.estimated_us):
                    sync = _CONCURRENT if epochs != sequential and split == 1 else strategy
                    best = Choice(split, sync, epochs, price)
    if best is not None and quality_plan is not None:
        # Epilogues run once outside the split and synchronization search.
        return replace(best, estimated_us=best.estimated_us + extra_us)
    return best
