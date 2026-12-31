"""Search whole training steps over legal chip meshes and activation policies."""
from dataclasses import replace
from functools import lru_cache
from math import gcd, isqrt, prod

from ..autodiff import InterconnectSpec, ShardingPlan, TrainingGraph
from ..contracts import require
from ..hw_knowledge import HardwareKnowledge
from ..ops import OpKind
from ..train_sim import TrainingSimReport, _Ref, _graph, _placement, _profile, _simulate_graph, _storage


def default_interconnect(profile, chips=None, mesh=None) -> InterconnectSpec:
    """Use measured links when available, otherwise project a fabric.

    The fallback assumes a domain stripes one main-memory line across
    peers, one vector per peer. Crossing a domain also traverses the host
    link when measured. Supply InterconnectSpec to replace these estimates.
    """
    hw = profile if isinstance(profile, HardwareKnowledge) else _profile(profile).knowledge
    require(chips is None or type(chips) is int and chips > 0, "expected a positive chip count")
    if mesh is None:
        mesh = hw.mesh if chips is None or chips == prod(hw.mesh) else (chips,)
    mesh = tuple(mesh)
    require(mesh and all(type(n) is int and n > 0 for n in mesh)
            and chips in (None, prod(mesh)), "invalid interconnect mesh or chip count")
    chips = prod(mesh)
    memory, sync = hw.memory, hw.sync
    peers = max(1, memory.cache_line_bytes * 8 // memory.vec_load_bits)
    bandwidth = hw.ici_bw_gbs or memory.main_level().rw_gbs / peers
    latency = hw.ici_latency_us
    if latency is None:
        latency = sync.issue_us + sync.event_us
    host = memory.host_level()
    domain = prod(hw.mesh) if prod(hw.mesh) > 1 else peers
    return InterconnectSpec(
        chips=chips, mesh=mesh, intra_bw_gbs=bandwidth, intra_latency_us=latency,
        inter_bw_gbs=min(bandwidth, host.rw_gbs) if host else bandwidth / peers,
        inter_latency_us=latency + (host.latency_us if host else sync.graph_launch_us),
        intra_domain_size=min(chips, domain), topology="mesh" if len(mesh) > 1 else "ring",
        overlap_eff=sync.bw_concurrency_cap)


@lru_cache(maxsize=128)
def _divisors(n):
    small = [i for i in range(1, isqrt(n) + 1) if n % i == 0]
    return tuple(small + [n // i for i in reversed(small) if i * i != n])


# Every candidate for one microbatch reuses the same immutable graph.
# Hashing a whole training tape for each lookup would cost O(layers).
_last_limits = (None, None)


def _limits(graph):
    global _last_limits
    previous, limits = _last_limits
    if previous is not graph:
        heads = gcd(*(v for op in graph.forward_ops for k, v in op.attrs
                      if k in ("H", "KV", "index_heads", "H_k", "H_v")))
        # Muon reduces a short Gram over TP shards of the long axis.
        tensor = gcd(heads or 1, *(max(rows, cols) for g in graph.optimizer_groups
                                    if g.bucket == "muon_2d" for _, rows, cols in g.pe6_blocks))
        experts = gcd(*(dict(op.attrs)["E"] for op in graph.forward_ops
                        if op.op is OpKind.GroupedMoE))
        # Repeated visits to one shared pack execute on its owning stage.
        stages = len({v.shared_pack_id for v in graph.spec.visits})
        limits = (tensor, experts or 1, stages or 1)
        _last_limits = graph, limits
    return limits


def valid(graph: TrainingGraph, plan: ShardingPlan) -> bool:
    """Check an externally supplied plan against the global microbatch."""
    tensor, experts, stages = _limits(graph)
    axes = (plan.dp, plan.fsdp, plan.tp, plan.ep, plan.pp, plan.cp)
    return (all(type(i) is int and i > 0 for i in axes)
            and graph.batch_size % (plan.dp * plan.fsdp * plan.ep) == 0
            and graph.seq_len % plan.cp == tensor % plan.tp == experts % plan.ep == 0
            and plan.pp <= stages and type(plan.zero_stage) is int
            and plan.zero_stage in ((1, 2, 3) if plan.fsdp > 1 else (0,))
            and plan.pe6_sharding_mode in ("expert_and_whole_matrix", "gram_allreduce"))


def _layouts(graph, chips):
    tensor, experts, stages = _limits(graph)
    for data in _divisors(gcd(chips, graph.batch_size)):
        model = chips // data
        for tp in _divisors(gcd(model, tensor)):
            for cp in _divisors(gcd(model // tp, graph.seq_len)):
                pp = model // (tp * cp)
                if pp > stages:
                    continue
                for ep in _divisors(gcd(data, experts)):
                    for fsdp in _divisors(data // ep):
                        yield data // (ep * fsdp), fsdp, tp, ep, pp, cp


def enumerate_sharding_candidates(graph: TrainingGraph, chips, *,
                                  allow_offload=True) -> tuple[ShardingPlan, ...]:
    """Factor only the remaining chips at each axis. EP also partitions data."""
    require(type(chips) is int and chips > 0, "expected a positive chip count")
    has_muon = any(g.bucket == "muon_2d" for g in graph.optimizer_groups)
    offloads = (False, True) if allow_offload and graph.opt.ema_poles else (False,)
    plans = []
    for dp, fsdp, tp, ep, pp, cp in _layouts(graph, chips):
        # TP splits Muon columns. Its Gram reductions are charged in L2.
        mode = "gram_allreduce" if tp > 1 and has_muon else "expert_and_whole_matrix"
        for stage in ((1, 2, 3) if fsdp > 1 else (0,)):
            for offload in offloads:
                plans.append(ShardingPlan(dp, fsdp, tp, ep, pp, cp, stage,
                                          offload, pe6_sharding_mode=mode))
    return tuple(plans)


def _persistent_floor(graph, plan):
    """Use the simulator's rank-local storage, excluding gradients and workspaces."""
    placement = _placement(_Ref(graph), plan.ep, plan.fsdp, plan.pp)
    return sum(_storage(graph, placement, plan.tp, plan.fsdp, plan.zero_stage,
                        plan.offload_ema_to_host)[:4])


def _search(graphs, profile, interconnect, policies, allow_offload, top_k):
    require(type(top_k) is int and top_k > 0, "expected positive top_k")
    allow_offload = allow_offload and not profile.knowledge.memory.unified_host_memory
    frontier = []
    for graph, cfg in graphs:
        configs = [replace(cfg, remat_policy=p) for p in dict.fromkeys(policies)]
        budget = int(profile.ram_bytes * cfg.hbm_headroom_frac)
        plans = enumerate_sharding_candidates(graph, interconnect.chips, allow_offload=allow_offload)
        for plan in plans:
            if _persistent_floor(graph, plan) >= budget:
                continue
            for config in configs:
                # L2 computes the available activation budget for this plan
                # before invoking the registered rematerialization solver.
                row = _simulate_graph(graph, profile, config, sharding=plan, interconnect=interconnect)
                if not row.fits_mem or any(r.step_ms <= row.step_ms and r.peak_mem_bytes <= row.peak_mem_bytes
                                           for r in frontier):
                    continue
                frontier = [r for r in frontier
                            if r.step_ms < row.step_ms or r.peak_mem_bytes < row.peak_mem_bytes]
                frontier.append(row)
    # Delay truncation since a later plan can dominate multiple earlier ones.
    return tuple(sorted(frontier, key=lambda r: r.step_ms)[:top_k])


def solve_sharding(graph, profile, cfg, interconnect, *, top_k=5,
                   remat_policy="auto") -> tuple[TrainingSimReport, ...]:
    """Find the fastest memory-feasible frontier at a fixed microbatch count."""
    profile = _profile(profile)
    if graph.batch_size == cfg.batch_size and cfg.micro_batches > 1:
        graph = _graph(graph.spec, cfg)
    require(graph.batch_size * cfg.micro_batches == cfg.batch_size and graph.seq_len == cfg.seq_len,
            "training graph dimensions disagree with the configured microbatch")
    return _search(((graph, cfg),), profile, interconnect, (remat_policy,), True, top_k)


def auto_tune_training(spec, target, cfg, *, chips=None, interconnect=None,
                       remat_policies=("none", "selective_moe", "selective_attn", "loop_boundary", "auto"),
                       allow_offload=True, top_k=5) -> tuple[TrainingSimReport, ...]:
    """Explore every integral microbatch count and return a single global frontier."""
    profile = _profile(target)
    if interconnect is None:
        interconnect = default_interconnect(profile, chips)
    require(chips is None or type(chips) is int and chips == interconnect.chips,
            "interconnect chip count mismatch")
    configs = (replace(cfg, micro_batches=count) for count in _divisors(cfg.batch_size))
    graphs = ((_graph(spec, config), config) for config in configs)
    return _search(graphs, profile, interconnect, tuple(remat_policies), allow_offload, top_k)
