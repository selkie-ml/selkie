"""Search whole training steps over legal chip meshes and activation policies."""
from dataclasses import dataclass, replace
from functools import lru_cache
from math import gcd, isqrt, prod

from ..autodiff import InterconnectSpec, ShardingPlan, TrainingGraph, verify_training_graph
from ..contracts import require
from ..hw_knowledge import HardwareKnowledge
from ..ops import OpKind
from ..train_sim import (TrainingSimReport, _Ref, _graph, _layout, _placement, _profile,
                         _simulate_graph, _storage)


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


@lru_cache(16)
def _parameter_limits(ref):
    """CUDA owns whole expert pairs even under AdamW. JAX uses optimizer buckets."""
    graph = ref.graph
    shapes = {w.name: w.shape for w in graph.canonical_weights}
    cuda = gcd(*(shapes[t.canonical_weight][0] for op in graph.backward_ops
                 if op.op is OpKind.GroupedMoE for t in op.grad_weights[:2]))
    banks = gcd(*(shapes[w][0] for g in graph.optimizer_groups
                  if g.bucket == "split256_banks" for w in g.weights))
    long = gcd(*(max(shapes[w][:2]) for g in graph.optimizer_groups
                 if g.bucket == "muon_2d" for w in g.weights))
    return cuda, banks, long


@lru_cache(16)
def _graph_rejection(ref, backend):
    """Both emitters require a verified tape. Check static constraints once per graph."""
    graph = ref.graph
    try:
        verify_training_graph(graph)
    except ValueError as exc:
        return str(exc)
    if backend == "cuda_cute":
        # CuTe descriptors use positive int32 extents, including the flattened CE grid.
        ce = (graph.batch_size * graph.seq_len, graph.spec.vocab, graph.spec.d_model)
        shapes = [o.outputs[0].shape or ce for o in graph.forward_ops]
        shapes.extend(w.shape for w in graph.canonical_weights)
        if any(not shape or any(not 0 < n < 2**31 for n in shape) for shape in shapes):
            return "expected positive int32 dimensions"
        return None
    if backend != "tpu_pallas":
        return None
    available = {"tokens", "labels", "position", "ancestors", "active_M", "features"}
    shapes = {}
    for op in graph.forward_ops:
        attrs = dict(op.attrs)
        if not available.issuperset(op.inputs):
            return f"unsupported JAX training input for {op.op.value}"
        if "features" in op.inputs and op.op is not OpKind.RMSNorm:
            return "unsupported external feature consumer"
        if op.op is OpKind.RecurrentCell and attrs["kind"] != "gru":
            return "JAX recurrent training requires GRU"
        if op.op is OpKind.GatedLowRankMix and attrs["act"] not in ("sigmoid", "silu", "tanh", "signed_sqrt"):
            return "unsupported JAX GatedLowRankMix activation"
        if op.op is OpKind.RowReduce:
            if attrs["monoid"] != "dot":
                return "unsupported JAX RowReduce monoid"
            row = shapes.get(op.inputs[0])
            shape = op.outputs[0].shape
            if not row or row != shapes.get(op.inputs[1]):
                return "RowReduce dot requires matching feature rows"
            if shape != row[:-1] and (shape[:-1] != row[:-1] or row[-1] % shape[-1]):
                return "invalid RowReduce dot grouping"
        shapes.update((t.name, t.shape) for t in op.outputs)
        available.update(t.name for t in op.outputs)
    return None


@dataclass(frozen=True, slots=True)
class TrainingBackendCapabilities:
    backend: str
    arches: tuple[str, ...]
    allowed_axes: frozenset[str]
    fsdp_zero_stages: frozenset[int]
    require_hoisted_fsdp: bool
    allow_ema_offload: bool
    pe6_modes: frozenset[str]
    require_param_divisibility: bool

    def rejection(self, graph, plan: ShardingPlan) -> str | None:
        """Test a verified training tape and mesh, including implicit layout defaults."""
        if type(plan.fsdp) is not int or type(plan.tp) is not int or type(plan.zero_stage) is not int:
            return "invalid training mesh"
        p = _layout(graph, plan)
        if not valid(graph, p):
            return "invalid training mesh"
        for axis in ("dp", "fsdp", "tp", "ep", "pp", "cp"):
            if axis not in self.allowed_axes and getattr(p, axis) != 1:
                return f"{self.backend} does not support {axis}"
        if p.fsdp > 1:
            if p.zero_stage not in self.fsdp_zero_stages:
                return "unsupported FSDP ZeRO stage"
            if self.require_hoisted_fsdp and not p.hoist_loop_fsdp:
                return "FSDP requires hoisted gathers"
        if p.offload_ema_to_host and not self.allow_ema_offload:
            return "unsupported EMA host offload"
        if p.pe6_sharding_mode not in self.pe6_modes:
            return "unsupported PE6 sharding mode"
        if self.require_param_divisibility:
            experts, banks, long = _parameter_limits(_Ref(graph))
            if self.backend == "cuda_cute" and experts % (p.ep * p.fsdp):
                return "EP and FSDP must divide each bank into whole experts"
            if self.backend == "tpu_pallas":
                if banks % p.ep:
                    return "expert count must be divisible by ep"
                if p.pe6_sharding_mode == "gram_allreduce" and long % p.tp:
                    return "PE6 long axis must be divisible by tp"
        return _graph_rejection(_Ref(graph), self.backend)


# BF16 on pre-Hopper CUDA uses pdl=False. PDL is a launch option, not a mesh axis.
_CUDA = TrainingBackendCapabilities(
    "cuda_cute", ("sm80", "sm89", "sm90", "sm100", "sm103"), frozenset(("dp", "fsdp", "ep")),
    frozenset((3,)), False, False, frozenset(("expert_and_whole_matrix",)), True)
_TPU = TrainingBackendCapabilities(
    "tpu_pallas", ("v5e", "v6e"), frozenset(("dp", "fsdp", "ep", "tp", "cp")),
    frozenset((3,)), True, False, frozenset(("expert_and_whole_matrix", "gram_allreduce")), True)


def capabilities_for_target(profile_or_target) -> TrainingBackendCapabilities:
    profile = _profile(profile_or_target)
    arch = profile.schedule_arch or profile.key.arch
    for caps in (_CUDA, _TPU):
        if arch in caps.arches:
            return caps
    raise ValueError(f"unsupported executable training target {arch!r}")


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


def _select(rows, top_k, selection):
    """Sweep in time order. Each new memory minimum starts a frontier point."""
    remaining = sorted(rows, key=lambda r: (r.step_ms, r.peak_mem_bytes))
    result, seen = [], set()
    while remaining:
        dominated = []
        last = None
        for row in remaining:
            point = row.step_ms, row.peak_mem_bytes
            if last and point[1] >= last[1] and point != last:
                dominated.append(row)
                continue
            # Even a second policy for the same mesh can dominate later rows.
            key = row.remat_plan.sharding
            if (key not in seen if selection == "ranked" else point != last):
                result.append(row)
                seen.add(key)
                if len(result) == top_k:
                    return tuple(result)
            last = point
        if selection == "frontier":
            break
        remaining = dominated
    return tuple(result)


def _search(graphs, profile, interconnect, policies, allow_offload, top_k, mode, capabilities, selection):
    require(type(top_k) is int and top_k > 0, "expected positive top_k")
    require(mode in ("emittable", "executable", "simulation_only"), "invalid training search mode")
    require(selection in ("frontier", "ranked"), "invalid training selection")
    constrained = mode != "simulation_only"
    if capabilities is None:
        try:
            capabilities = capabilities_for_target(profile)
        except ValueError:
            if constrained:
                raise
    elif isinstance(capabilities, TrainingBackendCapabilities):
        require((profile.schedule_arch or profile.key.arch) in capabilities.arches,
                "training capabilities do not match target")
    allow_offload = allow_offload and not profile.knowledge.memory.unified_host_memory
    rows = []
    for graph, cfg in graphs:
        configs = [replace(cfg, remat_policy=p) for p in dict.fromkeys(policies)]
        budget = int(profile.ram_bytes * cfg.hbm_headroom_frac)
        plans = enumerate_sharding_candidates(graph, interconnect.chips, allow_offload=allow_offload)
        for plan in plans:
            plan = _layout(graph, plan)
            if not valid(graph, plan):
                continue
            executable = capabilities is not None and capabilities.rejection(graph, plan) is None
            if constrained and not executable:
                continue
            if _persistent_floor(graph, plan) >= budget:
                continue
            for config in configs:
                # L2 computes the available activation budget for this plan
                # before invoking the registered rematerialization solver.
                row = _simulate_graph(graph, profile, config, sharding=plan, interconnect=interconnect)
                if row.fits_mem:
                    rows.append(replace(row, executable_on_target=executable))
    return _select(rows, top_k, selection)


def solve_sharding(graph, profile, cfg, interconnect, *, top_k=5,
                   remat_policy="auto", mode="executable", capabilities=None,
                   selection="frontier") -> tuple[TrainingSimReport, ...]:
    """Find a feasible frontier at a fixed microbatch count.

    "executable" and "emittable" enforce target constraints. "simulation_only"
    retains research meshes. "ranked" fills top_k from successive Pareto fronts.
    """
    profile = _profile(profile)
    if graph.batch_size == cfg.batch_size and cfg.micro_batches > 1:
        graph = _graph(graph.spec, cfg)
    require(graph.batch_size * cfg.micro_batches == cfg.batch_size and graph.seq_len == cfg.seq_len,
            "training graph dimensions disagree with the configured microbatch")
    return _search(((graph, cfg),), profile, interconnect, (remat_policy,), True, top_k,
                   mode, capabilities, selection)


def auto_tune_training(spec, target, cfg, *, chips=None, interconnect=None,
                       remat_policies=("none", "selective_moe", "selective_attn", "loop_boundary", "auto"),
                       allow_offload=True, top_k=5, mode="executable", capabilities=None,
                       selection="frontier") -> tuple[TrainingSimReport, ...]:
    """Explore integral microbatch counts using the same search modes as solve_sharding."""
    profile = _profile(target)
    if interconnect is None:
        interconnect = default_interconnect(profile, chips)
    require(chips is None or type(chips) is int and chips == interconnect.chips,
            "interconnect chip count mismatch")
    configs = (replace(cfg, micro_batches=count) for count in _divisors(cfg.batch_size))
    graphs = ((_graph(spec, config), config) for config in configs)
    return _search(graphs, profile, interconnect, tuple(remat_policies), allow_offload, top_k,
                   mode, capabilities, selection)
