"""Offline training estimates. FLOPs are global, time and memory are per rank."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from functools import lru_cache
from hashlib import sha256
from math import ceil, fsum, isfinite, prod, sqrt, tanh
from pathlib import Path
from types import MappingProxyType

from .autodiff import (InterconnectSpec, LossSpec, OptimizerSpec, RematPlan, ShardingPlan,
                       TrainingGraph, TrainingOp, _matmul_flops, _replay_op_ids, build_training_graph,
                       moe_recompute_pair_default)
from .dsl import _tensor_bytes
from .hw_knowledge import harmonic_cache_hit_rate
from .model_sim import _geometry_hw, dtype_pair_tops, resolve_profile
from .ops import OpKind
from .sim import _resolve_physical_profile
from .target import CalibrationCoeffs, PhysicalCalibrationOverlay, SkuFingerprint


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    batch_size: int = 1
    seq_len: int = 2048
    micro_batches: int = 1
    loss: LossSpec = LossSpec()
    opt: OptimizerSpec = OptimizerSpec()
    remat_policy: str = "none"
    hbm_headroom_frac: float = .92
    moe_imbalance: float = .15
    full_causal_attn: bool = False

    def __post_init__(self):
        if (any(type(n) is not int or n < 1 for n in (self.batch_size, self.seq_len, self.micro_batches))
                or self.batch_size % self.micro_batches):
            raise ValueError("positive dimensions and evenly divisible microbatches required")
        if not 0 < self.hbm_headroom_frac <= 1 or not isfinite(self.moe_imbalance) or self.moe_imbalance < 0:
            raise ValueError("invalid memory headroom or load imbalance")


@dataclass(frozen=True, slots=True)
class TrainingSimReport:
    model: str
    sku: str
    chips: int
    batch_size: int
    seq_len: int
    micro_batches: int
    fwd_flops: int
    bwd_flops: int
    remat_flops: int
    opt_flops: int
    total_flops: int
    model_flops: int
    fwd_ms: float
    bwd_ms: float
    remat_ms: float
    opt_ms: float
    comm_exposed_ms: float
    comm_total_ms: float
    comm_overlap_pct: float
    step_ms: float
    achieved_tflops: float
    mfu: float
    tok_per_s: float
    breakdown_ms: tuple[tuple[str, float], ...]
    weight_bytes: int
    master_bytes: int
    opt_state_bytes: int
    ema_bytes: int
    grad_bytes: int
    act_peak_bytes: int
    workspace_bytes: int
    peak_mem_bytes: int
    mem_budget_bytes: int
    fits_mem: bool
    remat_plan: RematPlan
    sharding_plan: ShardingPlan
    bottlenecks: tuple[str, ...]
    # Search provenance is independent of the numerical simulation result.
    executable_on_target: bool | None = field(default=None, compare=False)

    @property
    def weight_gib(self):
        return self.weight_bytes / (1 << 30)

    @property
    def master_gib(self):
        return self.master_bytes / (1 << 30)

    @property
    def opt_state_gib(self):
        return self.opt_state_bytes / (1 << 30)

    @property
    def ema_gib(self):
        return self.ema_bytes / (1 << 30)

    @property
    def grad_gib(self):
        return self.grad_bytes / (1 << 30)

    @property
    def act_peak_gib(self):
        return self.act_peak_bytes / (1 << 30)

    @property
    def workspace_gib(self):
        return self.workspace_bytes / (1 << 30)

    @property
    def peak_mem_gib(self):
        return self.peak_mem_bytes / (1 << 30)

    @property
    def mem_budget_gib(self):
        return self.mem_budget_bytes / (1 << 30)

    def to_dict(self):
        def encode(value):
            if isinstance(value, Enum):
                return value.value
            if isinstance(value, dict):
                return {k: encode(v) for k, v in value.items()}
            if isinstance(value, frozenset):
                return sorted(value)
            if isinstance(value, (list, tuple)):
                return type(value)(map(encode, value))
            return value

        data = encode(asdict(self))
        if self.executable_on_target is None:
            del data["executable_on_target"]
        data.update({name.removesuffix("_bytes") + "_gib": value / (1 << 30)
                     for name, value in data.items() if name.endswith("_bytes")})
        return data


_remat_solver = _sharding_solver = _default_interconnect = _valid = _auto_tuner = None


def _register_remat_solver(solver):
    global _remat_solver
    if _remat_solver is not None and solver is not _remat_solver:
        raise RuntimeError("checkpoint solver already registered")
    _remat_solver = solver


def _register_sharding_solver(solver, interconnect, valid):
    global _sharding_solver, _default_interconnect, _valid
    if _sharding_solver is not None and (solver is not _sharding_solver
                                        or interconnect is not _default_interconnect or valid is not _valid):
        raise RuntimeError("sharding solver already registered")
    _sharding_solver, _default_interconnect, _valid = solver, interconnect, valid


def _register_auto_tuner(solver):
    global _auto_tuner
    if _auto_tuner is not None and solver is not _auto_tuner:
        raise RuntimeError("auto tuner already registered")
    _auto_tuner = solver


def auto_tune_training(spec, target, cfg=TrainingConfig(), *, chips=None, interconnect=None,
                       remat_policies=("none", "selective_moe", "selective_attn", "loop_boundary", "auto"),
                       allow_offload=True, top_k=5, mode="simulation_only", capabilities=None,
                       selection="frontier",
                       coeffs: CalibrationCoeffs | None = None,
                       physical_overlay: PhysicalCalibrationOverlay | str | Path | None = None,
                       expected_sku: SkuFingerprint | None = None) -> tuple[TrainingSimReport, ...]:
    """Search simulated meshes by default. Use mode="executable" for emitter constraints."""
    profile = resolve_profile(target) if coeffs is not None or physical_overlay is not None else target
    profile, overlay = _resolve_physical_profile(profile, physical_overlay, expected_sku)
    with _search_calibration(profile, coeffs, overlay.payload_sha256 if overlay else ""):
        return _auto_tuner(spec, profile, cfg, chips=chips, interconnect=interconnect,
                           remat_policies=remat_policies, allow_offload=allow_offload, top_k=top_k,
                           mode=mode, capabilities=capabilities, selection=selection)


_profile = resolve_profile


@lru_cache(12)
def _build(spec, batch, length, loss, opt):
    return build_training_graph(spec, batch_size=batch, seq_len=length, loss=loss, opt=opt)


def _graph(spec, cfg, registry=None):
    if registry is not None:
        return build_training_graph(spec, batch_size=cfg.batch_size // cfg.micro_batches,
                                    seq_len=cfg.seq_len, loss=cfg.loss, opt=cfg.opt, registry=registry)
    return _build(spec, cfg.batch_size // cfg.micro_batches, cfg.seq_len, cfg.loss, cfg.opt)


class _Ref:
    """Avoid rehashing an entire validated SSA tape on every search trial."""
    __slots__ = ("graph",)

    def __init__(self, graph):
        self.graph = graph

    def __hash__(self):
        return id(self.graph)

    def __eq__(self, other):
        return isinstance(other, _Ref) and self.graph is other.graph


_ATTN = (OpKind.GQAAttention, OpKind.SparseIndexerAttention)
_CE = TrainingOp.FusedLinearCrossEntropy
_FAMILIES = ("dense_gemm", "moe_gemm", "attention", "vector_norm_act", "ce_loss",
             "opt_pe6_adam", "comm_exposed", "sync_launch")
TRAINING_OP_FAMILIES = _FAMILIES
RAW_COLLECTIVE_SCOPES: MappingProxyType[str, str] = MappingProxyType({
    "allreduce": "allreduce",
    "all_reduce": "allreduce",
    "grad_allreduce": "allreduce",
    "allgather": "allgather",
    "all_gather": "allgather",
    "reduce_scatter": "reduce_scatter",
    "alltoall": "alltoall",
    "all_to_all": "alltoall",
    "comm": "transfer",
    "collective": "transfer",
    "collectives": "transfer",
})
RAW_COLLECTIVE_FAMILIES = frozenset(RAW_COLLECTIVE_SCOPES)
TRAINING_FAMILY_ALIASES: MappingProxyType[str, str] = MappingProxyType({
    alias: family
    for family, aliases in (
        ("dense_gemm", ("dense", "gemm", "matmul", "linear")),
        ("moe_gemm", ("moe", "grouped_moe", "ragged_moe")),
        ("attention", ("attn", "flash_attn", "deltanet")),
        ("vector_norm_act", ("norm", "norm_act", "vector", "elementwise", "rmsnorm")),
        ("ce_loss", ("ce", "loss", "lm_head", "cross_entropy")),
        ("opt_pe6_adam", ("opt", "optimizer", "adam", "adamw", "pe6", "muon", "grad_norm", "grad_clip")),
        ("comm_exposed", tuple(sorted(RAW_COLLECTIVE_FAMILIES))),
        ("sync_launch", ("sync", "launch", "overheads", "overhead")),
    )
    for alias in aliases
})


def comm_transfer_ms(report: TrainingSimReport) -> float:
    """Return total collective transfer time excluding mandatory pipeline bubble idle."""
    bubble = report.sharding_plan.pp_bubble_frac
    idle = (report.fwd_ms + report.bwd_ms + report.remat_ms) * bubble / (1. - bubble) if bubble > 0 else 0.
    return max(0., report.comm_total_ms - idle)


def canonical_training_family(family: str) -> str:
    """Normalize known training counters while preserving custom family names."""
    if not isinstance(family, str) or not family.strip():
        raise ValueError("expected a nonempty training family")
    key = family.strip().lower()
    return key if key in _FAMILIES else TRAINING_FAMILY_ALIASES.get(key, family)


def _resolve_training_betas(coeffs: CalibrationCoeffs, profile) -> dict[str, float]:
    if not isinstance(coeffs, CalibrationCoeffs):
        raise TypeError("expected CalibrationCoeffs")
    if coeffs.key != profile.key:
        raise ValueError("calibration and target device keys differ")
    resolved = {}
    for name, value in coeffs.family_beta:
        if type(value) not in (int, float) or not .50 <= value <= 1.35 or not isfinite(value):
            raise ValueError(f"invalid calibration beta for {name!r}")
        fam = canonical_training_family(name)
        if fam in _FAMILIES and resolved.setdefault(fam, float(value)) != value:
            raise ValueError(f"conflicting calibration beta for training family {fam!r}")
    return {fam: resolved.get(fam, 1.) for fam in _FAMILIES}


_UNSET = object()
_ACTIVE_COEFFS: ContextVar[CalibrationCoeffs | None] = ContextVar("_ACTIVE_COEFFS", default=None)
_ACTIVE_PHYSICAL_SHA256 = ContextVar("_ACTIVE_PHYSICAL_SHA256", default="")


@contextmanager
def _search_calibration(profile, coeffs, physical_overlay_sha256=""):
    """Scope calibration to candidate evaluations through the registered solvers."""
    if coeffs is not None:
        _resolve_training_betas(coeffs, profile)
    token = _ACTIVE_COEFFS.set(coeffs)
    physical_token = _ACTIVE_PHYSICAL_SHA256.set(physical_overlay_sha256)
    try:
        yield
    finally:
        _ACTIVE_PHYSICAL_SHA256.reset(physical_token)
        _ACTIVE_COEFFS.reset(token)


@lru_cache(32)
def _graph_fingerprint(ref):
    """Bind checkpoint plans to the complete immutable forward and reverse descriptors."""
    return sha256(repr(ref.graph).encode()).hexdigest()


def _layout(graph, plan):
    """Canonicalize implicit defaults and omit the results of the communication estimate."""
    p = replace(plan, comm_exposed_ms=0., pp_bubble_frac=0.)
    if p.fsdp > 1 and p.zero_stage == 0:
        p = replace(p, zero_stage=3)
    if p.tp > 1 and any(g.bucket == "muon_2d" for g in graph.optimizer_groups):
        p = replace(p, pe6_sharding_mode="gram_allreduce")
    return p


def _saved_bytes(graph, cp=1):
    """Physical private saves, excluding SSA aliases and VJP-local reconstruction."""
    saved = {}
    seen = {t.name for op in graph.forward_ops for t in op.outputs}
    typed = {b.fwd_op_id: b.saved_residuals for b in graph.backward_ops}
    for op in graph.forward_ops:
        if op.op_id not in typed:
            continue
        residuals = typed[op.op_id]
        size = 0
        for t in residuals:
            if t.name in seen:
                continue
            if (op.op is OpKind.GroupedMoE and t.name.endswith(".moe_gu")
                    and moe_recompute_pair_default(dict(op.attrs)["K"])):
                continue
            seen.add(t.name)
            size += _tensor_bytes(t)
        if op.op is OpKind.GatedDeltaNet and not residuals:
            a = dict(op.attrs)
            # Each context rank saves an FP32 state at the start of every
            # local chunk. Keep global units until the per-rank division.
            chunks = cp * ceil(graph.seq_len / (cp * a["chunk_c"]))
            size = 4 * graph.batch_size * chunks * a["H_v"] * a["D_k"] * a["D_v"]
        if size:
            saved[op.outputs[0].name] = size
    return saved


def compute_h_keep_bytes(b, mu_f):
    """Incremental STORE traffic for one backward read."""
    if b < 0 or mu_f not in (0, 1):
        raise ValueError("invalid materialization or payload")
    return (2 - mu_f) * b


def price_remat_delta_bytes(b, mu_f, *, closure_reads=0, transient_writes=0, transient_reads=0):
    return closure_reads + transient_writes + transient_reads - compute_h_keep_bytes(b, mu_f)


def _pad(x, tile):
    return ceil(x / tile) * tile


class _Machine:
    def __init__(self, profile, dtype):
        hw = _geometry_hw(profile)
        self.rate = dtype_pair_tops(profile, dtype)
        self.alu = dtype_pair_tops(profile, "f32_alu")
        self.atom = next((a for a in hw.atoms if a.a_dtype == a.b_dtype == dtype), None)
        if self.atom is None:
            fallback = "fp32" if dtype == "f32" else "bf16"
            self.atom = next(a for a in hw.atoms if a.a_dtype == fallback)
        self.cache = hw.memory.outer_cache()
        self.main = profile.knowledge.memory.main_level()
        scratch = hw.memory.scratchpad()
        self.eta = (scratch.dma_overlap_eff if scratch and scratch.dma_overlap_eff
                    else hw.sync.bw_concurrency_cap)
        # Native atom geometry may come from a different reference device.
        sync = profile.knowledge.sync
        self.launch = (sync.issue_us + sync.serial_drain_us) / 1000

    def gemm(self, m, n, k):
        a = self.atom
        return 2 * _pad(m, a.atom_m) * _pad(n, a.atom_n) * _pad(k, a.atom_k)

    def product(self, m, n, k, backward):
        if backward:
            return self.gemm(m, k, n) + self.gemm(n, k, m)
        return self.gemm(m, n, k)

    @staticmethod
    def transfer(level, read, write):
        both = min(read, write)
        return (2*both/level.rw_gbs + (read-both)/level.read_gbs + (write-both)/level.write_gbs) / 1e6

    def time(self, issued, scalar, exp, read, write, reusable=0, working_set=None):
        hit = 0.
        if self.cache and reusable:
            hit = harmonic_cache_hit_rate(working_set or read + write, self.cache.full_hit_bytes,
                                          self.cache.partial_hit_tail_bytes)
        dram = self.transfer(self.main, read + reusable*(1-hit), write)
        if hit:
            dram += self.transfer(self.cache, reusable*hit, 0)
        compute = (issued/self.rate + scalar/self.alu + exp/(self.alu/4)) / 1e9
        return dram + compute - self.eta * min(dram, compute)


@dataclass(frozen=True, slots=True)
class _Cost:
    family: str
    logical: int
    work: float
    sync: float
    replay_work: float | None = None

    @property
    def ms(self):
        return self.work + self.sync

    def replay(self):
        return self if self.replay_work is None else replace(self, work=self.replay_work)


def _auxiliary_padding(machine, graph, op, shapes, partitions, tp, backward):
    """Extra issued FLOPs for the small projections in composite L1 operations.

    Match the row domains of the logical counter. Vocabulary features are
    computed once per microbatch, while the page tower works on sealed blocks.
    """
    a = dict(op.attrs)
    n = graph.batch_size * graph.seq_len
    factor = 2 if backward else 1
    extra = 0
    for name in op.weights:
        if len(shapes[name]) != 2:
            continue
        width, k = shapes[name]
        width /= tp
        rows = n
        both = True
        if op.op is OpKind.EmbeddingLookup:
            if name.endswith((".p_num.weight", ".cnt_emb.weight", ".flags_proj.weight")):
                rows = n if name.endswith(".p_num.weight") else a["vocab"]
                both = False
            elif name.endswith((".pw.weight", ".pool.weight", ".p_in.weight")):
                rows = a["vocab"] * (24 if name.endswith(".pw.weight") else 1)
            else:
                continue
        elif op.op is OpKind.PositionalEncode:
            width = op.outputs[0].shape[-1]/tp
        rows /= partitions
        extra += machine.product(rows, width, k, backward and both)
        extra -= 2*rows*width*k*(factor if both else 1)
    return extra


def _op_cost(machine, graph, op, shapes, sizes, residual, partitions, tp, ep, imbalance, full, backward):
    """Price one fused operation or its VJP. Times exclude pipeline scheduling."""
    kind, a = op.op, dict(op.attrs)
    if full and kind in _ATTN:
        a.update(window=graph.seq_len, sinks=True)
        op = replace(op, attrs=tuple(a.items()))
    logical = _matmul_flops(op, shapes, graph.batch_size, graph.seq_len, backward=backward)
    n = graph.batch_size * graph.seq_len // partitions
    d = graph.spec.d_model
    split = partitions * tp
    x = sum(sizes.get(name, 0) for name in op.inputs) / split
    y = sum(sizes[t.name] for t in op.outputs) / split
    params = sum(prod(shapes[w]) for w in op.weights) / tp
    if kind is OpKind.GroupedMoE:
        params /= ep
    if kind is OpKind.EmbeddingLookup:
        params = min(params, n*d/tp)
    read, write = (y + x + residual/split, x + 4*params) if backward else (x, y + residual/split)
    read += (4 if graph.opt.param_dtype == "f32" else 2)*params
    reuse = exp = scalar = 0
    factor = 2 if backward else 1
    issued = logical / split
    if logical and kind in (OpKind.EmbeddingLookup, OpKind.PositionalEncode):
        issued += _auxiliary_padding(machine, graph, op, shapes, partitions, tp, backward)
    family = "dense_gemm" if logical else "vector_norm_act"
    launches = factor
    gemm = machine.gemm

    if kind is OpKind.Linear:
        k = shapes[op.weights[0]][-1]
        width = sum(t.shape[-1] for t in op.outputs) / tp
        rows = logical / (2 * factor * k * width * split)
        issued = machine.product(rows, width, k, backward)
        if a.get("softcap"):
            scalar, exp = 4*rows*width*factor, rows*width
    elif kind is OpKind.GroupedMoE:
        family = "moe_gemm"
        f, e, tokens = a["f"]/tp, a["E"]//ep, n*a["K"]
        tile = max(machine.atom.atom_m, 16)
        # Expected half-tile waste saturates on populated experts. Combine
        # independent Poisson count noise and systematic load skew in quadrature.
        rows = tokens + e*tile/2 * tanh(tokens/(e*tile))
        rows *= 1 + sqrt(imbalance**2 + e/tokens)
        issued = machine.product(rows, 2*f, d, backward) + machine.product(rows, d, f, backward)
        replay_pair = moe_recompute_pair_default(a["K"])
        if backward and replay_pair:
            issued += gemm(rows, 2*f, d)
        scalar, exp = tokens*(f*(10 if backward else 4) + 2*d*factor), tokens*f
        # Packed inputs, expert outputs and hidden. The generic residual
        # traffic already includes a retained pair. A temporary pair is
        # written once per reconstruction, and dPair once in the VJP.
        scratch = 2 * rows * (2*d + f) * factor
        pair = (8 if a.get("pair_dtype") == "f32" else 4) * tokens * f
        scratch += pair * (int(replay_pair) + int(backward))
        write += scratch
        reuse += scratch + 2*tokens*d + (0 if backward else residual/split)
        launches = 5*factor
    elif kind is _CE:
        family = "ce_loss"
        k = shapes[op.weights[0]][-1]
        width = graph.spec.vocab/tp
        chunk, tile = min(n, a["chunk_size"]), min(width, a["v_tile"])
        blocks = ceil(n/chunk)*ceil(width/tile)
        issued = blocks * gemm(chunk, tile, k)
        if backward:
            issued += blocks * (gemm(chunk, k, tile) + gemm(tile, k, chunk))
        issued += max(0, logical/split - 2*n*k*width*(3 if backward else 1))
        scalar = n * width * ((6 if backward else 4) + 4*bool(a["softcap"]))
        exp = n*width*(1 + bool(a["softcap"]))
        reuse = (ceil(n/chunk)-1)*2*params + (ceil(width/tile)-1)*x
        if backward:
            # Each chunk updates the same FP32 vocabulary gradient. The
            # first write is already included in the generic VJP traffic.
            partial = (ceil(n/chunk)-1)*4*width*k
            reuse += partial
            write += partial
        launches = (3 if backward else 1) * ceil(n/chunk)
    elif kind in _ATTN:
        family = "attention"
        h, hd = a["H"]/tp, a["HD"]
        # QK and PV per head. Backward replays QK before the two VJPs.
        pairs = max(0, logical/split/factor - 2*n*params) / (4*hd)
        keys = pairs / (n*h)
        block = machine.atom.atom_m
        # A sliding window moves with the query. A tile spans the
        # union, including the partially masked tiles at its edges.
        covered = keys
        if a.get("window"):
            covered = min(graph.seq_len, keys + (block-1)/2)
        issued = (5 if backward else 2)*h*ceil(n/block)*gemm(block, covered, hd)
        issued += sum(machine.product(n, shapes[w][0]/tp, shapes[w][1], backward)
                      for w in op.weights if len(shapes[w]) == 2)
        scalar, exp = pairs * (10 if backward else 5), pairs
        reuse += 4 * n * a["KV"]/tp * hd * max(0, keys/block - 1) * factor
        launches = 3*factor
    elif kind is OpKind.TopKRouter:
        slots = a["E"]
        issued = sum(machine.product(n, shapes[w][0]/tp, shapes[w][1], backward) for w in op.weights
                     if len(shapes[w]) == 2)
        scalar, exp = n*slots*(6 + a["K"])*factor, n*slots
        reuse = n*slots*4*factor
        write += reuse
    elif kind in (OpKind.RecurrentCell, OpKind.GatedLowRankMix, OpKind.HyperConnection):
        issued = sum(machine.product(n, shapes[w][0]/tp, shapes[w][1], backward)
                     for w in op.weights if len(shapes[w]) == 2)
        scalar = factor*sum(prod(t.shape) for t in op.outputs)/split
    elif kind is OpKind.GatedDeltaNet:
        family = "attention"
        issued = 3*a["H_v"]/tp*machine.product(n, a["D_v"], a["D_k"], backward)
        exp = n*a["H_v"]/tp
        scalar = exp*(a["D_v"] + a["D_k"])*factor
    elif kind is OpKind.ElementwiseAct:
        elements = prod(op.outputs[0].shape) / split
        nonlinear = a["op"] in ("silu", "swiglu", "gelu", "sigmoid")
        scalar, exp = elements*(5 if nonlinear else 1)*factor, elements*nonlinear
    elif kind is OpKind.RMSNorm:
        scalar = (10 if backward else 4)*prod(op.outputs[0].shape)/split
    else:
        scalar = factor*sum(prod(t.shape) for t in op.outputs)/split
    work = machine.time(issued, scalar, exp, read, write, reuse, x+y+2*params)
    replay_work = None
    if residual and not backward:
        # Replay shifts a backward-only save (e.g. LSE) to the replay
        # kernel. A gate/up pair already feeds forward SwiGLU, so replay
        # incurs another write. The VJP read is common to both schedules.
        b = residual / split
        delta = price_remat_delta_bytes(b, int(kind is OpKind.GroupedMoE),
                                        transient_writes=b, transient_reads=b)
        if delta != b:
            replay_work = machine.time(issued, scalar, exp, read, write - b + delta, reuse, x+y+2*params)
    return _Cost(family, logical, work, launches*machine.launch, replay_work)


@lru_cache(128)
def _costs(ref, profile, partitions, tp, ep, cp, imbalance, full, extensions=None,
           physical_overlay_sha256=""):
    graph = ref.graph
    machine = _Machine(profile, graph.opt.param_dtype)
    shapes = {w.name: w.shape for pack in graph.spec.weight_packs for w in pack.weights}
    sizes = {t.name: _tensor_bytes(t) for op in graph.forward_ops for t in op.outputs}
    saved = _saved_bytes(graph, cp)
    def price(op, backward):
        if op.op is OpKind.CustomOp:
            from .registry import custom_op_cost
            cost = custom_op_cost(op, rows=graph.batch_size * graph.seq_len, context=graph.seq_len,
                                  profile=profile, backward=backward,
                                  registry=extensions.graph if extensions else None)
            parts = partitions * tp
            work = machine.time(cost.flops / parts, 0, 0, cost.read_bytes / parts, cost.write_bytes / parts)
            return _Cost("vector_norm_act", cost.flops, max(work, cost.latency_us / 1000), machine.launch)
        return _op_cost(machine, graph, op, shapes, sizes, saved.get(op.outputs[0].name, 0),
                        partitions, tp, ep, imbalance, full, backward)

    return {op.op_id: (price(op, False), price(op, True))
            for op in graph.forward_ops}


def _tape(graph, profile, plan, imbalance, full, registry=None, physical_overlay_sha256=""):
    return _costs(_Ref(graph), profile, plan.dp*plan.fsdp*plan.ep*plan.cp, plan.tp, plan.ep,
                  plan.cp, imbalance, full, _Ref(registry) if registry is not None else None,
                  physical_overlay_sha256)


def _forward_costs(graph, profile, sharding, *, moe_imbalance=.15, full_causal_attn=False,
                   registry=None, physical_overlay_sha256=None):
    if physical_overlay_sha256 is None:
        physical_overlay_sha256 = _ACTIVE_PHYSICAL_SHA256.get()
    tape = _tape(graph, resolve_profile(profile), sharding or ShardingPlan(), moe_imbalance,
                 full_causal_attn, registry, physical_overlay_sha256)
    return {name: (f.logical, f.replay().ms) for name, (f, _) in tape.items()}


@dataclass(frozen=True, slots=True)
class _Placement:
    # Counts after EP, before tensor/pipeline balancing and ZeRO.
    groups: tuple[tuple[int, int], ...]  # (total, eligible for FSDP)
    banks: int
    gather_bytes: int
    repeated_bytes: int
    largest_bytes: int
    stage_groups: tuple[tuple[tuple[int, int], ...], ...]


def _stage_owners(graph, pp):
    """Balance consecutive distinct layer packs. Repeated visits stay together."""
    packs = dict.fromkeys(v.shared_pack_id for v in graph.spec.visits)
    # Assign by pack midpoint to avoid always overloading the embedding end.
    stages = {pack: (2*i + 1) * pp // (2*len(packs)) for i, pack in enumerate(packs)}
    by_op = {op.op_id: stages[v.shared_pack_id] for v in graph.spec.visits for op in v.ops}
    by_op.update((op.op_id, pp - 1) for op in graph.spec.post_ops)
    # Pre-ops belong to the first stage. Ties are resident once per using
    # stage, even when the embedding and head share a canonical weight.
    owners = {w.name: set() for w in graph.canonical_weights}
    for op in graph.backward_ops:
        for target in op.grad_weights:
            owners[target.canonical_weight].add(by_op.get(op.fwd_op_id, 0))
    # The host lookup service can place independent table shards on any
    # pipeline host. Charge each whole shard and its optimizer to one rank.
    tables = [w for w in graph.canonical_weights
              if w.placement == "host_ram" and w.repack_role == "ple_table"]
    if tables:
        load = [0] * pp
        for w in graph.canonical_weights:
            if w.placement != "host_ram":
                for i in owners[w.name]:
                    load[i] += prod(w.shape)
        for w in tables:
            i = min(range(pp), key=load.__getitem__)
            owners[w.name] = {i}
            load[i] += prod(w.shape)
    return owners


@lru_cache(128)
def _placement(ref, ep, fsdp, pp=1):
    """EP and FSDP ownership of canonical tensors, independent of use-site aliases."""
    graph = ref.graph
    weights = {w.name: w for w in graph.canonical_weights}
    owners = {w.name: p.pack_id for p in graph.spec.weight_packs for w in p.weights}
    visits = Counter(v.shared_pack_id for v in graph.spec.visits)
    packs = Counter()
    groups, experts = [], 0
    stages = _stage_owners(graph, pp) if pp > 1 else {}
    stage_groups = [[] for _ in range(pp)] if stages else []
    for g in graph.optimizer_groups:
        total = eligible = 0
        counts = [[0, 0] for _ in stage_groups]
        for name in g.weights:
            w = weights[name]
            n = prod(w.shape)
            shardable = 0
            # Only split-bank optimizer groups use EP. AdamW replicates
            # its rank-three tensors, even when they feed a GroupedMoE.
            if g.bucket == "split256_banks":
                n //= ep
                experts += n
            elif (fsdp > 1 and g.bucket != "muon_2d"
                  and len(w.shape) == 2 and w.shape[0] % fsdp == 0):
                shardable = n
                if w.repack_role != "ple_table":
                    packs[owners[name]] += n * g.weight_bytes_per_param
            total += n
            eligible += shardable
            if stages:
                for index in stages[name]:
                    counts[index][0] += n
                    counts[index][1] += shardable
        groups.append((total, eligible))
        for stage, count in zip(stage_groups, counts):
            stage.append(tuple(count))
    repeated = sum((count-1)*packs[i] for i, count in visits.items())
    return _Placement(tuple(groups), experts, sum(packs.values()), repeated, max(packs.values(), default=0),
                      tuple(map(tuple, stage_groups)) or (tuple(groups),))


def _storage(graph, placement, parts, fsdp, stage, offload):
    """Use a single stage's complete footprint, including its optimizer and gradients."""
    return max((_group_storage(graph, groups, parts, fsdp, stage, offload)
                for groups in placement.stage_groups), key=sum)


def _group_storage(graph, groups, parts, fsdp, stage, offload):
    weight = master = state = ema = grad = 0
    for g, (local, eligible) in zip(graph.optimizer_groups, groups):
        # ZeRO partitions optimizer state separately. Only eligible matrix
        # rows are reduce-scattered at stage 2 and gathered at stage 3.
        saved = eligible - eligible // fsdp
        count = local / fsdp
        weight += (local - (saved if stage == 3 else 0)) * g.weight_bytes_per_param
        master += count * g.master_bytes_per_param
        state += count * g.state_bytes_per_param
        ema += 0 if offload else count * g.ema_bytes_per_param
        grad += (local - (saved if stage >= 2 else 0)) * 4
    return tuple(round(x / parts) for x in (weight, master, state, ema, grad))


@lru_cache(512)
def _optimizer(ref, profile, tp, ep, pp, fsdp, stage, offload):
    graph = ref.graph
    opt = graph.opt
    machine = _Machine(profile, opt.pe6_dtype)
    steps = opt.pe6_steps
    placement = _placement(ref, ep, fsdp, pp)
    storage = _storage(graph, placement, tp, fsdp, stage, offload)
    work = sync = 0.
    flops = 0
    for g, (local, _) in zip(graph.optimizer_groups, placement.groups):
        count = local/(tp*pp*fsdp)
        poles = 0 if offload else g.ema_bytes_per_param
        # FP32 gradient norm, clipping, momentum/Adam, update and EMA.
        scalar = (3 + (18 if g.algo == "adamw" else 12) + 3*opt.ema_poles)*g.param_count
        flops += scalar
        read = count*(8 + 4 + g.state_bytes_per_param + poles)
        write = count*(4 + g.state_bytes_per_param + poles + (2 if g.master_bytes_per_param else 0))
        work += machine.time(0, scalar*count/g.param_count, 0, read, write)
        sync += 2*machine.launch
        item = 4 if opt.pe6_dtype == "f32" else 2
        for copies, rows, cols in g.pe6_blocks:
            r, c = sorted((rows, cols))
            flops += copies*steps*(4*r*r*c + 2*r**3)
            # X X^T, Gram squared and polynomial times X.
            blocks = copies/(pp*fsdp*(ep if g.bucket == "split256_banks" else 1))
            width = c/tp
            issued = machine.gemm(r, r, width) + machine.gemm(r, r, r) + machine.gemm(r, width, r)
            panel, gram = blocks*r*width*item, blocks*r*r*item
            work += steps * machine.time(blocks*issued, blocks*(3*r*r + 2*r*width), 0,
                                         2*panel + 2*gram, panel + gram)
            sync += steps * 3 * machine.launch / (pp*fsdp)
    if offload and opt.ema_poles:
        memory = profile.knowledge.memory
        host = memory.host_level()
        rate = host.write_gbs if host else memory.main_level().write_gbs*memory.vec_load_bits/(8*memory.cache_line_bytes)
        work += 4*sum(n for n, _ in placement.groups)/(tp*pp*fsdp)/rate/1e6
    return storage, _Cost("opt_pe6_adam", flops, work, sync)


@lru_cache(32)
def _structure(ref):
    graph = ref.graph
    moe = [dict(op.attrs) for op in graph.forward_ops if op.op is OpKind.GroupedMoE]
    attn = [dict(op.attrs) for op in graph.forward_ops if op.op in _ATTN]
    delta = [dict(op.attrs) for op in graph.forward_ops if op.op is OpKind.GatedDeltaNet]
    tensors = {t.name: t for op in graph.forward_ops for t in op.outputs}
    halos = []
    for op in graph.forward_ops:
        if op.op is OpKind.CausalConv:
            attrs = dict(op.attrs)
            rows = (attrs["taps"] - 1) * attrs.get("dilation", 1)
            source = tensors.get(op.inputs[0], op.outputs[0])
            if rows:
                halos.append((rows, _tensor_bytes(source) // (graph.batch_size * graph.seq_len)))
    gram = [min(r, c)**2 for group in graph.optimizer_groups if group.bucket == "muon_2d"
            for _, r, c in group.pe6_blocks]
    return moe, attn, delta, gram, halos


def _workspace(graph, plan):
    moe, attn, _, _, _ = _structure(_Ref(graph))
    n = graph.batch_size * graph.seq_len // (plan.dp*plan.fsdp*plan.ep*plan.cp)
    d = graph.spec.d_model
    # Online CE, expert scatter, ring KV and mounted KV/dKV share an arena.
    # Each query page gathers BF16 K,V and accumulates FP32 dK,dV.
    loss = graph.loss
    ce = 4 * min(n, loss.chunk_size) * min(ceil(graph.spec.vocab / plan.tp), loss.v_tile)
    routed = max((4*n*a["K"]*(2*d + 3*a["f"]) for a in moe), default=0)
    kv = max((4*n*a["KV"]*a["HD"] for a in attn), default=0)
    # Head-local dX partials can reuse the arena after the attention VJP.
    gather = (_placement(_Ref(graph), plan.ep, plan.fsdp).largest_bytes
              if plan.zero_stage == 3 else 0)
    return ceil(max(ce, max(routed, kv) / plan.tp) + gather / plan.tp)


def _memory(graph, profile, plan, headroom):
    offload = plan.offload_ema_to_host and not profile.knowledge.memory.unified_host_memory
    storage, optimizer = _optimizer(_Ref(graph), profile, plan.tp, plan.ep, plan.pp, plan.fsdp,
                                    plan.zero_stage, offload)
    workspace = _workspace(graph, plan)
    budget = int(profile.ram_bytes*headroom)
    return storage, optimizer, workspace, budget


def _default_activation_budget(graph, profile, plan):
    """Single-microbatch default for standalone checkpoint planning."""
    storage, _, workspace, budget = _memory(graph, resolve_profile(profile), plan,
                                            TrainingConfig().hbm_headroom_frac)
    return max(0, budget - sum(storage) - workspace)


def _communication_components(graph, p, link, micro, storage, comm_beta=1.):
    """Decompose collective transfer costs by primitive before overlap hiding."""
    def ring(peers, size, calls=1):
        if peers == 1 or not calls:
            return 0.
        outer = peers > link.intra_domain_size and link.inter_bw_gbs > 0
        bw = link.inter_bw_gbs if outer else link.intra_bw_gbs
        latency = link.inter_latency_us if outer else link.intra_latency_us
        if bw <= 0 or latency < 0 or not 0 <= link.overlap_eff <= 1:
            raise ValueError("invalid collective bandwidth, latency or overlap")
        return (peers-1) * (size/peers/bw/1e6 + calls*latency/1000)

    moe, attn, delta, gram, halos = _structure(_Ref(graph))
    placement = _placement(_Ref(graph), p.ep, p.fsdp)
    parts = p.tp*p.pp
    weights, _, _, _, grads = storage
    # Data and context replicas own identical shards. Dense weights also
    # receive gradients from all the independent expert-dispatch batches.
    reduce = 2*ring(p.dp*p.cp, grads)
    if p.ep > 1:
        reduce += 2*ring(p.ep, grads - 4*placement.banks/parts)
    allreduce = reduce
    allgather = reduce_scatter = 0.
    gather = 0.
    if p.fsdp > 1:
        if p.zero_stage == 3:
            volume = placement.gather_bytes + (0 if p.hoist_loop_fsdp else placement.repeated_bytes)
            if volume:
                gather = micro*ring(p.fsdp, volume/parts, len(graph.spec.visits))
            reduce += gather  # regather parameters for the backward pass
            allgather += 2*gather
        else:
            gather = ring(p.fsdp, weights)
            allgather += gather
        if p.zero_stage == 1:
            fsdp_ar = 2*ring(p.fsdp, grads)
            reduce += fsdp_ar
            allreduce += fsdp_ar
        else:
            eligible = 4*sum(n for _, n in placement.groups)/parts
            if eligible:
                rs = micro*ring(p.fsdp, eligible, len(graph.spec.visits))
                reduce += rs
                reduce_scatter += rs
            replicas = grads - eligible/p.fsdp
            if replicas > 0:
                rep_ar = 2*ring(p.fsdp, replicas)
                reduce += rep_ar
                allreduce += rep_ar
    n = graph.batch_size * graph.seq_len // (p.dp*p.fsdp*p.cp*p.ep)
    panel = 2*n*graph.spec.d_model
    visits = len(graph.spec.visits)
    # Row-parallel forward and column-parallel backward for attention and FFN.
    tensor = 8*micro*ring(p.tp, visits*panel, visits)/p.pp
    grams = 2*graph.opt.pe6_steps*ring(p.tp, 4*sum(gram), len(gram))/(p.pp*p.fsdp)
    allreduce += tensor + grams
    dispatch = 4*micro*ring(p.ep, panel*sum(a["K"] for a in moe)/p.tp, len(moe))/p.pp
    # Each rank sends its local KV block to every other context rank, then dKV.
    kv = 4*n*sum(a["KV"]*a["HD"] for a in attn)/p.tp
    context = 2*micro*ring(p.cp, kv*p.cp, len(attn))/p.pp
    # Sequential context boundaries carry the FP32 matrix state forward
    # and its adjoint back. Each of cp-1 hops sends the entire local state.
    batch = graph.batch_size // (p.dp*p.fsdp*p.ep)
    state = 4*batch*sum(a["H_v"]*a["D_k"]*a["D_v"] for a in delta)/p.tp
    recurrent = 2*micro*ring(p.cp, state*p.cp, len(delta))/p.pp
    if p.cp > 1 and halos:
        # Carry the dilated input history forward and its adjoint back.
        # Early boundaries cannot have more history than the elapsed prefix.
        span = graph.seq_len // p.cp
        history = sum(min(rows, rank * span) * size for rows, size in halos
                      for rank in range(1, p.cp))
        per_hop = batch * history / ((p.cp - 1) * p.tp)
        recurrent += 2*micro*ring(p.cp, per_hop*p.cp, len(halos))/p.pp
    pipeline = 2*micro*ring(p.pp, panel*p.pp/p.tp)
    if comm_beta != 1.:
        gather *= comm_beta
        reduce *= comm_beta
        tensor *= comm_beta
        grams *= comm_beta
        dispatch *= comm_beta
        context *= comm_beta
        recurrent *= comm_beta
        pipeline *= comm_beta
        allreduce *= comm_beta
        allgather *= comm_beta
        reduce_scatter *= comm_beta
    transfer = gather + reduce + tensor + grams + dispatch + context + recurrent + pipeline
    components = {
        "allreduce": allreduce,
        "allgather": allgather,
        "reduce_scatter": reduce_scatter,
        "alltoall": dispatch,
        "transfer": transfer,
    }
    return gather, reduce, tensor, grams, dispatch, context, recurrent, pipeline, components


def _communication(graph, p, link, micro, storage, fwd, bwd, attention, comm_beta=1.):
    """One-way ring volume for gather/scatter. AllReduce traverses it twice."""
    gather, reduce, tensor, grams, dispatch, context, recurrent, pipeline, _ = _communication_components(
        graph, p, link, micro, storage, comm_beta=comm_beta)
    bubble = (p.pp-1)/(micro+p.pp-1)
    idle = (fwd+bwd)*bubble/(1-bubble)
    total = gather + reduce + tensor + grams + dispatch + context + recurrent + pipeline + idle
    hidden = min(fwd+bwd, min(gather, fwd) + min(reduce, bwd) + min(context, attention))
    # TP dependencies and the PE6 Gram barriers are on the critical path.
    return total, total - link.overlap_eff*hidden, bubble


def training_comm_components_ms(spec, target, cfg=TrainingConfig(), *,
                                sharding: ShardingPlan | None = None,
                                interconnect: InterconnectSpec | None = None,
                                coeffs: CalibrationCoeffs | None = None) -> dict[str, float]:
    """Return unhidden collective transfer budgets (ms) by primitive for one training step."""
    graph = _graph(spec, cfg)
    profile = resolve_profile(target)
    comm_beta = _resolve_training_betas(coeffs, profile)["comm_exposed"] if coeffs is not None else 1.
    p = _layout(graph, sharding or ShardingPlan())
    if not _valid(graph, p):
        raise ValueError("illegal training partition for this microbatch, sequence or model")
    chips = p.dp*p.fsdp*p.cp*p.tp*p.ep*p.pp
    link = interconnect or _default_interconnect(profile, chips)
    if chips != link.chips:
        raise ValueError("sharding and interconnect chip counts disagree")
    storage, _, _, _ = _memory(graph, profile, p, cfg.hbm_headroom_frac)
    *_, components = _communication_components(graph, p, link, cfg.micro_batches, storage, comm_beta=comm_beta)
    return components


@lru_cache(512)
def _plan(ref, profile, policy, budget, shard, imbalance, full, extensions=None,
          physical_overlay_sha256=""):
    # The checkpoint solver calls _forward_costs without passing its cache key.
    token = _ACTIVE_PHYSICAL_SHA256.set(physical_overlay_sha256)
    try:
        return _remat_solver(ref.graph, profile, policy=policy, act_budget_bytes=budget,
                             sharding=shard, moe_imbalance=imbalance, full_causal_attn=full,
                             registry=extensions.graph if extensions else None)
    finally:
        _ACTIVE_PHYSICAL_SHA256.reset(token)


def _balance_breakdown(breakdown, step):
    """Absorb phase-versus-family summation roundoff without changing exposed communication."""
    total = sum(breakdown[k] for k in _FAMILIES)
    if total == step:
        return
    # A small positive bucket has finer precision than the whole step.
    family = min((k for k in _FAMILIES if k != "comm_exposed" and breakdown[k] > abs(step-total)),
                 key=breakdown.get, default=None)
    if family is not None:
        breakdown[family] = fsum([step, *(-breakdown[k] for k in _FAMILIES if k != family)])
    # Python before 3.12 sums floats left-to-right. Reconcile its last addend.
    if sum(breakdown[k] for k in _FAMILIES) != step:
        breakdown["sync_launch"] = max(0., step - sum(breakdown[k] for k in _FAMILIES[:-1]))


def _simulate_graph(graph: TrainingGraph, profile, cfg, *, remat=None, sharding=None, interconnect=None,
                    coeffs=_UNSET, registry=None, physical_overlay_sha256=None):
    # Registered sharding and checkpoint solvers call back without extra kwargs.
    if physical_overlay_sha256 is None:
        physical_overlay_sha256 = _ACTIVE_PHYSICAL_SHA256.get()
    extensions = _Ref(registry) if registry is not None else None
    eff_coeffs = _ACTIVE_COEFFS.get() if coeffs is _UNSET else coeffs
    betas = _resolve_training_betas(eff_coeffs, profile) if eff_coeffs is not None else None
    if betas and all(beta == 1. for beta in betas.values()):
        betas = None
    p = _layout(graph, sharding or ShardingPlan())
    if not _valid(graph, p):
        raise ValueError("illegal training partition for this microbatch, sequence or model")
    data = p.dp*p.fsdp*p.cp
    chips = data*p.tp*p.ep*p.pp
    link = interconnect or _default_interconnect(profile, chips)
    if chips != link.chips:
        raise ValueError("sharding and interconnect chip counts disagree")
    micro = cfg.micro_batches
    storage, opt, workspace, budget = _memory(graph, profile, p, cfg.hbm_headroom_frac)
    # 1F1B can retain up to pp outstanding forward microbatches.
    outstanding = min(p.pp, micro)
    fixed = sum(storage) + workspace
    if remat is None:
        limit = max(0, (budget-fixed)//outstanding) if cfg.remat_policy == "auto" else None
        remat = _plan(_Ref(graph), profile, cfg.remat_policy, limit, p,
                      cfg.moe_imbalance, cfg.full_causal_attn, extensions, physical_overlay_sha256)
        # Do not expose the cached receipt's mutable dictionaries to callers.
        remat = replace(remat, op_actions=remat.op_actions.copy(),
                        saved_bytes_by_op=remat.saved_bytes_by_op.copy())
    else:
        if (remat.batch_size != graph.batch_size or remat.seq_len != graph.seq_len
                or remat.graph_fingerprint != _graph_fingerprint(_Ref(graph)) or remat.sharding != p):
            raise ValueError("checkpoint plan does not match the training graph, dimensions or sharding")
        # Reproduce custom budgets as well as fixed policies. A matching graph
        # alone cannot vouch for caller-supplied memory totals or replay regions.
        if remat != _plan(_Ref(graph), profile, remat.policy, remat.act_budget_bytes, p,
                          cfg.moe_imbalance, cfg.full_causal_attn, extensions, physical_overlay_sha256):
            raise ValueError("checkpoint plan differs from the verified replay and memory estimates")
    act = remat.peak_act_bytes + (outstanding-1)*remat.saved_act_bytes
    peak = fixed + act
    arena_peak = fixed + max(remat.peak_act_bytes, remat.arena_peak_bytes) + (outstanding-1)*remat.saved_act_bytes
    tape = _tape(graph, profile, p, cfg.moe_imbalance, cfg.full_causal_attn, registry,
                 physical_overlay_sha256)
    breakdown = Counter()
    scale = micro/p.pp

    def times(cost):
        if betas is None:
            return cost.work, cost.sync
        return cost.work * betas[cost.family], cost.sync * betas["sync_launch"]

    def phase(costs):
        flops, ms = 0, 0.
        for cost in costs:
            flops += cost.logical
            work, sync = times(cost)
            ms += work + sync
            breakdown[cost.family] += work*scale
            breakdown["sync_launch"] += sync*scale
        return flops*micro, ms*scale

    ff, fwd = phase(f for f, _ in tape.values())
    bf, bwd = phase(b for _, b in tape.values())
    rf, replay = phase(tape[name][0].replay() for name in _replay_op_ids(graph, remat))
    opt_work, opt_sync = times(opt)
    opt_ms = opt_work + opt_sync
    breakdown[opt.family] += opt_work
    breakdown["sync_launch"] += opt_sync
    comm_beta = 1. if betas is None else betas["comm_exposed"]
    comm, exposed, bubble = _communication(graph, p, link, micro, storage, fwd, bwd+replay,
                                            breakdown["attention"], comm_beta=comm_beta)
    overlap_pct = 100*(1-exposed/comm) if comm else 0.
    breakdown["comm_exposed"] = exposed
    p = replace(p, comm_exposed_ms=exposed, pp_bubble_frac=bubble)
    step = fwd + bwd + replay + opt_ms + exposed
    if betas is not None:
        _balance_breakdown(breakdown, step)
    model = ff + bf + rf
    achieved = model / (step*1e9)
    mfu = (ff+bf) / (step*1e9*chips*dtype_pair_tops(profile, graph.opt.param_dtype))
    bottlenecks = tuple(k for k, t in breakdown.most_common(2) if t > 0)
    if arena_peak > budget:
        bottlenecks = ("memory", *bottlenecks)
    return TrainingSimReport(graph.spec.name, profile.key.sku, chips, cfg.batch_size, cfg.seq_len, micro,
                             ff, bf, rf, opt.logical, model+opt.logical, model, fwd, bwd, replay, opt_ms,
                             exposed, comm, overlap_pct, step, achieved, mfu,
                             cfg.batch_size*cfg.seq_len*1000/step, tuple((k, breakdown[k]) for k in _FAMILIES),
                             *storage, act, workspace, peak, budget, arena_peak <= budget, remat, p, bottlenecks)


def simulate_training(spec, target, cfg=TrainingConfig(), *, remat: RematPlan | None = None,
                      sharding: ShardingPlan | None = None,
                      interconnect: InterconnectSpec | None = None,
                      coeffs: CalibrationCoeffs | None = None, registry=None,
                      physical_overlay: PhysicalCalibrationOverlay | str | Path | None = None,
                      expected_sku: SkuFingerprint | None = None) -> TrainingSimReport:
    """Estimate one update. Explicit plans override the configured checkpoint policy."""
    profile, overlay = _resolve_physical_profile(resolve_profile(target), physical_overlay, expected_sku)
    digest = overlay.payload_sha256 if overlay else ""
    graph = _graph(spec, cfg, registry)
    if interconnect and interconnect.chips > 1 and sharding is None:
        with _search_calibration(profile, coeffs, digest):
            rows = _sharding_solver(graph, profile, cfg, interconnect, top_k=1,
                                    remat_policy=cfg.remat_policy, mode="simulation_only")
        if not rows:
            raise ValueError("no fitting training plan")
        sharding = rows[0].sharding_plan
    return _simulate_graph(graph, profile, cfg, remat=remat, sharding=sharding, interconnect=interconnect,
                           coeffs=coeffs, registry=registry, physical_overlay_sha256=digest)
