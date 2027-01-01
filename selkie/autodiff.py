"""Immutable training tapes and stateless FP64 NumPy oracles.

The inference spec retains its quantization and commit metadata. Training uses
logical floating point weights. Optimizer state never enters the descriptors.
"""
from dataclasses import dataclass, field, replace
from enum import Enum
from hashlib import sha256
import math

import numpy as np

from .contracts import require
from .ir import ModelSpec, OpNode, TensorSpec, WeightSpec
from .ops import OpKind
from .verifier_core import _INPUTS, _check_pure_descriptor, verify_model_spec


class TrainingOp(Enum):
    FusedLinearCrossEntropy = "FusedLinearCrossEntropy"


@dataclass(frozen=True, slots=True)
class LossSpec:
    kind: str = "chunked_ce"
    chunk_size: int = 512
    v_tile: int = 4096
    softcap: float = 0.
    ignore_index: int = -100
    aux_losses: tuple = ()


@dataclass(frozen=True, slots=True, eq=False)
class FJEPAStep:
    """Read-only NumPy inputs for one step, kept outside the training graph.

    Supply the last accepted whitening transform and completed update count.
    Defaults describe the first step, with identity whitening and CE labels as
    next-token tags. A supplied basis has shape (latent width, model width).
    """
    completed: int = 0
    zca_mean: np.ndarray | None = None
    zca_mat: np.ndarray | None = None
    next_tags: np.ndarray | None = None
    basis: np.ndarray | None = None
    scale: float = 2.

    def __post_init__(self):
        require(type(self.completed) is int and self.completed >= 0 and type(self.scale) in (float, int)
                and math.isfinite(self.scale) and self.scale >= 0, "invalid F-JEPA step")
        require((self.zca_mean is None) == (self.zca_mat is None), "incomplete F-JEPA whitening")
        for key in ("zca_mean", "zca_mat", "basis", "next_tags"):
            value = getattr(self, key)
            if value is None:
                continue
            array = np.asarray(value)
            require(array.dtype.kind in ("iu" if key == "next_tags" else "fiu")
                    and np.isfinite(array).all(), f"invalid F-JEPA {key}")
            snapshot = np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
            object.__setattr__(self, key, snapshot)


@dataclass(frozen=True, slots=True)
class OptimizerSpec:
    kind: str = "four_clock"
    lr: float = .003
    weight_decay: float = .035
    beta1: float = .9
    beta2: float = .95
    beta_muon: float = .95
    eps: float = 1e-8
    max_norm: float = 1.
    emb_lr_scale: float = 3.
    param_dtype: str = "bf16"
    master_dtype: str = "f32"
    grad_dtype: str = "f32"
    ema_poles: int = 2
    pe6_steps: int = 6
    pe6_dtype: str = "bf16"
    fourclock_breakin: int = 100
    # Planning prior only. The reference uses measured counts and runs dense PE6.
    fourclock_active_frac: float = .85
    mup_width_scale: bool = True

    def __post_init__(self):
        require(self.kind in ("adamw", "muon_pe6", "four_clock"), "unknown optimizer")
        require(self.lr >= 0 and self.weight_decay >= 0 and self.eps > 0 and self.max_norm > 0
                and self.emb_lr_scale >= 0 and all(0 <= x < 1 for x in (self.beta1, self.beta2, self.beta_muon)),
                "invalid optimizer hyperparameters")
        require(self.ema_poles in (0, 1, 2) and self.pe6_steps in range(1, 7)
                and self.fourclock_breakin >= 0 and 0 <= self.fourclock_active_frac <= 1,
                "invalid optimizer schedule")
        require(all(x in ("bf16", "fp16", "f32") for x in (self.param_dtype, self.pe6_dtype))
                and self.master_dtype == self.grad_dtype == "f32", "expected FP32 master and gradient")


@dataclass(frozen=True, slots=True)
class RevolveAction:
    """Half-open visit range, or a point boundary for a slot operation."""
    kind: str
    visit_start: int
    visit_stop: int
    slot_idx: int = -1
    turn_recompute_ops: tuple[str, ...] = ()

    def __post_init__(self):
        require(type(self.kind) is str and self.kind in ("advance", "turn", "save_slot", "restore_slot", "drop_slot"),
                "invalid Revolve action")
        require(type(self.visit_start) is type(self.visit_stop) is int
                and 0 <= self.visit_start <= self.visit_stop, "invalid visit range")
        require(type(self.slot_idx) is int and self.slot_idx >= (0 if self.kind.endswith("_slot") else -1),
                "invalid restart slot")
        require(_unique_names(self.turn_recompute_ops), "invalid turn recompute operations")


class RematAction(str, Enum):
    KEEP = "keep"
    REMAT_ONCE_TRANSIENT = "remat_once_transient"
    REVOLVE_DROP = "revolve_drop"
    OFFLOAD_STAGED = "offload_staged"


def moe_recompute_pair_default(top_k: int) -> bool:
    """The grouped VJP rebuilds gate/up locally for top-1 and top-2."""
    return top_k <= 2


@dataclass(frozen=True, slots=True)
class RematPlan:
    policy: str
    checkpoint_tensors: tuple[str, ...]
    recompute_op_ids: tuple[str, ...]
    peak_act_bytes: int
    saved_act_bytes: int
    extra_flops: int
    extra_ms: float
    segments: tuple = ()
    graph_fingerprint: str = ""
    batch_size: int = 0
    seq_len: int = 0
    sharding: "ShardingPlan | None" = None
    act_budget_bytes: int | None = None
    revolve_actions: tuple[RevolveAction, ...] = ()
    op_actions: dict[str, RematAction] = field(default_factory=dict, hash=False)
    saved_bytes_by_op: dict[str, int] = field(default_factory=dict, hash=False)
    recompute_pair_ops: frozenset[str] = frozenset()
    arena_peak_bytes: int = 0

    @property
    def fits(self) -> bool:
        peak = self.arena_peak_bytes if self.graph_fingerprint else self.peak_act_bytes
        return self.act_budget_bytes is None or peak <= self.act_budget_bytes


@dataclass(frozen=True, slots=True)
class InterconnectSpec:
    chips: int = 1
    mesh: tuple[int, ...] = (1,)
    intra_bw_gbs: float = 0.
    intra_latency_us: float = 0.
    inter_bw_gbs: float = 0.
    inter_latency_us: float = 0.
    intra_domain_size: int = 8
    topology: str = "ring"
    overlap_eff: float = .85


@dataclass(frozen=True, slots=True)
class ShardingPlan:
    dp: int = 1
    fsdp: int = 1
    tp: int = 1
    ep: int = 1
    pp: int = 1
    cp: int = 1
    zero_stage: int = 0
    offload_ema_to_host: bool = False
    hoist_loop_fsdp: bool = True
    pe6_sharding_mode: str = "expert_and_whole_matrix"
    comm_exposed_ms: float = 0.
    pp_bubble_frac: float = 0.


@dataclass(frozen=True, slots=True)
class GradTarget:
    weight_name: str
    canonical_weight: str
    grad_tensor: str
    accumulate: bool


@dataclass(frozen=True, slots=True)
class BackwardOp:
    """One VJP. grad_inputs are incoming cotangents, grad_outputs feed earlier VJPs."""
    op_id: str
    fwd_op_id: str
    op: OpKind | TrainingOp
    grad_inputs: tuple[str, ...]
    saved: tuple[str, ...]
    grad_outputs: tuple[str, ...]
    grad_weights: tuple[GradTarget, ...]
    remat_internal: bool = False
    detach_inputs: tuple[str, ...] = ()
    attrs: tuple = ()
    saved_residuals: tuple[TensorSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class OptimizerGroupSpec:
    bucket: str
    algo: str
    weights: tuple[str, ...]
    param_count: int
    state_bytes_per_param: float
    weight_bytes_per_param: int
    master_bytes_per_param: int
    ema_bytes_per_param: int
    pe6_blocks: tuple[tuple[int, int, int], ...] = ()  # (count, rows, cols)


@dataclass(frozen=True, slots=True)
class TrainingGraph:
    spec: ModelSpec
    batch_size: int
    seq_len: int
    forward_ops: tuple[OpNode, ...]
    loss: LossSpec
    backward_ops: tuple[BackwardOp, ...]
    saved_tensors: tuple[str, ...]
    grad_accum_map: tuple[tuple[str, tuple[str, ...]], ...]
    optimizer_groups: tuple[OptimizerGroupSpec, ...]
    total_params: int
    active_params: int
    canonical_weights: tuple[WeightSpec, ...]
    opt: OptimizerSpec = OptimizerSpec()


def _weight_roots(spec):
    weights = {w.name: w for p in spec.weight_packs for w in p.weights}
    roots = {}
    for name in weights:
        path = set()
        while name not in roots:
            require(name in weights and name not in path, "missing or cyclic tied weight")
            path.add(name)
            if weights[name].tied_to is None:
                break
            name = weights[name].tied_to
        roots.update(dict.fromkeys(path, roots.get(name, name)))
    return roots


def _forward_tape(spec, batch, length, loss, opt=None):
    require(all(type(i) is int and i > 0 for i in (batch, length, loss.chunk_size, loss.v_tile))
            and length <= spec.max_len and loss.kind == "chunked_ce" and loss.softcap >= 0
            and type(loss.ignore_index) is int, "invalid training dimensions or loss")
    require(type(loss.aux_losses) is tuple and all(x in ("fjepa", "load_balance") for x in loss.aux_losses)
            and len(set(loss.aux_losses)) == len(loss.aux_losses), "invalid auxiliary losses")
    ops = list(spec.ops)
    while ops and ops[-1].op in (OpKind.TreeVerifyCommit, OpKind.StochasticSelect, OpKind.ShortlistGather):
        ops.pop()
    require(ops and ops[-1].op is OpKind.Linear and len(ops[-1].outputs) == 1
            and ops[-1].outputs[0].shape[-1] == spec.vocab, "expected terminal vocabulary projection")
    head = ops.pop()
    attrs = dict(head.attrs)
    loss = replace(loss, softcap=loss.softcap or attrs["softcap"])
    attrs.update(chunk_size=loss.chunk_size, v_tile=loss.v_tile, softcap=loss.softcap,
                 ignore_index=loss.ignore_index)
    tape, balances = [], []
    codecs = {w.name: w.codec for p in spec.weight_packs for w in p.weights}
    for op in ops:
        # The grouped VJP widens both banks if either uses FP32/FP16 or optimizer keeps FP32 params.
        if op.op is OpKind.GroupedMoE and (
                (opt is not None and opt.param_dtype == "f32")
                or any(codecs[w] in ("f32", "fp16") for w in op.weights[:2])):
            op = replace(op, attrs=tuple(sorted(
                [(k, v) for k, v in op.attrs if k != "pair_dtype"] + [("pair_dtype", "f32")])))
        outputs = tuple(replace(t, shape=(batch, length, *t.shape[2:]), strides=(), space="auto")
                        for t in op.outputs)
        if "load_balance" in loss.aux_losses and op.op is OpKind.TopKRouter:
            balances.append(op.op_id + ".load_balance")
            outputs += (TensorSpec(balances[-1], "f32", ()),)
        if op.op is OpKind.EmbeddingLookup and len(op.weights) > 1:
            # The shared vocabulary table receives both input and head gradients.
            outputs += (TensorSpec("byte_features", "bf16", (spec.vocab, 128)),)
        tape.append(replace(op, outputs=outputs))
    # Auxiliary heads are terminal projections. Hidden tensors consumed by
    # the decoder or vocabulary head cannot double as auxiliary outputs.
    terminal = {t.name for op in tape if op.op is OpKind.Linear for t in op.outputs}
    terminal.difference_update(key for op in spec.ops for key in op.inputs)
    aux = ("jepa.predictions", "jepa.gates")
    if terminal.issuperset(aux) or "fjepa" in loss.aux_losses:
        targets = [t.name for op in tape for t in op.outputs
                   if t.name.endswith(".jepa_target") and t.shape[-1] == spec.d_model]
        require(terminal.issuperset(aux) and len(targets) == 1, "missing F-JEPA predictions, gates or target")
        tape = [replace(op, attrs=tuple(sorted((*op.attrs, ("fjepa", True)))))
                if op.op is OpKind.Linear and op.outputs[0].name in aux else op for op in tape]
        aux += (targets[0], "tokens")
        if "fjepa" not in loss.aux_losses:
            loss = replace(loss, aux_losses=(*loss.aux_losses, "fjepa"))
    else:
        aux = ()
    require(balances or "load_balance" not in loss.aux_losses, "load balance requires a router")
    # Preserve all projection segments on the fused op. A byte projection,
    # when present, follows the vocabulary matrices and optional bias.
    require(head.weights, "missing vocabulary projection")
    # The auxiliary matrix follows a one-dimensional bias. In a split
    # vocabulary projection, the second weight is another matrix.
    byte_projection = bool(attrs.get("bias") and len(head.weights) == 3 and any(
        w.name == head.weights[1] and len(w.shape) == 1 for p in spec.weight_packs for w in p.weights))
    require(len(head.weights) > int(byte_projection) + int(attrs.get("bias", False)),
            "missing vocabulary matrix")
    if byte_projection:
        aux += ("byte_features",)
    attrs.update(byte_projection=byte_projection, vocab=spec.vocab, fjepa="fjepa" in loss.aux_losses)
    tape.append(replace(head, op=TrainingOp.FusedLinearCrossEntropy, inputs=(*head.inputs, "labels", *aux, *balances),
                        outputs=(TensorSpec("loss", "f32", ()),), attrs=tuple(sorted(attrs.items()))))
    return tuple(tape), loss


def _fused_residuals(op, tensors):
    attrs = dict(op.attrs)
    out = op.outputs[0]
    # The loss is scalar. Its hidden input carries the concrete token axes.
    source = tensors.get(op.inputs[0]) if op.op is TrainingOp.FusedLinearCrossEntropy else out
    if source is None or len(source.shape) < 2:
        return ()
    axes = source.shape[:2]
    if op.op is OpKind.GQAAttention and "H" in attrs:
        suffix, dtype, shape = "lse", "f32", (*axes, attrs["H"])
    elif op.op is TrainingOp.FusedLinearCrossEntropy:
        suffix, dtype, shape = "ce_lse", "f32", axes
    elif op.op is OpKind.GroupedMoE and {"K", "f"} <= attrs.keys():
        suffix, dtype, shape = "moe_gu", attrs.get("pair_dtype", "bf16"), (*axes, attrs["K"], 2 * attrs["f"])
    else:
        return ()
    name = f"internal.{out.name}.{suffix}"
    while name in tensors:
        name = "_" + name
    return (TensorSpec(name, dtype, shape),)


def _reverse_tape(tape, roots):
    tensors = {t.name: t for op in tape for t in op.outputs}
    writes, backward, saved = {}, [], set()
    live = {"loss"}
    for op in reversed(tape):
        incoming = tuple("d." + t.name for t in op.outputs if t.name in live)
        if not incoming:
            # A deferred inference commit can be the sole user of a cache or journal.
            require(not op.weights, "trainable operation disconnected from loss")
            continue
        inputs = tuple(x for x in op.inputs if x in tensors)
        attrs = dict(op.attrs)
        fjepa = op.op is TrainingOp.FusedLinearCrossEntropy and attrs.get("fjepa", False)
        floating = tuple(x for i, x in enumerate(op.inputs)
                         if x in tensors and tensors[x].dtype.startswith(("f", "bf"))
                         and not (fjepa and i == 4))
        live.update(floating)
        op_id = "bwd." + op.op_id
        targets = []
        for name in op.weights:
            root = roots[name]
            hits = writes.setdefault(root, [])
            targets.append(GradTarget(name, root, "dw." + root, bool(hits)))
            hits.append(op_id)
        keep = inputs
        if (op.op is OpKind.KVQuantCommit or (op.op is OpKind.ElementwiseAct and attrs.get("op") == "add")
                or (op.op is OpKind.PositionalEncode and attrs.get("mode") != "rel_proj")):
            keep = ()
        if op.op is OpKind.TopKRouter:
            # Pin decisions independently. Keep inputs whenever weights,
            # score normalization or auxiliary loss need logits; producers
            # of x remain replayable before the VJP.
            need_inputs = (bool(targets) or attrs.get("norm") != "softmax_topk"
                           or bool(attrs.get("load_balance")) or len(op.outputs) > 2)
            keep = (inputs if need_inputs else ()) + tuple(t.name for t in op.outputs)
        elif op.op is OpKind.GQAAttention:
            keep += tuple(t.name for t in op.outputs)
        saved.update(keep)
        backward.append(BackwardOp(op_id, op.op_id, op.op, incoming, keep,
                                   tuple("d." + x for x in floating), tuple(targets),
                                   remat_internal=op.op in (TrainingOp.FusedLinearCrossEntropy,
                                                             OpKind.GatedDeltaNet, OpKind.GroupedMoE),
                                   detach_inputs=tuple(x for x in op.inputs if x not in floating),
                                   attrs=op.attrs, saved_residuals=_fused_residuals(op, tensors)))
    return (tuple(backward), tuple(x for x in tensors if x in saved),
            tuple((w, tuple(ids)) for w, ids in writes.items()))


_CONTROLS = (".gate_proj.weight", ".keys", ".scorer.weight", ".pred_proj.weight",
             ".z_q", ".z_k", ".z_v")
_LIVE = (".tok_emb.weight",
         ".lm_head.weight", ".gate_up", ".down", ".trunk_gate_up", ".trunk_down",
         ".q.weight", ".k.weight", ".v.weight", ".out.weight", ".dense_up.weight", ".dense_down.weight",
         ".query.weight")


def _bucket(w, opt, bank, tower):
    name = "." + w.name
    nowd = (len(w.shape) < 2 or w.repack_role in ("embedding", "lm_head", "ple_table")
            or name.endswith((".tok_emb.weight", ".lm_head.weight", ".bias", ".z_jepa",
                              "_dz_q", "_dz_k", "_dz_v")))
    if opt.kind != "adamw":
        if bank:
            return "split256_banks"
        if len(w.shape) == 2 and 1 not in w.shape and not nowd and not (
                opt.kind == "four_clock" and (tower or name.endswith(_CONTROLS))):
            return "muon_2d"
    return "adam_nowd" if nowd else "adam_decay"


def _inventory(spec, tape, roots, opt):
    used = {roots[x] for op in tape for x in op.weights}
    weights = tuple(w for p in spec.weight_packs for w in p.weights if w.name in used)
    banks = {}
    for op in tape:
        if op.op is OpKind.GroupedMoE:
            p = dict(op.attrs)
            for i, x in enumerate(op.weights[:2]):
                banks[roots[x]] = (i, p["E"], p["K"], p["f"])
    has_tower = any(w.name.startswith("io.") and "pos_emb" in w.name for w in weights)
    groups = {}
    total = inactive = 0
    for w in weights:
        count = math.prod(w.shape)
        total += count
        bank = banks.get(w.name)
        if bank:
            i, e, k, f = bank
            inactive += count // e * (e - k)
        bucket = _bucket(w, opt, bank, has_tower and w.name.startswith("io."))
        # Routed keeps the router query in FP32 to avoid rounding a live score.
        live = opt.param_dtype != "f32" and len(w.shape) in (2, 3) and not w.name.endswith(".query.weight") and (
            bank or ("." + w.name).endswith(_LIVE) or w.repack_role != "none")
        names, sizes, blocks = groups.setdefault((bucket, bool(live)), ([], [], []))
        names.append(w.name)
        sizes.append(count)
        if bucket == "split256_banks":
            blocks.append(((2 - i) * e, f, count // ((2 - i) * e * f)))
        elif bucket == "muon_2d":
            blocks.append((1, *w.shape))
    result = []
    for (bucket, live), (names, sizes, blocks) in groups.items():
        n = sum(sizes)
        v = sum(max(r, c) for _, r, c in blocks) if bucket == "muon_2d" else (0 if blocks else n)
        result.append(OptimizerGroupSpec(bucket, "muon_pe6" if blocks else "adamw", tuple(names), n,
                                         4 + 4 * v / n, 2 if live else 4, 4 if live else 0,
                                         4 * opt.ema_poles, tuple(blocks)))
    return weights, total, total - inactive, tuple(result)


def build_training_graph(spec, *, batch_size=1, seq_len=None, loss=LossSpec(), opt=OptimizerSpec(), registry=None) -> TrainingGraph:
    """Unroll visits, retaining their distinct SSA names and common weight owners."""
    length = spec.max_len if seq_len is None else seq_len
    _check_pure_descriptor((spec, loss, opt))
    roots = _weight_roots(spec)
    tape, loss = _forward_tape(spec, batch_size, length, loss, opt)
    backward, saved, writes = _reverse_tape(tape, roots)
    weights, total, active, groups = _inventory(spec, tape, roots, opt)
    graph = TrainingGraph(spec, batch_size, length, tape, loss, backward, saved, writes,
                          groups, total, active, weights, opt)
    verify_training_graph(graph, registry=registry)
    return graph


def verify_training_graph(graph: TrainingGraph, *, registry=None) -> None:
    """Re-prove the tape and its gradient, storage and update bindings."""
    _check_pure_descriptor(graph)
    require(type(graph) is TrainingGraph and type(graph.opt) is OptimizerSpec
            and type(graph.loss) is LossSpec, "invalid training descriptors")
    spec = graph.spec
    roots = _weight_roots(spec)
    # The inference verifier requires direct ties. Normalize chains locally.
    packs = tuple(replace(p, weights=tuple(replace(w, tied_to=roots[w.name]) if w.tied_to else w
                                           for w in p.weights)) for p in spec.weight_packs)
    verify_model_spec(replace(spec, weight_packs=packs), registry=registry)
    tape, loss = _forward_tape(spec, graph.batch_size, graph.seq_len, graph.loss, graph.opt)
    require(tape == graph.forward_ops and loss == graph.loss, "invalid forward SSA or loss")
    ids = [op.op_id for op in (*tape, *graph.backward_ops)]
    require(len(ids) == len(set(ids)), "duplicate training operation")
    produced = set()
    external = _INPUTS | {"labels"}
    for op in tape:
        require(all(x in external or x in produced for x in op.inputs), "invalid forward dominance")
        for out in op.outputs:
            require(out.name not in external and out.name not in produced and out.name not in roots,
                    "invalid training SSA redefinition")
            produced.add(out.name)
    require(set(graph.saved_tensors) <= produced, "invalid saved tensor")
    backward, saved, writes = _reverse_tape(tape, roots)
    require(backward == graph.backward_ops and writes == graph.grad_accum_map
            and saved == graph.saved_tensors, "invalid reverse dominance, saves or gradient accumulation")
    seen, gradients = set(), {"d.loss"}
    for op in graph.backward_ops:
        require(op.grad_inputs and set(op.grad_inputs) <= gradients, "missing incoming gradient")
        gradients.update(op.grad_outputs)
        for target in op.grad_weights:
            require(target.accumulate is (target.canonical_weight in seen), "invalid gradient write order")
            seen.add(target.canonical_weight)
    names = [w for group in graph.optimizer_groups for w in group.weights]
    require(len(names) == len(seen) and set(names) == seen, "optimizer coverage or duplicate weight")
    require(_inventory(spec, tape, roots, graph.opt) == (graph.canonical_weights, graph.total_params,
            graph.active_params, graph.optimizer_groups), "invalid optimizer inventory")


def _unique_names(names):
    return (type(names) is tuple and all(type(s) is str and s for s in names)
            and len(set(names)) == len(names))


@dataclass(frozen=True, slots=True)
class ProtectedRematPlan:
    """Identify graph operations that a replay schedule must never recompute."""
    remat: RematPlan
    protected_op_ids: tuple[str, ...]
    preserve_forward_backward_fidelity: bool = True
    preserve_routing_exact: bool = True
    forbid_effectful_replay: bool = True

    def __post_init__(self):
        require(type(self.remat) is RematPlan, "expected RematPlan")
        require(_unique_names(self.protected_op_ids), "invalid protected operation IDs")
        require(all(type(flag) is bool for flag in (
            self.preserve_forward_backward_fidelity, self.preserve_routing_exact,
            self.forbid_effectful_replay)), "expected boolean replay switches")


def default_protected_remat_ops(graph: TrainingGraph, *, preserve_routing_exact: bool = True) -> tuple[str, ...]:
    require(type(graph) is TrainingGraph and type(preserve_routing_exact) is bool,
            "expected training graph and boolean routing policy")
    protected = {TrainingOp.FusedLinearCrossEntropy, OpKind.GatedDeltaNet,
                 OpKind.RecurrentCell, OpKind.EmbeddingLookup, OpKind.StochasticSelect,
                 OpKind.TreeVerifyCommit}
    if preserve_routing_exact:
        protected.add(OpKind.TopKRouter)
    return tuple(op.op_id for op in graph.forward_ops
                 if op.state_writes or "rng" in op.inputs or op.op in protected)


def build_protected_remat_plan(graph: TrainingGraph, remat: RematPlan, *,
                               extra_protected_ops: tuple[str, ...] = (),
                               preserve_routing_exact: bool = True, registry=None) -> ProtectedRematPlan:
    require(_unique_names(extra_protected_ops), "invalid extra protected operation IDs")
    protected = set(default_protected_remat_ops(graph, preserve_routing_exact=preserve_routing_exact))
    protected.update(extra_protected_ops)
    ordered = tuple(op.op_id for op in graph.forward_ops if op.op_id in protected)
    require(len(ordered) == len(protected), "unknown protected operation")
    plan = ProtectedRematPlan(remat, ordered, preserve_routing_exact=preserve_routing_exact)
    verify_protected_remat_plan(graph, plan, registry=registry)
    return plan


def _verify_protected_remat_descriptor(plan: ProtectedRematPlan) -> None:
    require(type(plan) is ProtectedRematPlan, "expected ProtectedRematPlan")
    plan.__post_init__()
    remat = plan.remat
    require(type(remat.op_actions) is dict and type(remat.saved_bytes_by_op) is dict
            and type(remat.recompute_pair_ops) is frozenset
            and all(type(k) is str and type(v) is RematAction and v is not RematAction.OFFLOAD_STAGED
                    for k, v in remat.op_actions.items()), "unsupported or reserved remat action")
    require(all(type(k) is str and type(v) is int and v >= 0 for k, v in remat.saved_bytes_by_op.items())
            and all(type(k) is str for k in remat.recompute_pair_ops)
            and type(remat.arena_peak_bytes) is int and remat.arena_peak_bytes >= 0, "invalid remat accounting")
    # The descriptor verifier admits tuples only. Check every mapping entry
    # and the rest of the original descriptor through an immutable snapshot.
    snapshot = replace(remat, op_actions=tuple(remat.op_actions.items()),
                       saved_bytes_by_op=tuple(remat.saved_bytes_by_op.items()),
                       recompute_pair_ops=tuple(remat.recompute_pair_ops))
    _check_pure_descriptor(replace(plan, remat=snapshot))
    require(plan.preserve_forward_backward_fidelity and plan.forbid_effectful_replay,
            "unsafe replay policy")
    require(_unique_names(remat.recompute_op_ids) and _unique_names(remat.checkpoint_tensors),
            "invalid recompute or checkpoint names")
    require(set(plan.protected_op_ids).isdisjoint(remat.recompute_op_ids), "protected operation replay")
    require(all(remat.op_actions.get(key, RematAction.KEEP) is RematAction.KEEP
                for key in plan.protected_op_ids), "protected operation replay")


def _internal_residual_map(graph: TrainingGraph) -> dict[str, str]:
    """Derive private fused-kernel residuals matching checkpoint liveness."""
    labels = {t.name for op in graph.forward_ops for t in op.outputs}
    live_fwd = {op.fwd_op_id: op for op in graph.backward_ops}
    residuals = {}
    for op in graph.forward_ops:
        if op.op_id not in live_fwd:
            continue
        if op.op in (OpKind.GroupedMoE, OpKind.GatedDeltaNet):
            label = "internal." + op.outputs[0].name
        elif live_fwd[op.op_id].saved_residuals:
            label = live_fwd[op.op_id].saved_residuals[0].name
        else:
            continue
        while label in labels:
            label = "_" + label
        labels.add(label)
        residuals[op.op_id] = label
    return residuals


def required_internal_residuals(graph: TrainingGraph, *, registry=None) -> tuple[str, ...]:
    """Return private fused-kernel residual names required when not replayed."""
    verify_training_graph(graph, registry=registry)
    return tuple(_internal_residual_map(graph).values())


@dataclass(frozen=True, slots=True)
class KVIdentityProof:
    """Concrete operands for checking a training-time K/V alias, never a state write."""
    op_id: str
    op: OpNode
    inputs: tuple[TensorSpec, ...]


def _kv_identity(op, inputs):
    # The training kernel returns xs[:2]. Prove that this neither converts
    # elements nor observes or mutates persistent storage.
    if (type(op) is not OpNode or op.op is not OpKind.KVQuantCommit or op.weights
            or op.state_reads or op.state_writes or type(inputs) is not tuple
            or len(inputs) != 2 or len(op.outputs) != 2
            or not all(type(t) is TensorSpec for t in (*inputs, *op.outputs))):
        return False
    attrs = dict(op.attrs)
    codec = attrs.get("codec", "identity" if inputs == op.outputs else None)
    return (attrs.keys() <= {"codec", "ring_cap", "tree_path"} and attrs.get("ring_cap", 0) == 0
            and codec in ("bf16", "fp16", "f32", "identity", "none")
            and tuple(x.name for x in inputs) == op.inputs[:2]
            and all(x.shape == y.shape and x.dtype == y.dtype
                    and codec in (x.dtype, "identity", "none") for x, y in zip(inputs, op.outputs)))


def _verify_kv_proofs(commits, proofs):
    """Validate witnesses even when only commit IDs are available to a trace reader."""
    by_id = {}
    for proof in proofs:
        require(type(proof) is KVIdentityProof and type(proof.op_id) is str and proof.op_id not in by_id
                and _kv_identity(proof.op, proof.inputs) and proof.op_id == proof.op.op_id,
                "invalid K/V identity proof")
        by_id[proof.op_id] = proof
    for op in commits:
        name = op if type(op) is str else op.op_id
        require(name in by_id and (type(op) is str or by_id[name].op == op),
                f"missing or mismatched K/V identity proof for {name}")
    return by_id


def _simulate_revolve(actions, n, c, protected):
    """Shared trace induction. Return extra advances and inclusive slot lifetimes."""
    require(type(n) is type(c) is int and n > 0 and c > 0, "invalid Revolve dimensions")
    require(type(actions) is tuple and actions and actions[0] == RevolveAction("save_slot", 0, 0, 0),
            "missing initial restart slot")
    live, intervals = {}, []
    position = advances = 0
    remaining = n
    for step, action in enumerate(actions):
        require(type(action) is RevolveAction, "invalid Revolve descriptor")
        action.__post_init__()
        kind, i, j, slot = action.kind, action.visit_start, action.visit_stop, action.slot_idx
        require(j <= n and (kind == "turn" or not action.turn_recompute_ops),
                "invalid Revolve range or recompute list")
        if kind == "advance":
            require(position == i < j < remaining, "invalid advance")
            position = j
            advances += j - i
        elif kind == "turn":
            require(position == i == remaining - 1 and j == remaining, "invalid reverse turn order")
            require(protected.isdisjoint(action.turn_recompute_ops), "protected operation in turn")
            remaining -= 1
            position = None  # The consumed turn tape cannot seed another advance.
        else:
            require(i == j < n and slot < c, "invalid slot boundary")
            if kind == "save_slot":
                require(i == position and (slot != 0 or step == 0), "invalid slot save")
                if slot in live:
                    intervals.append((live[slot][1], step - 1, slot))
                live[slot] = i, step
            else:
                require(slot in live and live[slot][0] == i, "missing or stale restart slot")
                if kind == "restore_slot":
                    position = i
                else:
                    intervals.append((live.pop(slot)[1], step, slot))
    require(remaining == 0, "missing reverse turn")
    require(not live and actions[-1] == RevolveAction("drop_slot", 0, 0, 0), "leaked restart slot")
    return advances, intervals


def _verify_commit_inputs(graph, commits, metadata):
    witnesses = metadata.get("kv_identity_proofs", ())
    require(type(witnesses) is tuple, "invalid K/V identity proof list")
    proofs = _verify_kv_proofs(commits, witnesses)
    require(len(proofs) == len(commits), "unexpected K/V identity proof")
    tensors = {t.name: t for op in graph.forward_ops for t in op.outputs}
    for op in commits:
        require(proofs[op.op_id].inputs == tuple(tensors.get(x) for x in op.inputs[:2]),
                "K/V identity proof disagrees with training inputs")


def _revolve_visits(graph, protected):
    """Ordered replay work per visit. K/V aliases require separate witnesses."""
    return tuple(tuple(op.op_id for op in v.ops if op.op_id not in protected
                       and op.op not in (OpKind.KVQuantCommit, OpKind.TopKRouter))
                 for v in graph.spec.visits if v.ops)


def _advance_ids(visits, actions):
    for action in actions:
        if action.kind == "advance":
            for i in range(action.visit_start, action.visit_stop):
                yield from visits[i]


def _replay_op_ids(graph, remat):
    """Extra forward work only. Each turn already contributes one ordinary forward."""
    if not remat.revolve_actions:
        aliases = {p.op_id for p in dict(remat.segments).get("kv_identity_proofs", ())}
        yield from (key for key in remat.recompute_op_ids if key not in aliases)
        return
    visits = _revolve_visits(graph, set(default_protected_remat_ops(graph)))
    yield from _advance_ids(visits, remat.revolve_actions)


def _verify_revolve_plan(graph, remat, protected, available, internal_by_op):
    visits = [v for v in graph.spec.visits if v.ops]
    metadata = dict(remat.segments)
    require(metadata.get("ranges") == (), "Revolve requires empty native replay ranges")
    advances, _ = _simulate_revolve(remat.revolve_actions, len(visits),
                                    metadata.get("revolve_slots", len(visits)), protected)
    require(advances == metadata.get("revolve_advances", advances), "incorrect advance count")
    trunk = {op.op_id for v in visits for op in v.ops}
    commits = [op for op in graph.forward_ops if op.op_id in trunk and op.op is OpKind.KVQuantCommit]
    _verify_commit_inputs(graph, commits, metadata)

    # Advances and turns execute a whole visit with pinned values substituted
    # for protected producers. Validate the substitution in forward SSA order.
    expected = _revolve_visits(graph, protected)
    turn_ids = set()
    for action in remat.revolve_actions:
        if action.kind != "turn":
            continue
        names = action.turn_recompute_ops
        require(names == expected[action.visit_start], "incomplete or unordered Revolve turn")
        turn_ids.update(names)
    require(turn_ids.issuperset(remat.recompute_op_ids), "recompute outside Revolve turns")
    for op in graph.forward_ops:
        if op.op_id not in trunk:
            continue
        if op.op_id in protected or op.op is OpKind.TopKRouter:
            require(op.op_id not in turn_ids and all(t.name in available for t in op.outputs),
                    "missing pinned protected output or forbidden replay")
            continue
        require(op.op is not OpKind.TreeVerifyCommit and available.issuperset(op.inputs),
                f"invalid visit replay for {op.op_id}")
        available.update(t.name for t in op.outputs)
        if op.op_id in internal_by_op:
            available.add(internal_by_op[op.op_id])


_remat_verifier = None


def _register_remat_verifier(verifier):
    """The package root binds the arena verifier alongside the checkpoint solver."""
    global _remat_verifier
    if _remat_verifier is not None and _remat_verifier is not verifier:
        raise RuntimeError("checkpoint verifier already registered")
    _remat_verifier = verifier


def verify_protected_remat_plan(graph: TrainingGraph, plan: ProtectedRematPlan, *, registry=None) -> None:
    """Prove the backward saves and private residuals by forward induction over replay."""
    verify_training_graph(graph, registry=registry)
    _verify_protected_remat_descriptor(plan)
    required = default_protected_remat_ops(graph, preserve_routing_exact=plan.preserve_routing_exact)
    protected = set(plan.protected_op_ids)
    require(protected.issuperset(required) and protected <= {op.op_id for op in graph.forward_ops},
            "missing or unknown protected operation")
    remat = plan.remat
    require(remat.batch_size in (0, graph.batch_size) and remat.seq_len in (0, graph.seq_len),
            "remat dimensions disagree with training graph")
    if remat.graph_fingerprint:
        require(remat.graph_fingerprint == sha256(repr(graph).encode()).hexdigest(),
                "remat graph fingerprint mismatch")
    # Pruned schedules retain only an upper bound without a graph fingerprint.
    accounted = bool(remat.graph_fingerprint or remat.op_actions or remat.recompute_pair_ops
                     or remat.saved_bytes_by_op)
    if accounted:
        require(bool(remat.graph_fingerprint), "missing remat graph fingerprint")
        expected = dict.fromkeys((op.op_id for op in graph.forward_ops), RematAction.KEEP)
        for key in remat.recompute_op_ids:
            expected[key] = RematAction.REMAT_ONCE_TRANSIENT
        for action in remat.revolve_actions:
            require(type(action) is RevolveAction, "invalid Revolve descriptor")
            if action.kind == "turn":
                for key in action.turn_recompute_ops:
                    expected[key] = RematAction.REVOLVE_DROP
        require(remat.op_actions == expected, "remat actions disagree with replay schedule")
        require(remat.saved_bytes_by_op.keys() == expected.keys(), "missing or unknown remat storage owner")
        require(remat.recompute_pair_ops == frozenset(
            op.op_id for op in graph.forward_ops if op.op is OpKind.GroupedMoE
            and moe_recompute_pair_default(dict(op.attrs)["K"])), "invalid MoE pair replay")
    outputs = {t.name for op in graph.forward_ops for t in op.outputs}
    internal_by_op = _internal_residual_map(graph)
    internal_labels = set(internal_by_op.values())
    external = _INPUTS | {"labels"}
    require(all(name in outputs or name in external or name in internal_labels
                for name in remat.checkpoint_tensors), "unknown checkpoint tensor")
    replay = set(remat.recompute_op_ids)
    require(tuple(op.op_id for op in graph.forward_ops if op.op_id in replay) == remat.recompute_op_ids,
            "recompute operations must follow strict forward order")
    available = set(remat.checkpoint_tensors) | external
    if remat.revolve_actions:
        _verify_revolve_plan(graph, remat, protected, available, internal_by_op)
        replay = set()  # The visit induction already covered the replayed operations.
    else:
        metadata = dict(remat.segments)
        commits = [op for op in graph.forward_ops if op.op_id in replay and op.op is OpKind.KVQuantCommit]
        if commits or "kv_identity_proofs" in metadata:
            _verify_commit_inputs(graph, commits, metadata)
        if "ranges" in metadata:
            ranges = metadata["ranges"]
            n = len(graph.forward_ops)
            require(type(ranges) is tuple, "invalid replay ranges")
            prev = 0
            covered = set()
            fwd_index = {op.op_id: i for i, op in enumerate(graph.forward_ops)}
            rev_index = {b.fwd_op_id: n + k for k, b in enumerate(graph.backward_ops)}
            region_of = {}
            range_rev = []
            for r_idx, span in enumerate(ranges):
                require(type(span) is tuple and len(span) == 2
                        and type(span[0]) is int and type(span[1]) is int
                        and prev <= span[0] < span[1] <= n, "invalid or overlapping replay range")
                left, right = span
                prev = right
                revs = [rev_index[graph.forward_ops[k].op_id]
                        for k in range(left, right) if graph.forward_ops[k].op_id in rev_index]
                require(bool(revs), "replay range has no consuming VJP")
                range_rev.append(min(revs))
                for k in range(left, right):
                    covered.add(k)
                    region_of[k] = r_idx
            require(all(fwd_index[key] in covered for key in replay),
                    "replay operation outside declared ranges")
            if replay:
                require(bool(ranges), "nonempty replay requires declared ranges")
            pinned = set(remat.checkpoint_tensors) | external
            producer_rev = {}
            region_produced = [set() for _ in ranges]
            for i, op in enumerate(graph.forward_ops):
                if op.op_id not in replay:
                    continue
                r_idx = region_of[i]
                my_rev = range_rev[r_idx]
                for x in op.inputs:
                    if x in pinned or x in region_produced[r_idx]:
                        continue
                    require(x in producer_rev, f"missing replay input for {op.op_id}")
                    require(producer_rev[x] <= my_rev,
                            f"replay produces {x} after consuming VJP for {op.op_id}")
                names = [t.name for t in op.outputs]
                if op.op_id in internal_by_op:
                    names.append(internal_by_op[op.op_id])
                region_produced[r_idx].update(names)
                for name in names:
                    producer_rev[name] = my_rev
            for b in graph.backward_ops:
                my_rev = rev_index[b.fwd_op_id]
                needed = list(b.saved)
                if b.fwd_op_id in internal_by_op:
                    needed.append(internal_by_op[b.fwd_op_id])
                for name in needed:
                    if name in pinned:
                        continue
                    require(name in producer_rev and producer_rev[name] <= my_rev,
                            f"replay produces {name} after consuming VJP {b.fwd_op_id}")
    for op in graph.forward_ops:
        if op.op_id not in replay:
            continue
        require(not op.state_writes and op.op not in (OpKind.TopKRouter,
                OpKind.TreeVerifyCommit, TrainingOp.FusedLinearCrossEntropy),
                "effectful, routing or CE replay forbidden")
        require(available.issuperset(op.inputs), f"missing replay input for {op.op_id}")
        available.update(t.name for t in op.outputs)
        if op.op_id in internal_by_op:
            available.add(internal_by_op[op.op_id])
    require(available.issuperset(graph.saved_tensors), "backward saved tensor unavailable from checkpoints and replay")
    require(available.issuperset(internal_labels), "private internal residual unavailable from checkpoints and replay")
    if accounted:
        _remat_verifier(graph, remat)


def validate_remat_plan_legality(graph: TrainingGraph, plan: RematPlan, *, registry=None) -> None:
    """Validate action assignments and prove that all VJP inputs are available."""
    build_protected_remat_plan(graph, plan, registry=registry)


def _validate_remat_receipt(graph, remat):
    """Only legacy descriptors without a solver receipt may omit accounting."""
    if (getattr(remat, "graph_fingerprint", "") or getattr(remat, "saved_bytes_by_op", None)
            or isinstance(remat, RematPlan) and (remat.op_actions or remat.recompute_pair_ops)):
        require(isinstance(remat, RematPlan), "expected RematPlan for solver receipt")
        validate_remat_plan_legality(graph, remat)


def _matmul_flops(op, shapes, batch, length, *, backward=False):
    """Logical two-FLOP MACs, including only causal edges for attention."""
    p = dict(op.attrs)
    n = batch * length
    # A trainable product has two adjoints. Fixed inputs and detached
    # selection/target products below have one and zero respectively.
    factor = 2 if backward else 1
    mats = [(w, shapes[w]) for w in op.weights if len(shapes[w]) == 2]
    macs = sum(math.prod(shape) for _, shape in mats)
    if op.op is OpKind.GroupedMoE:
        products = sum(math.prod(shapes[w][1:]) for w in op.weights[:2])
        replay = math.prod(shapes[op.weights[0]][1:]) if backward and moe_recompute_pair_default(p["K"]) else 0
        return 2 * n * p["K"] * (factor * products + replay)
    if op.op is OpKind.Linear:
        # Some stream projections apply one matrix to C independent rows.
        if p.get("fjepa"):
            n = batch * (length // 4)  # One sampled query per stride.
        return factor * 2 * n * sum(t.shape[-1] for t in op.outputs) * mats[0][1][-1]
    if op.op is TrainingOp.FusedLinearCrossEntropy:
        d = mats[0][1][1]
        rows = p["vocab"]
        extra = math.prod(mats[-1][1]) if p["byte_projection"] else 0
        cost = 2 * rows * ((3 if backward else 1) * n * d + factor * extra)
        if p["fjepa"] and length >= 4:
            # Target basis, pending covariance and whitening are detached.
            # Only the 4 x 4 x 128 query receives a contrast gradient.
            if not backward:
                cost += 2 * n * 128 * (d + 2 * 128)
            block = min(length, 256)
            queries = batch * math.ceil(length / block) * (block // 4)
            cost += 2 * queries * 2048 * (block + 240 + 16)  # halo and anchors
        return cost
    if op.op in (OpKind.TopKRouter, OpKind.RecurrentCell,
                 OpKind.GatedLowRankMix, OpKind.HyperConnection):
        return factor * 2 * n * macs
    if op.op is OpKind.PositionalEncode and mats:
        return factor * 2 * n * op.outputs[0].shape[-1] * mats[0][1][-1]
    if op.op is OpKind.GatedDeltaNet:
        return factor * 6 * n * p["H_v"] * p["D_v"] * p["D_k"]
    if op.op in (OpKind.GQAAttention, OpKind.SparseIndexerAttention):
        window = min(length, p.get("window", 0) or p.get("budget", length))
        pairs = batch * (window * length - window * (window - 1) // 2)
        extra = 0
        if op.op is OpKind.SparseIndexerAttention:
            block = p["block_size"]
            q, r = divmod(length - window, block)
            # Beyond the full-block budget the unfinished tail stays visible.
            pairs += batch * (q * block * (block - 1) // 2 + r * (r + 1) // 2)
            if not backward:
                scores = (length - window) * (window // block) + block * q * (q - 1) // 2 + q * (r + 1)
                extra = 2 * batch * p["index_heads"] * p["index_dim"] * scores
        return factor * (2 * n * macs + 4 * pairs * p["H"] * p["HD"]) + extra
    if op.op is OpKind.EmbeddingLookup:
        # The byte tower spans 24 positions per vocabulary item. Numeric
        # features are projected per token.
        cost = 0
        for name, shape in mats:
            if name.endswith((".p_num.weight", ".cnt_emb.weight", ".flags_proj.weight")):
                rows = n if name.endswith(".p_num.weight") else p["vocab"]
            elif name.endswith((".pw.weight", ".pool.weight", ".p_in.weight")):
                rows = factor * p["vocab"] * (24 if name.endswith(".pw.weight") else 1)
            else:
                continue
            cost += 2 * rows * math.prod(shape)
        return cost
    return 0


def analytical_training_flops(graph: TrainingGraph, remat=None) -> dict:
    """Count logical GEMMs. CE replays logits during backward. PE6 is separate.

    vector_ops counts scalar result elements of non-GEMM primitives, independent
    of instruction selection. total_model_flops excludes the optimizer.
    """
    shapes = {w.name: w.shape for pack in graph.spec.weight_packs for w in pack.weights}
    costs = {op.op_id: _matmul_flops(op, shapes, graph.batch_size, graph.seq_len)
             for op in graph.forward_ops}
    fwd = sum(costs.values())
    bwd = sum(_matmul_flops(op, shapes, graph.batch_size, graph.seq_len, backward=True)
              for op in graph.forward_ops)
    extra = sum(costs[key] for key in _replay_op_ids(graph, remat)) if remat else 0
    vector = sum(math.prod(t.shape) for op in graph.forward_ops if not costs[op.op_id] for t in op.outputs)
    pe6 = 0
    for group in graph.optimizer_groups:
        for count, rows, cols in group.pe6_blocks:
            short, long = sorted((rows, cols))
            pe6 += count * graph.opt.pe6_steps * 2 * short**2 * (2 * long + short)
    return dict(fwd_matmul_flops=fwd, bwd_matmul_flops=bwd, remat_matmul_flops=extra,
                opt_pe6_flops=pe6, vector_ops=vector, total_model_flops=fwd + bwd + extra)


_PE6_COEFFS = (
    (8.28721201814563 / 1.01, -23.595886519098837 / 1.01**3, 17.300387312530933 / 1.01**5),
    (4.107059111542203 / 1.01, -2.9478499167379106 / 1.01**3, 0.5448431082926601 / 1.01**5),
    (3.9486908534822946 / 1.01, -2.908902115962949 / 1.01**3, 0.5518191394370137 / 1.01**5),
    (3.3184196573706015 / 1.01, -2.488488024314874 / 1.01**3, 0.51004894012372 / 1.01**5),
    (2.300652019954817 / 1.01, -1.6689039845747493 / 1.01**3, 0.4188073119525673 / 1.01**5),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
)


@dataclass(frozen=True, slots=True)
class MuonPE6ScheduleSpec:
    """Static polynomial, operand precision and acceptance limits for Muon."""
    steps: int = 6
    coeffs: tuple[tuple[float, float, float], ...] = _PE6_COEFFS
    operand_dtype: str = "bf16_split_fp32"
    norm_safety_factor: float = 1.01
    norm_eps: float = 1e-7
    short_gram_orientation: bool = True
    max_spectral_err: float = .05
    max_orthogonality_err: float = .1
    reject_nonfinite_transaction: bool = True

    def __post_init__(self):
        require(type(self.steps) is int and 1 <= self.steps <= 6, "invalid PE6 steps")
        require(type(self.coeffs) is tuple and len(self.coeffs) == self.steps and all(
            type(row) is tuple and len(row) == 3 and all(type(v) is float and math.isfinite(v)
                                                       for v in row) for row in self.coeffs),
            "expected one finite PE6 coefficient triple per step")
        require(type(self.operand_dtype) is str and self.operand_dtype in (
            "bf16_split_fp32", "tf32_rtz_fp32", "fp32", "fp64"), "invalid PE6 operand dtype")
        require(all(type(x) is float and math.isfinite(x) and x > 0
                    for x in (self.norm_safety_factor, self.norm_eps)), "invalid PE6 normalization")
        require(all(type(x) is float and math.isfinite(x) and x >= 0
                    for x in (self.max_spectral_err, self.max_orthogonality_err)), "invalid PE6 error limit")
        require(type(self.short_gram_orientation) is bool and type(self.reject_nonfinite_transaction) is bool,
                "expected boolean PE6 switches")


def verify_muon_pe6_schedule(spec: MuonPE6ScheduleSpec, *, graph: TrainingGraph | None = None) -> None:
    _check_pure_descriptor(spec)
    require(type(spec) is MuonPE6ScheduleSpec, "expected MuonPE6ScheduleSpec")
    spec.__post_init__()
    require(spec.coeffs == _PE6_COEFFS[:spec.steps], "noncanonical PE6 coefficients")
    require(spec.short_gram_orientation and spec.reject_nonfinite_transaction,
            "PE6 requires short Gram orientation and nonfinite transaction rejection")
    require(spec.norm_safety_factor == 1.01 and spec.norm_eps == 1e-7, "noncanonical PE6 normalization")
    if graph is not None:
        verify_training_graph(graph)
        require(graph.opt.kind in ("muon_pe6", "four_clock"),
                "PE6 schedule requires a Muon-enabled optimizer")
        require(type(graph.opt.pe6_steps) is int and graph.opt.pe6_steps == spec.steps,
                "PE6 steps disagree with training graph")
        muon_blocks = 0
        for group in graph.optimizer_groups:
            require(all(type(n) is int and n > 0 for block in group.pe6_blocks for n in block),
                    "invalid PE6 block count or dimensions")
            if group.algo == "muon_pe6":
                muon_blocks += len(group.pe6_blocks)
        require(muon_blocks > 0, "training graph has no Muon PE6 matrix inventory")


def pe6_orthogonalize_np(blocks, *, steps=6, active_mask=None):
    """Six quintic Newton-Schulz iterations, always forming the shorter Gram."""
    x = np.asarray(blocks, dtype=np.float64)
    require(x.ndim >= 2 and steps in range(1, 7), "invalid PE6 dimensions or steps")
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.swapaxes(-1, -2)
    norm = np.linalg.norm(x, axis=(-2, -1), keepdims=True)
    valid = np.isfinite(norm) & (norm > 0)
    if active_mask is not None:
        valid &= np.asarray(active_mask, bool).reshape(valid.shape)
    x = np.divide(x, norm * 1.01 + 1e-7, out=np.zeros_like(x), where=valid)
    for a, b, c in _PE6_COEFFS[:steps]:
        gram = x @ x.swapaxes(-1, -2)
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.swapaxes(-1, -2) if tall else x


def verify_pe6_orthogonality(blocks, *, spec: MuonPE6ScheduleSpec | None = None,
                             active_mask=None) -> dict:
    """Measure the FP64 polynomial on active nonzero matrices only."""
    if spec is None:
        spec = MuonPE6ScheduleSpec()
    verify_muon_pe6_schedule(spec)
    x = np.asarray(blocks, dtype=np.float64)
    require(x.ndim >= 2 and min(x.shape[-2:]) > 0, "invalid PE6 dimensions")
    require(np.isfinite(x).all(), "nonfinite PE6 operand transaction rejected")
    active = np.any(x != 0, axis=(-2, -1)).reshape(-1)
    if active_mask is not None:
        mask = np.asarray(active_mask, dtype=bool)
        require(mask.size == active.size, "invalid PE6 mask size")
        active &= mask.reshape(-1)
    y = pe6_orthogonalize_np(x, steps=spec.steps, active_mask=active_mask)
    yt = pe6_orthogonalize_np(x.swapaxes(-1, -2), steps=spec.steps, active_mask=active_mask)
    require(np.isfinite(y).all() and np.isfinite(yt).all(), "nonfinite PE6 result")
    transposed = yt.swapaxes(-1, -2)
    require(np.allclose(y, transposed, atol=1e-12, rtol=1e-12), "PE6 transpose equivariance failed")
    flat = y.reshape(-1, *x.shape[-2:])
    require(not np.any(flat[~active]), "inactive or zero PE6 block changed")
    sv_err = orth_err = 0.
    if active.any():
        u = flat[active]
        if u.shape[-2] > u.shape[-1]:
            u = u.swapaxes(-1, -2)
        sv_err = float(np.max(np.abs(np.linalg.svd(u, compute_uv=False) - 1.)))
        residual = u @ u.swapaxes(-1, -2) - np.eye(u.shape[-2])
        orth_err = float(np.max(np.linalg.norm(residual, ord=2, axis=(-2, -1))))
        require(sv_err <= spec.max_spectral_err, "PE6 spectral error exceeds limit")
        require(orth_err <= spec.max_orthogonality_err, "PE6 orthogonality error exceeds limit")
    return dict(max_sv_err=sv_err, max_orth_err=orth_err, active_blocks=int(active.sum()),
                zero_blocks=int((~active).sum()),
                transpose_max_abs_diff=float(np.max(np.abs(y - transposed), initial=0.)))


def adamw_step_np(w, grad, m, v, step, *, lr=.003, weight_decay=.035, beta1=.9, beta2=.95, eps=1e-8):
    """Return (weight, first moment, second moment) at zero-based step."""
    w, grad, m, v = (np.asarray(x, np.float64) for x in (w, grad, m, v))
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * grad**2
    u = (m / (1 - beta1**(step + 1))) / (np.sqrt(v / (1 - beta2**(step + 1))) + eps)
    return w * (1 - lr * weight_decay) - lr * u, m, v


def muon_step_np(w, grad, m, v, *, lr=.003, weight_decay=.035, beta_muon=.95, eps=1e-8, steps=6):
    """Return updated matrix, momentum and long-axis variance."""
    w, grad, m, v = (np.asarray(x, np.float64) for x in (w, grad, m, v))
    m = beta_muon * m + grad
    u = pe6_orthogonalize_np(grad + beta_muon * m, steps=steps)
    axis = -1 if u.shape[-2] >= u.shape[-1] else -2
    v = .95 * v + .05 * np.mean(u**2, axis=axis)
    u /= np.expand_dims(np.sqrt(v) + eps, axis)
    u *= math.sqrt(u.shape[-2]) / np.maximum(np.linalg.norm(u, axis=(-2, -1), keepdims=True), eps)
    return w * (1 - lr * weight_decay) - lr * u, m, v


def _expert_step(w, grad, m, counts, down, step, rate, opt):
    e, rows, cols = w.shape
    require(counts.shape == (e,), "one count per expert required")
    active = (counts >= .25)[:, None, None]
    phase = min(1., step / opt.fourclock_breakin) if opt.fourclock_breakin else 1.
    phi = .5 * (1 + math.cos(math.pi * phase))
    rate *= 1 - .75 * phi
    g = grad * active
    m = m * np.where(active, opt.beta_muon, 1 - .1 * phi) + g
    u = g + opt.beta_muon * m
    blocks = u.swapaxes(1, 2) if down else u.reshape(2 * e, rows // 2, cols)
    direction = pe6_orthogonalize_np(blocks, steps=opt.pe6_steps)
    direction = direction.swapaxes(1, 2) if down else direction.reshape(w.shape)
    width = rows if down else cols
    scale = math.sqrt(width / 512) if opt.mup_width_scale else 1.
    new = w * (1 - rate * opt.weight_decay) - rate * (scale if down else 1 / scale) * direction
    return np.where(active, new, w), m, active


def hybrid_optimizer_step_np(params, grads, state=None, *, graph=None, opt=None, counts=None, loss=0., lr=None):
    """Return (new_params, new_state, metrics) without mutating caller arrays.

    Inputs are canonical name mappings. Counts may be an array for one bank
    or keyed by weight name or bank prefix. Omission means all experts active.
    State contains step, m, v and a tuple of EMA mappings. Math remains FP64.
    """
    opt = opt or (graph.opt if graph is not None else OptimizerSpec())
    lr = opt.lr if lr is None else float(lr)
    state = {} if state is None else state
    step = state.get("step", 0)
    require(set(params) == set(grads) and step >= 0, "gradient coverage or step mismatch")
    if graph is not None:
        inventory = graph.canonical_weights
        require({w.name: w.shape for w in inventory} == {k: np.shape(x) for k, x in params.items()},
                "parameter inventory mismatch")
    else:
        inventory = tuple(WeightSpec(name, np.shape(w), "f32") for name, w in params.items())
    buckets = {}
    if graph is not None and graph.opt == opt:
        buckets = {w: g.bucket for g in graph.optimizer_groups for w in g.weights}
    bank_down = {}
    if graph is not None:
        roots = _weight_roots(graph.spec)
        for op in graph.forward_ops:
            if op.op is OpKind.GroupedMoE:
                bank_down.update((roots[name], bool(i)) for i, name in enumerate(op.weights[:2]))
    else:
        for name, w in params.items():
            if np.ndim(w) == 3 and name.split(".")[-1] in ("gate_up", "down", "gu"):
                bank_down[name] = name.endswith("down")
    tower = any("byte_tower." in name for name in params)
    gs = {k: np.asarray(g, np.float64) for k, g in grads.items()}
    require(all(gs[k].shape == np.shape(params[k]) for k in gs), "gradient shape mismatch")
    with np.errstate(over="ignore", invalid="ignore"):
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in gs.values()))
    scale = min(1., opt.max_norm / max(norm, 1e-6))
    metrics = dict(finite=False, grad_norm=norm, grad_scale=scale)
    if not all(map(math.isfinite, (norm, loss, lr))):
        return params, state, metrics
    alpha = 5 * math.sqrt(min(10., max(1., opt.lr / max(lr, 1e-8)))) / (step + 11)
    poles = tuple({} for _ in range(opt.ema_poles))
    old_ema = state.get("ema", (params,) * opt.ema_poles)
    result, moment, variance = {}, {}, {}
    for weight in inventory:
        name = weight.name
        w = np.asarray(params[name], np.float64)
        m = np.asarray(state.get("m", {}).get(name, np.zeros_like(w)), np.float64)
        g = gs[name] * scale
        bucket = buckets.get(name) or _bucket(weight, opt, name in bank_down, tower and name.startswith("io."))
        rate = lr / math.sqrt(3) if name.startswith("loop.") else lr
        if weight.repack_role == "embedding" or name.endswith("tok_emb.weight"):
            rate *= opt.emb_lr_scale
        if opt.mup_width_scale and name.endswith(".query.weight"):
            rate *= math.sqrt(512 / w.shape[-1])
        if opt.mup_width_scale and name.endswith((".gate_proj.weight", ".gate_proj.bias")):
            rate *= 512 / params[name.rsplit(".", 1)[0] + ".weight"].shape[-1]
        active = True
        if bucket == "split256_banks":
            c = counts
            if isinstance(c, dict):
                c = c.get(name, c.get(name.rpartition(".")[0]))
            c = np.ones(len(w)) if c is None else np.asarray(c)
            if not np.all(np.isfinite(c)):
                return params, state, metrics
            new, m, active = _expert_step(w, g, m, c, bank_down[name], step, rate, opt)
        elif bucket == "muon_2d":
            v = state.get("v", {}).get(name, np.zeros(max(w.shape)))
            new, m, variance[name] = muon_step_np(w, g, m, v, lr=rate, weight_decay=opt.weight_decay,
                                                  beta_muon=opt.beta_muon, eps=opt.eps, steps=opt.pe6_steps)
        else:
            v = state.get("v", {}).get(name, np.zeros_like(w))
            wd = 0. if bucket == "adam_nowd" else opt.weight_decay
            new, m, variance[name] = adamw_step_np(w, g, m, v, step, lr=rate, weight_decay=wd,
                                                   beta1=opt.beta1, beta2=opt.beta2, eps=opt.eps)
        result[name], moment[name] = new, m
        for i, pole in enumerate(poles):
            prev = old_ema[i][name]
            pole[name] = prev + min(1., alpha / (1 + 2 * i)) * active * (new - prev)
    if any(not np.isfinite(x).all() for values in (result, moment, variance, *poles) for x in values.values()):
        return params, state, metrics
    metrics["finite"] = True
    return result, dict(step=step + 1, m=moment, v=variance, ema=poles), metrics


# NumPy reference kernels


def _sum_to(x, shape):
    """Undo broadcasting, including batch axes of a shared projection."""
    if x.ndim > len(shape):
        x = x.sum(tuple(range(x.ndim - len(shape))))
    axes = tuple(i for i, (m, n) in enumerate(zip(x.shape, shape)) if n == 1 and m != n)
    return x.sum(axes, keepdims=True) if axes else x


def _adjoint(g, factor):
    """An inactive edge contributes zero even when its local derivative is NaN."""
    out = np.zeros(np.broadcast_shapes(g.shape, factor.shape))
    return np.multiply(g, factor, out=out, where=g != 0.)


def _masked_matmul(g, factor):
    """A zero coefficient excludes its source even when that source is nonfinite."""
    bad = ~np.isfinite(factor)
    if not bad.any():
        return g @ factor
    return np.where((g != 0.) @ bad, np.nan, g @ np.where(bad, 0., factor))


def _softplus_np(x):
    # Unlike logaddexp, this stable form propagates NaN without signalling
    # an invalid operation on rows that a later causal mask may discard.
    return np.maximum(x, 0.) + np.log1p(np.exp(-np.abs(x)))


class _Var:
    """An ephemeral FP64 primal with one local analytical pullback."""
    __slots__ = ("data", "parents", "pullback", "discrete")
    __array_priority__ = 1000

    def __init__(self, value, parents=(), pullback=None, *, discrete=False):
        self.data = np.asarray(value, np.float64)
        self.parents = parents
        self.pullback = pullback
        self.discrete = discrete

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def T(self):
        return self.transpose()

    def __getitem__(self, index):
        def scatter(g):
            out = np.zeros_like(self.data)
            np.add.at(out, index, g)
            return (out,)
        return _Var(self.data[index], (self,), scatter)

    def __add__(self, other):
        other = _var(other)
        return _Var(self.data + other.data, (self, other), lambda g: (g, g))

    __radd__ = __add__

    def __neg__(self):
        return self * -1.

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = _var(other)
        return _Var(self.data * other.data, (self, other),
                    lambda g: (_adjoint(g, other.data), _adjoint(g, self.data)))

    __rmul__ = __mul__

    def __pow__(self, power):
        if power == 0:
            return _Var(np.ones_like(self.data))
        return _Var(self.data ** power, (self,), lambda g: (_adjoint(g, power * self.data ** (power - 1)),))

    def __truediv__(self, other):
        return self * (_var(other) ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)

    def __matmul__(self, other):
        other = _var(other)
        if self.ndim == 1:
            return (self[None] @ other)[..., 0, :] if other.ndim > 1 else (self * other).sum()
        if other.ndim == 1:
            return (self @ other[:, None])[..., 0]
        return _Var(self.data @ other.data, (self, other),
                    lambda g: (_masked_matmul(g, other.data.swapaxes(-1, -2)),
                               _masked_matmul(g.swapaxes(-1, -2), self.data).swapaxes(-1, -2)))

    def __rmatmul__(self, other):
        return _var(other) @ self

    def reshape(self, *shape):
        return _Var(self.data.reshape(*shape), (self,), lambda g: (g.reshape(self.shape),))

    def transpose(self, *axes):
        order = axes[0] if axes and isinstance(axes[0], tuple) else axes
        inverse = np.argsort(np.array(order) % self.ndim) if order else None
        return _Var(self.data.transpose(*axes), (self,), lambda g: (g.transpose(inverse),))

    def swapaxes(self, i, j):
        return _Var(self.data.swapaxes(i, j), (self,), lambda g: (g.swapaxes(i, j),))

    def sum(self, axis=None, keepdims=False):
        def expand(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, self.shape),)
        return _Var(self.data.sum(axis, keepdims=keepdims), (self,), expand)

    def mean(self, axis=None, keepdims=False):
        s = self.sum(axis, keepdims)
        n = self.data.size if axis is None else math.prod(self.shape[i] for i in np.atleast_1d(axis))
        return s * (1. / n if n else np.nan)

    def cumsum(self, axis):
        def suffix(g):
            return (np.flip(np.flip(g, axis).cumsum(axis), axis).reshape(self.shape),)
        return _Var(self.data.cumsum(axis), (self,), suffix)

    def _unary(self, value, derivative):
        return _Var(value, (self,), lambda g: (_adjoint(g, derivative),))

    def exp(self):
        y = np.exp(self.data)
        return self._unary(y, y)

    def log(self):
        return self._unary(np.log(self.data), 1 / self.data)

    def sin(self):
        return self._unary(np.sin(self.data), np.cos(self.data))

    def cos(self):
        return self._unary(np.cos(self.data), -np.sin(self.data))

    def tanh(self):
        y = np.tanh(self.data)
        return self._unary(y, 1 - y * y)

    def sigmoid(self):
        y = np.exp(-_softplus_np(-self.data))
        return self._unary(y, y * (1 - y))

    def softplus(self):
        return self._unary(_softplus_np(self.data), np.exp(-_softplus_np(-self.data)))

    def _normalization(self, axis):
        # Keep the large common offset separate from the log partition.
        # An entirely masked row has log mass -inf and zero probabilities.
        peak = self.data.max(axis, keepdims=True, initial=-np.inf)
        shift = np.where(np.isfinite(peak), peak, 0.)
        shifted = self.data - shift
        bad = np.isnan(peak) | np.isposinf(peak)
        if bad.any():
            shifted = np.where(bad, 0., shifted)
        log_z = np.logaddexp.reduce(shifted, axis=axis, keepdims=True)
        log_z = np.where(bad, np.nan, log_z)
        p = np.exp(shifted - np.where(np.isneginf(log_z), 0., log_z))
        return shift + log_z, p

    def logsumexp(self, axis=-1, keepdims=False):
        lse, p = self._normalization(axis)
        return _Var(lse if keepdims else np.squeeze(lse, axis), (self,),
                    lambda g: (_adjoint(g.reshape(lse.shape), p),))

    def softmax(self, axis=-1):
        _, p = self._normalization(axis)
        return _Var(p, (self,), lambda g: (_adjoint(g - _adjoint(g, p).sum(axis, keepdims=True), p),))


def _var(x):
    return x if isinstance(x, _Var) else _Var(x)


def _where(mask, x, y):
    x, y = _var(x), _var(y)
    return _Var(np.where(mask, x.data, y.data), (x, y),
                lambda g: (np.where(mask, g, 0.), np.where(mask, 0., g)))


def _cat(xs, axis=-1):
    xs = tuple(map(_var, xs))
    ends = np.cumsum([x.shape[axis] for x in xs])[:-1]
    return _Var(np.concatenate([x.data for x in xs], axis), xs, lambda g: np.split(g, ends, axis))


def _stack(xs, axis=0):
    xs = tuple(map(_var, xs))
    return _Var(np.stack([x.data for x in xs], axis), xs, lambda g: np.moveaxis(g, axis, 0))


def _rms(x, eps=1e-6):
    return x * ((x * x).mean(-1, True) + eps) ** -.5


def _tuple_result(y):
    return tuple(map(_var, y)) if isinstance(y, (list, tuple)) else (_var(y),)


def _backward(inputs, outputs, cotangents):
    # Iterative postorder supports long recurrent chains. Each VJP runs once
    # after all consumers, including uses of tied weights, have contributed.
    order, seen = [], set()
    pending = [(x, False) for x in outputs]
    while pending:
        x, ready = pending.pop()
        if ready:
            order.append(x)
        elif x not in seen:
            seen.add(x)
            pending.append((x, True))
            pending.extend((p, False) for p in x.parents)
    grads = {}

    def add(x, g):
        g = _sum_to(np.asarray(g, np.float64), x.shape)
        grads[x] = grads[x] + g if x in grads else g

    for y, c in zip(outputs, cotangents, strict=True):
        add(y, np.broadcast_to(c, y.shape))
    for y in reversed(order):
        if y.parents:
            for x, dx in zip(y.parents, y.pullback(grads.pop(y)), strict=True):
                add(x, dx)
    return tuple(grads[x] if x in grads else np.zeros_like(x.data) for x in inputs)


def vjp_numpy(fn, *args, cotangent=None):
    """Evaluate fn on FP64 variables and pull back a cotangent (default all ones)."""
    xs = tuple(_Var(x) for x in args)
    result = fn(*xs)
    ys = _tuple_result(result)
    if cotangent is None:
        cotangent = (1.,) * len(ys)
    elif not isinstance(cotangent, tuple):
        cotangent = (cotangent,)
    data = tuple(y.data for y in ys)
    return (data if isinstance(result, (list, tuple)) else data[0]), _backward(xs, ys, cotangent)


@dataclass(frozen=True, slots=True)
class VTiledLinearCESpec:
    """Logical bounds on a chunk of token rows and a tile of vocabulary columns."""
    batch_tokens: int
    d_model: int
    vocab_size: int
    chunk_size: int = 512
    v_tile: int = 4096
    softcap: float = 0.
    ignore_index: int = -100
    forbid_full_logit_materialization: bool = True
    lse_accum_dtype: str = "f32"
    logit_dtype: str = "f32"
    max_lse_abs_err: float = 2e-5
    max_grad_rel_l2: float = 1e-3

    def __post_init__(self):
        require(all(type(n) is int and n > 0 for n in (
            self.batch_tokens, self.d_model, self.vocab_size, self.chunk_size, self.v_tile)),
            "invalid tiled CE dimensions")
        require(type(self.ignore_index) is int, "expected integer CE ignore_index")
        require(type(self.forbid_full_logit_materialization) is bool, "expected boolean CE materialization flag")
        require(type(self.lse_accum_dtype) is str and self.lse_accum_dtype in ("f32", "f64"),
                "invalid CE LSE accumulation dtype")
        require(type(self.logit_dtype) is str and self.logit_dtype in ("bf16", "f32", "f64"),
                "invalid CE logit storage dtype")
        require(all(type(v) is float and math.isfinite(v) and v >= 0 for v in (
            self.softcap, self.max_lse_abs_err, self.max_grad_rel_l2)), "invalid tiled CE scalars")

    @property
    def num_v_tiles(self) -> int:
        return (self.vocab_size + self.v_tile - 1) // self.v_tile

    @property
    def effective_chunk(self) -> int:
        return min(self.batch_tokens, self.chunk_size)

    @property
    def effective_v_tile(self) -> int:
        return min(self.vocab_size, self.v_tile)

    @property
    def max_tile_logit_elements(self) -> int:
        return self.effective_chunk * self.effective_v_tile

    @property
    def full_logit_elements(self) -> int:
        return self.batch_tokens * self.vocab_size


def verify_vtiled_linear_ce_spec(spec: VTiledLinearCESpec, *, graph: TrainingGraph | None = None) -> None:
    _check_pure_descriptor(spec)
    require(type(spec) is VTiledLinearCESpec, "expected VTiledLinearCESpec")
    spec.__post_init__()
    if spec.forbid_full_logit_materialization:
        require(spec.vocab_size > 1 and spec.v_tile < spec.vocab_size
                and spec.max_tile_logit_elements < spec.full_logit_elements,
                "full CE logit materialization forbidden")
    if graph is not None:
        verify_training_graph(graph)
        loss = graph.loss
        require((spec.batch_tokens, spec.d_model, spec.vocab_size, spec.chunk_size, spec.v_tile,
                 spec.softcap, spec.ignore_index) == (
                     graph.batch_size * graph.seq_len, graph.spec.d_model, graph.spec.vocab,
                     loss.chunk_size, loss.v_tile, loss.softcap, loss.ignore_index),
                "tiled CE specification disagrees with training graph")


def linear_ce_numpy(x, w, labels, bias=None, *, chunk_size=512, v_tile=4096,
                    softcap=0., ignore_index=-100, vocab=None):
    """Online softcap CE. Save a peak and log partition per row, then replay tiles for the VJP."""
    x, w = _var(x), _var(w)
    bias = None if bias is None else _var(bias)
    if x.ndim < 1 or w.ndim != 2 or min(w.shape) <= 0 or not x.shape[-1] or x.shape[-1] % w.shape[1]:
        raise ValueError("Invalid CE projection")
    classes, width = w.shape
    streams = x.shape[-1] // width
    if vocab is None:
        vocab = classes * streams
    if vocab != classes * streams or (bias is not None and bias.shape != (classes,)):
        raise ValueError("Invalid CE vocabulary or bias")
    rows = x.data.reshape(-1, x.shape[-1])
    targets = _var(labels).data.ravel()
    live = targets != ignore_index
    if chunk_size <= 0 or v_tile <= 0 or softcap < 0 or len(targets) != len(rows):
        raise ValueError("Invalid CE geometry")
    if np.any(live & ((targets < 0) | (targets >= vocab) | (targets != np.floor(targets)))):
        raise ValueError("Invalid CE label")
    targets = targets.astype(np.intp)
    count = max(1, int(live.sum()))
    peaks = np.full(len(rows), -np.inf)
    totals = np.zeros(len(rows))
    gold = np.zeros(len(rows))

    def tiles():
        for start in range(0, len(rows), chunk_size):
            r = slice(start, start + chunk_size)
            # A zero logit adjoint cannot cancel a NaN hidden row in dW.
            hidden = np.where(live[r, None], rows[r], 0.)
            # Bound even a tiny fixture to less than a full vocabulary matrix.
            tile = min(v_tile, max(1, (vocab + 1) // 2))
            # Shared matrices repeat in stream-major vocabulary order. Replay
            # each slice against its own hidden features and accumulate dW.
            for stream in range(streams):
                features = slice(stream * width, (stream + 1) * width)
                for j in range(0, classes, tile):
                    c = slice(j, j + tile)
                    raw = hidden[:, features] @ w.data[c].T
                    if bias is not None:
                        raw += bias.data[c]
                    scores = softcap * np.tanh(raw / softcap) if softcap else raw
                    idx = targets[r] - (stream * classes + j)
                    take = np.flatnonzero(live[r] & (idx >= 0) & (idx < scores.shape[1]))
                    yield r, features, c, hidden[:, features], scores, (take, idx[take])

    for r, _, _, _, scores, pair in tiles():
        peak = np.maximum(peaks[r], scores.max(axis=1))
        shift = np.where(np.isneginf(peak), 0., peak)
        totals[r] = totals[r] * np.exp(peaks[r] - shift) + np.exp(scores - shift[:, None]).sum(1)
        peaks[r] = peak
        gold[r][pair[0]] = scores[pair]
    log_z = np.log(totals)

    def pullback(g):
        dx, dw = np.zeros_like(rows), np.zeros_like(w.data)
        db = np.zeros(classes)
        for r, features, c, hidden, scores, pair in tiles():
            ds = np.exp((scores - peaks[r, None]) - log_z[r, None])
            ds[pair] -= 1.
            ds *= (g / count) * live[r, None]
            if softcap:
                ds *= 1 - (scores / softcap) ** 2
            dx[r, features] += ds @ w.data[c]
            dw[c] += ds.T @ hidden
            db[c] += ds.sum(0)
        return (dx.reshape(x.shape), dw) + (() if bias is None else (db,))

    parents = (x, w) if bias is None else (x, w, bias)
    return _Var(((peaks[live] - gold[live]) + log_z[live]).sum() / count, parents, pullback)


def _bf16_round_f32(values):
    arr = np.asarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    high, low = bits >> np.uint32(16), bits & np.uint32(0xffff)
    inc = (low > 0x8000) | ((low == 0x8000) & ((high & np.uint32(1)) != 0))
    rounded = (high + inc.astype(np.uint32)) << np.uint32(16)
    return np.where(np.isnan(arr), np.uint32(0x7fc00000), rounded).view(np.float32)


def _cast_logits(raw, dtype_name):
    if dtype_name == "bf16":
        return _bf16_round_f32(raw)
    if dtype_name == "f32":
        return np.asarray(raw, dtype=np.float32)
    return np.asarray(raw, dtype=np.float64)


def verify_vtiled_ce_lse_parity(x, w, labels, *, bias=None, spec: VTiledLinearCESpec) -> dict:
    """Check tiled CE against bounded-memory FP64 online reductions at the declared precision."""
    verify_vtiled_linear_ce_spec(spec)
    n, d, v = spec.batch_tokens, spec.d_model, spec.vocab_size
    x, w, labels = np.asarray(x, np.float64), np.asarray(w, np.float64), np.asarray(labels)
    require(x.ndim >= 2 and x.shape[-1] == d and w.shape == (v, d)
            and labels.shape == x.shape[:-1] and labels.size == n,
            "tiled CE input dimensions disagree with specification")
    x, labels = x.reshape(n, d), labels.reshape(n)
    if bias is not None:
        bias = np.asarray(bias, np.float64)
        require(bias.shape == (v,) and np.isfinite(bias).all(), "invalid tiled CE bias")
    live = labels != spec.ignore_index
    require(labels.dtype.kind in "iu" and np.all((labels[live] >= 0) & (labels[live] < v)),
            "invalid tiled CE labels")
    require(np.isfinite(x[live]).all() and np.isfinite(w).all(), "nonfinite live CE operand")

    def tiled_fp64(hidden):
        result = linear_ce_numpy(hidden, w, labels, bias, chunk_size=spec.chunk_size, v_tile=spec.v_tile,
                                 softcap=spec.softcap, ignore_index=spec.ignore_index)
        return float(result.data), *result.pullback(1.)

    clean_x = np.where(live[:, None], x, 0.)
    loss_np, dx_np, dw_np, *db_np = tiled_fp64(clean_x)
    require(np.isfinite(loss_np) and all(np.isfinite(g).all() for g in (dx_np, dw_np, *db_np)),
            "nonfinite tiled CE result")
    require(not np.any(dx_np[~live]), "nonzero ignored CE gradient")
    if not live.all():
        poisoned = x.copy()
        poisoned[~live] = np.nan
        require(all(np.array_equal(a, b) for a, b in zip(
            (loss_np, dx_np, dw_np, *db_np), tiled_fp64(poisoned), strict=True)),
            "ignored CE row leaked NaN poison")

    # Never allocate [B*T, V]: compute both the FP64 reference and the modeled
    # precision-bounded tiled path strictly in bounded (chunk, v_tile) tiles.
    acc_dtype = np.float32 if spec.lse_accum_dtype == "f32" else np.float64
    dx_ref, dw_ref = np.zeros_like(x), np.zeros_like(w)
    dx_mod, dw_mod = np.zeros_like(x), np.zeros_like(w)
    indices = np.flatnonzero(live)
    count = max(1, len(indices))
    lse_err = loss_ref = loss_mod = 0.
    tile = spec.effective_v_tile
    chunk = spec.effective_chunk
    for start in range(0, len(indices), chunk):
        rows = indices[start:start + chunk]
        m = len(rows)
        peak_ref = np.full(m, -np.inf, dtype=np.float64)
        totals_ref = np.zeros(m, dtype=np.float64)
        gold_ref = np.zeros(m, dtype=np.float64)
        peak_mod = np.full(m, -np.inf, dtype=acc_dtype)
        log_mass_mod = np.full(m, -np.inf, dtype=acc_dtype)
        gold_mod = np.zeros(m, dtype=acc_dtype)
        for j in range(0, v, tile):
            c = slice(j, min(v, j + tile))
            raw_ref = x[rows] @ w[c].T
            if bias is not None:
                raw_ref = raw_ref + bias[c]
            scores_ref = spec.softcap * np.tanh(raw_ref / spec.softcap) if spec.softcap else raw_ref
            require(np.isfinite(scores_ref).all(), "nonfinite CE reference scores")
            hi_ref = np.maximum(peak_ref, scores_ref.max(axis=1))
            totals_ref = totals_ref * np.exp(peak_ref - hi_ref) + np.exp(scores_ref - hi_ref[:, None]).sum(axis=1)
            peak_ref = hi_ref

            raw_mod = _cast_logits(raw_ref, spec.logit_dtype).astype(acc_dtype)
            scores_mod = (acc_dtype(spec.softcap) * np.tanh(raw_mod / acc_dtype(spec.softcap))
                          if spec.softcap else raw_mod)
            hi_mod = np.maximum(peak_mod, scores_mod.max(axis=1))
            old_mass = np.where(np.isneginf(peak_mod), acc_dtype(0.),
                                np.exp((peak_mod - hi_mod) + log_mass_mod))
            tile_mass = np.exp(scores_mod - hi_mod[:, None]).sum(axis=1, dtype=acc_dtype)
            log_mass_mod = np.log(old_mass + tile_mass)
            peak_mod = hi_mod

            idx = labels[rows] - j
            take = np.flatnonzero((idx >= 0) & (idx < scores_ref.shape[1]))
            if take.size:
                gold_ref[take] = scores_ref[take, idx[take]]
                gold_mod[take] = scores_mod[take, idx[take]]

        lse_ref = peak_ref + np.log(totals_ref)
        lse_mod = (peak_mod + log_mass_mod).astype(np.float64)
        require(np.isfinite(lse_mod).all(), "nonfinite tiled CE LSE")
        lse_err = max(lse_err, float(np.max(np.abs(lse_ref - lse_mod))))
        loss_ref += float(np.sum(lse_ref - gold_ref)) / count
        loss_mod += float(np.sum(lse_mod - gold_mod.astype(np.float64))) / count

        for j in range(0, v, tile):
            c = slice(j, min(v, j + tile))
            raw_ref = x[rows] @ w[c].T
            if bias is not None:
                raw_ref = raw_ref + bias[c]
            scores_ref = spec.softcap * np.tanh(raw_ref / spec.softcap) if spec.softcap else raw_ref
            idx = labels[rows] - j
            take = np.flatnonzero((idx >= 0) & (idx < scores_ref.shape[1]))

            ds_ref = np.exp(scores_ref - lse_ref[:, None])
            if take.size:
                ds_ref[take, idx[take]] -= 1.
            ds_ref /= count
            if spec.softcap:
                ds_ref *= 1. - (scores_ref / spec.softcap) ** 2
            dx_ref[rows] += ds_ref @ w[c]
            dw_ref[c] += ds_ref.T @ x[rows]

            raw_mod = _cast_logits(raw_ref, spec.logit_dtype).astype(acc_dtype)
            scores_mod = (acc_dtype(spec.softcap) * np.tanh(raw_mod / acc_dtype(spec.softcap))
                          if spec.softcap else raw_mod)
            ds_mod = np.exp(scores_mod - (peak_mod + log_mass_mod)[:, None])
            if take.size:
                ds_mod[take, idx[take]] -= acc_dtype(1.)
            ds_mod = ds_mod / acc_dtype(count)
            if spec.softcap:
                ds_mod = ds_mod * (acc_dtype(1.) - (scores_mod / acc_dtype(spec.softcap)) ** 2)
            ds_mod_stored = _cast_logits(ds_mod, spec.logit_dtype).astype(np.float64)
            dx_mod[rows] += ds_mod_stored @ w[c]
            dw_mod[c] += ds_mod_stored.T @ x[rows]

    def rel_l2(actual, expected):
        return float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30))

    loss_err = max(abs(loss_np - loss_ref), abs(loss_mod - loss_ref))
    dx_err = max(rel_l2(dx_np, dx_ref), rel_l2(dx_mod, dx_ref))
    dw_err = max(rel_l2(dw_np, dw_ref), rel_l2(dw_mod, dw_ref))
    require(lse_err <= spec.max_lse_abs_err and loss_err <= spec.max_lse_abs_err,
            "tiled CE LSE or loss error exceeds limit")
    require(dx_err <= spec.max_grad_rel_l2 and dw_err <= spec.max_grad_rel_l2,
            "tiled CE gradient error exceeds limit")
    return dict(lse_max_abs_err=lse_err, loss_abs_err=loss_err, dx_rel_l2=dx_err, dw_rel_l2=dw_err,
                ignored_rows=int((~live).sum()), ignored_poison_isolated=True)


def _cap(x, limit):
    return limit * (x / limit).tanh() if limit else x


def _activation(xs, a):
    x, op = xs[0], a["op"]
    if op == "add":
        return x + xs[1]
    if op == "mul":
        y = xs[1]
        if a.get("width") == x.shape[-1] * y.shape[-1]:
            return (x[..., :, None] * y[..., None, :]).reshape(*x.shape[:-1], -1)
        return x * y
    if op == "silu":
        return x * x.sigmoid()
    if op == "tanh":
        return x.tanh()
    if op == "sigmoid":
        return x.sigmoid()
    if op == "signed_sqrt":
        z = np.abs(x.data)
        r = np.sqrt(np.maximum(z, 1e-6))
        return x._unary(np.sign(x.data) * r, np.where(z > 1e-6, .5 / r, 0.))
    if op == "swiglu":
        n = x.shape[-1] // 2
        g, u = xs if len(xs) == 2 else (x[..., :n], x[..., n:])
        return _cap(g, a.get("gate_cap")) * g.sigmoid() * _cap(u, a.get("up_cap"))
    raise ValueError(f"Unsupported activation {op}")


def _rotate128(x):
    # Signed orthonormal Hadamard rotation in logical floating-point precision.
    from .numeric import _check_width
    _check_width(x.shape[-1], True)
    masks = np.array([0x81c3725b, 0x45ab239d, 0x0379cae5, 0x9bd10687], np.uint32)
    bits = masks >> np.arange(32, dtype=np.uint32)[:, None]
    sign = 1 - 2. * (bits.reshape(128) & 1)
    y = x
    for stride in (1, 2, 4, 8, 16, 32, 64):
        pair = y.reshape(-1, 2, stride)
        a, b = pair[:, 0], pair[:, 1]
        y = _stack((a + b, a - b), 1)
    return (y.reshape(-1, 128) * (sign / math.sqrt(128))).reshape(x.shape)


def _rope(x, pos, d, theta=10000., scale=1., interleaved=False):
    if not d:
        return x
    freq = theta ** (-np.arange(0, d, 2) / d)
    if isinstance(scale, tuple):
        factor, low, high, context = scale
        smooth = np.clip((context * freq / (2 * np.pi) - low) / (high - low), 0., 1.)
        freq *= smooth + (1 - smooth) / factor
    else:
        freq /= scale
    phase = pos[..., None, None] * freq
    c, s = np.cos(phase), np.sin(phase)
    if interleaved:
        u, v = x[..., ::2], x[..., 1::2]
        return _stack((u * c - v * s, u * s + v * c), -1).reshape(x.shape)
    u, v = x[..., :d // 2], x[..., d // 2:d]
    return _cat((u * c - v * s, u * s + v * c, x[..., d:]))


def _conv(xs, ws, a):
    x, taps = xs[0], ws[0]
    if taps.ndim == 3:
        taps = taps[:, 0, :].T
    n = a.get("taps", taps.shape[0])
    if taps.shape[0] != n:
        taps = taps.T
    lag = np.arange(n) * a.get("dilation", 1)
    if a.get("tap_order") == "chronological":
        lag = lag[::-1]
    index = np.arange(x.shape[1])[:, None] - lag
    rows = x[:, index.clip(min=0)] * (index >= 0)[..., None]
    dynamic = a.get("dynamic_taps")
    if dynamic:
        extra = xs[1].reshape(*x.shape[:2], -1, n).swapaxes(-1, -2)
        taps = taps + extra[..., np.arange(x.shape[-1]) * extra.shape[-1] // x.shape[-1]]
    y = (rows * taps).sum(-2)
    if len(ws) > 1:
        y = y + ws[1]
    if a.get("res"):
        y = (x + y) / math.sqrt(1 + n * (2 if dynamic else 1))
    return y * y.sigmoid() if a.get("act") == "silu" else y


def _delta(xs, ws, a):
    x, alpha, beta = xs[:3]
    b, t = x.shape[:2]
    hk, hv, dk, dv = (a[k] for k in ("H_k", "H_v", "D_k", "D_v"))
    width = hk * dk
    heads = np.arange(hv) // (hv // hk)

    def normalize(y):
        y = y.reshape(b, t, hk, dk)
        return y * ((y * y).sum(-1, True) + a.get("eps", 1e-6)) ** -.5

    q = normalize(x[..., :width])[:, :, heads] * dk ** -.5
    k = normalize(x[..., width:2 * width])
    v = x[..., 2 * width:].reshape(b, t, hv, dv)
    beta = beta.sigmoid()
    # log(softplus(z)) rounds to z deep in the negative tail. Combine
    # scales in log space before exponentiation so opposing rates cancel.
    z = alpha + ws[1]
    tail = z.data < -36.
    log_rate = ws[0] + _where(tail, z, _where(tail, 0., z).softplus().log())
    # exp(-exp(7)) and its derivative are both below FP64 range.
    gamma = (-_where(log_rate.data > 7., 7., log_rate).exp()).exp()
    state = _Var(np.zeros((b, hv, dv, dk)))
    out, updates = [], []
    for i in range(t):
        key = k[:, i, heads, :]
        prior = gamma[:, i, :, None, None] * state
        error = v[:, i] - (prior @ key[..., None])[..., 0]
        u = beta[:, i, :, None] * error
        state = prior + u[..., None] * key[..., None, :]
        out.append((state @ q[:, i, ..., None])[..., 0])
        updates.append(u)
    journal = _cat((k.reshape(b, t, -1), _stack(updates, 1).reshape(b, t, -1), gamma))
    return _stack(out, 1).reshape(b, t, -1), journal


def _cell(x, ws, a):
    size = a["state_dim"]
    inp = x @ ws[0].T
    state = _Var(np.zeros((x.shape[0], size)))
    out = []
    for i in range(x.shape[1]):
        rec, u = state @ ws[1].T, inp[:, i]
        if a["kind"] == "gru":
            r = (u[:, :size] + rec[:, :size]).sigmoid()
            z = (u[:, size:2 * size] + rec[:, size:2 * size]).sigmoid()
            n = (u[:, 2 * size:] + r * rec[:, 2 * size:]).tanh()
            state = (1 - z) * n + z * state
        else:
            state = u + rec
        out.append(state)
    return _stack(out, 1)


def _router(kind, x, ws, a):
    bias = 0.
    k, e = a["K"], a["E"]
    if ws and ws[0].ndim == 2:
        x, ws = x @ ws[0].T, ws[1:]
    norm = a["norm"]
    if ws and norm != "softmax_topk":
        bias = ws[0].data
    scores = x if norm == "softmax_topk" else x.sigmoid() if norm == "sigmoid_bias" else x.softmax()
    ids = np.argsort(-(scores.data + bias), axis=-1, kind="stable")[..., :k]
    chosen = scores.reshape(-1, e)[
        np.arange(ids.size // k)[:, None], ids.reshape(-1, k)].reshape(ids.shape)
    if norm == "softmax_topk":
        w = chosen.softmax()
    else:
        w = chosen / (chosen.sum(-1, True) + 1e-20)
    valid = np.isfinite(x.data).all(-1, keepdims=True) & np.isfinite(bias).all()
    w = _where(valid, w, np.nan)
    result = (_Var(ids, discrete=True), w * a.get("scale", 1.))
    if a.get("load_balance"):
        logits = x
        if "live_tokens" in a:
            ids, logits = ids[a["live_tokens"]], logits[a["live_tokens"]]
        if not ids.size:
            return (*result, _Var(0.))
        freq = np.bincount(ids.ravel(), minlength=e) / ids.size
        probs = logits.softmax().reshape(-1, e).mean(0)
        result += (e * (probs * freq).sum(),)
    return result


def _moe(xs, ws, a):
    x, ids, gates = xs[:3]
    experts = min(a.get("E", ws[0].shape[0]), ws[0].shape[0], ws[1].shape[0])
    if not np.all((ids.data >= 0) & (ids.data < experts) & (ids.data == np.floor(ids.data))):
        raise ValueError("Invalid expert index")
    idx = ids.data.astype(np.intp)
    gu = (ws[0][idx] @ x[..., None, :, None])[..., 0]
    hidden = _activation((gu,), dict(a, op="swiglu"))
    # Gate the hidden vector before the down projection. Its VJP computes
    # u = W_down.T @ dy once, then dg = <u, hidden> and dh = g * u.
    gated = hidden * gates[..., None]
    y = (ws[1][idx] @ gated[..., None])[..., 0].sum(-2)
    return _conv((y,), ws[2:], {"res": True}) if a.get("fused_conv") else y


def _doc_ids(tokens, eos=1):
    end = (tokens == eos) | (tokens < 0)
    return np.where(tokens < 0, -1, end.cumsum(1) - end)


def _weighted_values(probs, values):
    """Only positive-mass terms may propagate a nonfinite value."""
    finite = np.isfinite(values.data)
    if finite.all():
        return probs @ values
    return _where((probs.data != 0.) @ ~finite, np.nan, probs @ _where(finite, values, 0.))


def _attention(xs, ws, a, *, sparse_mask=None):
    b, t = xs[0].shape[:2]
    h, kv, d = a["H"], a["KV"], a["HD"]
    q = xs[0].reshape(b, t, h, d)
    k, v = (x.reshape(b, t, kv, d) for x in xs[1:3])
    # A zero cotangent cannot cancel NaN in the score matmul or key RMS.
    # Restore poison on visible rows only, after the softmax and contraction.
    bad_keys = ~np.isfinite(k.data).all(-1)
    has_bad_keys = bad_keys.any()
    if has_bad_keys:
        k = _where(bad_keys[..., None], 0., k)
    pos = np.arange(t)
    lag = pos[:, None] - pos
    window = a.get("window") or t
    mask = (lag >= 0) & (lag < window)
    bias, sink, gate = 0., None, None
    if sparse_mask is not None:
        mask = mask & sparse_mask
    count = sum(bool(a.get(key)) for key in ("rel", "sinks", "o_gate"))
    extras = iter(xs[len(xs) - count:])
    if a.get("rel"):
        rel = next(extras).reshape(b, t, h, -1).swapaxes(1, 2)
        width = rel.shape[-1]
        bias = rel[:, :, pos[:, None], lag.clip(0, width - 1)] * (lag < width)
    if a.get("sinks"):
        sink = next(extras).reshape(b, t, h).swapaxes(1, 2)
    if a.get("o_gate"):
        gate = next(extras)
    heads = np.arange(h) // (h // kv)
    k, v = (x.swapaxes(1, 2)[:, heads] for x in (k, v))
    scores = (q.swapaxes(1, 2) @ k.swapaxes(-2, -1)) * d ** -.5 + bias
    visible = np.broadcast_to(mask, (b, t, t))[:, None]
    scores = _where(visible, scores, -np.inf)
    # Include the null column in normalization before dropping its zero value.
    # Thus sum(real dS) = -dS_null, including the shared query-prefix term.
    if sink is not None:
        scores = _cat((scores, sink[..., None]))
    probs = scores.softmax()[..., :t]
    y = _weighted_values(probs, v)
    y = y.swapaxes(1, 2).reshape(b, t, h * d)
    if gate is not None:
        y = y * gate.sigmoid()
    if has_bad_keys:
        poisoned = (visible @ bad_keys.swapaxes(1, 2)[:, heads, :, None]).swapaxes(1, 2)
        y = _where(poisoned, np.nan, y.reshape(b, t, h, d)).reshape(b, t, h * d)
    return (y,)


def _index_attention(xs, ws, a):
    b, t = xs[0].shape[:2]
    h, kv, d, r, block = (a[key] for key in ("H", "KV", "HD", "index_dim", "block_size"))
    time = np.arange(t)
    paired = xs[0].reshape(b, t, h, -1)

    def project(x, weight, pos=time):
        valid = np.isfinite(x.data).all(-1, keepdims=True)
        clean = _where(valid, x, 0.)
        rotated = _rope(_rms(clean, a["eps"]) * (weight + 1), pos, a["rope_dim"], a["theta"])
        return _where(valid, rotated, np.nan)

    q = project(paired[..., :d], ws[0])
    k = project(xs[1].reshape(b, t, kv, d), ws[1])
    query = project(xs[3].reshape(b, t, -1, r), ws[2])
    raw = xs[4]
    count = t // block
    mask = np.ones((b, t, t), bool)
    blocks = _Var(np.zeros_like(raw.data))
    if count:
        mean = raw[:, :count * block].reshape(b, count, block, r).mean(2)
        keys = project(mean[..., None, :], ws[3], np.arange(count) * block)[..., 0, :]
        complete = (time + 1) // block
        blocks = _where(((time + 1) % block == 0)[:, None], keys[:, (complete - 1).clip(min=0)], 0.)
        # Block selection is discrete, so its local derivative is zero.
        scores = np.maximum(query.data @ keys.data[:, None].swapaxes(-1, -2), 0.).sum(-2)
        scores = np.where(np.arange(count) < complete[:, None], scores, -np.inf)
        order = np.argsort(-scores, kind="stable")
        rank = np.argsort(order)
        mask = ((time // block >= complete[:, None]) |
                (rank[:, :, (time // block).clip(max=count - 1)] < a["budget"] // block))
    args = (q, k, xs[2]) + ((paired[..., d:].reshape(b, t, -1),) if a.get("o_gate") else ())
    y, = _attention(args, (), a, sparse_mask=mask)
    return y, k.reshape(b, t, -1), xs[2], blocks, raw


def _linear_kernel(x, ws, a):
    width = ws[0].shape[-1]
    segments = a.get("segments", (ws[0].shape[0],))
    bias = ws[-1] if a.get("bias") else None
    matrices = ws[:-1] if bias is not None else ws
    if a.get("rot128"):
        x = _rotate128(x)
    rows = x.reshape(*x.shape[:-1], -1, width)
    if (rows.shape[-2] == len(segments) > 1 and len(matrices) == 1
            and a.get("outputs") == 1 and a.get("width") == sum(segments)):
        w = matrices[0].reshape(len(segments), -1, width)
        y = (w @ rows[..., None])[..., 0].reshape(*x.shape[:-1], -1)
    else:
        y = _cat(tuple(rows @ w.T for w in matrices))
    y = _cap(y if bias is None else y + bias, a.get("softcap"))
    y = y.reshape(*x.shape[:-1], -1)
    if len(segments) == 1 or a.get("outputs") == 1:
        return y
    return tuple(y[..., end - n:end] for n, end in zip(segments, np.cumsum(segments)))


def _digit_positions(digit, sep, docs):
    """Document-local binary digit counts, bridging a single separator."""
    digit = digit & (docs >= 0)
    start = np.pad(docs[:, 1:] != docs[:, :-1], ((0, 0), (1, 0)), constant_values=True)
    start |= docs < 0
    bridge = sep & np.pad(digit[:, :-1], ((0, 0), (1, 0))) & ~start
    prefix = digit.cumsum(1)
    base = np.maximum.accumulate(np.where(start | ~(digit | bridge), prefix - digit, 0), 1)
    run = (prefix - base)[..., None]
    bits = (run >> np.arange(14)) & 1
    return np.concatenate((bits, np.log2(run + 1), bridge[..., None]), -1)


def _byte_features(size, ws):
    """The no-tokenizer vocabulary has identity roots and deterministic bytes."""
    mock = b"\0\0" + b"0123456789,._aA" + bytes(range(17, 256))
    rows = [b"", b""][:size] + [mock[i:i+1] if i < 256 else str(i).encode() for i in range(2, size)]
    stems = [r.lstrip(b" ") for r in rows]
    flags = np.array([(r.startswith(b" "), s.isalpha() and s.islower(), s.istitle(), s != s.lower())
                      for r, s in zip(rows, stems)])
    digit = np.array([len(r) == 1 and r.isdigit() for r in rows])
    sep = np.array([r in (b",", b".", b"_") for r in rows])
    counts = np.array([len(r) for r in rows])
    hist = np.zeros((size, 256))
    np.add.at(hist, (np.repeat(np.arange(size), counts), np.frombuffer(b"".join(rows), np.uint8)), 1.)
    hist /= np.sqrt(counts[:, None].clip(min=1))
    # Trim the common padding suffix. Its convolutions are masked both
    # before and after the three-tap filter, so it contributes no gradient.
    n = np.array([len(s) for s in stems])[:, None]
    width = max(1, int(n.max()))
    data = np.frombuffer(b"".join(s.ljust(width, b"\0") for s in stems), np.uint8).reshape(size, width)
    pos = np.arange(width)
    mask = (pos < n)[..., None]
    emb, cnt, left, right, taps, pw, flags_w, flags_b, pool = ws
    x = (emb[data] + left[:width] + right[(n - pos - 1).clip(min=0)]) * mask
    zeros = np.zeros((size, 1, x.shape[-1]))
    pad = _cat((zeros, x, zeros), 1)
    y = (pad[:, :-2] * taps[0] + x * taps[1] + pad[:, 2:] * taps[2]) @ pw.T
    y = y * y.sigmoid() * mask
    length = n.clip(min=1)
    last = y[np.arange(size), length[:, 0] - 1]
    features = _cat((y[:, 0], last, y.sum(1) / np.sqrt(length), flags @ flags_w.T + flags_b))
    table = _cat((hist @ cnt, features @ pool.T))
    return _rms(table, 1e-12) * (2 / math.sqrt(128)), digit, sep


def _embedding_kernel(x, ws):
    table = ws[0]
    if np.any((x.data < 0) | (x.data >= table.shape[0]) | (x.data != np.floor(x.data))):
        raise ValueError("Invalid token")
    ids = x.data.astype(np.intp)
    if len(ws) == 1:
        return table[ids], None
    features, digit, sep = _byte_features(table.shape[0], ws[1:-2])
    positions = _digit_positions(digit[ids], sep[ids], _doc_ids(ids))
    return table[ids] + features[ids] @ ws[-2].T + .1 * (positions @ ws[-1].T), features


def _kernel(kind, xs, ws, a):
    x = xs[0]
    if kind is OpKind.EmbeddingLookup:
        return _embedding_kernel(x, ws)[0]
    if kind is OpKind.RMSNorm:
        if a.get("gate") == "sigmoid" and (len(xs) != 2 or xs[1].shape != x.shape):
            raise ValueError("RMSNorm gate must match the input shape")
        d = a.get("group_size") or a.get("dim") or x.shape[-1]
        y = _rms(x.reshape(*x.shape[:-1], -1, d), a.get("eps", 1e-6))
        if ws:
            y = y * (ws[0].reshape(-1, d) + a.get("scale_offset", 0.))
        y = y.reshape(x.shape)
        if a.get("gate") == "sigmoid":
            y = y * xs[1].sigmoid()
        if a.get("rot128"):
            y = _rotate128(y)
        if a.get("defer_peak") and a.get("outputs", 2) == 2:
            from .numpy_ref import max_abs_bits
            return y, _Var(max_abs_bits(y.data), discrete=True)
        return y
    if kind is OpKind.Linear:
        return _linear_kernel(x, ws, a)
    if kind is OpKind.ElementwiseAct:
        return _activation(xs, a)
    if kind is OpKind.PositionalEncode:
        b, t = x.shape[:2]
        if a.get("mode") == "rel_proj":
            y = (x.reshape(b, t, -1, ws[0].shape[1]) @ ws[0].T).reshape(b, t, -1)
        else:
            hd = a.get("head_dim") or min(128, x.shape[-1])
            pos = np.arange(t)
            if len(xs) > 1:
                pos = xs[1].data.reshape(-1, 1) + pos
            y = _rope(x.reshape(b, t, -1, hd), pos, a.get("rotary_dim") or hd,
                      a.get("theta", 10000.), a.get("scaling", 1.)).reshape(x.shape)
        return y * a.get("q_scale", 1.)
    if kind is OpKind.CausalConv:
        return _conv(xs, ws, a)
    if kind is OpKind.KVQuantCommit:
        return xs[:2]
    if kind is OpKind.GQAAttention:
        return _attention(xs, ws, a)
    if kind is OpKind.SparseIndexerAttention:
        return _index_attention(xs, ws, a)
    if kind is OpKind.RowReduce and a["monoid"] == "dot":
        if "width" not in a:
            return (x * xs[1]).sum(-1)
        y = (x * xs[1]).reshape(*x.shape[:-1], a["width"], -1)
        return y.sum(-1) * y.shape[-1] ** -.5
    if kind is OpKind.GatedDeltaNet:
        return _delta(xs, ws, a)
    if kind is OpKind.TopKRouter:
        return _router(kind, x, ws, a)
    if kind is OpKind.GroupedMoE:
        return _moe(xs, ws, a)
    if kind is OpKind.CrossBlockMix:
        sources, coeff = _stack(xs, -2), ws[0]
        if a["mode"] == "softmax_read":
            coeff = (sources * coeff).sum(-1).softmax()
        return (sources * coeff[..., None]).sum(-2)
    if kind is OpKind.GatedLowRankMix:
        u = (x @ ws[0].T) @ ws[1].T
        gate = _activation((u,), {"op": a["act"]})
        return x + gate * (xs[1] - x) if a.get("residual_blend") else gate * xs[1]
    if kind is OpKind.HyperConnection:
        c = a["C"]
        if a["mode"] == "init":
            return _cat((x,) * c)
        if a["mode"] == "inject":
            return x + (xs[2][..., :, None] * xs[1][..., None, :]).reshape(x.shape)
        low = (x @ ws[0].T) / c
        gate = ((low * low.sigmoid()) @ ws[1].T).sigmoid()
        y = (x * gate).reshape(*x.shape[:-1], c, -1).mean(-2)
        return (y, 2 * ((x @ ws[2].T) / c).sigmoid()) if a["mode"] == "read" else y
    if kind is OpKind.RecurrentCell:
        return _cell(x, ws, a)
    raise ValueError(f"Unsupported training operator {kind}")


def kernel_numpy(kind, xs, ws=(), attrs=None, *, registry=None):
    """Evaluate one logical training op. Inputs and weights follow OpNode order.

    Returns a tuple of FP64 variables suitable for composition in vjp_numpy.
    Training rows form a single causal chain per batch, starting with empty state.
    """
    kind, attrs = OpKind(kind), dict(attrs or ())
    xs, ws = tuple(map(_var, xs)), tuple(map(_var, ws))
    if kind is OpKind.CustomOp:
        from .registry import custom_extension
        ext = custom_extension(attrs["op_type"], registry)
        forward = ext.require_hook("numpy_ref")
        vjp = ext.require_hook("autodiff_vjp")
        inputs = tuple(x.data for x in xs)
        weights = tuple(w.data for w in ws)
        result = forward(inputs, weights, attrs)
        outputs = result if isinstance(result, tuple) else (result,)

        def pullback(index, grad):
            seeds = tuple(grad if i == index else np.zeros_like(y) for i, y in enumerate(outputs))
            grads = tuple(vjp(inputs, weights, attrs, seeds))
            require(len(grads) == len(xs + ws) and all(np.shape(g) == x.shape
                    for g, x in zip(grads, xs + ws)), "invalid CustomOp VJP shape")
            return grads

        return tuple(_Var(y, xs + ws, lambda g, i=i: pullback(i, g)) for i, y in enumerate(outputs))
    return _tuple_result(_kernel(kind, xs, ws, attrs))


def _training_loss(graph, weights, tokens, labels, features, detached, *, fjepa=None, counts=None, registry=None):
    b, t = graph.batch_size, graph.seq_len
    require(fjepa is None or (isinstance(fjepa, FJEPAStep) and "fjepa" in graph.loss.aux_losses),
            "expected FJEPAStep for an F-JEPA graph")
    if np.shape(tokens) != (b, t) or np.shape(labels) != (b, t):
        raise ValueError("Expected token and label arrays of shape (batch_size, seq_len)")
    values = dict(tokens=_var(tokens), labels=_var(labels), position=_Var(np.zeros(b)),
                  ancestors=_Var(np.broadcast_to(np.arange(t) - 1, (b, t))),
                  active_M=_Var(np.full(b, t)))
    if features is not None:
        values["features"] = _var(features)
    roots = _weight_roots(graph.spec)
    raw_tokens = np.asarray(tokens)
    live_tokens = (raw_tokens >= 0) & (np.asarray(labels) != graph.loss.ignore_index)
    if graph.spec.eos_token_id is not None:
        live_tokens &= raw_tokens != graph.spec.eos_token_id
    for node in graph.forward_ops:
        kind, a = node.op, dict(node.attrs)
        xs = tuple(values[key] for key in node.inputs)
        ws = tuple(weights[roots[key]] for key in node.weights)
        if kind is TrainingOp.FusedLinearCrossEntropy:
            x = _rotate128(xs[0]) if a.get("rot128") else xs[0]
            projections = ws[:-1] if a["byte_projection"] else ws
            bias = projections[-1] if a.get("bias") else None
            matrices = projections[:-1] if bias is not None else projections
            head = matrices[0] if len(matrices) == 1 else _cat(matrices, 0)
            aux_start = 6 if a["fjepa"] else 2
            if a["byte_projection"]:
                head = head + xs[aux_start] @ ws[-1].T
                aux_start += 1
            loss = linear_ce_numpy(x, head, xs[1], bias, vocab=graph.spec.vocab,
                                   **{k: a[k] for k in ("chunk_size", "v_tile", "ignore_index", "softcap")})
            if a["fjepa"]:
                args = xs[2:6]
                step = fjepa if fjepa is not None else FJEPAStep()
                tags = xs[1].data if step.next_tags is None else step.next_tags
                loss = loss + _fjepa_loss(args, (), dict(
                    completed=step.completed, next_tags=tags, basis=step.basis, base_weight=step.scale,
                    zca_mean=step.zca_mean, zca_mat=step.zca_mat, detached=detached))
            return loss + sum(xs[aux_start:])
        a.update(outputs=len(node.outputs))
        if kind is not OpKind.RowReduce or len(node.outputs[0].shape) == xs[0].ndim:
            a["width"] = node.outputs[0].shape[-1]
        if kind is OpKind.TopKRouter and "load_balance" in graph.loss.aux_losses:
            a.update(load_balance=True, live_tokens=live_tokens)
        if kind is OpKind.EmbeddingLookup:
            embedded, byte_table = _embedding_kernel(xs[0], ws)
            outputs = (embedded,) if byte_table is None else (embedded, byte_table)
        else:
            outputs = kernel_numpy(kind, xs, ws, dict(node.attrs) if kind is OpKind.CustomOp else a, registry=registry)
        if counts is not None and kind is OpKind.GroupedMoE:
            # FourClock measures the actual post-gate mass of every live visit.
            # Share the auxiliary loss mask, including ignored labels.
            gates = np.where(live_tokens[..., None], xs[2].data, 0.)
            mass = np.bincount(xs[1].data.astype(np.intp).ravel(), weights=gates.ravel(),
                               minlength=a["E"])
            for key in node.weights[:2]:
                owner = roots[key]
                counts[owner] = counts.get(owner, 0.) + mass
        for desc, value in zip(node.outputs, outputs, strict=True):
            if desc.shape != value.shape:
                raise ValueError(f"{desc.name} expected {desc.shape}, got {value.shape}")
            values[desc.name] = value
    raise ValueError("Missing loss")


def _checked_weights(graph, weights):
    params = {}
    for w in graph.canonical_weights:
        if w.name not in weights or np.shape(weights[w.name]) != w.shape:
            raise ValueError(f"Expected canonical weight {w.name} of shape {w.shape}")
        params[w.name] = weights[w.name]
    return params


def eval_training_step_numpy(graph, weights, tokens, labels, *, features=None, fjepa=None, return_counts=False, registry=None):
    """Return scalar training loss and summed gradients by canonical weight name.

    This in-memory oracle assumes dense, dequantized FP64 weights and a fresh
    episode. Optional MTP features are provided by the caller. No state is updated.
    Pass fjepa=FJEPAStep(...) for a noninitial phase or lagged target statistics.
    With return_counts=True, a third result maps canonical expert weights to
    detached routing mass for hybrid_optimizer_step_np(counts=...).
    """
    params = {name: _Var(value) for name, value in _checked_weights(graph, weights).items()}
    counts = {} if return_counts else None
    loss = _training_loss(graph, params, tokens, labels, features, {}, fjepa=fjepa, counts=counts, registry=registry)
    grads = _backward(tuple(params.values()), (loss,), (1.,))
    result = float(loss.data), dict(zip(params, grads))
    return (*result, counts) if return_counts else result


def numpy_vjp_check(fn, *args, eps=1e-6, seed=0, directions=4, features=None, fjepa=None):
    """Check projected VJPs by independent, centered directional differences.

    Pass a callable accepting FP64 variables, or (graph, weights, tokens, labels).
    Integer arguments are discrete. The same output cotangent, episode inputs and
    detached targets are reused in both perturbations of every direction.
    """
    if eps <= 0 or directions < 1:
        raise ValueError("Expected a positive step and at least one direction")
    if isinstance(fn, TrainingGraph):
        graph, (weights, tokens, labels) = fn, args
        weights = _checked_weights(graph, weights)
        names = tuple(weights)
        detached = {}
        args = tuple(weights[n] for n in names)

        def fn(*params):
            return _training_loss(graph, dict(zip(names, params)), tokens, labels, features, detached,
                                  fjepa=fjepa)

    rng = np.random.default_rng(seed)
    xs = tuple(_Var(x) for x in args)
    ys = _tuple_result(fn(*xs))
    cot = tuple(np.zeros(y.shape) if y.discrete else np.where(np.isneginf(y.data), 0., rng.standard_normal(y.shape))
                for y in ys)
    grads = _backward(xs, ys, cot)

    def project(step, delta):
        perturbed = (_Var(x.data + step * d) for x, d in zip(xs, delta))
        outputs = _tuple_result(fn(*perturbed))
        return sum((np.where(c == 0, 0., y.data) * c).sum() for y, c in zip(outputs, cot, strict=True))

    analytic, numeric = [], []
    for _ in range(directions):
        delta = tuple(rng.standard_normal(x.shape) / math.sqrt(x.data.size)
                      if np.asarray(arg).dtype.kind == "f" else 0. for x, arg in zip(xs, args))
        analytic.append(sum((g * d).sum() for g, d in zip(grads, delta)))
        numeric.append((project(eps, delta) - project(-eps, delta)) / (2 * eps))
    error = np.subtract(analytic, numeric)
    norm = max(np.linalg.norm(analytic), np.linalg.norm(numeric), 1e-15)
    return dict(rel_l2=float(np.linalg.norm(error) / norm), max_abs=float(np.abs(error).max()))


# Routed reference kernels


def _fjepa_loss(xs, ws, a):
    """Multi-horizon vMF mixture with live concentration and fixed ZCA targets.

    The optional detached mapping belongs to the current derivative check. It
    freezes the target during perturbations, including the whitening statistics.
    """
    pred, gates, target, ids = xs
    b, t = ids.shape
    deltas = np.asarray(a.get("deltas", (2, 4, 8, 16)))
    n = len(deltas)
    stride = a.get("q_stride", 4)
    phase = a.get("phase", a.get("completed", 0) % stride)
    query = np.arange(t // stride) * stride + phase
    if not len(query):
        return pred.sum() * 0.
    tokens = ids.data
    docs = np.where(tokens == 1, -1, a.get("docs", _doc_ids(tokens)))
    positive = query[:, None] + deltas
    pos = positive.clip(max=t-1)
    live = (positive < t) & (docs[:, query, None] == docs[:, pos]) & (docs[:, pos] >= 0)
    gates = gates.reshape(b, t, n, -1, 2)[:, query]
    k = gates.shape[-2]
    u = pred.reshape(b, t, n, k, -1)[:, query]
    d = u.shape[-1]
    u2 = (u*u).sum(-1, True)
    u = u * _where(u2.data > 1e-12, u2, 1e-12) ** -.5
    cache = a.get("detached", {})
    if "target" not in cache:
        width = target.shape[-1]
        basis = a.get("basis")
        if basis is None:
            sample = np.random.default_rng(20261217).standard_normal((max(width, d), min(width, d)))
            basis = np.linalg.qr(sample)[0]
            if width >= d:
                basis = basis.T
        mean, zca = a.get("zca_mean"), a.get("zca_mat")
        require(basis.shape == (d, width) and (mean is None or mean.shape == (d,))
                and (zca is None or zca.shape == (d, d)), "invalid F-JEPA target dimensions")
        latent = _rms(target).data @ basis.T
        z = np.where((docs >= 0)[..., None], latent, 0.)
        if mean is not None:
            z = z - mean
        if zca is not None:
            z = z @ zca.T
        cache["target"] = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)
    v = cache["target"]
    route = gates[..., 0]
    kappa = a.get("kappa_max", 32.) * gates[..., 1].sigmoid()
    gold = (u * v[:, pos, None, :]).sum(-1)
    # Within-block negatives plus 16 anchors drawn from other batch rows.
    rows = np.arange(b)[:, None]
    time = np.arange(t)
    anchor = np.arange(16)
    other = (rows + 1 + anchor % max(1, b - 1)) % b
    idx = anchor*t // 16
    start = (query // 256)*256
    window = (time >= start[:, None] - 120) & (time < start[:, None] + 376)
    nxt = a.get("next_tags")
    if nxt is None:  # Direct kernel probes have no CE labels.
        nxt = np.where((time + 1 < t) & (docs == np.roll(docs, -1, 1)), np.roll(tokens, -1, 1), -100)
    require(nxt.shape == (b, t), "invalid F-JEPA next_tags dimensions")
    prev = np.where((time > 0) & (docs == np.roll(docs, 1, 1)), np.roll(tokens, 1, 1), -1)
    hist = tokens * 65536 + prev

    def extend(x):
        return np.concatenate((x, x[other, idx]), axis=1) if b > 1 else x
    keep = (extend(docs)[:, None, None] >= 0) & (nxt[:, pos, None] != extend(nxt)[:, None, None])
    keep &= (hist[:, pos, None] < 0) | (hist[:, pos, None] != extend(hist)[:, None, None])
    keep[..., :t] &= window[None, :, None]
    dots = u @ extend(v).swapaxes(-1, -2)[:, None, None]
    scores = kappa[..., None] * (dots - gold[..., None])
    logits = _where(keep[..., None, :], scores, -np.inf)
    nce = _cat((np.zeros((*gold.shape, 1)), logits)).logsumexp()
    nu = .5*(d - 1)
    root = (nu**2 + kappa*kappa) ** .5
    vmf = root - nu - nu * ((nu + root)/(2*nu)).log() - kappa*gold
    mix = a.get("lambda_v", .25)
    joint = route - route.logsumexp(-1, True) - mix*vmf - (1-mix)*nce
    count = np.maximum(1, live.sum((0, 1)))
    loss = -(joint.logsumexp()*live).sum((0, 1)) / (32 * count)
    if k > 1:
        marginal = (joint.softmax()*live[..., None]).sum((0, 1)) / count[:, None]
        kl = (marginal * _where(marginal.data > 0, marginal*k, 1.).log()).sum(-1)
        gram = u @ u.swapaxes(-1, -2)
        penalty = (gram**2 * (1 - np.eye(k))).sum((-1, -2)) / (k*(k-1))
        loss = loss + a.get("lambda_bal", .05)*kl + a.get("lambda_orth", .02)*(penalty*live).sum((0, 1))/count
    omega = np.asarray(a.get("omega", (.4, .28, .2, .12) if n == 4 else np.full(n, 1./n)))
    return a.get("base_weight", 2.) * (omega * loss).sum()
