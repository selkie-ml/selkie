"""Offline discovery and lowering of head-local and row-local decoder islands.

Programs use local buffer names. Each site carries its source SSA bindings so
identical kernels can be shared without conflating their publication targets.
"""
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from hashlib import sha256
from math import ceil, isfinite
from types import MappingProxyType

from ..ops import OpKind, rope_spec_from_node
from ..rope import RoPESpec
from .execution_ir import BarrierKind
from .micro_islands import (IntervalCandidate, IslandOccupancy, IslandPartitionPlan, MicroIslandSpec,
                            MicroIslandTier, SmemUnionAllocation, SyncScope, TileAccess,
                            partition_micro_islands, sink_commutative_frontier)
from .subgraph_ir import (Elementwise, EpilogueHook, Load, QuantDequant, ReductionStage,
                          RowOrBlockReduce, Store, SubgraphProgram, Tensor, strides)


class KVDestinationMode(str, Enum):
    PENDING_KV = "pending_kv"
    DIRECT_APPEND = "direct_append"


class PostProjVariant(str, Enum):
    OPTION_A = "option_a"
    OPTION_B = "option_b"


# Last small bucket before the measured [128, 512] proxy crossover.
DEFAULT_M_STAR_BY_DEVICE = MappingProxyType({
    "generic": 16, "decode": 16, "b300-mig": 128, "b300_mig1g_sm103": 128, "selkie-gpu-1": 128,
})


def select_post_proj_variant(m, *, d=None, device="generic", m_star=None, split_k=1,
                             requires_grad=False, checkpoint_conflict=False, epilogue_supported=False,
                             opaque_gemm=False, immediate_norm=True):
    threshold = DEFAULT_M_STAR_BY_DEVICE.get(device, 16) if m_star is None else m_star
    if min(m, split_k) < 1 or threshold < 0:
        raise ValueError("invalid crossover parameters")
    if (requires_grad or split_k > 1 or checkpoint_conflict or opaque_gemm or not epilogue_supported):
        return PostProjVariant.OPTION_B
    if m > threshold or not immediate_norm or (d is not None and d > 16384):
        return PostProjVariant.OPTION_A
    return PostProjVariant.OPTION_B


def estimate_post_proj_smem_bytes(d, threads=256):
    if not 0 < d <= 16384 or threads not in (256, 512):
        raise ValueError("outside register row budget")
    return 4 * (max(threads, 512 if d > 8192 else 256) // 32)


def can_fold_norm_gamma(*, activation_codec=None, weight_codec=None, dynamic_quant=False,
                        prepacked_weights=False, consumers=(), heterogeneous_fanout=False):
    """Pre-screen only. Actual folding requires a verified Wave 39 gamma report."""
    if dynamic_quant or activation_codec in ("w8a8", "w4a8", "mxfp8", "nvfp4", "i8"):
        return False, "dynamic activation quantization"
    if prepacked_weights or weight_codec not in (None, "bf16", "f32", "fp16"):
        return False, "prepacked weights"
    if heterogeneous_fanout or len(set(consumers)) > 1:
        return False, "heterogeneous norm consumers"
    return True, "ok"


@dataclass(frozen=True, slots=True)
class PendingKVBinding:
    k: str = "pending_k"
    v: str = "pending_v"

    def __post_init__(self):
        if not all(isinstance(k, str) and k.strip() for k in (self.k, self.v)) or self.k == self.v:
            raise ValueError("distinct pending KV buffers required")


@dataclass(frozen=True, slots=True)
class DirectAppendBinding:
    """One dense cache [2, capacity, KV, D]. Invalid rows bind slot -1."""
    cache_base: str
    strides: tuple[int, int, int, int]
    capacity: int
    row_positions: tuple[int, ...]
    validity_mask: tuple[bool, ...]
    ownership_proof: str

    def __post_init__(self):
        if (not all(isinstance(k, str) and k.strip() for k in (self.cache_base, self.ownership_proof))
                or type(self.capacity) is not int
                or self.capacity <= 0 or not self.row_positions
                or not all(isinstance(v, tuple) for v in (self.strides, self.row_positions, self.validity_mask))
                or len(self.strides) != 4 or any(type(x) is not int or x <= 0 for x in self.strides)
                or len(self.row_positions) != len(self.validity_mask)
                or any(type(x) is not bool for x in self.validity_mask)
                or any(type(x) is not int for x in self.row_positions)):
            raise ValueError("incomplete direct append binding or ownership proof")
        live = [p for p, valid in zip(self.row_positions, self.validity_mask) if valid]
        if len(set(live)) != len(live) or any(not 0 <= p < self.capacity for p in live):
            raise ValueError("cache slot collision or capacity exceeded")

    @property
    def slots(self):
        return tuple(p if valid else -1 for p, valid in zip(self.row_positions, self.validity_mask))


@dataclass(frozen=True, slots=True)
class PostQKVGlue:
    m: int
    h_q: int
    h_kv: int
    rope_spec: RoPESpec
    k_rope_spec: RoPESpec | None = None
    destination: KVDestinationMode = KVDestinationMode.PENDING_KV
    binding: PendingKVBinding | DirectAppendBinding | None = None
    tree_verify: bool = False
    commit_bindings: tuple = ()
    qk_norm: bool = False
    eps: float = 1e-6
    q_scale: float = 1.
    k_scale: float = 1.
    kv_codec: str = "bf16"
    bias: tuple[str, ...] = ()

    def __post_init__(self):
        if (not isinstance(self.rope_spec, RoPESpec) or self.rope_spec.head_dim > 256
                or any(type(n) is not int or n <= 0 for n in (self.m, self.h_q, self.h_kv))
                or self.h_q % self.h_kv):
            raise ValueError("incompatible head geometry")
        if self.k_rope_spec is not None and self.rope_spec != self.k_rope_spec:
            raise ValueError("Q/K RoPE mismatch")
        if (self.kv_codec not in ("bf16", "fp8") or not isinstance(self.bias, tuple)
                or not isinstance(self.commit_bindings, tuple)
                or any(k not in ("q", "k", "v") for k in self.bias)):
            raise ValueError("unsupported KV codec or bias")
        if not all(type(x) in (int, float) and isfinite(x) and x > 0
                   for x in (self.eps, self.q_scale, self.k_scale)):
            raise ValueError("invalid RMSNorm epsilon or rotary scale")
        b = self.binding
        if self.destination is KVDestinationMode.DIRECT_APPEND:
            if self.tree_verify or self.commit_bindings:
                raise ValueError("tree verify and speculative commits require PENDING_KV")
            if not isinstance(b, DirectAppendBinding) or len(b.row_positions) != self.m:
                raise ValueError("DIRECT_APPEND requires a checked DirectAppendBinding")
            d = self.rope_spec.head_dim
            if b.strides != (b.capacity * self.h_kv * d, self.h_kv * d, d, 1):
                raise ValueError("incompatible direct cache strides")
        elif self.destination is KVDestinationMode.PENDING_KV:
            if b is None:
                object.__setattr__(self, "binding", PendingKVBinding())
            elif not isinstance(b, PendingKVBinding):
                raise ValueError("expected PendingKVBinding")
        else:
            raise ValueError("invalid KV destination")

    @property
    def grid(self):
        return self.m, ceil((self.h_q + 2 * self.h_kv) / 4), 1

    threads = 128
    smem_bytes = 0
    wg_barriers = 0


@dataclass(frozen=True, slots=True)
class PostProjGlue:
    m: int
    d: int
    variant: PostProjVariant = PostProjVariant.OPTION_B
    eps: float = 1e-6
    requires_grad: bool = False
    inplace: bool = False
    bias: bool = False
    emit_rrms: bool = True
    quant: bool = False
    immediate_norm: bool = True

    def __post_init__(self):
        if (not all(type(n) is int and n > 0 for n in (self.m, self.d))
                or type(self.eps) not in (int, float) or not isfinite(self.eps) or self.eps <= 0):
            raise ValueError("invalid row geometry or epsilon")
        if not isinstance(self.variant, PostProjVariant):
            raise ValueError("invalid projection variant")
        if self.requires_grad and (self.inplace or self.variant is not PostProjVariant.OPTION_B):
            raise ValueError("training requires out-of-place Option B")
        if self.variant is PostProjVariant.OPTION_B and (self.d > 16384 or not self.immediate_norm):
            raise ValueError("Option B requires a complete register-resident norm row")

    @property
    def grid(self):
        return self.m, 1, 1

    @property
    def threads(self):
        return 512 if self.d > 8192 else 256

    @property
    def smem_bytes(self):
        return estimate_post_proj_smem_bytes(self.d) if self.immediate_norm and self.d <= 16384 else 0


HeadLocalStateGlue = PostQKVGlue
RowResidualNormGlue = PostProjGlue


def _norm(ops, src, prefix, d, eps, threads, *, head=False):
    stage = ReductionStage("warp_shuffle" if head else "single_tg", threads_per_group=threads)
    gamma, ss, var, inv, unit, out = (prefix + k for k in ("gamma", "ss", "var", "rrms", "unit", "norm"))
    ops.extend((Load(gamma, Tensor(gamma, "d", "bf16")),
                RowOrBlockReduce(ss, "sum_sq", src, "d", reduction_stage=stage),
                Elementwise(var, "affine", (ss, 1. / d, eps)),
                Elementwise(inv, "rsqrt", (var,)),
                Elementwise(unit, "mul", (src, inv)),
                Elementwise(out, "mul", (unit, gamma), dtype="bf16")))
    return out


def lower_post_qkv_glue(site: PostQKVGlue, *, name="head_local"):
    rope = site.rope_spec
    dims = dict(m=site.m, h=site.h_q, k=site.h_kv, d=rope.head_dim)
    ops = []
    if rope.trig_mode == "step_f32_table":
        dims["p"] = rope.rotary_dim // 2
        angles = ("cos", "sin")
        ops.extend(Load(k, Tensor(k, "mp")) for k in angles)
    else:
        angles = ("position",)
        if rope.mrope_sections:
            dims["s"] = len(rope.mrope_sections)
        ops.append(Load("position", Tensor("position", "ms" if rope.mrope_sections else "m", "i32")))
    direct = site.destination is KVDestinationMode.DIRECT_APPEND
    if direct:
        dims["c"] = site.binding.capacity
        ops.append(Load("slots", Tensor("slots", "m", "i32")))
    for key, axes in (("q", "mhd"), ("k", "mkd"), ("v", "mkd")):
        src = key + "_in"
        ops.append(Load(src, Tensor(src, axes, "bf16")))
        if key in site.bias:
            bias = key + "_bias"
            ops.extend((Load(bias, Tensor(bias, axes[1:], "bf16")),
                        Elementwise(key + "_biased", "bias_add", (src, bias), dtype="bf16")))
            src = key + "_biased"
        if key != "v":
            if site.qk_norm:
                src = _norm(ops, src, key + "_", rope.head_dim, site.eps, 128, head=True)
            scale = site.q_scale if key == "q" else site.k_scale
            ops.append(Elementwise(key + "_rot", "rope", (src, *angles), rope_spec=rope))
            src = key + "_rot"
            ops.append(Elementwise(key + "_scaled", "scale", (src, scale), dtype="bf16"))
            src = key + "_scaled"
        dtype = "bf16"
        if key != "q" and site.kv_codec == "fp8":
            ops.extend((Elementwise(key + "_fp", "scale", (src, 16. if key == "k" else 32.)),
                        Elementwise(key + "_code", "pack_e4m3", (key + "_fp",), dtype="u8")))
            src, dtype = key + "_code", "u8"
        scatter = direct and key != "q"
        out = key + "_out" if direct or key == "q" else "pending_" + key
        ops.append(Store(Tensor(out, "ckd" if scatter else axes, dtype), src,
                         index="slots" if scatter else ""))
    return SubgraphProgram(name=name, dims=dims, ops=ops, row_schedule="head_local",
                           metadata=(("kv_binding", site.binding),))


def lower_post_proj_glue(site: PostProjGlue, *, name="row_residual_norm"):
    """Option A exposes the epilogue fragment and the subsequent norm as separate programs."""
    dims = dict(m=site.m, d=site.d)
    ops = [Load(k, Tensor(k, "md", "bf16")) for k in ("x_in", "proj")]
    epilogue = site.variant is PostProjVariant.OPTION_A
    add = EpilogueHook if epilogue else Elementwise
    args = ("x_in", "proj")
    if site.bias:
        ops.extend((Load("bias", Tensor("bias", "d", "bf16")), add("sum", "add", args)))
        args = ("sum", "bias")
    ops.extend((add("res", "add", args, dtype="bf16"),
                Store(Tensor("r_out", "md", "bf16"), "res")))
    programs = ()
    if epilogue:
        programs = (SubgraphProgram(name=name + "_epilogue", dims=dims, ops=ops),)
        if not site.immediate_norm:
            return programs
        ops = [Load("res", Tensor("r_out", "md", "bf16"))]
    out = _norm(ops, "res", "", site.d, site.eps, site.threads)
    ops.append(Store(Tensor("y_norm", "md", "bf16"), out))
    if site.emit_rrms or site.requires_grad:
        ops.append(Store(Tensor("rrms_f32", "m"), "rrms"))
    if site.quant:
        ops.extend((QuantDequant("codes", out, "i8", "scale"),
                    Store(Tensor("y_quant", "md", "i8"), "codes"),
                    Store(Tensor("y_scale", "m"), "scale")))
    return (*programs, SubgraphProgram(name=name, dims=dims, ops=ops,
                                       row_schedule="register_row" if site.d <= 16384 else ""))


@dataclass(frozen=True, slots=True)
class GlueCandidate:
    start: int
    stop: int
    op_ids: tuple[str, ...]
    descriptor: PostQKVGlue | PostProjGlue
    bindings: tuple[tuple[str, str], ...]
    gamma_folding: tuple[bool, str] | None = None

    @property
    def family(self):
        return type(self.descriptor).__name__


@dataclass(frozen=True, slots=True)
class GlueSelection:
    candidate: GlueCandidate
    programs: tuple[SubgraphProgram, ...]


@dataclass(frozen=True, slots=True)
class GlueRejection:
    op_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class GluePlan:
    source_digest: str
    op_ids: tuple[str, ...]
    selections: tuple[GlueSelection, ...]
    rejections: tuple[GlueRejection, ...]
    partition: IslandPartitionPlan

    @property
    def programs(self):
        return tuple(p for s in self.selections for p in s.programs)

    @property
    def islands(self):
        return self.partition.islands


def _plain_norm(node, width, head, weights):
    p = dict(node.attrs)
    return (node.op is OpKind.RMSNorm and p.get("per_head") == head and p["dim"] == width
            and len(node.weights) == len(node.inputs) == len(node.outputs) == 1
            and (gamma := weights.get(node.weights[0])) is not None
            and gamma.shape == (width,) and gamma.codec == "bf16"
            and node.outputs[0].dtype == "bf16"
            and not any(p.get(k) for k in ("rot128", "defer_peak", "scale_offset", "bf16_before_scale"))
            and p.get("group_size", 0) in (0, width) and p.get("gate", "none") == "none")


def _discover(spec, ops, rejected, *, m=None, destination=KVDestinationMode.PENDING_KV,
              binding=None, tree_verify=False, requires_grad=False, quant=False, **policy):
    producers = {t.name: op for op in ops for t in op.outputs}
    tensors = {t.name: t for op in ops for t in op.outputs}
    weights = {w.name: w for pack in spec.weight_packs for w in pack.weights}
    indices = {op.op_id: i for i, op in enumerate(ops)}
    uses = Counter(k for op in ops for k in op.inputs)
    consumers = {}
    for op in ops:
        for k in op.inputs:
            consumers.setdefault(k, []).append(op)
    m = spec.max_batch * spec.max_verify_m if m is None else m

    def candidate(nodes, descriptor, bindings):
        start, stop = min(indices[o.op_id] for o in nodes), max(indices[o.op_id] for o in nodes) + 1
        group = ops[start:stop]
        if (len(nodes) != len(group) or {n.op_id for n in nodes} != {n.op_id for n in group}
                or any(o.state_writes or o.state_reads for o in group)):
            raise ValueError("non-contiguous or stateful island")
        # The local programs flatten exactly the batch and verification axes.
        for key, name in bindings.items():
            if name in tensors:
                t = tensors[name]
                if (t.layout != "row_major" or t.strides != strides(t.shape)
                        or (not key.endswith("_bias")
                            and t.shape[:-1] != (spec.max_batch, spec.max_verify_m))):
                    raise ValueError("glue requires dense row-major rows")
        return GlueCandidate(start, stop, tuple(o.op_id for o in group), descriptor, tuple(bindings.items()))

    def head(attn):
        a = dict(attn.attrs)
        q, k, v = attn.inputs[:3]
        commit = producers.get(k)
        if (not commit or commit.op is not OpKind.KVQuantCommit or producers.get(v) is not commit
                or tuple(t.name for t in commit.outputs) != (k, v)):
            raise ValueError("expected paired KV publication")
        p = dict(commit.attrs)
        positions = commit.inputs[2:]
        if (not positions or attn.inputs[3:3+len(positions)] != positions
                or p["tree_path"] != a["tree"]):
            raise ValueError("incompatible attention positions or tree path")
        nodes, ropes, norms, bias = [commit], [], [], []
        bindings = dict(q_out=q)
        if destination is KVDestinationMode.PENDING_KV:
            if binding is not None and binding != PendingKVBinding(k, v):
                raise ValueError("pending KV binding disagrees with SSA publication")
            bindings.update(pending_k=k, pending_v=v)
        else:
            bindings.update(k_out=k, v_out=v)
        for label, value, count in zip("qkv", (q, *commit.inputs[:2]), (a["H"], a["KV"], a["KV"])):
            shape = (*commit.outputs[0].shape[:-1], count * a["HD"])
            op = producers.get(value)
            if label != "v":
                if (not op or op.op is not OpKind.PositionalEncode or op.inputs[1:] != positions
                        or len(op.outputs) != 1 or op.outputs[0].shape != shape
                        or op.outputs[0].dtype != "bf16"):
                    raise ValueError("incompatible rotary positions")
                ropes.append(rope_spec_from_node(op, default_layout="neox"))
                nodes.append(op)
                value = op.inputs[0]
                op = producers.get(value)
                if op and _plain_norm(op, a["HD"], True, weights) and op.outputs[0].shape == shape:
                    nodes.append(op)
                    norms.append(dict(op.attrs)["eps"])
                    bindings[label + "_gamma"] = op.weights[0]
                    value = op.inputs[0]
                    op = producers.get(value)
            if op and op.op is OpKind.ElementwiseAct and dict(op.attrs).get("op") == "bias_add":
                nodes.append(op)
                bias.append(label)
                value, bindings[label + "_bias"] = op.inputs
                op = producers.get(value)
            if (not op or op.op is not OpKind.Linear or len(op.outputs) != 1
                    or op.outputs[0].shape != shape
                    or op.outputs[0].dtype != "bf16"):
                raise ValueError("incompatible projection geometry")
            bindings[label + "_in"] = value
        if (ropes[0].head_dim != a["HD"] or len(norms) == 1 or len(set(norms)) > 1
                or any(t.shape[-1] != a["KV"] * a["HD"] or t.dtype != p["codec"]
                       for t in commit.outputs)
                or a["kv_codec"] != p["codec"]
                or any(uses[t.name] != 1 for o in nodes for t in o.outputs if t.name not in (q, k, v))):
            raise ValueError("incompatible norm or escaping intermediate")
        scales = [dict(n.attrs)["q_scale"] for n in nodes if n.op is OpKind.PositionalEncode]
        target = binding
        if target is None and destination is KVDestinationMode.PENDING_KV:
            target = PendingKVBinding(k, v)
        desc = PostQKVGlue(m, a["H"], a["KV"], *ropes, destination=destination, binding=target,
                           tree_verify=tree_verify or a.get("tree", False) or p.get("tree_path", False),
                           commit_bindings=spec.commit_bindings, qk_norm=bool(norms),
                           eps=norms[0] if norms else 1e-6, q_scale=scales[0], k_scale=scales[1],
                           kv_codec=p["codec"], bias=tuple(bias))
        return candidate(nodes, desc, bindings)

    for i, op in enumerate(ops):
        try:
            if op.op is OpKind.GQAAttention:
                yield head(op)
            if (op.op is not OpKind.ElementwiseAct or dict(op.attrs).get("op") != "add"
                    or len(op.inputs) != 2 or len(op.outputs) != 1):
                continue
            out = op.outputs[0]
            if len(out.shape) < 2:
                continue
            d = out.shape[-1]
            norm = ops[i + 1] if i + 1 < len(ops) else None
            immediate = bool(norm and _plain_norm(norm, d, False, weights) and norm.inputs == (out.name,))
            if (out.dtype != "bf16" or (immediate and norm.outputs[0].shape != out.shape)
                    or any(k not in producers or not any(t.name == k and t.shape == out.shape
                           and t.dtype == out.dtype for t in producers[k].outputs) for k in op.inputs)):
                continue
            x, proj = op.inputs
            kinds = (OpKind.Linear, OpKind.GroupedMoE)
            if producers[proj].op not in kinds:
                x, proj = proj, x
            if producers[proj].op not in kinds:
                continue
            variant = select_post_proj_variant(m, d=d, requires_grad=requires_grad,
                                               immediate_norm=immediate, **policy)
            nodes = [op]
            if variant is PostProjVariant.OPTION_A:
                if uses[proj] != 1 or producers[proj] is not ops[i - 1]:
                    if not immediate:
                        continue
                    variant = PostProjVariant.OPTION_B
                else:
                    nodes.insert(0, producers[proj])
            if not immediate and variant is PostProjVariant.OPTION_B:
                continue
            bindings = dict(x_in=x, proj=proj, r_out=out.name)
            guard = None
            if immediate:
                nodes.append(norm)
                bindings.update(gamma=norm.weights[0], y_norm=norm.outputs[0].name)
                fanout = consumers.get(bindings["y_norm"], ())
                codecs = {dict(n.attrs).get("codec") for n in fanout}
                guard = can_fold_norm_gamma(
                    dynamic_quant=quant or bool(codecs & {"w8a8", "w4a8"}),
                    prepacked_weights=not codecs <= {"bf16", "f32", "fp16"},
                    heterogeneous_fanout=not fanout or any(n.op is not OpKind.Linear for n in fanout),
                    consumers=tuple((n.op, dict(n.attrs).get("codec")) for n in fanout))
            desc = PostProjGlue(m, d, variant, dict(norm.attrs)["eps"] if immediate else 1e-6,
                                requires_grad, quant=quant, immediate_norm=immediate)
            yield replace(candidate(nodes, desc, bindings), gamma_folding=guard)
        except ValueError as exc:
            rejected.append(GlueRejection(op.op_id, str(exc)))


def discover_glue_candidates(spec, **options):
    return tuple(_discover(spec, sink_commutative_frontier(spec.ops), [], **options))


def _contract(c, digest):
    desc = c.descriptor
    smem = desc.smem_bytes
    regs = 64
    # Estimates only. A backend must attach a binary occupancy certificate.
    occ = IslandOccupancy(regs, smem, 0, 0, 0, 0, 0, "", False)
    alloc = (SmemUnionAllocation(0, 0, smem, 0, 1),) if smem else ()
    accesses = []
    if isinstance(desc, PostQKVGlue):
        # Grid X is the fastest varying index. A workgroup may straddle
        # the Q/K or K/V boundary when a head count is not divisible by four.
        start = 0
        for slot, heads in enumerate((desc.h_q, desc.h_kv, desc.h_kv)):
            width = desc.rope_spec.head_dim * (1 if slot and desc.kv_codec == "fp8" else 2)
            owners = tuple(row + desc.m * ((start + h) // 4)
                           for row in range(desc.m) for h in range(heads))
            op_id = c.op_ids[-1] if slot else c.op_ids[0]
            if slot and isinstance(desc.binding, DirectAppendBinding):
                for row, pos in enumerate(desc.binding.slots):
                    if pos >= 0:
                        accesses.append(TileAccess(op_id, slot, pos * heads * width, width, width,
                                                   heads, True, owners[row*heads:(row+1)*heads]))
            else:
                accesses.append(TileAccess(op_id, slot, 0, width, width, len(owners), True, owners))
            start += heads
    else:
        widths = [2 * desc.d]
        if desc.immediate_norm:
            widths.append(2 * desc.d)
            if desc.emit_rrms or desc.requires_grad:
                widths.append(4)
            if desc.quant:
                widths.extend((desc.d, 4))
        accesses = [TileAccess(c.op_ids[-1] if slot else c.op_ids[0], slot, 0, w, w, desc.m, True)
                    for slot, w in enumerate(widths)]
    return MicroIslandSpec(digest, "gpu", MicroIslandTier.TIER1_INTRA_WG, SyncScope.WORKGROUP,
                           c.start, c.stop, c.op_ids, desc.grid, (desc.threads, 1, 1), smem, regs,
                           tuple(accesses), alloc, (0,) if smem else (), (), BarrierKind.NONE, BarrierKind.DEVICE_RAW,
                           0, None, occ, None)


def build_glue_plan(spec, *, source_digest=None, hard_cuts=(), launch_saving_ns=1, **options):
    """Price by removed dispatches, using a unit weight unless a launch cost is supplied."""
    ops = sink_commutative_frontier(spec.ops, hard_cuts=hard_cuts)
    ids = tuple(op.op_id for op in ops)
    digest = source_digest or sha256(repr(ops).encode()).hexdigest()
    rejected = []
    choices = {}
    intervals = []
    for c in _discover(spec, ops, rejected, **options):
        key = f"{c.family}_{c.start}"
        choices[key] = c
        contract = _contract(c, digest)
        cost = 1
        if isinstance(c.descriptor, PostProjGlue) and c.descriptor.variant is PostProjVariant.OPTION_A:
            cost += int(c.descriptor.immediate_norm)
        intervals.append(IntervalCandidate(c.start, c.stop, contract.tier, (c.stop - c.start - cost) * launch_saving_ns,
                                           key, contract.tg_mem_bytes, island=contract))
    producers = {t.name: i for i, op in enumerate(ops) for t in op.outputs}
    edges = tuple((producers[k], i) for i, op in enumerate(ops) for k in op.inputs if k in producers)
    partition = partition_micro_islands(ids, intervals, source_digest=digest, dag_edges=edges,
                                        hard_cuts=hard_cuts)
    selected = []
    for _, _, key, _ in partition.selected_intervals:
        c = choices[key]
        if isinstance(c.descriptor, PostQKVGlue):
            programs = (lower_post_qkv_glue(c.descriptor, name=key),)
        else:
            programs = lower_post_proj_glue(c.descriptor, name=key)
        meta = dict(source_op=c.op_ids[0], source_ops=c.op_ids, bindings=c.bindings)
        programs = tuple(replace(p, metadata=dict(p.metadata, **meta)) for p in programs)
        for p in programs:
            p.validate()
        selected.append(GlueSelection(c, programs))
    rejected.extend(GlueRejection(k, why) for k, why in partition.rejected)
    return GluePlan(digest, ids, tuple(selected), tuple(rejected), partition)
