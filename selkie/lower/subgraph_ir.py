"""Immutable named-axis SSA row programs and a NumPy reference evaluator.

The leading m axis is dynamic. Storage tensors describe logical elements,
including for packed four-bit rows. Low nibbles come first with a zero high
nibble on odd tails. Reduced axes disappear from the SSA type even with
keepdims, since named broadcasting restores singleton axes implicitly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from hashlib import sha256
import json
from math import isfinite, prod
import re
from typing import ClassVar

import numpy as np

from ..algebra.layout import LayoutView
from ..numeric import bf16_fence_np, swar_e4m3fn_pack, swar_e4m3fn_unpack
from ..numcheck.types import AtomicPolicy, CaseSpec
from ..rope import RoPESpec, apply_rope_reference, compute_inv_freq_f32, compute_rope_mscale_f32


class OpKind(str, Enum):
    LOAD = "load"
    ELEMENTWISE = "elementwise"
    ROW_OR_BLOCK_REDUCE = "row_or_block_reduce"
    QUANT_DEQUANT = "quant_dequant"
    EPILOGUE_HOOK = "epilogue_hook"
    STORE = "store"


_FLOAT = ("f32", "f16", "bf16")
_TYPES = dict(f32=np.float32, f16=np.float16, bf16=np.float32, i32=np.int32,
              i8=np.int8, u8=np.uint8, mxfp8=np.uint8, nvfp4=np.uint8, q4_g64=np.uint8)
BLOCK = {"i8": 0, "mxfp8": 32, "nvfp4": 16, "q4_g64": 64}
_PACKED = ("nvfp4", "q4_g64")


def _pairs(data):
    items = data.items() if isinstance(data, dict) else data
    pairs = tuple(sorted((k, v) for k, v in items))
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    hash(pairs)
    return pairs


def _ints(*xs, minimum=1):
    return all(type(x) is int and minimum <= x <= 2**31 - 1 for x in xs)


def _identifier(name):
    return isinstance(name, str) and re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", name)


@dataclass(frozen=True, slots=True)
class NumericContract:
    compute_dtype: str = "f32"
    acc_dtype: str = "f32"
    reduce_dtype: str = "f32"
    allow_fast_math: bool = False
    require_strict_order: bool = True
    atol: float = 2e-6
    rtol: float = 2e-5
    ulp_limit: int = 1

    def __post_init__(self):
        if (self.compute_dtype != "f32" or self.acc_dtype != "f32" or self.reduce_dtype != "f32"
                or self.allow_fast_math is not False or self.require_strict_order is not True):
            raise ValueError("strict FP32 compute, accumulation and reduction required")
        if not (_ints(self.ulp_limit, minimum=0) and all(
                type(t) in (float, int) and isfinite(t) and t >= 0 for t in (self.atol, self.rtol))):
            raise ValueError("invalid numeric tolerance")


@dataclass(frozen=True, slots=True)
class CodecPackLayout:
    codec: str
    group_size: int | None = None
    packed_bits: int | None = None
    elements_per_byte: int | None = None
    scale_dtype: str | None = None
    tensor_scale_dtype: str | None = None
    zero_point_dtype: str | None = None
    round_mode: str = "rne"
    layout: str = "row_major"

    def __post_init__(self):
        if self.codec not in BLOCK:
            raise ValueError("unknown codec")
        if self.codec == "nvfp4" and self.scale_dtype == "fp8_e4m3fn":
            object.__setattr__(self, "scale_dtype", "e4m3fn")
        packed = self.codec in _PACKED
        expected = dict(group_size=BLOCK[self.codec], packed_bits=4 if packed else 8,
                        elements_per_byte=2 if packed else 1,
                        scale_dtype={"nvfp4": "e4m3fn", "mxfp8": "e8m0"}.get(self.codec, "f32"),
                        tensor_scale_dtype="f32" if self.codec == "nvfp4" else None,
                        zero_point_dtype="f32" if self.codec == "q4_g64" else None,
                        round_mode="rne", layout="row_major")
        for key, value in expected.items():
            if getattr(self, key) is None:
                object.__setattr__(self, key, value)
            elif getattr(self, key) != value:
                raise ValueError(f"incompatible {self.codec} layout field {key}")


@dataclass(frozen=True, slots=True)
class ReductionStage:
    mode: str = "single_tg"
    split_axis: str = ""
    split_factor: int = 1
    threads_per_group: int = 256
    partial_dtype: str = "f32"
    merge_op: str = "sum"
    stage_index: int = 0

    def __post_init__(self):
        split = self.mode == "split_2pass"
        if (self.mode not in ("single_tg", "split_2pass", "warp_shuffle")
                or self.partial_dtype != "f32"
                or self.merge_op not in ("sum", "min", "max", "lse", "topk_merge")
                or not _ints(self.split_factor, self.threads_per_group)
                or not _ints(self.stage_index, minimum=0)
                or self.stage_index not in ((0, 1) if split else (0,))
                or split != (self.split_factor > 1)
                or (split and (self.split_axis == "m" or not re.fullmatch("[a-z]", self.split_axis)))):
            raise ValueError("invalid reduction stage or non-FP32 partials")

    def validate(self, dims):
        if self.split_axis and self.split_factor > dims.get(self.split_axis, 0):
            raise ValueError("unknown split axis or too many groups")


@dataclass(frozen=True, slots=True)
class TileSpec:
    row_tile: int = 1
    vec_width: int = 4
    reduce_tile: int = 128
    block_m: int = 1
    block_k: int = 128
    pad_to: int = 1
    shared_pad: int = 0


@dataclass(frozen=True, slots=True)
class StageSpec:
    stage_id: int = 0
    name: str = "row"
    op_ids: tuple[int, ...] = ()
    kind: str = "fused"
    grid_dims: tuple[int, ...] = (1, 1, 1)
    block_dims: tuple[int, ...] = (256, 1, 1)
    vector_width: int = 4
    shared_bytes: int = 0
    vmem_bytes: int = 0
    barrier_guarded: bool = True
    reduction_stage: ReductionStage | None = None
    register_estimate: int = 0

    def __post_init__(self):
        for key in ("op_ids", "grid_dims", "block_dims"):
            object.__setattr__(self, key, tuple(getattr(self, key)))


@dataclass(frozen=True, slots=True)
class Tensor:
    name: str
    axes: str
    dtype: str = "f32"


@dataclass(frozen=True, slots=True)
class Load:
    kind: ClassVar = OpKind.LOAD
    out: str
    tensor: Tensor
    axes: str | None = None
    offset: int = 0
    strides: tuple[int, ...] = ()
    index: str = ""
    gather_index: str = ""
    broadcast_from: str = ""
    layout: str = "row_major"
    codec: CodecPackLayout | None = None
    view: LayoutView | None = None

    def __post_init__(self):
        if self.index and self.gather_index and self.index != self.gather_index:
            raise ValueError("conflicting gather indices")
        object.__setattr__(self, "index", self.index or self.gather_index)
        object.__setattr__(self, "gather_index", self.index)
        object.__setattr__(self, "strides", tuple(self.strides))


@dataclass(frozen=True, slots=True)
class Elementwise:
    kind: ClassVar = OpKind.ELEMENTWISE
    out: str
    op: str
    args: tuple[str | float, ...]
    dtype: str = "f32"
    width: int = 0
    acc_dtype: str = "f32"
    params: tuple[tuple[str, float], ...] = ()
    # (x, position) computes angles inline. (x, cos, sin) consumes scaled
    # tables, retaining adjacent pairing for historical width-only programs.
    rope_spec: RoPESpec | None = None

    def __post_init__(self):
        if self.rope_spec is not None:
            if (self.op != "rope" or not isinstance(self.rope_spec, RoPESpec)
                    or self.width not in (0, self.rope_spec.rotary_dim)):
                raise ValueError("invalid rotary descriptor")
            object.__setattr__(self, "width", self.rope_spec.rotary_dim)
        if self.acc_dtype != "f32":
            raise ValueError("expressions require FP32 arithmetic")
        params = dict(_pairs(self.params))
        args = tuple(self.args)
        if params:
            names = {"affine": ("scale", "bias"), "bias_add": ("bias",),
                     "scale": ("scale",), "clip": ("min", "max")}.get(self.op)
            if not names or set(params) != set(names) or len(args) != 1:
                raise ValueError("invalid expression parameters")
            args += tuple(params[name] for name in names)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "params", ())


@dataclass(frozen=True, slots=True)
class EpilogueHook(Elementwise):
    """A pure expression in the closed vocabulary of Elementwise."""
    kind: ClassVar = OpKind.EPILOGUE_HOOK


@dataclass(frozen=True, slots=True)
class RowOrBlockReduce:
    """Reduce one named dimension.

    An expert_runs result is the stable destination of each input record.
    Optional start and length outputs identify its contiguous equal-key run
    in the sorted stream. The destination minus start is the within-run offset.
    """
    kind: ClassVar = OpKind.ROW_OR_BLOCK_REDUCE
    out: str
    op: str
    src: str
    axis: str
    k_axis: str = ""
    indices: str = ""
    k: int = 0
    keepdims: bool = False
    acc_dtype: str = "f32"
    tie_break: str = "lower_index"
    reduction_stage: ReductionStage | None = None
    weight: str = ""
    run_start: str = ""
    run_length: str = ""

    def __post_init__(self):
        if self.acc_dtype != "f32":
            raise ValueError("reductions require FP32 accumulation")
        if (self.run_start or self.run_length) and not (
                self.op == "expert_runs" and self.run_start and self.run_length):
            raise ValueError("run starts and lengths must be requested together for expert_runs")
        if self.op == "topk" and not self.k_axis:
            object.__setattr__(self, "k_axis", "k")


@dataclass(frozen=True, slots=True)
class QuantDequant:
    kind: ClassVar = OpKind.QUANT_DEQUANT
    out: str
    src: str
    codec: str
    scale: str
    decode: bool = False
    tensor_scale: float = 1.
    bias: str = ""
    layout: CodecPackLayout | None = None

    def __post_init__(self):
        if self.layout is None:
            object.__setattr__(self, "layout", CodecPackLayout(self.codec))


@dataclass(frozen=True, slots=True)
class Store:
    kind: ClassVar = OpKind.STORE
    tensor: Tensor
    src: str
    index: str = ""
    flatten: bool = False
    active_mask: bool = True
    codec: CodecPackLayout | None = None
    layout: str = "row_major"
    view: LayoutView | None = None


Node = Load | Elementwise | EpilogueHook | RowOrBlockReduce | QuantDequant | Store


def inputs(n: Node) -> tuple[str, ...]:
    if isinstance(n, Elementwise):
        return tuple(x for x in n.args if isinstance(x, str))
    if isinstance(n, RowOrBlockReduce):
        return (n.src, n.weight) if n.weight else (n.src,)
    if isinstance(n, QuantDequant):
        return (n.src,) + ((n.scale,) if n.decode else ()) + ((n.bias,) if n.bias else ())
    return ((n.src,) if isinstance(n, Store) else ()) + ((n.index,) if n.index else ())


def strides(shape):
    return tuple(prod(shape[j + 1:]) for j in range(len(shape)))


def _union(*axes):
    out = "".join(dict.fromkeys("".join(axes)))
    return "m" + out.replace("m", "") if "m" in out else out


_ARITY = dict(add=2, sub=2, mul=2, div=2, max=2, min=2, neg=1, abs=1, exp=1, log=1, pack_e4m3=1,
              rsqrt=1, sqrt=1, tanh=1, sigmoid=1, silu=1, gelu=1, fma=3, cast=1, clip=3,
              affine=3, rope=3, select=3, where=3, cmp=2, bias_add=2, scale=2, gather=2)
_REDUCE = ("sum", "max", "min", "sum_sq", "mean", "dot", "argmax", "topk",
           "lse", "softmax", "prefix_scan", "expert_runs")


def _physical_dims(t, d):
    """Extents in address units, including the high padding nibble on odd rows."""
    shape = tuple(d[a] for a in t.axes)
    if t.dtype in _PACKED:
        if not shape:
            raise ValueError("packed storage requires a row width")
        shape = (*shape[:-1], shape[-1] + shape[-1] % 2)
    return shape


def _validate_view(n, axes, d):
    t, view = n.tensor, n.view
    if not isinstance(view, LayoutView) or n.index:
        raise ValueError("invalid or indexed layout view")
    base = view.base_layout
    bits = 16 if t.dtype == "bf16" else np.dtype(_TYPES[t.dtype]).itemsize * 8
    if t.dtype in _PACKED:
        bits = 4
    storage = _physical_dims(t, d)
    if base.unit_bits != bits or view.storage_bits > prod(storage) * bits:
        raise ValueError("view address unit or storage mismatch")
    dims = tuple(d[a] for a in axes)
    # A static panel table exposes just the populated prefix of its
    # (panel, lane, column) domain. The row guard excludes padding.
    mapped = t.axes.startswith("m")
    panel = (isinstance(n, Load) and not mapped and len(dims) == 2
             and view.logical.dims == ((dims[0] + 63) // 64, 64, dims[1])
             and base.stride.steps == (64 * dims[1], 1, 64))
    if not panel and dims != view.logical.dims:
        raise ValueError("view shape mismatch")
    if isinstance(n, Store):
        if n.flatten or t.dtype in _PACKED:
            raise ValueError("flattened or packed view stores unsupported")
        if not view.is_injective():
            raise ValueError("store view must be injective")
    if mapped and (not axes.startswith("m") or (d["m"] > 1 and base.stride.steps[0] != prod(storage[1:]))):
        raise ValueError("invalid dynamic row stride")
    if axes.startswith("m") and not panel and base.stride.steps[0] and not view.is_row_isolated():
        raise ValueError("view must isolate dynamic rows")


def _load_axes(n, d):
    src = n.tensor.axes
    axes = n.axes if n.axes is not None else ("m" + src[1:] if n.index else src)
    if set(axes) - d.keys() or not _ints(n.offset, *n.strides, minimum=0):
        raise ValueError("invalid load view")
    if n.tensor.dtype in _PACKED and (axes in ("", "m") or src in ("", "m")):
        raise ValueError("packed loads require a distinct feature axis")
    if n.view is not None:
        if n.strides or n.offset or n.broadcast_from:
            raise ValueError("conflicting load view addressing")
        _validate_view(n, axes, d)
        return axes
    if n.broadcast_from:
        if (n.broadcast_from != src or set(src) - set(axes)
                or n.index or n.strides or n.offset):
            raise ValueError("invalid broadcast")
        return axes
    if n.tensor.dtype in _PACKED and n.index:
        raise ValueError("indexed packed loads unsupported")
    if not n.strides and not n.index and axes != src:
        raise ValueError("renamed axes require an explicit view or broadcast")
    shape = _physical_dims(n.tensor, d)
    st = n.strides or strides(shape)
    if len(st) != len(axes):
        raise ValueError("inconsistent load strides")
    first = 0
    if n.index or src.startswith("m"):
        if not src or not axes.startswith("m") or st[0] != prod(shape[1:]):
            raise ValueError("invalid row stride")
        first = 1
    if n.offset + sum((d[a] - 1) * s for a, s in zip(axes[first:], st[first:])) >= prod(shape[first:]):
        raise ValueError("view exceeds storage or crosses a row boundary")
    return axes


def _expression_axes(n, values, d):
    integer_gather = n.op == "gather" and n.dtype == "i32"
    inline = n.rope_spec is not None and len(n.args) == 2
    if ((not inline and _ARITY.get(n.op) != len(n.args)) or n.acc_dtype != "f32"
            or (not integer_gather and n.dtype not in (("u8",) if n.op == "pack_e4m3" else _FLOAT))
            or (n.op != "rope" and n.width)
            or any(not isinstance(x, str) and (type(x) not in (int, float) or not isfinite(x))
                   for x in n.args)):
        raise ValueError("invalid expression or non-FP32 arithmetic")
    args = [values[x] for x in inputs(n)]
    if n.op == "gather":
        if (len(args) != 2 or args[1].dtype != "i32" or len(args[0].axes) < 2
                or (integer_gather and args[0].dtype != "i32")
                or args[0].axes[:-1] != args[1].axes[:-1]):
            raise ValueError("gather requires matching prefixes and integer indices")
        return args[1].axes
    if n.op == "rope":
        if not isinstance(n.args[0], str):
            raise ValueError("expected rotary input")
        a = args[0].axes
        if not a or a == "m" or not _ints(n.width) or n.width % 2 or n.width > d[a[-1]]:
            raise ValueError("invalid rotary width")
        spec = n.rope_spec
        if spec and (spec.head_dim != d[a[-1]] or args[0].dtype not in _FLOAT):
            raise ValueError("rotary input requires an explicit head axis")
        if inline:
            if spec.trig_mode != "inline_f32" or len(args) != 2 or not a.startswith("m"):
                raise ValueError("expected inline rotary positions")
            if spec.mrope_sections:
                if args[1].axes != "ms" or d["s"] != len(spec.mrope_sections):
                    raise ValueError("expected section positions")
            elif args[1].axes != "m":
                raise ValueError("expected per-row positions")
            return a
        if spec and (spec.trig_mode != "step_f32_table" or len(args) != 3):
            raise ValueError("expected rotary step tables")
        for angle in args[1:]:
            if ((spec and angle.dtype != "f32") or not angle.axes or d[angle.axes[-1]] != n.width // 2
                    or set(angle.axes[:-1]) - set(a[:-1]) or angle.axes[-1] in a[:-1]):
                raise ValueError("invalid rotary angle axes")
        return a
    return _union(*(x.axes for x in args))


def _reduction(n, values, d):
    src = values[n.src]
    a = src.axes
    if (n.op not in _REDUCE or n.acc_dtype != "f32" or n.tie_break != "lower_index"
            or n.axis not in d or n.axis == "m" or n.axis not in a
            or bool(n.weight) != (n.op == "dot")
            or (n.op != "topk" and (n.k_axis or n.indices or n.k))):
        raise ValueError("invalid reduction, axis, tie policy or accumulation dtype")
    if n.reduction_stage is not None:
        if (not isinstance(n.reduction_stage, ReductionStage)
                or n.reduction_stage.split_axis not in ("", n.axis)):
            raise ValueError("incorrect reduction stage or split axis")
        n.reduction_stage.validate(d)
    if n.op == "expert_runs":
        if src.dtype != "i32" or a != "m" + n.axis:
            raise ValueError("expected a matrix of integer route indices")
        return a, "i32"
    if n.op in ("prefix_scan", "softmax"):
        return a, "f32"
    if n.op == "dot":
        w = values[n.weight].axes
        if n.axis not in w:
            raise ValueError("dot products require a common axis")
        a = _union(a, w)
    a = a.replace(n.axis, "")
    if n.op == "topk":
        if (n.k_axis not in d or d[n.k_axis] > d[n.axis] or n.k not in (0, d[n.k_axis])
                or n.k_axis in a or not _identifier(n.indices)):
            raise ValueError("invalid topk selection")
        a += n.k_axis
    return a, "i32" if n.op == "argmax" else "f32"


def _codec_params(codec, tensor_scale, bias):
    if (codec not in BLOCK or type(tensor_scale) not in (float, int)
            or not isfinite(tensor_scale) or tensor_scale <= 0
            or (codec != "nvfp4" and tensor_scale != 1)
            or (codec != "q4_g64" and bias is not None)):
        raise ValueError("invalid codec, tensor scale or bias")


def _quant(n, values, d):
    _codec_params(n.codec, n.tensor_scale, n.bias or None)
    a = values[n.src].axes
    if n.layout != CodecPackLayout(n.codec) or len(a) < 2 or a[0] != "m":
        raise ValueError("invalid codec layout or axes")
    b = BLOCK[n.codec]
    if b and d.get("b") != (d[a[-1]] + b - 1) // b:
        raise ValueError("incorrect number of scale blocks")
    scale = Tensor(n.scale, a[:-1] + "b" if b else "m",
                   "u8" if n.codec in ("nvfp4", "mxfp8") else "f32")
    if n.bias and values[n.bias] != Tensor(n.bias, scale.axes, "f32"):
        raise ValueError("invalid group bias")
    if n.decode:
        if values[n.scale] != scale or values[n.src].dtype != n.codec:
            raise ValueError("incompatible codes or scale")
    elif values[n.src].dtype not in _FLOAT:
        raise ValueError("expected floating input for encoding")
    return scale


@dataclass(frozen=True, slots=True)
class SubgraphProgram:
    name: str = "row"
    axes: tuple[str, ...] = ()
    ops: tuple[Node, ...] = ()
    outputs: tuple[str, ...] = ()
    numeric_contract: NumericContract = NumericContract()
    dims: tuple[tuple[str, int], ...] = ()
    stages: tuple[StageSpec, ...] = ()
    tile_spec: TileSpec = TileSpec()
    metadata: tuple[tuple[str, object], ...] = field(default=(), compare=False, hash=False)
    row_schedule: str = ""

    stage_type: ClassVar = StageSpec
    reduction_type: ClassVar = ReductionStage
    dependencies: ClassVar = staticmethod(inputs)

    def expert_bound(self, src):
        """Only an SSA selection index proves a bounded expert domain.

        A loaded i32 tensor has no such guarantee, regardless of its name
        or the dimensions of other tensors in the program.
        """
        for op in self.ops:
            if isinstance(op, RowOrBlockReduce) and (
                    (op.op == "topk" and op.indices == src)
                    or (op.op == "argmax" and op.out == src)):
                return dict(self.dims)[op.axis]
        return None

    def __post_init__(self):
        dims = _pairs(self.dims)
        ops = tuple(self.ops)
        outputs = tuple(self.outputs) or tuple(n.tensor.name for n in ops if isinstance(n, Store))
        object.__setattr__(self, "dims", dims)
        object.__setattr__(self, "axes", tuple(self.axes) or tuple(dict(dims)))
        object.__setattr__(self, "ops", ops)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "stages", tuple(self.stages))
        object.__setattr__(self, "metadata", _pairs(self.metadata))

    def canonical_digest(self) -> str:
        """Bind the declaration, typed SSA and schedule, excluding annotations."""
        data = asdict(self)
        del data["metadata"]
        if not self.row_schedule:
            del data["row_schedule"]
        data["axes"] = sorted(self.axes)
        for node, op in zip(data["ops"], self.ops):
            node["kind"] = op.kind.value
            if isinstance(op, Elementwise):
                if op.rope_spec is None:
                    del node["rope_spec"]
                else:
                    node["rope_spec_digest"] = op.rope_spec.digest()
            if isinstance(op, (Load, Store)):
                if op.view is None:
                    del node["view"]
                else:
                    node["view"] = op.view.to_dict()
        return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode()).hexdigest()

    def _schedule(self, d):
        if self.row_schedule not in ("", "head_local", "register_row"):
            raise ValueError("unknown row schedule")
        t = self.tile_spec
        if not (isinstance(t, TileSpec)
                and _ints(t.row_tile, t.vec_width, t.reduce_tile, t.block_m, t.block_k, t.pad_to)
                and _ints(t.shared_pad, minimum=0)):
            raise ValueError("invalid tile shape")
        seen = set()
        for s in self.stages:
            if not isinstance(s, StageSpec) or s.barrier_guarded is not True:
                raise ValueError("dynamic rows require a uniform barrier guard")
            if (s.stage_id in seen or s.kind not in ("fused", "split_partials", "split_merge", "histogram",
                                                     "topk_select", "scatter_runs", "scatter_validate")
                    or not _ints(s.stage_id, s.shared_bytes, s.vmem_bytes, s.register_estimate,
                                                minimum=0)
                    or not 1 <= len(s.block_dims) <= 3 or not 1 <= len(s.grid_dims) <= 3
                    or not _ints(*s.block_dims, *s.grid_dims, s.vector_width)
                    or tuple(sorted(set(s.op_ids))) != s.op_ids
                    or any(type(i) is not int or not 0 <= i < len(self.ops) for i in s.op_ids)):
                raise ValueError("invalid stage")
            seen.add(s.stage_id)
            if s.reduction_stage is not None:
                if not isinstance(s.reduction_stage, ReductionStage):
                    raise ValueError("expected a reduction stage")
                s.reduction_stage.validate(d)

    def validate(self) -> dict[str, Tensor]:
        d = dict(self.dims)
        if (not _identifier(self.name) or "m" not in d or sorted(self.axes) != sorted(d)
                or any(not re.fullmatch("[a-z]", a) or not _ints(size) for a, size in self.dims)):
            raise ValueError("invalid program name, axes or extents")
        if type(self.numeric_contract) is not NumericContract:
            raise ValueError("expected a strict numeric contract")
        self._schedule(d)
        values, buffers, writes = {}, {}, set()

        def check(t):
            if (not _identifier(t.name) or t.dtype not in _TYPES or set(t.axes) - d.keys()
                    or len(set(t.axes)) != len(t.axes) or "m" in t.axes[1:]
                    or prod(d[i] for i in t.axes) > 2**31 - 1):
                raise ValueError(f"invalid tensor {t}")

        def define(t):
            check(t)
            if t.name in values:
                raise ValueError(f"duplicate SSA definition {t.name}")
            values[t.name] = t

        for n in self.ops:
            if type(n) not in (Load, Store, Elementwise, EpilogueHook, RowOrBlockReduce, QuantDequant):
                raise ValueError("unknown primitive")
            for name in inputs(n):
                if name not in values:
                    raise ValueError(f"undefined or cyclic SSA reference {name}")
                if (values[name].dtype in ("nvfp4", "q4_g64", "mxfp8")
                        and not isinstance(n, (Store, QuantDequant))):
                    raise ValueError("decode packed values before arithmetic")
            dtype = "f32"
            if isinstance(n, (Load, Store)):
                t = n.tensor
                check(t)
                if (t.name in writes or n.layout != "row_major"
                        or (n.codec is not None and n.codec != CodecPackLayout(t.dtype))):
                    raise ValueError("invalid layout or buffer alias")
                if n.index and (values[n.index] != Tensor(n.index, "m", "i32")
                                or not t.axes or t.axes.startswith("m")):
                    raise ValueError("expected i32 row indices into a static table")
                if isinstance(n, Store):
                    src = values[n.src]
                    if n.active_mask is not True:
                        raise ValueError("uniform active row mask required")
                    if n.view is not None:
                        _validate_view(n, src.axes, d)
                    if (t.name in buffers or not src.axes.startswith("m") or not t.axes
                            or t.axes.startswith("m") == bool(n.index)
                            or (t.dtype != src.dtype and (t.dtype not in _FLOAT or src.dtype not in _FLOAT))):
                        raise ValueError(f"incompatible store layout, dtype or alias {t.name}")
                    if n.view is None and ((src.axes[1:] != t.axes[1:] and not n.flatten)
                            or prod(d[a] for a in src.axes[1:]) != prod(d[a] for a in t.axes[1:])
                            or (t.dtype in _PACKED and src.axes[-1] != t.axes[-1])):
                        raise ValueError(f"incompatible store layout, dtype or alias {t.name}")
                    writes.add(t.name)
                    continue
                if buffers.setdefault(t.name, t) != t:
                    raise ValueError("inconsistent storage declarations")
                axes, dtype = _load_axes(n, d), t.dtype
            elif isinstance(n, Elementwise):
                axes, dtype = _expression_axes(n, values, d), n.dtype
            elif isinstance(n, RowOrBlockReduce):
                axes, dtype = _reduction(n, values, d)
                if n.op == "topk":
                    define(Tensor(n.indices, axes, "i32"))
                if n.run_start:
                    define(Tensor(n.run_start, axes, "i32"))
                    define(Tensor(n.run_length, axes, "i32"))
            else:
                scale = _quant(n, values, d)
                axes = values[n.src].axes
                if not n.decode:
                    dtype = n.codec
                    define(scale)
            define(Tensor(n.out, axes, dtype))
        if not writes or set(self.outputs) != writes or len(writes) != len(self.outputs):
            raise ValueError("outputs must name each stored tensor exactly once")
        if self.row_schedule:
            self._validate_local_schedule(values, d)
        return values

    def _validate_local_schedule(self, values, d):
        """Prove the stronger ownership assumptions used by the tiled emitters."""
        stores = [n for n in self.ops if isinstance(n, Store)]
        reductions = [n for n in self.ops if isinstance(n, RowOrBlockReduce)]
        quant = [n for n in self.ops if isinstance(n, QuantDequant)]
        head = self.row_schedule == "head_local"
        threads = 128 if head else (256 if d.get("d", 0) <= 8192 else 512)
        if (any(s.view or s.flatten for s in stores)
                or any(r.op != "sum_sq" or r.axis != "d" or not r.reduction_stage
                       or r.reduction_stage.threads_per_group != threads for r in reductions)
                or any(isinstance(n, Load) and n.index for n in self.ops)):
            raise ValueError("incompatible local schedule")
        if head:
            if (not {"h", "k", "d"} <= d.keys() or d["h"] % d["k"] or d["d"] > 256
                    or quant or tuple(values[s.src].axes for s in stores) != ("mhd", "mkd", "mkd")
                    or stores[0].index or stores[1].index != stores[2].index
                    or (stores[1].index and any(s.tensor.axes != "ckd" for s in stores[1:]))
                    or any(values[r.out].axes not in ("mh", "mk") for r in reductions)):
                raise ValueError("incompatible head schedule")
        elif (not 0 < d.get("d", 0) <= 16384 or len(reductions) != 1 or len(quant) > 1
              or any(q.codec != "i8" or q.decode for q in quant)
              or any(s.index or s.tensor.axes not in ("md", "m") for s in stores)
              or values[reductions[0].src].axes != "md"):
            raise ValueError("incompatible register schedule")


# Storage codecs. Scale axes for grouped formats replace the final axis with
# the number of (possibly partial) groups. INT8 uses one scale per whole row.
def pack_nvfp4_nibbles(codes):
    """Pack integer codes 0..15 in increasing logical order."""
    x = np.asarray(codes)
    if x.ndim == 0 or x.dtype.kind not in "iu" or np.any((x < 0) | (x > 15)):
        raise ValueError("expected unsigned four-bit codes")
    out = x[..., ::2].astype(np.uint8)
    out[..., :x.shape[-1] // 2] |= x[..., 1::2].astype(np.uint8) << 4
    return out


def unpack_nvfp4_nibbles(codes, width=None):
    x = np.asarray(codes)
    if x.ndim == 0 or x.dtype != np.uint8:
        raise ValueError("expected packed bytes")
    if width is None:
        width = x.shape[-1] * 2
    if not _ints(width) or (width + 1) // 2 != x.shape[-1]:
        raise ValueError("invalid packed width")
    out = np.empty((*x.shape[:-1], width), np.uint8)
    out[..., ::2] = x & 15
    out[..., 1::2] = x[..., :width // 2] >> 4
    return out


pack_q4_g64_nibbles = pack_nvfp4_nibbles
unpack_q4_g64_nibbles = unpack_nvfp4_nibbles


_E2M1 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
_E4M3 = swar_e4m3fn_unpack(np.arange(127, dtype=np.uint8)).astype(float)


def _nearest(x, table):
    hi = np.searchsorted(table, x).clip(1, len(table) - 1)
    mid = (table[hi] + table[hi - 1]) * .5
    return np.where((x > mid) | ((x == mid) & (hi % 2 == 0)), hi, hi - 1).astype(np.uint8)


def _e4m3(x):
    if x.dtype == np.float32:
        return swar_e4m3fn_pack(x)
    return _nearest(abs(x), _E4M3) | (np.signbit(x).astype(np.uint8) << 7)


def _group_bias(bias, shape):
    if bias is None:
        return 0.
    x = np.asarray(bias, np.float32)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError("expected one finite bias per group")
    return x


def encode_codec(x, codec, *, tensor_scale=1., bias=None):
    """Return packed codes and stored scales. Optional group bias is an input.

    NVFP4 uses an explicit tensor multiplier on the decoded block scale.
    Unsigned four-bit affine groups represent [bias, bias + 15 * scale].
    Choose each group's lower endpoint for signed data, or omit for zero bias.
    """
    _codec_params(codec, tensor_scale, bias)
    x = np.asarray(x)
    if x.dtype != np.float32:
        x = x.astype(np.float64)
    if not x.ndim or not x.shape[-1] or (codec != "mxfp8" and not np.isfinite(x).all()):
        raise ValueError("expected finite, nonempty rows")
    if codec == "i8":
        if x.ndim == 1:
            codes, scales = encode_i8(x[None])
            return codes[0], scales[0]
        scale = np.max(abs(x), axis=tuple(range(1, x.ndim))) / 127
        denom = np.where(scale == 0, 1, scale).reshape((-1,) + (1,) * (x.ndim - 1))
        return np.rint(x / denom).clip(-127, 127).astype(np.int8), scale.astype(np.float32)
    group = BLOCK[codec]
    width = x.shape[-1]
    groups = (width + group - 1) // group
    starts = np.arange(0, width, group)
    if codec == "q4_g64":
        lower = _group_bias(bias, (*x.shape[:-1], groups))
        peak = np.maximum.reduceat(x, starts, axis=-1)
        scale = (np.maximum(peak - lower, 0) / 15).astype(np.float32)
        if bias is not None:
            x = x - lower.repeat(group, -1)[..., :width]
    else:
        peak = np.maximum.reduceat(abs(x), starts, axis=-1)
        if codec == "mxfp8":
            # Subtract the FP64 bias and 8, then add the E8M0 bias.
            u = np.asarray(peak, np.float64).view(np.uint64) & np.uint64(0x7fffffffffffffff)
            er = (u >> np.uint64(52)).astype(np.int32)
            scale = np.where(er == 0x7ff, 255, np.clip(er - 904, 0, 254)).astype(np.uint8)
        else:
            scale = _e4m3(peak / (6 * tensor_scale))
            # For the first two subnormal scales, a rounded E2M1 peak
            # of 3 or 4 can cause the scale to shrink on re-encoding.
            # Use the smallest nonzero scale through the 4/6 midpoint
            # of scale 2. Values below half a code step round to zero.
            unit = tensor_scale / 512
            scale = np.where(peak <= 10 * unit, (peak > .25 * unit).astype(np.uint8), scale)
    factor = _factor(scale, codec, tensor_scale, x.dtype)
    y = x / np.where(factor == 0, 1, factor).repeat(group, -1)[..., :width]
    if codec == "mxfp8":
        return np.where(np.isnan(y), np.uint8(127), _e4m3(y)), scale
    if codec == "nvfp4":
        code = _nearest(abs(y), _E2M1) | (np.signbit(y).astype(np.uint8) << 3)
    else:
        code = np.rint(y).clip(0, 15).astype(np.uint8)
    return pack_nvfp4_nibbles(code), scale


def _factor(scale, codec, tensor_scale, dtype):
    if codec == "mxfp8":
        return np.exp2(np.where(scale == 255, np.nan, scale.astype(dtype) - 127))
    if codec == "nvfp4":
        if np.any((scale & 127) == 127):
            raise ValueError("invalid E4M3FN scale")
        return swar_e4m3fn_unpack(scale).astype(dtype) * tensor_scale
    return scale.astype(dtype)


def decode_codec(codes, scales, codec, *, width=None, tensor_scale=1., bias=None, dtype=np.float64):
    """Decode a physical code buffer. Supply logical width for odd nibble tails."""
    _codec_params(codec, tensor_scale, bias)
    q, s = np.asarray(codes), np.asarray(scales)
    if q.ndim == 0 or q.dtype != _TYPES[codec]:
        raise ValueError("incorrect code dtype")
    if codec in _PACKED:
        q = unpack_nvfp4_nibbles(q, width)
    if width is not None and width != q.shape[-1]:
        raise ValueError("incorrect logical width")
    if codec in ("i8", "q4_g64") and (not np.isfinite(s).all() or np.any(s < 0)):
        raise ValueError("expected finite nonnegative scales")
    if codec == "i8":
        if q.ndim == 1 and s.ndim == 0:
            return q.astype(dtype) * s.astype(dtype)
        if s.shape != q.shape[:1]:
            raise ValueError("invalid row scales")
        return q.astype(dtype) * s.astype(dtype).reshape((-1,) + (1,) * (q.ndim - 1))
    group = BLOCK[codec]
    if s.shape != (*q.shape[:-1], (q.shape[-1] + group - 1) // group):
        raise ValueError("invalid scale block count")
    if codec != "q4_g64" and s.dtype != np.uint8:
        raise ValueError("expected byte scale codes")
    factor = _factor(s, codec, tensor_scale, dtype)
    if codec == "nvfp4":
        v = np.where(q & 8, -1, 1) * _E2M1[q & 7]
    elif codec == "mxfp8":
        v = swar_e4m3fn_unpack(q)
    else:
        v = q
    y = v.astype(dtype) * factor.repeat(group, -1)[..., :q.shape[-1]]
    if bias is not None:
        y += _group_bias(bias, s.shape).repeat(group, -1)[..., :q.shape[-1]]
    return y


def encode_i8(x):
    return encode_codec(x, "i8")


def decode_i8(codes, scales):
    return decode_codec(codes, scales, "i8")


def encode_mxfp8(x):
    return encode_codec(x, "mxfp8")


def decode_mxfp8(codes, scales):
    return decode_codec(codes, scales, "mxfp8")


def _storage(x, dtype):
    if dtype != "bf16":
        return np.asarray(x, dtype=_TYPES[dtype])
    rounded = bf16_fence_np(x)
    if np.asarray(x).dtype != np.float64:
        return rounded
    # A preliminary f32 cast can land exactly on a midpoint. Resolve the
    # direction using the unrounded double to avoid double-rounding.
    single = np.asarray(x, np.float32)
    bits = single.view(np.uint32)
    midpoint = ((bits & 65535) == 32768) & (x != single)
    up = (np.abs(x) > np.abs(single)).astype(np.uint32)
    corrected = (((bits >> 16) + up) << 16).view(np.float32)
    return np.where(midpoint, corrected, rounded)


def _align(x, axes, dest):
    if axes == dest:
        return x
    order = tuple(axes.index(a) for a in dest if a in axes)
    shape = tuple(x.shape[axes.index(a)] if a in axes else 1 for a in dest)
    return x.transpose(order).reshape(shape)


def _shape(axes, d, dtype=None):
    shape = tuple(d[a] for a in axes)
    if dtype in _PACKED:
        return (*shape[:-1], (shape[-1] + 1) // 2)
    return shape


def _check_index(index, limit):
    if np.any((index < 0) | (index >= limit)):
        raise ValueError("row or gather index out of bounds")


def _view_indices(view, count):
    bits = view.base_layout.unit_bits
    return np.fromiter((view.bit_offset(i) // bits for i in range(count)), np.intp, count)


def _load(n, data, env, a, d, full):
    t = n.tensor
    x = np.asarray(data[t.name])
    if x.shape != _shape(t.axes, full, t.dtype):
        raise ValueError(f"incorrect shape for {t.name}")
    if t.axes.startswith("m") and n.view is None:
        x = x[:d["m"]]
    if n.index:
        idx = env[n.index]
        _check_index(idx, len(x))
        x = x[idx]
    if t.dtype == "i32" and (x.dtype.kind not in "iu" or np.any((x < -2**31) | (x >= 2**31))):
        raise ValueError("invalid integer indices")
    x = _storage(x, t.dtype)
    if n.view is not None or (t.dtype in _PACKED and (n.strides or n.offset)):
        shape = _shape(a, d)
        if n.view is not None:
            idx = _view_indices(n.view, prod(shape)).reshape(shape)
        else:
            st = n.strides or strides(_physical_dims(t, full))
            idx = n.offset + sum(c * s for c, s in zip(np.indices(shape, sparse=True), st))
        if t.dtype in _PACKED:
            codes = (x.ravel()[idx >> 1] >> (4 * (idx & 1))) & 15
            return pack_nvfp4_nibbles(codes)
        return x.ravel()[idx]
    if n.broadcast_from:
        return np.broadcast_to(_align(x, t.axes, a), _shape(a, d))
    if not n.offset and not n.strides and (n.axes is None or t.axes == a):
        return x
    # _load_axes proved both row-local and total bounds in logical elements.
    st = n.strides or strides(_shape(t.axes, full))
    return np.ndarray(_shape(a, d), x.dtype, buffer=np.ascontiguousarray(x),
                      offset=n.offset * x.itemsize, strides=tuple(s * x.itemsize for s in st))


def _store(n, env, m, full, *, masked_slots=False):
    t = n.tensor
    shape = _shape(t.axes, full, t.dtype)
    out = np.zeros(shape, _TYPES[t.dtype])
    if n.view is not None:
        src = _storage(env[n.src], t.dtype).ravel()
        out.ravel()[_view_indices(n.view, src.size)] = src
        return out
    rows = slice(0, m)
    valid = slice(None)
    if n.index:
        rows = env[n.index]
        if masked_slots:
            valid = rows != -1
            rows = rows[valid]
        _check_index(rows, shape[0])
        if len(np.unique(rows)) != len(rows):
            raise ValueError("scatter collision")
    out[rows] = _storage(env[n.src], t.dtype).reshape((m, *shape[1:]))[valid]
    return out


_UNARY = dict(neg=np.negative, abs=np.abs, exp=np.exp, log=np.log,
              sqrt=np.sqrt, tanh=np.tanh, rsqrt=lambda x: 1 / np.sqrt(x),
              sigmoid=lambda x: 1 / (1 + np.exp(-x)), silu=lambda x: x / (1 + np.exp(-x)),
              gelu=lambda x: x * .5 * (1 + np.tanh(.7978845608028654 * (x + .044715 * x**3))))
_POINT = dict(_UNARY, add=np.add, sub=np.subtract, mul=np.multiply, div=np.divide,
              max=np.maximum, min=np.minimum, cmp=np.greater, clip=np.clip,
              where=np.where, select=np.where, bias_add=np.add, scale=np.multiply,
              fma=lambda x, y, z: x * y + z, affine=lambda x, y, z: x * y + z)


def _rotary(n, env, values, candidate):
    key, *args = n.args
    src, spec = env[key], n.rope_spec
    axes = values[key].axes
    h = n.width // 2
    neox = spec is not None and spec.layout == "neox"
    if len(args) == 1:
        pos = env[args[0]]
        if not candidate:
            return apply_rope_reference(src, pos.T.reshape(pos.T.shape + (1,) * (src.ndim - 2)), spec)
        if spec.mrope_sections:
            pos = np.repeat(pos, spec.mrope_sections, axis=1)
        phase = pos.astype(np.float32).reshape((len(pos),) + (1,) * (src.ndim - 2) + (-1,))
        phase = phase * compute_inv_freq_f32(spec)
        scale = np.float32(compute_rope_mscale_f32(spec))
        c, s = scale * np.cos(phase), scale * np.sin(phase)
    else:
        c, s = (_align(env[k], values[k].axes, axes[:-1] + values[k].axes[-1])
                if isinstance(k, str) else k for k in args)
    out = src.copy()
    if candidate:
        # Scalar index law used by the device, independent of the slice oracle.
        j = np.arange(n.width)
        mate = (j + h) % n.width if neox else j ^ 1
        second = j >= h if neox else j % 2 == 1
        freq = j % h if neox else j // 2
        shape = (*src.shape[:-1], h)
        other = np.where(second, src[..., mate], -src[..., mate])
        out[..., j] = (src[..., j] * np.broadcast_to(c, shape)[..., freq]
                       + other * np.broadcast_to(s, shape)[..., freq])
    else:
        left, right = ((slice(h), slice(h, 2*h)) if neox
                       else (slice(0, 2*h, 2), slice(1, 2*h, 2)))
        a, b = src[..., left], src[..., right]
        out[..., left], out[..., right] = a * c - b * s, b * c + a * s
    return out


def _expression(n, env, values, dtype, candidate):
    a = values[n.out].axes

    def arg(key, dest=a):
        if isinstance(key, str):
            return _align(env[key], values[key].axes, dest).astype(dtype, copy=False)
        return dtype(key)

    if n.op == "gather":
        x, idx = (env[key] for key in n.args)
        valid = (idx >= 0) & (idx < x.shape[-1])
        safe = np.where(valid, idx, 0)
        return np.where(valid, np.take_along_axis(x, safe, axis=-1), 0)
    if n.op == "rope":
        return _rotary(n, env, values, candidate)
    if n.op == "pack_e4m3":
        return swar_e4m3fn_pack(arg(n.args[0]).astype(np.float32))
    if n.op == "cast":
        return _storage(arg(n.args[0]), n.dtype)
    return _POINT[n.op](*(arg(k) for k in n.args))


def _reduce(n, env, values, d, dtype):
    v = env[n.src]
    axes = values[n.src].axes
    axis = axes.index(n.axis)
    if n.op == "expert_runs":
        # Invert the stable permutation, assigning consecutive ranks to ties
        # in the order in which routes appear in active rows.
        order = np.argsort(v.ravel(), kind="stable")
        if n.run_start:
            sorted_keys = v.ravel()[order]
            left = np.searchsorted(sorted_keys, v, side="left")
            right = np.searchsorted(sorted_keys, v, side="right")
            env[n.run_start] = left.astype(np.int32)
            env[n.run_length] = (right - left).astype(np.int32)
        rank = np.empty(v.size, np.int32)
        rank[order] = np.arange(v.size)
        return rank.reshape(v.shape)
    v = v.astype(dtype, copy=False)
    if n.op == "topk":
        v = np.moveaxis(v, axis, -1)
        ids = np.argsort(-v, axis=-1, kind="stable")[..., :d[n.k_axis]]
        env[n.indices] = ids.astype(np.int32)
        return np.take_along_axis(v, ids, axis=-1)
    if n.op == "dot":
        weight = env[n.weight].astype(dtype, copy=False)
        eq = f"{axes},{values[n.weight].axes}->{values[n.out].axes}"
        return np.einsum(eq, v, weight)
    if n.op in ("softmax", "lse"):
        peak = v.max(axis=axis, keepdims=True)
        empty = peak == -np.inf
        e = np.exp(v - np.where(empty, dtype(0), peak))
        total = e.sum(axis=axis, keepdims=True)
        total = np.where(empty, dtype(1), total)
        if n.op == "softmax":
            return e / total
        return (peak + np.log(total)).squeeze(axis)
    if n.op == "sum_sq":
        return np.square(v).sum(axis=axis)
    if n.op == "prefix_scan":
        return np.cumsum(v, axis=axis)
    if n.op == "argmax":
        return np.argmax(v, axis=axis).astype(np.int32)
    return getattr(np, n.op)(v, axis=axis)


def _evaluate(program, data, m, stress, *, candidate=False):
    values = program.validate()
    full = dict(program.dims)
    if m is None:
        m = full["m"]
    if not _ints(m, minimum=0) or m > full["m"]:
        raise ValueError("active_m out of bounds")
    if m == 0:
        stores = {n.tensor.name: n.tensor for n in program.ops if isinstance(n, Store)}
        return {k: np.zeros(_shape(stores[k].axes, full, stores[k].dtype), _TYPES[stores[k].dtype])
                for k in program.outputs}
    d = dict(full, m=m)
    env, outs = {}, {}
    dtype = np.float32 if stress or candidate else np.float64
    for n in program.ops:
        if isinstance(n, Store):
            outs[n.tensor.name] = _store(n, env, m, full, masked_slots=program.row_schedule == "head_local")
            continue
        t = values[n.out]
        if isinstance(n, Load):
            x = _load(n, data, env, t.axes, d, full)
        elif isinstance(n, Elementwise):
            x = _expression(n, env, values, dtype, candidate)
            if n.dtype != "f32" and n.op != "cast":
                x = _storage(x, n.dtype)
        elif isinstance(n, RowOrBlockReduce):
            x = _candidate_reduce(n, env, values, d) if candidate else _reduce(n, env, values, d, dtype)
        else:
            opts = dict(tensor_scale=n.tensor_scale, bias=env.get(n.bias))
            if n.decode:
                x = decode_codec(env[n.src], env[n.scale], n.codec,
                                 width=d[t.axes[-1]], dtype=dtype, **opts)
            else:
                src = env[n.src]
                if n.codec == "i8" and values[n.src].dtype == "bf16":
                    # The BF16 fence feeds an FP32 scale and division. Using a
                    # double quotient here can change ties at half codes.
                    src = src.astype(np.float32)
                x, env[n.scale] = encode_codec(src, n.codec, **opts)
        if t.dtype in _FLOAT:
            if stress and not isinstance(n, Load):
                x = _storage(x, stress)
            x = np.asarray(x, dtype=dtype)
        env[n.out] = x
    return {key: outs[key] for key in program.outputs}


def eval_subgraph_fp64(program: SubgraphProgram, inputs, *, active_m=None,
                       stress_dtype=None) -> dict[str, np.ndarray]:
    """Evaluate active rows and return full storage arrays with unused rows zero.

    The default computes in double precision between storage boundaries.
    Diagnostic stress rounds every floating SSA result to f32, f16 or bf16.
    """
    if stress_dtype is not None and stress_dtype not in _FLOAT:
        raise ValueError("invalid diagnostic stress dtype")
    return _evaluate(program, inputs, active_m, stress_dtype)


def _candidate_reduce(n, env, values, d):
    """FP32 CPU lowering using named broadcasts and explicit reductions."""
    a = values[n.src].axes
    x = env[n.src]
    if n.op == "expert_runs":
        order = np.lexsort((np.arange(x.size), x.ravel()))
        if n.run_start:
            _, inv, counts = np.unique(x.ravel(), return_inverse=True, return_counts=True)
            env[n.run_start] = (np.cumsum(counts) - counts)[inv].reshape(x.shape).astype(np.int32)
            env[n.run_length] = counts[inv].reshape(x.shape).astype(np.int32)
        return np.argsort(order).astype(np.int32).reshape(x.shape)
    x = np.asarray(x, dtype=np.float32)
    if n.op == "dot":
        w = values[n.weight].axes
        if len(w) == 2 and w[0] not in a and a.endswith(n.axis) and w.endswith(n.axis):
            return x @ env[n.weight].T
        common = _union(a, w)
        x = _align(x, a, common) * _align(env[n.weight], w, common)
        a = common
    axis = a.index(n.axis)
    if n.op in ("argmax", "topk"):
        x = np.moveaxis(x, axis, -1)
        positions = np.broadcast_to(np.arange(x.shape[-1]), x.shape)
        order = np.lexsort((positions, -x), axis=-1).astype(np.int32)
        if n.op == "argmax":
            return order[..., 0]
        ids = env[n.indices] = order[..., :d[n.k_axis]]
        return np.take_along_axis(x, ids, axis=-1)
    if n.op in ("softmax", "lse"):
        peak = np.maximum.reduce(x, axis=axis, keepdims=True)
        empty = peak == -np.inf
        e = np.exp(x - np.where(empty, np.float32(0), peak))
        mass = np.add.reduce(e, axis=axis, keepdims=True)
        mass = np.where(empty, np.float32(1), mass)
        return e / mass if n.op == "softmax" else np.squeeze(np.log(mass) + peak, axis)
    if n.op == "prefix_scan":
        return np.add.accumulate(x, axis=axis)
    if n.op in ("min", "max"):
        return (np.maximum if n.op == "max" else np.minimum).reduce(x, axis=axis)
    total = np.add.reduce(x * x if n.op == "sum_sq" else x, axis=axis)
    return total / d[n.axis] if n.op == "mean" else total


def make_numcheck_cases(program: SubgraphProgram, *, name=None, family="subgraph_codegen",
                        seed=0) -> list[CaseSpec]:
    """Build a replayable CPU case at the declared static extents.

    The two paths share storage, layout and pointwise semantics. The candidate
    uses FP32 operations and independent rotary indexing and reductions. The reference
    invokes the public FP64 evaluator with all storage fences enabled.
    """
    values = program.validate()
    d = dict(program.dims)
    loads = {n.out: n.tensor for n in program.ops if isinstance(n, Load)}
    codecs = tuple(dict.fromkeys(CodecPackLayout(t.dtype) for t in values.values()
                                 if t.dtype in BLOCK))
    bounds, weight_axes, byte_scales = {}, {}, {}
    for n in program.ops:
        if isinstance(n, (Load, Store)) and n.index in loads:
            key = loads[n.index].name
            limit = d[n.tensor.axes[0]]
            bounds[key] = min(limit, bounds.get(key, limit))
        if isinstance(n, Elementwise) and n.op == "gather" and n.args[1] in loads:
            bounds[loads[n.args[1]].name] = d[values[n.args[0]].axes[-1]]
        if isinstance(n, RowOrBlockReduce) and n.op == "dot" and n.weight in loads:
            weight_axes[loads[n.weight].name] = n.axis
        if isinstance(n, QuantDequant) and n.decode and n.scale in loads:
            byte_scales[loads[n.scale].name] = n.codec
    base_seed = seed

    def make_inputs(seed, shape, lanes):
        if dict(shape) != d:
            raise ValueError("input shape does not match static program")
        rng = np.random.default_rng([base_seed, seed, *lanes])
        data = {}
        for t in loads.values():
            key = t.name
            if key in data:
                continue
            size = _shape(t.axes, d)
            if t.dtype == "i32":
                limit = bounds.get(key, max(size, default=1))
                if t.axes == "m" and d["m"] <= limit:
                    x = rng.choice(limit, d["m"], replace=False)
                else:
                    x = rng.integers(0, limit, size)
            elif t.dtype == "u8":
                x = np.full(size, 127 if byte_scales.get(key) == "mxfp8" else 56)
            elif t.dtype in BLOCK:
                x, _ = encode_codec(rng.uniform(.125, .75, size), t.dtype)
            else:
                # Odd numerators avoid building in exact half-code ratios.
                # Keep roots and logs in domain and bound dots before exp.
                x = (2 * rng.integers(8, 48, size) + 1) / 128.
                if key in weight_axes:
                    x /= 2 ** (d[weight_axes[key]] - 1).bit_length()
            data[key] = _storage(x, t.dtype)
        return data, {}

    def make_candidate():
        return lambda arrays: _evaluate(program, arrays, None, None, candidate=True)

    def make_reference():
        return lambda arrays: eval_subgraph_fp64(program, arrays)

    metadata = (("digest", program.canonical_digest()), ("numeric_contract", program.numeric_contract),
                ("codecs", codecs), ("seed", seed), ("minimum", program.dims))
    return [CaseSpec(name or program.name, family, AtomicPolicy.DETERMINISTIC,
                     ("forward", "poison"), program.dims, make_inputs, make_candidate,
                     make_reference, metadata=metadata)]
