"""Portable CoreIR files and static lowering of the ATen metadata wire format.

Wire tensors are named by {name, shape, dtype} specs. References in args or
kwargs use {"__t__": name}. All tensors, including weights, are external
inputs unless constructed by an operation in the trace.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import json
from math import ceil, isfinite, prod, sqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from typing import Any
import zlib

import numpy as np

from selkie.contracts import VerificationError, require
from .ir import CoreGraph, CoreMeta, CoreOp, graph_digest, graph_from_canonical_obj, graph_to_canonical_obj
from .lower_from_spec import _Builder
from .verify import _INDEX_DTYPES, verify_graph


SELKIE_IR_SCHEMA = "selkie.core_ir_artifact.v1"
SELKIE_IR_MAGIC = b"SLKIR1\x00\x00"
WIRE_IR_SCHEMA = "selkie.aten_meta_wire.v1"


class AotImportError(VerificationError):
    def __init__(self, category: str, message: str, node_index: int | None = None, op: str | None = None):
        self.category = category
        self.message = message
        self.node_index = node_index
        self.op = op
        where = "" if node_index is None else f" at node {node_index} ({op})"
        super().__init__(f"{category}{where}: {message}")


@dataclass(frozen=True, slots=True)
class SelkieIRArtifact:
    graph: CoreGraph
    digest: str
    metadata: tuple[tuple[str, Any], ...]
    format_version: int = 1


def save_selkie_ir(graph: CoreGraph, path: str | Path, *, metadata: Mapping[str, Any] | None = None,
                   compress: bool = False, verify: bool = True, allow_boundary: bool = False,
                   require_guards: bool = True) -> str:
    digest = (verify_graph(graph, allow_boundary=allow_boundary, require_guards=require_guards).digest
              if verify else graph_digest(graph))
    require(metadata is None or isinstance(metadata, Mapping) and all(type(k) is str for k in metadata),
            "expected string metadata keys")
    payload = dict(schema=SELKIE_IR_SCHEMA, format_version=1, graph_digest=digest,
                   metadata=dict(metadata or {}), graph=graph_to_canonical_obj(graph))
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    Path(path).write_bytes(SELKIE_IR_MAGIC + zlib.compress(raw, level=6) if compress else raw)
    return digest


def _strict_json(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def finite(token):
        value = float(token)
        require(isfinite(value), "nonfinite JSON number")
        return value

    return json.loads(raw, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def _read_artifact(path, compressed_limit, plain_limit):
    size = path.stat().st_size
    require(size <= max(compressed_limit, plain_limit), "artifact exceeds size limit")
    with path.open("rb") as stream:
        header = stream.read(len(SELKIE_IR_MAGIC))
        compressed = header == SELKIE_IR_MAGIC
        limit = compressed_limit if compressed else plain_limit
        require(size <= limit, "artifact exceeds size limit")
        require(len(header) <= size, "artifact changed while reading")
        payload = stream.read(size - len(header) + 1)
        require(len(header) + len(payload) == size, "artifact changed while reading")
    if not compressed:
        return header + payload
    decoder = zlib.decompressobj()
    raw = decoder.decompress(payload, plain_limit + 1)
    require(len(raw) <= plain_limit and not decoder.unconsumed_tail, "artifact exceeds decompression limit")
    require(decoder.eof and not decoder.unused_data, "invalid compressed artifact")
    return raw


def _check_depth(value, depth):
    require(depth >= 0, "artifact exceeds depth limit")
    if isinstance(value, (list, dict)):
        for child in value.values() if isinstance(value, dict) else value:
            _check_depth(child, depth - 1)


def load_selkie_ir_artifact(path: str | Path, *, verify: bool = True, allow_boundary: bool = False,
                            require_guards: bool = True, check_digest: bool = True,
                            max_compressed_bytes: int = 64 * 1024 * 1024,
                            max_uncompressed_bytes: int = 256 * 1024 * 1024,
                            max_nodes: int = 200_000, max_depth: int = 128) -> SelkieIRArtifact:
    require(all(type(n) is int and n >= 0 for n in
                (max_compressed_bytes, max_uncompressed_bytes, max_nodes, max_depth)), "invalid artifact limit")
    try:
        raw = _read_artifact(Path(path), max_compressed_bytes, max_uncompressed_bytes)
        data = _strict_json(raw.decode())
        require(isinstance(data, dict) and data.get("schema") == SELKIE_IR_SCHEMA
                and type(data.get("format_version")) is int and data["format_version"] == 1,
                "unsupported Selkie IR artifact")
        require(isinstance(data.get("metadata"), dict) and isinstance(data.get("graph_digest"), str),
                "invalid artifact metadata or digest")
        for key, value in data.items():
            if key != "graph":
                _check_depth(value, max_depth)
        graph = graph_from_canonical_obj(data["graph"], verify=False, max_nodes=max_nodes, max_depth=max_depth)
        digest = (verify_graph(graph, allow_boundary=allow_boundary, require_guards=require_guards).digest
                  if verify else graph_digest(graph))
        require(not check_digest or digest == data["graph_digest"], "graph digest mismatch")
        return SelkieIRArtifact(graph, digest, tuple(sorted(data["metadata"].items())))
    except VerificationError:
        raise
    except (zlib.error, ValueError, KeyError, RecursionError, ArithmeticError) as exc:
        raise VerificationError("invalid Selkie IR artifact") from exc


def load_selkie_ir(path: str | Path, *, verify: bool = True, allow_boundary: bool = False,
                   require_guards: bool = True, max_compressed_bytes: int = 64 * 1024 * 1024,
                   max_uncompressed_bytes: int = 256 * 1024 * 1024,
                   max_nodes: int = 200_000, max_depth: int = 128) -> CoreGraph:
    return load_selkie_ir_artifact(path, verify=verify, allow_boundary=allow_boundary,
                                   require_guards=require_guards, max_compressed_bytes=max_compressed_bytes,
                                   max_uncompressed_bytes=max_uncompressed_bytes,
                                   max_nodes=max_nodes, max_depth=max_depth).graph


_UNARY = "silu gelu sigmoid tanh relu rsqrt sqrt exp log sin cos neg abs bit_not clamp square".split()
_PREDICATES = {"eq", "ne", "lt", "le", "gt", "ge", "and", "or"}
_ARITHMETIC = set("add sub mul div pow max min mod rem floordiv truncdiv".split())
_BINARY = _PREDICATES | _ARITHMETIC | set("bit_xor xor bit_and bit_or shl shr".split())
_ATEN = {f"aten.{name}.default": name for name in _UNARY if name != "bit_not"}
for _name in "add sub mul div eq ne lt le gt ge".split():
    for _overload in ("Tensor", "Scalar"):
        _ATEN[f"aten.{_name}.{_overload}"] = _name
for _name, _op in (("remainder", "mod"), ("fmod", "rem"), ("bitwise_xor", "bit_xor"),
                   ("bitwise_and", "bit_and"), ("bitwise_or", "bit_or"),
                   ("bitwise_left_shift", "shl"), ("bitwise_right_shift", "shr")):
    for _overload in ("Tensor", "Scalar", "Tensor_Scalar"):
        _ATEN[f"aten.{_name}.{_overload}"] = _op
for _op, _names in {
    "identity": "detach.default clone.default contiguous.default alias.default",
    "linear": "linear.default", "matmul": "mm.default bmm.default matmul.default",
    "addmm": "addmm.default", "layer_norm": "layer_norm.default",
    "native_layer_norm": "native_layer_norm.default", "rms_norm": "rms_norm.default",
    "arange": "arange.default arange.start arange.start_step",
    "ones": "ones.default new_ones.default", "zeros": "zeros.default new_zeros.default",
    "full": "full.default", "scalar_tensor": "scalar_tensor.default",
    "tril": "tril.default", "triu": "triu.default", "add": "add_.Scalar",
    "fill": "fill_.Scalar", "masked_fill": "masked_fill.Scalar masked_fill_.Scalar",
    "sdpa": "scaled_dot_product_attention.default", "bit_not": "bitwise_not.default",
    "div": "true_divide.Tensor", "pow": "pow.Tensor_Scalar pow.Tensor_Tensor",
    "max": "maximum.default", "min": "minimum.default", "and": "logical_and.default",
    "or": "logical_or.default", "where": "where.self",
    "floordiv": "floor_divide.default floor_divide.Scalar div.Tensor_mode div.Scalar_mode",
    "embedding": "embedding.default", "gather": "index_select.default", "select": "select.int",
    "reshape": "view.default reshape.default _unsafe_view.default",
    "transpose": "t.default transpose.int permute.default", "unsqueeze": "unsqueeze.default",
    "squeeze": "squeeze.dim squeeze.default", "expand": "expand.default", "cat": "cat.default",
    "slice": "slice.Tensor", "split": "split.Tensor split_with_sizes.default", "chunk": "chunk.default",
    "pad": "constant_pad_nd.default", "softmax": "_softmax.default softmax.int _safe_softmax.default",
    "mean": "mean.dim mean.default", "sum": "sum.dim_IntList sum.default", "topk": "topk.default",
    "cast": "_to_copy.default to.dtype",
}.items():
    for _name in _names.split():
        _ATEN["aten." + _name] = _op

_DTYPES = {**_INDEX_DTYPES, "bool": "bool", "bf16": "bf16", "bfloat16": "bf16",
           **{f"{prefix}{n}": f"float{n}" for prefix in ("float", "f", "fp") for n in (16, 32, 64)}}
_FLOATS = {"float16", "bf16", "float32", "float64"}
_LOW = _FLOATS - {"float64"}


def _promote(a, b, declared):
    if a == b or b == "bool":
        return a
    if a == "bool":
        return b
    if a in _FLOATS or b in _FLOATS:
        if {a, b} == {"bf16", "float16"}:
            return "float32"
        return next(t for t in ("float64", "float32", "bf16", "float16") if t in (a, b))
    # CoreIR permits both 64-bit destinations when no integer type covers
    # the two input ranges. Keep both source signs until the operation.
    if "uint64" in (a, b) and (a.startswith("i") or b.startswith("i")):
        require(declared in ("int64", "uint64", "bool"), "invalid mixed integer destination")
        return "uint64" if declared == "bool" else declared
    return np.promote_types(a, b).name


def _promote_pair(left, right, declared):
    # A floating scalar tensor has lower promotion priority than a floating array.
    if left.dtype in _FLOATS and right.dtype in _FLOATS and bool(left.shape) != bool(right.shape):
        return left.dtype if left.shape else right.dtype
    return _promote(left.dtype, right.dtype, declared)


def _accum(dtype):
    return {"accum_dtype": "f32"} if dtype in _LOW else {}


def _round(b, x, dtype):
    return b.cast(x, dtype) if dtype in _LOW or dtype != x.dtype else x


def _scalar(value):
    if isinstance(value, Mapping) and set(value) == {"__float__"}:
        require(value["__float__"] in ("inf", "-inf", "nan"), "invalid special float")
        return float(value["__float__"])
    require(type(value) in (bool, int, float), "expected scalar")
    require(type(value) is not int or -(1 << 63) <= value < 1 << 64, "integer outside 64-bit range")
    return value


def _dtype(value):
    require(type(value) is str, "missing dtype")
    name = value.removeprefix("torch.")
    require(name in _DTYPES, f"unsupported dtype {value}")
    return _DTYPES[name]


def _spec(spec):
    require(isinstance(spec, Mapping) and type(spec.get("name")) is str and spec["name"], "invalid tensor name")
    shape = spec.get("shape")
    require(isinstance(shape, (list, tuple)), "missing tensor shape")
    if any(type(n) is not int or n < 0 for n in shape):
        raise AotImportError("DYNAMIC_SHAPE", f"expected static nonnegative extents, got {shape}")
    return spec["name"], tuple(shape), _dtype(spec.get("dtype"))


def _axis(value, rank):
    require(type(value) is int and -rank <= value < rank, f"invalid axis {value}")
    return value % rank


def _matmul(b, x, y):
    left, right = x.shape, y.shape
    require(x.dtype == y.dtype and x.dtype != "bool", "invalid matmul dtypes")
    require(left and right and left[-1] == right[-2 if len(right) > 1 else -1], "matmul shape mismatch")
    shape = np.broadcast_shapes(left[:-2], right[:-2]) + left[-2:-1]
    return b.one(CoreOp.IndexedContraction, (x, y), shape + (right[-1:] if len(right) > 1 else ()),
                 **_accum(x.dtype), **({"out_dtype": x.dtype} if x.dtype in _INDEX_DTYPES else {}))


def _norm(b, x, axes, weight, bias, eps, layer):
    dtype = "float32" if x.dtype in _LOW else x.dtype
    stats = {"dtype": dtype, "out_dtype": dtype, **_accum(dtype)}
    mean = b.reduce("mean", x, axes, True, **stats) if layer else None
    centered = b.map("sub", x, mean) if layer else x
    variance = b.reduce("mean", b.map("square", centered), axes, True, **stats)
    inv = b.map("rsqrt", b.map("add", variance, b.const(eps)), out_dtype=dtype)
    result = b.map("mul", centered, inv)
    if weight is not None:
        result = b.map("mul", result, weight)
    if bias is not None:
        result = b.map("add", result, bias)
    return _round(b, result, x.dtype), mean, inv


def _rope(b, x, cos, sin, interleaved):
    width = x.shape[-1]
    require(width and width % 2 == 0 and type(interleaved) is bool, "invalid rotary dimension or layout")
    half = width // 2

    def halves(t):
        if interleaved:
            paired = b.view(t, t.shape[:-1] + (half, 2))
            return tuple(b.view(part, t.shape[:-1] + (half,)) for part in b.split(paired, (1, 1)))
        return b.split(t, (half, half))

    def factors(t):
        return halves(t) if t.shape and t.shape[-1] == width else (t, t)

    a, c = halves(x)
    ca, cc = factors(cos)
    sa, sc = factors(sin)
    left = b.map("sub", b.map("mul", a, ca), b.map("mul", c, sa))
    right = b.map("add", b.map("mul", c, cc), b.map("mul", a, sc))
    if interleaved:
        return b.view(b.cat(tuple(b.view(t, t.shape + (1,)) for t in (left, right))), x.shape)
    return b.cat((left, right))


def _sdpa(b, q, k, v, mask, causal, scale):
    require(min(len(t.shape) for t in (q, k, v)) >= 2 and type(causal) is bool, "invalid attention")
    kt = b.permute(k, (*range(len(k.shape) - 2), -1, -2))
    scores = _matmul(b, q, kt)
    scores = b.map("mul", scores, b.const(1 / sqrt(q.shape[-1]) if scale is None else scale))
    if mask is not None:
        scores = (b.map("where", mask, scores, b.const(-np.inf)) if mask.dtype == "bool"
                  else b.map("add", scores, mask))
    if causal:
        rows, cols = scores.shape[-2:]
        i = b.one(CoreOp.Iota, (), (rows, 1), "int64")
        j = b.one(CoreOp.Iota, (), (cols,), "int64")
        scores = b.map("where", b.map("ge", i, j), scores, b.const(-np.inf))
    return _matmul(b, b.reduce("softmax", scores), v)


def _layout(b, op, x, args, specs):
    rank = len(x.shape)
    if op in ("reshape", "expand"):
        requested = args.get("shape", specs[0][1])
        require(isinstance(requested, (list, tuple)), "expected static shape")
        if any(type(d) is not int or d < -1 for d in requested):
            raise AotImportError("DYNAMIC_SHAPE", "expected static extents")
        if op == "expand":
            require(type(args.get("implicit", False)) is bool, "invalid implicit flag")
            require(len(requested) >= rank, "expand loses axes")
            require(-1 not in requested[:len(requested) - rank], "cannot expand an unknown leading axis")
            target = tuple(d if d != -1 else x.shape[i - len(requested)] for i, d in enumerate(requested))
            return b.expand(x, target)
        require(requested.count(-1) <= 1, "ambiguous reshape")
        volume = prod(d for d in requested if d != -1)
        target = tuple(prod(x.shape) // volume if d == -1 else d for d in requested)
        require(prod(target) == prod(x.shape), "invalid reshape volume")
        return b.view(x, target)
    if op == "transpose":
        if "perm" in args:
            perm = tuple(_axis(i, rank) for i in args["perm"])
            require(sorted(perm) == list(range(rank)), "invalid permutation")
        else:
            if rank < 2 and not args:
                return x
            i = _axis(args.get("dim0", -2), rank)
            j = _axis(args.get("dim1", -1), rank)
            order = list(range(rank))
            order[i], order[j] = order[j], order[i]
            perm = tuple(order)
        return b.permute(x, perm)
    if op == "unsqueeze":
        i = _axis(args["dim"], rank + 1)
        return b.view(x, x.shape[:i] + (1,) + x.shape[i:])
    if op == "squeeze":
        i = _axis(args["dim"], rank or 1) if "dim" in args else None
        return b.view(x, tuple(d for j, d in enumerate(x.shape) if d != 1 or i not in (j, None)))
    if op == "pad":
        pads = args["pad"]
        if all(type(v) is int for v in pads):
            require(len(pads) % 2 == 0 and len(pads) <= 2 * rank, "invalid padding")
            pads = [(0, 0)] * (rank - len(pads) // 2) + list(zip(pads[::2], pads[1::2]))[::-1]
        require(len(pads) == rank and all(len(pair) == 2 and all(type(n) is int for n in pair) for pair in pads),
                "invalid padding")
        for i, (l, r) in enumerate(pads):
            if l < 0 or r < 0:
                left, right = max(0, -l), max(0, -r)
                keep = x.shape[i] - left - right
                require(keep >= 0, "crop exceeds extent")
                x = b.split(x, (left, keep, right), i)[1]
        pads = [(max(l, 0), max(r, 0)) for l, r in pads]
        target = tuple(d + l + r for d, (l, r) in zip(x.shape, pads))
        value = _scalar(args.get("value", 0))
        require(type(value) is not bool or x.dtype == "bool", "invalid padding value")
        return b.one(CoreOp.Pad, (x,), target, pads=pads, value=value)
    axis = _axis(args.get("dim", 0), rank)
    n = x.shape[axis]
    if op == "slice":
        if type(args.get("step", 1)) is not int or args.get("step", 1) != 1:
            raise AotImportError("UNSUPPORTED_STRIDED_SLICE", "only unit-stride slices are supported")
        if any(args.get(k) is not None and type(args[k]) is not int for k in ("start", "end")):
            raise AotImportError("DYNAMIC_SHAPE", "expected static slice bounds")
        start, end, _ = slice(args.get("start"), args.get("end")).indices(n)
        if start == 0 and end == n:
            return x
        end = max(start, end)
        return b.split(x, (start, end - start, n - end), axis)[1]
    size = args["size"]
    if type(size) is int:
        if op == "split" and n == size == 0:
            return (x,)
        require(size > 0, "expected positive split size")
        if op == "chunk":
            if n == 0:
                require(size == len(specs), "chunk output count mismatch")
                return b.split(x, (0,) * size, axis)
            size = (n + size - 1) // size
        require(max(1, (n + size - 1) // size) == len(specs), "split output count mismatch")
        sizes = tuple(min(size, n - i) for i in range(0, n, size)) or (0,)
    else:
        require(op == "split" and all(type(k) is int and k >= 0 for k in size) and sum(size) == n,
                "invalid split sizes")
        sizes = tuple(size)
    return b.split(x, sizes, axis)


_LAYOUT = {"reshape": "shape", "expand": "shape implicit", "transpose": "dim0 dim1",
           "squeeze": "dim", "unsqueeze": "dim", "slice": "dim start end step",
           "split": "size dim", "chunk": "size dim", "pad": "pad value"}
_VIEW_OPS = (set(_LAYOUT) - {"pad"}) | {"select", "aten.alias.default", "aten.detach.default"}
_MUTATIONS = {"aten.fill_.Scalar", "aten.add_.Scalar", "aten.masked_fill_.Scalar"}
_KEY_ALIASES = {
    "transpose": {"dims": "perm"}, "expand": {"size": "shape"}, "pad": {"pads": "pad"},
    "sum": {"axes": "dim", "keepdims": "keepdim"}, "mean": {"axes": "dim", "keepdims": "keepdim"},
    "split": {"sizes": "size", "split_size": "size"}, "chunk": {"chunks": "size"},
    "gather": {"indices": "index"},
}


def _lower_node(b, env, name, args, kwargs, specs):
    op = _ATEN.get(name, name)
    dtype = specs[0][2]
    kw = {}
    aliases = _KEY_ALIASES.get(op, {})
    for key, value in kwargs.items():
        key = "dim" if key == "axis" else aliases.get(key, key)
        require(key not in kw, f"duplicate argument {key}")
        kw[key] = value

    def bind(names, start=1):
        keys = names.split()
        rest = args[start:]
        require(len(rest) <= len(keys) and kw.keys() <= set(keys)
                and kw.keys().isdisjoint(keys[:len(rest)]), f"invalid arguments for {op}")
        return {**dict(zip(keys, rest)), **kw}

    def tensor(value):
        if isinstance(value, Mapping) and set(value) == {"__t__"}:
            value = value["__t__"]
        require(type(value) is str and value in env, f"unknown tensor {value!r}")
        return env[value]

    def operand(value, like=None):
        if type(value) is str or isinstance(value, Mapping) and "__t__" in value:
            return tensor(value)
        value = _scalar(value)
        if type(value) is bool:
            kind = "bool"
        elif type(value) is float and op in _ARITHMETIC and like in ("float16", "bf16"):
            kind = "float32"
        elif like in _FLOATS:
            kind = like
        elif type(value) is float:
            kind = "float32"
        elif like in _INDEX_DTYPES:
            # Wrapped scalars do not widen their tensor. Check counts and
            # exponents before narrowing so invalid inputs cannot wrap to zero.
            info = np.iinfo(like)
            if op in ("shl", "shr"):
                require(0 <= value < info.bits, "invalid shift count")
            if op == "pow":
                require(value >= 0, "negative integer exponent")
            value = (value - info.min) % (1 << info.bits) + info.min
            kind = like
        else:
            kind = "uint64" if value >= 1 << 63 else "int64"
        return b.const(value, (), kind)

    def pair(a, c):
        if type(a) is str or isinstance(a, Mapping) and "__t__" in a:
            left = tensor(a)
            return left, operand(c, left.dtype)
        right = tensor(c)
        return operand(a, right.dtype), right

    def cast(x, dt):
        return x if x.dtype == dt else b.cast(x, dt)

    def optional(value):
        return tensor(value) if value is not None else None

    if op in ("ones", "zeros", "full", "scalar_tensor", "arange"):
        new = name.startswith("aten.new_")
        default = tensor(args[0]).dtype if new else "float32"
        if op == "arange":
            signature = {"aten.arange.default": "end", "aten.arange.start": "start end"}.get(
                name, "start end step")
        else:
            signature = {"full": "size fill_value", "scalar_tensor": "s"}.get(op, "size")
        options = bind(signature + " dtype layout device pin_memory", int(new))
        require(options.get("pin_memory") is None or options["pin_memory"] is False, "invalid pin_memory")
        dt = options.get("dtype")
        if op == "arange":
            start, end, step = options.get("start", 0), options["end"], options.get("step", 1)
            require(all(type(n) in (int, float) and isfinite(n) for n in (start, end, step))
                    and step != 0 and (end-start)*step >= 0, "invalid range")
            integral = all(type(n) is int for n in (start, end, step))
            kind = _dtype(dt) if dt is not None else "int64" if integral else "float32"
            require(kind != "bool", "invalid arange dtype")
            length = -((start - end) // step) if integral else ceil((end-start)/step)
            if integral or kind in _INDEX_DTYPES:
                # ATen computes the length before converting the start and step.
                return b.one(CoreOp.Iota, (), (length,), kind, start=int(start), step=int(step))
            line = b.one(CoreOp.Iota, (), (length,), "int64")
            return b.affine(line, float(step), float(start), dtype=kind, out_dtype=kind)
        size = () if op == "scalar_tensor" else options["size"]
        require(isinstance(size, (tuple, list)) and all(type(d) is int and d >= 0 for d in size),
                "invalid constructor size")
        value = _scalar(options["s"] if op == "scalar_tensor" else
                        options["fill_value"] if op == "full" else int(op == "ones"))
        if op == "full":
            default = {bool: "bool", int: "int64", float: "float32"}[type(value)]
        return b.const(value, tuple(size), _dtype(dt) if dt is not None else default)
    if op == "cat":
        options = bind("dim")
        require(isinstance(args[0], (tuple, list)) and args[0], "expected tensor list")
        xs = tuple(map(tensor, args[0]))
        kind = xs[0].dtype
        for x in xs[1:]:
            kind = _promote(kind, x.dtype, dtype)
        return b.cat(tuple(cast(x, kind) for x in xs), _axis(options.get("dim", 0), len(xs[0].shape)))
    if op == "where":
        bind("", 3)
        cond, a, c = args
        cond = tensor(cond)
        require(cond.dtype == "bool", "expected boolean condition")
        left, right = pair(a, c)
        kind = _promote_pair(left, right, dtype)
        return b.map("where", cond, cast(left, kind), cast(right, kind), dtype=kind)
    if op in _BINARY:
        options = bind("alpha" if op in ("add", "sub") else "rounding_mode" if op == "floordiv" else "", 2)
        if op == "floordiv":
            mode = options.get("rounding_mode", None if name.endswith("_mode") else "floor")
            require(mode in (None, "floor", "trunc"), "invalid rounding_mode")
            op = {None: "div", "floor": "floordiv", "trunc": "truncdiv"}[mode]
        left, right = pair(*args[:2])
        kinds = {left.dtype, right.dtype}
        kind = _promote_pair(left, right, dtype)
        if op in _ARITHMETIC and kinds <= _FLOATS:
            # Even a rank-zero tensor takes precedence over a wrapped Python scalar.
            if type(args[0]) is float:
                kind = right.dtype
            elif type(args[1]) is float:
                kind = left.dtype
        if op in ("shl", "shr", "bit_xor", "xor", "bit_or", "bit_and"):
            require(not kinds & _FLOATS and ("bool" not in kinds or op not in ("shl", "shr")),
                    "invalid bitwise operands")
        if kind == "bool":
            require(op in _PREDICATES | {"add", "mul", "min", "max", "bit_xor", "xor", "bit_and", "bit_or"},
                    "invalid boolean arithmetic")
            op = {"add": "or", "mul": "and"}.get(op, op)
        if op == "div" and kind in _INDEX_DTYPES:
            kind = "float32"
        if kind in _FLOATS or op in ("shl", "shr"):
            # Arithmetic retains scalar precision until the result fence.
            # Comparisons instead round both operands to the promoted dtype.
            compute = ("float32" if op in _ARITHMETIC and kind in ("float16", "bf16")
                       and len(kinds) > 1 and kinds <= _FLOATS else kind)
            left, right = cast(left, compute), cast(right, compute)
        expected = "bool" if op in _PREDICATES else kind
        require(dtype == expected, f"expected {expected} output")
        if name == "aten.add_.Scalar":
            require(dtype == tensor(args[0]).dtype, "in-place dtype change")
        alpha = options.get("alpha", 1)
        require(type(alpha) is int or type(alpha) is float and kind in _FLOATS, "invalid alpha")
        if alpha != 1:
            right = b.map("mul", right, operand(alpha, kind), dtype=kind)
        return b.map(op, left, right, dtype=expected, **({"out_dtype": kind} if expected in _LOW else {}))
    x = tensor(args[0])
    rank = len(x.shape)
    if op in ("fill", "masked_fill"):
        options = bind("value" if op == "fill" else "mask value")
        value = _scalar(options["value"])
        require(type(value) is not bool or x.dtype == "bool", "invalid fill value")
        if op == "fill":
            return b.const(value, x.shape, x.dtype)
        mask = tensor(options["mask"])
        require(mask.dtype == "bool", "expected boolean mask")
        return b.map("where", mask, b.const(value, (), x.dtype), x)
    if op in ("tril", "triu"):
        diagonal = bind("diagonal").get("diagonal", 0)
        require(rank >= 2 and type(diagonal) is int, "invalid triangular mask")
        row = b.one(CoreOp.Iota, (), (x.shape[-2], 1), "int64", start=diagonal)
        col = b.one(CoreOp.Iota, (), (x.shape[-1],), "int64")
        mask = b.map("ge" if op == "tril" else "le", row, col)
        return b.map("where", mask, x, b.const(0, (), x.dtype))
    if op == "identity":
        bind("memory_format")
        return x
    if op in _UNARY:
        require(x.dtype != "bool" or op == "bit_not", "invalid boolean unary operation")
        kind = x.dtype
        if kind in _INDEX_DTYPES and op in ("sigmoid", "tanh", "rsqrt", "sqrt", "exp", "log", "sin", "cos"):
            kind = "float32"
            x = cast(x, kind)
        require(op not in ("gelu", "silu") or kind in _FLOATS, "expected floating input")
        if op == "bit_not":
            require(kind not in _FLOATS, "invalid bit_not dtype")
        if op == "clamp":
            bounds = bind("min max")
            require(any(v is not None for v in bounds.values())
                    and all(v is None or type(v) in (float, int) for v in bounds.values()), "invalid clamp")
            if kind in _INDEX_DTYPES and any(type(v) is float for v in bounds.values()):
                kind = "float32"
            return _round(b, b.map(op, x, dtype=kind, **bounds), kind)
        options = bind("approximate" if op == "gelu" else "")
        require(options.get("approximate", "none") == "none", "unsupported gelu approximation")
        if op == "relu" and kind in _INDEX_DTYPES:
            return b.map("max", x, b.const(0, (), kind))
        return b.map(op, x, **({"out_dtype": kind} if kind in _LOW else {}))
    if op in ("matmul", "mm", "bmm", "linear", "addmm"):
        if op == "linear":
            options = bind("weight bias")
            weight = tensor(options["weight"])
            require(rank and len(weight.shape) == 2, "invalid linear rank")
            require(x.dtype == weight.dtype != "bool", "invalid linear dtypes")
            y = b.linear(x, weight, **_accum(x.dtype),
                         **({"out_dtype": x.dtype} if x.dtype in _INDEX_DTYPES else {}))
            if options.get("bias") is not None:
                bias = tensor(options["bias"])
                require(bias.dtype == x.dtype, "invalid bias dtype")
                y = b.map("add", y, bias)
            return _round(b, y, x.dtype)
        if op == "addmm":
            options = bind("mat1 mat2 beta alpha")
            a, c = tensor(options["mat1"]), tensor(options["mat2"])
            require(len(a.shape) == len(c.shape) == 2 and a.dtype == x.dtype, "invalid addmm operands")
            require(all(type(options.get(key, 1)) in (float, int) for key in ("alpha", "beta")),
                    "invalid addmm coefficient")
            if x.dtype in _INDEX_DTYPES:
                for key in ("alpha", "beta"):
                    options[key] = int(options.get(key, 1))
            y = _matmul(b, a, c)
            if options.get("alpha", 1) != 1:
                y = b.map("mul", y, operand(options["alpha"], x.dtype))
            if options.get("beta", 1) == 0:
                return _round(b, y, x.dtype)
            if options.get("beta", 1) != 1:
                x = b.map("mul", x, operand(options["beta"], x.dtype))
            return _round(b, b.map("add", x, y), x.dtype)
        other = tensor(bind("other")["other"])
        if name in ("mm", "aten.mm.default"):
            require(rank == len(other.shape) == 2, "mm requires matrices")
        if name in ("bmm", "aten.bmm.default"):
            require(rank == len(other.shape) == 3 and x.shape[0] == other.shape[0], "invalid batch matrices")
        return _round(b, _matmul(b, x, other), x.dtype)
    if op in ("rms_norm", "layer_norm", "native_layer_norm"):
        layer = op != "rms_norm"
        native = op == "native_layer_norm"
        require(x.dtype in _FLOATS and len(specs) == (3 if native else 1), "invalid norm dtype or arity")
        signature = "weight bias eps" if layer else "weight eps"
        if name.startswith("aten.") or "normalized_shape" in kw or len(args) > 1 and isinstance(args[1], (list, tuple)):
            signature = "normalized_shape " + signature
        if op == "layer_norm":
            signature += " cudnn_enable"
        options = bind(signature)
        require(type(options.get("cudnn_enable", True)) is bool, "invalid cudnn_enable")
        require(not name.startswith("aten.") or "normalized_shape" in options, "missing normalized shape")
        norm = tuple(options.get("normalized_shape", x.shape[-1:]))
        require(norm and all(type(d) is int for d in norm) and x.shape[-len(norm):] == norm,
                "invalid normalized shape")
        axes = tuple(range(rank - len(norm), rank))
        eps = options.get("eps", 1e-5 if layer else 1e-6)
        if name == "aten.rms_norm.default" and options.get("eps") is None:
            eps = float(np.finfo(np.float64 if x.dtype == "float64" else np.float32).eps)
        require(type(eps) in (float, int) and eps >= 0, "invalid epsilon")
        weight, bias = optional(options.get("weight")), optional(options.get("bias"))
        for t in (weight, bias):
            require(t is None or t.shape == norm and (t.dtype == x.dtype or
                    x.dtype in ("float16", "bf16") and t.dtype == "float32"), "invalid norm parameter")
        ys = _norm(b, x, axes, weight, bias, eps, layer)
        return ys if native else ys[0]
    if op == "rope":
        options = bind("cos sin interleaved")
        cos, sin = tensor(options["cos"]), tensor(options["sin"])
        require(all(t.dtype in _FLOATS for t in (x, cos, sin)), "expected floating rotary operands")
        return _round(b, _rope(b, x, cos, sin, options.get("interleaved", False)), x.dtype)
    if op == "sdpa":
        options = bind("key value attn_mask dropout_p is_causal scale enable_gqa"
                       if name.startswith("aten.") else "key value attn_mask is_causal scale dropout_p enable_gqa")
        require(type(options.get("dropout_p", 0)) in (float, int) and options.get("dropout_p", 0) == 0
                and options.get("enable_gqa", False) is False and type(options.get("is_causal", False)) is bool,
                "unsupported attention options")
        require(options.get("scale") is None or type(options["scale"]) in (int, float), "invalid attention scale")
        mask = optional(options.get("attn_mask"))
        require(x.dtype in _FLOATS and (mask is None or mask.dtype in (x.dtype, "bool", "float32")),
                "invalid attention dtype")
        y = _sdpa(b, x, tensor(options["key"]), tensor(options["value"]), mask,
                  options.get("is_causal", False), options.get("scale"))
        return _round(b, y, x.dtype)
    if op in ("embedding", "select", "gather"):
        if op == "embedding":
            options = bind("indices padding_idx scale_grad_by_freq sparse")
            require(type(options.get("padding_idx", -1)) is int
                    and all(type(options.get(k, False)) is bool for k in ("scale_grad_by_freq", "sparse")),
                    "invalid embedding options")
            return b.gather(x, tensor(options["indices"]))
        dim_first = "dim" not in kw and len(args) > 1 and type(args[1]) is int and (
            len(args) > 2 or "index" in kw)
        options = bind("dim index" if dim_first else "index dim")
        axis = _axis(options.get("dim", 0), rank)
        idx = options["index"]
        if op == "select":
            require(type(idx) is int and -x.shape[axis] <= idx < x.shape[axis], "invalid select index")
            idx = b.const(idx % x.shape[axis], (), "int64")
        else:
            idx = tensor(idx)
            if name == "aten.index_select.default":
                require(len(idx.shape) <= 1, "expected scalar or vector index")
                if not idx.shape:
                    idx = b.view(idx, (1,))
        return b.gather(x, idx, axis)
    if op in _LAYOUT:
        signature = _LAYOUT[op]
        if name == "aten.t.default":
            require(rank <= 2, "t requires rank <= 2")
        if op == "transpose" and ("perm" in kw or len(args) > 1 and isinstance(args[1], (tuple, list))):
            signature = "perm"
        return _layout(b, op, x, bind(signature), specs)
    if op in ("softmax", "mean", "sum"):
        options = bind("dim half_to_float" if name == "aten._softmax.default" else
                       "dim dtype" if op == "softmax" else "dim keepdim dtype")
        dims = options.get("dim", -1 if op == "softmax" else None)
        if type(dims) is int:
            dims = (dims,)
        require(dims is None or isinstance(dims, (list, tuple)), "invalid reduction dimensions")
        axes = tuple(_axis(i, rank) for i in (dims or range(rank)))
        require(len(axes) == len(set(axes)), "duplicate reduction axis")
        keep = options.get("keepdim", False)
        require(type(keep) is bool, "invalid keepdim")
        half = options.get("half_to_float", False)
        require(type(half) is bool, "invalid half_to_float")
        kind = "int64" if op == "sum" and x.dtype not in _FLOATS else x.dtype
        if options.get("dtype") is not None:
            kind = _dtype(options["dtype"])
            x = cast(x, kind)
        if half:
            kind = "float32"
        require(op == "sum" or kind in _FLOATS, "expected floating reduction dtype")
        params = {}
        if op == "softmax":
            params["safe"] = name == "aten._safe_softmax.default"
        elif kind == "float32":
            params["accum_dtype"] = "float32"
        return b.reduce(op, x, axes, keep, dtype=kind, out_dtype=kind, **params)
    if op == "topk":
        options = bind("k dim largest sorted")
        axis = _axis(options.get("dim", -1), rank)
        k, largest = options["k"], options.get("largest", True)
        require(type(k) is int and 0 <= k <= x.shape[axis] and type(largest) is bool
                and type(options.get("sorted", True)) is bool and x.dtype != "bool", "invalid topk")
        target = x.shape[:axis] + (k,) + x.shape[axis + 1:]
        require(len(specs) == 2, "expected topk values and indices")
        ys = (b.value(target, x.dtype), b.value(target, "int64"))
        return b.emit(CoreOp.TopK, (x,), ys, k=k, axis=axis, largest=largest,
                      nan_high=True, out_dtype=x.dtype)
    if op == "cast":
        options = bind("dtype non_blocking copy memory_format device layout pin_memory")
        require(all(type(options.get(k, False)) is bool for k in ("non_blocking", "copy")), "invalid cast flag")
        kind = options.get("dtype")
        return b.cast(x, x.dtype if kind is None else _dtype(kind))
    raise AotImportError("UNSUPPORTED_OP", f"unknown operation {name}")


_SUPPORTED = set(_ATEN.values()) | set(_UNARY) | _BINARY | {"mm", "bmm", "rms_norm", "rope"}


def import_wire_ir(wire: Mapping[str, Any], *, verify: bool = True, require_guards: bool = True) -> CoreGraph:
    """Lower a static trace. Report the original wire node even for composite ops."""
    if not isinstance(wire, Mapping) or wire.get("schema") != WIRE_IR_SCHEMA:
        raise AotImportError("INVALID_SCHEMA", "expected " + WIRE_IR_SCHEMA)
    b = _Builder()
    env = {}
    aliased = set()
    index = name = None
    try:
        require(isinstance(wire.get("inputs"), (list, tuple)) and isinstance(wire.get("nodes"), (list, tuple)),
                "expected inputs and nodes arrays")
        for spec in wire["inputs"]:
            key, shape, dtype = _spec(spec)
            require(key not in env, f"duplicate input {key}")
            env[key] = b.input(key, shape, dtype)
        for index, node in enumerate(wire["nodes"]):
            name = None
            require(isinstance(node, Mapping) and type(node.get("op")) is str, "invalid wire node")
            name = node["op"]
            args, kwargs = node.get("args"), node.get("kwargs", {})
            if (name.startswith(("aten.nonzero.", "aten.unique", "aten._unique", "aten.masked_select"))
                    or name == "aten.where.default"
                    or name == "where" and isinstance(args, (list, tuple)) and len(args) == 1):
                raise AotImportError("DYNAMIC_OP", "data-dependent output shape")
            if _ATEN.get(name, name) not in _SUPPORTED:
                raise AotImportError("UNSUPPORTED_OP", "unknown wire operation")
            require(isinstance(args, (list, tuple)) and isinstance(kwargs, Mapping), "invalid arguments")
            require(("out" in node) != ("outputs" in node), "expected one node output specification")
            outputs = node.get("out", node.get("outputs"))
            specs = [_spec(s) for s in outputs] if isinstance(outputs, (list, tuple)) else [_spec(outputs)]
            require(specs, "missing output")
            # Older wires may predate the recorder's storage checks. A view
            # makes both the base and every view result unsafe to overwrite.
            if name in _MUTATIONS or _ATEN.get(name, name) in _VIEW_OPS or name in _VIEW_OPS:
                source = args[0]["__t__"] if isinstance(args[0], Mapping) else args[0]
                if name in _MUTATIONS:
                    require(source not in aliased, "unsupported in-place mutation on view or aliased tensor")
                else:
                    aliased.add(source)
                    aliased.update(key for key, _, _ in specs)
            b.meta = CoreMeta(f"wire_{index}", name)
            first = len(b.values)
            result = _lower_node(b, env, name, args, kwargs, specs)
            results = result if type(result) is tuple else (result,)
            require(len(results) == len(specs), "output arity mismatch")
            for (key, shape, dtype), tensor in zip(specs, results):
                require(key not in env, f"duplicate tensor {key}")
                require(tensor.shape == shape and tensor.dtype == dtype,
                        f"{key} expected {shape} {dtype}, got {tensor.shape} {tensor.dtype}")
                if tensor.id >= first:
                    tensor = replace(tensor, name=key)
                    b.values[tensor.id] = tensor
                env[key] = tensor
        index = name = None
        require(("output" in wire) != ("outputs" in wire), "expected output or outputs")
        names = [wire["output"]] if "output" in wire else wire["outputs"]
        require(isinstance(names, (list, tuple)) and names and all(type(k) is str and k in env for k in names),
                "invalid graph outputs")
        graph = b.graph(tuple(env[k] for k in names))
        if verify:
            try:
                verify_graph(graph, require_guards=require_guards)
            except VerificationError as exc:
                parts = str(exc).split()
                if len(parts) > 1 and parts[0] == "node" and parts[1].isdigit():
                    meta = graph.nodes[int(parts[1])].meta
                    index, name = int(meta.source_op_id.removeprefix("wire_")), meta.source_op_kind
                raise
        return graph
    except AotImportError as exc:
        if index is None:
            raise
        raise AotImportError(exc.category, exc.message, index, name) from exc
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, RecursionError) as exc:
        raise AotImportError("INVALID_WIRE", str(exc), index, name) from exc


def import_wire_ir_file(path: str | Path, *, verify: bool = True, require_guards: bool = True) -> CoreGraph:
    try:
        wire = _strict_json(Path(path).read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise AotImportError("INVALID_WIRE", "invalid wire JSON") from exc
    return import_wire_ir(wire, verify=verify, require_guards=require_guards)


def export_hf_via_subprocess(out_path: str | Path, *, exporter_python: str | Path = sys.executable,
                             builtin: str | None = None, hf_model: str | Path | None = None,
                             compress: bool = False, exporter_script: str | Path | None = None,
                             timeout_s: float = 300.0, max_stderr_bytes: int = 8192) -> str:
    """Run the external tracer, then verify and save its trace in this process."""
    require(bool(builtin) != bool(hf_model), "specify exactly one builtin or HF model")
    require(type(timeout_s) in (float, int) and isfinite(timeout_s) and timeout_s > 0
            and type(max_stderr_bytes) is int and max_stderr_bytes >= 0, "invalid exporter limits")
    script = (Path(exporter_script).resolve() if exporter_script is not None else
              Path(__file__).resolve().parents[2] / "tools" / "aot_export_hf.py")
    if not script.is_file():
        raise AotImportError("EXPORTER_NOT_FOUND", f"missing {script}, supply --exporter-script or exporter_script")
    source = ["--builtin", builtin] if builtin else ["--hf-model", str(hf_model)]
    out_path = Path(out_path).absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_path.parent) as directory:
        wire = Path(directory) / "model.selkie_aten.json"
        command = [str(exporter_python), str(script), *source, "--out", str(wire)]
        error = bytearray()

        def drain(stream):
            # Drain even after the diagnostic budget is exhausted so the child cannot block.
            while not stream.closed:
                chunk = stream.read(8192)
                if not chunk:
                    break
                error.extend(chunk[:max_stderr_bytes - len(error)])

        try:
            with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0) as child:
                reader = Thread(target=drain, args=(child.stderr,), daemon=True)
                reader.start()
                try:
                    status = child.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    reader.join(timeout=min(timeout_s, 1.0))
                    raise
                # A descendant might inherit stderr and keep the pipe open.
                reader.join(timeout=min(timeout_s, 1.0))
                if reader.is_alive():
                    raise AotImportError("EXPORT_TIMEOUT", "exporter stderr remained open")
        except FileNotFoundError as exc:
            raise AotImportError("EXPORTER_NOT_FOUND", str(exc)) from exc
        except subprocess.TimeoutExpired as exc:
            raise AotImportError("EXPORT_TIMEOUT", f"export exceeded {timeout_s}s") from exc
        except OSError as exc:
            raise AotImportError("EXPORT_FAILED", str(exc)) from exc
        if status:
            raise AotImportError("EXPORT_FAILED", error.decode(errors="replace").strip() or f"exit {status}")
        if not wire.is_file():
            raise AotImportError("MISSING_EXPORT_OUTPUT", "exporter produced no wire file")
        graph = import_wire_ir_file(wire)
        return save_selkie_ir(graph, out_path, metadata={"model": source[1]}, compress=compress, verify=False)
