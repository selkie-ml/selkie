"""Emit a closed, single-input FP16 subset of MIL without any SDK."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import prod

import numpy as np

from ...sim import split_aligned_cout
from .weight_pack import ChunkEntry, pack_weights


@dataclass(frozen=True, slots=True)
class MilOp:
    """One logical SSA operation. The marked SwiGLU triple expands together.

    Slices use (axis, start, end) integer attributes with an exclusive end.
    """

    kind: str
    name: str
    inputs: tuple[str, ...]
    out_shape: tuple[int, ...]
    weight_name: str | None = None
    bias_name: str | None = None
    attrs: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class MilArtifact:
    mil_text: str
    weight_blob: bytes
    chunks: tuple[ChunkEntry, ...]
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    spatial_bucket: int
    ops: tuple[MilOp, ...]
    max_op_sram_bytes: int
    sram_spilled: bool
    digest_sha256: str


def _tensor(shape):
    return f"tensor<fp16, {list(shape)}>"


_SWIGLU = (("swiglu", 1),)


def _lower_ops(ops):
    """Expand the logical SwiGLU triple into FP16 MIL instructions."""
    uses = Counter(key for op in ops for key in op.inputs)
    pending = iter(ops)
    for op in pending:
        if op.attrs != _SWIGLU:
            if op.kind in ("abs", "clip", "clip_core", "sub", "neg_quarter", "exp", "real_div"):
                raise ValueError(f"unsupported MIL operation {op.kind} outside SwiGLU")
            yield op
            continue
        scaled, hidden = next(pending, None), next(pending, None)
        if scaled is None or hidden is None:
            raise ValueError("incomplete SwiGLU group")
        gate, up = op.inputs[0], scaled.inputs[0]
        s, u, h = op.name, scaled.name, hidden.name
        shape = op.out_shape
        if (op != MilOp("sigmoid", s, (gate,), shape, attrs=_SWIGLU)
                or scaled != MilOp("mul", u, (up, s), shape, attrs=_SWIGLU)
                or hidden != MilOp("mul", h, (gate, u), shape, attrs=_SWIGLU)):
            raise ValueError("invalid SwiGLU group")
        # Only the hidden value uses the tail expansion. Materialize the
        # logical intermediates separately if another operation reads them.
        if uses[s] > 1 or uses[u] > 1:
            yield MilOp("sigmoid", s, (gate,), shape)
        if uses[u] > 1:
            yield MilOp("mul", u, (up, s), shape)

        # sigmoid(g) = sigmoid(abs(g)) / (exp(-c) * t**4), where
        # c = clip(g, -4, 0) and t = exp((c - min(g, 0)) / 4).
        # Apply exp(-c) once to the gate. This avoids four compounded
        # rounding errors on ordinary gates and keeps small up values live.
        yield MilOp("abs", s + "_abs", (gate,), shape)
        yield MilOp("sigmoid", s + "_factor", (s + "_abs",), shape)
        yield MilOp("clip", s + "_clip", (gate,), shape)
        yield MilOp("clip_core", s + "_core", (s + "_clip",), shape)
        yield MilOp("abs", s + "_magnitude", (s + "_core",), shape)
        yield MilOp("exp", s + "_divisor", (s + "_magnitude",), shape)
        yield MilOp("real_div", h + "_core", (gate, s + "_divisor"), shape)
        # Split the remaining attenuation between projections. Even t**2
        # can overflow. Clipping at -40 bounds t and leaves at most
        # 65504**2 * exp(-40), below half an FP16 subnormal.
        yield MilOp("sub", s + "_tail", (s + "_clip", s + "_core"), shape)
        yield MilOp("neg_quarter", s + "_quarter", (s + "_tail",), shape)
        t = s + "_scale"
        yield MilOp("exp", t, (s + "_quarter",), shape)
        yield MilOp("mul", u + "_product", (up, s + "_factor"), shape)
        yield MilOp("real_div", u + "_partial", (u + "_product", t), shape)
        yield MilOp("real_div", u + "_tail", (u + "_partial", t), shape)
        yield MilOp("real_div", h + "_partial", (h + "_core", t), shape)
        yield MilOp("real_div", h + "_gate", (h + "_partial", t), shape)
        yield MilOp("mul", h, (h + "_gate", u + "_tail"), shape)


def _render(shape, chunks, ops):
    lines = [
        "program(1.3)",
        '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3520.2.1"}, '
        '{"coremlc-version", "3520.2.1"}, {"coremltools-component-milinternal", ""}, '
        '{"coremltools-version", "9.0"}})]',
        "{",
        f"    func main<ios18>({_tensor(shape)} x) {{",
    ]

    def statement(typ, name, expr, value=""):
        lines.append(f'        {typ} {name} = {expr}[name = string("{name}"){value}];')

    def constant(typ, name, value):
        statement(typ, name, "const()", f", val = {typ}({value})")

    constant("string", "pad_type", '"valid"')
    constant("tensor<int32, [2]>", "strides", "[1, 1]")
    constant("tensor<int32, [4]>", "pad", "[0, 0, 0, 0]")
    constant("tensor<int32, [2]>", "dilations", "[1, 1]")
    constant("int32", "groups", "1")
    if any(op.kind == "concat" for op in ops):
        constant("int32", "axis", "1")
        constant("bool", "interleave", "false")
    if any(op.attrs == _SWIGLU for op in ops):
        constant("fp16", "gate_floor", "-40.0")
        constant("fp16", "gate_ceiling", "0.0")
        constant("fp16", "neg_four", "-4.0")
    for chunk in chunks:
        constant(_tensor(chunk.shape), chunk.name,
                 f'BLOBFILE(path = string("@model_path/weights/weight.bin"), '
                 f'offset = uint64({chunk.chunk_offset}))')
    for op in _lower_ops(ops):
        x = op.inputs[0]
        if op.kind == "conv1x1":
            bias = f"bias = {op.bias_name}, " if op.bias_name else ""
            expr = (f"conv({bias}dilations = dilations, groups = groups, pad = pad, "
                    f"pad_type = pad_type, strides = strides, weight = {op.weight_name}, x = {x})")
        elif op.kind == "concat":
            expr = f"concat(axis = axis, interleave = interleave, values = ({', '.join(op.inputs)}))"
        elif op.kind == "slice":
            params = dict(op.attrs)
            begin = [0] * 4
            begin[params["axis"]] = params["start"]
            constant("tensor<int32, [4]>", op.name + "_begin", str(begin))
            constant("tensor<int32, [4]>", op.name + "_size", str(list(op.out_shape)))
            expr = f"slice_by_size(begin = {op.name}_begin, size = {op.name}_size, x = {x})"
        elif op.kind == "clip":
            expr = f"clip(alpha = gate_floor, beta = gate_ceiling, x = {x})"
        elif op.kind == "clip_core":
            expr = f"clip(alpha = neg_four, beta = gate_ceiling, x = {x})"
        elif op.kind == "neg_quarter":
            expr = f"real_div(x = {x}, y = neg_four)"
        elif op.kind in ("add", "sub", "mul", "real_div"):
            expr = f"{op.kind}(x = {x}, y = {op.inputs[1]})"
        elif op.kind in ("silu", "sigmoid", "abs", "exp"):
            expr = f"{op.kind}(x = {x})"
        else:
            raise ValueError(f"unsupported MIL operation {op.kind}")
        statement(_tensor(op.out_shape), op.name, expr)
    lines += [f"    }} -> ({ops[-1].name});", "}", ""]
    return "\n".join(lines)


def _check_array(value, rank):
    if (not isinstance(value, np.ndarray) or value.ndim != rank or not all(value.shape)
            or value.dtype.kind not in "fiu"):
        raise ValueError(f"expected a nonempty rank-{rank} real array")
    return value


def _check_spatial(spatial):
    # The native runtime copies packed FP16 rows without inserting any padding.
    if type(spatial) is not int or spatial <= 0 or spatial % 32:
        raise ValueError("spatial width must be a positive multiple of 32 for 64-byte FP16 rows")


class _Graph:
    def __init__(self, cin, spatial, cap, prefix=""):
        _check_spatial(spatial)
        if type(cap) is not int or cap <= 0:
            raise ValueError("byte limit must be a positive integer")
        self.shapes = {"x": (1, cin, 1, spatial)}
        self.cap = min(cap, 30 << 20)
        self.prefix = prefix
        self.ops = []
        self.tensors = []
        self.peak = 0

    def add(self, kind, inputs, shape, weight=None, bias=None, attrs=()):
        if kind == "swiglu":
            gate, up = inputs
            if self.shapes[gate] != self.shapes[up] or self.shapes[gate] != shape:
                raise ValueError("gate and up projection shapes must agree")
            # ANE loses accuracy on small gates with SiLU or gate * sigmoid(gate).
            # Scale the up projection first to avoid that fusion pattern.
            sigmoid = self.add("sigmoid", (gate,), shape, attrs=_SWIGLU)
            scaled_up = self.add("mul", (up, sigmoid), shape, attrs=_SWIGLU)
            return self.add("mul", (gate, scaled_up), shape, attrs=_SWIGLU)
        if kind == "slice":
            source = self.shapes[inputs[0]]
            params = dict(attrs)
            axis, start, end = params["axis"], params["start"], params["end"]
            if (axis not in (1, 3) or not 0 <= start < end <= source[axis]
                    or end - start == source[axis]
                    or shape != (*source[:axis], end - start, *source[axis+1:])):
                raise ValueError("expected a proper channel or spatial slice")
            attrs = (("axis", axis), ("start", start), ("end", end))
        live = 2 * (prod(shape) + sum(prod(self.shapes[key]) for key in inputs))
        index = self.prefix + str(len(self.ops))
        w = b = None
        if weight is not None:
            w = "w" + index
            self.tensors.append((w, weight))
            live += 2 * weight.size
        if bias is not None:
            b = "b" + index
            self.tensors.append((b, bias))
            live += 2 * bias.size
        if live > self.cap:
            raise ValueError(f"{kind} exceeds per-op SRAM limit")
        self.peak = max(self.peak, live)
        name = "v" + index
        self.shapes[name] = shape
        self.ops.append(MilOp(kind, name, inputs, shape, w, b, attrs))
        return name

    def conv(self, x, weight, bias=None):
        matrix = _check_array(weight, 2)
        cout, cin = matrix.shape
        spatial = self.shapes[x][-1]
        if cin != self.shapes[x][1]:
            raise ValueError("incompatible convolution input channels")
        if bias is not None:
            bias = _check_array(bias, 1)
            if bias.shape != (cout,):
                raise ValueError("bias must have one element per output channel")
        # One input is shared by all output-channel tiles in this graph.
        per_row = 2 * (cin + spatial + int(bias is not None))
        rows = min(((24 << 20) - 1) // (2 * cin), (self.cap - 2 * spatial * cin) // per_row)
        if rows <= 0:
            raise ValueError("one convolution output channel exceeds SRAM limit")
        if rows < cout and rows >= 64:
            rows -= rows % 64
        tiles = []
        for i in range(0, cout, rows):
            tile = matrix[i:i + rows, :, None, None]
            bt = bias[i:i + rows] if bias is not None else None
            tiles.append(self.add("conv1x1", (x,), (1, len(tile), 1, spatial), tile, bt))
        if len(tiles) == 1:
            return tiles[0]
        return self.add("concat", tuple(tiles), (1, cout, 1, spatial), attrs=(("axis", 1),))

    def finish(self):
        _check_spatial(self.ops[-1].out_shape[-1])
        blob, chunks = pack_weights(self.tensors)
        shape = self.shapes["x"]
        text = _render(shape, chunks, self.ops)
        digest = sha256(text.encode())
        digest.update(blob)
        return MilArtifact(text, blob, chunks, shape, self.ops[-1].out_shape, shape[-1],
                           tuple(self.ops), self.peak, self.peak > 30 << 20, digest.hexdigest())


def _linear(weights, spatial, biases, cap, prefix=""):
    if not weights or (biases is not None and len(biases) != len(weights)):
        raise ValueError("expected a nonempty chain and one optional bias per layer")
    graph = _Graph(_check_array(weights[0], 2).shape[1], spatial, cap, prefix)
    x = "x"
    for i, w in enumerate(weights):
        x = graph.conv(x, w, None if biases is None else biases[i])
    return graph.finish()


def emit_linear_chain(weights: list[np.ndarray], *, spatial=32, biases=None,
                      max_op_live_bytes=30 << 20) -> MilArtifact:
    return _linear(weights, spatial, biases, max_op_live_bytes)


def emit_swiglu_block(w_gate, w_up, w_down, *, spatial=32, max_op_live_bytes=30 << 20):
    gate = _check_array(w_gate, 2)
    graph = _Graph(gate.shape[1], spatial, max_op_live_bytes)
    g = graph.conv("x", gate)
    u = graph.conv("x", w_up)
    h = graph.add("swiglu", (g, u), graph.shapes[g])
    graph.conv(h, w_down)
    return graph.finish()


def emit_sharded_pair(weights, *, spatial=32, shard_mode="cout", max_op_live_bytes=30 << 20):
    """Split output channels, or compile twins for successive spatial chunks.

    In spatial mode each lane takes one full chunk of width `spatial`.
    """
    if not weights:
        raise ValueError("expected at least one projection")
    if shard_mode == "spatial":
        twin = _linear(weights, spatial, None, max_op_live_bytes)
        return twin, twin
    elif shard_mode == "cout":
        last = _check_array(weights[-1], 2)
        split, _ = split_aligned_cout(len(last), 2, 64)
        halves = ((*weights[:-1], last[:split]), (*weights[:-1], last[split:]))
    else:
        raise ValueError("shard_mode must be cout or spatial")
    return tuple(_linear(half, spatial, None, max_op_live_bytes, prefix)
                 for half, prefix in zip(halves, ("a", "b")))
