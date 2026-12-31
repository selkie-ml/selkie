"""Strict reader and CPU oracle for the ANE backend's closed MIL dialect.

The text and blob are the source of truth. Reconstruct the SSA graph, shapes
and per-op working set before comparing with any cached artifact metadata.
"""
from hashlib import sha256
from math import prod
import re

import numpy as np

from ...numeric import FPEnv, IEEE_F16, project_env, validate_env
from .mil_emit import MilArtifact, MilOp, _check_spatial, _lower_ops
from .weight_pack import unpack_weights


_HEADER = ('[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3520.2.1"}, '
           '{"coremlc-version", "3520.2.1"}, {"coremltools-component-milinternal", ""}, '
           '{"coremltools-version", "9.0"}})]')
_CONSTANTS = {
    "pad_type": ("string", '"valid"'),
    "strides": ("tensor<int32, [2]>", "[1, 1]"),
    "pad": ("tensor<int32, [4]>", "[0, 0, 0, 0]"),
    "dilations": ("tensor<int32, [2]>", "[1, 1]"),
    "groups": ("int32", "1"),
    "axis": ("int32", "1"),
    "interleave": ("bool", "false"),
    "gate_floor": ("fp16", "-40.0"),
    "gate_ceiling": ("fp16", "0.0"),
    "neg_four": ("fp16", "-4.0"),
}
_ID = r"[A-Za-z_][A-Za-z_0-9]*"
_TENSOR = r"tensor<fp16, \[([1-9][0-9]*(?:, [1-9][0-9]*)*)\]>"
_CONV = re.compile(
    rf"conv\((?:bias = ({_ID}), )?dilations = dilations, groups = groups, pad = pad, "
    rf"pad_type = pad_type, strides = strides, weight = ({_ID}), x = ({_ID})\)")
_BLOB = re.compile(
    r'const\(\)\[name = string\("(' + _ID + r')"\), val = ' + _TENSOR +
    r'\(BLOBFILE\(path = string\("@model_path/weights/weight\.bin"\), offset = uint64\(([0-9]+)\)\)\)\];')


def _dims(s):
    return tuple(map(int, s.split(", ")))


def _parse_expr(expr, name, out, shapes, tensors, constants):
    """Parse one typed RHS, inferring its result using only previous bindings."""
    weight = bias = None
    attrs = ()
    if m := _CONV.fullmatch(expr):
        if not {"strides", "dilations", "pad", "pad_type", "groups"} <= constants.keys():
            raise ValueError("missing convolution constants")
        bias, weight, x = m.groups()
        w = tensors[weight]
        if w.shape != (out[1], shapes[x][1], 1, 1) or w.nbytes >= 24 << 20:
            raise ValueError("bad 1x1 weight shape or oversized weight")
        if bias and tensors[bias].shape != (out[1],):
            raise ValueError("bad convolution bias")
        kind, inputs = "conv1x1", (x,)
        expected = (1, w.shape[0], 1, shapes[x][-1])
    elif m := re.fullmatch(rf"clip\(alpha = gate_floor, beta = gate_ceiling, x = ({_ID})\)", expr):
        if not {"gate_floor", "gate_ceiling"} <= constants.keys():
            raise ValueError("missing gate bounds")
        kind, inputs, expected = "clip", (m[1],), shapes[m[1]]
    elif m := re.fullmatch(rf"clip\(alpha = neg_four, beta = gate_ceiling, x = ({_ID})\)", expr):
        if not {"neg_four", "gate_ceiling"} <= constants.keys():
            raise ValueError("missing gate core bounds")
        kind, inputs, expected = "clip_core", (m[1],), shapes[m[1]]
    elif m := re.fullmatch(rf"real_div\(x = ({_ID}), y = neg_four\)", expr):
        if "neg_four" not in constants:
            raise ValueError("missing gate divisor")
        kind, inputs, expected = "neg_quarter", (m[1],), shapes[m[1]]
    elif m := re.fullmatch(rf"(add|sub|mul|real_div)\(x = ({_ID}), y = ({_ID})\)", expr):
        kind, x, y = m.groups()
        inputs = (x, y)
        expected = shapes[x]
        if shapes[y] != expected:
            raise ValueError("elementwise operand shape mismatch")
    elif m := re.fullmatch(rf"(sigmoid|silu|abs|exp)\(x = ({_ID})\)", expr):
        kind, x = m.groups()
        inputs = (x,)
        expected = shapes[x]
    elif m := re.fullmatch(rf"concat\(axis = axis, interleave = interleave, "
                           rf"values = \(({_ID}(?:, {_ID})+)\)\)", expr):
        if not {"axis", "interleave"} <= constants.keys():
            raise ValueError("missing concat constants")
        kind, inputs = "concat", tuple(m[1].split(", "))
        attrs = (("axis", 1),)
        expected = (1, sum(shapes[x][1] for x in inputs), 1, shapes[inputs[0]][-1])
        if any(shapes[x][-1] != expected[-1] for x in inputs):
            raise ValueError("incompatible concat shapes")
    elif m := re.fullmatch(rf"slice_by_size\(begin = {name}_begin, size = {name}_size, "
                           rf"x = ({_ID})\)", expr):
        kind, inputs = "slice", (m[1],)
        source = shapes[m[1]]
        begin, expected = constants[name + "_begin"], constants[name + "_size"]
        axis, = (i for i in range(4) if source[i] != expected[i] or begin[i])
        start = begin[axis]
        end = start + expected[axis]
        if axis not in (1, 3) or end > source[axis]:
            raise ValueError("invalid slice axis or bounds")
        attrs = (("axis", axis), ("start", start), ("end", end))
    else:
        raise ValueError(f"unrecognized MIL expression for {name}")
    if expected != out:
        raise ValueError(f"incorrect declared output shape for {name}")
    return MilOp(kind, name, inputs, out, weight, bias, attrs)


def _read(artifact):
    for shape in (artifact.input_shape, artifact.output_shape):
        if type(shape) is not tuple or len(shape) != 4 or not all(type(d) is int for d in shape):
            raise ValueError("expected four integer shape dimensions")
        _check_spatial(shape[-1])
    rows = unpack_weights(artifact.weight_blob)
    if tuple(entry for entry, _ in rows) != artifact.chunks:
        raise ValueError("weight index disagrees with blob")
    lines = artifact.mil_text.split("\n")
    if lines[:3] != ["program(1.3)", _HEADER, "{"] or lines[-2:] != ["}", ""]:
        raise ValueError("invalid MIL program header or braces")
    func = re.fullmatch(r"    func main<ios18>\(" + _TENSOR + r" x\) \{", lines[3])
    if not func:
        raise ValueError("invalid MIL main function")
    input_shape = _dims(func[1])
    if len(input_shape) != 4 or input_shape[::2] != (1, 1):
        raise ValueError("expected [1, channels, 1, spatial]")
    shapes = {"x": input_shape}
    constants = {}
    tensors = {}
    ops = []
    peak = 0
    used = set()
    for line in lines[4:-3]:
        const = re.fullmatch(rf'        (.+?) ({_ID}) = const\(\)\[name = string\("\2"\), '
                             r'val = \1\((.+)\)\];', line)
        if const and not const[1].startswith("tensor<fp16,"):
            typ, name, value = const.groups()
            if name in constants or name in shapes or name in tensors:
                raise ValueError("duplicate MIL variable")
            if name in _CONSTANTS and (typ, value) == _CONSTANTS[name]:
                constants[name] = value
            elif (typ == "tensor<int32, [4]>" and name.endswith(("_begin", "_size"))
                  and re.fullmatch(r"\[[0-9]+(?:, [0-9]+){3}\]", value)):
                constants[name] = _dims(value[1:-1])
            else:
                raise ValueError("invalid MIL attribute constant")
            continue
        decl = re.fullmatch("        " + _TENSOR + rf" ({_ID}) = (.+)", line)
        if not decl:
            raise ValueError("unrecognized MIL statement")
        dims, name, rhs = decl.groups()
        out = _dims(dims)
        if name in shapes or name in tensors or name in constants or name in _CONSTANTS:
            raise ValueError("duplicate MIL variable")
        if m := _BLOB.fullmatch(rhs):
            entry, array = rows[len(tensors)]
            if (name != m[1] or name != entry.name or out != _dims(m[2])
                    or out != entry.shape or int(m[3]) != entry.chunk_offset):
                raise ValueError("invalid MIL weight name, shape or offset")
            tensors[name] = array
            continue
        suffix = f'[name = string("{name}")];'
        if len(out) != 4 or not rhs.endswith(suffix):
            raise ValueError("bad MIL operation declaration")
        op = _parse_expr(rhs[:-len(suffix)], name, out, shapes, tensors, constants)
        used.update(op.inputs)
        live = 2 * (sum(prod(shapes[x]) for x in op.inputs) + prod(out))
        for key in (op.weight_name, op.bias_name):
            if key:
                used.add(key)
                live += tensors[key].nbytes
        peak = max(peak, live)
        shapes[name] = out
        ops.append(op)
    if not ops or lines[-3] != f"    }} -> ({ops[-1].name});":
        raise ValueError("missing or invalid MIL return")
    if len(rows) != len(tensors) or used != (set(shapes) | set(tensors)) - {ops[-1].name}:
        raise ValueError("unused or absent MIL values")
    expected_attrs = {"strides", "dilations", "pad", "pad_type", "groups"}
    for op in ops:
        if op.kind == "concat":
            expected_attrs.update(("axis", "interleave"))
        if op.kind == "clip":
            expected_attrs.update(("gate_floor", "gate_ceiling"))
        if op.kind == "clip_core":
            expected_attrs.update(("neg_four", "gate_ceiling"))
        if op.kind == "neg_quarter":
            expected_attrs.add("neg_four")
        if op.kind == "slice":
            expected_attrs.update((op.name + "_begin", op.name + "_size"))
    if constants.keys() != expected_attrs:
        raise ValueError("unused or absent MIL constants")
    if peak > 30 << 20:
        raise ValueError("operation exceeds the 30 MiB SRAM budget")
    # Lowering introduces private SSA names. A logical consumer must not
    # acquire access to those just because they appear in the physical text.
    logical = {"x"}
    for op in artifact.ops:
        if op.name in logical or not logical.issuperset(op.inputs):
            raise ValueError("duplicate or undefined logical MIL value")
        logical.add(op.name)
    if (input_shape != artifact.input_shape or input_shape[-1] != artifact.spatial_bucket
            or ops[-1].out_shape != artifact.output_shape
            or type(artifact.ops) is not tuple or tuple(ops) != tuple(_lower_ops(artifact.ops))
            or peak != artifact.max_op_sram_bytes or artifact.sram_spilled is not (peak > 30 << 20)):
        raise ValueError("artifact metadata disagrees with parsed MIL graph")
    digest = sha256(artifact.mil_text.encode())
    digest.update(artifact.weight_blob)
    if digest.hexdigest() != artifact.digest_sha256:
        raise ValueError("MIL package digest mismatch")
    return ops, tensors


def _validated(artifact):
    try:
        return _read(artifact)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed MIL package or undefined operand") from exc


def verify_package(artifact: MilArtifact) -> dict:
    """Fail closed on invalid weights, syntax, semantics or stale metadata."""
    ops, tensors = _validated(artifact)
    return dict(input_shape=artifact.input_shape, output_shape=artifact.output_shape,
                op_count=len(artifact.ops), chunk_count=len(tensors),
                max_op_sram_bytes=artifact.max_op_sram_bytes,
                sram_spilled=artifact.sram_spilled, digest_sha256=artifact.digest_sha256)


def eval_mil_numpy(artifact: MilArtifact, x_fp16: np.ndarray, *,
                   env: FPEnv = IEEE_F16, flush_mode="flush") -> np.ndarray:
    """Interpret verified MIL with FP32 accumulation and projected FP16 SSA stores."""
    validate_env(env, flush_mode=flush_mode)
    if env.storage != "f16" or env.fused or env.rsqrt_mode != "ieee":
        raise ValueError("MIL requires FP16 storage and unfused FP32 arithmetic")
    ops, tensors = _validated(artifact)
    if (not isinstance(x_fp16, np.ndarray) or x_fp16.dtype != np.float16
            or x_fp16.shape != artifact.input_shape or not np.isfinite(x_fp16).all()):
        raise ValueError("expected a finite FP16 input matching the MIL input shape")

    def store(value):
        if env != IEEE_F16:
            value = project_env(value, env, flush_mode=flush_mode)
        return np.ascontiguousarray(value, dtype=np.float16)

    if env != IEEE_F16:
        x_fp16 = store(x_fp16)
        tensors = {name: store(value) for name, value in tensors.items()}
    values = {"x": x_fp16}
    for op in ops:
        args = [values[key] for key in op.inputs]
        x = args[0].astype(np.float32)
        if op.kind == "conv1x1":
            w = tensors[op.weight_name][:, :, 0, 0].astype(np.float32)
            y = w @ x[0, :, 0, :]
            if op.bias_name:
                y += tensors[op.bias_name][:, None]
            y = y[None, :, None, :]
        elif op.kind == "concat":
            y = np.concatenate(args, axis=1)
        elif op.kind == "slice":
            index = [slice(None)] * 4
            p = dict(op.attrs)
            index[p["axis"]] = slice(p["start"], p["end"])
            y = args[0][tuple(index)]
        elif op.kind == "add":
            y = x + args[1]
        elif op.kind == "sub":
            y = x - args[1]
        elif op.kind == "mul":
            y = x * args[1]
        elif op.kind == "abs":
            y = np.abs(x)
        elif op.kind == "clip":
            y = np.clip(x, -40, 0)
        elif op.kind == "clip_core":
            y = np.clip(x, -4, 0)
        elif op.kind == "neg_quarter":
            y = x / -4
        elif op.kind == "exp":
            y = np.exp(x)
        elif op.kind == "real_div":
            y = x / args[1]
        elif op.kind in ("sigmoid", "silu"):
            with np.errstate(over="ignore"):
                y = 1 / (1 + np.exp(-x))
            if op.kind == "silu":
                y *= x
        else:
            raise ValueError(f"unsupported operation {op.kind}")
        values[op.name] = store(y)
    return values[ops[-1].name]
