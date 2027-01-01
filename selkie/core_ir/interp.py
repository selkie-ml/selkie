"""FP64 reference execution. Only explicit precision operations round arithmetic.

Ragged operands are (base, indices[, updates][, mask]). A two-input scatter
takes (updates, indices) and allocates a zero base of the result shape.
State positions use the leading axis. Each invocation owns its journal.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import erf, sqrt
from typing import Literal

import numpy as np

from selkie.contracts import OrderPolicy, VerificationError, require
from .ir import (
    CoreGraph, CoreOp, EffectToken, TrapCode, decode_fault, latch_fault,
    new_fault_slot, param_dict,
)
from .sym import SymAssumptions, resolve, resolve_shape
from .verify import (
    _INDEX_DTYPES, _axes, _bind_guards, _boundary_name, _group_axis, _view_perm, _writable,
    verify_graph,
)


class CoreTrapError(RuntimeError):
    def __init__(self, trap_code: TrapCode, op_ordinal: int, lane_id: int = 0,
                 bad_val: int = 0, source_op_id: str = ""):
        self.trap_code = trap_code
        self.op_ordinal = op_ordinal
        self.lane_id = lane_id
        self.bad_val = bad_val
        self.source_op_id = source_op_id
        super().__init__(f"{trap_code.name} at node {op_ordinal} source_op_id={source_op_id!r}"
                         f" lane {lane_id} value {bad_val}")


@dataclass(frozen=True, slots=True)
class InterpResult:
    outputs: tuple[np.ndarray, ...]
    state: dict[str, np.ndarray]
    fault_slot: np.ndarray
    tokens_out: tuple[EffectToken, ...]
    trace: tuple[str, ...]
    staged_state: dict[str, np.ndarray] = field(default_factory=dict)


def _float_round(x, fraction_bits, min_exponent):
    # Round once on the destination grid, including its subnormal interval.
    values = np.asarray(x, dtype=np.float64)
    exponent = np.frexp(values)[1]
    shift = np.maximum(exponent - 1, min_exponent) - fraction_bits
    return np.ldexp(np.rint(np.ldexp(values, -shift)), shift)


def bf16_round_f64(x):
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = _float_round(x, 7, -126)
    return np.where(np.abs(rounded) >= 2.0 ** 128, np.copysign(np.inf, rounded), rounded)


def fp8_e4m3fn_round_f64(x):
    return _float_round(np.clip(np.asarray(x, np.float64), -448., 448.), 3, -6)


def cast_with_rounding(arr: np.ndarray, dtype: str) -> np.ndarray:
    """BF16 and finite saturating E4M3FN results use exact float32 storage."""
    if dtype in ("bf16", "bfloat16"):
        return np.asarray(bf16_round_f64(arr), np.float32)
    if dtype in ("fp8_e4m3fn", "e4m3fn"):
        return np.asarray(fp8_e4m3fn_round_f64(arr), np.float32)
    dtype = {"fp16": "float16", "fp32": "float32", "fp64": "float64",
             "f16": "float16", "f32": "float32", "f64": "float64",
             "i32": "int32", "i64": "int64"}.get(dtype, dtype)
    require(dtype in ("float16", "float32", "float64", "bool", "int8", "int16", "int32", "int64",
                      "uint8", "uint16", "uint32", "uint64"), "unsupported cast dtype")
    return np.asarray(arr, dtype=dtype)


def _fp(x):
    return np.asarray(x, np.float64)


def _sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def _gelu(x):
    return x * 0.5 * (1. + np.vectorize(erf, otypes=[float])(x / sqrt(2.)))


_MAP = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
    "max": np.maximum, "min": np.minimum, "neg": np.negative, "abs": np.abs,
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "rsqrt": lambda x: 1. / np.sqrt(x),
    "silu": lambda x: x * _sigmoid(x), "sigmoid": _sigmoid, "gelu": _gelu,
    "tanh": np.tanh, "relu": lambda x: np.maximum(x, 0.), "identity": lambda x: x,
    "square": np.square, "sin": np.sin, "cos": np.cos, "tropical_add": np.maximum,
    "eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal,
    "gt": np.greater, "ge": np.greater_equal, "and": np.logical_and,
    "or": np.logical_or, "not": np.logical_not, "where": np.where,
}


def _map(args, p):
    op = p.get("op", "identity")
    if op in ("where", "identity", "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not"):
        return _MAP[op](*args)
    args = tuple(map(_fp, args))
    x = args[0]
    if op in ("swiglu", "geglu"):
        gate, up = args if len(args) == 2 else np.split(x, 2, axis=-1)
        return _MAP["silu" if op == "swiglu" else "gelu"](gate) * up
    if op == "affine":
        scale = args[1] if len(args) > 1 else p.get("scale", p.get("a", 1.))
        bias = args[2] if len(args) > 2 else p.get("bias", p.get("b", 0.))
        return x * scale + bias
    if op == "clamp":
        return np.clip(x, p.get("min", p.get("lo")), p.get("max", p.get("hi")))
    if op == "softcap":
        cap = p.get("cap", p.get("limit", p.get("softcap")))
        return cap * np.tanh(x / cap) if cap else x
    return _MAP[op](*args)


def _reduce(node, x, p):
    op = p.get("op", "sum")
    axis = p.get("axes", p.get("axis", -1))
    axes = tuple(range(x.ndim)) if axis is None else _axes(axis, x.ndim)
    keep = p.get("keepdims", p.get("keep_dims", False))
    rest = tuple(i for i in range(x.ndim) if i not in axes)
    order = rest + axes
    outer = tuple(x.shape[i] for i in rest)
    inner = tuple(x.shape[i] for i in axes)
    size = int(np.prod(inner, dtype=np.int64))
    data = _fp(x).transpose(order).reshape(outer + (size,))
    shape = tuple(1 if i in axes else n for i, n in enumerate(x.shape)) if keep else outer

    def fold(values, fn, initial):
        if node.meta.order_policy is OrderPolicy.BOUNDED:
            return fn.reduce(values, axis=-1, initial=initial)
        acc = np.full(outer, initial, dtype=values.dtype)
        for lane in np.moveaxis(values, -1, 0):
            fn(acc, lane, out=acc)
        return acc

    if op == "argmax_pair":
        valid = np.isfinite(data)
        clean = np.where(valid, data, -np.inf)
        ids = np.where(valid.any(-1), clean.argmax(-1), -1).reshape(shape)
        peak = clean.max(-1).reshape(shape)
        if len(node.outputs) == 3:
            return ids, peak, (~valid.all(-1)).reshape(shape)
        return (peak, ids) if len(node.outputs) == 2 else ids
    if op == "max_abs_bits":
        bits = data.astype(np.float32).view(np.uint32) & np.uint32(0x7fffffff)
        return fold(bits, np.maximum, 0).reshape(shape)
    if op in ("softmax", "lse"):
        peak = fold(data, np.maximum, -np.inf)
        offset = np.where(np.isfinite(peak), peak, 0.)
        weights = np.exp(data - offset[..., None])
        mass = fold(weights, np.add, 0.)
        if op == "softmax":
            result = weights / np.where(mass == 0., 1., mass)[..., None]
            return result.reshape(outer + inner).transpose(np.argsort(order))
        with np.errstate(divide="ignore"):
            return (offset + np.log(mass)).reshape(shape)
    fn, initial = {"sum": (np.add, 0.), "mean": (np.add, 0.), "prod": (np.multiply, 1.),
                   "max": (np.maximum, -np.inf), "min": (np.minimum, np.inf),
                   "sum_sq": (np.add, 0.)}[op]
    result = fold(np.square(data) if op == "sum_sq" else data, fn, initial)
    return (result / size if op == "mean" else result).reshape(shape)


def _scan(args, p):
    axis, op = p.get("axis", 0), p.get("op", "sum")
    if op != "affine":
        fn = {"sum": np.add, "prod": np.multiply, "max": np.maximum, "min": np.minimum}[op]
        return fn.accumulate(_fp(args[0]), axis=axis)
    a, b = (np.moveaxis(x, axis, 0) for x in np.broadcast_arrays(*map(_fp, args[:2])))
    h = _fp(args[2] if len(args) > 2 else p.get("initial", p.get("h0", 0.)))
    result = np.empty_like(b)
    for t in range(len(b)):
        h = a[t] * h + b[t]
        result[t] = h
    return np.moveaxis(result, 0, axis)


def _quant(args, p):
    """Quantize per group along the specified axis. Optional scales precede zero points."""
    codec = p.get("codec", "identity")
    x = _fp(args[0])
    if codec == "identity":
        return x
    if codec == "fp8_e4m3fn":
        return fp8_e4m3fn_round_f64(x)
    axis = _group_axis(p)
    rows = np.moveaxis(x, axis, -1)
    width = rows.shape[-1]
    if width == 0:
        return x.copy()
    default = {"q4_g64_affine": 64, "q4_g128_sym": 128, "nvfp4": 16,
               "q8_row": width, "int8_sym": width}[codec]
    group = p.get("group_size") or default
    output = np.empty_like(rows)
    scale = args[1] if len(args) > 1 else p.get("scale", p.get("scales"))
    zero = args[2] if len(args) > 2 else p.get("zero_point", p.get("zero_points"))

    def parameter(value, index):
        value = _fp(value)
        if value.ndim == rows.ndim:
            return value[..., min(index, value.shape[-1] - 1), None]
        return value[..., None]

    for index, start in enumerate(range(0, width, group)):
        block = rows[..., start:start + group]
        peak = np.max(np.abs(block), -1, keepdims=True)
        if codec == "q4_g64_affine":
            low = np.minimum(0., block.min(-1, keepdims=True))
            high = np.maximum(0., block.max(-1, keepdims=True))
            step = (high - low) / 15.
            limit = 15
        else:
            limit = {"nvfp4": 6, "q4_g128_sym": 7, "q8_row": 127, "int8_sym": 127}[codec]
            step = peak / limit
        if scale is not None:
            step = parameter(scale, index)
        elif codec == "nvfp4":
            global_scale = p.get("global_scale", 1.)
            step = fp8_e4m3fn_round_f64(step / global_scale) * global_scale
        safe = np.where(step == 0., 1., step)
        if codec == "nvfp4":
            codes = _float_round(np.clip(block / safe, -6., 6.), 1, 0)
        else:
            affine = codec == "q4_g64_affine"
            offset = np.clip(np.rint(-low / safe), 0, 15) if affine else 0.
            if zero is not None:
                offset = parameter(zero, index)
            codes = np.clip(np.rint(block / safe) + offset, 0 if affine else -limit, limit) - offset
        output[..., start:start + group] = codes * step
    return np.moveaxis(output, -1, axis)


def _sample(x, p):
    mode = p.get("mode", "argmax")
    axis = p.get("axis", -1)
    if mode in ("argmax", "greedy"):
        return np.argmax(x, axis=axis)
    require(mode in ("top_p", "categorical") and "rng_seed" in p, "expected sampling mode and rng_seed")
    rng = np.random.default_rng(p["rng_seed"])
    rows = np.moveaxis(_fp(x), axis, -1)
    result = np.empty(rows.shape[:-1], np.int64)
    for key in np.ndindex(result.shape):
        row = rows[key]
        weights = np.exp((row - row.max()) / p.get("temperature", 1.))
        probs = weights / weights.sum()
        if mode == "top_p":
            order = np.argsort(-row, kind="stable")
            cutoff = p.get("top_p", p.get("p", 1.))
            require(0. < cutoff <= 1., "invalid top_p")
            count = np.searchsorted(np.cumsum(probs[order]), cutoff) + 1
            probs[order[count:]] = 0.
            probs /= probs.sum()
        result[key] = rng.choice(len(probs), p=probs)
    return result


def _check_indices(indices, active, limit, injective, trap):
    if indices.dtype.kind not in "iu":
        trap(TrapCode.INDEX_BOUNDS)
    if limit is not None:
        bad = np.flatnonzero(active & ((indices < 0) | (indices >= limit)))
        if bad.size:
            lane = int(bad[0])
            trap(TrapCode.INDEX_BOUNDS, lane, indices.flat[lane])
    if injective:
        seen = set()
        for lane in np.flatnonzero(active):
            idx = int(indices.flat[lane])
            if idx in seen:
                trap(TrapCode.SCATTER_INJECTIVE, int(lane), idx)
            seen.add(idx)


def _ragged(scatter, args, shape, p, active, trap):
    base, indices = args[:2]
    if scatter and len(args) == 2:
        updates, base = base, np.zeros(shape, dtype=base.dtype)
    elif scatter:
        updates = args[2]
    axis = p.get("axis", 0) % base.ndim
    policy = p.get("collision_policy", "injective")
    _check_indices(indices, active, base.shape[axis], scatter and policy == "injective", trap)
    if scatter:
        out = (_fp(base) if policy == "accumulate_ordered" else base).copy()
    else:
        out = np.full(shape, p.get("default_value", 0.), dtype=base.dtype)
    prefix = (slice(None),) * axis
    for key in np.ndindex(indices.shape):
        if not active[key]:
            continue
        idx = int(indices[key])
        source, target = prefix + key, prefix + (idx,)
        if not scatter:
            out[source] = base[target]
        elif policy == "accumulate_ordered":
            out[target] += updates[source]
        else:
            out[target] = updates[source]
    return out


def _check_instantiated(graph):
    if graph.visit_templates is not None and graph.visit_templates.visit_count > 0:
        raise VerificationError("run_graph does not execute uninstantiated VisitTemplateTable instances")
    for node in graph.nodes:
        for region in node.regions:
            _check_instantiated(region)


def run_graph(graph: CoreGraph, inputs: Sequence[np.ndarray] | Mapping[int | str, np.ndarray], *,
              env: Mapping[str, int] | None = None,
              counts: Mapping[int, Sequence[int] | np.ndarray] | None = None,
              initial_state: Mapping[str, np.ndarray] | None = None,
              boundary_impls: Mapping[str, Callable] | None = None,
              allow_boundary: bool = False, verify: bool = True,
              assumptions: SymAssumptions | None = None, max_while_iters: int = 1024,
              trap_mode: Literal["raise", "latch"] = "raise") -> InterpResult:
    _check_instantiated(graph)
    require(trap_mode in ("raise", "latch") and max_while_iters >= 0, "invalid execution options")
    if verify:
        verify_graph(graph, allow_boundary=allow_boundary, assumptions=assumptions)
    env = {} if env is None else env
    fault = new_fault_slot()
    snapshot = {k: np.array(v, copy=True) for k, v in (initial_state or {}).items()}
    committed = dict(snapshot)
    staged = {}
    staged_aliases = {}
    trace = []
    versions = {(t.alias_key, t.phase): t.version for t in graph.tokens_in}

    def extent(x):
        return resolve(x, env, counts)

    def shape(dims):
        return resolve_shape(dims, env, counts)

    def trap(code, lane=0, bad=0):
        latch_fault(fault, ordinal, code, lane, bad)
        op, code, lane, bad = decode_fault(fault)
        raise CoreTrapError(code, op, lane, bad, source)

    def transition(effect):
        """Consume a journal exactly once, including every buffer in its alias group."""
        alias = effect.alias_key
        commit = effect.commit_rule == "commit_journal"
        if ((alias, "staged_journal") not in versions or effect.phase == "readonly_snap"
                or not commit and effect.phase != "staged_journal"):
            trap(TrapCode.INVALID_STATE_WRITE)
        if commit:
            if (alias, "committed") not in versions:
                trap(TrapCode.INVALID_STATE_WRITE)
            versions[alias, "committed"] += 1
        del versions[alias, "staged_journal"]
        for name in tuple(staged):
            if staged_aliases[name] == alias:
                value = staged.pop(name)
                del staged_aliases[name]
                if commit:
                    committed[name] = value

    def publish(effect, value):
        key = effect.alias_key, effect.phase
        if key not in versions or effect.phase == "readonly_snap":
            trap(TrapCode.INVALID_STATE_WRITE)
        if effect.phase == "staged_journal":
            staged[effect.slot] = value
            staged_aliases[effect.slot] = effect.alias_key
        else:
            committed[effect.slot] = value
        versions[key] += 1

    def state_op(node, args, p, slots):
        effect = next((e for e in node.effects if e.commit_rule == "commit_journal"
                       and e.phase == "committed"), node.effects[0])
        name = effect.slot
        desc = slots[name]
        rule = effect.commit_rule
        write = node.op is CoreOp.StateWrite
        if write and (not _writable(desc) or effect.phase == "readonly_snap"):
            trap(TrapCode.INVALID_STATE_WRITE)
        if rule in ("rollback_journal", "commit_journal") and write:
            transition(effect)
            return ()
        journal = effect.phase == "staged_journal"
        if write and rule == "staged_journal" and not journal:
            trap(TrapCode.INVALID_STATE_WRITE)
        data = staged.get(name) if journal else None
        if data is None:
            data = (snapshot if effect.phase == "readonly_snap" else committed).get(name)
        if data is None:
            data = cast_with_rounding(np.zeros(shape(desc.shape)), desc.dtype)
        if data.shape != shape(desc.shape):
            trap(TrapCode.SHAPE_MISMATCH)
        pos = p.get("logical_pos", p.get("position", p.get("index")))
        if len(args) > int(write):
            operand = args[int(write)]
            if operand.ndim != 0 or not np.issubdtype(operand.dtype, np.integer):
                trap(TrapCode.INVALID_STATE_WRITE if write else TrapCode.INDEX_BOUNDS)
            if pos is None:
                pos = int(operand.item())
        if pos is not None:
            pos = extent(pos)
            if desc.ring_cap is not None:
                pos %= extent(desc.ring_cap)
            if not data.ndim or not 0 <= pos < data.shape[0]:
                trap(TrapCode.INDEX_BOUNDS, 0, pos)
        if not write:
            return np.array(data if pos is None else data[pos], copy=True)
        if not args or rule == "ring_wrap" and pos is None:
            trap(TrapCode.INVALID_STATE_WRITE)
        value = cast_with_rounding(args[0], desc.dtype)
        new = cast_with_rounding(data, desc.dtype).copy()
        if pos is None:
            if value.shape != data.shape:
                trap(TrapCode.INVALID_STATE_WRITE)
            new = value.copy()
        else:
            if value.shape != data.shape[1:]:
                trap(TrapCode.INVALID_STATE_WRITE)
            new[pos] = value
        publish(effect, new)
        return value if node.outputs else ()

    def evaluate(node, args, p, out, slots, abis):
        op = node.op
        x = args[0] if args else None
        axis = p.get("axis", 0)
        target = shape(out[0].shape) if out else ()
        if op is CoreOp.IndexedContraction:
            use_f32 = str(p.get("accum_dtype", "")).lower() in ("f32", "fp32", "float32")
            operands = tuple(np.asarray(a, np.float32) if use_f32 else _fp(a) for a in args)
            if "equation" in p:
                result = np.einsum(p["equation"], *operands, optimize=False)
            elif "lhs_axes" in p:
                result = np.tensordot(*operands, axes=(p["lhs_axes"], p["rhs_axes"]))
            else:
                result = np.matmul(*operands)
            return cast_with_rounding(result, p["out_dtype"]) if "out_dtype" in p else result
        if op is CoreOp.SemiringMap:
            result = _map(args, p)
            return cast_with_rounding(result, p["out_dtype"]) if "out_dtype" in p else result
        if op is CoreOp.Reduce:
            result = _reduce(node, x, p)
            if "out_dtype" in p and not isinstance(result, tuple):
                return cast_with_rounding(result, p["out_dtype"])
            return result
        if op is CoreOp.AssociativeScan:
            return _scan(args, p)
        if op is CoreOp.TopK:
            axis = p.get("axis", -1)
            arr = cast_with_rounding(x, p["out_dtype"]) if "out_dtype" in p else x
            keys = arr
            if p.get("largest", True):
                keys = ~arr if arr.dtype.kind in "iub" else -arr
            order = np.argsort(keys, axis=axis, kind="stable")
            indices = np.take(order, np.arange(extent(p["k"])), axis=axis)
            values = np.take_along_axis(arr, indices, axis)
            return (values, indices) if len(out) == 2 else values
        if op is CoreOp.View:
            perm = _view_perm(p)
            return x.transpose(perm) if perm is not None else x.reshape(target)
        if op is CoreOp.Broadcast:
            return np.broadcast_to(x, target)
        if op is CoreOp.Pad:
            mode = p.get("mode", "constant")
            options = {"constant_values": p.get("value", 0.)} if mode == "constant" else {}
            return np.pad(x, tuple(shape(pair) for pair in p["pads"]), mode=mode, **options)
        if op is CoreOp.Concat:
            return np.concatenate(args, axis=axis)
        if op is CoreOp.Split:
            sizes = shape(p.get("sizes", tuple(t.shape[axis] for t in out)))
            return tuple(np.split(x, np.cumsum(sizes)[:-1], axis=axis))
        if op is CoreOp.Iota:
            start, step = extent(p.get("start", 0)), extent(p.get("step", 1))
            dtype = p.get("dtype", out[0].dtype)
            length = target[axis]
            if dtype in _INDEX_DTYPES:
                info = np.iinfo(_INDEX_DTYPES[dtype])
                for endpoint in (start, start + step * (length - 1)):
                    if length and not info.min <= endpoint <= info.max:
                        trap(TrapCode.INDEX_BOUNDS, 0, endpoint)
            # Avoid overflowing an int64 intermediate for large unsigned positions.
            line = np.fromiter((start + step * i for i in range(length)),
                               dtype=_INDEX_DTYPES.get(dtype, np.float64), count=length)
            dims = [1] * len(target)
            dims[axis] = target[axis]
            return cast_with_rounding(np.broadcast_to(line.reshape(dims), target), dtype)
        if op is CoreOp.Const:
            value = np.asarray(p["value"])
            if value.size == int(np.prod(target)) and value.shape != target:
                value = value.reshape(target)
            return cast_with_rounding(np.broadcast_to(value, target), p.get("dtype", out[0].dtype))
        if op is CoreOp.Cast:
            return cast_with_rounding(x, p.get("dtype", out[0].dtype))
        if op is CoreOp.QuantDequant:
            return _quant(args, p)
        if op in (CoreOp.StateRead, CoreOp.StateWrite):
            return state_op(node, args, p, slots)
        if op is CoreOp.SelectSample:
            return _sample(x, p)
        if op is CoreOp.BoundaryContractOp:
            name = _boundary_name(p)
            impl = (boundary_impls or {}).get(name)
            if not allow_boundary or not callable(impl):
                trap(TrapCode.BOUNDARY_REJECTED)
            # Effectful references receive private buffers for exactly their ABI slots.
            buffers = {}
            for effect in node.effects:
                desc = slots[effect.slot]
                data = (snapshot if effect.phase == "readonly_snap" else committed).get(effect.slot)
                if effect.phase == "staged_journal":
                    data = staged.get(effect.slot, data)
                if data is None:
                    data = cast_with_rounding(np.zeros(shape(desc.shape)), desc.dtype)
                buffers[effect.slot] = data.copy()
            kwargs = {"state": buffers} if buffers else {}
            try:
                result = impl(*(arg.copy() for arg in args), **kwargs)
            except CoreTrapError as err:
                trap(err.trap_code, err.lane_id, err.bad_val)
            if buffers:
                transitions = {e.slot: e for e in node.effects
                               if e.commit_rule in ("commit_journal", "rollback_journal")}
                for effect in transitions.values():
                    transition(effect)
                for effect in node.effects:
                    if effect.slot in abis[name].writes and effect.slot not in transitions:
                        desc = slots[effect.slot]
                        value = np.asarray(buffers[effect.slot])
                        if (not _writable(desc) or effect.phase == "readonly_snap"
                                or value.shape != shape(desc.shape)):
                            trap(TrapCode.INVALID_STATE_WRITE)
                        publish(effect, cast_with_rounding(value, desc.dtype).copy())
            return () if result is None else result
        raise ValueError(f"unsupported operation {op}")

    ordinal, source = 0, ""

    def execute(g, arguments, inherited):
        nonlocal ordinal, source
        slots = dict(inherited)
        slots.update((slot.name, slot) for slot in g.state_slots)
        types = {t.id: t for t in g.values}
        abis = {abi.name: abi for abi in g.boundary_abis}
        if isinstance(arguments, Mapping):
            arguments = tuple(arguments[i] if i in arguments else arguments[types[i].name]
                              for i in g.inputs)
        require(len(arguments) == len(g.inputs), "input count mismatch")
        values = {}
        for key, arg in zip(g.inputs, arguments):
            arr = np.asarray(arg)
            if arr.shape != shape(types[key].shape):
                trap(TrapCode.SHAPE_MISMATCH)
            values[key] = arr
        masks = {}

        def active_mask(index):
            if index not in masks:
                consumer = g.nodes[index]
                pos = 3 if consumer.op is CoreOp.RaggedScatter else 2
                mask = (values[consumer.inputs[pos]] if len(consumer.inputs) > pos
                        else param_dict(consumer).get("mask", True))
                mask_arr = np.asarray(mask)
                if mask_arr.dtype != np.bool_:
                    trap(TrapCode.INDEX_BOUNDS)
                try:
                    masks[index] = np.broadcast_to(mask_arr, values[consumer.inputs[1]].shape)
                except ValueError:
                    trap(TrapCode.SHAPE_MISMATCH)
            return masks[index]

        guards = {}
        schedule = [(h, i) for (i, _), h in _bind_guards(g).items()]
        schedule.extend((h, None) for h in g.guards if h.kind == "CAPACITY_CEILING")
        for guard, consumer in sorted(schedule, key=lambda entry: TrapCode[entry[0].kind]):
            guards.setdefault(guard.before_node, []).append((guard, consumer))
        tokens = {t.id: t for t in g.tokens_in}
        zero_trip = False
        for i in range(len(g.nodes) + 1):
            ordinal = len(trace)
            for guard, consumer_index in guards.get(i, ()):
                source = guard.source_op_id
                if guard.kind == "CAPACITY_CEILING":
                    value, cap = map(extent, guard.args[:2])
                    if value > cap:
                        trap(TrapCode.CAPACITY_CEILING, 0, value)
                    continue
                consumer = g.nodes[consumer_index]
                index, target = guard.args[:2]
                if consumer.op is CoreOp.RaggedScatter and len(consumer.inputs) == 2:
                    target = consumer.outputs[0]
                limit = extent(types[target].shape[param_dict(consumer).get("axis", 0)])
                injective = guard.kind == "SCATTER_INJECTIVE"
                _check_indices(values[index], active_mask(consumer_index),
                               None if injective else limit, injective, trap)
            if i == len(g.nodes):
                break
            node = g.nodes[i]
            source = node.meta.source_op_id
            trace.append(source or node.op.value)
            args = tuple(values[k] for k in node.inputs)
            out = tuple(types[k] for k in node.outputs)
            if node.op in (CoreOp.RaggedGather, CoreOp.RaggedScatter):
                result = _ragged(node.op is CoreOp.RaggedScatter, args, shape(out[0].shape),
                                 param_dict(node), active_mask(i), trap)
            elif node.op is CoreOp.StructuredCond:
                branch = node.regions[0 if args[0].item() else 1]
                result, branch_tokens = execute(branch, args[1:], slots)
                if branch.tokens_in or branch.tokens_out:
                    tokens = branch_tokens
                    zero_trip = False
            elif node.op is CoreOp.StructuredWhile:
                loop_ordinal = ordinal
                test, body = node.regions
                result = args
                trips = 0
                while True:
                    predicate, _ = execute(test, result, slots)
                    if not predicate[0].item():
                        break
                    if trips >= max_while_iters:
                        ordinal = loop_ordinal
                        source = node.meta.source_op_id
                        trap(TrapCode.WHILE_LIMIT, 0, trips)
                    result, body_tokens = execute(body, result, slots)
                    if body.tokens_in or body.tokens_out:
                        tokens = body_tokens
                    trips += 1
                zero_trip = trips == 0
            else:
                result = evaluate(node, args, param_dict(node), out, slots, abis)
                if node.effects:
                    zero_trip = False
                    for effect in node.effects:
                        token = tokens.get(effect.token_in)
                        if token is not None and token.phase != "readonly_snap":
                            if node.op is CoreOp.StateRead and effect.token_out is None:
                                continue
                            del tokens[token.id]
                            if effect.token_out is not None:
                                tokens[effect.token_out] = replace(token, id=effect.token_out)
                    tokens = {k: t for k, t in tokens.items() if (t.alias_key, t.phase) in versions}
            if not isinstance(result, tuple):
                result = (result,)
            if len(result) != len(out):
                trap(TrapCode.SHAPE_MISMATCH)
            for tensor, value in zip(out, result):
                value = np.asarray(value)
                if value.shape != shape(tensor.shape):
                    trap(TrapCode.SHAPE_MISMATCH)
                values[tensor.id] = value
        exit_tokens = tokens.values() if zero_trip else g.tokens_out
        tokens = {t.id: t if t.phase == "readonly_snap" else
                  replace(t, version=versions.get((t.alias_key, t.phase), t.version))
                  for t in exit_tokens}
        return tuple(values[key] for key in g.outputs), tokens

    try:
        outputs, tokens = execute(graph, inputs, {})
    except CoreTrapError:
        if trap_mode == "raise":
            raise
        # A failed transaction publishes neither speculative tensors nor token advances.
        return InterpResult((), snapshot, fault, graph.tokens_in, tuple(trace))
    finally:
        del execute
    live_journals = {t.alias_key for t in tokens.values() if t.phase == "staged_journal"}
    require(live_journals.issuperset(staged_aliases.values()), "staged buffer without a live token")
    return InterpResult(outputs, committed, fault, tuple(tokens.values()), tuple(trace), staged)
