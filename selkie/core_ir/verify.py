"""Static proof obligations for tensor SSA, state ownership, and structured regions."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from selkie.contracts import OrderPolicy, VerificationError, require
from .ir import (
    CoreGraph, CoreNode, CoreOp, CoreTensor, EffectToken, Guard, SyncMemAnnotation,
    SyncScope, TrapCode, Uniformity, _check_params, _graph_digest_impl, can_reorder_across,
    _FAULT_CODES, _parameter_value, is_rounding_fence, param_dict,
)
from .sym import (
    SymAssumptions, SymExpr, prove_divisible, prove_equal, prove_in_bounds, prove_nonnegative,
    prove_reshape_volume, sym_add, sym_bounds, sym_mul, sym_sub,
)


@dataclass(frozen=True, slots=True)
class VerificationReport:
    ok: bool
    digest: str
    node_count: int
    template_node_count: int
    boundary_count: int
    guards_checked: int
    guards_required: tuple[Guard, ...]
    live_tokens_out: tuple[EffectToken, ...]
    warnings: tuple[str, ...]


def _valid_id(x):
    return type(x) is int and x >= 0


def _annotation(item):
    require(isinstance(item.uniformity, Uniformity), "invalid uniformity")
    sync = item.sync_mem
    if sync is not None:
        require(isinstance(sync, SyncMemAnnotation) and isinstance(sync.uniformity, Uniformity)
                and isinstance(sync.scope, SyncScope) and type(sync.mem_space) is str
                and sync.mem_space and type(sync.alias_group) is str
                and type(sync.fence_before) is type(sync.fence_after) is bool
                and sync.wipe_policy in ("none", "round_wipe", "episode_wipe"),
                "invalid sync/memory annotation")


def _axis(axis, rank):
    require(type(axis) is int and -rank <= axis < rank, "invalid axis")
    return axis % rank


def _axes(axes, rank):
    if type(axes) is int:
        axes = (axes,)
    result = tuple(_axis(a, rank) for a in axes)
    require(len(set(result)) == len(result), "repeated axis")
    return result


def _shape(a, b, assumptions):
    require(len(a) == len(b) and all(prove_equal(x, y, assumptions) for x, y in zip(a, b)),
            f"shape mismatch {a} vs {b}")


def _types(actual, expected, assumptions):
    require(len(actual) == len(expected), "tensor count mismatch")
    for tensor, (dtype, shape) in zip(actual, expected):
        require(tensor.dtype == dtype, "dtype mismatch")
        _shape(tensor.shape, shape, assumptions)


def _signature(graph, ids):
    values = {v.id: v for v in graph.values}
    return tuple((values[i].dtype, values[i].shape) for i in ids)


def _contraction(p, inputs, out, assumptions):
    if "equation" in p:
        equation = p["equation"].replace(" ", "")
        sources, arrow, result = equation.partition("->")
        terms = sources.split(",")
        require(len(terms) == len(inputs), "contraction operand count")
        dims, counts, batch = {}, {}, ()
        for term, tensor in zip(terms, inputs):
            shape = tensor.shape
            labels = term.replace("...", "")
            require(all(c.isascii() and c.isalpha() for c in labels), "invalid einsum label")
            if "..." in term:
                start = term.index("...")
                end = start + len(shape) - len(labels)
                require(end >= start, "einsum rank")
                extra = shape[start:end]
                batch = _broadcast_shape(batch, extra, assumptions)
                shape = shape[:start] + shape[end:]
            require(len(labels) == len(shape), "einsum rank mismatch")
            for label, extent in zip(labels, shape):
                require(prove_equal(dims.setdefault(label, extent), extent, assumptions),
                        f"contraction extent mismatch for {label}")
                counts[label] = counts.get(label, 0) + 1
        if not arrow:
            result = "..." + "".join(sorted(k for k, n in counts.items() if n == 1))
        labels = result.replace("...", "")
        require(len(set(labels)) == len(labels) and set(labels) <= dims.keys(), "einsum result")
        expected = tuple(dims[k] for k in labels)
        if "..." in result:
            at = result.index("...")
            expected = expected[:at] + batch + expected[at:]
        _shape(out, expected, assumptions)
        return
    require(len(inputs) == 2, "expected two contraction operands")
    a, b = (x.shape for x in inputs)
    if "lhs_axes" in p or "rhs_axes" in p:
        left, right = _axes(p["lhs_axes"], len(a)), _axes(p["rhs_axes"], len(b))
        _shape(tuple(a[i] for i in left), tuple(b[i] for i in right), assumptions)
        expected = (tuple(x for i, x in enumerate(a) if i not in left)
                    + tuple(x for i, x in enumerate(b) if i not in right))
    else:
        require(a and b and prove_equal(a[-1], b[-2 if len(b) > 1 else -1], assumptions),
                "matmul contraction extent mismatch")
        expected = _broadcast_shape(a[:-2], b[:-2], assumptions) + a[-2:-1]
        if len(b) > 1:
            expected += b[-1:]
    _shape(out, expected, assumptions)


def _broadcast_shape(a, b, assumptions):
    rank = max(len(a), len(b))
    result = []
    for x, y in zip((1,) * (rank - len(a)) + a, (1,) * (rank - len(b)) + b):
        if prove_equal(x, 1, assumptions):
            result.append(y)
        else:
            require(prove_equal(y, 1, assumptions) or prove_equal(x, y, assumptions),
                    "broadcast extent mismatch")
            result.append(x)
    return tuple(result)


def _view_perm(p):
    kind = p.get("kind", p.get("op", p.get("mode", "reshape")))
    return p.get("perm", p.get("permutation", p.get("axes") if kind == "permute" else None))


_UNARY = frozenset(("neg", "abs", "exp", "log", "sqrt", "rsqrt", "silu", "gelu",
                    "sigmoid", "tanh", "relu", "softcap", "not", "identity", "square",
                    "sin", "cos", "clamp", "bit_not"))
_BINARY = frozenset(("add", "sub", "mul", "div", "max", "min", "eq", "ne", "lt", "le",
                     "gt", "ge", "and", "or", "tropical_add", "mod", "rem", "floordiv", "truncdiv",
                     "bit_xor", "xor", "bit_and", "bit_or", "shl", "shr", "pow"))


_INDEX_DTYPES = {prefix + str(bits): name + str(bits)
                 for name in ("int", "uint") for prefix in (name, name[0])
                 for bits in (8, 16, 32, 64)}
_INTEGER_TYPES = frozenset(_INDEX_DTYPES)
_BITWISE = frozenset(("bit_xor", "xor", "bit_and", "bit_or", "bit_not"))
_SHIFTS = frozenset(("shl", "shr"))
_DTYPE_NAMES = {**_INDEX_DTYPES, "bfloat16": "bf16", "e4m3fn": "fp8_e4m3fn",
                **{prefix + str(n): f"float{n}" for prefix in ("f", "fp") for n in (16, 32, 64)}}


def _literal_shape(value, limits):
    if type(value) is tuple:
        if not value:
            return (0,)
        child = _literal_shape(value[0], limits)
        require(all(_literal_shape(x, limits) == child for x in value[1:]), "ragged constant")
        return (len(value), *child)
    require(type(value) in (int, float, bool), "invalid constant literal")
    if limits is not None:
        require(limits.min <= value <= limits.max, "constant outside integer range")
    return ()


def _group_axis(p):
    return p.get("group_axis", p.get("contract_axis", p.get("contraction_axis", p.get("axis", -1))))


def _check_shapes(op, p, inputs, outputs, assumptions):
    src = inputs[0].shape if inputs else ()
    dst = outputs[0].shape if outputs else ()
    key = "dtype" if op is CoreOp.Cast else "out_dtype"
    if key in p and op in (CoreOp.SemiringMap, CoreOp.IndexedContraction, CoreOp.Reduce, CoreOp.TopK, CoreOp.Cast):
        declared, actual = p[key], outputs[0].dtype
        require(type(declared) is str and _DTYPE_NAMES.get(declared, declared) == _DTYPE_NAMES.get(actual, actual),
                f"{op.name} output dtype mismatch")
    if op in (CoreOp.Const, CoreOp.Iota, CoreOp.View, CoreOp.Broadcast) and "shape" in p:
        _shape(p["shape"], dst, assumptions)
    if op is CoreOp.IndexedContraction:
        _contraction(p, inputs, dst, assumptions)
    elif op is CoreOp.SemiringMap:
        fn = p.get("op", "identity")
        n = len(inputs)
        if fn in _BITWISE or fn in _SHIFTS:
            require(all(t.dtype in _INTEGER_TYPES or (fn in _BITWISE and t.dtype == "bool")
                        for t in inputs), f"{fn} requires integer operands" +
                    (" or bool" if fn in _BITWISE else ""))
            if all(t.dtype == "bool" for t in inputs):
                require(outputs[0].dtype == "bool", "expected boolean bitwise result")
            else:
                require(outputs[0].dtype in _INTEGER_TYPES, "expected integer bitwise or shift result")
        if fn in ("eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not"):
            require(outputs[0].dtype == "bool", "expected boolean predicate result")
        require((n == 1 and fn in _UNARY) or (n == 2 and fn in _BINARY)
                or (fn == "where" and n == 3) or (fn == "affine" and n <= 3)
                or (fn in ("swiglu", "geglu") and n <= 2), "invalid map operation or arity")
        if fn in ("swiglu", "geglu") and n == 1:
            require(src and dst and prove_equal(src[-1], sym_mul(2, dst[-1]), assumptions),
                    "invalid gated map extent")
            _shape(src[:-1], dst[:-1], assumptions)
        elif src != dst or n > 1:
            expected = src
            for operand in inputs[1:]:
                expected = _broadcast_shape(expected, operand.shape, assumptions)
            _shape(expected, dst, assumptions)
    elif op is CoreOp.Reduce:
        fn = p.get("op", "sum")
        if "safe" in p:
            require(fn == "softmax" and type(p["safe"]) is bool, "invalid safe softmax flag")
        require(fn in ("sum", "mean", "max", "min", "prod", "lse", "sum_sq", "max_abs_bits",
                       "argmax_pair", "softmax") and (len(outputs) == 1 or fn == "argmax_pair"),
                "invalid reduction")
        axes = p.get("axes", p.get("axis", -1))
        axes = tuple(range(len(src))) if axes is None else _axes(axes, len(src))
        keep = p.get("keepdims", p.get("keep_dims", False))
        expected = tuple(1 if i in axes else x for i, x in enumerate(src) if keep or i not in axes)
        for out in outputs:
            _shape(src if fn == "softmax" else expected, out.shape, assumptions)
    elif op is CoreOp.AssociativeScan:
        fn = p.get("op", "sum")
        require(fn in ("sum", "prod", "max", "min") and len(inputs) == 1
                or fn == "affine" and len(inputs) in (2, 3), "invalid scan")
        _axis(p.get("axis", 0), len(src))
        expected = _broadcast_shape(src, inputs[1].shape, assumptions) if fn == "affine" else src
        _shape(expected, dst, assumptions)
    elif op is CoreOp.SelectSample:
        mode = p.get("mode", "argmax")
        require(mode in ("argmax", "greedy") or mode in ("categorical", "top_p")
                and _valid_id(p.get("rng_seed")), "invalid sampling mode or missing rng_seed")
        axis = _axis(p.get("axis", -1), len(src))
        _shape(src[:axis] + src[axis+1:], dst, assumptions)
    elif op is CoreOp.View:
        perm = _view_perm(p)
        if perm is not None:
            axes = _axes(perm, len(src))
            require(len(axes) == len(src), "incomplete permutation")
            _shape(tuple(src[i] for i in axes), dst, assumptions)
        else:
            require(prove_reshape_volume(src, dst, assumptions), "reshape volume mismatch")
            kind = p.get("kind", p.get("op", p.get("mode", "reshape")))
            require(kind in ("reshape", "squeeze", "unsqueeze"), "invalid view")
            if kind in ("squeeze", "unsqueeze"):
                larger, smaller = (src, dst) if kind == "squeeze" else (dst, src)
                axes = p.get("axis", p.get("axes"))
                remove = (_axes(axes, len(larger)) if axes is not None else
                          tuple(i for i, x in enumerate(larger) if prove_equal(x, 1, assumptions)))
                require(all(prove_equal(larger[i], 1, assumptions) for i in remove),
                        "expected unit axis")
                _shape(tuple(x for i, x in enumerate(larger) if i not in remove), smaller, assumptions)
    elif op is CoreOp.Broadcast:
        _shape(_broadcast_shape(src, dst, assumptions), dst, assumptions)
    elif op is CoreOp.Pad:
        pads = p["pads"]
        require(len(pads) == len(src) and p.get("mode", "constant") in ("edge", "constant"),
                "invalid padding")
        expected = []
        for x, (left, right) in zip(src, pads):
            require(prove_nonnegative(left, assumptions) and prove_nonnegative(right, assumptions),
                    "negative pad")
            expected.append(sym_add(x, sym_add(left, right)))
        _shape(tuple(expected), dst, assumptions)
    elif op in (CoreOp.Split, CoreOp.Concat):
        whole, parts = (src, outputs) if op is CoreOp.Split else (dst, inputs)
        axis = _axis(p.get("axis", 0), len(whole))
        sizes = []
        total = 0
        for part in parts:
            shape = part.shape
            _shape(shape[:axis] + shape[axis+1:], whole[:axis] + whole[axis+1:], assumptions)
            sizes.append(shape[axis])
            total = sym_add(total, shape[axis])
        require(prove_equal(total, whole[axis], assumptions), "split/concat extent mismatch")
        if "sizes" in p:
            _shape(p["sizes"], sizes, assumptions)
    elif op in (CoreOp.QuantDequant, CoreOp.Cast):
        _shape(src, dst, assumptions)
        if op is CoreOp.QuantDequant:
            require(p.get("codec", "identity") in ("identity", "q4_g64_affine", "q4_g128_sym",
                    "q8_row", "int8_sym", "nvfp4", "fp8_e4m3fn"), "invalid codec")
            group = p.get("group_size", 0)
            require(type(group) is int and group >= 0, "invalid group size")
            if group:
                axis = _group_axis(p)
                require(prove_divisible(src[_axis(axis, len(src))], group, assumptions),
                        "group divisibility unproved")
    elif op is CoreOp.TopK:
        axis = _axis(p.get("axis", -1), len(src))
        k = p["k"]
        require(prove_nonnegative(k, assumptions) and prove_nonnegative(sym_sub(src[axis], k), assumptions),
                "invalid top k")
        for tensor in outputs:
            _shape(src[:axis] + (k,) + src[axis+1:], tensor.shape, assumptions)
    elif op is CoreOp.Iota:
        length = dst[_axis(p.get("axis", 0), len(dst))]
        dtype = outputs[0].dtype
        if dtype in _INDEX_DTYPES:
            require(_INDEX_DTYPES.get(p.get("dtype", dtype)) == _INDEX_DTYPES[dtype],
                    "Iota dtype mismatch")
            # Reject known overflow even outside a ragged consumer. Unknown
            # endpoints require runtime checking and cannot prove safe indexing.
            if (sym_bounds(length, assumptions)[0] or 0) > 0:
                start, step = p.get("start", 0), p.get("step", 1)
                end = sym_add(start, sym_mul(step, sym_sub(length, 1)))
                info = np.iinfo(_INDEX_DTYPES[dtype])
                for endpoint in (start, end):
                    lo, hi = sym_bounds(endpoint, assumptions)
                    require((lo is None or lo <= info.max) and (hi is None or hi >= info.min),
                            "Iota range exceeds dtype")
    elif op is CoreOp.Const:
        require("value" in p, "missing constant value")
        dtype = outputs[0].dtype
        declared = p.get("dtype", dtype)
        require(_DTYPE_NAMES.get(declared, declared) == _DTYPE_NAMES.get(dtype, dtype),
                "constant dtype mismatch")
        literal = _literal_shape(p["value"], np.iinfo(_INDEX_DTYPES[dtype]) if dtype in _INDEX_DTYPES else None)
        if literal and literal != dst and not prove_reshape_volume(literal, dst, assumptions):
            _shape(_broadcast_shape(literal, dst, assumptions), dst, assumptions)


def _bind_guards(g):
    """Bind each guard to the first matching consumer, once, in program order.

    Args are (indices, base[, axis[, mask]]). With an implicit scatter base,
    the updates operand identifies the operation and the result type gives its size.
    """
    pending = [h for h in g.guards if h.kind != "CAPACITY_CEILING"]
    bound = {}
    if not pending:
        return bound
    ready = dict.fromkeys(g.inputs, 0)
    for i, node in enumerate(g.nodes):
        ready.update(dict.fromkeys(node.outputs, i + 1))
        scatter = node.op is CoreOp.RaggedScatter
        if not scatter and node.op is not CoreOp.RaggedGather:
            continue
        base, indices = node.inputs[:2]
        mask = node.inputs[3 if scatter else 2:]
        axis = param_dict(node).get("axis", 0)
        for h in tuple(pending):
            if (h.before_node > i or h.source_op_id != node.meta.source_op_id
                    or h.args[:2] != (indices, base) or (i, h.kind) in bound
                    or (not scatter and h.kind != "INDEX_BOUNDS")
                    or (len(h.args) >= 3 and h.args[2] != axis)
                    or (len(h.args) == 4 and h.args[3:] != mask)):
                continue
            require(all(key in ready and ready[key] <= h.before_node for key in (indices, base, *mask)),
                    f"node {i} source_op_id={h.source_op_id!r} {h.kind} guard reads undefined value")
            bound[i, h.kind] = h
            pending.remove(h)
    return bound


_INDEX_LIMITS: dict[str, tuple[int, int]] = {}


def _representable(dtype, x, assumptions):
    bounds = _INDEX_LIMITS.get(dtype)
    if bounds is None:
        info = np.iinfo(_INDEX_DTYPES[dtype])
        bounds = (int(info.min), int(info.max))
        _INDEX_LIMITS[dtype] = bounds
    if type(x) is int and not assumptions:
        return bounds[0] <= x <= bounds[1]
    lo, hi = sym_bounds(x, assumptions)
    return lo is not None and hi is not None and bounds[0] <= lo <= hi <= bounds[1]


def _guard_obligations(node, p, inputs, outputs, producers, assumptions):
    """Ragged operands are (target, indices[, updates][, mask])."""
    scatter = node.op is CoreOp.RaggedScatter
    target, index = inputs[:2]
    if scatter and len(inputs) == 2:
        target = outputs[0]
    axis = _axis(p.get("axis", 0), len(target.shape))
    extent = target.shape[axis]
    indexed = target.shape[:axis] + index.shape + target.shape[axis+1:]
    if scatter:
        _shape(target.shape, outputs[0].shape, assumptions)
        _shape(indexed, (inputs[2] if len(inputs) > 2 else inputs[0]).shape, assumptions)
    else:
        _shape(indexed, outputs[0].shape, assumptions)
    require(index.dtype in _INDEX_DTYPES, "expected integer indices")
    mask_pos = 3 if scatter else 2
    args = (index.id, inputs[0].id)
    if len(inputs) > mask_pos:
        mask = inputs[mask_pos]
        require(mask.dtype == "bool" and "mask" not in p, "expected one boolean mask")
        mask_shape = mask.shape
        args += (p.get("axis", 0), mask.id)
    else:
        literal = np.asarray(p.get("mask", True))
        require(literal.dtype == np.bool_, "expected boolean mask")
        mask_shape = literal.shape
    _shape(_broadcast_shape(mask_shape, index.shape, assumptions), index.shape, assumptions)
    bounds = False
    injective = False
    producer = producers.get(index.id)
    if producer and producer.op is CoreOp.Iota:
        params = param_dict(producer)
        start, step = params.get("start", 0), params.get("step", 1)
        index_axis = _axis(params.get("axis", 0), len(index.shape))
        length = index.shape[index_axis]
        end = sym_add(start, sym_mul(step, sym_sub(length, 1)))
        fits = all(_representable(index.dtype, x, assumptions) for x in (start, end))
        bounds = length == 0 or fits and (
            start == 0 and step == 1 and prove_equal(length, extent, assumptions)
            or prove_in_bounds(start, extent, assumptions) and prove_in_bounds(end, extent, assumptions))
        injective = bounds and type(step) is int and step != 0 and all(
            i == index_axis or d == 1 for i, d in enumerate(index.shape))
    elif producer and producer.op is CoreOp.Const:
        params = param_dict(producer)
        literal = params["value"]
        entries = literal if isinstance(literal, tuple) else (literal,)
        if all(type(x) is int for x in entries):
            bounds = (params.get("dtype", index.dtype) == index.dtype
                      and all(_representable(index.dtype, x, assumptions)
                              and prove_in_bounds(x, extent, assumptions) for x in entries))
            injective = bounds and len(set(entries)) == len(entries) and prove_reshape_volume(
                index.shape, (len(entries),), assumptions)
    if not bounds:
        yield "INDEX_BOUNDS", args
    policy = p.get("collision_policy", "injective")
    if scatter:
        require(policy in ("injective", "accumulate_ordered", "last_wins"), "invalid collision policy")
        if policy == "injective" and not injective:
            yield "SCATTER_INJECTIVE", args


def _token_map(tokens):
    live = {}
    aliases = set()
    for t in tokens:
        require(isinstance(t, EffectToken) and _valid_id(t.id) and t.id not in live,
                "duplicate or invalid token id")
        key = (t.alias_key, t.phase)
        require(t.phase == "readonly_snap" or key not in aliases, "duplicate linear ownership")
        aliases.add(key)
        live[t.id] = t
    return live


def _flow(tokens):
    return {(t.alias_key, t.phase): t.version for t in tokens}


def _same_token(a, b):
    return (a.id, a.alias_key, a.phase, a.version) == (b.id, b.alias_key, b.phase, b.version)


def _join_tokens(regions, live, seen, exits):
    """Only a changed owner needs a fresh parent definition at the join."""
    changed = set()
    for region in regions:
        entries = _token_map(region.tokens_in)
        for token in region.tokens_out:
            if token.id not in entries or not _same_token(token, entries[token.id]):
                changed.add((token.alias_key, token.phase))
    explicit = [r for r in regions if r.tokens_in or r.tokens_out]
    if not explicit:
        return live
    joined = []
    for token in explicit[-1].tokens_out:
        key = token.alias_key, token.phase
        if key not in changed:
            token = next(t for t in live.values() if (t.alias_key, t.phase) == key
                         and t.version == token.version)
        else:
            token = next((t for t in exits.values() if t.id not in seen
                          and (t.alias_key, t.phase) == key and t.version == token.version), token)
            require(token.id not in seen, "region join reuses parent token id")
            seen.add(token.id)
        joined.append(token)
    return _token_map(joined)


def _writable(slot):
    return slot.writable and slot.lifetime != "prefix_immutable"


def _effects(node, live, seen, slots, writes, readers):
    require(node.effects, "missing state effect")
    effects = node.effects
    if (len(effects) == 2 and effects[0].slot == effects[1].slot
            and any(e.commit_rule == "commit_journal" for e in effects)):
        # The staged input may be explicit, or inferred from the unique live alias.
        first, second = effects
        if first.phase == "staged_journal":
            first, second = second, first
        staged = live.get(second.token_in)
        require(first.commit_rule == "commit_journal" and first.phase == "committed"
                and second.phase == "staged_journal" and first.slot == second.slot
                and second.commit_rule in ("in_place", "commit_journal")
                and first.alias_key == second.alias_key and second.token_out is None
                and staged is not None and staged.phase == second.phase
                and staged.alias_key == second.alias_key and staged.version == second.version,
                "invalid explicit journal inputs")
        effects = (first,)
    elif node.op in (CoreOp.StateRead, CoreOp.StateWrite):
        require(len(effects) == 1, "expected one state effect")
    for effect in effects:
        slot = slots.get(effect.slot)
        require(slot is not None and slot.alias_key == effect.alias_key, "unknown slot or alias mismatch")
        write = effect.slot in writes
        require(not write or _writable(slot), "write to immutable state slot")
        require(_valid_id(effect.token_in) and effect.token_in in live, "missing or reused token")
        current = live[effect.token_in]
        require(current.alias_key == effect.alias_key and current.phase == effect.phase,
                "token alias or phase mismatch")
        rule = effect.commit_rule
        require(_valid_id(effect.version), "invalid effect version")
        if not write:
            require(not effect.joined_readers and rule not in ("commit_journal", "rollback_journal"),
                    "invalid read effect")
        if current.phase == "readonly_snap":
            require(not write and effect.version == current.version and
                    effect.token_out in (None, current.id), "invalid readonly_snap write or redefinition")
            continue
        if not write and effect.token_out is None:
            # Deferred reads borrow the owner until a write joins all read result IDs.
            require(node.op is CoreOp.StateRead and current.version == effect.version,
                    "invalid deferred read")
            readers.setdefault(current.id, set()).add(node.outputs[0])
            continue
        pending = readers.pop(current.id, set())
        require(len(effect.joined_readers) == len(pending) and set(effect.joined_readers) == pending,
                "unjoined or unknown readers")
        del live[current.id]
        version = current.version + int(write)
        if write:
            require(rule in ("in_place", "ring_wrap", "append", "staged_journal",
                             "commit_journal", "rollback_journal"), "unknown commit rule")
            if rule in ("staged_journal", "rollback_journal"):
                require(current.phase == "staged_journal", "expected staged_journal token")
            if rule == "rollback_journal":
                require(effect.token_out is None and effect.version == current.version,
                        "rollback must drop staged token")
                continue
            if rule == "commit_journal":
                other = next((t for t in live.values() if t.alias_key == current.alias_key
                              and t.phase != current.phase and t.phase != "readonly_snap"), None)
                require(other is not None, "commit requires committed and staged_journal tokens")
                require(other.id not in readers, "commit has unjoined readers")
                del live[other.id]
                if other.phase == "committed":
                    current = other
                version = current.version + 1
            if rule == "ring_wrap":
                require(slot.ring_cap is not None, "missing ring capacity")
        require(effect.version in (current.version, version), "effect version discontinuity")
        require(_valid_id(effect.token_out) and effect.token_out not in seen,
                "missing or reused token output")
        seen.add(effect.token_out)
        live[effect.token_out] = replace(current, id=effect.token_out, version=version)


def _boundary_name(p):
    return p.get("name", p.get("abi", p.get("abi_name", p.get("boundary"))))


def _boundary(node, p, inputs, outputs, abis, assumptions, pure):
    abi = abis.get(_boundary_name(p))
    require(abi is not None, "missing boundary ABI")
    require(abi.has_fp64_ref is True and (abi.has_vjp is True or abi.detached is True)
            and abi.fault_slot_bound is True and isinstance(abi.order_policy, OrderPolicy),
            "boundary ABI obligations incomplete")
    require(not pure or not abi.writes, "while test must be effect-pure")
    _types(inputs, abi.input_types, assumptions)
    _types(outputs, abi.output_types, assumptions)
    require(set(abi.reads + abi.writes) == {e.slot for e in node.effects},
            "boundary effects disagree with ABI")
    return set(abi.writes)


def _arity(node):
    op = node.op
    ni, no = len(node.inputs), len(node.outputs)
    control = op in (CoreOp.StructuredWhile, CoreOp.StructuredCond)
    require(len(node.regions) == (2 if control else 0), "unexpected region count")
    if control or op in (CoreOp.BoundaryContractOp, CoreOp.StateRead, CoreOp.StateWrite):
        return
    require(no == 1 and op is not CoreOp.TopK or op is CoreOp.TopK and no == 2 or op is CoreOp.Split and no > 0
            or op is CoreOp.Reduce and no in (2, 3), "invalid output count")
    if op in (CoreOp.Const, CoreOp.Iota):
        require(ni == 0, "unexpected operands")
    elif op in (CoreOp.RaggedGather, CoreOp.RaggedScatter):
        require(2 <= ni <= (4 if op is CoreOp.RaggedScatter else 3), "invalid ragged operands")
    elif op in (CoreOp.View, CoreOp.Cast, CoreOp.Reduce, CoreOp.TopK, CoreOp.Pad,
                CoreOp.Broadcast, CoreOp.Split):
        require(ni == 1, "expected one operand")
    else:
        require(ni > 0, "missing operands")


def verify_graph(graph: CoreGraph, *, assumptions: SymAssumptions | None = None,
                 allow_boundary: bool = False, require_guards: bool = True,
                 verify_templates: bool = True, check_order_fences: bool = True) -> VerificationReport:
    missing = []
    boundaries = guards = template_nodes = 0
    checked = {}
    graph_cache = {}

    def visit(g, inherited_slots, pure=False):
        nonlocal boundaries, guards, template_nodes
        values = {}
        for v in g.values:
            require(isinstance(v, CoreTensor) and _valid_id(v.id) and v.id not in values,
                    "duplicate or invalid tensor id")
            require(type(v.dtype) is str and v.dtype and type(v.shape) is tuple, "invalid tensor type")
            _annotation(v)
            for extent in v.shape:
                require(extent >= 0 if type(extent) is int else prove_nonnegative(extent, assumptions),
                        f"tensor {v.id} extent not proved nonnegative")
            values[v.id] = v
        slots = dict(inherited_slots)
        require(len({s.name for s in g.state_slots}) == len(g.state_slots), "duplicate state slot")
        for slot in g.state_slots:
            require(slot.name and type(slot.writable) is bool and
                    all(prove_nonnegative(x, assumptions) for x in slot.shape), "invalid state slot")
            if slot.ring_cap is not None:
                require(slot.shape and (sym_bounds(slot.ring_cap, assumptions)[0] or 0) > 0 and
                        prove_nonnegative(sym_sub(slot.shape[0], slot.ring_cap), assumptions),
                        "invalid ring capacity")
            if slot.name in slots:
                require(slot == slots[slot.name], "region overrides state slot")
            slots[slot.name] = slot
        abis = {abi.name: abi for abi in g.boundary_abis}
        require(len(abis) == len(g.boundary_abis), "duplicate boundary ABI")
        require(type(g.inputs) is tuple and type(g.outputs) is tuple
                and type(g.values) is tuple and type(g.nodes) is tuple
                and type(g.guards) is tuple and type(g.tokens_in) is tuple
                and type(g.tokens_out) is tuple and type(g.state_slots) is tuple
                and type(g.boundary_abis) is tuple, "graph collections must be immutable tuples")
        defined = set(g.inputs)
        require(len(defined) == len(g.inputs) and defined <= values.keys()
                and all(map(_valid_id, g.inputs)), "invalid graph inputs")
        live = _token_map(g.tokens_in)
        readers = {}
        seen = set(live)
        exits = _token_map(g.tokens_out)
        producers = {}
        guards += len(g.guards)
        for guard in g.guards:
            require(_valid_id(guard.before_node) and guard.before_node <= len(g.nodes),
                    "invalid guard position")
            require(guard.kind in ("INDEX_BOUNDS", "SCATTER_INJECTIVE", "CAPACITY_CEILING")
                    and type(guard.args) is tuple and len(guard.args) >= 2, "invalid guard")
            require(type(guard.trap_code) in (int, TrapCode) and int(guard.trap_code) in _FAULT_CODES
                    and TrapCode(guard.trap_code) is TrapCode[guard.kind], "invalid guard trap code")
            if guard.kind == "CAPACITY_CEILING":
                require(len(guard.args) == 2 and all(type(x) is int or isinstance(x, SymExpr)
                                                    for x in guard.args), "invalid capacity guard")
            else:
                require(len(guard.args) <= 4 and all(_valid_id(key) for key in guard.args[:2])
                        and (len(guard.args) < 3 or type(guard.args[2]) is int)
                        and (len(guard.args) < 4 or _valid_id(guard.args[3])), "invalid guard IDs")
        bound = _bind_guards(g)
        for i, node in enumerate(g.nodes):
            try:
                op = node.op
                require(type(op) is CoreOp, "unknown CoreOp")
                _check_params(node.params)
                require(_parameter_value(node.params), "invalid record in node params")
                _annotation(node.meta)
                require(isinstance(node.meta.order_policy, OrderPolicy), "invalid order policy")
                if check_order_fences:
                    require(type(node.meta.rounding_fence) is bool, "invalid rounding fence")
                for k in node.inputs:
                    require(type(k) is int and k >= 0 and k in defined, "SSA use before definition")
                for k in node.outputs:
                    require(_valid_id(k) and k in values and k not in defined, "invalid or duplicate SSA definition")
                    defined.add(k)
                    producers[k] = node
                p = param_dict(node)
                if check_order_fences and op is CoreOp.Cast:
                    require(type(p.get("rounding_fence", False)) is bool, "invalid cast rounding fence")
                inputs = tuple(values[k] for k in node.inputs)
                outputs = tuple(values[k] for k in node.outputs)
                _arity(node)
                _check_shapes(op, p, inputs, outputs, assumptions)
                if op in (CoreOp.RaggedGather, CoreOp.RaggedScatter):
                    for kind, args in _guard_obligations(node, p, inputs, outputs, producers, assumptions):
                        source = node.meta.source_op_id
                        if (i, kind) in bound:
                            continue
                        require(not require_guards, f"missing dominating {kind} guard for {args}")
                        missing.append(Guard(kind, args, i, source, TrapCode[kind]))
                if op is CoreOp.BoundaryContractOp:
                    require(allow_boundary, "BoundaryContractOp disabled")
                    boundaries += 1
                    writes = _boundary(node, p, inputs, outputs, abis, assumptions, pure)
                    if node.effects:
                        _effects(node, live, seen, slots, writes, readers)
                elif op in (CoreOp.StateRead, CoreOp.StateWrite):
                    write = op is CoreOp.StateWrite
                    require(not pure or not write, "while test must be effect-pure")
                    require(write or len(outputs) == 1, "StateRead requires one result")
                    writes = {e.slot for e in node.effects} if write else set()
                    _effects(node, live, seen, slots, writes, readers)
                    effect = next((e for e in node.effects if e.phase == "committed"), node.effects[0])
                    require(p.get("slot", effect.slot) == effect.slot, "state slot mismatch")
                    require(p.get("commit_rule", effect.commit_rule) == effect.commit_rule,
                            "state commit rule mismatch")
                    if write:
                        journal = effect.commit_rule in ("commit_journal", "rollback_journal")
                        require(len(inputs) <= 2 and (inputs or journal), "missing state write value")
                        require(len(outputs) <= 1 and not (journal and outputs), "invalid write result")
                    else:
                        require(len(inputs) <= 1, "unexpected read inputs")
                    if len(inputs) > int(write):
                        position = inputs[int(write)]
                        require(position.shape == () and position.dtype in _INTEGER_TYPES,
                                "state position must be a scalar integer")
                else:
                    require(not node.effects, "unexpected effects")
                if op in (CoreOp.StructuredCond, CoreOp.StructuredWhile):
                    require(not readers, "unjoined readers entering region")
                    first, second = node.regions
                    loop = op is CoreOp.StructuredWhile
                    carried = inputs if loop else inputs[1:]
                    if not loop:
                        require(inputs and inputs[0].dtype == "bool" and inputs[0].shape == (),
                                "expected scalar bool predicate")
                    incoming = _flow(live.values())
                    # Pure regions can leave unrelated ownership implicit.
                    def region_flow(region, tokens):
                        if not region.tokens_in and not region.tokens_out:
                            return incoming
                        return _flow(tokens)

                    for region in (first, second):
                        _types(carried, _signature(region, region.inputs), assumptions)
                        require(region_flow(region, region.tokens_in) == incoming, "region token entry mismatch")
                        visit(region, slots, pure or (loop and region is first))
                    _types(outputs, _signature(second, second.outputs), assumptions)
                    outgoing = region_flow(second, second.tokens_out)
                    if loop:
                        require(_signature(first, first.outputs) == (("bool", ()),),
                                "while test must return scalar bool")
                        _types(inputs, _signature(second, second.outputs), assumptions)
                        require(region_flow(first, first.tokens_out) == incoming, "while test changes tokens")
                        require(incoming.keys() == outgoing.keys() and
                                all(outgoing[k] >= v for k, v in incoming.items()),
                                "while carry token mismatch")
                    else:
                        _types(outputs, _signature(first, first.outputs), assumptions)
                        require(region_flow(first, first.tokens_out) == outgoing, "conditional token exit mismatch")
                    live = _join_tokens((second,) if loop else node.regions, live, seen, exits)
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                raise VerificationError(f"node {i} source_op_id={node.meta.source_op_id!r} {exc}") from exc
        require(len(bound) == sum(h.kind != "CAPACITY_CEILING" for h in g.guards),
                "ragged guard has no matching consumer")
        require(not readers, "unjoined readers at exit")
        require(all(_valid_id(k) and k in defined for k in g.outputs), "undefined graph output")
        for key, token in live.items():
            require(token.phase == "readonly_snap" or key in exits and _same_token(token, exits[key]),
                    f"leaked token or version mismatch {key}")
        for key, token in exits.items():
            require(key in live and _same_token(token, live[key]), f"unexpected output token {key}")
        table = g.visit_templates
        if table is not None:
            if verify_templates:
                templates(table, slots, pure)
            elif not allow_boundary:
                for template in table.templates:
                    _reject_boundaries(template.body)

    def templates(table, slots, pure):
        nonlocal template_nodes
        require(_valid_id(table.visit_count) and table.visit_count == len(table.instances),
                "visit count mismatch")
        specs = {}
        for t in table.templates:
            require(_valid_id(t.template_id) and t.template_id not in specs
                    and isinstance(t.uniformity, Uniformity), "invalid visit template")
            key = (id(t.body), pure)
            if key not in checked:
                visit(t.body, {}, pure)
                checked[key] = _graph_digest_impl(t.body, graph_cache).hex()
                template_nodes += len(t.body.nodes)
            require(t.digest == checked[key], "template digest mismatch")
            for names in (t.param_slots, t.state_slot_params):
                require(len(set(names)) == len(names) and all(type(n) is str and n for n in names),
                        "invalid template slots")
            for aliases, tokens in ((t.in_token_aliases, t.body.tokens_in),
                                    (t.out_token_aliases, t.body.tokens_out)):
                require(not aliases or aliases == tuple(tok.alias_key for tok in tokens),
                        "template token aliases mismatch")
            formal = {s.name: s for s in t.body.state_slots}
            names = set(t.state_slot_params)
            require(names <= formal.keys(), "unknown formal state slot")
            fixed = ({s.alias_key for s in formal.values() if s.name not in names}
                     | ({tok.alias_key for tok in t.body.tokens_in + t.body.tokens_out}
                        - {formal[name].alias_key for name in names}))
            specs[t.template_id] = (set(t.param_slots), names, formal, fixed)
        visits = set()
        for instance in table.instances:
            require(_valid_id(instance.visit_id) and instance.visit_id not in visits
                    and _valid_id(instance.template_id) and instance.template_id in specs,
                    "invalid visit or missing template")
            visits.add(instance.visit_id)
            params, names, formal, fixed = specs[instance.template_id]
            for bindings, expected in ((instance.bindings, params), (instance.slot_bindings, names)):
                require(len(bindings) == len(expected) and dict(bindings).keys() == expected,
                        "template binding mismatch")
            aliases = set(fixed)
            for name, actual in instance.slot_bindings:
                require(actual in slots, "unknown bound state slot")
                slot = slots[actual]
                desc = formal.get(name)
                require(desc is not None and (not _writable(desc) or _writable(slot)),
                        "invalid or immutable bound state slot")
                require(slot.alias_key not in aliases, "template alias collision")
                aliases.add(slot.alias_key)
                require(desc.alias_group == slot.alias_group and desc.lifetime == slot.lifetime,
                        "template alias group or lifetime mismatch")
                require((desc.ring_cap is None and slot.ring_cap is None) or
                        (desc.ring_cap is not None and slot.ring_cap is not None
                         and prove_equal(desc.ring_cap, slot.ring_cap, assumptions)),
                        "template ring capacity mismatch")
                _types((slot,), ((desc.dtype, desc.shape),), assumptions)

    try:
        visit(graph, {})
        return VerificationReport(True, _graph_digest_impl(graph, graph_cache).hex(), len(graph.nodes), template_nodes,
                                  boundaries, guards, tuple(missing), graph.tokens_out, ())
    except VerificationError:
        raise
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise VerificationError(f"invalid graph {exc}") from exc
    finally:
        # The region and template visitors are mutually recursive.
        del visit, templates


def _reject_boundaries(graph):
    for node in graph.nodes:
        require(node.op is not CoreOp.BoundaryContractOp, "BoundaryContractOp disabled")
        for region in node.regions:
            _reject_boundaries(region)
    if graph.visit_templates:
        for template in graph.visit_templates.templates:
            _reject_boundaries(template.body)


def verify_no_reorder(original: CoreGraph, transformed: CoreGraph, *,
                      allow_algebraic: bool = False) -> None:
    strength = {OrderPolicy.EXACT: 2, OrderPolicy.ORDERED: 1, OrderPolicy.BOUNDED: 0}

    def identity(n):
        # Source labels are diagnostic and can change during rewriting.
        return n.op, n.outputs, n.effects

    def precision(g, n):
        return (n.inputs, n.params, _signature(g, n.outputs), n.meta.tree_spec)

    def fence_order(g):
        return tuple((identity(n), precision(g, n)) for n in g.nodes if is_rounding_fence(n))

    require(fence_order(original) == fence_order(transformed), "changed or lost rounding fence")

    remaining = list(enumerate(transformed.nodes))
    for i, old in enumerate(original.nodes):
        found = next(((j, n) for j, n in remaining if identity(n) == identity(old)), None)
        if found is None:
            require(not old.regions and not is_rounding_fence(old) and
                    (allow_algebraic or old.meta.order_policy is OrderPolicy.BOUNDED),
                    f"node {i} dropped ordered operation")
            continue
        j, new = found
        require(strength[new.meta.order_policy] >= strength[old.meta.order_policy],
                f"node {i} weakened order policy")
        require(is_rounding_fence(old) == is_rounding_fence(new)
                and all(not is_rounding_fence(old) and not is_rounding_fence(other)
                        for k, other in remaining if k < j), f"node {i} crossed rounding fence")
        if not allow_algebraic:
            require(all(can_reorder_across(old, other) for k, other in remaining if k < j),
                    f"node {i} reordered across fence")
            if is_rounding_fence(old) or old.meta.order_policy is not OrderPolicy.BOUNDED:
                require(not is_rounding_fence(old) or is_rounding_fence(new), f"node {i} lost fence")
                require((old.inputs, old.params, old.meta.tree_spec) ==
                        (new.inputs, new.params, new.meta.tree_spec), f"node {i} reassociated or changed fence")
        remaining.remove(found)
        require(len(old.regions) == len(new.regions), "region mismatch")
        for a, b in zip(old.regions, new.regions):
            verify_no_reorder(a, b, allow_algebraic=allow_algebraic)
    if original.visit_templates:
        tables = transformed.visit_templates
        require(tables is not None, "lost templates")
        bodies = {t.template_id: t.body for t in tables.templates}
        for t in original.visit_templates.templates:
            require(t.template_id in bodies, "lost template")
            verify_no_reorder(t.body, bodies[t.template_id], allow_algebraic=allow_algebraic)
