"""Emit Pallas kernels with padded matrix transfers and row-local reductions.

Each program owns whole rows. Both passes of a split run in that program.
Stable ranks need a single block spanning the batch. Scatter outputs are
published from disjoint row tiles once the grid has completed.
"""
from math import prod
from textwrap import indent

from .common import PALLAS_TPU_V6E, make_kernel, schedule_program, shape_of, strides


_DTYPE = dict(f32="float32", f16="float16", i32="int32", i8="int8",
              u8="uint8", nvfp4="uint8", mxfp8="uint8", q4_g64="uint8")
_PACKED = ("nvfp4", "q4_g64")

# The generated helpers close over the array module. Branches and loop
# bounds depend only on static shapes, format names and compile-time sizes.
_BASE = """
if pl is None:
    from inspect import signature
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    options = dict(dimension_semantics=('parallel',))
    if 'vmem_limit_bytes' in signature(pltpu.CompilerParams).parameters:
        options['vmem_limit_bytes'] = vmem_limit_bytes
    call_options = dict(interpret=interpret, compiler_params=pltpu.CompilerParams(**options))
else:
    lax = None
    call_options = dict(interpret=True) if interpret else {}
if jnp is None:
    import jax.numpy as jnp
if getattr(jnp, 'bfloat16', jnp.float32) != jnp.float32:
    from jax import ShapeDtypeStruct as empty
    dot_options = dict(precision='highest', preferred_element_type=jnp.float32)
else:
    empty = jnp.empty
    dot_options = {}

def pad(x, rows, cols):
    return jnp.pad(x, ((0, rows - x.shape[0]), (0, cols - x.shape[1])))

def as_float(x):
    return x if x.dtype == jnp.float32 else x.astype(jnp.float32)
"""

_ROPE_MXU = """
def rope_mxu128(x, cos, sin, width):
    # Build the signed permutations in the kernel without captured arrays.
    r = lax.iota(jnp.int32, 128)[:, None]
    c = lax.iota(jnp.int32, 128)[None, :]
    swap = ((r ^ 1) == c).astype(jnp.bfloat16)
    # Lane numbers are nonnegative. A shift avoids signed floor division
    # and its device-specific sign lowering during offline export.
    half = c >> 1
    low = (r == half).astype(jnp.float32)
    high = ((r - 64) == half).astype(jnp.float32)
    sign = jnp.where((c & 1) == 1, 1.0, -1.0)
    repeat = jnp.concatenate((low, high), axis=1).astype(jnp.bfloat16)
    signed = jnp.concatenate((low * sign, high * sign), axis=1).astype(jnp.bfloat16)

    def dm3(a, weights):
        # Each column selects one lane. Carry the two rounding residuals
        # through the same permutation and accumulate in float32.
        a = a.reshape(-1, 128)
        h0 = a.astype(jnp.bfloat16)
        residual = a - h0.astype(jnp.float32)
        h1 = residual.astype(jnp.bfloat16)
        h2 = (residual - h1.astype(jnp.float32)).astype(jnp.bfloat16)

        def dot(t):
            return lax.dot_general(t, weights, (((1,), (0,)), ((), ())),
                                   precision=lax.Precision.DEFAULT,
                                   preferred_element_type=jnp.float32)
        return (dot(h0) + dot(h1) + dot(h2)).reshape(x.shape[:-1] + (width,))

    swapped = dm3(x, swap)
    return x * dm3(cos, repeat) + swapped * dm3(sin, signed)

def rope_prefix(x, cos, sin):
    width = x.shape[-1]
    use_mxu = (width >= 256 and width % 256 == 0 and lax is not None
               and getattr(jnp, 'bfloat16', jnp.float32) != jnp.float32)
    if use_mxu:
        angles = x.shape[:-1] + (width // 2,)
        return rope_mxu128(x, jnp.broadcast_to(cos, angles), jnp.broadcast_to(sin, angles), width)
    # Unit-stride slices for small rotations and array-module execution.
    lanes = x.reshape(x.shape[:-1] + (width // 2, 2))
    even, odd = lanes[..., 0], lanes[..., 1]
    return jnp.stack((even * cos - odd * sin, odd * cos + even * sin), axis=-1).reshape(x.shape)
"""

_BF16 = """
def bf16(x):
    if getattr(jnp, 'bfloat16', jnp.float32) != jnp.float32:
        return x.astype(jnp.bfloat16)
    u = x.astype(jnp.float32).view(jnp.uint32)
    rounded = (u + jnp.uint32(0x7fff) + ((u >> 16) & 1)) & jnp.uint32(0xffff0000)
    return jnp.where(jnp.isnan(x), jnp.uint32(0x7fc00000), rounded).view(jnp.float32)
"""

_SPLIT = """
def fragments(x, count, neutral):
    w = (x.shape[-1] + count - 1) // count
    pads = ((0, 0),) * (x.ndim - 1) + ((0, w * count - x.shape[-1]),)
    return jnp.pad(x, pads, constant_values=neutral).reshape(x.shape[:-1] + (count, w))

def split_2pass(x, count, reduce, neutral):
    partials = reduce(fragments(x, count, neutral), axis=-1)
    return reduce(partials, axis=-1)
"""

_TOPK = """
def select_k(x, ids, k):
    values, winners = [], []
    sentinel = 2147483647
    for _ in range(k):
        best = jnp.max(x, axis=-1, keepdims=True)
        winner = jnp.min(jnp.where(x == best, ids, sentinel), axis=-1, keepdims=True)
        values.append(best)
        winners.append(winner)
        chosen = ids == winner
        x = jnp.where(chosen, -jnp.inf, x)
        ids = jnp.where(chosen, sentinel, ids)
    return jnp.concatenate(values, axis=-1), jnp.concatenate(winners, axis=-1)

def topk(x, k, count):
    ids = jnp.arange(x.shape[-1], dtype=jnp.int32)
    if count == 1:
        return select_k(x, ids, k)
    parts = fragments(x, count, -jnp.inf)
    loc = fragments(ids, count, 2147483647)
    scores, indices = select_k(parts, loc, min(k, parts.shape[-1]))
    shape = x.shape[:-1] + (-1,)
    return select_k(scores.reshape(shape), indices.reshape(shape), k)
"""

_RANK = """
def stable_rank(x, active, spans):
    ids = x.reshape(-1)
    pos = jnp.arange(ids.size, dtype=jnp.int32)
    valid = jnp.broadcast_to(active[:, None], x.shape).reshape(-1)
    precedes = (ids < ids[:, None]) | ((ids == ids[:, None]) & (pos < pos[:, None]))
    def count(mask):
        return jnp.sum((valid & mask).astype(jnp.int32), axis=-1, dtype=jnp.int32).reshape(x.shape)
    if spans:
        return count(precedes), count(ids < ids[:, None]), count(ids == ids[:, None])
    return count(precedes)
"""

_NIBBLES = """
def unpack(x, width):
    pairs = jnp.stack((x & 15, x >> 4), axis=-1)
    return pairs.reshape(x.shape[:-1] + (-1,))[..., :width]

def pack(x):
    pairs = jnp.pad(x, ((0, 0),) * (x.ndim - 1) + ((0, x.shape[-1] % 2),))
    return pairs[..., 0::2] | (pairs[..., 1::2] << 4)
"""

_SCATTER = """
def scatter(rows, slots, capacity):
    # A zero row supplies unoccupied slots. Only active, in-range slots match.
    pos = jnp.arange(rows.shape[0], dtype=jnp.int32) + 1
    match = slots == jnp.arange(capacity, dtype=jnp.int32)[:, None]
    src = jnp.max(jnp.where(match, pos, 0), axis=1)
    return jnp.concatenate((jnp.zeros_like(rows[:1]), rows), axis=0)[src]
"""

_CODEC = """
def mag(q, bits, bias):
    f = q.astype(jnp.float32)
    m = 1 << bits
    normal = (1 + (f % m) / m) * jnp.exp2(jnp.floor(f / m) - bias)
    return jnp.where(f < m, f * (2.0 ** (1 - bias - bits)), normal)

def nearest(x, bits, bias, limit):
    exponent = jnp.maximum(jnp.floor(jnp.log2(jnp.maximum(x, 1e-30))), 1 - bias)
    q = jnp.rint(x * jnp.exp2(bits - exponent)) + (exponent + bias - 1) * (1 << bits)
    return jnp.clip(q, 0, limit).astype(jnp.uint8)

def codec(x, fmt, factor, offset, scales=None, splits=1):
    encoding = scales is None
    if fmt == 'i8':
        if encoding:
            row = jnp.abs(x).reshape(x.shape[0], -1)
            if splits > 1:
                scales = split_2pass(row, splits, jnp.max, 0) / 127
            else:
                scales = jnp.max(row, axis=-1) / 127
        scale = scales.reshape((-1,) + (1,) * (x.ndim - 1))
        if encoding:
            q = jnp.rint(x / jnp.where(scale == 0, 1, scale))
            return jnp.clip(q, -127, 127).astype(jnp.int8), scales
        return x.astype(jnp.float32) * scale

    group = {'q4_g64': 64, 'nvfp4': 16, 'mxfp8': 32}[fmt]
    pads = ((0, 0),) * (x.ndim - 1) + ((0, -x.shape[-1] % group),)
    v = jnp.pad(x, pads).reshape(x.shape[:-1] + (-1, group))
    if fmt == 'q4_g64':
        if encoding:
            shifted = jnp.maximum(v - offset, 0)
            valid = jnp.arange(v.shape[-2] * group).reshape(-1, group) < x.shape[-1]
            shifted = jnp.where(valid, shifted, 0)
            scales = jnp.max(shifted, axis=-1) / 15
            q = jnp.rint(shifted / jnp.where(scales == 0, 1, scales)[..., None])
            result = jnp.clip(q, 0, 15).astype(jnp.uint8)
        else:
            result = v.astype(jnp.float32) * scales[..., None] + offset
    else:
        if encoding:
            peak = jnp.max(jnp.abs(v), axis=-1)
            if fmt == 'nvfp4':
                scales = nearest(peak / (6 * factor), 3, 7, 126)
                # Canonicalize subnormal groups that would lose a scale code
                # on a second encode of the rounded four-bit values.
                tiny = (peak > (0.25 / 512) * factor).astype(jnp.uint8)
                scales = jnp.where(peak <= (10 / 512) * factor, tiny, scales)
            else:
                power = jnp.floor(jnp.log2(jnp.maximum(peak, 2.0 ** -126)))
                scales = jnp.clip(power + 119, 0, 254).astype(jnp.uint8)
        if fmt == 'nvfp4':
            scale = mag(scales, 3, 7) * factor
            bits, bias, limit, sign = 1, 1, 7, 8
        else:
            scale = jnp.exp2(scales.astype(jnp.float32) - 127)
            bits, bias, limit, sign = 3, 7, 126, 128
        if encoding:
            ab = jnp.abs(v) / jnp.where(scale == 0, 1, scale)[..., None]
            result = nearest(ab, bits, bias, limit) | (jnp.signbit(v).astype(jnp.uint8) * sign)
        else:
            ab = mag(v & (sign - 1), bits, bias)
            if fmt == 'mxfp8':
                ab = jnp.where((v & 127) == 127, jnp.nan, ab)
            result = jnp.where((v & sign) != 0, -ab, ab) * scale[..., None]
    result = result.reshape(x.shape[:-1] + (-1,))[..., :x.shape[-1]]
    return (result, scales) if encoding else result
"""


def _round_up(n, step):
    return n + (-n % step)


def _cast(expr, dtype, *, widen=False):
    if dtype == "f32":
        return f"as_float({expr})"
    y = f"bf16({expr})" if dtype == "bf16" else f"({expr}).astype(jnp.{_DTYPE[dtype]})"
    return y + ".astype(jnp.float32)" if widen and dtype in ("f16", "bf16") else y


def _ref(x):
    return "v_" + x if isinstance(x, str) else f"jnp.float32({float(x)!r})"


class _Emitter:
    def __init__(self, schedule):
        self.s = schedule
        self.d = schedule.dims
        self.v = schedule.values
        self.ops = schedule.program.ops
        self.stores = [n for n in self.ops if type(n).__name__ == "Store"]
        self.tile_m, self.tile_k = schedule.target.tile
        self.m = self.d["m"]
        self.rows = schedule.block_m
        self.padded_m = _round_up(self.m, self.rows)
        self.kinds = {getattr(n, "op", "") for n in self.ops}
        self.aligned = (self.m == self.padded_m and not self.kinds & {"gather", "expert_runs"}
                        and not any(getattr(n, "index", "") for n in self.ops))
        self.splits = {st.op_ids[-1]: st.reduction_stage.split_factor
                       for st in schedule.stages if st.kind == "split_partials"}
        self.bounds, self.blocks = {}, {}
        self.setup, self.body, self.finish = [], [], {}
        self.args, self.ins, self.outs, self.shapes = [], [], [], []

    def shape(self, axes):
        return tuple(self.rows if a == "m" else self.d[a] for a in axes)

    def compute(self, key):
        x = _ref(key)
        if isinstance(key, str) and self.v[key].dtype not in ("f32", "f16", "bf16"):
            x += ".astype(jnp.float32)"
        return x

    def align(self, x, axes, buf=None):
        expr = buf or self.compute(x)
        if isinstance(x, str):
            src = x if buf else self.v[x].axes
            if src == axes:
                return expr
            order = tuple(src.index(i) for i in axes if i in src)
            if order != tuple(range(len(src))):
                expr += f".transpose({order})"
            shape = tuple(n if a in src else 1 for a, n in zip(axes, self.shape(axes)))
            expr += f".reshape({shape})"
        return expr

    def layout(self, t, output=False):
        varying = output or t.axes.startswith("m")
        shape = shape_of(t.axes, self.d)
        if t.dtype in _PACKED:
            shape = shape[:-1] + ((shape[-1] + 1) // 2,)
        if varying:
            shape = (self.m,) + shape[1:]
        rows, cols = (shape[0], prod(shape[1:])) if varying or len(shape) > 1 else (1, prod(shape))
        if varying and len(shape) > 1 and cols % self.tile_k:
            self.aligned = False
        block = (self.rows if varying else _round_up(rows, self.tile_m), _round_up(cols, self.tile_k))
        self.bounds[t.name] = rows, cols
        self.blocks[t.name] = block
        return shape, block, cols

    def inputs(self):
        written = {n.tensor.name for n in self.stores}
        for t in self.s.bindings:
            if t.name in written:
                continue
            shape, block, cols = self.layout(t)
            mapped = t.axes.startswith("m")
            m = self.padded_m if mapped else block[0]
            r = self.rows if mapped else self.bounds[t.name][0]
            raw = _cast(f"jnp.asarray(inputs[{t.name!r}])", t.dtype)
            arg = "arg_" + t.name
            self.setup.extend([f"{arg} = {raw}", f"if {arg}.shape != {shape}:",
                               f"    raise ValueError('incorrect shape for {t.name}')"])
            matrix = self.bounds[t.name]
            if shape != matrix:
                self.setup.append(f"{arg} = {arg}.reshape({matrix})")
            if matrix != (m, block[1]):
                if not mapped and matrix == (1, block[1]):
                    self.setup.append(f"{arg} = jnp.broadcast_to({arg}, {block})")
                else:
                    self.setup.append(f"{arg} = pad({arg}, {m}, {block[1]})")
            self.args.append(arg)
            self.ins.append(f"pl.BlockSpec({block}, lambda i: ({'i' if mapped else 0}, 0))")
            logical = (r,) + shape[1:] if mapped else shape
            view = f"{arg}[...]"
            if (r, cols) != block:
                view += f"[:{r}, :{cols}]"
            if mapped:
                view = f"active_rows({view})"
            if logical != (r, cols):
                view += f".reshape({logical})"
            if t.dtype in _PACKED:
                view = f"unpack({view}, {self.d[t.axes[-1]]})"
            if t.dtype in ("f16", "bf16"):
                view += ".astype(jnp.float32)"
            self.body.append(f"buf_{t.name} = {view}")

    def load(self, n, axes):
        t = n.tensor
        x = "buf_" + t.name
        if n.broadcast_from:
            return f"jnp.broadcast_to({self.align(t.axes, axes, x)}, {self.shape(axes)})"
        if n.index:
            x += f"[jnp.clip(jnp.where(valid, {_ref(n.index)}, 0), 0, {self.d[t.axes[0]] - 1})]"
        if not n.strides and not n.offset and axes == ("m" + t.axes[1:] if n.index else t.axes):
            return x
        row = int(t.axes.startswith("m") or bool(n.index))
        sizes = self.shape(axes[row:])
        steps = (n.strides or strides(self.shape(t.axes)))[row:]
        flat = f"{x}.reshape({self.rows}, -1)" if row else f"{x}.reshape(-1)"
        # A static view can expose an m axis with a nonzero row stride.
        # Such a view uses global row numbers even beyond the first tile.
        global_rows = not row and axes.startswith("m")
        if global_rows:
            self.aligned = False
        if not global_rows and steps == strides(sizes):
            idx = f"{n.offset}:{n.offset + prod(sizes)}"
        else:
            terms = [str(n.offset)]
            for i, (size, st) in enumerate(zip(sizes, steps)):
                dims = (1,) * i + (size,) + (1,) * (len(sizes) - i - 1)
                pos = "jnp.maximum(row_ids, 0)" if global_rows and i == 0 else f"jnp.arange({size})"
                terms.append(f"{pos}.reshape({dims}) * {st}")
            idx = " + ".join(terms)
        return f"{flat}[..., {idx}].reshape({self.shape(axes)})"

    def element(self, n, axes):
        op = n.op
        if op == "gather":
            return f"jnp.take_along_axis({_ref(n.args[0])}, {_ref(n.args[1])}, axis=-1)"
        if op == "rope":
            x, cos, sin = n.args
            x = self.compute(x)
            w = n.width

            def angle(key):
                return self.align(key, axes[:-1] + self.v[key].axes[-1]) if isinstance(key, str) else _ref(key)

            prefix = x if w == self.d[axes[-1]] else f"{x}[..., :{w}]"
            rotated = f"rope_prefix({prefix}, {angle(cos)}, {angle(sin)})"
            # Mosaic cannot represent the zero-width tail of a full rotation.
            if w == self.d[axes[-1]]:
                return rotated
            return f"jnp.concatenate(({rotated}, {x}[..., {w}:]), axis=-1)"
        args = [self.align(k, axes) for k in n.args]
        x = args[0]
        if op == "cast":
            return x
        if op in ("fma", "affine"):
            return f"{x} * {args[1]} + {args[2]}"
        if op == "sigmoid":
            return f"1.0 / (1.0 + jnp.exp(-{x}))"
        if op == "silu":
            return f"{x} * lax.logistic({x}) if lax is not None else {x} / (1.0 + jnp.exp(-{x}))"
        if op == "rsqrt":
            return f"lax.rsqrt({x}) if lax is not None else 1.0 / jnp.sqrt({x})"
        if op == "gelu":
            return f"0.5 * {x} * (1 + jnp.tanh(0.79788456 * ({x} + 0.044715 * {x} ** 3)))"
        fn = dict(sub="subtract", div="divide", mul="multiply", neg="negative", scale="multiply",
                  max="maximum", min="minimum", bias_add="add", select="where",
                  cmp="greater").get(op, op)
        return f"jnp.{fn}({', '.join(args)})"

    def reduction(self, n, axes, count):
        src = self.v[n.src].axes
        index = src.index(n.axis)
        op, x = n.op, _ref(n.src)
        if op == "expert_runs":
            return f"stable_rank({x}, valid, {bool(n.run_start)})"
        x = self.compute(n.src)
        if op == "prefix_scan":
            if count > 1:
                self.body.append(f"parts = fragments(jnp.moveaxis({x}, {index}, -1), {count}, 0)")
                self.body.append("local = jnp.cumsum(parts, axis=-1, dtype=jnp.float32)")
                self.body.append("ends = jnp.cumsum(local[..., -1], axis=-1, dtype=jnp.float32)")
                self.body.append("offsets = jnp.concatenate((jnp.zeros_like(ends[..., :1]), ends[..., :-1]), axis=-1)")
                self.body.append("prefix = (local + offsets[..., None]).reshape(parts.shape[:-2] + (-1,))")
                return f"jnp.moveaxis(prefix[..., :{self.d[n.axis]}], -1, {index})"
            return f"jnp.cumsum({x}, axis={index}, dtype=jnp.float32)"
        if op == "dot":
            weight = self.v[n.weight].axes
            lhs, rhs = src, weight
            y = self.compute(n.weight)
            if count > 1:
                lhs = src.replace(n.axis, "") + "PQ"
                rhs = weight.replace(n.axis, "") + "PQ"
                axes += "P"
                x = f"fragments(jnp.moveaxis({x}, {index}, -1), {count}, 0)"
                y = f"fragments(jnp.moveaxis({y}, {weight.index(n.axis)}, -1), {count}, 0)"
            expr = f"jnp.einsum('{lhs},{rhs}->{axes}', {x}, {y}, **dot_options)"
            return f"jnp.sum({expr}, axis=-1)" if count > 1 else expr
        if index != len(src) - 1:
            x = f"jnp.moveaxis({x}, {index}, -1)"
        if op == "topk":
            return f"topk({x}, {self.d[axes[-1]]}, {count})"
        if op == "argmax":
            return f"topk({x}, 1, {count})[1][..., 0]"

        def reduce(expr, fn):
            if count == 1:
                return f"jnp.{fn}({expr}, axis=-1)"
            neutral = dict(sum="0", max="-jnp.inf", min="jnp.inf")[fn]
            return f"split_2pass({expr}, {count}, jnp.{fn}, {neutral})"

        if op in ("lse", "softmax"):
            self.body.append(f"peak = {reduce(x, 'max')}")
            self.body.append(f"numer = jnp.exp({x} - peak[..., None])")
            self.body.append(f"denom = {reduce('numer', 'sum')}")
            if op == "lse":
                return "peak + jnp.log(denom)"
            return f"jnp.moveaxis(numer / denom[..., None], -1, {index})"
        if op == "sum_sq":
            return reduce(f"jnp.square({x})", "sum")
        if op == "mean":
            return f"{reduce(x, 'sum')} / {self.d[n.axis]}"
        return reduce(x, op)

    def output(self, x, block, cols, dtype):
        name = f"out_{len(self.outs)}"
        self.outs.append(f"pl.BlockSpec({block}, lambda i: (i, 0))")
        self.shapes.append(f"empty(({self.padded_m}, {block[1]}), {dtype})")
        if cols != block[1]:
            x = f"pad({x}, {block[0]}, {block[1]})"
        self.body.append(f"{name}[...] = {x}")
        if (self.m, cols) == (self.padded_m, block[1]):
            return name
        return f"{name}[:{self.m}, :{cols}]"

    def store(self, n):
        t = n.tensor
        shape, block, cols = self.layout(t, True)
        x = _ref(n.src)
        if t.dtype in _PACKED:
            x = f"pack({x})"
        if len(self.v[n.src].axes) != 2:
            x += f".reshape({self.rows}, -1)"
        x = _cast(f"active_rows({x})", t.dtype)
        dtype = "getattr(jnp, 'bfloat16', jnp.float32)" if t.dtype == "bf16" else "jnp." + _DTYPE[t.dtype]
        rows = self.output(x, block, cols, dtype)
        if len(shape) != 2:
            rows += f".reshape({shape})"
        if n.index:
            idx = f"jnp.where(valid, {_ref(n.index)}, -1)[:, None]"
            slots = self.output(idx, (self.rows, self.tile_k), 1, "jnp.int32")
            rows = f"scatter({rows}, {slots}[:, 0], {self.d[t.axes[0]]})"
        self.finish[t.name] = f"{t.name!r}: {rows}"

    def emit(self, name):
        self.inputs()
        for i, n in enumerate(self.ops):
            kind = type(n).__name__
            if kind == "Store":
                self.store(n)
                continue
            t = self.v[n.out]
            dst = _ref(n.out)
            if kind == "Load":
                x = self.load(n, t.axes)
            elif kind in ("Elementwise", "EpilogueHook"):
                x = _cast(self.element(n, t.axes), t.dtype, widen=True)
            elif kind == "RowOrBlockReduce":
                x = self.reduction(n, t.axes, self.splits.get(i, 1))
                if n.op == "topk":
                    dst += ", " + _ref(n.indices)
                if n.run_start:
                    dst += ", " + _ref(n.run_start) + ", " + _ref(n.run_length)
            elif kind == "QuantDequant":
                offset = _ref(n.bias) + "[..., None]" if n.bias else "0"
                scale = ", " + _ref(n.scale) if n.decode else ""
                if not n.decode:
                    dst += ", " + _ref(n.scale)
                x = (f"codec({_ref(n.src)}, {n.codec!r}, {n.tensor_scale!r}, "
                     f"{offset}{scale}, splits={self.splits.get(i, 1)})")
            else:
                raise ValueError(f"Unsupported operation {kind}")
            self.body.append(f"{dst} = {x}")

        dtypes = {t.dtype for t in self.s.bindings} | {t.dtype for t in self.v.values()}
        helpers = [_BASE]
        if "rope" in self.kinds:
            helpers.append(_ROPE_MXU)
        if "bf16" in dtypes:
            helpers.append(_BF16)
        if self.splits or self.kinds & {"topk", "argmax"}:
            helpers.append(_SPLIT)
        if self.kinds & {"topk", "argmax"}:
            helpers.append(_TOPK)
        if "expert_runs" in self.kinds:
            helpers.append(_RANK)
        if set(_PACKED) & dtypes:
            helpers.append(_NIBBLES)
        if any(type(n).__name__ == "QuantDequant" for n in self.ops):
            helpers.append(_CODEC)
        if any(n.index for n in self.stores):
            helpers.append(_SCATTER)
        outputs = [f"out_{j}" for j in range(len(self.outs))]
        results = ",\n        ".join(self.finish[key] for key in self.s.program.outputs)
        limit = min(self.s.target.vmem_limit_bytes, PALLAS_TPU_V6E.vmem_limit_bytes)
        lines = [f"vmem_limit_bytes = {limit}", "".join(helpers),
                 "masked = active_m is not None" if self.aligned else "masked = True",
                 "if active_m is None:", f"    active_m = {self.m}",
                 f"if isinstance(active_m, int) and not 0 <= active_m <= {self.m}:",
                 "    raise ValueError('active_m outside row bucket')",
                 *self.setup, f"args = ({', '.join(self.args)},)", f"in_specs = ({', '.join(self.ins)},)",
                 "if masked:",
                 f"    rows = jnp.arange({self.padded_m}, dtype=jnp.int32)",
                 "    active = jnp.where(rows < active_m, rows, -1)",
                 f"    active_mask = jnp.broadcast_to(active[:, None], ({self.padded_m}, {self.tile_k}))",
                 "    args += (active_mask,)",
                 f"    in_specs += (pl.BlockSpec(({self.rows}, {self.tile_k}), lambda i: (i, 0)),)",
                 "", f"def kernel({', '.join(self.args + ['*refs'])}):",
                 f"    {', '.join(outputs)}, = refs[-{len(outputs)}:]",
                 "    if masked:",
                 "        row_ids = refs[0][...][:, 0]",
                 "        valid = row_ids >= 0",
                 "    def active_rows(x):",
                 "        return jnp.where(valid[:, None], x, 0) if masked else x",
                 indent("\n".join(self.body), "    "), "",
                 f"call = pl.pallas_call(kernel, grid=({self.padded_m // self.rows},),",
                 "    in_specs=in_specs,",
                 f"    out_specs=({', '.join(self.outs)},),",
                 f"    out_shape=({', '.join(self.shapes)},), **call_options)",
                 f"{', '.join(outputs)}, = call(*args)",
                 "return {" + results + "}"]
        return f"def {name}(inputs, active_m=None, *, pl=None, jnp=None, interpret=False):\n" + indent("\n".join(lines), "    ") + "\n"


def emit_pallas(program, target=PALLAS_TPU_V6E, block_m=None):
    """Generate a row-grid kernel and the exact physical layout used by its wrapper."""
    s = schedule_program(program, target, block_m)
    if s.target.backend != "pallas" or s.target.tile != (8, 128):
        raise ValueError("expected a Pallas target with native 8x128 tiles")
    s.target.check_vmem(s.vmem_bytes)
    emitter = _Emitter(s)
    name = "run_" + program.name
    source = emitter.emit(name)
    k = max(cols for _, cols in emitter.bounds.values())
    padded_k = _round_up(k, emitter.tile_k)
    metadata = dict(tile=s.target.tile, grid=(emitter.padded_m // emitter.rows,),
                    block_m=emitter.rows, aligned_fast=emitter.aligned,
                    pad_m=emitter.padded_m - emitter.m, pad_k=padded_k - k,
                    padded_m=emitter.padded_m, padded_k=padded_k,
                    num_tiles=(emitter.padded_m // emitter.tile_m) * (padded_k // emitter.tile_k),
                    unpad_bounds=emitter.bounds, block_shapes=emitter.blocks,
                    vmem_bytes=s.vmem_bytes, vmem_limit_bytes=s.target.vmem_limit_bytes)
    return make_kernel(s, source, entry_points=(name,), metadata=metadata)
