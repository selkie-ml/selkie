"""Emit Pallas kernels with padded matrix transfers and row-local reductions.

Each program owns whole rows. Both passes of a split run in that program.
Stable ranks need a single block spanning the batch. Scatter outputs are
published from disjoint row tiles once the grid has completed.
"""
from inspect import getsource
from math import prod
from textwrap import indent

from ..rope import compute_inv_freq_f32, compute_rope_mscale_f32
from .common import (
    PALLAS_TPU_V6E, _ROUTE_TILE, _view_coords, _xor_address, make_kernel, schedule_program, shape_of, strides,
)
from .rope_mxu import rope_mxu128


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

_ROPE_MXU = getsource(rope_mxu128) + """
def rope_prefix(x, cos, sin):
    width = x.shape[-1]
    use_mxu = (width >= 256 and width % 256 == 0 and lax is not None
               and getattr(jnp, 'bfloat16', jnp.float32) != jnp.float32)
    if use_mxu:
        angles = x.shape[:-1] + (width // 2,)
        return rope_mxu128(x, jnp.broadcast_to(cos, angles), jnp.broadcast_to(sin, angles), width, lax, jnp)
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

_TILED_RANK = """
def tiled_rank(x, active, spans, experts, tile):
    # The selection sentinel sorts after all valid keys. Never use its
    # original int32 value as an index. Inactive lanes update no bin.
    valid = jnp.broadcast_to(active[:, None], x.shape)
    keys = jnp.where(valid, jnp.minimum(x, experts), -1).reshape(-1)
    ids = jnp.pad(keys, (0, -keys.size % tile), constant_values=-1).reshape(-1, tile)
    bins = jnp.arange(experts, dtype=jnp.int32)
    # Keep the sentinel separate so a 128-wide histogram stays one tile wide.
    state = (jnp.zeros((ids.shape[0], experts), dtype=jnp.int32),
             jnp.zeros(ids.shape[0], dtype=jnp.int32))

    def step(state, lane):
        counts, missing = state
        match = lane[:, None] == bins
        earlier = jnp.sum(jnp.where(match, counts, 0), axis=1, dtype=jnp.int32)
        absent = lane == experts
        updated = counts + match.astype(jnp.int32), missing + absent.astype(jnp.int32)
        return updated, jnp.where(absent, missing, earlier)

    # Scan one lane of every tile at a time. No route-by-route matrix.
    if getattr(jnp, 'bfloat16', jnp.float32) != jnp.float32:
        from jax import lax
        state, offsets = lax.scan(step, state, ids.T)
    else:
        local = []
        for lane in ids.T:
            state, earlier = step(state, lane)
            local.append(earlier)
        offsets = jnp.stack(local)
    hist, missing = state
    ends = jnp.cumsum(hist, axis=0, dtype=jnp.int32)
    missing_ends = jnp.cumsum(missing, dtype=jnp.int32)
    counts = ends[-1]
    starts = jnp.cumsum(counts, dtype=jnp.int32) - counts
    t = jnp.arange(keys.size, dtype=jnp.int32) // tile
    e = jnp.clip(keys, 0, experts - 1)
    absent = keys == experts
    before = jnp.where(absent, missing_ends[t] - missing[t], ends[t, e] - hist[t, e])
    start = jnp.where(absent, jnp.sum(counts, dtype=jnp.int32), starts[e])
    rank = start + before + offsets.T.reshape(-1)[:keys.size]
    def result(a):
        return jnp.where(valid, a.reshape(x.shape), 0)
    if spans:
        return result(rank), result(start), result(jnp.where(absent, missing_ends[-1], counts[e]))
    return result(rank)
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
def scatter(rows, slots, capacity, active_m, masked_slots):
    # A zero row supplies unoccupied slots. Only active, in-range slots match.
    pos = jnp.arange(rows.shape[0], dtype=jnp.int32)
    active = pos < active_m
    if masked_slots:
        active = active & (slots != -1)
    bad = jnp.any(active & ((slots < 0) | (slots >= capacity)))
    match = active & (slots == jnp.arange(capacity, dtype=jnp.int32)[:, None])
    collision = jnp.any(jnp.sum(match, axis=1) > 1)
    traced = False
    if hasattr(bad, 'aval'):
        from jax.core import Tracer
        traced = isinstance(bad, Tracer) or isinstance(collision, Tracer)
    if not traced:
        if bad:
            raise ValueError("row or gather index out of bounds")
        if collision:
            raise ValueError("scatter collision")
    src = jnp.max(jnp.where(match, pos + 1, 0), axis=1)
    src = jnp.where(bad | collision, 0, src)
    return jnp.concatenate((jnp.zeros_like(rows[:1]), rows), axis=0)[src]
"""

_CODEC = """
def mag(q, bits, bias):
    f = q.astype(jnp.float32)
    m = 1 << bits
    normal = (1 + (f % m) / m) * jnp.exp2(jnp.floor(f / m) - bias)
    return jnp.where(f < m, f * (2.0 ** (1 - bias - bits)), normal)

def nearest(x, bits, bias, limit):
    nan = jnp.isnan(x)
    x = jnp.where(nan, 0, jnp.minimum(x, 448.0))
    exponent = jnp.maximum(jnp.floor(jnp.log2(jnp.maximum(x, 1e-30))), 1 - bias)
    q = jnp.rint(x * jnp.exp2(bits - exponent)) + (exponent + bias - 1) * (1 << bits)
    return jnp.where(nan, 127 if limit == 126 else 0, jnp.clip(q, 0, limit)).astype(jnp.uint8)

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
                u = jnp.asarray(peak, jnp.float32).view(jnp.uint32) & jnp.uint32(0x7fffffff)
                er = (u >> jnp.uint32(23)).astype(jnp.int32)
                scales = jnp.where(er == 255, 255, jnp.maximum(0, er - 8)).astype(jnp.uint8)
        if fmt == 'nvfp4':
            s_ab = jnp.where((scales & 127) == 127, jnp.nan, mag(scales & 127, 3, 7))
            scale = jnp.where((scales & 128) != 0, -s_ab, s_ab) * factor
            bits, bias, limit, sign = 1, 1, 7, 8
        else:
            scale = jnp.exp2(jnp.where(scales == 255, jnp.nan, scales.astype(jnp.float32) - 127))
            bits, bias, limit, sign = 3, 7, 126, 128
        if encoding:
            ab = jnp.abs(v) / jnp.where(scale == 0, 1, scale)[..., None]
            result = nearest(ab, bits, bias, limit) | (jnp.signbit(v).astype(jnp.uint8) * sign)
            if fmt == 'mxfp8':
                result = jnp.where(jnp.isnan(ab), jnp.uint8(127), result)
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


def _storage_shape(t, d):
    shape = shape_of(t.axes, d)
    if t.dtype in _PACKED:
        shape = (*shape[:-1], shape[-1] + shape[-1] % 2)
    return shape


def _check_hbm(program):
    """BlockSpecs transfer entire physical rows. Only resident data can be gathered."""
    d = dict(program.dims)
    for n in program.ops:
        view = getattr(n, "view", None)
        if not hasattr(view, "base_layout"):
            continue
        t, base = n.tensor, view.base_layout
        if not t.axes.startswith("m") or set(t.axes) - d.keys():
            continue
        pitch = prod(_storage_shape(t, d)[1:])
        if type(n).__name__ == "Store":
            if (base.offset or (view.swizzle and view.swizzle.b)
                    or base.stride.steps != strides(view.logical.dims)
                    or prod(view.logical.dims[1:]) != pitch):
                raise ValueError("strided HBM view unsupported in Pallas emitter; expected dense output")
        elif (d["m"] > 1 and base.stride.steps[0] != pitch) or not view.is_row_isolated():
            raise ValueError("strided HBM view unsupported in Pallas emitter; expected row-local input")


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
        physical = {n.tensor.name for n in self.ops if type(n).__name__ == "Load"
                    and (getattr(n, "view", None) is not None or n.strides or n.offset)}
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
                width = self.d[t.axes[-1]]
                if width % 2 and t.name in physical:
                    self.body.append(f"padded_{t.name} = unpack({view}, {width + 1})")
                    view = f"padded_{t.name}[..., :{width}]"
                else:
                    view = f"unpack({view}, {width})"
            if t.dtype in ("f16", "bf16"):
                view += ".astype(jnp.float32)"
            self.body.append(f"buf_{t.name} = {view}")

    def gather_view(self, n, axes):
        t, view = n.tensor, getattr(n, "view", None)
        storage = _storage_shape(t, self.d)
        sizes = self.shape(axes)
        coords = []
        for i, (a, size) in enumerate(zip(axes, sizes)):
            dims = (1,) * i + (size,) + (1,) * (len(sizes) - i - 1)
            pos = "jnp.maximum(row_ids, 0)" if a == "m" else f"jnp.arange({size})"
            coords.append(f"{pos}.reshape({dims})")
        if view is not None:
            base = view.base_layout
            off, steps = base.offset, base.stride.steps
            coords = _view_coords(view, coords, "//")
            dims = view.logical.dims
        else:
            off, steps = n.offset, n.strides or strides(storage)
            dims = shape_of(axes, self.d)
        sw = view.swizzle if view else None
        if t.axes.startswith("m") and not (sw and sw.b):
            # The BlockSpec already selected this row. Its global nibble
            # offset can overflow int32 even when the logical tensor fits.
            steps = (0, *steps[1:])
        # Nonnegative strides bound every partial sum. Ignore singleton
        # strides so even unused, arbitrarily large literals stay out of JAX.
        last = off + sum((n - 1) * s for n, s in zip(dims, steps, strict=True))
        if last > 2**31 - 1:
            raise ValueError("Pallas view address exceeds signed int32")
        terms = [f"{c} * {s}" for c, s, n in zip(coords, steps, dims, strict=True) if s and n > 1]
        addr = " + ".join([str(off), *terms])
        if sw and sw.b and (last * base.unit_bits) >> sw.s_bits:
            # The reachable source field starts at or below element bit 30.
            # The disjoint destination and every shifted mask lie below it.
            addr = _xor_address(addr, sw, base.unit_bits.bit_length() - 1)
        self.body.append(f"addr_{n.out} = jnp.broadcast_to({addr}, {sizes})")
        buf = ("padded_" if t.dtype in _PACKED and self.d[t.axes[-1]] % 2 else "buf_") + t.name
        if t.axes.startswith("m"):
            local = f"jnp.arange({self.rows}).reshape({(self.rows,) + (1,) * (len(sizes) - 1)})"
            x = f"{buf}.reshape({self.rows}, -1)[{local}, addr_{n.out} % {prod(storage[1:])}]"
        else:
            x = f"{buf}.reshape(-1)[addr_{n.out}]"
        if axes.startswith("m"):
            mask = (self.rows,) + (1,) * (len(sizes) - 1)
            x = f"jnp.where(valid.reshape({mask}), {x}, 0)"
        return x

    def load(self, n, axes):
        t = n.tensor
        if getattr(n, "view", None) is not None or (t.dtype in _PACKED and (n.strides or n.offset)):
            return self.gather_view(n, axes)
        x = "buf_" + t.name
        if n.broadcast_from:
            return f"jnp.broadcast_to({self.align(t.axes, axes, x)}, {self.shape(axes)})"
        if n.index:
            idx, limit = _ref(n.index), self.d[t.axes[0]]
            if any(store.index for store in self.stores):
                # Scatter exports -1 for invalid rows, including failed table lookups.
                self.body.append(f"valid = valid & ({idx} >= 0) & ({idx} < {limit})")
                x += f"[jnp.where(valid, {idx}, 0)]"
            else:
                x += f"[jnp.clip(jnp.where(valid, {idx}, 0), 0, {limit - 1})]"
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
            src, idx = map(_ref, n.args)
            width = self.d[self.v[n.args[0]].axes[-1]]
            self.body.append(f"in_range = ({idx} >= 0) & ({idx} < {width})")
            self.body.append(f"safe_idx = jnp.where(in_range, {idx}, 0)")
            return f"jnp.where(in_range, jnp.take_along_axis({src}, safe_idx, axis=-1), 0)"
        if op == "rope":
            x = self.compute(n.args[0])
            spec, w = n.rope_spec, n.width
            h = w // 2

            def angle(key):
                return self.align(key, axes[:-1] + self.v[key].axes[-1]) if isinstance(key, str) else _ref(key)

            neox = spec and spec.layout == "neox"
            if len(n.args) == 2:
                pos = self.compute(n.args[1])
                if spec.mrope_sections:
                    sections = [i for i, length in enumerate(spec.mrope_sections) for _ in range(length)]
                    pos += f"[:, jnp.asarray({sections})]"
                shape = (self.rows,) + (1,) * (len(axes) - 2) + (-1,)
                freq = compute_inv_freq_f32(spec).tolist()
                scale = compute_rope_mscale_f32(spec)
                self.body.extend([f"phase = {pos}.reshape({shape}) * jnp.asarray({freq}, jnp.float32)",
                                  f"cosine = jnp.float32({scale}) * jnp.cos(phase)",
                                  f"sine = jnp.float32({scale}) * jnp.sin(phase)"])
                c, s = "cosine", "sine"
            else:
                c, s = map(angle, n.args[1:])
            if neox:
                self.body.extend([f"left = {x}[..., :{h}]", f"right = {x}[..., {h}:{w}]"])
                self.body.extend([f"ra = left * {c} - right * {s}", f"rb = right * {c} + left * {s}"])
                rotated = "jnp.concatenate((ra, rb), axis=-1)"
            else:
                prefix = x if w == self.d[axes[-1]] else f"{x}[..., :{w}]"
                rotated = f"rope_prefix({prefix}, {c}, {s})"
            # A full rotation has no tail. Mosaic rejects zero-width slices.
            if w == self.d[axes[-1]]:
                return rotated
            return f"jnp.concatenate(({rotated}, {x}[..., {w}:]), axis=-1)"
        if op == "pack_e4m3":
            x = self.compute(n.args[0])
            return f"nearest(jnp.abs({x}), 3, 7, 126) | (jnp.signbit({x}).astype(jnp.uint8) << 7)"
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
            plan = self.s.rankings.get(n.src)
            if plan:
                return f"tiled_rank({x}, valid, {bool(n.run_start)}, {plan.experts}, {_ROUTE_TILE})"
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
            self.body.append("empty_row = peak == -jnp.inf")
            self.body.append(f"numer = jnp.exp({x} - jnp.where(empty_row, 0.0, peak)[..., None])")
            self.body.append(f"denom = {reduce('numer', 'sum')}")
            self.body.append("denom = jnp.where(empty_row, 1.0, denom)")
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
            masked = self.s.program.row_schedule == "head_local"
            rows = f"scatter({rows}, {slots}[:, 0], {self.d[t.axes[0]]}, active_m, {masked})"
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
        if self.s.rankings:
            helpers.append(_TILED_RANK)
        if any(getattr(n, "op", "") == "expert_runs" and n.src not in self.s.rankings
               for n in self.ops):
            helpers.append(_RANK)
        if set(_PACKED) & dtypes:
            helpers.append(_NIBBLES)
        if "pack_e4m3" in self.kinds or any(type(n).__name__ == "QuantDequant" for n in self.ops):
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
    _check_hbm(program)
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
                    ranking_bytes=s.ranking_bytes,
                    vmem_bytes=s.vmem_bytes, vmem_limit_bytes=s.target.vmem_limit_bytes)
    return make_kernel(s, source, entry_points=(name,), metadata=metadata)
