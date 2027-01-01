"""Finite row-major layouts. Physical addresses, including swizzle inputs, are bits."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product
from math import gcd, prod
from typing import Literal


def _positive(*values):
    return all(type(x) is int and x > 0 for x in values)


def _pow2(x):
    return _positive(x) and not x & (x - 1)


@dataclass(frozen=True, slots=True)
class Shape:
    dims: tuple[int, ...]

    def __post_init__(self):
        if type(self.dims) is not tuple or not self.dims or not _positive(*self.dims):
            raise ValueError("expected positive integer dimensions")

    @property
    def size(self):
        return prod(self.dims)

    @property
    def rank(self):
        return len(self.dims)

    def crd2idx(self, coord):
        index = 0
        for c, n in zip(coord, self.dims, strict=True):
            if type(c) is not int or not 0 <= c < n:
                raise ValueError("coordinate out of bounds")
            index = index * n + c
        return index


@dataclass(frozen=True, slots=True)
class Stride:
    steps: tuple[int, ...]

    def __post_init__(self):
        if type(self.steps) is not tuple or not self.steps or any(
                type(x) is not int or x < 0 for x in self.steps):
            raise ValueError("expected nonnegative integer strides")

    @property
    def rank(self):
        return len(self.steps)

    def crd2idx(self, coord):
        if any(type(i) is not int or i < 0 for i in coord):
            raise ValueError("invalid stride coordinate")
        return sum(i * s for i, s in zip(coord, self.steps, strict=True))


@dataclass(frozen=True, slots=True)
class Layout:
    shape: Shape
    stride: Stride
    offset: int = 0
    unit_bits: int = 8

    def __post_init__(self):
        if (not isinstance(self.shape, Shape) or not isinstance(self.stride, Stride)
                or self.shape.rank != self.stride.rank or type(self.offset) is not int
                or self.offset < 0 or not _positive(self.unit_bits)):
            raise ValueError("invalid rank, offset or address unit")

    @property
    def size(self):
        return self.shape.size

    def crd2idx(self, coord):
        self.shape.crd2idx(coord)
        return self.offset + self.stride.crd2idx(coord)

    def _index(self, idx):
        if type(idx) is not int or not 0 <= idx < self.size:
            raise ValueError("layout index out of bounds")
        result = self.offset
        for n, step in zip(reversed(self.shape.dims), reversed(self.stride.steps)):
            idx, c = divmod(idx, n)
            result += c * step
        return result

    def bit_offset(self, idx):
        return self.unit_bits * self._index(idx)

    def bit_offsets(self):
        return tuple(map(self.bit_offset, range(self.size)))

    @property
    def max_index(self):
        return self.offset + sum((n - 1) * s for n, s in zip(self.shape.dims, self.stride.steps))

    def is_injective(self):
        modes = sorted((s, n) for n, s in zip(self.shape.dims, self.stride.steps) if n > 1)
        if modes and modes[0][0] == 0:
            return False
        span = count = 1
        overlap = 0
        for i, (s, n) in enumerate(modes):
            if s < span:
                overlap = i + 1
            span += (n - 1) * s
            count *= n
            if count > span:
                return False
        # Disjoint higher modes cannot participate in a collision.
        return not overlap or not _collision(modes[:overlap])

    def coalesce(self):
        modes = []
        for n, s in zip(self.shape.dims, self.stride.steps):
            if n == 1:
                continue
            if modes and modes[-1][1] == n * s:
                n *= modes.pop()[0]
            modes.append((n, s))
        return _layout(modes, self.unit_bits, self.offset)

    def complement(self, size=None):
        """Fill the gaps of a zero-based strided tile up to an exact extent."""
        extent, gaps = 1, []
        if self.offset:
            raise ValueError("complement requires a zero origin")
        for s, n in sorted(zip(self.stride.steps, self.shape.dims)):
            if n == 1:
                continue
            if s < extent or s % extent:
                raise ValueError("overlapping or indivisible modes")
            if s > extent:
                gaps.append((s // extent, extent))
            extent = s * n
        if size is not None:
            if not _positive(size) or size % extent:
                raise ValueError("indivisible complement extent")
            if size > extent:
                gaps.append((size // extent, extent))
        return _layout(gaps[::-1], self.unit_bits)

    def composition(self, inner):
        """Compose in element indices. Reject maps not affine in the inner modes."""
        outer = self.coalesce()
        if inner.max_index >= outer.size:
            raise ValueError("layout index out of bounds")
        start = inner.offset
        origin = outer._index(start)
        modes = tuple(zip(inner.shape.dims, inner.stride.steps))
        steps = tuple(outer._index(start + s) - origin if n > 1 else 0 for n, s in modes)
        if min(steps) < 0:
            raise ValueError("non-affine composition")
        result = Layout(inner.shape, Stride(steps), origin, self.unit_bits)
        # Each suffix remainder must stay affine. Signed increments also
        # admit a carry on every step, including a carry on a binary mode.
        radix = 1
        for dim in reversed(outer.shape.dims[1:]):
            radix *= dim
            lo = hi = rem = start % radix
            for n, s in modes:
                delta = (n - 1) * ((start + s) % radix - rem)
                lo += min(0, delta)
                hi += max(0, delta)
            if lo < 0 or hi >= radix:
                # Advancing by one full suffix changes only the leading
                # digit. Prove each mode's drift over its period, then
                # compare actual addresses on the residual carry cells.
                suffix = prod(outer.shape.dims[1:])
                cells = []
                for (n, s), step in zip(modes, steps):
                    period = suffix // gcd(s, suffix)
                    if n > period and period * step != s * period // suffix * outer.stride.steps[0]:
                        raise ValueError("non-affine composition")
                    cells.append(min(n, period))
                if prod(cells) > 4096 or any(
                        result.crd2idx(c) != outer._index(inner.crd2idx(c))
                        for c in product(*map(range, cells))):
                    raise ValueError("non-affine composition")
                break
        return result

    def logical_divide(self, tile):
        """Split the linear domain into (outer, tile) modes without a ragged tail."""
        if type(tile) is int:
            tile = Layout(Shape((tile,)), Stride((1,)), unit_bits=self.unit_bits)
        return self.composition(_join(tile.complement(self.size), tile))

    def logical_product(self, outer):
        """Repeat this tile along its complementary modes."""
        if type(outer) is int:
            outer = Layout(Shape((outer,)), Stride((1,)), unit_bits=self.unit_bits)
        span = 1 + outer._index(outer.size - 1)
        return _join(self.complement(self.size * span).composition(outer), self)

    def right_inverse(self):
        """Invert a dense permutation, choosing coordinate zero on broadcast axes."""
        modes = sorted((s, n, prod(self.shape.dims[i+1:]))
                       for i, (n, s) in enumerate(zip(self.shape.dims, self.stride.steps))
                       if s and n > 1)
        if self.offset:
            raise ValueError("no dense right inverse")
        extent = 1
        for stride, n, _ in modes:
            if stride != extent:
                raise ValueError("no dense right inverse")
            extent *= n
        return _layout([(n, step) for _, n, step in reversed(modes)], self.unit_bits)


def _collision(modes):
    """Find a nonzero bounded coordinate difference with zero displacement.

    Interleaved strides need a bounded integer search in general. Eliminate
    the two largest dimensions analytically, independent of their extents.
    """
    (a, m), (b, n), *rest = sorted(modes, key=lambda pair: -pair[1])
    g = gcd(a, b)
    a, b = a // g, b // g
    if b < m and a < n:
        return True
    if not rest:
        return False
    inverse = pow(a, -1, b)
    # Bound each remaining difference by the span and common divisor
    # of all smaller terms, visiting the largest strides first.
    span, divisor = g * (a * (m - 1) + b * (n - 1)), g
    bounds = []
    for s, dim in sorted(rest):
        common = gcd(s, divisor)
        step = divisor // common
        bounds.append((s, dim, span, common, step, pow(s // common, -1, step)))
        span += s * (dim - 1)
        divisor = common

    def solve(i, target, nonzero):
        if i >= 0:
            s, dim, reach, common, step, inv = bounds[i]
            lo = max(1 - dim, -((reach - target) // s))
            hi = min(dim - 1, (reach + target) // s)
            first = lo + (target // common * inv - lo) % step
            return any(solve(i - 1, target - s * x, nonzero or x != 0)
                       for x in range(first, hi + 1, step))
        if not nonzero:
            return False
        # a*x + b*y = t, |x| < m, |y| < n. Intersect the feasible
        # interval for x with its residue class modulo b.
        t = target // g
        lo = max(1 - m, -((b * (n - 1) - t) // a))
        hi = min(m - 1, (t + b * (n - 1)) // a)
        return lo + (inverse * t - lo) % b <= hi

    return solve(len(bounds) - 1, 0, False)


def _layout(modes, bits, offset=0):
    dims, steps = zip(*(modes or [(1, 0)]))
    return Layout(Shape(dims), Stride(steps), offset, bits)


def _join(a, b):
    return Layout(Shape(a.shape.dims + b.shape.dims), Stride(a.stride.steps + b.stride.steps),
                  a.offset + b.offset, a.unit_bits)


@dataclass(frozen=True, slots=True)
class Swizzle:
    """XOR a disjoint source field into the destination. Both positions are absolute."""
    b: int
    m_bits: int
    s_bits: int

    def __post_init__(self):
        if (any(type(x) is not int or x < 0 for x in (self.b, self.m_bits, self.s_bits))
                or self.b and self.s_bits < self.b + self.m_bits):
            raise ValueError("negative or overlapping swizzle fields")

    @classmethod
    def from_cute(cls, b, base, shift, *, unit_bits=8):
        """Convert CuTe's relative shift and byte base (use unit_bits=1 for bits)."""
        if not _pow2(unit_bits) or type(base) is not int or base < 0 or type(shift) is not int:
            raise ValueError("invalid swizzle units")
        m = base + unit_bits.bit_length() - 1
        return cls(b, m, m + shift)

    def validate_atom_bits(self, atom_bits):
        if not _pow2(atom_bits) or self.b and atom_bits > 1 << self.m_bits:
            raise ValueError("swizzle fractures aligned vector atom")

    def _preserves_cut(self, edge):
        # Within a destination block the XOR is constant. The prefix ends
        # on a boundary of every bit toggled in the last partial block.
        return not edge or (self(edge) ^ edge) < (edge & -edge)

    def __call__(self, a):
        if type(a) is not int or a < 0:
            raise ValueError("invalid bit address")
        return a ^ (((a >> self.s_bits) & ((1 << self.b) - 1)) << self.m_bits)


@dataclass(frozen=True, slots=True)
class ComposedLayout:
    layout: Layout
    swizzle: Swizzle
    atom_bits: int | None = None

    def __post_init__(self):
        layout = self.layout
        if not isinstance(layout, Layout) or not isinstance(self.swizzle, Swizzle):
            raise ValueError("expected a layout and swizzle")
        atom = layout.unit_bits if self.atom_bits is None else self.atom_bits
        self.swizzle.validate_atom_bits(atom)
        lo = layout.offset * layout.unit_bits
        hi = (layout.max_index + 1) * layout.unit_bits
        if lo % atom or hi % atom or atom % layout.unit_bits:
            raise ValueError("unaligned atom bounds")
        k = atom // layout.unit_bits
        if k > 1:
            c = layout.coalesce()
            if (c.stride.steps[-1] != 1 or c.shape.dims[-1] % k
                    or any(s % k for s in c.stride.steps[:-1])):
                raise ValueError("noncontiguous atom")

        if self.swizzle.b and not (self.swizzle._preserves_cut(lo) and self.swizzle._preserves_cut(hi)):
            if layout.size // k > 4096 or any(
                    not lo <= self.bit_offset(i) <= hi - atom for i in range(0, layout.size, k)):
                raise ValueError("swizzled atom out of bounds")

    def bit_offset(self, idx):
        return self.swizzle(self.layout.bit_offset(idx))


@dataclass(frozen=True, slots=True)
class LayoutView:
    """Logical coordinates into a bounded allocation with known pointer alignment."""
    logical: Shape
    mapping: Layout | ComposedLayout
    storage_bits: int
    base_align_bytes: int = 1

    def __post_init__(self):
        if (not isinstance(self.logical, Shape) or not isinstance(self.mapping, (Layout, ComposedLayout))
                or not _positive(self.storage_bits, self.base_align_bytes)
                or self.logical != self.base_layout.shape):
            raise ValueError("invalid layout view")
        # ComposedLayout already proves XOR stays inside the base interval.
        base = self.base_layout
        if (base.max_index + 1) * base.unit_bits > self.storage_bits:
            raise ValueError("layout view exceeds storage")

    @property
    def base_layout(self) -> Layout:
        return self.mapping.layout if isinstance(self.mapping, ComposedLayout) else self.mapping

    @property
    def swizzle(self) -> Swizzle | None:
        return self.mapping.swizzle if isinstance(self.mapping, ComposedLayout) else None

    def bit_offset(self, idx: int) -> int:
        return self.mapping.bit_offset(idx)

    def is_injective(self) -> bool:
        # XOR leaves the source field unchanged and is its own inverse.
        return self.base_layout.is_injective()

    def is_row_isolated(self, leading_axis: int = 0) -> bool:
        base = self.base_layout
        pitch = base.stride.steps[leading_axis]
        if self.logical.dims[leading_axis] == 1:
            return True
        last = base.max_index - (self.logical.dims[leading_axis] - 1) * pitch
        if last >= pitch:
            return False
        sw = self.swizzle
        if not sw or not sw.b:
            return True
        # Only reachable source bits can toggle destinations. In a short
        # allocation the highest swizzle bits may never be used.
        source = (base.max_index * base.unit_bits) >> sw.s_bits
        mask = (1 << min(sw.b, source.bit_length())) - 1
        if isinstance(sw, _MatrixSwizzle):
            mask = sum(1 << i for i, row in enumerate(sw.rows) if row & mask)
        row_bits = pitch * base.unit_bits
        return (mask << sw.m_bits) < (row_bits & -row_bits)

    def to_dict(self) -> dict:
        base = self.base_layout
        data = dict(logical=self.logical.dims, offset=base.offset, stride=base.stride.steps,
                    unit_bits=base.unit_bits, storage_bits=self.storage_bits,
                    base_align_bytes=self.base_align_bytes)
        if isinstance(self.mapping, ComposedLayout):
            sw = self.mapping.swizzle
            data["swizzle"] = dict(b=sw.b, m_bits=sw.m_bits, s_bits=sw.s_bits)
            if isinstance(sw, _MatrixSwizzle):
                data["swizzle"]["rows"] = sw.rows
            data["atom_bits"] = self.mapping.atom_bits
        return data


@dataclass(frozen=True, slots=True)
class VectorAlignProof:
    legal: bool
    atom_bits: int
    reason: str


def prove_vector(view: LayoutView, *, axis: int, lanes: int, start_multiple: int) -> VectorAlignProof:
    """Prove that every complete group starts aligned and stays contiguous."""
    if not isinstance(view, LayoutView) or any(type(x) is not int for x in (axis, lanes, start_multiple)):
        raise ValueError("expected a layout view and integer vector arguments")
    base = view.base_layout
    atom = lanes * base.unit_bits
    dims, steps = view.logical.dims, base.stride.steps
    sw = view.swizzle
    if not _pow2(atom):
        reason = "expected a positive power-of-two atom"
    elif not 0 <= axis < len(dims) or steps[axis] != 1:
        reason = "expected a unit-stride vector axis"
    elif dims[axis] % lanes or start_multiple <= 0 or start_multiple % lanes:
        reason = "incomplete lanes or unaligned starts"
    elif sw and sw.b and atom > 1 << sw.m_bits:
        reason = "swizzle fractures vector atom"
    elif base.offset % lanes:
        reason = "misaligned origin"
    elif any(s % lanes for i, (n, s) in enumerate(zip(dims, steps)) if i != axis and n > 1):
        reason = "misaligned outer stride"
    elif view.base_align_bytes * 8 % atom:
        reason = "insufficient base pointer alignment"
    else:
        return VectorAlignProof(True, atom, "ok")
    return VectorAlignProof(False, atom, reason)


@dataclass(frozen=True, slots=True)
class TiledCopy:
    """Thread and value layouts supply additive bit displacements of whole atoms."""
    atom_bits: int
    thr_layout: Layout
    val_layout: Layout
    swizzle: Swizzle | None = None

    def __post_init__(self):
        if not _pow2(self.atom_bits):
            raise ValueError("invalid atom")
        if self.swizzle:
            self.swizzle.validate_atom_bits(self.atom_bits)
        # Each successive mode must tile the dense prefix exactly once.
        # Compare strides in bits because the two address units can differ.
        layouts = self.thr_layout, self.val_layout
        modes = sorted((s * layout.unit_bits, n) for layout in layouts
                       for n, s in zip(layout.shape.dims, layout.stride.steps) if n > 1)
        extent = self.atom_bits
        for stride, count in modes:
            if stride != extent:
                raise ValueError("aliased, misaligned or out-of-bounds copy")
            extent *= count
        if (any(layout.offset for layout in layouts)
                or self.swizzle and not self.swizzle._preserves_cut(extent)):
            raise ValueError("aliased, misaligned or out-of-bounds copy")

    def bit_offset(self, tid, vid):
        a = self.thr_layout.bit_offset(tid) + self.val_layout.bit_offset(vid)
        return self.swizzle(a) if self.swizzle else a

    def predicate(self, tid, vid, valid_bits):
        return self.thr_layout.bit_offset(tid) + self.val_layout.bit_offset(vid) + self.atom_bits <= valid_bits


@dataclass(frozen=True, slots=True)
class TiledMMA:
    """Thread and value indices add in logical elements of A[M,K], B[N,K], C[M,N]."""
    mnk: tuple[int, int, int]
    thr_layout: Layout
    a_val: Layout
    b_val: Layout
    c_val: Layout
    space: str
    elem_bits: int = 16
    acc_bits: int = 32

    def __post_init__(self):
        m, n, k = Shape(self.mnk).dims
        if self.space not in ("reg", "smem", "tmem", "vmem") or not _positive(self.elem_bits, self.acc_bits):
            raise ValueError("invalid MMA space or precision")
        for layout, size in ((self.a_val, m*k), (self.b_val, n*k), (self.c_val, m*n)):
            if (self.thr_layout.size * layout.size != size or
                    _join(self.thr_layout, layout).right_inverse().size != size):
                raise ValueError("incomplete MMA operand map")

    def bit_offset(self, operand, tid, vid):
        layout = {"a": self.a_val, "b": self.b_val, "c": self.c_val}[operand]
        return (self.thr_layout._index(tid) + layout._index(vid)) * (
            self.acc_bits if operand == "c" else self.elem_bits)


DTYPE_BITS = dict(u4=4, u8=8, u32=32, f16=16, bf16=16, f32=32, e8m0=8)


@dataclass(frozen=True, slots=True)
class PlaneLayout:
    """A typed view of one named storage allocation."""
    storage: str
    dtype: Literal["u4", "u8", "u32", "f16", "bf16", "f32", "e8m0"]
    view: LayoutView

    def __post_init__(self):
        if (not isinstance(self.storage, str) or not self.storage
                or not isinstance(self.dtype, str) or not isinstance(self.view, LayoutView)
                or self.view.base_layout.unit_bits != DTYPE_BITS.get(self.dtype)):
            raise ValueError("invalid plane storage, dtype or view")

    def bit_offset(self, idx: int) -> int:
        return self.view.bit_offset(idx)

    def is_injective(self) -> bool:
        return self.view.is_injective()

    def to_dict(self) -> dict:
        return dict(storage=self.storage, dtype=self.dtype, view=self.view.to_dict())


def disjoint_bit_ranges(a: Layout, b: Layout) -> bool:
    """Prove non-overlap in one period of a repeated strided record.

    Strides divisible by the period vanish modulo that period. Bound all
    remaining modes by their span, then by occupied modular intervals.
    """
    def span(layout, period):
        bits = layout.unit_bits
        start = layout.offset * bits % period
        end = start + bits + sum((n - 1) * s * bits for n, s in
                                 zip(layout.shape.dims, layout.stride.steps) if s * bits % period)
        return start, end

    def intervals(layout, period):
        width = layout.unit_bits
        if width >= period:
            return ()
        starts = {layout.offset * width % period}
        for n, s in zip(layout.shape.dims, layout.stride.steps):
            step = s * width % period
            count = min(n, period // gcd(step, period))
            if count > 1:
                if count * len(starts) > 4096:
                    return ()
                starts = {(r + k * step) % period for r in starts for k in range(count)}
        pieces = [(r, min(r + width, period)) for r in starts]
        if max(starts) + width > period:
            pieces.append((0, max(starts) + width - period))
        return sorted(pieces)

    periods = {s * layout.unit_bits for layout in (a, b) for s in layout.stride.steps if s}
    if periods:
        periods.add(gcd(*periods))
    periods.add(max((layout.max_index + 1) * layout.unit_bits for layout in (a, b)))
    for period in periods:
        x, y = span(a, period), span(b, period)
        if max(x[1], y[1]) <= period and (x[1] <= y[0] or y[1] <= x[0]):
            return True
    for period in sorted(periods):
        left, right = intervals(a, period), intervals(b, period)
        if not left or not right:
            continue
        i = j = 0
        while i < len(left) and j < len(right):
            if left[i][1] <= right[j][0]:
                i += 1
            elif right[j][1] <= left[i][0]:
                j += 1
            else:
                break
        else:
            return True
    return False


def _disjoint_fields(a: PlaneLayout, b: PlaneLayout) -> bool:
    # Both fields have the same width and all addresses are width-aligned.
    x, y = a.view.base_layout, b.view.base_layout
    if x.max_index < y.offset or y.max_index < x.offset:
        return True
    # A common XOR is bijective and preserves disjointness.
    if a.view.swizzle == b.view.swizzle and disjoint_bit_ranges(x, y):
        return True
    if max(x.size, y.size) <= 4096:
        occupied = {a.bit_offset(i) for i in range(x.size)}
        return all(b.bit_offset(i) not in occupied for i in range(y.size))
    return False


@dataclass(frozen=True, slots=True)
class ScaleLayout:
    """Project logical groups onto typed fields, or use legacy physical blocks."""
    block_mk: tuple[int, int]
    data_layout: Layout
    scale_bits: int
    codec: str
    swizzle: Swizzle | None = None
    scale: PlaneLayout | None = None
    bias: PlaneLayout | None = None
    mode: Literal["block", "offset", "scale_only"] = "block"

    def __post_init__(self):
        data = self.data_layout
        if (not isinstance(data, Layout) or not isinstance(self.block_mk, tuple)
                or len(self.block_mk) != 2 or not _positive(self.scale_bits, *self.block_mk)
                or self.swizzle is not None and not isinstance(self.swizzle, Swizzle)):
            raise ValueError("invalid block scale format")
        bm, bk = self.block_mk
        if (data.shape.rank != 2 or data.shape.dims[0] % bm or data.shape.dims[1] % bk
                or not data.is_injective()):
            raise ValueError("invalid scale plane")
        if self.codec == "q4_g64":
            if (self.block_mk != (1, 64) or data.unit_bits != 4 or self.scale_bits not in (16, 32)
                    or self.mode not in ("offset", "scale_only")):
                raise ValueError("invalid q4_g64 scale format")
        elif (self.mode not in ("block", "scale_only") or self.scale_bits != 8
              or (self.codec, self.block_mk, data.unit_bits) not in
              (("nvfp4", (1, 16), 4), ("mxfp8", (1, 32), 8))):
            raise ValueError("invalid block scale format")
        if self.mode == "block" and self.scale is None and self.bias is None:
            ComposedLayout(data, self.swizzle or Swizzle(0, 0, 0), data.unit_bits * bk)
            return

        groups = data.size // (bm * bk)
        scale, bias = self.scale, self.bias
        if (self.mode == "offset") != (bias is not None):
            raise ValueError("offset mode requires a bias plane and other modes forbid it")
        for plane in ((scale, bias) if bias is not None else (scale,)):
            if (not isinstance(plane, PlaneLayout) or plane.view.logical.size != groups
                    or plane.view.base_layout.unit_bits != self.scale_bits or not plane.is_injective()
                    or self.codec == "q4_g64" and plane.dtype not in ("f16", "bf16", "f32")):
                raise ValueError("invalid metadata plane")
        if bias is not None:
            if scale.dtype != bias.dtype:
                raise ValueError("scale and bias dtypes differ")
            if scale.storage == bias.storage and not _disjoint_fields(scale, bias):
                raise ValueError("overlapping scale and bias")

    def plane_bit_offset(self, idx: int, role: str = "scale") -> int:
        if role not in ("scale", "bias") or role == "bias" and self.bias is None:
            raise ValueError("unknown or absent metadata plane")
        if self.scale is not None:
            if type(idx) is not int or not 0 <= idx < self.data_layout.size:
                raise ValueError("layout index out of bounds")
            bm, bk = self.block_mk
            k = self.data_layout.shape.dims[1]
            row, col = divmod(idx, k)
            group = (row // bm) * (k // bk) + col // bk
            return (self.scale if role == "scale" else self.bias).bit_offset(group)
        a = self.data_layout.bit_offset(idx)
        block_bits = self.data_layout.unit_bits * self.block_mk[1]
        return (self.swizzle(a) if self.swizzle else a) // block_bits * self.scale_bits

    def bit_offset(self, idx: int) -> int:
        return self.plane_bit_offset(idx)


def nvfp4_tile_bytes(rows, k, *, aligned=True):
    """Interleaved half records have eight pad bytes. Separate planes omit them."""
    if not _positive(rows, k) or k % 16:
        raise ValueError("expected complete scale groups")
    return rows * (k // 2 + k // 16 + (8 if aligned and k % 256 == 128 else 0))


def dequant_mma_ref(a, codes, codec, scales=None, *, layout=None):
    """FP64 A @ B.T oracle. B holds physical codes, low nibble first, and raw scale bytes."""
    import numpy as np

    def e4m3(x):
        exp = (x >> 3) & 15
        mant = (x & 7) / 8 + (exp != 0)
        value = np.ldexp(mant, np.maximum(exp, 1).astype(int) - 7)
        return np.where((x & 127) == 127, np.nan, np.where(x >= 128, -value, value))

    a, x = np.asarray(a, np.float64), np.asarray(codes)
    if codec == "bf16":
        w = (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    elif codec == "s8":
        w = x.astype(np.int8).astype(np.float64)
    elif codec in ("nvfp4", "mxfp8"):
        x, s = x.astype(np.uint8), np.asarray(scales, np.uint8).ravel()
        if codec == "nvfp4":
            x = np.stack((x & 15, x >> 4), -1).reshape(len(x), -1)
            w = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])[x & 7] * np.where(x >= 8, -1., 1.)
            scale, group = e4m3(s), 16
        else:
            w = e4m3(x)
            scale, group = np.where(s == 255, np.nan, np.exp2(s.astype(float) - 127)), 32
        if layout is None or layout.scale is None:
            if w.shape[1] % group or s.size * group != w.size:
                raise ValueError("incorrect scale count")
            w = w * np.repeat(scale, group).reshape(w.shape)
    else:
        raise ValueError("unknown operand codec")
    if layout is not None:
        if layout.codec != codec:
            raise ValueError("mismatched scale layout")
        data = layout.data_layout
        addresses = (layout.swizzle(i) if layout.swizzle else i for i in data.bit_offsets())
        w = w.ravel()[[i // data.unit_bits for i in addresses]].reshape(data.shape.dims)
        if layout.scale is not None:
            indices = [layout.scale.bit_offset(i) // 8 for i in range(data.size // group)]
            if max(indices) >= s.size:
                raise ValueError("incorrect scale count")
            w = w * np.repeat(scale[indices], group).reshape(w.shape)
    return a @ w.T


def check_memory_bounds(actual, *, configured, architecture=None, reservation=None, align_bytes=None):
    """Reservations are inclusive. The configured VMEM ceiling is exclusive."""
    arch = configured if architecture is None else architecture
    reserved = actual if reservation is None else reservation
    if (not _positive(actual, reserved, configured, arch) or not actual <= reserved < configured <= arch
            or align_bytes is not None and (not _positive(align_bytes) or actual % align_bytes
                                             or reserved % align_bytes)):
        raise ValueError(f"invalid VMEM footprint {actual}, reservation {reserved}, "
                         f"configured limit {configured}, architecture limit {arch}")


@dataclass(frozen=True, slots=True)
class MemorySpaceSpec:
    kind: str
    cap_bytes: int
    banks: int = 32
    bank_width_bytes: int = 4
    phase_threads: int = 32
    align_bytes: int = 16
    configured_bytes: int | None = None
    arch_bytes: int | None = None

    def __post_init__(self):
        if not self.kind or not _positive(self.cap_bytes, self.banks, self.bank_width_bytes,
                                          self.phase_threads, self.align_bytes):
            raise ValueError("invalid memory space")
        if self.configured_bytes is not None:
            check_memory_bounds(self.cap_bytes, configured=self.configured_bytes, architecture=self.arch_bytes)
        elif self.arch_bytes is not None and (not _positive(self.arch_bytes) or self.cap_bytes > self.arch_bytes):
            raise ValueError("capacity exceeds architecture")

    def fits(self, live_bytes):
        return _positive(live_bytes) and live_bytes <= self.cap_bytes


def tpu_dense_vmem_bytes(rows, tn, tk, k, split_k=1, *, scaled=False, fused=False):
    if not _positive(rows, tn, tk, k, split_k):
        raise ValueError("invalid dense geometry")
    kp = k + (-k % (tk * split_k))
    carrier = fused and split_k == 1
    blocks = rows * (4*kp if carrier else tk) + tk*tn + 4*rows*tn
    if scaled and split_k == 1:
        blocks += 4 * (8*tn + (0 if carrier else rows*128))
    scratch = 4*rows*tn + (rows*(kp + 4*128) if carrier else 0)
    return 2*blocks + scratch


def check_b300_tmem_bounds(accumulators, width, stages, depth, *, allocated=512, max_columns=512):
    if (not _positive(accumulators, width, stages, depth, allocated, max_columns) or width % 16
            or not accumulators*width + stages*2*depth*(width//16) <= allocated <= max_columns <= 512):
        raise ValueError("TMEM column allocation exceeded")


def check_b300_smem_bounds(shared_bytes, *, reserved_bytes=1024, max_bytes=232448):
    if (not _positive(shared_bytes, max_bytes) or type(reserved_bytes) is not int or reserved_bytes < 0
            or shared_bytes + reserved_bytes > max_bytes):
        raise ValueError("TMA tile exceeds the shared memory budget")


def gf2_rank(rows, width):
    """Eliminate packed binary rows by their highest remaining pivot."""
    if not _positive(width):
        raise ValueError("invalid matrix width")
    basis = {}
    for row in rows:
        if type(row) is not int or row < 0 or row.bit_length() > width:
            raise ValueError("invalid binary row")
        while row:
            pivot = row.bit_length()
            if pivot not in basis:
                basis[pivot] = row
                break
            row ^= basis[pivot]
    return len(basis)


@cache
def enumerate_gl3_f2():
    return tuple(rows for rows in product(range(1, 8), repeat=3) if gf2_rank(rows, 3) == 3)


def bank_conflict_degree(addresses_bytes, *, banks=32, width=4, phase_threads=None):
    """Count distinct words per bank per issue phase. Same-word reads broadcast."""
    if not _positive(banks, width) or phase_threads is not None and not _positive(phase_threads):
        raise ValueError("invalid bank geometry")
    words, degree = {}, 0
    for lane, address in enumerate(addresses_bytes):
        if type(address) is not int or address < 0:
            raise ValueError("invalid byte address")
        if phase_threads and lane % phase_threads == 0:
            words.clear()
        word = address // width
        bucket = words.setdefault(word % banks, set())
        bucket.add(word)
        degree = max(degree, len(bucket))
    return degree


@dataclass(frozen=True, slots=True)
class _MatrixSwizzle(Swizzle):
    rows: tuple[int, ...]

    def __post_init__(self):
        Swizzle.__post_init__(self)
        if (type(self.rows) is not tuple or len(self.rows) != self.b
                or any(type(r) is not int or r < 0 or r.bit_length() > self.b for r in self.rows)):
            raise ValueError("invalid swizzle matrix")

    def __call__(self, a):
        r = a >> self.s_bits
        mask = sum(((r & row).bit_count() & 1) << i for i, row in enumerate(self.rows))
        return a ^ (mask << self.m_bits)


def solve_swizzle(phases, *, banks=32, width=4, vector=16, unit_bits=8, max_bits=None) -> Swizzle | None:
    """Solve phases of aligned vector starts in bytes. Return a bit-address swizzle.

    Each phase issues all words in each vector. For three bank-group bits,
    normalize R*r XOR C*c by C^-1. This preserves collisions and reduces all
    168² invertible pairs to 168 row maps with identity column factor.
    """
    if (not all(map(_pow2, (banks, width, vector, unit_bits))) or vector < width
            or vector * 8 % unit_bits or vector >= banks * width):
        return None
    phases = tuple(tuple(p) for p in phases)
    if not phases or not all(phases):
        return None
    starts = set().union(*phases)
    if any(type(a) is not int or a < 0 or a % vector for a in starts):
        return None
    m = (8 * vector).bit_length() - 1
    bits = (banks * width // vector).bit_length() - 1
    if max_bits is not None:
        if not _positive(max_bits):
            return None
        bits = min(bits, max_bits)
    if any(len(set(p)) * vector > banks * width for p in phases):
        return None

    def valid(sw):
        sw.validate_atom_bits(vector * 8)
        dest = {a: sw(a * 8) // 8 for a in starts}
        if any(sw(dst * 8) != a * 8 for a, dst in dest.items()):
            return False
        return all(bank_conflict_degree((dest[a] + d for a in phase for d in range(0, vector, width)),
                                        banks=banks, width=width) == 1 for phase in phases)

    top = (max(starts) * 8).bit_length()
    for b in range(bits, 0, -1):
        sources = range(m + b, max(m + b + 1, top))
        for s in sources:
            candidate = Swizzle(b, m, s)
            if valid(candidate):
                return candidate
        if b == 3:
            for rows in enumerate_gl3_f2():
                for s in sources:
                    candidate = _MatrixSwizzle(b, m, s, rows)
                    if valid(candidate):
                        return candidate
    return None
