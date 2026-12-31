"""Finite row-major layouts. Physical addresses, including swizzle inputs, are bits."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product
from math import prod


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

    def is_injective(self):
        return len(set(self.bit_offsets())) == self.size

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
        def at(i):
            return self._index(inner._index(i))

        origin = at(0)
        dims = inner.shape.dims
        steps = tuple(at(prod(dims[i+1:])) - origin if n > 1 else 0 for i, n in enumerate(dims))
        result = Layout(inner.shape, Stride(steps), origin, self.unit_bits)
        if any(result._index(i) != at(i) for i in range(inner.size)):
            raise ValueError("non-affine composition")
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
        atom = layout.unit_bits if self.atom_bits is None else self.atom_bits
        self.swizzle.validate_atom_bits(atom)
        lo, end = layout.bit_offset(0), layout.bit_offset(layout.size - 1) + layout.unit_bits
        if lo % atom or end % atom or atom % layout.unit_bits:
            raise ValueError("unaligned atom bounds")
        for i in range(0, layout.size, atom // layout.unit_bits):
            base = self.bit_offset(i)
            if base % atom or not lo <= base <= end - atom:
                raise ValueError("swizzled atom out of bounds")
            for j in range(1, atom // layout.unit_bits):
                if self.bit_offset(i + j) != base + j * layout.unit_bits:
                    raise ValueError("noncontiguous atom")

    def bit_offset(self, idx):
        return self.swizzle(self.layout.bit_offset(idx))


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
        nt, nv = self.thr_layout.size, self.val_layout.size
        offsets = {self.bit_offset(t, v) for t in range(nt) for v in range(nv)}
        if offsets != set(range(0, nt * nv * self.atom_bits, self.atom_bits)):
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


@dataclass(frozen=True, slots=True)
class ScaleLayout:
    """Separate packed scale plane addressed by the physical data block number."""
    block_mk: tuple[int, int]
    data_layout: Layout
    scale_bits: int
    codec: str
    swizzle: Swizzle | None = None

    def __post_init__(self):
        data = self.data_layout
        if (not _positive(self.scale_bits, *self.block_mk) or self.scale_bits != 8
                or (self.block_mk, data.unit_bits) !=
                {"nvfp4": ((1, 16), 4), "mxfp8": ((1, 32), 8)}.get(self.codec)):
            raise ValueError("invalid block scale format")
        if data.shape.rank != 2 or data.shape.dims[1] % self.block_mk[1] or not data.is_injective():
            raise ValueError("invalid scale plane")
        ComposedLayout(data, self.swizzle or Swizzle(0, 0, 0), data.unit_bits * self.block_mk[1])

    def bit_offset(self, idx):
        a = self.data_layout.bit_offset(idx)
        block_bits = self.data_layout.unit_bits * self.block_mk[1]
        return (self.swizzle(a) if self.swizzle else a) // block_bits * self.scale_bits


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
