"""CPU reference for lossless Q4 atom transfers.

Logical inputs are low-first uint32 words [E,N,K/8] and typed [E,N,K/64]
metadata. Omit E for a matrix. Raw uint16 is BF16 unless declared f16.
Storage sizes are bytes.
Record maps cover one expert, with explicit offsets for shared fields. Plane
maps repeat those maps across the expert grid.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite
from typing import Literal

import numpy as np

from ..algebra.layout import (
    ComposedLayout, DTYPE_BITS, Layout, LayoutView, PlaneLayout, ScaleLayout,
    Shape, Stride, Swizzle, disjoint_bit_ranges,
)
from .contraction_ir import (
    CodecPackLayout, _decode_metadata, bitwise_equal_f32, cast_output, decode_e4m3,
)


AtomId = Literal["gfx942_mfma16", "sm89_lop3_col4", "sm103_mma_lane",
                 "apple_simdgroup_u4", "tpu_8x128_panel"]
_GFX, _COL, _LANE, _APPLE, _TPU = (
    "gfx942_mfma16", "sm89_lop3_col4", "sm103_mma_lane", "apple_simdgroup_u4",
    "tpu_8x128_panel")
_META = {"f16": np.float16, "bf16": np.uint16, "f32": np.float32}
_ROLES = ("linear", "gate", "up", "down")


@dataclass(frozen=True, slots=True)
class AtomInfo:
    atom_id: AtomId
    requires_n_multiple: int
    requires_k_multiple: int = 64
    default_meta_dtype: str = "f16"
    supported_source_abis: tuple[str, ...] = ("row_major",)


ATOM_REGISTRY = {
    _GFX: AtomInfo(_GFX, 16),
    _COL: AtomInfo(_COL, 4),
    _LANE: AtomInfo(_LANE, 16, supported_source_abis=("row_major", "expert")),
    _APPLE: AtomInfo(_APPLE, 1, default_meta_dtype="bf16"),
    _TPU: AtomInfo(_TPU, 1),
}


@dataclass(frozen=True, slots=True)
class BufferSpec:
    buffer_id: str
    storage_bits: int
    align_bytes: int = 16
    pad_fill_byte: int = 0


@dataclass(frozen=True, slots=True)
class PlaneSpec:
    role: str
    input_idx: int
    dtype: str
    elem_bits: int
    group_shape: tuple[int, ...]
    buffer_id: str
    mapping: Layout | ComposedLayout
    bit_parts: int = 1
    pad_bits: int = 0


@dataclass(frozen=True, slots=True)
class BitFieldTransfer:
    """Bit displacements from a tile base, including any whole-word carry."""
    outer_words: Layout | ComposedLayout
    micro_bits: int
    word_shifts: tuple[int, ...]
    dst_word_shifts: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class RepackRecord:
    role: Literal["linear", "gate", "up", "down"]
    expert_range: tuple[int, int]
    src_origin: tuple[int, int]
    dst_origin: tuple[int, int]
    valid_nk: tuple[int, int]
    padded_nk: tuple[int, int]
    grid: tuple[int, int, int]
    src_code: PlaneLayout
    dst_code: PlaneLayout
    src_meta: ScaleLayout
    dst_meta: ScaleLayout
    record_stride_bytes: int
    halves: int = 1
    pad_fill_byte: int = 0


@dataclass(frozen=True, slots=True)
class AtomRepackSpec:
    atom: AtomId
    codec: CodecPackLayout
    logical_enk: tuple[int, int, int]
    source_abi: str
    target_abi: str
    buffers: tuple[BufferSpec, ...]
    planes: tuple[PlaneSpec, ...]
    records: tuple[RepackRecord, ...]
    storage_sizes: tuple[tuple[str, int], ...]
    transfers: tuple[BitFieldTransfer, ...] = ()
    conversion: Literal["exact", "explicit_round"] = "exact"
    endian: Literal["little"] = "little"
    schema_version: int = 1
    packer_version: int = 1

    def __post_init__(self):
        validate_atom_spec(self)

    @property
    def layout_digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(payload.encode()).hexdigest()


def atom_digest(spec: AtomRepackSpec) -> str:
    return spec.layout_digest


def _positive(*dims):
    return all(type(i) is int and i > 0 for i in dims)


def validate_pad_fill_finite_zero(codec_name, meta_dtype, pad_fill_byte):
    exponent = codec_name == "mxfp8" or meta_dtype == "e8m0"
    if exponent and pad_fill_byte == 0xff:
        raise ValueError("e8m0 0xff is NaN")
    if type(pad_fill_byte) is not int or pad_fill_byte != 0:
        raise ValueError("canonical pad fill must be zero")
    # E8M0 has no zero scale. With a zero code, its smallest exponent is safe.
    if exponent:
        scale = 2.0 ** (pad_fill_byte - 127)
    elif codec_name == "nvfp4":
        scale = decode_e4m3(np.uint8(pad_fill_byte)).item()
    elif meta_dtype in _META:
        scale = _decode_metadata(np.zeros(1, _META[meta_dtype]), meta_dtype).item()
    else:
        raise ValueError("unsupported padding format")
    if not isfinite(scale) or (scale != 0.0 and not exponent) or pad_fill_byte * scale != 0.0:
        raise ValueError("padding must decode to finite zero")


def _convert(values, src, dst, conversion):
    if (not isinstance(src, str) or not isinstance(dst, str)
            or src not in _META or dst not in _META or conversion not in ("exact", "explicit_round")):
        raise ValueError("invalid metadata dtype or conversion")
    if values is None:
        if src != dst and dst != "f32" and conversion == "exact":
            raise ValueError("narrowing requires exact values or explicit_round")
        return
    actual = _decode_metadata(values, src)
    if not np.isfinite(actual).all():
        raise ValueError("non-finite metadata")
    if src == dst:
        return values
    with np.errstate(over="ignore"):
        rounded = cast_output(actual, dst)
    if not np.isfinite(rounded).all():
        raise ValueError("non-finite rounded metadata")
    if conversion == "exact" and not bitwise_equal_f32(actual, rounded):
        raise ValueError("lossy metadata conversion")
    if dst == "bf16":
        return (rounded.view(np.uint32) >> 16).astype(np.uint16)
    return rounded.astype(_META[dst], copy=False)


def validate_metadata_conversion(src_dtype, dst_dtype, conversion, values=None):
    _convert(values, src_dtype, dst_dtype, conversion)


def _dense(dims, bits, order=None):
    steps = [0] * len(dims)
    stride = 1
    for axis in reversed(range(len(dims)) if order is None else order):
        steps[axis] = stride
        stride *= dims[axis]
    return Layout(Shape(dims), Stride(tuple(steps)), unit_bits=bits)


def derive_bit_field_transfer(mapping: Layout | ComposedLayout,
                              micro_bits: int = 32) -> BitFieldTransfer:
    """Factor full words, then try a small multiword permutation (e.g. 8x8)."""
    base = mapping.layout if isinstance(mapping, ComposedLayout) else mapping
    if not isinstance(base, Layout) or not _positive(micro_bits) or micro_bits % base.unit_bits:
        raise ValueError("invalid micro word")
    bits = base.unit_bits
    lanes = micro_bits // bits
    if bits < 8:
        try:
            divided = base.logical_divide(lanes)
        except ValueError:
            # A flattened outer index may be non-affine across record gaps.
            divided = base
    else:
        divided = base
    if isinstance(mapping, Layout) and base.offset % lanes == 0:
        for candidate in (divided, base):
            count = 1
            for axis in reversed(range(candidate.shape.rank)):
                count *= candidate.shape.dims[axis]
                if count > 256:
                    break
                strides = candidate.stride.steps[:axis]
                if count % lanes or any(s % lanes for s in strides):
                    continue
                dims = candidate.shape.dims[:axis]
                outer = Layout(Shape(dims or (1,)), Stride(tuple(s // lanes for s in strides) or (1,)),
                               base.offset // lanes, micro_bits)
                shifts = tuple(base.bit_offset(i) - base.offset * bits for i in range(count))
                return BitFieldTransfer(outer, micro_bits, tuple(range(0, count * bits, bits)), shifts)
    # Ragged or XOR tiles retain their complete address map for scalar gathers.
    return BitFieldTransfer(mapping, micro_bits, (0,), (0,))


def _plane(storage, dtype, mapping, size):
    base = mapping.layout if isinstance(mapping, ComposedLayout) else mapping
    return PlaneLayout(storage, dtype, LayoutView(base.shape, mapping, size * 8))


def _metadata(n, k, dtype, mode, scale, bias):
    return ScaleLayout((1, 64), _dense((n, k), 4), DTYPE_BITS[dtype], "q4_g64",
                       scale=scale, bias=bias, mode=mode)


def _source(n, k, dtype, mode, expert):
    code = _dense((n, k), 4)
    groups = (n, k // 64)
    bits = DTYPE_BITS[dtype]
    meta = _dense(groups, bits)
    if expert:
        code = ComposedLayout(code, Swizzle.from_cute(3, 4, 3), 128)
        meta = _dense((n // 128, 4, 32, k // 256, 4), bits, (0, 3, 2, 1, 4))

    def field(name):
        return _plane(name, dtype, meta, meta.size * bits // 8)

    return (_plane("codes", "u4", code, n * k // 2),
            _metadata(n, k, dtype, mode, field("scale"), field("bias") if mode == "offset" else None))


def _record_map(layout, pitch, offset=0):
    """Insert the code/metadata gap at each (N tile, K tile) boundary."""
    steps = list(layout.stride.steps)
    steps[0], steps[2] = layout.shape.dims[2] * pitch, pitch
    return replace(layout, stride=Stride(tuple(steps)), offset=offset)


def _destination(atom, n, k, dtype, mode, expert, bn, bk, halves, half):
    """Return per-expert maps for one projection. Pair words reserve both fields."""
    g = k // 64
    grid = (1, 1)
    code_bytes, meta_bytes = n * k // 2, n * g * 4
    stride = code_bytes + meta_bytes
    if atom == _GFX:
        grid, stride = (n // 16, g), 576
        q = _dense((n // 16, 16, g, 2, 2, 4, 2, 2), 4, (0, 2, 5, 1, 3, 7, 4, 6))
        z = _dense((n // 16, 16, g, 2), 16, (0, 2, 1, 3))
        q, z = _record_map(q, stride * 2), _record_map(z, stride // 2, 256)
    elif atom == _COL:
        q = _dense((n // 4, 4, k // 8, 8), 4, (0, 2, 1, 3))
        z = _dense((n // 4, 4, g, 2), 16, (0, 2, 1, 3))
    elif atom == _LANE and expert:
        q = _dense((n // 8, 8, k // 256, 2, 2, 8, 4, 2), 4, (0, 2, 3, 1, 6, 4, 5, 7))
        z = _dense((n // 8, 8, k // 256, 4, 2), 16, (0, 2, 3, 1, 4))
    elif atom == _LANE:
        q = _dense((n // 16, 2, 8, g, 2, 4, 8), 4, (0, 3, 2, 5, 4, 1, 6))
        z = _dense((n // 16, 2, 8, g, 2), 16, (0, 3, 2, 1, 4))
    elif atom == _APPLE:
        q, z = _dense((n, k), 4), _dense((n, g), DTYPE_BITS[dtype])
        meta_bytes = z.size * z.unit_bits // 8
        stride = code_bytes + meta_bytes * (2 if mode == "offset" else 1)
    else:
        nt, kt = grid = (n * halves // bn, k // bk)
        groups = bk // 64
        stride = 4 * bn * (bk // 8 + groups + (-groups % 8))
        q = _dense((nt, bn, kt, groups, 8, 8), 4, (0, 2, 3, 5, 1, 4))
        z = _dense((nt, bn, kt, groups, 2), 16, (0, 2, 3, 1, 4))
        start = half * bn // halves
        q = _record_map(q, stride * 2, start * 8)
        z = _record_map(z, stride // 2, bn * bk // 4 + start * 2)
        if halves == 2:
            q = replace(q, shape=Shape((nt, bn // 2, *q.shape.dims[2:])))
            z = replace(z, shape=Shape((nt, bn // 2, *z.shape.dims[2:])))

    shared = atom in (_TPU, _GFX)
    if shared:
        code_bytes = meta_bytes = stride * grid[0] * grid[1]
    code = _plane("packed" if shared else "codes", "u4", q, code_bytes)

    def field(name, index):
        if atom == _APPLE:
            return _plane(name, dtype, z, meta_bytes)
        layout = Layout(Shape(z.shape.dims[:-1]), Stride(z.stride.steps[:-1]), z.offset + index, 16)
        return _plane("packed" if shared else "meta", dtype, layout, meta_bytes)

    meta = _metadata(n, k, dtype, mode, field("scale", 0),
                     field("bias", 1) if mode == "offset" else None)
    return code, meta, grid, stride


def _records(atom, enk, source_abi, dtype, mode, role, halves, bn, bk):
    e, n, k = enk
    info = ATOM_REGISTRY.get(atom)
    if (not info or source_abi not in info.supported_source_abis or role not in _ROLES
            or mode not in ("offset", "scale_only") or not isinstance(dtype, str) or dtype not in _META
            or not _positive(e, n, k, halves, bn, bk)):
        raise ValueError("invalid atom geometry, role or source ABI")
    expert = source_abi == "expert"
    if (n % (128 if expert else info.requires_n_multiple)
            or k % (256 if expert else info.requires_k_multiple)):
        raise ValueError("incomplete atom or Q4 group")
    pn, pk = n, k
    if atom == _TPU:
        if (bn % 128 or bk % 128 or halves not in (1, 2) or n % halves
                or halves == 2 and (n > bn or role == "down")):
            raise ValueError("invalid panel or fused halves")
        pn, pk = n + (-n % bn), k + (-k % bk)
    elif halves != 1:
        raise ValueError("only TPU panels fuse halves")
    out_dtype = dtype if atom == _APPLE else info.default_meta_dtype
    src, src_meta = _source(n // halves, k, dtype, mode, expert)
    records = []
    for h in range(halves):
        dst, dst_meta, grid, stride = _destination(
            atom, pn // halves, pk, out_dtype, mode, expert, bn, bk, halves, h)
        records.append(RepackRecord(
            ("gate", "up")[h] if halves == 2 else role, (0, e),
            (h * n // halves, 0), (h * pn // halves, 0), (n // halves, k),
            (pn // halves, pk), (e, *grid), src, dst, src_meta, dst_meta, stride, halves))
    return tuple(records)


def _describe(records):
    buffers, planes, transfers = {}, [], []
    for index, record in enumerate(records):
        meta = record.dst_meta
        for role, field in (("codes", record.dst_code), ("scale", meta.scale), ("bias", meta.bias)):
            if field is None:
                continue
            view = field.view
            bits = view.base_layout.unit_bits
            e = record.grid[0]
            buffers[field.storage] = BufferSpec(field.storage, e * view.storage_bits)
            layout = view.base_layout
            if e > 1:
                layout = replace(layout, shape=Shape((e, *layout.shape.dims)),
                                 stride=Stride((view.storage_bits // bits, *layout.stride.steps)))
            group = (1, 1) if role == "codes" else (1, 64)
            planes.append(PlaneSpec(role, index, field.dtype, bits, group, field.storage, layout))
        transfers.append(derive_bit_field_transfer(record.dst_code.view.mapping))
    return tuple(buffers.values()), tuple(planes), tuple(transfers)


def _storage_sizes(buffers):
    return tuple((b.buffer_id, b.storage_bits // 8) for b in buffers)


def build_atom_spec(atom, n, k, *, e=1, bn=None, bk=None, halves=1, meta_dtype=None,
                    source_abi="row_major", mode="offset", role="linear",
                    conversion="exact") -> AtomRepackSpec:
    """Declare the source metadata precision. Hardware half2 targets use FP16."""
    if not isinstance(atom, str) or atom not in ATOM_REGISTRY:
        raise ValueError("unknown atom")
    dtype = ATOM_REGISTRY[atom].default_meta_dtype if meta_dtype is None else meta_dtype
    enk = (e, n, k)
    records = _records(atom, enk, source_abi, dtype, mode, role, halves,
                       1024 if bn is None else bn, 1024 if bk is None else bk)
    buffers, planes, transfers = _describe(records)
    codec = CodecPackLayout("q4_g64", pack_bits=32, scale_dtype=dtype, zero_mode=mode)
    return AtomRepackSpec(atom, codec, enk, source_abi, atom, buffers, planes, records,
                          _storage_sizes(buffers), transfers, conversion)


def validate_atom_spec(spec: AtomRepackSpec) -> None:
    """Check canonical ABI coverage and prove disjoint writes including padding."""
    if (not isinstance(spec, AtomRepackSpec) or not isinstance(spec.atom, str)
            or spec.atom not in ATOM_REGISTRY or not isinstance(spec.codec, CodecPackLayout)
            or not isinstance(spec.logical_enk, tuple) or len(spec.logical_enk) != 3
            or not _positive(*spec.logical_enk, spec.schema_version, spec.packer_version)
            or spec.endian != "little" or not isinstance(spec.target_abi, str) or not spec.target_abi
            or spec.conversion not in ("exact", "explicit_round")
            or not isinstance(spec.records, tuple) or not spec.records
            or not isinstance(spec.buffers, tuple) or not isinstance(spec.planes, tuple)):
        raise ValueError("invalid atom spec")
    dtype, mode = spec.codec.scale_dtype, spec.codec.zero_mode
    if spec.codec != CodecPackLayout("q4_g64", pack_bits=32, scale_dtype=dtype, zero_mode=mode):
        raise ValueError("invalid atom codec")
    for record in spec.records:
        if (not isinstance(record, RepackRecord) or not isinstance(record.grid, tuple)
                or len(record.grid) != 3 or not isinstance(record.padded_nk, tuple)
                or len(record.padded_nk) != 2 or not isinstance(record.valid_nk, tuple)
                or len(record.valid_nk) != 2 or not isinstance(record.src_code, PlaneLayout)
                or not record.src_code.is_injective()
                or any(not isinstance(pair, tuple) or len(pair) != 2
                       or any(type(x) is not int or x < 0 for x in pair)
                       for pair in (record.expert_range, record.src_origin, record.dst_origin))
                or not _positive(*record.grid, *record.padded_nk, *record.valid_nk,
                                 record.halves, record.record_stride_bytes)):
            raise ValueError("invalid record dimensions")
        validate_pad_fill_finite_zero("q4_g64", dtype, record.pad_fill_byte)
    # Reconstruct the required logical partition. This also binds the source
    # swizzle, field offsets, group counts and expert ranges to the declared ABI.
    first = spec.records[0]
    bn = first.padded_nk[0] * first.halves // first.grid[1]
    bk = first.padded_nk[1] // first.grid[2]
    expected = _records(spec.atom, spec.logical_enk, spec.source_abi, dtype, mode,
                        first.role, first.halves, bn, bk)
    if spec.records != expected:
        raise ValueError("overlapping or inconsistent record maps")
    buffers, planes, transfers = _describe(spec.records)
    if (len(spec.buffers) != len(buffers) or spec.storage_sizes != _storage_sizes(buffers)
            or any(not _positive(size) for _, size in spec.storage_sizes)):
        raise ValueError("inconsistent buffer sizes")
    for b, required in zip(spec.buffers, buffers):
        if (not isinstance(b, BufferSpec) or b.buffer_id != required.buffer_id
                or b.storage_bits != required.storage_bits or not _positive(b.storage_bits, b.align_bytes)
                or b.align_bytes & (b.align_bytes - 1)):
            raise ValueError("invalid buffer geometry")
        validate_pad_fill_finite_zero("q4_g64", dtype, b.pad_fill_byte)
    if spec.planes != planes or spec.transfers not in ((), transfers):
        raise ValueError("overlapping or inconsistent plane maps or bit transfers")
    # All records' destination fields, including fused halves, are represented
    # exactly once in planes. Check their images together, across input indices.
    sizes = dict(spec.storage_sizes)
    for p in spec.planes:
        if (not _positive(p.elem_bits, p.bit_parts, *p.group_shape)
                or type(p.input_idx) is not int or type(p.pad_bits) is not int or p.pad_bits
                or not p.mapping.is_injective()
                or (p.mapping.max_index + 1) * p.elem_bits > sizes[p.buffer_id] * 8):
            raise ValueError("invalid plane support")
    for a, b in combinations(spec.planes, 2):
        if a.buffer_id == b.buffer_id and not disjoint_bit_ranges(a.mapping, b.mapping):
            raise ValueError("overlapping plane or record images")


def _strided(buffer, layout, dtype, offset=0):
    """View a single expert, with strides in units of dtype."""
    width = np.dtype(dtype).itemsize
    return np.ndarray(layout.shape.dims, dtype=dtype, buffer=buffer,
                      offset=(layout.offset + offset) * width,
                      strides=tuple(s * width for s in layout.stride.steps))


def _move_codes(words, buffer, layout, transfer, reverse):
    dims, steps = layout.shape.dims, layout.stride.steps
    if steps[-1] == 1 and dims[-1] % 2 == 0 and not any(s % 2 for s in steps[:-1]):
        # The low and high halves stay paired. Copy whole bytes without expanding.
        pairs = Layout(Shape((*dims[:-1], dims[-1] // 2)),
                       Stride((*[s // 2 for s in steps[:-1]], 1)), layout.offset // 2)
        physical = _strided(buffer, pairs, np.uint8)
        logical = words.view(np.uint8).reshape(physical.shape)
        if reverse:
            logical[...] = physical
        else:
            physical[...] = logical
        return

    # Each shift is applied to every occurrence of the same word field.
    # Both destinations start at zero and each field is assigned exactly once.
    outer = transfer.outer_words
    logical = words.reshape(*outer.shape.dims, -1)
    for src, dst in zip(transfer.word_shifts, transfer.dst_word_shifts, strict=True):
        x = logical[..., src // 32]
        y = _strided(buffer, outer, np.uint32, dst // 32)
        if reverse:
            x |= ((y >> (dst % 32)) & 15) << (src % 32)
        else:
            y |= ((x >> (src % 32)) & 15) << (dst % 32)


def _check_zero(data):
    # Check bytes, including the sign bit of floating-point zero.
    if np.any(np.ascontiguousarray(data).view(np.uint8)):
        raise ValueError("nonzero canonical padding")


def _transfer(spec, arrays, storage, reverse):
    e, n, k = spec.logical_enk
    codes, *aux = (a.reshape(e, n, -1) for a in arrays)
    for index, rec in enumerate(spec.records):
        rows, _ = rec.valid_nk
        pn, pk = rec.padded_nk
        sl = slice(rec.src_origin[0], rec.src_origin[0] + rows)
        code, meta = rec.dst_code, rec.dst_meta
        layout = code.view.base_layout
        transfer = spec.transfers[index] if spec.transfers else derive_bit_field_transfer(layout)
        for expert in range(e):
            buf = storage[code.storage][expert]
            words = codes[expert, sl]
            padded = (pn, pk) != (rows, k)
            if padded:
                words = np.zeros((pn, pk // 8), np.uint32)
                if not reverse:
                    words[:rows, :k // 8] = codes[expert, sl]
            _move_codes(words, buf, layout, transfer, reverse)
            if padded and reverse:
                _check_zero(words[rows:])
                _check_zero(words[:rows, k // 8:])
                codes[expert, sl] = words[:rows, :k // 8]

            for field, data in zip((meta.scale, meta.bias), aux):
                raw = storage[field.storage][expert]
                physical = _strided(raw, field.view.base_layout, _META[field.dtype])
                if reverse:
                    logical = physical.reshape(pn, pk // 64)
                    _check_zero(logical[rows:])
                    _check_zero(logical[:rows, k // 64:])
                    data[expert, sl] = logical[:rows, :k // 64]
                else:
                    logical = data[expert, sl]
                    if padded:
                        logical = np.pad(logical, ((0, pn - rows), (0, (pk - k) // 64)))
                    physical[...] = logical.reshape(physical.shape)
            if reverse and meta.bias is None and spec.atom != _APPLE:
                raw = storage[meta.scale.storage][expert]
                _check_zero(_strided(raw, meta.scale.view.base_layout, np.uint16, 1))
            if reverse and spec.atom == _TPU and index == 0:
                # Remaining metadata rows are outside all plane images.
                bk = pk // rec.grid[2]
                bn = pn * rec.halves // rec.grid[1]
                panels = buf.view(np.uint32).reshape(-1, rec.record_stride_bytes // (4 * bn), bn)
                _check_zero(panels[:, bk // 8 + bk // 64:])


def _inputs(spec, inputs):
    names = ("codes", "scale", "bias") if spec.codec.zero_mode == "offset" else ("codes", "scale")
    if isinstance(inputs, Mapping) and set(inputs) == set(names):
        inputs = tuple(inputs[key] for key in names)
    if not isinstance(inputs, (tuple, list)) or len(inputs) != len(names):
        raise ValueError(f"expected {names}")
    e, n, k = spec.logical_enk
    prefix = (n,) if e == 1 else (e, n)
    for i, data in enumerate(inputs):
        if not isinstance(data, np.ndarray) or not data.flags.c_contiguous:
            raise ValueError("expected contiguous NumPy arrays")
        if i == 0:
            if data.dtype not in (np.uint32, np.uint8):
                raise ValueError("expected packed unsigned Q4 words")
            width = k // (2 * data.itemsize)
        else:
            if data.dtype not in _META.values():
                raise ValueError("expected f16, raw bf16 or f32 metadata")
            width = k // 64
        if data.shape != (*prefix, width) and data.shape != (e, n, width):
            raise ValueError("incorrect logical shape")
    if spec.codec.scale_dtype == "f16":
        # Match decode_weights for raw half bits, including unpack_into views.
        return inputs[0], *(x.view(np.float16) if x.dtype == np.uint16 else x for x in inputs[1:])
    return tuple(inputs)


def _packed(spec, packed):
    if not isinstance(packed, Mapping) or set(packed) != set(dict(spec.storage_sizes)):
        raise ValueError("incorrect buffer names")
    result = {}
    e = spec.logical_enk[0]
    for name, size in spec.storage_sizes:
        data = packed[name]
        if not isinstance(data, np.ndarray) or data.dtype != np.uint8 or data.nbytes != size:
            raise ValueError("incorrect packed buffer size or dtype")
        if data.flags.c_contiguous:
            result[name] = data.reshape(e, -1)
        elif (spec.atom == _TPU and data.shape == (e, size // e)
              and data.strides[1] == 1 and data.strides[0] >= size // e):
            # GU and down can occupy adjacent spans in each expert's arena.
            # Keep the expert pitch so writes land in the original allocation.
            result[name] = data
        else:
            raise ValueError("expected contiguous packed spans per expert")
    return result


def _check_io(src, dst):
    if any(not a.flags.writeable for a in dst):
        raise ValueError("read-only destination")
    if any(np.shares_memory(a, b) for a, b in combinations((*src, *dst), 2)):
        raise ValueError("aliased buffers")


def _expert_wire(spec, arrays, reverse=False):
    """Convert between logical words and the SM103 XOR/SfAtom wire ABI.

    The normalized uint32 tuple is the Stage-1 oracle interface. A byte
    source (or unpack_into destination) selects the actual expert wire format.
    Both the XOR and the SfAtom axis exchange are inverted on input.
    """
    e, n, k = spec.logical_enk
    code, *meta = arrays
    sw = spec.records[0].src_code.view.swizzle
    blocks = np.array([sw(i * 128) // 128 for i in range(64)])
    raw = code.reshape(-1, 64, 16)[:, blocks].copy()
    if reverse:
        return (raw.reshape(e, n, k // 2),
                *(x.reshape(e, n // 128, 4, 32, k // 256, 4).transpose(0, 1, 4, 3, 2, 5)
                  .reshape(e, n, k // 64) for x in meta))
    return (raw.view(np.uint32).reshape(e, n, k // 8),
            *(x.reshape(e, n // 128, k // 256, 32, 4, 4).transpose(0, 1, 4, 3, 2, 5)
              .reshape(e, n, k // 64) for x in meta))


def _prepare(spec, arrays):
    if spec.source_abi == "expert" and arrays[0].dtype == np.uint8:
        arrays = _expert_wire(spec, arrays)
    src = spec.codec.scale_dtype
    dst = spec.records[0].dst_meta.scale.dtype
    metadata = []
    for data in arrays[1:]:
        actual = next(name for name, dt in _META.items() if data.dtype == dt)
        if actual != src:
            data = _convert(data, actual, src, spec.conversion)
        metadata.append(_convert(data, src, dst, spec.conversion))
    return (arrays[0].view(np.uint32), *metadata)


def repack_into(spec, source, destination):
    """Write to disjoint preallocated byte buffers, validating before writes."""
    inputs = _inputs(spec, source)
    packed = _packed(spec, destination)
    _check_io(inputs, packed.values())
    arrays = _prepare(spec, inputs)
    for buffer in packed.values():
        buffer.fill(0)
    _transfer(spec, arrays, packed, False)


def pack_atom(spec: AtomRepackSpec, inputs) -> dict[str, np.ndarray]:
    """Pack logical words. Apple identity buffers alias eligible source arrays."""
    arrays = _inputs(spec, inputs)
    if spec.atom == _APPLE:
        _check_io(arrays, ())
        return {name: data.view(np.uint8).reshape(-1)
                for (name, _), data in zip(spec.storage_sizes, _prepare(spec, arrays), strict=True)}
    packed = {name: np.empty(size, np.uint8) for name, size in spec.storage_sizes}
    repack_into(spec, arrays, packed)
    return packed


def unpack_atom(spec: AtomRepackSpec, packed) -> tuple[np.ndarray, ...]:
    """Gather along the forward maps and reject every noncanonical pad bit."""
    buffers = _packed(spec, packed)
    _check_io(buffers.values(), ())
    e, n, k = spec.logical_enk
    prefix = (n,) if e == 1 else (e, n)
    dtype = spec.records[0].dst_meta.scale.dtype
    codes = np.zeros((*prefix, k // 8), np.uint32)
    meta = [np.empty((*prefix, k // 64), _META[dtype])
            for _ in range(2 if spec.codec.zero_mode == "offset" else 1)]
    _transfer(spec, (codes, *meta), buffers, True)
    # Rounding is a forward-only policy. Reject physical fields outside the
    # image of the declared source type so a second pack preserves every bit.
    return (codes, *(_convert(x, dtype, spec.codec.scale_dtype, "exact") for x in meta))


def unpack_into(spec, source, destination):
    """Gather into disjoint logical arrays, optionally restoring expert bytes."""
    arrays = _inputs(spec, destination)
    buffers = _packed(spec, source)
    _check_io(buffers.values(), arrays)
    values = unpack_atom(spec, buffers)
    if arrays[0].dtype == np.uint8:
        if spec.source_abi == "expert":
            values = _expert_wire(spec, (values[0].view(np.uint8), *values[1:]), reverse=True)
        else:
            values = (values[0].view(np.uint8), *values[1:])
    if any(x.dtype != y.dtype for x, y in zip(arrays, values)):
        raise ValueError("incorrect destination dtype")
    for target, data in zip(arrays, values):
        target[...] = data.reshape(target.shape)
