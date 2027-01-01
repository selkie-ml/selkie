"""Portable weight codec contracts and NumPy reference implementations."""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from ..algebra.fidelity import DEFAULT_APPROX_BUDGET_MBPB, FidelityTier
from ..contracts import require
from ..dsl import (
    DeploymentOverlay, ExecutionCodecLowering, PiecePack, PrecisionContract,
    ProvenanceTag, VisitBinding,
)
from ..ir import ModelSpec
from ..ops import OpKind
from ..verifier import verify_codec_provenance_overlay

__all__ = (
    "NVFP4_PRIOR_CODEC", "U9_ROTATE_MASKS", "U9_LUT4_INT8", "U9_ALPHAS",
    "ODD_UNIFORM_R4_LEVELS", "ODD_UNIFORM_R4_MULTIPLIERS", "ODD_UNIFORM_R4_ALPHAS",
    "CodecCatalogEntry", "CODEC_CATALOG", "model_moe_weight_codecs",
    "build_provenance_guarded_overlay", "gaussian_lloyd_max_lut4_int8", "piece_size",
    "rotate128_np", "unrotate128_np", "sqnr_db", "nvfp4_footprint_bytes",
    "u9_footprint_bytes", "odd_uniform_footprint_bytes", "U9EncodedPiece",
    "OddUniformEncodedPiece", "encode_u9_coarse_lut4_s8", "decode_u9_coarse_lut4_s8_int8",
    "decode_u9_coarse_lut4_s8", "encode_odd_uniform_r4_g16", "decode_odd_uniform_r4_g16_int8",
    "decode_odd_uniform_r4_g16",
)

NVFP4_PRIOR_CODEC = "nvfp4_e2m1_e4m3"
U9_ROTATE_MASKS = (0x81C3725B, 0x45AB239D, 0x0379CAE5, 0x9BD10687)
U9_LUT4_INT8 = (-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127)
U9_ALPHAS = tuple(i / 20.0 for i in range(10, 23))
ODD_UNIFORM_R4_LEVELS = tuple(range(-15, 16, 2))
ODD_UNIFORM_R4_MULTIPLIERS = tuple(range(1, 9))
ODD_UNIFORM_R4_ALPHAS = tuple(round(0.60 + 0.05 * i, 10) for i in range(18))


@dataclass(frozen=True, slots=True)
class CodecCatalogEntry:
    """Execution contract and recorded costs for a particular weight representation."""
    name: str
    target_family: str
    piece_pack: PiecePack
    exec_dtype: Literal["int8_mma", "bf16_mma"]
    exactness_tier: FidelityTier
    requires_prior_codec: str
    payload_bits_per_weight: float
    int_ops_per_weight: float | None
    receipt_gaussian_sqnr_db: float | None
    receipt_heavy_tail_sqnr_db: float | None
    notes: str

    def to_lowering(self, provenance: ProvenanceTag) -> ExecutionCodecLowering:
        require(type(provenance) is ProvenanceTag, "expected a ProvenanceTag")
        return ExecutionCodecLowering(self.name, self.target_family, self.piece_pack,
                                      provenance, self.exec_dtype, self.exactness_tier)


CODEC_CATALOG = MappingProxyType({entry.name: entry for entry in (
    CodecCatalogEntry(
        "u9_coarse_lut4_s8", "expert",
        PiecePack(("u9_coarse_lut4_s8",), 4.0 + 16.0 / 576.0, lut_bytes=16,
                  tile_m_min=16, tile_k_multiple=128, max_kl_mbpb=0.25),
        "int8_mma", FidelityTier.BOUNDED_METRIC, requires_prior_codec="none",
        payload_bits_per_weight=4.0, int_ops_per_weight=3.5,
        receipt_gaussian_sqnr_db=20.459451502683663, receipt_heavy_tail_sqnr_db=20.40842964100996,
        notes=(
            "4.0 nibble payload bpp + 16/576 FP16 P576 coarse scale = 4.027778 bpp "
            "(-10.50% vs 4.500008 bpp NVFP4). Stage-1 timed the full-row FP32 scale layout "
            "at 4.018519 bpp (-10.70% RAM vs NVFP4, 27.84 / 10.50 / 33.41 / 18.10 ms, "
            "670-687 GB/s run-sum)."
        ),
    ),
    CodecCatalogEntry(
        "odd_uniform_r4_g16", "expert",
        PiecePack(("odd_uniform_r4_g16",), 4.0 + 3.0 / 16.0 + 16.0 / 576.0,
                  tile_m_min=16, tile_k_multiple=128, max_kl_mbpb=0.25),
        "int8_mma", FidelityTier.BOUNDED_METRIC, requires_prior_codec="none",
        payload_bits_per_weight=4.0, int_ops_per_weight=1.5625,
        receipt_gaussian_sqnr_db=21.842, receipt_heavy_tail_sqnr_db=21.893,
        notes=(
            "Symmetric odd-uniform 16-level grid {-15,-13,..,-1,+1,..,+15} scaled by m in "
            "{1..8} per g=16 group (max |q|=120 <= 127). 4.0 payload bpp + 3/16 multiplier "
            "bpp + 16/576 FP16 P576 scale = 4.215278 bpp (-6.33% vs 4.500008 bpp NVFP4). "
            "25/16 = 1.5625 int ops/wt."
        ),
    ),
    CodecCatalogEntry(
        "map162_nvfp4_int8", "expert",
        PiecePack(("map162_nvfp4_int8",), 4.5, lut_bytes=1296, is_lossless_repack=False,
                  tile_m_min=16, tile_k_multiple=16, max_kl_mbpb=0.25),
        "int8_mma", FidelityTier.BOUNDED_METRIC, requires_prior_codec=NVFP4_PRIOR_CODEC,
        payload_bits_per_weight=4.0, int_ops_per_weight=None,
        receipt_gaussian_sqnr_db=None, receipt_heavy_tail_sqnr_db=None,
        notes=(
            "A 162 x 8 uint8 LUT rounds scaled E2M1 magnitudes to row-scaled INT8. "
            "This lossy NVFP4 recoding requires calibration and explicit opt-in. "
            "4.5 bpp source weight stream (8.0 bpp unpacked int8 MMA staging)."
        ),
    ),
    CodecCatalogEntry(
        "bf16_nax_nvfp4", "expert",
        PiecePack(("bf16_nax_nvfp4",), 4.5, is_lossless_repack=True,
                  tile_m_min=16, tile_k_multiple=64),
        "bf16_mma", FidelityTier.REAL_EXACT_BOUNDED_FP, requires_prior_codec=NVFP4_PRIOR_CODEC,
        payload_bits_per_weight=4.0, int_ops_per_weight=None,
        receipt_gaussian_sqnr_db=None, receipt_heavy_tail_sqnr_db=None,
        notes="Zero-repack native nvfp4_e2m1_e4m3 -> bf16_mma, lut_bytes=0.",
    ),
)})


_UNQUANTIZED_ORIGIN_DTYPES = frozenset((
    "bf16", "bfloat16", "fp16", "float16", "f32", "float32", "f64", "float64",
))
_UNQUANTIZED_WEIGHT_CODECS = frozenset(("bf16", "fp16", "f32", "f64"))


def _resolve_weight_codec(name: str, by_name: dict, by_alias: dict) -> str:
    """Resolve tied_to and alias_group links and reject contradictory codecs."""
    seen: set[str] = set()
    codecs: set[str] = set()
    stack = [name]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        matches = by_name.get(current, ())
        require(len(matches) == 1, f"missing or duplicate GroupedMoE weight {current!r}")
        weight = matches[0]
        codecs.add(weight.codec)
        if weight.tied_to is not None:
            require(weight.tied_to in by_name, f"missing tied_to target {weight.tied_to!r}")
            stack.append(weight.tied_to)
        if weight.alias_group:
            for peer in by_alias.get(weight.alias_group, ()):
                stack.append(peer.name)
    require(len(codecs) == 1, f"contradictory aliased weight codecs for {name!r}: {sorted(codecs)}")
    return next(iter(codecs))


def model_moe_weight_codecs(
    model: ModelSpec, *, visit_span: tuple[int, int] | None = None,
) -> frozenset[str]:
    """Read storage codecs from the weights referenced by the selected expert operations."""
    require(type(model) is ModelSpec, "expected a model specification")
    if visit_span is None:
        ops = model.ops
    else:
        require(type(visit_span) is tuple and len(visit_span) == 2
                and all(type(i) is int for i in visit_span)
                and 0 <= visit_span[0] < visit_span[1] <= len(model.visits), "invalid model visit span")
        start, stop = visit_span
        ops = tuple(op for visit in model.visits[start:stop] for op in visit.ops)
    by_name: dict[str, list] = {}
    by_alias: dict[str, list] = {}
    for pack in model.weight_packs:
        for weight in pack.weights:
            by_name.setdefault(weight.name, []).append(weight)
            if weight.alias_group:
                by_alias.setdefault(weight.alias_group, []).append(weight)
    resolved: set[str] = set()
    for op in ops:
        require(type(op.op) is OpKind, f"invalid op kind {op.op!r}; expected OpKind enum")
        if op.op is not OpKind.GroupedMoE:
            continue
        require(bool(op.weights), f"GroupedMoE op {op.op_id!r} has no weights")
        op_codecs = {_resolve_weight_codec(wname, by_name, by_alias) for wname in op.weights}
        attrs = dict(op.attrs)
        if "codec" in attrs:
            require(op_codecs == {attrs["codec"]},
                    f"GroupedMoE op {op.op_id!r} codec attr {attrs['codec']!r} contradicts weights {sorted(op_codecs)}")
        resolved.update(op_codecs)
    return frozenset(resolved)


def build_provenance_guarded_overlay(
    model: ModelSpec | None,
    codec_name: str,
    provenance: ProvenanceTag,
    *,
    precision: PrecisionContract | None = None,
    visit_span: tuple[int, int] | None = None,
    prefix_class: Literal["any", "shared_prefix", "private_stream"] = "any",
    role: str = "default",
    allow_mixed_private: bool = True,
    max_lossy_kl_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB,
    allow_model_free: bool = False,
) -> DeploymentOverlay:
    """Verify the deployment policy, then check its lineage against the selected expert weights."""
    require(type(allow_model_free) is bool, "allow_model_free must be boolean")
    require(model is None or type(model) is ModelSpec, "expected a model specification")
    require(model is not None or allow_model_free,
            "model is required to guard codec provenance against actual expert weights")
    require(type(codec_name) is str, "expected a codec name")
    require(codec_name in CODEC_CATALOG, f"unknown codec {codec_name!r}")
    if visit_span is None:
        require(prefix_class == "any" and role == "default",
                "prefix_class and role require an explicit visit_span")
    entry = CODEC_CATALOG[codec_name]
    lowering = entry.to_lowering(provenance)
    bindings = () if visit_span is None else (
        VisitBinding(visit_span, lowering.target_family, lowering.lowering_id,
                     prefix_class=prefix_class, role=role),
    )
    if precision is None:
        if entry.piece_pack.is_lossless_repack:
            precision = PrecisionContract(inherit_model_codecs=True)
        else:
            precision = PrecisionContract("opt_in_quality_gated", max_kl_mbpb=entry.piece_pack.max_kl_mbpb)
    overlay = DeploymentOverlay(precision=precision, codec_lowerings=(lowering,), visit_bindings=bindings)
    verify_codec_provenance_overlay(overlay, model=model, allow_mixed_private=allow_mixed_private,
                                    max_lossy_kl_mbpb=max_lossy_kl_mbpb)
    require(provenance.prior_codec == entry.requires_prior_codec,
            f"{codec_name} requires prior_codec={entry.requires_prior_codec!r}, got {provenance.prior_codec!r}")
    origin = provenance.origin_dtype.lower()
    if entry.requires_prior_codec == "none":
        require(origin in _UNQUANTIZED_ORIGIN_DTYPES,
                f"{codec_name} requires unquantized origin_dtype, got {provenance.origin_dtype!r}")
        require(not provenance.repack_chain,
                f"{codec_name} with prior_codec='none' forbids nonempty repack_chain {provenance.repack_chain!r}")
    else:
        require(origin in _UNQUANTIZED_ORIGIN_DTYPES | {entry.requires_prior_codec},
                f"{codec_name} invalid origin_dtype {provenance.origin_dtype!r} for prior_codec={entry.requires_prior_codec!r}")
    if model is not None:
        codecs = model_moe_weight_codecs(model, visit_span=visit_span)
        require(codecs, "no GroupedMoE weights in the selected scope")
        if entry.requires_prior_codec == NVFP4_PRIOR_CODEC:
            if visit_span is not None:
                require(codecs == {"nvfp4"},
                        f"{codec_name} explicit visit_span requires homogeneous nvfp4 experts, got {sorted(codecs)}")
            else:
                require("nvfp4" in codecs, f"{codec_name} requires nvfp4 expert weights in the selected scope")
        else:
            require(codecs <= _UNQUANTIZED_WEIGHT_CODECS,
                    f"{codec_name} requires unquantized expert weights, got {sorted(codecs)}")
    return overlay


def gaussian_lloyd_max_lut4_int8() -> tuple[int, ...]:
    """Solve the symmetric unit normal Lloyd–Max equations, then quantize to int8."""
    levels = np.linspace(0.15, 2.7, 8)
    for _ in range(1024):
        edges = (0.0, *((levels[1:] + levels[:-1]) / 2), math.inf)
        density = [math.exp(-x * x / 2) / math.sqrt(2 * math.pi) for x in edges]
        survival = [0.5 * math.erfc(x / math.sqrt(2)) for x in edges]
        # For a normal density, integrating x * pdf(x) gives -pdf(x).
        updated = np.diff(density) / np.diff(survival)
        if np.max(np.abs(updated - levels)) < 1e-12:
            break
        levels = updated
    positive = tuple(map(int, np.rint(updated * (127 / updated[-1]))))
    return tuple(-x for x in reversed(positive)) + positive


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def piece_size(k: int, target: int = 576) -> int:
    """Choose a scale interval along the last axis, independent of rotation blocks."""
    k = _positive_int(k, "k")
    target = _positive_int(target, "target")
    if k % target == 0:
        return target
    # A multiple of 128 can divide k only if k is itself a multiple of 128.
    return k


def _finite_array(x, dtype=np.float32) -> np.ndarray:
    if np.iscomplexobj(x):
        raise ValueError("expected real values")
    a = np.asarray(x, dtype=dtype)
    if not a.ndim or not a.size or not np.isfinite(a).all():
        raise ValueError("expected a nonempty finite array with at least one axis")
    return a


def _transform128(x, inverse: bool) -> np.ndarray:
    v = _finite_array(x, np.float64)
    shape = v.shape
    if shape[-1] % 128:
        raise ValueError("rotation requires a row width divisible by 128")
    bits = np.array(U9_ROTATE_MASKS, np.uint32) >> np.arange(32, dtype=np.uint32)[:, None]
    signs = 1 - 2 * (bits.ravel() & 1).astype(np.float64)
    signed_scale = signs * (128.0 ** -0.5)
    if inverse:
        v = v.reshape(-1, 128) * signed_scale
    for stride in (1, 2, 4, 8, 16, 32, 64):
        a, b = v.reshape(-1, 2, stride).transpose(1, 0, 2)
        v = np.stack((a + b, a - b), axis=1)
    if not inverse:
        v = v.reshape(-1, 128) * signed_scale
    with np.errstate(over="raise", invalid="raise"):
        try:
            out = v.reshape(shape).astype(np.float32)
        except FloatingPointError as exc:
            raise ValueError("rotation produced nonfinite FP32 values") from exc
    if not np.isfinite(out).all():
        raise ValueError("rotation produced nonfinite FP32 values")
    return out


def rotate128_np(x) -> np.ndarray:
    """Apply the orthonormal Hadamard transform then interleaved signs in FP32."""
    return _transform128(x, False)


def unrotate128_np(y) -> np.ndarray:
    """Undo the signs before the inverse Hadamard butterflies."""
    return _transform128(y, True)


def sqnr_db(ref, approx) -> float:
    """Return 10 log10 of signal energy divided by reconstruction error energy."""
    ref, approx = _finite_array(ref, np.float64), _finite_array(approx, np.float64)
    if ref.shape != approx.shape:
        raise ValueError("SQNR requires matching shapes")
    signal = np.sum(np.square(ref))
    noise = np.sum(np.square(ref - approx))
    if signal == 0:
        return 0.0 if noise == 0 else -math.inf
    return math.inf if noise == 0 else 10 * math.log10(signal / noise)


def _scale_type(scale_dtype: str) -> np.dtype:
    if not isinstance(scale_dtype, str) or scale_dtype not in ("float16", "float32"):
        raise ValueError("scale_dtype must be 'float16' or 'float32'")
    return np.dtype(scale_dtype)


def _piece_width(k: int, width: int, alignment: int) -> int:
    width = _positive_int(width, "piece_width")
    if width % alignment or k % width:
        raise ValueError(f"piece_width must divide the row width and be a multiple of {alignment}")
    return width


def _group16(group_size: int) -> int:
    if _positive_int(group_size, "group_size") != 16:
        raise ValueError("group_size must be 16")
    return 16


def nvfp4_footprint_bytes(n_elems: int, *, n_experts: int = 1, outer_fp32_per_expert: int = 2) -> int:
    """Count four-bit values, one byte per group of 16 and outer FP32 scales."""
    n = _positive_int(n_elems, "n_elems")
    if n % 16:
        raise ValueError("n_elems must be divisible by 16")
    experts = _positive_int(n_experts, "n_experts")
    outer = outer_fp32_per_expert
    if isinstance(outer, bool) or not isinstance(outer, (int, np.integer)) or outer < 0:
        raise ValueError("outer_fp32_per_expert must be a nonnegative integer")
    return n // 2 + n // 16 + 4 * experts * int(outer)


def u9_footprint_bytes(n_elems: int, *, n_rows: int = 1, piece_width: int | None = None,
                       scale_dtype: str = "float16") -> int:
    """Count packed indices with one scale per piece (defaulting to piece_size(k))."""
    n = _positive_int(n_elems, "n_elems")
    rows = _positive_int(n_rows, "n_rows")
    if n % rows:
        raise ValueError("n_rows must divide n_elems")
    k = n // rows
    width = _piece_width(k, piece_size(k) if piece_width is None else piece_width, 8)
    return n // 2 + n // width * _scale_type(scale_dtype).itemsize


def odd_uniform_footprint_bytes(n_elems: int, *, n_rows: int = 1, group_size: int = 16,
                                piece_width: int | None = 576,
                                scale_dtype: str = "float16") -> int:
    """Count packed nibbles, one flat three-bit stream and piece scales."""
    n = _positive_int(n_elems, "n_elems")
    rows = _positive_int(n_rows, "n_rows")
    if n % rows:
        raise ValueError("n_rows must divide n_elems")
    k = n // rows
    group = _group16(group_size)
    width = _piece_width(k, piece_size(k) if piece_width is None else piece_width, group)
    return n // 2 + (3 * (n // group) + 7) // 8 + n // width * _scale_type(scale_dtype).itemsize


def _freeze_copy(array: np.ndarray) -> np.ndarray:
    if not isinstance(array, np.ndarray):
        raise ValueError("expected a NumPy array")
    frozen = array.copy() if array.flags.writeable else array
    if frozen.flags.writeable:
        frozen.setflags(write=False)
    return frozen


@dataclass(frozen=True, slots=True)
class U9EncodedPiece:
    """Eight low-nibble-first LUT indices per word and one scale per piece."""

    words: np.ndarray
    scales: np.ndarray
    orig_shape: tuple[int, ...]
    piece_width: int
    rotated: bool
    scale_mode: str

    def __post_init__(self):
        object.__setattr__(self, "words", _freeze_copy(self.words))
        object.__setattr__(self, "scales", _freeze_copy(self.scales))
        shape, width = _validate_piece(self, 8)
        if self.scale_mode != _scale_mode(shape[-1], width):
            raise ValueError("invalid scale_mode")
        if self.words.shape != (*shape[:-1], shape[-1] // 8) or self.words.dtype != np.uint32:
            raise ValueError("invalid packed word shape or dtype")

    @property
    def nbytes(self) -> int:
        return self.words.nbytes + self.scales.nbytes

    @property
    def bits_per_weight(self) -> float:
        return 8 * self.nbytes / math.prod(self.orig_shape)


@dataclass(frozen=True, slots=True)
class OddUniformEncodedPiece:
    """Two levels per byte with a separate three-bit multiplier per group."""

    packed_nibbles: np.ndarray
    packed_multipliers: np.ndarray
    scales: np.ndarray
    orig_shape: tuple[int, ...]
    piece_width: int
    group_size: int
    rotated: bool

    def __post_init__(self):
        object.__setattr__(self, "packed_nibbles", _freeze_copy(self.packed_nibbles))
        object.__setattr__(self, "packed_multipliers", _freeze_copy(self.packed_multipliers))
        object.__setattr__(self, "scales", _freeze_copy(self.scales))
        group_size = _group16(self.group_size)
        shape, _ = _validate_piece(self, group_size)
        if self.packed_nibbles.shape != (*shape[:-1], shape[-1] // 2) or self.packed_nibbles.dtype != np.uint8:
            raise ValueError("invalid packed nibble shape or dtype")
        _unpack_3bit(self.packed_multipliers, math.prod(shape) // group_size)

    @property
    def nbytes(self) -> int:
        return self.packed_nibbles.nbytes + self.packed_multipliers.nbytes + self.scales.nbytes

    @property
    def bits_per_weight(self) -> float:
        return 8 * self.nbytes / math.prod(self.orig_shape)


def _pieces(weights, piece_width, alignment, rotate):
    if not isinstance(rotate, bool):
        raise ValueError("rotate must be boolean")
    # Rotation crosses scale boundaries when pieces are 576 elements wide.
    x = rotate128_np(weights) if rotate else _finite_array(weights)
    k = x.shape[-1]
    width = _piece_width(k, piece_size(k) if piece_width is None else piece_width, alignment)
    return x.reshape(-1, width), x.shape


def _candidate_scales(base, alphas, dtype):
    try:
        values = tuple(alphas)
    except TypeError as exc:
        raise ValueError("alphas must be a nonempty sequence") from exc
    if not values or any(isinstance(a, bool) or not isinstance(a, (int, float, np.integer, np.floating))
                         or not math.isfinite(a) or a <= 0 for a in values):
        raise ValueError("alphas must be nonempty, finite and positive")
    for alpha in values:
        # Score exactly the scale that would be stored, including FP16 rounding.
        try:
            with np.errstate(over="raise", invalid="raise"):
                scale = (base * np.float64(alpha)).astype(dtype).astype(np.float64)
        except FloatingPointError as exc:
            raise ValueError("scale is out of range for scale_dtype") from exc
        if not np.isfinite(scale).all():
            raise ValueError("scale is out of range for scale_dtype")
        yield scale


def _scale_mode(k, width):
    if width == 576:
        return "p576"
    return "row" if width == k else f"p{width}"


def encode_u9_coarse_lut4_s8(weights, *, piece_width: int | None = None, rotate: bool = True,
                             scale_dtype: str = "float16", alphas=U9_ALPHAS) -> U9EncodedPiece:
    """Fit one scale and nearest signed LUT entries per piece."""
    dtype = _scale_type(scale_dtype)
    pieces, shape = _pieces(weights, piece_width, 8, rotate)
    pieces64 = pieces.astype(np.float64)
    count, width = pieces64.shape
    lut = np.asarray(U9_LUT4_INT8, np.float64)
    midpoints = (lut[1:] + lut[:-1]) / 2
    base = np.max(np.abs(pieces64), axis=1) / 127.0
    nonzero = np.any(pieces64 != 0, axis=1)
    scales = np.zeros(count, dtype=dtype)
    indices = np.zeros(pieces64.shape, np.uint8)
    best = np.full(count, np.inf, np.float64)
    for scale in _candidate_scales(base, alphas, dtype):
        normalized = pieces64 / np.where(scale > 0, scale, 1.0)[:, None]
        codes = np.searchsorted(midpoints, normalized)
        with np.errstate(over="raise", invalid="raise"):
            error = np.square(pieces64 - lut[codes] * scale[:, None]).sum(axis=1)
        improve = error < best
        best[improve] = error[improve]
        scales[improve] = scale[improve]
        indices[improve] = codes[improve]
    if not np.isfinite(scales).all() or (nonzero & (scales <= 0)).any() or not np.isfinite(best[nonzero]).all():
        raise ValueError("no finite positive candidate scale for nonzero piece")
    indices[scales == 0] = 0
    shifts = 4 * np.arange(8, dtype=np.uint32)
    words = np.bitwise_or.reduce(indices.reshape(-1, 8) << shifts, axis=1)
    k = shape[-1]
    return U9EncodedPiece(words.reshape(*shape[:-1], k // 8),
                          scales.reshape(*shape[:-1], k // width), shape, width, rotate,
                          _scale_mode(k, width))


def _validate_piece(encoded, alignment):
    shape = encoded.orig_shape
    if not isinstance(shape, tuple) or not shape:
        raise ValueError("orig_shape must be a nonempty tuple")
    for dim in shape:
        _positive_int(dim, "dimension")
    k = shape[-1]
    if not isinstance(encoded.rotated, bool) or (encoded.rotated and k % 128):
        raise ValueError("invalid rotation metadata")
    width = _piece_width(k, encoded.piece_width, alignment)
    scales = encoded.scales
    if scales.shape != (*shape[:-1], k // width) or scales.dtype not in (np.float16, np.float32):
        raise ValueError("invalid scale shape or dtype")
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("scales must be finite and nonnegative")
    return shape, width


def decode_u9_coarse_lut4_s8_int8(encoded: U9EncodedPiece) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the int8 lookup values and FP32 piece scales without unrotating."""
    shape, width = _validate_piece(encoded, 8)
    if encoded.scale_mode != _scale_mode(shape[-1], width):
        raise ValueError("invalid scale_mode")
    words = encoded.words
    if words.shape != (*shape[:-1], shape[-1] // 8) or words.dtype != np.uint32:
        raise ValueError("invalid packed word shape or dtype")
    shifts = 4 * np.arange(8, dtype=np.uint32)
    codes = (words[..., None] >> shifts) & 15
    return np.asarray(U9_LUT4_INT8, np.int8)[codes].reshape(shape), encoded.scales.astype(np.float32)


def _dequantize(q, scales, rotated, unrotate):
    if not isinstance(unrotate, bool):
        raise ValueError("unrotate must be boolean")
    x = (q.reshape(scales.size, -1) * scales.reshape(-1, 1)).reshape(q.shape)
    return unrotate128_np(x) if rotated and unrotate else x


def decode_u9_coarse_lut4_s8(encoded: U9EncodedPiece, *, unrotate: bool = False) -> np.ndarray:
    """Reconstruct FP32 weights in the stored basis or in the original basis."""
    return _dequantize(*decode_u9_coarse_lut4_s8_int8(encoded), encoded.rotated, unrotate)


def _pack_3bit(codes: np.ndarray) -> np.ndarray:
    """Pack consecutive unsigned three-bit codes, least significant bit first."""
    bits = (codes.reshape(-1, 1) >> np.arange(3, dtype=np.uint8)) & 1
    return np.packbits(bits, bitorder="little")


def _unpack_3bit(packed: np.ndarray, count: int) -> np.ndarray:
    """Read a tight stream of three-bit codes and reject noncanonical padding."""
    bit_count = 3 * count
    if packed.shape != ((bit_count + 7) // 8,) or packed.dtype != np.uint8:
        raise ValueError("invalid packed multiplier shape or dtype")
    bits = np.unpackbits(packed, bitorder="little")
    if bits[bit_count:].any():
        raise ValueError("nonzero multiplier padding bits")
    return bits[:bit_count].reshape(-1, 3) @ np.array([1, 2, 4], np.uint8)


def encode_odd_uniform_r4_g16(weights, *, piece_width: int | None = None, group_size: int = 16,
                              rotate: bool = True, scale_dtype: str = "float16",
                              alphas=ODD_UNIFORM_R4_ALPHAS) -> OddUniformEncodedPiece:
    """Search piece scales, choosing the minimum-error integer gain per group."""
    dtype = _scale_type(scale_dtype)
    group_size = _group16(group_size)
    pieces, shape = _pieces(weights, piece_width, group_size, rotate)
    pieces64 = pieces.astype(np.float64)
    count, width = pieces64.shape
    groups = pieces64.reshape(count, -1, group_size)
    nonzero = np.any(pieces64 != 0, axis=1)
    # The odd levels have mean square 85, and the mean multiplier is 4.5.
    base = np.sqrt(np.mean(pieces64 ** 2, axis=1)) / (math.sqrt(85) * 4.5)
    gains = np.asarray(ODD_UNIFORM_R4_MULTIPLIERS, np.float64)
    scales = np.zeros(count, dtype=dtype)
    indices = np.zeros(groups.shape, np.uint8)
    multipliers = np.zeros(groups.shape[:-1], np.uint8)
    best = np.full(count, np.inf, np.float64)
    for scale in _candidate_scales(base, alphas, dtype):
        steps = scale[:, None, None, None] * gains[:, None]
        x = groups[:, :, None, :]
        codes = np.clip(np.rint((x / np.where(steps > 0, steps, 1.0) + 15.0) / 2.0), 0, 15)
        q = (2.0 * codes - 15.0) * gains[:, None]
        with np.errstate(over="raise", invalid="raise"):
            residual = x - q * scale[:, None, None, None]
            errors = np.sum(residual ** 2, axis=-1)
        chosen = np.argmin(errors, axis=-1)
        error = np.min(errors, axis=-1).sum(axis=1)
        improve = error < best
        best[improve] = error[improve]
        scales[improve] = scale[improve]
        multipliers[improve] = chosen[improve]
        selected = np.take_along_axis(codes, chosen[..., None, None], axis=2)
        indices[improve] = selected[improve, :, 0, :]
    if not np.isfinite(scales).all() or (nonzero & (scales <= 0)).any() or not np.isfinite(best[nonzero]).all():
        raise ValueError("no finite positive candidate scale for nonzero piece")
    indices[scales == 0] = 0
    multipliers[scales == 0] = 0
    codes = indices.reshape(shape)
    nibbles = codes[..., ::2] | (codes[..., 1::2] << 4)
    packed = _pack_3bit(multipliers)
    return OddUniformEncodedPiece(nibbles, packed, scales.reshape(*shape[:-1], shape[-1] // width),
                                  shape, width, group_size, rotate)


def decode_odd_uniform_r4_g16_int8(encoded: OddUniformEncodedPiece) -> tuple[np.ndarray, np.ndarray]:
    """Unpack signed odd levels and apply gains before returning the FP32 scales."""
    group_size = _group16(encoded.group_size)
    shape, _ = _validate_piece(encoded, group_size)
    nibbles, packed = encoded.packed_nibbles, encoded.packed_multipliers
    if nibbles.shape != (*shape[:-1], shape[-1] // 2) or nibbles.dtype != np.uint8:
        raise ValueError("invalid packed nibble shape or dtype")
    gains = 1 + _unpack_3bit(packed, math.prod(shape) // group_size)
    codes = np.stack((nibbles & 15, nibbles >> 4), axis=-1)
    levels = np.asarray(ODD_UNIFORM_R4_LEVELS, np.int8)[codes].reshape(-1, group_size)
    q = levels * gains.astype(np.int8)[:, None]
    return q.reshape(shape), encoded.scales.astype(np.float32)


def decode_odd_uniform_r4_g16(encoded: OddUniformEncodedPiece, *, unrotate: bool = False) -> np.ndarray:
    """Reconstruct FP32 weights in the stored basis or in the original basis."""
    return _dequantize(*decode_odd_uniform_r4_g16_int8(encoded), encoded.rotated, unrotate)
