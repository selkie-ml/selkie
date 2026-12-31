"""Stream immutable weight shards into a caller-owned static arena."""
from dataclasses import replace
from typing import Protocol

import numpy as np

from .contracts import require
from .ir import block_scale_dtype
from .numpy_ref import (
    pack_nvfp4_down_aligned, pack_nvfp4_interleaved_gu, unpack_nvfp4_down_aligned,
    unpack_nvfp4_interleaved_gu,
)
from .verifier import verify_model_spec


class StaticArena(Protocol):
    def put(self, name: str, arrays: tuple[np.ndarray, ...]) -> None:
        """Take ownership of a packed shard or copy it into permanent storage."""

    def alias(self, name: str, target: str) -> None: ...
    def seal(self) -> None: ...


def col_panel64(w):
    """[N,K] → [ceil(N/64),K,64]. Write directly to zero-padded output."""
    require(w.ndim == 2 and w.dtype == np.int8, "expected output-major int8 weights")
    n, k = w.shape
    packed = np.zeros(((n + 63) // 64, k, 64), dtype=w.dtype)
    for block, start in enumerate(range(0, n, 64)):
        rows = w[start:start + 64]
        packed[block, :, :len(rows)] = rows.T
    return packed


def nvfp4_packable(w):
    """Interleaved experts have paired gate rows and at most one 128-channel tail."""
    return (len(w.shape) == 3 and w.shape[-1] % 128 == 0
            and (w.repack_role == "moe_nvfp4_down"
                 or w.repack_role == "moe_nvfp4_gu" and w.shape[1] % 2 == 0))


def _pack(w, shard, *, arch=None):
    arrays = shard if type(shard) is tuple else (shard,)
    require(arrays and all(type(a) is np.ndarray and a.flags.c_contiguous and a.flags.aligned
                           for a in arrays), "unaligned or missing weight shard")
    codes, *rest = arrays
    if arch in ("sm100", "sm103") and w.codec in ("nvfp4", "mxfp8"):
        # Dense CUDA uses separate planes with neither expert gains nor swizzling.
        require(len(w.shape) == 2, "CUDA linear weights must be rank two")
        n, k = w.shape
        group, per_word = (16, 8) if w.codec == "nvfp4" else (32, 4)
        block_scale_dtype(w.codec, w.scale_dtype)
        require(w.group_size == group and k % group == 0 and min(n, k) > 0
                and codes.dtype == np.uint32 and codes.shape == (n, k // per_word)
                and len(rest) == 1 and rest[0].dtype == np.uint8 and rest[0].shape == (n, k // group),
                "invalid CUDA block-scaled linear shard")
        scales, = rest
        if w.codec == "nvfp4":
            require(not np.any((scales & 127) == 127), "nonfinite NVFP4 scale")
        else:
            require(not np.any(scales == 255), "nonfinite MXFP8 E8M0 scale")
            # Scan every E4M3FN byte while bounding temporary memory per shard.
            raw = codes.view(np.uint8).reshape(-1)
            for start in range(0, raw.size, 1 << 20):
                require(not np.any((raw[start:start + (1 << 20)] & 127) == 127),
                        "nonfinite MXFP8 code")
        return codes.copy(), scales.copy()
    if w.codec == "w8a8":
        require(codes.shape == w.shape and len(rest) == 1 and rest[0].dtype == np.float32
                and rest[0].shape == w.shape[:-1] and np.isfinite(rest[0]).all(), "invalid W8A8 shard")
        packed = col_panel64(codes)
        for row in {0, len(codes) - 1, min(63, len(codes) - 1), min(64, len(codes) - 1)}:
            require(np.array_equal(packed[row // 64, :, row % 64], codes[row]), "panel inverse")
        return packed, rest[0].copy()
    if w.codec == "nvfp4":
        require(codes.shape == (*w.shape[:-1], w.shape[-1] // 8)
                and len(rest) in (1, 2), "invalid NVFP4 codes")
        scales = rest[0]
        # Both signs of E4M3FN magnitude 127 encode NaN.
        require(scales.dtype == np.uint8 and not np.any((scales & 127) == 127),
                "nonfinite NVFP4 scale")
        if len(rest) == 2:
            require(rest[1].shape == (w.shape[0],) and rest[1].dtype == np.float32
                    and np.isfinite(rest[1]).all(), "invalid global scale")
        gate = w.repack_role == "moe_nvfp4_gu"
        require(nvfp4_packable(w), "invalid NVFP4 expert layout")
        pack, unpack = ((pack_nvfp4_interleaved_gu, unpack_nvfp4_interleaved_gu) if gate else
                        (pack_nvfp4_down_aligned, unpack_nvfp4_down_aligned))
        packed = pack(codes, scales)
        # Sample the layout inverse separately from the full scale check.
        for i in {0, len(packed) // 2, len(packed) - 1}:
            words, factors = unpack(packed[i:i+1])
            require(np.array_equal(words[0], codes[i]) and np.array_equal(factors[0], scales[i]),
                    "NVFP4 inverse")
            del words, factors
        return (packed, rest[1].copy()) if len(rest) == 2 else (packed,)
    if w.codec in ("q4_g64", "mxfp8"):
        per_word = 8 if w.codec == "q4_g64" else 4
        shape = (*w.shape[:-1], w.shape[-1] // w.group_size)
        dtype = np.uint8
        if per_word == 8:
            require(w.scale_dtype in ("float16", "float32", "f32"), "unsupported Q4 scale type")
            dtype = np.float16 if w.scale_dtype == "float16" else np.float32
            if not rest and codes.dtype.kind == "f" and codes.shape == w.shape:
                arrays = pack_q4_g64(codes, scale_dtype=dtype)
                _check_q4(*arrays)
                return arrays
        require(codes.dtype == np.uint32 and codes.shape == (*w.shape[:-1], w.shape[-1] // per_word)
                and len(rest) in ((1, 2) if per_word == 8 else (1,))
                and all(a.shape == shape and a.dtype == dtype
                        for a in rest), "invalid group-quantized shard")
        if per_word == 8:
            _check_q4(*arrays)
        else:
            require(not np.any(rest[0] == 255), "nonfinite MXFP8 E8M0 scale")
    else:
        dtype = {"bf16": np.uint16, "f32": np.float32, "fp16": np.float16, "fp8_e4m3fn": np.uint8}
        require(not rest and codes.shape == w.shape and codes.dtype == dtype[w.codec],
                "weight shape or storage codec mismatch")
    # Caller-owned buffers can be filled with the next shard immediately.
    return tuple(a.copy() for a in arrays)


_SHIFTS = np.arange(0, 32, 4, dtype=np.uint32)


def _quantize(groups, scale_dtype):
    require(np.isfinite(groups).all(), "nonfinite Q4 weights")
    low = groups.min(-1)
    high = groups.max(-1)
    with np.errstate(over="ignore"):
        scale = ((high - low) / 15).astype(scale_dtype)
        bias = low.astype(scale_dtype)
    require(np.isfinite(scale).all() and np.isfinite(bias).all(), "Q4 parameter overflow")
    if scale.dtype == np.float16:
        # A narrow but nonconstant group may occupy fewer than 15 code steps.
        scale[(scale == 0) & (high > low)] = np.finfo(np.float16).smallest_subnormal
    s = scale.astype(np.float32)
    b = bias.astype(np.float32)
    code = np.zeros_like(groups)
    np.divide(groups - b[:, None], s[:, None], out=code, where=s[:, None] != 0)
    np.rint(code, out=code)
    np.clip(code, 0, 15, out=code)

    # A dequantized FP32 endpoint rounds twice (15*s + b). If estimating s
    # again moved it one ULP, restore the neighboring scale only when it
    # exactly reproduces the entire input group. Raw weights use min/max.
    if scale.dtype == np.float32:
        mismatch = (code * s[:, None] + b[:, None] != groups).any(-1)
        for direction in (-np.inf, np.inf):
            neighbor = np.nextafter(s, np.float32(direction), where=s > 0, out=s.copy())
            candidate = (neighbor > 0) & (neighbor * 15 + b == high)
            rows = np.flatnonzero(candidate & mismatch)
            exact = (code[rows] * neighbor[rows, None] + b[rows, None] == groups[rows]).all(-1)
            scale[rows[exact]] = neighbor[rows[exact]]
    else:
        # A large FP16 bias can round by more than half a code step, so the
        # observed extrema need not occupy both endpoint codes on replay.
        rows = np.flatnonzero((s > 0) & (s <= np.abs(b) * np.finfo(np.float16).eps)
                              & (code * s[:, None] + b[:, None] != groups).any(-1))
        if rows.size:
            _recover_half_grid(groups, rows, code, scale, bias)
    packed = np.bitwise_or.reduce(code.astype(np.uint32).reshape(-1, 8, 8) << _SHIFTS, axis=-1)
    return packed, scale, bias


def _recover_half_grid(groups, rows, code, scale, bias):
    """Keep a pre-existing FP16 lattice only if every value is representable."""
    values = groups[rows]
    distinct = 1 + (np.diff(np.sort(values), axis=1) != 0).sum(-1)
    rows = rows[distinct <= 16]
    # The original bias is at most one half-precision step below the
    # rounded minimum. Try largest endpoint codes first.
    for lower in (False, True):
        for end in range(15, 0, -1):
            if not rows.size:
                return
            x = groups[rows]
            b = bias[rows]
            if lower:
                with np.errstate(over="ignore"):
                    b = np.nextafter(b, np.float16(-np.inf))
            b = b.astype(np.float32)
            s = (x.max(-1) - b) / end
            ok = (s > 0) & np.isfinite(s)
            q = np.clip(np.rint((x - b[:, None]) / np.where(ok, s, 1)[:, None]), 0, 15)
            # Each decoded value bounds the scale by its FP32 rounding
            # interval. Intersect these bounds before rounding back to FP16.
            radius = np.abs(np.spacing(x)).astype(np.float64) * .5
            delta = x.astype(np.float64) - b[:, None]
            lo = np.where(q > 0, (delta - radius) / np.maximum(q, 1), 0).max(-1)
            hi = np.where(q > 0, (delta + radius) / np.maximum(q, 1), np.inf).min(-1)
            mid = np.where(ok, (lo + hi) * .5, 0.).astype(np.float16)
            # A boundary tie may round to the adjacent even FP32 value.
            s = mid.astype(np.float32)
            match = ok & (q * s[:, None] + b[:, None] == x).all(-1)
            for direction in (-np.inf, np.inf):
                alt = np.nextafter(mid, np.float16(direction)).astype(np.float32)
                exact = ok & (alt > 0) & (q * alt[:, None] + b[:, None] == x).all(-1)
                s[exact] = alt[exact]
                match |= exact
            found = rows[match]
            code[found], scale[found], bias[found] = q[match], s[match], b[match]
            rows = rows[~match]


def pack_q4_g64(w: np.ndarray, *, scale_dtype=np.float16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unsigned affine groups of 64. Nibble zero occupies the low four bits.

    A constant is represented by its cast bias. Exact recovery of a constant
    therefore requires that it be representable in the selected scale dtype.
    """
    w = np.asarray(w)
    require(w.ndim and w.shape[-1] and w.shape[-1] % 64 == 0 and w.dtype.kind in "fiu",
            "expected a multiple of 64 Q4 channels")
    require(np.dtype(scale_dtype) in (np.dtype("float16"), np.dtype("float32")), "invalid Q4 scale dtype")
    groups = w.reshape(-1, 64)
    words = np.empty((len(groups), 8), np.uint32)
    scales = np.empty(len(groups), scale_dtype)
    biases = np.empty_like(scales)
    # Bound all wide intermediate arrays independently of the expert count.
    for start in range(0, len(groups), 1024):
        part = slice(start, start + 1024)
        words[part], scales[part], biases[part] = _quantize(groups[part].astype(np.float32, copy=False), scale_dtype)
    shape = (*w.shape[:-1], w.shape[-1] // 64)
    return words.reshape(*w.shape[:-1], w.shape[-1] // 8), scales.reshape(shape), biases.reshape(shape)


def unpack_q4_g64(words, scales, biases=None) -> np.ndarray:
    """Decode either affine Q4 or the original unsigned scale-only format."""
    require(words.ndim and words.dtype == np.uint32 and words.shape[-1] % 8 == 0
            and scales.shape == (*words.shape[:-1], words.shape[-1] // 8)
            and scales.dtype in (np.float16, np.float32)
            and (biases is None or biases.shape == scales.shape and biases.dtype == scales.dtype),
            "invalid Q4 layout")
    codes = ((words[..., None] >> _SHIFTS) & 15).reshape(*scales.shape, 64)
    values = codes.astype(np.float32) * scales.astype(np.float32)[..., None]
    if biases is not None:
        values += biases.astype(np.float32)[..., None]
    return values.reshape(*words.shape[:-1], words.shape[-1] * 8)


def _check_q4(words, scales, biases=None):
    """Prove finiteness everywhere and sample the inverse without expanding a layer."""
    require(np.isfinite(scales).all() and (biases is None or np.isfinite(biases).all()),
            "nonfinite Q4 scale or bias")
    groups = words.reshape(-1, 8)
    size = len(groups)
    if scales.dtype == np.float32:
        # A code is at most 15. Only extreme metadata can overflow either
        # FP32 operation. Check the actual codes there in bounded batches.
        limit = np.finfo(np.float32).max
        risk = np.abs(scales.ravel()) > limit / 32
        if biases is not None:
            risk |= np.abs(biases.ravel()) > limit / 2
        rows = np.flatnonzero(risk)
        for start in range(0, len(rows), 1024):
            idx = rows[start:start + 1024]
            bias = None if biases is None else biases.ravel()[idx, None]
            with np.errstate(over="ignore"):
                decoded = unpack_q4_g64(groups[idx], scales.ravel()[idx, None], bias)
            require(np.isfinite(decoded).all(), "nonfinite Q4 inverse")
    ids = sorted({0, size // 2, size - 1, min(63, size - 1), min(64, size - 1)})
    w = groups[ids]
    s = scales.ravel()[ids, None]
    b = None if biases is None else biases.ravel()[ids, None]
    x = unpack_q4_g64(w, s, b)
    nibbles = np.stack([(w >> i) & 15 for i in range(0, 32, 4)], -1).reshape(len(w), 64)
    expected = nibbles.astype(np.float32) * s.astype(np.float32)
    if b is not None:
        expected += b.astype(np.float32)
    require(np.array_equal(x, expected) and np.isfinite(x).all(), "Q4 inverse")


def repack_weights(spec, source, profile, arena: StaticArena):
    """Consume a mapping, loader(name), or ordered iterator of [named] shards.

    The source owns its inputs. The arena may take ownership of each output.
    Host-aware arenas can implement put_host, unified arenas use put for both.
    """
    verify_model_spec(spec)
    # The profile resolves the schedule family in layer two. Lightweight
    # loader descriptors may only provide a key.
    arch = None
    if profile is not None:
        arch = (getattr(profile, "resolved_schedule_arch", None)
                or getattr(profile, "schedule_arch", None) or profile.key.arch)
    require(arch in (None, "apple9", "apple10", "v6e", "v5e", "sm80", "sm100", "sm103"),
            "unsupported static arena layout")
    if callable(source):
        load = source
    elif hasattr(source, "keys"):
        load = source.__getitem__
    else:
        shards = iter(source)

        def load(name):
            value = next(shards, None)
            if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
                require(value[0] == name, "unexpected shard order")
                return value[1]
            return value

    ties = []
    for pack in spec.weight_packs:
        for w in pack.weights:
            if w.tied_to is not None:
                ties.append((w.name, w.tied_to))
                continue
            put = getattr(arena, "put_host", arena.put) if w.placement == "host_ram" else arena.put
            put(w.name, _pack(w, load(w.name), arch=arch))
    for name, target in ties:
        arena.alias(name, target)
    arena.seal()
    layout = "apple_packed" if arch in (None, "apple9", "apple10") else f"{arch}_packed"
    return tuple(replace(pack, layout_tag=layout) for pack in spec.weight_packs)
