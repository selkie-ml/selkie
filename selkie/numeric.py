"""Portable numerical fences and storage codecs."""
from dataclasses import dataclass
from hashlib import blake2b
from math import log2

import numpy as np


# Exponent bias, stored fraction bits and largest finite magnitude.
_FORMATS = {
    "f32": (127, 23, float(np.finfo(np.float32).max)),
    "f16": (15, 10, 65504.),
    "bf16": (127, 7, (2 - 2.**-7) * 2.**127),
    "e4m3fn": (7, 3, 448.),
    "e4m3fnuz": (8, 3, 240.),
}


@dataclass(frozen=True, slots=True)
class FPEnv:
    """Storage and arithmetic contract for a floating-point boundary."""

    storage: str
    compute: str = "f32"
    rounding: str = "rne"
    input_ftz: bool = False
    output_ftz: bool = False
    subnormal_quantum: float | None = None
    rsqrt_mode: str = "ieee"
    fused: bool = False

    def __post_init__(self):
        if self.subnormal_quantum is None and type(self.storage) is str and self.storage in _FORMATS:
            object.__setattr__(self, "subnormal_quantum", 2.**(self.emin - self.mbits))

    @property
    def bias(self) -> int:
        return _FORMATS[self.storage][0]

    @property
    def emin(self) -> int:
        return 1 - self.bias

    @property
    def mbits(self) -> int:
        return _FORMATS[self.storage][1]

    @property
    def max_finite(self) -> float:
        return _FORMATS[self.storage][2]


NumericEnv = FPEnv
IEEE_F32 = FPEnv("f32")
MTL4_F32_FTZ = FPEnv("f32", input_ftz=True, output_ftz=True,
                     subnormal_quantum=2.**-126, rsqrt_mode="ftz")
IEEE_F16 = FPEnv("f16")
ANE_F16 = FPEnv("f16", subnormal_quantum=2.**-16)
BF16 = FPEnv("bf16")
E4M3FN = FPEnv("e4m3fn")
E4M3FNUZ = FPEnv("e4m3fnuz")


def validate_env(env: FPEnv, *, flush_mode="flush") -> None:
    """Reject unsupported arithmetic and grids outside the storage format."""
    if type(flush_mode) is not str or flush_mode not in ("flush", "round"):
        raise ValueError("flush_mode must be 'flush' or 'round'")
    if (type(env) is not FPEnv or type(env.storage) is not str or env.storage not in _FORMATS
            or type(env.compute) is not str or env.compute != "f32"
            or type(env.rounding) is not str or env.rounding != "rne"
            or type(env.rsqrt_mode) is not str or env.rsqrt_mode not in ("ieee", "ftz")
            or any(type(flag) is not bool for flag in (env.input_ftz, env.output_ftz, env.fused))):
        raise ValueError("unsupported floating-point environment")
    q = env.subnormal_quantum
    if (not isinstance(q, (float, np.floating)) or not 2.**(env.emin - env.mbits) <= q <= 2.**env.emin
            or q != 2.**round(log2(q))):
        raise ValueError("invalid subnormal_quantum for storage format")


def precision_env_key(env: FPEnv | None = None) -> bytes:
    """Stable key for an explicit arithmetic contract or an unspecified boundary."""
    digest = blake2b(b"selkie.precision_env.v1\0", digest_size=32)
    if env is None:
        digest.update(b"none")
    else:
        validate_env(env)
        fields = (env.storage, env.compute, env.rounding, str(env.input_ftz), str(env.output_ftz),
                  float(env.subnormal_quantum).hex(), env.rsqrt_mode, str(env.fused))
        digest.update("\0".join(fields).encode("ascii"))
    return digest.digest()


def finite_bits(x):
    return np.asarray(x, np.float32).view(np.uint32) & 0x7f800000 != 0x7f800000


def _check_width(k, rotate):
    alignment = 128 if rotate else 8
    if not 0 < k <= 131072 or k % alignment:
        raise ValueError(f"Expected positive K <= 131072 divisible by {alignment}")


def fwht128_sign(x):
    """Signed orthogonal transform in the FP32 operation order of moe._ROTATE."""
    v = np.asarray(x, dtype=np.float32)
    shape = v.shape
    _check_width(shape[-1], True)
    masks = np.array([0x81c3725b, 0x45ab239d, 0x0379cae5, 0x9bd10687], np.uint32)
    bits = masks >> np.arange(32, dtype=np.uint32)[:, None]
    sign = 1 - 2 * (bits.reshape(128) & 1).astype(np.float32)
    for stride in (1, 2, 4, 8, 16, 32, 64):
        a, b = v.reshape(-1, 2, stride).transpose(1, 0, 2)
        v = np.stack((a + b, a - b), axis=1)
    return (v.reshape(-1, 128) * np.float32(128 ** -0.5) * sign).reshape(shape)


def bf16_fence_np(x):
    """Round to nearest even, retaining NaNs even with a low-only payload."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    even = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7fff) + even) & np.uint32(0xffff0000)
    return np.where(np.isnan(x), np.uint32(0x7fc00000), rounded).view(np.float32)


def _unpack_e4m3(codes, fmt):
    codes = np.asarray(codes, dtype=np.uint8)
    mag = (codes & np.uint8(127)).astype(np.uint32)
    sign = (codes.astype(np.uint32) & np.uint32(128)) << np.uint32(24)
    normal = (mag + np.uint32((127 - fmt.bias) << 3)) << np.uint32(20)
    subnormal = (mag.astype(np.float32) * np.float32(fmt.subnormal_quantum)).view(np.uint32)
    bits = np.where(mag < 8, subnormal, normal)
    nan = codes == 128 if fmt is E4M3FNUZ else mag == 127
    return (sign | np.where(nan, np.uint32(0x7fc00000), bits)).view(np.float32)


def _pack_e4m3(x, fmt):
    """Round directly from the source significand so adjacent values straddle ties."""
    if x.dtype == np.float64:
        word, bias, discarded = np.uint64, 1023, 49
    else:
        word, bias, discarded = np.uint32, 127, 20
    sign = np.signbit(x).astype(np.uint8) << np.uint8(7)
    # Clear signaling NaNs before any float-to-integer conversions.
    nan = np.isnan(x)
    mag = np.minimum(np.where(nan, x.dtype.type(0), np.abs(x)), x.dtype.type(fmt.max_finite))
    bits = mag.view(word)
    even = (bits >> word(discarded)) & word(1)
    rounded = (bits + word((1 << (discarded - 1)) - 1) + even) >> word(discarded)
    offset = word((bias - fmt.bias) << 3)
    normal = np.maximum(rounded, offset) - offset
    subnormal = np.rint(mag / x.dtype.type(fmt.subnormal_quantum)).astype(word)
    code = np.where(mag < 2.**fmt.emin, subnormal, normal).astype(np.uint8)
    if fmt is E4M3FNUZ:
        signed = np.where(code == 0, np.uint8(0), sign | code)
        return np.where(np.isfinite(x), signed, np.uint8(128))
    return sign | np.where(nan, np.uint8(127), code)


def swar_e4m3fn_unpack(codes):
    """Decode E4M3FN, retaining the signs of zero and NaN."""
    return _unpack_e4m3(codes, E4M3FN)


def swar_e4m3fn_pack(x):
    """Saturating FP32 to E4M3FN."""
    return _pack_e4m3(np.asarray(x, dtype=np.float32), E4M3FN)


def swar_e4m3fnuz_unpack(codes):
    """Decode E4M3FNUZ. Only 0x80 encodes NaN and both extrema are finite."""
    return _unpack_e4m3(codes, E4M3FNUZ)


def swar_e4m3fnuz_pack(x):
    """Saturate finite overflow, collapse both zeros and encode nonfinite inputs as 0x80."""
    values = np.asarray(x)
    dtype = np.float64 if values.itemsize > 4 else np.float32
    return _pack_e4m3(values.astype(dtype, copy=False), E4M3FNUZ)


def _flush(x, threshold):
    return np.where(np.abs(x) < threshold, np.copysign(np.float32(0), x), x)


def project_env(x, env: FPEnv, *, flush_mode="flush"):
    """Return FP32 values after input treatment, storage rounding and output FTZ.

    On a coarser subnormal grid, 'flush' drops magnitudes below one quantum.
    'round' uses nearest-even all the way to zero. Neither overrides explicit FTZ.
    """
    validate_env(env, flush_mode=flush_mode)
    # FNUZ distinguishes finite overflow from infinity even for FP64 sources.
    dtype = np.float64 if env.storage == "e4m3fnuz" and np.asarray(x).itemsize > 4 else np.float32
    x = np.asarray(x, dtype=dtype)
    normal = 2.**env.emin
    q = np.float32(env.subnormal_quantum)
    if env.input_ftz:
        x = _flush(x, normal)
    elif q > 2.**(env.emin - env.mbits):
        if flush_mode == "flush":
            x = _flush(x, q)
        # Restrict the division to subnormals to avoid overflow on normal inputs.
        sub = np.abs(x) < normal
        scaled = np.divide(x, q, out=np.zeros_like(x), where=sub)
        x = np.where(sub, np.rint(scaled) * q, x)
    if env.storage == "f16":
        x = x.astype(np.float16).astype(np.float32)
    elif env.storage == "bf16":
        x = bf16_fence_np(x)
    elif env.storage == "e4m3fn":
        x = swar_e4m3fn_unpack(swar_e4m3fn_pack(x))
    elif env.storage == "e4m3fnuz":
        x = swar_e4m3fnuz_unpack(swar_e4m3fnuz_pack(x))
    return _flush(x, normal) if env.output_ftz else x


def rsqrt_env(x, env: FPEnv):
    """Apply the environment on both sides of an FP32 reciprocal square root."""
    x = project_env(x, env)
    if env.rsqrt_mode == "ftz":
        x = _flush(x, 2.**-126)
    with np.errstate(divide="ignore", invalid="ignore"):
        return project_env(np.reciprocal(np.sqrt(x)), env)


def conv_clip(x, threshold):
    x = np.asarray(x, dtype=np.float32)
    # The square of any finite FP32 value is representable in FP64.
    norm = np.sqrt(np.sum(np.square(x, dtype=np.float64), axis=-1, keepdims=True))
    return bf16_fence_np(x * np.minimum(1., threshold / (norm + 1e-6)))
