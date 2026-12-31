"""Portable numerical fences and storage codecs."""
import numpy as np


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


def swar_e4m3fn_unpack(codes):
    """Decode the sign and magnitude lanes, including signed zero and NaN."""
    codes = np.asarray(codes, dtype=np.uint8)
    mag = (codes & 127).astype(np.uint32)
    sign = (codes.astype(np.uint32) & 128) << np.uint32(24)
    normal = (mag + np.uint32(120 << 3)) << np.uint32(20)
    subnormal = (mag.astype(np.float32) / np.float32(512)).view(np.uint32)
    bits = np.where(mag < 8, subnormal, normal)
    return (sign | np.where(mag == 127, np.uint32(0x7fc00000), bits)).view(np.float32)


def swar_e4m3fn_pack(x):
    """Saturating E4M3FN. Round the discarded 20 mantissa bits to nearest even."""
    x = np.asarray(x, dtype=np.float32)
    sign = (x.view(np.uint32) >> np.uint32(24)) & np.uint32(128)
    mag = np.fmin(np.abs(x), np.float32(448))
    bits = mag.view(np.uint32)
    even = (bits >> np.uint32(20)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7ffff) + even) >> np.uint32(20)
    normal = np.maximum(rounded, np.uint32(120 << 3)) - np.uint32(120 << 3)
    subnormal = np.rint(mag * np.float32(512)).astype(np.uint32)
    code = np.where(mag < 1 / 64, subnormal, normal)
    return (sign | np.where(np.isnan(x), np.uint32(127), code)).astype(np.uint8)


def conv_clip(x, threshold):
    x = np.asarray(x, dtype=np.float32)
    # The square of any finite FP32 value is representable in FP64.
    norm = np.sqrt(np.sum(np.square(x, dtype=np.float64), axis=-1, keepdims=True))
    return bf16_fence_np(x * np.minimum(1., threshold / (norm + 1e-6)))
