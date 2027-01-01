"""Portable numerical fences and storage codecs."""
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from hashlib import blake2b
from math import copysign, inf, isfinite, ldexp, log2, nextafter

import numpy as np


# Exponent bias, stored fraction bits and largest finite magnitude.
_FORMATS = {
    "f32": (127, 23, float(np.finfo(np.float32).max)),
    "f16": (15, 10, 65504.),
    "bf16": (127, 7, (2 - 2.**-7) * 2.**127),
    "e4m3fn": (7, 3, 448.),
    "e4m3fnuz": (8, 3, 240.),
}


UNRESOLVED_ENV_STATUS = "UNRESOLVED_ENV"
UNRESOLVED_ENV_EXIT_CODE = 5


class EnvResolution(str, Enum):
    RESOLVED = "RESOLVED"
    INTERVAL = "INTERVAL"
    UNRESOLVED_ENV = UNRESOLVED_ENV_STATUS


@dataclass(frozen=True, slots=True)
class Format:
    name: str
    p: int
    emin: int
    max_finite: float

    def __post_init__(self):
        if (type(self.p) is not int or self.p < 1 or type(self.emin) is not int
                or not isfinite(self.max_finite) or self.max_finite < 2.**self.emin):
            raise ValueError("invalid floating format")

    @classmethod
    def from_env(cls, env):
        return cls(env.storage, env.mbits + 1, env.emin, env.max_finite)


@dataclass(frozen=True, slots=True)
class Accumulator:
    p: int = 24
    chunk: int = 1
    spills: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Stage:
    """Scalar node. Arguments index inputs followed by earlier stage outputs."""
    op: str
    args: tuple[int, ...] = ()
    local_error: float = 0.
    rounded: bool = True


def Theta_interval(p_min: int, p_max: int) -> tuple[int, int]:
    """Inclusive range of extra accumulator bits shared across all stages."""
    if type(p_min) is not int or type(p_max) is not int or not 0 <= p_min <= p_max <= 1024:
        raise ValueError("invalid precision interval")
    return p_min, p_max


Theta_open = None


@dataclass(frozen=True, slots=True)
class MachineSpec:
    """ISA, formats, contractions, graph, accumulator, rounding, denormals,
    exceptions, intrinsic error and shared extra precision. None means open.
    """
    iota: str = "portable"
    F: tuple[Format, ...] = ()
    C: tuple[int, ...] = ()
    G: tuple[Stage, ...] = ()
    A: Accumulator = Accumulator()
    R: str = "rne"
    D: tuple[bool, bool, float] | None = None
    X: str = "storage"
    U: float = 0.
    Theta: tuple[int, int] | None = (0, 0)

    def __post_init__(self):
        if self.Theta is not None:
            Theta_interval(*self.Theta)
        if (not self.iota or self.R != "rne" or self.X != "storage"
                or not isfinite(self.U) or self.U < 0
                or type(self.A.p) is not int or not 1 <= self.A.p <= 1024
                or type(self.A.chunk) is not int or self.A.chunk < 1
                or any(i < 0 or i >= len(self.G) for i in self.A.spills)
                or any(i < 0 or i >= len(self.G) or self.G[i].op != "fma" for i in self.C)):
            raise ValueError("unsupported machine")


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
    machine: MachineSpec | None = field(default=None, kw_only=True)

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

    @property
    def resolution(self) -> EnvResolution:
        theta = self.machine.Theta if self.machine else (0, 0)
        if theta is None:
            return EnvResolution.UNRESOLVED_ENV
        return EnvResolution.INTERVAL if theta[0] != theta[1] else EnvResolution.RESOLVED

    @property
    def accumulator_bits(self) -> int:
        if self.machine is None:
            return self.mbits + 1
        if self.machine.Theta is None:
            raise ValueError(UNRESOLVED_ENV_STATUS)
        return self.machine.A.p + self.machine.Theta[0]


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
    m = env.machine
    if m is not None and (type(m) is not MachineSpec or (m.F and m.F[-1] != Format.from_env(env))
                          or (m.D is not None and m.D != (env.input_ftz, env.output_ftz, q))
                          or (m.C and not env.fused)):
        raise ValueError("machine conflicts with FPEnv")


def env_resolution_status(env) -> EnvResolution:
    """Read a live environment or the unresolved marker on a serialized goal."""
    if isinstance(env, FPEnv):
        validate_env(env)
        return env.resolution
    if isinstance(env, str):
        env = env.encode()
    if isinstance(env, bytes) and env and UNRESOLVED_ENV_STATUS.encode() not in env:
        return EnvResolution.RESOLVED
    return EnvResolution.UNRESOLVED_ENV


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
        if env.machine is not None:
            digest.update(b"\0machine\0" + repr(env.machine).encode())
        if env.resolution is EnvResolution.UNRESOLVED_ENV:
            return UNRESOLVED_ENV_STATUS.encode() + b"\0" + digest.digest()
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


def _q4_float(a):
    """Unsigned 16-bit Q4 metadata stores BF16 words, in the array's byte order."""
    a = np.asarray(a)
    if a.dtype.kind == "u" and a.itemsize == 2:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return a.astype(np.float32, copy=False)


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


def _units(n: int, shift: int) -> int:
    """RNE of a signed integer times a power of two."""
    if shift >= 0:
        return n << shift
    d = 1 << -shift
    q, r = divmod(abs(n), d)
    q += 2 * r > d or (2 * r == d and q & 1)
    return -q if n < 0 else q


def exact_fraction(x) -> Fraction:
    """Keep the original scalar precision, including NumPy extended floats."""
    if isinstance(x, (int, np.integer, np.bool_)):
        return Fraction(int(x))
    if isinstance(x, (float, np.floating, Decimal, Fraction)):
        return Fraction(*x.as_integer_ratio())
    raise TypeError("unsupported real scalar")


def _dyadic(x):
    n, d = (int(x), 1) if isinstance(x, (int, np.integer)) else x.as_integer_ratio()
    if d & (d - 1):
        raise ValueError("expected a dyadic")
    return n, 1 - d.bit_length()


def _round_dyadic_rne(x, env: FPEnv, *, flush_mode="flush"):
    """Single rounding from the source dyadic, including the subnormal grid."""
    fnuz = env.storage == "e4m3fnuz"
    if not isinstance(x, Fraction) and not np.isfinite(x):
        if fnuz or np.isnan(x):
            if env.storage == "bf16":
                return float("nan")
            return copysign(float("nan"), -1. if fnuz else x)
        return copysign(env.max_finite if env.storage == "e4m3fn" else inf, x)
    n, e = _dyadic(x)
    sign = (-1. if n < 0 else 1.) if n else float(x)
    leading = abs(n).bit_length() - 1 + e
    grid = env.emin - env.mbits
    quantum = int(log2(env.subnormal_quantum))
    if (not n or (env.input_ftz and leading < env.emin)
            or (flush_mode == "flush" and quantum > grid and leading < quantum)):
        return 0. if fnuz else copysign(0., sign)
    step = max(leading - env.mbits, quantum)
    units = _units(n, e - step)
    # The carry can cross the top binade or bring a subnormal into normal range.
    if leading > 127 or abs(value := ldexp(units, step)) > env.max_finite:
        return copysign(env.max_finite if env.storage.startswith("e4") else inf, sign)
    if not units or (env.output_ftz and abs(value) < 2.**env.emin):
        return 0. if fnuz else copysign(0., sign)
    return value


def aligned_chunk(terms, env: FPEnv = IEEE_F32, *, rounded=True):
    """Align exact terms to a shared exponent with RNE, then sum integer lanes.

    For interval machines this simulates the least precision binding only.
    """
    validate_env(env)
    p = env.accumulator_bits
    values = np.asarray(terms).ravel()
    if not np.isfinite(values).all():
        raise ValueError("nonfinite aligned input")
    parts = [_dyadic(x) for x in values if x and not (env.input_ftz and abs(x) < 2.**env.emin)]
    top = max((abs(n).bit_length() - 1 + e for n, e in parts), default=env.emin)
    step = max(top, env.emin) + 1 - p
    total = sum(_units(n, e - step) for n, e in parts)
    exact = Fraction(total) * Fraction(2)**step
    return float(exact) if rounded and p <= 53 else exact


@dataclass(frozen=True, slots=True)
class Envelope:
    status: str
    error: float = inf
    interval: tuple[float, float] = (-inf, inf)
    reason: str = ""


def _up(q):
    value = float(q)
    return nextafter(value, inf) if value < q else value


def propagate(stages, box, errors=None, env: FPEnv = IEEE_F32) -> Envelope:
    """Bound the last scalar DAG output against its real evaluation.

    Intervals and derivatives use exact rational endpoints. Input intervals
    describe real values, with absolute errors supplied separately. A local
    error is added once at its site, then follows each use of that site.
    """
    validate_env(env)
    if env.resolution is EnvResolution.UNRESOLVED_ENV:
        return Envelope("UNKNOWN", reason=UNRESOLVED_ENV_STATUS)
    m = env.machine
    stages = (stages,) if isinstance(stages, Stage) else tuple(stages)
    if not stages or (m and m.G and m.G != stages):
        return Envelope("UNKNOWN", reason="unmodeled schedule")
    if errors is None:
        errors = (0.,) * len(box)
    nodes = []
    for (lo, hi), err in zip(box, errors, strict=True):
        if not all(map(isfinite, (lo, hi, err))) or err < 0 or lo > hi:
            raise ValueError("invalid input enclosure")
        nodes.append(tuple(map(exact_fraction, (lo, hi, err))))
    tiny = Fraction(2)**env.emin
    quantum = Fraction(float(env.subnormal_quantum))
    for index, stage in enumerate(stages):
        args = stage.args or tuple(range(len(nodes)))
        if (any(i < 0 or i >= len(nodes) for i in args) or stage.local_error < 0
                or not isfinite(stage.local_error)):
            raise ValueError("invalid stage")
        operands = [nodes[i] for i in args]
        expanded = [(l-e, h+e) for l, h, e in operands]
        if env.input_ftz and any(l < tiny and h > -tiny and (l or h) for l, h in expanded):
            return Envelope("UNKNOWN", reason="DAZ boundary")
        mag = [max(abs(l), abs(h)) for l, h in expanded]
        err = [e for _, _, e in operands]
        op = stage.op
        if op in ("identity", "cast") and len(args) == 1:
            lo, hi, propagated = operands[0]
        elif ((op in ("sum", "aligned_chunk") and args)
              or (op in ("add", "sub") and len(args) == 2)):
            if op == "sub":
                l, h, e = operands[1]
                operands[1] = (-h, -l, e)
            lo, hi, propagated = map(sum, zip(*operands))
        elif (op, len(args)) in (("mul", 2), ("fma", 3), ("div", 2)):
            if op == "div":
                l, h = expanded[1]
                if l <= 0 <= h:
                    return Envelope("UNKNOWN", reason="division boundary")
                minimum = min(abs(l), abs(h))
                propagated = err[0]/minimum + mag[0]*err[1]/minimum**2
                corners = [a/b for a in operands[0][:2] for b in operands[1][:2]]
            else:
                propagated = mag[1]*err[0] + mag[0]*err[1]
                corners = [a*b for a in operands[0][:2] for b in operands[1][:2]]
            lo, hi = min(corners), max(corners)
            if op == "fma":
                lo, hi = lo + operands[2][0], hi + operands[2][1]
                propagated += err[2]
        else:
            return Envelope("UNKNOWN", reason="unmodeled operation")
        error = propagated + Fraction(float(stage.local_error)) + Fraction(float(m.U) if m else 0)
        size = max(abs(lo), abs(hi)) + error
        if op == "aligned_chunk":
            if not m or len(args) > m.A.chunk:
                return Envelope("UNKNOWN", reason="unmodeled alignment")
            # Each aligned lane loses at most half a common quantum. Bound
            # the shared leading power by the largest expanded magnitude.
            error += len(args)*max(tiny, *mag) / (1 << env.accumulator_bits)
            size = max(abs(lo), abs(hi)) + error
            if stage.rounded and env.accumulator_bits <= 53:
                error += size / ((1 << 53)-1) + Fraction(2)**-1075
                size = max(abs(lo), abs(hi)) + error
        if stage.rounded:
            p = env.accumulator_bits
            spill = index == len(stages)-1 or (m and index in m.A.spills)
            if op == "sum":
                size = sum(mag) + error
            depth = max(1, len(args)-1) if op == "sum" else 1
            if depth >= 1 << p:
                return Envelope("UNKNOWN", reason="unbounded roundoff")
            eta = tiny if env.output_ftz else quantum
            local = (size + (1 << p)*eta) * Fraction(depth, (1 << p)-depth)
            if size + local > env.max_finite:
                return Envelope("UNKNOWN", reason="possible overflow")
            error += local
            size += local
            ps = env.mbits + 1
            p_max = (env.machine.A.p + env.machine.Theta[1]) if (env.machine and env.machine.Theta) else p
            if spill and ps < p_max:
                store = (size + (1 << ps)*eta) * Fraction(1, (1 << ps)-1)
                if size + store > env.max_finite:
                    return Envelope("UNKNOWN", reason="possible overflow")
                error += store
        nodes.append((lo, hi, error))
    return Envelope("PROVED", _up(error), (-_up(-lo), _up(hi)))


def project_env(x, env: FPEnv, *, flush_mode="flush"):
    """Return FP32 values after input treatment, storage rounding and output FTZ.

    On a coarser subnormal grid, 'flush' drops magnitudes below one quantum.
    'round' uses nearest-even all the way to zero. Neither overrides explicit FTZ.
    """
    validate_env(env, flush_mode=flush_mode)
    x = np.asarray(x)
    normal = 2.**env.emin
    # Native FP32 sources already fit exactly in the vectorized codecs.
    if (x.dtype.kind != "f" or x.itemsize > 4
            or env.subnormal_quantum != 2.**(env.emin - env.mbits)):
        values = (_round_dyadic_rne(v, env, flush_mode=flush_mode) for v in x.flat)
        return np.fromiter(values, dtype=np.float32, count=x.size).reshape(x.shape)
    x = x.astype(np.float32, copy=False)
    if env.input_ftz:
        x = _flush(x, normal)
    if env.storage == "f16":
        x = x.astype(np.float16).astype(np.float32)
    elif env.storage == "bf16":
        x = bf16_fence_np(x)
    elif env.storage == "e4m3fn":
        x = swar_e4m3fn_unpack(swar_e4m3fn_pack(x))
    elif env.storage == "e4m3fnuz":
        x = swar_e4m3fnuz_unpack(swar_e4m3fnuz_pack(x))
    if env.output_ftz:
        x = _flush(x, normal)
        if env.storage == "e4m3fnuz":
            x = np.where(x == 0, np.float32(0), x)
    return x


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
