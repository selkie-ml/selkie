"""Synthetic HIP workloads, portable host codecs and independent FP64 oracles."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from selkie.algebra.layout import Swizzle, bank_conflict_degree


X_SWIZZLE = Swizzle.from_cute(3, 4, 3)


def panel_slot(pair, fragment):
    return pair * 16 + (fragment % 2) * 8 + ((fragment // 2) ^ (pair % 8))


def ping_slot(pair, fragment):
    return (pair // 8) * 64 + (panel_slot(pair % 4, fragment) ^ (pair & 4))


@cache
def validate_lds_variant(variant):
    """Check the two row-pair permutations and the float4 staging permutation."""
    if variant not in (0, 1, 2):
        raise ValueError("unknown LDS variant")
    if not variant:
        return
    X_SWIZZLE.validate_atom_bits(128)
    for i in range(64):
        if X_SWIZZLE(i * 128) != (i ^ (i >> 3)) * 128:
            raise ValueError("invalid vector staging swizzle")
    # Each pair holds two interleaved fragments. Ping folds pair bit 2
    # into the vector slot while retaining both halves of the row pair.
    for slot, count in ((panel_slot, 16), (ping_slot, 8))[:variant]:
        offsets = {slot(p, f) for p in range(16) for f in range(count)}
        if offsets != set(range(16 * count)):
            raise ValueError("invalid LDS slot permutation")
        for f in range(count):
            phase = [slot(p, f) * 16 for p in range(8)]
            if bank_conflict_degree(phase) != 1 or any(
                    a % 128 != X_SWIZZLE((p * 8 + f // 2) * 128) // 8 % 128
                    for p, a in enumerate(phase)):
                raise ValueError("conflicting LDS row-pair phase")


def fp8_decode(codes):
    """E4M3FNUZ has bias 8, a single zero, and just one NaN (0x80)."""
    raw = np.asarray(codes, np.uint8)
    exponent = ((raw >> 3) & 15).astype(np.int32)
    mantissa = (raw & 7).astype(np.float32)
    value = np.ldexp(mantissa + 8 * (exponent != 0), np.maximum(exponent, 1) - 11)
    return np.where(raw == 128, np.nan, np.where(raw >= 128, -value, value)).astype(np.float32)


_FP8 = fp8_decode(np.arange(128, dtype=np.uint8)).astype(np.float64)
_MID = (_FP8[1:] + _FP8[:-1]) / 2


def fp8_encode(values):
    """Saturate at ±240, round halfway cases to even and fold negative zero."""
    x = np.asarray(values, np.float64)
    ax = np.minimum(abs(x), 240.0)
    code = np.searchsorted(_MID, ax)
    tie = (ax == _MID[np.minimum(code, 126)]) & (code % 2 == 1)
    code = code + tie
    return np.where(np.isnan(x), 128, code + 128 * ((x < 0) & (code != 0))).astype(np.uint8)


def _bf16(x):
    bits = np.asarray(x, np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return np.where(np.isnan(x), 0x7FC0, rounded).astype(np.uint16)


_SHIFTS = np.arange(0, 32, 4, dtype=np.uint32)


def pack_q4_g64(w, *, scale_dtype=np.float32):
    """Unsigned affine groups of 64 with channel zero in the lowest nibble."""
    x = np.asarray(w, np.float32)
    if not x.ndim or not x.shape[-1] or x.shape[-1] % 64 or not np.isfinite(x).all():
        raise ValueError("Q4 requires finite rows with a positive multiple of 64 channels")
    if np.dtype(scale_dtype) not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("unsupported Q4 parameter type")
    groups = x.reshape(*x.shape[:-1], -1, 64)
    low, high = groups.min(-1), groups.max(-1)
    bias = low.astype(scale_dtype)
    scale = ((high - low) / 15).astype(scale_dtype)
    if not (np.isfinite(scale).all() and np.isfinite(bias).all()):
        raise ValueError("Q4 parameters overflowed")
    scale[(high > low) & (scale == 0)] = np.finfo(scale_dtype).smallest_subnormal
    codes = (groups - bias.astype(np.float32)[..., None]) / np.where(scale > 0, scale, 1)[..., None]
    codes = np.rint(codes).clip(0, 15).astype(np.uint32).reshape(*x.shape[:-1], -1, 8)
    return np.bitwise_or.reduce(codes << _SHIFTS, axis=-1), scale, bias


def unpack_q4_g64(words, scales, biases=None):
    w, s = np.asarray(words), np.asarray(scales)
    if (
        not w.ndim
        or w.dtype != np.uint32
        or w.shape[-1] % 8
        or s.shape != (*w.shape[:-1], w.shape[-1] // 8)
        or s.dtype not in (np.float32, np.float16)
        or biases is not None
        and np.shape(biases) != s.shape
    ):
        raise ValueError("invalid Q4 layout")
    code = ((w[..., None] >> _SHIFTS) & 15).reshape(*s.shape, 64)
    weight = code.astype(np.float32) * s.astype(np.float32)[..., None]
    if biases is not None:
        weight += np.asarray(biases, np.float32)[..., None]
    return weight.reshape(*w.shape[:-1], w.shape[-1] * 8)


def delta_reference(state, q, k, v, beta, gamma, accepted_m):
    """Check a speculative chain using dense state snapshots, independent of journal replay.

    Query/key normalization, query scaling, sigmoid and decay are input fences.
    State is [Hv,Dv,Dk]. Only the accepted prefix contributes to committed.
    """
    s, q, k, v, beta, gamma = (np.asarray(t, np.float64) for t in (state, q, k, v, beta, gamma))
    hv, dv, dk = s.shape
    m, hk, _ = q.shape
    if (
        not isinstance(accepted_m, (int, np.integer))
        or not hk
        or hv % hk
        or q.shape != k.shape
        or q.shape[-1] != dk
        or v.shape != (m, hv, dv)
        or beta.shape != gamma.shape
        or beta.shape != (m, hv)
        or not 0 <= accepted_m <= m
    ):
        raise ValueError("invalid DeltaNet chain")
    committed = s.copy()
    y, u = np.empty_like(v), np.empty_like(v)
    for i in range(m):
        key = k[i].repeat(hv // hk, axis=0)
        prior = s * gamma[i, :, None, None]
        u[i] = beta[i, :, None] * (v[i] - np.einsum("hvk,hk->hv", prior, key))
        s = prior + u[i, :, :, None] * key[:, None, :]
        y[i] = np.einsum("hvk,hk->hv", s, q[i].repeat(hv // hk, axis=0))
        if i + 1 == accepted_m:
            committed = s.copy()
    return {"y": y, "u": u, "committed": committed}


GEMMS = ("bf16_gemm", "fp8_gemm", "i8_gemm")
GEMM_SIZES = (512, 2048, 4096)
PASS5_TARGETS = (
    "q4_bf16_m16", "q4_bf16_m64", "q4_bf16_m16_n1024", "q4_bf16_m64_n1024",
    "q4_bf16_m64_bn64", "q4_bf16_dual_m16", "q4_bf16_dual_m64",
    "q4_bf16_qkv_m16", "q4_bf16_qkv_m64", "bf16_lmhead_m16", "bf16_lmhead_m64",
    "q4_bf16_m1_vec", "q4_bf16_m4_vec", "q4_bf16_m4_mfma",
    "q4_bf16_m16_split", "q4_bf16_m64_split",
    "q4_bf16_qkv_m4", "q4_bf16_dual_m4", "q4_bf16_o_m4", "q4_bf16_down_m4", "bf16_lmhead_m4",
)
PASS4_TARGETS = PASS5_TARGETS[:2] + tuple(
    target
    for size in (4096, 8192)
    for op in GEMMS
    for target in (f"p3_{op}_{size}", f"{op}_{size}", f"{op}_{size}_streamk")
)
Q4, MOE = "q4_g64_gemm", "moe_q4_g64_decode"
ATTN, DELTA = "cascade_attn", "deltanet_verify_commit"
OPS = (*GEMMS, Q4, MOE, ATTN, DELTA, "rmsnorm", "swiglu", "rope", "residual")
_PAD = 3
_POS = 257
_ACCEPT_LIMIT = 4


def streamk_workspace_bytes(m, n):
    """Fourth pointer size for Variant 2 *_gemm_streamk, safe for any K."""
    if min(m, n) < 1 or m % 128 or n % 128:
        raise ValueError("Stream-K requires complete 128 by 128 output tiles")
    tiles = (m // 128) * (n // 128)
    # Whole CU rounds and small grids need no split. Otherwise only the
    # tail can use scratch, one tile per boundary between the 304 CTAs.
    return 0 if tiles <= 304 or tiles % 304 == 0 else 303 * 128 * 128 * 4


def cascade_splits(prefix, variant):
    """At m=4 and eight KV heads, 76 groups yield eight waves per CU."""
    if prefix >= 1024:
        return (16, 76, 76)[variant]
    return 4 if prefix else 1


def benchmark_variants(variant, abba=False, abba_pair=None):
    if type(variant) is not int or variant not in (0, 1, 2):
        raise ValueError("expected variant 0, 1 or 2")
    if abba_pair is None:
        return (0, 1) if abba else (variant,)
    if isinstance(abba_pair, str):
        items = abba_pair.split(",")
        if any(v not in ("0", "1", "2") for v in items):
            raise ValueError("invalid ABBA pair")
        abba_pair = tuple(map(int, items))
    if (
        not isinstance(abba_pair, (list, tuple))
        or len(abba_pair) != 2
        or any(type(v) is not int or v not in (0, 1, 2) for v in abba_pair)
        or abba_pair[0] == abba_pair[1]
    ):
        raise ValueError("expected two distinct variants")
    return tuple(abba_pair)


DEFAULT_MODES = ("stage1", "numcheck", "kernels", "graph-soak", "serve", "counters")
MODES = (*DEFAULT_MODES, "real-models", "pass4-cert", "all")
MODELS = ("Llama-3-8B", "Qwen3-8B", "Qwen3-30B-A3B")
CODECS = ("bf16", "q4_g64")


def selections(value, allowed):
    items = value.split(",") if isinstance(value, str) else value
    if (
        not isinstance(items, (tuple, list))
        or not items
        or any(item not in allowed for item in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError(f"expected distinct entries from {allowed}")
    return tuple(items)


def add_options(parser):
    parser.add_argument("--mode", choices=MODES, default="all")
    parser.add_argument("--variant", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--abba", action="store_true")
    parser.add_argument("--abba-pair", type=lambda s: benchmark_variants(0, abba_pair=s))
    parser.add_argument("--models", type=lambda s: selections(s, MODELS), default=MODELS)
    parser.add_argument("--codecs", type=lambda s: selections(s, CODECS), default=CODECS)
    parser.add_argument(
        "--lm-head-bf16", action="store_true", help="Keep the Q4 output head in BF16 for pass4-cert"
    )
    parser.add_argument("--include-8k1k", action="store_true", help="Add 8,192-token prompts to pass4-cert")
    parser.add_argument("--w71-reference", help="Independent Qwen3-8B Q4 pass4 NPZ on the execution host")


def fixture(name, seed, *, large=False, rows=None):
    """Allocate live rows plus inactive physical storage for the second pass."""
    rng = np.random.default_rng([seed, OPS.index(name)])
    m = rows if rows is not None else (4 if large else 5)
    a, masks = {}, {}

    def rand(*shape):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(0.25)

    def padded(key, live, *tail):
        a[key] = rand(live + _PAD, *tail)
        masks[key] = (np.arange(live + _PAD) >= live).reshape((-1,) + (1,) * len(tail))

    def weight(prefix, *shape):
        if large:
            # Generate packed storage directly to bound host memory for 128 experts.
            k = shape[-1]
            a[prefix] = rng.integers(0, 2**32, (*shape[:-1], k // 8), dtype=np.uint32)
            scale = rng.uniform(0.125, 0.25, (*shape[:-1], k // 64)) / np.sqrt(k)
            a[prefix + "_s"] = scale.astype(np.float16)
            a[prefix + "_z"] = (-8 * scale).astype(np.float16)
            return
        w = rand(*shape) * np.float32(4 / np.sqrt(shape[-1]))
        a[prefix], a[prefix + "_s"], a[prefix + "_z"] = pack_q4_g64(w)

    if name in (*GEMMS, Q4):
        side = 2048 if rows is None else rows
        n, k = (side, side) if large else (37, 192)
        if name == Q4 and large:
            n = k = 4096
        padded("x", m, k)
        if name == Q4:
            weight("w", n, k)
        elif name == "i8_gemm":
            a["x"] = rng.integers(-128, 128, (m + _PAD, k), dtype=np.int64)
            a["w"] = rng.integers(-128, 128, (n, k), dtype=np.int8)
            a["x"][0, :2] = [-128, 127]
            a["w"][0, :2] = [127, -128]
        else:
            a["w"] = rand(n, k)
    elif name == MOE:
        e, top, d, f = (128, 8, 2048, 768) if large else (4, 2, 128, 64)
        padded("x", m, d)
        a["ids"] = np.array([rng.choice(e, top, replace=False) for _ in range(m)], np.int32)
        a["probs"] = rng.dirichlet(np.ones(top), size=m).astype(np.float32)
        weight("gu", e, 2 * f, d)
        weight("down", e, d, f)
    elif name == ATTN:
        h, kv, d, p = (32, 8, 128, 4096) if large else (6, 2, 64, 73)
        padded("q", m, h, d)
        for key in ("k", "v"):
            padded(key, p + m, kv, d)
    elif name == DELTA:
        hv, hk, dv, dk = (16, 8, 128, 128) if large else (4, 2, 13, 64)
        a["state"] = rand(hv, dv, dk)
        for key in ("q", "k"):
            padded(key, m, hk, dk)
            a[key] /= np.sqrt((a[key] ** 2).sum(-1, keepdims=True) + 1e-6)
        a["q"] /= np.float32(np.sqrt(dk))
        padded("v", m, hv, dv)
        padded("beta", m, hv)
        padded("gamma", m, hv)
        a["beta"] = 1 / (1 + np.exp(-a["beta"]))
        a["gamma"] = np.exp(-np.exp(rand(hv)) * np.logaddexp(0.0, a["gamma"] + rand(hv)))
    elif name == "rope":
        padded("x", m, 32 if large else 3, 128 if large else 64)
    else:
        d = 4096 if large else 131
        padded("x", m, d * (2 if name == "swiglu" else 1))
        if name == "rmsnorm":
            a["w"] = rand(d) + 1
        elif name == "residual":
            padded("b", m, d)
    return a, masks


def _swiglu(gu):
    gate, up = np.split(gu, 2, axis=-1)
    return (gate / (1.0 + np.exp(-gate))) * up


def reference(name, arrays):
    """Dequantize input fences, then evaluate the live operation in FP64."""
    a = arrays

    def live(key):
        return a[key][:-_PAD].astype(np.float64)

    def weight(key, index=...):
        w = unpack_q4_g64(a[key][index], a[key + "_s"][index], a[key + "_z"][index])
        return w.astype(np.float64)

    if name == DELTA:
        out = delta_reference(
            a["state"],
            *(live(key) for key in ("q", "k", "v", "beta", "gamma")),
            min(_ACCEPT_LIMIT, len(a["q"]) - _PAD),
        )
        return dict(**out, state=a["state"].astype(np.float64))
    if name == ATTN:
        q, k, v = map(live, ("q", "k", "v"))
        m, h, d = q.shape
        p, kv = len(k) - m, k.shape[1]
        scores = np.einsum("mhgd,thd->mhgt", q.reshape(m, kv, h // kv, d), k) / np.sqrt(d)
        visible = np.arange(len(k)) <= p + np.arange(m)[:, None]
        scores = np.where(visible[:, None, None, :], scores, -np.inf)
        weights = np.exp(scores - scores.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        return {"y": np.einsum("mhgt,thd->mhgd", weights, v).reshape(q.shape)}
    x = live("x")
    if name in GEMMS:
        w = a["w"]
        if name == "bf16_gemm":
            x, w = ((_bf16(t).astype(np.uint32) << 16).view(np.float32) for t in (x, w))
        elif name == "fp8_gemm":
            x, w = (fp8_decode(fp8_encode(t)) for t in (x, w))
        y = x.astype(np.float64) @ w.astype(np.float64).T
        return {"y": y.astype(np.int32) if name == "i8_gemm" else y}
    if name == Q4:
        return {"y": x @ weight("w").T}
    if name == MOE:
        # Decode one selected expert at a time. Avoid expanding the whole bank.
        active = np.empty((*a["ids"].shape, a["gu"].shape[1] // 2), np.float64)
        partial = np.empty((*a["ids"].shape, x.shape[1]), np.float64)
        for expert in np.unique(a["ids"]):
            i, j = np.nonzero(a["ids"] == expert)
            active[i, j] = _swiglu(np.einsum("gd,md->mg", weight("gu", expert), x[i]))
            partial[i, j] = np.einsum("df,mf->md", weight("down", expert), active[i, j])
        return {"y": np.einsum("mk,mkd->md", a["probs"], partial), "active": active, "partial": partial}
    if name == "rmsnorm":
        return {"y": x * a["w"] / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6)}
    if name == "swiglu":
        return {"y": _swiglu(x)}
    if name == "residual":
        return {"y": x + live("b")}
    if name == "rope":
        half = x.shape[-1] // 4
        angle = (_POS + np.arange(len(x)))[:, None, None] * 10000.0 ** (-np.arange(half) / half)
        left, right = x[..., :half], x[..., half : 2 * half]
        return {
            "y": np.concatenate(
                (
                    left * np.cos(angle) - right * np.sin(angle),
                    left * np.sin(angle) + right * np.cos(angle),
                    x[..., 2 * half :],
                ),
                axis=-1,
            )
        }
    raise ValueError(name)


@dataclass(frozen=True)
class Launch:
    op: str
    buffers: str
    dims: tuple
    floats: tuple = ()


def _layout(name, a, variants=()):
    """Return launch sequence, output shapes, scratch shapes and logical operation count."""
    if name in (*GEMMS, Q4, MOE):
        for variant in variants:
            validate_lds_variant(variant)
    m = len(a["q" if name in (DELTA, ATTN) else "x"]) - _PAD
    if name in (*GEMMS, Q4):
        n, k = len(a["w"]), a["x"].shape[1]
        if name == Q4:
            step = Launch(name, "x w w_s w_z y", (m, n, k, int(a["w_s"].dtype == np.float16)))
        else:
            step = Launch(name, "x w y", (m, n, k, 0), (1.0,))
        return [step], {"y": (m, n)}, {}, 2 * m * n * k
    if name == MOE:
        e, f2, _ = a["gu"].shape
        d, f, top = a["x"].shape[-1], f2 // 2, a["ids"].shape[-1]
        step = Launch(
            name,
            "x ids probs gu gu_s gu_z down down_s down_z active partial y",
            (m, e, top, d, f, int(a["gu_s"].dtype == np.float16)),
        )
        out = {"y": (m, d), "active": (m, top, f), "partial": (m, top, d)}
        return [step], out, {}, 6 * m * top * d * f
    if name == ATTN:
        h, d = a["q"].shape[1:]
        p, kv = len(a["k"]) - _PAD - m, a["k"].shape[1]
        splits = cascade_splits(p, 0)
        steps = [
            Launch(op, "q k v tmp y", (m, h, kv, d, p, splits))
            for op in ("cascade_attn_split", "cascade_attn_reduce")
        ]
        return (
            steps,
            {"y": (m, h, d)},
            {"tmp": (m, h, cascade_splits(p, 2 if 2 in variants else 1), d + 2)},
            4 * h * d * (m * p + m * (m + 1) // 2),
        )
    if name == DELTA:
        hv, dv, dk = a["state"].shape
        dims = hv, a["k"].shape[1], dv, dk
        accepted = min(m, _ACCEPT_LIMIT)
        steps = [
            Launch("deltanet_verify", "state q k v beta gamma y u", (m, *dims)),
            Launch("deltanet_commit", "state k u gamma committed", (accepted, *dims)),
        ]
        out = {"y": (m, hv, dv), "u": (m, hv, dv), "committed": (hv, dv, dk)}
        return steps, out, {}, (7 * m + 3 * accepted) * hv * dv * dk
    d = a["x"].shape[-1]
    if name == "rope":
        h = a["x"].shape[1]
        step = Launch(name, "x y", (m, h, d, d // 2, _POS), (10000.0,))
        return [step], {"y": (m, h, d)}, {}, 3 * m * h * (d // 2)
    if name == "rmsnorm":
        step, ops = Launch(name, "x w y", (m, d), (1e-6,)), 4 * m * d
    elif name == "swiglu":
        d //= 2
        step, ops = Launch(name, "x y", (m, d)), 5 * m * d
    elif name == "residual":
        step, ops = Launch("vec_add", "x b y", (m * d,)), m * d
    else:
        raise ValueError(name)
    return [step], {"y": (m, d)}, {}, ops


def _encode(name, a):
    if name not in GEMMS:
        return a
    encode = {"bf16_gemm": _bf16, "fp8_gemm": fp8_encode, "i8_gemm": lambda t: t.astype(np.int8)}
    return {key: encode[name](value) for key, value in a.items()}


class Prepared:
    """Static storage shared by graph replay, poison tests and both timing arms."""

    def __init__(self, driver, name, inputs, *, variants=(), q4_rows=()):
        self.driver, self.name = driver, name
        self.steps, self.outputs, self.scratch, self.ops = _layout(name, inputs, variants)
        # Capture the small decode shapes alongside the ragged tail in numcheck.
        for m in q4_rows:
            step = self.steps[0]
            key = f"y_m{m}"
            self.steps.append(Launch(Q4, "x w w_s w_z " + key, (m, *step.dims[1:])))
            self.outputs[key] = (m, step.dims[1])
        self.panels = ()
        if 2 in variants and name in (Q4, MOE) and self.steps[0].dims[-1] == 1:
            self.panels = ("w",) if name == Q4 else ("gu", "down")
        self.pointers, self.sizes = {}, {}
        self.layout = {k: (v.shape, v.dtype) for k, v in inputs.items()}
        encoded = self.encode(inputs)
        self.sizes.update({k: v.nbytes for k, v in encoded.items()})
        self.sizes.update({k: int(np.prod(v)) * 4 for k, v in {**self.outputs, **self.scratch}.items()})
        for key, size in self.sizes.items():
            self.pointers[key] = driver.alloc(size)
        self._write(encoded)

    def encode(self, inputs):
        encoded = dict(_encode(self.name, inputs))
        for key in self.panels:
            # Both timing arms see identical rounded scale and offset values.
            encoded[key + "_sz"] = np.stack((inputs[key + "_s"], inputs[key + "_z"]), axis=-1)
        return encoded

    def _write(self, encoded):
        for key, value in encoded.items():
            self.driver.write(self.pointers[key], value)
        self.poison_outputs()

    def poison_outputs(self):
        for key in (*self.outputs, *self.scratch):
            self.driver.fill(self.pointers[key], self.sizes[key], 255)

    def update(self, inputs):
        if self.layout != {k: (v.shape, v.dtype) for k, v in inputs.items()}:
            raise ValueError("replay layout changed")
        self._write(self.encode(inputs))

    def dimensions(self, step, variant):
        if self.name == ATTN:
            splits = min(self.scratch["tmp"][2], cascade_splits(step.dims[4], variant))
            return (*step.dims[:-1], splits)
        if variant == 2 and self.panels:
            return (*step.dims[:-1], 2)
        return step.dims

    def query_kernel_attrs(self, variant, block_threads=0, dynamic_smem_bytes=0):
        """Return per-dispatch resources using exactly the dimensions supplied to launch."""
        from .learn_probes import _image_digest

        image_digest = _image_digest(self.driver.kernels._name)
        result = []
        for step in self.steps:
            dims = self.dimensions(step, variant)
            count = 3 if step.op == MOE else 1
            for index in range(count):
                query_dims = dims if not index else tuple(dims) + (0,) * (15 - len(dims)) + (index,)
                result.append(self.driver.query_kernel_attrs(step.op, variant, query_dims,
                                                              block_threads, dynamic_smem_bytes,
                                                              image_digest=image_digest))
        return tuple(result)

    def kernel_resource_facts(self, variant, *, key_digest, schedule_digest, **options):
        return tuple(a.to_resource_facts(key_digest=key_digest, schedule_digest=schedule_digest, source="runtime")
                     for a in self.query_kernel_attrs(variant, **options))

    def launch(self, variant):
        if self.name in (*GEMMS, Q4, MOE):
            validate_lds_variant(variant)
        pointers = self.pointers
        if variant == 2 and self.panels:
            pointers = pointers.copy()
            for key in self.panels:
                pointers[key + "_s"], pointers[key + "_z"] = pointers[key + "_sz"], 0
        for step in self.steps:
            ptrs = [pointers[key] for key in step.buffers.split()]
            self.driver.launch(step.op, ptrs, self.dimensions(step, variant), step.floats, variant=variant)

    def read(self):
        dtype = np.int32 if self.name == "i8_gemm" else np.float32
        out = {
            key: self.driver.download(self.pointers[key], shape, dtype)
            for key, shape in self.outputs.items()
        }
        if self.name == DELTA:
            out["state"] = self.driver.download(self.pointers["state"], self.layout["state"][0])
        return out

    def wipe(self):
        # A checker stuck at zero must fail even if the clear itself succeeds.
        first = next(iter(self.pointers))
        self.driver.fill(self.pointers[first], 1, 0xA5)
        dirty = self.driver.verify_zero_u64(self.pointers[first], self.sizes[first])
        for key, ptr in self.pointers.items():
            self.driver.fill(ptr, self.sizes[key], 0)
        flags = [self.driver.verify_zero_u64(ptr, self.sizes[key]) for key, ptr in self.pointers.items()]
        for ptr in self.pointers.values():
            self.driver.free(ptr)
        self.pointers.clear()
        return bool(dirty) and not any(flags)


def errors(candidate, expected):
    """Use absolute + relative FP32 allowances, and exact signed integer sums."""
    if candidate.shape != expected.shape:
        raise ValueError("kernel changed output shape")
    if not (np.isfinite(candidate).all() and np.isfinite(expected).all()):
        return {"passed": False, "finite": False, "max_abs": None, "max_rel": None, "ratio": None}
    diff = abs(candidate.astype(np.float64) - expected)
    magnitude = abs(expected.astype(np.float64))
    if expected.dtype == np.int32:
        ratio = 0.0 if candidate.dtype == np.int32 and not diff.any() else 2.0
    else:
        ratio = float((diff / (1e-4 + 1e-4 * magnitude)).max())
    return {
        "passed": ratio <= 1.0,
        "finite": True,
        "max_abs": float(diff.max()),
        "max_rel": float((diff / np.maximum(magnitude, 1e-12)).max()),
        "ratio": ratio,
    }


def paired_abba(driver, a, b=None, *, blocks=12, iters=10):
    """Warm each graph, then time groups of replays with HIP events."""
    order = (a,) if b is None else (a, b, b, a)
    for run in order:
        for _ in range(5):
            run()
    driver.sync()
    samples = np.array(
        [
            [driver.time_ms(lambda run=run: run(iters), iters=1) / iters for run in order]
            for _ in range(blocks)
        ],
        dtype=np.float64,
    )
    if not samples.size or not np.isfinite(samples).all() or samples.min() <= 0:
        raise RuntimeError("invalid HIP event measurement")
    return samples


def _benchmark_case(driver, name, rows, variants):
    inputs, _ = fixture(name, 30017, large=True, rows=rows)
    expected = reference(name, inputs)
    case = Prepared(driver, name, inputs, variants=variants)
    arms, graphs = [], []
    try:
        for variant in variants:
            if graphs:
                case.poison_outputs()
            graph = driver.capture(lambda variant=variant: case.launch(variant))
            graphs.append(graph)
            graph.replay()
            got = case.read()
            metrics = [errors(got[key], value) for key, value in expected.items()]
            finite = all(r["finite"] for r in metrics)
            arms.append(
                {
                    "variant": variant,
                    "dims": case.dimensions(case.steps[0], variant),
                    "passed": all(r["passed"] for r in metrics),
                    "max_abs": max(r["max_abs"] for r in metrics) if finite else None,
                    "max_rel": max(r["max_rel"] for r in metrics) if finite else None,
                }
            )
        samples = paired_abba(driver, *(g.replay for g in graphs))
        timings = (samples,) if len(arms) == 1 else (samples[:, (0, 3)], samples[:, (1, 2)])
        for arm, runs in zip(arms, timings):
            ms = arm["ms"] = float(np.median(runs.mean(axis=1)))
            arm["int8_tops" if name == "i8_gemm" else "tflops"] = case.ops / ms / 1e9
        result = {"name": name, "dims": arms[0]["dims"], "useful_ops": case.ops, "arms": arms}
        if name in (Q4, MOE):
            if name == Q4:
                weight_bytes = sum(inputs[key].nbytes for key in ("w", "w_s", "w_z"))
            else:
                distinct = len(np.unique(inputs["ids"]))
                result["unique_experts"] = distinct
                weight_bytes = distinct * sum(
                    inputs[panel + suffix][0].nbytes
                    for panel in ("gu", "down")
                    for suffix in ("", "_s", "_z")
                )
            result["unique_weight_bytes"] = weight_bytes
            for arm in arms:
                arm["effective_weight_gbs"] = weight_bytes / (arm["ms"] * 1e6)
        if len(arms) == 2:
            result["abba_ms"] = samples.tolist()
            a, b = (run.mean(axis=1) for run in timings)
            result["ratio_a_over_b"] = float(np.median(a / b))
        else:
            result["samples_ms"] = samples.ravel().tolist()
    finally:
        driver.sync()
        for graph in graphs:
            graph.close()
        wiped = case.wipe()
    result["wipe"] = wiped
    result["verdict"] = "✓" if wiped and all(arm["passed"] for arm in arms) else "✗"
    return result


def benchmark(variant=0, abba=False, abba_pair=None):
    """Report warm median time and logical throughput, including both attention passes."""
    from .graph_runner import LiveHipGraphDriver

    variants = benchmark_variants(variant, abba, abba_pair)
    cases = []
    with LiveHipGraphDriver() as driver:
        for name in OPS:
            rows = GEMM_SIZES if name in GEMMS else ((1, 4) if name == Q4 else (4,))
            for m in rows:
                cases.append(_benchmark_case(driver, name, m, variants))
    ok = all(case["verdict"] == "✓" for case in cases) and driver.leaked_bytes == 0
    return {
        "ok": ok,
        "verdict": "✓" if ok else "✗",
        "exit_code": 0 if ok else 1,
        "variants": variants,
        "cases": cases,
        "leaked_bytes": driver.leaked_bytes,
        "blocks": 12,
        "iters": 10,
        "timer": "hipEvent",
        "relative_error_floor": 1e-12,
    }
