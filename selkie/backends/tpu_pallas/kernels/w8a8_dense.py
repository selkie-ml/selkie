"""Signed INT8 projections and the row-quantizing DeferredCarrier prologue."""
from dataclasses import dataclass
import json

import jax
from jax import export, lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ....algebra.layout import check_memory_bounds, tpu_dense_vmem_bytes
from ....lower.tpu_schedule import fused_w8a8_rows, load_tpu_v1
from .primitives import tile_size


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PackedW8A8Weight:
    """MXU panels with a static layout and a single dynamic INT8 operand."""

    data: jax.Array
    n: int
    k: int
    arch: str
    tile_n: int
    tile_k: int
    split_k: int

    def tree_flatten(self):
        return (self.data,), (self.n, self.k, self.arch, self.tile_n, self.tile_k, self.split_k)

    @classmethod
    def tree_unflatten(cls, metadata, children):
        return cls(children[0], *metadata)


export.register_pytree_node_serialization(
    PackedW8A8Weight, serialized_name="selkie.tpu_pallas.PackedW8A8Weight",
    serialize_auxdata=lambda metadata: json.dumps(metadata).encode(),
    deserialize_auxdata=lambda data: tuple(json.loads(data)),
)


def max_abs_bits(x):
    """Unsigned IEEE peak, including NaN payload bits."""
    bits = lax.bitcast_convert_type(jnp.asarray(x, jnp.float32), jnp.uint32)
    # Mosaic has no unsigned reduce_max. Clearing the sign bit first
    # guarantees identical order under its signed integer reduction.
    mag = bits & jnp.uint32(0x7fffffff)
    return jnp.max(mag.astype(jnp.int32), axis=-1).astype(jnp.uint32)


def _exact_div_127(bound):
    """IEEE-exact float32(127.0) / bound, resilient to TPU reciprocal ULP drift."""
    big = bound > jnp.float32(1e20)
    scale = jnp.where(big, jnp.float32(2.0 ** -64), jnp.float32(1.0))
    inv_num = jnp.where(big, jnp.float32((2.0 ** 64) / 127.0), jnp.float32(1.0 / 127.0))
    bs = bound * scale
    num = jnp.float32(127.0) * scale
    r = num / bs
    # Veltkamp-Dekker exact product bs * r = hi + lo (no FMA assumption).
    c = jnp.float32(4097.0)
    bp = bs * c
    bh = bp - (bp - bs)
    bl = bs - bh
    rp = r * c
    rh = rp - (rp - r)
    rl = r - rh
    hi = bs * r
    lo = ((bh * rh - hi) + bh * rl + bl * rh) + bl * rl
    res = (num - hi) - lo
    return r + res * (r * inv_num)


def quantize_int8(x):
    x = jnp.asarray(x, jnp.float32)
    bits = max_abs_bits(x)
    poison = bits >= jnp.uint32(0x7f800000)
    bound = jnp.where(poison, jnp.inf,
                      jnp.maximum(lax.bitcast_convert_type(bits, jnp.float32), 1e-8))
    clean = jnp.where(poison[..., None], 0., x)
    inv = jnp.where(poison, jnp.float32(0.), _exact_div_127(bound))
    codes = lax.round(clean * inv[..., None], lax.RoundingMethod.TO_NEAREST_EVEN)
    return jnp.clip(codes, -127., 127.).astype(jnp.int8), bound / 127.


def _int_dot(a, w):
    # Explicit DEFAULT precision prevents an enclosing
    # jax.default_matmul_precision("highest") from tagging i8 tpu.matmul with
    # fp32 contract precision, which TPU Mosaic rejects ("Bad lhs type").
    return lax.dot_general(
        a, w, (((1,), (0,)), ((), ())),
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.int32,
    )


def _split_dot(a, w, rows, split_k, interpret):
    """Each split owns one plane of partial sums and reduces K in VMEM."""
    if w.ndim == 4:
        nt, kt, tk, tn = w.shape
        w = w.reshape(nt, split_k, kt // split_k, tk, tn)
    nt, _, steps, tk, tn = w.shape

    def kernel(x_ref, w_ref, partials, acc):
        p = pl.program_id(3)

        @pl.when(p == 0)
        def init():
            acc[...] = jnp.zeros((rows, tn), jnp.int32)

        acc[...] = acc[...] + _int_dot(x_ref[...], w_ref[...])

        @pl.when(p == steps - 1)
        def publish():
            partials[...] = acc[...]

    partials = pl.pallas_call(
        kernel, name="w8a8_dense_split_k", grid=(a.shape[0] // rows, nt, split_k, steps),
        in_specs=(pl.BlockSpec((rows, tk), lambda i, j, s, p: (i, s*steps + p)),
                  pl.BlockSpec((None, None, None, tk, tn), lambda i, j, s, p: (j, s, p, 0, 0))),
        out_specs=pl.BlockSpec((None, rows, tn), lambda i, j, s, p: (s, i, j)),
        out_shape=jax.ShapeDtypeStruct((split_k, a.shape[0], nt*tn), jnp.int32),
        scratch_shapes=(pltpu.VMEM((rows, tn), jnp.int32),), interpret=interpret,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")),
    )(a, w)
    return jnp.sum(partials, axis=0, dtype=jnp.int32)


def resolve_w8a8_tiles(m, n, k, *, fused=False, arch="v6e", tile_m=None, tile_n=None,
                       tile_k=None, split_k=1, vmem_budget=None) -> tuple[int, int, int]:
    """Resolve (M, N, K) tiles for unscaled codes or fused row quantization."""
    return _resolve_tiles(m, n, k, fused, arch, tile_m, tile_n, tile_k, split_k, vmem_budget,
                          scaled=fused)


def _resolve_tiles(m, n, k, fused, arch, tile_m, tile_n, tile_k, split_k, vmem_budget, *, scaled):
    t = tile_size(arch)
    if any(type(v) is not int or v < 1 for v in (m, n, k)) or k*128**2 >= 2**31:
        raise ValueError("invalid INT8 projection shape or accumulator range")
    if fused and k > 8192:
        raise ValueError("fused quantization needs floating rows <=8192")
    table = load_tpu_v1(arch)
    if type(split_k) is not int or split_k not in table.split_k:
        raise ValueError(f"unsupported split_k for {arch}")
    if tile_n is not None:
        tn = tile_n
    elif not fused and m >= 2 * t and n >= 4 * t and vmem_budget is None and arch == "v5e":
        tn = 4 * t
    elif not fused and m >= t and n >= 2 * t and vmem_budget is None:
        tn = 2 * t
    else:
        tn = t
    if tile_k is not None:
        tk = tile_k
    elif not fused and m >= t and k >= 4 * t * split_k and vmem_budget is None:
        tk = 4 * t
    elif not fused and m >= t and k >= 2 * t * split_k and vmem_budget is None:
        tk = 2 * t
    else:
        tk = t
    if (any(type(v) is not int or v < 1 or v % 128 for v in (tn, tk))
            or tile_m is not None and (type(tile_m) is not int or tile_m < 1 or tile_m % 8)):
        raise ValueError("expected positive (8,128,128)-aligned dense TPU tiles")
    if tile_m is not None:
        rows = tile_m
    elif fused:
        rows = fused_w8a8_rows(m, k, tn, tk, table, vmem_budget, split_k)
    elif m <= 8:
        rows = 8
    elif m >= 2 * t and n >= 4 * t and vmem_budget is None and arch == "v5e":
        rows = 2 * t
    elif m >= t and vmem_budget is None:
        rows = t
    else:
        rows = t // 2
    actual = tpu_dense_vmem_bytes(rows, tn, tk, k, split_k, scaled=scaled, fused=fused)
    check_memory_bounds(actual, configured=table.max_vmem_limit_bytes, reservation=vmem_budget)
    return rows, tn, tk


def _panel_grid(n, k, tn, tk, split_k):
    return (n + (-n % tn)) // tn, (k + (-k % (tk * split_k))) // tk


def _pack_panels(weight, nt, kt, tk, tn):
    # Each physical panel is already in [K,N] order when loaded by the MXU.
    n, k = weight.shape
    padded = jnp.pad(weight, ((0, nt*tn-n), (0, kt*tk-k)))
    return padded.reshape(nt, tn, kt, tk).transpose(0, 2, 3, 1)


def pack_w8a8_weight(weight, *, arch="v6e", tile_n=None, tile_k=None, split_k=1,
                     m_hint=None, fused=False, vmem_budget=None) -> PackedW8A8Weight:
    """Pack signed [N,K] codes once outside the jitted projection for reuse.

    The row hint defaults to 1 for fused quantization and 2 * tile_size(arch)
    otherwise. Pass scales separately at projection time.
    """
    if getattr(weight, "ndim", None) != 2 or weight.dtype != jnp.int8:
        raise ValueError("expected a rank-2 INT8 weight")
    n, k = weight.shape
    if m_hint is None:
        m_hint = 1 if fused else 2 * tile_size(arch)
    _, tn, tk = resolve_w8a8_tiles(m_hint, n, k, fused=fused, arch=arch, tile_n=tile_n,
                                   tile_k=tile_k, split_k=split_k, vmem_budget=vmem_budget)
    nt, kt = _panel_grid(n, k, tn, tk, split_k)
    data = _pack_panels(weight, nt, kt, tk, tn)
    if split_k > 1:
        data = data.reshape(nt, split_k, kt // split_k, tk, tn)
    return PackedW8A8Weight(data, n, k, arch, tn, tk, split_k)


def w8a8_dense(x, weight, x_scale=None, weight_scale=None, *, arch="v6e", interpret=False,
               tile_m=None, tile_n=None, tile_k=None, split_k=1, vmem_budget=None,
               reuse_carrier=None):
    """Compute x[M,K] @ weight[N,K].T, optionally rescaled into FP32.

    Weights can be raw codes or PackedW8A8Weight with matching arch and split_k.
    Signed codes without scales return the exact INT32 accumulator. Passing
    floating activations and per-output weight scales quantizes each full
    row before the dot. With one split this runs inside the same launch.
    """
    m, k = x.shape
    packed = isinstance(weight, PackedW8A8Weight)
    if packed:
        n = weight.n
        if any(type(v) is not int for v in (weight.k, weight.split_k, weight.tile_n, weight.tile_k)):
            raise ValueError("invalid packed weight dimensions or split_k")
        if weight.arch != arch or weight.split_k != split_k or weight.k != k:
            raise ValueError("packed weight arch, split_k or K mismatch")
        if ((tile_n is not None and tile_n != weight.tile_n)
                or (tile_k is not None and tile_k != weight.tile_k)):
            raise ValueError("packed weight tile_n or tile_k mismatch")
        tile_n = weight.tile_n if tile_n is None else tile_n
        tile_k = weight.tile_k if tile_k is None else tile_k
    else:
        n, kw = weight.shape
        if k != kw or weight.dtype != jnp.int8:
            raise ValueError("invalid INT8 projection shape or dtype")
    fused = x.dtype != jnp.int8
    if fused and (not jnp.issubdtype(x.dtype, jnp.floating) or x_scale is not None
                  or weight_scale is None):
        raise ValueError("fused quantization needs floating rows <=8192 and weight scales only")
    if not fused and (x_scale is None) != (weight_scale is None):
        raise ValueError("signed codes need both scales or neither")
    scaled = weight_scale is not None
    if scaled and (weight_scale.shape != (n,) or not fused and x_scale.shape != (m,)):
        raise ValueError("expected one scale per input and weight row")
    rows, tn, tk = _resolve_tiles(m, n, k, fused, arch, tile_m, tile_n, tile_k, split_k,
                                  vmem_budget, scaled=scaled)
    nt, kt = _panel_grid(n, k, tn, tk, split_k)
    mp, npad, kp = m + (-m % rows), nt * tn, kt * tk
    if packed:
        shape = (nt, kt, tk, tn) if split_k == 1 else (nt, split_k, kt // split_k, tk, tn)
        w = weight.data
        if getattr(w, "dtype", None) != jnp.int8 or w.shape != shape:
            raise ValueError("packed weight data has invalid dtype or shape")
    else:
        w = _pack_panels(weight, nt, kt, tk, tn)
    if split_k > 1 and fused:
        x, x_scale = quantize_int8(x)
    a = jnp.pad(jnp.asarray(x, jnp.float32 if fused and split_k == 1 else jnp.int8),
                ((0, mp-m), (0, kp-k)))
    if split_k > 1:
        result = _split_dot(a, w, rows, split_k, interpret)[:m, :n]
        if scaled:
            sx = jnp.asarray(x_scale, jnp.float32)[:, None]
            sw = jnp.asarray(weight_scale, jnp.float32)
            return result.astype(jnp.float32) * (sx * sw)
        return result
    operands = [a, w]
    specs = [
        pl.BlockSpec((rows, kp if fused else tk), lambda i, j, p: (i, 0 if fused else p)),
        pl.BlockSpec((None, None, tk, tn), lambda i, j, p: (j, p, 0, 0)),
    ]
    scratch = [pltpu.VMEM((rows, tn), jnp.int32)]
    if scaled:
        sw = jnp.pad(jnp.asarray(weight_scale, jnp.float32), (0, npad-n))
        operands.append(jnp.broadcast_to(sw, (8, npad)))
        specs.append(pl.BlockSpec((8, tn), lambda i, j, p: (0, j)))
        if fused:
            scratch.extend((pltpu.VMEM((rows, kp), jnp.int8), pltpu.VMEM((rows, 128), jnp.float32)))
        else:
            sx = jnp.pad(jnp.asarray(x_scale, jnp.float32), (0, mp-m))
            operands.append(jnp.broadcast_to(sx[:, None], (mp, 128)))
            specs.append(pl.BlockSpec((rows, 128), lambda i, j, p: (i, 0)))

    # Order N as well as K under one M owner. The carrier survives all N
    # panels, while each output still has its own ordered K reduction.
    reuse = fused and nt > 1 and (arch == "v6e" and rows > 8 if reuse_carrier is None else reuse_carrier)

    def kernel(x_ref, w_ref, *refs):
        metadata = refs[:len(operands)-2]
        out, acc, *carrier = refs[len(operands)-2:]
        p = pl.program_id(2)

        @pl.when(p == 0)
        def init():
            acc[...] = jnp.zeros((rows, tn), jnp.int32)

        if fused:
            @pl.when((p == 0) & (pl.program_id(1) == 0) if reuse else p == 0)
            def quantize():
                codes, scales = quantize_int8(x_ref[...])
                carrier[0][...] = codes
                carrier[1][...] = jnp.broadcast_to(scales[:, None], (rows, 128))

        # The carrier read spans a complete, aligned MXU panel.
        lhs = carrier[0][:, pl.ds(p*tk, tk)] if fused else x_ref[...]
        acc[...] = acc[...] + _int_dot(lhs, w_ref[...])

        @pl.when(p == kt-1)
        def publish():
            if scaled:
                sx_ref = carrier[1] if fused else metadata[1]
                out[...] = acc[...].astype(jnp.float32) * (sx_ref[...][:, :1] * metadata[0][...][:1, :])
            else:
                out[...] = acc[...]

    result = pl.pallas_call(
        kernel, name="w8a8_dense", grid=(mp // rows, nt, kt), in_specs=tuple(specs),
        out_specs=pl.BlockSpec((rows, tn), lambda i, j, p: (i, j)),
        out_shape=jax.ShapeDtypeStruct((mp, npad), jnp.float32 if scaled else jnp.int32),
        scratch_shapes=tuple(scratch), interpret=interpret,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary" if reuse else "parallel", "arbitrary")),
    )(*operands)
    return result[:m, :n]


def hyper_connection_down_and_inject(x, down, inject, down_scale, *, arch="v6e", interpret=False):
    """Normalized flattened four-stream input to SiLU rank features and four gates."""
    packed = isinstance(down, PackedW8A8Weight)
    down_shape = (down.n, down.k) if packed else down.shape
    if down_shape != (256, x.shape[-1]) or inject.shape != (4, x.shape[-1]):
        raise ValueError("expected 256 down rows and four injection rows")
    x = jnp.asarray(x, jnp.float32) * .25
    rank = w8a8_dense(x, down, weight_scale=down_scale, arch=arch, interpret=interpret,
                      split_k=down.split_k if packed else 1)
    # Keep four FP32 VPU reductions off the 256-row MXU projection.
    logits = jnp.sum(x[:, None, :] * jnp.asarray(inject, jnp.float32)[None, :, :], axis=-1)
    return jax.nn.silu(rank), 2 * jax.nn.sigmoid(logits)
