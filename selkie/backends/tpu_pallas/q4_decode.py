"""Single-token Q4 decoder stacks. Inputs and outputs are residual streams.

Weights are indexed in HBM. Donate the final cache argument to a jitted
decode loop to keep the one-token writes in place. No embedding or LM head.
"""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ...lower.tpu_schedule import packed_panel_rows as packed_panel_rows
from .kernels.flash_attn_fp8_kv import (
    DEFAULT_FAST_KV_DTYPE as DEFAULT_FAST_KV_DTYPE, FAST_KV_DTYPES, PIPELINED_DECODE,
    INT4_KV_DTYPE, PackedInt4KvCache, _RingVmemError, _validate_int4_cache, _validate_ring_options,
    append_kv_int4_g64, dequantize_kv_int4_g64,
    _block_width, _validate_num_splits, dequantize_kv, encode_kv, flash_attn_fp8_kv, flash_attn_fp8_kv_decode,
    probability_gain, quantize_query, resolve_kv_dtype,
)
from .kernels.post_qkv_rope import post_qkv_rope_kv_write
from .kernels.primitives import swar_e4m3fn_decode_jax
from .kernels.ragged_gmm_moe import (
    PackedTpuMoeWeights, q4_fused_decode, q4_packed_panel_rows, ragged_gmm_moe,
)
from .train_emit import _rope_tables, _rotary


@dataclass(frozen=True)
class DecodeSpec:
    layers: int
    d_model: int
    n_heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    theta: float
    eps: float
    qk_norm: bool
    experts: int = 0
    top_k: int = 0

    @property
    def projections(self):
        d, width = self.d_model, self.n_heads * self.head_dim
        attention = ((width + 2*self.kv_heads*self.head_dim, d), (d, width))
        return attention if self.experts else (*attention, (2*self.intermediate, d), (d, self.intermediate))

    @property
    def norm_widths(self):
        return (self.d_model,)*2 + (self.head_dim,)*(2 if self.qk_norm else 0)

    def storage(self, batch, context, *, fp8=False, kv_dtype=None, group_size: int = 64,
                tile_k: int | None = None):
        """Logical panel bytes including metadata padding, BF16 router and FP32 norms.

        Pass tile_k to account for per-tile metadata alignment padding (e.g. G128 at tile_k=512).
        """
        d, f, e = self.d_model, self.intermediate, self.experts
        def rows(k):
            if tile_k is None:
                return q4_packed_panel_rows(k, group_size)
            if type(tile_k) is not int or tile_k <= 0 or tile_k % group_size or k % tile_k:
                raise ValueError("tile_k must be a positive multiple of group_size dividing projection K")
            return (k // tile_k) * q4_packed_panel_rows(tile_k, group_size)
        expert = 4*(q4_packed_panel_rows(d, group_size)*2*f + q4_packed_panel_rows(f, group_size)*d)
        dense = sum(4*n*rows(k) for n, k in self.projections)
        fixed = dense + 2*d*e + 4*sum(self.norm_widths)
        if kv_dtype == INT4_KV_DTYPE:
            if type(context) is not int or context < 1 or context % 8 or self.head_dim % 64:
                raise ValueError("int4_g64 requires context divisible by 8 and head_dim divisible by 64")
            kv = 2*batch*self.kv_heads*(context//8)*self.head_dim*4
            scales = 2*batch*self.kv_heads*(self.head_dim//64)*context*2
        else:
            quantized = fp8 or (kv_dtype is not None and resolve_kv_dtype(kv_dtype) in FAST_KV_DTYPES)
            kv = 2*batch*self.kv_heads*context*self.head_dim*(1 if quantized else 2)
            scales = 2*batch*self.kv_heads*4 if quantized else 0
        return dict(weight_bytes=self.layers*(fixed + expert*e), fixed_bytes_per_layer=fixed,
                    expert_panel_bytes=expert if e else 0, kv_bytes_per_layer=kv,
                    kv_bytes_total=self.layers*kv, kv_scale_bytes=self.layers*scales,
                    resident_bytes=self.layers*(fixed + expert*e + kv + scales))


LLAMA3_8B = DecodeSpec(32, 4096, 32, 8, 128, 14336, 500_000., 1e-5, False)
QWEN3_8B = DecodeSpec(36, 4096, 32, 8, 128, 12288, 1_000_000., 1e-6, True)
QWEN3_30B_A3B = DecodeSpec(48, 2048, 32, 4, 128, 768, 1_000_000., 1e-6, True, 128, 8)


def recommended_dense_q4_mode(batch, *, layout=None):
    """Recommend a dense mode for the existing layout.

    Pass 12 measured 7–12% higher throughput and 4–5x lower Gaussian G64
    error for factored BF16 byte pairs versus wide MXU at B <= 16 on v6e.
    """
    if type(batch) is not int or not 1 <= batch <= 64:
        raise ValueError("expected 1..64 decode rows")
    if layout == "byte_pair":
        return "w4a8_byte_factored_bf16" if batch <= 16 else "w4a8_byte_mxu_bf16"
    if layout not in (None, "bf16_pair"):
        raise ValueError("expected bf16_pair or byte_pair")
    return "w4a16_factored_pair" if batch <= 16 else "w4a16_centered_mxu_bf16"


class DecodeConfig(NamedTuple):
    mode: str
    backend: str
    group_size: int
    kv_dtype: str
    tile_kv: int
    num_splits: int | None


def recommended_moe_workers(batch: int, *, arch: str = "v6e") -> int:
    """Select two-stage MoE worker count (Pass 19 live v6e sweep).

    Small batches (B <= 4) activate <=32 experts and need 1 worker so the 4-slot
    DMA ring stays saturated; intermediate batches (8 <= B <= 32, e.g. B=16)
    benefit from 4 workers (+2.7-4.1% on v6e); large batches (B > 32, e.g. B=64)
    return to 1 worker to avoid 4-worker staging/barrier overhead across 48L.
    """
    if type(batch) is not int or not 1 <= batch <= 64:
        raise ValueError("expected 1..64 decode rows")
    if arch not in ("v6e", "v5e"):
        raise ValueError("expected v6e or v5e")
    if arch == "v5e" or batch < 8 or batch > 32:
        return 1
    return 4


def recommended_dma_slots(arch: str = "v6e") -> int:
    """Default ring depth for pipelined Q4 decode (Pass 16 live v6e sweep)."""
    if arch == "v6e":
        return 4
    if arch == "v5e":
        return 2
    raise ValueError("expected v6e or v5e")


def recommended_tile_k(k_dim: int, *, group_size: int = 128, arch: str = "v6e", dma_slots: int = 4,
                       tile_n: int = 1024, vmem_limit_bytes: int = 48 << 20) -> int:
    """Choose the largest aligned K tile whose panel ring fits in half of VMEM."""
    if (type(k_dim) is not int or k_dim <= 0 or type(group_size) is not int or group_size not in (64, 128, 256)
            or arch not in ("v6e", "v5e") or type(dma_slots) is not int or dma_slots not in (2, 3, 4, 5, 6)
            or type(tile_n) is not int or tile_n <= 0 or tile_n % 128
            or type(vmem_limit_bytes) is not int or vmem_limit_bytes <= 0):
        raise ValueError("invalid Q4 tile dimensions, architecture or VMEM budget")
    candidates = (4096, 2048, 1024, 512, 256) if arch == "v6e" else (2048, 1024, 512, 256)
    for tk in candidates:
        if (k_dim % tk == 0 and tk % group_size == 0
                and dma_slots * q4_packed_panel_rows(tk, group_size) * tile_n * 4 <= vmem_limit_bytes // 2):
            return tk
    raise ValueError("no aligned Q4 tile fits the VMEM budget")


def recommended_tile_n(n_dim: int, *, batch: int = 64, arch: str = "v6e", group_size: int = 128,
                       dma_slots: int = 4, tile_k: int | None = None,
                       vmem_limit_bytes: int = 48 << 20) -> int:
    """Pick an aligned N tile, reserving half of VMEM for the rest of the stream."""
    if (type(n_dim) is not int or n_dim <= 0 or type(batch) is not int or not 1 <= batch <= 64
            or arch not in ("v6e", "v5e") or type(group_size) is not int or group_size not in (64, 128, 256)
            or type(dma_slots) is not int or not 2 <= dma_slots <= 6
            or tile_k is not None and (type(tile_k) is not int or tile_k <= 0 or tile_k % 128 or tile_k % group_size)
            or type(vmem_limit_bytes) is not int or vmem_limit_bytes <= 0):
        raise ValueError("invalid Q4 tile dimensions, batch, architecture or VMEM budget")
    rows = q4_packed_panel_rows(tile_k or max(group_size, 256), group_size)
    candidates = (1024, 512, 256, 128)
    if arch == "v6e" and batch >= 32:
        candidates = (2048, *candidates)
    for tn in candidates:
        if n_dim % tn == 0 and dma_slots * rows * tn * 4 <= vmem_limit_bytes // 2:
            return tn
    raise ValueError("no aligned Q4 tile fits the VMEM budget")


def recommended_decode_backend(context: int, *, batch: int = 64, arch: str = "v6e",
                               kv_dtype: str = "e5m2", batch_ring: bool = True) -> str:
    """Select attention for a layer-major bank with per-head or packed scales."""
    if type(context) is not int or context <= 0:
        raise ValueError("context must be a positive integer")
    if type(batch) is not int or not 1 <= batch <= 64:
        raise ValueError("expected 1..64 decode rows")
    if arch not in ("v6e", "v5e") or type(batch_ring) is not bool:
        raise ValueError("expected v6e or v5e and a boolean batch_ring")
    if kv_dtype == INT4_KV_DTYPE:
        if arch != "v6e":
            raise ValueError("int4_g64 requires v6e")
        return "v6e_batch_ring_decode" if batch_ring and context % 1024 == 0 else "xla_dequant_ref"
    if resolve_kv_dtype(kv_dtype) not in FAST_KV_DTYPES:
        raise ValueError("expected a one-byte KV dtype or int4_g64")
    if context >= 2048:
        if not batch_ring:
            return "xla_folded_pmask_chunked"
        if arch == "v6e":
            return "v6e_batch_ring_decode"
    return "xla_folded_pmask"


def recommended_fuse_post_qkv() -> str:
    """Keep split writes until XProf confirms faster inplace updates without full-cache copies."""
    return "split"


def recommended_decode_config(batch: int, *, kv_dtype: str = "e5m2", group_size: int = 128,
                              layout: str = "byte_pair", parity_ok: bool = True,
                              context: int | None = None, arch: str = "v6e",
                              batch_ring: bool = True) -> DecodeConfig:
    """Choose before packing the banks. Unknown context keeps the short-context policy.

    A failed parity gate or unsupported group selects the conservative G64
    factored path for the requested packing layout and cache format.
    """
    mode = recommended_dense_q4_mode(batch, layout=layout)
    backend = recommended_decode_backend(1 if context is None else context, batch=batch, arch=arch,
                                         kv_dtype=kv_dtype, batch_ring=batch_ring)
    if not parity_ok or type(group_size) is not int or group_size not in (64, 128, 256):
        mode, group_size = recommended_dense_q4_mode(1, layout=layout), 64
        backend = "xla_dequant_ref" if kv_dtype == INT4_KV_DTYPE else "xla_folded_pmask"
    return DecodeConfig(mode, backend, group_size, kv_dtype, 512, None)


class DecodeWeights(NamedTuple):
    norms: tuple
    projections: tuple
    router: object = None
    experts: PackedTpuMoeWeights | None = None


def rms_norm(x, weight, eps=1e-6):
    x = x.astype(jnp.float32)
    return x * lax.rsqrt(jnp.mean(x*x, axis=-1, keepdims=True) + eps) * weight


def route_top_k(x, router, top_k, *, logits_first=False):
    logits = jnp.matmul(x, router.T, preferred_element_type=jnp.float32)
    if logits_first:
        scores, ids = lax.top_k(logits, top_k)
        return ids, jax.nn.softmax(scores, axis=-1)
    scores, ids = lax.top_k(jax.nn.softmax(logits, axis=-1), top_k)
    return ids, scores / scores.sum(axis=-1, keepdims=True)


def rope_token(x, pos, spec, qk, *, interleaved=False):
    b, d, kv = len(x), spec.head_dim, spec.kv_heads
    q, k, v = jnp.split(x, (spec.n_heads*d, (spec.n_heads+kv)*d), axis=-1)

    def rotate(a, j):
        a = a.reshape(b, -1, d)
        if spec.qk_norm:
            a = rms_norm(a, qk[j], spec.eps)
        return _rotary(a, jnp.asarray(pos), d, theta=spec.theta, interleaved=interleaved)

    return rotate(q, 0).reshape(b, kv, -1, d), jnp.stack((rotate(k, 1), v.reshape(b, kv, d)))


def append_kv(cache, layer, pos, pair, scales=None, *, block_size=None, fwht_b64: bool = False):
    """Use calibrated scales for the current block. Never requantize prior tokens."""
    if isinstance(cache, PackedInt4KvCache):
        if scales is not None or block_size is not None:
            raise ValueError("int4_g64 carries its own per-token scales")
        return append_kv_int4_g64(cache, layer, pos, pair, fwht_b64=fwht_b64)
    if fwht_b64:
        raise ValueError("fwht_b64 requires int4_g64")
    if scales is not None:
        width = _block_width(scales[0], cache.shape[-4:], block_size)
        scale = lax.dynamic_index_in_dim(scales, pos // width, -2, keepdims=False)
        pair = encode_kv(pair, scale, cache.dtype)
    elif cache.dtype in FAST_KV_DTYPES:
        raise ValueError("quantized append requires calibrated scales")
    token = pair.astype(cache.dtype)[None, :, :, :, None, :]
    return lax.dynamic_update_slice(cache, token, (layer, 0, 0, 0, pos, 0))


def _validate_batch_ring(backend, batch_ring):
    if type(batch_ring) is not bool:
        raise ValueError("batch_ring must be bool")
    if backend == "v6e_batch_ring_decode" and not batch_ring:
        raise ValueError("v6e_batch_ring_decode conflicts with batch_ring=False")


def decode_attention(q, kv, pos, scales=None, *, backend="xla", interpret=False,
                     tile_kv=512, layer_idx=None, block_size=None, num_splits: int | None = None,
                     fwht_b64: bool = False, fp8_dot: bool | None = None,
                     v_mask: str | bool = "auto", batch_ring: bool = True):
    """[B,KV,G,D] GQA with a shared scalar position and inclusive causal prefix.

    Auto uses the ring for aligned INT4 or long per-head one-byte banks
    when the buffers fit in VMEM.
    Native FP8 dots require explicit opt-in. Only pass v_mask=False when
    unused V slots are finite. Packed scales always get a causal mask.
    """
    _validate_num_splits(num_splits)
    _validate_ring_options(fp8_dot, v_mask)
    _validate_batch_ring(backend, batch_ring)
    auto = backend == "auto"
    b, h, g, d = q.shape
    packed = isinstance(kv, PackedInt4KvCache)
    if fwht_b64 and not packed:
        raise ValueError("fwht_b64 requires int4_g64")
    if packed:
        _validate_int4_cache(kv)
        if scales is not None or block_size is not None or fp8_dot:
            raise ValueError("int4_g64 carries its own per-token scales and does not support fp8_dot")
        if (layer_idx is None or isinstance(layer_idx, int) and not 0 <= layer_idx < len(kv.codes)
                or kv.codes.shape[2:4] != (b, h) or kv.codes.shape[-1] != d):
            raise ValueError("invalid int4_g64 layer_idx or query shape")
        length = kv.codes.shape[-2]*8
        if auto:
            backend = recommended_decode_backend(length, batch=b, kv_dtype=INT4_KV_DTYPE, batch_ring=batch_ring)
        if backend not in ("xla", "xla_dequant_ref", "v6e_batch_ring_decode"):
            raise ValueError("int4_g64 requires v6e_batch_ring_decode or xla_dequant_ref")
    else:
        length = kv.shape[-2]
        if fp8_dot and kv.dtype not in (jnp.float8_e5m2, jnp.float8_e4m3fn):
            raise ValueError("native FP8 dots require FP8 KV")
        if auto:
            backend = "xla"
            if scales is not None and kv.dtype in FAST_KV_DTYPES:
                backend = recommended_decode_backend(length, batch=b, kv_dtype=kv.dtype, batch_ring=batch_ring)
                if backend == "v6e_batch_ring_decode" and (layer_idx is None or scales.shape[-2] != 1):
                    backend = "xla_folded_pmask"
    if backend in ("pallas_decode", "pallas_decode_fp8_dot", *PIPELINED_DECODE):
        k, v = (kv, None) if layer_idx is not None else kv
        ks, vs = (None, None) if scales is None else scales
        try:
            return flash_attn_fp8_kv_decode(
                q, k, v, pos, k_scale=ks, v_scale=vs, layer_idx=layer_idx, tile_kv=tile_kv,
                backend=backend if backend in PIPELINED_DECODE else "pallas_decode", num_splits=num_splits,
                fp8_dot=True if backend.endswith("fp8_dot") else fp8_dot, v_mask=v_mask, fwht_b64=fwht_b64,
                interpret=interpret, block_size=block_size).reshape(b, -1)
        except _RingVmemError:
            if not auto:
                raise
            backend = "xla_dequant_ref" if packed else "xla_folded_pmask_chunked"
    if packed:
        # Slice only the active layer before expanding the reference bank.
        layer = jax.tree.map(lambda a: lax.dynamic_slice_in_dim(a, layer_idx, 1), kv)
        kv = dequantize_kv_int4_g64(layer, fwht_b64=fwht_b64)[0]
        layer_idx, backend = None, "xla_dequant_ref"
    folded_chunk = backend == "xla_folded_pmask_chunked"
    if layer_idx is not None and not folded_chunk:
        kv = kv[layer_idx]
    if backend == "pallas":
        mask = jnp.broadcast_to(jnp.arange(length) <= pos, (b, 1, length))
        ks, vs = (None, None) if scales is None else scales
        return flash_attn_fp8_kv(q.reshape(b, 1, h*g, d), *kv, mask, kv_heads_first=True,
                                 k_scale=ks, v_scale=vs, fast=True, tile_kv=tile_kv, block_size=block_size,
                                 interpret=interpret).reshape(b, -1)
    if backend not in ("xla", "chunked", "xla_folded_bf16", "xla_folded_pmask", "xla_bf16_scores",
                       "xla_fp8_dot", "xla_fp8_dot_pmask", "xla_folded_pmask_exp2",
                       "xla_folded_pmask_chunked", "xla_dequant_ref", "xla_int8_dot_pmask"):
        raise ValueError("unknown decode attention backend")
    blocks = 1 if scales is None else scales.shape[-2]
    width = length if scales is None else _block_width(scales[0], kv.shape[-4:], block_size)
    if blocks == 1:
        width = length
    tile = tile_kv if (backend == "chunked" or folded_chunk) and width % tile_kv == 0 else width
    bf = jnp.bfloat16
    opts = dict(precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
    complete = isinstance(pos, int) and pos == length-1
    if backend == "xla_dequant_ref":
        # Independent full-stack oracle. The caller appends the quantized
        # token before dequantization, just as for the timed candidates.
        if scales is None:
            key, value = kv.astype(jnp.float32)
        else:
            key, value = (dequantize_kv(a, scale, block_size=block_size) for a, scale in zip(kv, scales))
        precision = lax.Precision.HIGHEST
        live = jnp.arange(length) <= pos
        logits = jnp.matmul(q.astype(jnp.float32), key.swapaxes(-1, -2), precision=precision) * d**-.5
        p = jax.nn.softmax(jnp.where(live, logits, -jnp.inf), axis=-1)
        out = jnp.matmul(jnp.where(live, p, 0.), jnp.where(live[:, None], value, 0.), precision=precision)
        return out.reshape(b, -1)
    if width*blocks > length:
        kv = jnp.pad(kv, ((0, 0),)*(kv.ndim-2) + ((0, width*blocks-length), (0, 0)))
        pos = jnp.minimum(pos, length-1)
        length, complete = width*blocks, False
    if backend.startswith("xla_") and not folded_chunk:
        if scales is None:
            raise ValueError("folded XLA decode requires scales")
        ks, vs = scales
        integer = backend == "xla_int8_dot_pmask"
        native = integer or backend in ("xla_fp8_dot", "xla_fp8_dot_pmask")
        base2 = integer or backend in ("xla_fp8_dot_pmask", "xla_folded_pmask_exp2")
        factor = d**-.5 * (1.4426950408889634 if base2 else 1.)
        query = q.astype(jnp.float32) * (ks * factor if blocks == 1 else factor)
        if integer:
            if kv.dtype != jnp.int8:
                raise ValueError("native INT8 dots require int8 KV")
            opts["preferred_element_type"] = jnp.int32
        elif native:
            if kv.dtype == jnp.uint8 and base2:
                kv = lax.bitcast_convert_type(kv, jnp.float8_e4m3fn)
            if kv.dtype not in (jnp.float8_e4m3fn, jnp.float8_e5m2):
                raise ValueError("native FP8 dots require E4M3FN or E5M2")
        if native:
            query, unit = quantize_query(query, kv.dtype)
            key, val = kv
        else:
            query = query.astype(bf)
            key, val = (a.astype(bf) if a.dtype != jnp.uint8 else swar_e4m3fn_decode_jax(a).astype(bf)
                        for a in kv)
        batch = ((0, 1), (0, 1))
        logits = lax.dot_general(query, key, (((3,), (3,)), batch), **opts).astype(jnp.float32)
        if native:
            logits = logits * unit
        if blocks > 1:
            if not complete:
                live_blocks = (jnp.arange(blocks, dtype=jnp.int32) * width <= pos)[None, None, :, None]
                ks = jnp.where(live_blocks, ks, 0.)
                vs = jnp.where(live_blocks, vs, 0.)
            logits = (logits.reshape(b, h, g, blocks, width) * ks[:, :, None]).reshape(logits.shape)
        if backend == "xla_bf16_scores":
            logits = logits.astype(bf)
        if not complete:
            # Mask both planes. A zero probability cannot suppress a NaN value.
            live = jnp.arange(length) <= pos
            logits = jnp.where(live, logits, -jnp.inf)
            val = jnp.where(live[:, None], val, jnp.zeros_like(val))
        scale = vs if blocks == 1 else 1.
        if base2 or native:
            origin = logits.max(-1, keepdims=True)
            if not complete:
                origin = jnp.where(origin == -jnp.inf, 0., origin)
            p = (jnp.exp2 if base2 else jnp.exp)(logits-origin)
            gain = probability_gain(query.dtype)
            scale = scale / (gain*jnp.maximum(p.sum(-1, keepdims=True), 1.))
            p = (jnp.rint(gain*p) if integer else gain*p).astype(query.dtype)
        else:
            p = jax.nn.softmax(logits, -1).astype(bf)
            if not complete:
                p = jnp.where(live, p, 0)
        if blocks == 1:
            out = lax.dot_general(p, val, (((3,), (2,)), batch), **opts).astype(jnp.float32)
        else:
            # Keep V in its original dot dtype. Scale each block's partial
            # numerator before reducing, using a single global softmax mass.
            probs = p.reshape(b, h, g, blocks, width)
            vals = val.reshape(b, h, blocks, width, d)
            dims = (((4,), (3,)), ((0, 1, 3), (0, 1, 2)))
            partial = lax.dot_general(probs, vals, dims, **opts).astype(jnp.float32)
            out = (partial * vs[..., None]).sum(axis=2)
        return (out * scale).reshape(b, -1)

    def load_plane(i, plane):
        if folded_chunk and layer_idx is not None:
            a = lax.dynamic_slice(kv, (layer_idx, plane, 0, 0, i*tile, 0), (1, 1, b, h, tile, d))[0, 0]
        else:
            a = lax.dynamic_slice_in_dim(kv, i*tile, tile, axis=-2)[plane]
        if a.dtype == jnp.uint8:
            a = swar_e4m3fn_decode_jax(a)
        return a.astype(bf)

    batch = ((0, 1), (0, 1))
    exp_fn = jnp.exp2 if folded_chunk else jnp.exp
    exp2_scale = 1.4426950408889634 if folded_chunk else 1.
    fold_scales = folded_chunk and blocks == 1
    if fold_scales:
        if scales is None:
            raise ValueError("folded XLA decode requires per-head scales")
        q = (q.astype(jnp.float32) * (scales[0] * d**-.5 * exp2_scale)).astype(bf)

    def scores(i, masked):
        offset = i*tile
        ks, vs = (1., 1.) if scales is None or fold_scales else lax.dynamic_slice_in_dim(
            scales, offset // width, 1, axis=-2)
        s = lax.dot_general(q.astype(bf), load_plane(i, 0), (((3,), (3,)), batch), **opts)
        if not fold_scales:
            s *= ks * d**-.5 * exp2_scale
        live = None
        if masked:
            live = offset + jnp.arange(tile) <= pos
            s = jnp.where(live, s, -jnp.inf)
        return s, vs, live

    def contract(i, p, vs, live):
        v = load_plane(i, 1)
        if live is not None:
            v = jnp.where(live[:, None], v, 0)
            p = jnp.where(live, p, 0.)
        return lax.dot_general(p.astype(bf), v, (((3,), (2,)), batch), **opts) * vs

    if tile == length and not folded_chunk:
        s, vs, live = scores(0, not complete)
        return contract(0, jax.nn.softmax(s, -1), vs, live).reshape(b, -1)

    def visit(i, state, masked):
        peak, mass, acc = state
        s, vs, live = scores(i, masked)
        origin = jnp.maximum(peak, s.max(axis=-1, keepdims=True))
        if masked:
            origin = jnp.where(origin == -jnp.inf, 0., origin)
        factor = exp_fn(peak - origin)
        p = exp_fn(s - origin)
        return origin, mass*factor + p.sum(-1, keepdims=True), acc*factor + contract(i, p, vs, live)

    def visit_full(i, state):
        return visit(i, state, False)

    def visit_tail(i, state):
        return visit(i, state, True)

    zeros = jnp.zeros((b, h, g, 1), jnp.float32)
    init = (zeros - jnp.inf, zeros, jnp.zeros(q.shape, jnp.float32))
    num_tiles = length // tile
    if folded_chunk and not complete:
        # Clamp before converting the inclusive position to a count to avoid int32 overflow.
        pos = jnp.minimum(jnp.asarray(pos, jnp.int32), length - 1)
        full_tiles = jnp.clip(lax.div(pos + 1, jnp.int32(tile)), 0, num_tiles)
        state = lax.fori_loop(0, full_tiles, visit_full, init)
        has_tail = (full_tiles < num_tiles) & (full_tiles * tile <= pos)
        _, mass, acc = lax.cond(has_tail, lambda s: visit_tail(full_tiles, s), lambda s: s, state)
    else:
        _, mass, acc = lax.fori_loop(0, num_tiles, visit_full if complete else visit_tail, init)
    if fold_scales:
        return (acc * (scales[1]/jnp.maximum(mass, 1.))).reshape(b, -1)
    return (acc/jnp.maximum(mass, 1.)).reshape(b, -1)


def make_decode(spec, mode, *, backend="xla", tile_kv=512, fusion=3, k_chunk=256, interpret=False,
                trace=False, mxu_prefix=0, expert_mode=None, uniform_symmetric_scale=None,
                compact_routes=False, expert_chunk=128, fuse_qkv_norm=False, block_size=None,
                fuse_post_qkv=False, dma_slots: int = 4, interleaved_rope=False,
                symmetric_zero_bias: bool = False, vmem_resident: bool = False,
                fuse_o_residual_norm: bool = False, group_size: int = 64, num_splits: int | None = None,
                two_stage_moe: bool = False, moe_workers: int | str = 4,
                expert_dma_slots: int | None = None, fwht_b64: bool = False,
                fp8_dot: bool | None = None, v_mask: str | bool = "auto", batch_ring: bool = True):
    """Build a stack carrying a layer-major array or PackedInt4KvCache.

    The optional trace returns per-layer residuals and selected expert IDs for
    accuracy and active-panel traffic accounting outside the timed execution.
    With trace="routes" only the final residual and route IDs are returned.
    K and N tiles are inferred from each projection bank. Pack with
    [L, N//tn, K//tile_k, packed_rows, tn], using a common tn within each
    fused stream. QKV may use a different tn from O and the FFN.
    fuse_post_qkv=True selects split KV writes. "inplace" instead updates
    aligned cache tiles through a Pallas input/output alias.
    Packed INT4 uses split token output for either fused mode. Its scales
    travel with the cache, so pass None for the external scales argument.
    For MoE, fuse_o_residual_norm returns both streams from the O kernel.
    vmem_resident mixes routes in the coarse expert kernel. two_stage_moe
    stages BF16 routes and reduces them in FP32. The optional zero-bias
    certification applies to both dense and expert banks.
    """
    _validate_num_splits(num_splits)
    _validate_ring_options(fp8_dot, v_mask)
    _validate_batch_ring(backend, batch_ring)
    if two_stage_moe and (not spec.experts or vmem_resident):
        raise ValueError("two_stage_moe requires experts and vmem_resident=False")
    if moe_workers != "auto" and (type(moe_workers) is not int or moe_workers < 1):
        raise ValueError("moe_workers must be a positive integer or 'auto'")
    if type(group_size) is not int or group_size not in (64, 128, 256):
        raise ValueError("group_size must be 64, 128 or 256")
    layout = "byte_pair" if mode.startswith("w4a8") else "bf16_pair"
    if mode in ("w4a16_mxu_pipelined", "w4a8_int8_fast_pipelined"):
        layout = "legacy"
    if fusion not in (0, 2, 3) or mxu_prefix and layout != "bf16_pair":
        raise ValueError("invalid decode fusion or prefix")
    if type(fuse_post_qkv) is not bool and fuse_post_qkv not in ("split", "inplace"):
        raise ValueError("fuse_post_qkv must be False, True, split or inplace")
    fuse_mode = "split" if fuse_post_qkv is True else fuse_post_qkv
    # Pass 11's four-slot dense stream used two slots for its expert banks.
    expert_slots = (expert_dma_slots if expert_dma_slots is not None else
                    (2 if dma_slots == 4 and not (vmem_resident or two_stage_moe) else dma_slots))

    def decode(x, weights, pos, scales, cache, *, first_layer=0):
        # For contexts larger than HBM, the caller may stage consecutive
        # cache segments and feed each residual to the next segment.
        packed = isinstance(cache, PackedInt4KvCache)
        if packed:
            _validate_int4_cache(cache)
            if (scales is not None or block_size is not None or cache.codes.shape[2:4] != (len(x), spec.kv_heads)
                    or cache.codes.shape[-1] != spec.head_dim):
                raise ValueError("invalid int4_g64 cache shape or external scales")
        elif (scales is None) != (cache.dtype == jnp.bfloat16):
            raise ValueError("expected BF16 cache or scaled one-byte cache")
        elif scales is not None and (cache.dtype not in FAST_KV_DTYPES
                                     or scales.shape[:-2] != cache.shape[:-2] or scales.shape[-1] != 1):
            raise ValueError("invalid scaled one-byte cache")
        layers = len(cache.codes) if packed else len(cache)
        if layers > spec.layers or weights.projections[0].shape[0] != spec.layers:
            raise ValueError("inconsistent layer count")
        if isinstance(first_layer, int) and not 0 <= first_layer <= spec.layers - layers:
            raise ValueError("invalid cache segment")
        if spec.experts and (weights.experts is None or weights.experts.q4_layout != layout
                             or weights.experts.group_size != group_size):
            raise ValueError("expert panels do not match decode layout")

        if fuse_mode:
            cos_sin = _rope_tables(jnp.asarray(pos), spec.head_dim, spec.theta, 1.)

        def layer(local, state, variant, fuse):
            i = first_layer + local
            x, cache = state
            n1, n2, *qk = (n[i] for n in weights.norms)
            banks = weights.projections

            def stream(a, panels, **kwargs):
                stage_inputs = (a.shape[-1],)
                if len(panels) > 1:
                    hidden = panels[-2].shape[1] * panels[-2].shape[-1] // 2
                    stage_inputs = stage_inputs * (len(panels)-1) + (hidden,)
                tile_ks = tuple(k // p.shape[2] for k, p in zip(stage_inputs, panels))
                tile_k = tile_ks[0] if all(t == tile_ks[0] for t in tile_ks) else tile_ks
                return q4_fused_decode(a, panels, i, mode=variant, q4_layout=layout,
                                       tile_k=tile_k, k_chunk=k_chunk,
                                       uniform_symmetric_scale=uniform_symmetric_scale,
                                       symmetric_zero_bias=symmetric_zero_bias, group_size=group_size,
                                       rms_eps=spec.eps, dma_slots=dma_slots, interpret=interpret, **kwargs)

            qkv = (stream(x, banks[:1], input_norm=n1) if fuse_qkv_norm else
                   stream(rms_norm(x, n1, spec.eps), banks[:1]))
            scale = None if scales is None else scales[local]
            if fuse_mode:
                q, result = post_qkv_rope_kv_write(
                    qkv, pos, n_heads=spec.n_heads, kv_heads=spec.kv_heads, head_dim=spec.head_dim,
                    theta=spec.theta, eps=spec.eps, q_norm=qk[0] if spec.qk_norm else None,
                    k_norm=qk[1] if spec.qk_norm else None, interleaved=interleaved_rope,
                    cache=None if packed else cache, layer_idx=local, scales=scale, block_size=block_size,
                    kv_dtype=jnp.bfloat16 if packed else None, fuse_kv_write="split" if packed else fuse_mode,
                    cos_sin=cos_sin, interpret=interpret)
                if packed:
                    pair = result
                else:
                    cache = result
            else:
                q, pair = rope_token(qkv, pos, spec, qk, interleaved=interleaved_rope)
            if packed or not fuse_mode:
                cache = append_kv(cache, local, pos, pair, scale, block_size=block_size, fwht_b64=fwht_b64)
            a = decode_attention(q, cache, pos, scale, backend=backend, interpret=interpret,
                                 fwht_b64=fwht_b64, fp8_dot=fp8_dot, v_mask=v_mask, batch_ring=batch_ring,
                                 tile_kv=tile_kv, layer_idx=local, block_size=block_size, num_splits=num_splits)
            ids = None
            if not spec.experts and fuse == 3:
                x = stream(a, banks[1:], residual=x, norm=n2)
            else:
                if spec.experts and fuse_o_residual_norm:
                    x, y = stream(a, banks[1:2], residual=x, norm=n2)
                else:
                    x = x + stream(a, banks[1:2])
                    y = rms_norm(x, n2, spec.eps)
                if spec.experts:
                    ids, probs = route_top_k(y, weights.router[i], spec.top_k, logits_first=compact_routes)
                    resolved_workers = (recommended_moe_workers(len(x), arch=weights.experts.arch)
                                        if moe_workers == "auto" else moe_workers)
                    x = x + ragged_gmm_moe(y, weights.experts, ids, probs, layer_idx=i,
                                           compact_routes=compact_routes, k_chunk=expert_chunk,
                                           vmem_resident=vmem_resident, dma_slots=expert_slots,
                                           two_stage_moe=two_stage_moe, moe_workers=resolved_workers,
                                           symmetric_zero_bias=symmetric_zero_bias,
                                           q4_decode=expert_mode or variant, interpret=interpret)
                elif fuse == 2:
                    x = x + stream(y, banks[2:])
                else:
                    gate, up = jnp.split(stream(y, banks[2:3]), 2, axis=-1)
                    x = x + stream(jax.nn.silu(gate)*up, banks[3:])
            if trace == "routes":
                return (x, cache), ids
            return (x, cache), (x, ids) if trace else None

        def step(state, i):
            if mxu_prefix:
                return lax.cond(first_layer+i < mxu_prefix, lambda: layer(i, state, "w4a16_mxu_pair", 0),
                                lambda: layer(i, state, mode, fusion))
            return layer(i, state, mode, fusion)

        result, history = lax.scan(step, (x.astype(jnp.float32), cache),
                                   jnp.arange(layers, dtype=jnp.int32))
        if trace == "routes":
            return (result[0], history), result[1]
        return (history, result[1]) if trace else result

    return decode


def make_decode_burst(spec, mode, *, burst_steps: int = 1, return_history: bool = False,
                      num_splits: int | None = None, **kwargs):
    """Feed the residual stream through consecutive positions in one device loop.

    Donate argument 4 of the jitted function to reuse the cache allocation.
    Dynamic positions must be in bounds for the entire burst.
    """
    if type(burst_steps) is not int or burst_steps not in (1, 4, 8, 16):
        raise ValueError("burst_steps must be 1, 4, 8 or 16")
    if kwargs.get("trace") and (burst_steps > 1 or return_history):
        raise ValueError("trace requires a single decode step without return_history")
    decode = make_decode(spec, mode, num_splits=num_splits, **kwargs)

    def burst(x, weights, pos, scales, cache, *, first_layer=0):
        cache_len = cache.codes.shape[-2]*8 if isinstance(cache, PackedInt4KvCache) else cache.shape[-2]
        if cache_len < burst_steps:
            raise ValueError("cache shorter than burst_steps")
        if isinstance(pos, int) and not 0 <= pos <= cache_len - burst_steps:
            raise ValueError("burst position outside cache")
        if burst_steps == 1 and not return_history:
            return decode(x, weights, pos, scales, cache, first_layer=first_layer)
        x = x.astype(jnp.float32)

        def body(t, state):
            cur, kv, *history = state
            pos_t = jnp.asarray(pos, jnp.int32) + jnp.int32(t)
            nxt, kv = decode(cur, weights, pos_t, scales, kv, first_layer=first_layer)
            if return_history:
                return nxt, kv, history[0].at[t].set(nxt)
            return nxt, kv

        if return_history:
            history = jnp.zeros((burst_steps, *x.shape), x.dtype)
            _, cache, history = lax.fori_loop(0, burst_steps, body, (x, cache, history))
            return history, cache
        return lax.fori_loop(0, burst_steps, body, (x, cache))

    return burst
