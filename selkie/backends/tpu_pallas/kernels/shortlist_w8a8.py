"""Ordered, bucketed W8A8 head using the tiled Mosaic INT8 projection."""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np

from ....contracts import require
from ....dsl import AlgebraicRuleId
from ....lower.algebraic_exposure import validate_shortlist_static
from ....lower.execution_plan import ShortlistBinding, select_shortlist_bucket
from .w8a8_dense import quantize_int8, w8a8_dense


def validate_shortlist(binding):
    require(isinstance(binding, ShortlistBinding)
            and binding.rule_id == AlgebraicRuleId.SHORTLIST_DOT.value
            and all(type(x) is int and x >= 0 for x in (
                binding.static_n, binding.ring_n, binding.vocab, binding.bucket_n, binding.count))
            and type(binding.capacity) is int and binding.capacity == 0
            and 0 < binding.count < binding.vocab <= 2**31
            and binding.count == binding.static_n + binding.ring_n
            and binding.bucket_n == select_shortlist_bucket(binding.count)
            and binding.preserve_duplicates is True and type(binding.invalid_id) is int
            and binding.invalid_id == -1 and binding.invalid_score == "-inf",
            "invalid shortlist binding")


def pack_shortlist_ids_strict(static, fifo, vocab, bucket_n):
    """Host boundary. Validate before even handing IDs to x64-disabled JAX."""
    validate_shortlist_static(static, vocab)
    require(type(fifo) is np.ndarray and fifo.ndim == 1 and fifo.dtype == np.int32,
            "expected one-based int32 FIFO")
    count = static.size + fifo.size
    require(type(bucket_n) is int and bucket_n == select_shortlist_bucket(count),
            "incorrect shortlist bucket")
    ids = np.full(bucket_n, -1, np.int32)
    ids[:static.size] = static
    valid = (fifo > 0) & (fifo <= vocab)
    ids[static.size:count][valid] = fifo[valid] - 1
    return ids


def _rotate(hidden):
    """Seven FP32 butterfly stages with the signed FWHT128 output lanes."""
    require(hidden.shape[1] % 128 == 0, "signed rotation requires K divisible by 128")
    x = hidden.astype(jnp.bfloat16).astype(jnp.float32)
    for stride in (1, 2, 4, 8, 16, 32, 64):
        a, b = x.reshape(-1, 2, stride).transpose(1, 0, 2)
        x = jnp.stack((a + b, a - b), axis=1)
    words = np.array([0x81c3725b, 0x45ab239d, 0x0379cae5, 0x9bd10687], np.uint32)
    bits = words >> np.arange(32, dtype=np.uint32)[:, None]
    sign = 1 - 2 * (bits.reshape(128) & 1).astype(np.float32)
    return (x.reshape(-1, 128) * jnp.float32(128 ** -.5) * sign).reshape(hidden.shape)


def shortlist_w8a8(hidden, codes, scales, ids, *, count=None, shortlist=None, rot128=False, softcap=0.,
                   return_bucket: bool = False, arch="v6e", interpret=False):
    """Score packed IDs, slicing both outputs to the static logical count by default.

    With return_bucket=True an enclosing jit can pass count as a scalar operand.
    The output extent stays fixed and all lanes past count carry sentinels.
    The only weight panel passed to Mosaic is the gathered shortlist.
    """
    require(hidden.ndim == codes.ndim == 2 and hidden.shape[1] == codes.shape[1]
            and hidden.dtype in (jnp.float32, jnp.bfloat16) and codes.dtype == jnp.int8
            and 0 < codes.shape[0] <= 2**31 and scales.shape == (codes.shape[0],)
            and scales.dtype == jnp.float32, "invalid W8A8 head")
    require(ids.ndim == 1 and ids.dtype == jnp.int32, "expected packed int32 shortlist")
    require(type(return_bucket) is bool, "return_bucket must be a static boolean")
    if shortlist is not None:
        validate_shortlist(shortlist)
        require(codes.shape[0] == shortlist.vocab
                and (count is None or type(count) is int and count == shortlist.count),
                "shortlist binding mismatch")
        count = shortlist.count
    count = ids.size if count is None else count
    if return_bucket and isinstance(count, jax.Array):
        require(count.ndim == 0 and count.dtype == jnp.int32
                and ids.size == select_shortlist_bucket(ids.size), "invalid shortlist bucket or count")
        # Reject mismatched runtime counts with an entirely invalid bucket,
        # without reading a scalar back to the host.
        lower = 0 if ids.size == 64 else ids.size // 2 + 1
        count = jnp.where((count >= lower) & (count <= ids.size), count, 0)
    else:
        require(ids.size == select_shortlist_bucket(count), "incorrect shortlist bucket")
        count = np.int32(count)
    require(type(rot128) is bool and math.isfinite(softcap) and softcap >= 0,
            "invalid shortlist transform")
    scores, result = _score_bucket(hidden, codes, scales, ids, count,
                                   rot128=rot128, softcap=softcap, arch=arch, interpret=interpret)
    if return_bucket:
        return scores, result
    return scores[:, :count], result[:count]


@partial(jax.jit, static_argnames=("rot128", "softcap", "arch", "interpret"))
def _score_bucket(hidden, codes, scales, ids, count, *, rot128, softcap, arch, interpret):
    """Keep count dynamic inside the reusable, fixed-output Mosaic executable."""
    valid = (ids >= 0) & (ids <= codes.shape[0] - 1) & (jnp.arange(ids.size) < count)
    address = jnp.where(valid, ids, 0)
    weights = jnp.where(valid[:, None], jnp.asarray(codes)[address], jnp.int8(0))
    sw = jnp.where(valid, jnp.asarray(scales)[address], 0.)
    x = jnp.asarray(hidden)
    q, sx = quantize_int8(_rotate(x) if rot128 else x)
    acc = w8a8_dense(q, weights, arch=arch, interpret=interpret,
                     tile_n=128 if ids.size <= 128 else None)
    dots = acc.astype(jnp.float32) * (sx[:, None] * sw)
    if softcap:
        dots = jnp.where(jnp.isfinite(dots), softcap * jnp.tanh(dots / softcap), dots)
    scores = jnp.where(valid, dots.astype(jnp.bfloat16).astype(jnp.float32), -jnp.inf)
    return scores, jnp.where(valid, ids, -1)
