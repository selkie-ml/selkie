"""Outward-rounded post-RoPE key boxes for complete, committed KV pages."""
from __future__ import annotations

import math
from operator import index

import numpy as np

from selkie.speculate.types import WipeReceipt


def _lut():
    exp, frac = np.divmod(np.arange(128), 8)
    pos = np.where(exp == 0, frac * 2.**-9, np.ldexp(1. + frac / 8., exp - 7))
    pos[-1] = np.nan
    values = np.concatenate((pos, -pos))
    values.flags.writeable = False
    return values


_VALUES = _lut()
_PAGE = 64


def decode_e4m3fn(codes):
    """Decode all 256 OCP bit patterns, including signed zeros and both NaNs."""
    return _VALUES[np.asarray(codes, dtype=np.uint8)]


def _encode(x, upward):
    # Search the monotone finite half of the LUT. Reversing sign swaps
    # floor and ceil. Saturation alone is insufficient for page pruning.
    x = np.asarray(x)
    # Preserve inputs within a long-double ULP of a grid point. Promote
    # integers before abs so the most negative signed integer cannot wrap.
    if x.dtype.kind != "f":
        x = x.astype(np.float64)
    negative = np.signbit(x)
    mag = np.abs(x)
    codes = np.searchsorted(_VALUES[:127], mag)
    codes = np.minimum(codes, 126)
    floor = codes - (_VALUES[codes] > mag)
    rounded = np.where(negative ^ upward, codes, floor)
    return (np.where(np.isnan(x), 127, rounded) | (negative.astype(np.int64) << 7)).astype(np.uint8)


def encode_e4m3fn_floor(x):
    """Round toward -inf within the finite range, saturating outside it."""
    return _encode(x, False)


def encode_e4m3fn_ceil(x):
    """Round toward +inf within the finite range, saturating outside it."""
    return _encode(x, True)


def verify_box_enclosure(q, keys_post_rope, box_scores) -> int:
    """Count violated (page, query head) bounds for one layer, ignoring its tail."""
    q_raw = np.asarray(q)
    keys_raw = np.asarray(keys_post_rope)
    work = np.result_type(q_raw.dtype, keys_raw.dtype, np.float64)
    keys = np.asarray(keys_raw, dtype=work)
    if keys.ndim == 4 and len(keys) == 1:
        keys = keys[0]
    t, h, d = keys.shape
    q = np.asarray(q_raw, dtype=work)
    scores = np.asarray(box_scores)
    n = t // _PAGE
    if (not h or not d or not q.size or q.shape != (len(q), d) or len(q) % h
            or scores.shape != (n, len(q))):
        raise ValueError("incompatible query, key or score shape")
    pages = keys[:n * _PAGE].reshape(n, _PAGE, h, d)
    with np.errstate(invalid="ignore", over="ignore"):
        dots = np.einsum("hgd,pthd->pthg", q.reshape(h, -1, d), pages)
        peak = dots.max(axis=1).reshape(scores.shape) / np.sqrt(work.type(d))
    return int(np.count_nonzero(~((scores >= peak) | np.isposinf(scores))))


class FP8PageIndex:
    """Per-layer and KV-head index. Only verified keys can seal pages.

    Page IDs are physical chronological IDs starting at position zero.
    Unbounded pages are mandatory even if their count exceeds the routing budget.
    """

    page_size = _PAGE

    def __init__(self, num_layers: int, max_pages: int, kv_heads: int, head_dim: int,
                 *, page_size: int = _PAGE, sinks: int = 16, window: int = 256,
                 top_r: int = 8):
        shape = tuple(map(index, (num_layers, max_pages, kv_heads, head_dim)))
        if min(shape) < 1 or page_size != _PAGE or window < _PAGE or min(sinks, top_r) < 0:
            raise ValueError("expected positive dimensions, P=64, W>=64 and nonnegative sinks/R")
        self.num_layers, self.max_pages, self.kv_heads, self.head_dim = shape
        self.sinks, self.window, self.top_r = map(index, (sinks, window, top_r))
        self.k_min_fp8 = np.zeros(shape, np.uint8)
        self.k_max_fp8 = np.zeros(shape, np.uint8)
        self.overflow_mask = np.zeros(shape[:-1], bool)
        self._tail = np.zeros((num_layers, _PAGE, kv_heads, head_dim), np.float64)
        self._staged = []
        self._speculating = False
        self.committed_len = self.epoch = 0

    @property
    def sealed_pages(self):
        return self.committed_len // _PAGE

    def box_bytes(self, num_pages=None):
        """Payload only, excluding flags and the working tail. Defaults to allocated capacity."""
        n = self.max_pages if num_pages is None else index(num_pages)
        if n < 0:
            raise ValueError("negative page count")
        return 2 * self.num_layers * n * self.kv_heads * self.head_dim

    @staticmethod
    def overhead_pct_bf16_kv():
        return 100. * 2 / (4 * _PAGE)

    def _keys(self, keys):
        a = np.asarray(keys)
        if a.ndim == 3 and self.num_layers == 1:
            a = a[None]
        if (a.ndim != 4 or a.shape[0] != self.num_layers or a.dtype.kind not in "iuf"
                or a.shape[2:] != (self.kv_heads, self.head_dim)):
            raise ValueError("expected keys [layers,tokens,kv_heads,head_dim]")
        return a

    def _commit(self, a):
        t = a.shape[1]
        if self.committed_len + t > self.max_pages * _PAGE:
            raise ValueError("page capacity exceeded")
        if not t:
            return
        tail_dtype = (a.dtype if a.dtype.kind == "f" and a.itemsize > self._tail.itemsize
                      else self._tail.dtype)
        used = self.committed_len % _PAGE
        first_page = self.sealed_pages
        pending_seals = []
        new_tail = np.zeros_like(self._tail, dtype=tail_dtype)
        try:
            rem = a
            if used:
                take = min(t, _PAGE - used)
                if used + take == _PAGE:
                    boundary = np.empty_like(self._tail, dtype=tail_dtype)
                    try:
                        boundary[:, :used] = self._tail[:, :used]
                        boundary[:, used:] = rem[:, :take]
                        pending_seals.append((first_page, self._seal(boundary)))
                    finally:
                        boundary.fill(0)
                    first_page += 1
                else:
                    new_tail[:, :used] = self._tail[:, :used]
                    new_tail[:, used:used + take] = rem[:, :take]
                rem = rem[:, take:]
            whole = rem.shape[1] // _PAGE * _PAGE
            if whole:
                pending_seals.append((first_page, self._seal(rem[:, :whole])))
                first_page += whole // _PAGE
            if rem.shape[1] > whole:
                new_tail[:, :rem.shape[1] - whole] = rem[:, whole:]
            # Publish all newly sealed pages, tail, length and epoch atomically.
            for start_p, (k_min, k_max, ovf) in pending_seals:
                dst = slice(start_p, start_p + k_min.shape[1])
                self.k_min_fp8[:, dst] = k_min
                self.k_max_fp8[:, dst] = k_max
                self.overflow_mask[:, dst] = ovf
            old_tail = self._tail
            self._tail = new_tail
            new_tail = None
            old_tail.fill(0)
            self.committed_len += t
            self.epoch += 1
        finally:
            if new_tail is not None:
                new_tail.fill(0)
            for _, arrays in pending_seals:
                for arr in arrays:
                    arr.fill(0)

    def _seal(self, a):
        n = a.shape[1] // _PAGE
        pages = a.reshape(self.num_layers, n, _PAGE, self.kv_heads, self.head_dim)
        lo, hi = pages.min(axis=2), pages.max(axis=2)
        ovf = ~((lo >= -448.) & (hi <= 448.)).all(axis=-1)
        return encode_e4m3fn_floor(lo), encode_e4m3fn_ceil(hi), ovf

    def commit_tokens(self, keys_post_rope):
        if self._speculating:
            raise RuntimeError("finish the speculative round first")
        self._commit(self._keys(keys_post_rope))

    def begin_speculative(self):
        if self._speculating:
            raise RuntimeError("already drafting")
        self._speculating = True

    def stage_draft_tokens(self, keys_post_rope):
        if not self._speculating:
            raise RuntimeError("no speculative round")
        self._staged.append(self._keys(keys_post_rope).copy())

    def rollback_speculative(self):
        for a in self._staged:
            a.fill(0)
        self._staged.clear()
        self._speculating = False

    def commit_speculative(self, accepted_keys):
        if not self._speculating:
            raise RuntimeError("no speculative round")
        try:
            self._commit(self._keys(accepted_keys))
        finally:
            self.rollback_speculative()

    def wipe(self):
        buffers = (self.k_min_fp8, self.k_max_fp8, self.overflow_mask, self._tail, *self._staged)
        for a in buffers:
            a.fill(0)
        self._staged.clear()
        self._speculating = False
        self.committed_len = self.epoch = 0
        return WipeReceipt(sum(a.nbytes for a in buffers), all(not a.any() for a in buffers), 0)

    def _layer(self, layer):
        if not 0 <= index(layer) < self.num_layers:
            raise ValueError("invalid layer")

    def box_scores(self, layer, q):
        """Return guarded FP64 upper bounds [sealed pages, query heads]."""
        self._layer(layer)
        q_raw = np.asarray(q)
        q = np.asarray(q_raw, dtype=np.float64)
        h, d, n = self.kv_heads, self.head_dim, self.sealed_pages
        if q.ndim != 2 or q.shape[1] != d or not len(q) or len(q) % h:
            raise ValueError("invalid grouped query shape")
        grouped = q.reshape(h, -1, d)
        lo = decode_e4m3fn(self.k_min_fp8[layer, :n])
        hi = decode_e4m3fn(self.k_max_fp8[layer, :n])
        max_abs_k = np.maximum(abs(lo), abs(hi))
        # Accumulate by sign to avoid materializing [page,head,group,dim].
        # Bound rounding of both dot products and scaling by a multiple of
        # gamma_(D+2) times the absolute dot envelope, even under cancellation.
        fp = np.finfo(np.float64)
        narrow_guard = 0.
        bad_q_heads = None
        if q_raw.dtype.kind == "f" and q_raw.dtype.itemsize > 8:
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                bad_q = ~np.isfinite(q_raw) | (np.abs(q_raw) > fp.max)
                bad_q_heads = bad_q.any(axis=1)
                safe_raw = np.where(bad_q, 0., q_raw)
                safe_f64 = np.where(bad_q, 0., q)
                q_diff = np.abs(safe_raw - safe_f64.astype(q_raw.dtype))
                q_err = np.where(q_diff > 0, np.maximum(q_diff.astype(np.float64), fp.smallest_subnormal), 0.)
                narrow_guard = 2. * np.einsum("phd,hgd->phg", max_abs_k, q_err.reshape(h, -1, d))
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            dot = np.einsum("phd,hgd->phg", lo, np.minimum(grouped, 0.))
            dot += np.einsum("phd,hgd->phg", hi, np.maximum(grouped, 0.))
            envelope = np.einsum("phd,hgd->phg", max_abs_k, abs(grouped))
            guard = 4 * (d + 2) * (fp.eps * envelope + fp.smallest_subnormal) + narrow_guard
            upper = np.nextafter((dot + guard) / math.sqrt(d), np.inf)
        upper[~np.isfinite(upper)] = np.inf
        upper[self.overflow_mask[layer, :n]] = np.inf
        out = upper.reshape(n, len(q))
        if bad_q_heads is not None and bad_q_heads.any():
            out[:, bad_q_heads] = np.inf
        return out

    def group_max_scores(self, layer, q):
        scores = self.box_scores(layer, q)
        return scores.reshape(len(scores), self.kv_heads, len(q) // self.kv_heads).max(axis=2)

    def select_pages(self, layer, q, query_pos, top_r=None):
        """Chronological page IDs per KV head. Ties favor the earlier page."""
        r = self.top_r if top_r is None else index(top_r)
        end = index(query_pos) + 1
        if r < 0 or end < 1:
            raise ValueError("negative budget or position")
        scores = self.group_max_scores(layer, q)
        # Eligible iff the page intersects [sinks, end-window).
        left = self.sinks // _PAGE
        right = min(self.sealed_pages, (end - self.window + _PAGE - 1) // _PAGE)
        if end - self.window <= self.sinks:
            right = left
        result = []
        for column in scores[left:right].T:
            order = np.argsort(-column, kind="stable")
            count = max(r, np.count_nonzero(np.isposinf(column)))
            result.append(np.sort(order[:count]) + left)
        return result

    def visible_positions(self, layer, selected_pages_for_head, query_pos):
        self._layer(layer)
        end = index(query_pos) + 1
        pages = np.asarray(selected_pages_for_head)
        if (end < 1 or pages.ndim != 1 or (pages.size and (pages.dtype.kind not in "iu"
                or pages.min() < 0 or pages.max() >= self.sealed_pages))):
            raise ValueError("invalid position or page IDs")
        positions = pages.astype(np.intp)[:, None] * _PAGE + np.arange(_PAGE)
        return np.unique(np.concatenate((np.arange(min(self.sinks, end)),
                                         positions[positions < end],
                                         np.arange(max(0, end - self.window), end))))
