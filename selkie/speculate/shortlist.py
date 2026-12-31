"""Append-only, episode-local vocabulary expansion for a static shortlist."""
from itertools import chain
from operator import index

import numpy as np

from .types import WipeReceipt


class DynamicShortlist:
    """Keep static rank order, then first observation order. Mask -1 padding.

    active_ids() returns a borrowed view valid until the next mutation.
    Read version before reusing an adapter's projection of this view.
    """
    sentinel = -1

    def __init__(self, static_ids, prompt=(), *, vocab_size=None):
        self.vocab_size = vocab_size
        static = tuple(map(self._checked, static_ids))
        if len(set(static)) != len(static):
            raise ValueError("Duplicate static ID")
        # Immutable backing storage prevents callers from re-enabling writes.
        self.static_ids = np.frombuffer(np.asarray(static, np.int64).tobytes(), np.int64)
        self._static = frozenset(static)
        self._seen = set()
        self._buffer = np.zeros(0, np.int64)
        self.version = 0
        self.observe_committed(prompt)

    def _checked(self, token):
        token = index(token)
        if not 0 <= token < (self.vocab_size if self.vocab_size is not None else 1 << 63):
            raise ValueError("Token outside shortlist vocabulary")
        return token

    @property
    def size(self):
        return len(self.static_ids) + len(self._seen)

    def _reserve(self, size):
        padded = (size + 63) // 64 * 64
        if padded <= self._buffer.size:
            return
        old = self._buffer
        self._buffer = np.full(max(padded, 2 * old.size), self.sentinel, np.int64)
        if old.size:
            self._buffer[:self.size] = old[:self.size]
            old.fill(0)
        else:
            self._buffer[:len(self.static_ids)] = self.static_ids

    def observe_committed(self, tokens):
        fresh = dict.fromkeys(t for t in map(self._checked, tokens)
                              if t not in self._static and t not in self._seen)
        if fresh:
            start = self.size
            self._reserve(start + len(fresh))
            self._buffer[start:start + len(fresh)] = list(fresh)
            self._seen.update(fresh)
            self.version += 1

    def mount_evidence(self, spans):
        self.observe_committed(chain.from_iterable(spans))

    def active_ids(self):
        self._reserve(self.size)
        padded = (self.size + 63) // 64 * 64
        return np.frombuffer(memoryview(self._buffer).toreadonly(), dtype=np.int64, count=padded)

    def wipe(self):
        old = self._buffer
        old.fill(0)
        self._seen.clear()
        self._buffer = np.zeros(0, np.int64)
        self.version += 1
        return WipeReceipt(old.nbytes, not old.any(), 0)
