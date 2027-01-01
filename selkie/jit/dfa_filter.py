"""Compact legal-score vectors in ascending vocabulary order."""
from contextlib import AbstractContextManager
import operator
import os

import numpy as np

from . import _native, policy


def _immutable(a):
    return np.frombuffer(a.tobytes(), dtype=a.dtype)


def _index(i, size):
    i = operator.index(i)
    if not 0 <= i < size:
        raise ValueError("invalid state or token")
    return i


class DfaFilter(AbstractContextManager):
    @classmethod
    def from_transitions(cls, transitions, token_classes, *, reject=-1, expected_reuse=2,
                         max_plan_bytes=64 * 1024 * 1024):
        """Oversized plans borrow the input tables. Keep them unchanged until close."""
        t = _native.array(transitions, dtype=np.int32)
        c = token_classes
        if (t.ndim != 2 or not t.size or not isinstance(c, np.ndarray) or c.ndim != 1
                or not c.size or not c.flags.c_contiguous or c.dtype.kind not in "iu"):
            raise ValueError("expected nonempty int32[S,C] and contiguous integer[V]")
        states, classes = t.shape
        v, reject = c.size, operator.index(reject)
        budget = min(64 << 20, operator.index(max_plan_bytes))
        reuse = operator.index(expected_reuse)
        if (budget < 0 or reuse < 0 or states > 2**31 or v >= 2**32
                or not -(2**31) <= reject < 2**31 or 0 <= reject < states
                or int(c.min()) < 0 or int(c.max()) >= classes):
            raise ValueError("invalid grammar bounds, budget or reuse")
        for start in range(0, t.size, 65536):
            block = t.reshape(-1)[start:start+65536]
            if np.any((block != reject) & ((block < 0) | (block >= states))):
                raise ValueError("invalid transition")
        self = cls()
        self._closed = False
        self._reject = reject
        self._states, self._v = states, v
        self._cache = []
        # Python integer arithmetic. Bound even alternating singleton spans,
        # native metadata copies, array headers and per-state scratch space.
        bound = t.nbytes + c.nbytes + 32*v + states * (8192 + 13*v)
        self.oversized = bound > budget
        if self.oversized:
            self._t, self._classes = t.view(), c.view()
        else:
            self._t, self._classes = t.copy(), c.copy()
        self._t.flags.writeable = self._classes.flags.writeable = False
        if not self.oversized:
            for state in range(states):
                mask = self._mask(state)
                ids = _immutable(np.flatnonzero(mask).astype(np.uint32))
                edges = np.flatnonzero(np.diff(mask, prepend=False, append=False)).astype(np.uint32)
                count = edges.size // 2
                meta = _immutable(np.r_[np.array([v, count], np.uint32), edges])
                bits = _immutable(np.packbits(mask, bitorder="little"))
                regime = next((k for k, pair in policy.REGIMES.items()
                               if pair == (count, ids.size)), None)
                jit = bool(regime and policy.certified("dfa", (states, v), reuse, regime))
                plan = _native.Plan.create(_native.DFA, meta=meta, jit=jit) if count else None
                self._cache.append((ids, meta, bits, plan))
        return self

    def _mask(self, state):
        return self._t[state, self._classes] != self._reject

    def _state(self, state):
        if self._closed:
            raise RuntimeError("closed grammar")
        return _index(state, self._states)

    def legal_ids(self, state):
        state = self._state(state)
        if self.oversized:
            return _immutable(np.flatnonzero(self._mask(state)).astype(np.uint32))
        return self._cache[state][0].view()

    def filter(self, state, logits, *, out=None):
        state = self._state(state)
        x = np.asarray(logits)
        if x.shape != (self._v,) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError("logits must be a finite real vector of vocabulary length")
        if self.oversized:
            mask = self._mask(state)
            y = _native.output(out, (int(mask.sum()),), x.dtype)
            if np.shares_memory(x, y):
                raise ValueError("overlapping scores")
            y[:] = x[mask]
            return y
        ids, _, _, plan = self._cache[state]
        y = _native.output(out, ids.shape, x.dtype)
        if np.shares_memory(x, y):
            raise ValueError("overlapping scores")
        if (plan and plan.pid == os.getpid() and x.dtype == np.float32
                and x.flags.c_contiguous and x.flags.aligned):
            plan.run(x, None, y)
        else:
            np.take(x, ids, out=y)
        return y

    def advance(self, state, token_id):
        state = self._state(state)
        token = _index(token_id, self._v)
        return int(self._t[state, self._classes[token]])

    def close(self):
        self._closed = True
        for _, _, _, plan in self._cache:
            if plan:
                plan.close()
        self._cache.clear()
        self._t = self._classes = None

    def __exit__(self, *args):
        self.close()
