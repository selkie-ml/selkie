"""Compact legal-score vectors in ascending vocabulary order."""
from contextlib import AbstractContextManager
import operator
import os

import numpy as np

from . import _native, policy


RISK_FORCED = 0  # 00: out-degree == 1 (overrides semantic labels)
RISK_PROSE = 1   # 01: free prose
RISK_STRUCT = 2  # 10: digits / ops / delimiters / structural
RISK_ENUM = 3    # 11: enum / copy / dead / conservative unknown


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
                         max_plan_bytes=64 * 1024 * 1024, token_risk_classes=None):
        """Oversized plans borrow the input tables. Keep them unchanged until close."""
        t = _native.array(transitions, dtype=np.int32)
        c = token_classes
        if (t.ndim != 2 or not t.size or not isinstance(c, np.ndarray) or c.ndim != 1
                or not c.size or not c.flags.c_contiguous or c.dtype.kind not in "iu"):
            raise ValueError("expected nonempty int32[S,C] and contiguous integer[V]")
        states, classes = t.shape
        v, reject = c.size, operator.index(reject)
        r = token_risk_classes
        if r is not None:
            if (type(r) is not np.ndarray or r.ndim != 1 or r.shape != (v,)
                    or not r.flags.c_contiguous or r.dtype.kind not in "iu"):
                raise ValueError("token_risk_classes must be contiguous integer[V]")
            if int(r.min()) < 1 or int(r.max()) > 3:
                raise ValueError("token_risk_classes values must be in 1..3")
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
        self._risk_bits = None
        self._risk_labels = None
        # Python integer arithmetic. Bound even alternating singleton spans,
        # native metadata copies, array headers, 2-bit risk sidecar, and per-state scratch.
        sidecar_bytes = (states + 3) // 4
        bound = t.nbytes + c.nbytes + 32*v + states * (8192 + 13*v) + sidecar_bytes
        self.oversized = bound > budget
        if self.oversized:
            self._t, self._classes = t.view(), c.view()
            if r is not None:
                self._risk_labels = r.view()
                self._risk_labels.flags.writeable = False
        else:
            self._t, self._classes = t.copy(), c.copy()
        self._t.flags.writeable = self._classes.flags.writeable = False
        if not self.oversized:
            risk_buf = np.zeros(sidecar_bytes, dtype=np.uint8)
            for state in range(states):
                mask = self._mask(state)
                ids = _immutable(np.flatnonzero(mask).astype(np.uint32))
                if ids.size == 0:
                    risk = RISK_ENUM
                elif ids.size == 1:
                    risk = RISK_FORCED
                elif r is not None:
                    risk = int(r[ids].max())
                else:
                    risk = RISK_ENUM
                risk_buf[state >> 2] |= np.uint8(risk << (2 * (state & 3)))
                edges = np.flatnonzero(np.diff(mask, prepend=False, append=False)).astype(np.uint32)
                count = edges.size // 2
                meta = _immutable(np.r_[np.array([v, count], np.uint32), edges])
                bits = _immutable(np.packbits(mask, bitorder="little"))
                regime = next((k for k, pair in policy.REGIMES.items()
                               if pair == (count, ids.size)), None)
                jit = bool(regime and policy.certified("dfa", (states, v), reuse, regime))
                plan = _native.Plan.create(_native.DFA, meta=meta, jit=jit) if count else None
                self._cache.append((ids, meta, bits, plan))
            self._risk_bits = _immutable(risk_buf)
        return self

    def _mask(self, state):
        return self._t[state, self._classes] != self._reject

    def _state(self, state):
        if self._closed:
            raise RuntimeError("closed grammar")
        return _index(state, self._states)

    @property
    def risk_bits(self):
        if self._closed:
            raise RuntimeError("closed grammar")
        return None if self._risk_bits is None else self._risk_bits.view()

    def risk_of(self, state) -> int:
        state = self._state(state)
        if not self.oversized:
            return (int(self._risk_bits[state >> 2]) >> (2 * (state & 3))) & 3
        mask = self._mask(state)
        count = int(mask.sum())
        if count == 0:
            return RISK_ENUM
        if count == 1:
            return RISK_FORCED
        if self._risk_labels is None:
            return RISK_ENUM
        return int(self._risk_labels[mask].max())

    def classify_state(self, state) -> int:
        return self.risk_of(state)

    def probe_risk(self, state) -> int:
        return self.risk_of(state)

    def forced_token(self, state) -> int | None:
        state = self._state(state)
        if not self.oversized:
            if ((int(self._risk_bits[state >> 2]) >> (2 * (state & 3))) & 3) != RISK_FORCED:
                return None
            return int(self._cache[state][0][0])
        mask = self._mask(state)
        if int(mask.sum()) != 1:
            return None
        return int(np.flatnonzero(mask)[0])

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
            if (np.shares_memory(x, y) or np.shares_memory(self._t, y)
                    or np.shares_memory(self._classes, y)
                    or (self._risk_labels is not None and np.shares_memory(self._risk_labels, y))):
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
        self._t = self._classes = self._risk_bits = self._risk_labels = None

    def __exit__(self, *args):
        self.close()
