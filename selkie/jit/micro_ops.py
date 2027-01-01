"""FP32 arithmetic and persistent sparse plans."""
from contextlib import AbstractContextManager
from functools import lru_cache
import operator
import os

import numpy as np

from . import _native, policy
from .w69c_gather import GatherReducePlan as GatherReducePlan

DEFAULTS = (1.37, -0.25, -4., 4.)


def _arithmetic(x, r, p, y):
    with np.errstate(over="ignore", invalid="ignore"):
        z = x * p[0] + p[1]
        sig = np.float32(.5) + np.float32(.5) * z / (np.float32(1) + np.abs(z))
        raw = z * sig + r
        # Preserve NaNs and the sign of zero at equal bounds, as in std::min/max.
        np.copyto(y, np.where(raw < p[2], p[2], np.where(raw > p[3], p[3], raw)))


@lru_cache(maxsize=16)
def _fused_plan(lib, pid, params, jit):
    return _native.Plan.create(_native.FUSED, params=np.frombuffer(params, np.float32), jit=jit)


def fused_f32(x, residual, *, scale=1.37, bias=-0.25, low=-4.0, high=4.0, out=None,
              expected_reuse=1):
    y = _native.arithmetic_inputs(x, residual, out)
    reuse = operator.index(expected_reuse)
    with np.errstate(over="ignore"):
        p = np.asarray([scale, bias, low, high], np.float32)
    if p.shape != (4,) or not np.isfinite(p).all() or p[2] > p[3] or reuse < 0:
        raise ValueError("invalid arithmetic parameters or reuse")
    lib = _native.load_native()
    if lib:
        jit = (np.array_equal(p, np.asarray(DEFAULTS, np.float32))
               and policy.certified("fused", x.shape, reuse))
        plan = _fused_plan(lib, os.getpid(), p.tobytes(), jit)
        if plan:
            plan.run(x, residual, y)
            return y
    _arithmetic(x, residual, p, y)
    return y


class SparsePlan(AbstractContextManager):
    @classmethod
    def compile(cls, weights, *, expected_reuse):
        reuse = operator.index(expected_reuse)
        if (not isinstance(weights, np.ndarray) or weights.dtype != np.float32
                or weights.ndim not in (1, 2) or not weights.size or reuse < 0
                or max(weights.shape) >= 2**32 or not np.isfinite(weights).all()):
            raise ValueError("expected finite nonempty FP32 vector or matrix and valid reuse")
        self = cls()
        self._closed = False
        self.shape = weights.shape
        self._dense = np.array(weights, order="C", copy=True)
        self._dense.flags.writeable = False
        matrix = self._dense.reshape(-1, self.shape[-1])
        rows, cols = matrix.shape
        i, j = np.nonzero(matrix)
        if i.size >= 2**32:
            raise ValueError("too many offsets")
        boundaries = np.bincount(i, minlength=rows).cumsum()
        self._meta = np.concatenate(([cols, rows, 0], boundaries, j)).astype(np.uint32)
        self._values = matrix[i, j]
        self._meta.flags.writeable = self._values.flags.writeable = False
        self._plan = None
        if self.shape in ((4096,), (32, 1024)) and i.size <= .15 * matrix.size:
            dot = weights.ndim == 1
            op = "sparse_dot" if dot else "sparse_matvec"
            jit = i.size >= .05 * matrix.size and policy.certified(op, self.shape, reuse)
            self._plan = _native.Plan.create(_native.SPARSE_DOT if dot else _native.SPARSE_MATVEC,
                                             meta=self._meta, weights=self._values, jit=jit)
        return self

    def run(self, x, *, out=None):
        if self._closed:
            raise RuntimeError("closed sparse plan")
        _native.array(x, shape=(self.shape[-1],))
        y = _native.output(out, self.shape[:-1])
        if np.shares_memory(x, y):
            raise ValueError("overlapping sparse output")
        if self._plan and self._plan.pid == os.getpid() and np.isfinite(x).all():
            self._plan.run(x, None, y)
        else:
            np.matmul(self._dense, x, out=y)
        return y

    def close(self):
        self._closed = True
        if self._plan:
            self._plan.close()
        self._dense = self._meta = self._values = None

    def __exit__(self, *args):
        self.close()
