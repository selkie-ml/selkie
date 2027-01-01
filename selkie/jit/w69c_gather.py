"""Opt-in immutable FP32 gather reduction for stationary index patterns."""
from contextlib import AbstractContextManager
import ctypes as c
import hashlib
import sys
from dataclasses import replace

import numpy as np

from selkie.representation_contracts import (
    ARM_MIN_REUSE_TOKENS, SjGatherPlanSpec, digest_json, gather_image_bytes, validate_sj_gather_plan_spec,
)
from . import _native as native


class GatherReducePlan(native.Plan, AbstractContextManager):
    @classmethod
    def compile(cls, indices, *, source_blocks, expected_reuse, block_floats=32,
                l1i_bytes=None, min_reuse_tokens=ARM_MIN_REUSE_TOKENS, cyclic_layers=1,
                contention_class="unknown", code_budget=None, require_jit=False,
                evidence_digest="", translation=None, other_code_bytes=0):
        if translation is not None:
            translation.to_dict()
            discovered = translation.l1i_bytes if translation.engine == "cpu" else None
            l1i_bytes = (min(discovered, l1i_bytes) if discovered and l1i_bytes is not None
                         else discovered)
        ids = np.asarray(indices)
        if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
                or type(source_blocks) is not int or type(block_floats) is not int
                or not 0 < block_floats < 2**30 or not 0 < source_blocks
                or max(source_blocks, ids.size) * block_floats * 4 > sys.maxsize
                or ids.size >= 2**32 or int(ids.min()) < 0
                or int(ids.max()) >= min(source_blocks, 2**32)
                or type(expected_reuse) is not int or expected_reuse < 0
                or type(min_reuse_tokens) is not int or min_reuse_tokens < ARM_MIN_REUSE_TOKENS
                or type(cyclic_layers) is not int or cyclic_layers < 1
                or type(evidence_digest) is not str
                or (code_budget is not None and (type(code_budget) is not int or code_budget < 0))):
            raise ValueError("invalid gather geometry, indices or reuse")
        ids = ids.astype(np.uint32, copy=True)
        size = gather_image_bytes(ids.size)
        spec = SjGatherPlanSpec(
            op_digest=digest_json(("fp32-fma8-v1", source_blocks, block_floats)),
            pattern_digest=hashlib.sha256(ids.tobytes()).hexdigest(),
            max_code_bytes=size, min_reuse_tokens=min_reuse_tokens, emitted_code_bytes=size,
            source_blocks=source_blocks, block_bytes=4 * block_floats,
            contention_class=contention_class, l1i_bytes=l1i_bytes)
        spec.to_dict()
        try:
            validate_sj_gather_plan_spec(spec, l1i_bytes=l1i_bytes,
                                         expected_reuse_tokens=expected_reuse, cyclic_layers=cyclic_layers,
                                         other_code_bytes=other_code_bytes)
            if code_budget is not None and size > code_budget:
                raise ValueError("unsupported width or cyclic code budget exceeded")
            eligible = True
        except ValueError:
            if require_jit:
                raise
            eligible = False
        lib = native.load_native()
        h = native.Handle()
        if hasattr(lib, "sjg_create"):
            from .build_ext import jit_probe_all
            args = (1, native._ptr(ids, native.P(native.U32)), ids.size, source_blocks,
                    spec.block_bytes)
            if eligible and jit_probe_all().available:
                native.check(lib.sjg_create(*args, size, c.byref(h)))
            else:
                native.check(lib.sjg_create_aot(*args, c.byref(h)))
        plan = cls(lib, h)
        plan._ids = np.frombuffer(ids.tobytes(), dtype=np.uint32)
        plan._width = block_floats
        plan._source_blocks = source_blocks
        plan._code_bytes = size
        used, jit = native.Size(), native.U32()
        if h:
            native.check(lib.sjg_info(h, c.byref(used), c.byref(jit)))
        plan._using_jit, plan._emitted_bytes = bool(jit.value), used.value
        plan._evidence_digest = evidence_digest
        plan._spec = replace(spec, emitted_code_bytes=used.value)
        if (require_jit and not plan._using_jit) or (plan._using_jit and used.value != size):
            plan.close()
            raise RuntimeError("gather JIT unavailable or unexpected image length")
        return plan

    @property
    def spec(self):
        return self._spec

    @property
    def evidence_digest(self):
        return self._evidence_digest

    @property
    def production_admitted(self):
        return bool(self._using_jit and self._evidence_digest)

    @property
    def code_bytes(self):
        return self._code_bytes

    @property
    def using_jit(self):
        return self._using_jit

    @property
    def emitted_bytes(self):
        return self._emitted_bytes

    def _destroy(self, handle):
        if handle:
            native.check(self.lib.sjg_destroy(handle))

    def __exit__(self, *exc):
        self.close()

    def run(self, x, pool, *, out=None):
        width = self._width
        y = native.output(out, (1,))
        for a, n in ((x, self._ids.size), (pool, self._source_blocks)):
            native.array(a)
            if a.shape not in ((n * width,), (n, width)) or np.shares_memory(a, y):
                raise ValueError("invalid gather shape or output overlap")
        with self.borrow() as h:
            if h:
                args = native.SjArgs(native._ptr(x), native._ptr(pool), native._ptr(y))
                result, ticket = native.U64(), native.U64()
                native.check(self.lib.sjg_run(h, c.byref(args), c.byref(result), c.byref(ticket)))
                if result.value != self._ids.size or not ticket.value:
                    raise RuntimeError("invalid gather completion")
            else:
                # Compiler unavailable. Keep the native eight-lane FMA order.
                fma = c.CDLL(None).fmaf
                fma.argtypes, fma.restype = [c.c_float] * 3, c.c_float
                lanes = np.zeros(8, np.float32)
                rows = pool.reshape(-1, width)
                for a, i in zip(x.reshape(-1, width), self._ids):
                    for j, (u, v) in enumerate(zip(a, rows[i])):
                        lanes[j % 8] = fma(u, v, lanes[j % 8])
                b = lanes[:4] + lanes[4:]
                y[0] = (b[0] + b[1]) + (b[2] + b[3])
        return y
