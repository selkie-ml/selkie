import ctypes as ct
import subprocess
import sys
import unittest

import numpy as np

from selkie.backends.cpu_sme import cpu58_ops as ops


def ordered(x, weight, active):
    # Use the C library's single-rounding fmaf for arbitrary FP32 operands.
    fma = ct.CDLL(None).fmaf
    fma.argtypes = [ct.c_float] * 3
    fma.restype = ct.c_float
    out = np.zeros((len(x), len(weight)), np.float32)
    for m, row in enumerate(x):
        for n, w in enumerate(weight):
            acc = 0.
            for k in range(len(row)):
                if active[m, k]:
                    acc = fma(row[k], w[k], acc)
                if (k + 1) % 256 == 0 or k + 1 == len(row):
                    out[m, n] += np.float32(acc)
                    acc = 0.
    return out


class SparseTests(unittest.TestCase):
    def test_ordered_layouts(self):
        rng = np.random.default_rng(58)
        m, n = 2, 7
        for k in (1, 2, 3, 15, 16, 31, 32, 63, 64, 255, 256, 257, 513):
            x = rng.standard_normal((m, k), np.float32)
            groups = (k + 63) // 64
            for q4, bias in ((False, False), (True, False), (True, True)):
                if q4:
                    w = rng.integers(0, 16, (n, k), np.uint8)
                    params = [rng.standard_normal((n, groups), np.float32) for _ in range(1 + bias)]
                    weights = w * np.repeat(params[0], 64, axis=1)[:, :k]
                    if bias:
                        weights += np.repeat(params[1], 64, axis=1)[:, :k]
                else:
                    w = (rng.standard_normal((n, k), np.float32).view(np.uint32) >> 16).astype(np.uint16)
                    weights = (w.astype(np.uint32) << 16).view(np.float32)
                    params = []
                for kn in (False, True):
                    units = k if kn else (k + 15) // 16
                    mask = (rng.random((m, units)) < .13).astype(np.uint8)
                    mask[0, -1] = 5
                    active = mask if kn else np.repeat(mask, 16, axis=1)[:, :k]
                    expected = ordered(x, weights, active)
                    physical = w.T.copy() if kn else w
                    if q4:
                        physical = (ops.pack_q4_kn if kn else ops.pack_q4_nk)(physical)
                        if (n if kn else k) % 2:
                            physical[:, -1] |= 0xf0
                    args = [x, physical, mask, *(a.T.copy() if kn else a for a in params)]
                    for workers in (1, 2, 4):
                        plan = ops.MaskedLinearPlan(m, n, k, kn=kn, q4=q4, workers=workers)
                        for _ in range(3):
                            actual = plan.run(*args)
                            self.assertEqual(actual.tobytes(), expected.tobytes(), (kn, q4, bias, k))
                        self.assertEqual(plan.stats()["workers"], workers)
                        dense = ops.MaskedLinearPlan(m, n, k, kn=kn, q4=q4, force_dense=True)
                        self.assertEqual(dense.run(*args).tobytes(), expected.tobytes())
                        self.assertEqual(dense.stats()["mode"], 0)

    def test_hysteresis_and_recalibration(self):
        k = 16 * 100
        p = ops.MaskedLinearPlan(1, 4, k)
        x = np.ones((1, k), np.float32)
        w = np.full((4, k), 0x3f80, np.uint16)

        def tick(count):
            mask = (np.arange(100)[None] < count).astype(np.uint8)
            self.assertTrue(np.all(p.run(x, w, mask) == 16 * count))
            s = p.selector_state()
            self.assertEqual(s["last_active_blocks"], count)
            self.assertEqual(s["last_union_density"], count / 100)
            return s["mode"], s["streak"]

        self.assertEqual(tick(49), (0, 1))
        self.assertEqual(tick(49), (0, 2))
        self.assertEqual(tick(52), (0, 0))
        for i in (1, 2, 3):
            self.assertEqual(tick(49), (int(i == 3), i))
        self.assertEqual(tick(52)[0], 1)
        self.assertTrue(1.03 <= p.stats()["ratio"] < 1.10)
        self.assertEqual(tick(60), (0, 0))
        self.assertEqual(p.stats()["switch_count"], 2)
        tick(0)
        p.host = ops.make_host(2)
        self.assertEqual(tick(0), (0, 1))
        profile = ops.CpuIsaProfile(ops.CPU58_ABI, ct.sizeof(ops.CpuIsaProfile))
        p.host.profile = ct.pointer(profile)
        self.assertEqual(tick(0), (0, 1))
        profile.sync_ns[2] = np.nan
        self.assertEqual(tick(0), (0, 0))
        profile.sync_ns[2] = 0
        p.flags |= ops.C58_FORCE_DENSE
        for _ in range(4):
            self.assertEqual(tick(0), (0, 0))

    def test_exact_entry_crossings(self):
        k = 300 * 16
        for q4, counts in ((False, (150, 125, 100, 75, 75)), (True, (264, 251, 238, 225, 225))):
            for m, count in enumerate(counts, 1):
                x = np.ones((m, k), np.float32)
                mask = np.zeros((m, 300), np.uint8)
                mask[:, :count] = 1
                if q4:
                    args = np.ones((1, k // 2), np.uint8), mask, np.ones((1, k // 64), np.float32)
                else:
                    args = np.full((1, k), 0x3f80, np.uint16), mask
                p = ops.MaskedLinearPlan(m, 1, k, q4=q4)
                for step in range(3):
                    p.run(x, *args)
                    self.assertEqual(p.stats()["ratio"], 1.10)
                    self.assertEqual(p.stats()["mode"], int(step == 2))

    def test_layout_rejections_and_output_sentinel(self):
        x = np.ones((2, 17), np.float32)
        w = np.ones((3, 17), np.uint16)
        out = np.full((2, 3), 41, np.float32)
        for flags, shape, code in (
            (ops.C58_BLOCK16, (3, 17), ops.C58_EFALLBACK),
            (ops.C58_BLOCK16, (17, 3), ops.C58_EFALLBACK),
            (ops.C58_BLOCK16, (2, 3, 17), ops.C58_EFALLBACK),
            (0, (2, 17), ops.C58_EFALLBACK),
            (ops.C58_BLOCK16 | ops.C58_KN, (2, 2), ops.C58_EINVAL),
            (ops.C58_BLOCK16 | ops.C58_PREFETCH, (2, 2), ops.C58_EINVAL),
        ):
            with self.assertRaises(ops.Cpu58Error) as error:
                ops.MaskedLinearPlan(2, 3, 17, flags=flags).run(x, w, np.ones(shape, np.uint8), out=out)
            self.assertEqual(error.exception.code, code)
            self.assertTrue(np.all(out == 41))

    def test_boundary_and_wipe(self):
        lib, host = ops._library(), ops.make_host()
        x = np.ones((1, 4), np.float32)
        w = np.ones((4, 4), np.uint16)
        y = np.zeros_like(x)

        def spec():
            return ops._call(32, ops.C58_BLOCK16, (1, 4, 4, 0),
                             [x, w, np.ones((1, 1), np.uint8)], [y])

        n = ct.c_uint64()
        self.assertEqual(lib.cpu58_c_size(host, spec(), n), 0)
        p = ops._aligned(n.value + 64)
        base = p.ctypes.data
        for field, val in (("abi", 2), ("size", 80), ("nin", 2), ("nout", 0), ("op", 42)):
            c = spec()
            setattr(c, field, val)
            p.fill(255)
            self.assertLess(lib.cpu58_c_init(host, c, base, p.size), 0)
            self.assertFalse(p.any())
        for field, val in (("data", None), ("data", x.ctypes.data + 1),
                           ("dtype", 11), ("ndim", 0), ("bytes", 7),
                           ("data", 2**64 - 4)):
            c = spec()
            setattr(getattr(c, "in")[0], field, val)
            self.assertLess(lib.cpu58_c_size(host, c, n), 0)
        c = spec()
        c.p[7] = 1
        self.assertEqual(lib.cpu58_c_size(host, c, n), ops.C58_EINVAL)
        c = spec()
        c.out[0].dim[3] = 1
        self.assertEqual(lib.cpu58_c_size(host, c, n), ops.C58_EINVAL)
        c = spec()
        c.out[0].dim[0] = 2**63
        self.assertEqual(lib.cpu58_c_size(host, c, n), ops.C58_EOVERFLOW)
        c = spec()
        c.out[0].data = x.ctypes.data
        self.assertEqual(lib.cpu58_c_size(host, c, n), ops.C58_EINVAL)
        host.cap = 0
        self.assertEqual(lib.cpu58_c_size(host, spec(), n), ops.C58_EINVAL)
        host.cap = 1
        for field in ("abi", "size"):
            bad_host = ops.make_host()
            setattr(bad_host, field, 0)
            self.assertEqual(lib.cpu58_c_size(bad_host, spec(), n), ops.C58_EABI)
        bad_host = ops.make_host(2, ops.CpuParallel())
        self.assertEqual(lib.cpu58_c_size(bad_host, spec(), n), ops.C58_EINVAL)
        self.assertEqual(lib.cpu58_c_init(host, spec(), base + 1, n.value), ops.C58_EINVAL)
        self.assertEqual(lib.cpu58_c_init(host, spec(), base, n.value - 1), ops.C58_ESPACE)
        self.assertEqual(lib.cpu58_c_init(host, spec(), base, n.value), 0)
        size = ct.c_uint64()
        self.assertEqual(lib.cpu58_c_work(host, base, n.value - 1, size), ops.C58_ESPACE)
        self.assertEqual(lib.cpu58_c_work(host, base + 1, n, size), ops.C58_EINVAL)
        self.assertEqual(lib.cpu58_c_work(host, base, n, size), 0)
        work = ops._aligned(size.value + 64)
        for ptr, count, rc in ((work.ctypes.data, size.value - 1, ops.C58_ESPACE),
                               (work.ctypes.data + 1, size, ops.C58_EINVAL),
                               (None, size, ops.C58_EINVAL), (base, size, ops.C58_EINVAL)):
            self.assertEqual(lib.cpu58_c_run(host, base, n, spec(), ptr, count), rc)
        for pos in (0, 4, 8, 32, 48, 100):
            p[pos] ^= 1
            self.assertLess(lib.cpu58_c_work(host, base, n, size), 0)
            self.assertLess(lib.cpu58_c_run(host, base, n, spec(), work.ctypes.data, size), 0)
            p[pos] ^= 1
        self.assertFalse(y.any())

    def test_no_native_allocator(self):
        path = ops._library()._name
        symbols = subprocess.check_output(["nm", "-u", path], text=True)
        for name in ("malloc", "calloc", "realloc", "_Znwm", "_Znam"):
            self.assertNotIn(name, symbols)
        nm_cmd = ["nm", "-gU", path] if sys.platform == "darwin" else ["nm", "-D", "--defined-only", path]
        defined = subprocess.check_output(nm_cmd, text=True)
        exported = sorted(line.split()[-1].lstrip("_") for line in defined.splitlines()
                          if len(line.split()) >= 3 and line.split()[1] in ("T", "W"))
        self.assertEqual(exported, ["cpu58_c_init", "cpu58_c_run", "cpu58_c_size", "cpu58_c_work"])

    def test_alias_no_wipe_metadata_and_hysteresis_reset(self):
        lib, host = ops._library(), ops.make_host()
        x = np.full((1, 1600), 1.0, np.float32)
        w = np.full((4, 1600), 0x3f80, np.uint16)
        mask = (np.arange(100)[None] < 40).astype(np.uint8)
        y = np.full((1, 4), 7.5, np.float32)
        # Plan overlapping caller-owned output must fail WITHOUT erasing output.
        pbuf = ops._aligned(4096)
        out_alias = np.frombuffer(pbuf, np.float32, count=4)
        out_alias[:] = 9.25
        c_alias = ops._call(32, ops.C58_BLOCK16, (1, 4, 1600, 0), [x, w, mask], [out_alias])
        self.assertEqual(lib.cpu58_c_init(host, c_alias, pbuf.ctypes.data, pbuf.size), ops.C58_EINVAL)
        self.assertTrue(np.all(out_alias == 9.25))
        # Output overlapping CpuCall / CpuView metadata must be rejected.
        c_meta = ops._call(32, ops.C58_BLOCK16, (1, 4, 1600, 0), [x, w, mask], [y])
        c_meta.out[0].data = ct.addressof(c_meta)
        self.assertEqual(lib.cpu58_c_init(host, c_meta, pbuf.ctypes.data, pbuf.size), ops.C58_EINVAL)
        # Two qualifying steps, then a rejected call, must reset streak to 0.
        p = ops.MaskedLinearPlan(1, 4, 1600)
        p.run(x, w, mask)
        p.run(x, w, mask)
        self.assertEqual((p.stats()["mode"], p.stats()["streak"]), (0, 2))
        with self.assertRaisesRegex(ops.Cpu58Error, "EINVAL"):
            p.run(x, w, np.ones((1, 100), np.uint8)[:, :50])
        self.assertEqual((p.stats()["mode"], p.stats()["streak"]), (0, 0))
        p.run(x, w, mask)
        self.assertEqual((p.stats()["mode"], p.stats()["streak"]), (0, 1))
        # Real multi-thread host callback parity.
        tp = ops.MaskedLinearPlan(1, 4, 1600, workers=4)
        host_t, keep = ops.make_threaded_host(4)
        tp.host = host_t
        tp._keep_cb = keep
        self.assertEqual(tp.run(x, w, mask).tobytes(), p.run(x, w, mask).tobytes())
