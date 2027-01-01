import unittest

import numpy as np

from selkie.backends.cpu_sme import cpu58_ops as ops


def widen(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def reference(x, weights):
    # Finite BF16 products in this fixture fit exactly into binary64.
    # Round the running accumulator to float32 after every addition.
    x, w = widen(x).astype(np.float64), widen(weights).astype(np.float64)
    out = np.zeros((1, len(w)), np.float32)
    for start in range(0, w.shape[1], 256):
        acc = np.zeros(len(w), np.float32)
        for k in range(start, min(start + 256, w.shape[1])):
            acc = (x[0, k] * w[:, k] + acc).astype(np.float32)
        out += acc
    return out


def pack(a):
    p = ops.pack_bf16_panel(a)
    if a.shape[0] % 32:
        p[-1, :, a.shape[0] % 32:, :] = 0x7fc1
    if a.shape[1] % 2:
        p[:, -1, :, 1] = 0xff80
    return p


class DictionaryTests(unittest.TestCase):
    def check_layout(self, w, mode):
        n, k = w.shape
        packed = pack(w)
        plan = ops.Bf16DictPlan(packed, n, k)
        packed.fill(0)
        stats = plan.stats()
        self.assertEqual(stats["modes"], (mode,) * ((n + 31) // 32))
        self.assertEqual(stats["raw_total_bytes"], stats["plan_bytes"])
        self.assertEqual(stats["plan_bytes"], 256 + 32 * len(packed) + packed.nbytes)
        self.assertEqual(stats["compressed_total_bytes"],
                         256 + 32 * len(packed) + sum(stats["panel_bytes"]))
        self.assertLessEqual(stats["compressed_total_bytes"], plan._plan.size)
        if mode == ops.MODE_RAW:
            self.assertEqual(stats["compressed_total_bytes"], stats["raw_total_bytes"])
        else:
            self.assertLess(stats["compressed_total_bytes"], stats["raw_total_bytes"])
        np.testing.assert_array_equal(plan.decode(), w)
        return plan

    def test_special_bits_and_admission(self):
        edge = np.array([0, 0x8000, 1, 0x807f, 0x0080, 0x8080, 0x7f80, 0xff80,
                         0x7fc1, 0xffd5, 0x7f81, 0x7f7f, 0xff7f, 0x3f80], np.uint16)
        self.check_layout(np.resize(edge, (32, 257)), ops.MODE_TOP15)
        all_bits = np.arange(65536, dtype=np.uint16)
        # Sequential bits give two exponents per tile, striding by 32
        # gives 64. Exercise both formats on all BF16 bit patterns.
        self.check_layout(all_bits.reshape(32, 2048), ops.MODE_ROW_LOCAL_K256)
        self.check_layout(all_bits.reshape(2048, 32).T, ops.MODE_RAW)
        # Exactly 10,000 logical weights, plus nonzero padding in both axes.
        for count in (36, 37, 38):
            w = ((np.arange(10000) % 15 + 111) << 7).astype(np.uint16).reshape(16, 625)
            w[0, :count] = ((np.arange(count) % 2 + 140) << 7).astype(np.uint16)
            plan = self.check_layout(w, ops.MODE_TOP15 if count < 37 else ops.MODE_RAW)
            self.assertEqual(plan.stats()["escape_count"], count if count < 37 else 0)
            x = np.full((1, 625), 0x3f80, np.uint16)
            self.assertEqual(plan.run(pack(x)).tobytes(), reference(x, w).tobytes())

    def test_row_tiles_and_mixed_panels(self):
        row, col = np.indices((32, 512))
        exp = 97 + row % 8 + col % 16 + col // 256 * 8
        local = ((exp << 7) | (col % 127)).astype(np.uint16)
        plan = self.check_layout(local, ops.MODE_ROW_LOCAL_K256)
        self.assertEqual(plan.stats()["escape_count"], 0)
        raw = (((90 + col % 50) << 7) | (row % 128)).astype(np.uint16)
        w = np.concatenate([local, raw, np.full((13, 512), 0x3f80, np.uint16)])
        x = np.full((1, 512), 0xbf80, np.uint16)
        packed = pack(w)
        plan = ops.Bf16DictPlan(packed, len(w), 512, workers=4)
        self.assertEqual(plan.stats()["modes"], (2, 0, 1))
        packed.fill(0)
        np.testing.assert_array_equal(plan.decode(), w)
        self.assertEqual(plan.run(pack(x)).tobytes(), reference(x, w).tobytes())

    def test_odd_tails_and_owned_gemv(self):
        rng = np.random.default_rng(61)
        sizes = (1, 2, 3, 15, 16, 31, 32, 63, 64, 255, 256, 257, 512)
        for i, k in enumerate(sizes):
            for n in (sizes[i], sizes[-1 - i], 35):
                def narrow(shape):
                    u = rng.standard_normal(shape, np.float32).view(np.uint32)
                    return (u >> 16).astype(np.uint16)
                w, x = narrow((n, k)), narrow((1, k))
                expected = reference(x, w)
                for workers in (1, 2, 4):
                    packed = pack(w)
                    p = ops.Bf16DictPlan(packed, n, k, workers=workers)
                    packed.fill(0)
                    self.assertLessEqual(p.stats()["compressed_total_bytes"], p._plan.size)
                    np.testing.assert_array_equal(p.decode(), w)
                    out = np.full((1, n), np.nan, np.float32)
                    self.assertIs(p.run(pack(x), out), out)
                    self.assertEqual(out.tobytes(), expected.tobytes(), (n, k, workers))

    def test_opt_in_and_gate(self):
        packed = pack(np.ones((1, 3), np.uint16))
        for flags in (0, ops.C58_ALLOW_DICT, ops.C58_FROZEN):
            with self.assertRaisesRegex(ops.Cpu58Error, "EFALLBACK"):
                ops.Bf16DictPlan(packed, 1, 3, flags=flags)
        with self.assertRaisesRegex(ops.Cpu58Error, "EINVAL"):
            ops.Bf16DictPlan(packed, 1, 3, flags=ops.C58_KN)
        self.assertTrue(ops.Bf16DictPlan.bench_gate(110, 100, 130, 130))
        self.assertTrue(ops.should_enable_dict(120, 100, 130, 125))
        for args in ((109, 100, 130, 125), (120, 100, 124, 125), (120, 0, 124, 120),
                     (120, 100, np.nan, 120)):
            self.assertFalse(ops.should_enable_dict(*args))

    def test_invalid_descriptor_before_publication(self):
        p = ops.Bf16DictPlan(pack(np.full((65, 257), 0x3f80, np.uint16)), 65, 257)
        out = np.full((1, 65), -42, np.float32)
        x = pack(np.ones((1, 257), np.uint16))
        for pos in (0, 8, 16, 24, 28):
            # Damage the last panel. Earlier panels must remain unpublished.
            offset = 256 + 2 * 32 + pos
            p._plan[offset] ^= 128
            with self.assertRaisesRegex(ops.Cpu58Error, "EINVAL"):
                p.run(x, out)
            self.assertTrue((out == -42).all())
            p._plan[offset] ^= 128

    def test_trailing_zero_escape_mismatch_and_enforced_gate(self):
        w = ((np.arange(10000) % 15 + 111) << 7).astype(np.uint16).reshape(16, 625)
        w[0, :10] = ((np.arange(10) % 2 + 140) << 7).astype(np.uint16)
        packed = pack(w)
        p = ops.Bf16DictPlan(packed, 16, 625)
        st = p.stats()
        self.assertEqual(st["modes"], (ops.MODE_TOP15,))
        # Unused trailing plan capacity must be zeroed.
        self.assertFalse(p._plan[st["compressed_total_bytes"]:].any())
        # Flip one non-escape code nibble to escape (15) while keeping rounded byte size identical.
        out = np.full((1, 16), -7, np.float32)
        x = pack(np.full((1, 625), 0x3f80, np.uint16))
        codes_off = 256 + 32 + 16 + 10000 + 100
        orig = int(p._plan[codes_off])
        self.assertNotEqual(orig & 0x0f, 15)
        p._plan[codes_off] = (orig & 0xf0) | 15
        with self.assertRaisesRegex(ops.Cpu58Error, "EINVAL"):
            p.run(x, out)
        self.assertTrue((out == -7).all())
        p._plan[codes_off] = orig
        # Checksum-consistent forged panel_count must be rejected before GEMV.
        h = ops.PlanHeader58.from_buffer(p._plan)
        saved_pc, saved_cs = h.panel_count, h.checksum
        h.panel_count = 99
        h.checksum = 0
        raw_words = np.frombuffer(p._plan[:256], np.uint64)
        val = 14695981039346656037
        for word in raw_words.tolist():
            val = ((val ^ word) * 1099511628211) & 0xffffffffffffffff
        h.checksum = val
        with self.assertRaisesRegex(ops.Cpu58Error, "EINVAL"):
            p.run(x, out)
        self.assertTrue((out == -7).all())
        h.panel_count, h.checksum = saved_pc, saved_cs
        # Enforce gate refuses execution until evaluate_gate passes.
        gated = ops.Bf16DictPlan(packed, 16, 625, enforce_gate=True)
        with self.assertRaisesRegex(ops.Cpu58Error, "EFALLBACK"):
            gated.run(x)
        import time
        self.assertFalse(gated.evaluate_gate(lambda _x: None, x, rounds=3))
        with self.assertRaisesRegex(ops.Cpu58Error, "EFALLBACK"):
            gated.run(x)
        self.assertTrue(gated.evaluate_gate(lambda _x: time.sleep(0.002), x, rounds=3))
        self.assertEqual(gated.run(x).tobytes(), reference(np.full((1, 625), 0x3f80, np.uint16), w).tobytes())
        # Real multi-thread host parity.
        tp = ops.Bf16DictPlan(packed, 16, 625, workers=4)
        host_t, keep = ops.make_threaded_host(4)
        tp.host = host_t
        tp._keep_cb = keep
        self.assertEqual(tp.run(x).tobytes(), p.run(x).tobytes())
