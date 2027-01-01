import unittest

import numpy as np

from selkie.backends.cpu_sme import cpu58_ops as ops


class GatherTests(unittest.TestCase):
    def test_ranked_order_and_attention(self):
        rng = np.random.default_rng(59)
        for t, page, ids in ((24, 1, [19, 2, 19, 0, 13] * 4),
                             (69, 16, [3, 1, 3, 0, 2] * 4), (7, 16, []), (37, 16, [])):
            ids = np.array(ids, np.int32)
            rows = [i * page + j for i in ids for j in range(page)]
            rows.extend(range(t - t % page, t))
            for dtype in (np.float32, np.uint16):
                def make():
                    x = rng.standard_normal((t, 13), np.float32)
                    return x if dtype == np.float32 else (x.view(np.uint32) >> 16).astype(np.uint16)

                k, v = make(), make()
                q = rng.standard_normal(13, np.float32)

                def attention(keys, values):
                    if dtype == np.uint16:
                        keys, values = ((a.astype(np.uint32) << 16).view(np.float32)
                                        for a in (keys, values))
                    scores = keys @ q / np.float32(np.sqrt(13))
                    probs = np.exp(scores - scores.max())
                    return (probs / probs.sum()) @ values

                expected = attention(k[rows], v[rows])
                for workers in (1, 2, 4):
                    for ahead in (0, 2, 4, 8, 16):
                        plan = ops.KvGatherPlan(page, ahead=ahead, workers=workers)
                        a, b = plan.run(k, v, ids)
                        self.assertEqual(a.tobytes(), k[rows].tobytes())
                        self.assertEqual(b.tobytes(), v[rows].tobytes())
                        np.testing.assert_allclose(attention(a, b), expected, atol=1e-6, rtol=1e-5)

    def test_snapshot_before_host_callback(self):
        ids = np.array([2, 1, 2, 0], np.int32)
        k = np.arange(24, dtype=np.float32).reshape(6, 4)
        v = -k
        rows = [4, 5, 2, 3, 4, 5, 0, 1]
        calls = []

        @ops.CpuParallel
        def mutate(ctx, task, data, workers):
            calls.append(workers)
            ids.fill(-1)
            for i in reversed(range(workers)):
                task(data, i, workers)
            return 0

        p = ops.KvGatherPlan(2, ahead=2)
        p.host = ops.make_host(4, mutate)
        a, b = p.run(k, v, ids)
        self.assertEqual(calls, [4])
        np.testing.assert_array_equal(a, k[rows])
        np.testing.assert_array_equal(b, v[rows])

    def test_bounds_and_aliasing(self):
        p = ops.KvGatherPlan(16, workers=2)
        k = np.arange(105, dtype=np.float32).reshape(35, 3)
        a, b = np.full_like(k, 4), np.full_like(k, 5)
        for bad in (-1, 2, 2**31 - 1):
            with self.assertRaisesRegex(ops.Cpu58Error, "EBOUNDS"):
                p.run(k, -k, np.array([0, bad], np.int32), a, b)
            self.assertTrue((a == 4).all() and (b == 5).all())
        for outputs in ((k, b), (a, k), (a, a)):
            with self.assertRaisesRegex(ops.Cpu58Error, "EINVAL"):
                p.run(k, -k, np.array([1, 0], np.int32), *outputs)
        with self.assertRaisesRegex(ops.Cpu58Error, "EINVAL"):
            ops.KvGatherPlan().run(k, -k, np.empty(0, np.int32))
