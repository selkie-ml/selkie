import ctypes as ct
import unittest

import numpy as np

from selkie.backends.cpu_sme import cpu58_ops as ops
from selkie.backends.cpu_sme.cpu58_grammar import (
    CompactDfa, GrammarController, SpeculativeGrammarState, from_state_edges,
)
from selkie.speculate.types import CandidateTree, DecodeMode, SamplingConfig
from selkie.speculate.verifier import verify_tree_exact


def convert(values, dtype):
    x = np.array(values, np.float32)
    return x if dtype == np.float32 else (x.view(np.uint32) >> 16).astype(np.uint16)


class DfaTests(unittest.TestCase):
    def test_owned_legal_only_scan_and_ties(self):
        for dtype in (np.uint16, np.float32):
            for workers in (1, 2, 4):
                for ids in ((5, 3, 1), (1, 3, 5)):
                    arrays = from_state_edges(3, 6, [[(t, t % 3) for t in ids], {4: 0}, {}])
                    plan = ops.DfaGreedyPlan(*arrays, 6, dtype=dtype, workers=workers)
                    for a in arrays:
                        a.fill(0)
                    x = convert([np.inf, -0., np.nan, +0., 3., -1.], dtype)
                    self.assertEqual(plan.run(x, 0), (1, 1))
                    self.assertEqual(plan.stats()["scanned"], 3)
                    self.assertEqual(plan.run(x, 1), (4, 0))
                    self.assertEqual(plan.stats()["scanned"], 1)
                    for state, error in ((-1, "EBOUNDS"), (3, "EBOUNDS"), (2, "EEMPTY")):
                        with self.assertRaisesRegex(ops.Cpu58Error, error):
                            plan.run(x, state)
                        self.assertEqual(plan._out.tolist(), [4, 0])
                    for value in (np.inf, -np.inf, np.nan):
                        with self.assertRaisesRegex(ops.Cpu58Error, "EFALLBACK"):
                            plan.run(convert([0, 2, 0, 4, 0, value], dtype), 0)
                        self.assertEqual(plan._out.tolist(), [4, 0])
                    with self.assertRaisesRegex(ops.Cpu58Error, "EINVAL"):
                        plan.run(np.zeros(6, np.float32 if dtype == np.uint16 else np.uint16), 0)

    def test_empty_and_malformed(self):
        plan = ops.DfaGreedyPlan(*from_state_edges(2, 7, {}), 7)
        plan._out.fill(-9)
        with self.assertRaisesRegex(ops.Cpu58Error, "EEMPTY"):
            plan.run(np.zeros(7, np.float32), 1)
        self.assertEqual(plan._out.tolist(), [-9, -9])
        for offsets, ids, destinations in (
            ([1, 1, 2], [0, 1], [0, 1]),
            ([0, 2, 1, 2], [0, 1], [0, 1]),
            ([0, 1, 1], [0, 1], [0, 1]),
            ([0, 2, 2], [1, 1], [0, 1]),
            ([0, 1, 2], [-1, 2], [0, 1]),
            ([0, 1, 2], [3, 0], [0, 1]),
            ([0, 1, 2], [1, 2], [0, 2]),
            ([0, 1, 2], [1, 2], [0, -1]),
        ):
            tables = [np.array(offsets, np.uint32), np.array(ids, np.int32),
                      np.array(destinations, np.int32)]
            with self.assertRaises(ops.Cpu58Error):
                ops.DfaGreedyPlan(*tables, 3)
            # Fail after writing part of the owned table and verify full erasure.
            host, lib = ops.make_host(), ops._library()
            spec = ops._call(34, 8, (len(offsets) - 1, 3, 0),
                             [np.zeros(3, np.float32), *tables], [np.empty(2, np.int32)])
            size = ct.c_uint64()
            self.assertEqual(lib.cpu58_c_size(host, spec, size), 0)
            plan = ops._aligned(size.value + 32)
            plan.fill(255)
            self.assertLess(lib.cpu58_c_init(host, spec, plan.ctypes.data, plan.size), 0)
            self.assertFalse(plan.any())
        for bad in ({0: [(1, 0), (1, 1)]}, {2: {}}, {0: {-1: 0}}, {0: {0: 2}}):
            with self.assertRaises(ValueError):
                from_state_edges(2, 3, bad)

    def test_table_bounds_at_execution(self):
        plan = ops.DfaGreedyPlan(*from_state_edges(1, 3, [{2: 0}]), 3)
        with self.assertRaises(ValueError):
            plan.edges.setflags(write=True)
        plan._out.fill(19)
        for offset in (264, 268):
            plan._plan[offset] ^= 128
            with self.assertRaisesRegex(ops.Cpu58Error, "EBOUNDS"):
                plan.run(np.ones(3, np.float32), 0)
            plan._plan[offset] ^= 128
            self.assertEqual(plan._out.tolist(), [19, 19])

    def test_branches_and_acknowledgement(self):
        dfa = CompactDfa.from_state_edges(5, 8, {
            0: {2: 1, 4: 2}, 1: {3: 3, 5: 2}, 2: {6: 0}, 3: {1: 4}})
        g = GrammarController(dfa)
        self.assertEqual(g.fork("winner"), 0)
        g.fork("sibling")
        logits = np.zeros((5, 8), np.float32)
        logits[0, 2] = 2
        logits[1, 3] = 3
        logits[2, 6] = 2
        self.assertEqual(g.propose("winner", logits[0]), (2, 1))
        self.assertEqual(g.fork(8, "winner"), 1)
        self.assertEqual(g.propose(8, logits[1]), (3, 3))
        self.assertEqual(g.tentative_states, {"winner": 1, "sibling": 0, 8: 3})
        tree = CandidateTree((7, 2, 4, 3, 7), (-1, 0, 0, 1, 0), {}, 5, "R1", 1.)
        ids = g.propose_tree_argmax(tree, logits, root_branch="sibling")
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(ids.tolist(), [2, 3, 6, 1, 0])
        decision = verify_tree_exact(tree, ids, SamplingConfig(mode=DecodeMode.GREEDY),
                                     0, None, vocab_size=8)
        self.assertEqual(decision.emitted, (2, 3, 1))
        self.assertEqual(g.committed_state, 0)
        with self.assertRaises(ValueError):
            g.commit_prefix((2, 3, 6))
        self.assertEqual(g.committed_state, 0)
        self.assertEqual(g.tentative_states[8], 3)
        g.abort(8)
        self.assertNotIn(8, g.tentative_states)
        self.assertEqual(g.commit_prefix(decision.emitted[:2]), 3)
        self.assertFalse(g.tentative_states)
        g.fork("end")
        self.assertEqual(g.propose("end", logits[3]), (1, 4))
        with self.assertRaisesRegex(ops.Cpu58Error, "EEMPTY"):
            g.propose("end", logits[3])
        self.assertEqual(g.tentative_states["end"], 4)
        g.abort()
        self.assertEqual(g.committed_state, 3)
        self.assertFalse(g.tentative_states)
        with self.assertRaises(AttributeError):
            g.committed_state = 0

    def test_nonfinite_reference(self):
        for dtype in (np.float32, np.uint16):
            g = SpeculativeGrammarState(CompactDfa.from_state_edges(
                2, 4, {0: {3: 1, 1: 0}}, dtype=dtype))
            for i, val in enumerate((np.nan, np.inf, -np.inf)):
                g.fork(i)
                result = g.propose(i, convert([0, 1, 0, val], dtype))
                self.assertEqual(result, (1, 0) if val == -np.inf else (3, 1))
                self.assertEqual(g.committed_state, 0)

    def test_unselected_terminal_sibling_and_reachable_empty(self):
        # State 0 -> token 2 (state 1, valid) or token 4 (state 2, empty terminal).
        dfa = CompactDfa.from_state_edges(3, 6, {0: {2: 1, 4: 2}, 1: {3: 0}, 2: {}})
        g = GrammarController(dfa)
        logits = np.zeros((3, 6), np.float32)
        logits[0, 2] = 5.0  # wins over sibling token 4
        logits[1, 3] = 2.0
        tree = CandidateTree((1, 2, 4), (-1, 0, 0), {}, 3, "R1", 1.)
        ids = g.propose_tree_argmax(tree, logits)
        self.assertEqual(ids[:2].tolist(), [2, 3])
        decision = verify_tree_exact(tree, ids, SamplingConfig(mode=DecodeMode.GREEDY),
                                     0, None, vocab_size=6)
        self.assertEqual(decision.emitted, (2, 3))
        self.assertEqual(g.committed_state, 0)
        # If the empty terminal sibling IS selected by greedy root, raise EEMPTY.
        logits_empty = logits.copy()
        logits_empty[0, 4] = 9.0
        with self.assertRaisesRegex(ops.Cpu58Error, "EEMPTY"):
            g.propose_tree_argmax(tree, logits_empty)
