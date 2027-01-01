"""Compact legal-token decoding and transactional grammar state."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from operator import index

import numpy as np

from selkie.speculate.types import CandidateTree, validate_tree
from .cpu58_ops import C58_EEMPTY, C58_EFALLBACK, Cpu58Error, DfaGreedyPlan


def from_state_edges(num_states: int, vocab_size: int, transitions) -> tuple[np.ndarray, ...]:
    """Compile state -> {token: destination} or rows of (token, destination) pairs."""
    states, vocab = index(num_states), index(vocab_size)
    if states < 1 or vocab < 1:
        raise ValueError("Expected positive state and vocabulary counts")
    rows = transitions if isinstance(transitions, Mapping) else dict(enumerate(transitions))
    if any(not 0 <= index(s) < states for s in rows):
        raise ValueError("Invalid source state")
    offsets, ids, dests = [0], [], []
    for s in range(states):
        row = rows.get(s, ())
        seen = set()
        for token, dest in (row.items() if isinstance(row, Mapping) else row):
            token, dest = index(token), index(dest)
            if (not 0 <= token < min(vocab, 2**31) or not 0 <= dest < min(states, 2**31)
                    or token in seen):
                raise ValueError("Invalid or duplicate transition")
            seen.add(token)
            ids.append(token)
            dests.append(dest)
        offsets.append(len(ids))
    if len(ids) >= 2**32:
        raise OverflowError("CSR offset overflow")
    return np.array(offsets, np.uint32), np.array(ids, np.int32), np.array(dests, np.int32)


class CompactDfa:
    def __init__(self, plan: DfaGreedyPlan):
        self.plan = plan

    @classmethod
    def from_state_edges(cls, num_states: int, vocab_size: int, transitions, **options):
        tables = from_state_edges(num_states, vocab_size, transitions)
        return cls(DfaGreedyPlan(*tables, vocab_size, **options))

    def _row(self, state: int) -> np.ndarray:
        first, end = self.plan.row_bounds(state)
        return self.plan.edges[first:end]

    def probe_risk(self, state: int) -> int:
        return self.plan.probe_risk(state)

    def forced_token(self, state: int) -> int | None:
        return self.plan.forced_token(state)

    def advance(self, state: int, token: int) -> int:
        row = self._row(state)
        token = index(token)
        if not 0 <= token < self.plan.vocab_size:
            raise ValueError("Token outside vocabulary")
        pos = row[:, 0].searchsorted(token)
        if pos == len(row) or row[pos, 0] != token:
            raise ValueError("Illegal token for grammar state")
        return int(row[pos, 1])

    def greedy(self, logits: np.ndarray, state: int) -> tuple[int, int]:
        try:
            return self.plan.run(logits, state)
        except Cpu58Error as exc:
            if exc.code != C58_EFALLBACK:
                raise
        # Match NumPy argmax over ascending legal IDs, including its first
        # NaN convention. Infinities and ties retain their ordinary ordering.
        row = self._row(state)
        scores = logits[row[:, 0]]
        if scores.dtype == np.uint16:
            scores = (scores.astype(np.uint32) << 16).view(np.float32)
        token, dest = row[np.argmax(scores)]
        return int(token), int(dest)


Branch = int | str


class SpeculativeGrammarState:
    """Only commit_prefix (after target acknowledgement) publishes new state."""

    def __init__(self, dfa: CompactDfa, committed_state: int = 0):
        self.dfa = dfa
        self._committed = index(committed_state)
        dfa._row(self._committed)
        self._branches: dict[Branch, int] = {}

    @property
    def committed_state(self) -> int:
        return self._committed

    @property
    def tentative_states(self) -> dict[Branch, int]:
        return self._branches.copy()

    def fork(self, branch_id: Branch, parent_branch: Branch | None = None) -> int:
        if branch_id in self._branches:
            raise ValueError("Duplicate branch")
        state = self._committed if parent_branch is None else self._branches[parent_branch]
        self._branches[branch_id] = state
        return state

    def propose(self, branch_id: Branch, logits: np.ndarray) -> tuple[int, int]:
        token, dest = self.dfa.greedy(logits, self._branches[branch_id])
        self._branches[branch_id] = dest
        return token, dest

    def propose_tree_argmax(self, tree: CandidateTree, logits_by_node,
                            root_branch: Branch | None = None) -> np.ndarray:
        """Row zero follows the already acknowledged root. Each child
        consumes its own draft token, independent of its parent's argmax.
        Illegal draft subtrees are unreachable by greedy verification.
        """
        validate_tree(tree, self.dfa.plan.vocab_size, ())
        if len(logits_by_node) != len(tree.tokens):
            raise ValueError("Expected one logits row per node")
        root = self._committed if root_branch is None else self._branches[root_branch]
        states: list[int | None] = [root]
        reachable = [True]
        result = np.zeros(len(tree.tokens), np.int64)
        for i, token in enumerate(tree.tokens):
            if i:
                parent_idx = tree.parents[i]
                parent = states[parent_idx]
                reach = reachable[parent_idx] and (result[parent_idx] == token)
                reachable.append(reach)
                try:
                    dest = self.dfa.advance(parent, token) if parent is not None else None
                except ValueError:
                    dest = None
                states.append(dest)
            if states[i] is not None:
                try:
                    result[i], _ = self.dfa.greedy(logits_by_node[i], states[i])
                except Cpu58Error as exc:
                    if exc.code != C58_EEMPTY or reachable[i]:
                        raise
                    states[i] = None
                    result[i] = 0
        return result

    def commit_prefix(self, tokens: Iterable[int]) -> int:
        state = self._committed
        for token in tokens:
            state = self.dfa.advance(state, token)
        self._committed = state
        self._branches.clear()
        return state

    def abort(self, branch_id: Branch | None = None) -> None:
        if branch_id is None:
            self._branches.clear()
        else:
            self._branches.pop(branch_id, None)


GrammarController = SpeculativeGrammarState
