"""Confidence-selected speculative trees with at most one binary fork."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .frontier import q_fused
from .types import CandidateTree, DecodeMode, OfferLaw, validate_tree


@dataclass(frozen=True, slots=True)
class BinaryForkTopology:
    width: int
    parents: tuple[int, ...]
    fork_node: int | None
    fork_depth: int | None
    branch_lengths: tuple[int, ...]
    depth2_bonus: float = 0.0


def root_confidence_bin(top1_prob: float) -> int:
    if not math.isfinite(top1_prob) or not 0 <= top1_prob <= 1:
        raise ValueError("Expected a top-1 probability in [0, 1]")
    return min(15, math.floor(top1_prob * 16))


def continuation_value(child_reach: float) -> float:
    if not math.isfinite(child_reach) or child_reach < 0:
        raise ValueError("Expected finite nonnegative child reach")
    return 1.0 + child_reach


def _validate_budget(width, allow_m4_coupled_fork, allow_wide=False):
    if type(allow_wide) is not bool:
        raise ValueError("Expected a boolean wide-width override")
    if allow_wide:
        if type(width) is not int or not 1 <= width <= 16:
            raise ValueError("Unsupported fork width")
    elif type(width) is not int or width not in (1, 2, 4, 8):
        raise ValueError("Unsupported fork width")
    if type(allow_m4_coupled_fork) is not bool:
        raise ValueError("Expected a boolean fork override")


def select_binary_fork_parents(width, root_bin, *, mode=DecodeMode.REJECTION,
                               allow_m4_coupled_fork=False,
                               allow_wide=False) -> tuple[int, ...]:
    mode = DecodeMode(mode)
    _validate_budget(width, allow_m4_coupled_fork, allow_wide=allow_wide)
    if type(root_bin) is not int or not 0 <= root_bin < 16:
        raise ValueError("Expected a root bin in [0, 15]")
    parents = list(range(-1, width - 1))
    if width == 4 and root_bin <= 5 and (mode != DecodeMode.COUPLED or allow_m4_coupled_fork):
        parents[3] = 0
    elif width == 8 and root_bin < 15:
        parents[5 if root_bin <= 6 else 6 if root_bin <= 11 else 7] = 0
    return tuple(parents)


def validate_at_most_one_binary_fork(tree_or_parents, *, vocab_size=None,
                                     terminal_ids=()) -> BinaryForkTopology:
    tree = tree_or_parents if isinstance(tree_or_parents, CandidateTree) else None
    parents = tuple(tree.parents if tree is not None else tree_or_parents)
    if not parents or not all(
        (type(p) is int or isinstance(p, np.integer))
        and not isinstance(p, (bool, np.bool_, np.timedelta64, np.datetime64))
        for p in parents
    ):
        raise ValueError("Expected a nonempty integer parent vector")
    if parents[0] != -1:
        raise ValueError("Expected one root")
    degree, depths = [0] * len(parents), [0] * len(parents)
    fork = None
    for node, parent in enumerate(parents[1:], 1):
        if not 0 <= parent < node:
            raise ValueError("Expected a preceding parent for every child")
        depths[node] = depths[parent] + 1
        degree[parent] += 1
        if degree[parent] > 2:
            raise ValueError("Forks wider than binary are forbidden")
        if degree[parent] > 1:
            if fork is not None:
                raise ValueError("Only one binary fork is allowed")
            fork = int(parent)
    if tree is not None:
        if any(isinstance(t, (bool, np.bool_)) for t in tree.tokens):
            raise ValueError("Boolean token IDs are invalid")
        if vocab_size is None:
            vocab_size = 1 + max(tree.tokens, default=-1)
        validate_tree(tree, vocab_size, terminal_ids)
    lengths = tuple(d + 1 for d, n in zip(depths, degree) if not n)
    return BinaryForkTopology(len(parents), parents, fork,
                              depths[fork] if fork is not None else None, lengths)


def plan_binary_fork_tree(row_fn, root, mode, width, terminal_fn, *, gumbel_fn=None, rng=None,
                          allow_m4_coupled_fork=False, temperature=0.8, nucleus=True,
                          allow_wide=False) -> CandidateTree:
    """Fix the template and continuation forecast before any draw, then populate."""
    mode = DecodeMode(mode)
    _validate_budget(width, allow_m4_coupled_fork, allow_wide=allow_wide)
    if mode == DecodeMode.COUPLED and gumbel_fn is None:
        raise ValueError("Coupled drafting requires position-keyed Gumbel noise")
    if mode == DecodeMode.REJECTION and rng is None:
        raise ValueError("Rejection drafting requires a proposal RNG")
    if (isinstance(root, (bool, np.bool_, np.timedelta64, np.datetime64))
            or not (type(root) is int or isinstance(root, np.integer)) or root < 0):
        raise ValueError("Expected a nonnegative root token")
    tokens, parents, paths = [int(root)], [-1], [()]
    laws, proposals, rankings = {}, {}, {}

    def proposal(path):
        if path not in proposals:
            proposals[path] = q_fused(row_fn(path), None, terminal_fn,
                                      temperature=temperature, nucleus=nucleus)
        return proposals[path]

    # Freeze both topology and pre-draw continuation value before observing any draw.
    if terminal_fn(root):
        root_bin = 15
        frozen_forecast = continuation_value(0.0)
    else:
        _, root_q = proposal(())
        top1 = float(root_q[0])
        root_bin = root_confidence_bin(top1)
        template = select_binary_fork_parents(width, root_bin, mode=mode,
                                              allow_m4_coupled_fork=allow_m4_coupled_fork,
                                              allow_wide=allow_wide)
        tmpl_depths = [0] * len(template)
        for idx, p_idx in enumerate(template[1:], 1):
            tmpl_depths[idx] = tmpl_depths[p_idx] + 1
        # Zero depth-2 bonus: expected reach uses pre-draw root confidence only.
        frozen_forecast = continuation_value(sum(top1 ** d for d in tmpl_depths[1:]))
    template = select_binary_fork_parents(width, root_bin, mode=mode,
                                          allow_m4_coupled_fork=allow_m4_coupled_fork,
                                          allow_wide=allow_wide)
    compact = {0: 0}
    for slot, parent in enumerate(template[1:], 1):
        if parent not in compact:
            continue
        i = compact[parent]
        if terminal_fn(tokens[i]):
            continue
        path = paths[i]
        ids, q = proposal(path)
        available = q.copy()
        available[[terminal_fn(int(t)) for t in ids]] = 0.
        for index, p in enumerate(parents):
            if p == i:
                available[ids == tokens[index]] = 0.
        if mode == DecodeMode.REJECTION:
            total = float(available.sum())
            if total <= 0:
                continue
            available /= total
            laws.setdefault(path, []).append(OfferLaw(ids, available))
            cdf = available.cumsum()
            col = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
        else:
            if mode == DecodeMode.COUPLED and i not in rankings:
                noise = np.asarray(gumbel_fn(len(path), ids), dtype=np.float64)
                if noise.shape != q.shape or not np.isfinite(noise).all():
                    raise ValueError("Invalid Gumbel field")
                with np.errstate(divide="ignore"):
                    rankings[i] = np.lexsort((ids, -(np.log(q) + noise)))
            col = next((j for j in rankings.get(i, range(len(ids))) if available[j] > 0), None)
            if col is None:
                continue
            laws.setdefault(path, []).append(OfferLaw.dirac(int(ids[col])))
        token = int(ids[col])
        compact[slot] = len(tokens)
        parents.append(i)
        tokens.append(token)
        paths.append(path + (token,))
    tree = CandidateTree(tuple(tokens), tuple(parents), laws, width, "binary_fork",
                         frozen_forecast)
    validate_at_most_one_binary_fork(tree, terminal_ids=tuple(t for t in tokens if terminal_fn(t)))
    return tree
