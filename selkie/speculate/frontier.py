"""Best-first speculative trees. Only popped reservations consume proposal RNG."""
from __future__ import annotations

import heapq
import math
from itertools import islice

import numpy as np

from .types import CandidateTree, DecodeMode, DraftRow, OfferLaw


def q_fused(row: DraftRow, votes, terminal_fn, *, temperature, nucleus,
            confidence_gate=True, max_splice=8):
    """Mix conditional shortlist and copy probabilities, then truncate once."""
    ids = np.asarray(row.ids)
    logits = np.asarray(row.logits, dtype=np.float64)
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or ids.min() < 0
            or int(ids.max()) > np.iinfo(np.intp).max
            or ids.shape != logits.shape or not np.isfinite(logits).all()
            or not math.isfinite(temperature) or temperature <= 0 or max_splice < 0):
        raise ValueError("Invalid neural shortlist or fusion parameters")
    # A signed/unsigned concatenation can otherwise promote token IDs to float.
    ids = ids.astype(np.intp, copy=False)
    # The shortlist has its own partition function, independent of the full LSE.
    q = np.exp((logits - logits.max()) / temperature)
    q /= q.sum()
    if len(set(ids.tolist())) != len(ids):
        ids, inverse = np.unique(ids, return_inverse=True)
        q = np.bincount(inverse, weights=q)
    if votes:
        if any(not math.isfinite(w) or w < 0 for w in votes.values()):
            raise ValueError("Invalid copy weight")
        cols = {t: i for i, t in enumerate(ids.tolist())}
        extra, retained = [], []
        scale = max(1., sum(votes.values()))
        for token, weight in sorted(votes.items(), key=lambda item: (-item[1], item[0])):
            if not isinstance(token, (int, np.integer)) or int(token) > np.iinfo(np.intp).max:
                raise ValueError("Invalid copy token")
            token = int(token)
            if not weight or token < 0 or terminal_fn(token):
                continue
            if token not in cols:
                if len(extra) >= max_splice:
                    continue
                cols[token] = len(cols)
                extra.append(token)
            retained.append((cols[token], weight / scale))
        total = sum(w for _, w in retained)
        if total > 0:
            if extra:
                ids = np.concatenate((ids, extra))
                q = np.concatenate((q, np.zeros(len(extra))))
            lam = min(1., total)
            if confidence_gate:
                lam = min(.55, lam) * math.sqrt(max(0., 1. - float(q.max())))
            q *= 1. - lam
            for col, weight in retained:
                q[col] += lam * (weight / total)
    order = np.lexsort((ids, -q))
    if nucleus:
        cdf = q[order].cumsum()
        order = order[:1 + np.searchsorted(cdf, .95 * cdf[-1])]
    q = q[order]
    return ids[order], q / q.sum()


def _copy_views(tier0, root, dynamic):
    """Snapshot absolute reach for lookahead. Fresh queries are conditional."""
    if tier0 is None:
        return None, {}
    rank, static, queried = {}, {}, {}
    if hasattr(tier0, "rank"):
        candidates = (tier0.last_candidates if getattr(tier0, "queried", None) == root
                      else tier0.candidates(root))
        rank = tier0.rank(candidates)
    if not dynamic:
        for path, reach in rank.items():
            parent = path[:-1]
            if rank.get(parent, 1.) > 0:
                static.setdefault(parent, {})[path[-1]] = reach / rank.get(parent, 1.)

    def votes(path):
        if dynamic or (not rank and not path):
            if path not in queried:
                queried[path] = dict(tier0.query_votes((root, *path)))
            return queried[path]
        return static.get(path, {})

    return votes, rank


def _swap_leaves(gains, votes, rank, width, terminal_fn):
    """Each extra copy edge must beat a removable leaf, preserving ancestry."""
    candidates = []

    def extend(path):
        if len(path) >= width - 1:
            return
        for token, conditional in votes(path).items():
            child = path + (int(token),)
            if child in gains or conditional <= 0 or token < 0 or terminal_fn(token):
                continue
            reach = rank.get(child, gains[path] * conditional)
            heapq.heappush(candidates, (-min(reach, gains[path]), child))

    for path in gains:
        extend(path)
    while candidates:
        neg, child = heapq.heappop(candidates)
        if child[:-1] not in gains or child in gains:
            continue
        if len(gains) == width:
            protected = {p[:-1] for p in gains}
            protected.add(child[:-1])
            leaf = min((p for p in gains if p not in protected), key=gains.get, default=None)
            if leaf is None or -neg <= gains[leaf]:
                continue
            del gains[leaf]
        gains[child] = -neg
        extend(child)


def _ranked(proposal, width, terminal_fn, noise, max_depth):
    """Record the base gains in best-first order, before any copy swaps."""
    gains, offers = {(): 1.}, []
    path = ()
    while len(gains) < width:
        if len(path) < max_depth:
            ids, prob = proposal(path)
            if noise is not None:
                with np.errstate(divide="ignore"):
                    race = np.log(prob) + noise(len(path), ids)
                prob = np.exp(race - race.max())
                prob /= prob.sum()
                order = np.lexsort((ids, -race))
            else:
                order = range(len(ids))
            slots = width - len(gains)
            for col in order:
                token = int(ids[col])
                if terminal_fn(token) or prob[col] <= 0:
                    continue
                child = path + (token,)
                heapq.heappush(offers, (-gains[path] * float(prob[col]), child))
                slots -= 1
                if not slots:
                    break
        if not offers:
            break
        neg, path = heapq.heappop(offers)
        gains[path] = -neg
    return gains


def _sampled(proposal, votes, rank, width, terminal_fn, rng, max_depth):
    """Maintain one unresolved reservation per parent until its priority wins."""
    paths, laws, heap = [()], {}, []
    forecast = 1.

    def reserve(i, ids, base, available, reach, miss, j):
        rem = float(available.sum())
        if rem <= 0:
            return
        alpha = min(.96, .52 + .43 * float(base[0])) if j == 1 else min(.85, .45 * rem)
        gain = reach * miss * alpha * .94 ** len(paths[i])
        priority = gain
        if votes is not None and i == 0 and j == 2 and votes(()):
            # Only the observed first sibling has been masked. No draw for
            # this pending slot exists yet, even if it will later be dropped.
            token = max(votes(()), key=votes(()).get)
            root_reach = votes(())[token]
            if root_reach > 0 and not terminal_fn(token):
                tail = sum(w for p, w in rank.items() if p[0] == token and 1 < len(p) < width)
                priority += float(available[ids == token].sum()) * (1. + tail / root_reach)
        heapq.heappush(heap, (-priority, i, j, gain, reach, miss * (1. - alpha),
                              ids, base, available))

    def expand(i, reach):
        nonlocal forecast
        path = paths[i]
        if len(path) >= max_depth:
            choices = votes(path) if votes is not None else None
            if not choices:
                return
            token = max(choices, key=choices.get)
            if choices[token] <= 0 or token < 0 or terminal_fn(token):
                return
            ids, q = np.array([token]), np.ones(1)
        else:
            ids, q = proposal(path)
        if i == 0:
            forecast = sum(float(q[0]) ** depth for depth in range(min(width, max_depth + 1)))
        reserve(i, ids, q, q.copy(), reach, 1., 1)

    if width > 1:
        expand(0, 1.)
    while heap and len(paths) < width:
        _, i, j, gain, reach, miss, ids, base, available = heapq.heappop(heap)
        q = base if j == 1 else available / available.sum()
        cdf = q.cumsum()
        col = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
        token = int(ids[col])
        parent = paths[i]
        law = OfferLaw.dirac(token) if len(parent) >= max_depth else OfferLaw(ids, q)
        laws.setdefault(parent, []).append(law)
        paths.append(parent + (token,))
        if len(paths) == width:
            break
        available[col] = 0.
        reserve(i, ids, base, available, reach, miss, j + 1)
        if not terminal_fn(token):
            expand(len(paths) - 1, gain)
    return paths, laws, forecast


def build_hybrid_trees(row_fn, tier0, root, mode, widths, terminal_fn, *,
                       gumbel_fn=None, rng=None, dynamic_votes=True,
                       max_depth=7) -> dict[int, CandidateTree]:
    """Share one ranked expansion across widths. Fix rejection width before drawing."""
    mode = DecodeMode(mode)
    widths = sorted(set(widths))
    if not widths or widths[0] < 1 or max_depth < 0:
        raise ValueError("Invalid tree budget")
    if mode == DecodeMode.COUPLED and gumbel_fn is None:
        raise ValueError("Coupled drafting requires position-keyed Gumbel noise")
    if mode == DecodeMode.REJECTION:
        if len(widths) != 1:
            raise ValueError("Rejection drafting requires one preselected width")
        if rng is None:
            raise ValueError("Rejection drafting requires an independent proposal RNG")
    votes, rank = _copy_views(tier0, root, dynamic_votes)
    greedy = mode == DecodeMode.GREEDY

    def proposal(path):
        return q_fused(row_fn(path), votes(path) if votes is not None else None, terminal_fn,
                       temperature=1. if greedy else .8, nucleus=not greedy)

    def tree(width, paths, laws, forecast):
        indices = {p: i for i, p in enumerate(paths)}
        return CandidateTree(tokens=(int(root), *(p[-1] for p in paths[1:])),
                             parents=(-1, *(indices[p[:-1]] for p in paths[1:])),
                             laws=laws, width=width, route="R2" if tier0 is not None else "R3",
                             forecast_el=forecast)

    largest = widths[-1]
    if mode == DecodeMode.REJECTION:
        sample = _sampled(proposal, votes, rank, largest, terminal_fn, rng, max_depth)
        return {largest: tree(largest, *sample)}

    base = _ranked(proposal, largest, terminal_fn, None if greedy else gumbel_fn, max_depth)
    trees = {}
    for width in widths:
        # A smaller budget may swap out a leaf that the larger tree expands.
        gains = base if width == largest else dict(islice(base.items(), width))
        if votes is not None:
            _swap_leaves(gains, votes, rank, width, terminal_fn)
        laws = {}
        for path in gains:
            if path:
                laws.setdefault(path[:-1], []).append(OfferLaw.dirac(path[-1]))
        trees[width] = tree(width, list(gains), laws, sum(gains.values()))
    return trees


def build_hybrid_tree(row_fn, tier0, root, mode, width, terminal_fn, *,
                      gumbel_fn=None, rng=None, dynamic_votes=True, max_depth=7):
    """Query rows by root-relative paths and copy votes by root-inclusive paths."""
    return build_hybrid_trees(row_fn, tier0, root, mode, (width,), terminal_fn,
                              gumbel_fn=gumbel_fn, rng=rng, dynamic_votes=dynamic_votes,
                              max_depth=max_depth)[width]


def build_neural_tree(row_fn, mode, width, terminal_fn, *, gumbel_fn=None, rng=None,
                      root=0, max_depth=7):
    """Use the same frontier with no copy votes, swaps or continuation."""
    return build_hybrid_tree(row_fn, None, root, mode, width, terminal_fn,
                             gumbel_fn=gumbel_fn, rng=rng, max_depth=max_depth)
