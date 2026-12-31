"""Canonical CPU sampling and exact verification of ordered mixed offers."""
from __future__ import annotations

import math

import numpy as np

from .frontier import build_hybrid_tree
from .types import (
    CandidateTree, DecodeMode, Decision, DraftRow, OfferLaw, SamplingConfig, validate_tree,
)


def target_nucleus(logits, temperature, top_p):
    """Dense FP64 law in token order, retaining the token crossing top_p."""
    z = np.asarray(logits, dtype=np.float64)
    if (z.ndim != 1 or not z.size or not np.isfinite(z).all()
            or not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1):
        raise ValueError("Invalid logits, temperature or nucleus probability")
    zmax = float(z.max())
    # Subtracting opposite finite extremes can overflow *before* scaling.
    # Scale those differences in halves. An overflowing final quotient
    # simply has vanishing mass.
    with np.errstate(over="ignore", under="ignore"):
        delta = z - zmax
        overflow = np.isneginf(delta)
        scaled = delta / temperature
        if overflow.any():
            scaled[overflow] = ((z[overflow] * .5 - zmax * .5) / temperature) * 2.
        p = np.exp(scaled)
    if top_p < 1:
        total = float(p.sum())
        target_mass = top_p * total
        if z.size > 512:
            # Fast bit-exact prefix filter: every token >= thresh precedes every token < thresh.
            head = np.flatnonzero(scaled >= -12.)
            if head.size and head.size < z.size and float(p[head].sum()) >= target_mass:
                order = np.argsort(-z[head], kind="stable")
                cdf = p[head[order]].cumsum()
                cut = 1 + int(np.searchsorted(cdf, target_mass))
                keep = head[order[:cut]]
                out = np.zeros_like(p)
                vals = p[keep]
                out[keep] = vals / float(vals.sum())
                return out
        order = np.argsort(-z, kind="stable")
        cdf = p[order].cumsum()
        cut = 1 + int(np.searchsorted(cdf, target_mass))
        p[order[cut:]] = 0.
    return p / float(p.sum())


def gumbel_field(seed, abs_pos, ids_or_vocab):
    """Address the same variate by (seed, absolute position, token) on every route."""
    if isinstance(ids_or_vocab, (int, np.integer)):
        if ids_or_vocab < 0:
            raise ValueError("Invalid vocabulary size")
        ids = np.arange(ids_or_vocab, dtype=np.uint64)
    else:
        ids = np.asarray(ids_or_vocab)
        if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0)):
            raise ValueError("Invalid token IDs")
        ids = ids.astype(np.uint64, copy=False)
    if seed < 0 or abs_pos < 0:
        raise ValueError("Expected nonnegative seed and position")
    # SplitMix64 finalizer over token counters with a position-specific key.
    position = np.random.SeedSequence(int(seed), spawn_key=(int(abs_pos),))
    key = position.generate_state(1, np.uint64)[0]
    x = ids + key
    x = (x ^ (x >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> 27)) * np.uint64(0x94d049bb133111eb)
    x ^= x >> 31
    # Midpoints keep both endpoints out of the double logarithm.
    u = ((x >> 12).astype(np.float64) + .5) * 2.**-52
    noise = -np.log(-np.log(u))
    return np.frombuffer(noise.tobytes(), dtype=np.float64)


def _mass_and_kl(p, emitted):
    error = max(abs(float(emitted.sum()) - 1.), float(np.abs(emitted - p).max()))
    live = p > 0
    if np.any(emitted[live] <= 0.):
        return error, math.inf
    kl = float(np.sum(p[live] * np.log(p[live] / emitted[live]))) * 372.70415
    return error, max(kl, 0.)


def _errors(p, emitted):
    error, kl = _mass_and_kl(p, emitted)
    if not (math.isfinite(kl) and error < 1e-12 and kl <= 1e-12):
        raise ArithmeticError(f"Invalid emission mass error {error} or KL {kl} mBPB")
    return error, kl


def offer_masses_q(tokens, p, laws):
    """Return realized acceptance masses, miss, mass error, KL and residual.

    The rejection probability along observed draws is distinct from the mass
    remaining after integrating each entire conditional proposal law.
    """
    p = np.asarray(p, dtype=np.float64)
    if (p.ndim != 1 or not p.size or p.min() < 0 or not abs(p.sum() - 1.) < 1e-12
            or len(tokens) != len(laws)):
        raise ValueError("Expected a normalized target and one law per draw")
    remaining, accepted = p.copy(), np.zeros_like(p)
    masses, miss, total, seen = [], 1., 1., set()
    for token, law in zip(tokens, laws, strict=True):
        if isinstance(law, OfferLaw):
            ids, q = law.ids, law.probs
            if law.kind not in ("categorical", "dirac") or (law.kind == "dirac" and len(ids) != 1):
                raise ValueError("Invalid proposal kind")
        else:
            ids, q = law
        ids, q = np.asarray(ids), np.asarray(q, dtype=np.float64)
        if (ids.ndim != 1 or not ids.size or ids.shape != q.shape or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= p.size or len(set(ids.tolist())) != ids.size
                or q.min() < 0 or not abs(q.sum() - 1.) < 1e-12):
            raise ValueError("Invalid conditional proposal law")
        cols = np.flatnonzero(ids == token)
        if (not isinstance(token, (int, np.integer)) or not cols.size
                or q[cols[0]] <= 0 or seen.intersection(ids[q > 0].tolist())):
            raise ValueError("Draw outside support or repeated sibling in conditional law")
        seen.add(token)
        c = cols[0]
        offered = total * q
        target = remaining[ids]
        rate = 0.
        if offered[c] > 0:
            rate = 1. if target[c] >= offered[c] else float(target[c] / offered[c])
        accepted[ids] += np.minimum(offered, target)
        remaining[ids] = np.maximum(target - offered, 0.)
        total = float(remaining.sum())
        # Two independently normalized, equal laws can differ by one ULP.
        # Round only near-certain acceptance. A rare sampled proposal can
        # have zero target mass even when the integrated miss rounds to zero.
        if total == 0. and rate >= 1. - 1e-12:
            rate = 1.
        masses.append(miss * rate)
        miss *= 1. - rate

    error, kl = _errors(p, accepted + remaining)
    error = max(error, abs(sum(masses) + miss - 1.))
    if error >= 1e-12:
        raise ArithmeticError("Conditional offer probabilities do not sum to one")
    if miss > 0:
        if total > 0.:
            remaining /= total
        else:
            # No representable conditional residual. Resample from the
            # target on this roundoff-only branch to preserve its support.
            remaining[:] = p
    else:
        remaining.fill(0.)
    return masses, miss, error, kl, remaining


def verify_tree_exact(tree: CandidateTree, target_logits_by_node, sampling: SamplingConfig,
                      abs_pos, rng, *, max_tokens=None, vocab_size: int | None = None) -> Decision:
    """Commit a single ancestor path. The last emitted token stays pending."""
    mode = sampling.mode
    rows = np.asarray(target_logits_by_node)
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("Expected a positive output budget")
    n = len(tree.tokens)
    if rows.ndim not in (1, 2) or len(rows) < n:
        raise ValueError("Missing target rows")
    if vocab_size is not None and len(rows) != n:
        raise ValueError("Expected exactly one target row per tree node")
    if rows.ndim == 1 and mode == DecodeMode.GREEDY and rows.dtype.kind in "iu":
        if rows.size and (rows.min() < 0 or (vocab_size is not None and rows.max() >= vocab_size)):
            raise ValueError("Argmax IDs outside target vocabulary")
        if vocab_size is None:
            vocab_size = 1 + max(tree.tokens, default=-1)
    elif rows.ndim == 2:
        if vocab_size is None:
            vocab_size = rows.shape[1]
        if not vocab_size or rows.shape[1] != vocab_size or not np.isfinite(rows[:n]).all():
            raise ValueError("Expected finite target logits over the full vocabulary")
    else:
        raise ValueError("Expected target logits per node or greedy argmax IDs")
    validate_tree(tree, vocab_size, sampling.terminal_ids)
    children = [{} for _ in tree.tokens]
    for i in range(1, len(tree.tokens)):
        children[tree.parents[i]][tree.tokens[i]] = i

    path, emitted = [0], []
    error = kl = 0.
    while True:
        node = path[-1]
        row = rows[node]
        edges = children[node]
        if mode == DecodeMode.GREEDY:
            token = int(row if rows.ndim == 1 else np.argmax(row))
        else:
            p = target_nucleus(row, sampling.temperature, sampling.top_p)
            if mode == DecodeMode.COUPLED:
                ids = np.flatnonzero(p)
                noise = gumbel_field(sampling.seed, abs_pos + len(emitted), ids)
                token = int(ids[np.argmax(np.log(p[ids]) + noise)])
            else:
                tokens = tuple(edges)
                laws = tree.laws.get(tuple(emitted), ())
                masses, miss, err, div, residual = offer_masses_q(tokens, p, laws)
                error, kl = max(error, err), max(kl, div)
                if rng is None:
                    raise ValueError("Rejection verification requires a target RNG")
                distribution = residual * miss
                distribution[list(tokens)] += masses
                live = np.flatnonzero(distribution > 0.)
                cdf = distribution[live].cumsum()
                col = int(np.searchsorted(cdf, rng.random() * float(cdf[-1]), side="right"))
                token = int(live[min(col, live.size - 1)])
        emitted.append(token)
        terminal = token in sampling.terminal_ids
        if terminal or token not in edges or len(emitted) == max_tokens:
            return Decision(tuple(path), tuple(emitted), token, terminal, len(path) - 1, error, kl)
        path.append(edges[token])


def audit_losslessness_enumeration():
    """Integrate every outcome of adaptive categorical and point-mass offers."""
    p = np.array([.15, .12, .32, .31, .10])  # final atom is target-only
    first = OfferLaw(np.array([0, 1]), np.array([.45, .55]))
    worst = divergence = 0.
    cases = 0
    for depth in range(4):
        emitted = np.zeros_like(p)

        def enumerate_offers(tokens, laws, weight):
            nonlocal worst, divergence, cases
            if len(tokens) == depth:
                masses, miss, error, kl, residual = offer_masses_q(tokens, p, laws)
                emitted[list(tokens)] += weight * np.asarray(masses)
                emitted[:] += weight * miss * residual
                worst, divergence = max(worst, error), max(divergence, kl)
                cases += 1
                return
            if not tokens:
                law = first
            elif len(tokens) == 1:
                law = OfferLaw(np.array([1 - tokens[0], 2]), np.array([.25, .75]))
            else:
                law = OfferLaw.dirac(3 if tokens[-1] == 2 else 2)
            for token, prob in zip(law.ids, law.probs, strict=True):
                enumerate_offers((*tokens, token), (*laws, law), weight * prob)

        enumerate_offers((), (), 1.)
        error, kl = _errors(p, emitted)
        worst, divergence = max(worst, error), max(divergence, kl)
    return dict(cases=cases, max_mass_error=worst, max_kl_mbpb=divergence,
                passed=worst < 1e-12 and divergence <= 1e-12)


def audit_stochastic_rejection_kl(target_logits=None, proposal=None, *, depth=3,
                                  temperature=.8, top_p=.95, terminal_ids=(3,),
                                  residual_bias=0.):
    """Enumerate a small adaptive chain, including every rejected draw and EOS.

    Both callbacks take the emitted prefix. Return full logits from target_logits
    and (shortlist IDs, dense probabilities in vocabulary order) from proposal.
    After rejection a fresh chain starts at the corrected prefix. Check each
    conditional and the joint law of all complete, possibly short, sequences.
    Cost grows exponentially with depth. The negative control redirects 1% of
    residual draws to the rejected token. Set residual_bias to inject the same
    defect into the audited distribution.
    """
    if (not isinstance(depth, (int, np.integer)) or depth < 2
            or not 0 <= residual_bias < 1):
        raise ValueError("Expected depth >= 2 and residual bias in [0, 1)")
    if target_logits is None and proposal is None:
        # At T=.8, top_p=.95 the first of two tied atoms crosses the cutoff.
        logits = .8 * np.log([40., 32., 20., 4., 4., 1.])

        def target_logits(prefix):
            return np.roll(logits, sum(prefix) % len(logits))

        def proposal(prefix):
            shift = 1 + prefix[-1] if prefix else 0
            ids = (np.array([0, 1, 4]) + shift) % len(logits)
            q = np.zeros_like(logits)
            q[ids] = target_nucleus([.2, .1, -.2], temperature, top_p)
            return ids, q

    if not callable(target_logits) or not callable(proposal):
        raise ValueError("Supply both target_logits and proposal callbacks")

    worst = divergence = control_kl = leak = 0.
    cases = 0
    leaves = []

    def check(p, observed, biased):
        nonlocal worst, divergence, control_kl
        error, kl = _mass_and_kl(p, observed)
        worst, divergence = max(worst, error), max(divergence, kl)
        control_kl = max(control_kl, _mass_and_kl(p, biased)[1])

    def visit(prefix, parent_mass):
        nonlocal cases, leak
        p = target_nucleus(target_logits(prefix), temperature, top_p)
        ids, q = proposal(prefix)
        ids, q = np.asarray(ids), np.asarray(q, dtype=np.float64)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < ids.size < p.size
                or ids.min() < 0 or ids.max() >= p.size or np.unique(ids).size != ids.size
                or q.shape != p.shape or q.min() < 0 or not abs(q.sum() - 1.) < 1e-12):
            raise ValueError("Expected a strict shortlist and normalized dense proposal")
        outside = np.ones(p.size, dtype=bool)
        outside[ids] = False
        leak = max(leak, float(q[outside].max()))
        support = np.flatnonzero(q)
        law = OfferLaw(support, q[support])
        emitted = np.zeros_like(p)
        correction = np.zeros_like(p)
        for draw in support:
            masses, miss, _, _, residual = offer_masses_q([draw], p, [law])
            emitted[draw] += q[draw] * masses[0]
            rejected = q[draw] * miss
            emitted += rejected * residual
            correction[draw] += rejected
            correction -= rejected * residual
            cases += 1

        rows = np.stack((p, emitted + residual_bias * correction, emitted + .01 * correction))
        check(*rows)
        for token in np.flatnonzero(rows.any(axis=0)).tolist():
            mass = parent_mass * rows[:, token]
            # A biased draw outside target support is already a failed path.
            if not p[token] or len(prefix) + 1 == depth or token in terminal_ids:
                leaves.append(mass)
            else:
                visit((*prefix, token), mass)

    visit((), np.ones(3))
    check(*np.stack(leaves, axis=1))
    return dict(cases=cases, max_mass_error=worst, max_kl_mbpb=divergence,
                off_shortlist_max_q=leak,
                passed=worst < 1e-12 and divergence <= 1e-12 and leak == 0.,
                negative_control_caught=control_kl > 1e-12,
                negative_control_kl_mbpb=control_kl)


def _chi15(counts, p):
    """Pearson survival probability via the half-integer gamma recurrence."""
    expected = p * counts.sum()
    x = float(np.sum((counts - expected) ** 2 / expected)) / 2
    prob = math.erfc(math.sqrt(x))
    for k in range(7):
        prob += x ** (k + .5) * math.exp(-x) / math.gamma(k + 1.5)
    return dict(chi2=2 * x, p=min(prob, 1.), counts=counts.tolist())


def audit_monte_carlo_chi2(seed=0, draws=4096):
    """Exercise real adaptive reservations and detect selection after a draw."""
    if draws < 1:
        raise ValueError("Expected at least one draw")
    draft, target, control = (np.random.default_rng([seed, i]) for i in range(3))
    p = np.arange(16, 0, -1, dtype=np.float64)
    p /= p.sum()
    logits = np.linspace(1., -.35, 14)
    row = DraftRow(np.arange(14), logits, float(np.logaddexp.reduce(logits)))
    sampling = SamplingConfig(DecodeMode.REJECTION, temperature=1., top_p=1., seed=seed)
    rows = np.tile(np.log(p), (4, 1))
    legal, peek = np.zeros(16, int), np.zeros(16, int)

    class CopyTail:
        def query_votes(self, prefix):
            return {15: .55} if len(prefix) == 1 or prefix[-1] == 15 else {}

    copy = CopyTail()
    for _ in range(draws):
        tree = build_hybrid_tree(lambda path: row, copy, 14, sampling.mode, 4,
                                 lambda token: False, rng=draft, max_depth=1)
        token = verify_tree_exact(tree, rows, sampling, 0, target, max_tokens=1).bonus
        legal[token] += 1
        # Negative control illegally chooses serial resampling after seeing
        # the proposed token, retaining favorable draws disproportionately.
        peek[token if tree.tokens[1] < 6 else control.choice(16, p=p)] += 1
    good, bad = _chi15(legal, p), _chi15(peek, p)
    return dict(draws=draws, df=15, target=p.tolist(), correct=good, deliberate_peek=bad,
                passed=good["p"] > .05 and bad["p"] < 1e-6)
