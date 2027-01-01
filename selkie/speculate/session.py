"""Transactional decoding with a single pending root shared by both adapters."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from operator import index
from time import thread_time_ns

import numpy as np

from selkie.contracts import StaticIsolationProof

from .frontier import build_hybrid_tree, build_hybrid_trees, q_fused
from .router import Action, AdaptiveRouter
from .shortlist import DynamicShortlist
from .tier0 import ByteTable, Tier0Speculator, _zero_row
from .types import (
    CandidateTree, DecodeMode, DraftAdapter, EpisodeTelemetry, RoundTelemetry,
    OfferLaw, SamplingConfig, TargetAdapter, WipeReceipt, validate_tree,
)
from .verifier import gumbel_field, verify_tree_exact


def _clear_laws(tree):
    _wipe_offers(tree.laws)


def _wipe_offers(laws):
    for siblings in laws.values():
        for law in siblings:
            for data in (law.ids, law.probs):
                if data.flags.writeable:
                    data.fill(0)
    laws.clear()


def _margin(logits):
    if len(logits) == 1:
        return np.finfo(np.float64).max
    second, first = np.partition(np.asarray(logits, dtype=np.float64), -2)[-2:]
    return min(float(first) - float(second), np.finfo(np.float64).max)


def _combine(receipts):
    return WipeReceipt(sum(r.wiped_bytes for r in receipts),
                       all(r.all_zero for r in receipts),
                       sum(r.cross_episode_matches for r in receipts))


def _dirty(receipt):
    return not receipt.all_zero or receipt.cross_episode_matches > 0


class _ProjectionCache:
    """The eight most recently used evidence-query vectors, owned by this episode."""

    def __init__(self, dim):
        self.rows = np.zeros((8, dim), np.float32)
        self._rows_list = list(self.rows)
        self._free = list(self.rows)
        self.by_token = {}
        self._row_dots = {}

    def _clear_dots(self):
        zero = True
        for row in self._row_dots.values():
            zero &= _zero_row(row)
        self._row_dots.clear()
        return zero

    def _evict_one(self, mounted, *, reuse=False):
        old = next(iter(self.by_token))
        evicted = self.by_token.pop(old)
        if evicted is not mounted.get(old):
            _zero_row(self._row_dots.pop(id(evicted), None))
            if reuse:
                return evicted
            evicted.fill(0)
            self._free.append(evicted)
        return None

    def get(self, token, mounted, project):
        row = self.by_token.pop(token, None)
        if row is None:
            row = mounted.get(token)
            if row is None:
                if len(self.by_token) == len(self.rows):
                    row = self._evict_one(mounted, reuse=True)
                if row is None:
                    row = self._free.pop()
                _zero_row(self._row_dots.pop(id(row), None))
                row[:] = project((token,))[0]
            elif len(self.by_token) == len(self.rows):
                self._evict_one(mounted)
        self.by_token[token] = row
        return row

    def get_many(self, tokens, mounted, project):
        by_token = self.by_token
        missing = None
        seen = None
        out = []
        first_miss = -1
        for i, t in enumerate(tokens):
            row = by_token.pop(t, None)
            if row is not None:
                by_token[t] = row
                out.append(row)
            else:
                if first_miss < 0:
                    first_miss = i
                out.append(None)
                if t not in mounted:
                    if missing is None:
                        missing = [t]
                        seen = {t}
                    elif t not in seen:
                        seen.add(t)
                        missing.append(t)
        if first_miss < 0:
            return out
        cap = len(self.rows)
        if missing is None:
            for i in range(first_miss, len(out)):
                t = tokens[i]
                row = out[i]
                if row is not None:
                    by_token.pop(t, None)
                    by_token[t] = row
                    continue
                row = by_token.pop(t, None)
                if row is None:
                    row = mounted[t]
                    if len(by_token) == cap:
                        self._evict_one(mounted)
                by_token[t] = row
                out[i] = row
            return out
        proj_arr = project(tuple(missing))
        if len(missing) == cap == len(tokens):
            self.rows[:] = proj_arr
            by_token.clear()
            self._clear_dots()
            self._free.clear()
            rows_list = self._rows_list
            for i, t in enumerate(tokens):
                by_token[t] = rows_list[i]
            return rows_list
        proj_idx = {t: i for i, t in enumerate(missing)}
        free = self._free
        row_dots = self._row_dots
        for i in range(first_miss, len(out)):
            t = tokens[i]
            row = out[i]
            if row is not None:
                by_token.pop(t, None)
                by_token[t] = row
                continue
            row = by_token.pop(t, None)
            if row is None:
                row = mounted.get(t)
                if row is None:
                    if len(by_token) == cap:
                        row = self._evict_one(mounted, reuse=True)
                    if row is None:
                        row = free.pop()
                    _zero_row(row_dots.pop(id(row), None))
                    row[:] = proj_arr[proj_idx[t]]
                elif len(by_token) == cap:
                    self._evict_one(mounted)
            by_token[t] = row
            out[i] = row
        return out

    def wipe(self):
        self.rows.fill(0)
        self.by_token.clear()
        zero = self._clear_dots()
        self._rows_list.clear()
        self._free.clear()
        return WipeReceipt(self.rows.nbytes, zero and not self.rows.view(np.uint8).any(), 0)


class TieredSpeculator:
    """Reuse requires a successful episode and clean wipe. Adapters own backend storage."""

    def __init__(self, target: TargetAdapter, draft: DraftAdapter | None = None,
                 *, use_tier0=True, table=None, static_ids=None, costs=None,
                 online_stop: bool = False, ewma_gamma: float | None = None,
                 r4_escape_margin: float | None = None, stop_a: float = 1.,
                 stop_b: float = 0., draft_step_ms: float | None = None):
        self.target = target
        self.draft = draft
        self.costs = costs
        self.online_stop = online_stop
        self.draft_step_ms = draft_step_ms
        self.ewma_gamma, self.r4_escape_margin = ewma_gamma, r4_escape_margin
        self.stop_a, self.stop_b = stop_a, stop_b
        vocab = target.capabilities.vocab_size
        if draft is not None and draft.capabilities.vocab_size != vocab:
            raise ValueError("expected draft rows in the target vocabulary")
        if use_tier0 and table is None:
            table = ByteTable([b""] * vocab)
        self.table = table if use_tier0 else None
        self.static_ids = tuple(range(min(vocab, 8192)) if static_ids is None else static_ids)
        self._stack = None
        self._quarantined = False
        self.telemetry = EpisodeTelemetry()
        self._receipt = WipeReceipt(0, True, 0)
        self._reset()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        receipt = self.wipe()
        if exc_type is None and _dirty(receipt):
            raise RuntimeError("Episode wipe failed, session quarantined")

    def _reset(self):
        self._root = self._pos = 0
        self._done = False
        self._projections = None
        self.router = self.shortlist = self.tier0 = self.sampling = None
        self._proposal_rng = self._verify_rng = None

    def _own(self, component):
        self._stack.callback(lambda: self._receipts.append(component.wipe()))
        return component

    def start_episode(self, prompt, sampling=SamplingConfig(), evidence_pages=()):
        """Prefill everything except the final prompt token, our first root."""
        if self._quarantined:
            raise RuntimeError("Cannot reuse a quarantined session")
        if self._stack is not None:
            raise RuntimeError("wipe the current episode before starting another")
        self._stack = ExitStack()
        self._receipts = []
        self._stack.callback(self._reset)
        try:
            self._own(self.target)
            if self.draft is not None:
                self._own(self.draft)
            caps = self.target.capabilities
            stops = tuple(sorted(set(caps.terminal_ids).union(sampling.terminal_ids)))
            self.sampling = replace(sampling, terminal_ids=stops)
            prompt = tuple(map(index, prompt))
            if not prompt or any(not 0 <= t < caps.vocab_size for t in prompt):
                raise ValueError("expected a nonempty prompt in the target vocabulary")
            self._root, self._pos = prompt[-1], len(prompt) - 1
            self._done = self._root in stops
            self.telemetry = EpisodeTelemetry()
            seeds = np.random.SeedSequence(sampling.seed).spawn(2)
            self._proposal_rng, self._verify_rng = map(np.random.default_rng, seeds)
            costs = self.costs or self.target.cost_model(len(prompt))
            self.router = self._own(AdaptiveRouter(
                costs, sampling, verify_widths=caps.verify_widths, online_stop=self.online_stop,
                ewma_gamma=self.ewma_gamma, r4_escape_margin=self.r4_escape_margin,
                stop_a=self.stop_a, stop_b=self.stop_b, draft_step_ms=self.draft_step_ms))
            self.shortlist = self._own(DynamicShortlist(
                self.static_ids, prompt, vocab_size=caps.vocab_size))
            if self.table is not None:
                self.tier0 = self._own(Tier0Speculator(self.table, stops, mode=sampling.mode))
                self.tier0.extend(prompt[:-1])
            for page in evidence_pages:
                tokens = tuple(map(index, page))
                self.shortlist.mount_evidence((tokens,))
                if self.tier0 is not None:
                    self.tier0.register_page(tokens, self.target.embed_proj(tokens))
            if self.tier0 is not None and self.tier0.pages:
                self.tier0.finalize_pages()
                if self.tier0.mean is not None:
                    self._projections = self._own(_ProjectionCache(len(self.tier0.mean)))
            self.router.has_evidence = bool(self.tier0 is not None and self.tier0.pages)
            prefill = getattr(self.target, "prefill", None)
            taps = prefill(prompt[:-1]) if prefill is not None else None
            if self.draft is not None:
                self.draft.on_prefill(prompt[:-1], taps, self.shortlist)
            return self
        except BaseException:
            self._quarantined = True
            self.wipe()
            raise

    def _copies(self):
        if self.tier0 is None:
            return {}
        widths = self.router.widths("R1")
        if not widths:
            return {}
        recent = root_u = None
        cache = self._projections
        if cache is not None and self.tier0.needs_anchor(self._root):
            project = self.target.embed_proj
            mounted = self.tier0.page_vectors
            if self.tier0.refresh_due():
                recent = cache.get_many((*self.tier0.history[-7:], self._root), mounted, project)
                root_u = recent[-1]
            else:
                root_u = cache.get(self._root, mounted, project)
        return self.tier0.propose_plans(
            self._root, widths, recent_u=recent,
            root_u=root_u, ext_dots=None if cache is None else cache._row_dots,
            rows_mat=cache.rows if (cache is not None and recent is cache._rows_list) else None,
            include_laws=False)

    def _online_chain(self, route, widths, stack):
        router = self.router
        tv = router.costs.verify_ms
        depth = min(max(widths) - 1, self.draft.capabilities.max_draft_depth)
        if depth <= 0 or router.should_escape_r4(route=route):
            return Action("R4", 1, tv[1], 1.), None, ()
        td = router.step_cost(depth)
        stack.callback(self.draft.release_round)
        row = self.draft.prepare_round(self._root, self._pos, self.shortlist)
        mode = self.sampling.mode
        stop = self.sampling.terminal_ids.__contains__
        laws, path, probs = {}, (), []
        stack.callback(_wipe_offers, laws)
        survival = length = 1.
        evals = 0
        for j in range(1, depth + 1):
            draft = row(path)
            evals += 1
            if not len(draft.ids):
                break
            votes = self.tier0.query_votes((self._root, *path)) if route == "R2" else None
            greedy = mode == DecodeMode.GREEDY
            ids, q = q_fused(draft, votes, stop, temperature=1. if greedy else .8,
                             nucleus=not greedy)
            # Conditional on the prefix, both the gate and q are fixed before
            # drawing X_j. A stop leaves the target alone. Otherwise integrating
            # the retained offer gives min(p,q) + (p-q)_+ = p at this node.
            if mode == DecodeMode.REJECTION:
                confidence = router.predict_step_prob(None, pre_draw_top1=q[0])
            else:
                confidence = router.predict_step_prob(_margin(draft.logits))
            if not router.should_continue_draft(j, confidence, probs, draft_step_ms=td):
                ids.fill(0)
                q.fill(0)
                break
            if mode == DecodeMode.REJECTION:
                laws[path] = [OfferLaw(ids, q)]
                token = int(self._proposal_rng.choice(ids, p=q))
            else:
                if greedy:
                    token = int(ids[0])
                else:
                    noise = gumbel_field(self.sampling.seed, self._pos + j, ids)
                    token = int(ids[np.argmax(np.log(q) + noise)])
                laws[path] = [OfferLaw.dirac(token)]
                ids.fill(0)
                q.fill(0)
            probs.append(confidence)
            survival *= confidence
            length += survival
            path += (token,)
            if stop(token):
                break
        if not path:
            return Action("R4", 1, tv[1] + evals * td, 1.), None, ()
        width = min(w for w in widths if w > len(path))
        tree = CandidateTree((self._root, *path), (-1, *range(len(path))), laws,
                             width, route, length)
        return Action(route, width, tv[width] + evals * td, length), tree, ()

    def _draft_tree(self, action, stack, copies=None):
        widths = self.router.widths(action.route)
        if self.online_stop and widths:
            return self._online_chain(action.route, widths, stack)
        if action.route == "R2" and copies is not None and 12 not in copies and 8 not in copies:
            widths = tuple(m for m in widths if m <= 8)
        if not widths:
            return Action("R4", 1, self.router.costs.verify_ms[1], 1.), None, ()

        stack.callback(self.draft.release_round)
        prepare = self.draft.prepare_round(self._root, self._pos, self.shortlist)
        cache = {}
        stack.callback(cache.clear)

        def row(path):
            if path not in cache:
                cache[path] = prepare(path)
            return cache[path]

        mode = self.sampling.mode
        stop = self.sampling.terminal_ids.__contains__
        tier = self.tier0 if action.route == "R2" else None
        max_depth = self.draft.capabilities.max_draft_depth

        def noise(depth, ids):
            return gumbel_field(self.sampling.seed, self._pos + 1 + depth, ids)

        # Never discard a rejection offer based on its sampled value.
        # Freeze the budget from the first unresolved law, then draw once.
        trees = {}
        if mode == DecodeMode.REJECTION:
            votes = tier.query_votes((self._root,)) if tier is not None else {}
            ids, q = q_fused(row(()), votes, stop, temperature=.8, nucleus=True)
            peak = max((float(p) for t, p in zip(ids, q) if not stop(int(t))), default=0.)
            estimates = {m: sum(peak ** i for i in range(min(m, max_depth + 1))) for m in widths}
            ids.fill(0)
            q.fill(0)
        else:
            trees = build_hybrid_trees(
                row, tier, self._root, mode, widths, stop,
                gumbel_fn=noise if mode == DecodeMode.COUPLED else None,
                max_depth=max_depth)
            for tree in trees.values():
                stack.callback(_clear_laws, tree)
            estimates = {m: tree.forecast_el for m, tree in trees.items()}
        calibrated = {m: self.router.estimate(action.route, m, el) for m, el in estimates.items()}
        chosen = self.router.post(action, calibrated)
        tree = trees.get(chosen.width)
        if mode == DecodeMode.REJECTION and chosen.route != "R4":
            tree = build_hybrid_tree(row, tier, self._root, mode, chosen.width, stop,
                                     rng=self._proposal_rng, max_depth=max_depth)
            stack.callback(_clear_laws, tree)
        return chosen, tree, tuple(trees.values())

    def _verify(self, tree, remaining):
        validate_tree(tree, self.target.capabilities.vocab_size, self.sampling.terminal_ids)
        need_bonus_logits = self.online_stop and self.r4_escape_margin is not None
        handle, rows = self.target.verify_tree(
            tree, return_taps=self.draft is not None,
            return_argmax=self.sampling.mode == DecodeMode.GREEDY and not need_bonus_logits)
        try:
            decision = verify_tree_exact(tree, rows, self.sampling, self._pos + 1,
                                         self._verify_rng, max_tokens=remaining,
                                         vocab_size=self.target.capabilities.vocab_size)
            if any(not 0 <= t < self.target.capabilities.vocab_size for t in decision.emitted):
                raise ValueError("target emitted a token outside its vocabulary")
            if self.online_stop and np.ndim(rows) == 2:
                self.router.observe_bonus_margin(_margin(rows[decision.path_nodes[-1]]))
            taps = self.target.commit_path(handle, decision.path_nodes, decision.emitted)
        except BaseException:
            self.target.abort_verify(handle)
            raise
        return decision, taps

    def _round(self, remaining):
        if self.costs is None:
            self.router.costs = self.target.cost_model(self._pos + 1)
        with ExitStack() as stack:
            start_ns = thread_time_ns()
            copies = self._copies()
            tier0_cpu_us = (thread_time_ns() - start_ns) / 1000.
            for plan in copies.values():
                if plan.laws:
                    stack.callback(_clear_laws, plan)
            action = self.router.choose(copies, has_draft=self.draft is not None)
            tree = copies.get(action.width)
            if (action.route == "R1" and tree is not None
                    and self.sampling.mode == DecodeMode.REJECTION
                    and self.tier0 is not None and not tree.laws):
                law_t0 = thread_time_ns()
                self.tier0.populate_laws(tree)
                tier0_cpu_us += (thread_time_ns() - law_t0) / 1000.
                stack.callback(_clear_laws, tree)
            shadows = ()
            native_done = False
            decision = taps = None
            has_inflight = getattr(self.draft, "has_inflight_r3", False)
            if (not self.online_stop and self.sampling.mode == DecodeMode.GREEDY
                    and getattr(self.draft, "supports_native_r3", False)
                    and not getattr(self.target, "audit_rows", False)
                    and (has_inflight or action.route == "R3")):
                step_out = self.draft.native_r3_step(
                    self.target, self._root, self._pos, action, remaining, self.sampling,
                    allow_pipeline=action.route == "R3")
                if step_out is not None:
                    action, decision = step_out
                    native_done = True
            if not native_done:
                if action.route in ("R2", "R3"):
                    action, tree, shadows = self._draft_tree(action, stack, copies)
                if action.route == "R4":
                    tree = CandidateTree((self._root,), (-1,), {}, 1, "R4", 1.)
                decision, taps = self._verify(tree, remaining)
            emitted = decision.emitted
            # A short chain in a padded bucket exposes no additional edge.
            observed = replace(action, width=len(tree.tokens)) if self.online_stop else action
            self.router.observe(observed, emitted, copies, censored=len(emitted) == remaining,
                                shadows=shadows)
        self.shortlist.observe_committed(emitted)
        if self.draft is not None and not native_done:
            self.draft.on_target_commit(emitted, taps, self.shortlist)
        elif self.draft is not None and native_done:
            self.draft.on_native_commit(emitted, self.shortlist)
        if self.tier0 is not None:
            self.tier0.extend((self._root, *emitted[:-1]))
            if decision.terminal:
                self._receipts.append(self.tier0.reset_dynamic())
                if self._projections is not None:
                    self._receipts.append(self._projections.wipe())
        self._root = decision.bonus
        self._pos += len(emitted)
        self._done = decision.terminal
        self.telemetry.rounds.append(RoundTelemetry(
            action.route, action.width, action.length, decision.matched,
            len(emitted), action.cost, decision.mass_error, decision.kl_mbpb,
            tier0_cpu_us=tier0_cpu_us))
        return emitted

    def generate(self, max_new_tokens):
        if self._stack is None:
            raise RuntimeError("start an episode before generating tokens")
        output = []
        try:
            limit = index(max_new_tokens)
            if limit < 0:
                raise ValueError("negative generation budget")
            self._gen_limit = limit
            while len(output) < limit and not self._done:
                output.extend(self._round(limit - len(output)))
            return tuple(output)
        except BaseException:
            self._quarantined = True
            self.wipe()
            raise
        finally:
            output.clear()

    def wipe(self):
        """Attempt every wipe even when an adapter fails during cleanup."""
        if self._stack is not None:
            stack, self._stack = self._stack, None
            self._receipt = WipeReceipt(0, False, 0)
            try:
                stack.close()
                self._receipt = _combine(self._receipts)
            finally:
                self._receipts.clear()
                # The default failed receipt also covers interrupted cleanup.
                if _dirty(self._receipt):
                    self._quarantined = True
        return self._receipt

    def audit_isolation(self):
        """Replay a clean request after a distinct canary.

        The proof describes host orchestration. Device clearing is attested
        by each adapter's receipt and requires its own backend audit.
        """
        if self._stack is not None:
            raise RuntimeError("isolation audit requires an idle session")
        caps = self.target.capabilities
        ids = (i for i in range(caps.vocab_size) if i not in caps.terminal_ids)
        first, marker = next(ids, None), next(ids, None)
        if marker is None:
            raise ValueError("canary requires two nonterminal tokens")
        receipts = []

        def probe(prompt):
            self.start_episode(prompt)
            try:
                result = self.generate(2)
                # Keep borrowed references through cleanup to detect a wipe
                # that merely replaces the container with a fresh one.
                ids_view = self.shortlist.active_ids()
                history = self.tier0.history if self.tier0 is not None else ()
            finally:
                receipt = self.wipe()
            cleared = not ids_view.view(np.uint8).any() and not history
            receipts.append(replace(receipt, all_zero=receipt.all_zero and cleared))
            return result, tuple(self.telemetry.rounds)

        clean_prompt = (first, first)
        clean = probe(clean_prompt)
        changed = False
        if not _dirty(receipts[-1]):
            probe((first, marker) * 4 + (first,))
            if not _dirty(receipts[-1]):
                changed = clean != probe(clean_prompt)
        total = _combine(receipts)
        matches = total.cross_episode_matches + int(changed)
        if not total.all_zero or matches:
            self._quarantined = True
        size = max(r.wiped_bytes for r in receipts)
        proof = StaticIsolationProof(
            ephemeral_only=total.all_zero and not matches, readonly_weights=True,
            complete_wipe_plan=total.all_zero, zero_persistent_handles=self._stack is None,
            passive_ops_only=True, causal_active_m_closed=True,
            wipe_manifest=(("episode", 0, size),), episode_slot_bytes=size, round_temp_bytes=0)
        return WipeReceipt(total.wiped_bytes, total.all_zero, matches, proof)
