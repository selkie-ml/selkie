"""Episode-local copy proposals from committed tokens and explicitly mounted pages."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import blake2b
from heapq import heappop, heappush
from math import log, sqrt
from operator import itemgetter
import re
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from .types import CandidateTree, DecodeMode, OfferLaw, WipeReceipt

_POINT_MASS = OfferLaw.dirac(0).probs
_LINEAR_PARENTS = tuple(range(-1, 16))
_CHAIN_TAGS = {src: ("root",) + (src,) * 15
               for src in ("exact", "subword", "hapax", "slot", "byte", "anchor", "hybrid")}
_F_WORD = 1
_F_CONT = 2
_F_IDENT = 4
_F_DELIM = 8
_F_DIGIT = 16
_F_ALL_DIGIT = 32
_F_STANDALONE = 64
_F_NEWLINE = 128


def _zero_row(row):
    """Scrub a cached list in place so borrowed references see zeros."""
    if row is None:
        return True
    row[:] = [0.] * len(row)
    return not any(row)


@dataclass(frozen=True, slots=True, init=False)
class ByteTable:
    """Immutable vocabulary metadata. No tokenization of copied spans."""

    pieces: tuple[bytes, ...]
    ids: MappingProxyType
    lower: tuple[bytes, ...]
    canon: tuple[bytes, ...]
    indent: tuple[int, ...]
    identifier: tuple[bool, ...]
    word: tuple[bool, ...]
    continuation: tuple[bool, ...]
    is_delim: tuple[bool, ...]
    is_digit: tuple[bool, ...]
    is_all_digit: tuple[bool, ...]
    lstrip_piece: tuple[bytes, ...]
    standalone: tuple[bool, ...]
    has_newline: tuple[bool, ...]
    _flags: bytes
    spaces: MappingProxyType

    def __init__(self, pieces):
        pieces = tuple(bytes(p) for p in pieces)
        ids = {p: i for i, p in enumerate(pieces) if p}
        lower = tuple(p.lower() for p in pieces)
        canon = tuple(p.lstrip() for p in lower)
        identifier = tuple(bool(re.fullmatch(rb"[a-z_][a-z0-9_]*", p)) for p in canon)
        word = tuple(flag or p.isdigit() for flag, p in zip(identifier, canon))
        continuation = tuple(flag and not p[:1].isspace() for flag, p in zip(word, pieces))
        lstrip_piece = tuple(p.lstrip() for p in pieces)
        is_delim = tuple(not p.strip()[:1].isalnum() for p in pieces)
        is_digit = tuple(p.strip().isdigit() for p in pieces)
        is_all_digit = tuple(p.isdigit() for p in pieces)
        standalone = tuple(
            len(p) >= 11 and p[:1].isspace() and flag
            for p, flag in zip(pieces, identifier))
        has_newline = tuple(10 in p for p in pieces)
        flags = bytes(
            (1 if w else 0) | (2 if c else 0) | (4 if ide else 0) | (8 if dl else 0)
            | (16 if dg else 0) | (32 if adg else 0) | (64 if st else 0) | (128 if nl else 0)
            for w, c, ide, dl, dg, adg, st, nl in zip(
                word, continuation, identifier, is_delim, is_digit, is_all_digit,
                standalone, has_newline))
        spaces = {0: ()}
        for i in range(1, 33):
            if b" " * i in ids:
                spaces[i] = (ids[b" " * i],)
            elif 1 in spaces:
                spaces[i] = spaces[i-1] + spaces[1]
        object.__setattr__(self, "pieces", pieces)
        object.__setattr__(self, "ids", MappingProxyType(ids))
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "canon", canon)
        object.__setattr__(self, "indent", tuple(len(p) - len(p.lstrip(b" \t")) for p in pieces))
        object.__setattr__(self, "identifier", identifier)
        object.__setattr__(self, "word", word)
        object.__setattr__(self, "continuation", continuation)
        object.__setattr__(self, "is_delim", is_delim)
        object.__setattr__(self, "is_digit", is_digit)
        object.__setattr__(self, "is_all_digit", is_all_digit)
        object.__setattr__(self, "lstrip_piece", lstrip_piece)
        object.__setattr__(self, "standalone", standalone)
        object.__setattr__(self, "has_newline", has_newline)
        object.__setattr__(self, "_flags", flags)
        object.__setattr__(self, "spaces", MappingProxyType(spaces))

    def literal(self, data):
        """Greedily spell changed indentation with existing vocabulary entries."""
        out = []
        while data and len(out) < 15:
            for end in range(len(data), 0, -1):
                token = self.ids.get(data[:end])
                if token is not None:
                    out.append(token)
                    data = data[end:]
                    break
            else:
                return ()
        return tuple(out)


class Candidate(NamedTuple):
    tail: tuple[int, ...]
    source: str
    order: int
    survival: tuple[float, ...]


class _Occurrences:
    """Index suffixes by their last two or three tokens."""

    def __init__(self, *, live=False):
        self.live = live
        self.tokens = []
        self.starts = []  # first position of each token's uninterrupted run
        self.tails = []
        self.positions = defaultdict(list)
        self.bigrams = defaultdict(list)
        self.trigrams = defaultdict(list)
        self.periods = {}
        self.full_ends = {}
        self.matches = {}
        self.norm = bytearray()
        self.ends = {}
        # Parallel columns avoid a tracked tuple allocation per normalized
        # byte. The common unindented case extends all three in bulk.
        self.byte_tokens, self.offsets, self.indents = [], [], []
        self.indent = 0
        self.leading = True
        self.simple_newlines = True
        self.word = ()
        self.node = None

    def advance(self, prev_tok, root, previous, branch=()):
        """Return end -> (suffix order, multiplicity), most recent first."""
        ends = self.bigrams.get((prev_tok, root))
        if not ends:
            return {}
        prev = previous.get
        # Mounted runs are small. Keep every matching order for anchor votes.
        if not self.live:
            if not previous:
                return {i: (2, 1) for i in reversed(ends)}
            return {i: (1 + prev(i - 1, (1, 1))[0], 1) for i in reversed(ends)}
        last_full = len(self.tokens) - 16
        if prev_tok != root and len(ends) > 16:
            offset = len(branch) - 2
            left = branch[offset] if offset >= 0 else self.tokens[offset]
            longer = self.trigrams.get((left, prev_tok, root))
            # A full trigram beats every bigram at every width. Otherwise
            # retain ALL bigrams, including old tails that may win by count.
            if longer and longer[0] <= last_full:
                ends = longer
        repeat = 0
        if prev_tok == root:
            repeat = 1
            for token in reversed(branch):
                if token != root:
                    break
                repeat += 1
            else:
                if self.tokens and self.tokens[-1] == root:
                    repeat += len(self.tokens) - self.starts[-1]
        matches = {}
        floor = 1
        k = len(ends)
        while k:
            k -= 1
            i = ends[k]
            # A complete window competes at every budget. An earlier end j
            # can match at most j+1 tokens. Keep ties for the frequency vote.
            if i < floor:
                break
            copies = 1
            span = i - self.starts[i] + 1 if repeat else 0
            if repeat and i <= last_full:
                if span <= repeat:
                    # All earlier ends in this run have strictly lower order.
                    k -= span - 2
                elif self.starts[i+15] == self.starts[i]:
                    # The order is capped by the query's shorter run. All
                    # such ends have the same full tail up to this position.
                    copies = span - repeat
                    k -= copies - 1
            if span != repeat:
                length = min(span, repeat)
            else:
                prior = prev(i - 1)
                length = 1 + prior[0] if prior else self._recover(i, branch)
                if not repeat and i in self.periods:
                    first, step, start = self.periods[i]
                    # A mismatch strictly inside the repeated block recurs
                    # at every earlier period until it reaches the boundary.
                    # Each end also has the same complete 15-token tail.
                    if length < i - start + 1:
                        copies = 1 + min(i - start - length, i - first) // step
                        k -= copies - 1
                    else:
                        # Every earlier end in the block reaches the left
                        # boundary sooner, so it has a strictly lower order.
                        # The first bigram may be absent from the trigram
                        # index. Skip only the strict interior of the block.
                        k -= (i - first) // step - 1
            matches[i] = length, copies
            if i <= last_full and length - 1 > floor:
                floor = length - 1
        return matches

    def _recover(self, i, branch):
        """A new continuation can reach a previously pruned end."""
        length = 2
        while length <= i:
            offset = len(branch) - length
            token = branch[offset] if offset >= 0 else self.tokens[offset]
            if self.tokens[i-length] != token:
                break
            length += 1
        return length

    def append(self, t, lower):
        i = len(self.tokens)
        start = len(self.norm)
        positions = self.positions[t]
        if len(positions) < 3:
            positions.append(i)
        if i:
            self.bigrams[self.tokens[-1], t].append(i)
        if self.live and i >= 2:
            self.trigrams[self.tokens[-2], self.tokens[-1], t].append(i)
        self.starts.append(self.starts[-1] if i and self.tokens[-1] == t else i)
        self.tokens.append(t)
        # A complete copy window never changes again. Keep its immutable
        # tuple once, instead of slicing it on every repeated suffix hit.
        if i >= 14:
            self.tails.append(tuple(self.tokens[-15:]))
        if self.live and i >= 16:
            end = i - 15
            pair = self.tokens[end-1], self.tokens[end]
            previous = self.full_ends.get(pair)
            self.full_ends[pair] = end
            if previous is not None and pair[0] != pair[1] and self.tails[previous+1] == self.tails[-1]:
                step = end - previous
                first, gap, start_token = self.periods.get(previous, (previous, step, previous-1))
                # For periods longer than a tail also compare intervening
                # tokens before extending the periodic block.
                if gap != step or (step > 15 and first != previous and
                                   self.tokens[previous-step+1:previous+1] != self.tokens[previous+1:end+1]):
                    first = previous
                if first == previous:
                    start_token = first - 1
                    while start_token and self.tokens[start_token-1] == self.tokens[start_token-1+step]:
                        start_token -= 1
                self.periods[end] = first, step, start_token
        if 10 in lower and len(lower) > 1:
            self.simple_newlines = False
        if self.leading or 10 in lower:
            for j, c in enumerate(lower, 1):
                if self.leading and c in (32, 9):
                    self.indent += 1
                    continue
                self.norm.append(c)
                self.leading = c == 10
                if self.leading:
                    self.indent = 0
                self.byte_tokens.append(i)
                self.offsets.append(j)
                self.indents.append(self.indent)
        else:
            self.norm.extend(lower)
            self.byte_tokens.extend([i] * len(lower))
            self.offsets.extend(range(1, len(lower) + 1))
            self.indents.extend([self.indent] * len(lower))
        # Cheap rejection for absent suffixes, including mid-token ends.
        for end in range(max(11, start + 1), len(self.norm) + 1):
            self.ends[bytes(self.norm[end-11:end])] = end

    def clear(self):
        self.norm[:] = bytes(len(self.norm))
        self.node = None
        for positions in self.positions.values():
            positions.clear()
        for index in (self.bigrams, self.trigrams):
            for ends in index.values():
                ends.clear()
            index.clear()
        self.periods.clear()
        self.full_ends.clear()
        self.ends.clear()
        self.tokens.clear()
        self.starts.clear()
        self.tails.clear()
        self.positions.clear()
        self.matches.clear()
        self.byte_tokens.clear()
        self.offsets.clear()
        self.indents.clear()
        self.leading = self.simple_newlines = True
        self.indent = 0
        self.word = ()


def _slot_key(tokens, span, delimiter, table):
    # Two left anchors and one confirming right delimiter. Avoid treating
    # adjacent space-prefixed English words as declarations.
    flags = table._flags
    if not span or not (flags[delimiter] & _F_DELIM):
        return None
    start = len(tokens) - len(span)
    if start < 2:
        return None
    number = bool(flags[span[0]] & _F_DIGIT)
    if len(span) > (2 if number else 4):
        return None
    if number:
        for t in span[1:]:
            if not (flags[t] & _F_ALL_DIGIT):
                return None
    return tokens[start - 2], tokens[start - 1], "SLOT_NUM" if number else "SLOT_ID", delimiter


class Tier0Speculator:
    """History excludes the pending root. Only commit advances observations."""

    def __init__(self, table, terminal_ids=(), mode=DecodeMode.GREEDY):
        self.table = table
        self.terminals = frozenset(terminal_ids)
        self.mode = DecodeMode(mode)
        # One additional prior miss on sampled streams. This discounts cold
        # starts without permanently scaling down observed copy success.
        self._prior_miss = int(self.mode != DecodeMode.GREEDY)
        self.newline = table.ids.get(b"\n")
        self.spaces = table.spaces
        self._init_dynamic()

    def _init_dynamic(self):
        self.live = _Occurrences(live=True)
        self.runs = [self.live]
        self._runs_order = (self.live,)
        self.history = self.live.tokens
        self.pages, self.centered = [], []
        self.page_vectors = {}
        self._page_unit = {}
        self._page_scores = []
        self._anchor_positions = []
        self._anchor_summary = []
        self._ext_anchor_cache = {}
        self._score_row = {}
        self._window_pages = {}
        self._mounted_atom_dots = {}
        self._fivegrams = set()
        self.atoms = self.mean = self._work_vec = self._atom_gram = self._atom_mean = None
        self._atom_gram_list = self._atom_mean_list = None
        self._atom_scores = self._atom_second = self._anchor_scores = None
        self._stacked_all = self._stacked_out = self._centered_mean_dot = self._anchor_all_scores = None
        self._centered_bounds = ()
        self._mean_norm2 = 0.0
        self._last_fused_root = None
        self.active_pages = ()
        self.selected_at = -8
        self.freq, self.total = Counter(), 0
        self.words, self.slots, self.bindings = {}, {}, {}
        self._bindings_by_body = {}
        self.stats, self.pooled = {}, {}
        self.pending, self.last, self.last_candidates = [], [], []
        self.queried = None
        self._matches = []
        self._laws = {}
        self._dirac_list = {}
        self._law_ids = np.zeros(256, dtype=np.intp)
        self._id_view = np.frombuffer(memoryview(self._law_ids).toreadonly(), dtype=np.intp)
        self._law_chunks = [self._law_ids]
        self._law_count = 0

    def _clear_vectors(self):
        size, zero = 0, True
        for array in (self.atoms, self.mean, self._work_vec, self._atom_gram, self._atom_mean,
                      self._atom_scores, self._atom_second, self._anchor_scores,
                      self._stacked_all, self._stacked_out, self._centered_mean_dot,
                      self._anchor_all_scores, *self.centered, *self._page_scores):
            if array is not None:
                array.fill(0)
                size += array.nbytes
                zero &= not array.view(np.uint8).any()
        zero &= _zero_row(self._atom_mean_list)
        for row in self._atom_gram_list or ():
            zero &= _zero_row(row)
        for row in self._mounted_atom_dots.values():
            zero &= _zero_row(row)
        self.atoms = self.mean = self._work_vec = self._atom_gram = self._atom_mean = None
        self._atom_gram_list = self._atom_mean_list = None
        self._atom_scores = self._atom_second = self._anchor_scores = None
        self._stacked_all = self._stacked_out = self._centered_mean_dot = self._anchor_all_scores = None
        self._centered_bounds = ()
        self._mean_norm2 = 0.0
        self._last_fused_root = None
        self._page_unit.clear()
        self._page_scores.clear()
        for positions in self._anchor_positions:
            for row in positions:
                size += len(row)
                row[:] = bytes(len(row))
                zero &= not any(row)
            positions.clear()
        self._anchor_positions.clear()
        for summaries in self._anchor_summary:
            summaries.clear()
        self._anchor_summary.clear()
        self._ext_anchor_cache.clear()
        self._score_row.clear()
        self._window_pages.clear()
        self._mounted_atom_dots.clear()
        self.centered.clear()
        self.active_pages = ()
        self.selected_at = -8
        return size, zero

    def wipe(self) -> WipeReceipt:
        """Zero and verify owned byte buffers before dropping episode references."""
        size, zero = self._clear_vectors()
        for chunk in self._law_chunks:
            chunk.fill(0)
            size += chunk.nbytes
            zero &= not chunk.any()
        self._law_chunks.clear()
        for spans, vectors in self.pages:
            spans.clear()
            if vectors is not None:
                vectors.fill(0)
                size += vectors.nbytes
                zero &= not vectors.view(np.uint8).any()
        for run in self.runs:
            run.clear()
            size += len(run.norm)
            zero &= not any(run.norm)
            try:
                run.norm.clear()
            except BufferError:
                # A held memoryview pins the size of the already-zero bytes.
                pass
        # Clear nested trie and calibration cells too, including held references.
        stack = [self.words]
        while stack:
            node = stack.pop()
            stack.extend(child for part, child in node.items() if part is not None)
            node.clear()
        for cell in (*self.stats.values(), *self.pooled.values()):
            cell.clear()
        for _, matches in self._matches:
            matches.clear()
        for data in (self.pages, self.page_vectors, self.runs, self.freq, self.slots, self.bindings,
                     self._bindings_by_body,
                     self.stats, self.pooled, self.pending, self.last, self.last_candidates,
                     self._matches, self._laws, self._dirac_list, self._fivegrams):
            data.clear()
        self._init_dynamic()
        return WipeReceipt(size, zero, 0, None)

    def reset_dynamic(self):
        """Terminals close the entire episode, including its mounted evidence."""
        return self.wipe()

    def _valid(self, token):
        return 0 <= token < len(self.table.pieces) and token not in self.terminals

    def idf(self, token):
        return log((self.total + 1) / (self.freq[token] + .5))

    def _index(self, run, t):
        table, word = self.table, run.word
        ft = table._flags[t]
        if word and (ft & _F_CONT):
            # A proper prefix gains a successor only on a confirmed continuation.
            run.node[None] = (run, len(run.tokens))
            run.node = run.node.setdefault(t, {})
            run.word = word + (t,)
        else:
            key = _slot_key(run.tokens, word, t, table) if (word and (ft & _F_DELIM)) else None
            if key:
                old = self.slots.get(key)
                if run is self.live and old and old[0] != word:
                    self.bindings.pop(old[0], None)
                    self.bindings[old[0]] = word
                    if len(self.bindings) > 8:
                        self.bindings.pop(next(iter(self.bindings)))
                    self._rebuild_bindings_by_body()
                self.slots[key] = (word, run, len(run.tokens) + 1)
            run.word = (t,) if (ft & _F_WORD) else ()
            run.node = self.words.setdefault(t, {}) if run.word else None
        # A match is usable only once it has a confirmed successor.
        if len(run.tokens) >= 5:
            self._fivegrams.add(tuple(run.tokens[-5:]))
        run.append(t, table.lower[t])
        self.freq[t] += 1
        if self.freq[t] == 1:
            # Every indexed token may become a copy offer. Share its read-only
            # point mass across all future widths and rounds in this episode.
            self._dirac(t)
        self.total += 1

    def register_page(self, tokens, vectors=None):
        """Mount at most 64 authorized tokens, splitting on every terminal."""
        tokens = tuple(map(int, tokens))
        if not 1 <= len(tokens) <= 64:
            raise ValueError("Expected one through 64 tokens per evidence page")
        if vectors is not None:
            vectors = np.asarray(vectors, dtype=np.float32)
            if (vectors.ndim != 2 or len(vectors) != len(tokens) or not vectors.shape[1]
                    or not np.isfinite(vectors).all()):
                raise ValueError("Expected one finite vector per token")
            if any(v is not None and v.shape[1] != vectors.shape[1] for _, v in self.pages):
                raise ValueError("Page vector dimensions must match")
            vectors = vectors.copy()
        spans, run = [], None
        for t in tokens:
            if not self._valid(t):
                run = None
                spans.append(None)
            else:
                if run is None:
                    run = _Occurrences()
                    self.runs.insert(-1, run)
                    self._runs_order = (self.live, *self.runs[:-1])
                spans.append((run, len(run.tokens)))
                self._index(run, t)
        for run in {s[0] for s in spans if s}:
            prev_tok = None
            for t in self.history[-len(run.tokens):]:
                run.matches = run.advance(prev_tok, t, run.matches)
                prev_tok = t
        self.pages.append((spans, vectors))
        if vectors is not None:
            self.page_vectors.update((t, v) for t, v, span in zip(tokens, vectors, spans) if span)
        self._clear_vectors()
        self.queried = None
        self.last.clear()
        self.last_candidates.clear()
        self._matches.clear()

    def extend(self, tokens):
        for t in tokens:
            self.commit(t)

    def commit(self, token):
        root = int(token)
        if not self._valid(root):
            self.reset_dynamic()
            return
        if self.queried != root:
            self.candidates(root)
        # Candidates emitted at the previous root first meet the observation
        # here. A completed path is right-censored, never charged a failure.
        pending, counted = [], set()
        for group, tail, depth in self.pending:
            hit = tail[depth] == root
            # Shared edges in the same stratum count once per launch.
            edge = (group, depth, tail[depth])
            if edge not in counted:
                counted.add(edge)
                slot = 2 if depth else 0
                for cell in (self.stats[group], self.pooled[group[1:]]):
                    cell[slot] += int(hit)
                    cell[slot + 1] += 1
            if hit and depth + 1 < len(tail):
                pending.append((group, tail, depth + 1))
        self.pending.clear()
        self.pending = pending + [(g, tail, 0) for g, tail in self.last]
        self.last.clear()
        self.last_candidates.clear()
        for run, matches in self._matches:
            run.matches = matches
        self._matches.clear()
        self._index(self.live, root)
        self.queried = None

    def _exact(self, matches):
        """Preserve recent and frequent tails at every feasible budget."""
        # Complete windows compete at every width. Aggregate their counts
        # and last positions once, retaining only the highest matching order.
        # The order of runs puts mounted evidence last for recency ties.
        full, short, primary = {}, [], None
        order, base = 1, 0
        for run, positions in matches:
            tokens = run.tokens
            if not positions:
                base += len(tokens)
                continue
            tails = run.tails
            last_full = len(tails) - 1
            # Most recent first. A long exact repetition usually sets the
            # winning order on the first complete window.
            for i, (length, copies) in positions.items():
                if length < order or length < 2:
                    continue
                if i < last_full:
                    tail = tails[i+1]
                    if length > order:
                        order = length
                        full.clear()
                        primary, count, newest = tail, copies, base+i
                    elif tail == primary:
                        count += copies
                        if base+i > newest:
                            newest = base+i
                    else:
                        old = full.get(tail)
                        full[tail] = ((old[0]+copies, max(base+i, old[1])) if old
                                      else (copies, base+i))
                elif i + 1 < len(tokens):
                    short.append((length, tuple(tokens[i+1:]), base+i))
            base += len(tokens)
        if short:
            short = [h for h in short if h[0] >= order]
        if len(short) == 1 and not full:
            # A single short window can compete with the full tail only
            # until it runs out. Resolve these two budgets directly.
            length, tail, pos = short[0]
            if primary is None:
                return [(tail, length, 1, 1)]
            if length > order:
                return [(tail, length, 1, 1), (primary, order, count, count)]
            total = count + 1
            same = tail[0] == primary[0]
            small = tail, order, total if same else 1, total
            large = primary, order, total if same else count, total
            return [small, large] if pos > newest else [large, small]
        if not short and not full:
            return [(primary, order, count, count)] if primary is not None else []
        if not short and len(full) == 1:
            # Two complete alternatives need no modal search. Retain both
            # even if they diverge only at the very last token.
            other, (other_count, position) = next(iter(full.items()))
            if position > newest:
                primary, other = other, primary
                count, other_count = other_count, count
            total = count + other_count
            same = primary[0] == other[0]
            return [(primary, order, total if same else count, total),
                    (other, order, total if same else other_count, total)]
        if primary is not None:
            full[primary] = count, newest
        out, seen = [], set()
        for width in (1, 3, 7, 11, 15):
            if width > 1:
                eligible = [h for h in short if len(h[1]) >= width]
                if len(short) == len(eligible):
                    continue
                short = eligible
            if short:
                # Filter before maximizing order. A short recent match must
                # not displace a longer available tail in the wider trees.
                best = max(short, key=itemgetter(0))[0]
                modes = full.copy() if best == order else {}
                for length, tail, position in short:
                    if length == best:
                        old = modes.get(tail)
                        modes[tail] = (old[0] + 1 if old else 1, position)
            elif full:
                best, modes = order, full
            else:
                break
            freq, total, newest = {}, 0, -1
            for tail, (count, position) in modes.items():
                freq[tail[0]] = freq.get(tail[0], 0) + count
                total += count
                if position > newest:
                    newest, latest = position, tail
            # Preserve a second full tail even when the first token agrees.
            if latest not in seen:
                seen.add(latest)
                out.append((latest, best, freq[latest[0]], total))
            if len(modes) > 1:
                modal = max((t for t in modes if t != latest),
                            key=lambda t: (freq[t[0]], modes[t]))
                if modal not in seen:
                    seen.add(modal)
                    out.append((modal, best, freq[modal[0]], total))
            if not short:
                break
        return out

    def _rebuild_bindings_by_body(self):
        lstrip = self.table.lstrip_piece
        by_body = {}
        for old, new in self.bindings.items():
            by_body.setdefault(lstrip[old[0]], []).append((old, new))
        self._bindings_by_body = by_body

    def _splice(self, tail, bindings, by_body=None):
        table = self.table
        pieces, flags, ids, lstrip = table.pieces, table._flags, table.ids, table.lstrip_piece
        if by_body is None:
            by_body = {}
            for old, new in bindings.items():
                by_body.setdefault(lstrip[old[0]], []).append((old, new))
        for token in tail:
            if (flags[token] & _F_WORD) and lstrip[token] in by_body:
                break
        else:
            return tail
        out, i, n = [], 0, len(tail)
        changed = False
        while i < n:
            token = tail[i]
            ft = flags[token]
            if not (ft & _F_WORD) or (i and (flags[tail[i-1]] & _F_WORD) and (ft & _F_CONT)):
                out.append(token)
                i += 1
                continue
            body = lstrip[token]
            matches = by_body.get(body)
            if not matches:
                out.append(token)
                i += 1
                continue
            first = pieces[token]
            for old, new in matches:
                end = i + len(old)
                if end > n or tail[i+1:end] != old[1:]:
                    continue
                if end < n and (flags[tail[end]] & _F_CONT):
                    continue
                prefix = first[:len(first)-len(body)]
                new_first = ids.get(prefix + lstrip[new[0]])
                if new_first is None:
                    continue
                out.append(new_first)
                out.extend(new[1:])
                changed = True
                i = end
                break
            else:
                out.append(token)
                i += 1
        return tuple(out[:15]) if changed else tail

    def _lexical(self, root, exact, emit, branch, f_root=None):
        """SubwordTrie, rare whole-word fallback and confirmed SlotBind."""
        table, word = self.table, self.live.word
        flags = table._flags
        if f_root is None:
            f_root = flags[root]
        node, history, bindings = self.live.node, self.history, self.bindings
        by_body = self._bindings_by_body
        if branch:
            # Reconstruct only the suffix needed for a potential slot. Branch
            # tokens may confirm bindings but never become new copy sources.
            history = history[-6:]
            for token in branch:
                ft = flags[token]
                if word and (ft & _F_CONT):
                    node = node.get(token) if node else None
                    word += (token,)
                else:
                    if word and (ft & _F_DELIM):
                        key = _slot_key(history, word, token, table)
                        if key in self.slots and self.slots[key][0] != word:
                            bindings = {**bindings, self.slots[key][0]: word}
                            by_body = None
                    word = (token,) if (ft & _F_WORD) else ()
                    node = self.words.get(token)
                history.append(token)
        continued = word and (f_root & _F_CONT)
        if branch or not exact or exact[0][1] < 5 or len(exact[0][0]) < 8:
            child = (node.get(root) if node else None) if continued else self.words.get(root)
            if child and None in child:
                run, i = child[None]
                emit(tuple(run.tokens[i:i+15]), "subword", len(word)+1 if continued else 1, .59)
            if (not exact and (f_root & _F_IDENT) and not continued and
                    0 < self.freq[root] <= 2 and self.idf(root) >= 5.2):
                for run in reversed(self.runs):
                    for i in reversed(run.positions.get(root, ())):
                        if i + 1 < len(run.tokens) and not (flags[run.tokens[i+1]] & _F_CONT):
                            emit(tuple(run.tokens[i+1:i+4]), "hapax", 1, .34)
                            break
        if word and self.slots and (f_root & _F_DELIM):
            key = _slot_key(history, word, root, table)
            if key in self.slots:
                old, run, i = self.slots[key]
                if old != word:
                    bindings = {**bindings, old: word}
                    lstrip = table.lstrip_piece
                    by_body = {}
                    for b_old, b_new in bindings.items():
                        by_body.setdefault(lstrip[b_old[0]], []).append((b_old, b_new))
                    emit(self._splice(tuple(run.tokens[i:i+15]), bindings, by_body), "slot", 3, .56)
        if bindings and (branch or not exact or exact[0][1] < 5):
            if by_body is None:
                lstrip = table.lstrip_piece
                by_body = {}
                for b_old, b_new in bindings.items():
                    by_body.setdefault(lstrip[b_old[0]], []).append((b_old, b_new))
            for tail, order, _, _ in exact:
                fixed = self._splice(tail, bindings, by_body)
                if fixed is not tail and fixed != tail:
                    emit(fixed, "slot", order, .68)

    def _byte_tail(self, piece, lower=None, has_nl=None):
        """ByteResync searches normalized text, then reuses original BPE IDs."""
        # Each normalized byte points back into a committed token. Only a
        # split boundary and changed leading whitespace need a new spelling.
        buf, indent = self.live.norm, self.live.indent
        fast = lower is not None and not self.live.leading and (not has_nl if has_nl is not None else 10 not in piece)
        if fast:
            n_low = len(lower)
            n_buf = len(buf)
            if n_buf + n_low < 8:
                return ()
            if n_low >= 11:
                needle = lower[-11:]
            elif n_buf + n_low >= 11:
                needle = bytes(buf[-(11 - n_low):]) + lower
            else:
                needle = bytes(buf) + lower
            n_need = len(needle)
            for run in reversed(self.runs):
                if n_need == 11:
                    end = run.ends.get(needle)
                    if end is None:
                        continue
                    hit = end - 11
                else:
                    hit = run.norm.rfind(needle)
                    if hit < 0:
                        continue
                tail = self._resync(run, hit + n_need - 1, indent, needle)
                if tail:
                    return tail
            return ()
        if self.live.leading:
            indent += len(piece) - len(piece.lstrip(b" \t"))
            piece = piece.lstrip(b" \t")
        if 10 in piece:
            parts = piece.split(b"\n")
            last = parts[-1]
            indent = len(last) - len(last.lstrip(b" \t"))
            if b"\n " in piece or b"\n\t" in piece:
                piece = parts[0] + b"".join(b"\n" + p.lstrip(b" \t") for p in parts[1:])
        q = buf[-18:] + piece.lower()
        if len(q) < 8:
            return ()
        needle = bytes(q[-11:])
        for run in reversed(self.runs):
            end = run.ends.get(needle) if len(needle) == 11 else len(run.norm)
            if end is None:
                continue
            start = max(0, end - 64) if len(needle) == 11 else 0
            hit = run.norm.rfind(needle, start, end)
            if hit < 0:
                continue
            tail = self._resync(run, hit + len(needle) - 1, indent, q)
            if tail:
                return tail
        return ()

    def _resync(self, run, last, indent, q):
        i, offset, old_indent = run.byte_tokens[last], run.offsets[last], run.indents[last]
        remainder = self.table.pieces[run.tokens[i]][offset:]
        head = ()
        if remainder:
            token = self.table.ids.get(remainder)
            if token is None:
                return ()
            head = (token,)
        tail = run.tokens[i+1:i+16]
        delta = indent - old_indent
        if delta and tail:
            leading = q.endswith(b"\n")
            if run.simple_newlines and delta in self.spaces:
                # Keep every original BPE token, inserting only the
                # extra indentation after standalone line breaks.
                extra = self.spaces[delta]
                if leading:
                    tail[:0] = extra
                if self.newline in tail:
                    for j in range(len(tail)-1, -1, -1):
                        if tail[j] == self.newline:
                            tail[j+1:j+1] = extra
            else:
                tail = self._indent_tail(tail, delta, leading)
        if head or tail:
            return (head + tuple(tail))[:15]
        return ()

    def _indent_tail(self, tail, delta, leading):
        parts = self.table.pieces
        out, change = [], delta
        for t in tail:
            p = parts[t]
            data = p
            if leading and p:
                count = len(p) - len(p.lstrip(b" "))
                data = b" " * max(count + change, 0) + p[count:]
                change = min(0, count + change)
                leading = count == len(p) and change < 0
            if 10 in p:
                leading = p.endswith(b"\n")
                change = delta
                if len(p) > 1:
                    data = re.sub(rb"\n( *)(?=.)", lambda m: b"\n" + b" " * max(0, len(m[1])+delta), data)
            if data == p:
                out.append(t)
            else:
                replacement = self.table.literal(data)
                if b"".join(parts[k] for k in replacement) != data:
                    break
                out.extend(replacement)
        return out

    def finalize_pages(self):
        """Build the centered evidence index once after the last mount."""
        if self.atoms is None:
            rows = [v[[s is not None for s in spans]] for spans, v in self.pages
                    if v is not None and any(spans)]
            if not rows:
                return
            self.mean = np.concatenate(rows).mean(0)
            self._work_vec = np.zeros(len(self.mean), np.float32)
            for spans, v in self.pages:
                if v is None:
                    self.centered.append(np.zeros((len(spans), len(self.mean)), np.float32))
                    continue
                x = v - self.mean
                x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                for i, span in enumerate(spans):
                    if span is None:
                        x[i] = 0
                    else:
                        run, pos = span
                        self._page_unit[run.tokens[pos]] = x[i]
                self.centered.append(x)
            atoms = np.stack([g.sum(0) for x in self.centered for g in np.array_split(x, 4)])
            self.atoms = atoms / np.maximum(np.linalg.norm(atoms, axis=1, keepdims=True), 1e-12)
            self._atom_mean = self.atoms @ self.mean
            self._atom_scores = np.zeros(len(self.atoms), np.float32)
            self._atom_second = np.zeros(len(self.atoms), np.float32)
            self._anchor_scores = np.zeros(max((len(x) for x in self.centered), default=0), np.float32)
            # Bound each quadratic float32 table at 256 KiB. Short pages
            # still contribute four atoms each, even for a single token.
            total_rows = sum(map(len, self.centered))
            n_atoms, dim = self.atoms.shape
            if total_rows <= 256 and n_atoms <= 256:
                self._atom_gram = self.atoms @ self.atoms.T
                self._atom_gram_list = self._atom_gram.tolist()
                self._atom_mean_list = self._atom_mean.tolist()
                self._mounted_atom_dots = {
                    id(v): (self.atoms @ v).tolist() for v in self.page_vectors.values()}
                stacked = np.empty((1 + n_atoms + total_rows, dim), np.float32)
                stacked[0] = self.mean
                stacked[1:1 + n_atoms] = self.atoms
                off = 1 + n_atoms
                bounds = []
                row_off = 0
                for page in self.centered:
                    n_p = len(page)
                    stacked[off:off + n_p] = page
                    off += n_p
                    bounds.append((row_off, row_off + n_p))
                    row_off += n_p
                self._stacked_all = stacked
                self._stacked_out = np.zeros(len(stacked), np.float32)
                self._centered_mean_dot = stacked[1 + n_atoms:] @ self.mean
                self._anchor_all_scores = np.zeros(total_rows, np.float32)
                self._centered_bounds = tuple(bounds)
                self._mean_norm2 = float(np.dot(self.mean, self.mean))
                self._score_row = {t: i for i, t in enumerate(self._page_unit)}
                for page_idx, page in enumerate(self.centered):
                    spans = self.pages[page_idx][0]
                    scores = np.empty((len(self._score_row), len(page)), np.float32)
                    self._page_scores.append(scores)
                    for i, vector in enumerate(self._page_unit.values()):
                        np.matmul(page, vector, out=scores[i])
                    # A page has at most 64 positions. Store ascending byte
                    # offsets for scores that could win or veto a margin.
                    positions = [bytearray() for _ in self._score_row]
                    self._anchor_positions.append(positions)
                    rows, cols = np.nonzero(scores >= .50)
                    for i, j in zip(rows.tolist(), cols.tolist()):
                        positions[i].append(j)
                    # Precompute exact top-2 distinct-next-token summary per
                    # cached root (mathematically sufficient for any .12 veto).
                    summaries = [None] * len(self._score_row)
                    for i, pos_list in enumerate(positions):
                        if not pos_list:
                            continue
                        row_scores = scores[i]
                        best_tok = sec_tok = winner = None
                        best = sec = 0.
                        for j in pos_list:
                            span = spans[j]
                            if not span:
                                continue
                            run, idx = span
                            if idx + 1 >= len(run.tokens):
                                continue
                            tok, sc = run.tokens[idx + 1], float(row_scores[j])
                            if sc > best:
                                if tok != best_tok:
                                    sec_tok, sec = best_tok, best
                                best_tok, best, winner = tok, sc, span
                            elif tok != best_tok and sc > sec:
                                sec_tok, sec = tok, sc
                        if best_tok is not None:
                            summaries[i] = (best_tok, best, winner, sec_tok, sec)
                    self._anchor_summary.append(summaries)
                # A verbatim copy often refreshes on eight consecutive page
                # vectors. Key by borrowed row identity, never by token ID
                # alone, since external callers may supply other projections.
                for spans, vectors in self.pages:
                    if vectors is None:
                        continue
                    for span in spans:
                        if span is None or span[1] < 7:
                            continue
                        run, i = span
                        window = [self.page_vectors[t] for t in run.tokens[i-7:i+1]]
                        self._window_pages[tuple(map(id, window))] = self._select_window(window)

    def refresh_due(self):
        return len(self.history) - self.selected_at >= 8

    def needs_anchor(self, root):
        """Only project a context for page selection or a viable anchor."""
        return bool(self.pages and self._valid(root) and (
            self.refresh_due() or (self.idf(root) >= 3.5 and
                                   (*self.history[-4:], root) not in self._fivegrams)))

    @staticmethod
    def _anchor_key(root, projection):
        # Projection-cache rows may be reused in place. Keep a fingerprint,
        # not a borrowed row identity or an unwipeable copy of the vector.
        vector = np.ascontiguousarray(projection, dtype=np.float32)
        return root, blake2b(vector, digest_size=16).digest()

    def anchor_cached(self, root, root_u=None):
        """Check an external summary only when its projection is known."""
        if not self.active_pages or root_u is None:
            return False
        key = self._anchor_key(root, root_u)
        return all((page, key) in self._ext_anchor_cache for page in self.active_pages)

    def _select_pages(self, query, ext_dots=None, root=None, root_u=None, rows_mat=None):
        if self.atoms is None:
            self.finalize_pages()
        if self.atoms is None:
            return
        self.selected_at = len(self.history)
        if isinstance(query, list) and len(query) == 8:
            selected = self._window_pages.get(tuple(map(id, query)))
            if selected is not None:
                self.active_pages = selected
                return
        self.active_pages = self._select_window(
            query, ext_dots=ext_dots, root=root, root_u=root_u, rows_mat=rows_mat)

    def _select_window(self, query, ext_dots=None, root=None, root_u=None, rows_mat=None):
        if isinstance(query, list) and query and self._atom_gram_list is not None:
            n_q = len(query)
            mdots = self._mounted_atom_dots
            am = self._atom_mean_list
            n = len(am)
            acc = None
            if rows_mat is not None and len(query) == len(rows_mat):
                rem = query
            elif mdots or ext_dots:
                rem = []
                for v in query:
                    vid = id(v)
                    d = mdots.get(vid) if mdots else None
                    if d is None and ext_dots is not None:
                        d = ext_dots.get(vid)
                    if d is not None:
                        if acc is None:
                            acc = d.copy()
                        else:
                            for i in range(n):
                                acc[i] += d[i]
                    else:
                        rem.append(v)
            else:
                rem = query
            if rem:
                if len(rem) == 1:
                    v0 = rem[0]
                    if (ext_dots is not None and self._stacked_all is not None
                            and v0 is root_u and root is not None):
                        np.dot(self._stacked_all, v0, out=self._stacked_out)
                        sc = self._stacked_out[1:1 + n].tolist()
                        ext_dots[id(v0)] = sc.copy()
                        self._last_fused_root = (root, id(v0))
                    else:
                        scores = self._atom_scores
                        np.dot(self.atoms, v0, out=scores)
                        sc = scores.tolist()
                        if ext_dots is not None:
                            ext_dots[id(v0)] = sc.copy()
                    if acc is not None:
                        for i in range(n):
                            sc[i] += acc[i]
                elif (acc is None and rows_mat is not None and len(rem) == len(rows_mat)
                      and not (ext_dots is not None and self._stacked_all is not None
                               and root is not None and root_u is not None)):
                    w = self._work_vec
                    rows_mat.sum(0, out=w)
                    scores = self._atom_scores
                    np.dot(self.atoms, w, out=scores)
                    sc = scores.tolist()
                else:
                    if (ext_dots is not None and self._stacked_all is not None
                            and root is not None and root_u is not None
                            and rem[-1] is root_u):
                        np.dot(self._stacked_all, root_u, out=self._stacked_out)
                        d_root = self._stacked_out[1:1 + n].tolist()
                        ext_dots[id(root_u)] = d_root
                        self._last_fused_root = (root, id(root_u))
                        other = [v for v in rem if v is not root_u]
                        n_root = len(rem) - len(other)
                        if acc is None:
                            acc = [x * n_root for x in d_root] if n_root > 1 else d_root.copy()
                        elif n_root == 1:
                            for i in range(n):
                                acc[i] += d_root[i]
                        else:
                            for i in range(n):
                                acc[i] += d_root[i] * n_root
                        rem = other
                    if not rem:
                        sc = acc
                    else:
                        if len(rem) == 1:
                            scores = self._atom_scores
                            np.dot(self.atoms, rem[0], out=scores)
                            sc = scores.tolist()
                            if ext_dots is not None:
                                ext_dots[id(rem[0])] = sc.copy()
                        else:
                            w = self._work_vec
                            np.add(rem[0], rem[1], out=w)
                            for i in range(2, len(rem)):
                                w += rem[i]
                            scores = self._atom_scores
                            np.dot(self.atoms, w, out=scores)
                            sc = scores.tolist()
                        if acc is not None:
                            for i in range(n):
                                sc[i] += acc[i]
            else:
                sc = acc
            inv_q = 1. / n_q
            a = 0
            sa = sc[0] * inv_q - am[0]
            sc[0] = sa
            for i in range(1, n):
                val = sc[i] * inv_q - am[i]
                sc[i] = val
                if val > sa:
                    sa = val
                    a = i
            if sa <= 1e-8:
                return ()
            ga = self._atom_gram_list[a]
            pa = a >> 2
            b = -1
            sb = 1e-8
            for i in range(n):
                if (i >> 2) == pa:
                    continue
                val = sc[i] - sa * ga[i]
                if val > sb:
                    sb = val
                    b = i
            return (pa, b >> 2) if b >= 0 else (pa,)
        q = np.asarray(query, np.float32)
        vec = q.sum(0) / len(q) if q.ndim == 2 else q
        scores = self.atoms @ vec - self._atom_mean
        a = int(scores.argmax())
        if scores[a] <= 1e-8:
            return ()
        second = self._atom_second
        if self._atom_gram is None:
            # Only the winning atom's Gram row is needed for the second page.
            np.dot(self.atoms, self.atoms[a], out=second)
            np.multiply(second, scores[a], out=second)
        else:
            np.multiply(self._atom_gram[a], scores[a], out=second)
        np.subtract(scores, second, out=second)
        second.reshape(-1, 4)[a // 4] = -np.inf
        b = int(second.argmax())
        return (a // 4, b // 4) if second[b] > 1e-8 else (a // 4,)

    def _anchor(self, root, root_u, emit, ext_dots=None):
        """CenteredMarginAnchor compares competitors by distinct next token."""
        if not self.active_pages or self.idf(root) < 3.5:
            return
        row = None
        mounted_root = root_u is self.page_vectors.get(root)
        if mounted_root:
            q = self._page_unit[root]
            row = self._score_row.get(root)
        else:
            q = None
        winners, competitors = [], []
        ext_cache = self._ext_anchor_cache
        key = self._anchor_key(root, root_u) if row is None else None
        if (row is None and self._stacked_all is not None
                and isinstance(root_u, np.ndarray) and root_u.ndim == 1
                and len(root_u) == len(self.mean)
                and any((page, key) not in ext_cache for page in self.active_pages)):
            out = self._stacked_out
            n_atoms = len(self.atoms)
            if self._last_fused_root != (root, id(root_u)):
                np.dot(self._stacked_all, root_u, out=out)
                if ext_dots is not None and id(root_u) not in ext_dots:
                    ext_dots[id(root_u)] = out[1:1 + n_atoms].tolist()
            uu = float(np.dot(root_u, root_u))
            diff_sq = uu - 2.0 * float(out[0]) + self._mean_norm2
            if diff_sq >= 0.01 * (uu + self._mean_norm2):
                nrm = max(sqrt(diff_sq), 1e-12)
                inv = 1.0 / nrm
                thresh = 0.49999 * nrm
                all_scores = self._anchor_all_scores
                np.subtract(out[1 + n_atoms:], self._centered_mean_dot, out=all_scores)
                if float(all_scores.max()) < thresh:
                    for p in range(len(self.centered)):
                        if len(ext_cache) < 512:
                            ext_cache[(p, key)] = None
                    return
                bounds = self._centered_bounds
                for page in self.active_pages:
                    ckey = (page, key)
                    if ckey in ext_cache:
                        continue
                    lo, hi = bounds[page]
                    ps = all_scores[lo:hi]
                    if float(ps.max()) < thresh:
                        summary = None
                    else:
                        spans = self.pages[page][0]
                        best_token = sec_token = winner = None
                        best = second = 0.
                        for j, raw in enumerate(ps.tolist()):
                            score = raw * inv
                            if score < .50:
                                continue
                            span = spans[j]
                            if not span:
                                continue
                            run, i = span
                            if i + 1 >= len(run.tokens):
                                continue
                            token = run.tokens[i + 1]
                            if score > best:
                                if token != best_token:
                                    sec_token, second = best_token, best
                                best_token, best, winner = token, score, span
                            elif token != best_token and score > second:
                                sec_token, second = token, score
                        summary = (best_token, best, winner, sec_token, second) if best_token is not None else None
                    if len(ext_cache) < 512:
                        ext_cache[ckey] = summary
        for page in self.active_pages:
            if row is not None:
                summary = self._anchor_summary[page][row]
            else:
                ckey = (page, key)
                if ckey in ext_cache:
                    summary = ext_cache[ckey]
                else:
                    if q is None:
                        if self._work_vec is not None:
                            q = self._work_vec
                            np.subtract(root_u, self.mean, out=q)
                            q *= (1. / max(sqrt(float(np.dot(q, q))), 1e-12))
                        else:
                            q = np.asarray(root_u, np.float32) - self.mean
                            q /= max(np.sqrt(q @ q), 1e-12)
                    spans = self.pages[page][0]
                    mat = self.centered[page]
                    if self._anchor_scores is not None and len(mat) <= len(self._anchor_scores):
                        scores = self._anchor_scores[:len(mat)]
                        np.dot(mat, q, out=scores)
                    else:
                        scores = mat @ q
                    if float(scores.max()) < .50:
                        summary = None
                    else:
                        best_token = sec_token = winner = None
                        best = second = 0.
                        for j, score in enumerate(scores.tolist()):
                            if score < .50:
                                continue
                            span = spans[j]
                            if not span:
                                continue
                            run, i = span
                            if i + 1 >= len(run.tokens):
                                continue
                            token = run.tokens[i+1]
                            if score > best:
                                if token != best_token:
                                    sec_token, second = best_token, best
                                best_token, best, winner = token, score, span
                            elif token != best_token and score > second:
                                sec_token, second = token, score
                        summary = (best_token, best, winner, sec_token, second) if best_token is not None else None
                    if len(ext_cache) < 512:
                        ext_cache[ckey] = summary
            if summary is None:
                continue
            best_token, best, winner, sec_token, second = summary
            competitors.append((best_token, best))
            if sec_token is not None:
                competitors.append((sec_token, second))
            if best >= .62 and best - second >= .12:
                run, i = winner
                if self.idf(run.tokens[i]) >= 3.5:
                    overlap = int(bool(i and self.history and run.tokens[i-1] == self.history[-1]))
                    length = 1 + run.matches.get(i - 1, (overlap, 1))[0]
                    winners.append((best, length, tuple(run.tokens[i+1:i+16])))
        if winners:
            winners.sort(reverse=True)
            score, length, tail = winners[0]
            if any(t != tail[0] and score - s < .12 for t, s in competitors):
                return
            if len(winners) > 1 and min(length, winners[1][1]) >= 2:
                for s, n, t in winners:
                    emit(t[:6], "hybrid", n, .57 * s)
            else:
                emit(tail[:3], "anchor", length, .48 * score)

    def _collect(self, root, branch, record, root_u=None, recent_u=None, ext_dots=None, rows_mat=None):
        self._last_fused_root = None
        out, seen = [], set()
        n_vocab = len(self.table.pieces)
        terms = self.terminals

        def emit(tail, source, order, prior):
            if not tail:
                return
            bucket = 0 if order <= 2 else 1 if order <= 5 else 2
            group = source, bucket, self.mode
            if (group, tail) in seen:
                return
            # Only re-spelled tokens can be invalid. All runs split at terminals.
            if (source in ("slot", "byte") and
                    not any(tail == e[0] for e in exact) and
                    any(t < 0 or t >= n_vocab or t in terms for t in tail)):
                return
            seen.add((group, tail))
            if record:
                self.last.append((group, tail))
                a, n, s, trials = self.stats.setdefault(group, [0, 0, 0, 0])
                pooled = self.pooled.setdefault(group[1:], [0, 0, 0, 0])
            else:
                a, n, s, trials = self.stats.get(group, (0, 0, 0, 0))
                pooled = self.pooled.get(group[1:], (0, 0, 0, 0))
            # Leave the source out of the empirical prior. Estimate initial
            # hits and survival on subsequent exposed edges independently.
            hits, starts, continued, exposed = pooled
            p0 = (4 * prior + hits - a) / (4 + self._prior_miss + starts - n)
            p = (4 * p0 + a) / (4 + n)
            s0 = (6 * (.38, .68, .88)[bucket] + continued - s) / (
                6 + self._prior_miss + exposed - trials)
            survival = (6 * s0 + s) / (6 + trials)
            if record:
                n_tail = len(tail)
                if n_tail == 1:
                    reach = (p,)
                else:
                    v = p
                    vals = [v]
                    for _ in range(n_tail - 1):
                        v *= survival
                        vals.append(v)
                    reach = tuple(vals)
            else:
                reach = (p,)
            out.append(Candidate(tail, source, order, reach))

        prev_tok = self.history[-1] if self.history else None
        if not branch:
            if len(self.runs) == 1:
                matches = [(self.live, self.live.advance(prev_tok, root, self.live.matches))]
            else:
                matches = [(run, run.advance(prev_tok, root, run.matches))
                           for run in self._runs_order]
        else:
            matches = []
            for run in self._runs_order:
                previous, token = run.matches, prev_tok
                for j, child in enumerate(branch):
                    previous = run.advance(token, child, previous, branch[:j])
                    token = child
                matches.append((run, run.advance(token, root, previous, branch)))
        if record:
            self._matches = matches
        exact = self._exact(matches)
        for tail, order, count, total in exact:
            escape = 2. ** (1 - min(order - 1, 5))
            emit(tail, "exact", order, count / (total + escape))
        table = self.table
        f_root = table._flags[root]
        self._lexical(root, exact, emit, branch, f_root)
        piece = table.pieces[root]
        if piece and not (f_root & _F_STANDALONE) and (not exact or exact[0][1] <= (3 if branch else 2)):
            if branch:
                piece = b"".join(table.pieces[t] for t in branch) + piece
                emit(self._byte_tail(piece), "byte", 3, .49)
            else:
                emit(self._byte_tail(piece, table.lower[root], bool(f_root & _F_NEWLINE)), "byte", 3, .49)
        if self.pages and root_u is not None:
            need_anc = not exact or exact[0][1] < 5
            if self.refresh_due():
                self._select_pages(root_u if recent_u is None else recent_u,
                                   ext_dots=ext_dots,
                                   root=root if need_anc else None,
                                   root_u=root_u if need_anc else None,
                                   rows_mat=rows_mat)
            if need_anc:
                self._anchor(root, root_u, emit, ext_dots=ext_dots)
        self._last_fused_root = None
        return out

    def candidates(self, root, root_u=None, recent_u=None, *, ext_dots=None, rows_mat=None):
        root = int(root)
        if not self._valid(root):
            return []
        self.queried = None
        self.last.clear()
        out = self._collect(root, (), True, root_u, recent_u, ext_dots, rows_mat)
        self.last_candidates = out.copy()
        self.queried = root
        return out

    def query_votes(self, context_tokens) -> dict[int, float]:
        """Conditional next-token votes after (root, *path), without a commit."""
        context = tuple(map(int, context_tokens))
        if not context or not all(map(self._valid, context)):
            return {}
        if len(context) == 1 and context[0] == self.queried:
            candidates = self.last_candidates
        else:
            candidates = self._collect(context[-1], context[:-1], False)
        votes = {}
        for candidate in candidates:
            t = candidate.tail[0]
            votes[t] = max(votes.get(t, 0.), candidate.survival[0])
        remaining = 1.
        result = {}
        for t, p in sorted(votes.items(), key=itemgetter(1), reverse=True):
            result[t] = p * remaining
            remaining -= result[t]
        return result

    @staticmethod
    def _rank_edges(candidates, limit=None, *, with_parent=False):
        """Expand the prefix trie lazily in best-first mass order up to limit edges."""
        # Fast path for two candidates (disjoint or sharing a prefix):
        # exact same (-weight, first_idx) order with zero heap or fork dicts.
        if len(candidates) == 2:
            c0, c1 = candidates
            t0, t1 = c0.tail, c1.tail
            s0, s1 = c0.survival, c1.survival
            src0, src1 = c0.source, c1.source
            n0, n1 = len(t0), len(t1)
            shared = 0
            lim = n0 if n0 < n1 else n1
            while shared < lim and t0[shared] == t1[shared]:
                shared += 1
            max_edges = (n0 + n1 - shared) if limit is None else min(limit, n0 + n1 - shared)
            ranked = []
            mass = 1.
            prev_p = ()
            for d in range(shared):
                if len(ranked) >= max_edges:
                    return ranked
                p0 = s0[d] / s0[d - 1] if d else s0[0]
                p1 = s1[d] / s1[d - 1] if d else s1[0]
                if p1 > p0:
                    mass *= p1
                    src = src1
                else:
                    mass *= p0
                    src = src0
                cur_p = t0[:d + 1]
                ranked.append((prev_p, t0[d], cur_p, mass, src) if with_parent else (cur_p, mass, src))
                prev_p = cur_p
            if len(ranked) >= max_edges:
                return ranked
            i0 = i1 = shared
            p0_prev = prev_p
            p1_prev = prev_p
            if i0 < n0 and i1 < n1:
                p0 = s0[i0] / s0[i0 - 1] if i0 else s0[0]
                p1 = s1[i1] / s1[i1 - 1] if i1 else s1[0]
                if p0 >= p1:
                    w0_scale = mass / (s0[i0 - 1] if i0 else 1.)
                    w1_scale = (mass * (1. - p0)) / (s1[i1 - 1] if i1 else 1.)
                else:
                    w0_scale = (mass * (1. - p1)) / (s0[i0 - 1] if i0 else 1.)
                    w1_scale = mass / (s1[i1 - 1] if i1 else 1.)
                while len(ranked) < max_edges:
                    if i0 < n0 and i1 < n1:
                        w0 = s0[i0] * w0_scale
                        w1 = s1[i1] * w1_scale
                        if w0 >= w1:
                            tok = t0[i0]
                            i0 += 1
                            cur = t0[:i0]
                            ranked.append((p0_prev, tok, cur, w0, src0) if with_parent else (cur, w0, src0))
                            p0_prev = cur
                        else:
                            tok = t1[i1]
                            i1 += 1
                            cur = t1[:i1]
                            ranked.append((p1_prev, tok, cur, w1, src1) if with_parent else (cur, w1, src1))
                            p1_prev = cur
                    elif i0 < n0:
                        w0 = s0[i0] * w0_scale
                        tok = t0[i0]
                        i0 += 1
                        cur = t0[:i0]
                        ranked.append((p0_prev, tok, cur, w0, src0) if with_parent else (cur, w0, src0))
                        p0_prev = cur
                    else:
                        w1 = s1[i1] * w1_scale
                        tok = t1[i1]
                        i1 += 1
                        cur = t1[:i1]
                        ranked.append((p1_prev, tok, cur, w1, src1) if with_parent else (cur, w1, src1))
                        p1_prev = cur
            elif i0 < n0:
                w0_scale = mass / (s0[i0 - 1] if i0 else 1.)
                while len(ranked) < max_edges and i0 < n0:
                    w0 = s0[i0] * w0_scale
                    tok = t0[i0]
                    i0 += 1
                    cur = t0[:i0]
                    ranked.append((p0_prev, tok, cur, w0, src0) if with_parent else (cur, w0, src0))
                    p0_prev = cur
            else:
                w1_scale = mass / (s1[i1 - 1] if i1 else 1.)
                while len(ranked) < max_edges and i1 < n1:
                    w1 = s1[i1] * w1_scale
                    tok = t1[i1]
                    i1 += 1
                    cur = t1[:i1]
                    ranked.append((p1_prev, tok, cur, w1, src1) if with_parent else (cur, w1, src1))
                    p1_prev = cur
            return ranked
        ranked = []
        pq = []
        seq = 0

        def push_group(path, mass, group):
            nonlocal seq
            depth = len(path)
            if len(group) == 1:
                first_idx, candidate = group[0]
                if depth < len(candidate.tail):
                    reach = candidate.survival
                    p = reach[depth] / reach[depth - 1] if depth else reach[0]
                    w = mass * p
                    seq += 1
                    tok = candidate.tail[depth]
                    heappush(pq, (-w, first_idx, seq, path, tok, path + (tok,),
                                  w, candidate.source, candidate))
                return
            if len(group) == 2 and group[0][1].tail == group[1][1].tail:
                a, b = group[0][1], group[1][1]
                if depth < len(a.tail):
                    pa = a.survival[depth] / a.survival[depth - 1] if depth else a.survival[0]
                    pb = b.survival[depth] / b.survival[depth - 1] if depth else b.survival[0]
                    w = mass * (pb if pb > pa else pa)
                    seq += 1
                    tok = a.tail[depth]
                    heappush(pq, (-w, group[0][0], seq, path, tok, path + (tok,),
                                  w, b.source if pb > pa else a.source, group))
                return
            fork = {}
            for entry in group:
                candidate = entry[1]
                token = candidate.tail[depth]
                reach = candidate.survival
                p = reach[depth] / reach[depth - 1] if depth else reach[0]
                row = fork.get(token)
                if row is None:
                    fork[token] = row = [p, candidate.source, [], entry[0]]
                elif p > row[0]:
                    row[0], row[1] = p, candidate.source
                if depth + 1 < len(candidate.tail):
                    row[2].append(entry)
            children = fork.items()
            if len(fork) > 1:
                children = sorted(children, key=lambda edge: -edge[1][0])
            for token, (p, source, rest, first_idx) in children:
                weight = mass * p
                mass -= weight
                seq += 1
                if len(rest) == 1:
                    rest = rest[0][1]
                heappush(pq, (-weight, first_idx, seq, path, token, path + (token,), weight, source, rest))

        push_group((), 1., list(enumerate(candidates)))
        while pq:
            _, first_idx, _, parent, tok, branch, weight, source, rest = heappop(pq)
            ranked.append((parent, tok, branch, weight, source) if with_parent else (branch, weight, source))
            if limit is not None and len(ranked) >= limit:
                break
            if rest:
                if type(rest) is Candidate:
                    depth = len(branch)
                    if depth < len(rest.tail):
                        reach = rest.survival
                        w = weight * (reach[depth] / reach[depth - 1])
                        seq += 1
                        ntok = rest.tail[depth]
                        heappush(pq, (-w, first_idx, seq, branch, ntok, branch + (ntok,),
                                      w, rest.source, rest))
                else:
                    push_group(branch, weight, rest)
        return ranked

    @staticmethod
    def _rank_edges_indexed(candidates, limit):
        """Zero-tuple variant of _rank_edges returning (parent_idx, tok, weight, src)."""
        if limit <= 0:
            return []
        if len(candidates) == 2:
            c0, c1 = candidates
            t0, t1 = c0.tail, c1.tail
            s0, s1 = c0.survival, c1.survival
            src0, src1 = c0.source, c1.source
            n0, n1 = len(t0), len(t1)
            shared = 0
            lim = n0 if n0 < n1 else n1
            while shared < lim and t0[shared] == t1[shared]:
                shared += 1
            max_edges = min(limit, n0 + n1 - shared)
            ranked = []
            mass = 1.
            prev_idx = 0
            for d in range(shared):
                if len(ranked) >= max_edges:
                    return ranked
                p0 = s0[d] / s0[d - 1] if d else s0[0]
                p1 = s1[d] / s1[d - 1] if d else s1[0]
                if p1 > p0:
                    mass *= p1
                    src = src1
                else:
                    mass *= p0
                    src = src0
                ranked.append((prev_idx, t0[d], mass, src))
                prev_idx = len(ranked)
            if len(ranked) >= max_edges:
                return ranked
            i0 = i1 = shared
            p0_idx = p1_idx = prev_idx
            if i0 < n0 and i1 < n1:
                p0 = s0[i0] / s0[i0 - 1] if i0 else s0[0]
                p1 = s1[i1] / s1[i1 - 1] if i1 else s1[0]
                if p0 >= p1:
                    w0_scale = mass / (s0[i0 - 1] if i0 else 1.)
                    w1_scale = (mass * (1. - p0)) / (s1[i1 - 1] if i1 else 1.)
                else:
                    w0_scale = (mass * (1. - p1)) / (s0[i0 - 1] if i0 else 1.)
                    w1_scale = mass / (s1[i1 - 1] if i1 else 1.)
                while len(ranked) < max_edges:
                    if i0 < n0 and i1 < n1:
                        w0 = s0[i0] * w0_scale
                        w1 = s1[i1] * w1_scale
                        if w0 >= w1:
                            ranked.append((p0_idx, t0[i0], w0, src0))
                            p0_idx = len(ranked)
                            i0 += 1
                        else:
                            ranked.append((p1_idx, t1[i1], w1, src1))
                            p1_idx = len(ranked)
                            i1 += 1
                    elif i0 < n0:
                        ranked.append((p0_idx, t0[i0], s0[i0] * w0_scale, src0))
                        p0_idx = len(ranked)
                        i0 += 1
                    else:
                        ranked.append((p1_idx, t1[i1], s1[i1] * w1_scale, src1))
                        p1_idx = len(ranked)
                        i1 += 1
            elif i0 < n0:
                w0_scale = mass / (s0[i0 - 1] if i0 else 1.)
                while len(ranked) < max_edges and i0 < n0:
                    ranked.append((p0_idx, t0[i0], s0[i0] * w0_scale, src0))
                    p0_idx = len(ranked)
                    i0 += 1
            else:
                w1_scale = mass / (s1[i1 - 1] if i1 else 1.)
                while len(ranked) < max_edges and i1 < n1:
                    ranked.append((p1_idx, t1[i1], s1[i1] * w1_scale, src1))
                    p1_idx = len(ranked)
                    i1 += 1
            return ranked
        ranked = []
        pq = []
        seq = 0

        def push_group(parent_idx, depth, mass, group):
            nonlocal seq
            if len(group) == 1:
                first_idx, candidate = group[0]
                if depth < len(candidate.tail):
                    reach = candidate.survival
                    p = reach[depth] / reach[depth - 1] if depth else reach[0]
                    w = mass * p
                    seq += 1
                    heappush(pq, (-w, first_idx, seq, parent_idx, depth + 1,
                                  candidate.tail[depth], w, candidate.source, candidate))
                return
            if len(group) == 2 and group[0][1].tail == group[1][1].tail:
                a, b = group[0][1], group[1][1]
                if depth < len(a.tail):
                    pa = a.survival[depth] / a.survival[depth - 1] if depth else a.survival[0]
                    pb = b.survival[depth] / b.survival[depth - 1] if depth else b.survival[0]
                    w = mass * (pb if pb > pa else pa)
                    seq += 1
                    heappush(pq, (-w, group[0][0], seq, parent_idx, depth + 1,
                                  a.tail[depth], w, b.source if pb > pa else a.source, group))
                return
            fork = {}
            for entry in group:
                candidate = entry[1]
                token = candidate.tail[depth]
                reach = candidate.survival
                p = reach[depth] / reach[depth - 1] if depth else reach[0]
                row = fork.get(token)
                if row is None:
                    fork[token] = row = [p, candidate.source, [], entry[0]]
                elif p > row[0]:
                    row[0], row[1] = p, candidate.source
                if depth + 1 < len(candidate.tail):
                    row[2].append(entry)
            children = fork.items()
            if len(fork) > 1:
                children = sorted(children, key=lambda edge: -edge[1][0])
            for token, (p, source, rest, first_idx) in children:
                weight = mass * p
                mass -= weight
                seq += 1
                if len(rest) == 1:
                    rest = rest[0][1]
                heappush(pq, (-weight, first_idx, seq, parent_idx, depth + 1,
                              token, weight, source, rest))

        push_group(0, 0, 1., list(enumerate(candidates)))
        while pq:
            _, first_idx, _, p_idx, depth, tok, weight, source, rest = heappop(pq)
            ranked.append((p_idx, tok, weight, source))
            node_idx = len(ranked)
            if node_idx >= limit:
                break
            if rest:
                if type(rest) is Candidate:
                    if depth < len(rest.tail):
                        reach = rest.survival
                        w = weight * (reach[depth] / reach[depth - 1])
                        seq += 1
                        heappush(pq, (-w, first_idx, seq, node_idx, depth + 1,
                                      rest.tail[depth], w, rest.source, rest))
                else:
                    push_group(node_idx, depth, weight, rest)
        return ranked

    @staticmethod
    def rank(candidates):
        """Prefix-closed paths in descending order of calibrated reach."""
        edges = Tier0Speculator._rank_edges(tuple(candidates))
        return {path: mass for path, mass, _ in edges}

    def populate_laws(self, tree: CandidateTree) -> CandidateTree:
        """Attach exact Dirac OfferLaws to a lazily constructed R1 tree."""
        if tree.laws or len(tree.tokens) <= 1:
            return tree
        laws = tree.laws
        tokens, parents = tree.tokens, tree.parents
        dirac = self._dirac
        dlist_get = self._dirac_list.get
        paths = [()]
        shared = set()
        for i in range(1, len(tokens)):
            p_path = paths[parents[i]]
            tok = tokens[i]
            paths.append(p_path + (tok,))
            lst = laws.get(p_path)
            if lst is None:
                single = dlist_get(tok)
                if single is None:
                    dirac(tok)
                    single = self._dirac_list[tok]
                laws[p_path] = single
                shared.add(p_path)
            elif p_path in shared:
                laws[p_path] = [*lst, dirac(tok)]
                shared.discard(p_path)
            else:
                lst.append(dirac(tok))
        return tree

    def propose_plans(self, root, widths, *, root_u=None, recent_u=None,
                      ext_dots=None, rows_mat=None, include_laws=True) -> dict[int, CandidateTree]:
        """Build connected width prefixes of a single ranked copy frontier."""
        widths = tuple(widths)
        if not widths:
            return {}
        root = int(root)
        candidates = (self.candidates(root, root_u, recent_u)
                      if ext_dots is None and rows_mat is None
                      else self.candidates(root, root_u, recent_u,
                                           ext_dots=ext_dots, rows_mat=rows_mat))
        if not candidates:
            return {1: CandidateTree((root,), (-1,), {}, 1, "R4", 1., ("root",))} if 1 in widths else {}
        if len(candidates) == 1:
            return self._chain(root, widths, candidates[0], include_laws=include_laws)
        if len(candidates) == 2 and candidates[0].tail == candidates[1].tail:
            first, second = candidates
            initial = first if first.survival[0] >= second.survival[0] else second
            # Calibration uses a constant conditional survival after the
            # first edge. The winning source can switch at that edge.
            if len(first.tail) == 1:
                return self._chain(root, widths, initial, include_laws=include_laws)
            later = (second if second.survival[1] / second.survival[0] >
                     first.survival[1] / first.survival[0] else first)
            if later is initial:
                return self._chain(root, widths, initial, include_laws=include_laws)
            ratio = initial.survival[0] / later.survival[0]
            reach = (initial.survival[0], *(p * ratio for p in later.survival[1:]))
            merged = Candidate(first.tail, later.source, initial.order, reach)
            return self._chain(root, widths, merged, initial.source, include_laws=include_laws)
        # A shorter proposal (often hapax or byte) can be wholly
        # subsumed. Both sources still receive passive observations.
        longest = max(candidates, key=lambda c: len(c.tail))
        reach = longest.survival
        for c in candidates:
            if c is longest:
                continue
            if c.tail != longest.tail[:len(c.tail)] or c.survival[0] > reach[0]:
                break
            if len(c.tail) > 1 and c.survival[1] * reach[0] > reach[1] * c.survival[0]:
                break
        else:
            return self._chain(root, widths, longest, include_laws=include_laws)
        max_w = max(widths)
        if not include_laws:
            ranked = self._rank_edges_indexed(candidates, max_w - 1 if max_w > 1 else 0)
            n_ranked = len(ranked)
            eligible = [w for w, minimum in ((1, 0), (4, 1), (8, 4), (12, 8), (16, 12))
                        if w in widths and n_ranked >= minimum]
            if not eligible:
                return {}
            tokens = [root]
            parents = [-1]
            tags = ["root"]
            for p_idx, tok, _, src in ranked:
                tokens.append(tok)
                parents.append(p_idx)
                tags.append(src)
            tok_t, par_t, tag_t = tuple(tokens), tuple(parents), tuple(tags)
            plans = {}
            forecast = 1.
            built = 0
            for width in eligible:
                stop = width - 1 if width - 1 < n_ranked else n_ranked
                while built < stop:
                    forecast += ranked[built][2]
                    built += 1
                plans[width] = CandidateTree(
                    tok_t[:width], par_t[:width], {},
                    width, "R4" if width == 1 else "R1", forecast, tag_t[:width])
            return plans
        ranked = self._rank_edges(candidates, limit=max_w - 1 if max_w > 1 else 0, with_parent=True)
        n_ranked = len(ranked)
        eligible = [w for w, minimum in ((1, 0), (4, 1), (8, 4), (12, 8), (16, 12))
                    if w in widths and n_ranked >= minimum]
        if not eligible:
            return {}
        last_w = eligible[-1]
        plans = {}
        tokens, parents, tags = [root], [-1], ["root"]
        rows, laws, shared = {(): 0}, {}, set()
        edges = iter(ranked)
        dirac = self._dirac
        dlist_get = self._dirac_list.get
        forecast = 1.
        for width in eligible:
            while len(tokens) < width:
                edge = next(edges, None)
                if edge is None:
                    break
                parent, token, path, reach, source = edge
                rows[path] = len(tokens)
                tokens.append(token)
                parents.append(rows[parent])
                forecast += reach
                lst = laws.get(parent)
                if lst is None:
                    single = dlist_get(token)
                    if single is None:
                        dirac(token)
                        single = self._dirac_list[token]
                    laws[parent] = single
                    shared.add(parent)
                elif parent in shared:
                    laws[parent] = [*lst, dirac(token)]
                    shared.discard(parent)
                else:
                    lst.append(dirac(token))
                tags.append(source)
            if width != last_w:
                shared.update(laws)
            plans[width] = CandidateTree(
                tuple(tokens), tuple(parents), laws if width == last_w else laws.copy(),
                width, "R4" if width == 1 else "R1", forecast, tuple(tags))
        return plans

    def _dirac(self, token):
        # Different branches and successive rounds often offer the same
        # vocabulary token. Expose read-only views of compact episode-owned
        # storage (2 KB chunks, zero mmap page faults) so clearing one round
        # cannot invalidate the other offers.
        law = self._laws.get(token)
        if law is None:
            slot = self._law_count
            if slot == len(self._law_ids):
                self._law_ids = np.zeros(256, dtype=np.intp)
                self._id_view = np.frombuffer(memoryview(self._law_ids).toreadonly(), dtype=np.intp)
                self._law_chunks.append(self._law_ids)
                slot = 0
            self._law_ids[slot] = token
            self._law_count = slot + 1
            ids = self._id_view[slot:slot+1]
            law = self._laws[token] = OfferLaw(ids, _POINT_MASS, "dirac")
            self._dirac_list[token] = [law]
        return law

    def _chain(self, root, widths, candidate, first_source=None, *, include_laws=True):
        """A single continuation already has monotone reach and prefix order."""
        tail = candidate.tail
        n_tail = len(tail)
        eligible = [w for w, minimum in ((1, 0), (4, 1), (8, 4), (12, 8), (16, 12))
                    if n_tail >= minimum and w in widths]
        if not eligible:
            return {}
        last_w = eligible[-1]
        plans = {}
        tokens = (root,) + tail
        parents = _LINEAR_PARENTS[:n_tail + 1]
        src = candidate.source
        if first_source is None or first_source == src:
            tags = _CHAIN_TAGS.get(src)
            tags = tags[:n_tail + 1] if tags is not None else ("root",) + (src,) * n_tail
        else:
            tags = ("root", first_source) + (src,) * (n_tail - 1)
        surv = candidate.survival
        forecast = 1.
        built = 0
        if not include_laws:
            for width in eligible:
                stop = width - 1 if width - 1 < n_tail else n_tail
                while built < stop:
                    forecast += surv[built]
                    built += 1
                plans[width] = CandidateTree(
                    tokens[:width], parents[:width], {},
                    width, "R4" if width == 1 else "R1", forecast, tags[:width])
            return plans
        laws = {}
        dirac = self._dirac
        dlist_get = self._dirac_list.get
        for width in eligible:
            stop = width - 1 if width - 1 < n_tail else n_tail
            while built < stop:
                tok = tail[built]
                single = dlist_get(tok)
                if single is None:
                    dirac(tok)
                    single = self._dirac_list[tok]
                laws[tail[:built]] = single
                forecast += surv[built]
                built += 1
            plans[width] = CandidateTree(
                tokens[:width], parents[:width], laws if width == last_w else laws.copy(),
                width, "R4" if width == 1 else "R1", forecast, tags[:width])
        return plans
