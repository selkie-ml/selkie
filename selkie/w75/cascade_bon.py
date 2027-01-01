"""Dense, episode-local GQA cascade with a single read-only prefix and deterministic sampling."""

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
import struct

import numpy as np

from selkie.rl_contracts import (
    ContractValidationError, FLAG_DETERMINISTIC, FLAG_DFA_ACTIVE, FLAG_EOS,
    RolloutTokenRecord, canonical_json, digest_json,
)


def _check_int(value, name, *, allow_zero=True, upper=2**64):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ContractValidationError(f"{name} must be an integer, not bool/float")
    val = int(value)
    lo = 0 if allow_zero else 1
    if not lo <= val < upper:
        raise ContractValidationError(f"{name} out of range")
    return val


@dataclass(frozen=True)
class DeterministicDFA:
    """Immutable, digest-bound finite automaton for grammar-constrained passive rollouts."""

    initial_state: int
    transitions: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        init = _check_int(self.initial_state, "initial_state", upper=2**32)
        object.__setattr__(self, "initial_state", init)
        if not isinstance(self.transitions, tuple) or not self.transitions:
            raise ContractValidationError("DFA requires non-empty transitions")
        seen = set()
        normalized = []
        for entry in self.transitions:
            if not isinstance(entry, tuple) or len(entry) != 3:
                raise ContractValidationError("DFA transition must be (state, token_id, next_state)")
            s0 = _check_int(entry[0], "dfa_state", upper=2**32)
            tok = _check_int(entry[1], "dfa_token", upper=2**32)
            s1 = _check_int(entry[2], "dfa_next_state", upper=2**32)
            if (s0, tok) in seen:
                raise ContractValidationError("nondeterministic duplicate DFA transition")
            seen.add((s0, tok))
            normalized.append((s0, tok, s1))
        normalized.sort()
        object.__setattr__(self, "transitions", tuple(normalized))

    def to_dict(self):
        return {
            "initial_state": self.initial_state,
            "transitions": [list(t) for t in self.transitions],
        }

    @classmethod
    def from_dict(cls, data):
        if type(data) is not dict or set(data.keys()) != {"initial_state", "transitions"}:
            raise ContractValidationError("invalid DFA object")
        trans = data["transitions"]
        if type(trans) is not list:
            raise ContractValidationError("invalid DFA transitions")
        return cls(data["initial_state"], tuple(tuple(t) for t in trans))

    def canonical_digest(self) -> str:
        return digest_json(self.to_dict())

    def legal_tokens(self, state: int) -> tuple[int, ...]:
        s = _check_int(state, "state", upper=2**32)
        legal = tuple(tok for s0, tok, _ in self.transitions if s0 == s)
        if not legal:
            raise ContractValidationError(f"empty DFA legal support at state {s}")
        return legal

    def step(self, state: int, token_id: int) -> int:
        s = _check_int(state, "state", upper=2**32)
        tok = _check_int(token_id, "token_id", upper=2**32)
        for s0, t, s1 in self.transitions:
            if s0 == s and t == tok:
                return s1
        raise ContractValidationError(f"illegal DFA transition ({s}, {tok})")


@dataclass(frozen=True)
class Sample:
    token_id: int
    lp_raw: float
    lp_temp: float
    lp_dfa_legal: float
    lp_behavior: float
    flags: int
    dfa_state_before: int
    dfa_state_after: int
    support: tuple[int, ...]

    @property
    def support_hash(self):
        return digest_json(self.support)

    def record(self, seq_id, branch_id, position, step, support_index, eos=False):
        return RolloutTokenRecord(seq_id, branch_id, position, self.token_id,
                                  self.flags | (FLAG_EOS if eos else 0), step,
                                  self.lp_raw, self.lp_temp, self.lp_dfa_legal, self.lp_behavior,
                                  self.dfa_state_before, self.dfa_state_after, support_index, step)


def _uniform(seed, branch_id, counter):
    s = _check_int(seed, "seed", upper=2**64)
    b = _check_int(branch_id, "branch_id", upper=2**32)
    c = _check_int(counter, "rng_counter", upper=2**64)
    key = struct.pack("<QIQ", s, b, c)
    # The high 53 bits are exactly representable and cannot round up to one.
    return (int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 11) * 2.**-53


def _f32_logp_or_raise(value: float) -> float:
    if not math.isfinite(value) or value > 0.0:
        raise ContractValidationError("nonfinite or positive log probability")
    f32 = float(np.float32(value))
    if not math.isfinite(f32):
        raise ContractValidationError("log probability overflows FP32")
    # Preserve exact +0.0 for deterministic / zero log-prob (never emit -0.0).
    return 0.0 if f32 == 0.0 else f32


def _stable_logp(raw_f64: np.ndarray, token: int, ids, temperature: float) -> float:
    """Subtract max BEFORE dividing by temperature so tiny T cannot yield inf - inf = NaN."""
    block = raw_f64 if ids is None else raw_f64[np.asarray(ids, dtype=np.intp)]
    peak = float(block.max())
    t = float(temperature)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        shifted = (block - peak) / t
        token_shifted = (float(raw_f64[token]) - peak) / t
        weights = np.exp(shifted)
        lse = math.log(float(weights.sum(dtype=np.float64)))
        logp = token_shifted - lse
    return _f32_logp_or_raise(logp)


def score_action_on_support(logits, temperature, token, legal, support, flags, before, after):
    """Evaluate a given action on a fixed support, even for perturbed replay weights."""
    raw = np.asarray(logits, dtype=np.float64)
    t = temperature if temperature > 0.0 else 1.0
    lp_raw = _stable_logp(raw, token, None, 1.0)
    lp_temp = _stable_logp(raw, token, None, t)
    lp_dfa_legal = _stable_logp(raw, token, legal, t)
    lp_behavior = 0.0 if (flags & FLAG_DETERMINISTIC) else _stable_logp(raw, token, support, t)
    return Sample(token, lp_raw, lp_temp, lp_dfa_legal, lp_behavior,
                  flags, before, after, support)


def sample_logits_exact(logits_f32, *, temperature, top_k, top_p, seed, branch_id,
                        rng_counter, legal_token_ids=None, dfa_state_before=0, dfa_transition=None):
    """Draw from unpadded logits. Greedy draws retain unit-temperature diagnostics."""
    z = np.asarray(logits_f32, dtype=np.float32)
    if z.ndim != 1 or not z.size or not np.isfinite(z).all():
        raise ContractValidationError("expected finite vocabulary logits")
    if isinstance(temperature, (bool, np.bool_)) or not isinstance(temperature, (int, float, np.floating)):
        raise ContractValidationError("invalid temperature")
    temp = float(temperature)
    if isinstance(top_p, (bool, np.bool_)) or not isinstance(top_p, (int, float, np.floating)):
        raise ContractValidationError("invalid top_p")
    top_p_f = float(top_p)
    top_k_i = _check_int(top_k, "top_k", upper=2**32)
    dfa_before = _check_int(dfa_state_before, "dfa_state_before", upper=2**32)
    if not math.isfinite(temp) or temp < 0.0 or not (0.0 < top_p_f <= 1.0):
        raise ContractValidationError("invalid sampling parameters")
    flags = 0
    legal = None
    if legal_token_ids is not None:
        normalized = []
        for item in legal_token_ids:
            tid = _check_int(item, "legal_token_id", upper=len(z))
            normalized.append(tid)
        legal = tuple(sorted(set(normalized)))
        if not legal:
            raise ContractValidationError("invalid or empty legal support")
        flags |= FLAG_DFA_ACTIVE
    ids = np.arange(len(z), dtype=np.intp) if legal is None else np.array(legal, dtype=np.intp)
    ids = ids[np.argsort(-z[ids], kind="stable")]
    ids = ids[:1 if temp == 0.0 else top_k_i or len(ids)]
    raw_sel = z[ids].astype(np.float64)
    t = temp if temp > 0.0 else 1.0
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        shifted = (raw_sel - raw_sel[0]) / t
        cdf = np.cumsum(np.exp(shifted), dtype=np.float64)
    if top_p_f < 1.0:
        end = int(np.searchsorted(cdf, top_p_f * cdf[-1], side="left")) + 1
        ids, cdf = ids[:end], cdf[:end]
    if len(ids) == 1:
        flags |= FLAG_DETERMINISTIC
    draw = _uniform(seed, branch_id, rng_counter)
    idx = int(np.searchsorted(cdf / cdf[-1], draw, side="right"))
    idx = min(idx, len(ids) - 1)
    token = int(ids[idx])
    after = dfa_before if dfa_transition is None else _check_int(dfa_transition(dfa_before, token),
                                                                 "dfa_state_after", upper=2**32)
    return score_action_on_support(z, temp, token, legal, tuple(int(i) for i in ids),
                                   flags, dfa_before, after)


def _queries(q, kv_heads):
    q = np.asarray(q, np.float32)
    if not kv_heads or q.shape[-2] % kv_heads or not np.isfinite(q).all():
        raise ValueError("invalid GQA queries")
    return q.reshape(*q.shape[:-2], kv_heads, q.shape[-2] // kv_heads, q.shape[-1])


def full_sequence_attention_fp64(q, k_full, v_full):
    """Independent FP64 unsplit attention oracle for [..., H, D] queries and [..., KV, T, D] KV."""
    keys, values = np.asarray(k_full, np.float64), np.asarray(v_full, np.float64)
    grouped = _queries(q, keys.shape[-3]).astype(np.float64)
    if not np.isfinite(keys).all() or not np.isfinite(values).all():
        raise ValueError("nonfinite visible KV")
    with np.errstate(over="ignore", invalid="ignore"):
        scores = (grouped @ keys.swapaxes(-1, -2)) * (1.0 / math.sqrt(grouped.shape[-1]))
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite attention scores")
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        total = weights.sum(axis=-1, keepdims=True)
        out = weights @ values
        if not (np.isfinite(total).all() and np.all(total > 0.0) and np.isfinite(out).all()):
            raise ValueError("nonfinite attention normalization")
        result = (out / total).reshape(np.shape(q))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite attention output")
    return result


def full_sequence_attention_fp32(q, k_full, v_full):
    """Unsplit FP32-score reference with exact FP64 softmax accumulation and single FP32 cast."""
    keys, values = np.asarray(k_full, np.float32), np.asarray(v_full, np.float32)
    grouped = _queries(q, keys.shape[-3])
    if not np.isfinite(keys).all() or not np.isfinite(values).all():
        raise ValueError("nonfinite visible KV")
    scale = np.float32(1.0 / math.sqrt(grouped.shape[-1]))
    with np.errstate(over="ignore", invalid="ignore"):
        scores = (grouped @ keys.swapaxes(-1, -2)) * scale
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite attention scores")
        s64 = scores.astype(np.float64)
        weights = np.exp(s64 - s64.max(axis=-1, keepdims=True))
        total = weights.sum(axis=-1, keepdims=True)
        out = weights @ values.astype(np.float64)
        if not (np.isfinite(total).all() and np.all(total > 0.0) and np.isfinite(out).all()):
            raise ValueError("nonfinite attention normalization")
        result = (out / total).astype(np.float32).reshape(np.shape(q))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite attention output")
    return result


def cascade_attention_fp32(q, k_prefix, v_prefix, k_suffix, v_suffix, *, page_size=128):
    """Merge unnormalized page-128 partials in physical prefix then suffix order.

    Scores are computed in FP32 per 128-token page; online-softmax state (m, l, o)
    accumulates in FP64 with a single final FP32 cast so cascade matches both the
    unsplit FP32-score reference and the independent FP64 oracle strictly below 1e-6.
    """
    if page_size != 128:
        raise ValueError("v1 requires 128-token pages")
    heads = k_prefix.shape[-3]
    grouped = _queries(q, heads)
    scale = np.float32(1.0 / math.sqrt(grouped.shape[-1]))
    m = None
    for keys, values in ((k_prefix, v_prefix), (k_suffix, v_suffix)):
        if (keys.shape != values.shape or keys.shape[-3] != heads
                or keys.shape[-1] != grouped.shape[-1]):
            raise ValueError("invalid KV shape")
        for start in range(0, keys.shape[-2], page_size):
            k = np.asarray(keys[..., start:start+page_size, :], np.float32)
            v = np.asarray(values[..., start:start+page_size, :], np.float32)
            if not np.isfinite(k).all() or not np.isfinite(v).all():
                raise ValueError("nonfinite visible KV")
            with np.errstate(over="ignore", invalid="ignore"):
                scores = (grouped @ k.swapaxes(-1, -2)) * scale
                if not np.isfinite(scores).all():
                    raise ValueError("nonfinite attention scores")
                s64 = scores.astype(np.float64)
                peak = s64.max(axis=-1, keepdims=True)
                weights = np.exp(s64 - peak)
                mass = weights.sum(axis=-1, keepdims=True)
                weighted = weights @ v.astype(np.float64)
                if not (np.isfinite(mass).all() and np.isfinite(weighted).all()):
                    raise ValueError("nonfinite attention page accumulation")
                if m is None:
                    m, total, out = peak, mass, weighted
                    continue
                merged = np.maximum(m, peak)
                a, b = np.exp(m - merged), np.exp(peak - merged)
                total = a * total + b * mass
                out = a * out + b * weighted
                m = merged
                if not (np.isfinite(total).all() and np.isfinite(out).all()):
                    raise ValueError("nonfinite attention merge")
    if m is None:
        raise ValueError("empty attention window")
    if not np.all(total > 0.0):
        raise ValueError("nonpositive attention normalizer")
    result = (out / total).astype(np.float32).reshape(np.shape(q))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite attention output")
    return result


def _readonly_snapshot(arr: np.ndarray) -> np.ndarray:
    """Return a truly immutable ndarray backed directly by Python bytes (no writable .base escape)."""
    buf = arr.tobytes(order="C")
    return np.ndarray(arr.shape, dtype=arr.dtype, buffer=buf)


class PrefixSlab:
    """Immutable handle to episode-owned shared prefix KV and first-token logits.

    Owning storage stays private inside CascadeBestOfNSession; every exposed array
    is backed by immutable Python bytes so callers cannot re-enable writes via .base.
    """

    __slots__ = (
        "_kv_shape", "_logits_shape", "_read_k", "_read_v", "_read_logits",
        "episode_id", "snapshot_digest", "generation", "_read_leases", "_wiped",
    )

    def __init__(self, *, kv_shape, logits_shape, read_k, read_v, read_logits,
                 episode_id: int, snapshot_digest: str, generation: int):
        if len(kv_shape) != 4:
            raise ValueError("invalid prefix geometry")
        self._kv_shape = kv_shape
        self._logits_shape = logits_shape
        self._read_k = read_k
        self._read_v = read_v
        self._read_logits = read_logits
        self.episode_id = episode_id
        self.snapshot_digest = snapshot_digest
        self.generation = generation
        self._read_leases = 0
        self._wiped = False

    @property
    def k_prefix(self) -> np.ndarray:
        return self._read_k()

    @property
    def v_prefix(self) -> np.ndarray:
        return self._read_v()

    @property
    def first_token_logits(self) -> np.ndarray:
        return self._read_logits()

    @property
    def read_leases(self) -> int:
        return self._read_leases

    @property
    def wiped(self) -> bool:
        return self._wiped

    @property
    def prefix_len(self) -> int:
        return self._kv_shape[2]

    @property
    def kv_bytes(self) -> int:
        return 2 * math.prod(self._kv_shape) * 4


class BranchState:
    """Isolated branch state with non-reassignable private storage bindings."""

    __slots__ = (
        "branch_id", "parent_id", "generation", "_prefix", "seed",
        "_k_suffix", "_v_suffix", "_logits", "abs_pos", "committed_len",
        "rng_counter", "stopped", "tokens", "cumulative_logprob",
        "reward_score", "token_records",
    )

    def __init__(self, branch_id, parent_id, generation, prefix, seed,
                 k_suffix, v_suffix, logits, abs_pos):
        self.branch_id = branch_id
        self.parent_id = parent_id
        self.generation = generation
        self._prefix = prefix
        self.seed = seed
        self._k_suffix = k_suffix
        self._v_suffix = v_suffix
        self._logits = logits
        self.abs_pos = abs_pos
        self.committed_len = 0
        self.rng_counter = 0
        self.stopped = False
        self.tokens = []
        self.cumulative_logprob = 0.0
        self.reward_score = None
        self.token_records = []

    @property
    def prefix(self) -> PrefixSlab:
        return self._prefix

    @property
    def k_suffix(self) -> np.ndarray:
        return self._k_suffix

    @property
    def v_suffix(self) -> np.ndarray:
        return self._v_suffix

    @property
    def logits(self) -> np.ndarray:
        return self._logits


@dataclass
class CascadeReceipt:
    prefix_kv_bytes: int = 0
    saved_prefix_bytes: int = 0
    wiped_bytes: int = 0
    wipe_verified: bool = False
    quarantined: bool = False


def _rms(x):
    return x / np.sqrt(np.mean(x * x) + np.float32(1e-5))


def _rope(x, cosine, sine):
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a * cosine - b * sine, a * sine + b * cosine), axis=-1)


class CascadeBestOfNSession:
    """Single-use CPU transformer. All KV and persistent logits belong to the episode."""

    def __init__(self, *, layers=2, n_heads=4, kv_heads=2, head_dim=16, vocab=128,
                 max_gen_tokens=16, seed=75, episode_id=0, generation=0, eos_token_id=None,
                 wipe_hook=None):
        if (min(layers, n_heads, kv_heads, head_dim, vocab, max_gen_tokens) <= 0
                or n_heads % kv_heads or head_dim % 2):
            raise ValueError("invalid transformer geometry")
        self.layers, self.n_heads, self.kv_heads = layers, n_heads, kv_heads
        self.head_dim, self.max_gen_tokens = head_dim, max_gen_tokens
        self.episode_id, self.generation = episode_id, generation
        self.eos_token_id = eos_token_id
        self.receipt = CascadeReceipt()
        self._wipe_hook = wipe_hook
        self._buffers = []
        self._branches = []
        self._branch_storage = {}
        self._prefix = None
        self._prefix_storage = None
        self._prompt = ()
        self._closed = False
        self._closing = False
        width, kv_dim = n_heads * head_dim, kv_heads * head_dim
        rng = np.random.default_rng(seed)
        digest = hashlib.sha256(repr((layers, n_heads, kv_heads, head_dim, vocab)).encode())

        def weight(rows, cols):
            a = rng.standard_normal((rows, cols), dtype=np.float32) / math.sqrt(cols)
            digest.update(a)
            a.flags.writeable = False
            return a

        self.embedding = weight(vocab, width)
        self.blocks = tuple((weight(width + 2 * kv_dim, width), weight(width, width),
                             weight(4 * width, width), weight(width, 2 * width)) for _ in range(layers))
        self.lm_head = weight(vocab, width)
        self.snapshot_digest = digest.hexdigest()
        self.freq = np.float32(10000) ** (-np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def quarantined(self):
        return self.receipt.quarantined

    def _check_open(self):
        if self._closed or self._closing or self.receipt.quarantined:
            raise RuntimeError("closed or quarantined cascade session")

    def _allocate(self, shape):
        a = np.zeros(shape, np.float32)
        self._buffers.append(a)
        return a

    def _kv(self, length):
        shape = self.layers, self.kv_heads, length, self.head_dim
        return self._allocate(shape), self._allocate(shape)

    def _forward(self, token, pos, k, v, index, logits):
        angle = pos * self.freq
        cos, sin = np.cos(angle), np.sin(angle)
        x = self.embedding[token]
        for layer, (qkv, proj, gate_up, down) in enumerate(self.blocks):
            heads = (qkv @ _rms(x)).reshape(-1, self.head_dim)
            q = _rope(heads[:self.n_heads], cos, sin)
            k[layer, :, index] = _rope(heads[self.n_heads:-self.kv_heads], cos, sin)
            v[layer, :, index] = heads[-self.kv_heads:]
            ks, vs = k[layer, :, :index+1], v[layer, :, :index+1]
            if self._prefix_storage is None:
                kp, vp = ks[:, :0], vs[:, :0]
            else:
                kp = self._prefix_storage[0][layer]
                vp = self._prefix_storage[1][layer]
            attn = cascade_attention_fp32(q, kp, vp, ks, vs)
            x = x + proj @ attn.ravel()
            gate, up = np.split(gate_up @ _rms(x), 2)
            x = x + down @ ((gate / (1 + np.exp(-gate))) * up)
        np.matmul(self.lm_head, _rms(x), out=logits)

    def prefill(self, prompt_ids):
        self._check_open()
        prompt = tuple(_check_int(i, "prompt_token", upper=len(self.embedding)) for i in prompt_ids)
        if self._prefix is not None or not prompt:
            raise ValueError("invalid or repeated prefill")
        self._prompt = prompt
        k, v = self._kv(len(prompt))
        logits = self._allocate((len(self.embedding),))
        for pos, token in enumerate(prompt):
            self._forward(token, pos, k, v, pos, logits)
        k.flags.writeable = False
        v.flags.writeable = False
        logits.flags.writeable = False
        self._prefix_storage = (k, v, logits)
        slab = PrefixSlab(
            kv_shape=k.shape,
            logits_shape=logits.shape,
            read_k=lambda: _readonly_snapshot(k),
            read_v=lambda: _readonly_snapshot(v),
            read_logits=lambda: _readonly_snapshot(logits),
            episode_id=self.episode_id,
            snapshot_digest=self.snapshot_digest,
            generation=self.generation,
        )
        self._prefix = slab
        self.receipt.prefix_kv_bytes = slab.kv_bytes
        return slab

    def fork(self, slab, count, seeds):
        self._check_open()
        seeds = tuple(seeds)
        if (slab is None or slab is not self._prefix or self._branches or not 1 <= count <= 16
                or len(seeds) != count or any(type(s) is not int or not 0 <= s < 2**64 for s in seeds)):
            raise ValueError("invalid fork")
        prefix_logits = self._prefix_storage[2]
        for i, seed in enumerate(seeds):
            k, v = self._kv(self.max_gen_tokens)
            logits = self._allocate(prefix_logits.shape)
            logits[:] = prefix_logits
            branch = BranchState(i, None, slab.generation, slab, seed, k, v,
                                 logits, slab.prefix_len)
            self._branches.append(branch)
            self._branch_storage[i] = (k, v, logits)
        slab._read_leases = count
        self.receipt.saved_prefix_bytes = (count - 1) * slab.kv_bytes
        return list(self._branches)

    def _check_branches(self, branches):
        self._check_open()
        if len(set(branches)) != len(branches):
            raise ValueError("duplicated branch")
        owned_arrays = []
        for b in branches:
            if (b not in self._branches or b.prefix is not self._prefix
                    or b.generation != self.generation):
                raise ValueError("foreign or stale branch")
            expected = self._branch_storage.get(b.branch_id)
            if (expected is None or b.k_suffix is not expected[0]
                    or b.v_suffix is not expected[1] or b.logits is not expected[2]):
                raise ValueError("branch storage tampered or aliased")
            for arr in expected:
                for prev in owned_arrays:
                    if np.shares_memory(arr, prev):
                        raise ValueError("cross-branch KV/logits aliasing detected")
                owned_arrays.append(arr)

    def step(self, branches, *, temperature=1., top_k=0, top_p=1.):
        """Consume each live branch's cached logits and commit exactly one private row."""
        self._check_branches(branches)
        for b in branches:
            if b.stopped:
                continue
            k_buf, v_buf, logits_buf = self._branch_storage[b.branch_id]
            sample = sample_logits_exact(logits_buf, temperature=temperature, top_k=top_k, top_p=top_p,
                                         seed=b.seed, branch_id=b.branch_id, rng_counter=b.rng_counter)
            eos = sample.token_id == self.eos_token_id
            self._forward(sample.token_id, b.abs_pos, k_buf, v_buf, b.committed_len, logits_buf)
            b.tokens.append(sample.token_id)
            b.token_records.append(sample.record(self.episode_id, b.branch_id, b.abs_pos,
                                                 b.rng_counter, 0, eos))
            b.cumulative_logprob += sample.lp_behavior
            b.committed_len += 1
            b.abs_pos += 1
            b.rng_counter += 1
            b.stopped = eos or b.committed_len == self.max_gen_tokens
        return branches

    def rank(self, branches, *, policy="length_norm_logprob", reward_fn=None, answer_extractor=None):
        """Return all branches in preference order, with deterministic secondary keys."""
        self._check_branches(branches)
        scores = {b: 0. for b in branches}
        if policy == "self_consistency":
            extract = answer_extractor or tuple
            answers = {b: extract(tuple(b.tokens)) for b in branches}
            votes = Counter(answers.values())
            scores = {b: votes[answers[b]] for b in branches}
        elif policy == "passive_reward_head":
            if not callable(reward_fn):
                raise ValueError("missing reward function")
            scores = {b: float(reward_fn(self._prompt, tuple(b.tokens))) for b in branches}
            if not all(map(math.isfinite, scores.values())):
                raise ValueError("nonfinite reward")
            for b, score in scores.items():
                b.reward_score = score
        elif policy != "length_norm_logprob":
            raise ValueError("unknown rank policy")
        return sorted(branches, key=lambda b: (-scores[b], -b.cumulative_logprob / max(1, len(b.tokens)),
                                                b.branch_id))

    def run_best_of_n(self, prompt_ids, *, count, seeds, temperature=1., top_k=0, top_p=1.,
                      policy="length_norm_logprob", reward_fn=None, answer_extractor=None):
        branches = self.fork(self.prefill(prompt_ids), count, seeds)
        while any(not b.stopped for b in branches):
            self.step(branches, temperature=temperature, top_k=top_k, top_p=top_p)
        return self.rank(branches, policy=policy, reward_fn=reward_fn, answer_extractor=answer_extractor)

    def close(self):
        """Cancellation-safe drain: wipe every buffer even on BaseException, quarantine on failure."""
        if self._closed and not self._buffers:
            return
        self._closing = True
        if self._prefix is not None:
            self._prefix._read_leases = 0
        first_cancel: BaseException | None = None
        remaining = list(self._buffers)
        self._buffers.clear()
        for buf in remaining:
            try:
                buf.flags.writeable = True
                buf.fill(0)
                if self._wipe_hook is not None:
                    self._wipe_hook(buf)
                if np.any(buf.view(np.uint8)):
                    raise RuntimeError("nonzero byte")
                self.receipt.wiped_bytes += buf.nbytes
            except BaseException as exc:
                self.receipt.quarantined = True
                if first_cancel is None and not isinstance(exc, Exception):
                    first_cancel = exc
                # Best-effort direct wipe even if hook raised BaseException.
                try:
                    buf.flags.writeable = True
                    buf.fill(0)
                except BaseException:
                    pass
            finally:
                try:
                    buf.flags.writeable = False
                except BaseException:
                    pass
        self.receipt.wipe_verified = not self.receipt.quarantined
        if self._prefix is not None:
            self._prefix._wiped = self.receipt.wipe_verified
        self._branches.clear()
        self._branch_storage.clear()
        self._prefix = None
        self._prefix_storage = None
        self._prompt = ()
        self._closed = True
        self._closing = False
        if first_cancel is not None:
            raise first_cancel
        if self.receipt.quarantined:
            raise RuntimeError("cascade wipe failed, episode quarantined")
