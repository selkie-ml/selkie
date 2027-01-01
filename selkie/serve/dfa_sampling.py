"""Opt-in grammar sampling with the ordinary engine's sampling semantics."""
from selkie.jit.dfa_filter import DfaFilter
from selkie.serve.engine import sample_next_token


def sample_dfa_token(logits, grammar: DfaFilter, state, *, temperature=0.0, top_p=1.0,
                     top_k=0, rng=None) -> tuple[int, int]:
    ids = grammar.legal_ids(state)
    if not ids.size:
        raise ValueError("no legal tokens")
    scores = grammar.filter(state, logits)
    i = sample_next_token(scores, temperature=temperature, top_p=top_p, top_k=top_k, rng=rng)
    token = int(ids[i])
    return token, grammar.advance(state, token)
