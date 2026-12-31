"""Three-layer draft with a round-local GRU and a static plus FIFO shortlist."""

from ..ir import ModelSpec, StateSlot
from .inkling import _build, _POSITION, _TREE


def dspark(*, max_batch=1, max_len=4096, max_verify_m=8, tiny=False) -> ModelSpec:
    """Use tiny=True to exercise all three draft visits with small synthetic weights."""
    return _build((0, 1, 2), max_batch, max_len, max_verify_m, tiny=tiny, draft=_Draft)


class _Draft:
    """DSpark-specific subgraphs of the shared v1 decoder."""

    @staticmethod
    def rope(emit, weight, q, k, q_width, kv_width):
        def rotate(src, label, width):
            name = label + "_norm"
            normalized, = emit("RMSNorm", (src,), ((name, width, "bf16"),), (weight(name, (128,)),),
                               dim=128, eps=1e-6, per_head=True, rot128=False, defer_peak=False)
            return emit("PositionalEncode", (normalized, *_POSITION), (("r" + label, width, "bf16"),),
                        mode="rope", theta=1_000_000., scaling=1., q_scale=1.)[0]

        return rotate(q, "q", q_width), rotate(k, "k", kv_width)

    @staticmethod
    def mlp(emit, linear, y, d):
        gu = linear(y, d, (("ff_gate", 4 * d), ("ff_up", 4 * d)))
        hidden, = emit("ElementwiseAct", gu, (("hidden", 4 * d, "bf16"),),
                       op="swiglu", gate_cap=0., up_cap=0.)
        return linear(hidden, 4 * d, (("down", d),))[0]

    @staticmethod
    def head(emit, linear, weight, history, slots, x, d, vocab, batch, length):
        width = min(256, d)
        slots.append(StateSlot("gru", (batch, width), "f32", "recurrent", "round_temp", "clear_each_round"))
        history("features", (d,), "bf16", "recurrent", "overwrite", x)
        x, = emit("RecurrentCell", (x, *_TREE), (("hidden", width, "bf16"),),
                  (weight("input", (3 * width, d)), weight("rec", (3 * width, width))),
                  reads=("gru",), writes=("gru",), kind="gru", state_dim=width)
        logits = linear(x, width, (("logits", vocab),), role="lm_head")
        static, ring = min(32768, vocab), min(2048, vocab)
        history("fifo", (ring,), "i32", "ring_fifo", "ring_wrap", "tokens")
        history("cursor", (1,), "i32", "cursor", "overwrite")
        history("tokens_seen", (length,), "i32", "token_hist", "append", "tokens")
        return emit("ShortlistGather", logits, (("short_logits", static + ring, "bf16"),
                                               ("short_ids", static + ring, "i32")),
                    (weight("static_ids", (static,), "f32"),), reads=("fifo", "cursor"),
                    static_n=static, ring_n=ring, sparse_rows=True)
