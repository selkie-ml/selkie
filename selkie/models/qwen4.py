"""Text-only Qwen4. Target and MTP share immutable tables and own separate state."""

from dataclasses import dataclass, replace

from ..ir import ModelSpec, SpeculativePair
from .llama import _Decoder, _POSITION, _TREE
from .qwen3 import _moe


@dataclass(frozen=True, slots=True)
class Qwen4Config:
    max_batch: int = 1
    max_len: int = 4096
    max_verify_m: int = 4
    layers: int = 40
    d_model: int = 2048
    vocab: int = 248320
    eos: int = 248044
    streams: int = 4
    hc_rank: int = 256
    H_k: int = 16
    H_v: int = 32
    D_k: int = 128
    D_v: int = 128
    n_heads: int = 16
    kv_heads: int = 2
    head_dim: int = 256
    rope_dim: int = 64
    index_heads: int = 4
    index_dim: int = 128
    budget: int = 2048
    experts: int = 256
    top_k: int = 8
    expert_dim: int = 512
    codec: str = "q4_g64"
    expert_codec: str | None = None
    kv_codec: str = "bf16"

    @classmethod
    def tiny(cls, **overrides):
        """Small BF16 fixture with asymmetric DeltaNet state and the full layer cycle."""
        return replace(cls(max_len=32, layers=4, d_model=64, vocab=128, eos=127, hc_rank=64,
                           H_k=2, H_v=4, D_k=8, D_v=16, n_heads=4, kv_heads=2, head_dim=16,
                           rope_dim=8, index_heads=2, index_dim=8, budget=8, experts=4, top_k=2,
                           expert_dim=64, codec="bf16"), **overrides)


def _conv(g, name, x, width, dilation):
    hist = g.slot(name + "_conv_hist", (3 * dilation, width), "bf16", "conv_hist", "tree_path_prefix", x)
    return g.op("CausalConv", (x, *_TREE), ((name + "_conv", width, "bf16"),),
                (g.weight(name + "_conv.weight", (width, 1, 4)),), reads=(hist,), taps=4,
                bias=False, res=False, dynamic_taps=False, tree_mode=True, act="silu",
                tap_order="chronological", dilation=dilation)[0]


def _delta(g, c, x):
    k, v = c.H_k * c.D_k, c.H_v * c.D_v
    qkv = g.linear("qkv", x, 2 * k + v)
    conv = _conv(g, "delta", qkv, 2 * k + v, 1)
    z = g.linear("z", x, v)
    a, b = (g.linear(name, x, c.H_v, codec="bf16") for name in ("a", "b"))
    params = tuple(g.weight(name, (c.H_v,)) for name in ("A_log", "dt_bias"))
    y, journal = g.op("GatedDeltaNet", (conv, a, b, *_TREE),
                      (("delta", v, "f32"), ("journal", k + v + c.H_v, "f32")),
                      params, reads=(g.prefix + "delta_state",), H_k=c.H_k, H_v=c.H_v,
                      D_k=c.D_k, D_v=c.D_v, eps=g.eps, chunk_c=64, tree=True)
    g.slot("delta_state", (c.H_v, c.D_v, c.D_k), "f32", "delta_state", "delta_rank1_prefix", journal)
    # Each value group reuses the same D_v gains across the full row.
    y, = g.op("RMSNorm", (y, z), (("delta_norm", v, "bf16"),),
              (g.weight("delta_norm.weight", (c.D_v,)),), dim=v, eps=g.eps,
              per_head=False, rot128=False, defer_peak=False, group_size=c.D_v,
              scale_offset=0., gate="sigmoid", bf16_before_scale=True)
    return g.linear("o_proj", y, g.d, v)


def _qsa(g, c, x):
    h, kv, d = c.n_heads, c.kv_heads, c.head_dim
    ih, r = c.index_heads, c.index_dim
    q = g.linear("q_gate_proj", x, 2 * h * d)
    k, v = (g.linear(label, x, kv * d) for label in ("k_proj", "v_proj"))
    idx = g.weight("index_qk.weight", ((ih + 1) * r, g.d), g.codec)
    qi, ki = g.op("Linear", (x,), (("index_q", ih * r, "bf16"), ("index_k", r, "bf16")),
                  (idx,), codec=g.codec, rot128=False, segments=(ih * r, r), softcap=0., bias=False)
    norms = tuple(g.weight(label + "_norm.weight", (width,))
                  for label, width in (("q", d), ("k", d), ("index_q", r), ("index_k", r)))
    reads = tuple(g.prefix + key for key in ("kv", "index_blocks", "index_raw_tail"))
    outputs = (("attention", h * d), ("k_transformed", kv * d), ("v_copy", kv * d),
               ("block", r), ("raw", r))
    y, k, v, block, raw = g.op("SparseIndexerAttention", (q, k, v, qi, ki, *_POSITION),
                              tuple((key, n, "bf16") for key, n in outputs), norms, reads=reads,
                              H=h, KV=kv, HD=d, index_heads=ih, index_dim=r, block_size=4,
                              budget=c.budget, rope_dim=c.rope_dim, theta=1e7, eps=g.eps,
                              o_gate=True, kv_codec=g.kv_codec, tree=True)
    g.kv(k, v, kv, d)
    g.slot("index_blocks", ((g.length + 3) // 4, r), "bf16", "index_blocks", "index_complete_prefix", block)
    g.slot("index_raw_tail", (3, r), "bf16", "index_raw", "index_tail_prefix", raw)
    return g.linear("o_proj", y, g.d, h * d)


def _read(g, c, hidden, label, *, final=False):
    wide = g.d * c.streams
    y = g.norm(label + ".hc_norm", hidden, wide, group=g.d, offset=1.)
    weights = (g.weight(label + ".down", (c.hc_rank, wide), g.codec),
               g.weight(label + ".up", (wide, c.hc_rank), g.codec))
    outputs = ((label + ".x", g.d, "bf16"),)
    if not final:
        weights += (g.weight(label + ".block_inject", (c.streams, wide)),)
        outputs += ((label + ".alpha", c.streams, "bf16"),)
    return g.op("HyperConnection", (y,), outputs, weights, mode="final" if final else "read",
                C=c.streams, d=g.d, rank=c.hc_rank)


def _build(c, *, draft):
    d, streams = c.d_model, c.streams
    wide, layers = d * streams, 1 if draft else c.layers
    g = _Decoder(d, c.vocab, c.max_batch, c.max_len, c.max_verify_m, c.codec, c.kv_codec, 1e-6)

    def hc(label, mode, *inputs):
        return g.op("HyperConnection", inputs, ((label, wide, "bf16"),), export=label == "wide_hidden",
                    mode=mode, C=streams, d=d, rank=c.hc_rank)[0]

    e = g.embed()
    if draft:
        e = g.linear("fc_embedding", g.norm("pre_fc_norm_embedding", e, d, offset=1.), d)
        # Normalize the whole bus once, then apply the same d by d matrix to each stream.
        h = g.norm("pre_fc_norm_hidden", "features", wide, offset=1.)
        h = g.linear("fc_hidden", h, d, repeat=streams)
        hidden = g.act("mtp_input", "add", wide, hc("init", "init", e), h)
    else:
        hidden = hc("init", "init", e)
    for i in range(layers):
        with g.layer(i):
            x, alpha = _read(g, c, hidden, "attn_hc")
            y = _qsa(g, c, x) if draft or i % 4 == 3 else _delta(g, c, x)
            hidden = hc("residual", "inject", hidden, y, alpha)
            x, alpha = _read(g, c, hidden, "mlp_hc")
            routed = _moe(g, x, c.experts, c.top_k, c.expert_dim, norm="softmax_topk", codec=c.expert_codec)
            gate = g.linear("shared_expert_gate", x, 1, codec="bf16")
            shared = g.act("shared", "mul", d, g.act("gate", "sigmoid", 1, gate), g.swiglu(x, c.expert_dim))
            y = g.act("mlp", "add", d, routed, shared)
            hidden = hc("wide_hidden" if i == layers - 1 else "out", "inject", hidden, y, alpha)
    scope = "draft" if draft else "target"
    g.slot(scope + ".wide_hidden", (streams, d), "bf16", "recurrent", "overwrite", hidden)
    g.slot(scope + ".lengths", (1,), "i32", "sequence_length", "advance_length")
    g.slot(scope + ".rng", (2,), "uint64", "rng", "overwrite")
    x, = _read(g, c, hidden, "mixer", final=True)
    model = g.finish("Qwen4-MTP" if draft else "Qwen4-35B-A3B", x, draft=draft)
    return replace(model, eos_token_id=c.eos)


def qwen4_35b_a3b(config=None, **overrides) -> ModelSpec:
    return _build(replace(config or Qwen4Config(), **overrides), draft=False)


def qwen4_mtp(config=None, **overrides) -> ModelSpec:
    return _build(replace(config or Qwen4Config(), **overrides), draft=True)


def qwen4_speculative_pair(config=None, *, max_draft_tokens=None, **overrides) -> SpeculativePair:
    c = replace(config or Qwen4Config(), **overrides)
    limit = min(3, c.max_verify_m - 1)
    count = limit if max_draft_tokens is None else max_draft_tokens
    if type(count) is not int or not 1 <= count <= limit:
        raise ValueError("Draft tokens must fit the verification window and leave a root row")
    return SpeculativePair(qwen4_35b_a3b(c), qwen4_mtp(c),
                           (("embed_tokens", "embed_tokens"), ("lm_head", "lm_head")),
                           "wide_hidden", "features", count)
