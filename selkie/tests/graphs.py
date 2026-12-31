"""Small operation witnesses for conformance tests, independent of checkpoints."""
from dataclasses import replace

from selkie.ir import StateSlot
from selkie.models.llama import _Decoder, _POSITION, _TREE


def routed_block(*, max_len=128, max_batch=1, max_verify_m=4, local_window=16, auxiliary=False):
    """Sliding-window grouped attention feeding a standard top-k expert bank."""
    d, h, hd, kv = 64, 2, 32, 1
    g = _Decoder(d, 256, max_batch, max_len, max_verify_m, "bf16", "bf16", 1e-5)
    x = g.embed()
    with g.layer(0):
        q = g.linear("q_proj", x, d)
        k, v = g.linear("k_proj", x, hd), g.linear("v_proj", x, hd)
        cache, pending = g.kv(k, v, kv, hd)
        z, = g.op("GQAAttention", (q, *pending, *_POSITION), (("context", d, "bf16"),),
                  reads=(cache,), H=h, KV=kv, HD=hd, window=local_window, kv_codec="bf16",
                  tree=True, rel=False, sinks=False, o_gate=False)
        route = g.op("TopKRouter", (z,), (("ids", 2, "i32"), ("scores", 2, "f32")),
                     (g.weight("router", (4, d)),), E=4, K=2, norm="softmax_topk", scale=1., lpt=False)
        y, = g.op("GroupedMoE", (z, *route), (("result", d, "bf16"),),
                  (g.weight("gate_up", (4, 128, d)), g.weight("down", (4, d, 64))),
                  E=4, K=2, f=64, codec="bf16", gate_cap=0., up_cap=0., fused_conv=False)
        if auxiliary:
            target = g.linear("jepa_target", x, d)
            y = g.act("residual", "add", d, y, target)
    if auxiliary:
        g.linear("jepa.predictions", y, 64)
        g.linear("jepa.gates", y, 4)
    return replace(g.finish("Routing witness", y), eos_token_id=1)


def stencil_block(*, max_len=4096, max_batch=1, max_verify_m=8, dynamic=False, layers=2, shared=False, mixed=False, vocab=256, precision="w8a8"):
    """Packed projections, relative attention and two causal four-tap filters."""
    d, h, kv, hd = 128, 2, 1, 128
    g = _Decoder(d, vocab, max_batch, max_len, max_verify_m, precision, "fp8", 1e-5)
    x = g.embed()

    def conv(label, value):
        hist = g.slot(label + "_hist", (3, d), "bf16", "conv_hist", "tree_path_prefix", value)
        taps = (g.linear(label + "_taps", value, 4),) if dynamic else ()
        return g.op("CausalConv", (value, *taps, *_TREE), ((label, d, "bf16"),),
                    (g.weight(label + ".filter", (4, d)), g.weight(label + ".bias", (d,))), reads=(hist,), taps=4, dynamic_taps=dynamic,
                    tree_mode=True, bias=True, res=True, dilation=1, act="none", tap_order="reverse")[0]

    if shared:
        layers = 4
    for i in range(layers):
        codec = "mxfp8" if mixed and i == layers - 1 else "nvfp4"
        with g.layer(i):
            mix, = g.op("CrossBlockMix", (x,), (("mix", d, "bf16"),),
                          (g.weight("query", (d,)),), mode="softmax_read", S=1)
            x = g.norm("attention_norm", mix, d)
            widths = (h*hd, hd, hd, h*16, h, h*hd)
            q, k, v, r, sink, gate = g.op("Linear", (x,), tuple(
                (name, width, "bf16") for name, width in zip(("q", "k", "v", "r", "sink", "gate"), widths)),
                (g.weight("packed", (sum(widths), d), "w8a8", "qkv_split_ogate"),),
                codec="w8a8", segments=widths, rot128=True, bias=False, softcap=0.)
            k, v = conv("key", k), conv("value", v)
            rel, = g.op("PositionalEncode", (r, *_POSITION), (("relative", h*1024, "bf16"),),
                        (g.weight("relative.weight", (1024, 16)),), mode="rel_proj", head_dim=0, rotary_dim=0, theta=1., scaling=1., q_scale=1.)
            cap = min(max_len, 1024 + max_verify_m)
            rows = g.op("KVQuantCommit", (k, v, *_POSITION), (("pending_k", hd, "fp8"), ("pv", hd, "fp8")),
                        codec="fp8", ring_cap=cap, tree_path=True)
            cache = g.slot("kv", (2, cap, kv, hd), "fp8", "kv_ring", "ring_wrap", *rows)
            a, = g.op("GQAAttention", (q, *rows, *_POSITION, rel, sink, gate), (("attention", h*hd, "bf16"),),
                      reads=(cache,), H=h, KV=kv, HD=hd, window=1024, rel=True, sinks=True, o_gate=True,
                      tree=True, kv_codec="fp8")
            a = conv("filtered", g.linear("projected", a, d, h*hd))
            route = g.op("TopKRouter", (a,), (("experts", 2, "i32"), ("scores", 2, "f32")),
                         (g.weight("router", (4, d)), g.weight("bias", (4,), "f32")),
                         E=4, K=2, norm="sigmoid_bias", scale=1., lpt=False)
            y, = g.op("GroupedMoE", (a, *route), (("moe", d, "bf16"),),
                      (g.weight("gu", (4, 256, d), codec, f"moe_{codec}_gu"),
                       g.weight("down", (4, d, 128), codec, f"moe_{codec}_down")),
                      E=4, K=2, f=128, codec=codec, gate_cap=4., up_cap=8., fused_conv=False)
            x = conv("out", y)
    if shared:
        visit = g.visits[2]
        ops = tuple(replace(op, weights=tuple(w.replace("l2.", "l1.") for w in op.weights))
                    for op in visit.ops)
        g.visits[2] = replace(visit, shared_pack_id=1, ops=ops)
        g.visits[3] = replace(g.visits[3], shared_pack_id=2)
        g.packs[2:] = [replace(g.packs[3], pack_id=2)]
    return g.finish("Stencil witness", x)


def byte_decoder(vocab=256):
    """A tied feature table used by the embedding and the readout."""
    from selkie.models.llama import decoder_fixture
    from selkie.ir import WeightSpec
    spec = decoder_fixture(width=64, vocab=vocab, max_batch=2)
    pack = spec.weight_packs[-1]
    shapes = ((256, 16), (256, 64), (16, 16), (16, 16), (3, 16), (16, 16),
              (16, 4), (16,), (64, 64), (64, 128), (64, 16), (vocab,), (64, 128))
    extra = tuple(WeightSpec(f"byte.{i}", shape, "bf16") for i, shape in enumerate(shapes))
    pack = replace(pack, weights=pack.weights + extra)
    embed, = spec.pre_ops
    embed = replace(embed, weights=(*embed.weights, *(w.name for w in extra[:-2])))
    norm, head, *rest = spec.post_ops
    head = replace(head, weights=(*head.weights, *(w.name for w in extra[-2:])),
                   attrs=tuple(sorted(dict(head.attrs, bias=True).items())))
    return replace(spec, weight_packs=(*spec.weight_packs[:-1], pack),
                   pre_ops=(embed,), post_ops=(norm, head, *rest))


def mixing_block():
    g = _Decoder(128, 512, 1, 64, 4, "bf16", "bf16", 1e-5)
    x = g.embed()
    with g.layer(0):
        y = g.linear("projection", x, 128)
        blend, = g.op("CrossBlockMix", (x, y), (("blend", 128, "bf16"),),
                      (g.weight("alpha", (2,)),), mode="fixed_alpha", S=2)
        z, = g.op("GatedLowRankMix", (blend, x), (("mixed", 128, "bf16"),),
                  (g.weight("low", (16, 128)), g.weight("high", (128, 16))),
                  rank=16, act="tanh", residual_blend=True)
        score, = g.op("RowReduce", (x, y), (("score", 1, "f32"),), monoid="dot", order="ordered")
        scale = g.act("scale", "sigmoid", 1, score)
        z = g.act("gated", "mul", 128, z, scale)
    g.slots.append(StateSlot("state", (1, 128), "f32", "recurrent", "round_temp", "clear_each_round"))
    result, = g.op("RecurrentCell", (z, *_TREE), (("hidden", 128, "bf16"),),
                   (g.weight("input", (384, 128)), g.weight("rec", (384, 128))),
                   reads=("state",), writes=("state",), kind="gru", state_dim=128)
    return g.finish("Mixing witness", result, draft=True)
