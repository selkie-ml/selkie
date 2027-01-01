"""Qwen3 grouped attention and normalized sparse feedforward layers."""

from ..ir import ModelSpec
from .llama import _Decoder, rope_spec_for_model as rope_spec_for_model

DEFAULT_ROPE_LAYOUT = "neox"


def _moe(g, x, experts, top_k, f, *, norm="softmax", codec=None):
    codec = codec or g.codec
    route = g.op("TopKRouter", (x,), (("experts", top_k, "i32"), ("scores", top_k, "f32")),
                 (g.weight("router.weight", (experts, g.d), "f32"),),
                 E=experts, K=top_k, norm=norm, scale=1., lpt=False)
    roles = codec in ("nvfp4", "mxfp8")
    gu = g.weight("experts.gate_up_proj", (experts, 2 * f, g.d), codec,
                  f"moe_{codec}_gu" if roles else "none")
    down = g.weight("experts.down_proj", (experts, g.d, f), codec,
                    f"moe_{codec}_down" if roles else "none")
    return g.op("GroupedMoE", (x, *route), (("moe", g.d, "bf16"),), (gu, down),
                E=experts, K=top_k, f=f, codec=codec, gate_cap=0., up_cap=0., fused_conv=False)[0]


def qwen3_30b_a3b(*, max_batch=1, max_len=4096, max_verify_m=8, layers=48, d_model=2048,
                  n_heads=32, kv_heads=4, head_dim=128, experts=128, top_k=8, expert_dim=768,
                  vocab=151936, codec="q4_g64", kv_codec="bf16") -> ModelSpec:
    g = _Decoder(d_model, vocab, max_batch, max_len, max_verify_m, codec, kv_codec, 1e-6)
    x = g.embed()
    for i in range(layers):
        with g.layer(i):
            y = g.norm("attention_norm", x, d_model)
            y = g.gqa(y, n_heads, kv_heads, head_dim, 1_000_000., 1., qk_norm=True,
                      layout=DEFAULT_ROPE_LAYOUT)
            x = g.act("residual", "add", d_model, x, y)
            y = _moe(g, g.norm("mlp_norm", x, d_model), experts, top_k, expert_dim)
            x = g.act("out", "add", d_model, x, y)
    return g.finish("Qwen3-30B-A3B", g.norm("final_norm", x, d_model))
