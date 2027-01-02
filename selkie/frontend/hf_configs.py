"""Offline text architecture defaults and checkpoint storage layouts."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


# Architecture fields from the Stage-1 snapshots (including the explicit
# Mistral sliding-window and Cohere QK-norm overrides).
_DEFAULTS = {
    'llama': dict(
        attention_bias=False,
        head_dim=128,
        hidden_act='silu',
        hidden_size=4096,
        intermediate_size=14336,
        max_position_embeddings=131072,
        mlp_bias=False,
        num_attention_heads=32,
        num_hidden_layers=32,
        num_key_value_heads=8,
        rms_norm_eps=1e-05,
        rope_scaling=dict(
            factor=8.0,
            high_freq_factor=4.0,
            low_freq_factor=1.0,
            original_max_position_embeddings=8192,
            rope_type='llama3',
        ),
        rope_theta=500000.0,
        tie_word_embeddings=False,
        vocab_size=128256,
    ),
    'qwen2': dict(
        hidden_act='silu',
        hidden_size=3584,
        intermediate_size=18944,
        max_position_embeddings=32768,
        max_window_layers=28,
        num_attention_heads=28,
        num_hidden_layers=28,
        num_key_value_heads=4,
        rms_norm_eps=1e-06,
        rope_theta=1000000.0,
        sliding_window=131072,
        tie_word_embeddings=False,
        use_sliding_window=False,
        vocab_size=152064,
    ),
    'qwen3': dict(
        attention_bias=False,
        head_dim=128,
        hidden_act='silu',
        hidden_size=4096,
        intermediate_size=12288,
        max_position_embeddings=40960,
        max_window_layers=36,
        num_attention_heads=32,
        num_hidden_layers=36,
        num_key_value_heads=8,
        rms_norm_eps=1e-06,
        rope_scaling=None,
        rope_theta=1000000,
        sliding_window=None,
        tie_word_embeddings=False,
        use_sliding_window=False,
        vocab_size=151936,
    ),
    'qwen3_moe': dict(
        attention_bias=False,
        decoder_sparse_step=1,
        head_dim=128,
        hidden_act='silu',
        hidden_size=2048,
        intermediate_size=6144,
        max_position_embeddings=40960,
        max_window_layers=48,
        mlp_only_layers=[],
        moe_intermediate_size=768,
        norm_topk_prob=True,
        num_attention_heads=32,
        num_experts=128,
        num_experts_per_tok=8,
        num_hidden_layers=48,
        num_key_value_heads=4,
        rms_norm_eps=1e-06,
        rope_scaling=None,
        rope_theta=1000000.0,
        sliding_window=None,
        tie_word_embeddings=False,
        use_sliding_window=False,
        vocab_size=151936,
    ),
    'mistral': dict(
        hidden_act='silu',
        hidden_size=4096,
        intermediate_size=14336,
        max_position_embeddings=32768,
        num_attention_heads=32,
        num_hidden_layers=32,
        num_key_value_heads=8,
        rms_norm_eps=1e-05,
        rope_theta=1000000.0,
        sliding_window=4096,
        tie_word_embeddings=False,
        vocab_size=32768,
    ),
    'mixtral': dict(
        hidden_act='silu',
        hidden_size=4096,
        intermediate_size=14336,
        max_position_embeddings=32768,
        num_attention_heads=32,
        num_experts_per_tok=2,
        num_hidden_layers=32,
        num_key_value_heads=8,
        num_local_experts=8,
        rms_norm_eps=1e-05,
        rope_theta=1000000.0,
        sliding_window=None,
        tie_word_embeddings=False,
        vocab_size=32000,
    ),
    'gemma2': dict(
        attention_bias=False,
        attn_logit_softcapping=50.0,
        final_logit_softcapping=30.0,
        head_dim=256,
        hidden_act='gelu_pytorch_tanh',
        hidden_activation='gelu_pytorch_tanh',
        hidden_size=3584,
        intermediate_size=14336,
        max_position_embeddings=8192,
        num_attention_heads=16,
        num_hidden_layers=42,
        num_key_value_heads=8,
        query_pre_attn_scalar=256,
        rms_norm_eps=1e-06,
        rope_theta=10000.0,
        sliding_window=4096,
        vocab_size=256000,
        tie_word_embeddings=True,
    ),
    'gemma3_text': dict(
        attention_bias=False,
        attn_logit_softcapping=None,
        final_logit_softcapping=None,
        head_dim=256,
        hidden_activation='gelu_pytorch_tanh',
        hidden_size=3840,
        intermediate_size=15360,
        max_position_embeddings=131072,
        num_attention_heads=16,
        num_hidden_layers=48,
        num_key_value_heads=8,
        query_pre_attn_scalar=256,
        rms_norm_eps=1e-06,
        rope_local_base_freq=10000.0,
        rope_scaling=dict(
            factor=8.0,
            rope_type='linear',
        ),
        rope_theta=1000000.0,
        sliding_window=1024,
        sliding_window_pattern=6,
        vocab_size=262208,
        tie_word_embeddings=True,
    ),
    'phi3': dict(
        hidden_act='silu',
        hidden_size=3072,
        intermediate_size=8192,
        max_position_embeddings=131072,
        num_attention_heads=32,
        num_hidden_layers=32,
        num_key_value_heads=32,
        original_max_position_embeddings=4096,
        rms_norm_eps=1e-05,
        rope_scaling=dict(
            long_factor=[
                1.0700000524520874, 1.1200000047683716, 1.149999976158142, 1.4199999570846558,
                1.5699999332427979, 1.7999999523162842, 2.129999876022339, 2.129999876022339,
                3.009999990463257, 5.910000324249268, 6.950000286102295, 9.070000648498535,
                9.930000305175781, 10.710000038146973, 11.130000114440918, 14.609999656677246,
                15.409998893737793, 19.809999465942383, 37.279998779296875, 38.279998779296875,
                38.599998474121094, 40.12000274658203, 46.20000457763672, 50.940006256103516,
                53.66000747680664, 54.9373893737793, 56.89738845825195, 57.28738784790039,
                59.98738479614258, 60.86738586425781, 60.887386322021484, 61.71739196777344,
                62.91739273071289, 62.957393646240234, 63.41739273071289, 63.8173942565918,
                63.83739471435547, 63.897396087646484, 63.93739700317383, 64.06739807128906,
                64.11434936523438, 64.12435150146484, 64.15435028076172, 64.19435119628906,
                64.24435424804688, 64.57435607910156, 64.69000244140625, 64.76000213623047,
            ],
            short_factor=[
                1.1, 1.1, 1.1, 1.3000000000000003,
                1.3500000000000003, 1.3500000000000003, 1.4000000000000004, 1.5500000000000005,
                2.000000000000001, 2.000000000000001, 2.000000000000001, 2.000000000000001,
                2.000000000000001, 2.000000000000001, 2.000000000000001, 2.000000000000001,
                2.000000000000001, 2.000000000000001, 2.000000000000001, 2.000000000000001,
                2.000000000000001, 2.000000000000001, 2.000000000000001, 2.000000000000001,
                2.000000000000001, 2.0500000000000007, 2.0500000000000007, 2.0500000000000007,
                2.0500000000000007, 2.0500000000000007, 2.0500000000000007, 2.1000000000000005,
                2.1000000000000005, 2.1500000000000004, 2.25, 2.25,
                2.25, 2.25, 2.25, 2.3999999999999995,
                2.4499999999999993, 2.499999999999999, 2.6999999999999984, 2.6999999999999984,
                2.7499999999999982, 2.799999999999998, 2.8999999999999977, 3.049999999999997,
            ],
            type='longrope',
            original_max_position_embeddings=4096,
        ),
        rope_theta=10000.0,
        sliding_window=262144,
        tie_word_embeddings=False,
        attention_bias=False,
        vocab_size=32064,
        partial_rotary_factor=1.0,
    ),
    'deepseek_v3': dict(
        attention_bias=False,
        first_k_dense_replace=3,
        hidden_act='silu',
        hidden_size=7168,
        intermediate_size=18432,
        kv_lora_rank=512,
        max_position_embeddings=163840,
        moe_intermediate_size=2048,
        moe_layer_freq=1,
        n_group=8,
        n_routed_experts=256,
        n_shared_experts=1,
        norm_topk_prob=True,
        num_attention_heads=128,
        num_experts_per_tok=8,
        num_hidden_layers=61,
        num_key_value_heads=128,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        rms_norm_eps=1e-06,
        rope_scaling=dict(
            beta_fast=32,
            beta_slow=1,
            factor=40,
            mscale=1.0,
            mscale_all_dim=1.0,
            original_max_position_embeddings=4096,
            type='yarn',
        ),
        rope_theta=10000,
        routed_scaling_factor=2.5,
        scoring_func='sigmoid',
        tie_word_embeddings=False,
        topk_group=4,
        topk_method='noaux_tc',
        v_head_dim=128,
        vocab_size=129280,
    ),
    'olmo2': dict(
        attention_bias=False,
        hidden_act='silu',
        hidden_size=4096,
        intermediate_size=11008,
        max_position_embeddings=4096,
        num_attention_heads=32,
        num_hidden_layers=32,
        num_key_value_heads=32,
        rms_norm_eps=1e-06,
        rope_scaling=None,
        rope_theta=500000,
        tie_word_embeddings=False,
        vocab_size=100352,
    ),
    'qwen3_next': dict(
        decoder_sparse_step=1,
        full_attention_interval=4,
        head_dim=256,
        hidden_act='silu',
        hidden_size=2048,
        intermediate_size=5120,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        max_position_embeddings=262144,
        mlp_only_layers=[],
        moe_intermediate_size=512,
        norm_topk_prob=True,
        num_attention_heads=16,
        num_experts=512,
        num_experts_per_tok=10,
        num_hidden_layers=48,
        num_key_value_heads=2,
        partial_rotary_factor=0.25,
        rms_norm_eps=1e-06,
        rope_scaling=None,
        rope_theta=10000000,
        shared_expert_intermediate_size=512,
        tie_word_embeddings=False,
        use_sliding_window=False,
        vocab_size=151936,
    ),
    'granite': dict(
        attention_bias=False,
        attention_multiplier=0.0078125,
        embedding_multiplier=12.0,
        hidden_act='silu',
        hidden_size=4096,
        intermediate_size=12800,
        logits_scaling=16.0,
        max_position_embeddings=131072,
        mlp_bias=False,
        num_attention_heads=32,
        num_hidden_layers=40,
        num_key_value_heads=8,
        residual_multiplier=0.22,
        rms_norm_eps=1e-05,
        rope_scaling=None,
        rope_theta=10000000.0,
        tie_word_embeddings=True,
        vocab_size=49155,
    ),
    'cohere': dict(
        vocab_size=256000,
        max_position_embeddings=8192,
        hidden_size=8192,
        intermediate_size=22528,
        num_hidden_layers=40,
        num_attention_heads=64,
        num_key_value_heads=64,
        hidden_act='silu',
        layer_norm_eps=1e-05,
        rope_theta=8000000.0,
        attention_bias=False,
        tie_word_embeddings=True,
        logit_scale=0.0625,
        use_qk_norm=True,
    ),
    'mamba2': dict(
        chunk_size=256,
        conv_kernel=4,
        expand=2,
        head_dim=64,
        hidden_act='silu',
        hidden_size=4096,
        intermediate_size=8192,
        layer_norm_epsilon=1e-05,
        n_groups=8,
        norm_before_gate=False,
        num_heads=128,
        num_hidden_layers=64,
        state_size=128,
        tie_word_embeddings=False,
        time_step_limit=[0.0, 'Infinity'],
        use_bias=False,
        use_conv_bias=True,
        vocab_size=32768,
    ),
    "gpt_oss": dict(
        hidden_size=2880, vocab_size=201088, num_hidden_layers=36, num_attention_heads=64,
        num_key_value_heads=8, head_dim=64, intermediate_size=2880, num_local_experts=128,
        num_experts_per_tok=4, sliding_window=128, attention_bias=True, rms_norm_eps=1e-5,
        swiglu_alpha=1.702, swiglu_limit=7., rope_theta=150000., max_position_embeddings=131072,
        rope_scaling=dict(rope_type="yarn", factor=32., beta_fast=32., beta_slow=1., truncate=False,
                          original_max_position_embeddings=4096, initial_context_length=4096),
        mxfp4=True,
    ),
    "qwen4_35b_a3b": dict(
        hidden_size=2048, vocab_size=248320, num_hidden_layers=40, num_attention_heads=16,
        num_key_value_heads=2, head_dim=256, rope_dim=64, rope_theta=1e7, index_heads=4,
        index_dim=128, budget=2048, streams=4, hc_rank=256, full_attention_interval=4,
        linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4, num_experts=256,
        num_experts_per_tok=8, intermediate_size=512, moe_intermediate_size=512,
        shared_expert_intermediate_size=512, rms_norm_eps=1e-6, o_gate=True,
    ),
    "inkling_2_mini": dict(
        hidden_size=2304, vocab_size=200058, num_hidden_layers=24, num_attention_heads=24,
        num_key_value_heads=8, head_dim=128, n_routed_experts=128, num_experts_per_tok=8,
        intermediate_size=1152, routed_scaling_factor=2.5, gate_cap=7., up_cap=7.,
        final_logit_softcapping=30., sliding_window_size=1024, rms_norm_eps=1e-6,
        loop_start=6, loop_end=18, loop_passes=3,
    ),
}
FAMILIES: tuple[str, ...] = tuple(_DEFAULTS)
_DEEPSEEK_V2_DEFAULTS = dict(
    _DEFAULTS["deepseek_v3"], hidden_size=2048, intermediate_size=10944,
    moe_intermediate_size=1408, num_hidden_layers=27, num_attention_heads=16,
    num_key_value_heads=16, q_lora_rank=None, n_routed_experts=64,
    n_shared_experts=2, num_experts_per_tok=6, first_k_dense_replace=1,
    n_group=1, topk_group=1, norm_topk_prob=False, routed_scaling_factor=1.,
    scoring_func="softmax", topk_method="greedy", vocab_size=102400,
    rope_scaling=dict(_DEFAULTS["deepseek_v3"]["rope_scaling"], mscale=.707, mscale_all_dim=.707),
)
_Q4 = "qwen4_35b_a3b"
_INK = "inkling_2_mini"


def _freeze(x):
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (tuple, list)):
        return tuple(map(_freeze, x))
    return x


def _thaw(x):
    if isinstance(x, Mapping):
        return {k: _thaw(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return list(map(_thaw, x))
    return x


@dataclass(frozen=True, slots=True)
class HFTextConfig:
    model_type: str
    params: Mapping[str, object]

    def __post_init__(self):
        object.__setattr__(self, "params", _freeze(self.params))

    def to_dict(self) -> dict[str, object]:
        return dict(_thaw(self.params), model_type=self.model_type)

    def __hash__(self):
        # Equality still compares every field, including nested scaling options.
        return hash((self.model_type, self.params["hidden_size"], self.params["num_hidden_layers"]))


def _positive(v, name, *, integer=True, minimum=1):
    if integer:
        valid = type(v) is int and v >= minimum
    else:
        valid = type(v) in (int, float) and math.isfinite(v) and v > 0
    if not valid:
        raise ValueError(f"invalid {name}")


def _validate(f, p):
    for k in ("hidden_size", "vocab_size", "num_hidden_layers", "intermediate_size", "head_dim"):
        _positive(p.get(k), k)
    for k in ("num_attention_heads", "num_key_value_heads", "num_heads", "n_groups", "state_size",
              "chunk_size", "conv_kernel", "sliding_window_pattern", "sliding_window_size",
              "full_attention_interval", "linear_num_key_heads", "linear_num_value_heads",
              "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
              "index_heads", "index_dim", "streams", "hc_rank", "budget", "loop_passes", "rope_dim",
              "num_experts_per_tok", "decoder_sparse_step", "moe_layer_freq", "n_group",
              "topk_group", "moe_intermediate_size", "kv_lora_rank", "q_lora_rank",
              "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "max_position_embeddings"):
        if k in p and not (k == "q_lora_rank" and p[k] is None):
            _positive(p[k], k)
    for k in ("max_window_layers", "first_k_dense_replace", "num_experts", "n_routed_experts",
              "num_local_experts", "n_shared_experts", "shared_expert_intermediate_size"):
        if k in p:
            _positive(p[k], k, minimum=0)
    for k in ("rms_norm_eps", "rope_theta", "rope_local_base_freq", "partial_rotary_factor",
              "swiglu_alpha", "swiglu_limit", "gate_cap", "up_cap", "query_pre_attn_scalar",
              "routed_scaling_factor", "logits_scaling", "logit_scale", "residual_multiplier",
              "embedding_multiplier", "attention_multiplier"):
        if k in p:
            _positive(p[k], k, integer=False, minimum=0)
    for k in ("attention_bias", "mlp_bias", "tie_word_embeddings", "mxfp4", "nvfp4", "use_sliding_window",
              "use_qk_norm", "norm_topk_prob", "norm_before_gate", "use_conv_bias", "use_bias"):
        if k in p and type(p[k]) is not bool:
            raise ValueError(f"invalid {k}")
    for k in ("hidden_act", "hidden_activation"):
        if k in p and p[k] not in ("silu", "gelu", "gelu_pytorch_tanh", "swiglu", "geglu"):
            raise ValueError(f"invalid {k}")
    if p.get("rounding_dtype") not in (None, "bf16", "bfloat16", "float16", "float32", "fp8_e4m3fn"):
        raise ValueError("invalid rounding_dtype")
    if p.get("sliding_window") is not None:
        _positive(p["sliding_window"], "sliding_window")
    elif p.get("use_sliding_window") or f in ("gemma2", "gemma3_text", "gpt_oss"):
        raise ValueError("missing sliding window")
    for k in ("attn_logit_softcapping", "final_logit_softcapping"):
        if p.get(k) is not None:
            _positive(p[k], k, integer=False)
    dense = p.get("mlp_only_layers", ())
    if not isinstance(dense, (tuple, list)) or any(type(i) is not int or i < 0 for i in dense):
        raise ValueError("invalid mlp_only_layers")
    if f == "mamba2":
        if p["num_heads"] % p["n_groups"] or p["num_heads"] * p["head_dim"] != p["intermediate_size"]:
            raise ValueError("inconsistent SSD geometry")
        limits = p["time_step_limit"]
        if not isinstance(limits, (tuple, list)) or len(limits) != 2:
            raise ValueError("invalid time_step_limit")
        lo, hi = limits
        if (type(lo) not in (int, float) or not math.isfinite(lo) or lo < 0
                or hi != "Infinity" and (type(hi) not in (int, float) or not hi >= lo)):
            raise ValueError("invalid time_step_limit")
        return
    if p["num_attention_heads"] % p["num_key_value_heads"]:
        raise ValueError("inconsistent GQA heads")
    if f in ("qwen3_next", _Q4) and p["linear_num_value_heads"] % p["linear_num_key_heads"]:
        raise ValueError("incompatible linear heads")
    if f == _Q4 and (p["budget"] % 4 or p["rope_dim"] > p["index_dim"]):
        raise ValueError("invalid index geometry")
    if f == _INK:
        if p.get("unpadded_vocab_size") is not None:
            _positive(p["unpadded_vocab_size"], "unpadded_vocab_size")
            if p["unpadded_vocab_size"] > p["vocab_size"]:
                raise ValueError("unpadded_vocab_size exceeds vocabulary")
        _positive(p["loop_start"], "loop_start", minimum=0)
        _positive(p["loop_end"], "loop_end")
        if not p["loop_start"] < p["loop_end"] <= p["num_hidden_layers"]:
            raise ValueError("invalid loop")
    if f == "gpt_oss" and p["mxfp4"] and (p["hidden_size"] % 32 or p["intermediate_size"] % 32):
        raise ValueError("MXFP4 requires widths divisible by 32")
    e = _experts(p)
    if p.get("num_experts_per_tok", 0) > e and not (f == "qwen3_next" and not e):
        raise ValueError("invalid expert count")
    if f == "deepseek_v3":
        g, take, method = p["n_group"], p["topk_group"], p["topk_method"]
        if (method not in ("greedy", "group_limited_greedy", "noaux_tc")
                or p["scoring_func"] not in ("sigmoid", "softmax")):
            raise ValueError("invalid DeepSeek routing")
        if method == "noaux_tc" and (p["scoring_func"] != "sigmoid" or e // g < 2):
            raise ValueError("invalid noaux_tc routing")
        if method != "greedy" and (e % g or take > g or take * (e // g) < p["num_experts_per_tok"]):
            raise ValueError("invalid grouped routing")
    d = p.get("qk_rope_head_dim", p.get("rope_dim", p["head_dim"] * p.get("partial_rotary_factor", 1)))
    if type(d) not in (int, float) or d <= 0 or d % 2 or (f != "deepseek_v3" and d > p["head_dim"]):
        raise ValueError("invalid rotary width")
    r = p.get("rope_scaling") or {}
    if not isinstance(r, Mapping):
        raise ValueError("expected rope_scaling object")
    kind = r.get("rope_type", r.get("type", "default"))
    if kind not in ("default", "linear", "llama3", "longrope", "su", "yarn"):
        raise ValueError("unknown rope type")
    if kind in ("linear", "llama3", "yarn"):
        _positive(r.get("factor"), "factor", integer=False, minimum=0)
    if kind in ("llama3", "yarn", "longrope", "su"):
        _positive(r.get("original_max_position_embeddings"), "original context", minimum=2)
    for k in ("beta_fast", "beta_slow", "low_freq_factor", "high_freq_factor", "attention_factor"):
        if k in r:
            _positive(r[k], k, integer=False)
    if kind == "llama3" and not 0 < r.get("low_freq_factor", 0) < r.get("high_freq_factor", 0):
        raise ValueError("invalid llama3 frequencies")
    if kind == "yarn" and (p["rope_theta"] <= 1 or r.get("beta_slow", 1) >= r.get("beta_fast", 32)):
        raise ValueError("invalid YaRN ramp")
    if kind in ("longrope", "su"):
        for k in ("short_factor", "long_factor"):
            if not isinstance(r.get(k), (list, tuple)) or len(r[k]) != d // 2:
                raise ValueError(f"invalid {k} length")
            for v in r[k]:
                _positive(v, k, integer=False, minimum=0)


def _tiny(f, p):
    p.update(hidden_size=16, vocab_size=31, intermediate_size=24, head_dim=8)
    if f == "mamba2":
        p.update(num_heads=4, n_groups=2, state_size=3, chunk_size=3, intermediate_size=32)
        return
    p.update(num_attention_heads=2, num_key_value_heads=2 if f in ("olmo2", "cohere") else 1)
    if p.get("sliding_window"):
        p["sliding_window"] = 3
    if "num_experts_per_tok" in p:
        p["num_experts_per_tok"] = 2
        for k in ("num_experts", "num_local_experts", "n_routed_experts", "moe_intermediate_size",
                  "shared_expert_intermediate_size"):
            if p.get(k):
                p[k] = 6
    if f == "gpt_oss":
        p.update(hidden_size=32, intermediate_size=32)
    if f == "deepseek_v3":
        p.update(qk_nope_head_dim=4, qk_rope_head_dim=8, v_head_dim=3,
                 q_lora_rank=6 if p["q_lora_rank"] is not None else None, kv_lora_rank=5)
        if p["topk_method"] != "greedy":
            p.update(n_group=3, topk_group=2)
    if f in ("qwen3_next", _Q4):
        p.update(linear_num_key_heads=2, linear_num_value_heads=4,
                 linear_key_head_dim=4, linear_value_head_dim=3)
    if f == _Q4:
        p.update(rope_dim=4, index_heads=2, index_dim=4, budget=4, hc_rank=6)
    if f == _INK:
        p["sliding_window_size"] = 3
    if f == "phi3" and p.get("rope_scaling"):
        for k in ("long_factor", "short_factor"):
            p["rope_scaling"][k] = p["rope_scaling"][k][:int(4*p["partial_rotary_factor"])]


def parse_hf_config(raw: Mapping[str, object] | str | Path, *, max_layers: int | None = None,
                    tiny: bool = False) -> HFTextConfig:
    if isinstance(raw, (str, Path)):
        raw = json.loads(raw if isinstance(raw, str) and raw.lstrip().startswith("{")
                         else Path(raw).read_text(encoding="utf8"))
    if not isinstance(raw, Mapping) or not isinstance(raw.get("text_config", raw), Mapping):
        raise ValueError("expected a text configuration")
    data = dict(raw.get("text_config", raw))
    f = data.pop("model_type", None)
    v2 = f == "deepseek_v2"
    if v2:
        f = "deepseek_v3"
    if f == "qwen4":
        f = _Q4
    if f == "inkling2_loop":
        f = _INK
    if f not in FAMILIES:
        raise ValueError(f"unknown model_type {f!r}")
    if f in (_Q4, _INK, "gpt_oss"):
        aliases = dict(d_model="hidden_size", n_heads="num_attention_heads", kv_heads="num_key_value_heads",
                       top_k="num_experts_per_tok", experts_per_token="num_experts_per_tok",
                       layers="num_hidden_layers", num_layers="num_hidden_layers", vocab="vocab_size",
                       experts="num_experts", n_experts="n_routed_experts", expert_dim="intermediate_size",
                       H_k="linear_num_key_heads", H_v="linear_num_value_heads", D_k="linear_key_head_dim",
                       D_v="linear_value_head_dim", route_scale="routed_scaling_factor",
                       final_logit_softcap="final_logit_softcapping", mlp_gate_softcap="gate_cap",
                       mlp_up_softcap="up_cap")
        for k, dest in aliases.items():
            if k in data:
                data[dest] = data.pop(k)
        if f == _Q4 and "intermediate_size" in data:
            for k in ("moe_intermediate_size", "shared_expert_intermediate_size"):
                data.setdefault(k, data["intermediate_size"])
        if f == _INK and "loop_config" in data:
            loop = data.pop("loop_config")
            if not isinstance(loop, Mapping):
                raise ValueError("invalid loop_config")
            for k, v in zip(("loop_start", "loop_end", "loop_passes"), ("core_start", "core_end", "num_passes")):
                if v in loop:
                    data[k] = loop[v]
    defaults = dict(_DEEPSEEK_V2_DEFAULTS if v2 else _DEFAULTS[f])
    if "hidden_size" in data or "num_attention_heads" in data:
        # Real checkpoints must not inherit snapshot-specific head_dim, RoPE
        # scaling, sliding windows, or QK-norm flags from _DEFAULTS.
        if "head_dim" not in data and f not in ("mamba2", "deepseek_v3", "gemma2", "gemma3_text", "qwen3_next", _Q4, "gpt_oss"):
            defaults.pop("head_dim", None)
        if "num_key_value_heads" not in data and f != "mamba2":
            defaults.pop("num_key_value_heads", None)
        if "rope_scaling" not in data:
            defaults["rope_scaling"] = None
        if "sliding_window" not in data and f in ("mistral", "qwen2", "qwen3", "qwen3_moe", "mixtral", "phi3"):
            defaults["sliding_window"] = None
        if "use_qk_norm" not in data and f == "cohere":
            defaults["use_qk_norm"] = False
    p = {**defaults, **data}
    p["tie_word_embeddings"] = data.get("tie_word_embeddings", raw.get("tie_word_embeddings",
                                                                      p.get("tie_word_embeddings", False)))
    p.setdefault("attention_bias", f == "qwen2")
    p.setdefault("rms_norm_eps", p.get("layer_norm_eps", p.get("layer_norm_epsilon", 1e-6)))
    _positive(p["num_hidden_layers"], "num_hidden_layers")
    if f != "mamba2":
        _positive(p["num_attention_heads"], "num_attention_heads")
        _positive(p["hidden_size"], "hidden_size")
        p.setdefault("num_key_value_heads", p["num_attention_heads"])
        p.setdefault("head_dim", p["hidden_size"] // p["num_attention_heads"])
        p.setdefault("rope_theta", 10000.)
    if p.get("rope_scaling") is not None:
        if not isinstance(p["rope_scaling"], Mapping):
            raise ValueError("invalid rope_scaling")
        r = p["rope_scaling"] = dict(p["rope_scaling"])
        if f == "gpt_oss":
            r.setdefault("truncate", False)
        if type(r.get("truncate", True)) is not bool:
            raise ValueError("invalid YaRN truncate")
        if "initial_context_length" in r or "original_max_position_embeddings" in p:
            r.setdefault("original_max_position_embeddings",
                         r.get("initial_context_length", p.get("original_max_position_embeddings")))
    if p.get("layer_types") is not None and not isinstance(p["layer_types"], (tuple, list)):
        raise ValueError("invalid layer_types")
    _validate(f, p)
    if f == "mamba2":
        archs = data.get("architectures") or raw.get("architectures") or ()
        if isinstance(archs, (tuple, list)) and "Mamba2ForCausalLM" in archs:
            # HF Mamba2Mixer ignores config.norm_before_gate and always applies
            # SiLU(gate) before grouped RMSNorm (norm_before_gate=False).
            p["norm_before_gate"] = False
    if tiny:
        _tiny(f, p)
    if max_layers is not None:
        _positive(max_layers, "max_layers")
        p["num_hidden_layers"] = min(p["num_hidden_layers"], max_layers)
        if f == _INK:
            p["loop_end"] = min(p["loop_end"], p["num_hidden_layers"])
            if p["loop_start"] >= p["loop_end"]:
                p.update(loop_start=0, loop_passes=1)
        if p.get("layer_types") is not None:
            p["layer_types"] = p["layer_types"][:p["num_hidden_layers"]]
    if tiny:
        _validate(f, p)
    length = p["num_hidden_layers"]
    if p.get("layer_types") is None:
        if f in (_Q4, "qwen3_next"):
            p["layer_types"] = ["linear_attention" if (i+1) % p["full_attention_interval"]
                                else "full_attention" for i in range(length)]
        elif f == "gpt_oss":
            p["layer_types"] = ["full_attention" if i % 2 else "sliding_attention" for i in range(length)]
    if p.get("layer_types") is not None:
        allowed = {"full_attention", "linear_attention" if f in (_Q4, "qwen3_next") else "sliding_attention"}
        kinds = p["layer_types"]
        if (not isinstance(kinds, (tuple, list)) or len(kinds) != length
                or any(type(k) is not str or k not in allowed for k in kinds)
                or ("sliding_attention" in kinds and not p.get("sliding_window"))):
            raise ValueError("invalid layer_types")
    return HFTextConfig(f, p)


def default_hf_config(model_type: str, *, max_layers: int | None = None,
                      tiny: bool = False) -> dict[str, object]:
    return parse_hf_config({"model_type": model_type}, max_layers=max_layers, tiny=tiny).to_dict()


def _experts(p):
    return p.get("num_experts") or p.get("n_routed_experts") or p.get("num_local_experts", 0)


def expert_count(params: Mapping[str, object], layer_idx: int) -> int:
    if (layer_idx < params.get("first_k_dense_replace", 0) or layer_idx in params.get("mlp_only_layers", ())
            or (layer_idx+1) % params.get("decoder_sparse_step", 1) or layer_idx % params.get("moe_layer_freq", 1)):
        return 0
    return _experts(params)


def _order(p):
    if "loop_passes" not in p:
        return tuple(range(p["num_hidden_layers"]))
    a, b = p["loop_start"], p["loop_end"]
    return tuple(range(a)) + tuple(range(a, b))*p["loop_passes"] + tuple(range(b, p["num_hidden_layers"]))


def _hc_shapes(p, name):
    h, s, r = p["hidden_size"], p["streams"], p["hc_rank"]
    shapes = {name+".hc_norm.weight": (s*h,), name+".down": (r, s*h), name+".up": (s*h, r)}
    if name != "mixer":
        shapes[name+".block_inject"] = (s, s*h)
    return shapes


def _layer_shapes(c, i):
    p, f = c.params, c.model_type
    h, d, width = p["hidden_size"], p["head_dim"], p["intermediate_size"]
    keys = {}

    def weight(name, *shape, bias=False):
        keys[name+".weight"] = shape
        if bias:
            keys[name+".bias"] = (shape[0],)

    def ff(base, size, bias=False):
        weight(base+"gate_proj", size, h, bias=bias)
        weight(base+"up_proj", size, h, bias=bias)
        weight(base+"down_proj", h, size, bias=bias)

    if f == "mamba2":
        n = p["num_heads"]
        channels = n*d + 2*p["n_groups"]*p["state_size"]
        weight("norm", h)
        weight("mixer.in_proj", channels+n*d+n, h, bias=p["use_bias"])
        weight("mixer.conv1d", channels, 1, p["conv_kernel"], bias=p["use_conv_bias"])
        weight("mixer.norm", n*d)
        weight("mixer.out_proj", h, n*d, bias=p["use_bias"])
        for k in ("A_log", "D", "dt_bias"):
            keys["mixer."+k] = (n,)
        return keys
    heads, kv = p["num_attention_heads"], p["num_key_value_heads"]
    e = expert_count(p, i)
    a = "self_attn."
    if f == _INK:
        weight("attention_norm", h)
        weight("mlp_norm", h)
        if p["loop_start"] <= i < p["loop_end"] and p["loop_passes"] > 1:
            weight("down_gate", 64, h)
            weight("up_gate", h, 64)
        weight(a+"qkv_split_ogate", 2*(heads+kv)*d+17*heads, h)
        weight(a+"relative", p["sliding_window_size"], 16)
        weight(a+"o_proj", h, heads*d)
        if i % 6 == 5:
            weight(a+"kv_taps", 8*kv, h)
        for k, size in (("key", kv*d), ("value", kv*d), ("output", h), ("mlp", h)):
            weight(k+"_conv", 4, size)
            if i % 6 != 5 or k in ("output", "mlp"):
                keys[k+"_conv.bias"] = (size,)
        weight("mlp.gate", e, h, bias=True)
        keys["mlp.experts.gate_up_proj"] = (e, 2*width, h)
        keys["mlp.experts.down_proj"] = (e, h, width)
        return keys
    if f == _Q4:
        for label in ("attn_hc", "mlp_hc"):
            keys.update(_hc_shapes(p, label))
    else:
        if f != "olmo2":
            weight("input_layernorm", h)
        if f != "cohere":
            weight("post_attention_layernorm", h)
        if f.startswith("gemma"):
            weight("pre_feedforward_layernorm", h)
        if f.startswith("gemma") or f == "olmo2":
            weight("post_feedforward_layernorm", h)
    if p.get("layer_types") and p["layer_types"][i] == "linear_attention":
        n, v = p["linear_num_value_heads"], p["linear_value_head_dim"]
        k = p["linear_num_key_heads"] * p["linear_key_head_dim"]
        if f == _Q4:
            for key, size in (("qkv", 2*k+n*v), ("z", n*v), ("a", n), ("b", n)):
                weight("linear_attn."+key, size, h)
        else:
            weight("linear_attn.in_proj_qkvz", 2*(k+n*v), h)
            weight("linear_attn.in_proj_ba", 2*n, h)
        weight("linear_attn.conv1d", 2*k+n*v, 1, p["linear_conv_kernel_dim"])
        weight("linear_attn.norm", v)
        weight("linear_attn.out_proj", h, n*v)
        for key in ("A_log", "dt_bias"):
            keys["linear_attn."+key] = (n,)
    elif f == "deepseek_v3":
        q, r = p["q_lora_rank"], p["kv_lora_rank"]
        nr, ro, v = p["qk_nope_head_dim"], p["qk_rope_head_dim"], p["v_head_dim"]
        bias = p["attention_bias"]
        if q is None:
            weight(a+"q_proj", heads*(nr+ro), h, bias=bias)
        else:
            weight(a+"q_a_proj", q, h, bias=bias)
            weight(a+"q_a_layernorm", q)
            weight(a+"q_b_proj", heads*(nr+ro), q)
        weight(a+"kv_a_proj_with_mqa", r+ro, h, bias=bias)
        weight(a+"kv_a_layernorm", r)
        weight(a+"kv_b_proj", heads*(nr+v), r)
        weight(a+"o_proj", h, heads*v, bias=bias)
    else:
        bias = p["attention_bias"]
        if f == "phi3":
            weight(a+"qkv_proj", (heads+2*kv)*d, h, bias=bias)
        else:
            for label, count in zip("qkv", (heads, kv, kv)):
                double = label == "q" and f in ("qwen3_next", _Q4)
                key = "q_gate" if double and f == _Q4 else label
                weight(a+key+"_proj", count*d*(2 if double else 1), h, bias=bias)
        weight(a+"o_proj", h, heads*d, bias=bias and f != "qwen2")
        for label, count in zip("qk", (heads, kv)):
            if f in ("qwen3", "qwen3_moe", "gemma3_text", "qwen3_next", "olmo2", _Q4):
                weight(a+label+"_norm", count*d if f == "olmo2" else d)
            if f == "cohere" and p["use_qk_norm"]:
                weight(a+label+"_norm", count, d)
        if f == _Q4:
            weight(a+"index_qk", (p["index_heads"]+1)*p["index_dim"], h)
            for label in ("index_q", "index_k"):
                weight(a+label+"_norm", p["index_dim"])
        if f == "gpt_oss":
            keys[a+"sinks"] = (heads,)
    if f == "phi3":
        weight("mlp.gate_up_proj", 2*width, h, bias=p.get("mlp_bias"))
        weight("mlp.down_proj", h, width, bias=p.get("mlp_bias"))
    elif f == "gpt_oss":
        weight("mlp.router", e, h, bias=True)
        for k, out, inp in (("gate_up_proj", 2*width, h), ("down_proj", h, width)):
            base = "mlp.experts."+k
            keys[base+"_bias"] = (e, out)
            if p["mxfp4"]:
                keys[base+"_blocks"] = (e, out, inp//32, 16)
                keys[base+"_scales"] = (e, out, inp//32)
            else:
                keys[base] = (e, inp, out)
    elif e:
        mix = f == "mixtral"
        base = "block_sparse_moe." if mix else "mlp."
        weight(base+"gate", e, h)
        for j in range(e):
            name = base+f"experts.{j}."
            if mix:
                weight(name+"w1", width, h)
                weight(name+"w2", h, width)
                weight(name+"w3", width, h)
            else:
                ff(name, p["moe_intermediate_size"])
        if f == "deepseek_v3" and p["n_shared_experts"]:
            ff("mlp.shared_experts.", p["n_shared_experts"]*p["moe_intermediate_size"])
        if f == "deepseek_v3" and p["topk_method"] == "noaux_tc":
            keys["mlp.gate.e_score_correction_bias"] = (e,)
        if f in ("qwen3_next", _Q4) and p.get("shared_expert_intermediate_size"):
            ff("mlp.shared_expert.", p["shared_expert_intermediate_size"])
            weight("mlp.shared_expert_gate", 1, h)
    else:
        ff("mlp.", width, p.get("mlp_bias"))
    return keys


def expected_weight_shapes(config: HFTextConfig | Mapping[str, object], *,
                           mxfp4: bool | None = None) -> dict[str, tuple[int, ...]]:
    c = config if isinstance(config, HFTextConfig) else parse_hf_config(config)
    if mxfp4 is not None and c.model_type == "gpt_oss":
        c = parse_hf_config(dict(c.to_dict(), mxfp4=mxfp4))
    p, f = c.params, c.model_type
    root = "language_model.model." if f == "gemma3_text" else "backbone." if f == "mamba2" else "model."
    emb = (p["vocab_size"], p["hidden_size"])
    keys = {root+("embeddings.weight" if f == "mamba2" else "embed_tokens.weight"): emb}
    if f == _Q4:
        keys.update((root+k, shape) for k, shape in _hc_shapes(p, "mixer").items())
    else:
        keys[root+("norm_f.weight" if f == "mamba2" else "norm.weight")] = (p["hidden_size"],)
    if not p["tie_word_embeddings"]:
        keys["lm_head.weight"] = emb
    if f == _INK:
        for v in range(len(_order(p))):
            keys[root+f"visits.{v}.query"] = (p["hidden_size"],)
    for i in range(p["num_hidden_layers"]):
        prefix = root+f"layers.{i}."
        keys.update((prefix+k, shape) for k, shape in _layer_shapes(c, i).items())
    return keys
