"""Qwen3 sparse affine Q4 checkpoint and measured dispatch policy."""


def moe_config(raw):
    if (raw.get("mlp_only_layers") or raw.get("decoder_sparse_step", 1) != 1
            or raw.get("shared_expert") or raw.get("shared_expert_intermediate_size")
            or raw.get("num_shared_experts")):
        raise ValueError("expected uniform Qwen3 MoE layers without a shared expert")
    return {key: raw[key] for key in ("num_experts", "num_experts_per_tok",
                                      "moe_intermediate_size", "norm_topk_prob")}


def validate_moe(c):
    if (type(c.num_experts) is not int or type(c.num_experts_per_tok) is not int
            or (c.num_experts, c.num_experts_per_tok) != (128, 8)
            or c.shared_expert or c.norm_topk_prob is not True
            or type(c.moe_intermediate_size) is not int or c.moe_intermediate_size <= 0
            or c.moe_intermediate_size % 64 or c.hidden_size % 64):
        raise ValueError("expected normalized top-8 of 128 stacked Q4 experts, aligned to 64")


def expert_layout(c, prefix, plane):
    # Keep the exporter's [expert, output, input] strides. Family offsets can
    # exceed UINT32_MAX and are applied to GPU addresses at bind time.
    for proj in ("gate", "up", "down"):
        rows, cols = c.moe_intermediate_size, c.hidden_size
        if proj == "down":
            rows, cols = cols, rows
        name = f"{prefix}switch_mlp.{proj}_proj."
        for suffix, dtype, width in (("weight", "U32", cols // 8),
                                     ("scales", "BF16", cols // 64),
                                     ("biases", "BF16", cols // 64)):
            plane("experts_" + proj, dtype, [(name + suffix, (c.num_experts, rows, width))])


DEFAULT_GROUPED_MIN_ROWS = 4


def select_dispatch(mode, rows, grouped_min_rows=DEFAULT_GROUPED_MIN_ROWS):
    """Route Qwen3 MoE rows using measured M5U crossover (gather at B=1, grouped indirect at >=4)."""
    if mode not in ("auto", "gather", "grouped_indirect"):
        raise ValueError("invalid moe_dispatch")
    if grouped_min_rows is not None and (type(grouped_min_rows) is not int or grouped_min_rows < 2):
        raise ValueError("grouped_min_rows must be at least 2")
    if mode != "auto":
        return mode
    if grouped_min_rows is not None and rows >= grouped_min_rows:
        return "grouped_indirect"
    return "gather"
