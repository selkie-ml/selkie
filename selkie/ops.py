"""Closed intrinsic vocabulary. Calls describe effects and never accept source text.

Arithmetic and synchronization are separate. A cross-SIMD exchange has a producer,
a TG fence in the recipe, and a consumer. The fixed lowerings live in msl_emit.
"""
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Literal

from .contracts import OrderPolicy
from .rope import rope_spec_from_op


def rope_spec_from_node(node, *, default_layout=None):
    """Decode companion metadata without extending the verified attribute ABI."""
    if node.op is not OpKind.PositionalEncode:
        raise ValueError("expected PositionalEncode")
    return rope_spec_from_op(node, default_layout=default_layout)


@dataclass(frozen=True)
class IntrinsicCall:
    name: str
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    collective: str = "none"
    rounding: str = "none"


@dataclass(frozen=True)
class Intrinsic:
    name: str
    collective: Literal["none", "simd", "tg"] = "none"
    rounding: Literal["none", "bf16"] = "none"

    def __call__(self, reads: tuple[str, ...] = (), writes: tuple[str, ...] = ()) -> IntrinsicCall:
        return IntrinsicCall(self.name, reads, writes, self.collective, self.rounding)


# Primitive operations. The packed dot widens E2M1 before the dot, multiplies
# by E4M3 scales in FP32, then applies 16384/2688 only after the shuffle tree.
matmul2d = Intrinsic("matmul2d", "tg")
nvfp4_dot16 = Intrinsic("nvfp4_dot16")
simd_sum = Intrinsic("simd_sum", "simd")
simd_shuffle_xor = Intrinsic("simd_shuffle_xor", "simd")
simd_shuffle_down = Intrinsic("simd_shuffle_down", "simd")
fp8_unpack = Intrinsic("fp8_unpack")
fp8_pack = Intrinsic("fp8_pack")
rotate128 = Intrinsic("rotate128", "simd")
online_softmax_update = Intrinsic("online_softmax_update", "simd")
bitonic_split4 = Intrinsic("bitonic_split4", "simd")
bf16_round = Intrinsic("bf16_round", rounding="bf16")

_PRIMITIVES = (matmul2d, nvfp4_dot16, simd_sum, simd_shuffle_xor, simd_shuffle_down, fp8_unpack, fp8_pack,
               rotate128, online_softmax_update, bitonic_split4, bf16_round)
_COMPOSITES = (
    Intrinsic("nax_i8", "tg"), Intrinsic("nax_i4", "tg"),
    Intrinsic("dyn_taps", "simd"), Intrinsic("dequant", rounding="bf16"),
    Intrinsic("lag_conv", rounding="bf16"), Intrinsic("query_scale", "simd", "bf16"),
    Intrinsic("kv_pack", "simd", "bf16"), Intrinsic("lm_scores"), Intrinsic("lm_reduce", "simd"),
    Intrinsic("sum_partials"), Intrinsic("atomic_add_acq_rel"),
    Intrinsic("route_logits", "simd"), Intrinsic("route_select", "simd"),
    Intrinsic("route_order", "simd"), Intrinsic("route_partition"), Intrinsic("stage_x"),
    Intrinsic("packed_dot", "simd", "bf16"), Intrinsic("reduce_topk", rounding="bf16"),
    Intrinsic("bitonic_half", "simd"), Intrinsic("bitonic_merge", "simd"),
    Intrinsic("work_priority"), Intrinsic("validate_partition", "simd"), Intrinsic("validate_lags"),
    Intrinsic("swiglu", rounding="bf16"), Intrinsic("hoist_rel"),
    Intrinsic("merge_softmax", "simd"), Intrinsic("quantize_row", "tg"),
)
CATALOG = MappingProxyType({op.name: op for op in (*_PRIMITIVES, *_COMPOSITES)})
INTRINSICS = frozenset(CATALOG)


class OpKind(Enum):
    EmbeddingLookup = "EmbeddingLookup"
    RMSNorm = "RMSNorm"
    Linear = "Linear"
    PositionalEncode = "PositionalEncode"
    CausalConv = "CausalConv"
    KVQuantCommit = "KVQuantCommit"
    GQAAttention = "GQAAttention"
    CrossBlockMix = "CrossBlockMix"
    GatedLowRankMix = "GatedLowRankMix"
    TopKRouter = "TopKRouter"
    GroupedMoE = "GroupedMoE"
    ElementwiseAct = "ElementwiseAct"
    RowReduce = "RowReduce"
    RecurrentCell = "RecurrentCell"
    ShortlistGather = "ShortlistGather"
    StochasticSelect = "StochasticSelect"
    TreeVerifyCommit = "TreeVerifyCommit"
    DeferredCarrier = "DeferredCarrier"
    JoinReduce = "JoinReduce"
    RegionEpoch = "RegionEpoch"
    GatedDeltaNet = "GatedDeltaNet"
    SparseIndexerAttention = "SparseIndexerAttention"
    HyperConnection = "HyperConnection"
    CustomOp = "CustomOp"


REDUCTION_RULES = MappingProxyType({
    "max_abs_bits": OrderPolicy.EXACT,
    "argmax_pair": OrderPolicy.EXACT,
    "sum_sq": OrderPolicy.ORDERED,
    "lse": OrderPolicy.ORDERED,
    "softmax": OrderPolicy.ORDERED,
    "dot": OrderPolicy.ORDERED,
})

V1_OP_ATTR_SCHEMAS = MappingProxyType({
    OpKind.EmbeddingLookup: frozenset(("vocab", "d", "codec")),
    OpKind.RMSNorm: frozenset(("dim", "eps", "per_head", "rot128", "defer_peak")),
    OpKind.Linear: frozenset(("codec", "rot128", "segments", "softcap", "bias")),
    OpKind.PositionalEncode: frozenset(("mode", "theta", "scaling", "q_scale")),
    OpKind.CausalConv: frozenset(("taps", "dynamic_taps", "tree_mode", "bias", "res")),
    OpKind.KVQuantCommit: frozenset(("codec", "ring_cap", "tree_path")),
    OpKind.GQAAttention: frozenset(("H", "KV", "HD", "window", "rel", "sinks", "o_gate", "tree", "kv_codec")),
    OpKind.CrossBlockMix: frozenset(("mode", "S")),
    OpKind.GatedLowRankMix: frozenset(("rank", "act", "residual_blend")),
    OpKind.TopKRouter: frozenset(("E", "K", "norm", "scale", "lpt")),
    OpKind.GroupedMoE: frozenset(("E", "K", "f", "codec", "gate_cap", "up_cap", "fused_conv")),
    OpKind.ElementwiseAct: frozenset(("op", "gate_cap", "up_cap")),
    OpKind.RowReduce: frozenset(("monoid", "order")),
    OpKind.RecurrentCell: frozenset(("kind", "state_dim")),
    OpKind.ShortlistGather: frozenset(("static_n", "ring_n", "sparse_rows")),
    OpKind.StochasticSelect: frozenset(("mode", "temperature", "top_p")),
    OpKind.TreeVerifyCommit: frozenset(("max_M", "coupled")),
    OpKind.DeferredCarrier: frozenset(("payload", "partial_monoid", "slice_dep", "g2_guard")),
    OpKind.JoinReduce: frozenset(("mode", "fanin", "slots")),
    OpKind.RegionEpoch: frozenset(("mode", "disjoint_effects")),
})

V1_DEFAULTS = MappingProxyType({
    OpKind.RMSNorm: MappingProxyType(dict(scale_offset=0., group_size=0, gate="none",
                                         bf16_before_scale=False)),
    OpKind.CausalConv: MappingProxyType(dict(dilation=1, act="none", tap_order="reverse")),
    OpKind.PositionalEncode: MappingProxyType(dict(head_dim=0, rotary_dim=0)),
})

OP_ATTR_SCHEMAS = MappingProxyType({
    **{op: keys.union(V1_DEFAULTS.get(op, ())) for op, keys in V1_OP_ATTR_SCHEMAS.items()},
    OpKind.GatedDeltaNet: frozenset(("H_k", "H_v", "D_k", "D_v", "eps", "chunk_c", "tree")),
    OpKind.SparseIndexerAttention: frozenset((
        "H", "KV", "HD", "index_heads", "index_dim", "block_size", "budget",
        "rope_dim", "theta", "eps", "o_gate", "kv_codec", "tree",
    )),
    OpKind.HyperConnection: frozenset(("mode", "C", "d", "rank")),
    OpKind.CustomOp: frozenset(("op_type",)),
})


def normalize_op_attrs(kind, attrs, schema_version):
    """Supply legacy defaults without mutating serialized attributes.

    The graph verifier checks exact keys and ordering. Standalone numerical
    fixtures may supply a subset of the attributes used by a single op.
    """
    if type(schema_version) is not int or schema_version not in (1, 2):
        raise ValueError("Unknown model schema version")
    schemas = V1_OP_ATTR_SCHEMAS if schema_version == 1 else OP_ATTR_SCHEMAS
    values = dict(attrs)
    if kind is OpKind.CustomOp and schema_version == 2:
        if not isinstance(values.get("op_type"), str) or not values["op_type"].strip():
            raise ValueError("CustomOp requires op_type")
        return values
    if kind not in schemas or values.keys() - schemas[kind]:
        raise ValueError("Unknown operation or attribute")
    if schema_version == 1:
        return {**V1_DEFAULTS.get(kind, {}), **values}
    return values
