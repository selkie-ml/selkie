"""Digestible Tier-0 epilogue contracts for the closed CoreIR algebra."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import math
import re
from typing import Any

from ..contracts import VerificationError
from ..quality_uplift import (
    EpilogueAttrs, TransformManifest, epilogue_attrs_from_manifest, validate_quality_policy,
)
from ..weight_bundle import is_moe_router_tensor
from .ir import CoreGraph, CoreOp, graph_digest


CLOSED_CORE_OP_COUNT = 22
MAX_RES_FP32_CHUNK = 2048
MAX_RES_FP32_SCRATCH_BYTES = 32 * 1024 * 1024
EPILOGUE_ATTRS_KEY = "wave63.epilogue_attrs"
TRANSFORM_MANIFEST_KEY = "wave63.transform_manifest"
PRECISION_CONTRACT_KEY = "wave63.precision_contract"
R1_TOPK_SPEC_KEY = "wave63.r1_topk_lmhead_q8"
_KEYS = (EPILOGUE_ATTRS_KEY, TRANSFORM_MANIFEST_KEY, PRECISION_CONTRACT_KEY, R1_TOPK_SPEC_KEY)
_MANIFEST_TENSOR_DTYPES = {
    "smooth_s": "float32",
    "gamma_fp32": "float32",
    "kv_s_paired": "float16",
}
_VALID_REGIMES = frozenset({"W4A16", "W4A8", "W8A8", "A8_all"})
_FP32_ALIASES = frozenset({"f32", "fp32", "float32"})
_BF16_ALIASES = frozenset({"bf16", "bfloat16"})
_ROUTER_POSITIVE_ROLES = frozenset({"moe_router", "moe_router_bias", "moe_router_correction"})
_ROUTER_DTYPE_FIELDS = (
    "router_compute_dtype", "router_accum_dtype", "router_logits_dtype",
    "router_score_dtype", "router_topk_dtype",
)
_FLOAT_DTYPES = frozenset({
    "f16", "fp16", "float16", "half",
    "bf16", "bfloat16", "bfloat",
    "f32", "fp32", "float32",
    "f64", "fp64", "float64",
    "e4m3fn", "e4m3fnuz", "e5m2", "fp8",
    "tf32", "tfloat32",
})
_NON_INDEX_INT_DTYPES = frozenset({"i4", "u4", "int4", "uint4", "i8", "u8", "int8", "uint8"})


@dataclass(frozen=True, slots=True)
class PrecisionContract:
    rstd_dtype: str = "f32"
    rope_dtype: str = "f32"
    lse_dtype: str = "f32"
    gamma_fold_dtype: str = "f32"
    residual_dtype: str = "f32"
    hidden_dim: int = 4096
    flash_attn_inner_loop_modified: bool = False
    flash_attn_vgpr_delta: int = 0
    router_weight_dtype: str = "f32"
    router_compute_dtype: str = "f32"
    router_accum_dtype: str = "f32"
    router_logits_dtype: str = "f32"
    router_score_dtype: str = "f32"
    router_topk_dtype: str = "f32"
    allow_bf16_router_weights: bool = False

    def __post_init__(self):
        if type(self.hidden_dim) is not int or self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        if type(self.flash_attn_vgpr_delta) is not int:
            raise ValueError("flash_attn_vgpr_delta must be an integer")
        if type(self.flash_attn_inner_loop_modified) is not bool:
            raise ValueError("flash_attn_inner_loop_modified must be boolean")
        if type(self.allow_bf16_router_weights) is not bool:
            raise ValueError("allow_bf16_router_weights must be boolean")

    def scratch_bytes(self, chunk_size: int) -> int:
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        return chunk_size * self.hidden_dim * 4


@dataclass(frozen=True, slots=True)
class R1TopKEpilogueSpec:
    enabled: bool = True
    top_k: int = 8
    base_format: str = "Q4_G64"
    residual_format: str = "Q8_G64"
    mode: str = "overwrite_q8"
    group_size: int = 64
    hidden_dim: int = 4096
    vocab_size: int = 151936
    trigger_tau: float = 0.0
    hysteresis_gamma: float = 0.0
    stateless: bool = True
    prefix_deterministic: bool = True

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be boolean")
        if (type(self.top_k) is not int or type(self.vocab_size) is not int
                or not 1 <= self.top_k <= self.vocab_size):
            raise ValueError("top_k must be an integer in [1, vocab_size]")
        if type(self.group_size) is not int or self.group_size != 64:
            raise ValueError("Q8_G64 requires group_size=64")
        if type(self.hidden_dim) is not int or self.hidden_dim <= 0 or self.hidden_dim % self.group_size:
            raise ValueError("hidden_dim must be a positive multiple of group_size")
        if self.base_format != "Q4_G64" or self.residual_format != "Q8_G64":
            raise ValueError("expected Q4_G64 base_format and Q8_G64 residual_format")
        if type(self.mode) is not str or self.mode not in ("overwrite_q8", "delta_q8"):
            raise ValueError("mode must be overwrite_q8 or delta_q8")
        for name in ("trigger_tau", "hysteresis_gamma"):
            value = getattr(self, name)
            if type(value) not in (float, int) or value < 0 or not math.isfinite(value):
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("stateless", "prefix_deterministic"):
            flag = getattr(self, name)
            if type(flag) is not bool or self.enabled and not flag:
                raise ValueError(f"R1_topK requires {name}=True")

    @property
    def row_bytes_q8_g64(self) -> int:
        return self.hidden_dim + self.hidden_dim // self.group_size * 2

    @property
    def topk_read_bytes(self) -> int:
        return self.top_k * self.row_bytes_q8_g64 if self.enabled else 0


def to_canonical_tuple(obj):
    """Sort mapping pairs and tag sequences to distinguish even empty containers."""
    if type(obj) is dict:
        if any(type(k) is not str for k in obj):
            raise ValueError("annotation keys must be strings")
        return tuple((k, to_canonical_tuple(obj[k])) for k in sorted(obj))
    if type(obj) in (list, tuple):
        return (type(obj).__name__, tuple(map(to_canonical_tuple, obj)))
    if type(obj) in (str, int, bool, type(None)) or type(obj) is float and math.isfinite(obj):
        return obj
    raise ValueError(f"unsupported or nonfinite annotation value {obj!r}")


def from_canonical_tuple(data):
    if type(data) is not tuple:
        if type(data) in (dict, list):
            raise ValueError("mutable annotation")
        return to_canonical_tuple(data)
    if len(data) == 2 and data[0] in ("list", "tuple") and type(data[1]) is tuple:
        items = map(from_canonical_tuple, data[1])
        return list(items) if data[0] == "list" else tuple(items)
    out = {}
    previous = None
    for pair in data:
        if (type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str
                or previous is not None and pair[0] <= previous):
            raise ValueError("expected sorted unique annotation pairs")
        previous = pair[0]
        out[previous] = from_canonical_tuple(pair[1])
    return out


def attach_quality_epilogue(graph: CoreGraph, manifest: TransformManifest,
                            attrs: EpilogueAttrs | None = None, *,
                            precision: PrecisionContract | None = None,
                            r1_topk: R1TopKEpilogueSpec | None = None,
                            overwrite: bool = False) -> CoreGraph:
    """Replace the quality annotations as a unit, preserving all unrelated annotations."""
    kept = tuple(pair for pair in graph.annotations if pair[0] not in _KEYS)
    if not overwrite and len(kept) != len(graph.annotations):
        raise ValueError("duplicate quality epilogue annotation")
    payload = {
        TRANSFORM_MANIFEST_KEY: manifest.to_metadata_dict(),
        EPILOGUE_ATTRS_KEY: asdict(epilogue_attrs_from_manifest(manifest) if attrs is None else attrs),
        PRECISION_CONTRACT_KEY: asdict(PrecisionContract() if precision is None else precision),
    }
    if r1_topk is not None:
        payload[R1_TOPK_SPEC_KEY] = asdict(r1_topk)
    attached = replace(graph, annotations=kept + to_canonical_tuple(payload))
    graph_digest(attached)
    return attached


def _validate_manifest_meta(meta: dict[str, Any]) -> None:
    for key in ("bundle_sha256", "cal_sha256", "spec_sha256", "content_sha256"):
        if type(meta.get(key)) is not str or not re.fullmatch("[0-9a-f]{64}", meta[key]):
            raise ValueError(f"invalid manifest {key}")
    if type(meta.get("res_fp32_chunk")) is not int:
        raise ValueError("invalid res_fp32_chunk in transform manifest metadata")
    if (type(meta.get("schema_version")) is not int or meta["schema_version"] < 1
            or type(meta.get("lsq_enabled")) is not bool
            or type(meta.get("fp32_master_residual")) is not bool
            or type(meta.get("quant_regime")) is not str
            or meta["quant_regime"] not in _VALID_REGIMES
            or type(meta.get("kv_mode")) is not str
            or meta["kv_mode"] not in ("paired_smooth", "fwht_b64")
            or type(meta.get("tensors")) is not dict):
        raise ValueError("invalid transform manifest metadata")
    layers = None
    tensors = meta["tensors"]
    for name, tensor in tensors.items():
        expected_dtype = _MANIFEST_TENSOR_DTYPES.get(name)
        if expected_dtype is None:
            raise ValueError(f"unexpected manifest tensor {name}")
        if (not isinstance(tensor, dict)
                or type(tensor.get("sha256")) is not str
                or not re.fullmatch("[0-9a-f]{64}", tensor["sha256"])
                or not isinstance(tensor.get("shape"), list) or len(tensor["shape"]) != 3
                or any(type(d) is not int or d < 1 for d in tensor["shape"])
                or tensor.get("dtype") != expected_dtype):
            raise ValueError(f"invalid manifest tensor {name}")
        if layers is not None and tensor["shape"][0] != layers:
            raise ValueError(f"inconsistent layer counts in manifest tensor {name}")
        layers = tensor["shape"][0]
    if "gamma_fp32" in tensors:
        gshape = tensors["gamma_fp32"]["shape"]
        if gshape[1] != 2:
            raise ValueError("gamma_fp32 must have shape [L, 2, D]")
        if "smooth_s" in tensors and gshape[2] != tensors["smooth_s"]["shape"][2]:
            raise ValueError("gamma_fp32 hidden dim must match smooth_s hidden dim")


_LEGACY_PRECISION_FIELDS = frozenset({
    "rstd_dtype", "rope_dtype", "lse_dtype", "gamma_fold_dtype", "residual_dtype",
    "hidden_dim", "flash_attn_inner_loop_modified", "flash_attn_vgpr_delta",
})


def extract_quality_epilogue(graph: CoreGraph) -> dict[str, Any]:
    payload = {}
    for key, data in graph.annotations:
        if key in _KEYS:
            if key in payload:
                raise ValueError(f"duplicate {key}")
            payload[key] = from_canonical_tuple(data)
            if not isinstance(payload[key], dict):
                raise ValueError(f"expected mapping for {key}")
    for key in _KEYS[:-1]:
        if key not in payload:
            raise ValueError(f"missing {key}")
    meta = payload[TRANSFORM_MANIFEST_KEY]
    _validate_manifest_meta(meta)

    def contract(key, cls):
        # Accept exact Wave-63 PrecisionContract (migrating router fields to strict f32 defaults),
        # while still rejecting any partially missing or unknown field.
        keys = payload[key].keys()
        expected = {f.name for f in fields(cls)}
        if keys != expected and not (cls is PrecisionContract and keys == _LEGACY_PRECISION_FIELDS):
            raise ValueError(f"invalid fields in {key}")
        return cls(**payload[key])

    return dict(manifest_meta=meta,
                attrs=contract(EPILOGUE_ATTRS_KEY, EpilogueAttrs),
                precision=contract(PRECISION_CONTRACT_KEY, PrecisionContract),
                r1_topk=contract(R1_TOPK_SPEC_KEY, R1TopKEpilogueSpec)
                if R1_TOPK_SPEC_KEY in payload else None)


@dataclass(frozen=True, slots=True)
class QualityEpilogueReport:
    ok: bool
    graph_digest: str
    core_op_count: int
    res_fp32_chunk: int
    scratch_bytes: int
    flash_attn_vgpr_delta: int
    kv_mode: str
    q_rope_mul_s: bool
    k_pack_op: str
    r1_topk_enabled: bool
    r1_topk_k: int
    r1_topk_read_bytes: int
    checks: tuple[str, ...]
    violations: tuple[str, ...]
    manifest_authenticated: bool = False


_FLASH = ("flash_attn", "flash_attention", "attn_inner", "wgmma_attn", "fa_inner",
          "gqa_attention", "gqaattention")
_PACK_BOOL_FLAGS = ("kv_k_smooth", "paired_dyadic_div", "q_rope_mul_s", "kv_fwht_b64")
_FORBIDDEN_FLASH_OPS = frozenset({
    "paired_dyadic_div", "paired_smooth", "fwht_b64", "kv_fwht_b64",
    "kv_k_smooth", "fwht_b128", "rfwht_b128",
})
_R1 = ("r1_topk", "r1_top_k", "lmhead_q8", "lm_head_q8")
_R1_BOOL_STATE = ("rolling_quantile", "episode_quantile", "stateful", "mutable_state")
_FP32_TAGS = ("rstd", "rope", "lse", "gamma_fold")
_FP32_RE = re.compile(r"(?<![a-z0-9])(rstd|rope|lse|gamma_fold)(?![a-z0-9])")
_ID_KEYS = frozenset({"op", "kind", "stage", "tag", "name", "mode", "source_op_kind"})
_DTYPE_KEY_RE = re.compile(
    r"^(?:(?:compute|out|output|accum|accumulator|acc)_)?(?:dtype|precision)$"
)
_POLICY = ("transform_op", "zero_mode", "q5_svd_residual")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def _norm_token(text: str) -> str:
    return _CAMEL_RE.sub(r"\1_\2", text.replace("RoPE", "Rope")).lower()


def _is_mapping_tuple(value: Any) -> bool:
    return (isinstance(value, tuple) and bool(value)
            and all(isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], str) for p in value))


def _items(pairs):
    """Recursively yield (lowercased_key, value) from frozen mappings inside any nesting."""
    for key, value in pairs:
        yield _norm_token(key), value
        yield from _nested_items(value)


def _nested_items(value):
    if _is_mapping_tuple(value):
        yield from _items(value)
    elif isinstance(value, (tuple, list)):
        for elem in value:
            yield from _nested_items(elem)


def _is_active_flag(value: Any) -> bool:
    if value is None or value is False or value == 0:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in ("", "none", "false", "0", "off", "disabled")
    return True


def _mutable_slot_names(graph: CoreGraph, inherited: frozenset[str] = frozenset()) -> frozenset[str]:
    names = set(inherited)
    alias_keys = set()
    for s in graph.state_slots:
        if s.writable and s.lifetime != "prefix_immutable":
            names.add(s.name)
            alias_keys.add(s.alias_key)
    # Any slot sharing an alias_key with a mutable slot is also mutable.
    for s in graph.state_slots:
        if s.alias_key in alias_keys:
            names.add(s.name)
    return frozenset(names)


def _walk_graphs(graph: CoreGraph, inherited: frozenset[str] = frozenset(),
                 inherited_tainted: frozenset[int] = frozenset()):
    mutable = _mutable_slot_names(graph, inherited)
    tainted = _mutable_value_taint(graph, mutable, inherited_tainted)
    children = []
    for node in graph.nodes:
        if not node.regions:
            continue
        # SSA IDs are local. Cond consumes the predicate before the carried values.
        carried = node.inputs[1:] if node.op is CoreOp.StructuredCond else node.inputs
        dirty = {i for i, value in enumerate(carried) if value in tainted}
        while True:
            nested = []
            results = set()
            for region in node.regions:
                args = frozenset(v for i, v in enumerate(region.inputs) if i in dirty)
                walk = list(_walk_graphs(region, mutable, args))
                nested.extend(walk)
                results.update(i for i, v in enumerate(region.outputs) if v in walk[0][2])
            # A while result can taint another argument on the next iteration.
            if node.op is not CoreOp.StructuredWhile or results <= dirty:
                break
            dirty.update(results)
        children.extend(nested)
        if results:
            tainted.update(v for i, v in enumerate(node.outputs) if i in results)
            tainted = _mutable_value_taint(graph, mutable, frozenset(tainted))
    yield graph, mutable, tainted
    yield from children
    if graph.visit_templates:
        # Resolve VisitInstance.slot_bindings so a read-only template formal bound
        # to a writable caller slot is tracked as mutable.
        template_mut: dict[int, set[str]] = {}
        for inst in graph.visit_templates.instances:
            bound = template_mut.setdefault(inst.template_id, set())
            for formal, actual in inst.slot_bindings:
                if actual in mutable:
                    bound.add(formal)
        for template in graph.visit_templates.templates:
            inherited_t = frozenset(template_mut.get(template.template_id, ()))
            yield from _walk_graphs(template.body, inherited_t)


def _node_fp32_tags(kind_norm: str, items: tuple[tuple[str, Any], ...]) -> tuple[str, ...]:
    found = set(_FP32_RE.findall(kind_norm))
    for k, v in items:
        if k in _ID_KEYS and isinstance(v, str):
            found.update(_FP32_RE.findall(_norm_token(v)))
    return tuple(sorted(found))


def _is_flash_node(kind_norm: str, items: tuple[tuple[str, Any], ...]) -> bool:
    def attention(name):
        return name in ("attention", "core_op.attention") or any(tag in name for tag in _FLASH)

    if attention(kind_norm):
        return True
    for k, v in items:
        if k in _ID_KEYS and isinstance(v, str):
            vn = _norm_token(v)
            if attention(vn):
                return True
    return False


def _is_r1_node(kind_norm: str, items: tuple[tuple[str, Any], ...]) -> bool:
    if any(tag in kind_norm for tag in _R1):
        return True
    for k, v in items:
        if k in _ID_KEYS and isinstance(v, str):
            vn = _norm_token(v)
            if any(tag in vn for tag in _R1):
                return True
    return False


def _mutable_value_taint(body: CoreGraph, mutable: frozenset[str],
                         inherited_tainted: frozenset[int]) -> set[int]:
    """Fixed-point SSA taint tracking outputs reachable from mutable StateRead/effects."""
    mutable_aliases = {s.alias_key for s in body.state_slots if s.name in mutable}
    tainted = set(inherited_tainted)
    for node in body.nodes:
        reads_mut = (
            node.op is CoreOp.StateRead
            and (
                any(e.slot in mutable or e.alias_key in mutable_aliases for e in node.effects)
                or any(k == "slot" and v in mutable for k, v in _items(node.meta.attrs + node.params))
                or (not node.effects and bool(mutable))
            )
        )
        if reads_mut or any(e.slot in mutable or e.alias_key in mutable_aliases for e in node.effects):
            tainted.update(node.outputs)
    changed = True
    while changed:
        changed = False
        for node in body.nodes:
            if any(inp in tainted for inp in node.inputs):
                for out_id in node.outputs:
                    if out_id not in tainted:
                        tainted.add(out_id)
                        changed = True
    return tainted


_ROUTER_TAGS = ("moe_router", "topk_router", "top_krouter", "topkrouter")
_ROUTER_SCOPED_KEYS = frozenset({
    "dtype", "compute_dtype", "accum_dtype", "accumulator_dtype", "acc_dtype",
    "out_dtype", "output_dtype", "logits_dtype", "score_dtype", "topk_dtype", "precision",
})
_ROUTER_WEIGHT_KEYS = frozenset({"weight_dtype", "router_weight_dtype"})
_PROPAGATING_OPS = frozenset({
    CoreOp.Cast, CoreOp.View, CoreOp.Broadcast, CoreOp.Split, CoreOp.Concat, CoreOp.QuantDequant,
})
_INDEX_INT_DTYPES = frozenset({"i32", "i64", "int32", "int64"})


def _is_router_node(kind_norm: str, items: tuple[tuple[str, Any], ...],
                    inp_names: tuple[str, ...] = ()) -> bool:
    for k, v in items:
        if k == "role":
            if v in _ROUTER_POSITIVE_ROLES:
                return True
            if v in ("shared_expert_gate", "swiglu", "expert", "attention", "lm_head"):
                return False
    if any(tag in kind_norm for tag in _ROUTER_TAGS):
        return True
    for k, v in items:
        if k in _ID_KEYS or k == "weight":
            if isinstance(v, str) and is_moe_router_tensor(v):
                return True
    for nm in inp_names:
        if nm and is_moe_router_tensor(nm):
            return True
    return False


def _trace_quant_and_router_weights(body: CoreGraph, allow_bf16_router: bool):
    """Track QuantDequant provenance and narrowed router weight provenance across SSA."""
    quant_tainted: set[int] = set()
    router_w_ids: set[int] = set()
    router_w_narrow: set[int] = set()
    values_by_id = {v.id: v for v in body.values}
    for v in body.values:
        if v.name and is_moe_router_tensor(v.name):
            router_w_ids.add(v.id)
            dt = v.dtype.lower()
            if dt not in _FP32_ALIASES and not (allow_bf16_router and dt in _BF16_ALIASES):
                router_w_narrow.add(v.id)
    changed = True
    while changed:
        changed = False
        for node in body.nodes:
            if node.op is CoreOp.QuantDequant:
                for out_id in node.outputs:
                    if out_id not in quant_tainted:
                        quant_tainted.add(out_id)
                        changed = True
                    if any(i in router_w_ids for i in node.inputs) and out_id not in router_w_ids:
                        router_w_ids.add(out_id)
                        router_w_narrow.add(out_id)
                        changed = True
            elif node.op in _PROPAGATING_OPS:
                if any(i in quant_tainted for i in node.inputs):
                    for out_id in node.outputs:
                        if out_id not in quant_tainted:
                            quant_tainted.add(out_id)
                            changed = True
                if any(i in router_w_ids for i in node.inputs):
                    for out_id in node.outputs:
                        if out_id not in router_w_ids:
                            router_w_ids.add(out_id)
                            changed = True
                        tv = values_by_id.get(out_id)
                        if node.op is CoreOp.Cast and tv is not None:
                            dt = tv.dtype.lower()
                            if dt not in _FP32_ALIASES and not (allow_bf16_router and dt in _BF16_ALIASES):
                                if out_id not in router_w_narrow:
                                    router_w_narrow.add(out_id)
                                    changed = True
                        if any(i in router_w_narrow for i in node.inputs) and out_id not in router_w_narrow:
                            router_w_narrow.add(out_id)
                            changed = True
    return quant_tainted, router_w_ids, router_w_narrow


def _node_violations(graph: CoreGraph, regime: str, precision: PrecisionContract | None = None):
    allow_bf16_router = False if precision is None else precision.allow_bf16_router_weights
    for body, mutable, tainted in _walk_graphs(graph):
        mutable_aliases = {s.alias_key for s in body.state_slots if s.name in mutable}
        values_by_id = {v.id: v for v in body.values}
        quant_tainted, router_w_ids, router_w_narrow = _trace_quant_and_router_weights(
            body, allow_bf16_router
        )
        for slot in sorted(mutable):
            if any(tag in _norm_token(slot) for tag in _R1):
                yield f"R1_topK mutable state slot {slot}"
        for i, node in enumerate(body.nodes):
            kind = _norm_token(node.meta.source_op_kind)
            where = f"node {i} {kind or node.op.name}"
            items = tuple(_items(node.meta.attrs + node.params))
            inp_names = tuple(
                values_by_id[inp_id].name for inp_id in node.inputs if inp_id in values_by_id
            )

            # 1) FP32 precision check: inspect scoped dtype keys AND actual output tensor dtypes.
            fp32_tags = _node_fp32_tags(kind, items)
            if fp32_tags:
                for out_id in node.outputs:
                    tensor = values_by_id.get(out_id)
                    if tensor is not None:
                        dt = tensor.dtype.lower()
                        if dt in _FLOAT_DTYPES and dt not in _FP32_ALIASES:
                            yield f"{where} {fp32_tags[0]} output tensor {tensor.name} requires f32, got {tensor.dtype}"
                for key, value in items:
                    is_scoped = _DTYPE_KEY_RE.fullmatch(key) or any(
                        key.startswith(tag + "_") and _DTYPE_KEY_RE.fullmatch(key[len(tag) + 1:])
                        for tag in fp32_tags
                    )
                    if is_scoped and str(value).lower() not in _FP32_ALIASES:
                        yield f"{where} {fp32_tags[0]} requires f32, got {key}={value}"
            else:
                # Catch explicit prefixed overrides like rope_compute_dtype="fp16" even on untagged nodes.
                for key, value in items:
                    for tag in _FP32_TAGS:
                        prefix = tag + "_"
                        if (key.startswith(prefix)
                                and _DTYPE_KEY_RE.fullmatch(key[len(prefix):])
                                and str(value).lower() not in _FP32_ALIASES):
                            yield f"{where} {tag} requires f32, got {key}={value}"

            # 2) FlashAttention inner-loop isolation (0 VGPR delta, no kv_k_smooth / fwht / paired ops).
            if _is_flash_node(kind, items):
                for key, value in items:
                    if key in _PACK_BOOL_FLAGS and _is_active_flag(value):
                        yield f"{where} FlashAttention inner loop contains active {key}={value!r}"
                    if key in ("k_pack_op", "kv_mode", "transform_op") and isinstance(value, str):
                        vn = _norm_token(value)
                        if vn in _FORBIDDEN_FLASH_OPS:
                            yield f"{where} FlashAttention inner loop contains {key}={value!r}"
                    if key in ("vgpr_delta", "flash_attn_vgpr_delta") and (isinstance(value, bool) or value != 0):
                        yield f"{where} FlashAttention {key} must be zero"
                    if key == "flash_attn_inner_loop_modified" and value is not False:
                        yield f"{where} FlashAttention inner loop modified"

            # 3) R1_topK statelessness & prefix determinism (incl. effects, slot bindings, SSA dataflow).
            if _is_r1_node(kind, items):
                if node.op is CoreOp.StateWrite:
                    yield f"{where} R1_topK forbids StateWrite"
                if (any(e.slot in mutable or e.alias_key in mutable_aliases for e in node.effects)
                        or any(k == "slot" and v in mutable for k, v in items)):
                    yield f"{where} R1_topK uses a mutable state slot"
                if any(inp in tainted for inp in node.inputs):
                    yield f"{where} R1_topK consumes mutable state dataflow"
                for key, value in items:
                    if key in _R1_BOOL_STATE and _is_active_flag(value):
                        yield f"{where} R1_topK forbids {key}={value!r}"
                    if key == "state_slot" and _is_active_flag(value):
                        yield f"{where} R1_topK forbids state_slot={value!r}"
                    if key in ("stateless", "prefix_deterministic") and value is not True:
                        yield f"{where} R1_topK requires {key}=True"

            # 4) Tier-0 quality policy checks across all nested mappings & sequences.
            regimes = [regime, *(v for k, v in items if k == "quant_regime" and isinstance(v, str) and v != regime)]
            for key, value in items:
                if key == "quant_regime" and value != regime:
                    yield f"{where} quant_regime {value!r} conflicts with {regime}"
                if key == "a8_all_rfwht128" and _is_active_flag(value):
                    key, value = "transform_op", "rfwht_b128"
                if key in _POLICY:
                    for quant_regime in regimes:
                        try:
                            validate_quality_policy(quant_regime=quant_regime, **{key: value})
                        except ValueError as exc:
                            yield f"{where} {exc}"

            # 5) MoE router FP32 compute & unquantized weight invariants.
            if _is_router_node(kind, items, inp_names):
                if node.op is CoreOp.QuantDequant:
                    yield f"{where} MoE router forbids QuantDequant"
                for inp_id in node.inputs:
                    if inp_id in quant_tainted:
                        yield f"{where} MoE router consumes QuantDequant input value {inp_id}"
                    inp_val = values_by_id.get(inp_id)
                    if inp_id in router_w_narrow:
                        label = inp_val.name if inp_val is not None else str(inp_id)
                        yield f"{where} MoE router weight {label} narrowed/invalid provenance"
                    if inp_val is not None and inp_val.name and is_moe_router_tensor(inp_val.name):
                        idt = inp_val.dtype.lower()
                        if idt in _FP32_ALIASES:
                            pass
                        elif idt in _BF16_ALIASES:
                            if not allow_bf16_router:
                                yield (f"{where} MoE router weight {inp_val.name} BF16 requires "
                                       "allow_bf16_router_weights=True")
                        else:
                            yield (f"{where} MoE router weight {inp_val.name} forbids dtype "
                                   f"{inp_val.dtype}")
                for out_pos, out_id in enumerate(node.outputs):
                    tensor = values_by_id.get(out_id)
                    if tensor is None:
                        continue
                    dt = tensor.dtype.lower()
                    allow_int_index = (
                        (node.op is CoreOp.TopK and out_pos == 1)
                        or node.op is CoreOp.Iota
                    )
                    if dt in _INDEX_INT_DTYPES and allow_int_index:
                        continue
                    if dt == "bool" and node.op is CoreOp.SemiringMap:
                        continue
                    if (dt in _FLOAT_DTYPES or dt in _NON_INDEX_INT_DTYPES or dt in _INDEX_INT_DTYPES) and dt not in _FP32_ALIASES:
                        yield (f"{where} MoE router output tensor {tensor.name} requires f32, "
                               f"got {tensor.dtype}")
                for key, value in items:
                    if key == "allow_bf16_router_weights":
                        if type(value) is not bool:
                            yield f"{where} MoE router allow_bf16_router_weights must be boolean, got {value!r}"
                        elif value is True and not allow_bf16_router:
                            yield f"{where} MoE router nested allow_bf16_router_weights=True forbidden by contract"
                    if key in ("router_lsq", "router_activation_quant") and _is_active_flag(value):
                        yield f"{where} MoE router forbids {key}={value!r}"
                    if key == "transform_op" and isinstance(value, str):
                        try:
                            validate_quality_policy(
                                quant_regime=regime, tensor_role="moe_router",
                                storage_dtype="f32", transform_op=value,
                            )
                        except ValueError as exc:
                            yield f"{where} {exc}"
                    if key in _ROUTER_WEIGHT_KEYS:
                        wdt = str(value).lower()
                        if wdt in _FP32_ALIASES:
                            pass
                        elif wdt in _BF16_ALIASES and allow_bf16_router:
                            pass
                        else:
                            yield f"{where} MoE router weight forbids {key}={value!r}"
                    elif key in _ROUTER_SCOPED_KEYS or key in _ROUTER_DTYPE_FIELDS:
                        if str(value).lower() not in _FP32_ALIASES:
                            yield f"{where} MoE router requires f32, got {key}={value!r}"
            else:
                for key, value in items:
                    if key in _ROUTER_DTYPE_FIELDS and str(value).lower() not in _FP32_ALIASES:
                        yield f"{where} MoE router requires f32, got {key}={value!r}"
                    elif key == "router_weight_dtype":
                        wdt = str(value).lower()
                        if wdt in _FP32_ALIASES or (wdt in _BF16_ALIASES and allow_bf16_router):
                            continue
                        yield f"{where} MoE router weight forbids {key}={value!r}"
                    elif key == "allow_bf16_router_weights":
                        if type(value) is not bool:
                            yield f"{where} MoE router allow_bf16_router_weights must be boolean, got {value!r}"
                        elif value is True and not allow_bf16_router:
                            yield f"{where} MoE router nested allow_bf16_router_weights=True forbidden by contract"
                    elif key in ("router_lsq", "router_activation_quant") and _is_active_flag(value):
                        yield f"{where} MoE router forbids {key}={value!r}"


def verify_quality_epilogue(graph: CoreGraph, *, manifest: TransformManifest | None = None,
                            max_scratch_bytes: int = MAX_RES_FP32_SCRATCH_BYTES,
                            require_r1_topk: bool = False,
                            raise_on_error: bool = True) -> QualityEpilogueReport:
    """Verify the annotation snapshot and every nested execution body independently of SSA."""
    checks, violations = [], []

    def check(ok, message):
        (checks if ok else violations).append(message)

    check(len(CoreOp) == CLOSED_CORE_OP_COUNT, "closed 22-op CoreOp algebra")
    digest = kv_mode = ""
    attrs = EpilogueAttrs()
    precision = PrecisionContract()
    r1 = None
    scratch = chunk = 0
    manifest_auth = False
    try:
        if type(max_scratch_bytes) is not int or max_scratch_bytes <= 0:
            raise ValueError("max_scratch_bytes must be a positive integer")
        effective_max_scratch = min(max_scratch_bytes, MAX_RES_FP32_SCRATCH_BYTES)
        digest = graph_digest(graph)
        parsed = extract_quality_epilogue(graph)
        meta, attrs = parsed["manifest_meta"], parsed["attrs"]
        precision, r1 = parsed["precision"], parsed["r1_topk"]
        kv_mode = meta["kv_mode"]
        tensors = meta["tensors"]
        checks.append("canonical annotations and manifest metadata shape")
        if manifest is not None:
            manifest_auth = meta == manifest.to_metadata_dict()
            check(manifest_auth, "live manifest content_sha256 and metadata match")
        chunk = attrs.res_fp32_chunk
        scratch = precision.scratch_bytes(chunk)
        check(meta["fp32_master_residual"] is True, "fp32_master_residual enabled")
        check(type(meta["res_fp32_chunk"]) is int and meta["res_fp32_chunk"] == chunk
              and 1 <= chunk <= MAX_RES_FP32_CHUNK, "res_fp32_chunk matches manifest and is in [1, 2048]")
        check(scratch <= effective_max_scratch, f"scratch_bytes {scratch} <= {effective_max_scratch}")
        for name in ("residual_dtype", "rstd_dtype", "rope_dtype", "lse_dtype"):
            check(getattr(precision, name) == "f32", f"{name} must be f32")
        for name in _ROUTER_DTYPE_FIELDS:
            check(str(getattr(precision, name)).lower() in _FP32_ALIASES, f"{name} must be f32")
        rwdt = str(precision.router_weight_dtype).lower()
        check(rwdt in _FP32_ALIASES or (precision.allow_bf16_router_weights and rwdt in _BF16_ALIASES),
              "router_weight_dtype must be f32 (or opt-in bf16 with allow_bf16_router_weights=True)")
        if "smooth_s" in tensors or manifest is not None and manifest.smooth_s is not None:
            check(precision.gamma_fold_dtype == "f32", "gamma_fold_dtype must be f32")
        if "gamma_fp32" in tensors:
            check(tensors["gamma_fp32"]["dtype"] == "float32", "gamma_fp32 dtype must be float32")
        paired = kv_mode == "paired_smooth"
        check(kv_mode in ("paired_smooth", "fwht_b64") and paired == ("kv_s_paired" in tensors)
              and attrs.q_rope_mul_s == paired
              and attrs.k_pack_op == ("paired_dyadic_div" if paired else "fwht_b64"),
              "kv_mode, q_rope_mul_s and k_pack_op agree")
        check(precision.flash_attn_inner_loop_modified is False, "flash_attn_inner_loop_modified must be False")
        check(precision.flash_attn_vgpr_delta == 0, "flash_attn_vgpr_delta must be zero")
        check(attrs.quant_regime == meta["quant_regime"], "quant_regime matches manifest")
        validate_quality_policy(quant_regime=attrs.quant_regime, transform_op=kv_mode)
        if attrs.a8_all_rfwht128:
            validate_quality_policy(quant_regime=attrs.quant_regime, transform_op="rfwht_b128")
        if require_r1_topk:
            check(r1 is not None and r1.enabled, "R1_topK required and enabled")
        if r1 is not None and r1.enabled:
            check(r1.stateless and r1.prefix_deterministic, "R1_topK stateless and prefix_deterministic")
            check(r1.hidden_dim == precision.hidden_dim,
                  f"R1_topK hidden_dim {r1.hidden_dim} must match precision.hidden_dim {precision.hidden_dim}")
        errors = tuple(_node_violations(graph, attrs.quant_regime, precision))
        violations.extend(errors)
        if not errors:
            checks.append("nested precision, FlashAttention isolation, Tier-0 policy and R1_topK state")
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        violations.append(f"invalid quality epilogue annotations or node metadata: {exc}")
    if violations and raise_on_error:
        raise VerificationError(", ".join(violations))
    return QualityEpilogueReport(
        not violations, digest, len(CoreOp), chunk, scratch, precision.flash_attn_vgpr_delta,
        kv_mode, attrs.q_rope_mul_s, attrs.k_pack_op, bool(r1 and r1.enabled),
        r1.top_k if r1 else 0, r1.topk_read_bytes if r1 else 0, tuple(checks), tuple(violations),
        manifest_authenticated=manifest_auth)
