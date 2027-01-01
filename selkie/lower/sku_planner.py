"""Static device selection and decode workspace admission. No device discovery."""
from dataclasses import dataclass
from math import isfinite, prod
from typing import TYPE_CHECKING

from ..contracts import require
from ..dsl import weight_spec_nbytes
from ..ir import ModelSpec, WeightSpec
from ..schedule import (PROJECTION_WIDTHS, canonical_model_name, load_nvidia_table, load_v4,
                        schedule_arch, schedule_backend)
from ..target import (load_nvidia_sku as load_nvidia_sku,
                      nvidia_profile_from_table as nvidia_profile_from_table)
from .counters import BACKING_WORDS

if TYPE_CHECKING:
    from .quality_plan import Tier0QualityPlan


@dataclass(frozen=True, slots=True)
class SKUExecutionPlan:
    """One decode batch. Scratch includes the FP32 master and all active R1 rows.

    Peak RAM also includes additional resident R1 weights, which stay on device
    during layer offload. Set r1_extra_resident_bytes only for weights absent
    from model_bytes. Include allocated variant weights in model_bytes.
    """
    backend: str
    sku: str
    model_name: str
    flash_splits: int
    global_splits: int
    proj6_split_k: int
    o_proj_split_k: int
    standalone_gemv: bool
    ballot_moe: bool
    greedy_head: bool
    scratch_bytes: int
    peak_ram_bytes: int
    ram_budget_bytes: int
    has_pdl: bool = False
    fp8_tensor_cores: bool = False
    layer_streamed: bool = False
    offload_bytes: int = 0
    quality_plan: "Tier0QualityPlan | None" = None
    quality_scratch_bytes: int = 0
    quality_extra_us: float = 0.0
    r1_topk_read_bytes: int = 0
    r1_extra_resident_bytes: int = 0


def select_backend_for_profile(profile) -> str:
    """Select a backend by known architecture or a supported capability set."""
    backend = schedule_backend(profile)
    require(backend is not None, "unsupported target architecture")
    return backend


def plan_general_execution(profile, query=None, **workload):
    """Solve from a profile or hardware knowledge and either a query or its fields."""
    from .hw_solver import WorkloadQuery, solve_hardware_plan

    if query is None:
        query = WorkloadQuery(**workload)
    elif workload:
        raise TypeError("pass either a WorkloadQuery or workload fields")
    return solve_hardware_plan(profile, query=query)


@dataclass(frozen=True, slots=True)
class _Workspace:
    qkv_panels: int
    heads: int
    head_dim: int
    vocab: int
    experts: int
    ffn_width: int
    weight_layers: int


# Padded projection panels include the gated Q plane and, for the hybrid
# model, the larger of the recurrent and full-attention projections.
_WORKSPACE = {
    "sparse_moe_decode": _Workspace(135, 24, 128, 200058, 128, 1152, 24),
    "draft": _Workspace(80, 24, 128, 200058, 0, 9216, 3),
    "llama3_8b": _Workspace(96, 32, 128, 128256, 0, 14336, 32),
    "qwen3_30b_a3b": _Workspace(80, 32, 128, 151936, 128, 768, 48),
    "qwen4_35b_a3b": _Workspace(192, 16, 256, 248320, 256, 512, 40),
}


def _scratch_bytes(name, m, q, o, flash, max_batch=1):
    """Reserve one serial visit's workspaces, retained logits and round counters."""
    shape = _WORKSPACE[name]
    d_model, _ = PROJECTION_WIDTHS[name]
    # No split partials or counters on the standalone GEMV path.
    projection = (q * shape.qkv_panels * 64 if q > 1 else 0) + (o * d_model if o > 1 else 0)
    counters = BACKING_WORDS * 4 if projection else 0
    attention = shape.heads * (shape.head_dim + 2) * flash
    routes = 8 if shape.experts else 1
    mlp = shape.experts + routes * (2 * shape.ffn_width + d_model)
    return counters + 4 * max_batch * m * (projection + attention + mlp + shape.vocab)


def plan_sku_execution(profile, *, model_name, model_bytes, kv_bytes, ctx=2048, m=4,
                       max_batch=1, allow_layer_offload: bool = False,
                       quality_plan: "Tier0QualityPlan | None" = None) -> SKUExecutionPlan:
    """Plan one decode batch. The caller supplies resident weight and state bytes."""
    require(all(type(v) is int and v >= 0 for v in (model_bytes, kv_bytes)), "invalid resident bytes")
    require(type(ctx) is int and ctx > 0 and type(m) is int and 1 <= m <= 8, "invalid context or rows")
    require(type(max_batch) is int and max_batch > 0, "invalid stream count")
    backend = select_backend_for_profile(profile)
    name = canonical_model_name(model_name)
    q = o = flash = 1
    has_pdl = fp8 = False
    if backend == "cuda_cute":
        capabilities = load_nvidia_table(schedule_arch(profile))
        has_pdl = bool(profile.has_pdl and capabilities["has_pdl"])
        fp8 = bool(capabilities["fp8_tensor_cores"])
    if backend != "tpu_pallas":
        table = load_v4(profile, name)
        flash = table.flash_splits if ctx <= 2048 else table.long_flash_splits
        if m > 1:
            q = table.incumbent.proj6.split_k
            o = table.incumbent.o_proj.split_k
    # TPU keeps unsplit projections and never allocates an LTW slab.
    global_splits = 0 if ctx <= 1024 else flash
    scratch = _scratch_bytes(name, m, q, o, flash, max_batch)
    quality_scratch = r1_read = r1_resident = 0
    quality_extra_us = 0.0
    if quality_plan is not None:
        from .quality_plan import validate_quality_plan
        validate_quality_plan(quality_plan)
        cost = quality_plan.cost
        rows = max_batch * m
        quality_scratch = cost.res_fp32_scratch_bytes
        r1_read = rows * cost.r1_topk_read_bytes
        r1_resident = cost.r1_extra_resident_bytes
        quality_extra_us = cost.kv_epilogue_latency_us + rows * cost.r1_topk_latency_us
        require(all(type(n) is int and n >= 0 for n in (quality_scratch, r1_read, r1_resident)),
                "invalid quality workspace or resident bytes")
        require(isfinite(quality_extra_us) and quality_extra_us >= 0, "invalid quality epilogue latency")
        scratch += quality_scratch + r1_read
    peak = model_bytes + kv_bytes + scratch + r1_resident
    budget = 9 * profile.ram_bytes // 10
    offload = 0
    if peak > budget and allow_layer_offload and backend == "cuda_cute":
        # Keep state and scratch resident. Estimate a fixed 2 GiB weight reserve
        # plus up to four average layers, counting shared blocks only once.
        available = budget - kv_bytes - scratch - r1_resident
        floor = min(model_bytes, 2 << 30)
        require(available >= floor, "OOM: state, scratch and minimum weight window exceed RAM budget")
        layers = _WORKSPACE[name].weight_layers
        window = floor + 4 * ((model_bytes + layers - 1) // layers)
        offload = model_bytes - min(available, window)
        peak -= offload
    require(peak <= budget, f"OOM: planned {peak} bytes exceeds 90% RAM budget ({budget} bytes)")
    return SKUExecutionPlan(
        backend, profile.key.sku, name, flash, global_splits, q, o,
        standalone_gemv=m == 1, ballot_moe=bool(_WORKSPACE[name].experts) and backend != "tpu_pallas",
        greedy_head=name != "draft", scratch_bytes=scratch, peak_ram_bytes=peak, ram_budget_bytes=budget,
        has_pdl=has_pdl, fp8_tensor_cores=fp8, layer_streamed=offload > 0, offload_bytes=offload,
        quality_plan=quality_plan, quality_scratch_bytes=quality_scratch,
        quality_extra_us=quality_extra_us, r1_topk_read_bytes=r1_read,
        r1_extra_resident_bytes=r1_resident,
    )


def _packed_bytes(w: WeightSpec) -> int:
    count = prod(w.shape)
    if w.codec == "w8a8":
        rows = prod(w.shape[:-1])
        return ((rows + 63) // 64) * 64 * w.shape[-1] + 4 * rows
    if w.codec == "nvfp4":
        return weight_spec_nbytes(w)
    if w.codec in ("mxfp8", "q4_g64"):
        group = w.group_size or {"mxfp8": 32, "q4_g64": 64}[w.codec]
        codes = count if w.codec == "mxfp8" else (count + 1) // 2
        # Q4 carries both a scale and a bias. The other formats use one scale byte.
        metadata = 1
        if w.codec == "q4_g64":
            metadata = 8 if w.scale_dtype in ("float32", "f32") else 4
        return codes + metadata * ((count + group - 1) // group)
    size = {"bf16": 2, "fp16": 2, "f32": 4, "fp8_e4m3fn": 1}.get(w.codec)
    require(size is not None, f"Unsupported weight codec {w.codec!r}")
    return count * size


def estimate_model_resident_bytes(model_spec: ModelSpec, *,
                                  include_host_ram: bool = False) -> tuple[int, int]:
    """Return unique packed weight bytes and allocated episode state bytes."""
    weights = 0
    for pack in model_spec.weight_packs:
        for w in pack.weights:
            require(w.read_only, "Mutable weights are forbidden")
            if w.tied_to is not None or (w.placement == "host_ram" and not include_host_ram):
                continue
            weights += _packed_bytes(w)
    state = sum(slot.nbytes for slot in model_spec.state_slots if slot.lifetime == "episode")
    return weights, state


def plan_model_on_sku(profile, model_spec: ModelSpec, *, ctx: int | None = None,
                      m: int | None = None, allow_layer_offload: bool = False,
                      quality_plan: "Tier0QualityPlan | None" = None) -> SKUExecutionPlan:
    """Use the model's allocation sizes even when planning a shorter decode."""
    if quality_plan is not None:
        from .quality_plan import validate_quality_plan
        validate_quality_plan(quality_plan, model_spec=model_spec)
    resolved_ctx = model_spec.max_len if ctx is None else ctx
    resolved_m = model_spec.max_verify_m if m is None else m
    require(type(resolved_ctx) is int and resolved_ctx <= model_spec.max_len,
            "Invalid context: ctx must not exceed model max_len")
    require(type(resolved_m) is int and resolved_m <= model_spec.max_verify_m,
            "Invalid verification rows: m must not exceed model max_verify_m")
    weights, state = estimate_model_resident_bytes(
        model_spec, include_host_ram=profile.knowledge.memory.unified_host_memory)
    return plan_sku_execution(
        profile, model_name=model_spec.name, model_bytes=weights, kv_bytes=state,
        ctx=resolved_ctx, m=resolved_m, max_batch=model_spec.max_batch,
        allow_layer_offload=allow_layer_offload, quality_plan=quality_plan,
    )
