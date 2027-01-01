"""Closed dispatch for TPU kernel signatures, independent of model names."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from inspect import signature
from types import MappingProxyType

from ...algebra.layout import check_memory_bounds
from ...contracts import require
from ...dsl import MoeRoutingContract
from ...lower.physical_ir import LaunchPolicy
from ...lower.tpu_ir import TpuKernelLaunch
from ...lower.tpu_schedule import (dma_dense_vmem_bytes, load_tpu_v1, resident_moe_buffers,
                                   resident_moe_bytes)
from ...segmented_work import raw_tiles


@cache
def _kernels():
    """Only the live dispatch table depends on JAX."""
    from .kernels.chunked_gated_deltanet import chunked_gated_deltanet, commit_delta, verify_delta
    from .kernels.flash_attn_fp8_kv import flash_attn_fp8_kv
    from .kernels.post_qkv_rope import post_qkv_rope_kv_write
    from .kernels.ragged_gmm_moe import ragged_gmm_moe
    from .kernels.shortlist_w8a8 import shortlist_w8a8
    from .kernels.sparse_indexer_attn import sparse_indexer_attn, sparse_indexer_scores
    from .kernels.w8a8_dense import hyper_connection_down_and_inject, w8a8_dense

    return MappingProxyType({fn.__name__: fn for fn in (
        flash_attn_fp8_kv, w8a8_dense, shortlist_w8a8, hyper_connection_down_and_inject, ragged_gmm_moe,
        chunked_gated_deltanet, verify_delta, commit_delta, sparse_indexer_attn, sparse_indexer_scores,
        post_qkv_rope_kv_write,
    )})


def __getattr__(name):
    if name == "KERNELS":
        return _kernels()
    raise AttributeError(name)


def emit_pallas_subgraph(program, target=None, block_m=None):
    """Emit offline source with the Pallas scheduler's mandatory VMEM check."""
    from ...codegen import emit_pallas

    return emit_pallas(program, "pallas" if target is None else target, block_m=block_m)


def rms_rope_swiglu_quant_program(m, d):
    """Row-wise RMSNorm, adjacent-pair RoPE, gated up projection and INT8 quantization."""
    from ...lower.subgraph_ir import (
        Elementwise, Load, QuantDequant, RowOrBlockReduce, Store, SubgraphProgram, Tensor,
    )

    if m < 1 or d < 2 or d % 2:
        raise ValueError("expected positive rows and a positive even rotary width")
    return SubgraphProgram(name="rms_rope_swiglu_quant", dims=dict(m=m, d=d, p=d//2), ops=(
        Load("x", Tensor("x", "md")), Load("gain", Tensor("gain", "d")),
        Load("cos", Tensor("cos", "mp")), Load("sin", Tensor("sin", "mp")),
        Load("up", Tensor("up", "md")),
        RowOrBlockReduce("ss", "sum_sq", "x", "d"),
        Elementwise("var", "affine", ("ss", 1./d, 1e-6)),
        Elementwise("inv", "rsqrt", ("var",)),
        Elementwise("unit", "mul", ("x", "inv")),
        Elementwise("norm", "mul", ("unit", "gain")),
        Elementwise("rot", "rope", ("norm", "cos", "sin"), width=d),
        Elementwise("gate", "silu", ("rot",)),
        Elementwise("hidden", "mul", ("gate", "up")),
        QuantDequant("code", "hidden", "i8", "scale"),
        Store(Tensor("packed", "md", "i8"), "code"),
        Store(Tensor("scales", "m"), "scale"),
    ))


def _bind(options, verified):
    for key in options.keys() & verified.keys():
        value = verified[key]
        require(type(options[key]) is type(value) and options[key] == value,
                f"{key} disagrees with the verified launch")
    options.update(verified)


@dataclass(frozen=True, eq=False)
class _BoundKernel:
    kernel: Callable
    keywords: MappingProxyType
    routing: MoeRoutingContract | None
    resident: tuple[int, int, int] | None = None
    arch: str = "v6e"

    @property
    def func(self):
        return self.kernel

    def __call__(self, *args, **kwargs):
        _bind(kwargs, self.keywords)
        if self.routing is not None or self.resident is not None:
            from .kernels.ragged_gmm_moe import PackedTpuMoeWeights

            operands = signature(self.kernel).bind(*args, **kwargs).arguments
            ids, weights = operands["ids"], operands["weights"]
            if self.resident is not None:
                bn, bk, budget = self.resident
                require(isinstance(weights, PackedTpuMoeWeights) and weights.fused_panels is not None
                        and weights.arch == kwargs.get("arch", self.arch)
                        and (weights.tile_n, weights.tile_k) == (bn, bk),
                        "resident MoE requires the verified fused panel layout")
                e, _, k = weights.gu_shape
                blocks = resident_moe_buffers(operands["x"].shape[0], e, k, bn, bk, weights.codec)
                require(blocks is not None and resident_moe_bytes(blocks, weights.codec) <= budget,
                        "resident MoE exceeds verified VMEM reservation")
        if self.routing is not None:
            require(ids.ndim == 2 and ids.shape[-1] == self.routing.top_k,
                    "top_k disagrees with the routing policy")
            if isinstance(weights, PackedTpuMoeWeights):
                experts = weights.gu_shape[0]
            else:
                experts = (weights if operands.get("codec") == "bf16" else weights[0]).shape[0]
            require(experts == self.routing.experts, "expert count disagrees with the routing policy")
        return self.kernel(*args, **kwargs)


def emit(launch: TpuKernelLaunch | str, *, arch="v6e", interpret=False, **options):
    """Bind static options. Operands and weight arrays are supplied at invocation."""
    require(arch in ("v6e", "v5e"), "expected v6e or v5e")
    routing = None
    resident = None
    family = launch
    if isinstance(launch, TpuKernelLaunch):
        family = launch.family
        schedule = launch.schedule
        table = load_tpu_v1(arch)
        require(schedule.kernel == family, "unsupported TPU schedule")
        check_memory_bounds(launch.vmem_bytes, configured=schedule.vmem_limit_bytes,
                            architecture=table.max_vmem_limit_bytes)
        policy = launch.policy
        require(type(policy) is LaunchPolicy and not policy.waits and not policy.pdl_trigger,
                "single TPU kernel cannot implement launch synchronization")
        if policy.batch is not None:
            batch = policy.batch
            require(batch.prefix_mode == "none" and not batch.heterogeneous_pos,
                    "unsupported TPU batch prefix or heterogeneous positions")
            trees = batch.parents_per_stream
            if trees:
                require(family in ("verify_delta", "commit_delta") and len(set(trees)) == 1,
                        "only DeltaNet verification and commit accept a uniform tree")
                _bind(options, dict(parents=trees[0]))
        if policy.attention is not None:
            require(family == "flash_attn_fp8_kv" and policy.attention.kv_splits == 1
                    and policy.attention.shared_kv_across_m
                    and not policy.attention.sram_alias_kv, "unsupported TPU attention policy")
        routing = policy.routing
        require(routing is None or family == "ragged_gmm_moe",
                "routing requires a ragged expert kernel")
        if schedule.implementation_id == "dma_dense":
            from .dma_dense import build_dma_dense

            require(arch == "v6e" and family == "dense" and schedule.split_k == 1
                    and schedule.accumulate_dtype == "float32" and schedule.reduction == "ordered"
                    and launch.dense_shape is not None and len(launch.weight_layouts) == 1
                    and launch.weight_layouts[0][0] == "bf16"
                    and schedule.dma_slots in (2, 4) and
                    launch.vmem_bytes >= dma_dense_vmem_bytes(schedule.tile_m, schedule.tile_n,
                        schedule.tile_k, schedule.buffers, schedule.dma_slots),
                    "invalid DMA dense launch")
            _bind(options, dict(tile_m=schedule.tile_m, tile_n=schedule.tile_n, tile_k=schedule.tile_k,
                                buffers=schedule.buffers, dma_slots=schedule.dma_slots,
                                vmem_limit_bytes=schedule.vmem_limit_bytes, fp32_activations=False,
                                dense_shape=launch.dense_shape))
            return build_dma_dense(interpret=interpret, **options)
        require(schedule.implementation_id == "legacy" and schedule.dma_slots is None,
                "unsupported TPU implementation or DMA depth")
        if family == "w8a8_dense":
            tiles = (schedule.tile_m, schedule.tile_n, schedule.tile_k)
            require(type(schedule.split_k) is int and schedule.split_k in table.split_k
                    and all(type(v) is int and v >= unit and v % unit == 0
                            for v, unit in zip(tiles, (8, 128, 128))),
                    "unsupported dense TPU tile or split_k")
            require((schedule.reduction == "two_stage") == (schedule.split_k > 1),
                    "dense reduction disagrees with split_k")
            _bind(options, dict(tile_m=schedule.tile_m, tile_n=schedule.tile_n,
                                tile_k=schedule.tile_k, split_k=schedule.split_k,
                                vmem_budget=launch.vmem_bytes))
            if schedule.reduction == "vmem_fuse":
                _bind(options, dict(reuse_carrier="reuse_carrier" in schedule.phases))
        else:
            require(schedule.split_k == 1, "only dense TPU launches support split_k")
        if family == "ragged_gmm_moe" and "packed_moe_swiglu_vmem" in schedule.phases:
            resident = schedule.tile_n, schedule.tile_k, launch.vmem_bytes
        elif family == "ragged_gmm_moe":
            require(schedule.tile_m in raw_tiles(table.mxu_dim), "unsupported raw MoE tile_m")
            _bind(options, dict(tile_m=schedule.tile_m))
        if family == "sparse_indexer_attn" and launch.budget is not None:
            _bind(options, dict(budget=launch.budget))
    kernels = _kernels()
    if family not in kernels:
        raise ValueError(f"no Pallas kernel for {family!r}")
    if "arch" in signature(kernels[family]).parameters:
        options.update(arch=arch)
    options.update(interpret=interpret)
    return _BoundKernel(kernels[family], MappingProxyType(options), routing, resident, arch)
