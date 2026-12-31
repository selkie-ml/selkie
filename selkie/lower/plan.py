"""Deterministic per-operation scheduling and whole-round storage checks."""
from dataclasses import dataclass, replace
from math import prod

from .._schedule import Schedule
from ..contracts import require
from ..ir import block_scale_dtype
from ..ops import OpKind
from ..schedule import NVIDIA_ARCHES, load_nvidia_table, schedule_arch, schedule_backend
from ..verifier import build_episode_storage_plan, verify_static_isolation
from ..verifier_core import _verification_scope
from .counters import BACKING_WORDS, CounterAllocator, paired_qkv_arrivals, verify_paired_qkv
from .execution_plan import RCB_SIZE
from .physical_ir import LaunchPolicy, PhysicalPlan, encoder_windows, verify_launch_policies


CUDA_DELTA_WIDTHS = (64, 128)
CUDA_SPARSE_WIDTHS = (128, 256)
CUDA_BLOCK_GROUPS = {"nvfp4": 16, "mxfp8": 32}
CUDA_BLOCK_ARCHES = ("sm100", "sm103")
_CUDA_ROW_OPS = frozenset({
    OpKind.EmbeddingLookup, OpKind.RMSNorm, OpKind.PositionalEncode, OpKind.KVQuantCommit,
    OpKind.CrossBlockMix, OpKind.GatedLowRankMix, OpKind.TopKRouter, OpKind.ElementwiseAct,
    OpKind.RowReduce, OpKind.RecurrentCell, OpKind.ShortlistGather, OpKind.StochasticSelect,
    OpKind.TreeVerifyCommit, OpKind.CustomOp,
})


def verify_cuda_dims(*dims):
    require(all(type(d) is int and 0 < d < 2**31 for d in dims),
            "expected positive int32 dimensions")


def verify_cuda_flash(h, kv, hd, kv_codec, *, d_v=None):
    verify_cuda_dims(h, kv, hd)
    if d_v is not None:
        verify_cuda_dims(d_v)
    require(kv_codec in ("fp8", "fp8_e4m3fn", "bf16") and h % kv == 0
            and (hd if d_v is None else d_v) <= 512,
            "expected FP8 or BF16 grouped heads with HD <= 512")


def verify_cuda_moe(experts, top_k, d_model, ffn_dim, codec, gate_cap, up_cap):
    verify_cuda_dims(experts, top_k, d_model, ffn_dim)
    group = {"nvfp4": 16, "mxfp8": 32, "q4_g64": 64, "bf16": 1}.get(codec)
    require(group and top_k <= experts and all(
        0 <= c <= float.fromhex("0x1.fffffep127") for c in (gate_cap, up_cap)),
        "invalid grouped MoE configuration")
    require(d_model % group == ffn_dim % group == 0,
            "MoE dimensions must contain full codec groups")
    return group


def kernel_launch_geometry(op_kind: str, shape: tuple[int, ...], *, split_k: int = 1
                           ) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    """Return grid, block and shared-memory footprint for one emitted entry point.

    Shapes are (M,N,K) for linear kernels, (B,H,splits) for flash decode,
    (B,L,H) for prefill, (tiles,output_width) for expert projections and
    (tokens,) for their reduction. Delta takes (B,Hv,Dv), tree kernels (B,M),
    and row kernels (rows,) with an additional rank for hyper-connection read.
    The footprint includes static arrays. Only hyper-connection read
    requires dynamically allocated shared memory.
    """
    verify_cuda_dims(*shape, split_k)
    kind = op_kind.lower().removeprefix("selkie_")
    warp = (32, 1, 1)
    dense = ("w8a8", "fp16", "bf16", "fp8", "fp8_e4m3fn")
    linear = kind.removeprefix("dense_")
    if linear in CUDA_BLOCK_GROUPS:
        m, n, k = shape
        require(split_k == 1, "block-scaled linear has no split-K kernel")
        require(k % CUDA_BLOCK_GROUPS[linear] == 0, "linear requires complete codec groups")
        require(m <= 65535, "invalid CUDA linear grid height")
        return (n, m, 1), warp, 0
    if kind in ("dense", "linear") or linear in dense:
        m, n, _ = shape
        return ((n+7)//8, (m+15)//16, split_k), warp, 24*8*4
    if kind == "split_k_reduce" or (linear.endswith("_split_k_reduce")
                                    and linear.removesuffix("_split_k_reduce") in dense):
        m, n = shape[:2]
        return ((m*n+255)//256, 1, 1), (256, 1, 1), 0
    if kind in ("q4_g64", "q4_g64_linear"):
        m, n, _ = shape
        return (n, m, 1), warp, 0
    if kind in ("flash_decode", "flash_decoding", "flash_merge"):
        batch, heads, *rest = shape
        splits = rest[-1] if rest else split_k
        return (batch*heads, 1 if kind == "flash_merge" else splits, 1), warp, 0
    if kind == "prefill_attention":
        batch, length, heads, *_ = shape
        return ((length+15)//16, heads, batch), warp, 16*8*4
    if kind in ("grouped_moe", "grouped_moe_gate_up", "grouped_moe_down"):
        tiles, width = shape
        return ((width+7)//8, tiles, 1), warp, 0
    if kind == "dilated_conv4":
        batch, steps = shape
        return (steps, batch, 1), warp, 0
    delta, _, width = kind.partition("_dk")
    if delta in ("delta_step", "delta_verify", "delta_commit") and (
            kind == delta or width in tuple(map(str, CUDA_DELTA_WIDTHS))):
        batch, heads, width = shape
        return (heads*width, batch, 1), warp, 0
    if kind == "hyper_connection_read":
        rows, rank = shape
        return (rows, 1, 1), warp, rank*4
    if kind in ("grouped_moe_reduce", "hyper_connection_inject", "sparse_indexer_attention",
                *(f"sparse_indexer_attention_d{hd}" for hd in CUDA_SPARSE_WIDTHS), "cert_rotate"):
        rows, = shape
        return (rows, 1, 1), warp, 0
    if kind in ("verify_zero_u64_kernel", "cert_roundtrip"):
        count, = shape
        chunk = 2048 if kind == "verify_zero_u64_kernel" else 256
        return ((count+chunk-1)//chunk, 1, 1), (256, 1, 1), 0
    raise ValueError(f"unknown CUDA kernel {op_kind!r}")


def verify_cuda_geometry(grid, threads, shared_bytes, profile=None):
    require(type(grid) is tuple and type(threads) is tuple and len(grid) == len(threads) == 3
            and all(type(d) is int and 0 < d < 2**31 for d in (*grid, *threads))
            and prod(threads) <= 1024 and max(grid[1:]) <= 65535 and threads[2] <= 64
            and type(shared_bytes) is int and 0 <= shared_bytes < 2**32,
            "invalid kernel dimensions")
    if profile is not None:
        require(prod(threads) <= profile.max_threads and shared_bytes <= profile.shared_bytes,
                "kernel launch exceeds CUDA target limits")


@dataclass(frozen=True, slots=True)
class CudaLaunch:
    op_id: str
    kernel_name: str
    grid: tuple[int, int, int]
    threads: tuple[int, int, int]
    shared_bytes: int
    kernel_shape: tuple[int, ...] = ()
    split_k: int = 1
    arch: str = ""
    policy: LaunchPolicy = LaunchPolicy()
    weight_layouts: tuple[tuple[str, str], ...] = ()
    route: str = ""
    workspace_bytes: int = 0


def cuda_tile_geometry(shape, tile, width):
    """Map a tile to one warp per row. The binding masks any tail in each stream."""
    rows, *dims = shape
    require(rows % width == 0 and 1 <= tile.tile_m <= width, "invalid CUDA tile width")
    heads = dims[0] if dims else 1
    height = tile.tile_m if tile.shared_kv_across_m else 1
    groups = rows // width * ((width + height - 1) // height)
    return (groups * heads, tile.kv_splits, 1), (32, height, 1), tile.sram_bytes


def _physical_kernels(op, schedule, batch, steps, widths, weights, arch, flash_splits, *,
                      input_dtypes=None, decode_route: str = "split"):
    """Expand one logical operation into its ordered CUDA dispatches."""
    def kernel(name, shape, suffix="", split=1):
        name = "selkie_" + name
        grid, threads, shared = kernel_launch_geometry(name, shape, split_k=split)
        return CudaLaunch(op.op_id + suffix, name, grid, threads, shared, shape, split)

    attrs = dict(op.attrs)
    rows = batch * steps
    if op.op is OpKind.Linear:
        codec = attrs["codec"]
        verify_cuda_linear(arch, codec, schedule)
        require(op.inputs and op.inputs[0] in widths and len(op.weights) == 1,
                "missing CUDA linear input or weight")
        weight = weights[op.weights[0]]
        require(len(weight.shape) == 2 and weight.codec == codec, "invalid CUDA linear weight")
        n, k = weight.shape
        if codec in CUDA_BLOCK_GROUPS:
            verify_cuda_dims(n, k)
            require(weight.group_size == CUDA_BLOCK_GROUPS[codec], "invalid linear group size")
            block_scale_dtype(codec, weight.scale_dtype)
            bf16 = ("bf16", "bfloat16")
            require(input_dtypes and input_dtypes.get(op.inputs[0]) in bf16
                    and all(t.dtype in bf16 for t in op.outputs),
                    "block-scaled linear requires BF16 input and output")
            require(len(op.outputs) == 1 and not (attrs["rot128"] or attrs["bias"] or attrs["softcap"]),
                    "unsupported block-scaled linear transform or output split")
        # A shared matrix can project each stream of a wider row independently.
        streams, tail = divmod(widths[op.inputs[0]], k)
        require(not tail and streams and n == sum(attrs["segments"])
                and tuple(t.shape[-1] for t in op.outputs) == tuple(
                    streams * d for d in attrs["segments"]), "invalid CUDA linear dimensions")
        shape = rows * streams, n, k
        if codec == "w8a8":
            require(shape[2] < 131072, "signed int8 dot may overflow INT32")
        if codec == "q4_g64":
            require(shape[2] % 64 == 0, "Q4 requires whole groups of 64")
            yield kernel("q4_g64_linear", shape)
            return
        if codec in ("fp8", "fp8_e4m3fn"):
            codec = "fp8"
        name = "dense_" + codec
        yield kernel(name, shape, split=schedule.split_k)
        if schedule.split_k > 1:
            yield kernel(name + "_split_k_reduce", shape, ".split_k_reduce")
    elif op.op is OpKind.GroupedMoE:
        require(op.inputs and len(op.outputs) == 1, "invalid CUDA grouped MoE operands")
        d = op.outputs[0].shape[-1]
        e, f = attrs["E"], attrs["f"]
        verify_cuda_moe(e, attrs["K"], d, f, attrs["codec"], attrs["gate_cap"], attrs["up_cap"])
        require(widths.get(op.inputs[0]) == d and not attrs["fused_conv"]
                and tuple(weights[w].shape for w in op.weights) == ((e, 2*f, d), (e, d, f))
                and all(weights[w].codec == attrs["codec"] for w in op.weights),
                "unsupported CUDA grouped MoE weights or fused convolution")
        # The first route of each expert opens a tile. Every extra tile
        # costs 16 further routes. Unused tiles have a negative expert ID.
        routes = rows * attrs["K"]
        verify_cuda_dims(routes)
        used = min(routes, e)
        tiles = used + (routes - used) // 16
        yield kernel("grouped_moe_gate_up", (tiles, f))
        yield kernel("grouped_moe_down", (tiles, d), ".down")
        yield kernel("grouped_moe_reduce", (rows,), ".reduce")
    elif op.op is OpKind.GQAAttention:
        verify_cuda_flash(attrs["H"], attrs["KV"], attrs["HD"], attrs["kv_codec"])
        q, kv = attrs["H"] * attrs["HD"], attrs["KV"] * attrs["HD"]
        require(tuple(widths.get(x) for x in op.inputs[:3]) == (q, kv, kv)
                and len(op.outputs) == 1 and op.outputs[0].shape[-1] == q,
                "invalid CUDA grouped attention widths")
        require(decode_route in ("direct", "split"), "invalid decode route")
        shape = rows, attrs["H"], flash_splits
        decode = kernel("flash_decode", shape)
        if decode_route == "direct":
            require(flash_splits == 1, "direct decode requires one split")
            yield replace(decode, route="direct")
        else:
            workspace = rows * attrs["H"] * flash_splits * (attrs["HD"] + 2) * 4
            yield replace(decode, route="split", workspace_bytes=workspace)
            yield replace(kernel("flash_merge", shape, ".merge"), route="split", workspace_bytes=workspace)
    elif op.op is OpKind.CausalConv:
        require(len(op.outputs) == 1 and attrs["taps"] == 4 and attrs.get("dilation", 1) in (1, 3),
                "unsupported CUDA convolution dimensions")
        verify_cuda_dims(op.outputs[0].shape[-1])
        yield kernel("dilated_conv4", (batch, steps))
    elif op.op is OpKind.GatedDeltaNet:
        hk, hv, dk, dv = (attrs[k] for k in ("H_k", "H_v", "D_k", "D_v"))
        verify_cuda_dims(hk, hv, dk, dv)
        # D_k is specialized. D_v is dynamic, but state and journal offsets
        # within each batch are computed with unsigned 32-bit arithmetic.
        require(dk in CUDA_DELTA_WIDTHS and hv % hk == 0 and
                max(hv * dv * dk, steps * hk * dk, steps * hv * dv) <= 2**32,
                "unsupported CUDA DeltaNet dimensions")
        yield kernel(f"delta_verify_dk{dk}", (batch, hv, dv))
    elif op.op is OpKind.SparseIndexerAttention:
        verify_cuda_dims(attrs["index_heads"], attrs["index_dim"], attrs["budget"],
                         attrs["H"], attrs["KV"], attrs["HD"])
        require(attrs["HD"] in CUDA_SPARSE_WIDTHS and attrs["block_size"] == 4
                and attrs["H"] % attrs["KV"] == 0 and attrs["KV"] * attrs["HD"] < 2**31
                and attrs["index_heads"] * attrs["index_dim"] <= 2**32,
                "unsupported CUDA sparse attention dimensions")
        yield kernel(f"sparse_indexer_attention_d{attrs['HD']}", (rows,))
    elif op.op is OpKind.HyperConnection and attrs["mode"] in ("inject", "read", "final"):
        c, d, rank = attrs["C"], attrs["d"], attrs["rank"]
        verify_cuda_dims(c, d, rank)
        require(c * d * max(rank, c) <= 2**32, "unsupported CUDA hyper-connection dimensions")
        if attrs["mode"] == "inject":
            yield kernel("hyper_connection_inject", (rows,))
        else:
            yield kernel("hyper_connection_read", (rows, rank))
    elif op.op in _CUDA_ROW_OPS or op.op is OpKind.HyperConnection and attrs["mode"] == "init":
        # No built-in entry point. Custom row kernels must explicitly bind
        # and verify this one-warp-per-row contract to run on a live graph.
        yield CudaLaunch(op.op_id, op.op.name, (rows, 1, 1), (32, 1, 1), 0)
    else:
        raise ValueError(f"unsupported CUDA operation {op.op.name}")


def verify_cuda_launch(arch, bucket_m, flash_splits=1):
    """The static CUDA graph ABI, shared by admission and graph construction."""
    require(arch in NVIDIA_ARCHES and type(bucket_m) is int and bucket_m in (1, 4, 8),
            "unsupported CUDA architecture or bucket")
    require(type(flash_splits) is int and 1 <= flash_splits <= 32,
            "expected flash_splits in [1, 32]")


def cuda_row_positions(active, bucket, ctx, max_ctx):
    """Place the causal chain in the allocation, even for a short KV prefix."""
    require(type(active) is int and 1 <= active <= bucket and type(max_ctx) is int
            and active <= max_ctx < 2**31, "invalid CUDA active width or max_len")
    require(type(ctx) is int and 1 <= ctx <= max_ctx, "invalid CUDA context")
    start = max(0, ctx - active)
    positions = tuple(range(start, start + active))
    require(all(0 <= pos < max_ctx for pos in positions), "CUDA row position outside max_len")
    return positions


def cuda_launches(plan, arch, bucket_m, flash_splits, profile=None, *, policies=None,
                  decode_route: str = "split"):
    """Expand and check every stage before admitting or recording a CUDA graph."""
    verify_cuda_launch(arch, bucket_m, flash_splits)
    model = plan.model
    require(bucket_m <= model.max_verify_m, "CUDA bucket exceeds model verification width")
    if policies is not None:
        verify_launch_policies(model, policies, has_pdl=load_nvidia_table(arch)["has_pdl"])
    weights = {w.name: w for pack in model.weight_packs for w in pack.weights}
    widths = {t.name: t.shape[-1] for op in model.ops for t in op.outputs if t.shape}
    dtypes = {t.name: t.dtype for op in model.ops for t in op.outputs}
    launches = {}
    for op, schedule in zip(model.ops, plan.choices, strict=True):
        policy = policies[op.op_id] if policies else LaunchPolicy()
        tile = policy.attention
        splits = tile.kv_splits if tile else flash_splits
        stages = tuple(_physical_kernels(op, schedule, model.max_batch, bucket_m,
                                         widths, weights, arch, splits, input_dtypes=dtypes,
                                         decode_route=decode_route))
        layouts = tuple((weights[n].codec, weights[n].scale_dtype) for n in op.weights)
        if op.op is OpKind.Linear and layouts[0][0] in CUDA_BLOCK_GROUPS:
            codec, scale = layouts[0]
            layouts = ((codec, block_scale_dtype(codec, scale)),)
        stages = tuple(replace(k, arch=arch, policy=policy, weight_layouts=layouts) for k in stages)
        if tile:
            require(tile.op_id == op.op_id and op.op in (OpKind.GQAAttention, OpKind.SparseIndexerAttention),
                    "invalid CUDA attention binding")
            first = stages[0]
            grid, threads, shared = cuda_tile_geometry(first.kernel_shape, tile, bucket_m)
            stages = (replace(first, kernel_name=first.kernel_name + "_tiled",
                              grid=grid, threads=threads, shared_bytes=shared), *stages[1:])
        for stage in stages:
            verify_cuda_geometry(stage.grid, stage.threads, stage.shared_bytes, profile)
        launches[op.op_id] = stages
    return launches


def verify_cuda_linear(arch, codec, schedule):
    """Only admit the native linear entry points available on this target."""
    if codec in CUDA_BLOCK_GROUPS:
        require(arch in CUDA_BLOCK_ARCHES, "block-scaled linear requires sm100 or sm103")
        require(type(schedule.split_k) is int and schedule.split_k == 1,
                "block-scaled linear has no split-K kernel")
        return
    require(codec in ("w8a8", "fp16", "bf16", "fp8", "fp8_e4m3fn", "q4_g64"),
            "unsupported CUDA linear codec")
    if codec == "q4_g64":
        require(schedule.split_k == 1, "Q4 linear has no split-K kernel")
    if codec == "bf16":
        require(arch != "sm75", "native BF16 MMA requires sm80 or later")
    if codec in ("fp8", "fp8_e4m3fn"):
        require(arch in ("sm89", "sm90", "sm100", "sm103"), "native FP8 MMA requires sm89 or later")


def cuda_storage(plan: PhysicalPlan):
    """Whole mutable slots, per-round clears and control slot for a verified plan."""
    storage = build_episode_storage_plan(plan.model)
    scratch = tuple((s.allocation, s.start, s.stop - s.start) for s in storage.round_wipe)
    # The graph ABI reserves a base slab even for fully unsplit projections.
    slabs = sorted({0, *(c.slab_id for c in plan.counters)})
    clears = tuple((f"__ltw_{i}__", 0, BACKING_WORDS * 4) for i in slabs)
    rcb = "__rcb__"
    return (*plan.wipe_manifest, *scratch, *clears, (rcb, 0, RCB_SIZE)), clears, rcb


def _slots(op, schedule):
    attrs = dict(op.attrs)
    if op.op is OpKind.JoinReduce and attrs["mode"] == "ltw_slab":
        return attrs["slots"]
    if schedule.sync_mode == "none":
        return 0
    require(schedule.sync_mode == "ltw_slab" and schedule.split_k > 1
            and op.op is OpKind.Linear, "expected a split projection for LTW")
    segments = attrs["segments"]
    if segments == (3072, 1024, 1024, 384, 24, 3072):
        # Q, relative features, sinks and output gate share one 6552-column plane.
        counts = paired_qkv_arrivals(schedule.split_k)
        verify_paired_qkv(counts, schedule.split_k)
        return len(counts)
    return sum((width + 63) // 64 for width in segments)


def auto_fuse_cuda_model(spec, *, profile=None, overlay=None, prefusion=None, cost_guided=True,
                         allow_sibling_fusion=True, programs=(), target=None, **kwargs):
    """Run offline CUDA fusion independently of canonical physical lowering."""
    from .auto_fuse import run_auto_fusion_pipeline

    return run_auto_fusion_pipeline(
        spec, backend="cuda", profile_or_hw=profile, overlay=overlay, prefusion=prefusion,
        cost_guided=cost_guided, allow_sibling_fusion=allow_sibling_fusion,
        programs=programs, target=target, **kwargs)


@_verification_scope
def lower(model, profile=None, choices=(), *, flash_splits=16, registry=None) -> PhysicalPlan:
    """Use one schedule per logical op. The default is a serial unsplit launch."""
    if profile is not None and profile.tpu is not None:
        from .tpu_plan import lower_tpu_model
        return lower_tpu_model(model, profile, choices, registry=registry)
    proof = verify_static_isolation(model, registry=registry)
    ops = model.ops
    require(type(choices) is tuple, "expected immutable schedule choices")
    choices = choices or (Schedule(),) * len(ops)
    require(len(ops) == len(choices), "one schedule required per operation")
    cuda = profile is not None and schedule_backend(profile) == "cuda_cute"
    if cuda:
        cuda_row_positions(model.max_verify_m, model.max_verify_m, model.max_len, model.max_len)
    requests = []
    for op, sched in zip(ops, choices, strict=True):
        require(type(sched) is Schedule and sched.split_k > 0 and sched.simdgroups > 0
                and min(sched.tile_k, sched.tile_m, sched.tile_n) > 0, "invalid launch schedule")
        if profile is not None:
            require(sched.simdgroups * profile.warp_size <= profile.max_threads, "threadgroup limit")
        slots = _slots(op, sched)
        if slots:
            requests.append(slots)
    windows = tuple(encoder_windows(model))
    plan = PhysicalPlan(model, choices, windows, CounterAllocator.allocate(requests), proof.wipe_manifest)
    verify_static_isolation(model, plan, registry=registry)
    if cuda:
        cuda_launches(plan, schedule_arch(profile), model.max_verify_m, flash_splits, profile)
    return plan


@_verification_scope
def verify_plan(plan: PhysicalPlan, profile=None, *, registry=None):
    require(type(plan) is PhysicalPlan, "expected physical plan")
    proof = verify_static_isolation(plan.model, plan, registry=registry)
    require(plan == lower(plan.model, profile, plan.choices, registry=registry), "noncanonical round plan")
    return proof
