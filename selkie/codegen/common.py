"""Resource planning and row-cooperative lowering for named-axis SSA.

Grid X owns a whole row. Grid Y partitions a reduction or a disjoint
strip of its input. The IR supplies the physical descriptor factories.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
from math import ceil, prod
import re
from types import MappingProxyType

from ..algebra.layout import check_memory_bounds, prove_vector
from ..contracts import OrderPolicy
from ..rope import compute_inv_freq_f32, compute_rope_mscale_f32


@dataclass(frozen=True)
class TargetSpec:
    name: str
    backend: str
    wave_size: int = 32
    max_tg_mem_bytes: int = 49152
    hard_tg_mem_bytes: int = 49152
    max_threads: int = 1024
    max_args: int = 64
    vector_width: int = 4
    lds_banks: int = 0
    vmem_limit_bytes: int = 0
    tile: tuple[int, int] = (1, 1)
    single_tg_budget: int = 4096
    language: str = ""
    math_mode: str = ""

    def __post_init__(self):
        if self.backend not in ("msl", "cuda", "hip", "pallas"):
            raise ValueError("unknown backend")
        if self.wave_size not in ((32, 64) if self.backend == "hip" else (32,)):
            raise ValueError("unsupported wave size")
        if not 0 <= self.max_tg_mem_bytes <= self.hard_tg_mem_bytes:
            raise ValueError("invalid shared memory budget")
        if self.backend == "msl" and self.hard_tg_mem_bytes > 32768:
            raise ValueError("Metal portable threadgroup memory cap exceeded")
        if self.backend == "hip" and self.lds_banks != 32:
            raise ValueError("HIP lowering requires 32 LDS banks")
        if (min(self.single_tg_budget, self.max_args, *self.tile) < 1
                or self.max_threads < self.wave_size or self.vector_width not in (1, 2, 4)):
            raise ValueError("invalid launch limits")

    @property
    def simd_width(self):
        return self.wave_size

    @property
    def warp_size(self):
        return self.wave_size

    def check_vmem(self, actual):
        ceiling = {t.name: t.vmem_limit_bytes for t in (PALLAS_TPU_V5E, PALLAS_TPU_V6E)}
        check_memory_bounds(actual, configured=self.vmem_limit_bytes, architecture=ceiling.get(self.name))


MSL_4_1 = TargetSpec("metal4.1", "msl", max_tg_mem_bytes=16384, hard_tg_mem_bytes=32768,
                     max_args=30, language="MTLLanguageVersion4_1", math_mode="MTLMathModeSafe")
CUDA_SM89 = TargetSpec("sm_89", "cuda")
CUDA_SM90 = TargetSpec("sm_90", "cuda")
CUDA_SM100A = TargetSpec("sm_100a", "cuda")
CUDA_SM103A = TargetSpec("sm_103a", "cuda")
HIP_WAVE32 = TargetSpec("rdna", "hip", 32, 32768, 32768, lds_banks=32)
HIP_WAVE64 = TargetSpec("gfx942", "hip", 64, 65536, 65536, lds_banks=32)
PALLAS_TPU_V5E = TargetSpec("v5e", "pallas", tile=(8, 128), vmem_limit_bytes=16 << 20)
PALLAS_TPU_V6E = replace(PALLAS_TPU_V5E, name="v6e", vmem_limit_bytes=48 << 20)
BACKEND_TARGETS = MappingProxyType({
    "msl": MSL_4_1, "cuda": CUDA_SM90, "hip": HIP_WAVE64, "pallas": PALLAS_TPU_V6E,
    "hip_wave32": HIP_WAVE32, "hip_wave64": HIP_WAVE64,
    **{t.name: t for t in (MSL_4_1, CUDA_SM89, CUDA_SM90, CUDA_SM100A, CUDA_SM103A,
                           HIP_WAVE32, HIP_WAVE64, PALLAS_TPU_V5E, PALLAS_TPU_V6E)}
})


@dataclass(frozen=True)
class EmittedKernel:
    name: str
    backend: str
    target: TargetSpec
    source: str
    entry_points: tuple[str, ...]
    stages: tuple
    shared_mem_bytes: int
    vmem_bytes: int
    register_estimate: int
    cache_key: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class EmittedBundle:
    kernels: tuple[EmittedKernel, ...]

    @property
    def entry_points(self):
        return tuple(e for k in self.kernels for e in k.entry_points)


def shape_of(axes, dims):
    return tuple(dims[a] for a in axes)


def strides(shape):
    return tuple(prod(shape[i + 1:]) for i in range(len(shape)))


def _kind(n):
    return type(n).__name__


def _has_indexed_load(ops, ids):
    return any(_kind(ops[i]) == "Load" and ops[i].index for i in ids)


def _defs(n):
    if _kind(n) == "Store":
        return ()
    if _kind(n) == "QuantDequant" and not n.decode:
        return n.out, n.scale
    if _kind(n) == "RowOrBlockReduce" and n.op == "topk":
        return n.out, n.indices
    if _kind(n) == "RowOrBlockReduce" and n.run_start:
        return n.out, n.run_start, n.run_length
    return (n.out,)


@dataclass(frozen=True)
class _Dispatch:
    exports: tuple = ()
    imports: tuple = ()
    partial: int | None = None
    merge: tuple = ()
    stores: tuple = ()
    histogram: str = ""
    validation: tuple = ()
    invalid_rows: str = ""


_ROUTE_TILE = 128


@dataclass(frozen=True)
class _Ranking:
    routes: int
    experts: int
    buffer: str

    @property
    def tiles(self):
        return ceil(self.routes / _ROUTE_TILE)

    @property
    def histogram_bytes(self):
        return 4 * self.tiles * self.experts

    @property
    def scratch_bytes(self):
        # Histogram and inclusive ends, stable local offsets and two
        # expert vectors. Keep a separate lane for the no-winner sentinel.
        return 4 * ((2 * self.tiles + 2) * (self.experts + 1) + self.tiles * _ROUTE_TILE)


@dataclass(frozen=True)
class SubgraphSchedule:
    program: object
    target: TargetSpec
    dims: dict
    values: dict
    bindings: tuple
    live_ranges: dict
    dependency_levels: tuple
    vector_width: int
    stages: tuple
    shared_mem_bytes: int
    vmem_bytes: int
    register_estimate: int
    cache_key: str
    dispatches: tuple
    workspace: dict
    exported_buffers: dict
    rankings: dict
    ranking_bytes: int
    scatter_status: dict
    block_m: int | None = None


def _vmem(d, bindings, values, live, batch, outputs):
    def rounded(x, tile):
        return ceil(x / tile) * tile

    def block(t):
        shape = shape_of(t.axes, d)
        if t.axes.startswith("m") or t.name in outputs:
            return batch * rounded(prod(shape[1:]), 128)
        if len(shape) < 2:
            return 8 * rounded(prod(shape), 128)
        return rounded(shape[0], 8) * rounded(prod(shape[1:]), 128)

    resident = sum(block(t) for t in bindings) + batch * 128
    sizes = {k: prod(batch if a == "m" else d[a] for a in t.axes) for k, t in values.items()}
    return 4 * (resident + max(sum(sizes[x] for x in names) for names in live))


def _slots(n, values):
    """Per-row scratch shapes. Softmax keeps separate maxima and masses."""
    if _kind(n) == "QuantDequant" and not n.decode:
        return {n.scale: values[n.scale].axes}
    if _kind(n) != "RowOrBlockReduce":
        return {}
    axes = values[n.out].axes
    if n.op == "softmax":
        axes = axes.replace(n.axis, "")
    return {k: axes for k in _defs(n)}


def _padded(size, target):
    banks = target.lds_banks
    return size + (size - 1) // banks if banks else size


def _aux(values, key, suffix):
    """Give a partial's second component a name outside the SSA namespace."""
    name = key + "_" + suffix
    while name in values:
        name += "_"
    return name


def _target(target):
    if isinstance(target, str):
        if target not in BACKEND_TARGETS:
            raise ValueError(f"unknown code generation target {target}")
        return BACKEND_TARGETS[target]
    return target


def schedule_program(program, target, block_m=None):
    """Plan the row DAG and its inter-dispatch buffers without compiling code.

    A dispatch consumes every preceding dispatch in sequence. Multiple partial
    reductions can share a merge kernel. The target budget is in logical
    reduction elements, independently of byte limits on physical scratch.
    """
    target = _target(target)
    values = program.validate()
    d, ops = dict(program.dims), program.ops
    tiled = program.row_schedule == "register_row"
    heads = program.row_schedule == "head_local"
    budget = 16384 if tiled else target.single_tg_budget
    deps = [program.dependencies(n) for n in ops]
    producers, bindings, first, last = {}, {}, {}, {}
    levels, stores, splits, runs = [], [], {}, []
    threads = min(128, target.max_threads // target.wave_size * target.wave_size)
    if heads and threads != 128:
        raise ValueError("head schedule needs four 32-lane groups")
    requested = {n.reduction_stage.threads_per_group for n in ops
                 if _kind(n) == "RowOrBlockReduce" and n.reduction_stage}
    if requested:
        if len(requested) != 1:
            raise ValueError("incompatible thread counts in a fused row")
        threads = requested.pop()
        if threads > target.max_threads or threads % target.wave_size:
            raise ValueError("expected a whole number of waves within the thread budget")
    vector = min(program.tile_spec.vec_width, target.vector_width)
    for i, n in enumerate(ops):
        levels.append(max((levels[producers[k]] + 1 for k in deps[i]), default=0))
        for key in deps[i]:
            last[key] = i
        for key in _defs(n):
            producers[key] = first[key] = last[key] = i
        if _kind(n) in ("Load", "Store"):
            bindings[n.tensor.name] = n.tensor
            if _kind(n) == "Store":
                stores.append(i)
        if _kind(n) == "QuantDequant" and not n.decode and n.codec == "i8":
            # One scale covers the flattened row, including all outer blocks.
            axes = values[n.src].axes[1:]
            extent = prod(d[a] for a in axes)
            if extent > budget:
                splits[i] = program.reduction_type(
                    mode="split_2pass", split_axis=axes[-1],
                    split_factor=ceil(extent / budget),
                    threads_per_group=threads, merge_op="max")
        if _kind(n) != "RowOrBlockReduce":
            continue
        if n.op == "expert_runs":
            runs.append(i)
            continue
        extent = d[n.axis]
        spec = n.reduction_stage
        limit = min(budget, 64) if n.op == "topk" and extent >= 128 else budget
        if extent > limit or (spec and spec.mode == "split_2pass"):
            factor = max(ceil(extent / limit), spec.split_factor if spec else 1)
            if not 2 <= factor <= extent:
                raise ValueError("invalid reduction split factor")
            merge = {"topk": "topk_merge", "argmax": "max", "max": "max",
                     "min": "min", "softmax": "lse", "lse": "lse"}.get(n.op, "sum")
            splits[i] = program.reduction_type(mode="split_2pass", split_axis=n.axis,
                split_factor=factor, threads_per_group=threads, merge_op=merge)
    live = [tuple(k for k in first if first[k] <= i <= last[k]) for i in range(len(ops))]
    regs = 16 + max(map(len, live)) + 2 * vector
    if (heads or tiled) and (splits or runs):
        raise ValueError("local row schedule cannot split")
    if tiled:
        regs += ceil(d["d"] / threads)
    pallas = target.backend == "pallas"
    if pallas and (type(target.vmem_limit_bytes) is not int or target.vmem_limit_bytes <= 0):
        raise ValueError("Pallas VMEM limit exceeded or missing")
    batch = ceil(d["m"] / 8) * 8 if runs else 8
    rankings = {}
    ranking_bytes = 0
    for i in runs:
        n = ops[i]
        routes = (batch if pallas else d["m"]) * d[n.axis]
        if routes > 2**31 - 1:
            raise ValueError("padded route count exceeds signed int32")
        experts = program.expert_bound(n.src)
        scratch = 4 * routes ** 2
        if experts and routes > _ROUTE_TILE:
            rank = _Ranking(routes, experts, _aux(values, n.src, "histogram"))
            if ((rank.tiles + 2) * (experts + 1) <= 2**31 - 1
                    and rank.tiles * _ROUTE_TILE <= 2**31 - 1
                    and rank.scratch_bytes < scratch
                    and (pallas or 4 * (experts + 1) <= target.max_tg_mem_bytes)):
                rankings[n.src] = rank
                scratch = rank.scratch_bytes
        if pallas:
            ranking_bytes = max(ranking_bytes, scratch)
    vmem = 0
    if block_m is not None and (not pallas or type(block_m) is not int
                                or block_m not in (8, 16, 32, 64, 128, 256)):
        raise ValueError("block_m requires a Pallas power-of-two block from 8 to 256")
    if pallas:
        scatter = 4 * 128 * sum(bool(ops[j].index) for j in stores)
        requested_bytes = max((s.vmem_bytes for s in program.stages), default=0)
        # Stable ranks compare every row. Other programs can double buffer
        # independent row blocks, with a single native tile as the fallback.
        if runs:
            candidates = (batch,)
        elif block_m is not None:
            candidates = (block_m,)
        else:
            padded = ceil(d["m"] / 8) * 8
            candidates = (n for n in (128, 64, 32, 16, 8) if n <= padded)
        for block_m in candidates:
            size = _vmem(d, bindings.values(), values, live, block_m, program.outputs)
            size += scatter * block_m
            size += ranking_bytes
            vmem = max(size, requested_bytes)
            if runs or block_m == 8 or 2 * vmem <= target.vmem_limit_bytes:
                break
        else:
            raise ValueError(f"VMEM limit too small for double buffering block_m={block_m}")
    stages, dispatches, workspace = [], [], {}
    external, partials, exported = set(), {}, {}

    def closure(keys):
        pending, seen = list(keys), set()
        while pending:
            k = pending.pop()
            if k in external or producers[k] in seen:
                continue
            j = producers[k]
            seen.add(j)
            if (j not in partials or _kind(ops[j]) == "QuantDequant"
                    or ops[j].op == "softmax"):
                pending.extend(deps[j])
        return seen

    def append(kind, ids, spec, dispatch):
        nonlocal vmem, regs
        sid = len(stages)
        shared = 4 * (rankings[dispatch.histogram].experts + 1) if dispatch.histogram else 0
        if not pallas and tiled:
            shared = 4 * (threads // 32)
        elif not pallas and not heads:
            for j in ids:
                if j == dispatch.partial:
                    continue
                if j in partials and getattr(ops[j], "op", "") == "prefix_scan":
                    continue
                count = 2 if getattr(ops[j], "op", "") == "softmax" else 1
                for axes in _slots(ops[j], values).values():
                    shared += 4 * count * _padded(prod(d[a] for a in axes if a != "m"), target)
        if sid < len(program.stages):
            request = program.stages[sid]
            shared = max(request.shared_bytes, shared)
            vmem = max(request.vmem_bytes, vmem)
            regs = max(request.register_estimate, regs)
        if shared > target.max_tg_mem_bytes:
            raise ValueError(f"shared threadgroup memory {shared} exceeds budget {target.max_tg_mem_bytes}")
        if pallas or vmem:
            target.check_vmem(vmem)
        grid_y = spec.split_factor if kind == "split_partials" else 1
        if heads and not pallas and not dispatch.validation:
            grid_y = ceil((d["h"] + 2 * d["k"]) / 4)
        grid_x = 1 if dispatch.histogram or dispatch.validation else d["m"]
        if not pallas and _has_indexed_load(ops, ids):
            key = ops[dispatch.partial].out if dispatch.partial is not None else f"stage_{sid}"
            flag = _aux(values.keys() | workspace.keys(), key, "invalid_rows")
            workspace[flag] = ("i32", d["m"])
            dispatch = replace(dispatch, invalid_rows=flag)
        stage = program.stage_type(stage_id=sid, name=f"stage_{sid}", kind=kind,
            op_ids=tuple(sorted(ids)), grid_dims=(grid_x, grid_y, 1), block_dims=(threads, 1, 1),
            vector_width=vector, shared_bytes=shared, vmem_bytes=vmem, barrier_guarded=True,
            reduction_stage=spec, register_estimate=regs)
        stages.append(stage)
        dispatches.append(dispatch)

    def reserve(k):
        if k in exported:
            return
        t = values[k]
        name = k
        while name in workspace or (name != k and name in values):
            name = "export_" + name
        exported[k] = name
        workspace[name] = (t.dtype, d["m"] * prod(d[a] for a in t.axes if a != "m"))

    # Partition a contraction before selection so later gathers can still
    # read original scores independently of the ranking expression.
    mode = "warp_shuffle" if any(
        _kind(n) == "RowOrBlockReduce" and n.reduction_stage
        and n.reduction_stage.mode == "warp_shuffle" for n in ops) else "single_tg"
    single = program.reduction_type(mode=mode, threads_per_group=threads)
    for i, spec in splits.items():
        n = ops[i]
        if _kind(n) == "QuantDequant":
            append("split_partials", closure(deps[i]) | {i}, spec,
                   _Dispatch((), tuple(sorted(external)), i, tuple(partials)))
            partials[i] = spec.split_factor
            workspace[n.scale] = ("f32", d["m"] * spec.split_factor)
        elif n.op == "topk":
            dots = [ops[j].out for j in sorted(closure([n.src]))
                    if _kind(ops[j]) == "RowOrBlockReduce" and ops[j].op == "dot"
                    and n.axis in values[ops[j].out].axes]
            cut = (dots[-1] if dots else n.src,)
            ids = closure(cut) | {i}
            append("split_partials", ids, spec,
                   _Dispatch(cut, tuple(sorted(external)), i, tuple(partials)))
            external.update(cut)
            reserve(cut[0])
        else:
            append("split_partials", closure(deps[i]) | {i}, spec,
                   _Dispatch((), tuple(sorted(external)), i, tuple(partials)))
            partials[i] = spec.split_factor
            axes = values[n.out].axes.replace(n.axis, "")
            size = prod(d[a] for a in axes if a != "m") * d["m"] * spec.split_factor
            if n.op == "prefix_scan":
                size = size // spec.split_factor * d[n.axis]
            workspace[n.out] = ("f32", size)
            if n.op == "argmax":
                workspace[_aux(values, n.out, "index")] = ("i32", size)
            if n.op in ("softmax", "lse"):
                workspace[_aux(values, n.out, "mass")] = ("f32", size)
    if splits:
        single = replace(next(reversed(splits.values())), stage_index=1)

    scatter_status, domains = {}, {}

    def prepare_scatter(store_ids):
        # Validate once per index vector and capacity, across the entire
        # active batch. Computed indices must survive the dispatch boundary.
        if pallas:
            return
        checks, materialize = [], set()
        for j in store_ids:
            store = ops[j]
            key = store.index
            if not key:
                continue
            capacity = d[store.tensor.axes[0]]
            domain = key, capacity
            if domain not in domains:
                status = _aux(values.keys() | workspace.keys(), key, "scatter_status")
                domains[domain] = status
                workspace[status] = ("i32", 1)
                checks.append((key, capacity, status))
                src = ops[producers[key]]
                direct = (_kind(src) == "Load" and src.tensor.axes == "m" and not src.view
                          and not src.offset and not src.strides and not src.broadcast_from)
                if not direct and key not in external:
                    reserve(key)
                    materialize.add(key)
            scatter_status[store.tensor.name] = domains[domain]
        if materialize:
            append("split_merge" if splits else "fused", closure(materialize), single,
                   _Dispatch(tuple(sorted(materialize)), tuple(sorted(external)), merge=tuple(partials)))
            external.update(materialize)
        if checks:
            append("scatter_validate", (), program.reduction_type(threads_per_group=threads),
                   _Dispatch(imports=tuple(sorted(external)), validation=tuple(checks)))

    run_keys = tuple(dict.fromkeys(ops[i].src for i in runs))
    after = [j for j in stores if closure(deps[j]).intersection(runs)]
    before = tuple(j for j in stores if j not in after)
    prepare_scatter(before)
    keys = list(run_keys) + [k for j in before for k in deps[j]]
    if keys:
        append("split_merge" if splits else "fused", closure(keys) | set(before), single,
               _Dispatch(run_keys, tuple(sorted(external)), None, tuple(partials), before))
        for k in run_keys:
            reserve(k)
        external.update(run_keys)
    if after:
        if not pallas:
            for key, rank in rankings.items():
                workspace[rank.buffer] = ("i32", (rank.tiles + 2) * (rank.experts + 1))
                append("histogram", (), program.reduction_type(threads_per_group=threads),
                       _Dispatch(imports=(key,), histogram=key))
        prepare_scatter(after)
        ids = closure(k for j in after for k in deps[j]) | set(after)
        append("scatter_runs", ids, program.reduction_type(threads_per_group=threads),
               _Dispatch((), tuple(sorted(external)), None, tuple(partials), tuple(after)))
    if len(program.stages) > len(stages):
        raise ValueError("too many requested stages for this graph")
    if not pallas and target.backend != "msl" and len(bindings) + len(workspace) + 1 > target.max_args:
        raise ValueError("kernel argument budget exceeded")
    digest = (program.canonical_digest(), asdict(target), vector,
              [asdict(s) for s in stages], asdict(program.numeric_contract))
    if pallas:
        digest += (block_m,)
    key = sha256(json.dumps(digest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return SubgraphSchedule(program, target, d, values, tuple(bindings.values()),
                            {k: (first[k], last[k]) for k in first}, tuple(levels), vector,
                            tuple(stages), max(s.shared_bytes for s in stages),
                            vmem, regs, key, tuple(dispatches), workspace, exported, rankings, ranking_bytes,
                            scatter_status, block_m)


def make_kernel(s, source, entry_points, metadata):
    return EmittedKernel(s.program.name, s.target.backend, s.target, source,
                         tuple(entry_points), s.stages, s.shared_mem_bytes, s.vmem_bytes,
                         s.register_estimate, s.cache_key, metadata)


_PACKED = ("nvfp4", "q4_g64")


def _literal(x):
    return f"{float(x)!r}f"


def _check_order_policy(order_policy):
    if order_policy is not None and not isinstance(order_policy, OrderPolicy):
        raise ValueError("expected an OrderPolicy")


def _with_order_policy(kernel, order_policy):
    if order_policy is None:
        return kernel
    key = sha256(f"{kernel.cache_key}:{order_policy.value}".encode()).hexdigest()
    return replace(kernel, cache_key=key, metadata=dict(kernel.metadata, order_policy=order_policy.value))


def _helpers(t, *, order_policy: OrderPolicy | None = None):
    """Emit typed functions for the target's wave geometry and reduction order."""
    _check_order_policy(order_policy)
    metal, hip = t.backend == "msl", t.backend == "hip"
    prefix = "inline" if metal else "__device__ inline"
    bf = "hip_bfloat16" if hip else "__nv_bfloat16"
    f = "" if metal else "f"
    w = t.wave_size
    code = []
    if metal:
        code.append("inline uint bits_abs(float x) { return as_type<uint>(x) & 0x7fffffffu; }")
    else:
        code.append(f"""
#include <string.h>
{prefix} uint32_t bits_abs(float x) {{
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u & 0x7fffffffu;
}}
struct alignas(8) bf16x4 {{ {bf} x, y, z, w; }};
{prefix} float4 load_bf16x4(bf16x4 a) {{
    return make_float4(float(a.x), float(a.y), float(a.z), float(a.w));
}}
{prefix} bf16x4 store_bf16x4(float4 a) {{
    return {{{bf}(a.x), {bf}(a.y), {bf}(a.z), {bf}(a.w)}};
}}""")
    if hip:
        code.append(f"""
using wave_mask = uint{w}_t;
{prefix} int lds_padded_stride(int j) {{ return j + j / {t.lds_banks}; }}
{prefix} wave_mask wave_ballot(bool test) {{ return wave_mask(__ballot(test)); }}""")
    code.append(f"""{prefix} float peak_max(float x, float y) {{
    return (isnan(x) || isnan(y)) ? NAN : fmax{f}(x, y);
}}""")
    for op, typ in (("sum", "float"), ("max", "float"), ("min", "float"),
                    ("first", "int"), ("peak", "float")):
        code.append(f"{prefix} {typ} wave_{op}({typ} v) {{")
        if op == "sum" and order_policy is OrderPolicy.EXACT:
            if metal:
                shuffle = "simd_shuffle(v, ushort({}))"
            elif hip:
                shuffle = f"__shfl(v, {{}}, {w})"
            else:
                shuffle = "__shfl_sync(0xffffffffu, v, {})"
            code.append(f"""    float acc = 0.0f;
    for (int src = 0; src < {w}; ++src) acc += {shuffle.format("src")};
    return acc;
}}
{prefix} float wave_bcast0(float v) {{ return {shuffle.format(0)}; }}""")
            continue
        step = w // 2
        while step:
            if metal:
                other = f"simd_shuffle_xor(v, ushort({step}))"
            elif hip:
                other = f"__shfl_xor(v, {step}, {w})"
            else:
                other = f"__shfl_xor_sync(0xffffffffu, v, {step})"
            if op == "sum":
                code.append(f"    v += {other};")
            elif op == "peak":
                code.append(f"    v = peak_max(v, {other});")
            elif op == "first":
                code.append(f"    int peer{step} = {other};")
                code.append(f"    if (peer{step} < v) v = peer{step};")
            else:
                code.append(f"    v = f{op}{f}(v, {other});")
            step //= 2
        code.append("    return v;\n}")
    code.append(f"""
{prefix} float dot4(float4 a, float4 b) {{
    return (a.x*b.x + a.y*b.y) + (a.z*b.z + a.w*b.w);
}}
{prefix} int pack_pair(int lo, int hi) {{ return (lo & 15) | ((hi & 15) << 4); }}
{prefix} int unpack_pair(int byte_value, int col) {{ return (byte_value >> (4*(col&1))) & 15; }}
{prefix} float magnitude(int q, int unit, int bias) {{
    if (q < unit) return float(q) * exp2{f}(float(1-bias)) / float(unit);
    return (1.0f + float(q % unit) / float(unit)) * exp2{f}(float(q/unit-bias));
}}
{prefix} int nearest_code(float x, int unit, int bias, int limit) {{
    if (isnan(x)) return limit == 126 ? 0x7f : 0;
    int lo = 0, hi = limit;
    while (lo < hi) {{
        int a = (lo + hi) / 2;
        float mid = 0.5f * (magnitude(a,unit,bias) + magnitude(a+1,unit,bias));
        if (x > mid || (x == mid && (a & 1))) lo = a + 1;
        else hi = a;
    }}
    return lo;
}}
{prefix} int encode_i8(float x) {{ return int(rint{f}(fmin{f}(127.0f, fmax{f}(-127.0f, x)))); }}
{prefix} int encode_q4_g64(float x) {{ return int(rint{f}(fmin{f}(15.0f, fmax{f}(0.0f, x)))); }}
{prefix} int encode_nvfp4(float x) {{
    return nearest_code(fabs{f}(x), 2, 1, 7) | (signbit(x) ? 8 : 0);
}}
{prefix} int encode_mxfp8(float x) {{
    if (isnan(x)) return 0x7f;
    return nearest_code(fabs{f}(x), 8, 7, 126) | (signbit(x) ? 128 : 0);
}}
{prefix} float decode_nvfp4(int q) {{ return (q & 8 ? -1.0f : 1.0f) * magnitude(q & 7, 2, 1); }}
{prefix} float decode_mxfp8(int q) {{
    if ((q & 127) == 127) return NAN;
    return (q & 128 ? -1.0f : 1.0f) * magnitude(q & 127, 8, 7);
}}
""")
    return "\n".join(code)


def _view_coords(view, coords, div):
    """Split the leading coordinate for a padded panel prefix."""
    if len(coords) == view.logical.rank:
        return coords
    row, *tail = coords
    width = view.logical.dims[1]
    return [f"({row} {div} {width})", f"({row} % {width})", *tail]


def _xor_address(addr, sw, unit_shift=0):
    """XOR in bit addresses, optionally omitting invariant low address bits."""
    source = f"(({addr}) >> {sw.s_bits - unit_shift})"
    if hasattr(sw, "rows"):
        terms = []
        for i, row in enumerate(sw.rows):
            bits = [f"(({source} >> {j}) & 1)" for j in range(row.bit_length()) if row >> j & 1]
            if bits:
                terms.append(f"(({' ^ '.join(bits)}) << {i})")
        mask = " | ".join(terms) or "0"
    else:
        mask = f"{source} & {(1 << sw.b) - 1}"
    return f"(({addr}) ^ (({mask}) << {sw.m_bits - unit_shift}))"


class _CEmitter:
    """Fuse pointwise expressions at consumers. Only reductions need row scratch."""

    def __init__(self, schedule, *, order_policy=None):
        self.s = schedule
        self.order_policy = order_policy
        self.ops = schedule.program.ops
        self.nodes = {k: n for n in self.ops for k in _defs(n)}
        self.v, self.d = schedule.values, schedule.dims
        self.t = t = schedule.target
        self.w = t.wave_size
        self.metal, self.hip = t.backend == "msl", t.backend == "hip"
        self.wide = "long" if self.metal else "int64_t"
        self.f = "" if self.metal else "f"
        self.sync = ("threadgroup_barrier(mem_flags::mem_threadgroup);"
                     if self.metal else "__syncthreads();")
        self.types = dict(f32="float", f16="half" if self.metal else "__half",
                          bf16="bfloat" if self.metal else ("hip_bfloat16" if self.hip else "__nv_bfloat16"),
                          i32="int", i8="char" if self.metal else "int8_t")
        self.types.update(dict.fromkeys(("u8", "mxfp8", *_PACKED), "uchar" if self.metal else "uint8_t"))
        self.signature = []

    def put(self, line):
        self.lines.append("    " * self.depth + line)

    def begin(self, line):
        self.put(line + " {")
        self.depth += 1
        self.scopes.append(self.cache)
        self.cache = self.cache.copy()

    def end(self):
        self.depth -= 1
        self.put("}")
        self.cache = self.scopes.pop()

    def temp(self, value, typ="float"):
        var = "v" + str(len(self.lines))
        self.put(f"{typ} {var} = {value};")
        return var

    def size(self, axes):
        return prod(self.d[a] for a in axes if a != "m")

    def coords(self, axes, flat, packed=False):
        axes = axes.removeprefix("m")
        shape = shape_of(axes, self.d)
        if packed:
            shape = shape[:-1] + (ceil(shape[-1] / 2),)
        ctx = {"m": "row"}
        for a, stride, extent in zip(axes, strides(shape), shape):
            ctx[a] = f"(({flat}) / {stride} % {extent})"
        if packed:
            ctx[axes[-1]] = f"(2 * {ctx[axes[-1]]})"
        return ctx

    def offset(self, axes, ctx, st=(), off=0):
        st = st or strides(shape_of(axes, self.d))
        terms = [f"({ctx[a]})*{self.wide}({s})" for a, s in zip(axes, st) if s]
        return " + ".join(terms + [str(off) if off <= 2**31 - 1 else f"{self.wide}({off})"])

    def local(self, key, index, prefix="s"):
        j = f"lds_padded_stride({index})" if self.hip else index
        return f"{prefix}_{key}[{j}]"

    def _view_elem_addr(self, view, axes, ctx):
        base, sw = view.base_layout, view.swizzle
        wide = "ulong" if self.metal else "uint64_t"
        coords = _view_coords(view, [f"{wide}({ctx[a]})" for a in axes], "/")
        terms = [f"{c} * {s}" for c, n, s in zip(coords, view.logical.dims, base.stride.steps, strict=True)
                 if s and n > 1]
        addr = " + ".join([f"{wide}({base.offset})", *terms])
        if sw and sw.b and (view.storage_bits - 1) >> sw.s_bits:
            shift = base.unit_bits.bit_length() - 1
            bits = _xor_address(f"(({addr}) << {shift})", sw)
            addr = f"({bits} >> {shift})"
        return addr

    def load(self, n, ctx, wide=False):
        axes = n.broadcast_from or self.v[n.out].axes
        if n.index:
            ctx = dict(ctx, m=self.expr(n.index, ctx))
        dtype = n.tensor.dtype
        view = getattr(n, "view", None)
        if view is not None:
            addr = self._view_elem_addr(view, axes, ctx)
        else:
            st, indices = n.strides, ctx
            if n.index and not st:
                st = strides(shape_of(n.tensor.axes, self.d))
            if dtype in _PACKED and (n.strides or n.offset):
                shape = shape_of(axes, self.d)
                st = st or strides((*shape[:-1], shape[-1] + shape[-1] % 2))
                # Padding each odd row can push the nibble index past INT_MAX.
                wide = "ulong" if self.metal else "uint64_t"
                indices = {a: f"{wide}({ctx[a]})" for a in axes}
            addr = self.offset(axes, indices, st, n.offset)
        buf = "b_" + n.tensor.name
        if dtype in _PACKED:
            if view is not None or n.strides or n.offset:
                return f"unpack_pair({buf}[({addr}) >> 1], ({addr}) & 1)"
            width = self.d[axes[-1]]
            addr = f"({addr}) / {width} * {ceil(width / 2)} + ({ctx[axes[-1]]}) / 2"
            return f"unpack_pair({buf}[{addr}], {ctx[axes[-1]]})"
        if wide:
            typ = "float4" if dtype == "f32" else ("bfloat4" if self.metal else "bf16x4")
            ptr = ("device " if self.metal else "") + "const " + typ + "*"
            value = f"reinterpret_cast<{ptr}>({buf} + ({addr}))[0]"
            if dtype == "bf16":
                return ("float4" if self.metal else "load_bf16x4") + f"({value})"
            return value
        return f"{buf}[{addr}]"


    def expr(self, key, ctx):
        if not isinstance(key, str):
            return _literal(key)
        t = self.v[key]
        tag = key, tuple(ctx[a] for a in t.axes)
        if tag in self.cache:
            return self.cache[tag]
        n = self.nodes[key]
        typ = "float" if t.dtype in ("f32", "bf16", "f16") else "int"
        if key in self.dispatch.imports:
            addr = self.offset("m" + t.axes.removeprefix("m"), ctx)
            x = f"work_{self.s.exported_buffers[key]}[{addr}]"
        elif key in self.scans:
            # Add the terminal sum of each completed strip to the local prefix.
            width, count = self.d[n.axis], self.scans[key]
            axes = "m" + t.axes.removeprefix("m").replace(n.axis, "")
            base = f"({self.offset(axes, ctx)}) * {width}"
            col = ctx[n.axis]
            x = self.temp(f"work_{key}[{base} + {col}]")
            self.begin(f"for ({self.wide} p = 1; p < {count} && p * {width} / {count} <= {col}; ++p)")
            self.put(f"{x} += work_{key}[{base} + p * {width} / {count} - 1];")
            self.end()
        elif key in self.slots:
            pos = self.offset(self.slots[key].removeprefix("m"), ctx)
            x = self.local(key, pos)
            if getattr(n, "op", None) == "softmax":
                mass = self.local(key, pos, "mass")
                src = self.expr(n.src, ctx)
                x = f"({x} == -INFINITY ? 0.0f : exp{self.f}({src} - {x}) / {mass})"
        elif _kind(n) == "Load":
            x = self.load(n, ctx)
        elif _kind(n) == "QuantDequant":
            x = self.codec(n, ctx)
        else:
            x = self.expression(n, ctx)
            if n.dtype in ("bf16", "f16") and n.op != "cast":
                x = f"float({self.types[n.dtype]}({x}))"
        result = self.temp(x, typ)
        self.cache[tag] = result
        return result

    def expression(self, n, ctx):
        op, args, f = n.op, n.args, self.f
        if op == "gather":
            axis = self.v[args[0]].axes[-1]
            j = self.expr(args[1], ctx)
            result = self.temp("0", "int") if n.dtype == "i32" else self.temp("0.0f")
            self.begin(f"if ({j} >= 0 && {j} < {self.d[axis]})")
            val = self.expr(args[0], {**ctx, axis: j})
            self.put(f"{result} = {val};")
            self.end()
            return result
        if op == "rope":
            a = self.v[n.out].axes[-1]
            j = ctx[a]
            h = n.width // 2
            neox = n.rope_spec and n.rope_spec.layout == "neox"
            second = f"({j} >= {h})" if neox else f"({j} & 1)"
            partner = f"({second} ? {j} - {h} : {j} + {h})" if neox else f"({j} ^ 1)"
            freq = f"({j} % {h})" if neox else f"({j} / 2)"
            u = self.expr(args[0], ctx)
            rot = self.temp(u)
            self.begin(f"if ({j} < {n.width})")
            mate = self.expr(args[0], {**ctx, a: partner})

            def angle(x):
                if not isinstance(x, str):
                    return _literal(x)
                return self.expr(x, {**ctx, self.v[x].axes[-1]: freq})

            if len(args) == 2:
                spec = n.rope_spec
                sections = spec.mrope_sections
                section = " + ".join(f"({freq} >= {sum(sections[:i])})"
                                     for i in range(1, len(sections))) or "0"
                pos = self.expr(args[1], dict(ctx, s=f"({section})"))
                phase = self.temp(f"float({pos}) * inv_{n.out}[{freq}]")
                scale = _literal(compute_rope_mscale_f32(spec))
                prefix = "precise::" if self.metal else ""
                cosine, sine = (self.temp(f"{scale} * {prefix}{fn}{f}({phase})") for fn in ("cos", "sin"))
            else:
                cosine, sine = map(angle, args[1:])
            # Keep the input SSA value immutable even for chained rotary expressions.
            self.put(f"{rot} = {u} * {cosine} + ({second} ? {mate} : -{mate}) * {sine};")
            self.end()
            return rot
        xs = [self.expr(k, ctx) for k in args]
        for i, key in enumerate(args):
            if isinstance(key, str) and self.v[key].dtype not in ("f32", "bf16", "f16"):
                xs[i] = f"float({xs[i]})"
        x = xs[0]
        if op == "pack_e4m3":
            return f"encode_mxfp8({x})"
        operator = {"mul": "*", "scale": "*", "add": "+", "bias_add": "+",
                    "sub": "-", "div": "/", "cmp": ">"}.get(op)
        if operator:
            return f"{x} {operator} {xs[1]}"
        if op in ("fma", "affine"):
            return f"{x} * {xs[1]} + {xs[2]}"
        if op == "clip":
            return f"fmin{f}(fmax{f}({x}, {xs[1]}), {xs[2]})"
        if op == "cast":
            return f"float({self.types[n.dtype]}({x}))"
        if op in ("where", "select"):
            return f"{x} != 0 ? {xs[1]} : {xs[2]}"
        if op == "neg":
            return f"-({x})"
        if op in ("silu", "sigmoid"):
            numer = x if op == "silu" else "1.0f"
            return f"{numer} / (1.0f + exp{f}(-({x})))"
        if op == "gelu":
            return f"0.5f*{x}*(1.0f+tanh{f}(0.7978845608028654f*({x}+0.044715f*{x}*{x}*{x})))"
        if op == "rsqrt":
            return f"1.0f / sqrt{f}({x})"
        fn = {"min": "fmin", "max": "fmax", "abs": "fabs"}.get(op, op)
        return f"{fn}{f}({', '.join(xs)})"

    def codec(self, n, ctx):
        x = self.expr(n.src, ctx)
        size = n.layout.group_size
        if size:
            axis = self.v[n.src].axes[-1]
            ctx = dict(ctx, b=f"({ctx[axis]} / {size})")
        s = self.expr(n.scale, ctx)
        codec = n.codec
        if codec == "mxfp8":
            s = self.temp(f"{s} == 255 ? NAN : exp2{self.f}(float({s}) - 127.0f)")
        elif codec == "nvfp4":
            s = self.temp(f"decode_mxfp8({s}) * {_literal(n.tensor_scale)}")
        bias = self.expr(n.bias, ctx) if n.bias else "0.0f"
        if n.decode:
            if codec in ("mxfp8", "nvfp4"):
                x = f"decode_{codec}({x})"
            return f"{x} * {s} + {bias}" if n.bias else f"{x} * {s}"
        return f"encode_{codec}(({x} - {bias}) / ({s} == 0.0f ? 1.0f : {s}))"

    def vector(self, key, ctx, axis, aligned):
        n = self.nodes[key]
        if (_kind(n) == "Load" and aligned and n.tensor.dtype in ("f32", "bf16")
                and key not in self.dispatch.imports):
            axes = n.broadcast_from or self.v[key].axes
            view = getattr(n, "view", None)
            if view is not None:
                legal = (axis in axes and len(axes) == view.logical.rank and
                         prove_vector(view, axis=axes.index(axis), lanes=4, start_multiple=4).legal)
            else:
                st = n.strides or strides(shape_of(n.tensor.axes, self.d))
                legal = (axes.endswith(axis) and st[-1] == 1 and not n.offset % 4
                         and all(s % 4 == 0 for s in st[:-1]))
            if legal:
                return self.temp(self.load(n, ctx, wide=True), "float4")
        lanes = [self.expr(key, {**ctx, axis: f"({ctx[axis]} + {i})"}) for i in range(4)]
        fn = "float4" if self.metal else "make_float4"
        return self.temp(f"{fn}({', '.join(lanes)})", "float4")


    def topk(self, n):
        """Each wave owns a selection. The previous pair bounds the next search."""
        k, extent = self.d[n.k_axis], self.d[n.axis]
        axes = self.v[n.out].axes[:-1]
        self.begin(f"for ({self.wide} r = wave; r < {self.size(axes)}; r += {self.waves})")
        self.put("float upper = INFINITY;")
        self.put("int previous = -1;")
        self.begin(f"for (int rank = 0; rank < {k}; ++rank)")
        self.put("float best = -INFINITY;")
        self.put(f"int id = {extent};")
        self.begin(f"for ({self.wide} col = lane; col < {extent}; col += {self.w})")
        val = self.expr(n.src, {**self.coords(axes, "r"), n.axis: "col"})
        self.begin(f"if (({val} < upper || ({val} == upper && col > previous)) && "
                   f"({val} > best || ({val} == best && col < id)))")
        self.put(f"best = {val};")
        self.put("id = col;")
        self.end()
        self.end()
        self.put("upper = wave_max(best);")
        if self.hip:
            self.put("wave_mask winners = wave_ballot(best == upper);")
            test = "((winners >> lane) & 1)"
        else:
            test = "best == upper"
        self.put(f"previous = wave_first({test} ? id : {extent});")
        self.begin("if (lane == 0)")
        for key, value in ((n.out, "upper"), (n.indices, "previous")):
            if key in self.slots:
                self.put(f"{self.local(key, f'r * {k} + rank')} = {value};")
        self.end()
        self.end()
        self.end()

    def histogram(self, src):
        """One group owns the scan. Each thread accumulates disjoint bins."""
        plan = self.s.rankings[src]
        bins = plan.experts + 1
        width = plan.routes // self.d["m"]
        keys = "work_" + self.s.exported_buffers[src]
        buf = "work_" + plan.buffer
        storage = "threadgroup" if self.metal else "__shared__"
        self.put(f"{storage} int totals[{bins}];")
        self.begin(f"for (int e = tid; e < {bins}; e += {self.threads})")
        self.put("int count = 0;")
        self.begin(f"for ({self.wide} t = 0; t < {plan.tiles}; ++t)")
        self.put(f"{buf}[t * {bins} + e] = count;")
        self.begin(f"for ({self.wide} i = t * {_ROUTE_TILE}; i < (t + 1) * {_ROUTE_TILE} "
                   f"&& i < {self.wide}(active_M) * {width}; ++i)")
        self.put(f"count += ({keys}[i] == e);")
        self.end()
        self.end()
        self.put("totals[e] = count;")
        self.put(f"{buf}[{plan.tiles * bins} + e] = count;")
        self.end()
        self.put(self.sync)
        self.begin("if (tid == 0)")
        self.put("int start = 0;")
        self.begin(f"for (int e = 0; e < {bins}; ++e)")
        self.put(f"{buf}[{(plan.tiles + 1) * bins} + e] = start;")
        self.put("start += totals[e];")
        self.end()
        self.end()

    def scan(self, n, partial=False):
        axes = self.v[n.out].axes
        width = self.d[n.axis]
        if n.op == "expert_runs":
            self.begin(f"for (int j = tid; j < {width}; j += {self.threads})")
            self.put(f"{self.wide} pos = {self.wide}(row) * {width} + j;")
            buf = self.s.exported_buffers[n.src]
            self.put(f"int key = work_{buf}[pos];")
            plan = self.s.rankings.get(n.src)
            if plan:
                bins = plan.experts + 1
                hist = "work_" + plan.buffer
                if n.run_length in self.slots:
                    self.put(f"int count = {hist}[{plan.tiles * bins} + key];")
                if n.run_start in self.slots or n.out in self.slots:
                    self.put(f"int start = {hist}[{(plan.tiles + 1) * bins} + key];")
                if n.out in self.slots:
                    self.put(f"{self.wide} tile = pos / {_ROUTE_TILE};")
                    self.put(f"int rank = start + {hist}[tile * {bins} + key];")
                    self.begin(f"for ({self.wide} i = tile * {_ROUTE_TILE}; i < pos; ++i)")
                    self.put(f"rank += (work_{buf}[i] == key);")
                    self.end()
            else:
                for key, var in ((n.out, "rank"), (n.run_start, "start"), (n.run_length, "count")):
                    if key in self.slots:
                        self.put(f"int {var} = 0;")
                self.begin(f"for ({self.wide} i = 0; i < {self.wide}(active_M) * {width}; ++i)")
                self.put(f"int other = work_{buf}[i];")
                if n.out in self.slots:
                    self.put("rank += (other < key || (other == key && i < pos));")
                if n.run_start in self.slots:
                    self.put("start += (other < key);")
                if n.run_length in self.slots:
                    self.put("count += (other == key);")
                self.end()
            for key, var in ((n.out, "rank"), (n.run_start, "start"), (n.run_length, "count")):
                if key in self.slots:
                    self.put(f"{self.local(key, 'j')} = {var};")
        else:
            rest = axes.replace(n.axis, "")
            self.begin(f"for ({self.wide} r = tid; r < {self.size(rest)}; r += {self.threads})")
            self.put("float total = 0.0f;")
            if partial:
                count = self.stage.reduction_stage.split_factor
                self.begin(f"for ({self.wide} j = part * {width} / {count}; "
                           f"j < (part + 1) * {width} / {count}; ++j)")
            else:
                self.begin(f"for (int j = 0; j < {width}; ++j)")
            ctx = {**self.coords(rest, "r"), n.axis: "j"}
            self.put(f"total += {self.expr(n.src, ctx)};")
            if partial:
                self.put(f"work_{n.out}[({self.wide}(row) * {self.size(rest)} + r) * {width} + j] = total;")
            else:
                idx = self.offset(axes.removeprefix("m"), ctx)
                self.put(f"{self.local(n.out, idx)} = total;")
            self.end()
        self.end()

    def quantize(self, i, n):
        a, group, f = self.v[n.src].axes, n.layout.group_size, self.f
        scale_axes = self.v[n.scale].axes
        self.begin(f"for ({self.wide} r = wave; r < {self.size(scale_axes)}; r += {self.waves})")
        self.put("float peak = 0.0f;")
        partial = self.dispatch.partial == i
        merge = i in self.dispatch.merge
        if merge:
            factor = self.s.workspace[n.scale][1] // self.d["m"]
            self.begin(f"for ({self.wide} j = lane; j < {factor}; j += {self.w})")
            self.put(f"peak = peak_max(peak, work_{n.scale}[{self.wide}(row) * {factor} + j]);")
            self.end()
            self.put("peak = wave_peak(peak);")
            self.put(f"if (lane == 0) {self.local(n.scale, 'r')} = peak / 127.0f;")
            self.end()
            return
        if group:
            ctx = self.coords(scale_axes, "r")
            self.put(f"{self.wide} base = {ctx['b']} * {group};")
            self.begin(f"for ({self.wide} j = base + lane; j < base + {group} && j < {self.d[a[-1]]}; j += {self.w})")
            ctx[a[-1]] = "j"
        elif partial:
            size = self.size(a)
            factor = self.stage.reduction_stage.split_factor
            self.begin(f"for ({self.wide} j = part * {size} / {factor} + lane; "
                       f"j < (part + 1) * {size} / {factor}; j += {self.w})")
            ctx = self.coords(a, "j")
        else:
            self.begin(f"for ({self.wide} j = lane; j < {self.size(a)}; j += {self.w})")
            ctx = self.coords(a, "j")
        x = self.expr(n.src, ctx)
        if n.codec == "q4_g64":
            value = f"{x} - {self.expr(n.bias, ctx)}" if n.bias else x
        else:
            value = f"fabs{f}({x})"
        self.put(f"peak = peak_max(peak, {value});")
        self.end()
        self.put("peak = wave_peak(peak);")
        if partial:
            self.put(f"if (lane == 0) work_{n.scale}[{self.wide}(row) * {factor} + part] = peak;")
            self.end()
            return
        if n.codec == "i8":
            result = "peak / 127.0f"
        elif n.codec == "nvfp4":
            unit = n.tensor_scale / 512
            result = (f"peak <= {_literal(10*unit)} ? int(peak > {_literal(0.25*unit)}) : "
                      f"nearest_code(peak / {_literal(6*n.tensor_scale)}, 8, 7, 126)")
        elif n.codec == "mxfp8":
            self.put("int er = int(bits_abs(peak) >> 23);")
            result = "er == 255 ? 255 : (er > 8 ? er - 8 : 0)"
        else:
            result = "peak / 15.0f"
        self.put(f"if (lane == 0) {self.local(n.scale, 'r')} = {result};")
        self.end()

    def reduce(self, i, n):
        partial = self.dispatch.partial == i
        merge = i in self.dispatch.merge
        exact = self.order_policy is OrderPolicy.EXACT and n.op in (
            "sum", "sum_sq", "dot", "mean", "lse", "softmax", "prefix_scan")
        if exact and (partial or merge):
            raise ValueError("OrderPolicy.EXACT forbids split_2pass non-associative reduction")
        if n.op == "topk":
            self.topk(n)
            return
        if n.op in ("prefix_scan", "expert_runs"):
            self.scan(n, partial)
            return
        axis, f = n.axis, self.f
        axes = self.v[n.out].axes.replace(axis, "")
        outer, size = self.size(axes), self.d[axis]
        factor = self.stage.reduction_stage.split_factor if partial else 1
        if merge:
            factor = self.s.workspace[n.out][1] // (self.d["m"] * outer)
        offset = f"({self.wide}(row) * {outer} + r) * {factor}"
        self.begin(f"for ({self.wide} r = wave; r < {outer}; r += {self.waves})")
        ctx = self.coords(axes, "r")
        if n.out in self.dispatch.exports and self.dispatch.partial is not None:
            self.strip_guard(ctx)
        low, high = "0", str(factor if merge else size)
        if partial:
            low, high = f"part * {size} / {factor}", f"(part + 1) * {size} / {factor}"
        arg = n.op == "argmax"
        lse = n.op in ("lse", "softmax")
        aux = _aux(self.v, n.out, "index" if arg else "mass")
        op = "max" if arg or lse else n.op if n.op in ("max", "min") else "sum"
        init = {"max": "-INFINITY", "min": "INFINITY", "sum": "0.0f"}[op]
        self.put(f"float acc = {init};")
        if arg:
            self.put(f"int id = {size};")
        vector = not exact and not merge and self.s.vector_width == 4 and n.op in ("sum_sq", "dot")
        if vector:
            self.begin(f"for ({self.wide} j = {low} + 4 * lane; j + 3 < {high}; j += {4*self.w})")
            vctx = {**ctx, axis: "j"}
            x = self.vector(n.src, vctx, axis, not partial)
            y = self.vector(n.weight, vctx, axis, not partial) if n.weight else x
            self.put(f"acc += dot4({x}, {y});")
            self.end()
            low = f"({high}) - (({high}) - ({low})) % 4"

        def read():
            if merge:
                return self.temp(f"work_{n.out}[{offset} + j]")
            return self.expr(n.src, {**ctx, axis: "j"})

        def begin_fold():
            if exact:
                self.begin("if (lane == 0)")
                self.begin(f"for ({self.wide} j = {low}; j < {high}; ++j)")
            else:
                self.begin(f"for ({self.wide} j = {low} + lane; j < {high}; j += {self.w})")

        def end_fold(name, operation):
            self.end()
            if exact:
                self.end()
                operation = "bcast0"
            self.put(f"{name} = wave_{operation}({name});")

        begin_fold()
        x = read()
        if arg:
            index = self.temp(f"work_{aux}[{offset} + j]", "int") if merge else "j"
            self.begin(f"if ({x} > acc || ({x} == acc && {index} < id))")
            self.put(f"acc = {x};")
            self.put(f"id = {index};")
            self.end()
        elif lse:
            self.put(f"acc = peak_max(acc, {x});")
        elif op != "sum":
            self.put(f"acc = f{op}{f}(acc, {x});")
        elif vector or (not merge and n.op in ("sum_sq", "dot")):
            y = self.expr(n.weight, {**ctx, axis: "j"}) if n.weight else x
            self.put(f"acc += {x} * {y};")
        else:
            self.put(f"acc += {x};")
        if arg:
            self.end()
            self.put("float high = wave_max(acc);")
            self.put(f"id = wave_first(acc == high ? id : {size});")
            self.put("acc = high;")
        else:
            end_fold("acc", "peak" if lse else op)
        if lse:
            self.put("float mass = 0.0f;")
            begin_fold()
            scale = f"work_{aux}[{offset} + j] * " if merge else ""
            self.put(f"mass += {scale}exp{f}({read()} - (acc == -INFINITY ? 0.0f : acc));")
            end_fold("mass", "sum")
            if not partial and n.op == "lse":
                self.put(f"acc = acc == -INFINITY ? -INFINITY : acc + log{f}(mass);")
        if n.op == "mean" and not partial:
            self.put(f"acc /= {size}.0f;")
        self.begin("if (lane == 0)")
        if partial:
            self.put(f"work_{n.out}[{offset} + part] = acc;")
            if arg:
                self.put(f"work_{aux}[{offset} + part] = id;")
            if lse:
                self.put(f"work_{aux}[{offset} + part] = mass;")
        else:
            value = "id" if arg else "acc"
            self.put(f"{self.local(n.out, 'r')} = {value};")
            if n.op == "softmax":
                self.put(f"{self.local(n.out, 'r', 'mass')} = mass;")
        self.end()
        self.end()

    def strip_guard(self, ctx):
        spec = self.stage.reduction_stage
        if spec.split_axis not in ctx:
            return
        j, size = ctx[spec.split_axis], self.d[spec.split_axis]
        self.put(f"if ({j} < part * {size} / {spec.split_factor} || "
                 f"{j} >= (part + 1) * {size} / {spec.split_factor}) continue;")

    def validate_scatter(self, checks, invalid_rows):
        """Write one status per domain. 0 is valid, 1 is out of bounds, 2 is a collision."""
        self.put("if (tid != 0) return;")
        self.begin(f"if (active_M > {self.d['m']}u)")
        for _, _, status in checks:
            self.put(f"work_{status}[0] = 1;")
        self.put("return;")
        self.end()
        for key, capacity, status in checks:
            word = f"work_{status}[0]"
            self.put(f"{word} = 0;")
            self.begin("for (int i = 0; i < int(active_M); ++i)")
            for flag in invalid_rows:
                self.put(f"if (work_{flag}[i]) {{ {word} = 1; break; }}")
            slot = self.expr(key, {"m": "i"})
            if self.s.program.row_schedule == "head_local":
                self.put(f"if ({slot} == -1) continue;")
            self.begin(f"if ({slot} < 0 || {slot} >= {capacity})")
            self.put(f"{word} = 1;")
            self.put("break;")
            self.end()
            # Keep checking bounds after a duplicate, as in the oracle.
            self.begin(f"for (int j = 0; j < i && {word} == 0; ++j)")
            prev = self.expr(key, {"m": "j"})
            self.put(f"if ({prev} == {slot}) {word} = 2;")
            self.end()
            self.end()

    def write(self, key, store=None):
        t = self.v[key]
        axes = t.axes
        size = self.size(axes)
        packed = store is not None and t.dtype in _PACKED
        if packed:
            width = self.d[axes[-1]]
            size = size // width * ceil(width / 2)
        self.begin(f"for ({self.wide} i = tid; i < {size}; i += {self.threads})")
        ctx = self.coords(axes, "i", packed)
        if self.dispatch.partial is not None:
            self.strip_guard(ctx)
        row = "row"
        if store is not None and store.index:
            status = self.s.scatter_status[store.tensor.name]
            self.put(f"if (work_{status}[0] != 0) continue;")
            row = self.expr(store.index, ctx)
        x = self.expr(key, ctx)
        if packed:
            axis = axes[-1]
            hi = self.temp("0", "int")
            self.begin(f"if ({ctx[axis]} + 1 < {width})")
            other = self.expr(key, {**ctx, axis: f"({ctx[axis]} + 1)"})
            self.put(f"{hi} = {other};")
            self.end()
            x = f"pack_pair({x}, {hi})"
        if store is not None:
            name = "b_" + store.tensor.name
            x = f"{self.types[store.tensor.dtype]}({x})"
        else:
            name = "work_" + self.s.exported_buffers[key]
        view = getattr(store, "view", None)
        addr = self._view_elem_addr(view, axes, ctx) if view is not None else f"{self.wide}({row}) * {size} + i"
        self.put(f"{name}[{addr}] = {x};")
        self.end()

    def head_local(self, group):
        """A logical warp owns one complete head, also on 64-lane hardware."""
        self.put(f"{self.wide} slot = {self.wide}({group}.y) * 4 + tid / 32;")
        self.put("int l = tid % 32;")
        width = self.d["d"]
        start = 0
        for i, axis in zip(self.dispatch.stores, "hkk", strict=True):
            store = self.ops[i]
            stop = start + self.d[axis]
            self.begin(f"if (slot >= {start} && slot < {stop})")
            self.put(f"int head = slot - {start};")
            ctx = {"m": "row", axis: "head", "d": "j"}
            # Follow just this output's dependencies. K and V share an axis.
            pending = [store.src]
            seen = set()
            while pending:
                key = pending.pop()
                if key in seen:
                    continue
                seen.add(key)
                node = self.nodes[key]
                pending.extend(self.s.program.dependencies(node))
                if _kind(node) != "RowOrBlockReduce":
                    continue
                total = self.temp("0.0f")
                exact = self.order_policy is OrderPolicy.EXACT
                if exact:
                    self.begin("if (l == 0)")
                    self.begin(f"for ({self.wide} j = 0; j < {width}; ++j)")
                else:
                    self.begin(f"for (int j = l; j < {width}; j += 32)")
                x = self.expr(node.src, ctx)
                self.put(f"{total} += {x} * {x};")
                self.end()
                if exact:
                    self.end()
                    broadcast = f"wave_bcast0({total})" if self.w == 32 else f"__shfl({total}, 0, 32)"
                    self.put(f"{total} = {broadcast};")
                elif self.w == 32:
                    self.put(f"{total} = wave_sum({total});")
                else:
                    for delta in (16, 8, 4, 2, 1):
                        self.put(f"{total} += __shfl_xor({total}, {delta}, 32);")
                self.cache[key, ("row", "head")] = total
            row = "row"
            if store.index:
                status = self.s.scatter_status[store.tensor.name]
                self.put(f"if (work_{status}[0] != 0) return;")
                row = self.expr(store.index, ctx)
                self.put(f"if ({row} == -1) return;")  # Masked direct append, as in validation.
                self.put(f"if ({row} < 0 || {row} >= {self.d['c']}) "
                         f"{{ if (l == 0) work_{status}[0] = 1; return; }}")
            self.begin(f"for (int j = l; j < {width}; j += 32)")
            x = self.expr(store.src, ctx)
            addr = f"(({self.wide}({row}) * {self.d[axis]} + {self.wide}(head)) * {width} + {self.wide}(j))"
            self.put(f"b_{store.tensor.name}[{addr}] = {self.types[store.tensor.dtype]}({x});")
            self.end()
            self.end()
            start = stop

    def register_row(self):
        """Carry a BF16-fenced FP32 lane tile through both scalar reductions."""
        if self.order_policy is OrderPolicy.EXACT:
            raise ValueError("OrderPolicy.EXACT is not supported for register_row schedule")
        reduce, = (n for n in self.ops if _kind(n) == "RowOrBlockReduce")
        quant = next((n for n in self.ops if _kind(n) == "QuantDequant"), None)
        d = self.d["d"]
        size = ceil(d / self.threads)
        storage = "threadgroup" if self.metal else "__shared__"
        self.put(f"{storage} float leaders[{self.threads // 32}];")
        self.put(f"float tile[{size}];")
        self.put("float total = 0.0f;")
        ctx = {"m": "row", "d": "j"}

        wide = self.s.vector_width == 4 and d % (4 * self.threads) == 0

        def loop(step=1):
            self.put("#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__METAL_VERSION__)")
            self.put("#pragma unroll")
            self.put("#endif")
            self.begin(f"for (int t = 0; t < {size}; t += {step})")
            if wide:
                self.put(f"int j = 4 * tid + (t / 4) * {4 * self.threads} + t % 4;")
            else:
                self.put(f"int j = tid + t * {self.threads};")
            if d % self.threads:
                self.put(f"if (j >= {d}) continue;")

        def fold(op):
            self.put(f"total = wave_{op}(total);")
            self.put(f"if (tid % {self.w} == 0) leaders[tid / {self.w}] = total;")
            self.put(self.sync)
            self.put(f"total = tid % {self.w} < {self.waves} ? leaders[tid % {self.w}] : 0.0f;")
            self.put(f"total = wave_{op}(total);")

        loop(4 if wide else 1)
        if wide:
            # Seed the expression cache with all four components of each
            # aligned load. Arithmetic still follows the SSA rounding fences.
            pending = [reduce.src]
            seen = set()
            while pending:
                key = pending.pop()
                if key in seen:
                    continue
                seen.add(key)
                n = self.nodes[key]
                pending.extend(self.s.program.dependencies(n))
                axes = self.v[key].axes
                if _kind(n) == "Load" and axes.endswith("d"):
                    vec = self.vector(key, ctx, "d", True)
                    for i, field in enumerate("xyzw"):
                        coords = dict(ctx, d=f"(j + {i})")
                        self.cache[key, tuple(coords[a] for a in axes)] = f"{vec}.{field}"
        for i in range(4 if wide else 1):
            x = self.expr(reduce.src, dict(ctx, d=f"(j + {i})") if wide else ctx)
            self.put(f"tile[t + {i}] = {x};")
            self.put(f"total += {x} * {x};")
        self.end()
        fold("sum")
        self.cache[reduce.out, ("row",)] = self.temp("total")
        if quant:
            self.put(self.sync)
            self.put("total = 0.0f;")
        for i in self.dispatch.stores:
            st = self.ops[i]
            if st.tensor.axes == "m" and (not quant or st.src != quant.scale):
                val = self.expr(st.src, ctx)
                self.put(f"if (tid == 0) b_{st.tensor.name}[row] = {val};")
        loop()
        self.cache[reduce.src, ("row", "j")] = "tile[t]"
        for i in self.dispatch.stores:
            st = self.ops[i]
            if st.tensor.axes == "md" and (not quant or st.src != quant.out):
                val = self.expr(st.src, ctx)
                self.put(f"b_{st.tensor.name}[{self.wide}(row) * {d} + j] = {self.types[st.tensor.dtype]}({val});")
        if quant:
            val = self.expr(quant.src, ctx)
            self.put(f"tile[t] = {val};")
            self.put(f"total = fmax{self.f}(total, fabs{self.f}({val}));")
        self.end()
        if quant:
            fold("max")
            scale = self.temp("total / 127.0f")
            self.cache[quant.scale, ("row",)] = scale
            for i in self.dispatch.stores:
                st = self.ops[i]
                if st.src == quant.scale:
                    self.put(f"if (tid == 0) b_{st.tensor.name}[row] = {scale};")
                if st.src == quant.out:
                    loop()
                    self.cache[quant.src, ("row", "j")] = "tile[t]"
                    val = self.expr(st.src, ctx)
                    self.put(f"b_{st.tensor.name}[{self.wide}(row) * {d} + j] = {self.types['i8']}({val});")
                    self.end()

    def kernel(self, name, stage, dispatch):
        self.stage, self.dispatch = stage, dispatch
        self.threads = stage.block_dims[0]
        self.waves = self.threads // self.w
        self.lines, self.depth, self.slots, self.cache, self.scans = [], 1, {}, {}, {}
        self.scopes = []
        group = "tg" if self.metal else "blockIdx"
        invalid_rows = [p.invalid_rows for p in self.s.dispatches[:stage.stage_id] if p.invalid_rows]
        if dispatch.validation:
            self.validate_scatter(dispatch.validation, invalid_rows)
            return self.function(name)
        self.put(f"int row = int({group}.x);")
        self.put(f"if (active_M > {self.d['m']}u || row >= int(active_M)) return;")
        if self.s.program.row_schedule == "head_local":
            self.head_local(group)
            return self.function(name)
        if self.s.program.row_schedule == "register_row":
            self.register_row()
            return self.function(name)
        if dispatch.histogram:
            self.histogram(dispatch.histogram)
            return self.function(name)
        if dispatch.partial is not None:
            self.put(f"{self.wide} part = {self.wide}({group}.y);")
        ids = stage.op_ids
        used = set(dispatch.exports)
        # An invalid indexed load can return before exporting a scatter
        # index. Leave an invalid slot for the validator in that case.
        if dispatch.exports and (invalid_rows or _has_indexed_load(self.ops, ids)):
            for key in dispatch.exports:
                if self.v[key].axes == "m" and self.v[key].dtype == "i32":
                    self.put(f"if (tid == 0) work_{self.s.exported_buffers[key]}[row] = -1;")
        # Row indices are uniform across splits. One writer publishes failure
        # on early return, so later passes never consume stale partials.
        if dispatch.invalid_rows:
            writer = "part == 0 && tid == 0" if dispatch.partial is not None else "tid == 0"
            self.put(f"if ({writer}) work_{dispatch.invalid_rows}[row] = 1;")
        for flag in invalid_rows:
            self.put(f"if (work_{flag}[row]) return;")
        for j in ids:
            used.update(self.s.program.dependencies(self.ops[j]))
        checked_rows = set()
        for i in ids:
            n = self.ops[i]
            if i == dispatch.partial:
                if _kind(n) == "QuantDequant":
                    self.quantize(i, n)
                elif n.op != "topk":
                    self.reduce(i, n)
                continue
            kind = _kind(n)
            if i in dispatch.merge and getattr(n, "op", "") == "prefix_scan":
                self.scans[n.out] = self.s.stages[next(
                    j for j, p in enumerate(self.s.dispatches) if p.partial == i
                )].reduction_stage.split_factor
                continue
            if kind == "Load" and n.index:
                idx = self.expr(n.index, {"m": "row"})
                limit = self.d[n.tensor.axes[0]]
                if (idx, limit) not in checked_rows:
                    self.put(f"if ({idx} < 0 || {idx} >= {limit}) return;")
                    checked_rows.add((idx, limit))
            slots = _slots(n, self.v)
            if not slots:
                continue
            self.put(f"// {kind}")
            for key, a in slots.items():
                if key not in used and getattr(n, "op", "") in ("topk", "expert_runs"):
                    continue
                self.slots[key] = a
                storage = "threadgroup" if self.metal else "__shared__"
                typ = "int" if self.v[key].dtype == "i32" else "float"
                self.put(f"{storage} {typ} s_{key}[{_padded(self.size(a), self.t)}];")
                if getattr(n, "op", "") == "softmax":
                    self.put(f"{storage} float mass_{key}[{_padded(self.size(a), self.t)}];")
            if kind == "QuantDequant":
                self.quantize(i, n)
            else:
                self.reduce(i, n)
            self.put(self.sync)
        for k in dispatch.exports:
            self.write(k)
        for i in dispatch.stores:
            self.write(self.ops[i].src, self.ops[i])
        if dispatch.invalid_rows:
            self.put(f"if ({writer}) work_{dispatch.invalid_rows}[row] = 0;")
        return self.function(name)


    def function(self, name):
        body = "\n".join(self.lines)
        refs = set(re.findall(r"\b(?:b|work)_\w+\b", body))
        args, names, locals_ = [], [], []

        def bind(key, dtype, readonly):
            if key not in refs:
                return
            decl = ("const " if readonly else "") + f"{self.types[dtype]}* {key}"
            if self.metal:
                decl = f"device {decl} [[buffer({len(args)})]]"
            args.append(decl)
            names.append(key)

        for tensor in self.s.bindings:
            bind("b_" + tensor.name, tensor.dtype, tensor.name not in self.s.program.outputs)
        readonly = {self.s.exported_buffers[k] for k in self.dispatch.imports}
        for key, (dtype, _) in self.s.workspace.items():
            bind("work_" + key, dtype, key in readonly)
        names.append("active_M")
        if self.metal and len(names) > self.t.max_args:
            raise ValueError("kernel argument budget exceeded")
        self.signature.append(tuple(names))
        if self.metal:
            args += [f"constant uint &active_M [[buffer({len(args)})]]",
                     "uint3 tg [[threadgroup_position_in_grid]]",
                     "uint local_id [[thread_index_in_threadgroup]]"]
            prefix = "kernel void"
            locals_.append("    int tid = int(local_id);")
        else:
            args.append("unsigned active_M")
            prefix = f'extern "C" __global__ void __launch_bounds__({self.threads})'
            locals_.append("    int tid = int(threadIdx.x);")
        if " = wave;" in body:
            locals_.append(f"    int wave = tid / {self.w};")
            locals_.append(f"    int lane = tid % {self.w};")
        params = ",\n    ".join(args)
        return "\n".join([f"{prefix} {name}(\n    {params}) {{", *locals_, body, "}"])

    def emit(self, header):
        entries = tuple(f"{self.s.program.name}_{stage.name}" for stage in self.s.stages)
        kernels = [self.kernel(*args) for args in zip(entries, self.s.stages, self.s.dispatches)]
        tables = []
        for n in self.ops:
            if getattr(n, "op", "") == "rope" and len(n.args) == 2:
                storage = "constant" if self.metal else "static __device__ __constant__"
                freq = ", ".join(map(_literal, compute_inv_freq_f32(n.rope_spec)))
                tables.append(f"{storage} float inv_{n.out}[] = {{{freq}}};")
        helpers = _helpers(self.t, order_policy=self.order_policy)
        source = "\n\n".join([header, helpers, *tables, *kernels]) + "\n"
        return make_kernel(self.s, source, entries, dict(
            bindings=tuple(self.signature), workspace=self.s.workspace,
            scatter_status=self.s.scatter_status,
            fault_status=tuple(p.invalid_rows for p in self.s.dispatches if p.invalid_rows),
            exported_buffers=self.s.exported_buffers,
            vector_width=self.s.vector_width, wave_size=self.w,
            language=self.t.language, math_mode=self.t.math_mode,
            inactive_rows="preserve", workspace_layout="(dtype, elements)"))


def emit_c(program, target, backend, header, *, order_policy: OrderPolicy | None = None):
    _check_order_policy(order_policy)
    target = _target(target)
    if target.backend != backend:
        raise ValueError(f"expected a {backend} target")
    emitter = _CEmitter(schedule_program(program, target), order_policy=order_policy)
    return _with_order_policy(emitter.emit(header), order_policy)

