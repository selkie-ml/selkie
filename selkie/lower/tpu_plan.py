"""Verified portable windows and separate TPU launch and traffic descriptors."""
from collections import Counter
from dataclasses import replace
from math import ceil, prod

from .._schedule import Schedule
from ..algebra.layout import check_memory_bounds, tpu_dense_vmem_bytes
from ..contracts import require
from ..dsl import _tensor_bytes as _bytes
from ..ir import LastTileWins, TensorSpec
from ..model_sim import weight_nbytes
from ..ops import OpKind
from ..segmented_work import capacity_tiles, plan_segmented_work, raw_tiles
from ..sim import SelkieSim, TpuStage
from ..verifier import verify_static_isolation
from ..verifier_core import _verification_scope
from .hw_solver import _visit_dependencies
from .physical_ir import LaunchPolicy, PhysicalPlan, encoder_windows, verify_launch_policies
from .tpu_ir import TpuExecutionPlan, TpuKernelLaunch
from .tpu_schedule import (TpuSchedule, dense_work, dma_dense_candidates, dma_dense_vmem_bytes,
                           fused_w8a8_rows, load_tpu_v1, moe_panel_tiles, ranking_enabled,
                           resident_moe_buffers, resident_moe_bytes, select_tpu_schedule)


def auto_fuse_tpu_model(spec, *, profile=None, overlay=None, prefusion=None, cost_guided=True,
                        allow_sibling_fusion=True, programs=(), target=None, **kwargs):
    """Run offline Pallas fusion independently of canonical TPU lowering."""
    from .auto_fuse import run_auto_fusion_pipeline

    return run_auto_fusion_pipeline(
        spec, backend="pallas", profile_or_hw=profile, overlay=overlay, prefusion=prefusion,
        cost_guided=cost_guided, allow_sibling_fusion=allow_sibling_fusion,
        programs=programs, target=target, **kwargs)


@_verification_scope
def lower_tpu_model(model, profile, choices=(), *, registry=None, calibration=None) -> PhysicalPlan:
    """Preserve the portable Schedule ABI and bypass GPU counter allocation."""
    table = load_tpu_v1(profile)
    require(not profile.ltw_enabled, "LTW is unavailable on TPU")
    proof = verify_static_isolation(model, registry=registry)
    require(not any(s.kind == "slab_temp" for s in model.state_slots), "TPU forbids LTW slabs")
    ops = model.ops
    require(type(choices) is tuple, "expected immutable schedule choices")
    d = table.mxu_dim
    if not choices:
        defaults = {}
        for group in _groups(ops, {op.op_id: LaunchPolicy() for op in ops}):
            if len(group) > 1:
                carrier, dot = group
                streams = sum(t.shape[-1] for t in dot.outputs) // sum(dict(dot.attrs)["segments"])
                defaults[dot.op_id] = fused_w8a8_rows(
                    model.max_batch * model.max_verify_m * streams, carrier.outputs[0].shape[-1],
                    d, d, table, profile.tpu.mosaic_limit_bytes - 1)

        def default_choice(op):
            tm = defaults.get(op.op_id, 8)
            if op.op is OpKind.GroupedMoE:
                attrs = dict(op.attrs)
                routes = model.max_batch * model.max_verify_m * attrs["K"]
                tm = plan_segmented_work(routes, attrs["E"], attrs["K"],
                                         supported_tiles=raw_tiles(d)).tile_m
            return Schedule(tile_m=tm, tile_n=d, tile_k=d, matmul_engine="mxu")

        choices = tuple(map(default_choice, ops))
        if calibration:
            choices = _calibrated_choices(model, profile, choices, calibration)
    require(len(choices) == len(ops), "one schedule required per operation")
    for op, choice in zip(ops, choices, strict=True):
        require(not isinstance(choice, LastTileWins) and type(choice) is Schedule,
                "expected Schedule, LastTileWins forbidden on TPU")
        require(choice.sync_mode == "none" and dict(op.attrs).get("mode") != "ltw_slab"
                and not any(word in text.lower().replace("_", "")
                            for text in (choice.epilogue_mode, choice.layout, choice.matmul_engine,
                                         choice.route_mode)
                            for word in ("ltw", "lasttilewins", "atomic")),
                "TPU forbids ltw_slab, LastTileWins and atomics")
        require(choice.split_k in table.split_k and (profile.key.cores > 1 or choice.split_k == 1),
                "HBM split_k unsupported on this TPU")
        if choice.matmul_engine == "dma_dense":
            require(op.op is OpKind.Linear and dict(op.attrs)["codec"] == "bf16"
                    and table.arch == "v6e" and choice.prefetch_stages in (2, 4)
                    and choice.split_k == 1 and
                    (choice.tile_m, choice.tile_n, choice.tile_k) in table.dense_tiles,
                    "invalid TPU DMA dense choice")
        require(min(choice.tile_m, choice.tile_n, choice.tile_k) > 0
                and choice.tile_m % 8 == choice.tile_k % 128 == 0
                and (choice.tile_n % 128 == 0 or choice == Schedule()),
                "invalid TPU tile alignment")
    plan = PhysicalPlan(model, choices, tuple(encoder_windows(model)), (), proof.wipe_manifest)
    verify_static_isolation(model, plan, registry=registry)
    return plan


def _groups(ops, policies):
    """Fuse only single-owner edges. VMEM cannot span independent programs."""
    uses = Counter(name for op in ops for name in op.inputs)
    i = 0
    while i < len(ops):
        op = ops[i]
        if op.op is OpKind.DeferredCarrier and i + 1 < len(ops):
            consumer = ops[i + 1]
            names = {t.name for t in op.outputs}
            if (consumer.op is OpKind.Linear and consumer.inputs[0] in names
                    and not policies[consumer.op_id].waits and not policies[op.op_id].waits
                    and all(uses[n] == consumer.inputs.count(n) for n in names)
                    and dict(consumer.attrs)["codec"] == "w8a8"
                    and dict(op.attrs)["partial_monoid"] == "max_abs_bits"
                    and max(t.shape[-1] for t in op.outputs) <= 8192):
                yield op, consumer
                i += 2
                continue
        yield (op,)
        i += 1


def live_group_outputs(group, uses):
    """Include escaping intermediate results, even when also consumed locally."""
    local = Counter(key for op in group for key in op.inputs)
    return tuple(t for op in group for t in op.outputs
                 if not local[t.name] or uses[t.name] > local[t.name])


def _calibrated_choices(model, profile, choices, calibration):
    """Encode the chosen engine and its prefetch depth in the portable Schedule ABI."""
    table = load_tpu_v1(profile)
    weights = {w.name: w for pack in model.weight_packs for w in pack.weights}
    tensors = {t.name: t for op in model.ops for t in op.outputs}
    states = {s.name: s for s in model.state_slots}
    policies = {op.op_id: LaunchPolicy() for op in model.ops}
    selected = dict(zip(policies, choices, strict=True))
    uses = Counter(name for op in model.ops for name in op.inputs)
    sim = SelkieSim(profile)
    for group in _groups(model.ops, policies):
        op = group[-1]
        base = selected[op.op_id]
        attrs = dict(op.attrs)
        if op.op is OpKind.Linear and attrs["codec"] == "bf16":
            if (not ranking_enabled(calibration, "dense") or len(op.weights) != 1 or
                    attrs.get("bias") or attrs.get("softcap") or attrs.get("rot128") or
                    sum(attrs["segments"]) % 256 or weights[op.weights[0]].shape[-1] % 256):
                continue
            candidates = [base] + [replace(base, tile_m=s.tile_m, tile_n=s.tile_n, tile_k=s.tile_k,
                                  double_buffer_x=s.buffers == 2, matmul_engine=s.implementation_id,
                                  prefetch_stages=s.dma_slots) for s in dma_dense_candidates(profile)]
        elif op.op is OpKind.Linear and attrs["codec"] == "w8a8" and ranking_enabled(calibration, "w8a8_dense"):
            candidates = [base] + [
                replace(base, tile_m=m, tile_n=n, tile_k=k, split_k=split)
                for m, n, k in table.dense_tiles for split in table.split_k
                if split == 1 or profile.key.cores > 1]
        elif op.op is OpKind.GroupedMoE and ranking_enabled(calibration, "ragged_gmm_moe"):
            # Resident layouts resolve to a fixed geometry in _describe. Raw
            # launches expose only tile_m to the existing Pallas implementation.
            candidates = [base] + [replace(base, tile_m=m) for m, _, _ in table.moe_tiles
                                   if m in raw_tiles(table.mxu_dim)]
        else:
            continue
        stages, portable = {}, {}
        outputs = live_group_outputs(group, uses)
        for candidate in dict.fromkeys(candidates):
            try:
                stage, schedule, *_ = _describe(model, group, candidate, profile, weights,
                    tensors, states, policies[op.op_id], outputs=outputs)
            except ValueError as exc:
                if "invalid VMEM footprint" in str(exc):
                    continue
                raise
            if sim.check_tpu_guardrails(stage).passed:
                stages[schedule] = stage
                portable.setdefault(schedule, candidate)
        if stages:
            best = select_tpu_schedule(tuple(stages), profile=profile, calibration=calibration,
                                       workload={"stages": stages})
            selected[op.op_id] = portable[best]
    return tuple(selected.values())


def _describe(model, group, choice, profile, weights, tensors, states, policy, *,
              outputs=None, selection=None):
    """Price the declared maximum prefix and a distinct-expert upper bound."""
    caps = profile.tpu
    op = group[-1]
    attrs = dict(op.attrs)
    kind = family = op.op.value
    d = caps.mxu_dim
    batch, m = model.max_batch, model.max_verify_m
    rows = batch * m
    tm, tn, tk = (8, d, d) if choice == Schedule() else (choice.tile_m, choice.tile_n, choice.tile_k)
    buffers = 2 if choice.double_buffer_x else 1
    phases = ("tpu_pipeline",)
    reduction = "two_stage" if choice.split_k > 1 else "ordered"
    if outputs is None:
        outputs = live_group_outputs(group, Counter(k for o in model.ops for k in o.inputs))
    produced = {t.name for node in group for t in node.outputs}
    inputs = {n for node in group for n in node.inputs if n in tensors} - produced
    read = sum(_bytes(tensors[n]) for n in inputs)
    write = sum(map(_bytes, outputs))
    parameters = [weights[name] for name in dict.fromkeys(w for node in group for w in node.weights)]
    weight_bytes = sum(weight_nbytes(weights[w.tied_to] if w.tied_to else w)
                       for w in parameters if w.placement == "device")
    read += sum(states[n].nbytes for n in {s for node in group for s in node.state_reads})
    for name in {s for node in group for s in node.state_writes}:
        slot = states[name]
        if slot.commit_rule in ("append", "ring_wrap"):
            capacity = slot.shape[2 if slot.kind.startswith("kv") else 1]
            write += slot.nbytes * min(capacity, m) // capacity
        else:
            write += slot.nbytes
    blocks = ((tm, tn),)
    live = buffers * tm * tn * 8
    grid = (ceil(rows / tm),)
    reduction_axes = 0
    ops = ici = host = scratch = 0
    logical = (0, 0, 0)
    basis = ""
    accum = "float32"
    dma_slots, implementation_id = None, "legacy"
    vpu = write // 2
    if selection:
        program, = selection.programs
        from ..codegen import schedule_program
        physical = schedule_program(program, profile.key.arch.removeprefix("tpu_"))
        family = selection.candidate.family
        tm, buffers = physical.target.tile[0], 1
        grid = (ceil(rows / tm),)
        blocks = tuple((tm, ceil(prod(t.shape[2:]) / 128) * 128) for t in outputs)
        live = physical.vmem_bytes
        reduction = "vmem_fuse"
        phases = tuple(node.op.value for node in group)
        if "position" in physical.values:
            read += 4 * rows
    elif kind == "Linear":
        n = sum(attrs["segments"])
        k = parameters[0].shape[-1] if parameters else tensors[op.inputs[0]].shape[-1]
        # A wide hidden bus can apply the same projection to each stream.
        streams, tail = divmod(sum(t.shape[-1] for t in op.outputs), n)
        require(streams and not tail, "invalid repeated TPU projection")
        rows *= streams
        signed = attrs["codec"] == "w8a8"
        family = "w8a8_dense" if signed else "dense"
        accum = "int32" if signed else "float32"
        basis = "s8" if signed else "bf16"
        logical = (rows, n, k)
        ops = 2 * rows * n * k
        grid = (ceil(rows/tm), ceil(n/tn), ceil(k/tk))
        reduction_axes = 1
        blocks = ((tm, tk), (tk, tn), (tm, tn))
        if choice.matmul_engine == "dma_dense":
            require(not signed and attrs["codec"] == "bf16" and not n % tn and not k % tk
                    and len(parameters) == 1 and not attrs.get("bias") and not attrs.get("softcap")
                    and not attrs.get("rot128"), "unsupported TPU DMA dense operands")
            implementation_id, dma_slots = choice.matmul_engine, choice.prefetch_stages
            phases += ("dma_dense",)
            live = dma_dense_vmem_bytes(tm, tn, tk, buffers, dma_slots)
            grid, reduction_axes = grid[:2], 0
        elif signed:
            # The emitted signed kernel always double buffers its block specs.
            live = tpu_dense_vmem_bytes(tm, tn, tk, k, choice.split_k,
                                        scaled=True, fused=len(group) > 1)
        else:
            live = buffers * (2*(tm*tk + tk*tn) + 4*tm*tn + 4*(8*tn + tm*128)) + 4*tm*tn
        check_memory_bounds(live, configured=caps.mosaic_limit_bytes,
                            architecture=load_tpu_v1(profile).max_vmem_limit_bytes)
        if len(group) > 1:
            reduction = "vmem_fuse"
            phases += ("max_abs_bits", "quantize_int8", "mxu")
            if tm > 8 and n > tn and choice.split_k == 1 and load_tpu_v1(profile).arch == "v6e":
                reduction_axes = 2
                phases += ("reuse_carrier",)
            vpu += 4 * rows * k
        if choice.split_k > 1:
            partials = rows*n*4*choice.split_k
            scratch += partials
            write += partials
            read += partials
    elif kind in ("GQAAttention", "SparseIndexerAttention"):
        sparse = kind == "SparseIndexerAttention"
        family = "sparse_indexer_attn" if sparse else "flash_attn_fp8_kv"
        h, kv, hd = attrs["H"], attrs["KV"], attrs["HD"]
        span = min(model.max_len, attrs.get("window") or model.max_len)
        indirect = sparse and span > attrs["budget"]
        if indirect:
            # The gathered DMA buffer includes the full padded tail block
            # even when only its first token is visible.
            span = attrs["budget"] + attrs["block_size"]
            phases += ("index_score", "packed_kv_gather")
        # Sparse gather builds a separate visible prefix for each query.
        tile = policy.attention
        rows_per_tile = 1 if indirect else m
        if tile:
            rows_per_tile = tile.tile_m if tile.shared_kv_across_m and not indirect else 1
        folded = rows_per_tile * (h // kv)
        tm = min(ceil(folded/8)*8, d//2)
        grid = (batch * ceil(m/rows_per_tile), kv, ceil(folded/tm), ceil(span/d))
        reduction_axes = 1
        padded = ceil(hd/128) * 128
        blocks = ((tm, padded), (d, padded), (tm, d))
        if sparse:
            blocks += ((8, padded),)
        width = 1 if attrs["kv_codec"] in ("fp8", "fp8_e4m3fn") else 2
        live = buffers * (8*tm*padded + 2*width*d*padded + 4*tm*d) + 4*tm*(256+padded)
        if tile:
            splits = tile.kv_splits
            grid = (*grid[:-1], splits, ceil(span / (d * splits)))
            reduction_axes = 2
            phases += ("partition_kv", "merge_softmax")
            reduction = "two_stage"
            partials = rows * h * splits * (hd + 2) * 4
            scratch += partials
            read += partials
            write += partials
            live = max(live, tile.sram_bytes) if tile.sram_alias_kv else live + tile.sram_bytes
        basis = "bf16"
        ops = 4 * prod(grid) * tm * padded * d
        vpu += 6 * rows * h * span
        if indirect:
            read -= sum(states[n].nbytes for n in op.state_reads if states[n].kind.startswith("kv"))
            packed = rows * 2 * span * kv * hd * width
            scratch += packed
            read += 2*packed
            write += packed
    elif kind == "GroupedMoE":
        family = "ragged_gmm_moe"
        routes = rows * attrs["K"]
        active = min(routes, attrs["E"])
        weight_bytes = ceil(weight_bytes * active / attrs["E"])
        require(tm in raw_tiles(d), "unsupported raw MoE tile_m")
        f = attrs["f"]
        codec, width = attrs["codec"], model.d_model
        resident = None
        # Small raw projections do not warrant padding into a resident MXU bank.
        if (width >= d and codec in ("q4_g64", "nvfp4", "bf16") and not attrs["fused_conv"]
                and not attrs["gate_cap"] and not attrs["up_cap"]):
            bn, bk = moe_panel_tiles(load_tpu_v1(profile).arch, codec, 2*f, width, True)
            if 2*f <= bn and f <= bk:
                resident = resident_moe_buffers(rows, attrs["E"], width, bn, bk, codec)
        reduction_axes = 1
        basis = "bf16"
        if resident:
            blocks = resident
            tm, tn, tk = blocks[0][0], bn, bk
            grid, buffers = (1,), 2
            itemsize = 2 if codec == "bf16" else 4
            live = resident_moe_bytes(blocks, codec)
            panels = ceil(width/bk) + ceil(width/bn)
            weight_bytes = active * panels * prod(blocks[2][1:]) * itemsize
            ops = 2 * active * panels * tm * bn * bk
            scratch = prod(blocks[1]) * 4
            read += scratch
            write += scratch
            phases += ("packed_moe_swiglu_vmem", "gate_up", "swiglu", "down")
        else:
            # Raw ragged projections reuse the same workspace. Each expert
            # rounds independently, keeping BF16 input and FP32 output live.
            row_tiles = capacity_tiles(routes, attrs["E"], tm)
            grid = (row_tiles, ceil(2*f/d), ceil(width/d))
            padded_rows = row_tiles * tm
            width = grid[2] * d
            gate = grid[1] * d
            hidden = ceil(f/d) * d
            scratch = 4 * (routes + row_tiles) + padded_rows * max(
                2*width + 4*gate, 4*gate + 2*hidden, 2*hidden + 4*width)
            intermediate = padded_rows * (2*width + 4*gate + 2*hidden + 4*width)
            read += intermediate
            write += intermediate
            blocks = ((tm, d), (d, d), (8, d))
            live = buffers*(6*tm*d + 4*8*d) + 4*tm*d + 6*d*d
            ops = 6 * padded_rows * hidden * width
            phases += ("group_routes", "gate_up", "swiglu", "down", "inverse_route")
        check_memory_bounds(live, configured=caps.mosaic_limit_bytes,
                            architecture=load_tpu_v1(profile).max_vmem_limit_bytes)
        if policy.routing:
            phases += (choice.route_mode,)
        vpu += routes * (5*f + model.d_model)
        if caps.chips > 1:
            ici = 4 * routes * model.d_model * (caps.chips - 1) // caps.chips
            phases += ("tpu_ici_overlap",)
    elif kind == "GatedDeltaNet":
        if m >= attrs["chunk_c"]:
            family = "chunked_gated_deltanet"
        else:
            require(m <= 4, f"verify_delta supports at most 4 candidates, got {m}")
            family = "verify_delta"
        hv, dk, dv = attrs["H_v"], attrs["D_k"], attrs["D_v"]
        # The Mosaic kernels pad both state axes even for asymmetric heads.
        dk, dv = ceil(dk/128)*128, ceil(dv/128)*128
        grid = (batch, hv)
        blocks = ((dv, dk), (8, dk))
        live = (buffers+1)*dv*dk*4 + buffers*8*dk*4*7
        vpu += 6 * rows * hv * dk * dv
        if family == "chunked_gated_deltanet":
            phases += ("wy_solve", "state_update")
            c = attrs["chunk_c"]
            heads = 4 if d == 256 else 2
            if hv % heads:
                heads = 1
            grid = (batch, hv//heads, heads, ceil(m/c))
            reduction_axes = 1
            blocks = ((dv, dk), (c, dk), (8, dk))
            terms = 4 * batch * hv * ceil(m/c) * (2*c*(dk+dv) + c*c + 1)
            read += terms
            write += terms
            live = (2*buffers+1)*dv*dk*4 + buffers*4*(c*(2*dv + 4*dk) + 8*dk)
    elif kind == "RegionEpoch":
        family = "tpu_ici_overlap" if caps.chips > 1 else "tpu_pipeline"
        phases = (family,)
    elif kind == "DeferredCarrier":
        family = "deferred_carrier"
        width = sum(ceil(t.shape[-1]/128)*128 for t in outputs)
        if tm*(7*width + 512) < caps.mosaic_limit_bytes:
            live = tm*(7*width + 512)
            reduction = "vmem_fuse"
            phases += (attrs["partial_monoid"],)
        else:
            reduction = "two_stage"
            phases += ("partial_reduce", "single_owner_fold")
            read += write
    elif kind == "EmbeddingLookup":
        weight_bytes = ceil(rows*weight_bytes/attrs["vocab"])
    read += weight_bytes
    schedule = TpuSchedule(family, tm, tn, tk, buffers, choice.split_k, caps.mosaic_limit_bytes,
                           accum, reduction, phases, dma_slots, implementation_id)
    if dma_slots:
        read, write, ops, _ = dense_work(schedule, *logical)
    key = ""
    if basis:
        useful = f"{basis}_useful_m{logical[0]}_n{logical[1]}_k{logical[2]}"
        key = useful if useful in dict(profile.matrix_tops) else f"{basis}_issued_{d}x{d}x{d}"
    stage = TpuStage(family, read, write, read+write, live, ops, key, vpu, "f32",
                     prod(grid), buffers, ici_bytes=ici, split_k=choice.split_k,
                     block_shapes=blocks, logical_m=logical[0], logical_n=logical[1],
                     logical_k=logical[2], tile_m=tm)
    semantics = ("parallel",) * (len(grid) - reduction_axes) + ("arbitrary",) * reduction_axes
    return stage, schedule, grid, semantics, host, scratch


@_verification_scope
def lower_tpu_execution_plan(model, profile, choices=(), *, policies=None, registry=None,
                             glue=False, calibration=None) -> TpuExecutionPlan:
    portable = lower_tpu_model(model, profile, choices, registry=registry, calibration=calibration)
    weights = {w.name: w for pack in model.weight_packs for w in pack.weights}
    tensors = {t.name: t for op in model.ops for t in op.outputs}
    states = {s.name: s for s in model.state_slots}
    schedules = {op.op_id: c for op, c in zip(model.ops, portable.choices, strict=True)}
    sim = SelkieSim(profile)
    if policies is None:
        policies = {op.op_id: LaunchPolicy() for op in model.ops}
    else:
        verify_launch_policies(model, policies, has_pdl=False)
    launch_ids, launches, stages = {}, [], []
    ops = model.ops
    predecessors = {op.op_id: tuple(ops[p].op_id for p in deps)
                    for op, deps in zip(ops, _visit_dependencies(ops, states), strict=True)}
    selections = {}
    if glue:
        from .glue import build_glue_plan
        plan = build_glue_plan(model)
        by_id = {op.op_id: op for op in ops}
        require(all(p == LaunchPolicy() for p in policies.values()), "glue requires default policies")
        ops = tuple(by_id[k] for k in plan.op_ids)
        selections = {s.candidate.op_ids[0]: s for s in plan.selections}

    def groups():
        pending = iter(_groups(ops, policies))
        for group in pending:
            selection = selections.get(group[0].op_id)
            if selection:
                ids = selection.candidate.op_ids
                group += tuple(node for _ in ids[1:] for node in next(pending))
                require(tuple(o.op_id for o in group) == ids, "overlapping TPU groups")
            yield group, selection
    host_bytes = 0
    # Keep each SSA result in HBM through its last use, including any
    # deferred commit. Internal edges in a fused group stay in VMEM.
    uses = Counter(name for op in model.ops for name in op.inputs)
    live = peak_scratch = sum(slot.nbytes for slot in states.values() if slot.lifetime == "round_temp")
    for group, selection in groups():
        choice = schedules[group[-1].op_id]
        policy = policies[group[-1].op_id]
        outputs = live_group_outputs(group, uses)
        if selection:
            # Explicit stores are live even when this is the last skip connection.
            bindings = dict(selection.candidate.bindings)
            exported = {t.name: t for t in outputs}
            for key in selection.programs[0].outputs:
                if key == "rrms_f32":
                    name = group[0].op_id + ".rrms_f32"
                    exported[name] = TensorSpec(name, "f32", (model.max_batch, model.max_verify_m, 1))
                else:
                    name = bindings[key]
                    exported[name] = tensors[name]
            outputs = tuple(exported.values())
        stage, schedule, grid, semantics, host, extra = _describe(
            model, group, choice, profile, weights, tensors, states, policy,
            outputs=outputs, selection=selection)
        require(sim.check_tpu_guardrails(stage).passed, f"G5_TPU failed for {stage.family}")
        # Translate SSA and aliased state hazards together. An edge inside
        # a fused group is local to the program, never a launch dependency.
        ids = tuple(op.op_id for op in group)
        deps = {launch_ids[p] for node in group for p in predecessors[node.op_id] if p not in ids}
        live += sum(map(_bytes, outputs))
        peak_scratch = max(peak_scratch, live + extra)
        internal = {t.name for node in group for t in node.outputs}
        for node in group:
            for name in node.inputs:
                uses[name] -= 1
                if not uses[name] and name in tensors and name not in internal:
                    live -= _bytes(tensors[name])
        live -= sum(_bytes(t) for t in outputs if not uses[t.name])
        for edge in policy.waits:
            require(edge.kind in ("barrier_device", "barrier_war")
                    and all(name in launch_ids for name in edge.producers),
                    "unsupported or unordered TPU synchronization")
            deps.update(launch_ids[name] for name in edge.producers)
        for op in group:
            launch_ids[op.op_id] = len(launches)
        layouts = tuple((weights[k].codec, weights[k].scale_dtype)
                        for k in dict.fromkeys(w for op in group for w in op.weights))
        budget = dict(group[-1].attrs)["budget"] if stage.family == "sparse_indexer_attn" else None
        launches.append(TpuKernelLaunch(stage.family, ids, grid, semantics, schedule,
                                        stage.vmem_live_bytes, tuple(sorted(deps)), group[-1].order,
                                        policy, layouts, budget=budget,
                                        live_outputs=tuple((t.name, _bytes(t)) for t in outputs),
                                        dense_shape=(stage.logical_m, stage.logical_n, stage.logical_k)
                                        if schedule.implementation_id == "dma_dense" else None))
        stages.append(stage)
        host_bytes += host
    peak = max(s.vmem_live_bytes for s in stages)
    plan = TpuExecutionPlan(portable, tuple(launches), tuple(stages), peak, host_bytes, peak_scratch, glue)
    # Preflight rate coverage once, before any per-round host overlap query.
    sim.prepare_tpu_stages(plan.stages)
    return plan


@_verification_scope
def verify_tpu_execution_plan(plan, profile, *, registry=None):
    require(type(plan) is TpuExecutionPlan, "expected TPU execution plan")
    policies = {name: launch.policy for launch in plan.launches for name in launch.op_ids}
    require(policies.keys() == {op.op_id for op in plan.portable.model.ops}
            and plan == lower_tpu_execution_plan(plan.portable.model, profile,
                                                 plan.portable.choices, policies=policies, registry=registry,
                                                 glue=plan.glue),
            "noncanonical TPU execution plan")
    # Check source effects independently of the forward dependency builder.
    # Each access must precede the next overwrite. Each write must also
    # precede all readers up to that overwrite. Fused stages run in order.
    model = plan.portable.model
    backing = {s.name: s.alias_group or s.name for s in model.state_slots}
    owners = {name: i for i, launch in enumerate(plan.launches) for name in launch.op_ids}
    deps = [set(launch.dependencies) for launch in plan.launches]
    overwrite, readers = {}, {}
    for op in reversed(model.ops):
        i = owners[op.op_id]
        reads = {backing[name] for name in op.state_reads}
        writes = {backing[name] for name in op.state_writes}
        for slot in reads | writes:
            j = overwrite.get(slot, i)
            require(i == j or i in deps[j], "missing TPU state overwrite dependency")
            if slot in writes:
                require(all(i == k or i in deps[k] for k in readers.pop(slot, ())),
                        "missing TPU state read dependency")
                overwrite[slot] = i
            else:
                readers.setdefault(slot, set()).add(i)
