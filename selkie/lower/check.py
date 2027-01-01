"""Independent structural checks. The compiler supplies its trusted recipe builder."""
from dataclasses import replace
from math import prod
from types import MappingProxyType

from ..contracts import CanonicalTarget, DraftKLNeutral, StructuralCertificate, VerificationError, require
from ..ir import (SCALE_ONLY_DTYPES, AccessMode, BoundedLoop, BufferDecl, CheckedPlan, Fence, IndexExpr, IntrinsicCall,
                 Join, Load, MemSpace, PUBLICATION, Predicate, Store, TensorSpec, TypedKernel)
from ..ir import (CausalLagWindow, LastTileWins, QuantizedContract, RowReduceTransform, SegmentedGridUnion,
                 SRAMTile)
from ..schedule import schedule_arch
from .regions import verify_region
from .signatures import _arch_codec, check_projection_params, paired_qkv_owners


def _allocate(tiles, *, limit=32768):
    require(type(limit) is int and limit >= 0, "invalid SRAM limit")
    live, offsets, peak = [], {}, 0
    for t in sorted(tiles, key=lambda t: t.first):
        a = t.alignment
        require(all(type(v) is int for v in (t.first, t.last, t.size, a))
                and t.name not in offsets and 0 <= t.first <= t.last and t.size > 0
                and a >= 16 and a & (a-1) == 0, "invalid SRAM lifetime or alignment")
        live = sorted(block for block in live if block[2] >= t.first)
        start = 0
        for lo, hi, _ in live:
            if start + t.size <= lo:
                break
            start = (hi + a - 1) & -a
        offsets[t.name] = start
        live.append((start, start + t.size, t.last))
        peak = max(peak, start + t.size)
    require(peak <= limit, "SRAM exceeds allocation limit")
    return peak, offsets


def _archetype(node, sched, mask):
    if isinstance(node, SegmentedGridUnion):
        require(len(node.bounds) == len(node.segments) > 0 and
                all(a < b for a, b in zip((0,) + node.bounds, node.bounds)), "segment bounds")
        for child in node.segments:
            _archetype(child, sched, mask)
    if isinstance(node, RowReduceTransform):
        require(set(node.emit_mask) <= set(mask), "emit_mask write mismatch")
    if isinstance(node, CausalLagWindow):
        require(node.mode in ("linear", "tree") and 1 <= node.taps <= 4, "causal lag bounds")
    if isinstance(node, QuantizedContract):
        supported = ("w8a8_nax", "w4a8_nax", "w8a16_rot128", "nvfp4_g16", "mxfp8_g32", "bf16")
        if sched.matmul_engine == "simdgroup":
            supported += ("w8a8_simdgroup",)
        require(node.codec in supported
                and node.split_k == sched.split_k, "invalid codec or split")
        for child in node.epilogue_ops:
            _archetype(child, sched, mask)


def _sync_abi(spec, sched):
    require(sched.sync_mode in ("none", "ltw_slab"), "invalid sync_mode")
    check_projection_params(spec.name_prefix, sched, spec.params)
    ltw = spec.ltw
    if sched.sync_mode == "none":
        require(ltw is None, "unexpected LTW contract")
        if spec.name_prefix in ("proj6_post_qkv_n64", "o_gate_nax_n64") or spec.params.get("local_quant"):
            require(spec.stage == 0 and all(t.name not in ("slab", "base_word", "scratch")
                                            for t in spec.inputs + spec.outputs),
                    "unsplit projection must have no LTW bindings")
        return
    require(spec.stage == 0 and spec.name_prefix in (
            "proj6_nax", "proj6_post_qkv_n64", "o_gate_nax_n64", "o_proj_int32_splitk_conv_res"),
            "LTW requires a single-stage projection")
    require(isinstance(ltw, LastTileWins) and all(type(x) is int for x in
            (ltw.counter_slots, ltw.expected_arrivals, ltw.stride)), "invalid LTW contract")
    require(ltw.expected_arrivals == sched.split_k > 1, "LTW split arrivals mismatch")
    require(ltw.stride >= 32 and ltw.counter_slots > 0, "invalid LTW counter stride or slots")
    inputs = {t.name: t for t in spec.inputs}
    outputs = {t.name: t for t in spec.outputs}
    slab, base, scratch = inputs.get("slab"), inputs.get("base_word"), outputs.get("scratch")
    require(slab and slab.dtype == "uint32" and slab.space == "device" and
            prod(slab.shape) >= max(8192, (ltw.counter_slots-1)*ltw.stride+1), "invalid LTW slab")
    require(base and base.dtype == "uint32" and base.space == "constant" and base.shape == (1,),
            "invalid LTW base_word")
    dtype = "float32" if _arch_codec(spec.archetype) == "w4a8_nax" else "int32"
    require(scratch and scratch.dtype == dtype and scratch.space == "device", "invalid LTW scratch")


def _limits(profile):
    if profile is not None:
        from ..target import cuda_resource_arch
        if cuda_resource_arch(profile):
            return min(1024, profile.max_threads), min(255, profile.max_vgprs), min(232448, profile.shared_bytes)
    return None, 96, 32768


def _abi(spec, sched, *, profile=None):
    _sync_abi(spec, sched)
    threads, vgprs, _ = _limits(profile)
    require(type(spec.threads) is int and type(spec.tg_stride) is int, "invalid thread count")
    if threads is not None:
        require(0 < spec.threads <= threads and spec.threads % 32 == 0, "invalid CUDA thread count")
    else:
        require(spec.threads in (32, 64, 128, 256) or
                (spec.threads == 96 and spec.name_prefix == "flash_decoding_merge"
                 and spec.params.get("local_quant") is True), "invalid thread count")
    require(spec.tg_stride == spec.threads == sched.simdgroups * 32, "threadgroup stride mismatch")
    require(type(spec.est_vgprs) is int and 0 < spec.est_vgprs <= vgprs, "VGPR budget")
    require(sched.vec_bits == 128 and sched.tile_k > 0 and sched.tile_k * 8 % sched.vec_bits == 0,
            "unaligned vector width or tile")
    bindings = spec.inputs + spec.outputs
    count = len(bindings) + spec.injected_shape_stride_meta
    limit = 30 if spec.name_prefix == "proj6_post_qkv_n64" else 31
    require(spec.injected_shape_stride_meta >= 0 and count <= limit, "Metal buffer limit")
    require(len({t.name for t in bindings}) == len(bindings), "shadowed buffer")
    w4 = _arch_codec(spec.archetype) == "w4a8_nax"
    for t in bindings:
        require(t.dtype not in SCALE_ONLY_DTYPES, "scale-only dtype in tensor ABI")
        require(t.name.isascii() and t.name.isidentifier() and t.shape and min(t.shape) > 0
                and prod(t.shape) <= 2**32, "invalid buffer bounds")
        require(t.strides == replace(t, strides=()).strides, "stride/alignment mismatch")
        if t in spec.inputs:
            require(t.space == ("constant" if prod(t.shape) < 8 else "device"), "constant address space")
        if t.name == "w" and spec.name_prefix.startswith("moe_"):
            require(t.shape[-1] * 32 % sched.vec_bits == 0, "unaligned packed row")
        if t.name in ("w", "wq", "wk", "wv", "wg") and sched.layout == "col_panel64":
            panel = ("col_panel64_i4", "uint8", 32) if w4 else ("col_panel64", "int8", 64)
            require(len(t.shape) == 3 and (t.layout, t.dtype, t.shape[-1]) == panel, "panel alignment")
        if t.name == "hot_w":
            require(w4 and spec.name_prefix == "multipanel_nax_lm_head" and spec.params.get("hot_k")
                    and t in spec.inputs and t.layout == "col_panel64" and len(t.shape) == 3
                    and t.shape[-1] == 64 and t.dtype == "int8", "invalid hot panel alignment")
    return count


def _index(index, size):
    require(type(index) is IndexExpr and all(type(x) is int for x in (index.start, index.stop, index.step))
            and 0 <= index.start < index.stop <= size and index.step > 0, "invalid index bounds")
    require(type(index.dynamic) is type(index.guarded) is bool and (not index.dynamic or index.guarded),
            "unchecked dynamic index")


def verify_join(join):
    """Check exact membership including heterogeneous per-domain fan-in."""
    require(type(join) is Join and type(join.domain) is tuple and join.domain and
            all(type(x) is int and x >= 0 for x in join.domain) and
            len(set(join.domain)) == len(join.domain), "invalid join domain")
    n = len(join.domain)
    counts = (join.arrival_count,) * n if type(join.arrival_count) is int else join.arrival_count
    require(type(counts) is tuple and type(join.producers) is tuple and
            len(join.producers) == len(counts) == n, "missing join arrival domain")
    seen = set()
    for group, count in zip(join.producers, counts):
        require(type(group) is tuple and type(count) is int and len(group) == count > 0,
                "join producer arrival count")
        for producer in group:
            require(type(producer) is int and producer >= 0 and producer not in seen,
                    "duplicate or invalid join producer arrival")
            seen.add(producer)
    _index(join.counter_expr, 2**32)
    i = join.counter_expr
    # Dense joins reserve one slot per domain. In a sparse span the leader
    # reserves one slot per contributing panel, each with the same split count.
    span = len(range(i.start, i.stop, i.step))
    require(i.step >= 32 and i.start % 32 == 0 and max(join.domain) < span,
            "overlapping join counter slots")
    if max(join.domain) == n - 1:
        require(span == n, "invalid dense join counter span")
    else:
        splits = min(counts)
        require(join.domain[0] == 0 and all((end - leader) * splits == count
                for leader, end, count in zip(join.domain, join.domain[1:] + (span,), counts)),
                "invalid sparse join counter span")
    require(join.publication == PUBLICATION, "join requires device fence, single acq_rel arrival and device TG fence")
    require(join.payload_buffers and type(join.payload_buffers) is tuple and join.continuation_stmts,
            "missing join payload or continuation")


def verify_paired_qkv_owners(owners, nq: int = 6552):
    """Invert the panel grid and prove both halves rendezvous in the same TG."""
    require(type(nq) is int and nq in (3480, 6552), "invalid paired QKV width")
    q_end = (nq + 63) // 64
    singles = q_end - 48
    require(type(owners) is tuple and len(owners) == 40 + singles and
            all(type(group) is tuple and all(type(t) is int for t in group) for group in owners),
            "expected immutable paired QKV owners")
    for panel in range(q_end + 32):
        if panel < 48:
            group = panel // 2
        elif panel < q_end:
            group = 24 + panel - 48
        else:
            group = 24 + singles + (panel - q_end) // 2
        require(panel in owners[group], "paired QKV panels must share a threadgroup")
    widths = tuple(map(len, owners))
    require(widths.count(2) == 40 and widths.count(1) == singles,
            "duplicate or incomplete paired QKV ownership")


def _prove_paired_join(kernel, join):
    """Invert the dispatch, independently of the recipe's head enumeration."""
    spec = kernel.spec
    x, _, splits = kernel.grid
    nq = spec.params.get("nq", 6552)
    require(type(nq) is int and nq in (3480, 6552), "invalid paired QKV width")
    panels = (nq + 63) // 64
    singles, total = panels - 48, panels + 32
    q_end, k_end, end = spec.archetype.bounds
    require(q_end == panels and k_end == panels + 16 and x == end == spec.ltw.counter_slots == total
            and splits in (2, 3, 4, 6) and
            join.counter_expr == IndexExpr(0, x * spec.ltw.stride, spec.ltw.stride),
            "invalid paired LTW counter span")
    # Walk every launched producer exactly once. In particular, the even
    # member of a K/V pair is even within its plane, not in the global grid.
    owners = {}
    for producer in range(x * splits):
        tile = producer % x
        start = 0 if tile < q_end else q_end if tile < k_end else k_end
        panel = tile - start
        paired = start != 0 or panel * 64 < spec.params["h"] * spec.params["hd"]
        leader = tile - (panel % 2 if paired else 0)
        owners.setdefault(leader, []).append(producer)
    counts = tuple(map(len, owners.values()))
    require(counts.count(2 * splits) == 40 and counts.count(splits) == singles and
            join.domain == tuple(owners) and join.arrival_count == counts and
            join.producers == tuple(map(tuple, owners.values())), "paired LTW producer arrival coverage")


def _rounding(body):
    for node in body:
        if isinstance(node, (Predicate, BoundedLoop)):
            yield from _rounding(node.body)
        elif isinstance(node, Join):
            yield from _rounding(node.continuation_stmts)
        elif isinstance(node, IntrinsicCall) and node.rounding == "bf16":
            yield node.name


def _prove_body(kernel, buffers, sram):
    from ..ops import CATALOG
    spec = kernel.spec
    stores, loaded, payloads, counters = set(), set(), set(), set()
    checkpoints, published = set(), set()
    global_producer = spec.name_prefix == "flash_decoding_producer" and "extent" in spec.params
    initialized, pending, roundings = set(), {}, []
    levels = ("UniformTG", "UniformSG", "Varying")

    def shared(name, write, *, replay=False):
        if name in pending:
            prev = pending[name]
            require((not prev and not write) or (replay and prev and write),
                    "missing SRAM barrier or premature reuse")
        require(write or name in initialized, "SRAM read before write")
        pending[name] = write
        initialized.add(name)

    def visit(body, level=0, *, joined=False, nested=False, replay=False):
        require(type(body) is tuple and body, "empty or mutable statement sequence")
        for node in body:
            if type(node) is Predicate:
                require(node.uniformity in levels and node.condition.isidentifier(), "invalid predicate uniformity")
                init_before = set(initialized)
                visit(node.body, max(level, levels.index(node.uniformity)),
                      joined=joined, nested=True, replay=replay)
                initialized.intersection_update(init_before)
            elif type(node) is BoundedLoop:
                require(type(node.extent) is int and 0 < node.extent <= 2**32 and node.var.isidentifier(),
                        "unbounded or spinning loop")
                require(node.uniformity in levels, "invalid loop uniformity")
                loop_level = max(level, levels.index(node.uniformity))
                visit(node.body, loop_level, joined=joined, nested=True, replay=replay)
                # Replay any multi-iteration loop body to catch cross-iteration SRAM RAW/WAR hazards.
                # Only the proven alternating 8 KiB ping-pong page pops x_tg on the back edge.
                if node.extent > 1:
                    if node.var == "block" and kernel.schedule.double_buffer_x and "x_tg" in sram:
                        require(sram.get("x_tg") == 8192, "SRAM ping-pong pages overlap")
                        pending.pop("x_tg", None)
                    visit(node.body, loop_level, joined=joined, nested=True, replay=True)
            elif type(node) is Fence:
                require(level == 0, "divergent threadgroup barrier")
                if node is Fence.TG:
                    pending.clear()
                else:
                    # Private split checkpoints never synchronize SRAM or
                    # publish to other groups. Canonical matching checks placement.
                    require(node is Fence.DEVICE and global_producer and nested
                            and checkpoints == {"part_o", "part_ml"}, "device fence outside publication")
                    published.update(checkpoints)
            elif type(node) is Join:
                require(level == 0 and not nested, "divergent or conditional join arrival")
                verify_join(node)
                require(spec.ltw and not joined, "unexpected or repeated LTW join")
                require(kernel.grid[2] == spec.ltw.expected_arrivals and
                        node.counter_expr.step == spec.ltw.stride, "LTW split or stride mismatch")
                if spec.name_prefix == "proj6_post_qkv_n64":
                    _prove_paired_join(kernel, node)
                else:
                    require(node.domain == tuple(range(spec.ltw.counter_slots)) and
                            all(group == tuple(x + kernel.grid[0]*z for z in range(kernel.grid[2]))
                                for x, group in zip(node.domain, node.producers)), "LTW producer arrival coverage")
                slots = set(range(node.counter_expr.start, node.counter_expr.stop, node.counter_expr.step))
                require(not counters.intersection(slots), "premature LTW counter reuse")
                counters.update(slots)
                slab = buffers.get("slab")
                require(slab and slab.space is MemSpace.COHERENT_DEVICE and
                        slab.access is AccessMode.ATOMIC_ADD and max(slots) < slab.count, "non-coherent counter")
                for name in node.payload_buffers:
                    require(name not in payloads, "premature scratch reuse")
                    require(name in stores and buffers[name].space is MemSpace.COHERENT_DEVICE,
                            "join requires coherent payload write before publication")
                    payloads.add(name)
                shared("winner", True, replay=replay)
                pending.clear()
                shared("winner", False, replay=replay)
                visit(node.continuation_stmts, joined=True, replay=replay)
            elif type(node) in (Load, Store):
                require(node.buffer in buffers, "unknown buffer")
                b = buffers[node.buffer]
                _index(node.index, b.count)
                write = type(node) is Store
                kernel.contract.check_access(node.index, write=write)
                if b.name in sram:
                    shared(b.name, write, replay=replay)
                elif global_producer and nested and b.name in ("part_o", "part_ml"):
                    # The same owner reloads selected rows of its own split.
                    # This never grants another group read access to an output.
                    require(level == 0 and b.access is AccessMode.WRITE and
                            node.index == IndexExpr(0, b.count, dynamic=True, guarded=True),
                            "invalid private attention checkpoint")
                    if write:
                        require(b.name not in checkpoints, "duplicate attention checkpoint")
                        checkpoints.add(b.name)
                    else:
                        require(b.name in published, "attention checkpoint read before device fence")
                elif write:
                    require(level == 0, "conditional or divergent output store")
                    require(b.access is AccessMode.WRITE and b.name not in stores, "duplicate or overlapping writer")
                    require(node.index == IndexExpr(0, b.count), "incomplete output write coverage")
                    stores.add(b.name)
                else:
                    require(b.access is AccessMode.READ or (joined and b.name in payloads),
                            "scratch read before publication")
                    loaded.add(b.name)
            elif type(node) is IntrinsicCall:
                require(node.collective in ("none", "simd", "tg"), "unknown collective")
                if node.name.startswith("simd_") or node.collective == "simd":
                    require(level <= 1, "divergent simd collective")
                if node.collective == "tg":
                    require(level == 0, "divergent threadgroup collective")
                require(node.name in CATALOG and node.name != "atomic_add_acq_rel",
                        "unsupported intrinsic or extra atomic arrival")
                op = CATALOG[node.name]
                require(node.collective == op.collective, "invalid collective signature")
                require(node.rounding == op.rounding, "invalid BF16 rounding fence")
                if not replay and node.rounding == "bf16":
                    roundings.append(node.name)
                for name in node.reads:
                    if name in sram:
                        shared(name, False, replay=replay)
                    else:
                        require(name in loaded, "unbounded intrinsic read")
                for name in node.writes:
                    require(name in sram, "unaudited intrinsic write")
                    shared(name, True, replay=replay)
            else:
                raise VerificationError("unsupported statement or unbounded spin loop")
    visit(kernel.body)
    require(stores == {b.name for b in buffers.values() if b.access is AccessMode.WRITE and
                       b.space in (MemSpace.DEVICE, MemSpace.COHERENT_DEVICE)}, "output write coverage")
    require(bool(counters) == bool(spec.ltw), "missing join arrival")
    require(set(sram) == initialized, "missing SRAM access")
    if spec.name_prefix == "moe_nvfp4_swiglu_lpt":
        require(roundings == ["bf16_round", "swiglu"], "missing BF16 rounding fence before swiglu")
    elif spec.name_prefix == "moe_nvfp4_down_conv_res_m8":
        require(roundings == ["bf16_round", "reduce_topk", "lag_conv", "bf16_round"],
                "missing BF16 rounding fences in fused down")


def _ownership(kernel, buffers, sram):
    """Prove tiling constraints independent of the recipe's grid calculation.

    Each closed operation owns a whole output domain. A guarded tail may
    overhang its final tile, but an extra owner or an uncovered tile is illegal.
    """
    spec, sched = kernel.spec, kernel.schedule
    p, kind = spec.params, spec.name_prefix
    x, y, z = kernel.grid
    w4 = _arch_codec(spec.archetype) == "w4a8_nax"
    if w4:
        require(sram.get("xsum") == 4 * p["m"], "activation sum SRAM bounds for xsum")

    def cover(extent, tiles, width):
        require((tiles - 1) * width < extent <= tiles * width, "incomplete or overlapping tile coverage")

    if kind == "flash_decoding_producer":
        require(type(p.get("prefetch_k", False)) is bool, "invalid prefetch_k")
    if kind in ("proj6_nax", "proj6_post_qkv_n64"):
        prev = 0
        for plane, end in zip("qkv", spec.archetype.bounds[:3]):
            cover(p["n" + plane], end - prev, 64)
            prev = end
        if kind == "proj6_post_qkv_n64":
            nq = p["nq"]
            q_end = (nq + 63) // 64
            require(nq in (3480, 6552) and spec.archetype.bounds == (q_end, q_end + 16, q_end + 32)
                    and (p["h"], p["hd"]) == (24, 128),
                    "paired QKV plane layout")
            expected_sram = {"raw_tg": 2 * p["m"] * p["hd"]}
            if w4:
                expected_sram["xsum"] = 4 * p["m"]
            if spec.ltw:
                expected_sram["winner"] = 4
                groups = prev
            else:
                owners = p.get("panel_owners", paired_qkv_owners(nq))
                verify_paired_qkv_owners(owners, nq)
                groups = len(owners)
                require(all(b.access is not AccessMode.ATOMIC_ADD for b in buffers.values()),
                        "unsplit paired QKV has no counter slots")
            require(x == groups and y == 1 and z == sched.split_k
                    and sched.simdgroups in (2, 4, 8) and p["m"] in (1, 4, 8) and sram == expected_sram,
                    "paired QKV ownership or SRAM bounds")
        elif p["dynamic_taps"]:
            # The compact suffix covers eight taps per tile. Extra tiles in
            # the original one-tap-per-group layout have no live taps.
            suffix = x - prev
            require(sched.simdgroups in (2, 4, 8) and y == 1 and z == sched.split_k
                    and 8 * p["kv_heads"] in (suffix * 8, suffix * sched.simdgroups), "dynamic tap coverage")
        else:
            require(x == prev, "unexpected projection suffix")
    elif kind == "multipanel_nax_lm_head":
        hot_k = p.get("hot_k", 0)
        require(type(hot_k) is int and 0 <= hot_k <= p["vocab"] and hot_k % 64 == 0,
                "invalid hot_k")
        if hot_k:
            require(w4 and sched.panels_per_tg == 1 and p.get("epilogue") == "logits",
                    "hot_k requires single-panel W4 logits")
            expected = {"hot_w": ("int8", (hot_k // 64, p["d"], 64)),
                        "hot_sw": ("float32", (hot_k,)), "hot_ids": ("uint32", (hot_k,)),
                        "hot_mask": ("uint8", (p["vocab"],))}
            for name, (dtype, shape) in expected.items():
                b = buffers.get(name)
                require(b and b.access is AccessMode.READ and b.dtype == dtype and b.shape == shape,
                        f"invalid hot vocabulary binding {name}")
        cover(p["vocab"], x - hot_k // 64, 64 * sched.panels_per_tg)
        sg2_head = sched.simdgroups == 2 and sched.panels_per_tg == 1 and not sched.double_buffer_x
        require(y == z == 1 and (p["m"] <= sched.simdgroups or sg2_head), "LM row ownership")
        if "scores" in sram:
            require(sram["scores"] == 4 * p["m"] * 64 * sched.panels_per_tg, "score SRAM bounds")
    elif kind == "o_gate_nax_n64":
        cover(p["n"], x, 64)
        require(y == 1 and z == sched.split_k and sched.simdgroups in (2, 4, 8), "o_gate grid or simdgroups")
        require(p["n"] % 64 == 0 and 0 < p["k"] < 131072 and p["k"] % (32*z) == 0, "o_gate dimensions")
        require(sram == ({"winner": 4} if spec.ltw else {}), "o_gate SRAM bounds")
        if spec.ltw:
            require(spec.ltw.counter_slots == x, "o_gate counter bounds")
    elif kind == "o_proj_int32_splitk_conv_res":
        cover(p["n"], x, 64)
        if p.get("local_quant"):
            require(y == 1 and z == sched.split_k and sched.simdgroups in (2, 4, 8)
                    and sram.get("staged") == p["m"] * (p["k"] // z) and sram.get("sx") == 4 * p["m"],
                    "local quantization split or SRAM bounds")
        if spec.stage != 1:
            require(sram.get("raw_tg") == 2 * p["m"] * 64, "projection SRAM bounds")
            if p.get("has_residual"):
                dtype = p.get("residual_dtype", "float32")
                residual = buffers.get("residual")
                require(dtype in ("float32", "bfloat16") and residual and residual.dtype == dtype,
                        "projection residual dtype mismatch")
    elif kind == "post_qkv_prep":
        require(x == p["m"] * (p["h"] + 2*p["kv"]) and y == z == 1, "per-head ownership")
    elif kind == "router_bitonic_lpt_schedule":
        routes = p["m"] * p["top_k"]
        require(x == y == z == 1 and sched.simdgroups >= p["m"] and
                routes <= 64 <= spec.threads, "route and validity flag ownership")
        require(buffers["work_idx"].count == 64 and
                all(sram.get(key) == 64 * 4 for key in ("route_exchange", "ordered", "work_exchange")),
                "bitonic exchange bounds")
    elif kind in ("flash_decoding_producer", "flash_decoding_merge") and "extent" in p:
        m, splits = p["m"], p["splits"]
        max_m = 16 if p.get("allow_wide") is True else 8
        require(type(m) is int and 1 <= m <= max_m and type(splits) is int and splits >= 2,
                "attention split or row count")
        for name, width in (("part_o", 128), ("part_ml", 2)):
            partial = buffers.get(name)
            require(partial and partial.shape == (m, 24, splits, width) and partial.dtype == "float32",
                    "attention partial bounds")
        if kind == "flash_decoding_producer":
            require((x, y, z) == (splits, 8, (m + 3) // 4) and sched.simdgroups == 4,
                    "attention split ownership")
            require(sum(sram.values()) <= 16384 and
                    sram == {"qbuf": 4096, "kvbuf": 8192, "prob": 1024, "scores": 2048, "carry": 64},
                    "attention SRAM bounds")
        elif p.get("local_quant"):
            require((x, y, z) == (m, 8, 1) and sched.simdgroups == 3 and p["quantize_o"] is True,
                    "local attention merge ownership")
            require({t.name: (t.dtype, t.shape) for t in spec.outputs} ==
                    {"rot": ("float32", (m, 3072)), "peaks": ("uint32", (m, 8))}
                    and sram == {"parts": 12}, "local attention merge output or SRAM bounds")
        else:
            require((x, y, z) == (m, 1, 1) and sched.simdgroups == 8, "attention merge ownership")
            require(type(p["quantize_o"]) is bool, "invalid attention quantization")
            outputs = ({"dst": ("int8", (1, m, 3072)), "scales": ("float32", (1, m))}
                       if p["quantize_o"] else {"out": ("bfloat16", (1, m, 3072))})
            require({t.name: (t.dtype, t.shape) for t in spec.outputs} == outputs
                    and sram == ({"parts": 32} if p["quantize_o"] else {}),
                    "attention merge output or SRAM bounds")
    elif kind == "flash_decoding_producer":
        require(y == z == 1 and x == p["splits"] * 8 * p["row_blocks"] and
                p["row_blocks"] * p["rows_per_block"] == p["m"] * 3,
                "attention split ownership")
        require(buffers["part_o"].count == x * p["rows_per_block"] * 128,
                "attention numerator bounds")
    elif kind == "flash_decoding_merge":
        require(y == z == 1 and x == p["m"] == buffers["scales"].count and
                sched.simdgroups * p["heads_per_simd"] == 24, "attention row scale ownership")
    elif kind == "moe_nvfp4_swiglu_lpt":
        ranks = p["m"] * p["top_k"]
        require(x*y*8 == ranks*p["f"] and y in (1, ranks) and z == 1, "expert work permutation coverage")
    elif kind == "moe_nvfp4_down_conv_res_m8":
        c, m = sched.channels_per_tg, p["m"]
        cover(p["d"], x, c)
        require(y == z == 1 and c*m <= spec.threads, "reduction channel ownership")
        require(c in (4, 8) and sram == {"values": 2*m*8*c, "reduced": 4*m*c}
                and sum(sram.values()) <= 160*c, "fused down SRAM payload")
    if spec.ltw:
        stride = 64*spec.ltw.counter_slots if kind in ("proj6_nax", "proj6_post_qkv_n64") else p["n"]
        require(buffers.get("scratch") and buffers["scratch"].shape == (z, p["m"], stride),
                "LTW partial stride or split bounds")
        require(y == 1 and z == sched.split_k, "LTW grid coverage")


def verify_typed_kernel(kernel: TypedKernel, *, build_typed_kernel, profile=None) -> CheckedPlan:
    """Only closed, fully specialized programs can cross the lowering boundary."""
    return _verify(kernel, build_typed_kernel, profile, CanonicalTarget)


def verify_draft_kernel(kernel: TypedKernel, *, build_typed_kernel, profile=None) -> CheckedPlan:
    """Draft recipes must independently reconstruct an exact draft contract."""
    return _verify(kernel, build_typed_kernel, profile, DraftKLNeutral)


def _verify(kernel, build_typed_kernel, profile, contract_type):
    require(type(kernel) is TypedKernel, "expected TypedKernel")
    spec, sched = kernel.spec, kernel.schedule
    _abi(spec, sched, profile=profile)
    _, vgprs, limit = _limits(profile)
    _archetype(spec.archetype, sched, tuple(t.name for t in spec.outputs))
    require(type(kernel.contract) is contract_type, "target contract cannot be weakened")
    kernel.contract.validate()
    require(type(kernel.grid) is tuple and len(kernel.grid) == 3 and
            all(type(n) is int and 0 < n < 2**32 for n in kernel.grid), "invalid grid")
    require(type(kernel.buffers) is tuple, "mutable buffers")
    buffers, sram, outputs, scratch = {}, {}, [], []
    bindings = spec.injected_shape_stride_meta
    for b in kernel.buffers:
        require(type(b) is BufferDecl and type(b.shape) is tuple and b.shape and
                all(type(n) is int and n > 0 for n in b.shape) and b.count <= 2**32, "invalid buffer bounds")
        require(type(b.space) is MemSpace and b.space is not MemSpace.TMEM,
                "TMEM cannot be an ordinary buffer")
        require(b.dtype not in SCALE_ONLY_DTYPES, "scale-only dtype in ordinary buffer")
        require(b.name not in buffers, "overlapping writable buffer or duplicate binding")
        buffers[b.name] = b
        if b.space is MemSpace.THREADGROUP:
            sram[b.name] = b.nbytes
        elif b.space is not MemSpace.REGISTER:
            bindings += 1
            if b.access is AccessMode.WRITE:
                outputs.append(TensorSpec(b.name, b.dtype, b.shape, space="device"))
                if b.space is MemSpace.COHERENT_DEVICE:
                    scratch.append(b)
    require(bindings <= 31, "Metal buffer limit")
    require(sum(sram.values()) <= limit, "SRAM exceeds allocation limit")
    _ownership(kernel, buffers, sram)
    peak, _ = _allocate(tuple(SRAMTile(name, size, 0, 0) for name, size in sram.items()), limit=limit)
    require(type(kernel.est_vgprs) is int and 0 < kernel.est_vgprs <= vgprs, "VGPR budget")
    apple9 = profile is not None and schedule_arch(profile) == "apple9"
    if apple9:
        require(sched.matmul_engine in ("auto", "simdgroup"), "Apple9 requires SIMD-group matrices")
    if apple9 or sched.matmul_engine == "simdgroup":
        require(max(spec.est_vgprs, kernel.est_vgprs) <= 80, "SIMD-group VGPR budget")
    if profile is not None:
        require(peak <= profile.shared_bytes and kernel.est_vgprs <= profile.max_vgprs,
                "target SRAM or register limit")
        require(bindings <= profile.max_bindings and spec.threads <= profile.max_threads,
                "target binding or threadgroup limit")
    _prove_body(kernel, buffers, sram)
    # A bounded access alone cannot establish that the selected intrinsic uses
    # the correct view, predicate, rounding boundary or schedule. Close those
    # degrees of freedom against the factory's typed signature, never shader text.
    expected = build_typed_kernel(spec, sched)
    rounding = tuple(_rounding(kernel.body))
    require(rounding == tuple(_rounding(expected.body)), "BF16 rounding fence missing or misplaced")
    require(kernel == expected, "noncanonical specialization, access, ownership or synchronization")
    grid = (kernel.grid[0]*spec.threads, *kernel.grid[1:])
    require(grid[0] < 2**32, "grid exceeds 32-bit bounds")
    return CheckedPlan(kernel, grid, (spec.threads, 1, 1), spec.inputs, tuple(outputs),
                       MappingProxyType(sram), tuple(scratch), StructuralCertificate(kernel.contract, rounding))
