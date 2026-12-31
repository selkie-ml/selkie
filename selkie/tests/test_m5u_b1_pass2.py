"""Offline checks for the real small-tree MSL library, DAG and arithmetic."""
from collections import Counter
from dataclasses import replace
from inspect import signature
import re

import numpy as np
import pytest

from selkie.backends.metal4 import inkling_ms_spec_plan as spec
from selkie.backends.metal4.inkling_ms_spec_unified_gqa import unified_gqa_launch_specs
from selkie.lower.dag_scheduler import verify_dag_schedule
from selkie.lower.execution_plan import AccessMode, BarrierKind, GridPolicy
from selkie.numeric import swar_e4m3fn_unpack
from selkie.tests.test_w32_stage4_integration import check_library, launches


SMALL = (1, 2, 4, 8)
CFG = spec.InklingMSConfig()
ROUTER = "ms_b1_router_gemv_top8_t8"
MIX = "ms_b1_mix_up_norm_t256"
PROJ = "ms_b1_proj6_gemv_post_qkv"
DOWN = "ms_b1_nvfp4_down_conv_m1_w16"


def build(**opts):
    return spec.build_inkling_ms_spec_plans(
        CFG, max_ctx=4608, shared_prefix_cap=4096, nax_attn=True, **opts)


def tape(plans, m):
    return plans[f"spec_r{m}_shared"][0]


@pytest.fixture(scope="module")
def base():
    return build(use_b1_pass2=False)


@pytest.fixture(scope="module")
def candidate():
    return build()


@pytest.fixture(scope="module")
def serial():
    return build(b1_dag_sched=False)


@pytest.mark.parametrize("m", SMALL)
def test_schedule(base, serial, candidate, m):
    def counts(plan):
        barriers = Counter(e.pre_barrier for e in plan.epochs)
        assert barriers[BarrierKind.NONE] == 1
        assert barriers[BarrierKind.DEVICE_RAW] == len(plan.epochs)-1
        return len(plan.epochs), barriers[BarrierKind.DEVICE_RAW]

    plan = tape(candidate, m)
    assert counts(tape(base, m)) == ((774, 773) if m == 1 else (822, 821))
    assert counts(plan) == {1: (586, 585), 2: (726, 725), 4: (726, 725), 8: (774, 773)}[m]
    original = launches(tape(serial, m))
    assert all(b.spans for op in original for b in op.bindings)
    result = verify_dag_schedule(original, plan.epochs, plan.slots, kernels=plan.kernels,
                                 rcb_slot=plan.rcb_slot)
    assert result["multiset_equal"] and all(result["edges_checked"][k] for k in ("RAW", "WAR", "WAW"))
    assert result["hazard_violations"] == result["concurrent_conflicts"] == 0
    # A negative control exercises the independently reconstructed read edges.
    unsafe = list(plan.epochs)
    router = ROUTER if m <= 4 else "ms_glue_router_top8_t8"
    i = next(j for j, e in enumerate(unsafe) if e.ops[0].kernel_id == router)
    unsafe[i+1] = replace(unsafe[i+1], pre_barrier=BarrierKind.NONE, barrier_slots=())
    with pytest.raises(ValueError, match="barrier"):
        verify_dag_schedule(original, unsafe, plan.slots, rcb_slot=plan.rcb_slot)


def test_unchanged_tapes(base, candidate):
    # No wide geometry may leak into a disabled pass or the MXFP8 NAX tape.
    for m in SMALL:
        gate = [o for o in launches(tape(base, m)) if o.kernel_id == "w32_nvfp4_gate_t64_col8"]
        assert len(gate) == 44 and all(o.grid == (288, 8*m, 1) and o.threads[0] == 64 for o in gate)
    for m in (16, 32, 64, 128):
        assert tape(base, m).epochs == tape(candidate, m).epochs
    assert "ms_b1_" not in check_library(base)
    assert "ms_b1_" in check_library(candidate)
    prefill = build(max_batch=1, chunk_prefill=True, include_commit_buf=True)
    assert "spec_r1_shared" not in prefill
    assert "ms_b1_" not in tape(prefill, 128).kernels[0].msl_source


def test_scratch_and_abi(candidate, base):
    p = tape(candidate, 1)
    source = p.kernels[0].msl_source
    end = int(re.search(r"sizeof\(Arena\)==(\d+)", source)[1])
    views = set()
    for m in SMALL:
        plan = tape(candidate, m)
        assert plan.slots[6].wipe_on_exit and 6 in plan.wipe_slots
        for op in launches(plan):
            assert min(op.grid) >= 1 and op.tg_mem_bytes <= 16384
            for b in op.bindings:
                bound = b.nbytes or plan.slots[b.slot_id].nbytes-b.byte_offset
                assert all(0 <= s.lo < s.hi <= bound for s in b.spans)
                if b.slot_id == 6 and b.byte_offset:
                    views.add((b.byte_offset, b.nbytes))
            assert op.kernel_id != MIX
            if op.kernel_id in (PROJ, ROUTER):
                payload, counter = op.bindings[-2:]
                assert op.grid_policy is GridPolicy.FIXED
                assert counter.slot_id == 6 and counter.nbytes == 160
                assert counter.byte_offset == tape(base, m).slots[6].nbytes
                assert {s.access for s in counter.spans} == {AccessMode.READ, AccessMode.WRITE}
                words = 40 if op.kernel_id == PROJ else 1
                assert all(s.lo == 0 and s.hi == 4*words for s in counter.spans)
                assert payload.slot_id == 6
                offset, size = (4352, 34400) if op.kernel_id == PROJ else (256, 4096)
                assert payload.byte_offset == counter.byte_offset + offset
                assert payload.nbytes == size
                assert {s.access for s in payload.spans} == {AccessMode.READ, AccessMode.WRITE}
                if op.kernel_id == ROUTER:
                    assert m <= 4 and op.grid == (64, m, 1) and op.threads[0] == 256
        for stage in unified_gqa_launch_specs(m):
            assert stage.tg_bytes <= 4608
    assert len(views) == 6
    for start, length in sorted(views):
        assert start % 128 == 0 and start >= end
        end = start + length
    assert end <= p.slots[6].nbytes == tape(base, 1).slots[6].nbytes + 38_784
    for phase in ("zero", "verify"):
        wipe = source.split("kernel void ms_wipe_slot_"+phase, 1)[1].split("kernel void", 1)[0]
        assert "auto p=buf6+0ul;" in wipe and f"j<{p.slots[6].nbytes//8}ul;" in wipe
    fence = source.split("inline bool b1_last_group", 1)[1].split("kernel void", 1)[0]
    assert "while" not in fence
    assert fence.index("memory_order_release") < fence.index("atomic_fetch_add_explicit") < fence.index(
        "memory_order_acquire") < fence.index("atomic_store_explicit(counter,0u,memory_order_relaxed)")
    assert fence.count("thread_scope_device") == 2
    assert source.count("device atomic_uint *tmp [[buffer(") == 3
    assert "64u*ctl.live" in source and "tile=g.z*groups.y+r" in source
    assert "b1_last_group(counter,D/8" in source
    assert "b1_last_group(tmp+h,h<H ? 18u : 16u" in source
    for name in ("coh_logits", "coh_proj", "coh_raw", "coh_sq"):
        assert "atomic_store_explicit("+name+"+" in source
        assert "atomic_load_explicit("+name+"+" in source
    post = source.split("inline void b1_post_qkv(", 1)[1].split("kernel void "+PROJ, 1)[0]
    assert post.count("b1_load_proj(coh_proj,") == 3
    assert "conv_tree(" not in post and "float(y[" not in post and "a.proj+QR" not in post
    assert all("]=bfloat(" in line for line in post.splitlines() if "y[" in line)
    for fn in (spec.build_inkling_ms_spec_plans, spec.InklingMSpecEngine):
        params = signature(fn).parameters
        assert params["b1_fuse_mix_norm"].default is False
        assert params["b1_nvfp4_variant"].default == "m1_w16"


@pytest.mark.parametrize("router,variant", [
    ("one_tg", "m1_tgx"), ("stock", "w32"), ("atomic_last_tg", "m1_dev"),
    ("atomic_last_tg", "m1_w16"), ("atomic_last_tg", "m1_w32")])
def test_variants(router, variant):
    plans = build(b1_router_mode=router, b1_nvfp4_variant=variant, b1_fuse_moe_conv=False,
                  include_commit_buf=True, export_lse=True, bma_head=True, moe_mode="map162")
    # Expands argument macros, verifies slot names, order and indices on all
    # tapes, checks overloads and rejects missing/duplicate entry points.
    src = check_library(plans)
    expected = {"stock": "ms_router_gemv", "one_tg": "ms_glue_router_gemv_top8_1tg",
                "atomic_last_tg": ROUTER}
    for m in SMALL:
        ops = launches(tape(plans, m))
        names = Counter(o.kernel_id for o in ops)
        mode = "stock" if router == "atomic_last_tg" and m == 8 else router
        assert names[expected[mode]] == 48 and not names[MIX]
        assert names["ms_glue_mix_up_sqpart"] == names["ms_glue_norm_from_sqpart_t1024"] == 48
        assert names["ms_glue_router_top8_t8"] == (48 if mode == "stock" else 0)
        assert names["ms_glue_read_pair_t1024"] == names["ms_b1_mix_down"] == 48
        assert not any(k.startswith("ms_b1_nvfp4_down_conv_") for k in names)
        if variant == "w32" or m == 8:
            assert names["w32_nvfp4_gate_t64_col8"] == names["w32_nvfp4_down_tight_t128"] == 44
        else:
            suffix = variant if m == 1 else f"m{m}_dev"
            for part in ("gate", "down"):
                assert names[f"w32_nvfp4_{part}_{suffix}"] == 44
        for op in ops:
            if op.kernel_id.startswith("w32_nvfp4_"):
                width = {"m1_w16": 16, "m1_w32": 32}.get(variant) if m == 1 else None
                if width:
                    assert op.grid == (2304//(128//width), 8, 1) and op.threads[0] == 128
                else:
                    assert op.grid == (288 if "gate" in op.kernel_id else 144, 8*m, 1)
    if variant == "m1_tgx":
        assert "threadgroup bfloat cache[D]" in src and "threadgroup bfloat cache[F]" in src
        assert 2*max(CFG.d_model, CFG.expert_dim) <= 4608


def test_ablations(base, candidate):
    names = Counter(o.kernel_id for o in launches(tape(candidate, 1)))
    assert names[DOWN] == 44 and names[PROJ] == names["ms_b1_oproj_gemv_conv"] == 48
    opts = dict(b1_fuse_mix_norm=False, b1_fuse_qkv=False, b1_fast_mix_down=False,
                b1_fuse_oproj=False, b1_router_mode="stock", b1_nvfp4_variant="w32")
    plans = build(**opts)
    for m in SMALL:
        def shape(plan):
            return [(o.kernel_id, o.grid, o.threads) for o in launches(plan)]
        assert shape(tape(plans, m)) == shape(tape(base, m))
        assert tape(plans, m).slots == tape(base, m).slots
    for key in ("b1_router_mode", "b1_nvfp4_variant", "b1_dag_sched", "use_b1_pass2"):
        with pytest.raises(ValueError):
            build(**{key: "invalid"})


@pytest.mark.parametrize("flag,extra", [
    ("b1_fuse_qkv", 48), ("b1_fuse_oproj", 48),
    ("b1_fuse_moe_conv", 44), ("b1_fast_mix_down", 0)])
def test_single_switch_compact_arena(flag, extra):
    plans = build(max_batch=1, max_rows=16, moe_mode="map162", attn_suffix_max=256, **{flag: False})
    one = tape(plans, 1)
    assert len(one.epochs) == 586 + extra
    assert sum(o.kernel_id == "ms_mix_down" for o in launches(one)) == (48 if flag == "b1_fast_mix_down" else 0)
    assert all(any(b.spans for b in o.bindings) for o in launches(one))
    assert any(o.kernel_id == "w32_combine_proj6_sk2" for o in launches(tape(plans, 2)))


def test_opt_in_atomic_mix_and_wide_down():
    plans = build(max_batch=1, b1_fuse_mix_norm=True, b1_nvfp4_variant="m1_w32")
    check_library(plans)
    for m in SMALL:
        plan = tape(plans, m)
        ops = launches(plan)
        mixed = [o for o in ops if o.kernel_id == MIX]
        assert len(mixed) == 48
        for op in mixed:
            data, counter = op.bindings[-2:]
            assert data.slot_id == counter.slot_id == 6
            assert data.byte_offset == counter.byte_offset + 38_784
            assert data.nbytes == 24 * (2304+288) * 4
            assert data.byte_offset + data.nbytes == plan.slots[6].nbytes
            assert op.grid[:2] == (288, m) and op.grid[2] in (1, 3)
            assert all(s.hi == 4*m*op.grid[2] for s in counter.spans)
            assert op.grid_policy is GridPolicy.FIXED
    for variant, width in (("m1_w16", 16), ("m1_w32", 32)):
        p = plans if width == 32 else build(max_batch=1, b1_nvfp4_variant=variant)
        ops = launches(tape(p, 1))
        down = [o for o in ops if o.kernel_id == "ms_b1_nvfp4_down_conv_"+variant]
        assert len(down) == 44
        assert all(o.grid == (2304//(64//width), 1, 1) and o.threads[0] == 512 for o in down)


def test_device_completion_order():
    # Shuffle whole groups, including inactive rows, and reuse the same
    # backing words across launches without intervening host initialization.
    rng = np.random.default_rng(92)
    counters = np.zeros(40, int)
    for m in SMALL:
        for live in range(1, m+1):
            for planes in (1, 3):
                for router in (True, False):
                    grid = (64, m, 1) if router else (288, m, planes)
                    x, row, plane = np.indices(grid).reshape(3, -1)
                    order = rng.permutation(x.size)
                    indices = plane*m+row if not router else row*0
                    limit = 64*live if router else 288
                    completed = set()
                    for k in order[row[order] < live]:
                        idx = indices[k]
                        assert idx not in completed
                        counters[idx] += 1
                        if counters[idx] == limit:
                            completed.add(idx)
                            counters[idx] = 0
                    assert len(completed) == (1 if router else planes*live)
                    assert not counters.any()


def test_projection_completion_and_ancestry():
    # A single counter covers both the 128 Q columns and 16 relative columns.
    groups = Counter()
    for base in range(0, 8600, 8):
        if base < 3072:
            groups[base//128] += 1
        elif base < 3456:
            groups[(base-3072)//16] += 1
        elif base >= 6552:
            groups[24+(base-6552)//128] += 1
    assert [groups[h] for h in range(40)] == [18]*24 + [16]*16
    # Permute all writer groups. A head must see exactly its own completed
    # raw BF16 words even with stale values in every other head.
    rng = np.random.default_rng(523)
    bits = rng.integers(0, 65536, 8600, dtype=np.uint16)
    payload = np.full(8600, 0xffffffff, dtype=np.uint32)
    for base in rng.permutation(np.arange(0, 8600, 8)):
        payload[base:base+8] = bits[base:base+8]
        if base < 3456:
            h = base//128 if base < 3072 else (base-3072)//16
            indices = np.r_[128*h:128*h+128, 3072+16*h:3072+16*h+16]
        elif base >= 6552:
            h = 24 + (base-6552)//128
            start = 6552 + (h-24)*128
            indices = np.arange(start, start+128)
        else:
            continue
        groups[h] -= 1
        if not groups[h]:
            np.testing.assert_array_equal(payload[indices], bits[indices])
    assert not any(groups.values())
    np.testing.assert_array_equal(payload, bits)
    rng = np.random.default_rng(72)
    partial = rng.integers(-100000, 100000, (2, 8, 8600))
    sx, sw = rng.random((3, 8)), rng.random(2048)
    for sliding in (True, False):
        planes = np.repeat([0, 0] if sliding else [1, 2], 1024)
        stock = partial.sum(0)[:, 6552:] * (sx[planes].T * sw)
        # An ancestor can have a higher row ID than its child.
        for parent in (5, 7, 0):
            recomputed = (partial[0, parent, 6552:] + partial[1, parent, 6552:]) * (sx[planes, parent]*sw)
            np.testing.assert_array_equal(recomputed, stock[parent])


@pytest.mark.parametrize("m", SMALL)
def test_router_ties_runs_and_row_coverage(m, candidate):
    src = tape(candidate, m).kernels[0].msl_source
    stock = src.split("inline void glue_top8", 1)[1].split("kernel void ms_glue_router_top8", 1)[0]
    fused = src.split("inline void b1_top8", 1)[1].split("static_assert(D==2304", 1)[0]
    assert fused.strip() == stock.replace("device const float *bias",
        "device atomic_uint *coh_logits,device const float *bias").replace(
        "a.logits[r*E+e]", "as_type<float>(atomic_load_explicit(coh_logits+r*E+e,memory_order_relaxed))").strip()
    rng = np.random.default_rng(78)
    logits = rng.integers(-3, 4, (m, 128))
    logits[0] = 0
    prob = 1/(1+np.exp(-logits))
    score = prob + np.repeat([0., .25], 64)
    expected = np.argsort(-score, kind="stable")[:, :8]
    for live in range(1, m+1):
        chosen = np.empty((live, 8), int)
        for warp in range(8):
            for row in range(warp, live, 8):
                ranks = score[row].reshape(4, 32).copy()
                for k in range(8):
                    ids = np.arange(32)+32*ranks.argmax(0)
                    winner = ids[ranks.max(0) == ranks.max()].min()
                    chosen[row, k] = winner
                    ranks.flat[winner] = -np.inf
        np.testing.assert_array_equal(chosen, expected[:live])
        counts = np.bincount(chosen.ravel(), minlength=128)
        experts = np.flatnonzero(counts)
        starts = counts.cumsum()[experts]-counts[experts]
        assert counts.max() <= live
        assert np.array_equal(np.repeat(experts, counts[experts]), np.sort(chosen.ravel()))
        if live == 1:
            np.testing.assert_array_equal(starts, np.arange(8))
        selected = np.take_along_axis(prob[:live], chosen, axis=1)
        weights = selected / (selected.sum(1, keepdims=True)+1e-20)*CFG.route_scale
        np.testing.assert_allclose(weights.sum(1), CFG.route_scale, atol=1e-12, rtol=0)


def test_mix_partial_order_and_pitches():
    rng = np.random.default_rng(98)
    x = rng.standard_normal((3, 8, 2304))
    partial = np.zeros((3, 8, 288))
    for col in range(8):
        partial += x[:, :, col::8]**2
    lanes = np.zeros((3, 8, 32))
    for j in range(0, 288, 32):
        lanes += partial[:, :, j:j+32]
    inv = 1/np.sqrt(lanes.sum(2)/2304+CFG.rms_norm_eps)
    gain = rng.standard_normal((3, 2304))
    for m in SMALL:
        for planes in (1, 3):
            for live in range(1, m+1):
                ids = {p*m+r for p in range(planes) for r in range(live)}
                assert len(ids) == planes*live and max(ids) < 24
        for p in range(3):
            reference = x[p, :m]*inv[p, :m, None]*gain[p]
            for threads in (256, 1024):
                result = np.empty_like(reference)
                for j in range(0, 2304, threads):
                    sl = slice(j, j+threads)
                    result[:, sl] = x[p, :m, sl]*inv[p, :m, None]*gain[p, sl]
                np.testing.assert_array_equal(result, reference)
                packs = np.arange(2304//4)
                np.testing.assert_array_equal((packs % threads) % 32, packs % 32)


@pytest.mark.parametrize("chunks,warps", [(18, 4), (36, 8)])
def test_parallel_dot_order(chunks, warps, candidate):
    rng = np.random.default_rng(222)
    terms = rng.normal(size=(chunks, 32))
    shared = np.full_like(terms, np.nan)
    for warp in rng.permutation(warps):
        shared[warp::warps] = terms[warp::warps]
    np.testing.assert_array_equal(sum(shared), sum(terms))
    ops = launches(tape(candidate, 1))
    for name in (ROUTER, "ms_b1_mix_down", "ms_b1_oproj_gemv_conv"):
        assert {o.threads for o in ops if o.kernel_id == name} == {(256, 1, 1)}
    # The two contiguous integer halves require no intermediate BF16 rounding.
    x, w = rng.integers(-128, 128, size=(2, 3072), dtype=np.int32)
    assert x @ w == sum(x[i:i+1536] @ w[i:i+1536] for i in (0, 1536))


@pytest.mark.parametrize("lanes", (16, 32))
@pytest.mark.parametrize("width", (1152, 2304))
def test_wide_nvfp4_order_and_column_ownership(lanes, width):
    gate = width == 2304
    # Track the actual dot16 block indices selected by the cross-lane shuffles.
    # Every source must be in the same SIMD group and logical weight row.
    blocks = width//16
    full = blocks//(2*lanes)*(2*lanes)
    for tid in range(32):
        origin, k = tid//lanes*lanes, tid%8
        stock = [list(range(j+2*k, j+2*k+2)) for j in range(0, blocks-15, 16)]
        if not gate:
            stock.append([blocks-8+k])
        got = []
        for base in range(0, full, 2*lanes):
            for stripe in range(0, lanes, 8):
                src = origin+stripe+k
                assert origin <= src < origin+lanes <= 32
                first = base+2*(src-origin)
                got.append([first, first+1])
        src = origin + (2*k if gate else k)
        assert src < origin + (16 if gate else 8)
        got.append([full+src-origin, full+(src^1)-origin] if gate else [full+src-origin])
        assert got == stock
    cols = 64//lanes
    owners = [(tid//64, (tid%64)//lanes) for tid in range(0, 512, lanes)]
    assert owners == [(run, c) for run in range(8) for c in range(cols)]
    assert 8*cols*2 <= 256


@pytest.mark.parametrize("width", (1152, 2304))
def test_nvfp4_stripes_and_fused_route_order(width):
    rng = np.random.default_rng(width)
    codes = rng.integers(0, 127, width//16, dtype=np.uint8)
    scales = swar_e4m3fn_unpack(codes).astype(np.float64)
    values = rng.standard_normal((4, width))
    nibble = rng.integers(0, 16, width)
    weights = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])[nibble & 7] * np.where(nibble < 8, 1, -1)
    blocks = (values * weights).reshape(4, -1, 16).sum(2)*scales
    for lane in range(8):
        stock = []
        for base in range(0, width, 256):
            stride = 1 if base+256 > width else 2
            stock.append(list(range(base//16+lane*stride, base//16+(lane+1)*stride)))
        new = [[base+2*lane, base+2*lane+1] for base in range(0, width//256*16, 16)]
        if width == 1152:
            new.append([64+lane])
        assert new == stock
        for length in (1, 2, 4):
            ref = sum(blocks[:length, pair].sum(1) for pair in stock)
            acc = np.zeros(length)
            for pair in new:
                acc += blocks[:length, pair[0]] + (blocks[:length, pair[1]] if len(pair)>1 else 0.)
            np.testing.assert_array_equal(acc, ref)
    projected = rng.normal(size=(8, 2304))
    inv, prob = rng.permutation(8), rng.random(8)
    ref = sum(projected[inv[i]]*prob[i] for i in range(8))
    # Two SIMD groups per run, with one output owner in each eight-lane subgroup.
    local = np.empty((288, 8, 8))
    for tid in range(0, 512, 8):
        run, col = divmod(tid//8, 8)
        local[:, run, col] = projected[run, col::8]
    got = sum(local[:, inv[i]]*prob[i] for i in range(8))
    np.testing.assert_array_equal(got.ravel(), ref)
