"""CPU-only checks of the capability contract and geometry adapter."""
import ast
from dataclasses import replace
import inspect
import sys

import pytest

from selkie.lower import batch_regime_solver as regimes, hw_solver, kink_detector
from selkie.lower.batch_regime_solver import (
    BatchRegimeSolver, MissingRegimeError, RegimeQuery, apple10_m5u_caps, gfx942_caps,
    resolve_backend_caps, sm103a_mig_caps, sm89_caps, solve_batch_curve, weight_bytes_per_element,
)
from selkie.lower.launch_geometry import validate_launch_geometry
from selkie.lower.w71c_binding import (
    W71BindingConfig, bind_dense_q4_launch, bind_flash_decode_launch, bind_moe_grouped_launch,
)
from selkie.representation_contracts import (
    CachePolicy, Q4_ALL_TILES, Q4_TILES, Q4_VEC_TILES, canonical_q4_launch,
)

BATCHES = (1, 2, 4, 8, 16, 32, 64)


@pytest.mark.parametrize("module", [regimes, kink_detector])
def test_imports(module):
    source = inspect.getsource(module)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] in sys.stdlib_module_names for a in node.names)
        if isinstance(node, ast.ImportFrom):
            if node.level:
                assert (node.level, node.module) in {
                    (1, "io_floor"), (1, "kink_detector"), (2, "representation_contracts")}
            else:
                assert node.module.split(".")[0] in sys.stdlib_module_names
    if module is regimes:
        assert "model_type" not in source
        assert "batch ==" not in source


def dense(batch, k=12288):
    return RegimeQuery("dense_proj", batch, (4096,), k, "q4_g64")


def moe(batch):
    return RegimeQuery("moe_proj", batch, (768, 768), 2048, "awq_u4", num_experts=128, top_k=8)


def decode(batch):
    return RegimeQuery("gqa_decode", batch, (), 0, "bf16", head_dim=128,
                       num_heads=32, num_kv_heads=8, seq_len=1024)


def test_preset_hardware_specs():
    assert (gfx942_caps().cores, gfx942_caps().hbm_gbs, gfx942_caps().n_cache_domains) == (304, 4525., 8)
    assert (sm103a_mig_caps().cores, sm103a_mig_caps().hbm_gbs) == (18, 917.)
    assert (sm89_caps().cores, sm89_caps().hbm_gbs) == (58, 300.)
    assert (apple10_m5u_caps().cores, apple10_m5u_caps().hbm_gbs, apple10_m5u_caps().n_cache_domains) == (80, 819., 2)


def test_capability_predicates_and_search():
    caps = gfx942_caps()
    q = dense(4)
    cap = replace(caps.kernels[0], requires_finite_proof=True, quants=("q4_g64",),
                  n_align=64, k_align=64, bm_choices=(4,), bn_choices=(8, 16),
                  bk_choices=(32, 64), split_k_choices=(1, 2, 3, 4, 5, 8))
    solver = BatchRegimeSolver(replace(caps, kernels=(cap,)))
    plans = list(solver.enumerate_plans(q))
    assert len(plans) == 2 * 2 * 5
    assert {p.runs[0].split_k for p in plans} == {1, 2, 3, 4, 8}
    assert all(p.runs[0].use_finite_math for p in plans)
    # P1 #4: split-K must satisfy BOTH per-split k_align/quant alignment AND bk divisibility.
    bad_split_cap = replace(cap, k_align=64, bk_choices=(32,), split_k_choices=(2,))
    with pytest.raises(MissingRegimeError):
        BatchRegimeSolver(replace(caps, kernels=(bad_split_cap,))).solve(dense(4, k=192))
    with pytest.raises(MissingRegimeError):
        solver.solve(q, finite_certified=False)
    for bad in [replace(q, quant="bf16"), replace(q, n_dims=(4095,)), replace(q, k=4095),
                replace(q, n_dims=(64,) * 4)]:
        with pytest.raises(MissingRegimeError):
            solver.solve(bad)
    for dims in ((4096, 4096), (4096, 1024, 1024)):
        fused = replace(q, n_dims=dims)
        assert solver.solve(fused)
        single = replace(cap, supports_dual=False, supports_qkv=False)
        with pytest.raises(MissingRegimeError):
            BatchRegimeSolver(replace(caps, kernels=(single,))).solve(fused)
    with pytest.raises(ValueError):
        replace(q, op="invalid")
    assert BatchRegimeSolver(replace(caps, max_workspace_bytes=0)).solve(q).runs[0].split_k == 1
    assert BatchRegimeSolver(replace(caps, kernels=caps.kernels[::-1])).solve(q) == BatchRegimeSolver(caps).solve(q)


def test_weight_bytes():
    names = "q4_g64 awq_u4 q4_k_m nvfp4 mxfp4 fp8 int8 w8a8 bf16 fp16 f16 fp32 f32"
    assert [weight_bytes_per_element(s) for s in names.split()] == [
        .5625, .52, .5625, .5625, .53125, 1., 1., 1., 2., 2., 2., 4., 4.]


def test_moe_crossover_and_heavy_volume():
    solver = BatchRegimeSolver(sm103a_mig_caps())
    hybrid_solver = BatchRegimeSolver(replace(sm103a_mig_caps(), allow_hybrid_cut=True))
    for b in (1, 4, 16, 64):
        p = solver.solve(moe(b))
        assert p.mode == ("direct_indexed_simt" if b < 16 else "grouped_mma")
        assert len(p.runs) == 1
        assert p.expected_unique_experts == pytest.approx(128 * (1 - (15 / 16)**b))
        assert p.expected_m_per_expert == pytest.approx(8 * b / p.expected_unique_experts)
        assert all(p.mode != "hybrid_cut" for p in solver.enumerate_plans(moe(b)))
    # Single-run backends default to allow_hybrid_cut=False even at large batch or small-E MoEs.
    assert all(p.mode != "hybrid_cut" for p in solver.enumerate_plans(moe(256)))
    assert solver.solve(moe(256)).mode == "grouped_mma"
    for arch in ("sm103a_mig", "sm89", "gfx942"):
        s = BatchRegimeSolver(arch)
        for experts, top_k, n_dim, k_dim in ((8, 2, 14336, 4096), (128, 8, 768, 2048)):
            q_moe = RegimeQuery("moe_proj", 64, (n_dim, n_dim), k_dim, "awq_u4",
                                num_experts=experts, top_k=top_k)
            p_moe = s.solve(q_moe)
            assert p_moe.mode == "grouped_mma" and len(p_moe.runs) == 1
            assert all(p.mode != "hybrid_cut" for p in s.enumerate_plans(q_moe))
    # Explicit allow_hybrid_cut=True unlocks 2-run heavy/light splitting.
    assert any(p.mode == "hybrid_cut" for p in hybrid_solver.enumerate_plans(moe(256)))
    for heavy in (15, 16):
        hist = (heavy,) + (1,) * (128 - heavy) + (0,) * (heavy - 1)
        q = replace(moe(16), expert_hist=hist)
        assert all(p.mode != "hybrid_cut" for p in solver.enumerate_plans(q))
        plans = tuple(hybrid_solver.enumerate_plans(q))
        assert all(p.expected_unique_experts == 129 - heavy for p in plans)
        hybrid = [p for p in plans if p.mode == "hybrid_cut"]
        assert bool(hybrid) == (heavy >= 16)
        for p in hybrid:
            assert p.cut == 16 and len(p.runs) == 2
            assert p.estimated_us > sum(r.estimated_us for r in p.runs)
    # hw_solver with allow_regime_search=True must select single-run grouped MMA without ValueError,
    # even if passed caps with allow_hybrid_cut=True.
    for arch, caps_fn in (("gfx942", gfx942_caps), ("sm103a_mig", sm103a_mig_caps)):
        q4_moe = canonical_q4_launch(m=512, n=768, k=2048, bindings_digest="c" * 64,
                                     expert_count=128, grouped=True)
        fb = bind_moe_grouped_launch("gate", q4_moe, batch=64, experts=128, top=8, d_model=2048,
                                     f_dim=768, cu_count=caps_fn().cores,
                                     config=W71BindingConfig(arch=arch, enabled=True)).geometry
        best = hw_solver.solve_launch_geometry_v1(
            "gate", q4_moe, cu_count=caps_fn().cores, fallback=fb,
            allow_regime_search=True, caps=replace(caps_fn(), allow_hybrid_cut=True))
        validate_launch_geometry(best)
        assert best.atom_kind in ("mfma_16x16x16", "mma")
    q = replace(moe(64), expert_hist=(64,) * 8 + (0,) * 120)
    plan = solver.solve(q)
    assert plan.expected_m_per_expert == 64 and plan.expected_unique_experts == 8
    assert plan.runs[0].grid[1] == 8 * (64 // plan.runs[0].bm)
    # P1 #6: reject impossible histograms (wrong total routes or per-expert count > batch),
    # and bound unobserved grouped MoE launch grid conservatively.
    with pytest.raises(ValueError, match="histogram"):
        replace(moe(16), expert_hist=(1,) + (0,) * 127)
    with pytest.raises(ValueError, match="histogram"):
        replace(moe(16), expert_hist=(17,) + (1,) * 111 + (0,) * 16)
    unobserved_b16 = solver.solve(moe(16))
    bm = unobserved_b16.runs[0].bm
    assert unobserved_b16.runs[0].grid[1] == min(128, 128 + 1 + 128 // bm)


@pytest.mark.parametrize("k", [4096, 12288])
def test_gfx942_vector_and_splits(k):
    q = dense(4, k)
    p = hw_solver.solve_contraction_plan(q, "gfx942")
    assert p == BatchRegimeSolver(gfx942_caps()).solve(q)
    r, = p.runs
    assert r.symbol == "q4_g64_gemv_m4_split"
    assert r.engine_family == "simt_vec" and r.bm == 4 and r.split_k in (2, 4)
    assert p.peak_workspace_bytes == r.workspace_bytes == 4 * 4 * 4096 * r.split_k
    assert r.grid == (4096 // r.bn, 1, r.split_k)


def test_attention_geometry_and_workspace():
    caps = gfx942_caps()
    solver = BatchRegimeSolver(caps)
    r, = solver.solve(decode(4)).runs
    assert r.bm == 4 and r.use_coop_reduce and r.split_kv > 1
    assert r.workspace_bytes == 4 * 4 * 32 * r.split_kv * 132
    assert {p.runs[0].split_kv for p in solver.enumerate_plans(decode(4))} == set(BATCHES)
    assert not solver.solve(decode(5)).runs[0].use_coop_reduce
    full = BatchRegimeSolver(replace(caps, max_workspace_bytes=0)).solve(decode(128)).runs[0]
    assert full.split_kv == 1 and full.domain_swizzle and not full.use_coop_reduce
    assert any(p.runs[0].split_kv == 7 for p in BatchRegimeSolver(sm89_caps()).enumerate_plans(decode(1)))


def test_metal_fused_projections_and_overflow():
    caps = apple10_m5u_caps()
    solver = BatchRegimeSolver(caps)
    for dims, k in [((4096, 1024, 1024), 5120), ((5120,), 4096), ((32768, 32768), 5120)]:
        r, = solver.solve(RegimeQuery("dense_proj", 4, dims, k, "q4_k_m")).runs
        assert r.engine_family == "simt_vec" and r.bm == 4
    down = RegimeQuery("dense_proj", 4, (5120,), 32768, "q4_k_m", overflow_sensitive=True)
    safe = {cap.symbol for cap in caps.kernels if cap.overflow_safe_fp16}
    chosen = solver.solve(down).runs[0]
    assert chosen.symbol == "hf_gemv_m4_f32" and chosen.symbol in safe
    assert chosen.engine_family == "simt_vec" and chosen.bm == 4
    assert all(p.runs[0].symbol in safe for p in solver.enumerate_plans(down))
    assert solver.solve(replace(down, overflow_sensitive=False)).runs[0].symbol == "hf_gemv_m4_h4"


@pytest.mark.parametrize("arch,query", [("gfx942", dense), ("gfx942", lambda b: dense(b, 4096)),
                                        ("apple10_m5u", dense), ("sm103a_mig", moe)])
def test_smooth_curves(arch, query):
    queries = {b: query(b) for b in reversed(BATCHES)}
    curve = solve_batch_curve(queries, arch, strict=True)
    assert curve == solve_batch_curve(queries.values(), resolve_backend_caps(arch))
    assert curve.smooth and all(f.score < 1. for f in curve.kink_report.findings)
    assert tuple(p.batch for p in curve.points) == BATCHES
    for (b, plan), pt in zip(curve.plans_by_batch, curve.points):
        assert pt.latency_ms == plan.estimated_us / 1000
        assert plan == BatchRegimeSolver(arch).solve(queries[b])


def test_missing_regime_does_not_slow_neighbors():
    caps = gfx942_caps()
    base = replace(caps, kernels=(caps.kernels[0],))
    crippled = replace(caps, kernels=(replace(caps.kernels[0], bm_choices=(1, 2, 8)),))
    queries = [dense(b) for b in (1, 2, 4, 8)]
    curve = solve_batch_curve(queries, crippled)
    assert not curve.smooth and curve.kink_report.flagged_batches == (4,)
    with pytest.raises(MissingRegimeError, match="batch=4"):
        solve_batch_curve(queries, crippled, strict=True)
    for b, p in curve.plans_by_batch:
        if b != 4:
            assert p == BatchRegimeSolver(base).solve(dense(b))


def test_observed_curve_and_schedule_budget():
    caps = sm103a_mig_caps()
    queries = [replace(moe(b), expert_hist=(b,) * 8 + (0,) * 120) for b in (4, 16)]
    roof = kink_detector.RooflineParams(917, 240, num_experts=128, top_k=8,
                                       routing_mode="static_balanced", expert_ffn_bytes=1e6)
    curve = solve_batch_curve(queries, caps, roof)
    for pt, finding in zip(curve.points, curve.kink_report.findings):
        assert pt.observed_active_experts == 8
        assert pt.roof_latency_ms is None
        assert finding.tau == pytest.approx(pt.latency_ms / (8 / 917))
    # P1 #7: varying observed active experts (32 -> 8 -> 64) with roofline=None must NOT
    # trigger a false-positive bandwidth kink because traffic_bytes is carried on ParetoPoint.
    hist4 = (1,) * 32 + (0,) * 96
    hist8 = (8,) * 8 + (0,) * 120
    hist16 = (2,) * 64 + (0,) * 64
    varied = [replace(moe(4), expert_hist=hist4),
              replace(moe(8), expert_hist=hist8),
              replace(moe(16), expert_hist=hist16)]
    varied_curve = solve_batch_curve(varied, caps)
    assert all(pt.traffic_bytes and pt.traffic_bytes > 0 for pt in varied_curve.points)
    assert all(f.reason != "v_notch" for f in varied_curve.kink_report.findings)
    solver = BatchRegimeSolver(replace(caps, max_workspace_bytes=0))
    assert {p.mode for p in solver.enumerate_plans(queries[-1])} == {"direct_indexed_simt"}


def launch(m=4, n=4096, k=12288, **kw):
    return canonical_q4_launch(m=m, n=n, k=k, bindings_digest="a" * 64, **kw)


def test_prebound_mfma_search_budget(monkeypatch):
    from selkie.lower import w71a_solver

    budgets = []
    solve = w71a_solver.solve_launch_geometry

    def record(query, *args):
        budgets.append(query.max_split_k)
        assert query.link_q4_launch and query.q4_launch is None
        return solve(query, *args)

    monkeypatch.setattr(w71a_solver, "solve_launch_geometry", record)
    for split, limit in ((1, None), (1, 4), (8, 2)):
        q = launch(split_k=split)
        geom = bind_dense_q4_launch("down", q, batch=4, cu_count=304,
                                    config=W71BindingConfig(enabled=False)).geometry
        result = hw_solver.solve_launch_geometry_v1("down", q, cu_count=304,
                                                    fallback=geom, max_split_k=limit)
        result.validate_q4_launch_match(q)
    assert budgets == [8, 4, 8]


def test_vector_contract_and_search():
    assert Q4_VEC_TILES == {m: (m, 8) for m in (1, 2, 4, 8)}
    assert Q4_ALL_TILES == Q4_TILES | Q4_VEC_TILES and len(Q4_TILES) == 6
    split = launch(tile_hint=4, split_k=4)
    assert (split.bm, split.bn, split.bk) == (4, 8, 64)
    assert split.kernel_key == "q4_g64_gemv_m4_split" and split.workspace_bytes == 4 * 4 * 4096 * 4
    # P1 #2: vector Q4 contracts reject nonexistent specializations (m != bm, split != 2/4, n > 4096).
    for bad in (dict(tile_hint=4, split_k=4, weight_layout="packed"),
                dict(tile_hint=4, split_k=8),
                dict(tile_hint=4, split_k=2, n=8192),
                dict(tile_hint=1, split_k=2),
                dict(m=3, tile_hint=4)):
        with pytest.raises(ValueError):
            launch(**bad)
    for q in (launch(tile_hint=4), launch()):
        fallback = bind_dense_q4_launch("down", q, batch=4, cu_count=304).geometry
        solve = hw_solver.solve_launch_geometry_v1
        best = solve("down", q, cu_count=304, fallback=fallback, allow_regime_search=True)
        validate_launch_geometry(best)
        assert best.split_k > fallback.split_k == 1 and best.bm == 4 and best.atom_kind == "gemv"
        assert best.q4_launch_key is None
        assert solve("down", q, cu_count=304, fallback=fallback,
                     allow_regime_search=True, max_split_k=2).split_k == 2
        bound = solve("down", q, cu_count=304, fallback=fallback)
        bound.validate_q4_launch_match(q)
        assert bound.provenance_digest != fallback.provenance_digest


@pytest.mark.parametrize("arch", ["gfx942", "sm103a_mig", "sm89", "apple10_m5u"])
@pytest.mark.parametrize("ending", ["bf16", "dual", "qkv"])
def test_price_bound_vector_and_fused(arch, ending):
    q = replace(launch(tile_hint=4), kernel_key="q4_g64_gemv_" + ending)
    cfg = W71BindingConfig(arch=arch, enabled=False)
    args = dict(batch=4, cu_count=resolve_backend_caps(arch).cores)
    old = bind_dense_q4_launch("op", q, config=cfg, **args)
    bound = bind_dense_q4_launch("op", q, config=replace(cfg, enabled=True), **args)
    bound.geometry.validate_q4_launch_match(q)
    assert old.geometry.provenance_digest != bound.geometry.provenance_digest


def test_w71_binding_and_attention_search():
    cfg = W71BindingConfig(enabled=True, use_b1_b4_stream_nt=True)
    # P1 #1: B=1 uses explicit _stream symbol; B=4 keeps native symbol + STREAM_CS_NT load policy.
    bound_b1 = bind_dense_q4_launch("down", launch(m=1, tile_hint=1), batch=1, cu_count=304, config=cfg,
                                    capabilities={"q4_g64_gemv_bf16_stream"})
    assert bound_b1.dispatch_kernel == "q4_g64_gemv_bf16_stream"
    assert bound_b1.geometry.cache_policy == CachePolicy.STREAM_CS_NT
    bound_b4 = bind_dense_q4_launch("down", launch(tile_hint=4), batch=4, cu_count=304, config=cfg,
                                    capabilities={"q4_g64_gemv_bf16_stream"})
    assert bound_b4.dispatch_kernel == "q4_g64_gemv_bf16"
    assert bound_b4.geometry.cache_policy == CachePolicy.STREAM_CS_NT
    attention = bind_flash_decode_launch(
        "decode.attn", batch=4, heads=32, kv_heads=8, head_dim=128, prefix=1024, capacity=1024,
        experts=0, cu_count=304, default_splits=32, default_gqa_heads=4, config=cfg,
        capabilities={"gqa_decode_attn_w71b_bf16"})
    assert attention.reduce_kernel == "attn_reduce_coop"
    fallback = replace(attention.geometry, split_kv=1)
    best = hw_solver.solve_launch_geometry_v1("attn", None, cu_count=304, fallback=fallback,
                                              allow_regime_search=True)
    assert best.split_kv == BatchRegimeSolver("gfx942").solve(decode(4)).runs[0].split_kv > 1
    # P1 #5: grouped MoE at B=8 binds moe_group_build and truthfully reports gemv atom matching HIP.
    grouped = canonical_q4_launch(m=64, n=768, k=2048, bindings_digest="b" * 64,
                                  expert_count=128, grouped=True)
    region = bind_moe_grouped_launch("gate", grouped, batch=8, experts=128, top=8, d_model=2048,
                                     f_dim=768, cu_count=304, config=cfg,
                                     capabilities={"moe_group_build_warp_lds"})
    assert region.group_build_kernel == "moe_group_build_warp_lds"
    assert region.geometry.atom_kind == "gemv"
    region.geometry.validate_q4_launch_match(grouped)
