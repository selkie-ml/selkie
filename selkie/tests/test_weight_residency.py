"""CPU-only projection planning and fixed-session dispatch checks."""
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest

from selkie.weight_residency import (
    QuantizedResidencyPlanner as Planner, WeightResidencyRates, WeightUse, WorkDomain, direct_packed,
)


USE = WeightUse("gate", "test", "arch", "q4_g64", "affine", 512, 1024, 1024,
                "prefill", 1, "EXACT", 0, 1, 2 << 20)
PACKED = direct_packed("packed", codec="q4_g64", layout="affine", align_k=64, tile_m=16,
                       packed_bytes=1 << 19, metadata_bytes=1 << 16)
DENSE = replace(PACKED, mode="transient_expanded", tile_m=64, kernel_key="dense")
PANEL = replace(DENSE, mode="bounded_panel", panel_rows=128, kernel_key="panel")
RATES = WeightResidencyRates(direct_tflops=40, dense_tflops=160, calibrated=True)


@pytest.mark.parametrize("expanded", [DENSE, PANEL])
def test_sustained_crossover(expanded):
    modes = []
    for m in range(1, 513):
        use = replace(USE, m=m)
        options = (expanded, PACKED)
        assert Planner.select(use, options, replace(RATES, calibrated=False)).mode == "direct_packed"
        choice = Planner.select(use, options, RATES)
        modes.append(choice.mode)
        domain = choice.work_domain(use)
        assert domain.logical_elements == m * use.n
        assert domain.issued_elements == (m + choice.tile_m - 1) // choice.tile_m * choice.tile_m * use.n
        assert domain.reduction_extent == use.k and domain.exact_order
    first = modes.index(expanded.mode)
    assert 1 < first < 511
    assert modes == ["direct_packed"] * first + [expanded.mode] * (512 - first)
    assert Planner.select(USE, options, replace(RATES, direct_tflops=160)).mode == "direct_packed"


def test_order_provenance_geometry_and_traffic():
    for candidate in (replace(DENSE, exact_order=False), replace(DENSE, eligible=False),
                      replace(DENSE, codec="nvfp4"), replace(DENSE, layout="other"),
                      replace(DENSE, align_n=192), replace(DENSE, tile_m=0),
                      replace(PANEL, panel_rows=0), replace(DENSE, align_m=128)):
        assert Planner.select(USE, (candidate, PACKED), RATES).mode == "direct_packed"
    relaxed = replace(USE, order="bounded")
    assert not Planner.select(relaxed, (replace(DENSE, exact_order=False), PACKED), RATES).exact_order
    assert Planner.select(USE, (replace(PACKED, align_m=64), DENSE), RATES).mode == "direct_packed"
    with pytest.raises(ValueError, match="no legal"):
        Planner.select(replace(USE, k=1023), (PACKED, DENSE), RATES)
    choice = Planner.select(replace(USE, m=17), (PACKED,))
    assert choice.read_bytes == (1 << 19) + (1 << 16) + 17 * 2048 * 2
    assert choice.work_domain(replace(USE, m=17)) == WorkDomain(
        17*1024, 32*1024, 32*1024, 0, 0, 1024, True)
    assert choice.workspace_bytes == choice.persistent_bytes == choice.write_bytes == 0
    local = Planner.select(USE, (replace(PACKED, mode="tile_local"),))
    assert local.workspace_bytes == 0
    with pytest.raises(FrozenInstanceError):
        choice.reason = "changed"
    with pytest.raises(ValueError):
        replace(USE, last_use=-1)
    with pytest.raises(ValueError):
        replace(RATES, read_gbs=0)


def test_inventory_intervals_and_budget():
    def inventory(*uses, budget=None):
        return Planner.inventory(uses, budget_bytes=budget, candidate_fn=lambda _: (DENSE, PANEL, PACKED),
                                 rates=RATES)

    other = replace(USE, weight_id="up", first_use=2, last_use=2)
    size = USE.workspace_limit
    sequential = inventory(USE, other)
    assert sequential.workspace_bytes == size and sequential.dequant_count == 2
    assert sequential.persistent_bytes == 0
    assert sequential.for_weight("gate").write_bytes == size
    assert dict(sequential.work_domains)["up"].expanded_bytes == size
    with pytest.raises(KeyError):
        sequential.for_weight("unknown")
    overlap = replace(other, first_use=1)
    assert inventory(USE, overlap).workspace_bytes == 2 * size
    limited = inventory(USE, overlap, budget=size + size//8)
    assert limited.workspace_bytes == size + size//8 and limited.dequant_count == 9
    assert {r.mode for _, r in limited.realizations} == {"transient_expanded", "bounded_panel"}
    assert inventory(USE, overlap, budget=0).dequant_count == 0
    assert inventory(replace(USE, workspace_limit=size//8)).for_weight("gate").mode == "bounded_panel"
    with pytest.raises(ValueError, match="budget"):
        Planner.inventory([USE, overlap], budget_bytes=size, candidate_fn=lambda _: (DENSE,))
    with pytest.raises(ValueError, match="unique"):
        inventory(USE, USE)


def test_persistent_amortization_and_reuse():
    persistent = replace(DENSE, mode="persistent_expanded")
    use = replace(USE, reuse_count=8)
    plan = Planner.inventory([use], candidate_fn=lambda _: (PACKED, persistent), rates=RATES,
                             budget_bytes=0)
    assert plan.workspace_bytes == 0 and plan.persistent_bytes == 2 << 20
    assert plan.dequant_count == 1
    assert plan.work_domains[0][1].reused_bytes == 7 * plan.persistent_bytes
    assert plan.for_weight("gate").estimated_us < Planner.select(USE, (persistent,), RATES).estimated_us


def test_panel_tail_and_unpack_costs():
    use = replace(USE, n=1025)
    plan = Planner.inventory([use], candidate_fn=lambda _: (PANEL,), rates=RATES)
    assert plan.dequant_count == 9
    assert plan.workspace_bytes == 128 * use.k * 2
    assert plan.for_weight("gate").write_bytes == use.n * use.k * 2
    slow = replace(RATES, unpack_gbs=1)
    assert Planner.select(USE, (PACKED,), slow).estimated_us > Planner.select(USE, (PACKED,), RATES).estimated_us


def _llama_session(m, *, variant=2, batch=1, head_bf16=False):
    from selkie.backends.rocm_hip import real_model as real

    c = real.MODELS["Llama-3-8B"]
    calls, sizes = [], {}

    def alloc(size):
        ptr = (len(sizes) + 1) << 36
        sizes[ptr] = size
        return ptr

    def matrix(n, k):
        return real.Matrix(128, 256, n, k)

    kv = c.kv * c.hd
    layers = [dict(pre=16, post=16, qw=None, kw=None, q=matrix(c.d, c.d),
                   k=matrix(kv, c.d), v=matrix(kv, c.d), o=matrix(c.d, c.d),
                   gate=matrix(c.f, c.d), up=matrix(c.f, c.d), down=matrix(c.d, c.f))
              for _ in range(c.layers)]
    head = real.Matrix(128, None if head_bf16 else 256, c.vocab, c.d)
    weights = SimpleNamespace(shape=c, variant=variant, q4=True, embed=16, norm=16,
                              layers=layers, head=head)
    driver = SimpleNamespace(launch=lambda *args: calls.append(args))
    return real.Session(driver, alloc, weights, batch, m), calls, sizes


@pytest.mark.parametrize("m", [255, 256, 257])
def test_llama_prefill_no_expansion_cliff(m):
    session, calls, sizes = _llama_session(m)
    session.forward(True)
    names = [op for op, *_ in calls]
    plan = session.residency_plan
    assert {choice.mode for _, choice in plan.realizations} == {"direct_packed"}
    assert names.count("q4_g64_mfma_gemm") == 224
    assert names.count("dequantize_q4_g64_to_bf16") == plan.dequant_count == 0
    assert names[-2] == "q4_g64_gemv_bf16" and calls[-2][2][0] == 1
    assert len(calls) == 388
    assert session.expanded is None and plan.workspace_bytes == 0
    assert sizes.get(session.expanded, 0) <= 117_440_512
    assert 1_050_673_152 - plan.workspace_bytes >= 890 << 20
    with pytest.raises(ValueError, match="absent"):
        session.linear(16, session.w.layers[0]["q"], 32, m + 1, prefill=True)


@pytest.mark.parametrize("batch,head_bf16", [(1, False), (64, False), (64, True)])
def test_fallback_allocates_only_staged_matrices(batch, head_bf16):
    session, calls, sizes = _llama_session(65, variant=1, batch=batch, head_bf16=head_bf16)
    c = session.w.shape
    expand_head = batch >= 64 and not head_bf16
    size = 2 * c.d * (c.vocab if expand_head else c.f)
    assert session.residency_plan.workspace_bytes == sizes[session.expanded] == size
    session.forward(True)
    dequants = [(p, d) for op, p, d, *_ in calls if op == "dequantize_q4_g64_to_bf16"]
    assert len(dequants) == 224 + int(expand_head)
    assert all(p[-1] == session.expanded and 2*n*k <= size for p, (n, k) in dequants)
    calls.clear()
    session.expanded_bytes = 2 * c.d * c.f - 1
    gate = session.w.layers[0]["gate"]
    with pytest.raises(ValueError, match="undersized"):
        session.linear(16, gate, 32, batch * 65, prefill=True)
    session.expanded_bytes, session.expanded = size, None
    with pytest.raises(ValueError, match="missing"):
        session.linear(16, gate, 32, batch * 65, prefill=True)
    assert not calls


def test_gfx942_m_and_n_tails_but_whole_k_groups():
    from selkie.backends.rocm_hip import real_model as real

    original, calls, _ = _llama_session(65)
    w = original.w
    w.layers = w.layers[:1]
    q = w.layers[0]["q"] = real.Matrix(128, 256, 127, 192)
    session = real.Session(original.driver, lambda _: 256, w, 1, 65)
    session.linear(16, q, 32, 65, prefill=True)
    assert calls[-1][0] == "q4_g64_mfma_gemm" and calls[-1][2][:3] == [65, 127, 192]
    w.layers[0]["q"] = replace(q, k=193)
    with pytest.raises(ValueError, match="no legal residency"):
        real.Session(original.driver, lambda _: 256, w, 1, 65)


def test_backend_direct_contracts():
    from selkie.backends.cuda_cute import decode_helpers, stage_open
    from selkie.backends.metal4 import projection

    assert "selkie/weight_residency.py" in stage_open.manifest()
    source, name = decode_helpers.projection(4, 128, 128, "q4_g64")
    assert name == "selkie_q4_g64_linear_mr<4>" and name in source
    cuda = decode_helpers.projection_residency(128, 128, "q4_g64", name)
    desc = projection.PhysicalWeightDesc("w", "q4_g64", "float16", "row",
                                         ("code", "scale", "bias"), shape=(128, 128))
    metal = projection.projection_residency(desc)
    for candidate in (cuda, metal):
        assert candidate.mode == "direct_packed" and candidate.exact_order
        assert candidate.packed_bytes == 8192 and candidate.metadata_bytes == 1024
    ctx = SimpleNamespace(weights={"w": desc}, weight_args=lambda _: desc.slot_names)
    args, load = projection._weight_read(ctx, "w", "a", "i")
    assert args == [("a", "uint", "code"), ("aS", "half", "scale"), ("aB", "half", "bias")]
    assert "aS[ulong(i)/64u]" in load and "aB[ulong(i)/64u]" in load
