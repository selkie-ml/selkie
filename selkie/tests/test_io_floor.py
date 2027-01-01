"""CPU checks of analytical traffic, its comparison scope and offline capacities."""
from dataclasses import FrozenInstanceError, replace
from itertools import combinations, product
from math import ceil, isqrt

import pytest

from selkie import llama3_8b, resolve_profile
from selkie.contracts import VerificationError
from selkie.lower import physical_pricing
from selkie.lower.fusion_cost import load_fusion_cost_profile
from selkie.lower.io_floor import (
    ClassicalGemm, IOAccess, IOAccounting, QuantizedGemm, account_io, attention_io_floor,
    compute_io_floor, dram_cut_fast_memory_bytes, elementwise_chain_io_floor, expected_active_experts,
    hk_gemm_bytes, hk_gemm_heterogeneous_bytes, moe_io_floor, packed_weight_bytes,
    quantized_gemm_io_floor, remat_knapsack_io_floor,
)


def test_alias_union_and_versioned_arena_reuse():
    accesses = (
        IOAccess("arena", 0, 10, 17, "read"), IOAccess("arena", 0, 0, 10, "read"),
        IOAccess("arena", 0, 3, 12, "read"), IOAccess("arena", 0, 4, 6, "read"),
        IOAccess("arena", 0, 20, 24, "read"), IOAccess("arena", 0, 0, 17, "write"),
        IOAccess("arena", 1, 0, 10, "read"), IOAccess("other", 0, 0, 10, "read"),
        IOAccess("arena", 1, 10, 1024, "read", False), IOAccess("debug", 0, 0, 64, "write", False),
    )
    floor = compute_io_floor(accesses, fast_memory_bytes=100)
    assert floor.compulsory_read_bytes == 17 + 4 + 10 + 10
    assert floor.compulsory_write_bytes == 17
    assert floor.io_floor_bytes == floor.compulsory_bytes == 58
    assert floor.hk_bytes is None and floor.floor_model == "compulsory:v1"
    assert not floor.certified and floor.tier == "dram"
    with pytest.raises(FrozenInstanceError):
        floor.tier = "pin"


def test_graph_boundary_excludes_internal_edges():
    x = IOAccess("x", 0, 0, 128, "read")
    tmp = IOAccess("tmp", 0, 0, 64, "write")
    y = IOAccess("y", 0, 0, 128, "write")
    regions = ((x, tmp), (x, replace(tmp, mode="read"), y))
    local = sum(compute_io_floor(r, fast_memory_bytes=32).io_floor_bytes for r in regions)
    graph = tuple(replace(a, compulsory=a.owner != "tmp") for region in regions for a in region)
    whole = compute_io_floor(graph, fast_memory_bytes=32)
    assert local == whole.io_floor_bytes + 128 + 2 * 64
    assert whole.io_floor_bytes == 256


@pytest.mark.parametrize("edit", [
    dict(owner=""), dict(owner=2), dict(version=-1), dict(lo=-1), dict(hi=0),
    dict(mode="rw"), dict(compulsory=1), dict(lo=True), dict(version=1.0),
])
def test_invalid_access(edit):
    with pytest.raises(ValueError):
        replace(IOAccess("x", 0, 1, 2, "read"), **edit)


def test_classical_hk_exact_integer_rounding_and_monotonicity():
    for work in (1, 9, 10, 2**83 - 1, 2**83, 2**83 + 1):
        gemm = ClassicalGemm(work, 1, 1, 2)
        values = []
        for fast in (2, 3, 4, 8, 9, 18, 31, 32, 4096, 2**60):
            z = fast // 2
            root = isqrt(work**2 // z)
            rounded = root + (root**2 * z < work**2)
            value = hk_gemm_bytes(gemm, fast_memory_bytes=fast)
            assert value == 4 * max(0, rounded - 2 * z)
            values.append(value)
        assert values == sorted(values, reverse=True)
    for dims in ((0, 2, 3), (1, 0, 3), (1, 2, 0)):
        assert hk_gemm_bytes(ClassicalGemm(*dims, 2), fast_memory_bytes=0) == 0
    for invalid in (-1, 1.5, True):
        with pytest.raises(ValueError):
            ClassicalGemm(1, invalid, 1, 2)
    for fast in (-1, 0, 1):
        with pytest.raises(ValueError):
            hk_gemm_bytes(gemm, fast_memory_bytes=fast)


def test_gemm_floor_uses_max_and_distinct_endpoint_deductions():
    gemm = ClassicalGemm(10, 10, 10, 2)
    floor = compute_io_floor((IOAccess("x", 0, 0, 1, "read"),), fast_memory_bytes=8,
                             gemm=gemm, certified=True)
    assert floor.certified and floor.floor_model == "sound_lower_bound"
    assert floor.hk_bytes == floor.io_floor_bytes == 2000 - 32
    assert hk_gemm_heterogeneous_bytes(10, 10, 10, beta_a=2, beta_w=2, beta_o=2,
                                       fast_memory_bytes=8) == 2000 - 16
    assert hk_gemm_heterogeneous_bytes(2**80 + 1, 1, 1, beta_a=1, beta_w=1, beta_o=1,
                                       fast_memory_bytes=4) == 2**80 + 1 - 8


def test_quantized_partial_groups_and_affine_q4():
    assert packed_weight_bytes(3, 65, 4, group_size=64, scale_bits=16) == 98 + 3 * 2 * 2
    assert packed_weight_bytes(3, 1, 1, group_size=4, scale_bits=1) == 2
    assert packed_weight_bytes(1, 2**70 + 1, 4) == 2**69 + 1
    assert packed_weight_bytes(1, 64, 4, group_size=64, scale_bits=16) == 34
    # Selkie affine Q4 stores both the FP16 scale and the FP16 bias.
    m, n, k = 1024, 14336, 4096
    weights = packed_weight_bytes(n, k, 4, group_size=64, scale_bits=32)
    assert weights / (n * k) == 0.5625
    gemm = QuantizedGemm(m, n, k, 2, 2, 4, 64, 32)
    floor = quantized_gemm_io_floor(gemm, fast_memory_bytes=32768)
    assert floor.compulsory_read_bytes == m * k * 2 + weights
    assert floor.compulsory_write_bytes == m * n * 2
    assert floor.floor_model == "compulsory+hk_het:v1" and not floor.certified
    assert floor.io_floor_bytes == floor.hk_bytes == hk_gemm_heterogeneous_bytes(
        m, n, k, beta_a=2, beta_w=.5625, beta_o=2, fast_memory_bytes=32768)
    bf16 = hk_gemm_heterogeneous_bytes(m, n, k, beta_a=2, beta_w=2, beta_o=2, fast_memory_bytes=32768)
    assert bf16 / floor.hk_bytes == pytest.approx(1.89, abs=.005)
    empty = quantized_gemm_io_floor(replace(gemm, k=0), fast_memory_bytes=32, certified=True)
    assert empty.hk_bytes == 0 and empty.io_floor_bytes == m * n * 2
    assert empty.floor_model == "sound_lower_bound" and empty.certified


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), True])
def test_invalid_operand_sizes(bad):
    with pytest.raises(ValueError):
        QuantizedGemm(1, 1, 1, bad, 2, 4)
    with pytest.raises(ValueError):
        hk_gemm_heterogeneous_bytes(1, 1, 1, beta_a=2, beta_w=bad, beta_o=2, fast_memory_bytes=1)
    with pytest.raises(ValueError):
        packed_weight_bytes(1, 1, 4, group_size=bad)
    with pytest.raises(ValueError):
        packed_weight_bytes(1, 1, bad)


def test_mla_latent_and_expanded_kv_traffic():
    # Amortize 64 shared RoPE channels across 32 expanded heads.
    args = dict(batch=1, query_len=1, past_len=2047, n_q_heads=32, n_kv_heads=32,
                head_dim_k=128 + 64 // 32, head_dim_v=128, fast_memory_bytes=2**24, kv_commit=True)
    expanded = attention_io_floor(**args)
    latent = attention_io_floor(**args, cache="latent", d_latent=512, d_rope=64,
                                d_nope=128, w_uk_bytes=200, w_uv_bytes=300)
    expanded_kv = expanded.compulsory_read_bytes - 32 * 130 * 2
    latent_kv = latent.compulsory_read_bytes - 32 * 192 * 2 - 500
    assert expanded_kv == 33_816_576 and latent_kv == 2_359_296
    assert expanded_kv / latent_kv == pytest.approx(14.33333, abs=.00001)
    assert expanded.compulsory_write_bytes == 32 * 128 * 2 + expanded_kv // 2048
    assert latent.compulsory_write_bytes == 32 * 128 * 2 + latent_kv // 2048
    assert expanded.floor_model == "attention_expanded:v1"
    assert latent.floor_model == "attention_latent:v1"
    with pytest.raises(ValueError):
        attention_io_floor(**args, cache="latent")


def test_latent_materialization_uses_logical_query_width():
    args = dict(batch=1, query_len=8, past_len=2040, n_q_heads=32, n_kv_heads=32,
                head_dim_v=128, fast_memory_bytes=4096, cache="latent",
                d_latent=512, d_nope=128, d_rope=64)
    floor = attention_io_floor(head_dim_k=130, **args)
    assert floor == attention_io_floor(head_dim_k=192, **args)
    assert floor.hk_bytes == floor.io_floor_bytes == 16_906_289


@pytest.mark.parametrize("window,fast", [(1, 64), (1, 4096), (None, 64)])
def test_certified_attention_excludes_unproved_capacity(window, fast):
    floor = attention_io_floor(batch=1, query_len=2048, past_len=0, n_q_heads=1, n_kv_heads=1,
                               head_dim_k=128, head_dim_v=128, fast_memory_bytes=fast,
                               window_size=window, certified=True)
    assert floor.certified and floor.hk_bytes is None
    assert floor.io_floor_bytes == floor.compulsory_bytes == 2_097_152
    account_io(floor, fast_memory_bytes=fast, materialized_read_bytes=3 * 524288,
               materialized_write_bytes=524288)


@pytest.mark.parametrize("window,distinct", [(None, None), (100, None), (6, None), (2, None), (2, 9)])
def test_causal_pairs_sliding_union_and_capacity_minimum(window, distinct):
    args = dict(batch=2, query_len=8, past_len=3, n_q_heads=4, n_kv_heads=2,
                head_dim_k=32, head_dim_v=16, window_size=window, distinct_kv_len=distinct)
    pairs = 2 * 4 * sum(min(window or 11, 4 + t) for t in range(8))
    keys = distinct or min(11, (window or 11) + 7)
    values = []
    for fast in (1, 4, 64, 1024, 65536):
        floor = attention_io_floor(**args, fast_memory_bytes=fast)
        assert floor.compulsory_read_bytes == 64 * 32 * 2 + 2 * keys * 2 * 48 * 2
        assert floor.compulsory_write_bytes == 64 * 16 * 2
        flash = max(0, ceil(pairs * 96 * 96 / (2 * fast)) - 2 * fast)
        mat = 4 * pairs + sum(hk_gemm_heterogeneous_bytes(
            64, keys, d, beta_a=2, beta_w=2, beta_o=2, fast_memory_bytes=fast) for d in (32, 16))
        assert floor.hk_bytes == min(flash, mat)
        assert floor.io_floor_bytes == max(floor.compulsory_bytes, floor.hk_bytes)
        values.append(floor.hk_bytes)
    assert values == sorted(values, reverse=True) and values[-1] == 0


def test_empty_query_skips_past_kv_reads():
    floor = attention_io_floor(batch=2, query_len=0, past_len=64, n_q_heads=4, n_kv_heads=2,
                               head_dim_k=32, head_dim_v=16, fast_memory_bytes=1024)
    assert floor.compulsory_read_bytes == 0


def test_balanced_experts_exact_small_batches():
    assert expected_active_experts(1, 9, 3) == 3.0
    assert expected_active_experts(2, 256, 16) == 31.0
    floor = moe_io_floor(tokens=2, hidden=8, expert_ffn_bytes=100, num_experts=256, top_k=16,
                         fast_memory_bytes=64, mode="static_balanced")
    assert floor.compulsory_read_bytes == 2 * 8 * 2 + 31 * 100


def test_moe_all_small_routings_and_skewed_balanced_estimate():
    args = dict(tokens=3, hidden=8, expert_ffn_bytes=100, num_experts=4, top_k=2, fast_memory_bytes=64)
    sound = moe_io_floor(**args)
    assert sound.certified and sound.floor_model == "sound_lower_bound"
    assert sound.io_floor_bytes == 2 * 3 * 8 * 2 + 2 * 100
    assert moe_io_floor(**(args | dict(tokens=0))).io_floor_bytes == 0
    for routes in product(combinations(range(4), 2), repeat=3):
        counts = tuple(sum(i in row for row in routes) for i in range(4))
        exact = moe_io_floor(**args, mode="exact_routed", expert_counts=counts)
        assert exact.certified and exact.floor_model == "exact_routed"
        assert sound.io_floor_bytes <= exact.io_floor_bytes == 96 + 100 * sum(c > 0 for c in counts)
    assert moe_io_floor(**args, hk_bytes=900).io_floor_bytes == 900
    for counts in (None, (3, 3), (2, 2, 1, 0), (3, 3, -1, 1), (4, 2, 0, 0), (3, 2, True, 0)):
        with pytest.raises(ValueError):
            moe_io_floor(**args, mode="exact_routed", expert_counts=counts)
    for cert in (None, True):
        balanced = moe_io_floor(**args, mode="static_balanced", certified=cert)
        assert not balanced.certified and balanced.floor_model == "static_balanced"
        assert balanced.io_floor_bytes == 96 + 100 * ceil(4 * (1 - .5**3))
        io = account_io(balanced, fast_memory_bytes=64, materialized_read_bytes=248,
                        materialized_write_bytes=48)
        assert io.excess_io_bytes == -200
        assert io.floor_underflow_reason == "underflow:static_balanced:actual=296<floor=496:tier=dram"


def test_fused_norm_and_unfused_cuts():
    fused = elementwise_chain_io_floor(32, 16, param_bytes=8)
    split = elementwise_chain_io_floor(32, 16, param_bytes=8, unfused_cut_bytes=(24, 12))
    assert fused.io_floor_bytes == 56
    assert split.compulsory_read_bytes == 40 + 36
    assert split.compulsory_write_bytes == 16 + 36
    assert split.io_floor_bytes == fused.io_floor_bytes + 2 * 36


def test_remat_fractional_optimum_and_binomial_capacity():
    weights, saves = [31, 80, 40, 100], [5, 8, 10, 10]
    small = remat_knapsack_io_floor(weights, saves, activation_budget_bytes=4)
    assert not small.fits_memory and small.io_floor_bytes == 0
    assert small.reason == "activation_budget_below_single_layer_checkpoint"
    full = remat_knapsack_io_floor(weights, saves, activation_budget_bytes=33, grad_accum_extra=True)
    assert full.fits_memory and full.extra_weight_read_bytes == full.revolve_extra_fwds == 0
    assert full.weight_read_bytes == full.grad_write_bytes == 2 * sum(weights)
    assert full.io_floor_bytes == 4 * sum(weights) + 2 * 23
    mid = remat_knapsack_io_floor(weights, saves, activation_budget_bytes=10)
    # Store the second checkpoint, then 2/5 of the first. Two slots give
    # binomial capacities 1, 3, 6, so four layers require two extra sweeps.
    assert mid.activation_io_bytes == 20
    assert mid.extra_weight_read_bytes == 40 + ceil(31 * 3 / 5)
    assert mid.io_floor_bytes == 3 * sum(weights) + 20 + 59
    assert mid.revolve_extra_fwds == 2
    assert remat_knapsack_io_floor([], [], activation_budget_bytes=0).io_floor_bytes == 0
    for invalid in ([], [1, 2, 3, -1], [True] * 4):
        with pytest.raises(ValueError):
            remat_knapsack_io_floor(weights, invalid, activation_budget_bytes=10)


@pytest.mark.parametrize("sku,capacity", [
    ("h100_sm90", 83_111_936), ("m5_ultra_80c", 69_730_304), ("tpu_v6e_1", 67_108_864),
])
def test_dram_capacity_at_each_profile_layer(sku, capacity):
    target = resolve_profile(sku)
    profile = load_fusion_cost_profile(target)
    assert dram_cut_fast_memory_bytes(target) == capacity
    assert dram_cut_fast_memory_bytes(target.knowledge) == capacity
    if target.tpu:
        assert dram_cut_fast_memory_bytes(profile) == 16_777_216
        assert dram_cut_fast_memory_bytes(profile, vmem_bytes=target.tpu.vmem_bytes) == capacity
    else:
        assert dram_cut_fast_memory_bytes(profile) == capacity
    for view in (profile, target.knowledge, target):
        for tier in ("sram", "pin", "tg"):
            assert dram_cut_fast_memory_bytes(view, tier=tier) == profile.tg_mem_bytes
    with pytest.raises(ValueError):
        dram_cut_fast_memory_bytes(profile, tier="l1")


def test_probe_18_llama_prefill_uses_dram_cut():
    profile = load_fusion_cost_profile(resolve_profile("m5_ultra_80c"))
    dram = dram_cut_fast_memory_bytes(profile)
    tg = dram_cut_fast_memory_bytes(profile, tier="tg")
    assert (dram, tg) == (69_730_304, 32_768)
    actual = 27_442_375_168
    model = llama3_8b()
    shapes = [w.shape for pack in model.weight_packs for w in pack.weights
              if len(w.shape) == 2 and w.name != "embed_tokens"]
    assert len(shapes) == 32 * 7 + 1

    def projection_floor(fast):
        total = 0
        for n, k in shapes:
            gemm = ClassicalGemm(1024, n, k, 2)
            ports = (IOAccess("x", 0, 0, 1024 * k * 2, "read"),
                     IOAccess("w", 0, 0, n * k * 2, "read"),
                     IOAccess("y", 0, 0, 1024 * n * 2, "write"))
            total += compute_io_floor(ports, fast_memory_bytes=fast, gemm=gemm).io_floor_bytes
        return total

    # All BF16 projections including logits, using the tiled c=2 convention.
    assert projection_floor(dram) == 20_649_082_880 < actual
    assert actual / projection_floor(tg) < .249


def test_underflow_policy_and_carry_diagnostics():
    floor = compute_io_floor((IOAccess("x", 0, 0, 20, "read"),), fast_memory_bytes=32,
                             certified=True, floor_model="sound_lower_bound")
    traffic = dict(fast_memory_bytes=32, materialized_read_bytes=10, materialized_write_bytes=5)
    with pytest.raises(VerificationError, match="tier='dram': actual=15 < floor=20"):
        account_io(floor, **traffic, underflow_reason="cannot suppress")
    for view in (replace(floor, certified=False), replace(floor, floor_model="exact_routed"),
                 replace(floor, floor_model="compulsory:v1")):
        io = account_io(view, **traffic)
        assert io.floor_underflow_reason == f"underflow:{view.floor_model}:actual=15<floor=20:tier=dram"
        assert io.excess_io_bytes == -5 and io.excess_io_ratio == -.25 and io.actual_over_floor == .75
        assert account_io(view, **traffic, underflow_reason="carry").floor_underflow_reason == "carry"
    io = account_io(floor, **traffic, comparable=False)
    assert io.floor_underflow_reason == "incomparable_io_accounting"
    traffic["materialized_write_bytes"] = 10
    assert account_io(floor, **traffic, comparable=False).floor_underflow_reason is None
    assert account_io(floor, **traffic, comparable=False, underflow_reason="carry").floor_underflow_reason == "carry"
    assert account_io(floor, **traffic).excess_io_bytes == 0


def test_accounting_backwards_compatibility_and_zero_denominator():
    assert physical_pricing.IOAccounting is IOAccounting
    io = IOAccounting(0, 0, 0, 1, 2)
    assert io.io_floor_bytes is io.floor_model is io.floor_underflow_reason is None
    assert io.actual_io_bytes == 3 and io.excess_io_bytes is None
    assert io.excess_io_ratio is io.actual_over_floor is None
    zero = replace(io, io_floor_bytes=0)
    assert zero.excess_io_bytes == 3 and zero.excess_io_ratio is zero.actual_over_floor is None
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError):
            replace(io, io_floor_bytes=bad)
