"""Cross-device edge decisions and the measured direct-runtime probe shapes."""
from dataclasses import replace

import pytest

from selkie import (
    REFERENCE_TARGET_PROFILES, SelkieSim, SyncEdgeQuery, SyncStrategy,
    SyncStrategyDecision, select_sync_strategy,
)


REFERENCE = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
DIRECT = SelkieSim(REFERENCE, runtime="m4_direct")
HW = DIRECT.profile.knowledge
CHAIN = SyncStrategy.SINGLE_TG_SRAM_CHAIN
LTW = SyncStrategy.LTW_CONTINUATION
PDL = SyncStrategy.PDL_OVERLAP
NONE = SyncStrategy.NONE_CONCURRENT
FENCE = SyncStrategy.DEVICE_BARRIER


def chain(grid, weights=0, scratch=0, barriers=1):
    return SyncEdgeQuery(can_fuse_sram_chain=True, consumer_grid=grid,
                         consumer_weight_bytes=weights, consumer_sram_bytes=scratch,
                         barriers_saved=barriers)


def join(winners, fanin, payload, **kwargs):
    return SyncEdgeQuery(can_fuse_ltw=True, fan_in=fanin, n_winners=winners,
                         producer_grid=winners * fanin, consumer_grid=winners,
                         coherent_bytes_per_tg=payload, **kwargs)


def assert_choice(hw, edge, expected):
    result = select_sync_strategy(hw, edge)
    assert isinstance(result, SyncStrategyDecision)
    assert result.strategy is expected, result
    assert result.rationale
    if expected is FENCE:
        assert result.estimated_delta_us == 0
    else:
        assert result.estimated_delta_us < 0
    return result


# Stage 1B and its follow-up. The two-stage MLP keeps nine normalization
# groups per row, each needing the squares from all sixteen producers.
# A single winner cannot wake those nine groups. Retiling to one consumer
# changes that dependency and its occupancy, outside this fixed-edge test.
@pytest.mark.parametrize(("edge", "expected"), [
    pytest.param(SyncEdgeQuery(can_fuse_ltw=True, producer_grid=16*8, consumer_grid=9*8,
                               fan_in=16, n_winners=8, coherent_bytes_per_tg=640,
                               all_to_all_broadcast=True), FENCE, id="two-stage-mlp-blend-norm"),
    pytest.param(join(8, 9, 512, consumer_weight_bytes=2*2304*2), LTW,
                 id="moe-reduce-block-read-one-query"),
    pytest.param(chain(8, scratch=(2304+32)*4), CHAIN, id="add-rmsnorm-rotate"),
    pytest.param(chain(16*8, scratch=256*4), CHAIN, id="swiglu-rotate"),
    pytest.param(chain(8, 2*2304*2, (2304+32)*4, 2), CHAIN, id="embedding-prologue"),
    pytest.param(chain(768, 4, barriers=2), CHAIN, id="recurrent-projection-cast-bias"),
    pytest.param(join(8, 32, 4), LTW, id="coupled-reduce-max"),
    pytest.param(SyncEdgeQuery(has_raw_or_waw=False, consumer_grid=15*16), NONE,
                 id="summary-pack-overlaps-collapsed-copybacks"),
    pytest.param(SyncEdgeQuery(has_raw_or_waw=False, consumer_grid=15*16), NONE,
                 id="independent-dispatches"),
    pytest.param(join(8, 16, 640, consumer_weight_bytes=128*2304*2), FENCE,
                 id="single-winner-router"),
    # Sixteen groups each process eight router rows, rereading the normalized vector.
    pytest.param(chain(16*8, 8*2304*2, 2304*2), FENCE, id="norm-router-two-dispatches"),
    # The single group now streams eight route vectors and four FP32 tap vectors.
    pytest.param(chain(8, 2304*(8*2+4*4)), FENCE, id="single-group-moe-reduce-block-read"),
])
def test_direct_silicon_edges(edge, expected):
    assert_choice(HW, edge, expected)


@pytest.mark.parametrize("rows", [1, 4, 8])
def test_direct_chain_crossover(rows):
    for weight_rows in (0, 4, 14, 28, 56, 128):
        query = chain(rows, weight_rows*2304*2, 2304*4, 2)
        decision = assert_choice(HW, query, CHAIN if weight_rows <= 4 else FENCE)
        assert decision.w_crit_bytes == int(8 * (2.7925 + .1536) * 1000)


@pytest.mark.parametrize(("winners", "fanin", "expected"), [
    (1, 32, LTW), (8, 32, LTW), (24, 16, LTW), (64, 8, LTW), (64, 16, FENCE), (64, 32, FENCE),
])
def test_direct_coherent_payload_sweep(winners, fanin, expected):
    decision = assert_choice(HW, join(winners, fanin, 640), expected)
    assert ("G11_LTW_COHERENT_CAP" in decision.rejected) == (expected is FENCE)


@pytest.mark.parametrize("rows", [1, 4, 8])
def test_three_query_moe_continuation_serializes_three_weight_pairs(rows):
    edge = join(rows, 9, 256*4, consumer_weight_bytes=2*2304*2, consumer_serial_passes=3)
    assert_choice(HW, edge, FENCE)


def test_prebuild_copyback_block_merge_and_endpoint_gumbel():
    # The seven launches cover 12 small, 96 single-tile and 87 three-tile spans.
    tiles = 12 + 96 + 87*3
    assert_choice(HW, SyncEdgeQuery(has_raw_or_waw=False, consumer_grid=tiles), NONE)
    for rows in (4, 8):
        assert_choice(HW, chain(18*rows), CHAIN)
    assert_choice(HW, join(8, 32, 4+4), LTW)


def test_stage4_guardrail_regressions():
    # 1. Repeated serial passes scale aggregate SRAM-chain traffic too.
    two_pass = DIRECT.sram_chain_delta_us(4096, barriers_saved=1, serial_passes=2, grid=1024)
    assert two_pass > 0.0
    assert_choice(HW, SyncEdgeQuery(can_fuse_sram_chain=True, consumer_grid=1024,
                                    consumer_weight_bytes=4096, consumer_serial_passes=2), FENCE)
    # 2. LTW continuation requires consumer_grid == n_winners (no uncovered fan-out).
    bad_cov = SyncEdgeQuery(can_fuse_ltw=True, producer_grid=16, consumer_grid=9,
                            fan_in=16, n_winners=1, coherent_bytes_per_tg=64)
    assert_choice(HW, bad_cov, FENCE)
    # 3. Independent edge with non-positive barrier drain never picks NONE_CONCURRENT.
    neg_drain = replace(HW, sync=replace(HW.sync, serial_drain_us=-0.1))
    assert_choice(neg_drain, SyncEdgeQuery(has_raw_or_waw=False), FENCE)


# Single-token Qwen4-35B-A3B. The two packed projections each read a full
# streams × width × rank Q4 matrix. The upward projection consumes every
# rank component. The other three reductions have disjoint owners.
MATRIX = 4 * 2048 * 256 * 36 // 64
QWEN_EDGES = {
    "hc_norm->hc_down": SyncEdgeQuery(producer_grid=4, consumer_grid=260,
                                       can_fuse_sram_chain=True, consumer_weight_bytes=MATRIX),
    "hc_down->hc_up": SyncEdgeQuery(can_fuse_sram_chain=True, can_fuse_ltw=True,
                                     producer_grid=256, consumer_grid=512, fan_in=256,
                                     consumer_weight_bytes=MATRIX, all_to_all_broadcast=True),
    "hc_up->branch_rmsnorm": join(1, 512, 4*2, consumer_weight_bytes=2048*2),
    "moe_router->topk8": join(1, 65, 4*4),  # 256 experts plus the shared gate
    "delta_scan->gated_rmsnorm": join(32, 32, 4*4, consumer_weight_bytes=128*2),
}


@pytest.mark.parametrize("name,profile", REFERENCE_TARGET_PROFILES.items())
def test_qwen_edges_and_opaque_profile_rename(name, profile):
    assert len(REFERENCE_TARGET_PROFILES) == 9
    key = replace(profile.key, sku="opaque", device_uuid="hidden", arch="unknown", backend="generic")
    renamed = replace(profile, key=key)
    supports_pdl = name in ("h100_sm90", "b200_sm100")
    reductions = FENCE if name in ("tpu_v5e_1", "tpu_v6e_1") else LTW
    for label, edge in QWEN_EDGES.items():
        expected = (PDL if supports_pdl else FENCE) if label in (
            "hc_norm->hc_down", "hc_down->hc_up") else reductions
        result = assert_choice(profile, edge, expected)
        assert result == select_sync_strategy(profile.knowledge, edge)
        assert result == select_sync_strategy(renamed, edge)
    for edge in (chain(8), SyncEdgeQuery(has_raw_or_waw=False),
                 SyncEdgeQuery(has_raw_or_waw=False, has_war=True)):
        assert select_sync_strategy(renamed, edge) == select_sync_strategy(profile, edge)


def test_independence_bandwidth_and_war_drain():
    edge = SyncEdgeQuery(has_raw_or_waw=False, combined_bw_gbs=.85*HW.memory.main_level().rw_gbs)
    assert assert_choice(HW, edge, NONE).estimated_delta_us == -HW.sync.serial_drain_us
    custom = replace(HW, sync=replace(HW.sync, exec_war_drain_us=.3))
    assert assert_choice(custom, edge, NONE).estimated_delta_us == -.3
    assert_choice(HW, replace(edge, combined_bw_gbs=edge.combined_bw_gbs+.01), FENCE)
    assert_choice(HW, replace(edge, has_war=True), FENCE)
    assert_choice(REFERENCE_TARGET_PROFILES["m4_max_40c"], edge, FENCE)


def test_pdl_only_for_positive_kernel_savings_and_lowest_cost():
    hw = REFERENCE_TARGET_PROFILES["h100_sm90"].knowledge
    query = join(8, 32, 4, can_fuse_sram_chain=True)
    for raw in (False, True):
        edge = SyncEdgeQuery(has_raw_or_waw=raw, has_war=True)
        assert assert_choice(hw, edge, PDL).estimated_delta_us == -hw.sync.pdl_saved_us
        assert_choice(hw, replace(edge, is_kernel_to_kernel=False), FENCE)
        assert_choice(replace(hw, sync=replace(hw.sync, pdl_saved_us=0)), edge, FENCE)
    assert_choice(hw, replace(query, has_raw_or_waw=False, has_war=True), PDL)
    assert_choice(hw, replace(query, has_raw_or_waw=False), FENCE)
    assert_choice(hw, query, CHAIN)
    assert_choice(replace(hw, sync=replace(hw.sync, pdl_saved_us=10.)), query, PDL)


def test_locality_topology_and_strict_savings():
    edge = join(8, 32, 4)
    for bad in (dict(producer_grid=255), dict(n_winners=0), dict(fan_in=1),
                dict(all_to_all_broadcast=True), dict(barriers_saved=0)):
        assert_choice(HW, replace(edge, **bad), FENCE)
    assert_choice(HW, replace(edge, producer_grid=257), LTW)
    assert_choice(HW, chain(1, scratch=32 << 10), CHAIN)
    assert_choice(HW, chain(1, scratch=(32 << 10)+1), FENCE)
    assert_choice(HW, chain(1, barriers=0), FENCE)
    assert_choice(HW, chain(1, 8192), CHAIN)
    assert_choice(HW, chain(1024, 8192), FENCE)  # aggregate cache bandwidth
    assert_choice(REFERENCE_TARGET_PROFILES["tpu_v6e_1"], chain(1), FENCE)


def test_measurement_overrides_set_exact_boundaries():
    sync = replace(HW.sync, issue_us=.3, serial_drain_us=3., ltw_max_coherent_bytes=4096)
    hw = replace(HW, sync=sync)
    assert assert_choice(hw, chain(1, 26_399), CHAIN).w_crit_bytes == 26_400
    assert_choice(hw, chain(1, 26_400), FENCE)
    assert_choice(hw, join(8, 8, 64), LTW)
    assert "G11_LTW_COHERENT_CAP" in assert_choice(hw, join(8, 8, 65), FENCE).rejected


def test_legacy_defaults_and_derived_rates():
    sync = HW.sync
    data = sync.to_dict()
    for field in ("single_core_read_gbs", "ltw_max_coherent_bytes", "exec_war_drain_us"):
        del data[field]
    legacy = type(sync).from_dict(data)
    assert legacy == replace(sync, single_core_read_gbs=0., ltw_max_coherent_bytes=0,
                             exec_war_drain_us=-1.)
    assert type(sync).from_dict(sync.to_dict()) == sync
    hw = replace(HW, sync=legacy)
    assert select_sync_strategy(hw, chain(1)).w_crit_bytes == int(27.5*(2.7925+.1536)*1000)
    assert_choice(hw, join(64, 16, 640), FENCE)
    memory = replace(hw.memory, levels=tuple(l for l in hw.memory.levels if l.kind != "hw_cache"))
    assert select_sync_strategy(replace(hw, memory=memory), chain(1)).w_crit_bytes == int(
        memory.coherent_1tg_gbs*(2.7925+.1536)*1000)
    for bad in (dict(single_core_read_gbs=-1), dict(ltw_max_coherent_bytes=-1),
                dict(ltw_max_coherent_bytes=1.5), dict(exec_war_drain_us=float("nan"))):
        with pytest.raises(ValueError):
            replace(sync, **bad)


def test_simulator_edge_costs_and_tape_adjustments():
    saved = 2.7925 + .1536
    delta = DIRECT.sram_chain_delta_us(8000, barriers_saved=2, serial_passes=2, parallel_read_us=.3)
    assert delta == pytest.approx(2 - .3 - 2*saved)
    query = replace(chain(1, 8000, barriers=2), consumer_serial_passes=2, parallel_consumer_read_us=.3)
    assert assert_choice(HW, query, CHAIN).estimated_delta_us == delta
    cost = DIRECT.ltw_continuation_delta_us(8, 81, 128, consumer_weight_bytes=2000,
                                            serial_passes=2, parallel_read_us=.3)
    assert cost == pytest.approx(2*8*128/35000 + .7 + .50 - saved)
    query = join(81, 8, 128, consumer_weight_bytes=2000, consumer_serial_passes=2,
                 parallel_consumer_read_us=.3)
    assert assert_choice(HW, query, LTW).estimated_delta_us == cost
    tape = dict(payload_ms=1., dispatches=100, barriers=80, segments=0, M=8)
    base = DIRECT.simulate_tape_round(**tape)
    assert DIRECT.simulate_tape_round(**tape, none_barriers=0, sram_chain_us=0.) == base
    result = DIRECT.simulate_tape_round(**tape, none_barriers=3, sram_chain_us=delta)
    for clock in ("hw_gpu_ms_per_round", "agx_gpu_ms_per_round", "wall_ms_per_round"):
        assert result[clock] == pytest.approx(base[clock] + (delta - 3*2.7925)/1000)
    for bad in (dict(none_barriers=81), dict(none_barriers=-1), dict(sram_chain_us=float("inf"))):
        with pytest.raises(ValueError):
            DIRECT.simulate_tape_round(**tape, **bad)
