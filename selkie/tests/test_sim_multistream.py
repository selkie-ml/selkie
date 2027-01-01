"""CPU-only checks against the Stage 1A routing and Stage 1B timing receipts."""
from dataclasses import FrozenInstanceError, replace
from math import ceil

import pytest

from selkie.sim import MultiStreamReport, MultiStreamSpec, SelkieSim
from selkie.target import SYNTHETIC_M5U_PROFILE as P


@pytest.fixture
def sim():
    return SelkieSim(P)


@pytest.mark.parametrize("bad", [
    dict(B=0), dict(B=True), dict(active_B=0), dict(active_B=5),
    dict(topology="lockstep"), dict(topology="unknown"), dict(kv_mode="unknown"),
    dict(shared_phase="unknown"), dict(prefix_len=-1), dict(M=0), dict(M=1.5),
    dict(E_L=0), dict(E_L=1.5), dict(E_L=float("nan")), dict(E_L=float("inf")),
    dict(lm_head_tile_m=8), dict(positions=(1024,)), dict(positions=(1, 2, 3, -1)),
    dict(max_ctx=1024), dict(max_ctx=2048, positions=(4096, 1024, 1024, 1024)),
    dict(shared_prefix_cache_hit=-0.1), dict(shared_prefix_cache_hit=1.1),
])
def test_invalid_spec(bad):
    with pytest.raises(ValueError):
        MultiStreamSpec(**(dict(B=4) | bad))


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_stream_counts(sim, size):
    with pytest.raises(ValueError):
        sim.predict_unique_experts(size)
    with pytest.raises(ValueError):
        sim.compare_sync_vs_lockstep(size)


# out_stage1a_v2/summary.json, topology1_sync_ar.stages.*.u_mean
@pytest.mark.parametrize(("B", "nv", "mx"), [
    (1, 8., 8.), (2, 15.036576704545455, 15.298828125),
    (3, 21.583806818181817, 22.06640625), (4, 27.634232954545453, 28.203125),
    (6, 38.28000710227273, 39.060546875), (8, 47.576171875, 48.44921875),
    (12, 62.26544744318182, 62.75390625), (16, 73.62855113636364, 74.935546875),
    (24, 86.69406960227273, 88.22265625), (32, 96.26225142045455, 97.720703125),
])
def test_private_routing(sim, B, nv, mx):
    u_nv, u_mx, runs = sim.predict_unique_experts(B)
    assert u_nv == pytest.approx(nv, rel=.025)
    assert u_mx == pytest.approx(mx, rel=.05)
    assert u_nv <= runs <= 8 * B
    if B > 1:
        assert u_mx > u_nv


# topology3_shared_prefix.by_phase.{all_steps,steps5_15}.nvfp4_44v.u_mean
@pytest.mark.parametrize(("B", "all_steps", "steady"), [
    (4, 16.615056818181817, 19.27660123966942),
    (8, 22.316051136363637, 26.961002066115704),
    (16, 28.171164772727273, 34.0051652892562),
])
def test_shared_prefix_divergence(sim, B, all_steps, steady):
    spec = MultiStreamSpec(B, kv_mode="shared_prefix", prefix_len=2048)
    first = sim.predict_unique_experts(B, kv_mode=spec.kv_mode, shared_phase="step0")
    assert first == pytest.approx((8, 8, 8 * ceil(B / 8)))
    avg = sim.simulate_multistream(replace(spec, shared_phase="all_steps"))
    assert avg.u_nvfp4 == pytest.approx(all_steps, rel=.05)
    assert sim.simulate_multistream(spec).u_nvfp4 == pytest.approx(steady, rel=.05)
    assert avg.expected_runs_r8 >= avg.u_nvfp4
    if B == 16:
        assert avg.expected_runs_r8 == pytest.approx(32.6, rel=.05)


# out_stage1b_v2/summary.json, projected_ar_2k.est_total_ms
@pytest.mark.parametrize(("B", "ms"), [
    (1, 20.831277773492037), (3, 20.2967410219647), (4, 22.821259125266224),
    (8, 28.044333358742296), (12, 34.36303677299991), (16, 36.89266832048074),
    (24, 43.805949607249346), (32, 52.47853619933128),
])
def test_projected_ar(sim, B, ms):
    spec = MultiStreamSpec(B)
    r = sim.simulate_multistream(spec)
    assert isinstance(r, MultiStreamReport) and r.spec == spec
    assert r.active_B == r.M_eff == B
    assert r.hw_gpu_ms == pytest.approx(ms, rel=.10)
    assert r.agx_gpu_ms == pytest.approx(r.hw_gpu_ms)
    assert r.wall_ms == pytest.approx(r.hw_gpu_ms)
    assert sum(r.breakdown_ms.values()) == pytest.approx(r.hw_gpu_ms)
    assert r.breakdown_ms["draft"] == 0
    assert r.agg_tok_s == pytest.approx(1000 * B / r.wall_ms)
    assert r.itl_ms == pytest.approx(r.wall_ms)
    assert r.itl_tok_s == pytest.approx(1000 / r.itl_ms)
    assert r.lm_head_tile_m == (16 if B <= 16 else 32)
    assert r.lm_head_sweeps == 1


@pytest.mark.parametrize("B", (3, 4))
def test_head_tile_cliff_uses_verified_rows(sim, B):
    spec = MultiStreamSpec(B, M=8, E_L=3.5)
    auto = sim.simulate_multistream(spec)
    narrow = sim.simulate_multistream(replace(spec, lm_head_tile_m=16))
    wide = sim.simulate_multistream(replace(spec, lm_head_tile_m=32))
    assert auto.M_eff == 8 * B and auto.lm_head_tile_m == 32
    assert narrow.lm_head_sweeps == 2 and wide.lm_head_sweeps == 1
    assert narrow.breakdown_ms["lm_head"] > 1.4 * wide.breakdown_ms["lm_head"]
    assert auto.wall_ms == pytest.approx(wide.wall_ms)


@pytest.mark.parametrize(("M", "correlation"), [(4, .75), (8, .67)])
def test_batched_speculation(sim, M, correlation):
    spec = MultiStreamSpec(8, active_B=2, M=M, E_L=2.5)
    r = sim.simulate_multistream(spec)
    assert r.active_B == 2 and r.M_eff == 2 * M
    assert r.breakdown_ms["draft"] > 0
    independent = sim.predict_unique_experts(2 * M)[0]
    assert r.u_nvfp4 / independent == pytest.approx(correlation, rel=.08)
    assert r.agg_tok_s == pytest.approx(5000 / r.wall_ms)
    assert r.itl_ms == pytest.approx(r.wall_ms / 2.5)
    with pytest.raises(FrozenInstanceError):
        spec.M = 1
    with pytest.raises(FrozenInstanceError):
        r.M_eff = 1


def test_private_and_shared_state(sim):
    private = sim.simulate_multistream(MultiStreamSpec(16))
    shared = sim.simulate_multistream(MultiStreamSpec(
        16, ctx=2304, kv_mode="shared_prefix", prefix_len=2048))
    uncached = sim.simulate_multistream(MultiStreamSpec(
        16, ctx=2304, kv_mode="shared_prefix", prefix_len=2048, shared_prefix_cache_hit=0.0))
    assert private.state_bytes == 1_940_389_888
    assert shared.state_bytes / 2**20 == pytest.approx(554.5, abs=.01)
    assert private.allocated_state_bytes == private.state_bytes
    assert shared.allocated_state_bytes > private.allocated_state_bytes
    assert shared.bytes_per_tok < uncached.bytes_per_tok
    assert shared.bytes_per_tok < private.bytes_per_tok
    assert shared.agg_tok_s > private.agg_tok_s


def test_heterogeneous_positions_and_sliding_window(sim):
    short, mid, long = [sim.simulate_multistream(MultiStreamSpec(1, ctx=n))
                        for n in (512, 1024, 1536)]
    # Below 1024 all 48 visits grow. Above it only 8 global visits grow.
    assert mid.state_bytes - short.state_bytes == 6 * (long.state_bytes - mid.state_bytes)
    mixed = sim.simulate_multistream(MultiStreamSpec(4, active_B=2, positions=(512, 1536)))
    uniform = sim.simulate_multistream(MultiStreamSpec(2, ctx=1024))
    longest = sim.simulate_multistream(MultiStreamSpec(2, ctx=1536))
    assert mixed.state_bytes == short.state_bytes + long.state_bytes
    assert mixed.bytes_per_tok < uniform.bytes_per_tok
    assert mixed.breakdown_ms["attn"] < longest.breakdown_ms["attn"]
    assert mixed.u_nvfp4 == pytest.approx(uniform.u_nvfp4)


def test_shrinking_batch_ignores_inactive_positions(sim):
    compact = sim.simulate_multistream(MultiStreamSpec(2, positions=(512, 1536)))
    shrunk = sim.simulate_multistream(MultiStreamSpec(
        4, active_B=2, positions=(512, 1536, 4096, 8192)))
    assert shrunk.breakdown_ms == pytest.approx(compact.breakdown_ms)
    assert shrunk.wall_ms == pytest.approx(compact.wall_ms)
    assert shrunk.agg_tok_s == pytest.approx(compact.agg_tok_s)
    assert shrunk.state_bytes == compact.state_bytes


def test_expert_weight_traffic(sim):
    spec = MultiStreamSpec(8)
    base = sim.simulate_multistream(spec)
    heavier = SelkieSim(P, moe_bytes=1.2).simulate_multistream(spec)
    assert heavier.bytes_per_tok > base.bytes_per_tok
    assert heavier.wall_ms > base.wall_ms
    assert heavier.breakdown_ms["attn"] == pytest.approx(base.breakdown_ms["attn"])


@pytest.mark.parametrize(("mode", "prefix", "factor"), [
    ("private", 0, 1.029), ("shared_prefix", 2048, 1.198),
])
@pytest.mark.parametrize("k", range(1, 6))
def test_sync_vs_lockstep(sim, mode, prefix, factor, k):
    comparison = sim.compare_sync_vs_lockstep(k, kv_mode=mode, prefix_len=prefix)
    sync, lock = comparison["sync_report"], comparison["lockstep_report"]
    assert sync.active_B == lock.active_B == 3 * k
    assert sync.spec.kv_mode == lock.spec.kv_mode == mode
    assert sync.spec.topology == "synchronous" and lock.spec.topology == "lockstep"
    assert sync.agg_tok_s == pytest.approx(3000 * k / sync.wall_ms)
    assert lock.agg_tok_s == pytest.approx(1000 * k / lock.wall_ms)
    assert lock.itl_ms == pytest.approx(3 * lock.wall_ms)
    assert comparison["sweeps_ratio"] == pytest.approx(1.5)
    assert comparison["lm_head_ratio"] == pytest.approx(3.)
    assert comparison["winner"] == "synchronous"
    assert comparison["sync_over_lockstep_thru"] == pytest.approx(sync.agg_tok_s / lock.agg_tok_s)
    assert comparison["lockstep_over_sync_itl"] == pytest.approx(lock.itl_ms / sync.itl_ms)
    assert comparison["lockstep_over_sync_bytes_per_tok"] == pytest.approx(
        lock.bytes_per_tok / sync.bytes_per_tok)
    expected = {
        "private": (1.262339, 1.166642, 1.121832, 1.112180, 1.107964),
        "shared_prefix": (1.279364, 1.308084, 1.283666, 1.263451, 1.247183),
    }
    assert sync.agg_tok_s / lock.agg_tok_s == pytest.approx(expected[mode][k - 1])
    assert sync.itl_ms < lock.itl_ms and sync.bytes_per_tok < lock.bytes_per_tok
    cross = sim.predict_unique_experts(3 * k, kv_mode=mode, topology="lockstep")
    assert cross[0] / sync.u_nvfp4 == pytest.approx(factor, rel=.03)


@pytest.mark.parametrize(("runtime", "segments"), [("m4_direct", 0), ("hybrid_icb4", 3)])
def test_native_tape_clocks(runtime, segments):
    sim = SelkieSim(P, runtime=runtime)
    spec = MultiStreamSpec(2, M=4, domain="coupled", E_L=2.5)
    counts = dict(dispatches=200, barriers=159, segments=segments)
    empty = sim.simulate_multistream(spec, tape_counts=dict.fromkeys(counts, 0))
    tape = sim.simulate_tape_round(empty.hw_gpu_ms, **counts,
                                   M=spec.M, domain=spec.domain, E_L=spec.E_L)
    r = sim.simulate_multistream(spec, tape_counts=counts)
    assert r.hw_gpu_ms < r.agx_gpu_ms < r.wall_ms
    assert r.hw_gpu_ms == pytest.approx(tape["hw_gpu_ms_per_round"])
    assert r.agx_gpu_ms == pytest.approx(tape["agx_gpu_ms_per_round"])
    assert r.wall_ms == pytest.approx(tape["wall_ms_per_round"])
    assert r.agg_tok_s == pytest.approx(2 * tape["wall_tok_s"])
    assert r.itl_tok_s == pytest.approx(tape["wall_tok_s"])
    with pytest.raises(ValueError):
        sim.simulate_multistream(spec, tape_counts=counts | {"barriers": -1})


@pytest.mark.parametrize(("topology", "cohorts"), [("synchronous", 1), ("lockstep", 3)])
def test_speculative_draft_uses_active_positions(sim, topology, cohorts):
    lengths = (0, 512, 8192)
    spec = MultiStreamSpec(6, active_B=3, positions=lengths + (128,) * 3, M=4, topology=topology)
    expected = sum(sim.breakdown("iso_draft", 4, max(1, n), "greedy", 1.)["draft"]
                   for n in lengths)
    assert sim.simulate_multistream(spec).breakdown_ms["draft"] == pytest.approx(expected / cohorts)


def test_shared_step0_runs_cover_all_speculative_rows(sim):
    spec = MultiStreamSpec(3, M=4, kv_mode="shared_prefix", shared_phase="step0")
    r = sim.simulate_multistream(spec)
    assert (r.u_nvfp4, r.u_mxfp8, r.expected_runs_r8) == pytest.approx((8., 8., 16.))


def test_short_shared_lockstep_reads_bounded_by_issued(sim):
    from selkie.sim import _stream_kv
    spec = MultiStreamSpec(3, active_B=1, ctx=1024, topology="lockstep",
                           prefix_len=1024, kv_mode="shared_prefix", shared_prefix_cache_hit=0.0)
    state, allocated, eff_reads, issued = _stream_kv(spec)
    assert eff_reads <= issued and state <= allocated


def test_native_direct_m4_multistream_removes_portable_launch_double_count():
    portable_sim = SelkieSim(P)
    m4_sim = SelkieSim(P, runtime="m4_direct")
    for B in (1, 3, 4, 8, 16):
        spec = MultiStreamSpec(B, ctx=1960)
        r_portable = portable_sim.simulate_multistream(spec)
        r_m4 = m4_sim.simulate_multistream(spec)
        assert r_m4.hw_gpu_ms < r_portable.hw_gpu_ms
        assert r_m4.agg_tok_s > r_portable.agg_tok_s
    for k, ratio in enumerate((1.252021, 1.177575, 1.137767, 1.175057, 1.215480), 1):
        cmp = m4_sim.compare_sync_vs_lockstep(k, ctx=2048)
        assert cmp["winner"] == "synchronous"
        assert cmp["sync_over_lockstep_thru"] == pytest.approx(ratio)
        assert cmp["lockstep_over_sync_itl"] == pytest.approx(ratio)
