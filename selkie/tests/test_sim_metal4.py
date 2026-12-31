"""CPU-only checks for the MLX baseline and native Metal round clocks."""
import ast
from dataclasses import replace
from pathlib import Path

import pytest

from selkie import model_sim, sim
from selkie.models import sparse_decoder
from selkie.sim import SelkieSim, fit_metal4_runtime_mape, load_metal4_overlay
from selkie.target import CalibrationCoeffs
from selkie.target import SYNTHETIC_M5U_PROFILE as P
from selkie.tests.test_dag_acyclic import GPU, _imports


NATIVE = ("m4_direct", "hybrid_icb4")


class _RecordingSim(SelkieSim):
    def __init__(self, **kwargs):
        super().__init__(P, **kwargs)
        self.dispatches = []

    def op_cost(self, op):
        self.dispatches.append(op)
        return super().op_cost(op)


@pytest.mark.parametrize("runtime,baseline", (
    ("mlx", (12.494306205817617, 17.489272951072845, 21.41311055089386)),
    ("m4_direct", (9.299915905817617, 14.424350051072844, 18.222914050893863)),
    ("hybrid_icb4", (9.323415905817617, 14.447850051072844, 18.24641405089386)),
))
def test_attention_rounds(runtime, baseline):
    default = SelkieSim(P, runtime=runtime)
    disabled = SelkieSim(P, runtime=runtime, split_ogate_parallel_attn=False,
                         sliding_tilem_s16=False, global_kpref=False)
    enabled = SelkieSim(P, runtime=runtime, split_ogate_parallel_attn=True,
                        sliding_tilem_s16=True, global_kpref=True)
    split_only = SelkieSim(P, runtime=runtime, split_ogate_parallel_attn=True, global_kpref=True)
    for m, expected in zip((1, 4, 8), baseline):
        args = m, 2048, "greedy", 1.
        original = default.simulate_round(*args)
        assert disabled.simulate_round(*args) == original
        assert original["gpu_ms_per_round"] == expected
        overlapped = split_only.simulate_round(*args)
        tiled = enabled.simulate_round(*args)
        for variant in (overlapped, tiled):
            # Splitting shrinks QKV but shifts the gate into a contended
            # attention epoch. Only the single-row GEMV saves enough to
            # cover the extra attention work, dispatches and synchronization.
            assert variant["dense_ms"] < original["dense_ms"]
            assert variant["attn_ms"] > original["attn_ms"]
            for key in ("gpu_ms_per_round", "wall_ms_per_round"):
                if m == 1:
                    assert variant[key] < original[key]
                else:
                    assert variant[key] > original[key]
            for key in ("moe_ms", "router_ms", "loopmix_ms", "lm_head_ms"):
                assert variant[key] == original[key]


@pytest.mark.parametrize("runtime", ("mlx", *NATIVE))
@pytest.mark.parametrize("m", (1, 4, 8))
@pytest.mark.parametrize("ctx", (2048, 4096))
def test_split_gate_overlaps_both_producers_without_a_third_pass(runtime, m, ctx):
    s = _RecordingSim(runtime=runtime, split_ogate_parallel_attn=True)
    args = "iso_attn_indep", m, ctx, "greedy", 1.
    parts = s.breakdown(*args)
    gate_s, sliding, merge, gate_g, flash, global_merge = s.dispatches
    gate_bytes = m*3072*2
    for gate, is_sliding in ((gate_s, True), (gate_g, False)):
        sg, sk = sim.ogate_nax_schedule(m, sliding=is_sliding, capacity=ctx)
        assert (gate.N, gate.grid) == (48*64, 48*sk)
        assert (gate.schedule.simdgroups, gate.schedule.split_k) == (sg, sk)
        partials = m*3072*4*sk
        projection = s._projection_producer(m, 2304, 48*64, sk,
                                            sim.Schedule(simdgroups=sg, split_k=sk), 1, False)
        assert gate.write_bytes == partials + gate_bytes
        assert gate.read_bytes == projection.read_bytes + partials
        assert gate.reusable_bytes == projection.reusable_bytes + partials
    # Global flash uses 20 splits through 4096 (matching deployed _global_nax_splits).
    assert (sliding.grid, flash.grid) == (16*m, 160 if m <= 4 else 320)
    assert parts["joins"] == 0
    assert parts["serial_drain"] == pytest.approx(48*s.profile.serial_drain_us/1000)
    assert parts["overhead"] == pytest.approx(3*48*s.profile.issue_us/1000)
    for producer, reducer in ((sliding, merge), (flash, global_merge)):
        assert reducer.read_bytes == producer.write_bytes + gate_bytes
    no_overlap = CalibrationCoeffs(P.key, overlap_rho=(("ogate_attn", 0.),))
    serial = SelkieSim(P, no_overlap, runtime=runtime, split_ogate_parallel_attn=True)
    assert parts["attn"] < serial.breakdown(*args)["attn"]


def test_projection_us_recognizes_split_87_panel_qkv():
    s = SelkieSim(P)
    # 87-panel split QKV uses paired Q/K/V planes (1, 3) and 7 single panels.
    got = s.projection_us(4, 2304, 87*64, 4)
    p1 = s._projection(4, 2304, 87*64, 4, None, True, qkv_planes=1)
    p3 = s._projection(4, 2304, 87*64, 4, None, True, qkv_planes=3)
    expected = sum(r + i*P.issue_us + s.overhead_us(edges=e) + d for r, i, e, d in (p1, p3)) / 2
    assert got == pytest.approx(expected)
    assert got < s.projection_us(4, 2304, 135*64, 4)


@pytest.mark.parametrize("m", (1, 3, 4, 8))
def test_sliding_tile_shares_kv_and_keeps_two_passes(m):
    base, tiled = _RecordingSim(), _RecordingSim(sliding_tilem_s16=True)
    args = "iso_attn_indep", m, 4096, "greedy", 1.
    original = base.breakdown(*args)
    parts = tiled.breakdown(*args)
    if m < 4:
        assert parts == original and tiled.dispatches == base.dispatches
        return
    producer, merge, *global_ops = tiled.dispatches
    assert global_ops == base.dispatches[2:]
    assert producer.grid == 128 and producer.residency == "medium"
    assert tiled.op_cost(producer).waves == 1
    assert producer.read_bytes*m == base.dispatches[0].read_bytes
    assert producer.write_bytes == merge.reusable_bytes == 8*m*16*3*130*4
    # Each tiled row walks 1024/16 = 64 keys serially (same as 2TG x 8 SG),
    # and the merge executes two ordered 8-slot folds plus 2 sink folds (=18 steps).
    assert producer.latency_us == pytest.approx(64*3*5*sim._STEP_US)
    assert merge.latency_us == pytest.approx(sim._RESCALE_STEPS*18*sim._STEP_US)
    assert parts["joins"] == 0


@pytest.mark.parametrize("m,ctx,eligible", ((4, 4097, True), (8, 4096, True), (8, 4097, False)))
@pytest.mark.parametrize("split", (False, True))
def test_prefetch_discounts_only_exposed_global_producer(m, ctx, eligible, split):
    base = _RecordingSim(split_ogate_parallel_attn=split)
    prefetch = SelkieSim(P, split_ogate_parallel_attn=split, global_kpref=True)
    args = "iso_attn_indep", m, ctx, "greedy", 1.
    before, after = base.breakdown(*args), prefetch.breakdown(*args)
    flash = base.dispatches[-2]
    if split:
        gate = base.dispatches[-3]
        exposed = base.epoch_us((gate, flash), .8) - base.op_cost(gate).us - P.issue_us
    else:
        exposed = base.op_cost(flash).us - P.issue_us
    saved = .02*8*exposed/1000 if eligible else 0.
    assert before["attn"] - after["attn"] == pytest.approx(saved)
    assert after | {"attn": before["attn"]} == before


@pytest.mark.parametrize("sliding", (True, False))
def test_model_attention_tile_and_split_overrides(sliding):
    from selkie.models import shortlist_decoder
    summary = model_sim._summary(shortlist_decoder(max_batch=2))
    op = next(op for _, section in summary.groups for op in section
              if op.kind == "GQAAttention" and bool(op.attrs["window"]) == sliding)
    s = _RecordingSim()
    args = op, s, 8, None, 20, 2048, None, False, {}, 1., 1., False, 16
    default = model_sim._gpu_op(*args)
    assert model_sim._gpu_op(*args, attn_tile_m=None, attn_splits=None) == default
    producer, merge = s.dispatches[-2:]
    assert producer.grid == 2*(8*2 if sliding else 2*20)
    model_sim._gpu_op(*args, attn_tile_m=3, attn_splits=16)
    tiled, combined = s.dispatches[-2:]
    assert tiled.grid == 2*3*16
    assert tiled.read_bytes - 8*op.input_bytes == 3*(producer.read_bytes - 8*op.input_bytes)
    assert tiled.write_bytes == combined.reusable_bytes == 4*2*8*4*66*16
    assert combined.grid == merge.grid
    if sliding:
        # 1024/16 = 64 keys/split (same as 1024/(8*2) stock), merge = 18 ordered steps.
        assert tiled.latency_us == pytest.approx(producer.latency_us)
        assert combined.latency_us == pytest.approx(sim._STEP_US*29*18)
    else:
        assert tiled.latency_us != producer.latency_us
        assert combined.latency_us != merge.latency_us
    for invalid in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="attention"):
            model_sim._gpu_op(*args, attn_tile_m=invalid)
        with pytest.raises(ValueError, match="attention"):
            model_sim._gpu_op(*args, attn_splits=invalid)
    # Public simulate_model propagates attn_tile_m and attn_splits through _gpu_bucket
    # and resolves one consistent split count for scratch, peak RAM and reported splits.
    spec = sparse_decoder(max_batch=1)
    base_rep = model_sim.simulate_model(spec, P, m=4, ctx=2048, use_calibrated_draft=False)
    tiled_rep = model_sim.simulate_model(spec, P, m=4, ctx=2048, use_calibrated_draft=False,
                                         attn_tile_m=4, attn_splits=16)
    assert tiled_rep.attention_ms != base_rep.attention_ms and tiled_rep.flash_splits == 16
    only_attn = model_sim.simulate_model(spec, P, m=4, ctx=2048, use_calibrated_draft=False,
                                         attn_splits=1024)
    both = model_sim.simulate_model(spec, P, m=4, ctx=2048, use_calibrated_draft=False,
                                    flash_splits=1024, attn_splits=1024)
    assert only_attn.scratch_bytes == both.scratch_bytes
    assert only_attn.peak_ram_bytes == both.peak_ram_bytes
    assert only_attn.flash_splits == both.flash_splits == 1024
    with pytest.raises(ValueError, match="attention"):
        model_sim.simulate_model(spec, P, m=4, ctx=2048, attn_tile_m=0)


def test_sim_capacity_fallback_tiled_m_and_sensitivity_4k():
    # Capacity <= 1024 disables global flash (falls back to 2-TG kvrow, no kpref);
    # separate capacity > ctx drives scheduling; tiled sliding applies strictly to M in (4, 8).
    s = _RecordingSim(split_ogate_parallel_attn=True, sliding_tilem_s16=True, global_kpref=True)
    s.breakdown("iso_attn_indep", 4, 1024, "greedy", 1., capacity=1024)
    assert s.dispatches[-2].grid == 8 * 4 * 2  # global fallback, not 20-split flash
    s2 = _RecordingSim(sliding_tilem_s16=True)
    s2_base = _RecordingSim()
    assert s2.breakdown("iso_attn_indep", 6, 2048, "greedy", 1.) == s2_base.breakdown(
        "iso_attn_indep", 6, 2048, "greedy", 1.)
    # Capacity 4097 disables global_kpref at M=8 even when live ctx=2048.
    k0 = SelkieSim(P, global_kpref=False).breakdown("iso_attn_indep", 8, 2048, "greedy", 1., capacity=4097)
    k1 = SelkieSim(P, global_kpref=True).breakdown("iso_attn_indep", 8, 2048, "greedy", 1., capacity=4097)
    assert k1 == k0
    # Sensitivity at ctx=4096 uses baseline 20 splits (not 32).
    sens = SelkieSim(P).sensitivity(8, 4096, "greedy", 1.)
    assert sens["flash_splits"]["baseline"] == 20


def test_sparse_indexer_attention_forces_independent_kv_rows():
    from selkie.models import qwen4_35b_a3b

    spec = qwen4_35b_a3b(max_batch=2, max_verify_m=4, max_len=4096)
    summary = model_sim._summary(spec)
    op = next(op for _, section in summary.groups for op in section
              if op.kind == "SparseIndexerAttention")
    s = _RecordingSim()
    args = op, s, 4, None, 32, 4096, None, False, {}, 1., 1., False, 16
    model_sim._gpu_op(*args)
    producer, _ = s.dispatches[-2:]
    # Batch 2, M=4, KV=2, splits=32 => 2*2*4*32 = 512 groups and 33,777,664 bytes.
    assert producer.grid == 512
    assert producer.read_bytes == 33_777_664
    # Even explicit attn_tile_m=4 must not share KV across sparse tokens.
    model_sim._gpu_op(*args, attn_tile_m=4, attn_splits=32)
    forced, _ = s.dispatches[-2:]
    assert forced.grid == 512 and forced.read_bytes == 33_777_664


def test_sim_is_sdk_free():
    path = Path(sim.__file__)
    tree = ast.parse(path.read_text(), filename=str(path))
    forbidden = GPU | {"objc", "Metal", "_selkie_mtl4", "tensorflow", "torch_xla"}
    for line, target in _imports(tree, sim.__package__):
        assert forbidden.isdisjoint(target.split(".")), f"{path}:{line} imports {target}"


def test_unknown_runtime_rejected():
    with pytest.raises(ValueError, match="runtime"):
        SelkieSim(P, runtime="unknown")


@pytest.mark.parametrize("M", (1, 4, 8))
@pytest.mark.parametrize("ctx", (2048, 4096))
@pytest.mark.parametrize("domain", ("greedy", "coupled"))
def test_default_matches_explicit_mlx(M, ctx, domain):
    default, mlx = SelkieSim(P), SelkieSim(P, runtime="mlx")
    args = (M, ctx, domain, min(M, 2.5))
    for phase in ("full", "iso_moe", "iso_attn", "iso_dense", "iso_lm_head", "iso_draft"):
        assert default.breakdown(phase, *args) == mlx.breakdown(phase, *args)
        assert default.predict(phase, *args) == mlx.predict(phase, *args)
    assert default.simulate_round(*args) == mlx.simulate_round(*args)
    assert default.sensitivity(*args) == mlx.sensitivity(*args)


@pytest.mark.parametrize(("runtime", "segments"), (("m4_direct", 0), ("hybrid_icb4", 9)))
def test_single_encoder_and_graph_count(runtime, segments):
    overlay = load_metal4_overlay()
    rt = overlay["runtimes"][runtime]
    assert rt["single_encoder"] and rt["switches"] == 0 and rt["icb_segments"] == segments
    args = (8, 4096, "greedy", 2.)
    base = SelkieSim(P, runtime=runtime).simulate_round(*args)
    costly = SelkieSim(replace(P, enc_switch_us=1000.), runtime=runtime)
    assert costly.simulate_round(*args) == base
    rt["graph_us"] += 10.
    changed = SelkieSim(P, runtime=runtime, metal4_overlay=overlay).simulate_round(*args)
    for clock in ("hw_gpu_ms_per_round", "agx_gpu_ms_per_round", "wall_ms_per_round"):
        assert changed[clock] - base[clock] == pytest.approx(segments * .010)


def _check_clocks(result, hw, agx_gap, host, acceptance):
    agx = hw + agx_gap / 1000
    wall = agx + host / 1000
    assert result["hw_gpu_ms_per_round"] < result["agx_gpu_ms_per_round"] < result["wall_ms_per_round"]
    assert result["hw_gpu_ms_per_round"] == pytest.approx(hw)
    assert result["agx_gpu_ms_per_round"] == pytest.approx(agx)
    assert result["gpu_ms_per_round"] == pytest.approx(agx)
    assert result["wall_ms_per_round"] == pytest.approx(wall)
    assert result["agx_minus_hw_us"] == pytest.approx(agx_gap)
    assert result["host_us"] == pytest.approx(host)
    assert result["gpu_tok_s"] == pytest.approx(1000 * acceptance / agx)
    assert result["wall_tok_s"] == pytest.approx(1000 * acceptance / wall)


@pytest.mark.parametrize("runtime", NATIVE)
@pytest.mark.parametrize("M", (1, 4, 8))
@pytest.mark.parametrize("domain", ("greedy", "coupled"))
def test_host_gap_includes_encoding(runtime, M, domain):
    overlay = load_metal4_overlay()
    rt = overlay["runtimes"][runtime]
    args = (M, 2048, domain, min(M, 2.5))
    native = SelkieSim(P, runtime=runtime)
    result = native.simulate_round(*args)
    assert result["runtime"] == runtime
    _check_clocks(result, sum(native.breakdown("full", *args).values()), rt["agx_minus_hw_us"],
                  rt["host_us"][str(M)][domain], args[-1])
    rt["cpu_encode_us_prior"][str(M)] += 10000.
    changed = SelkieSim(P, runtime=runtime, metal4_overlay=overlay).simulate_round(*args)
    assert changed == result


@pytest.mark.parametrize("runtime", NATIVE)
def test_native_sensitivity_keeps_custom_overlay(runtime):
    overlay = load_metal4_overlay()
    rt = overlay["runtimes"][runtime]
    rt.update(agx_minus_hw_us=375., drain_us=3.312)
    sim = SelkieSim(P, runtime=runtime, metal4_overlay=overlay)
    values = sim.sensitivity(8, 2048, "greedy", 2.)
    assert values["enc_switch_us"]["delta_ms"] == 0
    assert values["graph_us"]["d_ms_dp"] == pytest.approx(rt["icb_segments"] / 1000)
    assert values["serial_drain_us"]["baseline"] == 3.312
    assert sim.simulate_round(8, 2048, "unseen", 1.)["host_us"] == rt["host_us"]["8"]["default"]


@pytest.mark.parametrize("bad", [{"barriers": -1}, {"segments": 2.5}, {"dispatches": True},
                                 {"payload_ms": float("nan")}, {"E_L": 0}])
def test_invalid_tape_rejected(bad):
    tape = dict(payload_ms=1., dispatches=200, barriers=159, segments=9, M=8)
    with pytest.raises(ValueError):
        SelkieSim(P, runtime="hybrid_icb4").simulate_tape_round(**(tape | bad))


@pytest.mark.parametrize("runtime", NATIVE)
def test_native_attention_counts_collapsed_joins_once(runtime):
    # 40 sliding winners and 8 global producer/merge pairs. The native tape
    # already excludes each eliminated launch and edge from the counts.
    args = ("iso_attn_indep", 8, 2048, "greedy", 2.)
    mlx = SelkieSim(P).breakdown(*args)
    native = SelkieSim(P, runtime=runtime).breakdown(*args)
    assert native["overhead"] == pytest.approx(56 * .1536 / 1000)
    assert native["serial_drain"] == pytest.approx(8 * 2.7925 / 1000)
    removed = 40 * (P.issue_us + P.serial_drain_us) / 1000
    assert native["joins"] == pytest.approx(mlx["joins"] + removed)


@pytest.mark.parametrize(("runtime", "segments", "graph", "agx_gap", "host"), (
    ("m4_direct", 0, 0., 285.2, 120.),
    ("hybrid_icb4", 3, 3.3, 279., 95.),
))
def test_explicit_tape_uses_supplied_counts(runtime, segments, graph, agx_gap, host):
    # Three segments on this tape exercise the override of the nine-segment shape.
    result = SelkieSim(P, runtime=runtime).simulate_tape_round(
        2.75, dispatches=200, barriers=159, segments=segments, M=8, domain="coupled", E_L=3.5)
    hw = 2.75 + (200 * .1536 + 159 * 2.7925 + segments * graph) / 1000
    _check_clocks(result, hw, agx_gap, host, 3.5)


def test_shape_score_uses_only_observed_clocks():
    shape = dict(M=4, ctx=4096, domain="coupled", E_L=2.)
    pred = SelkieSim(P, runtime="m4_direct").simulate_round(**shape)
    rows = [dict(shape, hw_gpu_ms=pred["hw_gpu_ms_per_round"] / 1.04),
            dict(shape, hw_gpu_ms=None, wall_ms=pred["wall_ms_per_round"] / .98)]
    report = fit_metal4_runtime_mape(rows, runtime="m4_direct", profile=P)
    assert report["hw_mape_pct"] == pytest.approx(4.)
    assert report["agx_mape_pct"] is None
    assert report["wall_mape_pct"] == pytest.approx(2.)


# Clock-wise medians (HW, AGX, wall) in ms over eight of sixteen blocks.
# Each row fits one shared payload from the two even direct GPU clocks.
# Odd direct and ICB blocks are held out. Wall never enters the fit.
_BLOCK_MEDIANS = (
    # out_stage3_selkie_metal4_ablation/summary.json, root_cause_ablation.full_cb
    # HW from fb0_ctr1, AGX and wall from production fb0_ctr0.
    ((3.1779739583333333, 3.457442625),
     {"m4_direct": (3.1973854166666666, 3.477125, 3.5555000000000003),
      "hybrid_icb4": (3.2645208333333335, 3.591875, 3.6659531249999997)}),
    # out_stage1_selkie_metal4_runner_v1/summary.json, widths.8.blocks
    # arm3_metal4 and arm4_icb, with gpu_ms as the hardware clock.
    ((3.276234376244247, 3.9095259999999996),
     {"m4_direct": (3.311708329420071, 3.786359375, 3.913739625),
      "hybrid_icb4": (3.2920000012381934, 3.7002707499999996, 3.7830781250000003)}),
)


@pytest.mark.parametrize(("runtime", "segments", "expected"), (
    ("m4_direct", 0, (2.44051542, .91369392, 1.08029363)),
    ("hybrid_icb4", 9, (3.76967436, 2.29763441, 2.12988749)),
))
def test_held_out_tape_mape(runtime, segments, expected):
    observations = []
    for (hw, agx), held in _BLOCK_MEDIANS:
        direct_hw = (hw + agx - .2852) / 2
        payload = direct_hw - (200 * .1536 + 159 * 2.7925) / 1000
        measured_hw, measured_agx, wall = held[runtime]
        # Historical ICB replay is a proxy for the modeled nine-segment plan.
        observations.append(dict(M=8, payload_ms=payload, dispatches=200, barriers=159,
                                 segments=segments, hw_gpu_ms=measured_hw,
                                 agx_gpu_ms=measured_agx, wall_ms=wall))
    report = fit_metal4_runtime_mape(observations, runtime=runtime)
    errors = tuple(report[key] for key in ("hw_mape_pct", "agx_mape_pct", "wall_mape_pct"))
    assert errors == pytest.approx(expected)
    assert max(errors) <= 5.
