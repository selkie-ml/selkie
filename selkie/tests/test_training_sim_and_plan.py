"""Offline training estimates, checkpoint reconstruction and multi-chip planning."""
from dataclasses import replace
import json
from math import isfinite, prod
from statistics import mean
import subprocess
import sys

import pytest

from selkie.models.synthetic import training_decoder, training_moe
from selkie import (
    OpKind, OptimizerSpec, Qwen4Config, ShardingPlan, TrainingConfig, auto_tune_training,
    build_training_graph, qwen4_35b_a3b, resolve_profile,
    simulate_training, solve_remat, train_sim,
)
from selkie.autodiff import analytical_training_flops
from selkie.cli import main
from selkie.lower.checkpointing import analyze_liveness
from selkie.lower.sharding import default_interconnect, enumerate_sharding_candidates


M5, V6 = "m5_ultra_80c", "tpu_v6e_1"
@pytest.mark.parametrize("target", [M5, "h100_sm90", V6])
def test_training_is_independent_of_device_identity(target):
    profile = resolve_profile(target)
    key = replace(profile.key, sku="anon_x", arch="opaque", backend="opaque", device_uuid="anon")
    anon = replace(profile, key=key)
    spec = training_decoder()
    cfg = TrainingConfig(batch_size=2, seq_len=512)

    def reports(p):
        return (simulate_training(spec, p, cfg), *auto_tune_training(spec, p, cfg, chips=2))

    original, renamed = reports(profile), reports(anon)
    assert len(original) > 1
    assert all(r.sku == key.sku for r in renamed)
    assert original == tuple(replace(r, sku=profile.key.sku) for r in renamed)


def test_training_accounting_and_optimizer_inventory():
    spec = training_decoder()
    cfg = TrainingConfig(batch_size=4, seq_len=512)
    graph = build_training_graph(spec, batch_size=cfg.batch_size, seq_len=cfg.seq_len)
    report = simulate_training(spec, V6, cfg)
    flops = analytical_training_flops(graph)
    assert report.model_flops == flops["total_model_flops"] == report.fwd_flops + report.bwd_flops
    assert report.opt_flops >= flops["opt_pe6_flops"]
    assert report.total_flops == report.model_flops + report.opt_flops
    assert report.remat_flops == report.remat_ms == report.comm_exposed_ms == report.comm_total_ms == 0
    assert report.step_ms == pytest.approx(sum(ms for _, ms in report.breakdown_ms))
    assert report.tok_per_s == pytest.approx(cfg.batch_size * cfg.seq_len * 1000 / report.step_ms)
    for field, attr in (("weight_bytes", "weight_bytes_per_param"), ("master_bytes", "master_bytes_per_param"),
                        ("opt_state_bytes", "state_bytes_per_param"), ("ema_bytes", "ema_bytes_per_param")):
        assert getattr(report, field) == round(sum(g.param_count * getattr(g, attr) for g in graph.optimizer_groups))
    assert report.grad_bytes == graph.total_params * 4


def test_moe_capacity_boundary():
    cfg = TrainingConfig(batch_size=16, seq_len=2048)
    peaks = {}
    for layers in (28, 29, 35, 36):
        report = simulate_training(training_moe(d_model=768, layers=layers), V6, cfg)
        peaks[layers] = report.peak_mem_bytes
        assert report.mem_budget_bytes == 31_610_959_298
    # Retaining the logical pair moves the boundary to 28/29. The
    # default top-2 emitter rebuilds it, so the physical crossing is 35/36.
    pair = 4 * 16 * 2048 * 2 * 768
    assert peaks[28] + 28 * pair == 30_797_574_144 <= report.mem_budget_bytes
    assert report.mem_budget_bytes < 31_863_105_536 == peaks[29] + 29 * pair
    assert peaks[35] == 31_209_863_168 <= report.mem_budget_bytes < 32_074_067_968 == peaks[36]


def test_liveness_and_budgeted_recomputation():
    graph = build_training_graph(training_moe(d_model=768, layers=36), batch_size=16, seq_len=2048)
    live = analyze_liveness(graph)
    assert live.live_bytes[live.peak_step] == max(live.live_bytes) == live.peak_act_bytes
    intervals = {name: (born, last) for name, born, last in live.intervals}
    for step, op in enumerate(graph.backward_ops, len(graph.forward_ops)):
        for name in op.saved:
            assert intervals[name][0] < len(graph.forward_ops) <= step <= intervals[name][1]
    cfg = TrainingConfig(batch_size=16, seq_len=2048)
    base = simulate_training(graph.spec, V6, cfg)
    assert not base.fits_mem
    for policy in ("loop_boundary", "selective_attn", "auto"):
        plan = simulate_training(graph.spec, V6, replace(cfg, remat_policy=policy))
        assert plan.peak_mem_bytes < base.peak_mem_bytes
        # Replaying only a SwiGLU gate costs time but adds no matrix FLOPs.
        assert plan.remat_plan.recompute_op_ids and plan.remat_ms > 0
        assert plan.remat_flops == analytical_training_flops(graph, plan.remat_plan)["remat_matmul_flops"]
        assert plan.remat_ms == pytest.approx(plan.remat_plan.extra_ms)
        if policy == "auto":
            assert plan.fits_mem
            assert plan.remat_plan == solve_remat(graph, V6)
        if policy == "loop_boundary":
            assert {"l0.out", "l1.out"} <= set(plan.remat_plan.checkpoint_tensors)
    # The top-2 pair is already rebuilt and the protected router pins its input.
    moe = solve_remat(graph, V6, policy="selective_moe")
    assert not moe.recompute_op_ids and moe.saved_act_bytes == base.remat_plan.saved_act_bytes
    selective = solve_remat(graph, V6, policy="selective_attn")
    best = solve_remat(graph, V6, policy="auto", act_budget_bytes=selective.peak_act_bytes)
    assert best.peak_act_bytes <= selective.peak_act_bytes < live.peak_act_bytes
    assert best.extra_ms <= selective.extra_ms + 1e-9
    impossible = solve_remat(graph, V6, policy="auto", act_budget_bytes=1)
    assert not dict(impossible.segments)["fits"]
    assert 1 < impossible.peak_act_bytes <= best.peak_act_bytes


def test_checkpoint_plan_is_bound_to_graph_dimensions_and_sharding():
    spec = training_moe(d_model=768, layers=36)
    cfg = TrainingConfig(batch_size=16, seq_len=2048)
    plain = simulate_training(spec, V6, cfg)
    assert not plain.fits_mem
    small = solve_remat(build_training_graph(spec, batch_size=1, seq_len=8), V6, policy="none")
    with pytest.raises(ValueError, match="checkpoint plan"):
        simulate_training(spec, V6, cfg, remat=small)

    graph = build_training_graph(spec, batch_size=16, seq_len=2048)
    plan = solve_remat(graph, V6, policy="none")
    assert simulate_training(spec, V6, cfg, remat=plan) == plain
    with pytest.raises(ValueError, match="checkpoint plan"):
        simulate_training(spec, V6, cfg, remat=replace(plan, peak_act_bytes=1))
    with pytest.raises(ValueError, match="checkpoint plan"):
        simulate_training(training_moe(d_model=768, layers=3), V6, cfg, remat=plan)
    shard = ShardingPlan(dp=2)
    custom = solve_remat(graph, V6, sharding=shard, act_budget_bytes=plan.peak_act_bytes // 3)
    assert simulate_training(spec, V6, cfg, sharding=shard, remat=custom).remat_plan == custom
    for other in (ShardingPlan(), ShardingPlan(tp=2), ShardingPlan(fsdp=2)):
        with pytest.raises(ValueError, match="checkpoint plan"):
            simulate_training(spec, V6, cfg, sharding=other, remat=custom)


def test_deltanet_boundary_lifetimes_and_replay():
    graph = build_training_graph(qwen4_35b_a3b(), batch_size=1, seq_len=2048)
    saves = train_sim._saved_bytes(graph)
    live = analyze_liveness(graph)
    intervals = {name: (born, last) for name, born, last in live.intervals}
    reverse = {op.fwd_op_id: k for k, op in enumerate(graph.backward_ops, len(graph.forward_ops))}
    deltas = [(i, op) for i, op in enumerate(graph.forward_ops) if op.op is OpKind.GatedDeltaNet]
    assert len(deltas) == 30
    assert sum(saves[op.outputs[0].name] for _, op in deltas) == 2_013_265_920
    plain = solve_remat(graph, V6, policy="none")
    selective = solve_remat(graph, V6, policy="selective_attn")
    for i, op in deltas:
        name = "internal." + op.outputs[0].name
        assert intervals[name] == (i, reverse[op.op_id])
        assert name in plain.checkpoint_tensors
        assert name in selective.checkpoint_tensors
        assert op.op_id not in selective.recompute_op_ids
    assert plain.peak_act_bytes == live.peak_act_bytes
    assert selective.saved_act_bytes < plain.saved_act_bytes
    assert selective.peak_act_bytes < plain.peak_act_bytes


def test_deltanet_partial_chunks_round_up_on_each_context_rank():
    spec = qwen4_35b_a3b(Qwen4Config.tiny(max_len=130))
    cfg = TrainingConfig(seq_len=130)
    # Three global chunks. Each half of the sequence needs two chunks.
    extra = 3 * 4 * 4 * 8 * 16  # layers × FP32 bytes × heads × key × value
    base = simulate_training(spec, V6, cfg)
    tensor = simulate_training(spec, V6, cfg, sharding=ShardingPlan(tp=2))
    context = simulate_training(spec, V6, cfg, sharding=ShardingPlan(cp=2))
    assert tensor.act_peak_bytes * 2 == base.act_peak_bytes
    assert context.act_peak_bytes * 2 == base.act_peak_bytes + extra
    assert context.remat_plan.saved_act_bytes * 2 == base.remat_plan.saved_act_bytes + extra


def test_solver_registrations_are_idempotent_and_reject_rebinding():
    for register, args in (
        (train_sim._register_remat_solver, (solve_remat,)),
        (train_sim._register_auto_tuner, (train_sim._auto_tuner,)),
        (train_sim._register_sharding_solver,
         (train_sim._sharding_solver, default_interconnect, train_sim._valid)),
    ):
        register(*args)
        for i in range(len(args)):
            with pytest.raises(RuntimeError, match="already registered"):
                register(*args[:i], lambda: None, *args[i + 1:])
            register(*args)


def test_explicit_single_chip_overrides_profile_mesh():
    profile = resolve_profile("tpu_v6e_4")
    link = default_interconnect(profile)
    assert link.chips == 4 and link.mesh == profile.tpu.mesh
    assert default_interconnect(profile, 1).mesh == (1,)
    assert default_interconnect(profile, mesh=(2,)).chips == 2
    with pytest.raises(ValueError, match="chip count"):
        default_interconnect(profile, 1, mesh=(2, 2))
    cfg = TrainingConfig(seq_len=128)
    spec = training_decoder()
    assert auto_tune_training(spec, profile, cfg)[0].chips == 4
    assert auto_tune_training(spec, profile, cfg, chips=1)[0].chips == 1
    with pytest.raises(ValueError, match="chip count"):
        auto_tune_training(spec, profile, cfg, chips=1, interconnect=link)


def test_chip_factorization_and_collectives():
    spec = training_moe(d_model=768, layers=28)
    cfg = TrainingConfig(batch_size=8, seq_len=512)
    graph = build_training_graph(spec, batch_size=cfg.batch_size, seq_len=cfg.seq_len)
    candidates = enumerate_sharding_candidates(graph, 8, allow_offload=False)
    assert candidates
    for p in candidates:
        assert prod((p.dp, p.fsdp, p.tp, p.ep, p.pp, p.cp)) == 8
        assert 12 % p.tp == 48 % p.ep == 128 % p.ep == 0
        assert not p.offload_ema_to_host
    profile = resolve_profile("tpu_v6e_4")
    link = default_interconnect(profile, 4)
    assert link.mesh == profile.tpu.mesh
    assert link.intra_bw_gbs == profile.tpu.ici_bw_gbs
    assert link.intra_latency_us == profile.tpu.ici_latency_us
    fast = simulate_training(spec, profile, cfg, sharding=ShardingPlan(dp=4), interconnect=link)
    slow = simulate_training(spec, profile, cfg, sharding=ShardingPlan(dp=4),
                             interconnect=replace(link, intra_bw_gbs=1., overlap_eff=0.))
    assert 0 <= fast.comm_exposed_ms <= fast.comm_total_ms < slow.comm_total_ms
    assert slow.step_ms > fast.step_ms


def _check_frontier(reports, chips):
    for r in reports:
        assert r.chips == chips and r.fits_mem and 0 < r.peak_mem_bytes <= r.mem_budget_bytes
        assert isfinite(r.step_ms) and r.step_ms > 0
    for left, right in zip(reports, reports[1:]):
        assert left.step_ms < right.step_ms and left.peak_mem_bytes > right.peak_mem_bytes


# Group targets by model while its training graph is still in the planner's cache.
@pytest.mark.parametrize("model", [512, 768, 1024, 1536, 2048, "qwen4_35b_a3b",
                                    "llama3_8b", "qwen3_30b_a3b", "qwen4_mtp"], scope="module")
@pytest.mark.parametrize("target,chip_counts", [
    (M5, (1,)), ("a100_sm80", (1, 8, 64)), ("h100_sm90", (1, 8, 64)),
    ("b200_sm100", (1, 8, 64)), ("tpu_v5e_1", (1, 4, 16, 64)), (V6, (1, 4, 16, 64)),
])
def test_training_across_models_and_chip_counts(model, target, chip_counts, reference_model):
    cfg = TrainingConfig(batch_size=1, seq_len=128)
    spec = training_decoder(d_model=model) if isinstance(model, int) else reference_model(model)
    for chips in chip_counts:
        plain = simulate_training(spec, target, cfg, sharding=ShardingPlan(cp=chips))
        assert plain.chips == chips and plain.step_ms > 0 and plain.peak_mem_bytes > 0
        reports = auto_tune_training(spec, target, cfg, chips=chips)
        if plain.fits_mem or chips == 64:
            assert reports
        if plain.fits_mem:
            assert reports[0].step_ms <= plain.step_ms
        _check_frontier(reports, chips)


def test_partitioned_storage_and_communication():
    spec = training_moe()
    cfg = TrainingConfig(batch_size=8, seq_len=512)

    def run(p, config=cfg):
        return simulate_training(spec, V6, config, sharding=p)

    base = run(ShardingPlan())
    one, two, three = [run(ShardingPlan(fsdp=2, zero_stage=i)) for i in (1, 2, 3)]
    assert one.master_bytes == two.master_bytes == three.master_bytes == base.master_bytes // 2
    # FSDP shards only FSDP-sharded tensors; replicated Muon/expert parameters remain whole.
    assert one.grad_bytes == base.grad_bytes and base.grad_bytes // 2 < two.grad_bytes == three.grad_bytes < base.grad_bytes
    assert one.weight_bytes == two.weight_bytes == base.weight_bytes and base.weight_bytes // 2 < three.weight_bytes < base.weight_bytes
    # AdamW shards the repeated projection matrices across these ranks.
    adam = replace(cfg, opt=OptimizerSpec(kind="adamw"))
    hoisted = run(three.sharding_plan, adam)
    unhoisted = run(replace(three.sharding_plan, hoist_loop_fsdp=False), adam)
    assert unhoisted.comm_total_ms > hoisted.comm_total_ms
    offloaded = run(ShardingPlan(offload_ema_to_host=True))
    assert offloaded.ema_bytes == 0
    assert offloaded.peak_mem_bytes == base.peak_mem_bytes - base.ema_bytes
    assert offloaded.opt_ms > base.opt_ms
    tp = ShardingPlan(tp=2)
    assert run(tp).comm_total_ms > run(tp, replace(cfg, opt=OptimizerSpec(kind="adamw"))).comm_total_ms
    assert run(ShardingPlan(ep=2)).comm_total_ms > 0
    pp = run(ShardingPlan(pp=2), replace(cfg, micro_batches=4))
    assert pp.sharding_plan.pp_bubble_frac == pytest.approx(1/5)
    # The vocabulary feature tower runs once per microbatch.
    micro = build_training_graph(spec, batch_size=2, seq_len=cfg.seq_len)
    assert pp.model_flops == 4*analytical_training_flops(micro)["total_model_flops"]
    assert pp.step_ms == pytest.approx(sum(t for _, t in pp.breakdown_ms))


def test_tuner_rejects_impossible_memory_and_searches_microbatches():
    spec = training_moe(d_model=768, layers=36)
    cfg = TrainingConfig(batch_size=16)
    assert not auto_tune_training(spec, V6, replace(cfg, hbm_headroom_frac=.01))
    reports = auto_tune_training(spec, V6, cfg, remat_policies=("none",), allow_offload=False)
    assert reports and all(r.micro_batches > 1 for r in reports)
    _check_frontier(reports, 1)


def test_training_cli():
    output = subprocess.check_output(
        [sys.executable, "-m", "selkie", "train-sim", "training_moe", "--target", V6,
         "--batch-size", "16", "--seq-len", "2048", "--json"], text=True)
    report = json.loads(output)
    assert report["sku"] == V6 and report["chips"] == 1
    assert report["batch_size"] == 16 and report["seq_len"] == 2048
    assert report["step_ms"] > 0 and report["fits_mem"]


def test_training_cli_options(capsys):
    args = ["train-sim", "training_moe", "--target", V6, "--batch-size", "2", "--json"]
    assert main([*args, "--chips", "2", "--remat", "none"]) == 0
    assert json.loads(capsys.readouterr().out)["chips"] == 2
    assert main([*args, "--auto-tune", "--remat", "auto"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["best"] == data["pareto_frontier"][0]
    assert main([*args, "--chips", "0"]) == 1
    assert "--chips" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("options,expected", [((), 4), (("--chips", "1"), 1)])
@pytest.mark.parametrize("tune", [False, True])
def test_training_cli_profile_mesh_and_selective(capsys, options, expected, tune):
    args = ["train-sim", "training_moe", "--target", "tpu_v6e_4", "--seq-len", "128",
            "--remat", "selective", *options]
    if tune:
        args.append("--auto-tune")
    assert main([*args, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    report = data["best"] if tune else data
    assert report["chips"] == expected and report["remat_plan"]["policy"] == "selective"
    assert main(args) == 0
    assert f"on {expected} ×" in capsys.readouterr().out
