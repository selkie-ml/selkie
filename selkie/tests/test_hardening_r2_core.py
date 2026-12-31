"""Regression tests for core verification, reference execution and deployment admission."""

import json
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block

from selkie import cli, dsl, lower_overlay_to_target, optimize, resolve_profile, simulate_model
from selkie.contracts import VerificationError
from selkie.ir import LayerVisit, ModelSpec, OpNode, StateSlot, TensorSpec, WeightPack, WeightSpec
from selkie.lower import execution_plan as ep
from selkie.models import Qwen4Config, shortlist_decoder, sparse_decoder, qwen4_35b_a3b, qwen4_mtp
from selkie.numpy_ref import _slot_dtype, eval_numpy, eval_op
from selkie.ops import OpKind
from selkie.pack import _pack, repack_weights
from selkie.sim import SelkieSim, TpuStage
from selkie.target import CalibrationCoeffs, replace_profile_consistent
from selkie.tests.test_hardening_core_verifier import _PackArena, _pack_model
from selkie.verifier import verify_execution_plan_static_isolation, verify_model_spec


# Simulation, calibration, schedule and evidence admission


def test_cost_overlapping_concurrent_regions_rejected():
    from selkie.regions import View

    model = _row_model(*(_row_norm(k, (1, 2, 2)) for k in "abc"))
    regions = tuple(
        dsl.SyncContract("a" + other, "concurrent_region", ("a",), (other,),
                         views=(View("a", 0, 16), View(other, 0, 16)))
        for other in ("b", "c"))
    for edge in regions:
        overlay = dsl.DeploymentOverlay(sync_contracts=(edge,))
        assert simulate_model(model, "m5u", ctx=8, overlay=overlay).gpu_ms_per_round > 0
    overlap = dsl.DeploymentOverlay(sync_contracts=regions)
    with pytest.raises(VerificationError):
        dsl.verify_overlay_structure(model, overlap)
    with pytest.raises(ValueError):
        simulate_model(model, "m5u", ctx=8, overlay=overlap, overlap_rho=1)


def test_cost_same_q4_override_preserves_scale_precision_and_admission():
    profile = replace_profile_consistent(resolve_profile("m5u"), ram_bytes=1_250_000_000)
    model = qwen4_mtp()
    packs = tuple(replace(pack, weights=tuple(replace(w, scale_dtype="float32")
                                              for w in pack.weights))
                  for pack in model.weight_packs)
    model = replace(model, weight_packs=packs)
    overlay = dsl.DeploymentOverlay()
    baseline = simulate_model(model, profile, overlay=overlay)
    same = simulate_model(model, profile, overlay=overlay, codec_override="q4_g64")
    assert same.peak_ram_bytes == baseline.peak_ram_bytes
    assert not same.fits_ram and not baseline.fits_ram
    assert same.dense == pytest.approx(baseline.dense)


def test_cost_pruning_requires_quality_budget_and_preserves_draft_law():
    model, draft = sparse_decoder(), qwen4_mtp()
    exact = dsl.DeploymentOverlay()
    budget = dsl.PrecisionContract(mode="opt_in_quality_gated", max_delta_mbpb=1.)
    allowed = replace(exact, precision=budget)
    assert simulate_model(model, "m5u", m=4, moe_prune="fast", overlay=allowed).moe > 0
    assert simulate_model(model, "m5u", m=4, moe_prune="fast").moe > 0
    with pytest.raises(ValueError, match="precision|budget"):
        simulate_model(model, "m5u", m=4, moe_prune="fast", overlay=exact)
    with pytest.raises(ValueError, match="draft"):
        simulate_model(draft, "m5u", m=4, moe_prune="fast", overlay=allowed)


def test_cost_offline_device_keys_separate_probe_and_calibration():
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.probe import SyntheticProbeDriver, probe

    a, b = (resolve_profile(reference_hw_knowledge(name))
            for name in ("m4_max_40c", "tesla_t4_sm75"))
    assert a.key != b.key
    for profile in (a, b):
        assert probe(SyntheticProbeDriver(profile)).resolved_schedule_arch == profile.resolved_schedule_arch
    with pytest.raises(ValueError):
        SelkieSim(b, CalibrationCoeffs(a.key))


@pytest.mark.parametrize("margin", [-16, 16])
def test_cost_tpu_attention_reservation_counts_against_live_memory(margin):
    model = stencil_block(max_len=64)
    profile = resolve_profile("v6e")
    tile = dsl.AttentionTileContract("l0.attention", 4, 2)
    base = dsl.DeploymentOverlay(batch=dsl.BatchTopology(1, 4), attention_tiles=(tile,))
    assert simulate_model(model, profile, ctx=64, overlay=base).fits_ram
    overlay = replace(base, attention_tiles=(replace(tile, sram_bytes=profile.shared_bytes + margin),))
    with pytest.raises(ValueError):
        lower_overlay_to_target(model, overlay, profile, ctx=64)
    with pytest.raises(ValueError):
        simulate_model(model, profile, ctx=64, overlay=overlay)


def test_cost_sync_delta_uses_runtime_adjusted_hardware():
    from selkie.sim import apply_metal4_overlay

    model, profile = stencil_block(), resolve_profile("m5u")
    edge = dsl.SyncContract("chain", "sram_chain", ("l0.q",), ("l0.key",), state_bytes=4096)
    overlay = dsl.DeploymentOverlay(sync_contracts=(edge,))
    adjusted = apply_metal4_overlay(profile, "m4_direct")[0]
    base = simulate_model(model, profile, runtime="m4_direct", overlay=overlay)
    again = simulate_model(model, adjusted, runtime="m4_direct", overlay=overlay)
    assert base.overheads == pytest.approx(again.overheads)


def test_cost_tpu_architecture_caps_vmem():
    profile = replace_profile_consistent(resolve_profile("v5e"), shared_bytes=24 << 20)
    engine = SelkieSim(profile)
    stage = TpuStage("test", 1, 0, 0, 20 << 20, 0, "", 0, "", 1, 1)
    assert not engine.check_tpu_guardrails(stage).passed
    with pytest.raises(ValueError):
        engine.tpu_stage_cost(stage)


@pytest.mark.parametrize("patch", [{"mode": "synthetic"}, {"failure_reasons": ["failed"]},
                                    {"error": "failed"}])
def test_cost_cuda_receipt_rejects_contradictory_live_evidence(patch):
    from selkie.hw_knowledge import hw_from_cuda_stage1_receipt
    from selkie.tests.test_hw_knowledge import _t4_receipt

    with pytest.raises(ValueError):
        hw_from_cuda_stage1_receipt(_t4_receipt() | patch)


def test_cost_nvidia_table_nested_mutation_is_isolated():
    from selkie.schedule import load_nvidia_table, load_v4

    table = load_nvidia_table("sm80")
    splits = table["profiles"]["a100_sm80"]["flash_splits"]
    original = splits[0]
    try:
        table["has_pdl"] = True
        splits[0] = 1
        fresh = load_nvidia_table("sm80")
        assert fresh["has_pdl"] is False
        assert fresh["profiles"]["a100_sm80"]["flash_splits"][0] == original
        assert load_v4("a100_sm80").flash_splits == original
    finally:
        table["has_pdl"] = False
        splits[0] = original


@pytest.mark.parametrize("field", ["split_k", "read_bytes", "buffers"])
def test_cost_tpu_dedup_checks_integer_types_before_reuse(field):
    engine = SelkieSim(resolve_profile("v6e"))
    stage = TpuStage("test", 1, 0, 0, 256, 0, "", 0, "", 1, 1)
    invalid = replace(stage, **{field: True})
    assert len(engine.prepare_tpu_stages((stage, stage))) == 2
    with pytest.raises(ValueError):
        engine.prepare_tpu_stages((stage, invalid))


@pytest.mark.parametrize("calibrated", [True, False])
def test_cost_attention_calibration_matches_both_paths(calibrated):
    model, profile = sparse_decoder(), resolve_profile("m5u")

    def attention(family=None, beta=1.):
        coeffs = CalibrationCoeffs(profile.key, family_beta=((family, beta),)) if family else None
        return simulate_model(model, profile, m=4, use_calibrated_draft=calibrated,
                              coeffs=coeffs).attention

    # Dispatch issue time remains fixed when the resource envelope changes.
    low, base, high = attention("attn", .75), attention(), attention("attn", 1.25)
    assert low < base < high
    assert high - base == pytest.approx(base - low)
    assert high == pytest.approx(attention("attention", 1.25))


def test_cost_concurrent_pair_requires_hardware_epochs():
    profile = resolve_profile("m5u")
    hw = profile.knowledge
    serial = replace(profile, hw=replace(hw, sync=replace(hw.sync, has_concurrent_epochs=False)))
    model = sparse_decoder(tiny=True)
    hinted = simulate_model(model, serial, concurrent_pairs=(("l0.key", "l0.value"),))
    assert hinted == simulate_model(model, serial)


@pytest.mark.parametrize("payload", ["<node><unclosed>", "<trace/>"])
def test_invalid_xml_rejected_before_device_probe(tmp_path, monkeypatch, capsys, payload):
    from selkie import model_sim

    def unexpected_probe(*args, **kwargs):
        pytest.fail("profile resolution must wait until XML has valid counter samples")

    path = tmp_path / "trace.xml"
    path.write_text(payload, encoding="utf-8")
    monkeypatch.setattr(model_sim, "resolve_profile", unexpected_probe)
    assert cli.main(["profile", str(path), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("metal", [False, True])
@pytest.mark.parametrize("explicit,embedded", [
    ("hot_isolated_invalid", "in_situ_whole_graph"),
    ("in_situ_whole_graph", "hot_isolated_invalid"),
    ("cold_flushed_micro", "in_situ_whole_graph"),
])
def test_profile_refuses_conflicting_capture_mode(tmp_path, capsys, metal, explicit, embedded):
    record = dict(op_name="attn", kernel_family="attn", capture_mode=embedded, gpu_us=5300.)
    if metal:
        record["counters"] = {}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    args = ["profile", str(path), "--target", "m5_ultra_80c", "--multistream",
            "--calibrate", "--json"]
    assert cli.main([*args, "--capture-mode", explicit]) == 1
    assert "capture" in json.loads(capsys.readouterr().out)["error"].lower()
    assert cli.main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["report"]["records"][0]["capture_mode"] == embedded
    if embedded == "hot_isolated_invalid":
        assert payload["mirage_rejected_for_calibration"] == 1
        assert not payload["calibration"]["accepted"]


@pytest.mark.parametrize("payload", ['{"counters":[],"gpu_us":1}', '[null]'])
def test_profile_malformed_json_record_is_structured_error(tmp_path, capsys, payload):
    path = tmp_path / "trace.json"
    path.write_text(payload, encoding="utf-8")
    assert cli.main(["profile", str(path), "--target", "m5_ultra_80c", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]


# Logical verification and NumPy row isolation


def _row_op(op, inputs, outputs, weights=(), reads=(), writes=(), **attrs):
    return OpNode(outputs[0].name, op, inputs, outputs, weights, reads, writes,
                  attrs=tuple(sorted(attrs.items())))


def _row_model(*ops, batch=1, rows=2, weights=(), state=(), version=1):
    return ModelSpec("rows", 4, 2, batch, 8, rows, (WeightPack(0, "head_embed", weights),),
                     state, (), (), ops, schema_version=version)


def _row_norm(name, shape, weights=()):
    return _row_op(OpKind.RMSNorm, ("x",), (TensorSpec(name, "f32", shape),), weights,
                   dim=shape[-1], eps=1e-6, per_head=False, rot128=False, defer_peak=False)


def _row_pick(shape, inputs=("x",), temperature=0.):
    return _row_op(OpKind.StochasticSelect, inputs, (TensorSpec("ids", "i32", shape),),
                   mode="gumbel_coupled" if temperature else "greedy", temperature=temperature, top_p=1.)


def _row_commit(shape, slot, *values):
    return _row_op(OpKind.TreeVerifyCommit,
                   ("ids", "tokens", "ancestors", "active_M", "position", *values),
                   (TensorSpec("out", "i32", shape),), writes=(slot,), coupled=False, max_M=shape[1])


def test_join_cannot_reduce_a_normalized_batch_into_verification_rows():
    norm = _row_norm("h", (2, 2, 2, 4))
    join = _row_op(OpKind.JoinReduce, ("h",), (TensorSpec("scores", "f32", (2, 2, 4)),),
                   fanin=2, mode="tree", slots=1)
    hist = StateSlot("hist", (2, 8), "i32", "token_hist", "episode", "append")
    model = _row_model(norm, join, _row_pick((2, 2), ("scores",)),
                       _row_commit((2, 2), "hist", "ids"), batch=2, state=(hist,))
    with pytest.raises(VerificationError):
        verify_model_spec(model)


def test_join_runtime_checks_external_partial_axes():
    join = _row_op(OpKind.JoinReduce, ("x",), (TensorSpec("s", "f32", (2, 2, 4)),),
                   fanin=2, mode="tree", slots=1)
    with pytest.raises(ValueError):
        eval_op(join, {"x": np.ones((2, 2, 2, 4), "f")})
    pair = replace(join, inputs=("x", "q"))
    x = np.arange(16, dtype="f").reshape(2, 2, 4)
    np.testing.assert_allclose(eval_op(pair, {"x": x, "q": x})["s"], 2 * x, rtol=1e-5)


@pytest.mark.parametrize("kind", [OpKind.GatedLowRankMix, OpKind.RMSNorm, OpKind.GQAAttention])
def test_gate_cannot_broadcast_verification_rows_onto_heads(kind):
    x = np.ones((2, 2, 2, 1), "f")
    q = np.zeros((2, 2, 1), "f")
    y = (TensorSpec("y", "f32", x.shape),)
    if kind is OpKind.GatedLowRankMix:
        node = _row_op(kind, ("x", "q"), y, ("w", "w"), rank=1, act="sigmoid", residual_blend=False)
    elif kind is OpKind.RMSNorm:
        node = _row_op(kind, ("x", "q"), y, dim=1, eps=1e-6, per_head=False, rot128=False,
                       defer_peak=False, scale_offset=0., group_size=0, gate="sigmoid", bf16_before_scale=False)
    else:
        node = _row_op(kind, ("x", "k", "v", "position", "ancestors", "active_M", "q"), y,
                       H=2, KV=1, HD=1, window=0, rel=False, sinks=False, o_gate=True,
                       tree=True, kv_codec="bf16")
    model = _row_model(node, batch=2, version=2, weights=(WeightSpec("w", (1, 1), "f32"),))
    inputs = dict(x=x, q=q, k=np.zeros_like(q), v=np.ones_like(q), active_M=2, position=0, ancestors=[-1, 0])
    weights = {"w": np.zeros((1, 1), "f")}
    eval_numpy(model, weights, dict(inputs, q=np.zeros_like(x)), {})
    with pytest.raises(ValueError):
        eval_numpy(model, weights, inputs, {})


def test_execution_slot_for_model_weight_cannot_be_reclassified_as_scratch():
    model = shortlist_decoder(tiny=True, max_verify_m=1, max_len=8)
    plan = lower_overlay_to_target(model, dsl.DeploymentOverlay(), resolve_profile("m5u"), ctx=8).execution_plan
    slots = list(plan.slots)
    weight = next(s for s in slots if s.storage is ep.StorageClass.WEIGHT_RO)
    slots[weight.slot_id] = replace(weight, storage=ep.StorageClass.SCRATCH_TEMP, wipe_on_exit=True)
    clear = ep.EpochStep(len(plan.epochs), False, ep.BarrierKind.NONE, (),
                         (ep.FillNode("clear_weight", weight.slot_id, 0, weight.nbytes),))
    with pytest.raises(VerificationError):
        ep.build_execution_plan(1, slots, plan.epochs + (clear,), plan.kernels, rcb_slot=plan.rcb_slot,
                                out_slot=plan.out_slot, physical=plan.physical)


def test_weight_missing_from_execution_slots_is_rejected():
    model = shortlist_decoder(tiny=True, max_verify_m=1, max_len=8)
    plan = lower_overlay_to_target(model, dsl.DeploymentOverlay(), resolve_profile("m5u"), ctx=8).execution_plan
    weight = next(s for s in plan.slots if s.storage is ep.StorageClass.WEIGHT_RO)
    slots = tuple(s for s in plan.slots if s is not weight)
    with pytest.raises(VerificationError):
        verify_execution_plan_static_isolation(replace(plan, slots=slots))


def test_hyperconnection_init_requires_an_external_feature_axis():
    init = _row_op(OpKind.HyperConnection, ("x",), (TensorSpec("y", "f32", (1, 2, 2)),),
                   C=2, d=1, mode="init", rank=1)
    model = _row_model(init, version=2)
    x = np.array([[3., 7.]])
    good = eval_numpy(model, {}, dict(x=x[..., None], active_M=2), {})
    np.testing.assert_allclose(good["y"], [[[3., 3.], [7., 7.]]], rtol=1e-5)
    with pytest.raises(ValueError):
        eval_numpy(model, {}, dict(x=x, active_M=2), {})


def test_sibling_epoch_cannot_cross_intervening_conflicting_state_write():
    def cell(name, key):
        return _row_op(OpKind.RecurrentCell, ("x", "ancestors", "active_M"),
                       (TensorSpec(name, "f32", (1, 2, 1)),), ("w", "w"), (key,), (key,),
                       kind="ssm", state_dim=1)

    keys = ("first", "second")
    slots = tuple(StateSlot(k, (1, 1), "f32", "recurrent", "round_temp", "clear_each_round") for k in keys)
    ops = (cell("a", "first"), cell("b", "second"), cell("c", "second"))
    visit = LayerVisit(0, 0, None, ops, keys, keys, (("a", "c"),))
    pack = WeightPack(0, "shared_block", (WeightSpec("w", (1, 1), "f32"),))
    model = ModelSpec("test", 4, 1, 1, 8, 2, (pack,), slots, (), (visit,), ())
    verify_model_spec(replace(model, visits=(replace(visit, sibling_epochs=(("a", "b"),)),)))
    with pytest.raises(VerificationError):
        verify_model_spec(model)


def test_delta_history_cannot_be_reset_while_sequence_length_advances():
    delta = _row_op(OpKind.GatedDeltaNet, ("x", "q", "k", "ancestors", "active_M"),
                    (TensorSpec("y", "f32", (1, 2, 1)), TensorSpec("j", "f32", (1, 2, 3))),
                    ("w", "w"), ("mem",), H_k=1, H_v=1, D_k=1, D_v=1, eps=1e-6, chunk_c=2, tree=True)
    slots = (StateSlot("mem", (1, 1, 1, 1), "f32", "delta_state", "round_temp", "clear_each_round"),
             StateSlot("length", (1, 1), "i32", "sequence_length", "episode", "advance_length"))
    ids = _row_op(OpKind.RegionEpoch, ("tokens",), (TensorSpec("ids", "i32", (1, 2)),),
                  disjoint_effects=True, mode="serial")
    model = _row_model(delta, ids, _row_commit((1, 2), "length"), weights=(WeightSpec("w", (1,), "f32"),),
                       state=slots, version=2)
    with pytest.raises(VerificationError):
        verify_model_spec(model)


def test_shortlist_cannot_substitute_float_features_for_explicit_draws():
    model = _row_model(_row_pick((1, 1), ("x", "q", "rng"), 1.), rows=1)
    inputs = dict(x=np.zeros((1, 1, 2)), q=np.array([[[.8, .2]]]), rng=np.array([[[.1, .1, .1, .9]]]))
    with pytest.raises(ValueError):
        eval_numpy(model, {}, inputs, {})


def test_normalization_decodes_packed_fp8_weights():
    model = _row_model(_row_norm("y", (1, 1, 1), ("w",)), rows=1,
                       weights=(WeightSpec("w", (1,), "fp8_e4m3fn"),))
    inputs = dict(x=np.ones((1, 1, 1), "f"))
    actual = eval_numpy(model, {"w": np.array([56], "u1")}, inputs, {})
    expected = eval_numpy(model, {"w": np.ones(1, "f")}, inputs, {})
    np.testing.assert_allclose(actual["y"], expected["y"], rtol=1e-5)


def test_gumbel_promotes_half_logits_before_temperature_division():
    model = _row_model(_row_pick((1, 1), ("x", "rng"), 1e-6), rows=1)
    x = np.array([[[1., 2., 0., 0.]]], "f2")
    with np.errstate(over="raise"):
        result = eval_numpy(model, {}, dict(x=x, rng=np.full(x.shape, .5)), {})
    assert result["ids"].item() == 1


def _zero_round_buffers(model):
    weights = {w.name: np.zeros(w.shape, "f") for pack in model.weight_packs for w in pack.weights}
    state = {s.name: np.zeros(s.shape, _slot_dtype(s)) for s in model.state_slots}
    return weights, state


def test_fifo_widens_byte_tokens_before_adding_sentinel_offset():
    model = shortlist_decoder(tiny=True, max_batch=2, max_verify_m=1, max_len=16)
    weights, state = _zero_round_buffers(model)
    inputs = dict(tokens=np.array([[255], [0]], np.uint8), position=0, active_M=1, ancestors=[-1])
    eval_numpy(model, weights, inputs, state)
    np.testing.assert_array_equal(state["cursor"][:, 0], [1, 1])
    np.testing.assert_array_equal(state["fifo"][:, 0], [256, 1])


def test_recurrent_only_commit_enforces_max_len_atomically():
    model = qwen4_35b_a3b(Qwen4Config.tiny(layers=1, max_batch=2, max_len=2, max_verify_m=1))
    weights, state = _zero_round_buffers(model)
    inputs = dict(tokens=np.zeros((2, 1), "i"), active_M=1, ancestors=[-1])
    for position in range(model.max_len):
        eval_numpy(model, weights, dict(inputs, position=position), state)
    np.testing.assert_array_equal(state["target.lengths"], [[2], [2]])
    snapshot = {key: value.copy() for key, value in state.items()}
    with pytest.raises(ValueError):
        eval_numpy(model, weights, dict(inputs, position=model.max_len), state)
    for key in state:
        np.testing.assert_array_equal(state[key], snapshot[key])


# Static packing, numerical fences, and optimizer admission.


def test_reused_loader_buffer_does_not_alias_static_weights():
    buf = np.empty((1, 64), "f4")

    def load(name):
        buf.fill(1 if name == "left" else 2)
        return buf

    model = _pack_model(*(WeightSpec(name, buf.shape, "f32") for name in ("left", "right")))
    arena = _PackArena()
    repack_weights(model, load, None, arena)
    buf.fill(3)
    for name, value in (("left", 1), ("right", 2)):
        assert not np.shares_memory(arena[name][0], buf)
        np.testing.assert_allclose(arena[name][0], value, rtol=1e-5)


def test_conv_clip_large_finite_rows_keep_direction():
    from selkie.numeric import conv_clip

    rows = np.array([[1e20, 0], [3e37, -4e37], [0, 0]], "f4")
    np.testing.assert_allclose(conv_clip(rows, 1.), [[1, 0], [.6, -.8], [0, 0]], atol=.005)


def test_q4_recovers_subnormal_half_scale():
    from selkie.pack import pack_q4_g64, unpack_q4_g64

    x = np.resize(np.array([0, 7 * 2.**-24], "f4"), 64)
    np.testing.assert_allclose(unpack_q4_g64(*pack_q4_g64(x)), x, atol=1e-12, rtol=1e-5)


@pytest.mark.parametrize("affine", [False, True])
def test_q4_checks_actual_decoded_values_in_unsampled_groups(affine):
    model = _pack_model(WeightSpec("q4", (128, 64), "q4_g64", 64))
    words = np.zeros((128, 8), "u4")
    scales = np.ones((128, 1), "f4")
    scales[17] = np.finfo("f4").max / (16 if affine else 1)
    shard = (words, scales)
    if affine:
        biases = np.zeros_like(scales)
        biases[17] = np.finfo("f4").max
        shard += (biases,)
    # With all-zero codes the extreme finite metadata is legitimate.
    repack_weights(model, {"q4": shard}, None, _PackArena())
    words[17, 3] = 0xf0000000
    arena = _PackArena()
    with pytest.raises(ValueError, match="Q4"):
        repack_weights(model, {"q4": shard}, None, arena)
    assert not getattr(arena, "sealed", False)


def test_nvfp4_expert_global_scale_storage_and_ownership():
    from selkie.model_sim import weight_nbytes

    weight = WeightSpec("down", (4, 1, 128), "nvfp4", 16, repack_role="moe_nvfp4_down")
    gains = np.ones(4, "f4")
    packed = _pack(weight, (np.zeros((4, 1, 16), "u4"), np.ones((4, 1, 8), "u1"), gains))
    total = sum(x.nbytes for x in packed)
    assert dsl.codec_weight_nbytes(weight.shape, weight.codec, nvfp4_global_scales=True) == total
    assert weight_nbytes(weight) == total
    assert not np.shares_memory(gains, packed[-1])


@pytest.mark.parametrize("width", [128, 384])
def test_nvfp4_interleaved_gate_with_half_block_round_trips(width):
    from selkie.numpy_ref import unpack_nvfp4_interleaved_gu

    model = stencil_block()
    gate = next(w for p in model.weight_packs for w in p.weights if w.repack_role == "moe_nvfp4_gu")
    e, rows, _ = gate.shape
    gate = replace(gate, shape=(e, rows, width))
    rng = np.random.default_rng(32)
    words = rng.integers(0, 2**32, (e, rows, width // 8), dtype="u4")
    scales = rng.integers(0, 127, (e, rows, width // 16), dtype="u1")
    packed, = _pack(gate, (words, scales))
    assert packed.nbytes == dsl.codec_weight_nbytes(gate.shape, gate.codec)
    decoded, factors = unpack_nvfp4_interleaved_gu(packed)
    np.testing.assert_array_equal(decoded, words)
    np.testing.assert_array_equal(factors, scales)


@pytest.mark.parametrize("target", ["synthetic", "tpu_v6e_1"])
def test_optimizer_clears_rejected_candidates_in_all_views(target):
    class Reject:
        def compile_and_verify(self, plan):
            return False

        def benchmark_abba(self, *args, **kwargs):
            pytest.fail("cannot benchmark a rejected plan")

    result = optimize(sparse_decoder(tiny=True), target, runner=Reject())
    for plan in (result.incumbent, result.best, *result.candidates, *result.pareto_frontier):
        assert not plan.executable and plan.physical_plan is None


def test_optimizer_rejects_native_tape_runner_at_api_boundary():
    from selkie.backends.metal4.runner import Metal4Runner

    with pytest.raises(TypeError, match="Candidate|BackendRunner"):
        optimize(sparse_decoder(tiny=True), "m5_ultra_80c", runner=Metal4Runner(ext=object()))


def test_optimizer_uses_verified_fallback_after_rejection():
    submitted = []

    class Runner:
        def compile_and_verify(self, plan):
            submitted.append(plan)
            return len(submitted) > 1

        def benchmark_abba(self, incumbent, candidate, *, blocks):
            assert incumbent is submitted[1] and candidate in submitted[2:]
            return 1., 2.

    model = sparse_decoder(tiny=True)
    result = optimize(model, "synthetic", runner=Runner(), top_k=5, speculative_ms=(8,))
    assert not result.incumbent.executable
    assert result.best is submitted[1] and result.best.executable


def test_optimizer_excludes_unrepresentable_nvfp4_gate_layout():
    model = sparse_decoder(tiny=True)
    first, *rest = model.weight_packs
    gate = WeightSpec("unused", (2, 4, 64), "nvfp4", 16, repack_role="moe_nvfp4_gu")
    first = replace(first, weights=(*first.weights, gate))
    result = optimize(replace(model, weight_packs=(first, *rest)), "synthetic")
    assert all(not plan.executable for plan in (*result.candidates, *result.pareto_frontier))


def test_tpu_optimizer_budget_uses_lowered_scratch():
    from selkie.lower.plan import verify_plan
    from selkie.lower.tpu_plan import lower_tpu_execution_plan
    from selkie.model_sim import weight_pack_bytes
    from selkie.optimize import _physical_plan_general

    model = sparse_decoder(tiny=True)
    result = optimize(model, "tpu_v6e_1", ctx=1, speculative_ms=(8,))
    candidate, profile = result.incumbent, result.profile
    proof = verify_plan(candidate.physical_plan, profile)
    lowered = lower_tpu_execution_plan(model, profile, candidate.physical_plan.choices)
    required = weight_pack_bytes(model)[0] + proof.episode_slot_bytes + lowered.scratch_bytes
    assert candidate.peak_ram_bytes == required
    assert candidate.scratch_bytes == lowered.scratch_bytes
    assert _physical_plan_general(model, profile, candidate, required).executable
    assert not _physical_plan_general(model, profile, candidate, required - 1).executable
