"""Wave 75 CPU quality contracts, falsifiers and teardown checks."""

import ast
from dataclasses import replace
import hashlib
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time

import numpy as np
import pytest

import selkie.rl_contracts as rc
from selkie.quality_uplift import kv_fwht_b64
from selkie.w75 import rollout_bridge as bridge
from selkie.w75.cascade_bon import (
    CascadeBestOfNSession, DeterministicDFA,
    cascade_attention_fp32, full_sequence_attention_fp32, full_sequence_attention_fp64,
)
from selkie.w75.compiled_bundle import (
    _bf16_bits, apply_pre_fwht_ffn_gauge_permutation, assert_non_aliasing,
    clone_tied_weight_non_aliasing, open_compiled_bundle, pack_q3_g64_bitplanar,
    score_fisher_row_slabs, unpack_q3_g64_bitplanar, verify_ffn_gauge_invariance,
    write_compiled_bundle,
)


Error = rc.ContractValidationError
DIGEST = rc.digest_json("test")
ROOT = Path(rc.__file__).parent


def test_isolated_stdlib_contract():
    for node in ast.walk(ast.parse(Path(rc.__file__).read_text())):
        if isinstance(node, ast.Import):
            assert all(a.name in sys.stdlib_module_names for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not node.level and node.module in sys.stdlib_module_names
    subprocess.run([sys.executable, "-BS", "-c", """
import sys
import rl_contracts as rc
assert rc.ColdMoETierSpec().execution_mode() == "pinned_dma_fallback"
assert {"numpy", "torch", "mlx", "jax", "selkie"}.isdisjoint(sys.modules)
assert not any(m.startswith("selkie.") for m in sys.modules)
"""], cwd=ROOT, check=True)


@pytest.mark.parametrize("wire", ['{"k":1,"k":2}', '[NaN]', 'Infinity', '-Infinity', '1e999'])
def test_json_rejects_ambiguous_data(wire):
    with pytest.raises(Error):
        rc.strict_loads_json(wire)


@pytest.fixture
def receipt():
    return rc.RolloutKernelReceipt(DIGEST, DIGEST, (DIGEST,), DIGEST, DIGEST)


def test_kernel_identity(receipt):
    assert rc.RolloutKernelReceipt.from_dict(receipt.to_dict()) == receipt
    assert receipt.canonical_digest() == rc.digest_json(receipt.to_dict())
    for field, bad in dict(schema="x", exactness="bounded", split_k=2, max_error_bound=1e-9,
                           launch_digests=(), attn_reduction_spec="bf16",
                           sandbox_attestation="untrusted").items():
        with pytest.raises(Error):
            replace(receipt, **{field: bad})
    for key in receipt.to_dict():
        data = receipt.to_dict()
        del data[key]
        with pytest.raises(Error):
            rc.RolloutKernelReceipt.from_dict(data)
    with pytest.raises(Error):
        replace(receipt, split_k=True)


def test_slab_certificate():
    s = rc.FisherRowSlabSpec(4096, 192, 128, b0_min=-1., b0_max=.5, s_max=1.)
    assert s.protected_fraction() == .046875
    assert s.payload_bytes() == 192 * 256 + 3904 * 2 * 28
    assert s.effective_bpw() == 4.0859375
    assert replace(s, bits=4).payload_bytes() == 192 * 256 + 3904 * 2 * 36
    assert rc.verify_fp16_endpoint_certificate(-32768, 32761, 1., 7) == 32768
    for args in [(0, 1, -1, 7), (0, 1, 1, 0), (0, float("inf"), 1, 7), (0, 32762, 1, 7)]:
        with pytest.raises(Error):
            rc.verify_fp16_endpoint_certificate(*args)
    for field, bad in dict(total_rows=4000, protected_rows=205, cols=66, align_multiple=32,
                           group_size=32, bits=2, s_max=5000., rotation_kind="x").items():
        with pytest.raises(Error):
            replace(s, **{field: bad})


@pytest.mark.parametrize("gen,threshold", [(4, 23.), (5, 50.)])
def test_cold_moe_guard(gen, threshold):
    s = rc.ColdMoETierSpec(pcie_gen=gen, measured_cpu_gbs=threshold)
    assert s.min_cpu_gbs_threshold() == threshold
    assert s.cpu_cold_admitted() and s.execution_mode() == "host_ram_cpu_cold"
    slow = replace(s, measured_cpu_gbs=threshold - .01)
    assert not slow.cpu_cold_admitted() and slow.execution_mode() == "pinned_dma_fallback"
    uma = replace(slow, cold_backing_tier="uma_shared_ram")
    assert uma.cpu_cold_admitted() and uma.execution_mode() == "uma_gpu_direct"
    for field, bad in dict(cold_backing_tier="nvme", wipe_per_episode=False, quant_codec="q3",
                           ban_unconditional_ridge_prefetch=False, ban_cold_dropping=False).items():
        with pytest.raises(Error):
            replace(s, **{field: bad})


@pytest.fixture
def artifact(receipt):
    seq = rc.RolloutSequenceEntry(
        3, 2, None, (1, 3), 0, 2, "length", 44, .8, 8, .95, True,
        max_new_tokens=2, eos_token_id=None,
    )
    records = tuple(rc.RolloutTokenRecord(3, 2, 2+i, 7+i, 0, i, -3., -2., -2., -1., 0, 0, 0, i)
                    for i in range(2))
    return rc.RolloutArtifact(receipt, (seq,), records, (DIGEST,))


def test_wire_layout_and_corruption(artifact):
    raw = rc.encode_rollout_v1(artifact)
    assert rc.decode_rollout_v1(raw) == artifact
    assert rc.ROLLOUT_HEADER_BYTES == 4096 and rc.ROLLOUT_RECORD_BYTES == 64
    head = struct.unpack_from("<8sHHI11Q32s", raw)
    assert head[:8] == (b"SLKRL001", 1, 0, 0x01020304, len(raw), 1, 2, 4096)
    assert head[-1] == hashlib.sha256(raw[4096:]).digest()
    assert head[12] == 128
    first = raw[head[11]:head[11]+64]
    assert first == struct.pack("<QIIIIQffffIIII", 3, 2, 2, 7, 0, 0, -3., -2., -2., -1., 0, 0, 0, 0)
    assert first == rc.RolloutTokenRecord.unpack(first).pack()
    for index in (0, 12, 60, 140, 4095, 4100, head[11], -1):
        bad = bytearray(raw)
        bad[index] ^= 1
        with pytest.raises(Error):
            rc.decode_rollout_v1(bytes(bad))
    for bad in (raw[:4095], raw[:-1], raw + b"x"):
        with pytest.raises(Error):
            rc.decode_rollout_v1(bad)


@pytest.mark.parametrize("offset,value", [(12, 2), (56, 1), (60, 0)])
def test_rehashed_bad_record_rejected(artifact, offset, value):
    raw = bytearray(rc.encode_rollout_v1(artifact))
    start = struct.unpack_from("<8sHHI11Q32s", raw)[11]
    struct.pack_into("<I", raw, start + 64 + offset, value)
    raw[104:136] = hashlib.sha256(raw[4096:]).digest()
    raw[136:168] = hashlib.sha256(raw[:136]).digest()
    with pytest.raises(Error, match="order|support"):
        rc.decode_rollout_v1(bytes(raw))


@pytest.mark.parametrize("offset", [8, 10, 12, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96])
def test_rehashed_invalid_header(artifact, offset):
    raw = bytearray(rc.encode_rollout_v1(artifact))
    raw[offset] ^= 1
    raw[136:168] = hashlib.sha256(raw[:136]).digest()
    with pytest.raises(Error):
        rc.decode_rollout_v1(bytes(raw))


def test_record_and_cross_field_semantic_validation(artifact):
    rec = artifact.records[0]
    for invalid in (math.inf, -math.inf, math.nan, .1, -1e100):
        with pytest.raises(Error):
            replace(rec, lp_raw=invalid)
    for field, bad in dict(seq_id=2**64, token_id=-1, flags=True, position=2**32).items():
        with pytest.raises(Error):
            replace(rec, **{field: bad})
    # P1-3: contradictory flags, nonterminal EOS, missing DFA digest, nonzero det lp, bad terminal status
    with pytest.raises(Error, match="unknown token flags"):
        replace(rec, flags=8)
    with pytest.raises(Error, match="deterministic"):
        replace(rec, flags=rc.FLAG_DETERMINISTIC, lp_behavior=-0.5)
    with pytest.raises(Error, match="deterministic"):
        replace(rec, flags=rc.FLAG_DETERMINISTIC, lp_behavior=-0.0)
    with pytest.raises(Error, match="non-DFA"):
        replace(rec, dfa_state_after=3)
    with pytest.raises(Error, match="DFA record missing"):
        replace(artifact, records=(replace(rec, flags=rc.FLAG_DFA_ACTIVE), artifact.records[1]))
    with pytest.raises(Error, match="unsupported terminal status"):
        replace(artifact.sequences[0], terminal_status="invented")
    with pytest.raises(Error, match="truncated length-terminated"):
        replace(artifact.sequences[0], token_count=1, max_new_tokens=2)
    with pytest.raises(Error, match="invalid sequence token count"):
        replace(artifact.sequences[0], token_count=0, max_new_tokens=2)
    # Nonterminal EOS rejected
    eos_seq = replace(artifact.sequences[0], terminal_status="eos", eos_token_id=7)
    with pytest.raises(Error, match="premature eos"):
        rc.RolloutArtifact(artifact.receipt, (eos_seq,),
                           (replace(rec, flags=rc.FLAG_EOS), artifact.records[1]), artifact.support_hashes)


def test_separate_ratio_aggregations(artifact):
    a, b = artifact.records
    replay = replace(artifact, records=(replace(a, lp_behavior=-.75), replace(b, lp_behavior=-.9375)))
    report = rc.verify_rollout_replay_zero_drift(artifact, replay)
    assert report.token_max_abs_r_minus_1 == pytest.approx(math.expm1(.25))
    assert report.seq_geomean_max_abs_r_minus_1 == pytest.approx(math.expm1(.15625))
    assert report.traj_sum_max_abs_r_minus_1 == pytest.approx(math.expm1(.3125))
    assert report.mean_abs_log_ratio_mbpb == pytest.approx(rc.BPB_PER_NAT * 156.25)
    assert (report.token_ppo_clip_frac, report.seq_geomean_clip_frac, report.traj_sum_clip_frac) == (.5, 0., 1.)
    extreme = replace(artifact, records=(replace(a, lp_behavior=-1e30), b))
    large = rc.verify_rollout_replay_zero_drift(extreme, artifact)
    assert not large.zero_drift_ok and math.isfinite(large.token_max_abs_r_minus_1)
    for other in (replay, replace(artifact, receipt=replace(artifact.receipt, choice_digest="other")),
                  replace(artifact, records=(replace(a, token_id=99), b)),
                  replace(artifact, records=(replace(a, lp_temp=-1.), b)),
                  replace(artifact, sequences=(), records=())):
        with pytest.raises(Error):
            rc.verify_rollout_replay_zero_drift(artifact, other, strict=True)


def test_signed_zero_and_support_representations(artifact):
    a, b = artifact.records
    serve = replace(artifact, records=(replace(a, lp_behavior=0.), b))
    replay = replace(serve, records=(replace(a, lp_behavior=-0.), b))
    report = rc.verify_rollout_replay_zero_drift(serve, replay)
    assert report.behavior_bit_mismatches == 1 and report.token_max_abs_r_minus_1 == 0.
    assert not report.zero_drift_ok
    # P1-2: deduplicated vs per-token support tables with same resolved hash yield 0 support mismatches
    duplicated = replace(artifact, records=(a, replace(b, support_index=1)),
                         support_hashes=(DIGEST, DIGEST))
    assert rc.verify_rollout_replay_zero_drift(artifact, duplicated).zero_drift_ok is True
    implicit = replace(artifact, support_hashes=())
    assert rc.verify_rollout_replay_zero_drift(
        implicit, artifact, full_support_hash=DIGEST).zero_drift_ok is True
    with pytest.raises(Error):
        rc.verify_rollout_replay_zero_drift(
            artifact, replace(artifact, support_hashes=(rc.digest_json("other"),)), strict=True)


def test_sampler_transform_order_and_edge_cases():
    options = dict(temperature=.5, seed=17, branch_id=3, rng_counter=4, top_k=3, top_p=.5)
    logits = np.array([1., 1., 1., 2., 1.], np.float32)
    draw = bridge.sample_logits_exact(logits, **options, legal_token_ids=[4, 2, 1, 0],
                                      dfa_state_before=7, dfa_transition=lambda s, t: s + 1)
    assert draw.support == (0, 1) and draw.token_id in draw.support
    assert draw.flags == rc.FLAG_DFA_ACTIVE and draw.dfa_state_after == 8
    assert draw.lp_raw == np.float32(-math.log(4 + math.e))
    assert draw.lp_temp == np.float32(-math.log(4 + math.exp(2)))
    assert draw.lp_dfa_legal == np.float32(-math.log(4))
    assert draw.lp_behavior == np.float32(-math.log(2))
    greedy = bridge.sample_logits_exact(logits, **dict(options, temperature=0.))
    assert greedy.token_id == 3 and greedy.lp_behavior == 0 and greedy.flags == rc.FLAG_DETERMINISTIC
    single = bridge.sample_logits_exact(logits, **dict(options, top_k=1))
    assert single.flags == rc.FLAG_DETERMINISTIC
    with pytest.raises(Error):
        bridge.sample_logits_exact(logits, **options, legal_token_ids=[])
    with pytest.raises(Error):
        bridge.sample_logits_exact([np.nan], **options)
    # P1-5: reject booleans and handle mixed signed/unsigned numpy integer legal IDs
    for bad_legal in ([True, 2], [True], [np.bool_(False)]):
        with pytest.raises(Error):
            bridge.sample_logits_exact(logits, **options, legal_token_ids=bad_legal)
    mixed = bridge.sample_logits_exact(logits, **options,
                                       legal_token_ids=[np.int64(0), np.uint64(2), np.int32(4)])
    assert mixed.token_id in (0, 2, 4)
    # P1-6: tiny temperature never produces NaN (peak subtracted before dividing)
    tiny_logits = np.array([1.0, 2.0, 3.0], np.float32)
    tiny_draw = bridge.sample_logits_exact(tiny_logits, temperature=1e-310, top_k=0, top_p=1.0,
                                           seed=0, branch_id=0, rng_counter=0)
    assert tiny_draw.token_id == 2
    assert all(math.isfinite(getattr(tiny_draw, k))
               for k in ("lp_raw", "lp_temp", "lp_dfa_legal", "lp_behavior"))


def test_real_decoder_fresh_process_and_page128(tmp_path, monkeypatch):
    snapshot = bridge.build_decoder_snapshot(layers=2, max_verify_m=2, max_len=32)
    bridge.save_decoder_snapshot(snapshot, tmp_path)
    # P0-2: prove page-128 cascade_attention_fp32 actually executes inside decoder_fixture
    calls = []
    real_attn = bridge.cascade_attention_fp32

    def spy_attn(*args, **kwargs):
        calls.append(kwargs.get("page_size", 128))
        return real_attn(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(bridge, "cascade_attention_fp32", spy_attn)
        served = bridge.PassiveRolloutRecorder(snapshot).record(
            [2, 5, 7, 9], max_new_tokens=8, seed=44, temperature=.85, top_k=24, top_p=.97)
    assert len(calls) == (4 + 7) * 2 and all(ps == 128 for ps in calls)
    raw = rc.encode_rollout_v1(served)
    path = tmp_path / "rollout.v1"
    path.write_bytes(raw)
    result = bridge.verify_replay_in_fresh_process(tmp_path, path)
    print("Fresh process", result)
    assert result["child_pid"] != result["parent_pid"] == os.getpid()
    assert result["zero_drift_ok"] is True and result["wipe_verified"] is True
    for key in ("token_max_abs_r_minus_1", "seq_geomean_max_abs_r_minus_1", "traj_sum_max_abs_r_minus_1",
                "raw_bit_mismatches", "temp_bit_mismatches", "dfa_bit_mismatches",
                "behavior_bit_mismatches", "token_ppo_clip_frac"):
        assert result[key] == 0
    for options in (dict(inject_logit_drift_mbpb=.22), dict(inject_quant_bits=4)):
        child = bridge.verify_replay_in_fresh_process(tmp_path, path, **options)
        assert child["zero_drift_ok"] is False and child["token_max_abs_r_minus_1"] > 0
        assert child["wipe_verified"] is True
        if "inject_logit_drift_mbpb" in options:
            assert child["mean_abs_log_ratio_mbpb"] == pytest.approx(.22, abs=.001)
        replay, report = bridge.replay_rollout_artifact(tmp_path, raw, **options)
        assert report.behavior_bit_mismatches and not report.zero_drift_ok
        assert [r.token_id for r in replay.records] == [r.token_id for r in served.records]
        with pytest.raises(Error):
            rc.verify_rollout_replay_zero_drift(served, replay, strict=True)
    with pytest.raises(ValueError):
        snapshot.weights["lm_head"].flags.writeable = True
    meta = tmp_path / "snapshot.json"
    meta.write_text(meta.read_text().replace(snapshot.weights_snapshot_digest, DIGEST))
    with pytest.raises(Error, match="digest"):
        bridge.load_decoder_snapshot(tmp_path)


def test_replay_rejects_fabricated_termination_and_supports_dfa(tmp_path):
    snapshot = bridge.build_decoder_snapshot(layers=1, vocab=32, max_len=16)
    dfa = DeterministicDFA(
        initial_state=0,
        transitions=(
            (0, 1, 1), (0, 2, 1), (0, 3, 1),
            (1, 4, 0), (1, 5, 0), (1, 6, 0),
        ),
    )
    bridge.save_decoder_snapshot(snapshot, tmp_path, dfa=dfa)
    recorder = bridge.PassiveRolloutRecorder(snapshot)
    # P1-5: booleans rejected in recorder
    with pytest.raises(Error):
        recorder.record([True], max_new_tokens=1)
    with pytest.raises(Error):
        recorder.record([1], max_new_tokens=True)
    # P1-1: real DFA capture + fresh-process replay
    dfa_served = recorder.record([1, 2], max_new_tokens=4, seed=9, temperature=0.9, dfa=dfa)
    assert dfa_served.receipt.dfa_digest == dfa.canonical_digest()
    assert all(r.flags & rc.FLAG_DFA_ACTIVE for r in dfa_served.records)
    dfa_path = tmp_path / "dfa_rollout.v1"
    dfa_path.write_bytes(rc.encode_rollout_v1(dfa_served))
    res = bridge.verify_replay_in_fresh_process(tmp_path, dfa_path, dfa_path=tmp_path / "dfa.json")
    assert res["zero_drift_ok"] is True and res["wipe_verified"] is True
    with pytest.raises(Error, match="DFA"):
        bridge.replay_rollout_artifact(tmp_path, dfa_path.read_bytes(), dfa=None)
    # P0-1: fabricated EOS and truncated trajectories rejected on replay!
    plain = recorder.record([1, 2], max_new_tokens=2, seed=5, temperature=0.9)
    r0, r1 = plain.records
    fake_eos_seq = replace(plain.sequences[0], terminal_status="eos", eos_token_id=r1.token_id)
    fake_eos = replace(plain, sequences=(fake_eos_seq,),
                       records=(r0, replace(r1, flags=r1.flags | rc.FLAG_EOS)))
    _, rep = bridge.replay_rollout_artifact(tmp_path, rc.encode_rollout_v1(fake_eos))
    assert not rep.zero_drift_ok and not rep.receipt_match
    short_seq = replace(plain.sequences[0], token_count=1, max_new_tokens=1)
    short_art = replace(plain, sequences=(short_seq,), records=(r0,))
    _, rep_short = bridge.replay_rollout_artifact(tmp_path, rc.encode_rollout_v1(short_art))
    assert not rep_short.zero_drift_ok and not rep_short.receipt_match
    # P1-7: injecting 0.22 mBPB drift on deterministic singleton support raises cleanly
    det = recorder.record([1, 2], max_new_tokens=2, seed=5, top_k=1)
    with pytest.raises(Error, match="singleton"):
        bridge.replay_rollout_artifact(tmp_path, rc.encode_rollout_v1(det), inject_logit_drift_mbpb=0.22)


def test_replay_detects_wrong_draw_with_tied_logits(tmp_path):
    snapshot = bridge.build_decoder_snapshot(layers=1)
    weights = dict(snapshot.weights)
    weights["lm_head"] = np.zeros_like(weights["lm_head"])
    snapshot = bridge._snapshot(snapshot.spec, weights)
    bridge.save_decoder_snapshot(snapshot, tmp_path)
    recorder = bridge.PassiveRolloutRecorder(snapshot)
    served = recorder.record(np.array([1, 2]), max_new_tokens=1)
    first, = served.records
    eos = recorder.record([1, 2], eos_token_id=first.token_id)
    assert len(eos.records) == 1 and eos.records[0].flags & rc.FLAG_EOS
    wrong = replace(first, token_id=(first.token_id + 1) % snapshot.spec.vocab)
    raw = rc.encode_rollout_v1(replace(served, records=(wrong,)))
    with pytest.raises(Error, match="draw"):
        bridge.replay_rollout_artifact(tmp_path, raw)


def test_recorder_cancellation_wipes_intermediate_and_owned_buffers(monkeypatch):
    # P0-5: interrupt right after pending K/V & logits materialize and verify EVERY array is zeroed
    snapshot = bridge.build_decoder_snapshot(layers=1)
    captured = []
    saw_logits = [False]
    real_eval_op = bridge.eval_op

    def spy_and_interrupt(node, env, weights, state, **kwargs):
        if saw_logits[0]:
            raise KeyboardInterrupt
        res = real_eval_op(node, env, weights, state, **kwargs)
        for v in res.values():
            if isinstance(v, np.ndarray):
                captured.append(v)
        for v in state.values():
            captured.append(v)
        if "logits" in res:
            saw_logits[0] = True
        return res

    monkeypatch.setattr(bridge, "eval_op", spy_and_interrupt)
    with pytest.raises(KeyboardInterrupt):
        bridge.PassiveRolloutRecorder(snapshot).record([1])
    assert saw_logits[0] and len(captured) > 4
    assert all(not a.view(np.uint8).any() for a in captured)


@pytest.mark.parametrize("n", [1, 4, 8, 16])
def test_cascade_parity_and_overflow_guards(n):
    rng = np.random.default_rng(75)
    rand = lambda *shape: rng.standard_normal(shape, dtype=np.float32)
    kp, vp = rand(2, 259, 16), rand(2, 259, 16)
    q, k, v = rand(n, 8, 16), rand(n, 2, 3, 16), rand(n, 2, 3, 16)
    batched = cascade_attention_fp32(q, kp, vp, k, v)
    full_k = np.concatenate((np.broadcast_to(kp, (n, *kp.shape)), k), axis=2)
    full_v = np.concatenate((np.broadcast_to(vp, (n, *vp.shape)), v), axis=2)
    assert np.max(np.abs(batched - full_sequence_attention_fp32(q, full_k, full_v))) < 1e-6
    assert np.max(np.abs(batched.astype(np.float64) - full_sequence_attention_fp64(q, full_k, full_v))) < 1e-6
    for branch in range(n):
        q = rand(8, 16)
        for length in (0, 1, 133 + branch):
            k, v = rand(2, length, 16), rand(2, length, 16)
            y = cascade_attention_fp32(q, kp, vp, k, v)
            fk, fv = np.concatenate((kp, k), 1), np.concatenate((vp, v), 1)
            assert y.dtype == np.float32
            assert np.max(np.abs(full_sequence_attention_fp32(q, fk, fv) - y)) < 1e-6
            assert np.max(np.abs(full_sequence_attention_fp64(q, fk, fv) - y.astype(np.float64))) < 1e-6


def test_cascade_constant_seed61_and_overflow_regressions():
    # P0-8: constant-value q=0,k=0,v=1 (128+5) and seed 61 strictly < 1e-6
    q0 = np.zeros((4, 16), np.float32)
    kp0 = np.zeros((1, 128, 16), np.float32)
    ks0 = np.zeros((1, 5, 16), np.float32)
    vp0 = np.ones_like(kp0)
    vs0 = np.ones_like(ks0)
    y0 = cascade_attention_fp32(q0, kp0, vp0, ks0, vs0)
    ref32 = full_sequence_attention_fp32(q0, np.concatenate((kp0, ks0), 1), np.concatenate((vp0, vs0), 1))
    ref64 = full_sequence_attention_fp64(q0, np.concatenate((kp0, ks0), 1), np.concatenate((vp0, vs0), 1))
    assert np.max(np.abs(y0 - ref32)) < 1e-6 and np.max(np.abs(y0 - ref64)) < 1e-6
    for seed in (61, 101, 2027):
        rng = np.random.default_rng(seed)
        q = rng.standard_normal((8, 16), dtype=np.float32)
        kp, vp = rng.standard_normal((2, 260, 16), dtype=np.float32), rng.standard_normal((2, 260, 16), dtype=np.float32)
        ks, vs = rng.standard_normal((2, 19, 16), dtype=np.float32), rng.standard_normal((2, 19, 16), dtype=np.float32)
        y = cascade_attention_fp32(q, kp, vp, ks, vs)
        fk, fv = np.concatenate((kp, ks), 1), np.concatenate((vp, vs), 1)
        assert np.max(np.abs(y - full_sequence_attention_fp32(q, fk, fv))) < 1e-6
        assert np.max(np.abs(y.astype(np.float64) - full_sequence_attention_fp64(q, fk, fv))) < 1e-6
    # P1-9: finite 1e30 operands that overflow dot product must fail closed (never return NaN)
    huge = np.full((4, 16), 1e30, np.float32)
    khuge = np.full((1, 8, 16), 1e30, np.float32)
    vone = np.ones_like(khuge)
    with pytest.raises(ValueError, match="nonfinite"):
        cascade_attention_fp32(huge, khuge, vone, khuge[:, :0], vone[:, :0])


@pytest.mark.parametrize("poison", [np.nan, np.inf, 1e30])
def test_sibling_isolation_immutability_and_normal_wipe(poison):
    with CascadeBestOfNSession(max_gen_tokens=4) as session:
        slab = session.prefill([1, 2, 3] * 44)
        assert slab.prefix_len == 132
        for count in (0, 17):
            with pytest.raises(ValueError):
                session.fork(slab, count, range(count))
        branches = session.fork(slab, 4, range(4))
        b, other = branches[:2]
        assert all(x.prefix is slab for x in branches) and slab.read_leases == 4
        assert session.receipt.saved_prefix_bytes == 3 * slab.kv_bytes
        assert session.receipt.prefix_kv_bytes == 2 * 2 * 2 * 132 * 16 * 4
        assert not np.shares_memory(b.k_suffix, other.k_suffix)
        first = slab.first_token_logits.copy()
        assert np.array_equal(b.logits, first)
        # P0-3: slab arrays are truly immutable bytes-backed snapshots (no writable .base escape!)
        for arr in (slab.k_prefix, slab.v_prefix, slab.first_token_logits):
            assert not arr.flags.writeable
            assert isinstance(arr.base, bytes) and not hasattr(arr.base, "setflags")
            with pytest.raises(ValueError):
                arr.flags.writeable = True
        # P1-4: branch storage fields cannot be reassigned or aliased across branches
        with pytest.raises(AttributeError):
            b.k_suffix = other.k_suffix
        session.step(branches)
        assert np.array_equal(first, slab.first_token_logits)
        other.k_suffix.fill(poison)
        other.v_suffix.fill(poison)
        b.k_suffix[:, :, 2:] = poison
        b.v_suffix[:, :, 2:] = poison
        session.step([b])
        with CascadeBestOfNSession(max_gen_tokens=4) as control:
            only, = control.fork(control.prefill([1, 2, 3] * 44), 1, [0])
            control.step([only])
            control.step([only])
            assert b.logits.tobytes() == only.logits.tobytes()
            assert b.token_records == only.token_records
        owned = list(session._buffers)
    assert slab.wiped and not slab.read_leases and session.receipt.wipe_verified
    assert session.receipt.wiped_bytes == sum(a.nbytes for a in owned)
    assert all(not a.view(np.uint8).any() for a in owned)
    with pytest.raises(RuntimeError):
        session.step(branches)


def test_cascade_rank_cancellation_and_quarantine():
    with CascadeBestOfNSession(max_gen_tokens=3) as session:
        ranked = session.run_best_of_n([1, 2], count=8, seeds=range(8))
        assert all(b.stopped and len(b.tokens) == b.committed_len == b.rng_counter == 3 for b in ranked)
        assert ranked == sorted(ranked, key=lambda b: (-b.cumulative_logprob, b.branch_id))
        a, b, c = ranked[:3]
        a.tokens[:], b.tokens[:], c.tokens[:] = [1], [1, 2], [3, 2]
        a.cumulative_logprob, b.cumulative_logprob, c.cumulative_logprob = -.01, -1., -1.
        branches = [c, b, a]
        assert session.rank(branches)[0] is a
        votes = session.rank(branches, policy="self_consistency", answer_extractor=lambda ts: ts[-1])
        assert votes == [*sorted((b, c), key=lambda t: t.branch_id), a]
        before = [(t.k_suffix.tobytes(), t.logits.tobytes()) for t in branches]
        rewards = session.rank(branches, policy="passive_reward_head", reward_fn=lambda p, ts: sum(p + ts))
        assert rewards == [c, b, a]
        assert before == [(t.k_suffix.tobytes(), t.logits.tobytes()) for t in branches]
        with pytest.raises(ValueError):
            session.rank(branches, policy="passive_reward_head", reward_fn=lambda *_: math.nan)
    with pytest.raises(KeyboardInterrupt):
        with CascadeBestOfNSession() as cancelled:
            slab = cancelled.prefill([4, 8])
            cancelled.step(cancelled.fork(slab, 2, (6, 7)))
            raise KeyboardInterrupt
    assert cancelled.receipt.wipe_verified and slab.wiped and slab.read_leases == 0
    with pytest.raises(RuntimeError, match="quarantined"):
        with CascadeBestOfNSession(wipe_hook=lambda a: a.fill(-0.)) as failed:
            failed.prefill([1])
    assert failed.receipt.quarantined and not failed.receipt.wipe_verified
    # P0-4: KeyboardInterrupt inside wipe_hook STILL wipes every remaining buffer and quarantines!
    hit = [0]

    def interrupt_first(buf):
        hit[0] += 1
        if hit[0] == 1:
            raise KeyboardInterrupt

    held_bufs = []
    with pytest.raises(KeyboardInterrupt):
        with CascadeBestOfNSession(wipe_hook=interrupt_first) as k_session:
            k_session.prefill([1, 2])
            held_bufs.extend(k_session._buffers)
    assert k_session.receipt.quarantined and not k_session.receipt.wipe_verified
    assert held_bufs and all(not a.view(np.uint8).any() for a in held_bufs)


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "sealed"
    arrays = {"model.w": np.arange(128, dtype=np.float32).reshape(2, 64), "norm": np.ones(64, np.float16)}
    manifest = write_compiled_bundle(root, bundle_id="demo", model_digest=DIGEST, tokenizer_digest=DIGEST,
                                     plan_digest=DIGEST, launch_geometry_digest=DIGEST,
                                     tensors=arrays, metadata=(("source", "cpu"),))
    return root, arrays, manifest


def test_bundle_read_only(bundle, monkeypatch):
    root, arrays, manifest = bundle
    paths = [root, *root.rglob("*")]
    modes = {p: p.stat().st_mode for p in paths}
    opened = []
    os_open = os.open

    def readonly(path, flags, *args, **kwargs):
        assert not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        opened.append(path)
        return os_open(path, flags, *args, **kwargs)

    try:
        for p in paths:
            p.chmod(0o500 if p.is_dir() else 0o400)
        mtimes = {p: p.stat().st_mtime_ns for p in paths}
        with monkeypatch.context() as patch:
            patch.setattr(os, "open", readonly)
            reader = open_compiled_bundle(root)
            assert reader.manifest == manifest
            assert manifest.canonical_digest() == (root / "bundle.sha256").read_text()
            reader.verify()
            for name, expected in arrays.items():
                arr = reader.load_tensor(name)
                assert np.array_equal(arr, expected) and not arr.flags.writeable
                with pytest.raises(ValueError):
                    arr.flags.writeable = True
        assert opened and mtimes == {p: p.stat().st_mtime_ns for p in [root, *root.rglob("*")]}
        print("Bundle 0500/0400", len(arrays), "tensors,", len(opened), "read-only opens, unchanged mtimes")
    finally:
        for p, mode in modes.items():
            p.chmod(mode)


@pytest.mark.parametrize("target", [".", "manifest.json", "bundle.sha256", "tensors", "tensors/model.w.bin"])
def test_bundle_symlinks(bundle, target):
    root, _, _ = bundle
    reader = open_compiled_bundle(root)
    path = root / target
    moved = path.rename(path.with_name("original"))
    path.symlink_to(moved)
    with pytest.raises(Error):
        open_compiled_bundle(root)
    with pytest.raises(Error):
        reader.verify()


def test_bundle_rejects_ancestor_symlink_and_bogus_codec(bundle, tmp_path):
    # P0-6: symlink in an ancestor directory must be rejected
    root, _, _ = bundle
    link_parent = tmp_path / "parent_link"
    link_parent.symlink_to(tmp_path)
    with pytest.raises(Error, match="symlink"):
        open_compiled_bundle(link_parent / "sealed")
    # P0-7: unknown codecs and impossible slab payloads rejected at write and contract validation
    spec = rc.FisherRowSlabSpec(64, 0, 64, bits=3, b0_min=-1.0, b0_max=1.0, s_max=0.5)
    with pytest.raises(Error, match="codec|unsupported"):
        write_compiled_bundle(
            tmp_path / "bad_codec", bundle_id="bad", model_digest=DIGEST, tokenizer_digest=DIGEST,
            plan_digest=DIGEST, launch_geometry_digest=DIGEST,
            tensors={"w": np.zeros((1,), np.uint8)}, slab_specs={"w": spec}, codecs={"w": "bogus"},
        )
    with pytest.raises(Error, match="byte_length|payload"):
        write_compiled_bundle(
            tmp_path / "bad_slab", bundle_id="bad", model_digest=DIGEST, tokenizer_digest=DIGEST,
            plan_digest=DIGEST, launch_geometry_digest=DIGEST,
            tensors={"w": np.zeros((1,), np.uint8)}, slab_specs={"w": spec},
            codecs={"w": "q3_g64_row_slab"},
        )
    # Valid slab payload passes write + read cleanly
    good_payload = np.zeros((spec.payload_bytes(),), np.uint8)
    write_compiled_bundle(
        tmp_path / "good_slab", bundle_id="good", model_digest=DIGEST, tokenizer_digest=DIGEST,
        plan_digest=DIGEST, launch_geometry_digest=DIGEST,
        tensors={"w": good_payload}, slab_specs={"w": spec}, codecs={"w": "q3_g64_row_slab"},
    )
    reader = open_compiled_bundle(tmp_path / "good_slab")
    assert reader.load_tensor("w").nbytes == spec.payload_bytes()


@pytest.mark.parametrize("damage", ["bit", "truncate", "missing", "seal", "manifest", "malformed"])
def test_bundle_corruption(bundle, damage):
    root, _, _ = bundle
    reader = open_compiled_bundle(root)
    path = root / "tensors/model.w.bin"
    if damage in ("bit", "truncate", "missing"):
        if damage == "missing":
            path.unlink()
        else:
            path.write_bytes((b"x" if damage == "bit" else b"") + path.read_bytes()[1:])
        with pytest.raises(Error):
            reader.load_tensor("model.w")
    elif damage == "seal":
        (root / "bundle.sha256").write_text("0" * 64)
    else:
        (root / "manifest.json").write_bytes(b"{")
        if damage == "malformed":
            (root / "bundle.sha256").write_text(hashlib.sha256(b"{").hexdigest())
    with pytest.raises(Error):
        open_compiled_bundle(root)
    with pytest.raises(Error):
        reader.verify()


def test_bundle_contract(bundle):
    _, _, manifest = bundle
    a, b = manifest.tensors
    for path in ("/abs", "tensors/../bad", "a\\b", "C:/abs"):
        with pytest.raises(Error):
            replace(a, rel_path=path)
    with pytest.raises(Error):
        replace(a, sha256="g" * 64)
    for change in (dict(read_only=False), dict(sandbox_attestation="evil"),
                   dict(tensors=(a, replace(b, name=a.name))), dict(tensors=(a, replace(b, rel_path=a.rel_path)))):
        with pytest.raises(Error):
            replace(manifest, **change)


def test_q3_plane_layout_and_clone():
    w = np.tile(np.arange(8, dtype=np.float32), (4, 16))
    planes = pack_q3_g64_bitplanar(w)
    assert sum(a.nbytes for a in planes) == 8 * 28
    for a, byte in zip(planes, (0xaa, 0xcc, 0xf0)):
        assert a.dtype == "<u8" and a.tobytes() == bytes([byte]) * a.nbytes
    assert np.array_equal(unpack_q3_g64_bitplanar(*planes), w)
    assert np.array_equal(unpack_q3_g64_bitplanar(*pack_q3_g64_bitplanar(w * 0 - 2)), w * 0 - 2)
    with pytest.raises(Error):
        pack_q3_g64_bitplanar(w * 1e4)
    clone = clone_tied_weight_non_aliasing(planes)
    assert all(np.array_equal(a, b) and not np.shares_memory(a, b) for a, b in zip(planes, clone))
    assert not np.shares_memory(clone_tied_weight_non_aliasing(w), w)
    with pytest.raises(ValueError):
        assert_non_aliasing(planes, (planes[2], *clone[1:]))
    with pytest.raises(ValueError):
        assert_non_aliasing(w, w[:, ::2])
    # P2-1: _bf16_bits rejects NaN/Inf cleanly via bf16_fence_np
    for bad_bits in (0x7fffffff, 0xffffffff, 0x7f800001):
        with pytest.raises(ValueError, match="nonfinite"):
            _bf16_bits(np.array([bad_bits], np.uint32).view(np.float32))


@pytest.mark.parametrize("rows,cols", [(4096, 128), (1024, 1024), (4096, 512)])
def test_fisher_row_budget(rows, cols):
    rng = np.random.default_rng(8)
    w = rng.standard_normal((rows, cols), dtype=np.float32)
    x = rng.standard_normal((64, cols), dtype=np.float32)
    # P2-3: warm up once and evaluate median of 3 runs
    score_fisher_row_slabs(w[:64], x)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        result = score_fisher_row_slabs(w, x)
        times.append(time.perf_counter() - start)
    median_s = statistics.median(times)
    print(f"Fisher {rows} x {cols} median {median_s*1000:.2f} ms")
    assert median_s < .05
    spec = result.spec
    assert spec.protected_rows == (192 if rows == 4096 else 0)
    assert spec.payload_bytes() == sum(a.nbytes for a in (*result.quantized_slab, result.protected_slab))
    assert np.array_equal(result.logical_to_physical[result.physical_to_logical], np.arange(rows))
    assert np.all(result.protected_rows[1:] > result.protected_rows[:-1])
    assert np.all(result.quantized_rows[1:] > result.quantized_rows[:-1])
    if spec.protected_rows:
        assert result.scores[result.protected_rows].min() >= result.scores[result.quantized_rows].max()
    cold = unpack_q3_g64_bitplanar(*result.quantized_slab)
    delta = cold[:8] - kv_fwht_b64(w[result.quantized_rows[:8]])
    expected = np.mean((delta @ kv_fwht_b64(x).T)**2, axis=1)
    np.testing.assert_allclose(result.scores[result.quantized_rows[:8]], expected, rtol=2e-5)


def test_fisher_weighting_q4_and_safe_final_slab():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(128, 64))
    f = np.repeat([0., 2.], 64)
    result = score_fisher_row_slabs(w, np.eye(64), f, target_protected_fraction=.5, bits=4,
                                    rotation_kind="none")
    assert np.array_equal(result.protected_rows, np.arange(64, 128))
    assert len(result.quantized_slab) == 6 and result.spec.q_max == 15
    rounded = (result.protected_slab.astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_allclose(rounded, w[64:], rtol=.004)
    # P1-8: 64 constant-32768 rows + 64 [0,1] rows succeeds when protected slab separates them
    split_w = np.vstack([
        np.full((64, 64), 32768.0, np.float32),
        np.tile(np.linspace(0.0, 1.0, 64, dtype=np.float32), (64, 1)),
    ])
    full_prot = score_fisher_row_slabs(split_w, np.eye(64, dtype=np.float32),
                                       target_protected_fraction=1.0, rotation_kind="none")
    assert full_prot.spec.protected_rows == 128 and full_prot.quantized_rows.size == 0
    half_prot = score_fisher_row_slabs(split_w, np.eye(64, dtype=np.float32),
                                       fisher_row_weights=np.repeat([1.0, 0.0], 64),
                                       target_protected_fraction=0.5, rotation_kind="none")
    assert half_prot.spec.protected_rows == 64


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gauge_before_fwht(dtype):
    rng = np.random.default_rng(21)
    gate, up, down, x = [rng.normal(0, .1, size=shape).astype(dtype)
                          for shape in ((128, 64), (128, 64), (32, 128), (4, 64))]
    g, u, d, perm = apply_pre_fwht_ffn_gauge_permutation(gate, up, down, np.arange(128))
    assert np.array_equal(perm[:32], np.arange(96, 128))
    assert np.array_equal(d, down[:, perm])
    assert verify_ffn_gauge_invariance(gate, up, down, g, u, d, x) == 0.
    assert verify_ffn_gauge_invariance(gate, up, down, g, u, down, x) > 0.

    def dense(a, b, c):
        z = kv_fwht_b64(x)
        y = z @ kv_fwht_b64(a).T
        return (y / (1 + np.exp(-y)) * (z @ kv_fwht_b64(b).T)) @ c.T

    assert np.max(np.abs(dense(gate, up, down) - dense(g, u, d))) < 1e-6
    with pytest.raises(ValueError):
        apply_pre_fwht_ffn_gauge_permutation(gate, up, down, perm=np.roll(perm, 1))
    # P2-2: intra-block lane reversal rejected
    reversed_blocks = perm.reshape(-1, 32)[:, ::-1].ravel()
    with pytest.raises(ValueError):
        apply_pre_fwht_ffn_gauge_permutation(gate, up, down, perm=reversed_blocks)
