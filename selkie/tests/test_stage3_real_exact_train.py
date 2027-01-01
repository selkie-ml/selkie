"""Portable checks for compact weight gradients and the training contracts."""
from dataclasses import replace
from fractions import Fraction
import math

import numpy as np
import pytest

from selkie import autodiff as ad, verifier
from selkie.algebra.fidelity import (
    FidelityTier as Tier, RealExactErrorCertificate, compose_real_exact_bounds,
    dot_error_bound, gamma_rational, make_dot_error_certificate,
)
from selkie.backends.metal4 import train_emit as metal
from selkie.contracts import VerificationError
from selkie.dsl import (
    AlgebraicCostDelta as Cost, AlgebraicExposurePolicy as Policy, AlgebraicRuleId as Rule,
    ObservableContract, algebraic_certificate_digest, weight_spec_nbytes,
)
from selkie.ir import AccessMode
from selkie.lower import algebraic_exposure as exposure, execution_plan as ep
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.lower.plan import lower
from selkie.models import training_decoder
from selkie.numeric import bf16_fence_np
from selkie.ops import OpKind


REAL = Tier.REAL_EXACT_BOUNDED_FP
POLICY = Policy(2, REAL, "gradients", 0.02, finite_vjp=True)


def test_leaf_error_certificates_round_outward_and_compose():
    small = make_dot_error_certificate(32768, 16384)
    large = make_dot_error_certificate(65536, 32768)
    assert isinstance(small, RealExactErrorCertificate)
    assert (small.input_dtype, small.accum_dtype, small.mantissa_bits) == ("bf16", "fp32", 24)
    exact = gamma_rational(65536) + gamma_rational(32768)
    assert small.bound == math.nextafter(float(exact), math.inf)
    sequential = (1 + Fraction(large.bound)) * (1 + Fraction(small.bound)) - 1
    assert compose_real_exact_bounds([large.bound, small.bound]) == math.nextafter(float(sequential), math.inf)
    assert compose_real_exact_bounds([large.bound, small.bound], mode="parallel_linf") == large.bound
    assert compose_real_exact_bounds((small.bound, small.bound), mode="parallel_linf") == small.bound
    narrow = make_dot_error_certificate(32768, 16384, mantissa_bits=53,
                                        input_dtype="fp64", accum_dtype="fp64")
    assert narrow.bound == dot_error_bound(32768, 16384, 53) < small.bound
    with pytest.raises(VerificationError):
        replace(narrow, accum_dtype="fp32")
    with pytest.raises(VerificationError):
        replace(small, bound=small.bound / 2)
    with pytest.raises(VerificationError):
        make_dot_error_certificate(65536, 32768, max_allowed_bound=small.bound)
    with pytest.raises(VerificationError):
        compose_real_exact_bounds([large.bound, small.bound], max_allowed_bound=small.bound)
    for invalid in ([], [False], [float("nan")], [math.inf], [-0.01]):
        with pytest.raises(VerificationError):
            compose_real_exact_bounds(invalid)


def _compile(n, *, tiny=False):
    b = 2 if tiny else 16
    spec = training_decoder(tiny=tiny, max_batch=b, max_len=n + 1)
    contract = ObservableContract(
        "train_fwd_bwd", n, streams=b, finite_scope="declared", labels=(1 << n) - (1 << (n // 2)),
        safety=((spec.ops[0].outputs[0].name, (1 << n) - 1),),
    )
    plan = specialize_causal_slice(spec, contract)
    cert = exposure.expose_algebraic_dead_work(spec, plan, POLICY, allow_real_exact_bounded_fp=True)
    return spec, plan, cert


@pytest.mark.parametrize("length,direct,avoided,combined,traffic,factor,limit", [
    (2048, 2920846196736, 111669149696, 2809177047040, 452984832, 0.005878515789877596, 0.005879),
    (4096, 6941204021248, 223338299392, 6717865721856, 905969664, 0.011795584375482478, 0.0118),
])
def test_routed_half_prompt_training(length, direct, avoided, combined, traffic, factor, limit):
    spec, plan, cert = _compile(length)
    assert not exposure.expose_algebraic_dead_work(spec, plan, POLICY).rewrites
    assert cert.verified and cert.witness_digest == algebraic_certificate_digest(cert)
    credits = verifier.verify_algebraic_exposure_soundness(
        spec, plan, plan.contract, cert, allow_real_exact_bounded_fp=True)
    assert len(credits) == len(cert.rewrites) == 4
    assert {w.operand for w, _ in credits} == {
        "l1.gate_proj", "l1.o_proj", "l1.up_proj", "l1.down_proj",
    }
    for w, delta in credits:
        assert w.rule_id is Rule.MASKED_DW and w.fidelity is REAL
        assert w.envelope == factor <= limit
        assert w.before_ops == (w.operand,) and w.dimensions[0] == plan.contract.active
        assert w.slot == "" and w.capacity == 0
        assert w.cost_gate.admitted and w.cost_gate.delta == delta
    ledger = exposure.compute_causal_ledger(spec, plan)
    saved = sum((delta for _, delta in credits), Cost())
    assert ledger.flops == direct and saved == Cost(flops=avoided)
    assert (ledger - saved).flops == combined
    assert exposure.masked_dw_avoided_input_bytes(cert, plan) == traffic
    assert {a.name: a.nbytes for a in cert.allocations} == dict(plan.allocations)
    assert cert.round_wipe == plan.round_wipe
    assert cert.episode_wipe == cert.zero_verify == plan.episode_wipe == plan.zero_verify
    assert {(s.allocation, s.start, s.stop) for s in cert.episode_wipe} == {
        (name, 0, size) for name, size in plan.allocations}


@pytest.fixture(scope="module")
def routed():
    return _compile(2048)


@pytest.mark.parametrize("attack", [
    "implicit", "exact", "half", "limit", "loop", "auxiliary", "hidden_label", "non_suffix",
    "unaligned", "finite", "observer", "slot", "capacity", "cost", "digest", "wipe",
])
def test_independent_verifier_rejects_forgery(routed, attack):
    spec, plan, cert = routed
    policy = cert.policy
    w = next(w for w in cert.rewrites if w.operand == "l1.gate_proj")
    mask, shape = w.dimensions
    if attack == "implicit":
        with pytest.raises(VerificationError):
            verifier.verify_algebraic_exposure_soundness(spec, plan, plan.contract, cert)
        return
    if attack == "exact":
        w = replace(w, fidelity=Tier.EXACT_0ULP, envelope=0.)
    elif attack == "half":
        w = replace(w, envelope=w.envelope / 2)
    elif attack == "limit":
        policy = replace(policy, fp32_dot_limit=w.envelope / 2)
    elif attack in ("loop", "auxiliary", "hidden_label", "non_suffix", "unaligned"):
        # Price the forged dot consistently so rejection depends on the proof of support.
        name = {"loop": "l0.gate_proj", "auxiliary": "l1.k_proj"}.get(attack, w.operand)
        op = next(o for o in plan.training_graph.forward_ops if o.op_id == name)
        shape = next(t.shape for p in spec.weight_packs for t in p.weights if t.name == op.weights[0])
        c = plan.contract
        if attack == "hidden_label":
            mask = c.tail(mask.bit_count() - 4)  # Still tile aligned.
        elif attack in ("non_suffix", "unaligned"):
            mask = (mask >> 1) if attack == "non_suffix" else c.tail(mask.bit_count() - 1)
            plan = specialize_causal_slice(spec, replace(c, labels=mask))
        old, new = c.streams * c.n, c.streams * mask.bit_count()
        gate = cert.cost_profile.evaluate_gate(w.rule_id, name, Cost(2 * (old - new) * math.prod(shape)))
        w = replace(w, before_ops=(name,), operand=name, dimensions=(mask, shape),
                    envelope=dot_error_bound(old, new), cost_gate=gate)
    elif attack == "finite":
        policy = replace(policy, finite_vjp=False)
    elif attack == "observer":
        policy = replace(policy, observe="values")
    elif attack == "slot":
        w = replace(w, slot="ssa:" + w.operand)
    elif attack == "capacity":
        w = replace(w, capacity=64)
    elif attack == "cost":
        w = replace(w, cost_gate=replace(w.cost_gate, delta=Cost(1)))
    elif attack == "wipe":
        cert = replace(cert, episode_wipe=cert.episode_wipe[:-1])
    candidate = replace(cert, policy=policy, rewrites=(w,))
    digest = "invalid" if attack == "digest" else algebraic_certificate_digest(candidate)
    candidate = replace(candidate, witness_digest=digest)
    with pytest.raises(VerificationError):
        verifier.verify_algebraic_exposure_soundness(
            spec, plan, plan.contract, candidate, allow_real_exact_bounded_fp=True)


@pytest.fixture(scope="module")
def tiny():
    return _compile(64, tiny=True)


def test_opt_in_requires_explicit_boolean(tiny):
    spec, plan, cert = tiny
    raw = replace(cert, verified=False, witness_digest="")
    local = (spec, plan, cert.policy, cert.cost_profile, cert.rewrites[0])
    with pytest.raises(VerificationError):
        verifier.verify_algebraic_rewrite_local(*local)
    with pytest.raises(VerificationError):
        verifier.certify_algebraic_exposure(spec, plan, raw)
    with pytest.raises(VerificationError):
        exposure.expose_algebraic_dead_work(spec, plan, POLICY, allow_real_exact_bounded_fp=1)
    with pytest.raises(VerificationError):
        verifier.verify_algebraic_exposure_soundness(
            spec, plan, plan.contract, cert, allow_real_exact_bounded_fp="true")
    assert verifier.certify_algebraic_exposure(
        spec, plan, raw, allow_real_exact_bounded_fp=True) == cert


def test_real_bf16_activations_fp32_cotangents_and_poison(tiny):
    spec, plan, cert = tiny
    w = next(w for w in cert.rewrites if w.operand.endswith(".up_proj"))
    c = plan.contract
    rows = c.streams * c.n
    active = np.arange(rows) % c.n >= c.n // 2
    out_dim, in_dim = w.dimensions[1]
    rng = np.random.default_rng(373)
    x = bf16_fence_np(rng.normal(size=(rows, in_dim)))
    dy = rng.standard_normal((rows, out_dim), dtype=np.float32)
    dy[~active] = 0.
    reference = exposure.canonical_dot(x.T, dy)
    assert reference.dtype == np.float32
    scale = np.abs(x.astype(np.float64).T) @ np.abs(dy.astype(np.float64))
    x[~active] = np.nan

    def execute(**kw):
        return exposure.execute_masked_dw(
            spec, plan, w, x, dy, policy=cert.policy, cost_profile=cert.cost_profile,
            allow_real_exact_bounded_fp=True, **kw)

    actual, bound = execute()
    assert bound == w.envelope == dot_error_bound(rows, int(active.sum()))
    with pytest.raises(VerificationError, match="stage 3 rule deferred"):
        exposure.execute_masked_dw(spec, plan, w, x, dy, policy=cert.policy, cost_profile=cert.cost_profile)
    for dw in (exposure.compact_dw(x, dy, active), actual):
        assert dw.dtype == np.float32 and np.isfinite(dw).all()
        error = np.abs(dw.astype(np.float64) - reference)
        assert np.all(error <= bound * scale)
        assert np.linalg.norm(error) / np.linalg.norm(reference) < bound
    with pytest.raises(VerificationError):
        execute(checked=~active)
    dy[0, 0] = 1.
    with pytest.raises(VerificationError):
        execute()


def _physical_tape(spec, forward, capacity):
    physical = lower(spec)
    storage = ep.StorageClass
    slots, epochs = [], []
    kernel = ep.KernelArtifactRef("read_weights", "read_weights", "read_weights")

    def add(name, kind, size):
        slots.append(ep.BufferSlot(len(slots), name, kind, size, wipe_on_exit=kind is not storage.WEIGHT_RO))

    add("rcb", storage.CTRL_IO, ep.RCB_SIZE)
    add("out", storage.CTRL_IO, 256)
    for name, _, size in physical.wipe_manifest:
        add(name, storage.EPISODE_RW, size)
    weights = {w.name: w for p in spec.weight_packs for w in p.weights}
    for weight in weights.values():
        if weight.tied_to is None:
            add(weight.name, storage.WEIGHT_RO, weight_spec_nbytes(weight))
    ids = {s.name: s.slot_id for s in slots}
    for op in spec.ops:
        if op.weights:
            bindings = tuple(ep.BufferBinding(i, ids[weights[name].tied_to or name], 0, AccessMode.READ)
                             for i, name in enumerate(op.weights))
            launch = ep.LaunchNode(f"read{len(epochs)}", kernel.kernel_id, (1, 1, 1), (1, 1, 1), 0, bindings)
            epochs.append(ep.EpochStep(len(epochs), False, ep.BarrierKind.NONE, (), (launch,)))
    if capacity:
        add(forward, storage.SCRATCH_TEMP, capacity)
    return ep.build_execution_plan(1, slots, epochs, (kernel,), rcb_slot=0, out_slot=1, physical=physical)


def test_apply_masked_gradient_keeps_forward_slot_and_full_wipe(tiny):
    spec, plan, cert = tiny
    forward = "ssa:" + cert.rewrites[0].operand
    size = dict(plan.allocations)[forward]
    dense = _physical_tape(spec, forward, size)

    def apply(emitted, **kw):
        return ep.apply_algebraic_exposure_to_plan(
            dense, plan, cert, _reconstruct=lambda *_: (dense, emitted), **kw)

    result = apply(dense, allow_real_exact_bounded_fp=True)
    assert result.slots == dense.slots
    assert {result.slots[i].name: result.slots[i].nbytes for i in result.wipe_slots}[forward] == size
    with pytest.raises(VerificationError):
        apply(dense)
    with pytest.raises(VerificationError):
        apply(dense, allow_real_exact_bounded_fp=1)
    for capacity in (0, size - 64):
        bad = _physical_tape(spec, forward, capacity)
        with pytest.raises(VerificationError):
            apply(bad, allow_real_exact_bounded_fp=True)

    # P0-3: flipping a terminal output WRITE binding to READ must be rejected.
    writer_kernel = ep.KernelArtifactRef("write_out", "write_out", "write_out")
    out_write = ep.LaunchNode(
        "write_out", writer_kernel.kernel_id, (1, 1, 1), (1, 1, 1), 0,
        (ep.BufferBinding(0, dense.out_slot, 0, AccessMode.WRITE),),
    )
    out_read = replace(out_write, bindings=(ep.BufferBinding(0, dense.out_slot, 0, AccessMode.READ),))
    dense_w = ep.build_execution_plan(
        1, dense.slots,
        (*dense.epochs, ep.EpochStep(len(dense.epochs), False, ep.BarrierKind.NONE, (), (out_write,))),
        (*dense.kernels, writer_kernel), rcb_slot=dense.rcb_slot, out_slot=dense.out_slot,
        physical=dense.physical,
    )
    tampered_r = ep.build_execution_plan(
        1, dense.slots,
        (*dense.epochs, ep.EpochStep(len(dense.epochs), False, ep.BarrierKind.NONE, (), (out_read,))),
        (*dense.kernels, writer_kernel), rcb_slot=dense.rcb_slot, out_slot=dense.out_slot,
        physical=dense.physical,
    )
    with pytest.raises(VerificationError, match="dropped unrelated physical write"):
        ep.apply_algebraic_exposure_to_plan(
            dense_w, plan, cert, _reconstruct=lambda *_: (dense_w, tampered_r),
            allow_real_exact_bounded_fp=True,
        )


def test_coupled_downstream_and_deserialized_cost_gate_rejected(tiny):
    spec, plan, cert = tiny
    # P0-2: marking a downstream coda op coupled widens cotangents across both proofs.
    c = plan.contract
    coupled_plan = specialize_causal_slice(spec, replace(c, coupled=("final_norm",)))
    assert not exposure.expose_algebraic_dead_work(
        spec, coupled_plan, POLICY, allow_real_exact_bounded_fp=True).rewrites
    with pytest.raises(VerificationError):
        verifier.verify_algebraic_exposure_soundness(
            spec, coupled_plan, coupled_plan.contract, cert, allow_real_exact_bounded_fp=True)

    # P1-5: deserialized cost_gate with aligned=1 (non-bool) and missing receipt on verified cert.
    w = cert.rewrites[0]
    g = w.cost_gate
    bad_gate = object.__new__(type(g))
    for field in type(g).__slots__:
        object.__setattr__(bad_gate, field, 1 if field == "aligned" else getattr(g, field))
    bad_w = replace(w, cost_gate=bad_gate)
    with pytest.raises(VerificationError):
        verifier.verify_algebraic_rewrite_local(
            spec, plan, cert.policy, cert.cost_profile, bad_w, allow_real_exact_bounded_fp=True)
    missing_gate = replace(cert, rewrites=(replace(w, cost_gate=None),))
    missing_gate = replace(missing_gate, witness_digest=algebraic_certificate_digest(missing_gate))
    with pytest.raises(VerificationError, match="missing verified cost gate"):
        verifier.verify_algebraic_exposure_soundness(
            spec, plan, plan.contract, missing_gate, allow_real_exact_bounded_fp=True)


@pytest.fixture(scope="module")
def graph():
    return ad.build_training_graph(
        training_decoder(tiny=True), batch_size=2, seq_len=16,
        opt=ad.OptimizerSpec(kind="muon_pe6", emb_lr_scale=1., mup_width_scale=False),
        loss=ad.LossSpec(chunk_size=16, v_tile=32, softcap=3.),
    )


def test_muon_short_gram_schedule_and_masked_blocks(graph):
    schedule = ad.MuonPE6ScheduleSpec()
    verifier.verify_muon_pe6_schedule(schedule, graph=graph)
    assert schedule.steps == len(schedule.coeffs) == 6
    blocks = np.random.default_rng(17).standard_normal((4, 4, 12))
    blocks[2] = 0.
    active = np.array([True, True, True, False])
    info = ad.verify_pe6_orthogonality(blocks, spec=schedule, active_mask=active)
    assert (info["active_blocks"], info["zero_blocks"]) == (2, 2)
    assert info["max_sv_err"] <= .05 and info["max_orth_err"] <= .1
    assert info["transpose_max_abs_diff"] <= 1e-12
    y = ad.pe6_orthogonalize_np(blocks, active_mask=active)
    yt = ad.pe6_orthogonalize_np(blocks.swapaxes(1, 2), active_mask=active)
    np.testing.assert_allclose(y, yt.swapaxes(1, 2), atol=1e-12, rtol=0)
    assert not np.any(y[2:])
    for i in (0, 3):
        bad = blocks.copy()
        bad[i, 0, 0] = np.nan
        with pytest.raises(VerificationError):
            ad.verify_pe6_orthogonality(bad, active_mask=active)
    for change in (dict(short_gram_orientation=False), dict(reject_nonfinite_transaction=False),
                   dict(coeffs=((3.4445, -4.775, 2.0315),) * 6),
                   dict(steps=5, coeffs=schedule.coeffs[:5])):
        with pytest.raises(VerificationError):
            verifier.verify_muon_pe6_schedule(replace(schedule, **change), graph=graph)

    # P1-2: enforce spectral/orthogonality limits for steps < 6 and reject AdamW-only graphs.
    rank1 = np.outer(np.arange(1., 5.), np.arange(1., 13.))
    step5 = ad.MuonPE6ScheduleSpec(steps=5, coeffs=schedule.coeffs[:5])
    with pytest.raises(VerificationError, match="PE6 spectral|PE6 orthogonality"):
        ad.verify_pe6_orthogonality(rank1, spec=step5)
    adam_graph = ad.build_training_graph(
        training_decoder(tiny=True), batch_size=2, seq_len=16,
        opt=ad.OptimizerSpec(kind="adamw", emb_lr_scale=1., mup_width_scale=False),
    )
    with pytest.raises(VerificationError, match="Muon-enabled"):
        verifier.verify_muon_pe6_schedule(schedule, graph=adam_graph)


@pytest.mark.parametrize("softcap", [0., 2.])
def test_online_ce_irregular_tiles_and_ignored_poison(softcap):
    spec = ad.VTiledLinearCESpec(19, 12, 137, chunk_size=7, v_tile=32, softcap=softcap)
    verifier.verify_vtiled_linear_ce_spec(spec)
    assert spec.lse_accum_dtype == "f32" and spec.num_v_tiles == 5
    assert spec.max_tile_logit_elements == 224 < spec.full_logit_elements
    for width in (137, 256):
        with pytest.raises(VerificationError):
            verifier.verify_vtiled_linear_ce_spec(replace(spec, v_tile=width))
    rng = np.random.default_rng(708)
    x = rng.standard_normal((19, 12), dtype=np.float32)
    w = rng.standard_normal((137, 12), dtype=np.float32)
    bias = rng.standard_normal(137, dtype=np.float32)
    labels = rng.integers(137, size=19)
    labels[::5] = spec.ignore_index
    labels[-1] = 136
    x[::5] = np.nan
    info = ad.verify_vtiled_ce_lse_parity(x, w, labels, bias=bias, spec=spec)
    assert info["ignored_rows"] == 4 and info["ignored_poison_isolated"]
    assert max(info["lse_max_abs_err"], info["loss_abs_err"]) <= 2e-5
    assert max(info["dx_rel_l2"], info["dw_rel_l2"]) <= 1e-3
    x[1] = np.nan
    with pytest.raises(VerificationError):
        ad.verify_vtiled_ce_lse_parity(x, w, labels, bias=bias, spec=spec)

    # P1-3: modeling BF16 logit storage catches BF16 rounding drift missed by FP32 scores.
    x2 = np.array([[1.0, 0.3], [0.5, -0.7]], dtype=np.float64)
    w2 = np.array([[0.9, 0.4], [-0.2, 0.8]], dtype=np.float64)
    y2 = np.array([0, 1], dtype=np.int64)
    spec_f32 = ad.VTiledLinearCESpec(2, 2, 2, chunk_size=2, v_tile=1, logit_dtype="f32", max_lse_abs_err=2e-5)
    spec_bf16 = replace(spec_f32, logit_dtype="bf16")
    assert ad.verify_vtiled_ce_lse_parity(x2, w2, y2, spec=spec_f32)["lse_max_abs_err"] <= 2e-5
    with pytest.raises(VerificationError, match="tiled CE LSE or loss error"):
        ad.verify_vtiled_ce_lse_parity(x2, w2, y2, spec=spec_bf16)


@pytest.fixture(scope="module")
def protected(graph):
    replay = ("l0.swiglu", "l1.swiglu")
    replayed_internal = {f"internal.{name}" for name in replay}
    keep = tuple(name for name in (*graph.saved_tensors, *ad.required_internal_residuals(graph))
                 if name not in replay and name not in replayed_internal)
    remat = ad.RematPlan("selective", keep, replay, 0, 0, 0, 0.)
    return ad.build_protected_remat_plan(graph, remat)


def test_protected_replay_requires_fidelity_and_purity(graph, protected):
    for field in ("preserve_forward_backward_fidelity", "forbid_effectful_replay"):
        with pytest.raises(VerificationError, match="unsafe replay"):
            verifier.verify_protected_remat_plan(graph, replace(protected, **{field: False}))
    with pytest.raises(VerificationError, match="unknown protected"):
        ad.build_protected_remat_plan(graph, protected.remat, extra_protected_ops=("missing",))


def test_replay_order_protected_operations_and_checkpoint_completeness(graph, protected):
    assert isinstance(protected, ad.ProtectedRematPlan)
    verifier.verify_protected_remat_plan(graph, protected)
    remat = protected.remat
    from selkie.tests.graphs import routed_block
    routed = ad.build_training_graph(routed_block(), seq_len=16)
    for kind in (OpKind.TopKRouter,):
        op = next(o for o in routed.forward_ops if o.op is kind)
        assert op.op_id in ad.default_protected_remat_ops(routed)
    for kind in (ad.TrainingOp.FusedLinearCrossEntropy,):
        op = next(o for o in graph.forward_ops if o.op is kind)
        assert op.op_id in ad.default_protected_remat_ops(graph)
        bad = replace(remat, checkpoint_tensors=graph.saved_tensors, recompute_op_ids=(op.op_id,))
        with pytest.raises(VerificationError):
            verifier.verify_protected_remat_plan(graph, replace(protected, remat=bad))
    for bad in (replace(remat, checkpoint_tensors=remat.checkpoint_tensors[1:]),
                replace(remat, recompute_op_ids=remat.recompute_op_ids[::-1]),
                # P0-6: omitting private internal residuals (only graph.saved_tensors) must fail.
                replace(remat, checkpoint_tensors=graph.saved_tensors, recompute_op_ids=()),
                # P1-6a: contradictory dimensions or graph fingerprint must fail.
                replace(remat, batch_size=graph.batch_size + 1),
                replace(remat, seq_len=graph.seq_len + 1),
                replace(remat, graph_fingerprint="0" * 64)):
        with pytest.raises(VerificationError):
            verifier.verify_protected_remat_plan(graph, replace(protected, remat=bad))
    # The normal training graph strips the inference commit. Inject a writer on a replayed op.
    name = remat.recompute_op_ids[0]
    ops = tuple(replace(o, state_writes=("l0.kv",)) if o.op_id == name else o for o in graph.forward_ops)
    writer = replace(graph, forward_ops=ops)
    assert name in ad.default_protected_remat_ops(writer)
    with pytest.raises(VerificationError):
        ad.build_protected_remat_plan(writer, remat)


def test_metal_training_tape_checks_all_three_contracts(graph, protected):
    pe6 = ad.MuonPE6ScheduleSpec()
    ce = ad.VTiledLinearCESpec(32, 64, 128, chunk_size=16, v_tile=32, softcap=3.)
    verifier.verify_vtiled_linear_ce_spec(ce, graph=graph)
    options = dict(pe6_spec=pe6, ce_spec=ce, protected_remat=protected)
    tape = metal.emit_metal4_training_tape(graph, allow_dense_projection=True, **options)
    metal.verify_metal4_rank8_tape(tape, graph=graph, **options)
    plan = tape.plan
    z = plan.slots[tape.slots["ce.z"]]
    lse = plan.slots[tape.slots["ce.lse"]]
    assert z.shape == (16, 32) and math.prod(z.shape) < ce.full_logit_elements
    assert "ce.hidden" in tape.slots and plan.slots[tape.slots["ce.hidden"]].shape == (16, 64)
    assert (lse.dtype, lse.shape, lse.nbytes) == ("float32", (32, 2), 256)
    ops = [op for epoch in plan.epochs for op in epoch.ops if isinstance(op, ep.LaunchNode)]
    assert sum(op.op_id.endswith("_ce_sanitize_hidden") for op in ops) == 2
    assert sum(op.op_id.endswith("_ce_lse") for op in ops) == 8
    assert sum(op.op_id.endswith("_ce_dw_acc") for op in ops) == 4
    assert sum(op.op_id.endswith("_recompute_gu") for op in ops) == 2
    sources = {k.kernel_id: k.msl_source for k in plan.kernels}
    high, _ = tape.pe6["layers.0.W_gu"]
    iterations = [op for op in ops if op.op_id.endswith("_pe6_iterate")
                  and any(arg.slot_id == tape.slots[high] for arg in op.bindings)]
    assert len(iterations) == pe6.steps
    for op, (a, _, _) in zip(iterations, pe6.coeffs, strict=True):
        assert f"{a!r}f" in sources[op.kernel_id]
    commits = [i for i, op in enumerate(ops) if op.op_id.endswith("_commit")]
    assert commits and max(i for i, op in enumerate(ops) if op.op_id.endswith("_candidate")) < min(commits)
    assert all("loss[1]" in sources[ops[i].kernel_id] for i in commits)
    with pytest.raises(VerificationError):
        metal.verify_metal4_rank8_tape(tape, graph=graph, **dict(options, pe6_spec=replace(
            pe6, steps=5, coeffs=pe6.coeffs[:5])))
    with pytest.raises(VerificationError):
        metal.verify_metal4_rank8_tape(tape, graph=graph, **dict(options, ce_spec=replace(ce, v_tile=64)))

    # Keep a valid execution-plan digest to exercise the training-specific verifier.
    for tag, old, new in (("pe6_iterate", f"{pe6.coeffs[0][0]!r}f", "1.f"),
                          ("muon_commit", "loss[1] != 0.f", "false"),
                          ("muon_variance_commit", "loss[1] == 0.f", "true"),
                          # P0-5: tampering CE finiteness guard or LSE store must fail.
                          ("ce_loss", "result[1] = finite_f32(mean) ? 0.f : 1.f;", "result[1] = 0.f;"),
                          ("ce_lse", "lse[r] = float2(gmax, log_mass);", "lse[r] = float2(0.f, 0.f);")):
        kernel = next(k for k in plan.kernels if tag in k.kernel_id and old in k.msl_source)
        bad = replace(kernel, msl_source=kernel.msl_source.replace(old, new))
        changed = replace(plan, kernels=tuple(bad if k is kernel else k for k in plan.kernels))
        changed = replace(changed, plan_digest=ep.compute_plan_digest(changed))
        ep.verify_execution_plan(changed)
        changed_bwd = tape.backward_plan
        if any(k.kernel_id == kernel.kernel_id for k in changed_bwd.kernels):
            changed_bwd = replace(changed_bwd, kernels=tuple(
                bad if k.kernel_id == kernel.kernel_id else k for k in changed_bwd.kernels))
            changed_bwd = replace(changed_bwd, plan_digest=ep.compute_plan_digest(changed_bwd))
            ep.verify_execution_plan(changed_bwd)
        with pytest.raises(VerificationError):
            metal.verify_metal4_rank8_tape(replace(tape, plan=changed, backward_plan=changed_bwd),
                                           graph=graph, **options)

    # P0-4: flipping dispatch_threads=True on a Muon commit must fail.
    new_epochs = []
    flipped = False
    for epoch in plan.epochs:
        if not flipped and any(op.op_id.endswith("_muon_commit") for op in epoch.ops):
            new_ops = tuple(replace(op, dispatch_threads=True) if op.op_id.endswith("_muon_commit") else op
                            for op in epoch.ops)
            new_epochs.append(replace(epoch, ops=new_ops))
            flipped = True
        else:
            new_epochs.append(epoch)
    assert flipped
    bad_dispatch = replace(plan, epochs=tuple(new_epochs))
    bad_dispatch = replace(bad_dispatch, plan_digest=ep.compute_plan_digest(bad_dispatch))
    ep.verify_execution_plan(bad_dispatch)
    with pytest.raises(VerificationError, match="launch descriptor mismatch"):
        metal.verify_metal4_rank8_tape(replace(tape, plan=bad_dispatch), graph=graph, **options)

    # P0-7: visit-0 replay tape must fail against a visit-1 protected plan, and
    # protecting the up-projection of a replayed swiglu must fail at emission.
    all_saved = (*graph.saved_tensors, *ad.required_internal_residuals(graph))
    v0_remat = ad.RematPlan("selective", tuple(x for x in all_saved if x not in ("l0.swiglu", "internal.l0.swiglu")),
                            ("l0.swiglu",), 0, 0, 0, 0.)
    v1_remat = ad.RematPlan("selective", tuple(x for x in all_saved if x not in ("l1.swiglu", "internal.l1.swiglu")),
                            ("l1.swiglu",), 0, 0, 0, 0.)
    v0_prot = ad.build_protected_remat_plan(graph, v0_remat)
    v1_prot = ad.build_protected_remat_plan(graph, v1_remat,
                                                extra_protected_ops=("l0.swiglu",))
    v0_tape = metal.emit_metal4_training_tape(graph, protected_remat=v0_prot, allow_dense_projection=True)
    with pytest.raises(VerificationError, match="per-visit recompute"):
        metal.verify_metal4_rank8_tape(v0_tape, protected_remat=v1_prot, graph=graph)
    v0_up_prot = ad.build_protected_remat_plan(graph, v0_remat,
                                                   extra_protected_ops=("l0.up_proj",))
    with pytest.raises(VerificationError, match="protected operation"):
        metal.emit_metal4_training_tape(graph, protected_remat=v0_up_prot, allow_dense_projection=True)


def test_metal_odd_ce_stride_uses_scalar_rows(graph):
    odd = ad.build_training_graph(graph.spec, batch_size=2, seq_len=16, opt=graph.opt,
                                  loss=replace(graph.loss, v_tile=13))
    spec = ad.VTiledLinearCESpec(32, 64, 128, chunk_size=16, v_tile=13, softcap=3.)
    tape = metal.emit_metal4_training_tape(odd, ce_spec=spec, allow_dense_projection=True)
    metal.verify_metal4_rank8_tape(tape, ce_spec=spec)
    assert tape.plan.slots[tape.slots["ce.z"]].shape == (16, 13)
    for tag, index in (("ce_lse", "tail"), ("ce_dz", "col")):
        sources = [k.msl_source for k in tape.plan.kernels if tag in k.kernel_id]
        assert sources and all(f"ulong {index} = 0ul + tid" in src for src in sources)
