"""CPU regressions for partition admission, precision fences and translation checks."""
from dataclasses import replace
from types import SimpleNamespace
import time

import numpy as np
import pytest

from selkie.backends.apple_ane import emit_linear_chain, eval_mil_numpy
from selkie.backends.metal4.inkling_ms_spec_plan import InklingMSConfig, build_inkling_ms_spec_plans
from selkie.algebra.fidelity import FidelityTier as Tier
from selkie.algebra.verify import check_execution_plan_line_aliasing
from selkie.contracts import CanonicalTarget, VerificationError
from selkie.dsl import (
    AlgebraicExposurePolicy, AlgebraicRewriteWitness, AlgebraicRuleId as Rule,
    ArithmeticSite, CodecProvenanceReceipt, DeploymentOverlay, ExecutionCodecLowering,
    PiecePack, PrecisionContract, ProvenanceTag,
)
from selkie.lower import execution_plan as ep
from selkie.lower.execution_ir import RuntimeOwners, _disjoint_by_proof, _span_partition_certified
from selkie.numcheck.bank import numeric_env_cliff_basis, select_traps
from selkie.numcheck.registry import default_registry
from selkie.numcheck.translation import validate_translation
from selkie.numcheck.types import AtomicPolicy, CaseSpec
from selkie.numeric import (
    ANE_F16, BF16, E4M3FN, E4M3FNUZ, IEEE_F16, IEEE_F32, MTL4_F32_FTZ,
    precision_env_key, project_env, rsqrt_env, swar_e4m3fn_pack, swar_e4m3fn_unpack,
    swar_e4m3fnuz_pack, swar_e4m3fnuz_unpack,
)
from selkie.tests.test_bytespan_concurrency import (
    NONE, RAW, READ, SLOTS, WRITE, _build, _epoch, _op,
)
from selkie.tests.test_w31_b300_core_ir import _recipe

_MODEL = InklingMSConfig(
    d_model=2304, vocab_size=509, n_layers=4, loop_start=1, loop_end=3,
    n_heads=24, kv_heads=8, n_experts=128, expert_dim=1152, mxfp8_start_layer=3,
    sliding_window=1024, n_layers_per_attn_res_block=2,
    layer_types=("hybrid_sliding", "global") * 2, dynamic_conv_layers=(1, 3),
    has_conv_bias=True,
)
from selkie.verifier import (
    verify_arithmetic_witness, verify_codec_provenance_overlay, verify_codec_provenance_receipts,
)
from selkie.verifier_core import verify_numeric_env, verify_rsqrt_domain


P, Q = ("rows", 0), ("rows", 1)
STATIC = ep.PartitionProof("rows", 2, 0, 256, 128, (0, 1), (0, 1))
RUNTIME = replace(STATIC, base_offset=128, element_owners=(), cutoff=1,
                  source_op_id="classify", run_length_owners=(0, 1))


@pytest.mark.parametrize("proof", [
    STATIC, replace(STATIC, element_owners=()),
    replace(STATIC, nbytes=384, element_owners=(0, 1, 1), cutoff=1,
            route_experts=(0, 1, 1), run_starts=(0, 1), run_lengths=(1, 2),
            inverse_perm=(0, 1, 2), run_experts=(0, 1)), RUNTIME,
])
def test_no_broad_static_or_standalone_runtime_proof(proof):
    proofs = {("rows", 2): proof}
    lo, hi = proof.base_offset, proof.base_offset + proof.nbytes
    if proof.element_owners:
        ep.verify_partition_proof(proof, SLOTS[2])
        assert _disjoint_by_proof(2, 0, 128, P, 128, hi, Q, proofs)
    for part in (P, Q):
        assert _span_partition_certified(2, lo, hi, part, proofs) is False
    assert _disjoint_by_proof(2, lo, hi, P, lo, hi, Q, proofs) is False


def _launch(name, *spans):
    return replace(_op(name, *spans), kernel_id=name)


KERNELS = (ep.KernelArtifactRef("classify", "classify", "source", classify_cutoff=1),
           ep.KernelArtifactRef("short", "short", "source", run_owner=0),
           ep.KernelArtifactRef("long", "long", "source", run_owner=1))
CLASSIFY = _epoch(0, _launch("classify", ep.ByteSpan(0, 4, READ), ep.ByteSpan(4, 8, WRITE)))
PREDICATE = ep.ByteSpan(4, 8, READ)
SHORT = _launch("short", PREDICATE, ep.ByteSpan(128, 384, WRITE, P))
LONG = _launch("long", PREDICATE, ep.ByteSpan(128, 384, WRITE, Q))
WRITERS = ep.EpochStep(1, True, RAW, (2,), (SHORT, LONG), (RUNTIME,))


def test_runtime_authorization_has_exact_extent_and_writers():
    owners = RuntimeOwners(SLOTS, KERNELS, 128)
    assert not owners.step(CLASSIFY)
    pair, = owners.step(WRITERS)
    assert (pair.epoch_id, pair.source_op_id, pair.domain, pair.slot_id, pair.writers,
            pair.lo, pair.hi) == (1, "classify", "rows", 2, ("short", "long"), 128, 384)
    plan = ep.build_execution_plan(1, SLOTS, (CLASSIFY, WRITERS), KERNELS,
                                   rcb_slot=0, out_slot=1, cache_line_bytes=128)
    ep.verify_execution_plan(plan, cache_line_bytes=128)
    assert not check_execution_plan_line_aliasing(plan)
    with pytest.raises(VerificationError):
        ep._check_cache_lines(plan, WRITERS, 128, owners.proofs)
    with pytest.raises(VerificationError, match="stale"):
        ep._check_cache_lines(plan, replace(WRITERS, epoch_id=2), 128, owners.proofs, pairs=(pair,))
    for mode in (READ, WRITE):
        other = replace(_launch("other", ep.ByteSpan(128, 256, mode)), kernel_id="short")
        bad = replace(WRITERS, ops=(*WRITERS.ops, other))
        with pytest.raises(VerificationError):
            ep.build_execution_plan(1, SLOTS, (CLASSIFY, bad), KERNELS,
                                    rcb_slot=0, out_slot=1, cache_line_bytes=128)


@pytest.mark.parametrize("bad", [
    replace(WRITERS, pre_barrier=NONE, barrier_slots=()),
    replace(WRITERS, ops=(replace(SHORT, kernel_id="long"), LONG)),
    replace(WRITERS, ops=(_launch("short", ep.ByteSpan(128, 384, WRITE, P)), LONG)),
    replace(WRITERS, ops=(_launch("short", PREDICATE, ep.ByteSpan(128, 256, WRITE, P)), LONG)),
    replace(WRITERS, ops=(SHORT,)),
    replace(WRITERS, ops=(SHORT, LONG, replace(LONG, op_id="duplicate"))),
])
def test_runtime_writer_must_prove_ownership(bad):
    owners = RuntimeOwners(SLOTS, KERNELS, 128)
    owners.step(CLASSIFY)
    with pytest.raises(VerificationError):
        owners.step(bad)


@pytest.mark.parametrize("offset", [None, 0, 4])
def test_missing_or_clobbered_classifier(offset):
    owners = RuntimeOwners(SLOTS, KERNELS, 128)
    if offset is not None:
        owners.step(CLASSIFY)
        owners.step(_epoch(1, ep.FillNode("clobber", 2, offset, 4)))
    with pytest.raises(VerificationError):
        owners.step(replace(WRITERS, epoch_id=2))


def test_legacy_digest_and_masked_metal_plan():
    plan = _build(_epoch(0, _op("a", offset=128, size=256)))
    assert plan.plan_digest == "575d04f6754cb14f9f1c8552b9a132c717d751a88629d5e10c560229da9404e0"
    bundle = build_inkling_ms_spec_plans(_MODEL, max_batch=16, max_rows=128, shared_prefix_cap=128,
                                         moe_mode="map162", nax_mxfp8=True, certify_moe_partition=True)
    plan, = bundle["spec_r64_shared"]
    assert any(p.run_length_owners for e in plan.epochs for p in e.partition_proofs)
    ep.verify_execution_plan(plan, cache_line_bytes=128)
    assert not check_execution_plan_line_aliasing(plan)


def test_precision_env_key():
    envs = (None, IEEE_F32, MTL4_F32_FTZ, IEEE_F16, ANE_F16, BF16, E4M3FN, E4M3FNUZ,
            replace(IEEE_F32, fused=True), replace(IEEE_F32, input_ftz=True),
            replace(IEEE_F32, output_ftz=True), replace(IEEE_F32, rsqrt_mode="ftz"))
    keys = [precision_env_key(env) for env in envs]
    assert all(isinstance(key, bytes) and len(key) == 32 for key in keys)
    assert len(set(keys)) == len(envs)
    assert precision_env_key() == keys[0]
    assert precision_env_key(replace(IEEE_F32)) == keys[1]
    with pytest.raises(ValueError):
        precision_env_key(replace(IEEE_F32, rounding="rtz"))


@pytest.mark.parametrize("env,pack,unpack,nans", [
    (E4M3FN, swar_e4m3fn_pack, swar_e4m3fn_unpack, [127, 255]),
    (E4M3FNUZ, swar_e4m3fnuz_pack, swar_e4m3fnuz_unpack, [128]),
])
def test_fp8_exhaustive(env, pack, unpack, nans):
    codes = np.arange(256, dtype=np.uint8)
    values = unpack(codes)
    assert np.flatnonzero(np.isnan(values)).tolist() == nans
    e, m = (codes.astype(int) >> 3) & 15, codes & 7
    bias = 8 if env is E4M3FNUZ else 7
    expected = np.where(e, (1 + m / 8) * 2. ** (e - bias), m * 2. ** (-bias - 2))
    expected *= np.where(codes >= 128, -1., 1.)
    finite = np.isfinite(values)
    assert values[finite].tobytes() == expected[finite].astype("f").tobytes()
    assert np.array_equal(pack(values), codes)
    assert unpack(pack(values))[finite].tobytes() == values[finite].tobytes()
    assert np.isnan(unpack(pack(values))[nans]).all()
    assert values[0] == 0 and values[1] == env.subnormal_quantum
    if env is E4M3FNUZ:
        assert values[[127, 255, 56]].tolist() == [240., -240., .5]
        assert pack([-0., 1e30, -1e30, np.nan]).tolist() == [0, 127, 255, 128]
        midpoints = (values[:127] + values[1:128]) / 2
        assert np.array_equal(pack(midpoints), codes[:127] + (codes[:127] & 1))
    else:
        assert np.signbit(values[128]) and values[128] == 0 and values[56] == 1.


def test_fp8_reinterpretation_rejected():
    for src, dst in ((E4M3FN, E4M3FNUZ), (E4M3FNUZ, E4M3FN)):
        site = SimpleNamespace(codec=src.storage, width=1)
        with pytest.raises(VerificationError):
            verify_numeric_env(site, dst, np.ones(1, np.float32))
        a = CodecProvenanceReceipt(1, "a", "b", "c", "plain", codec_name=src.storage)
        b = replace(a, slot_id=2, codec_name=dst.storage)
        with pytest.raises(VerificationError):
            verify_codec_provenance_receipts((a, b), alias_sets=((1, 2),))
        lowering = ExecutionCodecLowering(
            "repack", "expert", PiecePack((dst.storage,), 8, is_lossless_repack=True),
            ProvenanceTag("bf16", prior_codec=src.storage), "scalar")
        with pytest.raises(VerificationError, match="transcode"):
            verify_codec_provenance_overlay(DeploymentOverlay(codec_lowerings=(lowering,)))
    slots = (*SLOTS[:2], replace(SLOTS[2], dtype="fp8_e4m3fn"))
    plan = ep.build_execution_plan(1, slots, (_epoch(0, _op("a")),),
                                   (ep.KernelArtifactRef("kernel", "entry", "source"),),
                                   rcb_slot=0, out_slot=1)
    bad = CodecProvenanceReceipt(2, "a", "b", "c", "plain", codec_name="e4m3fnuz")
    with pytest.raises(VerificationError, match="FP8 receipt"):
        ep.verify_shared_prefix_ro(plan, codec_receipts=(bad,))


def _witness(rule, tier):
    return AlgebraicRewriteWitness(rule, ("source",), ("replacement",), "x", (2,), tier, 0.)


@pytest.mark.parametrize("rule,tier,observer", [
    (Rule.GREEDY_AFFINE, Tier.ARGMAX_EXACT, "greedy_id"),
    (Rule.SOFTMAX_SHIFT, Tier.DISTRIBUTION_EXACT, "law"),
])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_absorption_at_declared_precision(rule, tier, observer, dtype):
    site = ArithmeticSite(rule, width=2, shift=2.)
    args = (_witness(rule, tier), AlgebraicExposurePolicy(0, tier, observer), np.array([0., 1.], dtype))
    assert verify_arithmetic_witness(site, *args).dtype == np.float32
    with pytest.raises(VerificationError):
        verify_arithmetic_witness(replace(site, shift=16777216.), *args)
    for env in (IEEE_F16, replace(IEEE_F32, rounding="rtz"), replace(IEEE_F32, fused=True),
                replace(IEEE_F32, compute="f16")):
        with pytest.raises(VerificationError):
            verify_arithmetic_witness(site, *args, env=env)
    for values in (np.array([1, 2]), np.array([0., np.inf]), np.ones(2, np.float16)):
        with pytest.raises(VerificationError):
            verify_arithmetic_witness(site, *args[:2], values)


def test_bf16_permutation_requires_representable_storage():
    site = ArithmeticSite(Rule.INVERSE_FRAME, "bf16", frames=("x", "y", "x"), width=2, permutation=(1, 0))
    args = (site, _witness(site.op, Tier.EXACT_0ULP), AlgebraicExposurePolicy())
    verify_arithmetic_witness(*args, np.array([1., 2.], "f"), env=BF16)
    with pytest.raises(VerificationError):
        verify_arithmetic_witness(*args, np.array([1.001, 2.], "f"), env=BF16)


def test_rsqrt_requires_positive_surviving_denominator():
    x = np.array([2. ** -127], np.float32)
    assert np.isfinite(rsqrt_env(x, IEEE_F32)).all()
    assert not project_env(x, MTL4_F32_FTZ).any()
    assert np.isposinf(rsqrt_env(x, MTL4_F32_FTZ)).all()
    verify_rsqrt_domain(x * 2, MTL4_F32_FTZ)
    site = SimpleNamespace(op="rsqrt", codec="f32")
    for bad in (x, -x, x * 0, -2 * x):
        with pytest.raises(VerificationError):
            verify_numeric_env(site, MTL4_F32_FTZ, bad)


def test_mil_fp16_subnormal_lattice():
    q = 2. ** -16
    one = np.ones((1, 1), np.float16)
    artifact = emit_linear_chain([one])
    x = np.resize(np.array([2. ** -24, .75 * q, q, -1.5 * q], np.float16), artifact.input_shape)
    assert eval_mil_numpy(artifact, x).tobytes() == eval_mil_numpy(artifact, x, env=IEEE_F16).tobytes()
    assert eval_mil_numpy(artifact, x).flat[0] == 2. ** -24
    for mode, expected in (("flush", 0.), ("round", q)):
        y = eval_mil_numpy(artifact, x, env=ANE_F16, flush_mode=mode)
        assert y.ravel()[:4].tolist() == [0., expected, q, -2 * q]
    # A later gain would expose a missed weight, bias or intermediate fence.
    for package, value in (
        (emit_linear_chain([one * (q / 2)]), 2.),
        (emit_linear_chain([one, one * 2], biases=[np.array([q / 2]), np.zeros(1)]), 0.),
        (emit_linear_chain([one * .5, one * 2]), q),
    ):
        assert not eval_mil_numpy(package, np.full_like(x, value), env=ANE_F16).any()
    for kwargs in ({"env": IEEE_F32}, {"flush_mode": "invalid"}):
        with pytest.raises(ValueError):
            eval_mil_numpy(artifact, x, **kwargs)


def test_deterministic_weighted_trap_selection():
    a = dict(id="a", classes={"cliff": 4, "tie": 1})
    b = dict(id="b", classes={"cliff": 4, "tail": 1})
    c = dict(id="c", classes={"route": 3})
    for pool in ((a, b, c), (c, b, a)):
        assert select_traps(pool, k=2) == (a, c)
        assert select_traps(pool) == (a, c, b)
    traps = {t.id: t.values for t in numeric_env_cliff_basis(IEEE_F32)}
    assert traps["absorption"] == (2 ** 24, 2 ** 24 + 1)
    assert np.signbit(traps["zero"][1]) and np.isnan(traps["tail"][0])
    assert 128 in next(t for t in numeric_env_cliff_basis(E4M3FNUZ) if t.id == "fp8").values


def _inputs(seed, shape, lanes):
    return {"x": np.arange(1, 7, dtype="f")}, {"x": [False] * 5 + [True]}


def _copy(inputs):
    return {"y": inputs["x"][:-1].copy()}


CASE = CaseSpec("copy", "pointwise", AtomicPolicy.DETERMINISTIC, ("forward", "poison"),
                (), _inputs, lambda: _copy, lambda: _copy)


def _check(*, cases=(CASE,), **kwargs):
    kernel, build = _recipe(32, 128)
    kwargs.setdefault("reconstruct", build)
    return validate_translation(kernel.spec, kernel, contract=CanonicalTarget(), cases=cases, **kwargs)


def test_translation_checks_all_tiers_and_physical_reconstruction():
    result = _check()
    assert result.status == "pass", result
    assert tuple(result.tiers) == ("structural", "differential", "adversarial")
    assert all(t["status"] == "pass" for t in result.tiers.values())
    plan = _build(_epoch(0, _op("a", offset=128, size=256)))
    other = _build(_epoch(0, _op("a", offset=256, size=256)))
    opts = dict(contract=PrecisionContract(), reconstruct=lambda source: (source, plan), cases=(CASE,))
    assert validate_translation(plan, plan, **opts).status == "pass"
    for bad in (other, replace(plan, wipe_slots=())):
        rejected = validate_translation(plan, bad, **opts)
        assert rejected.status == "fail" and list(rejected.tiers) == ["structural"]
    assert _check(env=IEEE_F16).status == "fail"
    assert _check(cases=(replace(CASE, metadata=(("env", MTL4_F32_FTZ),)),)).status == "fail"


def test_translation_checks_routing_causality_and_state_teardown():
    registry = default_registry()
    specs = tuple(registry.get_case(name) for name in ("topk_moe", "causal_flash_attn", "gated_deltanet"))
    result = _check(cases=specs)
    assert result.status == "pass", result

    class BadWipe:
        def __call__(self, inputs):
            return _copy(inputs)

        def wipe(self):
            return False

    for spec in (replace(CASE, make_candidate=BadWipe), replace(CASE, make_reference=BadWipe)):
        result = _check(cases=(spec,))
        assert result.status == "fail" and "wipe" in result.reasons[0]


def test_translation_needs_actual_poison_evidence():
    def inputs(*args):
        values, _ = _inputs(*args)
        return values, {"x": False}

    result = _check(cases=(replace(CASE, make_inputs=inputs),))
    assert result.status == "unverified" and "inactive" in result.reasons[0]


def test_translation_traps_raw_fp8_sentinel_and_exact_subnormal():
    plan = _build(_epoch(0, _op("a")))

    def inputs(*args):
        return {"x": np.arange(5, dtype=np.uint8)}, {}

    def decode(data):
        return {"sentinel": data["x"] == 128}

    def wrong(data):
        return {"sentinel": np.zeros_like(data["x"], dtype=bool)}

    def flush(data):
        return {"y": project_env(_copy(data)["y"], MTL4_F32_FTZ)}

    for env, spec in (
        (E4M3FNUZ, replace(CASE, make_inputs=inputs, make_candidate=lambda: wrong,
                         make_reference=lambda: decode)),
        (IEEE_F32, replace(CASE, make_candidate=lambda: flush)),
    ):
        result = validate_translation(plan, plan, contract=PrecisionContract(),
                                      reconstruct=lambda source: source, env=env, cases=(spec,))
        assert result.status == "fail" and result.tiers["adversarial"]["status"] == "fail", result


@pytest.mark.parametrize("fault,tier", [
    ("ordinary", "differential"), ("poison", "differential"), ("cliff", "adversarial"),
])
def test_translation_detects_faults(fault, tier):
    def candidate(inputs):
        got = _copy(inputs)
        x = inputs["x"]
        if (fault == "ordinary" or fault == "poison" and np.isnan(x[-1])
                or fault == "cliff" and x[0] == 2 ** 24):
            got["y"][0] = -42
        return got

    result = _check(cases=(replace(CASE, make_candidate=lambda: candidate),))
    assert result.status == "fail" and result.tiers[tier]["status"] == "fail", result


def test_translation_incomplete_evidence_and_timeouts():
    def slow(*args):
        time.sleep(.02)
        return _recipe(32, 128)[0]

    def slow_case(inputs):
        time.sleep(.02)
        return _copy(inputs)

    for options in (dict(cases=()), dict(reconstruct=None), dict(reconstruct=lambda *a: NotImplemented),
                    dict(budget_s=0.), dict(reconstruct=slow, tier_budgets=(.01, 10., 10.)),
                    dict(cases=(replace(CASE, make_candidate=lambda: slow_case),),
                         tier_budgets=(1., .01, 1.)),
                    dict(cases=(replace(CASE, family="causal"),)),
                    dict(cases=(replace(CASE, metadata=(("stateful", True),)),))):
        result = _check(**options)
        assert result.status == "unverified" and result.reasons, result
