"""Execution codecs, per-visit selection and shared-prefix attention safety."""
from dataclasses import fields, replace

import pytest
from selkie.tests.graphs import stencil_block

from selkie.models.synthetic import shortlist_decoder
from selkie import dsl
from selkie.algebra.fidelity import DEFAULT_APPROX_BUDGET_MBPB, FidelityTier
from selkie.contracts import CanonicalTarget, VerificationError
from selkie.lower.dsl import verify_deployment_overlay
from selkie.lower.execution_plan import RoundControlBlock
from selkie.ops import OP_ATTR_SCHEMAS, V1_OP_ATTR_SCHEMAS, OpKind
from selkie.verifier import verify_codec_provenance_overlay as verify


NVFP4 = "nvfp4_e2m1_e4m3"
SPARSE_MOE = dsl.ProvenanceTag("bf16", prior_codec=NVFP4)
CALIBRATED = replace(SPARSE_MOE, allow_lossy_repack=True, calibration_digest="calibration")
BF16 = dsl.ProvenanceTag("bf16")


def _lossy(source=SPARSE_MOE, *, name="coarse_lut4", kl=.25, tier=FidelityTier.BOUNDED_METRIC):
    pack = dsl.PiecePack((name,), 4.0, max_kl_mbpb=kl)
    return dsl.ExecutionCodecLowering(name, "expert", pack, source, "int8_mma", tier)


def _overlay(*lowerings, **options):
    return dsl.DeploymentOverlay(codec_lowerings=lowerings, **options)


def _forged(record, *, cls=None, **changes):
    """Simulate deserialization bypassing all descriptor constructors."""
    result = object.__new__(cls or type(record))
    for field in fields(record):
        object.__setattr__(result, field.name, getattr(record, field.name))
    for key, value in changes.items():
        object.__setattr__(result, key, value)
    return result


@pytest.fixture(scope="module")
def model():
    return stencil_block(max_len=128, max_verify_m=4)


def test_unchanged_defaults_schemas_and_round_abi(model):
    overlay = dsl.DeploymentOverlay()
    assert overlay.codec_lowerings == overlay.visit_bindings == overlay.shared_prefix_attn_tiles == ()
    assert len(OP_ATTR_SCHEMAS) == len(OpKind) == 24
    assert len(V1_OP_ATTR_SCHEMAS) == 20
    assert len(RoundControlBlock().pack()) == 256
    verify(overlay)
    verify_deployment_overlay(model, overlay)


@pytest.mark.parametrize("source", [
    SPARSE_MOE,
    replace(CALIBRATED, allow_lossy_repack=False),
    replace(CALIBRATED, calibration_digest=""),
    dsl.ProvenanceTag(NVFP4, prior_codec="none"),
])
def test_lossy_repack_requires_opt_in_and_calibration(source):
    with pytest.raises(VerificationError):
        verify(_overlay(_lossy(source)))


def test_blank_calibration_digest():
    with pytest.raises(VerificationError):
        replace(CALIBRATED, calibration_digest="   ")
    bad = _forged(CALIBRATED, calibration_digest="   ")
    with pytest.raises(VerificationError):
        verify(_overlay(_forged(_lossy(CALIBRATED), provenance=bad)))


@pytest.mark.parametrize("kl", [0., DEFAULT_APPROX_BUDGET_MBPB, 1.01])
def test_repack_requires_positive_kl_within_budget(kl):
    with pytest.raises(VerificationError):
        verify(_overlay(_lossy(CALIBRATED, kl=kl)))


@pytest.mark.parametrize("tier", [FidelityTier.EXACT_0ULP, FidelityTier.REAL_EXACT_BOUNDED_FP])
def test_lossy_cannot_claim_exactness(tier):
    with pytest.raises(VerificationError):
        verify(_overlay(_lossy(CALIBRATED, tier=tier)))


def test_calibrated_repack_and_caller_budget():
    overlay = _overlay(_lossy(CALIBRATED))
    verify(overlay)
    verify(overlay, max_lossy_kl_mbpb=.25)
    with pytest.raises(VerificationError):
        verify(overlay, max_lossy_kl_mbpb=.20)
    with pytest.raises(VerificationError):
        verify(overlay, max_lossy_kl_mbpb=1.5)


@pytest.mark.parametrize("name,dtype,tier,bits", [
    ("map162", "int8_mma", FidelityTier.EXACT_0ULP, 8.),
    ("bf16_nax", "bf16_mma", FidelityTier.REAL_EXACT_BOUNDED_FP, 16.),
])
def test_lossless_sparse_moe_repack(name, dtype, tier, bits):
    pack = dsl.PiecePack((name,), bits, is_lossless_repack=True)
    lowering = dsl.ExecutionCodecLowering(name, "expert", pack, SPARSE_MOE, dtype, tier)
    verify(_overlay(lowering))
    exact = dsl.PrecisionContract("exact_0ulp")
    if tier is FidelityTier.EXACT_0ULP:
        verify(_overlay(lowering, precision=exact))
    else:
        with pytest.raises(VerificationError):
            verify(_overlay(lowering, precision=exact))


@pytest.mark.parametrize("name", ["u9_coarse_lut4_s8", "odd_uniform_r4_g16"])
def test_first_quantization_obeys_explicit_precision(name):
    lowering = _lossy(BF16, name=name)
    verify(_overlay(lowering))
    with pytest.raises(VerificationError):
        verify(_overlay(lowering, precision=dsl.PrecisionContract("exact_0ulp")))
    for zero in (dsl.PrecisionContract("opt_in_quality_gated"),
                 dsl.PrecisionContract("opt_in_quality_gated", max_delta_mbpb=.5)):
        with pytest.raises(VerificationError):
            verify(_overlay(lowering, precision=zero))
    with pytest.raises(VerificationError):
        verify(_overlay(_lossy(BF16, name=name, kl=0.),
                        precision=dsl.PrecisionContract("opt_in_quality_gated")))
    verify(_overlay(_lossy(BF16, name=name, kl=0.),
                    precision=dsl.PrecisionContract("opt_in_quality_gated", max_delta_mbpb=.5)))
    policy = dsl.PrecisionContract("opt_in_quality_gated", max_kl_mbpb=.1)
    with pytest.raises(VerificationError):
        verify(_overlay(lowering, precision=policy))
    verify(_overlay(_lossy(BF16, name=name, kl=.1), precision=policy))


def _tile_overlay(*, mode="shared_prefix_ro", prefix=32, prefix_ro=True, shared_only=True,
                  guarded=False, include_obs=True):
    tile = dsl.SharedPrefixAttnTile("l0.attention", shared_only=shared_only,
                                    require_positive_prefix_span=guarded)
    obs = (dsl.ObservableContract("decode_step", 1, prefix=prefix, prefix_ro=prefix_ro)
           if include_obs else None)
    return _overlay(batch=dsl.BatchTopology(prefix_mode=mode),
                    observable_contract=obs,
                    shared_prefix_attn_tiles=(tile,))


def test_unguarded_tile_requires_private_streams_excluded():
    overlay = _tile_overlay()
    with pytest.raises(VerificationError):
        verify(overlay)
    verify(overlay, allow_mixed_private=False)


@pytest.mark.parametrize("change", [
    dict(mode="none"), dict(shared_only=False), dict(prefix=0, prefix_ro=False),
    dict(prefix_ro=False), dict(include_obs=False),
])
def test_only_guarded_tile_safe_without_guaranteed_shared_prefix(change):
    with pytest.raises(VerificationError):
        verify(_tile_overlay(**change), allow_mixed_private=False)
    verify(_tile_overlay(**change, guarded=True))


@pytest.mark.parametrize("op_id", ["missing", "embedding"])
def test_tile_must_target_attention(model, op_id):
    tile = dsl.SharedPrefixAttnTile("l0.attention")
    verify(_overlay(shared_prefix_attn_tiles=(tile,)), model=model)
    with pytest.raises(VerificationError):
        verify(_overlay(shared_prefix_attn_tiles=(replace(tile, op_id=op_id),)), model=model)


def _visits(*bindings):
    return _overlay(_lossy(BF16, name="u9_coarse_lut4_s8"), _lossy(BF16, name="odd_uniform_r4_g16"),
                    visit_bindings=bindings)


MIDDLE = dsl.VisitBinding((6, 18), "expert", "odd_uniform_r4_g16")
OUTER = dsl.VisitBinding((0, 6), "expert", "u9_coarse_lut4_s8")


def test_hybrid_visits_and_disjoint_prefix_classes():
    verify(_visits(OUTER, MIDDLE, replace(OUTER, visit_span=(18, 24))), max_visits=24)
    verify(_visits(replace(MIDDLE, prefix_class="shared_prefix"),
                   replace(OUTER, visit_span=(6, 18), prefix_class="private_stream")))


@pytest.mark.parametrize("bindings", [
    (MIDDLE, MIDDLE),
    (replace(MIDDLE, visit_span=(6, 12)), replace(OUTER, visit_span=(11, 18))),
    (MIDDLE, replace(MIDDLE, prefix_class="shared_prefix")),
    (replace(MIDDLE, prefix_class="private_stream"), MIDDLE),
    (MIDDLE, replace(MIDDLE, role="middle")),
    (replace(MIDDLE, lowering_id="missing"),),
    (replace(MIDDLE, target_family="head"),),
])
def test_ambiguous_or_unresolved_bindings(bindings):
    with pytest.raises(VerificationError):
        verify(_visits(*bindings), max_visits=24)


def test_visit_limits(model):
    end = len(model.visits)
    overlay = _visits(replace(OUTER, visit_span=(0, end + 1)))
    verify(overlay, max_visits=end + 1)
    with pytest.raises(VerificationError):
        verify(overlay, max_visits=end)
    with pytest.raises(VerificationError):
        verify(overlay, model=model)


@pytest.mark.parametrize("field,value", [
    ("tile_m_min", True), ("lut_bytes", False), ("is_lossless_repack", True),
    ("bits_per_weight", float("nan")), ("bits_per_weight", float("inf")),
    ("max_kl_mbpb", float("nan")), ("max_kl_mbpb", float("inf")),
])
def test_piece_pack_checks_repeated_at_verification(field, value):
    lowering = _lossy(CALIBRATED)
    with pytest.raises(VerificationError):
        replace(lowering.piece_pack, **{field: value})
    bad = _forged(lowering.piece_pack, **{field: value})
    overlay = _overlay(_forged(lowering, piece_pack=bad))
    with pytest.raises(VerificationError):
        verify(overlay)


@pytest.mark.parametrize("group,field,value", [
    ("visit_bindings", "visit_span", (False, 6)),
    ("visit_bindings", "visit_span", (0, True)),
    ("shared_prefix_attn_tiles", "kv_tile", True),
    ("codec_lowerings", "exactness_tier", FidelityTier.BOUNDED_METRIC.value),
])
def test_forged_field_types(group, field, value):
    tile = dsl.SharedPrefixAttnTile("l0.attention")
    overlay = replace(_visits(OUTER), shared_prefix_attn_tiles=(tile,))
    verify(overlay)
    first, *rest = getattr(overlay, group)
    bad = _forged(overlay, **{group: (_forged(first, **{field: value}), *rest)})
    with pytest.raises(VerificationError):
        verify(bad)


def test_forged_extra_slot():
    class ExtendedPack(dsl.PiecePack):
        __slots__ = ("extra",)

    lowering = _lossy(CALIBRATED)
    bad = _forged(lowering.piece_pack, cls=ExtendedPack, extra="unverified")
    overlay = _overlay(_forged(lowering, piece_pack=bad))
    with pytest.raises(VerificationError):
        verify(overlay)


@pytest.mark.parametrize("group,change", [
    ("codec_lowerings", dict(exec_dtype="scalar")),
    ("shared_prefix_attn_tiles", dict(kv_tile=64)),
    ("visit_bindings", {}),
])
def test_forged_duplicate_ids(group, change):
    tile = dsl.SharedPrefixAttnTile("l0.attention")
    overlay = replace(_visits(OUTER), shared_prefix_attn_tiles=(tile,))
    first, *rest = getattr(overlay, group)
    bad = _forged(overlay, **{group: (first, replace(first, **change), *rest)})
    with pytest.raises(VerificationError):
        verify(bad)


def test_deployment_checks_provenance(model):
    policy = dsl.PrecisionContract("opt_in_quality_gated", max_kl_mbpb=.25)
    valid = _overlay(_lossy(CALIBRATED, kl=.25), precision=policy)
    verify(valid, model=model)
    verify_deployment_overlay(model, valid)
    for invalid in (_overlay(_lossy(CALIBRATED, kl=.25)),
                    _overlay(_lossy(CALIBRATED, kl=.5),
                             precision=dsl.PrecisionContract("opt_in_quality_gated", max_kl_mbpb=.5)),
                    _overlay(_lossy()), _overlay(visit_bindings=(MIDDLE,)),
                    _overlay(shared_prefix_attn_tiles=(dsl.SharedPrefixAttnTile("embedding"),))):
        with pytest.raises(VerificationError):
            verify(invalid, model=model)
        with pytest.raises(VerificationError):
            verify_deployment_overlay(model, invalid)
    tight = replace(model, contract=CanonicalTarget(max_kl_mbpb=.25))
    over = _overlay(_lossy(CALIBRATED, kl=.5),
                    precision=dsl.PrecisionContract("opt_in_quality_gated", max_kl_mbpb=.5))
    draft = shortlist_decoder(tiny=True, max_len=128, max_verify_m=4)
    for target, overlay in ((tight, over), (draft, valid)):
        with pytest.raises(VerificationError):
            verify(overlay, model=target)
        with pytest.raises(VerificationError):
            verify_deployment_overlay(target, overlay)
