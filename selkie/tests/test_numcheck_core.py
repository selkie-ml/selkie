"""CPU calibration and fault controls for numerical checks."""

from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from selkie.contracts import CanonicalTarget
from selkie.numeric import swar_e4m3fn_pack
from selkie.numpy_ref import _weight
from selkie.pack import pack_q4_g64, unpack_q4_g64
from selkie.numcheck.adjoint import check_surrogate_fd
from selkie.numcheck.bank import (
    ALL_LANES, LANES, lane_values,
    make_two_pass_inputs, project_interior, subnormal_fp16_values, subnormal_fp32_values,
)
from selkie.numcheck.invariants import (
    check_backward_support, check_batch_independence, check_causality, check_episode_wipe,
    check_pad_poison, check_replay, check_split_k,
)
from selkie.numcheck.oracle import check_atomic_policy, kl_metrics, separate_codec_error
from selkie.numcheck.registry import CPUAdapter, NumcheckRegistry, default_registry
from selkie.numcheck.runner import run_suite
from selkie.numcheck.types import AtomicPolicy, Tier


def test_kl_gate_uses_millibits_per_byte():
    target = CanonicalTarget()
    assert target.max_kl_mbpb == 0.25
    prefix = dict(causal_error=0, history_changes=0, path_mismatches=0, nonfinite=0)
    # For a uniform binary teacher and logits ±x, KL is log(cosh(x)).
    for limit in (0.2499, 0.2501):
        x = np.arccosh(np.exp(limit / (1000 * 0.37270415)))
        m = kl_metrics([x, -x], [0., 0.])
        assert m["kl_bpb"] == 0.37270415 * m["kl_nats"]
        assert m["kl_mbpb"] == 1000.0 * m["kl_bpb"]
        assert m["kl_mbpb"] == pytest.approx(limit, abs=1e-12)
        budgets = {2048: m["kl_mbpb"], 4096: target.max_kl_mbpb}
        if limit <= target.max_kl_mbpb:
            target.certify(kl_mbpb=budgets, **prefix)
        else:
            with pytest.raises(ValueError):
                target.certify(kl_mbpb=budgets, **prefix)


def _check_codec(candidate, represented, original):
    clean = separate_codec_error(candidate, represented, original)
    assert clean["implementation_error"]["max_abs"] <= 1e-6
    assert clean["representation_error"]["max_abs"] > 0
    faulty = separate_codec_error(candidate + 1., represented, original)
    assert faulty["implementation_error"]["max_abs"] > 0.99
    assert faulty["representation_error"] == clean["representation_error"]


def test_affine_q4_g64_bias_and_scale():
    x = np.linspace(-2., 5., 128, dtype=np.float32)[None]
    packed, scale, bias = pack_q4_g64(x)
    assert scale.shape == bias.shape == (1, 2)
    assert (bias != 0).all()
    codes = (packed[..., None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 15
    represented = (codes.reshape(1, 2, 64) * scale[..., None] + bias[..., None]).reshape(x.shape)
    _check_codec(unpack_q4_g64(packed, scale, bias), represented, x)


def test_nvfp4_g16_uses_signed_levels_and_fp8_scales():
    # Each pair of words packs one full group, low nibble first.
    words = np.array([[0x76543210, 0xfedcba98] * 2], dtype=np.uint32)
    scales = swar_e4m3fn_pack([[1., 2.]])
    gain = np.array([1344.], dtype=np.float32)
    candidate = _weight((words, scales, gain), "nvfp4")
    mag = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
    row = np.r_[mag, -mag]
    represented = np.r_[row * .5, row][None]
    _check_codec(candidate, represented, represented + .01)


def test_packed_gemm_distinguishes_representation_error_at_partial_group():
    spec = default_registry().get_case("quant_gemm")
    inputs, masks = spec.make_inputs(11, {"k": 67, "n": 5}, (0, 1))
    op = spec.make_candidate()
    got, ref = op(inputs), spec.make_reference()(inputs)
    assert inputs["w"].shape == (5, 128) and masks["w"].sum() == 61
    _, poisoned = make_two_pass_inputs(inputs, masks)
    other = op(poisoned)
    mathematical = inputs["x"] @ inputs["w"][:, :67].T
    for key in ("nvfp4", "q4", "w8a8"):
        assert got[key].tobytes() == other[key].tobytes()
        _check_codec(got[key], ref[key], mathematical)


@pytest.mark.parametrize("values,dtype", [(subnormal_fp32_values, np.float32),
                                          (subnormal_fp16_values, np.float16)])
def test_true_subnormals(values, dtype):
    x = values(128)
    assert x.dtype == dtype and x.shape == (128,)
    assert np.any(x > 0) and np.any(x < 0)
    assert np.all((x != 0) & (np.abs(x) < np.finfo(dtype).tiny))


def test_lane_streams_and_structural_boundaries():
    bank = lane_values(302, (16,))
    assert len(LANES) == 12 and bank.shape == (12, 16) and np.isfinite(bank).all()
    for lane in ALL_LANES:
        np.testing.assert_array_equal(lane_values(302, (16,), (lane,))[0], bank[lane])
    assert bank[3, 0] == 40 and (bank[6, ::2] == 80).all() and (bank[6, 1::2] == -80).all()
    assert bank[7, 0] == bank[7, 1] == .5
    bf16 = bank[4].astype(np.float32).view(np.uint32)
    representable = bank[4][(bf16 & 65535) == 0]
    assert np.any(representable < 0) and np.any(representable > 0)
    with pytest.raises(ValueError):
        make_two_pass_inputs({"x": np.array([0., np.inf])}, {"x": [False, True]})
    registry = default_registry()
    assert dict(registry.get_case("quant_gemm").default_shape)["k"] % 64 == 1
    assert dict(registry.get_case("causal_flash_attn").default_shape)["t"] == 7


def test_flush_to_zero_is_detected():
    report = run_suite(ops=("norm_swiglu_rope_ce",), mutation="subnormal_ftz_cliff", shrink=False)
    assert report.status == "fail" and report.failures
    assert report.autopsies[0].predicted_class == "subnormal_ftz_cliff"


def test_two_pass_inactive_poison_and_leak():
    inputs = dict(table=np.arange(9.).reshape(3, 3), ids=np.arange(3, dtype=np.int64))
    inactive = dict(table=inputs["table"] < 3, ids=np.array([False, False, True]))
    clean, poison = make_two_pass_inputs(inputs, inactive)
    assert all(np.isfinite(a).all() for a in clean.values())
    assert poison["ids"][-1] == np.iinfo(np.int64).max
    row = poison["table"][0]
    assert np.isnan(row).any() and np.isposinf(row).any() and np.isneginf(row).any()
    for key, mask in inactive.items():
        assert clean[key][~mask].tobytes() == poison[key][~mask].tobytes()
    assert check_pad_poison(lambda x: x["table"][1:], inputs, inactive).passed
    with np.errstate(invalid="ignore"):
        leak = check_pad_poison(lambda x: x["table"][1:] + 0 * x["table"][0], inputs, inactive)
    assert not leak.passed


def test_determinism_and_permutation_are_distinct():
    scores = np.array([[3., 3., 1.], [1., 2., 4.]])
    rows = np.array([[0, 0, 0], [1, 0, 1], [2, 1, 0]])
    runs = [rows, rows[::-1]]
    assert check_atomic_policy([rows, rows.copy()], AtomicPolicy.DETERMINISTIC).passed
    assert not check_atomic_policy(runs, AtomicPolicy.DETERMINISTIC).passed
    policy = AtomicPolicy.PERMUTATION_EQUIVALENT
    assert check_atomic_policy(runs, policy, scores=scores).passed
    duplicates = rows[[0, 0, 2]]
    assert not check_atomic_policy([duplicates, duplicates], policy, scores=scores).passed
    wrong_tie = rows.copy()
    wrong_tie[:2, 0] = [1, 0]
    assert not check_atomic_policy([wrong_tie, wrong_tie], policy, scores=scores).passed


def test_bounded_sum_allows_reordering_but_checks_local_error_and_mass():
    # The two orders round differently at 2**24, with exact cancellation
    # of the paired changes to total mass.
    big = 2.**24
    terms = np.array([[big, -big, 1], [-big, big, -1], [1, 0, 0], [0, 0, 0]], np.float32)
    base = terms.sum(axis=1)
    reordered = terms[:, [0, 2, 1]].sum(axis=1)
    assert not np.array_equal(base, reordered)

    def accepts(changed):
        return check_atomic_policy([base, changed, base], AtomicPolicy.BOUNDED_ATOMIC_SUM,
                                   terms=terms, fan_in=[3, 3, 1, 0]).passed

    assert accepts(reordered)
    assert not accepts(base + np.array([32, -32, 0, 0], np.float32))
    assert not accepts(base + np.array([1, 0, 0, 0], np.float32))
    for i in (2, 3):
        changed = base.copy()
        changed[i] = np.nextafter(changed[i], np.float32(-1))
        assert not accepts(changed)


def _routing_report(candidate, checks=None):
    spec = replace(default_registry().get_case("topk_moe"), make_candidate=lambda: candidate)
    registry = NumcheckRegistry((spec,)).register_backend("cpu", CPUAdapter)
    return run_suite(registry=registry, checks=checks, shrink=False)


@pytest.mark.parametrize("fault", [None, "duplicate", "singleton", "weight"])
def test_routing_policies_apply_to_forward_and_poison_replay(fault):
    base = default_registry().get_case("topk_moe").make_candidate()
    calls = []

    def candidate(inputs):
        out = base(inputs)
        calls.append(1)
        if len(calls) % 2:
            out["dispatch"] = out["dispatch"][::-1]
        counts = np.bincount(out["ids"].ravel(), minlength=out["mass"].size)
        if len(calls) == 2:
            # Admissible parallel reduction noise, much larger than FP64 epsilon.
            i = np.argmax(counts)
            assert counts[i] > 1
            out["mass"][i] += 1.e-8
            if fault == "duplicate":
                out["dispatch"][0] = out["dispatch"][1]
            if fault == "singleton":
                j = np.flatnonzero(counts == 1)[0]
                out["mass"][j] = np.nextafter(out["mass"][j], np.inf)
            if fault == "weight":
                out["weights"][0, 0] = np.nextafter(out["weights"][0, 0], np.inf)
        return out

    report = _routing_report(candidate)
    assert report.exit_code == (0 if fault is None else 1)
    checks = report.cases[0]["checks"]
    assert all(c.passed for c in checks if c.name.startswith("forward."))
    assert all(c.passed for c in checks if c.name == "replay_identity") == (fault is None)


@pytest.mark.parametrize("field", ["mass", "dispatch"])
def test_atomic_repeat_snapshots_before_buffer_reuse(field):
    spec = default_registry().get_case("topk_moe")
    candidate = spec.make_candidate()
    shared = {}
    calls = []

    def op(data):
        calls.append(1)
        for key, value in candidate(data).items():
            if key not in shared:
                shared[key] = np.empty_like(value)
            np.copyto(shared[key], value)
        if len(calls) == 2:
            if field == "mass":
                shared["mass"][0] += 1
            else:
                shared["dispatch"][0] = shared["dispatch"][1]
        return shared

    inputs, _ = spec.make_inputs(3, dict(spec.default_shape), (0, 1))
    ref = spec.make_reference()(inputs)
    records = list(spec.probes(op, inputs, op(inputs), ref, Tier.QUICK, {"atomic"}))
    policy = dict(spec.output_policies)[field]
    assert len(calls) == 3
    assert any(r.name == policy.value and not r.passed for r, _, _ in records)
    calls.clear()
    shared.clear()
    assert _routing_report(op, ("atomic",)).exit_code == 1


def test_projection_keeps_high_dimensional_rademacher_fd_in_cell():
    rng = np.random.default_rng(9)
    x = rng.integers(-7, 7, size=8192) + .5
    v, u = rng.choice([-1., 1.], (2, x.size))
    projected = project_interior(x, scale=1., margin=1e-2)
    assert np.max(np.abs(projected - np.rint(projected))) <= .49 + 1e-12
    for sign in (-1, 1):
        np.testing.assert_array_equal(np.rint(projected + sign * 2e-6 * v), np.rint(projected))
    assert check_surrogate_fd(lambda z: z, lambda z, c: c, projected, v, u, cell=np.rint).passed
    assert not check_surrogate_fd(lambda z: z, lambda z, c: -c, projected, v, u, cell=np.rint).passed


def _exercise_case(name):
    spec = default_registry().get_case(name)
    inputs, inactive = spec.make_inputs(31, dict(spec.default_shape), (0, 7))
    clean, poison = make_two_pass_inputs(inputs, inactive)
    op = spec.make_candidate()
    got, other = op(clean), op(poison)
    ref = spec.make_reference()(clean)
    assert got.keys() == other.keys() == ref.keys()
    for key, value in got.items():
        assert np.isfinite(value).all() and value.tobytes() == other[key].tobytes()
        np.testing.assert_allclose(value, ref[key], atol=1e-12, rtol=0)
    records = {r.name: r for r, _, _ in spec.probes(op, clean, got, ref, Tier.QUICK,
                                                    frozenset(spec.check_kinds))}
    assert records and all(r.passed for r in records.values())
    return spec, clean, got, records


def test_kv_commit_discrete_forward_and_continuous_ste():
    spec, inputs, got, records = _exercise_case("kv_quant_commit")
    x = inputs["kv"][:, :, :-1]
    assert got["codes"].dtype == np.uint8
    for stream, scale in enumerate((16., 32.)):
        np.testing.assert_array_equal(got["codes"][:, stream], swar_e4m3fn_pack(x[:, stream] * scale))
    np.testing.assert_allclose(spec.surrogate_primal(x), x, rtol=0, atol=1e-12)
    assert records["anchored_adjoint"].passed
    assert dict(records["surrogate_fd"].details)["cell_preserved"]


def test_sparse_indexer_returns_pending_blocks_and_causal_ids():
    _, inputs, got, records = _exercise_case("sparse_indexer_attention")
    assert set(got) == {"out", "key", "value", "blocks", "raw", "selected_ids"}
    np.testing.assert_allclose(got["blocks"][:, ::2], 0, atol=1e-12)
    assert np.linalg.norm(got["blocks"][:, 1::2]) > 0
    ids = got["selected_ids"]
    assert np.all(ids <= np.arange(ids.shape[1])[None, :, None])
    np.testing.assert_array_equal((ids >= 0).sum(-1), [[1, 2, 3, 2, 3, 2]] * len(inputs["x"]))
    assert records["pre_mask_norm_vjp"].passed and records["pre_mask_key_vjp"].passed


def test_poison_pass_reuses_cpu_operator_and_catches_leak():
    options = dict(ops=("shortlist_dw_prefix",), shrink=False)
    clean = run_suite(**options)
    assert clean.ok and clean.cost.compile_count == 0
    leak = run_suite(mutation="oob_pad_poison_read", **options)
    assert leak.status == "fail" and leak.failures
    assert leak.autopsies[0].predicted_class == "oob_pad_poison_read"


def test_causality_needs_positive_control_and_backward_support():
    x = np.arange(8., dtype=np.float64)
    assert check_causality(np.cumsum, x, 3).passed
    assert not check_causality(lambda a: a + np.roll(a, -1), x, 3).passed
    dead = check_causality(np.zeros_like, x, 3)
    assert not dead.passed and not dict(dead.details)["positive_control"]
    u = np.ones_like(x)
    assert check_backward_support(lambda z, c: c[::-1].cumsum()[::-1], x, u, 4).passed
    assert not check_backward_support(lambda z, c: c.cumsum(), x, u, 4).passed


def test_batch_and_split_k_controls():
    x = np.random.default_rng(13).normal(size=(3, 17))
    assert check_batch_independence(lambda a: a.sum(-1), x).passed
    assert not check_batch_independence(lambda a: a + a.mean(0), x).passed

    def reduce(a, split_k):
        return sum(part.sum(-1) for part in np.array_split(a, split_k, axis=-1))

    assert check_split_k(reduce, x).passed
    assert not check_split_k(lambda a, split_k: reduce(a, split_k) + split_k, x).passed


def test_episode_wipe_and_replay_controls():
    state = np.zeros(3)
    a, b, c, d = np.arange(12.).reshape(4, 3)

    def accumulate(x):
        state[:] += x
        return state

    assert check_episode_wipe(accumulate, lambda: state.fill(0), b, a).passed
    assert not check_episode_wipe(accumulate, lambda: None, b, a).passed
    assert check_replay(lambda x: x, a, b, c, d, recaptures=lambda: 0).passed
    assert not check_replay(lambda x: a, a, b, c, d).passed
    counts = iter((0, 1))
    assert not check_replay(lambda x: x, a, b, c, d, recaptures=lambda: next(counts)).passed


def test_live_quick_cli():
    result = subprocess.run([sys.executable, "-B", "-m", "selkie", "numcheck", "--tier", "quick",
                             "--backend", "cpu", "--json"], text=True, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr or result.stdout
    report = json.loads(result.stdout)
    assert report["ok"] is True and report["checks_summary"]["verdict"] == "✓"


def _priority_probes(name, wrap):
    spec = default_registry().get_case(name)
    inputs, _ = spec.make_inputs(31, dict(spec.default_shape), (0, 7))
    op = wrap(spec.make_candidate())
    got = op(inputs)
    ref = spec.make_reference()(inputs)
    return {r.name: (r, a, b) for r, a, b in spec.probes(
        op, inputs, got, ref, Tier.QUICK, frozenset(spec.check_kinds))}


@pytest.mark.parametrize("name", ["kv_quant_commit", "sparse_indexer_attention"])
def test_priority_gradient_probes_require_the_supplied_operator(name):
    def wrap(op):
        def candidate(inputs):
            if "vjp_cotangent" in inputs:
                raise RuntimeError("candidate pullback unavailable")
            return op(inputs)
        return candidate

    with pytest.raises(RuntimeError, match="candidate pullback unavailable"):
        _priority_probes(name, wrap)


@pytest.mark.parametrize("name,gradient,checks", [
    ("kv_quant_commit", "kv_vjp", ("anchored_adjoint", "surrogate_fd")),
    ("sparse_indexer_attention", "key_vjp", ("clean_key_vjp",)),
    ("sparse_indexer_attention", "norm_vjp", ("clean_norm_vjp",)),
])
def test_priority_gradient_probes_detect_consistently_wrong_vjp(name, gradient, checks):
    def wrap(op):
        def candidate(inputs):
            result = op(inputs)
            if gradient in result:
                result[gradient].flat[0] += .25
            return result
        return candidate

    records = _priority_probes(name, wrap)
    for key in checks:
        record, observed, expected = records[key]
        assert not record.passed
        assert observed.flat[0] - expected.flat[0] == pytest.approx(.25)


def test_sparse_poison_vjp_snapshots_shared_output():
    def wrap(op):
        buffers = {}

        def candidate(inputs):
            result = op(inputs)
            if "vjp_cotangent" not in inputs:
                return result
            for key, value in result.items():
                buffers.setdefault(key, np.empty_like(value))[:] = value
            if np.isnan(inputs["x"]).any():
                buffers["norm_vjp"][0] += 1.
            return buffers
        return candidate

    records = _priority_probes("sparse_indexer_attention", wrap)
    assert records["clean_norm_vjp"][0].passed
    record, observed, expected = records["pre_mask_norm_vjp"]
    assert not record.passed and not np.shares_memory(observed, expected)
    assert observed[0] - expected[0] == pytest.approx(1.)


