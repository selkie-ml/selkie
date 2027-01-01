"""Host regressions for numerical, layout and proof contracts."""
from dataclasses import replace
from fractions import Fraction
from math import ceil
from timeit import repeat
from types import SimpleNamespace

import numpy as np
import pytest

from selkie import dsl, numpy_ref
from selkie.algebra import fidelity as f
from selkie.algebra.layout import Layout, ScaleLayout, Shape, Stride, Swizzle, TiledCopy
from selkie.algebra.verify import check_stochastic_dag
from selkie.backends.cuda_cute.causal_slice_lower import lower_cuda_work_window
from selkie.backends.cuda_cute.kernel_utils import split16_residual_bound
from selkie.backends.metal4 import qwen4_kernels, registry
from selkie.backends.metal4.inkling_ms_spec_moe_hybrid import build_map162_tables
from selkie.backends.tpu_pallas.causal_slice_lower import lower_pallas_work_window
from selkie.codegen import emit_program, schedule_program
from selkie.contracts import OrderPolicy, VerificationError
from selkie.ir import TensorSpec
from selkie.lower import CODEC_CATALOG
from selkie.lower.execution_plan import BarrierKind, EpochStep, FillNode, ExecutionPlan, compute_plan_digest
from selkie.lower.subgraph_ir import Elementwise, RowOrBlockReduce, _candidate_reduce, eval_subgraph_fp64
from selkie.numeric import bf16_fence_np
from selkie.speculate.q048_verify import Q048_SCALE as S, _q048_exact_offer_state, q048_sample_verify
from selkie.speculate.sibling_coupling import residual_sibling_coupling_exact
from selkie.tests.test_compile_scaling import LIMIT, _count
from selkie.tests.test_w35_subgraph_codegen import Recipe
from selkie.verifier import _verify_visit_bindings, verify_chain_witness


def test_b1_signed_map162_rounds_nvfp4():
    rows, ids = build_map162_tables()
    # Equal unit scales, negative E2M1 magnitude 0.5.
    assert -int(rows[ids[56, 56], 1]) * 6 / 127 != -.5
    entry = CODEC_CATALOG["map162_nvfp4_int8"]
    assert entry.exactness_tier is f.FidelityTier.BOUNDED_METRIC
    assert not entry.piece_pack.is_lossless_repack and entry.piece_pack.max_kl_mbpb == .25


@pytest.mark.parametrize("dims", [(1, 1, 1, 1), (64, 64, 128, 64)])
def test_b2_chain_underflow_in_either_association(dims):
    m, k, r, n = dims
    shapes = ((m, k), (k, r), (r, n))
    a, b, c = [np.full(s, 2.**e, np.float32) for s, e in zip(shapes, (100, -126, -24))]
    for x in (a, b, c):
        np.testing.assert_array_equal(bf16_fence_np(x), x)
    gap = abs((a @ b) @ c - a @ (b @ c))
    relative = f.chain_error_bound(k, r) * (k * r * 2.**-50)
    floor = f.chain_underflow_bound(k, r, max_abs_a=2.**100, max_abs_c=2.**-24)
    assert np.all(gap == k * r * 2.**-50) and np.all(gap > relative)
    assert np.all(gap <= relative + floor)
    assert floor == f.chain_underflow_bound(r, k, max_abs_a=2.**-24, max_abs_c=2.**100)
    if k > 1:
        tier = f.FidelityTier.REAL_EXACT_BOUNDED_FP
        witness = dsl.AlgebraicRewriteWitness(dsl.AlgebraicRuleId.MATRIX_CHAIN, ("AB", "(AB)C"),
                                             ("BC", "A(BC)"), "AB", dims, tier,
                                             f.chain_error_bound(k, r), "AB", 4 * k * n)
        policy = dsl.AlgebraicExposurePolicy(0, tier, "bounded_tensor", .01)
        verify_chain_witness(witness, shapes, policy, abs_floor=f.chain_underflow_bound(k, r))
        with pytest.raises(VerificationError, match="underflow"):
            verify_chain_witness(witness, shapes, policy, abs_floor=0.)


def test_b2_fp64_half_quantum():
    a, b, c = 2.**1000, 2.**-1022, 2.**-53
    assert (a * b) * c - a * (b * c) == 2.**-75
    assert f.chain_underflow_bound(1, 1, 53, max_abs_a=a, max_abs_c=c) >= 2.**-75


@pytest.mark.parametrize("width,suffix", [(7, ""), (8, "4")])
@pytest.mark.parametrize("moe", [False, True])
def test_b3_hc_injection_rounds_before_rms(width, suffix, moe):
    sources = []
    tape = SimpleNamespace(c=SimpleNamespace(d_model=width, streams=2, top_k=2), bucket=1,
                           emit=lambda *args: sources.append(args[-1]))
    qwen4_kernels._hc_norm(tape, "", inject=True, reduce_moe=moe)
    body, = sources
    steps = ("val = fma(", f"stored = bfloat{suffix}(val)", "h[base+i] = stored",
             f"val = float{suffix}(stored)", "live[i/T] = val", "ss = fma(")
    positions = [body.index(step) for step in steps]
    assert positions == sorted(positions)


def test_b6_unspecified_empty_and_override_masks():
    def active(window, override=None):
        cuda = lower_cuda_work_window(window, arch="sm90", bucket_m=128, row_bytes=128,
                                      base_ptr=4096, expert_mask=override)
        pallas = lower_pallas_work_window(window, arch="v6e", bucket_m=128, expert_mask=override)
        return cuda.issue_group(0, 1), pallas.issue_dma(0, 0)

    def digest(window):
        fill = FillNode("fill", 1, 0, 256, work_window=window)
        epoch = EpochStep(0, False, BarrierKind.NONE, (), (fill,))
        return compute_plan_digest(ExecutionPlan(1, "", None, (), 0, 1, -1, (epoch,), (), (), ()))

    default = dsl.WorkWindow("fill", 0, 1, 1)
    empty = replace(default, expert_mask=0)
    assert active(default) == active(empty, 1) == (True, True)
    assert active(empty) == active(default, 0) == (False, False)
    assert digest(default) != digest(empty)


def test_b7_large_layout_proofs_under_one_millisecond():
    data = Layout(Shape((512, 1024)), Stride((1024, 1)), unit_bits=4)
    threads = Layout(Shape((512,)), Stride((512,)), unit_bits=16)
    values = Layout(Shape((1024,)), Stride((1,)))
    swizzle = Swizzle(3, 7, 10)

    def prove():
        assert data.is_injective()
        ScaleLayout((1, 16), data, 8, "nvfp4", swizzle)
        TiledCopy(8, threads, values, swizzle)

    assert min(repeat(prove, number=1, repeat=5)) < .001
    with pytest.raises(ValueError, match="aliased"):
        TiledCopy(8, replace(threads, stride=Stride((511,))), values)
    with pytest.raises(ValueError, match="bounds"):
        TiledCopy(8, Layout(Shape((1,)), Stride((0,))), Layout(Shape((513,)), Stride((1,))), swizzle)


def _metal_reduction(monoid, outputs):
    sources = []
    tape = SimpleNamespace(emit=lambda *args, **kw: sources.append(args[-1]))
    ctx = SimpleNamespace(tape=tape, tensors={"x": TensorSpec("x", "f32", (1, 2))},
                          bucket=1, debug_logits=False)
    registry._g_reduce(ctx, SimpleNamespace(inputs=("x",), outputs=outputs), dict(monoid=monoid))
    return sources[0]


def test_b10_empty_softmax():
    x = np.full((1, 2), -np.inf, np.float32)
    g = Recipe("empty", m=1, d=2)
    g.load("x", "md")
    op = RowOrBlockReduce("y", "softmax", "x", "d")
    g.ops.append(op)
    g.store("out", "md", "y")
    p = g.program()
    for result in (numpy_ref._reduce(x, "softmax"), eval_subgraph_fp64(p, dict(x=x))["out"],
                   _candidate_reduce(op, dict(x=x), p.validate(), dict(p.dims))):
        np.testing.assert_array_equal(result.view(np.uint32), [[0, 0]])
    assert "0xff800000u ? 0.f" in _metal_reduction("softmax", (TensorSpec("out", "f32", x.shape),))


def test_b10_argmax_pair_first_finite_and_positive_zero():
    x = np.array([[-0., 0.], [0., -0.], [-0., -0.], [np.nan, -0.], [np.inf, -np.inf]], np.float32)
    ids, peak, bad = numpy_ref._reduce(x, "argmax_pair")
    assert ids.tolist() == [0, 0, 0, 1, -1] and bad.tolist() == [False, False, False, True, True]
    assert peak.view(np.uint32).tolist() == [0, 0, 0, 0, 0xff800000]
    body = _metal_reduction("argmax_pair", (TensorSpec("id", "i32", (1,)), TensorSpec("p", "f32", (1,)),
                                           TensorSpec("bad", "bool", (1,))))
    assert "if (!finite_bits(x)) bad=true" in body
    assert body.index("x>peak") < body.index("0x80000000u) peak=0.f") < body.index("out1[row]")


def test_b11_one_third_boundary_uses_more_entropy_only_when_needed():
    args = ([0], [1, S-1], [([0, 1], [3, S-3])])
    cut = (1 << 64) // 3
    assert q048_sample_verify(*args, [cut - 1]) == (0, 1)
    with pytest.raises(ValueError, match="Exhausted"):
        q048_sample_verify(*args, [cut])
    assert q048_sample_verify(*args, [cut, 0]) == (0, 2)
    assert q048_sample_verify(*args, [cut, (1 << 64) - 1]) == (1, 2)


@pytest.mark.parametrize("target,first", [((1, S-1), (3, S-3)),
                                         ((S//16, S//8, S//4, 9*S//16), (S//4, 3*S//4))])
def test_b11_exact_marginal_over_all_proposal_paths(target, first):
    def probabilities(counts):
        return tuple(Fraction(x, S) for x in counts)

    p = probabilities(target)
    marginal = [Fraction(0)] * len(p)
    for a, qa in enumerate(probabilities(first)):
        for b in ((None,) if len(p) == 2 else (1-a, 2)):
            tokens, laws, reach = [a], [((0, 1), first)], qa
            if b is not None:
                tokens.append(b)
                laws.append(((1-a, 2), (S//2, S//2)))
                reach /= 2
            _, masses, miss, residual = _q048_exact_offer_state(tokens, target, laws)
            assert (tuple(masses), miss, tuple(residual)) == residual_sibling_coupling_exact(
                tokens, p, [(ids, probabilities(q)) for ids, q in laws])
            emitted = [miss * x for x in residual]
            for token, mass in zip(tokens, masses):
                emitted[token] += mass
            # Probe the first and last complete raw-word intervals in each
            # exact bin, independently of the sampler's own recursion.
            left = Fraction(0)
            for token, mass in enumerate(emitted):
                if mass:
                    first_word = ceil(left * 2**64)
                    last_word = int((left + mass) * 2**64) - 1
                    for word in (first_word, last_word):
                        assert q048_sample_verify(tokens, target, laws, [word]) == (token, 1)
                marginal[token] += reach * mass
                left += mass
    assert tuple(marginal) == p


@pytest.mark.parametrize("target", ["cuda", "hip", "msl", "pallas"])
def test_b12a_cache_key_binds_operator(target):
    def keys(op):
        g = Recipe("unary", m=1, d=128)
        g.load("x", "md")
        g.ops.append(Elementwise("y", op, ("x",)))
        g.store("out", "md", "y")
        p = g.program()
        return (schedule_program(p, target).cache_key, emit_program(p, target).cache_key,
                emit_program(p, target, order_policy=OrderPolicy.ORDERED).cache_key)

    assert all(a != b for a, b in zip(keys("exp"), keys("log")))


def test_b12b_refinement_must_write_every_byte():
    slot = f.SlotSlice(1, "episode_rw", 4, 8)
    delta = f.SlotSlice(2, "scratch_temp")
    writer = f.StochasticNode("w", fidelity=f.Fidelity.approx(.1), state_writes=(slot,))
    reader = f.StochasticNode("r", parents=("w",), state_reads=(slot, delta),
                              bit_plane_witness=f.BitPlaneRefineWitness(1, 2, "nested_lattice", True, True))

    def errors(*writes):
        dag = f.StochasticTransitionDAG((writer, replace(reader, state_writes=writes)))
        return [v.code for v in check_stochastic_dag(dag)]

    half = replace(slot, nbytes=4)
    assert errors() == errors(half) == errors(delta) == ["unverified_approx_kv_commit"]
    assert errors(half, replace(half, offset=8)) == []


def test_b12c_split16_two_term_error():
    x = np.array([1 + 2**-8 + 2**-17, -2.**-134, 2.**-149, -1.], np.float32)
    hi = bf16_fence_np(x)
    lo = bf16_fence_np(x - hi)
    residual = abs(x.astype(np.float64) - hi - lo)
    assert residual[0] == 2.**-17 and residual[1] == 2.**-134
    assert np.all(residual <= [split16_residual_bound(v) for v in x])
    with pytest.raises(ValueError):
        split16_residual_bound(np.finfo(np.float32).max)


def test_b12d_visit_sweep_wildcards_and_half_open_intervals():
    private = dsl.VisitBinding((0, 8), "expert", "e", prefix_class="private_stream")
    shared = replace(private, visit_span=(1, 3), prefix_class="shared_prefix")
    other = dsl.VisitBinding((1, 4), "other", "o")
    wildcard = replace(private, visit_span=(8, 9), prefix_class="any")

    def verify(*bindings):
        _verify_visit_bindings(bindings, {"e": private, "o": other}, None, None)

    verify(wildcard, other, shared, private)
    for prefix in ("any", "private_stream", "shared_prefix"):
        with pytest.raises(VerificationError, match="conflicting visit bindings"):
            verify(replace(wildcard, visit_span=(2, 5), prefix_class=prefix), private, shared)
    with pytest.raises(VerificationError, match="conflicting visit bindings"):
        verify(replace(shared, visit_span=(8, 12)), wildcard)


def test_b12d_disjoint_visit_scaling():
    def steps(n):
        bindings = tuple(dsl.VisitBinding((i, i+1), "expert", "e") for i in reversed(range(n)))
        return _count(lambda: _verify_visit_bindings(bindings, {"e": bindings[0]}, None, None))[0]

    assert steps(256) <= LIMIT * steps(32)
