"""Training graph invariants and independent FP64 derivative checks."""
from dataclasses import replace

import numpy as np
import pytest

from selkie.models.synthetic import shortlist_decoder
from selkie import autodiff as ad
from selkie.models import build_model_spec, training_decoder, llama3_8b
from selkie.model_sim import simulate_model
from selkie.ops import OpKind
from selkie.verifier import verify_static_isolation


@pytest.mark.parametrize("name", ["qwen4_35b_a3b", "llama3_8b",
                                  "qwen3_30b_a3b", "qwen4_mtp"])
def test_training_graph(name):
    g = ad.build_training_graph(build_model_spec(name), batch_size=2, seq_len=16)
    ad.verify_training_graph(g)
    assert g.forward_ops[-1].op is ad.TrainingOp.FusedLinearCrossEntropy
    assert g.forward_ops[-1].outputs[0].shape == ()
    assert not any(op.op in (OpKind.StochasticSelect, OpKind.TreeVerifyCommit, OpKind.ShortlistGather)
                   for op in g.forward_ops)
    assert all(t.shape[:2] == (2, 16) for op in g.forward_ops[:-1] for t in op.outputs if t.name != "byte_features")
    assert all(op.grad_inputs for op in g.backward_ops)
    assert len(g.saved_tensors) == len(set(g.saved_tensors))
    assert g.total_params == sum(x.param_count for x in g.optimizer_groups)
    assert set(dict(g.grad_accum_map)) == {w.name for w in g.canonical_weights}
    assert 0 < g.active_params <= g.total_params
def test_tied_and_revisited_gradients():
    g = ad.build_training_graph(training_decoder(tiny=True, tie_embeddings=True))
    for root in ("embed_tokens", "l0.up_proj.weight"):
        hits = [target for op in g.backward_ops for target in op.grad_weights if target.canonical_weight == root]
        assert [hit.accumulate for hit in hits] == [False, True]
        assert hits[0].grad_tensor == hits[1].grad_tensor
    assert "lm_head" not in dict(g.grad_accum_map)
    first, *rest = g.backward_ops
    bad = replace(first, grad_weights=(replace(first.grad_weights[0], accumulate=True), *first.grad_weights[1:]))
    for invalid in (replace(g, backward_ops=(bad, *rest)), replace(g, optimizer_groups=g.optimizer_groups * 2),
                    replace(g, saved_tensors=("embed_tokens",)), replace(g, forward_ops=g.forward_ops[::-1]),
                    replace(g, loss=replace(g.loss, aux_losses=(np.ones(1),)))):
        with pytest.raises(ValueError):
            ad.verify_training_graph(invalid)


def test_weight_tie_chain():
    spec = llama3_8b(layers=1, d_model=16, vocab=32, head_dim=8, n_heads=2, kv_heads=1, ffn_dim=32)
    body, head = spec.weight_packs
    emb, norm, lm = head.weights
    alias = replace(emb, name="alias", tied_to=emb.name)
    head = replace(head, weights=(emb, norm, alias, replace(lm, tied_to="alias")))
    g = ad.build_training_graph(replace(spec, weight_packs=(body, head)))
    assert len(dict(g.grad_accum_map)[emb.name]) == 2
    cycle = replace(head, weights=(*head.weights[1:], replace(emb, tied_to="alias")))
    with pytest.raises(ValueError, match="cyclic"):
        ad.build_training_graph(replace(spec, weight_packs=(body, cycle)))


@pytest.mark.parametrize("kind", ["adamw", "muon_pe6", "four_clock"])
def test_training_flops(kind):
    spec = llama3_8b(layers=1, d_model=16, vocab=32, head_dim=8, n_heads=2, kv_heads=1, ffn_dim=32)
    g = ad.build_training_graph(spec, seq_len=4, opt=ad.OptimizerSpec(kind=kind))
    recompute = ad.RematPlan("one", (), ("l0.q_proj",), 0, 0, 0, 0.)
    f = ad.analytical_training_flops(g, recompute)
    # Q,K,V,O, three FFN projections, vocab, and ten causal edges per head.
    expected = 2 * 4 * (16 * 48 + 3 * 32 * 16 + 32 * 16) + 4 * 10 * 16
    assert f["fwd_matmul_flops"] == expected
    assert f["bwd_matmul_flops"] == 2 * expected + 2 * 4 * 32 * 16
    assert f["remat_matmul_flops"] == 2 * 4 * 16**2
    # Two square and two grouped KV matrices. Routed puts gate_proj in Adam.
    ffn = 2 if kind == "four_clock" else 3
    pe6 = 6 * 2 * (2 * 16**2 * 48 + 2 * 8**2 * 40 + ffn * 16**2 * 80)
    assert f["opt_pe6_flops"] == (0 if kind == "adamw" else pe6)
    assert f["total_model_flops"] == sum(f[k + "_matmul_flops"] for k in ("fwd", "bwd", "remat"))


def test_pe6_and_muon():
    x = np.random.default_rng(42).normal(size=(4, 5, 19))
    u = ad.pe6_orthogonalize_np(x)
    np.testing.assert_allclose(np.linalg.svd(u, compute_uv=False), 1., atol=.002)
    np.testing.assert_allclose(ad.pe6_orthogonalize_np(x.transpose(0, 2, 1)), u.transpose(0, 2, 1))
    np.testing.assert_array_equal(ad.pe6_orthogonalize_np(np.zeros_like(x)), 0.)
    w, m, v = ad.muon_step_np(x[0] * 0, x[0], x[0] * 0, np.zeros(19), lr=1.)
    np.testing.assert_allclose(m, x[0])
    assert v.shape == (19,)
    assert np.linalg.norm(w) == pytest.approx(np.sqrt(5.))


def test_optimizer_transaction_and_clocks():
    params = {"bank.gate_up": np.ones((2, 8, 8)), "bank.down": np.ones((2, 8, 4)),
              "io.tok_emb.weight": np.ones((8, 8))}
    grads = {name: x.copy() for name, x in params.items()}
    new, state, metrics = ad.hybrid_optimizer_step_np(params, grads, counts=[.25, .249])
    assert metrics["finite"] and metrics["grad_scale"] == pytest.approx(1 / 16)
    assert set(state["v"]) == {"io.tok_emb.weight"}
    np.testing.assert_allclose(new["io.tok_emb.weight"], 1 - 3 * .003 / (1 + 16e-8))
    for key in ("bank.gate_up", "bank.down"):
        np.testing.assert_array_equal(new[key][1], params[key][1])
        assert np.linalg.norm(new[key][0] - params[key][0]) > 0
        for pole, alpha in zip(state["ema"], (5/11, 5/33)):
            np.testing.assert_allclose(pole[key], params[key] + alpha * (new[key] - params[key]))
    idle, later, _ = ad.hybrid_optimizer_step_np(new, grads, state, counts=[0., 0.])
    key = "bank.gate_up"
    np.testing.assert_array_equal(idle[key], new[key])
    np.testing.assert_array_equal(later["ema"][0][key], state["ema"][0][key])
    np.testing.assert_allclose(later["m"][key], state["m"][key] * (1 - .05 * (1 + np.cos(np.pi / 100))))
    grads[key][0, 0, 0] = np.nan
    failed, rollback, info = ad.hybrid_optimizer_step_np(idle, grads, later)
    assert not info["finite"] and failed is idle and rollback is later


def test_optimizer_formed_experts_and_loop_scaling():
    rng = np.random.default_rng(71)
    gu, dn = "loop.ffn.bank.gate_up", "loop.ffn.bank.down"
    params = {gu: np.zeros((2, 8, 8)), dn: np.zeros((2, 8, 4))}
    grads = {name: rng.normal(size=x.shape) for name, x in params.items()}
    opt = ad.OptimizerSpec(max_norm=100., fourclock_active_frac=0.)
    state = dict(step=opt.fourclock_breakin, m={name: np.ones_like(x) for name, x in params.items()})
    updated, after, _ = ad.hybrid_optimizer_step_np(params, grads, state, opt=opt, counts=[1., 0.])
    # The measured activity mask wins over a planning prior of zero. After
    # break-in the idle expert retains its momentum and the active bank has
    # the full loop rate, with reciprocal width factors for gate and down.
    for name in params:
        np.testing.assert_array_equal(after["m"][name][1], 1.)
        np.testing.assert_array_equal(updated[name][1], 0.)
        u = grads[name][0] + opt.beta_muon * (opt.beta_muon + grads[name][0])
        direction = (ad.pe6_orthogonalize_np(u.reshape(2, 4, 8)).reshape(u.shape) if name == gu
                     else ad.pe6_orthogonalize_np(u.T).T)
        rate = opt.lr / np.sqrt(3) * (8 if name == gu else 1/8)
        np.testing.assert_allclose(updated[name][0], -rate * direction, rtol=1e-12, atol=1e-12)


# NumPy derivative tests


def _check_vjp(fn, *args):
    result = ad.numpy_vjp_check(fn, *args)
    assert result["rel_l2"] < 1e-6 and result["max_abs"] < 1e-6, result


@pytest.mark.parametrize("op", ["swiglu", "silu", "sigmoid", "add", "mul", "tanh", "signed_sqrt"])
def test_activation_vjp(op):
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(2, 2, 4, 5))
    a = dict(op=op, gate_cap=.8, up_cap=1.2)
    args = (x, y) if op in ("swiglu", "add", "mul") else (x,)
    _check_vjp(lambda *args: ad.kernel_numpy(OpKind.ElementwiseAct, args, (), a), *args)


def test_embedding_tied_projection_vjp():
    ids = np.array([[2, 4, 2, 1]])
    w = np.random.default_rng(4).normal(size=(7, 6))

    def embed(table):
        return ad.kernel_numpy(OpKind.EmbeddingLookup, (ids,), (table,))[0]

    def project(table, head):
        return ad.kernel_numpy(OpKind.Linear, (embed(table),), (head,), {"softcap": 1.7})[0]

    _check_vjp(lambda table: project(table, table), w)
    _, (g,) = ad.vjp_numpy(lambda table: project(table, table), w)
    _, (g1, g2) = ad.vjp_numpy(project, w, w)
    np.testing.assert_allclose(g, g1 + g2, atol=1e-12)
    _, (counts,) = ad.vjp_numpy(embed, w)
    np.testing.assert_array_equal(counts[:, 0], [0, 1, 2, 0, 1, 0, 0])


@pytest.mark.parametrize("kind,inputs,weights,attrs", [
    ("RMSNorm", [(2, 5, 8)], [(8,)], {}),
    ("RMSNorm", [(2, 5, 8)] * 2, [(4,)], dict(dim=4, per_head=True, gate="sigmoid", scale_offset=1.)),
    ("Linear", [(2, 5, 8)], [(6, 8), (6,)], dict(bias=True, softcap=.8, segments=(4, 2))),
    ("PositionalEncode", [(2, 5, 8)], [], dict(mode="rope", head_dim=4, rotary_dim=2, q_scale=.8)),
    ("CausalConv", [(2, 8, 6)], [(4, 6), (6,)], dict(taps=4, dilation=2, res=True, act="silu")),
    ("CrossBlockMix", [(2, 5, 8)] * 3, [(8,)], dict(mode="softmax_read")),
    ("CrossBlockMix", [(2, 5, 8)] * 3, [(3,)], dict(mode="fixed_alpha")),
    ("GatedLowRankMix", [(2, 5, 8)] * 2, [(3, 8), (8, 3)], dict(act="tanh", residual_blend=True)),
    ("HyperConnection", [(2, 5, 8)], [(5, 8), (8, 5), (2, 8)], dict(mode="read", C=2)),
    ("HyperConnection", [(2, 5, 8), (2, 5, 4), (2, 5, 2)], [], dict(mode="inject", C=2)),
    ("RecurrentCell", [(2, 5, 8)], [(15, 8), (15, 5)], dict(kind="gru", state_dim=5)),
    ("GatedDeltaNet", [(2, 5, 28), (2, 5, 4), (2, 5, 4)], [(4,), (4,)],
     dict(H_v=4, H_k=2, D_k=3, D_v=4, eps=1e-6)),
    ("GQAAttention", [(2, 5, n) for n in (8, 4, 4, 8, 2, 8)], [],
     dict(H=2, HD=4, KV=1, rel=True, sinks=True, o_gate=True, window=3)),
])
def test_kernel_vjp(kind, inputs, weights, attrs):
    rng = np.random.default_rng(27)
    args = [rng.normal(size=shape) for shape in inputs + weights]
    n = len(inputs)
    _check_vjp(lambda *x: ad.kernel_numpy(kind, x[:n], x[n:], attrs), *args)


@pytest.mark.parametrize("mode", ["softmax_topk", "sigmoid_bias", "softmax"])
def test_router_moe_vjp(mode):
    rng = np.random.default_rng(6)
    kind = OpKind.TopKRouter
    shapes = [(5, 6), (5,)]
    args = [rng.normal(size=s) for s in [(2, 5, 6), *shapes, (5, 8, 6), (5, 6, 4)]]
    a = dict(E=5, K=2, norm=mode, scale=1.2, load_balance=True)

    def routed(x, *ws):
        idx, weights, aux = ad.kernel_numpy(kind, (x,), ws[:-2], a)
        y, = ad.kernel_numpy(OpKind.GroupedMoE, (x, idx, weights), ws[-2:], a)
        return y, aux

    _check_vjp(routed, *args)


@pytest.mark.parametrize("cap", [0., 1.3])
def test_tiled_cross_entropy_vjp(cap):
    rng = np.random.default_rng(7)
    x, w, b = (rng.normal(size=s) for s in [(7, 4), (11, 4), (11,)])
    labels = np.array([2, -100, 5, 0, 10, -100, 8])

    def loss(x, w, b):
        return ad.linear_ce_numpy(x, w, labels, b, v_tile=4, chunk_size=3, softcap=cap)

    _check_vjp(loss, x, w, b)
    value, (dx, dw, db) = ad.vjp_numpy(loss, x, w, b)
    scores = x @ w.T + b
    if cap:
        scores = cap * np.tanh(scores / cap)
    norm = np.logaddexp.reduce(scores, axis=-1)
    keep = np.flatnonzero(labels != -100)
    target = keep, labels[keep]
    np.testing.assert_allclose(value, (norm[keep] - scores[target]).mean(), atol=1e-12)
    ds = np.exp(scores - norm[:, None])
    ds[target] -= 1.
    ds[labels == -100] = 0.
    ds /= len(keep)
    if cap:
        ds *= 1 - (scores / cap) ** 2
    for actual, expected in zip((dx, dw, db), (ds @ w, ds.T @ x, ds.sum(0))):
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert not dx[labels == -100].any()
    # Ignored rows must be sanitized before projection and the dW product.
    x[labels == -100] = np.nan
    with np.errstate(invalid="raise"):
        masked, grads = ad.vjp_numpy(loss, x, w, b)
    np.testing.assert_allclose(masked, value, atol=1e-12)
    for actual, expected in zip(grads, (dx, dw, db)):
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    labels[:] = -100
    x[:] = np.nan
    value, grads = ad.vjp_numpy(loss, x, w, b)
    assert value == 0. and not any(g.any() for g in grads)


def test_single_stream_ple_keeps_scaled_dot_axis():
    from selkie.models import Qwen4Config

    spec = build_model_spec("qwen4", config=Qwen4Config.tiny(streams=1, layers=2))
    graph = ad.build_training_graph(spec, seq_len=8)
    rng = np.random.default_rng(92)
    k, q = rng.normal(size=(2, 1, 8, spec.d_model))
    dot, = ad.kernel_numpy(OpKind.RowReduce, (k, q), attrs=dict(monoid="dot", width=1))
    assert dot.shape == (1, 8, 1)
    np.testing.assert_allclose(dot.data, (k*q).sum(-1, keepdims=True) / np.sqrt(spec.d_model), atol=1e-12)
    weights = {w.name: rng.normal(scale=.1, size=w.shape) for w in graph.canonical_weights}
    tokens = np.arange(8)[None]
    loss, grads = ad.eval_training_step_numpy(graph, weights, tokens, tokens + 1)
    assert np.isfinite(loss) and all(np.isfinite(g).all() for g in grads.values())


@pytest.mark.parametrize("model", ["llama", "qwen4", "shortlist", "dense"])
def test_tiny_training_step(model):
    from selkie.models import Qwen4Config

    if model == "llama":
        spec = llama3_8b(layers=1, d_model=16, n_heads=2, kv_heads=1, head_dim=8, ffn_dim=24, vocab=48)
    elif model == "qwen4":
        spec = build_model_spec(model, config=Qwen4Config.tiny())
    elif model == "dense":
        spec = training_decoder(tiny=True, tie_embeddings=True)
    else:
        from selkie.models.synthetic import shortlist_decoder
        spec = shortlist_decoder(tiny=True)
    graph = ad.build_training_graph(spec, seq_len=5)
    rng = np.random.default_rng(2)
    weights = {p.name: rng.normal(0., .05, p.shape) if len(p.shape) > 1 else np.full(p.shape, .2)
               for p in graph.canonical_weights}
    tokens = np.array([[3, 5, 3, 2, 4]])
    labels = tokens + 1
    value, grads = ad.eval_training_step_numpy(graph, weights, tokens, labels)
    assert np.isfinite(value) and grads.keys() == weights.keys()
    assert all(g.shape == weights[k].shape and np.isfinite(g).all() for k, g in grads.items())
    result = ad.numpy_vjp_check(graph, weights, tokens, labels, directions=3)
    assert result["rel_l2"] < 1e-5, result


def test_fjepa_phase_lagged_whitening_and_supplied_tags():
    rng = np.random.default_rng(8)
    target = rng.normal(size=(1, 8, 2))
    pred = np.broadcast_to([1., 0.], target.shape)
    args = tuple(map(ad._Var, (pred, np.zeros_like(pred), target, np.arange(2, 10)[None])))
    mean, mat = np.array([.2, -.5]), np.array([[2., .1], [.1, .5]])
    opts = dict(completed=5, basis=np.eye(2), zca_mean=mean, zca_mat=mat, deltas=(2,),
                next_tags=np.full((1, 8), -100))
    # Phase 1 selects queries 1 and 5. Identical tags mask all negatives
    # without invalidating either positive, leaving only the vMF term.
    z = target[0, [3, 7]]
    z = (z / np.sqrt((z*z).mean(-1, keepdims=True) + 1e-6) - mean) @ mat.T
    gold = z[:, 0] / np.linalg.norm(z, axis=-1)
    root = np.sqrt(.5**2 + 16**2)
    expected = 2 * .25 * (root - .5 - .5 * np.log(.5 + root) - 16 * gold.mean()) / 32
    np.testing.assert_allclose(ad._fjepa_loss(args, (), opts).data, expected, atol=1e-12)
    unique = dict(opts, next_tags=np.arange(8)[None])
    assert ad._fjepa_loss(args, (), unique).data > expected


def test_fjepa_detached_target_and_kappa():
    rng = np.random.default_rng(18)
    tokens = rng.integers(2, 40, size=(2, 20))
    opts = dict(detached={})
    args = [rng.normal(size=(2, 20, n)) for n in (128, 32, 12)]

    def loss(*xs):
        return ad._fjepa_loss((*xs, ad._Var(tokens)), (), opts)

    check = ad.numpy_vjp_check(loss, *args)
    assert max(check.values()) < 1e-6, check
    _, (pred, gate, target) = ad.vjp_numpy(loss, *args)
    assert all(np.linalg.norm(g) > 1e-8 for g in (pred, gate[..., ::2], gate[..., 1::2]))
    np.testing.assert_allclose(target, 0., atol=1e-12)
