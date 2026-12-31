"""Regression tests for episode ownership, Pallas masking and model layouts."""
import numpy as np
import pytest
from selkie.tests.graphs import stencil_block, routed_block

from selkie.models import sparse_decoder
from selkie.ops import OpKind
from selkie.verifier import verify_model_spec


@pytest.mark.parametrize("optimizer", ["adamw", "four_clock"])
def test_training_sim_matches_jax_expert_placement(optimizer):
    from math import prod
    from selkie import OptimizerSpec, ShardingPlan, TrainingConfig, build_training_graph, simulate_training
    from selkie.backends.tpu_pallas.train_emit import build_jax_sharding_rules

    spec = sparse_decoder(tiny=True)
    cfg = TrainingConfig(batch_size=2, seq_len=16, opt=OptimizerSpec(kind=optimizer))
    graph = build_training_graph(spec, batch_size=2, seq_len=16, opt=cfg.opt)
    plan = ShardingPlan(ep=2)
    axes = build_jax_sharding_rules(graph, plan)
    expected = sum(4 * prod(w.shape) // (plan.ep if "ep" in axes[w.name] else 1)
                   for w in graph.canonical_weights)
    assert simulate_training(spec, "tpu_v6e_1", cfg, sharding=plan).grad_bytes == expected


@pytest.mark.parametrize("routed", [False, True])
def test_jax_training_router_ignored_rows(routed):
    jax = pytest.importorskip("jax")
    from selkie import autodiff as ad
    from selkie.backends.tpu_pallas.train_emit import emit_jax_training_module
    from selkie.models import qwen3_30b_a3b

    spec = (routed_block() if routed else
            qwen3_30b_a3b(layers=1, d_model=16, n_heads=2, kv_heads=1, head_dim=8,
                          experts=4, top_k=2, expert_dim=16, vocab=32, codec="bf16"))
    loss = ad.LossSpec(aux_losses=("load_balance",), ignore_index=-17)
    graph = ad.build_training_graph(spec, seq_len=3, loss=loss)
    rng = np.random.default_rng(45)
    params = {w.name: rng.normal(scale=.1, size=w.shape).astype(np.float32) for w in graph.canonical_weights}
    bank = next(op for op in graph.forward_ops if op.op is OpKind.GroupedMoE)
    remat = ad.RematPlan("selective", (), (bank.op_id,), 0, 0, 0, 0.)
    module = {}
    exec(emit_jax_training_module(graph, remat, ad.ShardingPlan()), module)
    step = jax.jit(module["build_jax_training_step"](return_counts=True))
    tokens = np.array([[2, 3, 1]], np.int32)
    for labels in (np.array([[4, -17, 5]], np.int32), np.full_like(tokens, -17)):
        expected, gradients, counts = ad.eval_training_step_numpy(graph, params, tokens, labels, return_counts=True)
        actual, grads, measured = step(params, tokens, labels)
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
        assert measured.keys() == counts.keys() and counts
        for name in counts:
            np.testing.assert_allclose(measured[name], counts[name], atol=1e-4, rtol=1e-4)
        for name in gradients:
            np.testing.assert_allclose(grads[name], gradients[name], atol=1e-4, rtol=1e-4, err_msg=name)


def test_jax_training_softmax_topk_ignores_bias():
    jnp = pytest.importorskip("jax.numpy")
    from selkie import numpy_ref
    from selkie.backends.tpu_pallas.train_emit import _run_op

    x = np.array([[[3., 2., 0.]]], np.float32)
    weights = (np.eye(3, dtype=np.float32), np.array([0., 0., 10.], np.float32))
    attrs = dict(E=3, K=2, norm="softmax_topk", scale=1.)
    expected, ref = numpy_ref._router(x, weights, attrs)
    ids, gates = _run_op("TopKRouter", attrs, ("x",), ("ids", "gates"), True,
                         (jnp.asarray(x),), tuple(map(jnp.asarray, weights)))
    np.testing.assert_array_equal(expected, [[[0, 1]]])
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_allclose(gates, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("register", ["constructor", "own", "own_host"])
def test_wiper_snapshots_mutable_containers(register):
    jnp = pytest.importorskip("jax.numpy")
    from selkie.backends.tpu_pallas.wipe import TpuEpisodeWiper

    device = jnp.arange(8)
    host, raw = np.ones(8), bytearray(b"private")
    container = {"nested": [device, host, raw]}
    owner = TpuEpisodeWiper(container) if register == "constructor" else TpuEpisodeWiper()
    with owner:
        if register != "constructor":
            assert getattr(owner, register)(container) is container
        container["nested"].clear()
        container.clear()
    assert device.is_deleted() and not host.any() and not any(raw)


def test_wiper_rejects_readonly_ownership():
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.wipe import TpuEpisodeWiper

    host = np.ones(8)
    host.flags.writeable = False
    with TpuEpisodeWiper() as owner, pytest.raises(ValueError, match="read.only"):
        owner.own_host([host])


def test_host_ple_detaches_readonly_views():
    jnp = pytest.importorskip("jax.numpy")
    from selkie.backends.tpu_pallas.host_ple import HostPleTable

    source = np.ones((2, 128), dtype=jnp.bfloat16)
    view = source.view()
    view.flags.writeable = False
    with HostPleTable(view, shard_rows=2) as table:
        table.gather_rows(np.zeros(16, np.int32))
        table.wipe_round()
        source.fill(3)
        assert not table.shards[0].flags.writeable
        np.testing.assert_allclose(table.gather_rows(np.zeros(16, np.int32)).astype(float), 1.)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_numpy_routes_are_validated_before_narrowing(dtype):
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import ragged_dot_moe

    out = ragged_dot_moe(np.ones((2, 4)), np.ones((1, 4, 4)), np.array([[0], [2**32]], dtype),
                         np.ones((2, 1)))
    assert np.isfinite(out[0]).all() and np.isnan(out[1]).all()


def test_resident_expert_probability_table_in_vmem_budget():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import pack_moe_weights_tpu

    gu = jax.ShapeDtypeStruct((64, 1920, 1920), jax.numpy.bfloat16)
    down = jax.ShapeDtypeStruct((64, 1920, 960), jax.numpy.bfloat16)
    with pytest.raises(ValueError, match="VMEM"):
        pack_moe_weights_tpu(gu, down, codec="bf16", arch="v5e", tile_n=1920, tile_k=1920)


@pytest.mark.parametrize("bad", [np.inf, np.nan])
def test_resident_moe_nonfinite_expert_is_local(bad):
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import (
        pack_moe_weights_tpu, ragged_gmm_moe)

    gu = np.ones((2, 256, 128), np.float32) / 128
    down = np.ones((2, 128, 128), np.float32) / 128
    down[1] = bad
    packed = pack_moe_weights_tpu(gu, down, codec="bf16")
    out = ragged_gmm_moe(np.ones((2, 128)), packed, np.array([[0], [1]], np.int32),
                         np.ones((2, 1)), interpret=True)
    np.testing.assert_allclose(out[0], 1 / (1 + np.exp(-1)), atol=.005)
    assert not np.isfinite(out[1]).any()


@pytest.mark.parametrize("bad", [np.inf, np.nan])
@pytest.mark.parametrize("operand", ["k", "v", "beta", "log_decay"])
def test_delta_nonfinite_future_cannot_change_prefix(operand, bad):
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import chunked_gated_deltanet

    inputs = {key: np.ones((1, 3, 1, 1), np.float32) for key in ("q", "k", "v")}
    inputs.update(beta=np.full((1, 3, 1), .5, np.float32), log_decay=np.zeros((1, 3, 1), np.float32))
    inputs[operand][:, 2] = bad
    y, state = chunked_gated_deltanet(np.zeros((1, 1, 1, 1)), **inputs, interpret=True)
    np.testing.assert_allclose(y[0, :2, 0, 0], [.5, .75], atol=1e-5)
    assert not np.isfinite(y[0, 2]).all() and not np.isfinite(state).all()


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_sparse_cache_lengths_widen_before_clipping(dtype):
    jnp = pytest.importorskip("jax.numpy")
    from selkie.backends.tpu_pallas.kernels.sparse_indexer_attn import sparse_indexer_attn

    kv = jnp.zeros((1, 256, 1, 256))
    lengths = jnp.array([[7]], dtype)
    _, ids = sparse_indexer_attn(jnp.zeros((1, 1, 8, 512)), kv, kv, jnp.zeros((1, 1, 4, 128)),
                                 jnp.zeros((1, 64, 128)), lengths, interpret=True)
    assert (ids >= 0).sum() == 7


def test_cuda_conv_rejects_missing_bias_on_admission():
    from dataclasses import replace
    from selkie.backends.cuda_cute import build_cuda_graph_plan
    from selkie.lower.plan import lower

    spec = stencil_block()
    first, *rest = spec.visits
    ops = tuple(replace(op, weights=op.weights[:1]) if op.op is OpKind.CausalConv else op
                for op in first.ops)
    bad = replace(spec, visits=(replace(first, ops=ops), *rest))
    with pytest.raises(ValueError, match="convolution"):
        build_cuda_graph_plan(lower(bad))


def test_cuda_conv_binding_cannot_omit_residual_or_bias():
    import ctypes as ct
    from selkie.backends.cuda_cute import build_cuda_graph_plan
    from selkie.lower.plan import lower

    plan = build_cuda_graph_plan(lower(stencil_block()))
    node = next(n for n in plan.nodes if n.kernel_name == "selkie_dilated_conv4")
    # Newest-first, tap-major K convolution, biased and residual.
    args = (*[ct.c_void_p(1) for _ in range(7)], ct.c_int(128), ct.c_int(1), ct.c_bool(False),
            ct.c_void_p(1), ct.c_bool(True), ct.c_void_p(), ct.c_int(0), ct.c_bool(True), ct.c_bool(True))
    node.conv.check_args(args)
    for bad in (args[:10], (*args[:10], ct.c_void_p(), *args[11:]),
                (*args[:11], ct.c_bool(False), *args[12:])):
        with pytest.raises(ValueError, match="convolution"):
            node.conv.check_args(bad)
