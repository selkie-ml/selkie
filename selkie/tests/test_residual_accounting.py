"""Logical VJP operands, physically retained buffers and replay traffic."""
from dataclasses import replace
from math import prod, sqrt, tanh

import pytest

from selkie import autodiff as ad, train_sim as sim
from selkie.dsl import _tensor_bytes
from selkie.ir import TensorSpec
from selkie.lower import checkpointing as cp
from selkie.models import llama3_8b, qwen3_30b_a3b
from selkie.models.qwen4 import Qwen4Config, qwen4_35b_a3b
from selkie.ops import OpKind


def routed(k, layers=1):
    spec = qwen3_30b_a3b(layers=layers, d_model=128, n_heads=2, kv_heads=1, head_dim=64,
                         experts=8, top_k=k, expert_dim=768, vocab=256, codec="bf16")
    return ad.build_training_graph(spec, seq_len=64)


@pytest.mark.parametrize("k,logical", [(1, 196608), (2, 393216), (3, 589824), (8, 1572864)])
def test_pair_inventory_and_traffic(k, logical):
    graph = routed(k)
    op = next(o for o in graph.forward_ops if o.op is OpKind.GroupedMoE)
    b = next(b for b in graph.backward_ops if b.fwd_op_id == op.op_id)
    pair, = b.saved_residuals
    assert pair.name.endswith(".moe_gu") and _tensor_bytes(pair) == logical
    replay = k <= 2
    assert sim.moe_recompute_pair_default(k) is replay
    retained = 0 if replay else logical
    saved = sim._saved_bytes(graph)
    tape = cp._Tape(graph, 1, 1)
    plan = cp.solve_remat(graph, "tpu_v6e_1", policy="none")
    assert plan.recompute_pair_ops == ({op.op_id} if replay else set())
    assert sum(plan.saved_bytes_by_op.values()) == plan.saved_act_bytes
    for i, node in enumerate(graph.forward_ops):
        vjp = next(b for b in graph.backward_ops if b.fwd_op_id == node.op_id)
        expected = retained if node is op else sum(map(_tensor_bytes, vjp.saved_residuals))
        ssa = sum(_tensor_bytes(t) for t in node.outputs if t.name in graph.saved_tensors)
        assert (expected == saved.get(node.outputs[0].name, 0)
                == sum(tape.size[x] for x in tape.internal[i])
                == plan.saved_bytes_by_op[node.op_id] - ssa)

    class Meter(sim._Machine):
        def time(self, issued, scalar, exp, read, write, *args):
            self.issued, self.write = issued, write
            return 0.

    machine = Meter(sim.resolve_profile("tpu_v6e_1"), "bf16")
    shapes = {w.name: w.shape for pack in graph.spec.weight_packs for w in pack.weights}
    sizes = {t.name: _tensor_bytes(t) for node in graph.forward_ops for t in node.outputs}
    tokens, d, f = 64 * k, 128, 768
    tile = max(machine.atom.atom_m, 16)
    rows = (tokens + 4 * tile * tanh(tokens / (8 * tile))) * (1 + sqrt(8 / tokens))
    for backward in (False, True):
        cost = sim._op_cost(machine, graph, op, shapes, sizes, retained, 1, 1, 1, 0., False, backward)
        issued = machine.product(rows, 2*f, d, backward) + machine.product(rows, d, f, backward)
        assert machine.issued == issued + (machine.gemm(rows, 2*f, d) if backward and replay else 0)
        assert cost.logical == (1 + backward) * 6*tokens*d*f + (4*tokens*d*f if backward and replay else 0)
        base = (sum(sizes[x] for x in op.inputs) + 4 * sum(prod(shapes[w]) for w in op.weights)
                if backward else sizes[op.outputs[0].name])
        other = 2 * rows * (2*d + f) * (1 + backward)
        assert machine.write - base - other == pytest.approx(logical * (1 + (backward and replay)))


def test_router_decisions_survive_input_replay():
    graph = routed(2)
    ad.verify_training_graph(graph)
    op = next(o for o in graph.forward_ops if o.op is OpKind.TopKRouter)
    x, = op.inputs
    assert op.weights and x == "l0.mlp_norm"
    assert x in next(b.saved for b in graph.backward_ops if b.fwd_op_id == op.op_id)
    # Native replay can regenerate the input independently of the pinned
    # routing decisions. JAX splits here and must retain the escaping input.
    plan = cp.solve_remat(graph, "l4_sm89", policy="per_layer")
    assert x not in plan.checkpoint_tensors and x in plan.recompute_op_ids
    assert all(t.name in plan.checkpoint_tensors for t in op.outputs)
    assert plan.op_actions[op.op_id] is ad.RematAction.KEEP
    ad.build_protected_remat_plan(graph, plan)
    # Weightless routers drop x only for softmax_topk without load balance;
    # softmax / sigmoid_bias / load_balance still require logits for dScore.
    keep_logits, _, _ = ad._reverse_tape(tuple(replace(o, weights=()) if o is op else o
                                               for o in graph.forward_ops), ad._weight_roots(graph.spec))
    assert x in next(b.saved for b in keep_logits if b.fwd_op_id == op.op_id)
    topk_attrs = tuple((k, "softmax_topk" if k == "norm" else False if k == "load_balance" else v)
                       for k, v in op.attrs)
    topk_op = replace(op, weights=(), attrs=topk_attrs, outputs=op.outputs[:2])
    backward, _, _ = ad._reverse_tape(tuple(topk_op if o is op else o
                                             for o in graph.forward_ops), ad._weight_roots(graph.spec))
    assert next(b.saved for b in backward if b.fwd_op_id == op.op_id) == tuple(t.name for t in topk_op.outputs)
    sig_attrs = tuple((k, "sigmoid_bias" if k == "norm" else False if k == "load_balance" else v)
                      for k, v in op.attrs)
    sig_op = replace(op, weights=(), attrs=sig_attrs, outputs=op.outputs[:2])
    sig_bwd, _, _ = ad._reverse_tape(tuple(sig_op if o is op else o
                                            for o in graph.forward_ops), ad._weight_roots(graph.spec))
    assert x in next(b.saved for b in sig_bwd if b.fwd_op_id == op.op_id)


@pytest.mark.parametrize("length,traffic", [(2048, 7_516_192_768), (8192, 30_064_771_072)])
def test_no_swiglu_private_save(length, traffic):
    graph = ad.build_training_graph(llama3_8b(max_len=8192), seq_len=length)
    saved = sim._saved_bytes(graph)
    gates = [o for o in graph.forward_ops if dict(o.attrs).get("op") == "swiglu"]
    assert len(gates) == 32 and all(o.outputs[0].name not in saved for o in gates)
    assert 4 * prod(gates[0].outputs[0].shape) == 117_440_512 * (length // 2048)
    assert 8 * sum(prod(o.outputs[0].shape) for o in gates) == traffic


def test_typed_delta_replaces_opaque_pool_and_deduplicates_aliases():
    graph = ad.build_training_graph(qwen4_35b_a3b(Qwen4Config.tiny()), seq_len=16)
    op = next(o for o in graph.forward_ops if o.op is OpKind.GatedDeltaNet)
    state = TensorSpec("state", "f32", (32,))
    typed = (state, state, op.outputs[0], TensorSpec("other", "bf16", (32,)))
    graph = replace(graph, backward_ops=tuple(replace(b, saved_residuals=typed) if b.fwd_op_id == op.op_id
                                              else b for b in graph.backward_ops))
    assert sim._saved_bytes(graph)[op.outputs[0].name] == 192
    assert cp._Tape(graph, 1, 1).size["internal", op.outputs[0].name] == 192
