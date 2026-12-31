"""Plant faults after compilation, then recheck the unchanged sound schedule."""
from dataclasses import replace
from hashlib import sha256

import pytest
from selkie.tests.graphs import stencil_block, routed_block

from selkie import models
from selkie.algebra.fidelity import CausalSliceWitness
from selkie.autodiff import build_training_graph
from selkie.contracts import VerificationError
from selkie.dsl import ObservableContract, causal_recipe_id
from selkie.ir import ModelSpec, OpNode, TensorSpec, WeightPack, WeightSpec
from selkie.lower.causal_slice import specialize_causal_slice, specialize_training_causal_slice
from selkie.lower.checkpointing import prune_dead_checkpoint_saves, solve_remat
from selkie.ops import OpKind as K
from selkie.verifier import verify_causal_slice_soundness, verify_observations


@pytest.fixture(scope="module")
def prefill():
    spec = stencil_block()
    c = ObservableContract("prefill_for_decode", 31, finite_scope="declared",
                           safety=((spec.pre_ops[0].outputs[0].name, 1),))
    return spec, specialize_causal_slice(spec, c)


def test_recipe_digest_matches_v1_representation(prefill):
    _, plan = prefill
    digest = sha256(b"selkie/guarded-ordered-rows/v1")
    for recipe, window in zip(plan.recipes, plan.windows, strict=True):
        digest.update(repr((recipe.source, tuple(map(hex, recipe.read_masks)), recipe.expert_order,
                            recipe.quant_input, recipe.matrix_widths, window.op_id, hex(window.mask),
                            window.pos_base, window.parents)).encode())
    for panel in plan.rectangles:
        digest.update(repr((panel.op_id, hex(panel.mask), panel.col_off, panel.col_w)).encode())
    assert causal_recipe_id(plan.recipes, plan.windows, plan.rectangles) == digest.hexdigest()


def _reject(spec, good, broken, reason):
    with pytest.raises(VerificationError, match=reason):
        verify_causal_slice_soundness(spec, broken, good.contract, broken.certificate)
    verify_causal_slice_soundness(spec, good, good.contract, good.certificate)


def _edit(plan, **updates):
    return replace(plan, certificate=replace(plan.certificate, **updates))


def _change(entries, key, value):
    assert key in dict(entries) and dict(entries)[key] != value
    return tuple((k, value if k == key else v) for k, v in entries)


def test_missing_output(prefill):
    spec, p = prefill
    score = next(op.inputs[0] for op in spec.ops if op.op is K.StochasticSelect)
    _reject(spec, p, _edit(p, rows=_change(p.certificate.rows, score, 0)), "score root")


def test_erased_finite_check(prefill):
    spec, p = prefill
    assert p.certificate.checks
    _reject(spec, p, _edit(p, checks=()), "finite check")


def _lose_stencil(spec, p, conv, mask):
    reads = dict(p.certificate.reads)[conv.op_id]
    narrowed = (mask, *reads[1:])
    # Make the physical transfer and bogus certificate agree with each other.
    bad = _edit(p, reads=_change(p.certificate.reads, conv.op_id, narrowed))
    bad = replace(bad, transfers=_change(p.transfers, (conv.op_id, 0), mask))
    _reject(spec, p, bad, "input footprint")


def test_pointwise_convolution(prefill):
    spec, p = prefill
    conv = next(op for op in reversed(spec.visits[-1].ops) if op.op is K.CausalConv)
    _lose_stencil(spec, p, conv, p.contract.tail(1))


def test_read_from_unwritten_rows(prefill):
    spec, p = prefill
    # Remove a complete producer from the logical schedule but leave its
    # downstream reader alive. The latter still needs the initialized row.
    op = next(op for op in reversed(spec.visits[-1].ops) if op.op is K.CausalConv)
    cert = p.certificate
    bad = _edit(p, rows=_change(cert.rows, op.outputs[0].name, 0),
                effects=_change(cert.effects, op.op_id, 0),
                reads=_change(cert.reads, op.op_id, (0,) * len(op.inputs)))
    _reject(spec, p, bad, "uninitialized read")


def test_unbounded_dynamic_taps():
    spec = stencil_block(dynamic=True)
    conv = next(op for op in spec.ops if op.op is K.CausalConv and dict(op.attrs)["dynamic_taps"])
    c = ObservableContract("single_shot_eval_no_kv", 17, finite_scope="declared", last=0,
                           values=((conv.outputs[0].name, 1 << 16),))
    p = specialize_causal_slice(spec, c)
    assert dict(p.certificate.reads)[conv.op_id][0] == c.all
    _lose_stencil(spec, p, conv, c.tail(4))
    with pytest.raises(VerificationError, match="lag bound"):
        verify_observations(spec, replace(c, max_lags=((conv.op_id, 1),)))
    bounded = specialize_causal_slice(spec, replace(c, max_lags=((conv.op_id, 3),)))
    assert dict(bounded.certificate.reads)[conv.op_id][0] == c.tail(4)


def test_misaligned_panel(prefill):
    spec, p = prefill
    target = next(r for r in p.rectangles if r.col_off)
    shifted = replace(target, col_off=target.col_off + 1, col_w=target.col_w - 1)
    bad = replace(p, rectangles=tuple(shifted if r is target else r for r in p.rectangles))
    _reject(spec, p, bad, "misaligned")


@pytest.mark.parametrize("obligation", ("whole_inputs", "shared_quant_input", "predicated_zero_oob",
                                         "canonical_reduction_order", "full_wipe"))
def test_rotated_input_or_overfetch(prefill, obligation):
    spec, p = prefill
    assert any(op.op is K.Linear and dict(op.attrs)["rot128"] for op in spec.ops)
    bad = replace(p, witness=replace(p.witness, **{obligation: False}))
    _reject(spec, p, bad, "unsafe arithmetic")


def test_coupled_router(prefill):
    spec, p = prefill
    visit = spec.visits[-1]
    router = next(op for op in visit.ops if op.op is K.TopKRouter)
    assert dict(p.certificate.effects)[router.op_id] != p.contract.all
    coupled = replace(router, attrs=tuple(sorted(dict(router.attrs, lpt=True).items())))
    visit = replace(visit, ops=tuple(coupled if op is router else op for op in visit.ops))
    source = replace(spec, visits=(*spec.visits[:-1], visit))
    good = specialize_causal_slice(source, p.contract)
    _reject(source, good, p, "row coupling")


def test_missing_ancestor():
    spec = models.sparse_decoder(tiny=True)
    c = ObservableContract("speculative_verify_tree", 7, parents=(-1, 0, 0, 1, 1, 2, 2),
                           possible_tips=1 | 1 << 6, finite_scope="declared")
    p = specialize_causal_slice(spec, c)
    name, mask = p.certificate.commits[0]
    assert mask == c.all
    bad = _edit(p, commits=_change(p.certificate.commits, name, mask ^ 4))
    _reject(spec, p, bad, "tree ancestor")


@pytest.mark.parametrize("tips", (0, 0b110))
def test_missing_root(tips):
    with pytest.raises(VerificationError, match="root"):
        ObservableContract("speculative_verify_tree", 3, parents=(-1, 0, 0), possible_tips=tips)


@pytest.mark.parametrize("field,reason", (("round_wipe", "round wipe"), ("episode_wipe", "episode wipe"),
                                          ("zero_verify", "zero verification")))
def test_partial_teardown(prefill, field, reason):
    spec, p = prefill
    first, *rest = getattr(p, field)
    spans = tuple(rest) if field == "zero_verify" else (replace(first, stop=first.stop - 1), *rest)
    _reject(spec, p, replace(p, **{field: spans}), reason)


def test_missing_barrier(prefill):
    spec, p = prefill
    _reject(spec, p, replace(p, barriers=p.barriers[1:]), "barrier")


def test_private_stride():
    spec = models.sparse_decoder(tiny=True, max_len=2112, max_batch=16)
    c = ObservableContract("decode_step", 1, prefix=1960, prefix_ro=True, compact=True, streams=16)
    p = specialize_causal_slice(spec, c)
    first, *rest = p.history
    bad = replace(p, history=(replace(first, private_length=151), *rest))
    _reject(spec, p, bad, "private stride")


def test_missing_save_and_vjp():
    spec = models.training_decoder(tiny=True)
    c = ObservableContract("train_fwd_bwd", 16, labels=0xff00, finite_scope="declared")
    p = specialize_training_causal_slice(spec, c)
    _reject(spec, p, _edit(p, saved=p.certificate.saved[1:]), "VJP save")
    _reject(spec, p, _edit(p, live_vjp=p.certificate.live_vjp[1:]), "VJP reachability")


@pytest.mark.parametrize("shape,strides,mask,minimum", [
    ((1, 65), (), 1, 260),
    ((1, 65), (160, 2), 1, 516),
    ((1, 8, 65), (1024, 128, 1), 0x81, (7 * 128 + 65) * 4),
    ((2, 8, 65), (1536, 128, 1), 0x80, (1536 + 7 * 128 + 65) * 4),
])
def test_projection_write_extent(shape, strides, mask, minimum):
    out = TensorSpec("y", "f32", shape, strides)
    op = OpNode("linear", K.Linear, ("x",), (out,), ("w",), attrs=(
        ("bias", False), ("codec", "w8a8"), ("rot128", False), ("segments", (65,)), ("softcap", 0.)))
    pack = WeightPack(0, "head_embed", (WeightSpec("w", (65, 32), "w8a8"),))
    spec = ModelSpec("tiny", 65, 32, shape[0], 32, mask.bit_length(), (pack,), (), (), (), (op,))
    c = ObservableContract("single_shot_eval_no_kv", mask.bit_length(), streams=shape[0],
                           finite_scope="declared", last=0, values=(("y", mask),))
    p = specialize_causal_slice(spec, c)
    size = dict(p.allocations)["ssa:y"]
    assert size >= minimum and size % 64 == 0
    assert p.round_wipe == p.episode_wipe == p.zero_verify
    assert p.zero_verify[0].stop == size
    wipe = (replace(p.zero_verify[0], stop=64),)
    _reject(spec, p, replace(p, allocations=(("ssa:y", 64),), zero_verify=wipe, round_wipe=wipe,
                             episode_wipe=wipe), "write exceeds allocation")


def test_required_readout_features():
    spec = models.training_decoder()
    graph = build_training_graph(spec, seq_len=16)
    head = graph.forward_ops[-1]
    c = ObservableContract("train_fwd_bwd", 16, labels=0xff00, finite_scope="declared",
                           trainable=head.weights[:2])
    p = specialize_training_causal_slice(spec, c)
    assert p.certificate.live_vjp == (head.op_id,)
    assert dict(p.certificate.saved)[head.inputs[0]] == c.labels
    bad = _edit(p, saved=tuple(pair for pair in p.certificate.saved if pair[0] != head.inputs[0]))
    _reject(spec, p, bad, "VJP save")
    remat = solve_remat(graph, "m5_ultra_80c", policy="none")
    assert head.inputs[0] in prune_dead_checkpoint_saves(remat, p).checkpoint_tensors
    with pytest.raises(VerificationError, match="VJP save"):
        prune_dead_checkpoint_saves(remat, bad)
    missing = tuple(x for x in remat.checkpoint_tensors if x != head.inputs[0])
    with pytest.raises(VerificationError, match="missing checkpoint"):
        prune_dead_checkpoint_saves(replace(remat, checkpoint_tensors=missing), p)


def test_missing_private_residual():
    spec = models.training_decoder(tiny=True)
    c = ObservableContract("train_fwd_bwd", 16, finite_scope="declared")
    p = specialize_training_causal_slice(spec, c)
    remat = solve_remat(p.training_graph, "m5_ultra_80c", policy="none")
    private = next(x for x in remat.checkpoint_tensors if x.startswith("internal."))
    missing = tuple(x for x in remat.checkpoint_tensors if x != private)
    with pytest.raises(VerificationError, match="missing checkpoint"):
        prune_dead_checkpoint_saves(replace(remat, checkpoint_tensors=missing), p)


def test_recipe_is_checked(prefill):
    spec, p = prefill
    default = CausalSliceWitness()
    assert not any((default.predicated_zero_oob, default.canonical_reduction_order,
                    default.shared_quant_input, default.verified_recipe_id, default.local_scan_recipe_proof))
    _reject(spec, p, replace(p, witness=default), "unsafe arithmetic")
    _reject(spec, p, replace(p, witness=replace(p.witness, verified_recipe_id="forged")), "unbound arithmetic")
    linear = next(r for r in p.recipes if r.quant_input)
    moe = next(r for r in p.recipes if len(r.expert_order) > 1)
    assert linear.load_or_zero((), 0, -1) == linear.load_or_zero((), 0, p.contract.n) == 0
    for r, fault, reason in (
        (linear, dict(quant_input="other"), "unshared quantized input"),
        (linear, dict(read_masks=(0,)), "unpredicated operand"),
        (linear, dict(matrix_widths=()), "projection backing"),
        (moe, dict(expert_order=moe.expert_order[::-1]), "expert reduction order"),
    ):
        broken = tuple(replace(x, **fault) if x is r else x for x in p.recipes)
        _reject(spec, p, replace(p, recipes=broken), reason)


@pytest.mark.parametrize("mode", ("train_fwd_bwd", "eval_loss_only"))
@pytest.mark.parametrize("labels", (0, 0xff00))
def test_scalar_loss_finite_check(mode, labels):
    spec = routed_block(auxiliary=True)
    c = ObservableContract(mode, 16, labels=labels)
    for contract in (c, replace(c, finite_scope="declared", safety=(("loss", 1),)),
                     replace(c, finite_scope="declared", safety=(("loss", c.all),))):
        plan = specialize_training_causal_slice(spec, contract)
        cert = plan.certificate
        head = plan.training_graph.forward_ops[-1]
        assert not cert.zero_loss
        assert tuple(x for x in cert.checks if x[0] == "loss") == (contract.safety or (("loss", 1),))
        assert dict(cert.rows)["loss"] == labels
        assert dict(cert.reads)[head.op_id][0] == labels
        missing = tuple(check for check in cert.checks if check[0] != "loss")
        _reject(spec, plan, _edit(plan, checks=missing), "finite check")


@pytest.mark.parametrize("mode", ("train_fwd_bwd", "eval_loss_only"))
@pytest.mark.parametrize("aux", (False, True))
def test_ignored_labels(mode, aux):
    from selkie.model_sim import price_causal_slice

    spec = routed_block(auxiliary=aux)
    c = ObservableContract(mode, 16, labels=0, finite_scope="declared")
    p = specialize_training_causal_slice(spec, c)
    cert = p.certificate
    price = price_causal_slice(spec, p)
    assert (price.active_flops > 0) == aux
    assert (price.active_backward_flops > 0) == (aux and mode == "train_fwd_bwd")
    if not aux:
        assert price.activation_write_bytes == 4 and price.channel_first_scan_bytes == 0
    head = p.training_graph.forward_ops[-1]
    assert dict(cert.rows)["loss"] == 0 and dict(p.allocations)["ssa:loss"] >= 4
    assert dict(cert.reads)[head.op_id][0] == 0
    assert not any(k == head.op_id for k, _ in p.weight_transfers)
    assert cert.zero_loss is (not aux)
    _reject(spec, p, _edit(p, zero_loss=aux), "zero loss")
    if aux:
        assert dict(cert.effects)[head.op_id] == c.all
        assert all(dict(cert.rows)[x] == c.all for x in head.inputs[2:5])
    else:
        assert not any(dict(cert.effects).values()) and not cert.saved
    if mode == "train_fwd_bwd":
        assert set(head.weights) <= set(cert.zero_grad_weights)
        assert bool(cert.live_vjp) == aux
        if not aux:
            assert cert.grad_weights == cert.zero_grad_weights
        _reject(spec, p, _edit(p, zero_grad_weights=()), "zero gradient")
    else:
        assert not cert.grad_weights and not cert.zero_grad_weights and not cert.live_vjp
