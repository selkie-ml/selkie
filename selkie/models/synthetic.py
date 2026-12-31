"""Compact synthetic decoder variants for kernel and planner diagnostics."""
from dataclasses import replace

from ..contracts import DraftKLNeutral
from ..ir import OpNode, StateSlot, TensorSpec, WeightSpec
from ..ops import OpKind
from ..verifier_core import derive_commit_bindings
from .llama import decoder_fixture


def shortlist_decoder(*, tiny=False, max_batch=1, max_len=4096, max_verify_m=8):
    """Dense decoder with a rotated INT8 head and static plus FIFO candidates."""
    vocab, width, static, ring = (512, 128, 64, 32) if tiny else (128256, 256, 32768, 2048)
    spec = decoder_fixture(width=width, vocab=vocab, max_batch=max_batch, max_len=max_len,
                           max_verify_m=max_verify_m)
    first, *rest = spec.visits
    cache, *slots = spec.state_slots
    cap = min(max_len, 1024 + max_verify_m)
    cache = replace(cache, kind="kv_ring", commit_rule="ring_wrap",
                    shape=(*cache.shape[:2], cap, *cache.shape[3:]))
    def windowed(op):
        attrs = dict(op.attrs)
        if op.op is OpKind.KVQuantCommit:
            attrs["ring_cap"] = cap
        elif op.op is OpKind.GQAAttention:
            attrs["window"] = 1024
        return replace(op, attrs=tuple(sorted(attrs.items())))
    first = replace(first, ops=tuple(map(windowed, first.ops)))
    norm, linear, select, commit = spec.post_ops
    gru = StateSlot("gru", (max_batch, width), "f32", "recurrent", "round_temp", "clear_each_round")
    cell = OpNode("hidden", OpKind.RecurrentCell, (norm.outputs[0].name, "ancestors", "active_M"),
                  (TensorSpec("hidden", "bf16", (max_batch, max_verify_m, width)),),
                  ("input", "rec"), ("gru",), ("gru",), attrs=(("kind", "gru"), ("state_dim", width)))
    attrs = dict(linear.attrs, rot128=True, codec="w8a8")
    linear = replace(linear, inputs=("hidden",), attrs=tuple(sorted(attrs.items())))
    pack = spec.weight_packs[-1]
    weights = tuple(replace(w, codec="w8a8") if w.name == "lm_head" else w for w in pack.weights)
    pack = replace(pack, weights=weights + (WeightSpec("input", (3 * width, width), "bf16"),
                                           WeightSpec("rec", (3 * width, width), "bf16"),
                                           WeightSpec("static_ids", (static,), "f32"),))
    fifo = StateSlot("fifo", (max_batch, ring), "i32", "ring_fifo", "episode", "ring_wrap")
    cursor = StateSlot("cursor", (max_batch, 1), "i32", "cursor", "episode", "overwrite")
    shape = (max_batch, max_verify_m, static + ring)
    gather = OpNode("shortlist", OpKind.ShortlistGather, ("logits",),
                    (TensorSpec("short_logits", "bf16", shape), TensorSpec("short_ids", "i32", shape)),
                    ("static_ids",), ("fifo", "cursor"),
                    attrs=(("ring_n", ring), ("sparse_rows", True), ("static_n", static)))
    select = replace(select, inputs=("short_logits", "short_ids"))
    commit = replace(commit, state_writes=(*commit.state_writes, "fifo", "cursor"),
                     inputs=(*commit.inputs, "tokens"))
    spec = replace(spec, name="Synthetic-Shortlist", contract=DraftKLNeutral(),
                   weight_packs=(*spec.weight_packs[:-1], pack), visits=(first, *rest),
                   state_slots=(cache, *slots, gru, fifo, cursor),
                   post_ops=(norm, cell, linear, gather, select, commit), commit_bindings=())
    return replace(spec, commit_bindings=derive_commit_bindings(spec))


def sparse_decoder(*, tiny=False, **options):
    """Qwen3 variant for testing sparse execution with small or full dimensions."""
    from .qwen3 import qwen3_30b_a3b
    if tiny:
        options = dict(dict(layers=3, d_model=128, n_heads=4, kv_heads=2, head_dim=32,
                            experts=8, top_k=2, expert_dim=128, vocab=512, codec="bf16"), **options)
    return qwen3_30b_a3b(**options)


def training_decoder(*, tiny=False, d_model=None, max_batch=16, max_len=4096, max_verify_m=8,
                     tie_embeddings=False, loop_passes=2):
    """Exercise repeat visits and gradient accumulation on a dense decoder."""
    spec = decoder_fixture(width=d_model or (64 if tiny else 512), vocab=128 if tiny else 8192,
                           layers=loop_passes, tie_layers=True, max_batch=max_batch,
                           max_len=max_len, max_verify_m=max_verify_m)
    if tie_embeddings:
        pack = spec.weight_packs[-1]
        weights = tuple(replace(w, tied_to="embed_tokens") if w.name == "lm_head" else w
                        for w in pack.weights)
        spec = replace(spec, weight_packs=(*spec.weight_packs[:-1], replace(pack, weights=weights)))
    return spec


def training_moe(*, d_model=512, layers=4, max_batch=16, max_len=4096, max_verify_m=8,
                 vocab=8192, experts=8, tie_embeddings=True):
    """Reduced Qwen3 graph with repeated expert and projection weights."""
    from .qwen3 import qwen3_30b_a3b
    spec = qwen3_30b_a3b(layers=layers, d_model=d_model, n_heads=d_model // 64,
                         kv_heads=d_model // 64, head_dim=64, experts=experts, top_k=2,
                         expert_dim=d_model, vocab=vocab, codec="bf16", max_batch=max_batch,
                         max_len=max_len, max_verify_m=max_verify_m)
    def tie(weight):
        if weight.name == "lm_head" and tie_embeddings:
            return replace(weight, tied_to="embed_tokens")
        return weight

    packs = tuple(replace(p, weights=tuple(map(tie, p.weights))) for p in spec.weight_packs)
    visits = list(spec.visits)
    if layers > 1:
        ops = tuple(replace(op, weights=tuple(w.replace("l1.", "l0.") for w in op.weights))
                    for op in visits[1].ops)
        visits[1] = replace(visits[1], shared_pack_id=0, ops=ops)
        packs = tuple(p for p in packs if p.pack_id != 1)
    return replace(spec, name="Synthetic-MoE", weight_packs=packs, visits=tuple(visits))
