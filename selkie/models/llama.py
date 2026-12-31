"""Llama 3 and shared construction of static decoder graphs."""

from contextlib import contextmanager
from dataclasses import replace

from ..contracts import CanonicalTarget, DraftKLNeutral, OrderPolicy
from ..ir import LayerVisit, ModelSpec, OpNode, StateSlot, TensorSpec, WeightPack, WeightSpec
from ..ops import OpKind, rope_spec_from_node
from ..rope import RoPESpec, rope_spec_from_scaling

DEFAULT_ROPE_LAYOUT = "neox"
_TREE = ("ancestors", "active_M")
_POSITION = ("position", *_TREE)


def rope_spec_for_model(model: ModelSpec) -> RoPESpec:
    specs = {rope_spec_from_node(op, default_layout=DEFAULT_ROPE_LAYOUT)
             for op in model.ops if op.op is OpKind.PositionalEncode}
    if len(specs) != 1:
        raise ValueError("expected one common decoder RoPE spec")
    return specs.pop()


class _Decoder:
    """Transient builder. Only immutable descriptors survive finish()."""

    def __init__(self, d, vocab, batch, length, m, codec, kv_codec, eps):
        self.d, self.vocab, self.batch, self.length, self.m = d, vocab, batch, length, m
        self.codec, self.kv_codec, self.eps = codec, kv_codec, eps
        self.packs, self.visits, self.slots, self.pending, self.commits = [], [], [], [], []
        self.prefix, self.weights, self.ops = "", [], []

    @contextmanager
    def layer(self, i):
        if i == 0:
            self.pre, self.ops = tuple(self.ops), []
        head = self.weights
        self.prefix, self.weights = f"l{i}.", []
        yield
        reads = tuple(key for op in self.ops for key in op.state_reads)
        self.visits.append(LayerVisit(i, i, None, tuple(self.ops), reads))
        self.packs.append(WeightPack(i, "shared_block", tuple(self.weights)))
        self.prefix, self.weights, self.ops = "", head, []

    def weight(self, name, shape, codec="bf16", role="none", placement="device"):
        key = self.prefix + name
        group = {"q4_g64": 64, "nvfp4": 16, "mxfp8": 32}.get(codec, 0)
        scale = "float16" if codec == "q4_g64" else "float32"
        self.weights.append(WeightSpec(key, shape, codec, group, scale, repack_role=role, placement=placement))
        return key

    def op(self, opcode, inputs, results, weights=(), *, reads=(), writes=(), export=False, **attrs):
        prefix = "" if export else self.prefix
        outputs = tuple(TensorSpec(prefix + label, dtype, (self.batch, self.m) + ((n,) if n else ()))
                        for label, n, dtype in results)
        self.ops.append(OpNode(outputs[0].name, OpKind(opcode), inputs, outputs, weights, reads,
                               writes, OrderPolicy.ORDERED, tuple(sorted(attrs.items()))))
        return tuple(t.name for t in outputs)

    def slot(self, label, shape, dtype, kind, rule, *values):
        key = self.prefix + label
        self.slots.append(StateSlot(key, (self.batch, *shape), dtype, kind, "episode", rule))
        if kind != "rng":
            self.commits.append(key)
            self.pending.extend(values)
        return key

    def embed(self):
        table = self.weight("embed_tokens", (self.vocab, self.d), self.codec, "embedding")
        return self.op("EmbeddingLookup", ("tokens",), (("embedding", self.d, "bf16"),),
                       (table,), vocab=self.vocab, d=self.d, codec=self.codec)[0]

    def norm(self, label, x, width, *, head=0, group=0, offset=0., gate=None):
        inputs = (x,) if gate is None else (x, gate)
        return self.op("RMSNorm", inputs, ((label, width, "bf16"),),
                       (self.weight(label + ".weight", (head or width,)),),
                       dim=head or width, eps=self.eps, per_head=bool(head), rot128=False,
                       defer_peak=False, group_size=group, scale_offset=offset,
                       gate="none" if gate is None else "sigmoid", bf16_before_scale=gate is not None)[0]

    def linear(self, label, x, n, k=None, *, codec=None, role="none", repeat=1):
        codec = codec or self.codec
        w = self.weight("lm_head" if role == "lm_head" else label + ".weight",
                        (n, k or self.d), codec, role)
        return self.op("Linear", (x,), ((label, n * repeat, "bf16"),), (w,),
                       codec=codec, rot128=False, segments=(n,), softcap=0., bias=False)[0]

    def act(self, label, op, n, *inputs, dtype="bf16"):
        return self.op("ElementwiseAct", inputs, ((label, n, dtype),), op=op, gate_cap=0., up_cap=0.)[0]

    def swiglu(self, x, f):
        gate, up = self.linear("gate_proj", x, f), self.linear("up_proj", x, f)
        return self.linear("down_proj", self.act("swiglu", "swiglu", f, gate, up), self.d, f)

    def kv(self, k, v, kv, hd):
        width, codec = kv * hd, self.kv_codec
        rows = self.op("KVQuantCommit", (k, v, *_POSITION),
                       (("pending_k", width, codec), ("pending_v", width, codec)),
                       codec=codec, ring_cap=0, tree_path=True)
        slot = self.slot("kv", (2, self.length, kv, hd), codec, "kv_linear", "append", *rows)
        return slot, rows

    def gqa(self, x, h, kv, hd, theta, scaling, *, qk_norm=False, layout=DEFAULT_ROPE_LAYOUT):
        if layout != DEFAULT_ROPE_LAYOUT:
            raise ValueError("the decoder attribute ABI requires NeoX pairing")
        rope = rope_spec_from_scaling(scaling, layout=layout, head_dim=hd,
                                      rotary_dim=hd, theta=theta)

        def project(label, width):
            y = self.linear(label + "_proj", x, width)
            if qk_norm:
                y = self.norm(label + "_norm", y, width, head=hd)
            return self.op("PositionalEncode", (y, *_POSITION), ((label + "_rope", width, "bf16"),),
                           mode="rope", theta=rope.theta, scaling=scaling, q_scale=1.,
                           head_dim=rope.head_dim, rotary_dim=rope.rotary_dim)[0]
        q, k = project("q", h * hd), project("k", kv * hd)
        cache, rows = self.kv(k, self.linear("v_proj", x, kv * hd), kv, hd)
        y, = self.op("GQAAttention", (q, *rows, *_POSITION), (("attn", h * hd, "bf16"),),
                     reads=(cache,), H=h, KV=kv, HD=hd, window=0, rel=False,
                     sinks=False, o_gate=False, tree=True, kv_codec=self.kv_codec)
        return self.linear("o_proj", y, self.d, h * hd)

    def finish(self, name, x, *, draft=False):
        from ..verifier_core import derive_commit_bindings

        if not self.visits:
            raise ValueError("A decoder needs at least one layer")
        logits = self.linear("logits", x, self.vocab, role="lm_head")
        ids, = self.op("StochasticSelect", (logits,), (("selected", 0, "i32"),),
                       mode="greedy", temperature=0., top_p=1.)
        self.op("TreeVerifyCommit", (ids, "tokens", *_TREE, "position", *self.pending),
                (("output_ids", 0, "i32"),), writes=tuple(self.commits), max_M=self.m, coupled=False)
        self.packs.append(WeightPack(len(self.visits), "head_embed", tuple(self.weights)))
        spec = ModelSpec(name, self.vocab, self.d, self.batch, self.length, self.m,
                         tuple(self.packs), tuple(self.slots), self.pre, tuple(self.visits), tuple(self.ops),
                         DraftKLNeutral() if draft else CanonicalTarget(), schema_version=2)
        return replace(spec, commit_bindings=derive_commit_bindings(spec))


def llama3_8b(*, max_batch=1, max_len=4096, max_verify_m=8, layers=32, d_model=4096,
              n_heads=32, kv_heads=8, head_dim=128, ffn_dim=14336, vocab=128256,
              codec="bf16", kv_codec="bf16") -> ModelSpec:
    g = _Decoder(d_model, vocab, max_batch, max_len, max_verify_m, codec, kv_codec, 1e-5)
    x = g.embed()
    for i in range(layers):
        with g.layer(i):
            y = g.norm("attention_norm", x, d_model)
            y = g.gqa(y, n_heads, kv_heads, head_dim, 500000., (8., 1., 4., 8192))
            x = g.act("residual", "add", d_model, x, y)
            y = g.swiglu(g.norm("mlp_norm", x, d_model), ffn_dim)
            x = g.act("out", "add", d_model, x, y)
    return g.finish("Llama-3-8B", g.norm("final_norm", x, d_model))


def decoder_fixture(*, width=128, layers=2, vocab=256, max_batch=1, max_len=4096, max_verify_m=8,
                    tie_layers=False):
    """Small, shape-configurable dense transformer for backend certification."""
    if width % 64:
        raise ValueError("width must be divisible by 64")
    spec = llama3_8b(d_model=width, layers=layers, vocab=vocab, n_heads=width // 64,
                     kv_heads=1, head_dim=64, ffn_dim=4 * width, max_batch=max_batch,
                     max_len=max_len, max_verify_m=max_verify_m)
    if tie_layers:
        packs = []
        for pack in spec.weight_packs:
            weights = tuple(replace(w, tied_to="l0." + w.name.partition(".")[2])
                            if w.name.startswith("l1.") else w for w in pack.weights)
            packs.append(replace(pack, weights=weights))
        spec = replace(spec, weight_packs=tuple(packs))
    return replace(spec, name="Synthetic-Decoder")
