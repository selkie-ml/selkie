"""Text-only Qwen4. Target and MTP share immutable tables and own separate state."""

import mmap
from bisect import bisect_right
from dataclasses import dataclass, fields, replace
from operator import index
from pathlib import Path
from threading import RLock

import numpy as np

from ..ir import ModelSpec, SpeculativePair
from ..numeric import bf16_fence_np
from ..weight_stream import WeightStream, tensor_data_offset
from .llama import _Decoder, _POSITION, _TREE
from .qwen3 import _moe


@dataclass(frozen=True, slots=True)
class Qwen4Config:
    max_batch: int = 1
    max_len: int = 4096
    max_verify_m: int = 4
    layers: int = 40
    d_model: int = 2048
    vocab: int = 248320
    eos: int = 248044
    streams: int = 4
    hc_rank: int = 256
    H_k: int = 16
    H_v: int = 32
    D_k: int = 128
    D_v: int = 128
    n_heads: int = 16
    kv_heads: int = 2
    head_dim: int = 256
    rope_dim: int = 64
    index_heads: int = 4
    index_dim: int = 128
    budget: int = 2048
    experts: int = 256
    top_k: int = 8
    expert_dim: int = 512
    codec: str = "q4_g64"
    expert_codec: str | None = None
    kv_codec: str = "bf16"
    ple_layer_ids: tuple[int, ...] = ()
    ple_embed_dim: int | None = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128

    @property
    def ple_dim(self):
        return self.d_model if self.ple_embed_dim is None else self.ple_embed_dim

    @classmethod
    def tiny(cls, **overrides):
        """Small BF16 fixture with asymmetric DeltaNet state and the full layer cycle."""
        return replace(cls(max_len=32, layers=4, d_model=64, vocab=128, eos=127, hc_rank=64,
                           H_k=2, H_v=4, D_k=8, D_v=16, n_heads=4, kv_heads=2, head_dim=16,
                           rope_dim=8, index_heads=2, index_dim=8, budget=8, experts=4, top_k=2,
                           expert_dim=64, codec="bf16"), **overrides)


def _conv(g, name, x, width, dilation):
    hist = g.slot(name + "_conv_hist", (3 * dilation, width), "bf16", "conv_hist", "tree_path_prefix", x)
    return g.op("CausalConv", (x, *_TREE), ((name + "_conv", width, "bf16"),),
                (g.weight(name + "_conv.weight", (width, 1, 4)),), reads=(hist,), taps=4,
                bias=False, res=False, dynamic_taps=False, tree_mode=True, act="silu",
                tap_order="chronological", dilation=dilation)[0]


def _delta(g, c, x):
    k, v = c.H_k * c.D_k, c.H_v * c.D_v
    qkv = g.linear("qkv", x, 2 * k + v)
    conv = _conv(g, "delta", qkv, 2 * k + v, 1)
    z = g.linear("z", x, v)
    a, b = (g.linear(name, x, c.H_v, codec="bf16") for name in ("a", "b"))
    params = tuple(g.weight(name, (c.H_v,)) for name in ("A_log", "dt_bias"))
    y, journal = g.op("GatedDeltaNet", (conv, a, b, *_TREE),
                      (("delta", v, "f32"), ("journal", k + v + c.H_v, "f32")),
                      params, reads=(g.prefix + "delta_state",), H_k=c.H_k, H_v=c.H_v,
                      D_k=c.D_k, D_v=c.D_v, eps=g.eps, chunk_c=64, tree=True)
    g.slot("delta_state", (c.H_v, c.D_v, c.D_k), "f32", "delta_state", "delta_rank1_prefix", journal)
    # Each value group reuses the same D_v gains across the full row.
    y, = g.op("RMSNorm", (y, z), (("delta_norm", v, "bf16"),),
              (g.weight("delta_norm.weight", (c.D_v,)),), dim=v, eps=g.eps,
              per_head=False, rot128=False, defer_peak=False, group_size=c.D_v,
              scale_offset=0., gate="sigmoid", bf16_before_scale=True)
    return g.linear("o_proj", y, g.d, v)


def _qsa(g, c, x):
    h, kv, d = c.n_heads, c.kv_heads, c.head_dim
    ih, r = c.index_heads, c.index_dim
    q = g.linear("q_gate_proj", x, 2 * h * d)
    k, v = (g.linear(label, x, kv * d) for label in ("k_proj", "v_proj"))
    idx = g.weight("index_qk.weight", ((ih + 1) * r, g.d), g.codec)
    qi, ki = g.op("Linear", (x,), (("index_q", ih * r, "bf16"), ("index_k", r, "bf16")),
                  (idx,), codec=g.codec, rot128=False, segments=(ih * r, r), softcap=0., bias=False)
    norms = tuple(g.weight(label + "_norm.weight", (width,))
                  for label, width in (("q", d), ("k", d), ("index_q", r), ("index_k", r)))
    reads = tuple(g.prefix + key for key in ("kv", "index_blocks", "index_raw_tail"))
    outputs = (("attention", h * d), ("k_transformed", kv * d), ("v_copy", kv * d),
               ("block", r), ("raw", r))
    y, k, v, block, raw = g.op("SparseIndexerAttention", (q, k, v, qi, ki, *_POSITION),
                              tuple((key, n, "bf16") for key, n in outputs), norms, reads=reads,
                              H=h, KV=kv, HD=d, index_heads=ih, index_dim=r, block_size=4,
                              budget=c.budget, rope_dim=c.rope_dim, theta=1e7, eps=g.eps,
                              o_gate=True, kv_codec=g.kv_codec, tree=True)
    g.kv(k, v, kv, d)
    g.slot("index_blocks", ((g.length + 3) // 4, r), "bf16", "index_blocks", "index_complete_prefix", block)
    g.slot("index_raw_tail", (3, r), "bf16", "index_raw", "index_tail_prefix", raw)
    return g.linear("o_proj", y, g.d, h * d)


def _read(g, c, hidden, label, *, final=False):
    wide = g.d * c.streams
    y = g.norm(label + ".hc_norm", hidden, wide, group=g.d, offset=1.)
    weights = (g.weight(label + ".down", (c.hc_rank, wide), g.codec),
               g.weight(label + ".up", (wide, c.hc_rank), g.codec))
    outputs = ((label + ".x", g.d, "bf16"),)
    if not final:
        weights += (g.weight(label + ".block_inject", (c.streams, wide)),)
        outputs += ((label + ".alpha", c.streams, "bf16"),)
    return g.op("HyperConnection", (y,), outputs, weights, mode="final" if final else "read",
                C=c.streams, d=g.d, rank=c.hc_rank)


def _build(c, *, draft):
    d, streams = c.d_model, c.streams
    wide, layers = d * streams, 1 if draft else c.layers
    g = _Decoder(d, c.vocab, c.max_batch, c.max_len, c.max_verify_m, c.codec, c.kv_codec, 1e-6)

    def hc(label, mode, *inputs):
        return g.op("HyperConnection", inputs, ((label, wide, "bf16"),), export=label == "wide_hidden",
                    mode=mode, C=streams, d=d, rank=c.hc_rank)[0]

    e = g.embed()
    if draft:
        e = g.linear("fc_embedding", g.norm("pre_fc_norm_embedding", e, d, offset=1.), d)
        # Normalize the whole bus once, then apply the same d by d matrix to each stream.
        h = g.norm("pre_fc_norm_hidden", "features", wide, offset=1.)
        h = g.linear("fc_hidden", h, d, repeat=streams)
        hidden = g.act("mtp_input", "add", wide, hc("init", "init", e), h)
    else:
        hidden = hc("init", "init", e)
    for i in range(layers):
        with g.layer(i):
            x, alpha = _read(g, c, hidden, "attn_hc")
            y = _qsa(g, c, x) if draft or i % 4 == 3 else _delta(g, c, x)
            hidden = hc("residual", "inject", hidden, y, alpha)
            x, alpha = _read(g, c, hidden, "mlp_hc")
            routed = _moe(g, x, c.experts, c.top_k, c.expert_dim, norm="softmax_topk", codec=c.expert_codec)
            gate = g.linear("shared_expert_gate", x, 1, codec="bf16")
            shared = g.act("shared", "mul", d, g.act("gate", "sigmoid", 1, gate), g.swiglu(x, c.expert_dim))
            y = g.act("mlp", "add", d, routed, shared)
            hidden = hc("wide_hidden" if i == layers - 1 else "out", "inject", hidden, y, alpha)
    scope = "draft" if draft else "target"
    g.slot(scope + ".wide_hidden", (streams, d), "bf16", "recurrent", "overwrite", hidden)
    g.slot(scope + ".lengths", (1,), "i32", "sequence_length", "advance_length")
    g.slot(scope + ".rng", (2,), "uint64", "rng", "overwrite")
    x, = _read(g, c, hidden, "mixer", final=True)
    model = g.finish("Qwen4-MTP" if draft else "Qwen4-35B-A3B", x, draft=draft)
    return replace(model, eos_token_id=c.eos)


def qwen4_35b_a3b(config=None, **overrides) -> ModelSpec:
    c = replace(config or Qwen4Config(), **overrides)
    if c.ple_layer_ids:
        raise ValueError("Generic Qwen4 ModelSpec does not represent PLE layers; use native "
                         "Qwen4Engine or Qwen4NativeMetal4Engine / Qwen4BatchedMetal4Engine")
    return _build(c, draft=False)


def qwen4_mtp(config=None, **overrides) -> ModelSpec:
    return _build(replace(config or Qwen4Config(), **overrides), draft=True)


def qwen4_speculative_pair(config=None, *, max_draft_tokens=None, **overrides) -> SpeculativePair:
    c = replace(config or Qwen4Config(), **overrides)
    limit = min(3, c.max_verify_m - 1)
    count = limit if max_draft_tokens is None else max_draft_tokens
    if type(count) is not int or not 1 <= count <= limit:
        raise ValueError("Draft tokens must fit the verification window and leave a root row")
    return SpeculativePair(qwen4_35b_a3b(c), qwen4_mtp(c),
                           (("embed_tokens", "embed_tokens"), ("lm_head", "lm_head")),
                           "wide_hidden", "features", count)


def ple_layer_indices(ple_layer_ids, layers, layer_types):
    """Convert the checkpoint's single one-based PLE layer to a decoder index."""
    if ple_layer_ids is None:
        return ()
    if not isinstance(ple_layer_ids, (tuple, list)) or len(ple_layer_ids) > 1:
        raise ValueError("Expected one PLE layer")
    for layer in ple_layer_ids:
        if (type(layer) is not int or not 1 <= layer <= layers or len(layer_types) != layers
                or layer_types[layer-1] != "linear_attention"):
            raise ValueError("PLE requires a one-based linear_attention layer")
    return tuple(layer-1 for layer in ple_layer_ids)


def qwen4_weight_config(config, codec, layer_types, ple):
    """Normalize the HF and canonical layouts identically for both weight readers."""
    if not isinstance(config, Qwen4Config):
        raw = config.get("text_config", config)
        aliases = {
            "num_hidden_layers": "layers", "hidden_size": "d_model", "vocab_size": "vocab",
            "num_attention_heads": "n_heads", "num_key_value_heads": "kv_heads",
            "num_experts": "experts", "num_experts_per_tok": "top_k", "eos_token_id": "eos",
            "moe_intermediate_size": "expert_dim", "linear_num_key_heads": "H_k",
            "linear_num_value_heads": "H_v", "linear_key_head_dim": "D_k",
            "linear_value_head_dim": "D_v", "hc_count": "streams", "hc_lowrank": "hc_rank",
            "indexer_n_heads": "index_heads", "indexer_head_dim": "index_dim",
            "indexer_budget": "budget",
        }
        names = {f.name for f in fields(Qwen4Config)}
        values = {aliases.get(k, k): v for k, v in raw.items() if aliases.get(k, k) in names}
        if isinstance(values.get("eos"), list):
            values["eos"] = values["eos"][0]
        factor = raw.get("partial_rotary_factor", (raw.get("rope_parameters") or {}).get("partial_rotary_factor"))
        if factor is not None:
            values.setdefault("rope_dim", int(factor * values.get("head_dim", 256)))
        ids = values.get("ple_layer_ids")
        if ids is None or isinstance(ids, list):
            values["ple_layer_ids"] = tuple(ids or ())
        config = Qwen4Config(**values)
        if layer_types is None:
            layer_types = raw.get("layer_types")
        if ple is ... and raw.get("ple_layer_idx") is not None:
            ple = raw["ple_layer_idx"]
            if type(ple) is not int:
                raise ValueError("Invalid zero-based PLE layer")
            if not config.ple_layer_ids:
                config = replace(config, ple_layer_ids=(ple+1,))
    if codec is not None:
        config = replace(config, codec=codec)
    if config.codec not in ("bf16", "q4_g64") or config.expert_codec not in (None, "bf16", "q4_g64"):
        raise ValueError("expected bf16 or q4_g64 weights")
    if layer_types is None:
        layer_types = ("full_attention" if i % 4 == 3 else "linear_attention" for i in range(config.layers))
    aliases = {"delta": "linear_attention", "linear": "linear_attention", "deltanet": "linear_attention",
               "qsa": "full_attention", "full": "full_attention", "sparse_attention": "full_attention"}
    kinds = tuple(aliases.get(t.lower(), t.lower()) for t in layer_types)
    if len(kinds) != config.layers or set(kinds) - {"linear_attention", "full_attention"}:
        raise ValueError("expected a DeltaNet or QSA layer type per target layer")
    indices = ple_layer_indices(config.ple_layer_ids, config.layers, kinds)
    if ple is ...:
        ple = indices[0] if indices else None
    if isinstance(ple, (list, tuple)):
        ple, = ple
    if indices and indices != (ple,):
        raise ValueError("Conflicting PLE layer declarations")
    if ple is not None:
        if type(ple) is not int:
            raise ValueError("Invalid PLE index")
        ple_layer_indices([ple+1], config.layers, kinds)
        dims = (config.ple_dim, config.d_model, config.ngram_size, config.ple_conv_kernel_size,
                config.heads_per_ngram, config.split_ngram_parts, config.streams, config.vocab)
        if (any(type(n) is not int or n <= 0 for n in dims)
                or config.ple_conv_kernel_size != 4 or config.ngram_size != 3
                or config.ple_dim != config.d_model or config.ple_dim % (2*config.heads_per_ngram)
                or type(config.eos) is not int or not 0 <= config.eos < config.vocab):
            raise ValueError("Unsupported PLE dimensions")
    return config, kinds, ple


def qwen4_ple_weight_shapes(c, ple_layer_idx):
    if ple_layer_idx is None:
        return {}
    prefix = f"l{ple_layer_idx}.ple."
    wide = c.streams*c.d_model
    return {prefix + key + ".weight": shape for key, shape in (
        ("key_proj", (wide, c.ple_dim)), ("value_proj", (c.d_model, c.ple_dim)),
        ("conv1d", (wide, 1, c.ple_conv_kernel_size)), ("norm_key", (wide,)),
        ("norm_query", (wide,)), ("norm_conv", (wide,)))}


def compute_ple_layer_multipliers(vocab_size, ngram_size, ple_layer_index, seed=1234):
    """SplitMix64 with the upstream layer stride and signed product bound."""
    mask = (1 << 64) - 1
    gamma = 0x9E3779B97F4A7C15
    bound = max(1, ((1 << 63)-1) // max(vocab_size, 1) // 2)
    values = []
    for i in range(ngram_size):
        x = (seed + 10007*ple_layer_index + gamma*(i+2)) & mask
        x = ((x ^ (x >> 30))*0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27))*0x94D049BB133111EB) & mask
        values.append(2*((x ^ (x >> 31)) % bound) + 1)
    return np.array(values, np.int64)


def _ancestors(length, depth, parents):
    """Negative nodes index committed history, with -1 the most recent."""
    parent = np.arange(-1, length-1) if parents is None else np.asarray(parents)
    if (parent.shape != (length,) or parent.dtype.kind not in "iu"
            or np.any(parent < -1) or np.any(parent >= np.arange(length))):
        raise ValueError("Expected parent-first PLE ancestry")
    nodes = np.empty((depth+1, length), np.int64)
    nodes[0] = np.arange(length)
    for previous, current in zip(nodes, nodes[1:]):
        current[:] = np.where(previous < 0, previous-1, parent[previous.clip(min=0)])
    return nodes


def compute_ple_ngram_ids(tokens, prev_context, eos_token_id, layer_multipliers,
                          head_vocab_sizes, head_offsets, ngram_size=3, heads_per_ngram=8,
                          parents=None, conv_mask=None):
    tokens = np.asarray(tokens, np.int64)
    if conv_mask is not None:
        tokens = np.where(conv_mask, tokens, eos_token_id)
    depth = ngram_size-1
    shape = (*tokens.shape[:-1], depth)
    prev = np.full(shape, eos_token_id, np.int64) if prev_context is None else np.asarray(prev_context, np.int64)
    if prev.shape != shape or not tokens.shape[-1]:
        raise ValueError("Invalid PLE token history")
    mult, sizes, offsets = (np.asarray(v, np.int64) for v in (layer_multipliers, head_vocab_sizes, head_offsets))
    if (mult.shape != (ngram_size,) or sizes.shape != (depth*heads_per_ngram,)
            or offsets.shape != sizes.shape or np.any(sizes <= 0)):
        raise ValueError("Invalid PLE hash parameters")
    history = np.concatenate((prev, tokens), axis=-1)
    nodes = _ancestors(tokens.shape[-1], depth, parents)
    mixed = tokens * mult[0]
    blocks = []
    boundary = np.zeros_like(tokens, bool)
    for shift in range(1, ngram_size):
        prior = history[..., depth+nodes[shift]]
        boundary |= prior == eos_token_id
        mixed ^= np.where(boundary, eos_token_id, prior) * mult[shift]
        heads = slice((shift-1)*heads_per_ngram, shift*heads_per_ngram)
        blocks.append(mixed[..., None] % sizes[heads] + offsets[heads])
    return np.concatenate(blocks, axis=-1), history[..., depth+nodes[depth-1::-1, -1]]


_PLE_META = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")


def ple_embedding_keys(layer, parts):
    prefix = f"model.language_model.layers.{layer}.ple.ple_embedding."
    return ([prefix+key for key in _PLE_META],
            [prefix+f"ngram_embedding.shard_{i}.weight" for i in range(parts)])


def ple_table_layout(entries, layer, ngram_size, heads_per_ngram, embed_dim, parts):
    """Check header geometry and the small I64 buffers before mapping any rows."""
    heads = (ngram_size-1)*heads_per_ngram
    if heads < 1 or embed_dim <= 0 or embed_dim % heads or parts < 1:
        raise ValueError("Invalid PLE table geometry")
    meta, keys = ple_embedding_keys(layer, parts)
    metadata = []
    for key, length in zip(meta, (ngram_size, heads, heads)):
        entry = entries[key]
        if entry.dtype != "I64" or entry.shape != (length,):
            raise ValueError(f"Invalid PLE metadata {key}")
        with entry.path.open("rb") as stream:
            stream.seek(tensor_data_offset(entry))
            values = np.fromfile(stream, "<i8", length)
        if values.size != length:
            raise ValueError(f"Truncated PLE metadata {key}")
        metadata.append(values)
    shards = [entries[k] for k in keys]
    total = 0
    for entry in shards:
        if (entry.dtype != "BF16" or len(entry.shape) != 2 or entry.shape[1] != embed_dim//heads
                or not 0 < entry.shape[0] <= shards[0].shape[0]
                or entry is not shards[-1] and entry.shape != shards[0].shape):
            raise ValueError(f"Invalid PLE shard {entry.name}")
        total += entry.shape[0]
    mult, sizes, offsets = metadata
    if (np.any(mult <= 0) or np.any(sizes <= 0) or offsets[0] != 0
            or any(int(a)+int(n) != int(b) for a, n, b in zip(offsets, sizes, offsets[1:]))
            or int(offsets[-1])+int(sizes[-1]) > total):
        raise ValueError("Invalid PLE hash bounds")
    return metadata, shards


class ShardedPLETable:
    """Read-only row views. Only selected head rows leave their backing files."""

    def __init__(self):
        self._lock = RLock()
        self._borrowers = 0
        self._closing = self._closed = False
        self._maps = {}
        self._direct = ()
        self._willneed = None
        self.shards = []

    @classmethod
    def from_arrays(cls, shards, layer_multipliers, head_vocab_sizes, head_offsets,
                    eos_token_id, ngram_size=3, heads_per_ngram=None, ple_embed_dim=None):
        table = cls()
        table.eos_token_id = eos_token_id
        table.ngram_size = ngram_size
        table.heads_per_ngram = heads_per_ngram or len(head_vocab_sizes)//(ngram_size-1)
        heads = table.heads_per_ngram*(ngram_size-1)
        table.layer_multipliers, table.head_vocab_sizes, table.head_offsets = (
            np.array(a, np.int64, copy=True) for a in (layer_multipliers, head_vocab_sizes, head_offsets))
        for metadata in (table.layer_multipliers, table.head_vocab_sizes, table.head_offsets):
            metadata.flags.writeable = False
        if (not heads or table.layer_multipliers.shape != (ngram_size,)
                or table.head_vocab_sizes.shape != (heads,) or table.head_offsets.shape != (heads,)
                or np.any(table.head_vocab_sizes <= 0) or np.any(table.head_offsets < 0)):
            raise ValueError("Invalid PLE head metadata")
        if isinstance(shards, np.ndarray):
            shards = [shards]
        start = 0
        for data in shards:
            if data.ndim != 2 or min(data.shape) <= 0 or data.dtype not in (np.uint16, np.float32):
                raise ValueError("Expected BF16 or FP32 PLE row matrices")
            if ple_embed_dim is None:
                ple_embed_dim = data.shape[1]*heads
            if data.shape[1]*heads != ple_embed_dim:
                raise ValueError("Inconsistent PLE shard width")
            table.shards.append((data, start, len(data)))
            start += len(data)
        if not start or any(int(a)+int(b) > start for a, b in zip(table.head_offsets, table.head_vocab_sizes)):
            raise ValueError("PLE head exceeds table extent")
        table.ple_embed_dim = ple_embed_dim
        table._ends = np.array([base+n for _, base, n in table.shards])
        table._total_rows = start
        table._row_bytes = table.shards[0][0].shape[1]*2
        rows = table.shards[0][2]
        table._uniform_rows = (rows if table.shards[-1][2] <= rows
                               and all(n == rows for _, _, n in table.shards[:-1]) else 0)
        table._mult_py = tuple(map(int, table.layer_multipliers))
        table._sizes_py = tuple(map(int, table.head_vocab_sizes))
        table._offsets_py = tuple(map(int, table.head_offsets))
        table.nbytes = sum(a.nbytes for a, _, _ in table.shards)
        return table

    @classmethod
    def from_safetensors_dir(cls, directory, index_map, ple_layer_idx, eos_token_id, ngram_size,
                             heads_per_ngram, ple_embed_dim, split_ngram_parts):
        meta, keys = ple_embedding_keys(ple_layer_idx, split_ngram_parts)
        root = Path(directory)
        entries = {}
        for name in {index_map[k] for k in meta+keys}:
            path = root/name
            if path.name != name or path.resolve().parent != root.resolve():
                raise ValueError("Invalid PLE shard filename")
            for key, entry in WeightStream(path).entries.items():
                if index_map.get(key) == name:
                    entries[key] = entry
        metadata, shards = ple_table_layout(entries, ple_layer_idx, ngram_size, heads_per_ngram,
                                            ple_embed_dim, split_ngram_parts)
        maps, arrays, direct = {}, [], []
        try:
            for entry in shards:
                if entry.path not in maps:
                    with entry.path.open("rb") as stream:
                        mapping = maps[entry.path] = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
                    if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                        try:
                            mapping.madvise(mmap.MADV_RANDOM)
                        except OSError:
                            pass
                mapping = maps[entry.path]
                offset = tensor_data_offset(entry)
                direct.append((mapping, offset, entry.shape[0], len(mapping)))
                arrays.append(np.ndarray(entry.shape, "<u2", mapping, offset))
            table = cls.from_arrays(arrays, *metadata, eos_token_id, ngram_size, heads_per_ngram, ple_embed_dim)
            table._maps = maps
            table._direct = tuple(direct)
            if hasattr(mapping, "madvise"):
                table._willneed = getattr(mmap, "MADV_WILLNEED", None)
            return table
        except BaseException:
            arrays.clear()
            for mapping in maps.values():
                mapping.close()
            raise

    @classmethod
    def load(cls, c, layer, source, directory=None):
        if layer is None:
            return None
        args = (c.eos, c.ngram_size, c.heads_per_ngram, c.ple_dim)
        if directory is not None:
            return cls.from_safetensors_dir(directory, source, layer, *args, c.split_ngram_parts)
        if isinstance(source.get("ple_table"), cls):
            return source["ple_table"]
        meta, keys = ple_embedding_keys(layer, c.split_ngram_parts)

        def get(key):
            short = key.removeprefix("model.language_model.")
            local = short.replace(f"layers.{layer}.", f"l{layer}.")
            return next((source[k] for k in (key, short, local) if k in source), None)

        arrays = [get(k) for k in keys + meta]
        if any(a is None for a in arrays):
            raise ValueError("Missing PLE shard or hash metadata")
        return cls.from_arrays(arrays[:-3], *arrays[-3:], *args)

    def hash(self, tokens, prev_context, parents=None, conv_mask=None):
        return compute_ple_ngram_ids(tokens, prev_context, self.eos_token_id, self.layer_multipliers,
                                     self.head_vocab_sizes, self.head_offsets, self.ngram_size,
                                     self.heads_per_ngram, parents, conv_mask)

    def hash_rows_fast(self, tokens, prev_hist, parents=None):
        """Return flat, token-major head IDs without constructing a NumPy ancestry matrix."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed PLE table")
            if self.ngram_size != 3:
                return self.hash(tokens, prev_hist, parents)[0].ravel().tolist()
            if not len(tokens) or (prev_hist is not None and len(prev_hist) != 2):
                raise ValueError("Invalid PLE token history")
            if parents is not None and len(parents) != len(tokens):
                raise ValueError("Expected parent-first PLE ancestry")
            eos = int(self.eos_token_id)
            older, recent = (eos, eos) if prev_hist is None else map(int, prev_hist)
            m0, m1, m2 = self._mult_py
            sizes, offsets, heads = self._sizes_py, self._offsets_py, self.heads_per_ngram
            ids = []
            for i, token in enumerate(tokens):
                parent = i-1 if parents is None else parents[i]
                if type(parent) is not int:
                    if not isinstance(parent, np.integer):
                        raise ValueError("Expected parent-first PLE ancestry")
                    parent = int(parent)
                if not -1 <= parent < i:
                    raise ValueError("Expected parent-first PLE ancestry")
                if parent < 0:
                    prev, prior = recent, older
                else:
                    prev = int(tokens[parent])
                    grand = parent-1 if parents is None else index(parents[parent])
                    prior = recent if grand < 0 else int(tokens[grand])
                bigram = int(token)*m0 ^ prev*m1
                trigram = bigram ^ (eos if prev == eos else prior)*m2
                # Match signed int64 wrap even for unbounded from_arrays metadata.
                if not -(1 << 63) <= bigram < 1 << 63:
                    bigram = (bigram + (1 << 63)) % (1 << 64) - (1 << 63)
                if not -(1 << 63) <= trigram < 1 << 63:
                    trigram = (trigram + (1 << 63)) % (1 << 64) - (1 << 63)
                for j in range(2*heads):
                    ids.append((bigram if j < heads else trigram) % sizes[j] + offsets[j])
            return ids

    def _advise(self, flat):
        """Validate the complete batch and start all reads before touching a row."""
        direct, rows, stride = self._direct, self._uniform_rows, self._row_bytes
        advice = self._willneed
        mask = ~(mmap.PAGESIZE-1)
        for raw in flat:
            if type(raw) is not int and not isinstance(raw, np.integer):
                raise ValueError("Expected integer PLE head ids")
            row = index(raw)
            if not 0 <= row < self._total_rows:
                raise ValueError("PLE row outside table")
            if advice is None:
                continue
            shard = row // rows if rows else bisect_right(self._ends, row)
            mapping, base, _, size = direct[shard]
            off = base + (row - self.shards[shard][1])*stride
            aligned = off & mask
            try:
                mapping.madvise(advice, aligned, min(size-aligned, off+stride-aligned))
            except OSError:
                pass  # Advisory only. The subsequent read remains authoritative.

    def prefetch_ids(self, flat_ids):
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed PLE table")
            if self._willneed is not None:
                self._advise(flat_ids)

    def prefetch_tokens(self, tokens, prev_hist, parents=None):
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed PLE table")
            if self._willneed is not None:
                self._advise(self.hash_rows_fast(tokens, prev_hist, parents))

    def _copy_bf16(self, flat, out_mv):
        stride = self._row_bytes
        if not isinstance(out_mv, memoryview) or out_mv.format != "B" or out_mv.ndim != 1:
            out_mv = memoryview(out_mv).cast("B")
        if out_mv.readonly or not out_mv.c_contiguous or len(out_mv) != len(flat)*stride:
            raise ValueError("Expected a writable contiguous PLE output of matching size")
        if not self._direct:
            ids = np.asarray(flat).reshape(-1, len(self._sizes_py))
            out_mv[:] = memoryview(self._lookup(ids, np.uint16)).cast("B")
            return
        self._advise(flat)
        direct, rows = self._direct, self._uniform_rows
        dest = 0
        for raw in flat:
            row = index(raw)
            shard = row // rows if rows else bisect_right(self._ends, row)
            mapping, base, _, _ = direct[shard]
            off = base + (row - self.shards[shard][1])*stride
            out_mv[dest:dest+stride] = mapping[off:off+stride]
            dest += stride

    def lookup_bf16_into(self, ngram_ids, out_mv):
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed PLE table")
            if (isinstance(ngram_ids, list) and ngram_ids and type(ngram_ids[0]) is int
                    and len(ngram_ids) % len(self._sizes_py) == 0):
                self._copy_bf16(ngram_ids, out_mv)
                return
            ids = np.asarray(ngram_ids)
            if (ids.dtype.kind not in "iu" or not ids.ndim or ids.size % len(self._sizes_py)
                    or ids.ndim > 1 and ids.shape[-1] != len(self._sizes_py)):
                raise ValueError("Expected integer PLE head ids")
            self._copy_bf16(ids.ravel(), out_mv)

    def hash_and_lookup_bf16_into(self, tokens, prev_hist, out_mv, parents=None):
        with self._lock:
            self._copy_bf16(self.hash_rows_fast(tokens, prev_hist, parents), out_mv)

    def _lookup(self, ngram_ids, dtype):
        ids = np.asarray(ngram_ids)
        if self._closed:
            raise RuntimeError("Closed PLE table")
        if ids.dtype.kind not in "iu" or ids.shape[-1] != len(self.head_offsets):
            raise ValueError("Expected integer PLE head ids")
        flat = ids.ravel()
        if np.any(flat < 0) or np.any(flat >= self._ends[-1]):
            raise ValueError("PLE row outside table")
        result = np.empty((flat.size, self.shards[0][0].shape[1]), dtype)
        routes = self._ends.searchsorted(flat, side="right")
        for route in np.unique(routes):
            data, base, _ = self.shards[route]
            at = np.flatnonzero(routes == route)
            if len(at) == 1 and data.dtype == dtype:
                dest = at[0]
                result[dest] = data[int(flat[dest])-base]
                continue
            rows = data[flat[at]-base]
            if rows.dtype != dtype:
                if dtype == np.float32:
                    rows = (rows.astype(np.uint32) << 16).view(np.float32)
                else:
                    rows = bf16_fence_np(rows).view(np.uint32) >> 16
            result[at] = rows
        return result.reshape(*ids.shape[:-1], self.ple_embed_dim)

    def lookup_bf16_bits(self, ngram_ids):
        with self._lock:
            if not self._direct:
                return self._lookup(ngram_ids, np.uint16)
            ids = np.asarray(ngram_ids)
            if not ids.ndim or ids.dtype.kind not in "iu" or ids.shape[-1] != len(self._sizes_py):
                raise ValueError("Expected integer PLE head ids")
            result = np.empty((*ids.shape[:-1], self.ple_embed_dim), np.uint16)
            self._copy_bf16(ids.ravel(), result)
            return result

    def lookup_f32(self, ngram_ids):
        with self._lock:
            return self._lookup(ngram_ids, np.float32)

    def borrow(self):
        with self._lock:
            if self._closing:
                raise RuntimeError("Closed PLE table")
            self._borrowers += 1
            return self

    def release(self):
        with self._lock:
            if not self._borrowers:
                raise RuntimeError("Unbalanced PLE table release")
            self._borrowers -= 1
            if self._closing and not self._borrowers:
                self._unmap()

    def close(self):
        with self._lock:
            self._closing = True
            if not self._borrowers and not self._closed:
                self._unmap()

    def _unmap(self):
        self._direct = ()
        self.shards.clear()
        for mapping in self._maps.values():
            mapping.close()
        self._maps.clear()
        self._closed = True


def _ple_gated_value(key, query, value, fence):
    # Products round independently before the FP32 reduction, including when
    # opposite-signed terms cancel exactly in BF16.
    products = fence(key * query)
    g = fence(products.sum(-1, keepdims=True, dtype=np.float32))
    g = fence(g / np.sqrt(np.float32(key.shape[-1])))
    g = fence(np.sign(g)*np.sqrt(np.maximum(np.abs(g), np.float32(1e-6))))
    gate = fence(1/(1+np.exp(-g)))
    return fence(gate * value[..., None, :])


def ple_forward_numpy(hidden, tokens, weights, table, conv_hist=None, token_hist=None, *,
                      parents=None, conv_mask=None, bf16_fence=False, folded_norms=False,
                      prefix="", pending=None, linear=None):
    """Evaluate [batch,time,wide] or [batch,time,streams,d] and return the last node's path state.

    Raw weight keys end in .weight. Engines with pre-folded gains can supply their
    own projection function and collect normalized rows for transactional replay.
    """
    tokens = np.asarray(tokens, np.int64)
    ids, next_tokens = table.hash(tokens, token_hist, parents, conv_mask)
    fence = bf16_fence_np if bf16_fence else lambda x: x

    def weight(key):
        w = weights[prefix+key+".weight"]
        if isinstance(w, tuple):
            return w
        w = np.asarray(w)
        return (w.astype(np.uint32) << 16).view(np.float32) if w.dtype == np.uint16 else w.astype(np.float32, copy=False)

    def project(key):
        w = weight(key)
        if linear is not None:
            return linear(emb, w)
        return fence((emb[..., None, :] @ fence(w).T)[..., 0, :])

    emb = fence(table.lookup_f32(ids))
    d = table.ple_embed_dim
    h = fence(np.asarray(hidden, np.float32).reshape(*tokens.shape, -1, d))
    wide = h.shape[-2]*d

    def norm(x, key):
        gain = weight(key).reshape(-1, d)
        if not folded_norms:
            gain = gain + np.float32(1.)
        x = x.reshape(h.shape)
        return fence((x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True)+np.float32(1e-6))) * gain)

    key = norm(project("key_proj"), "norm_key")
    value = project("value_proj")
    skip = _ple_gated_value(key, norm(h, "norm_query"), value, fence)
    rows = norm(skip, "norm_conv")
    if conv_mask is not None:
        mask = np.asarray(conv_mask)[..., None, None]
        skip, rows = skip*mask, rows*mask
    rows = rows.reshape(*tokens.shape, wide)
    if pending is not None:
        pending.append(rows)
    dilation = table.ngram_size
    taps = fence(weight("conv1d").reshape(wide, -1))
    past = (taps.shape[-1]-1)*dilation
    if conv_hist is None:
        conv_hist = np.zeros((*tokens.shape[:-1], past, wide), np.float32)
    history = np.concatenate((fence(conv_hist), rows), axis=-2)
    nodes = _ancestors(tokens.shape[-1], past, parents)
    conv = np.zeros_like(rows)
    for tap, at in enumerate(nodes[::-dilation]):
        conv += history[..., past+at, :] * taps[:, tap]
    conv = fence(conv)
    out = fence(skip.reshape(rows.shape) + fence(conv/(1+np.exp(-conv))))
    next_conv = history[..., past+nodes[past-1::-1, -1], :]
    return fence(h.reshape(hidden.shape)+out.reshape(hidden.shape)), next_conv, next_tokens, out.reshape(hidden.shape)
