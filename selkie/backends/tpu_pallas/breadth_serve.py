"""Native single-device HF decoder. Discovery must work without a JAX installation."""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from selkie.frontend.hf_coreir import _frequencies, _recipe


class _Q4(NamedTuple):
    codes: object
    scale: object
    bias: object


def _affine(weight, dtype):
    import jax.numpy as jnp

    groups = weight.astype(jnp.float32).reshape(*weight.shape[:-1], -1, 64)
    lo, hi = groups.min(-1), groups.max(-1)
    bias = lo.astype(dtype)
    scale = ((hi - lo) / 15).astype(dtype)
    if dtype == jnp.float16:
        scale = jnp.where((scale == 0) & (hi > lo), jnp.float16(2**-24), scale)
    step = jnp.where(scale == 0, 1., scale.astype(jnp.float32))
    codes = jnp.rint((groups - bias.astype(jnp.float32)[..., None]) / step[..., None])
    return jnp.clip(codes, 0, 15), scale, bias


def _quantize(weight):
    import jax.numpy as jnp

    # Only tiny, unaligned expert stacks need a partial final group.
    if weight.shape[-1] % 64:
        weight = jnp.pad(weight, [(0, 0)] * (weight.ndim - 1) + [(0, -weight.shape[-1] % 64)])
    codes, scale, bias = _affine(weight, jnp.bfloat16)
    if weight.ndim == 2:
        # Fit the stored affine parameters to all 64 samples. Retain the original
        # min/max grid if rounding the fitted grid to BF16 increases the error.
        x = weight.astype(jnp.float32).reshape(codes.shape)
        mean = x.mean(-1)
        center = codes.mean(-1)
        delta = codes - center[..., None]
        fit = (delta*x).sum(-1) / jnp.maximum((delta*delta).sum(-1), 1e-12)
        s = fit.astype(jnp.bfloat16)
        b = (mean - s*center).astype(jnp.bfloat16)
        q = jnp.clip(jnp.rint((x - b[..., None]) / jnp.where(s > 0, s, 1.)[..., None]), 0, 15)

        def error(c, a, offset):
            return jnp.square(x - (c.astype(jnp.bfloat16)*a[..., None] + offset[..., None])).sum(-1)

        better = (s > 0) & (error(q, s, b) < error(codes, scale, bias))
        codes = jnp.where(better[..., None], q, codes)
        scale, bias = jnp.where(better, s, scale), jnp.where(better, b, bias)
    return _Q4(codes.astype(jnp.uint4).reshape(weight.shape), scale, bias)


def _expand(q4_w):
    import jax.numpy as jnp

    codes, scale, bias = q4_w
    groups = codes.astype(jnp.bfloat16).reshape(*scale.shape, 64)
    return (groups * scale[..., None] + bias[..., None]).reshape(codes.shape)


def _q4_linear(x, q4_w):
    import jax.numpy as jnp

    return jnp.matmul(x.astype(jnp.bfloat16), _expand(q4_w).T, preferred_element_type=jnp.float32)


# Four DMA slots for D=2048, F=1408 exceed the legacy 16 MiB Mosaic default.
_VMEM = 32 << 20


def _fits_pallas(d, f):
    from .kernels.ragged_gmm_moe import _multitile_vmem_bytes

    scratch = _multitile_vmem_bytes(512, f, d, True, 4)
    return d % 512 == f % 128 == 0 and scratch + 2 * 128 * max(2*f, d) < _VMEM


def _panel_from_q4(codes, scale, bias):
    """Pack uint32 [E,N,G,64] nibbles and FP16 [E,N,G] scale/bias into a Pass 19 byte_pair panel."""
    import jax.numpy as jnp
    from .kernels.ragged_gmm_moe import pack_q4_split_pairs

    e, n, groups, _ = codes.shape
    k = groups * 64
    lanes = codes.astype(jnp.uint32).reshape(e, n, groups, 8, 8)
    shifts = jnp.arange(8, dtype=jnp.uint32)[:, None] * 4
    words = jnp.bitwise_or.reduce(lanes << shifts, axis=-2).reshape(e, n, k // 8)
    meta = scale.view(jnp.uint16).astype(jnp.uint32) | (bias.view(jnp.uint16).astype(jnp.uint32) << 16)
    meta = jnp.pad(meta, ((0, 0), (0, 0), (0, -meta.shape[-1] % 8)))
    panel = jnp.concatenate((words, meta), -1).swapaxes(1, 2)[:, None, None]
    return pack_q4_split_pairs(panel, k, "byte_pair")


def _expert_panel(weight):
    """Convert one [E,N,K] matrix to the Pass 19 coarse panel in device memory."""
    import jax.numpy as jnp

    codes, scale, bias = _affine(weight, jnp.float16)
    return _panel_from_q4(codes, scale, bias)


def _join_panels(gate, up, down):
    import jax.numpy as jnp
    from .kernels.ragged_gmm_moe import PackedTpuMoeWeights

    e, f, d = gate.shape[0], gate.shape[-1], down.shape[-1]
    return PackedTpuMoeWeights("q4_g64", "v6e", f, 512, (e, 2*f, d), (e, d, f),
        gu_panels=jnp.concatenate((gate, up), -1), dn_panels=down,
        fused_multitile=True, coarse_panels=True, q4_layout="byte_pair", group_size=64,
        vmem_limit_bytes=_VMEM)


def _pack_moe_layer_pallas_jax(gate_bf16, up_bf16, down_bf16):
    """Jittable whole-layer version of the streaming panel packer."""
    e, f, d = gate_bf16.shape
    if up_bf16.shape != (e, f, d) or down_bf16.shape != (e, d, f) or not _fits_pallas(d, f):
        raise ValueError("Incompatible v6e expert dimensions")
    return _join_panels(*map(_expert_panel, (gate_bf16, up_bf16, down_bf16)))


def stream_weights(loaded, quant, pallas):
    import jax
    import jax.numpy as jnp

    p = loaded.hf_config.params
    q4 = quant == "q4_g64"
    fast = (q4 and pallas and p.get("moe_intermediate_size")
            and _fits_pallas(p["hidden_size"], p["moe_intermediate_size"]))
    quantize = jax.jit(_quantize)
    panel, join = jax.jit(_expert_panel), jax.jit(_join_panels)
    weights, pending = {}, {}

    def consume(key, array):
        if array.dtype == np.uint16:
            array = array.view(jnp.bfloat16)
        keep_f32 = array.ndim == 1 or key.endswith("mlp.gate.weight")
        value = jnp.asarray(array, jnp.float32 if keep_f32 else jnp.bfloat16)
        if key.endswith("self_attn.kv_b_proj.weight"):
            base = key.removesuffix("kv_b_proj.weight")
            high = value.reshape(p["num_attention_heads"], -1, p["kv_lora_rank"])
            uk, uv = jnp.split(high, [p["qk_nope_head_dim"]], axis=1)
            weights[base+"w_uk"], weights[base+"w_uv"] = jax.block_until_ready((uk, uv.swapaxes(1, 2)))
            return True
        if q4 and ".mlp.experts." in key:
            if fast:
                base, label = key.split(".experts.")
                parts = pending.setdefault(base, {})
                parts[label.split("_")[0]] = panel(value).block_until_ready()
                if len(parts) == 3:
                    weights[base+".packed"] = jax.block_until_ready(join(**pending.pop(base)))
                return True
            value = quantize(value)
        elif (q4 and not fast and value.ndim == 2 and key.endswith("_proj.weight")
              and value.shape[0] >= 64 and value.shape[1] % 64 == 0):
            value = quantize(value)
        # Fence each transfer/pack before reading the next binding. No queue of BF16 temporaries.
        weights[key] = jax.block_until_ready(value)
        return True

    loaded._bind(dtype=None, consume=consume)
    if pending:
        raise ValueError("Incomplete packed MoE layer")
    for alias, source in loaded.lowered.weights.aliases.items():
        weights[alias] = weights[source]
    return weights


def _rotary(x, positions, p, *, local=False, paired=False):
    import jax.numpy as jnp

    d = x.shape[-1] if paired else p.get("rope_dim", int(x.shape[-1]*p.get("partial_rotary_factor", 1.)))
    inv, gain = _frequencies(p, d, local=local)
    phase = positions[..., None, None] * jnp.asarray(inv, jnp.float32)
    cos, sin = gain*jnp.cos(phase), gain*jnp.sin(phase)
    prefix = x[..., :d]
    a, b = (prefix[..., ::2], prefix[..., 1::2]) if paired else jnp.split(prefix, 2, -1)
    return jnp.concatenate((a*cos - b*sin, a*sin + b*cos, x[..., d:]), -1)


def _write(cache, values, lengths):
    """Write one row-specific slot, or seed the ring from an entire right-padded prefix."""
    import jax.numpy as jnp

    b, t = values.shape[:2]
    cap = cache.shape[1]
    rows = jnp.arange(b)
    if t == 1:
        return cache.at[rows, (lengths-1) % cap].set(values[:, 0])
    slots = jnp.arange(min(t, cap))
    # Latest absolute index congruent to each slot. Avoid duplicate scatter indices.
    indices = slots + ((lengths[:, None]-1-slots) // cap) * cap
    selected = values[rows[:, None], jnp.maximum(indices, 0)]
    live = (indices >= 0).reshape(indices.shape + (1,) * (values.ndim-2))
    return cache.at[:, :len(slots)].set(jnp.where(live, selected, 0))


def _chunks(fn, arrays, width):
    """Map equal query tiles with a single compiled body, then handle a possible tail."""
    import jax
    import jax.numpy as jnp

    n = arrays[0].shape[0]
    if n <= width:
        return fn(0, *arrays)
    count, tail = divmod(n, width)
    tiles = tuple(a[:count*width].reshape(count, width, *a.shape[1:]) for a in arrays)
    out = jax.lax.map(lambda args: fn(*args), (jnp.arange(count)*width, *tiles))
    out = out.reshape(count*width, *out.shape[2:])
    if tail:
        out = jnp.concatenate((out, fn(count*width, *(a[-tail:] for a in arrays))))
    return out


def _gqa(x, w, project, norm, cache, positions, lengths, p, window):
    import jax.numpy as jnp
    from .kernels.gemma3_softcap_attn import gemma3_softcap_attention

    b, t, _ = x.shape
    d, h, kv = p["head_dim"], p["num_attention_heads"], p["num_key_value_heads"]

    def prepare(label, heads):
        a = project(x, w[f"self_attn.{label}_proj.weight"]).reshape(b, t, heads, d)
        if label == "v":
            return a
        key = f"self_attn.{label}_norm.weight"
        if key in w:
            a = norm(a, w[key])
        return _rotary(a, positions, p, local=bool(window))

    q = prepare("q", h)
    k, v = (prepare(label, kv).astype(cache[0].dtype) for label in "kv")
    updated = (_write(cache[0], k, lengths), _write(cache[1], v, lengths))
    if t == 1:
        k, v = updated
    scale = p.get("attention_multiplier", p.get("query_pre_attn_scalar", d)**-.5)

    def attend(start, query):
        pos = (jnp.minimum(lengths-1, k.shape[1]-1) if t == 1 else start+len(query)-1)
        out = gemma3_softcap_attention(query.transpose(1, 2, 0, 3), k.swapaxes(1, 2), v.swapaxes(1, 2),
            softcap=p.get("attn_logit_softcapping"), scale=scale, pos=pos,
            window_size=window if window and t > 1 else None)
        return out.transpose(2, 0, 1, 3)

    out = _chunks(attend, (q.swapaxes(0, 1),), 512)
    return project(out.swapaxes(0, 1).reshape(b, t, h*d), w["self_attn.o_proj.weight"]), updated


def _mla(x, w, project, norm, cache, positions, lengths, p):
    import jax
    import jax.numpy as jnp
    from .kernels.absorbed_mla import absorbed_mla_decode, _einsum_f32, quantize_mla_kv

    b, t, _ = x.shape
    h, rank = p["num_attention_heads"], p["kv_lora_rank"]
    nr, ro = p["qk_nope_head_dim"], p["qk_rope_head_dim"]
    if p["q_lora_rank"] is None:
        query = project(x, w["self_attn.q_proj.weight"])
    else:
        qa = norm(project(x, w["self_attn.q_a_proj.weight"]), w["self_attn.q_a_layernorm.weight"])
        query = project(qa, w["self_attn.q_b_proj.weight"])
    qn, qr = jnp.split(query.reshape(b, t, h, nr+ro), [nr], axis=-1)
    qr = _rotary(qr, positions, p, paired=True)
    low, kr = jnp.split(project(x, w["self_attn.kv_a_proj_with_mqa.weight"]), [rank], axis=-1)
    c = norm(low, w["self_attn.kv_a_layernorm.weight"])
    pe = _rotary(kr[:, :, None], positions, p, paired=True)[:, :, 0]
    if cache[0].dtype == jnp.bfloat16:
        c, pe, _, _ = quantize_mla_kv(c, pe, dtype="bf16")
    else:
        # A fixed unit scale for each normalized latent/RoPE bank avoids
        # deriving a scale from padding, future tokens or siblings.
        c, pe = (jnp.clip(a, -57344., 57344.).astype(jnp.float8_e5m2) for a in (c, pe))
    updated = (_write(cache[0], c, lengths), _write(cache[1], pe, lengths))
    uk, uv = w["self_attn.w_uk"], w["self_attn.w_uv"]
    r = p.get("rope_scaling") or {}
    scale = (1+.1*r.get("mscale_all_dim", 0.)*math.log(r.get("factor", 1.)))**2 / math.sqrt(nr+ro)
    if t == 1:
        out = absorbed_mla_decode(qn[:, 0], qr[:, 0], *updated, uk, uv, pos=lengths-1, scale=scale)
    else:
        bf = jnp.bfloat16
        c, pe = c.astype(bf), pe.astype(bf)

        def attend(start, nope, rope):
            qa = _einsum_f32("tbhn,hnc->tbhc", nope.astype(bf), uk).astype(bf)
            scores = _einsum_f32("tbhc,bsc->tbhs", (qa.astype(jnp.float32)*scale).astype(bf), c)
            scores += _einsum_f32("tbhr,bsr->tbhs", (rope*scale).astype(bf), pe)
            live = jnp.arange(t) <= (start + jnp.arange(len(nope)))[:, None]
            prob = jax.nn.softmax(jnp.where(live[:, None, None], scores, -1e9), -1)
            latent = _einsum_f32("tbhs,bsc->tbhc", prob.astype(bf), c)
            return _einsum_f32("tbhc,hcv->tbhv", latent.astype(bf), uv)

        out = _chunks(attend, (qn.swapaxes(0, 1), qr.swapaxes(0, 1)), 256).swapaxes(0, 1)
    return project(out.reshape(b, t, -1), w["self_attn.o_proj.weight"]), updated


def _route(logits, w, p, deepseek):
    import jax
    import jax.numpy as jnp

    k = p["num_experts_per_tok"]
    top = jax.lax.top_k
    if not deepseek:
        vals, ids = top(logits, k)
        if p.get("norm_topk_prob", True):
            return ids, jax.nn.softmax(vals)
        return ids, jnp.take_along_axis(jax.nn.softmax(logits), ids, -1)

    v2 = p["scoring_func"] == "softmax"
    prob = jax.nn.softmax(logits) if v2 else jax.nn.sigmoid(logits)
    method = p["topk_method"]
    scores = prob
    if method == "noaux_tc":
        scores = prob + w["mlp.gate.e_score_correction_bias"]
    if method != "greedy":
        groups = p["n_group"]
        grouped = scores.reshape(len(scores), groups, -1)
        best = top(grouped, 2)[0].sum(-1) if method == "noaux_tc" else grouped.max(-1)
        chosen = top(best, p["topk_group"])[1]
        active = (chosen[..., None] == jnp.arange(groups)).any(1)
        scores = jnp.where(active[..., None], grouped, -jnp.inf).reshape(scores.shape)
    ids = top(scores, k)[1]
    coef = jnp.take_along_axis(prob, ids, -1)
    normalize = (k > 1 and p.get("norm_topk_prob", False)) if v2 else p.get("norm_topk_prob", True)
    if normalize:
        coef /= coef.sum(-1, keepdims=True) + 1e-20
    if not (v2 and normalize):
        coef *= p["routed_scaling_factor"]
    return ids, coef


def _experts(x, ids, coef, w):
    import jax
    import jax.numpy as jnp

    if "mlp.packed" in w:
        from .kernels.ragged_gmm_moe import ragged_gmm_moe
        from .q4_decode import recommended_dense_q4_mode, recommended_moe_workers

        def run(start, y, selected, probs):
            return ragged_gmm_moe(y, w["mlp.packed"], selected, probs, compact_routes=True,
                q4_decode=recommended_dense_q4_mode(len(y), layout="byte_pair"), two_stage_moe=True,
                dma_slots=4, moe_workers=recommended_moe_workers(len(y), arch="v6e"))

        return _chunks(run, (x, ids, coef), 64)

    def run(start, y, selected, probs):
        def dot(label, a):
            bank = w[f"mlp.experts.{label}_proj.weight"]
            if isinstance(bank, _Q4):
                weight = _expand(_Q4(*(part[selected] for part in bank)))[..., :a.shape[-1]]
            else:
                weight = bank[selected]
            return jnp.einsum("tki,tkoi->tko", a, weight, preferred_element_type=jnp.float32)

        gate = jax.nn.silu(dot("gate", y[:, None]))
        values = dot("down", gate * dot("up", y[:, None]))
        return (values * probs[..., None]).sum(1)

    # Bound gathered weights in BF16 reference mode even at long prefill lengths.
    gate = w["mlp.experts.gate_proj.weight"]
    f = (gate.codes if isinstance(gate, _Q4) else gate).shape[1]
    width = max(1, min(64, (8 << 20) // (x.shape[-1] * f * ids.shape[-1])))
    return _chunks(run, (x, ids, coef), width)


def _ff(x, w, project, p, deepseek):
    import jax
    import jax.numpy as jnp

    def dense(base):
        gate = project(x, w[base+"gate_proj.weight"])
        act = p.get("hidden_activation", p.get("hidden_act"))
        if act in ("gelu_pytorch_tanh", "gelu", "geglu"):
            gate = jax.nn.gelu(gate, approximate=act == "gelu_pytorch_tanh")
        else:
            gate = jax.nn.silu(gate)
        return project(gate * project(x, w[base+"up_proj.weight"]), w[base+"down_proj.weight"])

    if "mlp.gate.weight" not in w:
        return dense("mlp."), None
    flat = x.reshape(-1, x.shape[-1])
    gate_w = w["mlp.gate.weight"]
    logits = jax.lax.dot_general(
        flat.astype(jnp.float32),
        gate_w.astype(jnp.float32),
        (((1,), (1,)), ((), ())),
        precision=jax.lax.Precision.HIGHEST,
    )
    ids, coef = _route(logits, w, p, deepseek)
    out = _experts(flat, ids, coef, w).reshape(x.shape)
    if deepseek and p["n_shared_experts"]:
        out += dense("mlp.shared_experts.")
    return out, ids


def _ssd(x, w, project, norm, cache, lengths, p, *, norm_before_gate=None):
    import jax
    import jax.numpy as jnp
    from .kernels.mamba2_ssd import mamba2_ssd_decode, mamba2_ssd_prefill

    b, t, _ = x.shape
    h, d, n, g = p["num_heads"], p["head_dim"], p["state_size"], p["n_groups"]
    size, taps = h*d, p["conv_kernel"]
    z, raw, a = jnp.split(project(x, w["mixer.in_proj.weight"]), [size, 2*size+2*g*n], -1)
    history, state = cache
    buf = jnp.concatenate((history, raw), 1)
    kernel = w["mixer.conv1d.weight"][:, 0].astype(jnp.float32)
    conv = sum(buf[:, i:i+t] * kernel[:, i] for i in range(taps))
    conv = jax.nn.silu(conv + w.get("mixer.conv1d.bias", 0.))
    y, left, right = jnp.split(conv, [size, size+g*n], -1)
    y = y.reshape(b, t, h, d)
    left, right = left.reshape(b, t, g, n), right.reshape(b, t, g, n)
    dt = jnp.clip(jax.nn.softplus(a + w["mixer.dt_bias"]), *map(float, p["time_step_limit"]))
    log_a = -jnp.exp(w["mixer.A_log"]) * dt
    disc = y * dt[..., None]
    if t == 1:
        history = buf[:, 1:]
        out, state = mamba2_ssd_decode(state, disc, left, right, log_a)
    else:
        history = buf[jnp.arange(b)[:, None], lengths[:, None] + jnp.arange(taps-1)]
        live = jnp.arange(t) < lengths[:, None]
        disc, left, right = (jnp.where(live[..., None, None], v, 0.) for v in (disc, left, right))
        out, state = mamba2_ssd_prefill(disc, left, right, jnp.where(live[..., None], log_a, 0.),
                                       initial_state=state, chunk_size=128, bf16_mxu=True)
    out = (out + y*w["mixer.D"][:, None]).reshape(b, t, g, size//g)
    gate = jax.nn.silu(z).reshape(out.shape)
    gain = w["mixer.norm.weight"].reshape(g, -1)
    nbg = p["norm_before_gate"] if norm_before_gate is None else bool(norm_before_gate)
    out = norm(out, gain)*gate if nbg else norm(out*gate, gain)
    return project(out.reshape(b, t, size), w["mixer.out_proj.weight"]), (history, state)


def state_layout(config, batch, capacity, kv_dtype, state_dtype):
    """One independently donated pair per layer, so local and global sizes can differ."""
    import jax.numpy as jnp

    p = config.params
    dtype = jnp.bfloat16 if kv_dtype == "bf16" else jnp.float8_e5m2
    for i in range(p["num_hidden_layers"]):
        if config.model_type == "mamba2":
            h, d, n = p["num_heads"], p["head_dim"], p["state_size"]
            yield (((batch, p["conv_kernel"]-1, h*d+2*p["n_groups"]*n), jnp.float32),
                   ((batch, h, d, n), jnp.bfloat16 if state_dtype == "bf16" else jnp.float32))
        elif config.model_type == "deepseek_v3":
            yield (((batch, capacity, p["kv_lora_rank"]), dtype),
                   ((batch, capacity, p["qk_rope_head_dim"]), dtype))
        else:
            cap = min(capacity, _recipe(config, i)[1] or capacity)
            yield (((batch, cap, p["num_key_value_heads"], p["head_dim"]), dtype),) * 2


def make_step(config, vocab, schedules, *, mamba2_norm_before_gate=None):
    import jax
    import jax.numpy as jnp
    from .q4_decode import rms_norm

    projections = {}
    if schedules:
        from .dma_dense import build_dma_dense
        for shape, s in schedules.items():
            projections[shape] = build_dma_dense(tile_m=s.tile_m, tile_n=s.tile_n, tile_k=s.tile_k,
                buffers=s.buffers, dma_slots=s.dma_slots, vmem_limit_bytes=s.vmem_limit_bytes,
                fp32_activations=True)

    p = config.params
    gemma = config.model_type == "gemma3_text"
    deepseek = config.model_type == "deepseek_v3"

    def project(x, weight):
        if isinstance(weight, _Q4):
            return _q4_linear(x, weight)
        if weight.shape in projections and math.prod(x.shape[:-1]) == 1:
            out = projections[weight.shape](x.reshape(1, -1), weight)
            return out.reshape(*x.shape[:-1], -1)
        lhs = x.astype(jnp.bfloat16) if weight.dtype == jnp.bfloat16 else x
        return jnp.matmul(lhs, weight.T, preferred_element_type=jnp.float32)

    def norm(x, weight):
        return rms_norm(x, weight+1. if gemma else weight, p["rms_norm_eps"])

    def step(weights, tokens, lengths, state):
        b, t = tokens.shape
        positions = (lengths[:, None]-1 if t == 1 else jnp.arange(t)[None, :])
        x = weights["embed_tokens.weight"][tokens].astype(jnp.float32)
        if gemma:
            x *= p.get("embedding_multiplier", math.sqrt(p["hidden_size"]))
        updated, routes = [], []
        for i, cache in enumerate(state):
            prefix = f"layers.{i}."
            w = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
            if config.model_type == "mamba2":
                y, pair = _ssd(norm(x, w["norm.weight"]), w, project, norm, cache, lengths, p,
                               norm_before_gate=mamba2_norm_before_gate)
                x += y
            else:
                y = norm(x, w["input_layernorm.weight"])
                args = (y, w, project, norm, cache, positions, lengths, p)
                a, pair = _mla(*args) if deepseek else _gqa(*args, _recipe(config, i)[1])
                if gemma:
                    a = norm(a, w["post_attention_layernorm.weight"])
                x += a * p.get("residual_multiplier", 1.)
                gain = w["pre_feedforward_layernorm.weight" if gemma else "post_attention_layernorm.weight"]
                y, ids = _ff(norm(x, gain), w, project, p, deepseek)
                if ids is not None and t == 1:
                    routes.append(ids)
                if gemma:
                    y = norm(y, w["post_feedforward_layernorm.weight"])
                x += y * p.get("residual_multiplier", 1.)
            updated.append(pair)
        last = x[:, 0] if t == 1 else x[jnp.arange(b), lengths-1]
        logits = project(norm(last, weights["norm.weight"]), weights["lm_head.weight"])[:, :vocab]
        if cap := p.get("final_logit_softcapping"):
            logits = cap * jnp.tanh(logits / cap)
        logits *= p.get("logit_scale", 1.)/p.get("logits_scaling", 1.)
        return logits, tuple(updated), tuple(routes)

    return jax.jit(step, donate_argnums=(3,), keep_unused=True)


def active_bytes(weights, routes, state, pos, recurrent):
    """Logical traffic estimate. Count each routed expert once and exclude padding."""
    import jax
    import jax.numpy as jnp

    def size(tree):
        return sum((a.size+1)//2 if a.dtype == jnp.uint4 else a.nbytes for a in jax.tree.leaves(tree))

    batch = state[0][0].shape[0]
    total = batch * weights["embed_tokens.weight"].shape[1] * 2
    expert_bytes = {}
    for key, value in weights.items():
        if key == "embed_tokens.weight":
            continue
        if ".mlp.experts." in key or key.endswith("mlp.packed"):
            layer = int(key.split(".")[1])
            n = weights[f"layers.{layer}.mlp.gate.weight"].shape[0]
            expert_bytes[layer] = expert_bytes.get(layer, 0) + size(value)//n
        else:
            total += size(value)
    for layer, ids in zip(sorted(expert_bytes), routes, strict=True):
        total += expert_bytes[layer] * np.unique(np.asarray(ids)).size
    for pair in state:
        for a in pair:
            total += 2*a.nbytes if recurrent else min(pos, a.shape[1]) * (a.nbytes//a.shape[1])
    return int(total)
