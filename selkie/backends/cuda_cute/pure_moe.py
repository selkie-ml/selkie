"""Symmetric G128 Qwen3MoE loading, GPU routing and graph-safe expert projections.

Experts have a single layout for every batch size. Each [expert, N/8, K/128]
tile holds 32 uint4 lanes. Lane 4*r+p owns row r and adjacent pair p of
each group of eight K values. Scales are [expert, N/4, K/128, 4] FP16.
"""
from __future__ import annotations

from contextlib import ExitStack
import ctypes as ct
from dataclasses import replace
import math
import mmap

import numpy as np

from selkie.lower.batch_regime_solver import BatchRegimeSolver, RegimePlan, RegimeQuery
from . import pure_decode, tcgen05_w4a16
from .pure_wave48 import cuda_backend_caps


def config_options(config, quant):
    e, top, f = (config.get(key) for key in ("num_experts", "num_experts_per_tok", "moe_intermediate_size"))
    norm = config.get("norm_topk_prob")
    if (any(type(n) is not int or n <= 0 for n in (e, top, f)) or not top <= e <= 256
            or type(norm) is not bool or config.get("mlp_only_layers", []) != []
            or config.get("decoder_sparse_step", 1) != 1 or config.get("num_shared_experts", 0) != 0
            or config.get("mlp_bias") or config.get("shared_expert_intermediate_size")):
        raise ValueError("expected all-sparse Qwen3MoE with 1..256 experts, valid top-k and no shared experts")
    if not isinstance(quant, dict):
        raise ValueError("Qwen3MoE requires symmetric INT4 weights")
    method = quant.get("quant_method")
    if method == "gptq":
        if (quant.get("bits") != 4 or quant.get("group_size") != 128 or quant.get("sym") is not True
                or quant.get("desc_act") is not False):
            raise ValueError("expected symmetric 4-bit GPTQ G128 with desc_act=false")
        fmt = "gptq"
    elif method in ("compressed-tensors", "compressed_tensors"):
        groups = quant.get("config_groups", {"default": quant})
        if quant.get("format") != "pack-quantized" or not isinstance(groups, dict) or not groups:
            raise ValueError("expected pack-quantized compressed-tensors")
        for group in groups.values():
            weights = group.get("weights", group) if isinstance(group, dict) else None
            if (not isinstance(weights, dict) or weights.get("num_bits") != 4
                    or weights.get("group_size") != 128 or weights.get("symmetric") is not True
                    or weights.get("type", "int") != "int"):
                raise ValueError("expected symmetric 4-bit compressed-tensors G128")
        # The exact shard keys also enforce unquantized routers and lm_head,
        # independent of whether the exporter lists names or regexes in ignore.
        fmt = "compressed_tensors"
    else:
        raise ValueError("expected compressed-tensors or GPTQ Qwen3MoE")
    return dict(moe_experts=e, moe_top_k=top, moe_ffn=f, norm_topk_prob=norm, quant_format=fmt)


def resolve_quant(fmt, requested):
    if requested in ("auto", fmt) or (requested == "awq" and fmt == "compressed_tensors"):
        return fmt
    raise ValueError(f"{fmt} checkpoint requires --quant auto or {fmt}")


def add_experts(shapes, prefix, width, options):
    e, f = options["moe_experts"], options["moe_ffn"]
    shapes[prefix+"mlp.gate.weight"] = (e, width)
    for i in range(e):
        expert = prefix+f"mlp.experts.{i}."
        for proj, dims in (("gate", (f, width)), ("up", (f, width)), ("down", (width, f))):
            shapes[expert+proj+"_proj.weight"] = dims


def quantize_shapes(shapes, fmt):
    for key in list(shapes):
        if not key.endswith("_proj.weight"):
            continue
        n, k = shapes.pop(key)
        if k % 128 or n % 8:
            raise ValueError(f"incompatible INT4 dimensions for {key}")
        prefix = key.removesuffix("weight")
        if fmt == "gptq":
            shapes[prefix+"qweight"] = (k//8, n)
            shapes[prefix+"qzeros"] = (k//128, n//8)
            shapes[prefix+"scales"] = (k//128, n)
            shapes[prefix+"g_idx"] = (k,)
        else:
            shapes[prefix+"weight_packed"] = (n, k//8)
            shapes[prefix+"weight_scale"] = (n, k//128)
            shapes[prefix+"weight_shape"] = (2,)


def _fp16(a):
    if a.dtype == np.uint16:
        a = (a.astype(np.uint32) << 16).view(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        y = a.astype(np.float16, copy=False)
    if not np.isfinite(y).all():
        raise ValueError("nonfinite or overflowing FP16 conversion")
    return y


def _linear(tensors, prefix, n, k, fmt):
    """Validate metadata before discarding it. Leave packed words in file order."""
    if fmt == "gptq":
        if not np.array_equal(tensors[prefix+"g_idx"], np.arange(k, dtype=np.int32)//128):
            raise ValueError(f"nonsequential g_idx for {prefix}")
        if not (tensors[prefix+"qzeros"] == 0x77777777).all():
            raise ValueError(f"expected GPTQ zero point 8 (qzeros=0x77777777) for {prefix}")
        return tensors[prefix+"qweight"], _fp16(tensors[prefix+"scales"]).T
    if not np.array_equal(tensors[prefix+"weight_shape"], (n, k)):
        raise ValueError(f"wrong weight_shape for {prefix}")
    return tensors[prefix+"weight_packed"], _fp16(tensors[prefix+"weight_scale"])


def _attention(cfg):
    q, kv, d = cfg.heads*cfg.head_dim, cfg.kv_heads*cfg.head_dim, cfg.width
    return (("q", q, d), ("k", kv, d), ("v", kv, d), ("o", d, q))


def _upload_vocab(driver, matrix, pad, raw):
    """Stream a vocabulary matrix through the reusable pinned allocation."""
    rows, width = matrix.shape
    dst = driver.alloc((rows+pad)*width*2, driver.stack)
    chunk = len(raw)//(2*width)
    buf = np.ndarray((chunk, width), np.float16, raw)
    for start in range(0, rows+pad, chunk):
        count = min(chunk, rows+pad-start)
        valid = max(0, min(rows-start, count))
        for j in range(0, valid, 128):
            end = min(valid, j+128)
            buf[j:end] = _fp16(matrix[start+j:start+end])
        buf[valid:count] = 0
        driver.write(dst+start*width*2, buf.ctypes.data, count*width*2)
        driver.sync()
    return dst


def load_weights(driver, cfg, shards, pad):
    """Map all shards so any projection can span files. One transfer per packed
    projection and one per scale panel, with one fence per pinned slot reuse.
    """
    weights = {}
    d, f, e = cfg.width, cfg.moe_ffn, cfg.moe_experts
    fmt = cfg.quant_format
    with ExitStack() as stack:
        tensors = {}
        for path, entries in shards.items():
            file = stack.enter_context(path.open("rb"))
            data = stack.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
            for key, dtype, offset in entries:
                tensors[key] = np.ndarray(cfg.shapes[key], dtype=dtype, buffer=data, offset=offset)

        # 96 MiB of reusable device staging for the 128-expert checkpoint.
        chunk = min(e, max(1, (96 << 20)//(d*f//2)))
        size = max(chunk*d*f//2, max(n*k//2 for _, n, k in _attention(cfg)))
        stage = driver.alloc(size, stack)
        host = driver.pinned(size+size//32, stack)
        raw = (ct.c_byte*(size+size//32)).from_address(host)

        for key, a in tensors.items():
            if not key.endswith((".weight", ".bias")):
                continue
            if key in ("model.embed_tokens.weight", "lm_head.weight"):
                head = key == "lm_head.weight" or "lm_head.weight" not in tensors
                weights[key] = _upload_vocab(driver, a, pad if head else 0, raw)
            else:
                weights[key] = driver.upload(_fp16(a))

        def pack(dst, prefixes, n, k, experts):
            count = len(prefixes)
            words, scales = n*k//8, n*k//128
            w = weights[dst+"qweight"] = driver.alloc(count*words*4, driver.stack)
            s = weights[dst+"scales"] = driver.alloc(count*scales*2, driver.stack)
            if not experts:
                # Pass 4 masks the low nibble of each byte.
                weights[dst+"qzeros"] = driver.upload(np.full(scales//4, 0x88888888, np.uint32))
            for start in range(0, count, chunk):
                batch = prefixes[start:start+chunk]
                codes = np.ndarray((len(batch), words), np.int32, raw)
                panels = np.ndarray((len(batch), n//4, k//128, 4), np.float16, raw, size)
                for j, prefix in enumerate(batch):
                    packed, scale = _linear(tensors, prefix, n, k, fmt)
                    codes[j] = packed.ravel()
                    panels[j] = scale.reshape(n//4, 4, k//128).transpose(0, 2, 1)
                driver.write(stage, host, codes.nbytes)
                driver.write(s+start*scales*2, host+size, panels.nbytes)
                lanes = codes.size//4 if experts else codes.size
                driver.launch("moe_repack_mma" if experts else "moe_repack_pair",
                              (lanes+255)//256, 256, (stage, w+start*words*4),
                              (n, k, len(batch), int(fmt == "gptq")))
                driver.sync()

        for i in range(cfg.layers):
            prefix = f"model.layers.{i}."
            for proj, n, k in _attention(cfg):
                key = prefix+f"self_attn.{proj}_proj."
                pack(key, [key], n, k, False)
            for proj, n, k in (("gate", f, d), ("up", f, d), ("down", d, f)):
                base = prefix+"mlp.experts."
                pack(base+proj+".", [base+f"{j}.{proj}_proj." for j in range(e)], n, k, True)
    return weights


def numpy_pack(words, *, gptq=False, pair=False):
    """CPU oracle for one sequential INT4 matrix, in logical [N,K] order."""
    w = words.T if gptq else words
    n, cols = w.shape
    digits = (w.view(np.uint32)[..., None] >> (4*np.arange(8, dtype=np.uint32))) & 15
    if pair:
        a = digits.reshape(n, cols, 4, 2).transpose(0, 1, 3, 2).reshape(n, cols, 8)
        shape = (n//4, cols, 4)
        a = a.reshape(n//4, 4, cols, 8).transpose(0, 2, 1, 3)
    else:
        shape = (n//8, cols//16, 32, 4)
        a = digits.reshape(n//8, 8, cols//16, 4, 4, 4, 2).transpose(0, 2, 1, 5, 3, 6, 4)
    return np.bitwise_or.reduce(a.reshape(*shape, 8) << (4*np.arange(8, dtype=np.uint32)), axis=-1)


def numpy_dequant(mma, scales):
    """Decode DIRECT_MMA lanes to an FP32 [N,K] matrix."""
    n, groups = scales.shape
    digits = (mma[..., None] >> (4*np.arange(8, dtype=np.uint32))) & 15
    a = digits.reshape(n//8, groups, 8, 4, 4, 2, 4).transpose(0, 2, 1, 4, 6, 3, 5)
    return ((a.reshape(n, groups, 128).astype(np.float32)-8)*scales[..., None]).reshape(n, -1)


def numpy_router(x, router, top, normalize=True):
    logits = x.astype(np.float32) @ router.astype(np.float32).T
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    ids = np.argsort(-prob, axis=1, kind="stable")[:, :top]
    weights = np.take_along_axis(prob, ids, axis=1)
    if normalize:
        weights /= weights.sum(axis=1, keepdims=True)
    return ids, weights


def numpy_moe_reference(x, router, gate, up, down, top, normalize=True):
    """Dense FP32 oracle, excluding the residual. Expert matrices are [E,N,K]."""
    x = x.astype(np.float32)
    ids, weights = numpy_router(x, router, top, normalize)
    result = np.zeros_like(x)
    for b, row in enumerate(x):
        for expert, weight in zip(ids[b], weights[b]):
            g = gate[expert] @ row
            inter = (g/(1+np.exp(-g))) * (up[expert] @ row)
            result[b] += weight * (down[expert] @ inter)
    return result


def max_tiles(pairs, experts):
    return min(pairs, experts+pairs//16)


def numpy_schedule(ids, experts):
    order = np.argsort(ids.ravel(), kind="stable")
    offsets = np.r_[0, np.bincount(ids.ravel(), minlength=experts).cumsum()]
    tiles = [(e, start, min(16, end-start)) for e, end in enumerate(offsets[1:])
             for start in range(offsets[e], end, 16)]
    return order, tiles


def byte_counts(c, vocab, *, batch=1, positions=None, expert_counts=None):
    """Model step traffic. The two-argument API retains its matrix-only receipt."""
    d = c.width
    attn = sum(n*k for _, n, k in _attention(c))
    # Attention includes one byte of zero metadata per output/group. Experts
    # use implicit zeros and only need an FP16 scale per 128 coefficients.
    common = attn//2 + 3*attn//128 + 2*d*c.moe_experts
    expert = 3*d*c.moe_ffn
    expert = expert//2 + 2*expert//128
    head = 2*d*vocab
    dense = sum(2*math.prod(shape) for name, shape in c.shapes.items()
                if name.endswith((".weight", ".bias")) and not name.endswith("mlp.gate.weight"))
    total = c.layers*(common + c.moe_experts*expert) + dense
    e, k = c.moe_experts, c.moe_top_k
    info = dict(is_moe=True, num_experts=e, num_experts_per_tok=k,
                router_readbacks=0, total_weight_bytes=total)
    if batch == 1 and positions is None and expert_counts is None:
        return dict(info, active_bytes_per_step=c.layers*(common+k*expert)+head)
    if positions is None:
        positions = (0,)*batch
    if batch < 1 or len(positions) != batch or any(
            not isinstance(p, (int, np.integer)) or p < 0 for p in positions):
        raise ValueError("expected one nonnegative position per sequence")
    expected = float(e) if k == e else -e*math.expm1(batch*math.log1p(-k/e))
    if expert_counts is None:
        mode, active = "expected_unique", c.layers*expected
    else:
        if len(expert_counts) != c.layers or any(
                not isinstance(u, (int, np.integer)) or not k <= u <= min(e, batch*k) for u in expert_counts):
            raise ValueError("expected one feasible unique expert count per layer")
        mode, active = "exact_traced", sum(map(int, expert_counts))
    shared = c.layers*common
    routed = expert*active
    kv = 4*c.layers*c.kv_heads*c.head_dim*sum(int(p)+1 for p in positions)
    step = shared+routed+head+kv
    return dict(info, routing_mode=mode, expected_active_experts=expected,
                common_bytes=shared, expert_bytes=routed, lm_head_bytes=head, kv_bytes=kv,
                total_bytes=step, active_bytes_per_step=step)


def attention_splits(batch, kv_heads, capacity):
    """Bound work per CTA for small batches and avoid partials at high occupancy."""
    return max(1, min(16, (capacity+63)//64, 128//(batch*kv_heads)))


def _tc_gqa_plan(ep, batch):
    from . import pure_decode
    driver = getattr(ep, "driver", None)
    if driver is None:
        return None
    kernel_profile = getattr(ep, "kernel_profile", "p4")
    if kernel_profile == "p3":
        return None
    c = ep.cfg
    if c.head_dim != 128 or c.heads % c.kv_heads:
        return None
    g = c.heads // c.kv_heads
    if not (1 <= g <= 16) or getattr(driver, "compute_major", 0) < 8:
        return None
    fns = getattr(driver, "functions", {})
    if "merge_log2_fast" not in fns:
        return None
    sm_count = getattr(driver, "sm_count", 0)
    if not sm_count:
        return None
    max_blk_smem = getattr(driver, "max_smem_per_block_optin",
                           getattr(driver, "max_smem_per_block", pure_decode.TC_GQA_STATIC_SMEM_LIMIT))
    max_sm_smem = getattr(driver, "max_smem_per_sm", max(max_blk_smem, pure_decode.TC_GQA_STATIC_SMEM_LIMIT))
    regs_per_sm = getattr(driver, "regs_per_sm", 65536)
    max_warps_per_sm = getattr(driver, "max_threads_per_sm", 1024) // 32
    g_rows = pure_decode.tc_gqa_g_tier(g)
    live_bps = {}
    kattr = getattr(driver, "kernel_attributes", None)
    can_grid = hasattr(driver, "launch_grid")
    for w in pure_decode.TC_GQA_WARPS:
        nm = pure_decode.tc_gqa_kernel_name(w, g_rows)
        if nm not in fns:
            continue
        smem = pure_decode.tc_gqa_smem_bytes(w)
        dyn = smem if smem > pure_decode.TC_GQA_STATIC_SMEM_LIMIT else 0
        if dyn > 0 and not can_grid:
            live_bps[w] = 0
            continue
        if kattr is not None:
            info = kattr(nm, w * 32, dyn)
            bps = info.get("active_blocks_per_sm")
            if isinstance(bps, int):
                live_bps[w] = bps
    hbm_gbs = None
    tel = getattr(driver, "device_telemetry", None)
    if tel is not None:
        try:
            hbm_gbs = tel().get("theoretical_dram_gbs")
        except Exception:
            hbm_gbs = None
    plan = pure_decode.select_tc_gqa_plan(
        compute_major=getattr(driver, "compute_major", 0),
        sm_count=sm_count,
        max_smem_per_block=max_blk_smem,
        max_smem_per_sm=max_sm_smem,
        batch=batch,
        h_kv=c.kv_heads,
        group_size=g,
        head_dim=c.head_dim,
        seq_len=ep.capacity,
        regs_per_sm=regs_per_sm,
        max_warps_per_sm=max_warps_per_sm,
        live_blk_per_sm=live_bps or None,
        hbm_gbs=hbm_gbs,
    )
    if plan is None or plan["kernel"] not in fns:
        return None
    return plan


def attention(ep, batch, keys, values, slot):
    b, c, launch = ep.buf, ep.cfg, ep.driver.launch
    h, kv = c.heads, c.kv_heads
    cached = getattr(ep, "moe_tc_gqa_plans", None)
    tc_plan = cached.get(batch) if isinstance(cached, dict) else _tc_gqa_plan(ep, batch)
    if tc_plan is not None:
        splits = tc_plan["splits"]
        ptrs = (b["q"], keys, values, slot, b["context"], b["parts"])
        dims = (h, kv, ep.capacity, splits)
        if tc_plan["dynamic_smem"] > 0:
            ep.driver.launch_grid(tc_plan["kernel"], (batch * kv * splits,), (tc_plan["threads"],),
                                  ptrs, dims, dynamic_smem=tc_plan["dynamic_smem"])
        else:
            launch(tc_plan["kernel"], batch * kv * splits, tc_plan["threads"], ptrs, dims)
        if splits > 1:
            launch("merge_log2_fast", batch * h, 16, (b["parts"], slot, b["context"]), (h, splits))
        return
    splits = attention_splits(batch, kv, ep.capacity)
    groups = (h//kv+7)//8
    launch("moe_attention_decode_gqa", batch*kv*groups*splits, 128,
           (b["q"], keys, values, slot, b["context"], b["parts"]), (h, kv, ep.capacity, splits))
    if splits > 1:
        launch("moe_attention_merge", batch*h, 32, (b["parts"], slot, b["context"]), (h, splits))


def solve_moe_regime(driver, cfg, rows: int) -> RegimePlan:
    query = RegimeQuery(op="moe_proj", batch=rows, n_dims=(cfg.moe_ffn, cfg.moe_ffn),
                        k=cfg.width, quant="awq_u4", num_experts=cfg.moe_experts, top_k=cfg.moe_top_k)
    caps = replace(cuda_backend_caps(driver), allow_hybrid_cut=False)
    return BatchRegimeSolver(caps).solve(query)


def workspace(ep, sizes, b4_mode="auto"):
    if b4_mode not in ("auto", "gemv", "mma"):
        raise ValueError("expected moe_b4_mode auto, gemv or mma")
    ep.moe_b4_mode = b4_mode
    c = ep.cfg
    ep.moe_regime_plan = solve_moe_regime(ep.driver, c, ep.batch_size)
    if ep.batch_size <= 1 or getattr(ep.driver, "compute_major", 8) < 8:
        ep.moe_regime_mode = "direct_indexed_simt"
    elif b4_mode == "auto":
        ep.moe_regime_mode = ep.moe_regime_plan.mode
    elif ep.batch_size == 4 and b4_mode == "gemv":
        ep.moe_regime_mode = "direct_indexed_simt"
    else:
        ep.moe_regime_mode = "grouped_mma"
    rows = max(ep.batch_size, min(ep.prompt_len, 64))
    pairs = rows*c.moe_top_k
    # Reuse the expansion buffer for FP32 reference intermediates. Reference
    # chunks never overlap attention or fast decode in the episode stream.
    sizes.pop("gate")
    sizes.pop("up")
    # Single-token prefill also calls the B=1 specialization in batch episodes.
    # Serial reference splits use [head, split, D+2] and reuse the same space.
    parts = 0 if ep.fast_path else ep.splits*(c.head_dim+2)
    ep.moe_tc_gqa_plans = {}
    if ep.fast_path:
        for batch in (1, ep.batch_size):
            splits = attention_splits(batch, c.kv_heads, ep.capacity)
            tc_plan = _tc_gqa_plan(ep, batch)
            ep.moe_tc_gqa_plans[batch] = tc_plan
            if tc_plan is not None:
                splits = max(splits, tc_plan["splits"])
            if splits > 1:
                parts = max(parts, batch*splits*132)
    sizes.update(parts=4*c.heads*parts, topk_ids=pairs*4, topk_weights=pairs*4,
                 sorted_pair=pairs*4, schedule=4+12*max_tiles(pairs, c.moe_experts))
    fast = 2*ep.batch_size*c.moe_top_k*(c.width+c.moe_ffn)
    ref = 4*min(64, ep.prompt_len)*c.moe_top_k*(c.width+c.moe_ffn)
    sizes["moe_scratch"] = max(sizes.pop("expanded"), fast, ref)
    tc = getattr(ep, "use_tcgen05", False)
    if tc or (ep.fast_path and ep.awq_mode == "mma" and ep.profile.direct_mma):
        # Never retain a second attention layout across episodes. On an L4
        # with 6 GiB of KV, stage one layer in the same scratch instead.
        layer = sum(sum(_attention_sizes(n, k, tc).values()) for _, n, k in _attention(c))
        free = ep.driver.memory()[0] if hasattr(ep.driver, "memory") else float("inf")
        if sum(sizes.values()) + layer*c.layers + (128 << 20) <= free:
            sizes["attention_tc" if tc else "attention_mma"] = layer*c.layers
        else:
            sizes["moe_scratch"] = max(sizes["moe_scratch"], layer)


def _attention_sizes(n, k, tc):
    return tcgen05_w4a16.tensor_sizes(n, k) if tc else {"w_mma": n*k//2}


def prepare_attention(ep):
    if ep.prompt_len > 1:
        ep.buf["expanded"] = ep.buf["moe_scratch"]
    tc = getattr(ep, "use_tcgen05", False)
    if not tc and not (ep.fast_path and ep.awq_mode == "mma" and ep.profile.direct_mma):
        return
    ep.weights = ep.weights.copy()
    cache = ep.buf.get("attention_tc" if tc else "attention_mma")
    repack = _repack_attention_tc if tc else _repack_attention
    ptr = cache
    for i in range(ep.cfg.layers):
        if not cache:
            ptr = ep.buf["moe_scratch"]
        for proj, n, k in _attention(ep.cfg):
            key = f"model.layers.{i}.self_attn.{proj}_proj."
            for suffix, size in _attention_sizes(n, k, tc).items():
                ep.weights[key+suffix] = ptr
                ptr += size
        if cache:
            repack(ep, i)
    if cache:
        ep.driver.sync()


def stage_attention(ep, i):
    if "attention_mma" not in ep.buf:
        _repack_attention(ep, i)


def stage_attention_tc(ep, i):
    if "attention_tc" not in ep.buf:
        _repack_attention_tc(ep, i)


def _repack_attention_tc(ep, i):
    for proj, n, k in _attention(ep.cfg):
        key = f"model.layers.{i}.self_attn.{proj}_proj."
        tcgen05_w4a16.repack(ep.driver, ep.weights, key, n, k)


def _repack_attention(ep, i):
    for proj, n, k in _attention(ep.cfg):
        key = f"model.layers.{i}.self_attn.{proj}_proj."
        ep.driver.launch("repack_pair_to_mma", (n*k//32+255)//256, 256,
                         (ep.weights[key+"qweight"], ep.weights[key+"w_mma"]), (n, k//128))


KERNELS = {
    "moe_repack_mma": 256, "moe_repack_pair": 256,
    "moe_attention_decode_gqa": 128, "moe_attention_merge": 32,
    "moe_router_logits": 128, "moe_router_topk": 32,
    "moe_build_schedule": 256,
    "moe_gate_up_swiglu_b1": 128, "moe_down_b1": 128,
    "moe_gate_up_swiglu_grouped_mma": 128, "moe_down_grouped_mma": 128,
    "moe_dequant_gemm": 128, "moe_combine_residual": 256,
}


def _layer(ep, prefix, rows, *, reference=False, start=0):
    c, w, b = ep.cfg, ep.weights, ep.buf
    d, f, e, top = c.width, c.moe_ffn, c.moe_experts, c.moe_top_k
    pairs = rows*top
    x = b["norm"]+start*d*2
    ids, probs, order, tiles = (b[key] for key in ("topk_ids", "topk_weights", "sorted_pair", "schedule"))
    inter = b["moe_scratch"]
    down = inter+pairs*f*(4 if reference else 2)

    def launch(name, blocks, pointers, dims):
        ep.driver.launch(name, blocks, KERNELS[name], pointers, dims)

    # Parallel warp-per-expert router avoids 1-SM stall at B=1/4/16.
    # Reuse inter scratch for router logits before gate/up overwrites it.
    launch("moe_router_logits", rows*((e+3)//4), (x, w[prefix+"gate.weight"], inter), (d, e))
    launch("moe_router_topk", rows, (inter, ids, probs), (e, top, int(c.norm_topk_prob)))
    if reference or rows <= 1 or ep.driver.compute_major < 8:
        grouped = False
    elif ep.moe_b4_mode == "auto":
        plan = ep.moe_regime_plan if rows == ep.batch_size else solve_moe_regime(ep.driver, c, rows)
        grouped = plan.mode != "direct_indexed_simt"
    else:
        grouped = not (rows == 4 and ep.moe_b4_mode == "gemv")
    if grouped:
        launch("moe_build_schedule", 1, (ids, order, tiles), (pairs, e))

    def matrix(proj):
        key = prefix+"experts."+proj+"."
        return w[key+"qweight"], w[key+"scales"]

    for gate, n, k, src, dst in ((True, f, d, x, inter), (False, d, f, inter, down)):
        weights = (*matrix("gate"), *matrix("up")) if gate else (*matrix("down"), None, None)
        args = (src, *weights, ids, probs, dst)
        dims = (n, k, top)
        op = "moe_gate_up_swiglu" if gate else "moe_down"
        if reference:
            launch("moe_dequant_gemm", pairs*(n//32), args, (*dims, int(gate)))
        elif grouped:
            launch(op+"_grouped_mma", max_tiles(pairs, e)*(n//32), (*args, order, tiles), dims)
        else:
            launch(op+"_b1", pairs*(n//32), args, dims)
    launch("moe_combine_residual", (rows*d+255)//256, (down, b["x"]+start*d*2),
           (d, top, rows*d, int(reference)))


def moe_reference_layer(ep, prefix, tokens):
    for start in range(0, tokens, 64):
        _layer(ep, prefix, min(64, tokens-start), reference=True, start=start)


def decode(ep, prefix, batch):
    _layer(ep, prefix, batch)


def source():
    return ("#include <cuda_fp16.h>\n#define IS_BF16 0\n" + pure_decode._LOAD + pure_decode._MMA_PTX
            + _REPACK + _ROUTING + _INDEXED + _GROUPED + _GQA)


_REPACK = r"""
__device__ __forceinline__ unsigned sequential(const unsigned* src, int n, int col,
                                               int N, int cols, int gptq) {
    return src[gptq ? col*N+n : n*cols+col];
}

extern "C" __global__ void moe_repack_pair(const unsigned* src, unsigned* dst,
                                           int N, int K, int count, int gptq) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, cols=K/8;
    if(i>=N*cols) return;
    int n=i/cols, col=i%cols;
    unsigned w=sequential(src,n,col,N,cols,gptq), out=0;
    #pragma unroll
    for(int t=0;t<8;++t) out|=((w>>(4*t))&15u)<<(4*((t>>1)+4*(t&1)));
    dst[(n/4*cols+col)*4+n%4]=out;
}

__device__ __forceinline__ unsigned pack_four(const unsigned* src, int n, int col,
                                              int N, int cols, int gptq, int pair) {
    unsigned out=0;
    #pragma unroll
    for(int j=0;j<4;++j) {
        unsigned v=sequential(src,n,col+j,N,cols,gptq)>>(8*pair);
        out|=((v&15u)<<(4*j))|(((v>>4)&15u)<<(16+4*j));
    }
    return out;
}

extern "C" __global__ void moe_repack_mma(const unsigned* src, uint4* dst,
                                          int N, int K, int count, int gptq) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, groups=K/128;
    if(i>=count*(N/8)*groups*32) return;
    int lane=i%32, tile=i/32/groups, col=(i/32%groups)*16;
    int n=tile*8%N+lane/4, pair=lane%4;
    src+=tile/(N/8)*N*(K/8);
    dst[i]=make_uint4(pack_four(src,n,col,N,K/8,gptq,pair),
                      pack_four(src,n,col+4,N,K/8,gptq,pair),
                      pack_four(src,n,col+8,N,K/8,gptq,pair),
                      pack_four(src,n,col+12,N,K/8,gptq,pair));
}
"""

_ROUTING = r"""
__device__ __forceinline__ float moe_sum(float v) {
    #pragma unroll
    for(int s=16;s;s>>=1) v+=__shfl_xor_sync(~0u,v,s);
    return v;
}

extern "C" __global__ void moe_router_logits(const uint4* __restrict__ x,
        const uint4* __restrict__ gate, float* __restrict__ logits, int D, int E) {
    int groups=(E+3)/4, b=blockIdx.x/groups, e=(blockIdx.x%groups)*4+threadIdx.x/32;
    int lane=threadIdx.x&31, cols=D/8;
    if(e>=E) return;
    x+=b*cols;
    gate+=size_t(e)*cols;
    float lo=0, hi=0;
    #pragma unroll 4
    for(int j=lane;j<cols;j+=32) {
        uint4 v=x[j], w=gate[j];
        #pragma unroll
        for(int i=0;i<4;++i) {
            float2 a=pair_float(v,i), g=pair_float(w,i);
            lo=fmaf(a.x,g.x,lo);
            hi=fmaf(a.y,g.y,hi);
        }
    }
    float dot=moe_sum(lo+hi);
    if(!lane) logits[b*E+e]=dot;
}

extern "C" __global__ void moe_router_topk(const float* __restrict__ logits,
        int* __restrict__ ids, float* __restrict__ weights, int E, int top, int normalize) {
    __shared__ float prob[256];
    __shared__ float chosen[256];
    int lane=threadIdx.x, b=blockIdx.x;
    logits+=b*E;
    ids+=b*top;
    weights+=b*top;
    float peak=-3.40282346e38f;
    for(int e=lane;e<E;e+=32) {
        float v=logits[e];
        prob[e]=v;
        peak=fmaxf(peak,v);
    }
    #pragma unroll
    for(int s=16;s;s>>=1) peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,s));
    float sum=0;
    for(int e=lane;e<E;e+=32) {
        float p;
#if __CUDA_ARCH__
        asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(p) : "f"((prob[e]-peak)*1.4426950408889634f));
#else
        p=expf(prob[e]-peak);
#endif
        prob[e]=p;
        sum+=p;
    }
    sum=moe_sum(sum);
    if(!(sum>0)) {
        for(int i=lane;i<top;i+=32) { ids[i]=i; weights[i]=sum; }
        return;
    }
    for(int e=lane;e<E;e+=32) prob[e]/=sum;
    float selected=0;
    for(int i=0;i<top;++i) {
        int best=E;
        float p=-1.f;
        for(int e=lane;e<E;e+=32) {
            float v=prob[e];
            if(v>p) { p=v; best=e; }
        }
        #pragma unroll
        for(int s=16;s;s>>=1) {
            float v=__shfl_xor_sync(~0u,p,s);
            int j=__shfl_xor_sync(~0u,best,s);
            if(v>p || (v==p && j<best)) { p=v; best=j; }
        }
        if(lane==best%32) prob[best]=-1.f;
        if(lane==i%32) { ids[i]=best; chosen[i]=p; }
        selected+=p;
    }
    for(int i=lane;i<top;i+=32) weights[i]=normalize ? chosen[i]/selected : chosen[i];
}

__device__ __forceinline__ int warp_scan(int x) {
    #pragma unroll
    for(int s=1;s<32;s*=2) {
        int v=__shfl_up_sync(~0u,x,s);
        if((threadIdx.x&31)>=s) x+=v;
    }
    return x;
}

// One histogram per contiguous stripe. A match mask gives the number of
// earlier lanes of the same expert, preserving token/slot order exactly.
__device__ __forceinline__ unsigned peers_of(int id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    unsigned peers=0;
    #pragma unroll
    for(int j=0;j<32;++j) if(__shfl_sync(~0u,id,j)==id) peers|=1u<<j;
    return peers;
#else
    return __match_any_sync(~0u,id);
#endif
}

extern "C" __global__ void moe_build_schedule(const int* ids, int* order, int* tiles, int pairs, int E) {
    __shared__ int hist[8][256], sums[8];
    int e=threadIdx.x, warp=e/32, lane=e%32, span=((pairs+255)/256)*32;
    int begin=warp*span, end=min(begin+span,pairs);
    for(int j=lane;j<E;j+=32) hist[warp][j]=0;
    __syncwarp();
    for(int j=begin;j<end;j+=32) {
        int id=j+lane<pairs ? ids[j+lane] : -1;
        unsigned peers=peers_of(id);
        if(id>=0 && lane==__ffs(peers)-1) hist[warp][id]+=__popc(peers);
        __syncwarp();
    }
    __syncthreads();
    int count=0;
    if(e<E) {
        #pragma unroll
        for(int i=0;i<8;++i) {
            int n=hist[i][e];
            hist[i][e]=count;
            count+=n;
        }
    }
    // Both prefix sums fit in 16 bits (at most 64*256 pairs).
    int value=count+(((count+15)/16)<<16), prefix=warp_scan(value);
    if(lane==31) sums[warp]=prefix;
    __syncthreads();
    if(!warp) {
        int total=warp_scan(lane<8 ? sums[lane] : 0);
        if(lane<8) sums[lane]=total;
        if(lane==7) tiles[0]=total>>16;
    }
    __syncthreads();
    prefix+=(warp ? sums[warp-1] : 0)-value;
    int offset=prefix&65535, first=prefix>>16;
    if(e<E) {
        #pragma unroll
        for(int i=0;i<8;++i) hist[i][e]+=offset;
    }
    for(int j=0;j<count;j+=16) {
        int t=1+3*(first+j/16);
        tiles[t]=e;
        tiles[t+1]=offset+j;
        tiles[t+2]=min(count-j,16);
    }
    __syncthreads();
    for(int j=begin;j<end;j+=32) {
        int id=j+lane<pairs ? ids[j+lane] : -1;
        unsigned peers=peers_of(id);
        int pos=id>=0 ? hist[warp][id] : 0;
        __syncwarp();
        if(id>=0) {
            order[pos+__popc(peers&((1u<<lane)-1))]=j+lane;
            if(lane==__ffs(peers)-1) hist[warp][id]=pos+__popc(peers);
        }
        __syncwarp();
    }
}
"""

_INDEXED = r"""
struct ExpertMatrix {
    const uint4* w;
    const __half* s;
    __device__ __forceinline__ uint4 load(int group, int lane) const {
        return stream_weight(w+group*32+lane);
    }
    // The two four-row panels covering the same eight-row weight tile
    // are separated by 'groups' uint2s. MMA scales follow D's columns.
    __device__ __forceinline__ float scale(int tile, int groups, int g, int row) const {
        return float(s[((2*tile+row/4)*groups+g)*4+row%4]);
    }
    __device__ __forceinline__ float2 scales(int tile, int groups, int g, int pair) const {
        int panel=(2*tile+pair/2)*groups+g;
        return __half22float2(((const __half2*)s)[2*panel+pair%2]);
    }
};

__device__ __forceinline__ __half2 digits(unsigned w) {
    return __hsub2(biased_digits(w),half_bits(0x64086408u));
}
__device__ __forceinline__ unsigned component(uint4 a, int c) {
    return c==0 ? a.x : c==1 ? a.y : c==2 ? a.z : a.w;
}
__device__ __forceinline__ float swiglu(float gate, float up) {
    return (gate/(1.f+expf(-gate)))*up;
}

#define EXPERT_ARGS const void* src, const uint4* w, const __half* s, const uint4* uw, \
    const __half* us, const int* ids, const float* probs, void* dst
#define EXPERT_INPUTS src,ExpertMatrix{w,s},ExpertMatrix{uw,us},ids,probs,dst

// Four adjacent lanes reduce a row. All 32 lanes fetch one contiguous
// DIRECT_MMA tile. Reference mode dequantizes before FP32 multiplication
// and retains both intermediate activations and weighted outputs in FP32.
template<bool GATE, bool REF, bool CACHE=false>
__device__ __forceinline__ void indexed(const void* src, ExpertMatrix a, ExpertMatrix u,
        const int* ids, const float* probs, void* dst, int N, int K, int top) {
    int lane=threadIdx.x%32, row=lane/4, pair=lane%4;
    int t=blockIdx.x*4+threadIdx.x/32, slot=t/(N/8), tile=t%(N/8);
    int groups=K/128, panel=ids[slot]*(N/8)+tile, base=panel*groups;
    int xrow=GATE ? slot/top : slot;
    const __half2* input=(const __half2*)src;
    if constexpr(!REF) input+=xrow*(K/2);
    if constexpr(CACHE) {
        // A CTA owns 32 rows of a single assignment. Cache its activation
        // vector once, then broadcast four adjacent pairs per warp from SMEM.
        // For down_proj (!GATE), hoist the exact 1/8 exponent shift here once
        // per vector so the inner half2 loop has zero extra instructions.
        __shared__ uint4 cache[256];
        int i=threadIdx.x;
        auto load_x=[&](int idx) {
            uint4 v=((const uint4*)input)[idx];
            if constexpr(!GATE) {
                __half2* h=(__half2*)&v;
                #pragma unroll
                for(int c=0;c<4;++c) h[c]=__hfma2(h[c],half_bits(0x30003000u),half_bits(0u));
            }
            return v;
        };
        if(i<K/8) cache[i]=load_x(i);
        if(i+128<K/8) cache[i+128]=load_x(i+128);
        __syncthreads();
        input=(const __half2*)cache;
    }
    float sum=0, up=0;
    uint4 wa=a.load(base,lane), wu={};
    if constexpr(GATE) wu=u.load(base,lane);
    for(int g=0;g<groups;++g) {
        uint4 next={}, next_u={};
        if(g+1<groups) {
            next=a.load(base+g+1,lane);
            if constexpr(GATE) next_u=u.load(base+g+1,lane);
        }
        float sa=a.scale(panel,groups,g,row), su=0;
        if constexpr(GATE) su=u.scale(panel,groups,g,row);
        // Four independent half2 chains; down_proj scales inputs by 1/8 (exact exponent
        // shift) so large finite SwiGLU activations (up to 8192) never overflow FP16.
        __half2 dot[4], other[4];
        if constexpr(!REF) {
            #pragma unroll
            for(int j=0;j<4;++j) { dot[j]=half_bits(0); other[j]=half_bits(0); }
        }
        #pragma unroll
        for(int j=0;j<16;++j) {
            int i=g*64+4*j+pair;
            unsigned v=component(wa,j/4)>>(4*(j%4));
            unsigned z=component(wu,j/4)>>(4*(j%4));
            if constexpr(REF) {
                i+=xrow*(K/2);
                float2 x;
                if constexpr(!GATE) x=((const float2*)src)[i];
                else x=__half22float2(input[i]);
                sum=fmaf(x.x,(float(v&15)-8)*sa,sum);
                sum=fmaf(x.y,(float((v>>16)&15)-8)*sa,sum);
                if constexpr(GATE) {
                    up=fmaf(x.x,(float(z&15)-8)*su,up);
                    up=fmaf(x.y,(float((z>>16)&15)-8)*su,up);
                }
            } else {
                __half2 x=input[i];
                if constexpr(!GATE && !CACHE) x=__hfma2(x,half_bits(0x30003000u),half_bits(0u));
                dot[j%4]=__hfma2(x,digits(v),dot[j%4]);
                if constexpr(GATE) other[j%4]=__hfma2(x,digits(z),other[j%4]);
            }
        }
        if constexpr(!REF) {
            float p=0, q=0;
            #pragma unroll
            for(int j=0;j<4;++j) {
                float2 v=__half22float2(dot[j]);
                p+=v.x+v.y;
                if constexpr(GATE) {
                    float2 z=__half22float2(other[j]);
                    q+=z.x+z.y;
                }
            }
            sum=fmaf(p,GATE ? sa : sa*8.f,sum);
            if constexpr(GATE) up=fmaf(q,su,up);
        }
        wa=next; wu=next_u;
    }
    #pragma unroll
    for(int step=2;step;step>>=1) {
        sum+=__shfl_xor_sync(~0u,sum,step);
        if constexpr(GATE) up+=__shfl_xor_sync(~0u,up,step);
    }
    if(!pair) {
        float result=GATE ? swiglu(sum,up) : sum*probs[slot];
        if constexpr(REF) ((float*)dst)[t*8+row]=result;
        else ((__half*)dst)[t*8+row]=__half(result);
    }
}

extern "C" __global__ void moe_dequant_gemm(EXPERT_ARGS, int N, int K, int top, int gate) {
    if(gate) indexed<true,true>(EXPERT_INPUTS,N,K,top);
    else indexed<false,true>(EXPERT_INPUTS,N,K,top);
}
extern "C" __global__ void moe_gate_up_swiglu_b1(EXPERT_ARGS, int N, int K, int top) {
    if(K<=2048) indexed<true,false,true>(EXPERT_INPUTS,N,K,top);
    else indexed<true,false>(EXPERT_INPUTS,N,K,top);
}
extern "C" __global__ void moe_down_b1(EXPERT_ARGS, int N, int K, int top) {
    if(K<=2048) indexed<false,false,true>(EXPERT_INPUTS,N,K,top);
    else indexed<false,false>(EXPERT_INPUTS,N,K,top);
}
extern "C" __global__ void moe_combine_residual(const void* down, __half* x, int D, int top,
                                                int count, int reference) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    int base=(i/D)*top*D+i%D;
    float sum=0;
    for(int slot=0;slot<top;++slot) {
        int j=base+slot*D;
        sum+=reference ? ((const float*)down)[j] : float(((const __half*)down)[j]);
    }
    x[i]=__half(float(x[i])+sum);
}
"""

_GROUPED = r"""
__device__ __forceinline__ unsigned digit_bits(unsigned w) {
    __half2 v=digits(w);
    return *reinterpret_cast<unsigned*>(&v);
}

__device__ __forceinline__ void group_dot(const unsigned* x, uint4 w, float2 scale,
                                           float (&sum)[4]) {
    float acc[4]={};
    #pragma unroll
    for(int step=0;step<8;++step) {
        unsigned v=component(w,step/2)>>((step&1)*8);
        const unsigned* p=x+step*8;
        mma_m16n8k16_f32_f16(acc,p[0],p[8*68],p[4],p[8*68+4],digit_bits(v),digit_bits(v>>4));
    }
    #pragma unroll
    for(int i=0;i<4;++i) sum[i]=fmaf(acc[i],i%2 ? scale.y : scale.x,sum[i]);
}

template<bool GATE>
__device__ __forceinline__ void stage_grouped_x(uint4* tile, const uint4* src, const int* order,
        int start, int len, int groups, int g, int top) {
    #pragma unroll
    for(int j=0;j<2;++j) {
        int m=threadIdx.x/16+8*j, k=threadIdx.x%16;
        bool valid=m<len;
        const uint4* ptr=src;
        if(valid) {
            int r=GATE ? order[start+m]/top : start+m;
            ptr=src+(r*groups+g)*16+k;
        }
#if __CUDA_ARCH__ >= 800
        unsigned dst=(unsigned)__cvta_generic_to_shared(tile+m*17+k);
        int bytes=valid ? 16 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(ptr), "r"(bytes) : "memory");
#else
        tile[m*17+k]=valid ? *ptr : uint4{};
#endif
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

// Four warps share a padded 16x128 activation tile. The first projection
// gathers token inputs. Down reads sorted rows and scatters back to slots.
template<bool GATE>
__device__ __forceinline__ void grouped(const void* src, ExpertMatrix a, ExpertMatrix u,
        const int* ids, const float* probs, void* dst, const int* order, const int* tiles,
        int N, int K, int top) {
    int tile=blockIdx.x/(N/32);
    if(tile>=tiles[0]) return;
    const int* desc=tiles+1+3*tile;
    int expert=desc[0], start=desc[1], len=desc[2];
    int lane=threadIdx.x%32, row=lane/4, pair=lane%4;
    int col=(blockIdx.x%(N/32))*4+threadIdx.x/32;
    int groups=K/128, panel=expert*(N/8)+col, base=panel*groups;
    __shared__ uint4 xs[2][16*17];
    float gate[4]={}, up[4]={};
    uint4 wa={}, wu={};
    if(groups>0) {
        wa=a.load(base,lane);
        if constexpr(GATE) wu=u.load(base,lane);
        stage_grouped_x<GATE>(xs[0],(const uint4*)src,order,start,len,groups,0,top);
    }
    #pragma unroll 1
    for(int g=0,buf=0;g<groups;++g,buf^=1) {
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        // Also retire all reads of the previous tile before reusing its buffer.
        __syncthreads();
        float2 sa=a.scales(panel,groups,g,pair), su={};
        if constexpr(GATE) su=u.scales(panel,groups,g,pair);
        uint4 next_wa={}, next_wu={};
        if(g+1<groups) {
            next_wa=a.load(base+g+1,lane);
            if constexpr(GATE) next_wu=u.load(base+g+1,lane);
            stage_grouped_x<GATE>(xs[buf^1],(const uint4*)src,order,start,len,groups,g+1,top);
        }
        const unsigned* x=(const unsigned*)xs[buf]+row*68+pair;
        group_dot(x,wa,sa,gate);
        if constexpr(GATE) group_dot(x,wu,su,up);
        wa=next_wa;
        wu=next_wu;
    }
    #pragma unroll
    for(int j=0;j<2;++j) {
        int m=row+8*j;
        if(m<len) {
            int r=GATE ? start+m : order[start+m];
            float p=GATE ? 1.f : probs[r];
            float lo=GATE ? swiglu(gate[2*j],up[2*j]) : gate[2*j]*p;
            float hi=GATE ? swiglu(gate[2*j+1],up[2*j+1]) : gate[2*j+1]*p;
            ((__half2*)dst)[r*(N/2)+col*4+pair]=__halves2half2(__half(lo),__half(hi));
        }
    }
}

extern "C" __global__ void moe_gate_up_swiglu_grouped_mma(EXPERT_ARGS, const int* order,
        const int* tiles, int N, int K, int top) {
    grouped<true>(EXPERT_INPUTS,order,tiles,N,K,top);
}
extern "C" __global__ void moe_down_grouped_mma(EXPERT_ARGS, const int* order,
        const int* tiles, int N, int K, int top) {
    grouped<false>(EXPERT_INPUTS,order,tiles,N,K,top);
}
"""


_GQA = r"""
// Queries in a KV group share a double-buffered tile of eight keys and
// values. All 128 threads participate, including an incomplete final group.
struct MoePart { float4 num[32]; float peak, mass, pad[2]; };

__device__ __forceinline__ float moe_exp2(float x) {
#if __CUDA_ARCH__
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ void fetch_kv(uint4* tile, const uint4* keys, const uint4* values,
                                         size_t base, int remaining) {
    int i=threadIdx.x;
    bool valid=i/16<remaining;
    size_t src=base+(valid ? i : 0);
#if __CUDA_ARCH__ >= 800
    unsigned dst=(unsigned)__cvta_generic_to_shared(tile+i);
    int bytes=valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(dst), "l"(keys+src), "r"(bytes) : "memory");
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(dst+2048), "l"(values+src), "r"(bytes) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
#else
    tile[i]=valid ? keys[src] : uint4{};
    tile[i+128]=valid ? values[src] : uint4{};
#endif
}

extern "C" __global__ void moe_attention_decode_gqa(const uint4* q, const uint4* keys,
        const uint4* values, const int* slot, uint4* out, MoePart* parts,
        int H, int KV, int cap, int splits) {
    __shared__ uint4 tiles[2][256];
    int ratio=H/KV, groups=(ratio+7)/8;
    int work=blockIdx.x/splits, split=blockIdx.x%splits;
    int kv=work/groups, b=kv/KV, col=work%groups*8+threadIdx.x/16;
    int head=kv*ratio+col, lane=threadIdx.x%16;
    int len=slot[2*b+1]+1, active=min(len,splits);
    if(split>=active) return;
    int span=len/active, extra=len%active;
    int start=split*span+min(split,extra), end=start+span+(split<extra);
    size_t base=size_t(kv)*cap*16;
    fetch_kv(tiles[0],keys,values,base+start*16,end-start);
    uint4 query=col<ratio ? q[head*16+lane] : uint4{};
    float peak=-3.40282346e38f, mass=0.f, num[8]={};
    int buf=0;
    for(int t=start;t<end;t+=8,buf^=1) {
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        // This also completes all reads of the buffer about to be reused.
        __syncthreads();
        if(t+8<end) fetch_kv(tiles[buf^1],keys,values,base+(t+8)*16,end-t-8);
        const uint4* tile=tiles[buf]+lane;
        float scores[8], next=peak;
        #pragma unroll
        for(int j=0;j<8;++j) {
            uint4 k=tile[j*16];
            float dot=0;
            #pragma unroll
            for(int i=0;i<4;++i) {
                float2 a=pair_float(query,i), w=pair_float(k,i);
                dot=fmaf(a.x,w.x,dot);
                dot=fmaf(a.y,w.y,dot);
            }
            // XOR distances below 16 never cross a half-warp boundary.
            #pragma unroll
            for(int s=8;s;s>>=1) dot+=__shfl_xor_sync(~0u,dot,s);
            scores[j]=dot*(0.08838834764831845f*1.4426950408889634f);
            if(t+j<end) next=fmaxf(next,scores[j]);
        }
        // Online softmax in base 2, rescaling once per tile.
        float a=moe_exp2(peak-next);
        mass*=a;
        #pragma unroll
        for(int i=0;i<8;++i) num[i]*=a;
        #pragma unroll
        for(int j=0;j<8;++j) {
            float p=t+j<end ? moe_exp2(scores[j]-next) : 0.f;
            mass+=p;
            uint4 v=tile[128+j*16];
            #pragma unroll
            for(int i=0;i<4;++i) {
                float2 z=pair_float(v,i);
                num[2*i]=fmaf(z.x,p,num[2*i]);
                num[2*i+1]=fmaf(z.y,p,num[2*i+1]);
            }
        }
        peak=next;
    }
    if(col>=ratio) return;
    if(splits==1) {
        uint4 result;
        float inv=1.f/mass;
        #pragma unroll
        for(int i=0;i<8;++i) ((__half*)&result)[i]=__half(num[i]*inv);
        out[head*16+lane]=result;
    } else {
        MoePart& part=parts[head*splits+split];
        if(!lane) { part.peak=peak; part.mass=mass; }
        part.num[2*lane]=float4{num[0],num[1],num[2],num[3]};
        part.num[2*lane+1]=float4{num[4],num[5],num[6],num[7]};
    }
}

extern "C" __global__ void moe_attention_merge(const MoePart* parts, const int* slot,
                                                uint2* out, int H, int splits) {
    int head=blockIdx.x, lane=threadIdx.x, count=min(splits,slot[2*(head/H)+1]+1);
    parts+=head*splits;
    float peak=lane<count ? parts[lane].peak : -3.40282346e38f;
    #pragma unroll
    for(int s=16;s;s>>=1) peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,s));
    float4 sum={};
    float mass=0;
    #pragma unroll 4
    for(int i=0;i<count;++i) {
        float4 v=parts[i].num[lane];
        float w=moe_exp2(parts[i].peak-peak);
        mass=fmaf(parts[i].mass,w,mass);
        sum.x=fmaf(v.x,w,sum.x);
        sum.y=fmaf(v.y,w,sum.y);
        sum.z=fmaf(v.z,w,sum.z);
        sum.w=fmaf(v.w,w,sum.w);
    }
    float inv=1.f/mass;
    uint2 result;
    ((__half2*)&result)[0]=__halves2half2(__half(sum.x*inv),__half(sum.y*inv));
    ((__half2*)&result)[1]=__halves2half2(__half(sum.z*inv),__half(sum.w*inv));
    out[head*32+lane]=result;
}
"""
