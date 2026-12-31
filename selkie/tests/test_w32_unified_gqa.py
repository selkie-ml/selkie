"""Host checks for speculative SIMD-GQA source, launch constraints and numerics."""
import ast
from itertools import product
from pathlib import Path
import re

import numpy as np
import pytest

from selkie.backends.metal4 import inkling_ms_spec_unified_gqa as ug
from selkie.backends.metal4.inkling_ms_spec_kernels import spec_source
from selkie.backends.metal4.inkling_ms_spec_plan import InklingMSConfig, build_inkling_ms_spec_plans
from selkie.tests.test_ragged_ms_spec import _check_metal_source

_TINY = InklingMSConfig(
    d_model=256, vocab_size=509, n_layers=4, loop_start=1, loop_end=3,
    n_heads=6, kv_heads=2, n_experts=16, expert_dim=128, mxfp8_start_layer=3,
    sliding_window=32, n_layers_per_attn_res_block=2,
    layer_types=("hybrid_sliding", "global") * 2, dynamic_conv_layers=(1, 3),
    has_conv_bias=True,
)


def test_launches_and_storage():
    assert ug.UNIFIED_TG_LIMIT_BYTES == 4608 and ug.UNIFIED_MAX_QG == 24
    assert ug.UNIFIED_ALLOWED_SKS == (16, 24, 32, 48, 64)
    assert ug.UNIFIED_PARTIAL_STRIDE == 130
    assert ug.unified_partial_bytes(4, 24, 32) == 1_597_440
    assert ug.unified_partial_bytes(8, 24, 64) == 6_389_760
    for m, sk, v, threads in product((1, 2, 4, 8), ug.UNIFIED_ALLOWED_SKS,
                                     ug.UNIFIED_VARIANTS, ug.UNIFIED_MERGE_THREADS):
        external = m * sk > 128
        size = ug.unified_partial_bytes(m, 24, sk)
        scan, merge = ug.unified_gqa_launch_specs(
            m, sk, variant=v, merge_threads=threads, partial_bytes=size,
            use_external_parts=external)
        assert scan.bindings == merge.bindings == (
            ("ctl", "a", "z", "priv", "prefix", "proj") + (("parts",) if external else ()))
        tile = (8 if v.startswith(("kv_shared_8w", "fp")) else
                4 if v.startswith("kv_shared_4w") else 2 if v == "row_shared" else 1)
        z = sk // 2 if v.endswith("_2split") else sk
        assert scan.grid == (8, (m + tile - 1) // tile, z)
        warps = (8 if "_8w" in v or v.endswith("_2split") else
                 4 if "_4w" in v or v.startswith("fp") else 1)
        assert scan.threads == 32 * warps
        assert merge.grid == (m, 1, 1) and merge.threads == threads
        assert scan.partial_bytes == merge.partial_bytes == size == m * 24 * sk * 520
        assert scan.tg_bytes == (520 * warps if v.startswith("subsplit") else 0)
        assert merge.tg_bytes == threads // 32 * 4
        assert max(scan.tg_bytes, merge.tg_bytes) <= ug.UNIFIED_TG_LIMIT_BYTES
        if external:
            with pytest.raises(ValueError, match="Arena"):
                ug.unified_gqa_launch_specs(m, sk)
    assert ug.unified_gqa_launch_specs(8, 64, max_rows=64)[0].bindings[-1] == "proj"


@pytest.mark.parametrize("bad", [
    dict(m_rows=9), dict(m_rows=0), dict(m_rows=True), dict(sk=20), dict(sk=32.0),
    dict(max_rows=8), dict(max_rows=17), dict(max_rows=0), dict(n_heads=32),
    dict(kv_heads=0), dict(merge_threads=128), dict(variant="bogus"),
    dict(partial_bytes=1_597_439), dict(use_external_parts=1),
])
def test_invalid_launch(bad):
    with pytest.raises(ValueError):
        ug.unified_gqa_launch_specs(**(dict(m_rows=4, sk=32) | bad))


def test_split_policy():
    for m, p, s in product((1, 2, 4, 8), (0, 512, 4096), (0, 16, 256)):
        sk = ug.choose_unified_sk(p + s, m_rows=m)
        assert sk in ug.UNIFIED_ALLOWED_SKS
        for variant in ug.UNIFIED_VARIANTS:
            chosen = ug.choose_unified_sk(p + s, m_rows=m, variant=variant)
            scan, _ = ug.unified_gqa_launch_specs(m, chosen, variant=variant, use_external_parts=True)
            assert np.prod(scan.grid) >= 2 * 80
    assert ug.choose_unified_sk(0, min_waves=4) == 48
    assert ug.choose_unified_sk(16384) == 64
    assert ug.choose_unified_sk(8192, max_sk=32, allow_sk=(48, 24)) == 24
    for opts in (dict(m_rows=9), dict(cores=0), dict(min_waves=np.nan),
                 dict(max_sk=8), dict(allow_sk=(32, 99)), dict(kv_heads=False)):
        with pytest.raises(ValueError):
            ug.choose_unified_sk(256, **opts)
    with pytest.raises(ValueError):
        ug.choose_unified_sk(-1)


def test_studio_defaults():
    for m, variant, sk, parallel, tiles in (
        (1, "subsplit_8w_uint2", 16, True, 1),
        (2, "subsplit_4w", 24, True, 2),
        (4, "uint2_16lpt", 24, True, 4),
        (8, "kv_shared_8w", 16, False, 1),
    ):
        assert ug.choose_unified_sk(4352, m_rows=m, min_waves=1) == sk
        strategy = ug.UnifiedGQAStrategy.for_rows(m)
        assert strategy == ug.UnifiedGQAStrategy(sk, variant, 768, True, parallel)
        scan, merge = ug.unified_gqa_launch_specs(m)
        assert scan.kernel == "ms_unified_gqa_" + variant
        assert scan.grid == (8, tiles, sk) and scan.bindings[-1] == "parts"
        suffix = "_parallel" if parallel else ""
        assert merge.kernel == f"ms_unified_merge_rot128_quant_t768_sk{sk}{suffix}"


@pytest.mark.parametrize("external", (True, False))
def test_splice_and_static_memory(external):
    plans = build_inkling_ms_spec_plans(_TINY, max_ctx=1024, shared_prefix_cap=512,
                                        max_batch=1, max_rows=16, nax_attn=True)
    slots = plans["spec_r16_shared"][0].slots
    stock = spec_source(_TINY, 1024, 512, slots, max_batch=1, max_rows=16, nax_attn=True)
    src = ug.unified_gqa_msl(use_external_parts=external)
    full = stock + src
    _check_metal_source(full)
    assert ("a.cascade_partial" in src) != external
    assert ("[[buffer(6)]]" in src) == external
    assert ("FP(parts,6)" in src) == external
    for macro in ("GRID", "LANES", "ATTN", "FP"):
        assert stock.rfind("#define " + macro) > stock.rfind("#undef " + macro)
    for symbol in ("first_key", "cascade_merge", "rotate128", "load4", "e4m3",
                   "fmax_nan", "kv_index", "sink"):
        assert re.search(r"inline \w+ " + symbol + r"\(", stock)
    assert not re.search(r"\b(INPUTS|PASS|FENCE|NAX_STORAGE|NAX_ARGS|_NAX_PRIVATE)\b", src)
    names = re.findall(r"\bkernel\s+void\s+(\w+)\s*\(", full)
    assert len(names) == len(set(names))
    expected = set()
    for sk, variant, width, parallel in product(ug.UNIFIED_ALLOWED_SKS, ug.UNIFIED_VARIANTS,
                                                ug.UNIFIED_MERGE_THREADS, (True, False)):
        for op in ug.unified_gqa_launch_specs(1, sk, variant=variant, merge_threads=width,
                                             use_external_parts=external, parallel_merge=parallel):
            expected.add(op.kernel)
            body = src.split("kernel void " + op.kernel + "(", 1)[1].split("\n}", 1)[0]
            arrays = re.findall(r"threadgroup (?:uint|float) \w+\[([\d *]+)\]", body)
            assert 4 * sum(int(np.prod([int(k) for k in a.split("*")])) for a in arrays) == op.tg_bytes
    assert {n for n in names if n.startswith("ms_unified_")} == expected
    hot = src[src.index("inline UGBlock<Words> ug_load"):src.index("cursor = end;")]
    assert "threadgroup_barrier" not in hot and "FENCE" not in hot
    inner = hot[:hot.index("inline void ug_scan")]
    assert "ctl.prefix" not in inner and "% W" not in inner and "anc[" not in inner
    assert "uint4" in inner and "uint2" in inner and "exp2(" in inner
    assert "anc[" not in src[:src.index("inline void ug_merge")]
    assert "if constexpr (Bias)" in inner and "if constexpr (Masked)" in inner
    assert "if (!(high <= u.peak))" in inner and "exact_half(block.k[j])" in inner
    assert "ug_half_ok" in inner and "60000.f" in src
    prefetch = inner[inner.index("auto p0 ="):inner.index("if (b + Words <= stop)")]
    assert prefetch.index("auto p1 =") < prefetch.index("ug_step<")
    assert prefetch.count("Native, Bias, false>") == 2
    assert "ug_parallel_fold" in src and "if (!(pk <= p.peak))" in src
    assert ("packed_float4" not in src) == external
    if external:
        assert "sp * 128;" in src and "splits * 128 + sp * 2;" in src
        assert "reinterpret_cast<device float4*>" in src
        assert "reinterpret_cast<device const float4*>" in src
    assert src.count("a.attn[") == 1 and "rotate128(float4(y)" in src


def test_specialization_and_layer_isolation():
    src = ug.unified_gqa_msl(has_rel_bias=False, write_attn=False, sk_values=(24, 24),
                             variants=("row_shared",), merge_threads=(256,))
    assert "a.attn[" not in src and "z.extent" not in src
    assert src.count("kernel void ") == 3
    assert "bfloat4 y" in src and "rotate128(float4(y)" in src
    for kwargs in (dict(sk_values=()), dict(variants=("bad",)), dict(merge_threads=(17,))):
        with pytest.raises(ValueError):
            ug.unified_gqa_msl(**kwargs)
    tree = ast.parse(Path(ug.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module in {"__future__", "math", "dataclasses", "string"}
        assert not isinstance(node, ast.Import)


def _segments(prefix, base, pos, window, sk, warps, private_stride):
    """Mirror the scan's split, warp and physical cache boundaries."""
    start = max(0, pos + 1 - window) if window else 0
    count = max(0, min(pos + 1, base) - start)
    for sp in range(sk):
        lo, hi = (start + count * i // sk for i in (sp, sp + 1))
        for warp in range(warps):
            cur, limit = (lo + (hi - lo) * w // warps for w in (warp, warp + 1))
            while cur < limit:
                shared = cur < prefix
                end = min(limit, prefix) if shared else limit
                off = cur if shared else cur - prefix
                if window and (shared or private_stride == window):
                    off %= window
                    end = min(end, cur + window - off)
                yield cur, end, shared, off
                cur = end


def test_partition_coverage():
    cases = [(0, 0), (0, 16), (0, 1057), (512, 0), (4096, 256), (607, 1029), (1031, 17)]
    for (prefix, suffix), window, sk, warps, stride in product(
            cases, (0, 512), ug.UNIFIED_ALLOWED_SKS, (1, 4, 8), (512, 8192)):
        base = prefix + suffix
        pos = base + 3
        keys = []
        for a, b, shared, off in _segments(prefix, base, pos, window, sk, warps, stride):
            assert a < b and (b <= prefix if shared else a >= prefix)
            origin = 0 if shared else prefix
            if window and (shared or stride == window):
                assert off == (a - origin) % window and off + b - a <= window
            else:
                assert off == a - origin
            keys.extend(range(a, b))
        first = max(0, pos + 1 - window) if window else 0
        assert keys == list(range(first, base))


def _bf16(x):
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return np.where(np.isfinite(x), rounded.view(np.float32), x)


def _rot_quant(y):
    """Row-owned Hadamard with per-component signs applied after rotation."""
    v = _bf16(y).copy()
    for bit in range(7):
        p = v.reshape(-1, 2, 1 << bit)
        p[:, 0], p[:, 1] = p[:, 0] + p[:, 1], p[:, 0] - p[:, 1]
    masks = np.array([0x81c3725b, 0x45ab239d, 0x0379cae5, 0x9bd10687], np.uint32)
    signs = ((masks >> np.arange(32, dtype=np.uint32)[:, None]) & 1).astype(np.float32)
    v *= np.float32(128 ** -.5) * (1 - 2 * signs.ravel())
    peak = np.abs(v).max(axis=(-2, -1), keepdims=True)
    bad = ~np.isfinite(peak)
    top = np.maximum(peak, np.float32(1e-8))
    scaled = np.where(bad, 0, v * (127 / top))
    return np.rint(scaled.clip(-127, 127)).astype(np.int8), np.where(bad, np.inf, top / 127).ravel()


def _reference(q, gate, sink, rel, band, committed, tree, anc, base, window, splits=None):
    """One row. KV tensors are decoded FP8 in [plane, time, kv_head, 128]."""
    pos = base + len(anc) - 1
    first = max(0, pos + 1 - window) if window else 0
    path = anc[max(first - base, 0):]
    kv = np.concatenate((committed[:, first:base], tree[:, path]), axis=1)
    k, v = np.repeat(kv, 3, axis=2)
    scores = (k * q).sum(axis=-1) * np.float32(128 ** -.5 / 16)
    n = min(len(scores), len(band))
    if n:
        scores[-n:] += _bf16(band[:n][::-1] @ rel.T)
    if splits is None:
        logits = np.vstack([sink, scores])
        weights = np.exp(logits - logits.max(axis=0))
        num = (v * weights[1:, :, None]).sum(axis=0)
        mass = weights.sum(axis=0)
    else:
        peak, mass, num = sink, np.ones_like(sink), np.zeros_like(q)
        # Fold each committed split and then the tree into the sink.
        edges = len(scores) - len(path)
        groups = np.array_split(np.arange(edges), splits) + [np.arange(edges, len(scores))]
        for idx in groups:
            if idx.size:
                high = scores[idx].max(axis=0)
                w = np.exp2((scores[idx] - high) * np.float32(np.log2(np.e)))
                top = np.maximum(peak, high)
                keep, add = np.exp(peak - top), np.exp(high - top)
                num = num * keep[:, None] + (v[idx] * w[:, :, None]).sum(axis=0) * add[:, None]
                peak, mass = top, mass * keep + w.sum(axis=0) * add
    y = _bf16(num / mass[:, None] / 32 * (1 / (1 + np.exp(-gate))))
    return y, *_rot_quant(y)


@pytest.mark.parametrize("base,window", [(0, 0), (41, 0), (71, 32), (10, 2)])
def test_fp32_reference_tree_bias_and_quant(base, window):
    rng = np.random.default_rng(19)
    q, gate = _bf16(rng.normal(size=(2, 24, 128)))
    sink = _bf16(rng.normal(size=24))
    rel, band = _bf16(rng.normal(size=(2, 24, 16)) / 5)
    args = (q, gate, sink, rel, band)
    committed = rng.integers(-12, 13, size=(2, base + 3, 8, 128)).astype(np.float32)
    tree = rng.integers(-12, 13, size=(2, 8, 8, 128)).astype(np.float32)
    anc = [0, 2, 5]
    expected = _reference(*args, committed, tree, anc, base, window)
    committed[:, base:] = np.nan
    if window:
        committed[:, :max(0, base + len(anc) - window)] = np.nan
    tree[:, [1, 3, 4, 6, 7]] = np.nan
    if window == 2:
        tree[:, 0] = np.nan
    for sk in ug.UNIFIED_ALLOWED_SKS:
        y, codes, scales = _reference(*args, committed, tree, anc, base, window, sk)
        assert np.isfinite(y).all()
        np.testing.assert_allclose(y, expected[0], atol=1e-5, rtol=.008)
        np.testing.assert_allclose(codes, expected[1], atol=1)
        np.testing.assert_allclose(scales, expected[2], rtol=.005)


def test_rotation_and_nonfinite_row_scope():
    batch = np.zeros((4, 24, 128), np.float32)
    batch[0, 1, 0] = 1.003
    batch[1, 4, 8], batch[2, 20, 9] = np.nan, np.inf
    with np.errstate(invalid="ignore"):
        codes, scales = _rot_quant(batch)
    assert np.isposinf(scales[1:3]).all() and not codes[1:].any()
    np.testing.assert_allclose(scales[[0, 3]], [128 ** -.5 / 127, 1e-8 / 127], rtol=1e-6)
    np.testing.assert_array_equal(codes[0, 1, :4], [-127, -127, -127, -127])
    assert np.abs(codes[0, 1]).min() == 127


def test_partial_layout_and_warp_coverage():
    for sk in ug.UNIFIED_ALLOWED_SKS:
        for head in (0, 1, 191):
            base = head * sk * 130
            nums = base + np.arange(sk) * 128
            meta = base + sk * 128 + np.arange(sk) * 2
            assert not (nums % 4).any() and not (meta % 2).any()
            assert nums[-1] + 128 == meta[0]
            assert meta[-1] + 2 == (head + 1) * sk * 130
        for m in (1, 2, 3, 4, 7, 8):
            for variant in ug.UNIFIED_VARIANTS:
                desc = ug._SCANS[variant]
                scan, _ = ug.unified_gqa_launch_specs(m, sk, variant=variant, use_external_parts=True)
                counts = np.zeros((m, sk), np.int32)
                for tile in range(scan.grid[1]):
                    for warp in range(scan.threads // 32):
                        row = tile * desc.tile + (warp // (desc.sub_warps * desc.splits_per_group)
                                                  * desc.rows_per_warp)
                        counts[row:row + desc.rows_per_warp,
                               warp % desc.splits_per_group::desc.splits_per_group] += 1
                assert (counts == desc.sub_warps).all()


def test_half_storage_fallback_and_native_rounding():
    # All finite E4M3 encodings survive half storage. Products need more precision.
    b = np.arange(127)
    keys = (8 * (b >= 8) + b % 8) * np.exp2(np.maximum(1, b // 8) - 10)
    np.testing.assert_allclose(keys.astype(np.float16), keys, rtol=1e-6)
    q = _bf16([1 + 113 / 128, 2. ** -30, 65536.])
    with np.errstate(over="ignore"):
        narrowed = q.astype(np.float16)
    assert narrowed[1] == 0 and np.isinf(narrowed[2])
    assert float(narrowed[0] * np.float16(1.875)) != float(q[0]) * 1.875
