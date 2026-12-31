"""CPU checks for the small speculative Metal dispatch replacements."""
import ast
from dataclasses import replace
import inspect
import re

import numpy as np
import pytest

from selkie.backends.metal4 import inkling_ms_spec_glue_fuse as glue
from selkie.backends.metal4.inkling_ms_plan import InklingMSConfig, _slots, _visit_table
from selkie.backends.metal4.inkling_ms_spec_kernels import spec_arena_offsets, spec_source


C = InklingMSConfig()
M = (1, 2, 4, 8, 16)


def bf(x):
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + np.uint32(32767) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


@pytest.mark.parametrize("nt", [256, 512, 1024])
@pytest.mark.parametrize("rt", [4, 8, 16])
@pytest.mark.parametrize("two,commit", [(False, False), (False, True), (True, False), (True, True)])
def test_library(nt, rt, two, commit):
    opts = dict(two_src_msg=two, include_commit_buf=commit)
    src = glue.glue_fuse_source(C, read_threads=nt, r_tile=rt, **opts)
    meta = glue.kernel_metadata(C, read_threads=nt, r_tile=rt)
    assert "@" not in src and "#pragma clang fp contract(off)" in src
    assert ("a.msg_prob[" in src) == two
    assert ("a.commit_raw[" in src) == commit
    offsets, size = spec_arena_offsets(C, max_batch=1, max_rows=16, **opts)
    assert f"static_assert(sizeof(Arena)=={size});" in src
    assert offsets["features"] % 128 == 0
    stack = []
    for ch in re.findall(r"[][(){}]", re.sub(r"//.*", "", src)):
        if ch in "([{":
            stack.append(ch)
        else:
            assert stack.pop() == {")": "(", "]": "[", "}": "{"}[ch]
    assert not stack
    kernels = re.findall(r"kernel void (\w+)\((.*?)\) \{", src, re.S)
    assert len(kernels) == len(meta) and {k for k, _ in kernels} == set(meta)
    for name, args in kernels:
        indices = list(range(3 if args.startswith("LAYER") else 2))
        indices.extend(map(int, re.findall(r"(?:BF\(\w+,|FP\(\w+,|buffer\()(\d+)\)", args)))
        assert indices == list(range(len(meta[name].bindings)))
        assert len(indices) <= 31
        assert meta[name].tg_mem_bytes == glue.tg_mem_bytes(name, C, r_tile=rt) < 16384
    assert meta["ms_glue_moe_raw_conv_res"].threads == rt*32
    assert meta["ms_glue_router_top8_t8"].tg_mem_bytes == 1536
    assert meta["ms_glue_mlp_read_norm_router_split_e"].tg_mem_bytes <= 5000
    assert meta[f"ms_glue_read_mix_down_t{nt}"].tg_mem_bytes <= 11060
    for stem in ("read_pair", "attn_read_pair_slid_cse"):
        item = meta[f"ms_glue_{stem}_t{nt}"]
        assert item.bindings == ("ctl", "arena", "visit", "query")
        assert item.tg_mem_bytes == meta[f"ms_glue_block_read_cached_t{nt}"].tg_mem_bytes
    assert meta[f"ms_glue_norm_from_sqpart_t{nt}"].threads == nt
    assert "a.pair[2*row*D+j]=rv;" in src and "a.pair[(2*row+1)*D+j]=mv;" in src
    assert "uint r=g.y, e=g.x*4+warp;" in src
    assert "uint k=(lane&15)*4" in src and "float2 fg=tanh(simd_sum(" in src


def test_append_and_cache_fallback():
    c = InklingMSConfig(n_layers=120)
    assert c.n_blocks == 20
    src = glue.glue_fuse_source(c, read_threads=1024)
    assert "if constexpr (CACHE_ALL)" in src and "else u+=t.prob[b]*a.blocks" in src
    assert c.n_blocks * ((c.d_model+1023)//1024) > 48
    assert "uint NB=20u" in src and "CACHE_ALL=NB*N_J<=48u" in src
    base = spec_source(C, 4096, 0, _slots(C, 4096, 0), max_batch=1, max_rows=16)
    combined = base + glue.glue_fuse_source(C, standalone=False)
    for item in ("struct Arena {", "struct SpecCtrl {", "inline float load_msg(", "struct ReadTemp {"):
        assert combined.count(item) == 1
    tree = ast.parse(inspect.getsource(glue))
    imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any(x and x.startswith(("Metal", "torch", "mlx", "Foundation")) for x in imports)
    with pytest.raises(ValueError):
        glue.glue_fuse_source(replace(C, d_model=4096))
    with pytest.raises(ValueError):
        glue.boundary_pre_policy(replace(C, loop_start=5))


def test_visit_savings():
    assert glue.boundary_pre_policy(C) == glue.BoundaryPrePolicy(6, (18, 30), 3, 3)
    assert glue.sliding_cse_visits(C) == tuple(v for v in range(18, 42) if v % 6 != 5)
    assert glue.saved_block_reads_per_row(C) == 40
    assert glue.saved_block_read_bytes(C, 4) == 4*1216512
    assert glue.estimate_barrier_savings(C) == dict(
        read_norm=48, read_mix_down=0, mix_up_norm=0, raw_conv=96, router=0, boundary=3, total=147)


def test_default_path():
    specs = glue.build_glue_fusion_plan_specs(C)
    meta = glue.kernel_metadata(C)
    src = glue.glue_fuse_source(C)
    assert len(specs) == 434
    assert glue.tg_mem_bytes("ms_glue_read_mix_down_t1024", C) == 10016
    assert glue.tg_mem_bytes("ms_glue_read_pair_t1024", C) == 800
    assert glue.tg_mem_bytes("ms_glue_norm_from_sqpart_t1024", C) == 4752
    assert "glue_conv<false,16,false>" in src
    for s in specs:
        if s.kernel_name != "ms_mix_down":
            assert s.kernel_name in meta and "kernel void "+s.kernel_name+"(" in src
            assert s.threads == meta[s.kernel_name].threads
        assert s.tg_mem_bytes == glue.tg_mem_bytes(s.kernel_name, C)
    assert [s.kernel_name for s in specs if s.visit == 7] == [
        "ms_glue_attn_read_norm_t1024", "ms_glue_oproj_raw_conv_res",
        "ms_glue_mlp_read_norm_t1024", "ms_glue_router_split_e", "ms_glue_router_top8_t8",
        "ms_glue_moe_raw_conv_res"]
    for v in (18, 30):
        boundary = [s for s in specs if s.visit == v]
        assert [s.kernel_name for s in boundary[:5]] == [
            "ms_glue_messages_pre", "ms_glue_attn_read_pair_slid_cse_t1024", "ms_mix_down",
            "ms_glue_mix_up_sqpart", "ms_glue_norm_from_sqpart_t1024"]
        assert boundary[0].reads == ("x", "blocks")
        assert boundary[1].reads == ("pre", "blocks", "msg")
        assert boundary[1].grid == (1, 4, 1)
        assert boundary[2].grid == (8, 4, 3)
        assert boundary[2].bindings == ("ctl", "arena", "visit", "6.mix_down")
    assert sum(s.kernel_name == "ms_glue_router_split_e" for s in specs) == 48
    with pytest.raises(ValueError):
        glue.build_glue_fusion_plan_specs(C, mix_mode="unknown")
    with pytest.raises(ValueError):
        glue.estimate_barrier_savings(C, one_tg_router=True, fused_read_router=True)


@pytest.mark.parametrize("mode,removed", [
    ("read_pair_wide", 147), ("read_mix_down", 195), ("read_mix_down_cse", 195), ("row_owned", 243)])
@pytest.mark.parametrize("single,duplicate,extra", [(False, False, 0), (True, False, 48), (False, True, 24)])
def test_replacements(mode, removed, single, duplicate, extra):
    opts = dict(mix_mode=mode, one_tg_router=single, fused_read_router=duplicate)
    specs = glue.build_glue_fusion_plan_specs(C, **opts, sk=2, two_src_msg=True, include_commit_buf=True)
    # Original read/norm, extra down/up, two raw/conv pairs, router pair, loop dispatches.
    original = 48*(4+4+2) + 24*4 + 5
    assert original-len(specs) == glue.estimate_barrier_savings(C, **opts)["total"] == removed+extra
    assert [s.barrier_group for s in specs] == list(range(len(specs)))
    assert [s.visit for s in specs if "pre" in s.writes] == [6]
    assert [s.visit for s in specs if "pre" in s.reads] == [18, 30]
    assert sum("slid_cse" in s.kernel_name for s in specs) == (20 if mode in (
        "read_pair_wide", "read_mix_down_cse") else 0)
    assert sum(s.kernel_name == "ms_mix_down" for s in specs) == (48 if mode == "read_pair_wide" else 0)
    assert sum("mlp_read_norm_router" in s.kernel_name for s in specs) == (24 if duplicate else 0)
    for s in specs:
        if s.kernel_name == "ms_glue_router_split_e":
            assert s.grid == (32, 4, 1)
        if s.kernel_name == "ms_mix_down":
            prev = specs[s.barrier_group-1]
            assert "pair" in prev.writes and s.reads == ("pair",) and s.writes == ("low",)
            assert s.grid == (8, 4, 3 if prev.bindings[3].endswith("attn_query") else 1)
        if "raw_conv" in s.kernel_name:
            assert s.grid == (72, 1, 1) and "commit_raw" in s.writes
            assert s.sk == (2 if "oproj" in s.kernel_name else None)
        if "sqpart" in s.kernel_name:
            assert mode != "row_owned"
        if "mix_up_sqpart" in s.kernel_name:
            prev = specs[s.barrier_group-1]
            assert s.grid == (288, 1, prev.grid[2] if prev.kernel_name == "ms_mix_down" else
                              3 if prev.bindings[3].endswith("attn_query") else 1)
        if "messages" in s.kernel_name:
            assert s.writes == ("msg_src", "msg_prob")
    with pytest.raises(ValueError):
        glue.build_glue_fusion_plan_specs(C, active_m=8, r_tile=4)


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
def test_sqpart_batch(batch):
    src = glue.glue_fuse_source(C, row_batch=batch)
    up, norm = src.split("kernel void ms_glue_mix_up_sqpart")[1].split(
        "kernel void ms_glue_norm_from_sqpart_t1024")
    norm = norm.split("kernel void")[0]
    assert f"threadgroup float sq_sm[{batch}][8]" in up
    assert up.count("threadgroup_barrier") == 1
    assert "sq_sm[i][warp]=val*val;" in up and "ss+=sq_sm[tid][j]" in up
    assert "glue_quant<1024>" in norm and "j+=1024" in norm and "peaks[1024/32]" in norm
    assert glue.tg_mem_bytes("ms_glue_mix_up_sqpart", C, row_batch=batch) == batch*32
    specs = glue.build_glue_fusion_plan_specs(C, active_m=13, row_batch=batch, sliding_cse=False)
    assert not any("slid_cse" in s.kernel_name for s in specs)
    for s in specs:
        if s.kernel_name == "ms_glue_mix_up_sqpart":
            assert s.grid[1] == (13+batch-1)//batch and s.tg_mem_bytes == batch*32
    # Poison inactive rows. Each live row owns one independent set of eight squares.
    raw = np.random.default_rng(32).normal(size=(3, 13, 8)).astype("f")
    sq = np.full((3, 16), np.nan, "f")
    for plane in range(3):
        for base in range(0, 13, batch):
            live = min(batch, 13-base)
            sm = np.full((batch, 8), np.nan, "f")
            sm[:live] = raw[plane, base:base+live]**2
            sq[plane, base:base+live] = sum(sm[:live].T)
    np.testing.assert_allclose(sq[:, :13], (raw**2).sum(2), rtol=1e-6)
    assert np.isnan(sq[:, 13:]).all()


@pytest.mark.parametrize("m", M)
def test_read_pair_shared_and_plain(m):
    rng = np.random.default_rng(108+m)
    d = C.d_model
    x, pre, query = rng.normal(size=(3, m, d))
    blocks = rng.normal(size=(2, m, d))
    messages = rng.normal(size=(4, m, d))
    for v in (18, 19, 30):
        n = int(_visit_table(C)[v, 6])
        current = pre if v in (18, 30) else x
        stock = read(current, blocks[:n], query)
        shared = register_read(current, blocks[:n], query, 1024, C.n_blocks)
        pairs = np.full((3*16*2, d), np.nan, "f")
        for p in range(3):
            msg = messages[p]
            rows = p*16+np.arange(m)
            pairs[2*rows] = bf(shared*rms(shared))
            pairs[2*rows+1] = bf(msg*rms(msg))
            plain = bf(np.concatenate((stock*rms(stock), msg*rms(msg)), axis=1))
            np.testing.assert_array_equal(pairs.reshape(48, 2*d)[rows], plain)
        assert np.isnan(pairs.reshape(3, 16, 2*d)[:, m:]).all()


def rms(x):
    return 1 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6)


def read(x, blocks, query):
    sources = np.concatenate([blocks, (x*rms(x))[None]])
    logits = np.sum(sources*query, axis=-1, keepdims=True)/np.sqrt(x.shape[-1])
    mass = np.exp(logits-logits.max(axis=0))
    return np.sum(sources*(mass/mass.sum(axis=0)), axis=0)


def register_read(x, blocks, query, nt, nb):
    """Striped thread registers, including inactive lanes in the last stripe."""
    m, d = x.shape
    nj = (d+nt-1)//nt

    def lanes(a):
        return np.pad(a, ((0, 0), (0, nt*nj-d))).reshape(m, nj, nt)

    reg = lanes(x)
    current = reg/np.sqrt((reg*reg).sum((1, 2))[:, None, None]/d+1e-6)
    q = lanes(query)
    cache, logits = [], []
    for b in blocks:
        vals = lanes(b)
        logits.append((vals*q).sum((1, 2)))
        if nb*nj <= 48:
            cache.append(vals)
    logits.append((current*q).sum((1, 2)))
    logits = np.stack(logits)/np.sqrt(d)
    mass = np.exp(logits-logits.max(0))
    prob = (mass/mass.sum(0))[:, :, None, None]
    out = np.zeros_like(current)
    for i, b in enumerate(blocks):
        out += prob[i]*(cache[i] if cache else lanes(b))
    return (out+prob[-1]*current).reshape(m, -1)[:, :d]


def quant(y, nt=None):
    """Compare an explicit Hadamard transform with 32-lane butterflies."""
    x = y.reshape(len(y), -1, 128).astype(np.float64)
    if nt is None:
        idx = np.arange(128)
        signs = np.array([(-1)**i.bit_count() for i in range(128)])
        rotated = x @ signs[idx[:, None] & idx]
    else:
        rotated = np.empty_like(x)
        for i in range(0, x.shape[1], nt//32):
            tile = x[:, i:i+nt//32]
            for bit in (1, 2, 4, 8, 16, 32, 64):
                left, right = tile.reshape(*tile.shape[:2], -1, 2, bit).transpose(3, 0, 1, 2, 4)
                tile = np.concatenate((left+right, left-right), axis=-1).reshape(tile.shape)
            rotated[:, i:i+nt//32] = tile
    mask = np.array([0x81c3725b, 0x45ab239d, 0x0379cae5, 0x9bd10687])
    sign = 1-2*((mask >> np.arange(32)[:, None]) & 1)
    rotated *= sign.ravel()/np.sqrt(128)
    peak = np.maximum(np.abs(rotated).max((1, 2)), 1e-8)
    return peak/127, np.rint(rotated*(127/peak[:, None, None])).astype(np.int8)


@pytest.mark.parametrize("nt", [256, 512, 1024])
def test_striped_registers_and_fallback(nt):
    rng = np.random.default_rng(3235)
    x, q = rng.normal(size=(2, 2, C.d_model))
    for nb in (4, 20):
        blocks = rng.normal(size=(nb, 2, C.d_model))
        y = register_read(x, blocks, q, nt, nb)
        np.testing.assert_allclose(y, read(x, blocks, q), atol=1e-12, rtol=0)
        scale, codes = quant(bf(y), nt)
        want, expected = quant(bf(y))
        np.testing.assert_array_equal(codes, expected)
        np.testing.assert_allclose(scale, want, atol=1e-12, rtol=0)
    scale, codes = quant(np.zeros_like(x), nt)
    assert (scale > 0).all() and not codes.any()


def test_cached_read_gain_quant_and_direct_pre():
    rng = np.random.default_rng(432)
    d = C.d_model
    x, completed, query, gain = rng.normal(size=(4, 4, d))
    blocks = rng.normal(size=(4, 4, d))
    pre = x.copy()
    for v in (0, 6, 18, 30, 42):
        _, i, _, sliding, mix, _, n, boundary, *_ = _visit_table(C)[v]
        if mix:
            message = read(completed, blocks[2:3], query)
            assert not np.allclose(message, read(pre, blocks[2:3], query))
        restored = pre.copy() if mix else x.copy()
        cached = pre if mix else x
        before = blocks[:n].copy()
        if boundary:
            blocks[n] = cached*rms(cached)
        ref = read(restored, before, query) if i else restored
        actual = register_read(cached, blocks[:n], query, 512, 4) if i else cached
        np.testing.assert_allclose(actual, ref, atol=1e-12, rtol=0)
        if sliding and mix:
            np.testing.assert_allclose(np.stack([read(restored, before, query)]*3),
                                       np.broadcast_to(actual, (3, 4, d)), atol=1e-12, rtol=0)
        scale = rms(ref)
        features = bf(ref*(scale*gain) if i and not mix else ref*scale*gain)
        inv = rms(actual)
        staged = bf(actual*(inv*gain) if i and not mix else actual*inv*gain)
        np.testing.assert_array_equal(staged, features)


@pytest.mark.parametrize("m", M)
def test_rank64_and_sqpart(m):
    rng = np.random.default_rng(224+m)
    d = 128
    x, msg = rng.normal(size=(2, m, d)).astype("f")
    pair = bf(np.concatenate((x*rms(x), msg*rms(msg)), axis=1))
    down = bf(rng.normal(0, .02, (64, 2*d)))
    low = bf(np.sum(pair[:, None]*down, axis=-1))
    weights = bf(rng.normal(0, .1, (2, d, 64)))

    def up(s, cols):
        products = (low[s, None, None, :]*weights[:, cols, :]).reshape(-1, 2, len(cols), 16, 4)
        dots = products.sum(-1)
        lanes = np.zeros((*dots.shape[:-1], 32), np.float32)
        lanes[:, 0, :, :16], lanes[:, 1, :, 16:] = dots[:, 0], dots[:, 1]
        for width in (16, 8, 4, 2, 1):
            lanes = lanes[..., :width] + lanes[..., width:]
        f, g = np.tanh(lanes[..., 0]).transpose(1, 0, 2)
        return (1-f)*x[s][:, cols] + g*msg[s][:, cols]

    stock = up(slice(None), np.arange(d))
    wide = np.concatenate([up(slice(i, i+4), np.arange(d)) for i in range(0, m, 4)])
    for nt in (256, 512):
        cols = np.arange(d).reshape(-1, nt//32).T.ravel()
        row = np.empty_like(stock)
        row[:, cols] = up(slice(None), cols)
        np.testing.assert_array_equal(stock.view("u4"), row.view("u4"))
    np.testing.assert_array_equal(stock.view("u4"), wide.view("u4"))
    sq = np.sum((wide*wide).reshape(m, -1, 8), axis=2)
    np.testing.assert_allclose(1/np.sqrt(sq.sum(1)/d + 1e-6), rms(stock)[:, 0], rtol=1e-6)


@pytest.mark.parametrize("m", M)
@pytest.mark.parametrize("moe", [True, False])
def test_channel_tree(m, moe):
    rng = np.random.default_rng(m)
    d = C.d_model
    sk = 4 if m == 16 else 2
    parts = rng.integers(-2**30, 2**30, (sk, m, d), dtype=np.int32)
    scale = rng.uniform(0, 1e-9, (m, d)).astype("f")
    projected = bf(rng.normal(size=(8*m, d)))
    inv = rng.permutation(8*m)
    probs = rng.random((8, m, 1), dtype=np.float32)
    x = rng.normal(size=(m, d)).astype("f")
    hist = rng.normal(size=(3, d)).astype("f")
    taps = rng.normal(size=(4, d)).astype("f")
    bias = rng.normal(size=d).astype("f")
    parents = (np.arange(m)-1)//2
    for boundary in (False, True):
        def compute(striped):
            if moe:
                values = projected[inv].reshape(m, 8, d).transpose(1, 0, 2)*probs
                raw = bf(sum(values) if striped else values.sum(0))
            else:
                total = sum(parts.astype("i8")) if striped else parts.sum(0)
                raw = bf(total.astype("f")*scale)
            if striped:
                sm = raw.reshape(m, -1, 32).transpose(1, 0, 2).copy()
            outputs = []
            for r in range(m):
                path = [r]
                while parents[path[-1]] >= 0:
                    path.append(parents[path[-1]])
                if striped:
                    p1, p2, p3 = (path[1:4]+[-1]*3)[:3]
                    past = [sm[:, r].reshape(d),
                            sm[:, p1].reshape(d) if p1 >= 0 else hist[2],
                            sm[:, p2].reshape(d) if p2 >= 0 else hist[2 if p1 >= 0 else 1],
                            sm[:, p3].reshape(d) if p3 >= 0 else hist[2 if p2 >= 0 else 1 if p1 >= 0 else 0]]
                else:
                    past = np.concatenate((hist, raw[path[::-1]]))[-4:][::-1]
                out = bf((sum(t*v for t, v in zip(taps, past)) + bias + raw[r])*np.float32(5**-.5))
                outputs.append(bf(x[r]+out) if moe else out if boundary else out+x[r])
            return np.stack(outputs)
        np.testing.assert_array_equal(compute(False).view("u4"), compute(True).view("u4"))


@pytest.mark.parametrize("m", M)
def test_router(m):
    rng = np.random.default_rng(m)
    logits = rng.normal(size=(m, 128))
    logits[:, [31, 32]] = 10
    bias = np.zeros(128)
    for bad in ("none", "logit", "bias"):
        if bad == "logit":
            logits[0, 4] = np.nan
        if bad == "bias":
            bias[0] = np.inf
        good = np.isfinite(logits).all(1) & np.isfinite(bias).all()
        unbiased = 1/(1+np.exp(-logits))
        scores = unbiased+bias
        expected = np.argsort(-scores, kind="stable")[:, :8]
        expected[~good] = np.arange(8)
        chosen = []
        for r, row in enumerate(scores.copy()):
            for k in range(8):
                best = row.reshape(4, 32).max(0)
                winner = min(np.flatnonzero(row == best.max())) if good[r] else k
                chosen.append(winner)
                row[winner] = -np.inf
        ids = np.array(chosen).reshape(m, 8)
        np.testing.assert_array_equal(ids, expected)
        assert np.all(ids[good, :2] == [31, 32])
        prob = np.take_along_axis(unbiased, ids, 1)
        prob[~good] = np.nan
        prob = prob/(prob.sum(1, keepdims=True)+1e-20)*C.route_scale
        np.testing.assert_allclose(prob[good].sum(1), 2.5)
        assert np.isnan(prob[~good]).all()
        counts = np.bincount(chosen, minlength=128)
        starts = counts.cumsum()-counts
        inv = np.empty(8*m, int)
        lhs = np.empty_like(inv)
        for q in rng.permutation(8*m):
            e = chosen[q]
            inv[q] = starts[e]
            lhs[starts[e]] = q//8
            starts[e] += 1
        np.testing.assert_array_equal(np.sort(inv), np.arange(8*m))
        np.testing.assert_array_equal(lhs[inv], np.arange(8*m)//8)
        runs = [(e, min(8, n-j)) for e, n in enumerate(counts) for j in range(0, n, 8)]
        mapping = np.repeat(*zip(*runs))
        np.testing.assert_array_equal(mapping[inv], expected.ravel())
