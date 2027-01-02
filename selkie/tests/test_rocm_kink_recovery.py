"""gfx942 M4 decode, split-K, routed experts and cooperative attention."""

from dataclasses import replace
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from selkie.backends.rocm_hip import real_model as real
from selkie.backends.rocm_hip.graph_runner import validate_q4_arguments
from selkie.representation_contracts import canonical_q4_launch, q4_binding_digest
from selkie.tests.test_w71c_binding import MOE, _session, _weights
from selkie.tests.test_wave66a_rocm_kinks import _EMULATOR_STUB, _prepare_patched_hip


@pytest.fixture(autouse=True)
def default_flags(monkeypatch):
    for key in ("Q4_M4_MFMA", "Q4_M4_MODE", "Q4_M4_SPLITS", "Q4_M4_STREAM", "ATTN_M4_SPLITS", "GQA_B4_T4"):
        monkeypatch.delenv("GFX942_" + key, raising=False)
    monkeypatch.delenv("SELKIE_W71_BINDING", raising=False)


@pytest.mark.parametrize("m,split", [(1, 1), (2, 1), (4, 1), (8, 1), (4, 2), (4, 4)])
def test_vector_abi(m, split):
    q = canonical_q4_launch(m=m, n=4096, k=4096, tile_hint=m, split_k=split,
                            bindings_digest=q4_binding_digest("decode.0.o", variant=2))
    ptrs = [16, 32, 48, None, 64, 80] + ([96] if split > 1 else [])
    dims = [m, q.n, q.k, 1, 1, 1] + ([split] if split > 1 else [])

    def validate(p=ptrs, d=dims, launch=q, workspace=q.workspace_bytes):
        validate_q4_arguments(launch, p, d, workspace_bytes=workspace)

    validate()
    validate([*ptrs[:5], None, *ptrs[6:]], [*dims[:4], 0, 0, *dims[6:]])
    for i in range(len(ptrs)):
        bad = ptrs.copy()
        bad[i] = 16 if i == 3 else None
        with pytest.raises(ValueError):
            validate(p=bad)
    for i in range(len(dims)):
        bad = dims.copy()
        bad[i] += 1
        with pytest.raises(ValueError):
            validate(d=bad)
    for bad in (ptrs[:-1], ptrs + [None]):
        with pytest.raises(ValueError):
            validate(p=bad)
    for bad in (dims[:-1], dims + [0]):
        with pytest.raises(ValueError):
            validate(d=bad)
    # P1-2: reject wrong variant, mismatched op/batch, and misaligned pointers.
    for kw in (dict(variant=1), dict(variant=5), dict(op="decode.1.o"), dict(batch=m + 1)):
        with pytest.raises(ValueError):
            validate_q4_arguments(q, ptrs, dims, workspace_bytes=q.workspace_bytes, **kw)
    for idx, delta in ((0, 4), (1, 8), (2, 2), (4, 1), (5, 1), *(([(6, 8)] if split > 1 else []))):
        bad = ptrs.copy()
        bad[idx] += delta
        with pytest.raises(ValueError):
            validate(p=bad)
    if split > 1:
        for change in (dict(split_k=8), dict(n=4097), dict(bm=2), dict(expert_count=2), dict(k=4160)):
            with pytest.raises(ValueError):
                validate(launch=replace(q, **change))
        with pytest.raises(ValueError):
            validate(workspace=q.workspace_bytes - 1)


@pytest.mark.parametrize("model", real.MODELS)
@pytest.mark.parametrize("override", [None, 1, 2, 4])
def test_decode_split(model, override, monkeypatch):
    if override is not None:
        monkeypatch.setenv("GFX942_Q4_M4_SPLITS", str(override))
    checked = []

    def check(q, *args, **kwargs):
        validate_q4_arguments(q, *args, **kwargs)
        checked.append(q)

    monkeypatch.setattr(real, "validate_q4_arguments", check)
    session, calls = _session(model, 4)
    assert session._regime_solver.caps.cores == 304
    split = override or 1
    assert session.q4_partial_bytes == (4 * 4 * session.w.shape.d * split if split > 1 else 0)
    for name in (("o",) if model == MOE else ("o", "down")):
        key = f"decode.0.{name}"
        q = session.q4_launches[key]
        assert q.split_k == split
        assert q.kernel_key in calls
        if split > 1:
            assert q in checked and q.kernel_key == "q4_g64_gemv_m4_split"
            assert q.bm == q.tile_hint == 4
            assert calls[q.kernel_key][0][6] == session.q4_partial
            assert calls[q.kernel_key][1][6] == split
        else:
            assert q.kernel_key == "q4_g64_gemv_bf16" and q.bn == 2
        geom = session.launch_geometries[key]
        assert geom.cu_fill_fraction * geom.waves * session.cu_count == pytest.approx(q.n / 8 * split)
    if model == MOE:
        # DOWN is per route with K=768, folded into the direct expert dispatch.
        assert session.q4_launches["decode.0.down"].kernel_key == "moe_bf16_decode"


def test_split_m4_cache_key_and_geometry_separation(monkeypatch):
    """P1-1: split-K M4 launches separate cache_key and geometry digest across mode & stream."""
    monkeypatch.setenv("GFX942_Q4_M4_SPLITS", "4")
    keys, geoms = set(), set()
    for mode in ("2col", "1col", "w32"):
        for stream in ("0", "1"):
            monkeypatch.setenv("GFX942_Q4_M4_MODE", mode)
            monkeypatch.setenv("GFX942_Q4_M4_STREAM", stream)
            s, _ = _session("Qwen3-8B", 4)
            q = s.q4_launches["decode.0.o"]
            assert q.kernel_key == "q4_g64_gemv_m4_split" and q.split_k == 4
            keys.add(q.cache_key())
            geoms.add(s.launch_geometries["decode.0.o"].canonical_digest())
    assert len(keys) == 6 and len(geoms) == 6


def test_m4_cached_live_dispatch(monkeypatch):
    """Live MI300X default dispatches cached M4 GEMV unless GFX942_Q4_M4_STREAM=1."""
    caps = frozenset({"q4_g64_gemv_bf16_cached", "q4_g64_gemv_dual_cached", "q4_g64_gemv_qkv_cached"})
    s, calls = _session("Qwen3-8B", 4, caps=caps)
    assert "q4_g64_gemv_bf16_cached" in calls
    assert "q4_g64_gemv_dual_cached" in calls
    assert "q4_g64_gemv_qkv_cached" in calls
    assert s.q4_bindings["decode.0.o"].dispatch_kernel == "q4_g64_gemv_bf16_cached"
    monkeypatch.setenv("GFX942_Q4_M4_STREAM", "1")
    s_nt, calls_nt = _session("Qwen3-8B", 4, caps=caps)
    assert "q4_g64_gemv_bf16" in calls_nt and "q4_g64_gemv_bf16_cached" not in calls_nt
    assert s_nt.q4_bindings["decode.0.o"].dispatch_kernel == "q4_g64_gemv_bf16"


@pytest.mark.parametrize("batch", [1, 4, 8, 15, 16, 64])
def test_expert_solver(batch):
    session, calls = _session(MOE, batch)
    c = session.w.shape
    plan = session._regime_solver.solve(real.RegimeQuery(
        "moe_proj", batch, (c.f, c.f), c.d, "q4_g64", num_experts=c.experts, top_k=c.top))
    assert plan.mode == ("direct_indexed_simt" if batch in (1, 4) else "grouped_mma")
    grouped = plan.mode != "direct_indexed_simt"
    assert session.q4_launches["decode.0.gate"].grouped == grouped
    assert ("moe_bf16_grouped" if grouped else "moe_bf16_decode") in calls
    assert ("q4_g64_mfma_qkv" in calls) == (batch > 4)
    if grouped and batch < 16:
        geom = session.launch_geometries["decode.0.gate"]
        assert geom.atom_kind == "gemv"
        assert geom.cu_fill_fraction * geom.waves * session.cu_count == pytest.approx(batch * c.top * c.f / 16)


def test_solver_cu_count_and_fallback(monkeypatch):
    session, _ = _session(MOE, 4, cus=256)
    assert session._regime_solver.caps.cores == session.cu_count == 256
    vec = next(k for k in session._regime_solver.caps.kernels if k.symbol == "q4_g64_gemv_bf16")
    assert vec.bm_choices == (1, 4)
    # With fewer CUs the unsplit grid already covers the device.
    small, _ = _session(MOE, 4, cus=120)
    assert small.q4_launches["decode.0.o"].split_k == 1
    monkeypatch.setattr(real, "BatchRegimeSolver", None)
    for batch in (1, 4, 8, 15, 16):
        session, calls = _session(MOE, batch)
        assert session._regime_solver is None
        assert ("moe_bf16_grouped" in calls) == (batch >= 16)
        assert "q4_g64_gemv_m4_split" not in calls
    monkeypatch.setenv("GFX942_Q4_M4_SPLITS", "2")
    assert _session(MOE, 4)[1]["q4_g64_gemv_m4_split"][1][6] == 2


@pytest.mark.parametrize("model", real.MODELS)
@pytest.mark.parametrize("batch,flags", [(1, 0), (4, 0), (16, 4), (64, 2)])
def test_live_attention(model, batch, flags, monkeypatch):
    monkeypatch.setenv("SELKIE_W71_BINDING", "0")
    combined, loop = "gqa_decode_attn_w71b_bf16", "hip_loop_attention_w71b"
    if batch == 64 and model != MOE:
        flags = 0
    session, calls = _session(model, batch, caps=(combined, loop))
    assert not session.w71_binding and not session.capabilities
    assert calls[combined][1][7:] == [session.splits, flags]
    assert session.splits == {1: 64, 4: 32, 16: 8, 64: 1}[batch]
    assert session.attn_binding.reduce_kernel == ("none" if batch == 64 else "attn_reduce_coop")
    seen = {}
    session.driver.launch = lambda op, p, d, *_: seen.update({op: d})
    session.forward(False, loop=(256, 512, 768))
    assert seen[loop][7:] == [session.splits, flags]
    seen.clear()
    session.forward(True)
    assert combined not in seen and loop not in seen


def test_live_attention_fallbacks(monkeypatch):
    monkeypatch.setenv("SELKIE_W71_BINDING", "0")
    caps = {"gqa_decode_attn_w71b_bf16"}
    s, calls = _session(MOE, 4, caps=caps, w71_binding=False)
    assert not s._live_caps and "gqa_decode_attn_bf16" in calls
    s, calls = _session(MOE, 4, caps=caps)
    seen = []
    s.driver.launch = lambda op, *_: seen.append(op)
    s.forward(False, loop=(256, 512, 768))
    assert "hip_loop_attention" in seen
    monkeypatch.setenv("GFX942_ATTN_M4_SPLITS", "48")
    s, calls = _session(MOE, 4, caps=caps)
    assert calls["gqa_decode_attn_bf16"][1][7:] == [48]
    weights = _weights(MOE)
    weights.variant = 1
    s, _ = _session(MOE, 4, caps=caps, weights=weights)
    assert not s._live_caps and s._regime_solver is None


def test_m4_register_budget(tmp_path):
    """Check both cache policies in the compiled device image without a GPU."""
    hipcc = shutil.which("hipcc")
    if not hipcc:
        pytest.skip("hipcc unavailable for gfx942 register counts")
    source = Path(real.__file__).with_name("gfx942_kernels.hip")
    output = tmp_path / "m4.s"
    subprocess.run([hipcc, "--offload-arch=gfx942", "--offload-device-only", "-O3", "-std=c++17",
                    "-x", "hip", "-S", source, "-o", output], check=True)
    seen = set()
    for name, body in re.findall(r"\.amdhsa_kernel\s+(\S+)\s+(.*?)\.end_amdhsa_kernel",
                                 output.read_text(), re.S):
        # Itanium template arguments <2, Dual, Stream>.
        match = re.search(r"q4_g64_gemv_m4_flatILi2ELb([01])ELb([01])E", name)
        if match:
            dual, stream = map(int, match.groups())
            seen.add((dual, stream))
            vgprs = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", body)
            assert vgprs and int(vgprs[1]) <= (168 if dual else 128), (name, body)
            assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", body), (name, body)
    assert seen == {(0, 0), (0, 1), (1, 0), (1, 1)}


def test_wave64_kernels(tmp_path):
    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("Linux g++ required for the pthread Wave64 emulator")
    hip = _prepare_patched_hip(tmp_path)
    source = tmp_path / "kink.cpp"
    source.write_text(_EMULATOR_STUB + f'\n#include "{hip}"\n' + _CASES)
    binary = tmp_path / "kink"
    subprocess.run([compiler, "-std=c++20", "-O1", "-pthread", "-fno-strict-aliasing",
                    "-ffp-contract=off", "-no-pie", "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all", source, "-o", binary], check=True)
    env = os.environ.copy()
    if not Path(f"/proc/{os.getpid()}/task").is_dir():
        env["LSAN_OPTIONS"] = env.get("LSAN_OPTIONS", "") + ":detect_leaks=0"
    subprocess.run([binary], check=True, timeout=180, env=env)


_CASES = r"""
using namespace transformer;
using std::vector;
using B = vector<bf>;

// Dyadic operands keep the reference exact even on the longest K stripe.
struct Weights {
    vector<u32> words;
    vector<Q4Params<__half>> meta;
    Weights(int count, unsigned seed) : words(count / 8), meta(count / 64) {
        for (unsigned i = 0; i < words.size(); ++i) words[i] = mix_bits(i, seed);
        for (unsigned i = 0; i < meta.size(); ++i)
            meta[i] = {__half((1 + i % 3) / 128.f), __half((int(i % 5) - 3) / 64.f)};
    }
    Panel panel() {
        return {reinterpret_cast<uint4 *>(words.data()), reinterpret_cast<__half *>(meta.data()), nullptr};
    }
    double dot(const B &x, int row, int col, int k) const {
        double sum = 0;
        for (int i = 0; i < k; ++i) {
            int j = col * k + i;
            auto pair = meta[j / 64];
            int q = (words[j / 8] >> (4 * (j % 8))) & 15;
            sum += mat_f32(x[row*k+i]) * (double(pair.scale) * q + double(pair.offset));
        }
        return sum;
    }
};

B input_bf(int n) {
    B x(n);
    for (int i = 0; i < n; ++i) x[i] = mat_bf16((int(mix_bits(i, 42) % 15) - 7) / 32.f);
    return x;
}

template<bool Stream>
void m4(int k, bool special = false) {
    constexpr int n = 2, count = 4 * n;
    B x = input_bf(4*k), res = input_bf(count), out(count), dual(count);
    Weights gate(n*k, 22), up(n*k, 33);
    if (special) {
        x[0] = 0x7fc1;
        x[k] = 0x7f80;
        x[2*k] = 0xff80;
        for (auto w : {&gate, &up})
            for (auto &pair : w->meta) pair.offset = __half(0.125f);
    }
    auto act = reinterpret_cast<const uint4 *>(x.data());
    run_cta(64, [&] {
        q4_g64_gemv_m4_flat<2, false, Stream>(act, gate.panel().words, gate.meta.data(),
            nullptr, nullptr, out.data(), res.data(), n, k);
        q4_g64_gemv_m4_flat<2, true, Stream>(act, gate.panel().words, gate.meta.data(),
            up.panel().words, up.meta.data(), dual.data(), nullptr, n, k);
    });
    for (int i = 0; i < count; ++i) {
        double g = gate.dot(x, i/n, i%n, k), u = up.dot(x, i/n, i%n, k);
        assert(out[i] == mat_bf16(float(g + mat_f32(res[i]))));
        assert(dual[i] == mat_bf16(float(g / (1. + std::exp(-g)) * u)));
    }
    for (int splits : {2, 4}) {
        if (k % (64 * splits)) continue;
        vector<float> tmp(count * splits, NAN);
        B joined(count);
        for (int s = 0; s < splits; ++s)
            run_cta(64, [&] {
                q4_g64_gemv_m4<64, 2, Stream>(x.data(), gate.panel(), tmp.data(), nullptr,
                                               n, k, k / (32 * splits), false);
            }, dim3(0, s, 0), dim3(1, splits));
        run_cta(256, [&] {
            q4_m4_split_reduce(tmp.data(), joined.data(), res.data(), count, splits, true);
        });
        assert(joined == out);
    }
}

void down_grid() {
    alignas(16) uint4 buf[8] = {};
    void *p[] = {buf, buf, buf, nullptr, buf, buf, buf};
    for (auto flag : {"0", "1"}) {
        setenv("GFX942_Q4_M4_STREAM", flag, 1);
        assert(q4_m4_load_policy([](auto policy) { return int(decltype(policy)::value); }) == flag[0] - '0');
    }
    unsetenv("GFX942_Q4_M4_STREAM");
    for (int splits : {1, 2, 4}) {
        int dims[] = {4, 4096, 12288, 1, 1, 1, splits};
        size_t idx = g_launches.size();
        auto op = splits == 1 ? "q4_g64_gemv_bf16" : "q4_g64_gemv_m4_split";
        assert(launch(op, nullptr, p, dims, nullptr, 2) == hipSuccess);
        assert(g_grids.at(idx).x == 512 && g_grids[idx].y == unsigned(splits) && g_blocks[idx].x == 256);
        assert(g_launches.size() == idx + (splits == 1 ? 1 : 2));
        if (splits > 1) {
            assert(g_launches.back() == "q4_m4_split_reduce");
            for (int k = 64; k < 64 * splits; k *= 2) {
                dims[2] = k;
                assert(launch(op, nullptr, p, dims, nullptr, 2) == hipErrorInvalidValue);
            }
        }
    }
}

void attention() {
    constexpr int splits = 32, heads = 128;
    vector<float4> tmp(heads * splits * 33);
    vector<u64> out(heads * 32), ref(heads * 32);
    int pos = 511;
    Context ctx{1, 32, 8, 512, 0, &pos};
    void *p[] = {tmp.data(), tmp.data(), tmp.data(), out.data(), &pos, tmp.data()};
    size_t idx = g_launches.size();
    assert(launch_attention_w71b<true>(nullptr, p, ctx, 4, splits, 0) == hipSuccess);
    assert(g_launches.size() == idx + 2);
    assert(g_launches[idx].find("attn_split_v2<4>") != std::string::npos);
    assert(g_grids[idx].x == 32 && g_grids[idx].y == splits && g_blocks[idx].x == 64);
    assert(g_launches.back().find("attn_reduce_coop<4>") != std::string::npos);
    assert(g_grids.back().x == heads && g_grids.back().y == 4 && g_blocks.back().x == 256);
    for (unsigned h : {0u, 127u}) {
        for (int s = 0; s < splits; ++s) {
            auto src = tmp.data() + (h * splits + s) * 33;
            src[0] = {float((s * 7) % 13) / 4, float(s % 6), 0, 0};
            for (int j = 1; j <= 32; ++j)
                src[j] = {float(j + s), float(j - 40), 0.25f * s, float(h + j)};
        }
        run_cta(64, [&] { attn_reduce(tmp.data(), ref.data(), splits); }, dim3(h, 0, 0));
        for (unsigned c = 0; c < 4; ++c)
            run_cta(256, [&] { attn_reduce_coop<4>(tmp.data(), out.data(), splits); },
                    dim3(h, c, 0), dim3(heads, 4));
        for (unsigned i = h * 32; i < (h + 1) * 32; ++i)
            for (int shift = 0; shift < 64; shift += 16)
                assert(std::abs(int(bf(out[i] >> shift)) - int(bf(ref[i] >> shift))) <= 1);
    }
}

void experts(int m) {
    constexpr int e = 2, top = 2, d = 64;
    int routes = m * top;
    vector<int> ids(routes);
    for (int r = 0; r < routes; ++r) ids[r] = (r + r / top) % e;
    B x = input_bf(m*d), active(routes*d), out(m*d);
    vector<float> probs(routes, 0.5f), partial(routes*d, NAN);
    Weights gate(e*d*d, 7), up(e*d*d, 9), down(e*d*d, 13);
    auto off = moe_group_offsets(routes, e);
    vector<uint4> ws(off.total_bytes / 16);
    void *p[] = {x.data(), ids.data(), probs.data(), gate.words.data(), up.words.data(), down.words.data(),
                 active.data(), partial.data(), out.data(), nullptr, gate.meta.data(), up.meta.data(),
                 down.meta.data(), ws.data()};
    int dims[] = {m, e, top, d, d, 2, int(off.total_bytes)};
    size_t idx = g_launches.size();
    assert(launch_experts_grouped<true>(nullptr, p, dims) == hipSuccess);
    assert(g_launches.size() == idx + 4 && g_launches[idx] == "moe_group_build");
    for (int i : {1, 2}) {
        assert(g_launches[idx+i].find("experts_grouped_vec<16,") != std::string::npos);
        assert(g_blocks[idx+i].x == 256 && g_grids[idx+i].x == d/16);
    }
    auto w = moe_group_bind(ws.data(), off);
    run_cta(256, [&] {
        moe_group_build(ids.data(), routes, e, w.counts, w.offsets, w.route_order, w.tile_count, w.tiles);
    });
    for (int stage : {1, 2}) {
        dim3 grid = g_grids[idx+stage];
        for (unsigned t = 0; t < grid.y; ++t)
            for (unsigned b = 0; b < grid.x; ++b)
                run_cta(256, [&] {
                    if (stage == 1)
                        experts_grouped_vec<16, true, true>(x.data(), w.route_order, w.tile_count, w.tiles,
                            gate.panel(), up.panel(), active.data(), top, d, d);
                    else
                        experts_grouped_vec<16, false, true>(active.data(), w.route_order, w.tile_count, w.tiles,
                            down.panel(), Panel{}, partial.data(), top, d, d);
                }, dim3(b, t, 0), grid);
    }
    for (int r = 0; r < routes; ++r)
        for (int j = 0; j < d; ++j) {
            int col = ids[r] * d + j;
            double g = gate.dot(x, r/top, col, d), u = up.dot(x, r/top, col, d);
            assert(active[r*d+j] == mat_bf16(float(g / (1. + std::exp(-g)) * u)));
            assert(std::fabs(partial[r*d+j] - down.dot(active, r, col, d)) < 1e-6);
        }
}

int main() {
    for (int k : {64, 128, 256, 512, 2112, 4096, 12288, 14336}) {
        m4<false>(k);
        m4<true>(k);
    }
    m4<false>(4096, true);
    m4<true>(4096, true);
    down_grid();
    attention();
    experts(4);
    experts(15);
    shutdown_pool();
}
"""
