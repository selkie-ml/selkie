"""CPU checks for offline gain folding, projection pricing and MLA reassociation."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

import selkie as sk
from selkie.algebra.layout import dequant_mma_ref
from selkie.contracts import VerificationError
from selkie.dsl import ObservableContract
from selkie.lower import fusion, fusion_cost as cost, joint_selection, prefusion as pre, template_compile
from selkie.lower.subgraph_ir import encode_codec
from selkie.models.llama import decoder_fixture
from selkie.numeric import bf16_fence_np, swar_e4m3fn_pack, swar_e4m3fn_unpack
from selkie.ops import OpKind
from selkie.pack import pack_q4_g64, unpack_q4_g64
from selkie.target import SYNTHETIC_M5U_PROFILE


TABLES = Path(sk.__file__).parent / "tables"
M5 = cost.M5_ULTRA_CARBON_REFERENCE
CONTRACT = ObservableContract("prefill_chunk", 4, finite_scope="declared")
BF16 = pre.GammaFoldPolicy("bf16", 1, "bf16", has_master_fp=True)
Q4 = pre.GammaFoldPolicy("q4_g64", 64, "float16", has_master_fp=True)
NV = pre.GammaFoldPolicy("nvfp4_e4m3fn", 16, "e4m3fn", has_master_fp=True)
MX = pre.GammaFoldPolicy("mxfp8", 32, "ue8m0", has_master_fp=True)
E8 = pre.GammaFoldPolicy("nvfp4_e8m0", 16, "e8m0", has_master_fp=True)
NORM = "l0.attention_norm"
BOUNDED = pre.BOUNDED_KL_PRECONDITION


def _readonly(a):
    a.flags.writeable = False
    return a


def _fixture(codec="bf16", gain=2.):
    spec = sk.llama3_8b(layers=1, d_model=64, n_heads=1, kv_heads=1, head_dim=64,
                        ffn_dim=128, vocab=128, codec=codec)
    rng = np.random.default_rng(11)
    gamma, *weights = spec.weight_packs[0].weights[:4]
    masters = {gamma.name: _readonly(np.broadcast_to(gain, gamma.shape).copy())}
    for w in weights:
        masters[w.name] = _readonly(rng.integers(-6, 7, w.shape).astype(float) / 32)
    return spec, dict(contract=CONTRACT, masters=masters, x_norm=rng.normal(size=(4, 64)))


@pytest.mark.parametrize("policy,codec", [
    (BF16, "bf16"), (NV, "nvfp4"), (Q4, "q4_g64"), (MX, "mxfp8")])
@pytest.mark.parametrize("gain", [-1., 1., -2., 2.])
def test_exact_gain(policy, codec, gain):
    spec, kw = _fixture(codec, gain)
    result = pre.fold_gamma(spec, NORM, policy=policy, **kw)
    if abs(gain) != 1 or codec == "q4_g64" and gain < 0:
        assert result is None
        return
    assert result.report.summary.scale_exp_ok
    assert len(result.replacements) == 4
    for name, new in result.replacements:
        old = kw["masters"][name]
        assert not new.flags.writeable and not np.shares_memory(old, new)
        if old.ndim == 1:
            assert (new == 1).all() and (old == gain).all()
            continue
        np.testing.assert_array_equal(new, old * gain)

        def project(x, w):
            if codec == "bf16":
                codes = bf16_fence_np(w).view(np.uint32) >> 16
                return dequant_mma_ref(x, codes, codec)
            if codec in ("nvfp4", "mxfp8"):
                codes, scales = encode_codec(w, codec)
                return dequant_mma_ref(x, codes, codec, scales)
            # The layout oracle has no affine bias input.
            return x @ unpack_q4_g64(*pack_q4_g64(w)).astype(float).T

        x = kw["x_norm"]
        np.testing.assert_array_equal(project(x * gain, old), project(x, new))


def test_exact_proofs():
    legal = pre.check_rewrite_legality
    opts = dict(group_size=32, gain_power_of_two=True, gain_group_constant=True)
    assert not legal("static_gamma_fold", **opts, scale_exp_ok=True, symmetric=True)[0]
    opts["unit_magnitude"] = True
    assert not legal("static_gamma_fold", **opts)[0]
    assert legal("static_gamma_fold", **opts, scale_exp_ok=True, symmetric=True)[0]
    assert legal("static_gamma_fold", group_size=1, scale_dtype="float32", gain_power_of_two=True,
                 scale_exp_ok=True, unit_magnitude=True)[0]
    for changes in (dict(gain_group_constant=False), dict(gain_power_of_two=False),
                    dict(scale_exp_ok=False), dict(codec="mxfp8"), dict(codec="q4_g64")):
        assert not legal("static_gamma_fold", **(dict(opts, scale_exp_ok=True, symmetric=True)
                                                | changes))[0]


@pytest.mark.parametrize("bounded", [False, True])
def test_report_replay_and_tampering(bounded):
    spec, kw = _fixture(gain=np.linspace(.9, 1.1, 64) if bounded else -1.)
    if bounded:
        assert pre.fold_gamma(spec, NORM, policy=BF16, **kw) is None
        kw["precondition"] = BOUNDED
    result = pre.fold_gamma(spec, NORM, policy=BF16, **kw)
    assert result and len(result.report.metrics) == 3
    opts = dict(contract=CONTRACT, allow_static_gamma_fold=True, gamma_reports=(result.report,))
    plan = pre.build_prefusion_plan(spec, **opts)
    pre.verify_prefusion(spec, plan)
    inventory = plan.variant_choices if bounded else plan.applied_rewrites
    row, = (r for r in inventory if r.rule == "static_gamma_fold")
    assert len(row.op_ids) == 4 and row.mode == ("variant" if bounded else "commit")
    assert row.fidelity is (pre.BOUNDED_KL_0P1 if bounded else pre.FidelityTier.EXACT_0ULP)
    with pytest.raises(VerificationError):
        pre.build_prefusion_plan(spec, **(opts | dict(allow_static_gamma_fold=False)))
    for bad in (replace(plan, allow_static_gamma_fold=False),
                replace(plan, gamma_reports=(replace(result.report, metrics=()),))):
        with pytest.raises(VerificationError):
            pre.verify_prefusion(spec, replace(bad, digest=pre.prefusion_digest(bad)))
    if bounded:
        assert not pre.check_rewrite_legality(row, established=replace(
            BOUNDED, observations=BOUNDED.observations | {"bitwise"}), contract=CONTRACT)[0]
        assert not pre.check_rewrite_legality(row, established=BOUNDED)[0]
    else:
        assert dict(row.metadata)["unit_magnitude"]
        bad = replace(row, metadata=tuple((k, False if k == "unit_magnitude" else v)
                                          for k, v in row.metadata))
        assert not pre.check_rewrite_legality(bad)[0]
        altered = replace(plan, applied_rewrites=tuple(bad if r is row else r for r in inventory))
        with pytest.raises(VerificationError):
            pre.verify_prefusion(spec, replace(altered, digest=pre.prefusion_digest(altered)))


@pytest.mark.parametrize("gain,x0,weight", [(2.**-126, 2.**-9, 2.**126), (2.**127, 4., 2.**-127)])
def test_activation_range_blocks_exact_gain(gain, x0, weight):
    spec, kw = _fixture(gain=gain)
    x = np.ones((4, 64), np.float32)
    x[:, 0] = x0
    x /= np.sqrt(np.mean(x*x, axis=1, keepdims=True) + 1e-5)
    kw["x_norm"] = x
    w = np.zeros((64, 64))
    w[0, 0] = weight
    for name in tuple(kw["masters"])[1:]:
        kw["masters"][name] = _readonly(w.copy())
    with np.errstate(over="ignore"):
        original = bf16_fence_np(x[:, 0] * gain) * weight
    folded = bf16_fence_np(x[:, 0]) * (gain * weight)
    assert np.all(original != folded)
    assert pre.fold_gamma(spec, NORM, policy=BF16, **kw) is None


@pytest.mark.parametrize("offset,gamma", [(1., -1. + 2.**-10), (1024., -512.)])
def test_stored_norm_gain_and_neutral_offset(offset, gamma):
    spec, kw = _fixture(gain=gamma)
    visit, = spec.visits
    norm, *ops = visit.ops
    norm = replace(norm, attrs=tuple((dict(norm.attrs) | {"scale_offset": offset}).items()))
    spec = replace(spec, visits=(replace(visit, ops=(norm, *ops)),))
    # Either the source gain or the intended neutral replacement rounds to zero.
    assert 0. in bf16_fence_np(np.array([gamma, 1. - offset])) + offset
    assert pre.fold_gamma(spec, NORM, policy=BF16, **kw) is None
    assert pre.fold_gamma(spec, NORM, policy=BF16, precondition=BOUNDED, **kw) is None


def test_repeated_gain_and_offset():
    spec, kw = _fixture()
    visit, = spec.visits
    norm, *ops = visit.ops
    norm = replace(norm, attrs=tuple(dict(dict(norm.attrs), group_size=16, scale_offset=1.).items()))
    pack, head = spec.weight_packs
    gamma, *weights = pack.weights
    spec = replace(spec, visits=(replace(visit, ops=(norm, *ops)),),
                   weight_packs=(replace(pack, weights=(replace(gamma, shape=(16,)), *weights)), head))
    g = np.tile([.5, 1., 2., 4.], 4)
    kw["masters"][gamma.name] = _readonly(g - 1)
    result = pre.fold_gamma(spec, NORM, policy=BF16, precondition=BOUNDED, **kw)
    assert (result.replacements[0][1] == 0).all()
    for name, w in result.replacements[1:]:
        np.testing.assert_array_equal(w, kw["masters"][name] * np.tile(g, 4))


def test_master_and_codec_barriers():
    spec, kw = _fixture(gain=1.)
    assert pre.fold_gamma(spec, NORM, policy=replace(BF16, has_master_fp=False), **kw) is None
    assert pre.fold_gamma(spec, NORM, policy=NV, **kw) is None
    w = "l0.q_proj.weight"
    kw["masters"][w] = kw["masters"][w].copy()
    assert pre.fold_gamma(spec, NORM, policy=BF16, **kw) is None
    kw["masters"][w] = kw["masters"]["l0.k_proj.weight"]
    assert pre.fold_gamma(spec, NORM, policy=BF16, **kw) is None
    spec, kw = _fixture("q4_g64", np.linspace(1., 1.01, 64))
    assert pre.fold_gamma(spec, NORM, policy=Q4, precondition=BOUNDED, **kw) is None
    spec, kw = _fixture("nvfp4", np.linspace(1., 1.01, 64))
    assert pre.fold_gamma(spec, NORM, policy=E8, precondition=BOUNDED, **kw) is None
    scaled = replace(NV, tensor_scale=2.)
    # Rounding this ramp to stored BF16 pushes two consumers over the KL limit.
    assert pre.fold_gamma(spec, NORM, policy=scaled, precondition=BOUNDED, **kw) is None
    spec, kw = _fixture("nvfp4", 1.007)
    result = pre.fold_gamma(spec, NORM, policy=scaled, precondition=BOUNDED, **kw)
    assert result.report.policy.tensor_scale == 2.
    for name, w in result.replacements[1:]:
        np.testing.assert_array_equal(w, kw["masters"][name] * 1.0078125)
    for dr in (3., np.nextafter(3., 4.)):
        ok, _ = pre.check_rewrite_legality(
            "static_gamma_fold", fidelity=pre.BOUNDED_KL_0P1, mode="variant", contract=CONTRACT,
            required=BOUNDED, established=BOUNDED, codec=E8.fmt, scale_dtype=E8.scale_dtype,
            metrics=(pre.GammaMetrics(0., 1.),), group_size=16, sign_pos=True,
            has_master_fp=True, max_group_dr=dr)
        assert ok == (dr <= 3.)


def test_row_scales_calibration_only():
    spec, kw = _fixture("fp8_e4m3fn", np.linspace(1., 1.01, 64))
    p = pre.GammaFoldPolicy("fp8_e4m3fn", 64, "float32", has_master_fp=True)
    assert pre.fold_gamma(spec, NORM, policy=p, precondition=BOUNDED, **kw) is None
    rows = {k: (abs(w).max(1) / 448).astype(np.float32)
            for k, w in kw["masters"].items() if w.ndim == 2}
    result = pre.fold_gamma(spec, NORM, policy=p, row_scales=rows, precondition=BOUNDED, **kw)
    assert result is None
    w = kw["masters"]["l0.q_proj.weight"]
    m, = pre.calibrate_gamma(replace(p, fmt="fp8_e4m3fnuz"), kw["x_norm"], w, np.ones(64),
                             row_scales=(abs(w).max(1) / 240).astype(np.float32))
    assert m.excess_mbpb == m.direct_mbpb == 0.


def test_fp8_fold_cannot_store_replacement_scales():
    spec, kw = _fixture("fp8_e4m3fn", 2.)
    p = pre.GammaFoldPolicy("fp8_e4m3fn", 64, "float32", has_master_fp=True)
    w = np.zeros((64, 64))
    w[:, 0] = 448.
    rows = {}
    for name in tuple(kw["masters"])[1:]:
        kw["masters"][name] = _readonly(w.copy())
        rows[name] = np.ones(64, np.float32)
    assert swar_e4m3fn_unpack(swar_e4m3fn_pack(2 * w))[0, 0] == 448.
    assert pre.fold_gamma(spec, NORM, policy=p, row_scales=rows, **kw) is None
    assert pre.fold_gamma(spec, NORM, policy=p, row_scales=rows, precondition=BOUNDED, **kw) is None


def test_fanout_and_alias_closure():
    spec, kw = _fixture()
    visit, = spec.visits
    norm, q, *rest = visit.ops
    name, = q.weights

    def refused(s, **changes):
        assert pre.fold_gamma(s, NORM, policy=BF16, precondition=BOUNDED, **(kw | changes)) is None

    for contract in (replace(CONTRACT, values=((NORM, 1),)), replace(CONTRACT, aliases=((NORM, 1),)),
                     replace(CONTRACT, trainable=(name,)), replace(CONTRACT, finite_scope="all")):
        refused(spec, contract=contract)
    for kind in (OpKind.KVQuantCommit, OpKind.ElementwiseAct):
        op = next(o for o in rest if o.op is kind)
        extra = replace(op, inputs=(NORM, *op.inputs[1:]))
        refused(replace(spec, visits=(replace(visit, ops=tuple(
            extra if o is op else o for o in visit.ops)),)))
    embed, = spec.pre_ops
    refused(replace(spec, pre_ops=(replace(embed, weights=(name,)),)))
    pack, head = spec.weight_packs
    for a, b in ((name, "embed_tokens"), ("embed_tokens", name)):
        packs = tuple(replace(p, weights=tuple(replace(w, tied_to=b) if w.name == a else w
                                               for w in p.weights)) for p in (pack, head))
        refused(replace(spec, weight_packs=packs))
    for attr in ("rot128", "bf16_before_scale", "defer_peak", "sticky_round", "gate"):
        bad = replace(norm, attrs=tuple((dict(norm.attrs) | {attr: True}).items()))
        refused(replace(spec, visits=(replace(visit, ops=(bad, q, *rest)),)))


def _sample(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(64, 512))
    x /= np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    w = rng.normal(0., 1. / np.sqrt(512), size=(256, 512))
    return rng, x, _readonly(w)


@pytest.mark.parametrize("policy,spread,excess,direct", [
    (Q4, 1.15, .36113071, 8.63356278), (E8, 3., .74924747, 17.93830517),
    (NV, 2., .32898474, 12.88367318)])
def test_seed_5(policy, spread, excess, direct):
    rng, x, w = _sample(5)
    g = np.exp(rng.uniform(size=512) * np.log(spread))
    g /= np.sqrt(np.mean(g * g))
    g *= 2
    groups = g.reshape(-1, policy.group_size)
    assert (groups.max(1) / groups.min(1)).max() <= spread
    safe, outlier = pre.calibrate_gamma(policy, np.stack((np.zeros_like(x), x)), w, g)
    assert safe.admitted and not outlier.admitted
    assert outlier.excess_mbpb == pytest.approx(excess, abs=1e-8)
    assert outlier.direct_mbpb == pytest.approx(direct, abs=1e-8)
    print(policy.fmt, outlier)


def test_last_consumer_and_slice_can_veto_entire_fold():
    rng, x, w = _sample(5)
    g = np.exp(rng.uniform(size=512) * np.log(2.))
    g /= np.sqrt(np.mean(g * g))
    g *= 2
    spec = sk.llama3_8b(layers=1, d_model=512, n_heads=4, kv_heads=4, head_dim=64,
                        vocab=256, ffn_dim=512, codec="nvfp4")
    gamma, q, k, v = spec.weight_packs[0].weights[:4]
    masters = {gamma.name: _readonly(g), q.name: _readonly(np.zeros_like(w)),
               k.name: _readonly(np.zeros_like(w)), v.name: w}
    opts = dict(masters=masters, policy=NV, precondition=BOUNDED, contract=CONTRACT)
    assert pre.fold_gamma(spec, NORM, x_norm=np.zeros_like(x), **opts)
    slices = np.stack((np.zeros_like(x), x))
    assert pre.fold_gamma(spec, NORM, x_norm=slices, **opts) is None
    masters[v.name] = _readonly(np.zeros_like(w))
    assert pre.fold_gamma(spec, NORM, x_norm=slices, **opts)


def test_negative_excess_and_threshold():
    rng, x, w = _sample(20261231)
    rng.integers(-1, 2, size=8)
    rng.integers(-1, 3, size=512)
    for ratio in (1, 2, 4, 8, 16, 32):
        g = rng.normal(1., .15, size=512).clip(.05)
        if ratio > 1:
            g[rng.choice(512, size=10, replace=False)] = ratio
    metric, = pre.calibrate_gamma(NV, x, w, g)
    print("outlier 32", metric)
    assert metric.admitted and metric.excess_mbpb == pytest.approx(-13.41666, abs=.00001)
    assert metric.direct_mbpb == pytest.approx(43.149, abs=.00001)
    for value in (np.nextafter(.1, 0.), .1, np.nextafter(.1, 1.), np.inf, np.nan):
        assert pre.GammaMetrics(value, 50.).admitted == (value <= .1)


def test_unrepresentable_nvfp4_scale():
    spec, kw = _fixture("nvfp4")
    # A 5/64 block peak is rounded differently on either side of the
    # E4M3FN subnormal boundary when the tensor is doubled.
    kw["masters"]["l0.v_proj.weight"] = _readonly(np.full((64, 64), 5 / 64))
    assert pre.fold_gamma(spec, NORM, policy=NV, **kw) is None


def test_catalog_and_overrides():
    path = TABLES / "m5_ultra_metal4_v1.json"
    raw = json.loads(path.read_text())
    load = cost.load_fusion_cost_profile_from_table
    assert load(path) == load(raw) == M5
    assert M5.matrix_tops == 132.3 and M5.matrix_source == "catalog_bf16"
    assert (M5.raw_barrier_us, M5.war_barrier_us, M5.issue_us) == (2.7925, 2.08, .1536)
    assert cost.load_fusion_cost_profile(SYNTHETIC_M5U_PROFILE).matrix_tops == 24.
    with pytest.raises(ValueError):
        load(dict(raw, sku="unknown"))
    raw["fusion_cost_v1"] = {"matrix_tops": 42}
    assert load(raw).matrix_tops == 42
    row = raw["runtimes"]["m4_direct"]
    row["fusion_cost_v1"] = {"matrix_tops": 17}
    p = load(raw)
    assert p.matrix_tops == dict(p.matrix_tops_by_dtype)["bf16"] == 17
    assert p.matrix_source == "overlay"
    row["fusion_cost_v1"]["matrix_tops"] = 0
    with pytest.raises(ValueError):
        load(raw)


@pytest.mark.parametrize("table,rate", [
    ("m5_ultra_metal4_v1", 132.3), ("nvidia_sm89", 121.),
    ("nvidia_sm103_mig1g", 239.76482410697835), ("amd_gfx942_mi300x", 599.7445136062564)])
def test_matrix_rates(table, rate):
    p = cost.load_fusion_cost_profile_from_table(TABLES / (table + ".json"))
    print(p.sku, p.matrix_tops, p.matrix_tops_by_dtype, p.matrix_source)
    assert cost.matrix_tops_for(p) == dict(p.matrix_tops_by_dtype)["bf16"] == p.matrix_tops == rate
    assert cost.matrix_tops_for(p, "float32") == cost.matrix_tops_for(p, "f32") == p.vector_tflops
    fp = cost.KernelFootprint(4 * p.n_cores, 128, 0, 0, 0, 0, 0, 1e9, True)
    for dtype, tops in p.matrix_tops_by_dtype:
        body = cost.estimate_kernel_body_us(replace(fp, math_dtype=dtype), p)
        assert body == pytest.approx(1e3 / (tops * cost.compute_occupancy(fp, p).occupancy_fraction))
    if "sm103" in table:
        assert cost.matrix_tops_for(p, "fp4") > cost.matrix_tops_for(p, "fp8") > rate
        full = cost.load_fusion_cost_profile_from_table(TABLES / (table + ".json"),
                                                       sku="b300_288gb_sm103")
        print(full.sku, full.matrix_tops, full.matrix_tops_by_dtype, full.matrix_source)
        assert full.matrix_tops == cost.matrix_tops_for(full) == 1575.
        assert cost.matrix_tops_for(full, "fp4") > cost.matrix_tops_for(full, "fp8") > full.matrix_tops


@pytest.mark.parametrize("d,n,k,bpe", [
    (4096, 4096, 1024, 2.), (2048, 4096, 512, .5), (2048, 4096, 512, .5625)])
def test_qkv_m5_grid(d, n, k, bpe):
    widths = n, k, k
    sizes = tuple(int(d * w * bpe) for w in widths)
    for m in (2**i for i in range(15)):
        x = 2 * m * d
        read = x / (M5.l2_gbs if x <= M5.l2_bytes else M5.dram_read_gbs)

        def body(width):
            memory = read + d * width * bpe / M5.dram_read_gbs + m * width * 2 / M5.dram_write_gbs
            return max(memory / 1000, 2 * m * d * width / 132.3e6)

        decision = cost.select_qkv(M5, m, d, n, k, sizes)
        assert decision.baseline_us == pytest.approx(sum(map(body, widths)) + 2 * M5.issue_us)
        assert decision.candidate_us == pytest.approx(body(sum(widths)))
        assert decision.choice == "split"
        assert decision == cost.select_qkv(replace(M5, raw_barrier_us=100), m, d, n, k, sizes)
    p = replace(M5, issue_us=8.)
    decision = cost.select_qkv(p, 1, d, n, k, sizes)
    assert decision.choice == "fused"
    assert cost.select_qkv(p, 1, d, n, k, sizes, noise_us=decision.saving_us).choice == "split"
    with pytest.raises(ValueError):
        cost.select_qkv(p, 0, d, n, k, sizes)


@pytest.mark.parametrize("builder", [sk.llama3_8b, sk.qwen3_30b_a3b])
def test_fusion_traces_qkv(builder):
    spec = builder(layers=1)
    contract = replace(CONTRACT, n=32, streams=2)
    plan = pre.build_prefusion_plan(spec, contract=contract)
    weights = [w for w in spec.weight_packs[0].weights if w.name.endswith(
        (".q_proj.weight", ".k_proj.weight", ".v_proj.weight"))]
    sizes = tuple(map(fusion._weight_nbytes, weights))
    q, k, _ = weights
    for p in (M5, replace(M5, issue_us=10.)):
        graph = fusion.fuse_model(spec, prefusion=plan, cost_guided=True, cost_profile=p,
                                  discover_clusters=False, proof_carrying_verify=True)
        decision = cost.select_qkv(p, 64, q.shape[1], q.shape[0], k.shape[0], sizes)
        (_, accepted, delta, _), = (r for r in graph.cost_decisions if r[0] == "l0.q_proj")
        assert accepted == (decision.choice == "fused")
        assert delta == pytest.approx(-decision.saving_us)
        if accepted:
            region = next(r for r in graph.ops if r.fused_id == "l0.q_proj")
            assert tuple(t.name for t in region.outputs) == ("l0.q_proj", "l0.k_proj", "l0.v_proj")
    refused = fusion.fuse_model(spec, prefusion=plan, cost_guided=True, discover_clusters=False,
                                cost_profile=replace(p, max_regs_per_thread=8))
    assert any(name == "l0.q_proj" and not ok and "regs" in reason
               for name, ok, _, reason in refused.cost_decisions)


def test_explicit_joint_cost(monkeypatch):
    spec = decoder_fixture(layers=1)
    p = replace(M5, issue_us=7.)
    profile = SYNTHETIC_M5U_PROFILE
    report = fusion.estimate_model_cache_pressure(spec, profile)
    regions = fusion.fuse_model(spec).ops
    select = joint_selection.select_joint
    assert select(regions, profile, report, cost_profile=p) != select(regions, profile, report)
    calls = []

    def capture(*args, cost_profile):
        calls.append(cost_profile)
        return select(*args, cost_profile=cost_profile)

    monkeypatch.setattr(joint_selection, "select_joint", capture)
    prepared = template_compile.prepare_fusion(spec, optimize=True, contract=CONTRACT, cost_profile=p,
                                              allow_static_gamma_fold=True)
    assert prepared.selection and calls == [p]
    assert prepared.prefusion_plan.allow_static_gamma_fold
    pre.verify_prefusion(spec, prepared.prefusion_plan)


def test_mla_crossover():
    h, dc, dn, dr, dv = 32, 512, 128, 64, 128
    width = dn + dv
    crossover = h * dc * width / (h * width - dc)
    asymptote = dc * width / (2 * dc - width)
    print("BS*", crossover, "asymptote", asymptote)
    assert crossover == pytest.approx(546.1333333333333)
    assert asymptote == pytest.approx(170.66666666666666)

    def select(s, q, cache, **kw):
        return cost.select_mla(M5, 1, s, q, h, dc, dn, dr, dv, cache=cache, **kw)

    for bpe in (1, 2, 4):
        savings = [select(s, 1, "both", bpe=bpe).saving_us for s in (128, 546, 547, 1024)]
        assert savings == sorted(savings) and savings[1] < 0 < savings[2]
    assert select(547, 1, "both").choice == "expanded"
    assert select(2048, 1, "both").choice == "absorb"
    assert select(2048, 1, "expanded").choice == "expanded"
    assert select(2048, 32, "both").choice == "expanded"
    assert [select(2048, q, "latent").choice for q in (1, 64, 160, 171, 256)] == [
        "absorb", "absorb", "absorb", "expand_latent", "expand_latent"]
    with pytest.raises(ValueError):
        select(2048, 1, "unknown")


def test_cliff_keeps_incumbent():
    base = cost.KernelFootprint(160, 128, 16384, 32, 0, 0, 0, 1, True)
    cliff = cost.check_residency_cliff(base, replace(base, tg_mem_bytes=24576), M5)
    assert cliff.crossed_cliff
    mla = cost.select_mla(M5, 1, 2048, 1, 32, 512, 128, 64, 128, cache="both", residency=cliff)
    qkv = cost.select_qkv(replace(M5, issue_us=10.), 1, 64, 64, 64, (8192,) * 3, residency=cliff)
    assert mla.saving_us > 1 and mla.choice == "expanded"
    assert qkv.saving_us > 1 and qkv.choice == "split"


def mla_identity_reference(qn, qr, c, kr, uk, uv, *, fold_rope=False, latent_dtype=np.float32):
    """One head, output-major projections. Split the sequence reduction four ways."""
    if fold_rope or uk.shape != (qn.shape[-1], c.shape[-1]) or qr.shape[-1] != kr.shape[-1]:
        raise ValueError("decoupled RoPE channels cannot be absorbed")
    if latent_dtype != qn.dtype or latent_dtype not in (np.float32, np.float64):
        raise ValueError("FP32_REASSOC requires full precision latent partials")
    rotary = qr @ kr.T
    scale = 1 / np.sqrt(float(qn.shape[-1] + qr.shape[-1]))
    causal = np.arange(len(c)) > np.arange(len(c) - len(qn), len(c))[:, None]

    def probabilities(content):
        scores = (content + rotary) * qn.dtype.type(scale)
        scores[causal] = -np.inf
        p = np.exp(scores - scores.max(-1, keepdims=True))
        return p / p.sum(-1, keepdims=True)

    expanded = probabilities(qn @ (c @ uk.T).T) @ (c @ uv.T)
    p = probabilities((qn @ uk) @ c.T)
    partials = [a @ b for a, b in zip(np.split(p, 4, axis=1), np.split(c, 4))]
    latent = np.sum(partials, axis=0, dtype=latent_dtype)
    assert latent.dtype == latent_dtype
    return expanded, latent @ uv.T


def _mla_inputs(rng, q):
    # All four heads read the same latent cache and decoupled rotary keys.
    c, kr = rng.normal(size=(512, 128)), rng.normal(size=(512, 64))
    for _ in range(4):
        yield (rng.normal(size=(q, 32)), rng.normal(size=(q, 64)), c, kr,
               rng.normal(size=(32, 128)) / np.sqrt(128), rng.normal(size=(32, 128)) / np.sqrt(128))


def test_mla_guards():
    inputs = tuple(map(bf16_fence_np, next(_mla_inputs(np.random.default_rng(0), 1))))
    with pytest.raises(ValueError, match="RoPE"):
        mla_identity_reference(*inputs, fold_rope=True)
    with pytest.raises(ValueError, match="FP32_REASSOC"):
        mla_identity_reference(*inputs, latent_dtype=np.float16)


@pytest.mark.parametrize("q", [1, 64, 256])
def test_mla_identity(q):
    rng = np.random.default_rng(17)
    err, ulp, kl = 0., 0, 0.

    def log_softmax(x):
        x = x.astype(np.float64)
        x -= x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))

    for data in _mla_inputs(rng, q):
        a, b = mla_identity_reference(*data, latent_dtype=np.float64)
        err = max(err, abs(a - b).max())
        inputs = tuple(map(bf16_fence_np, data))
        a, b = map(bf16_fence_np, mla_identity_reference(*inputs))
        diff = abs((a.view(np.int32) >> 16) - (b.view(np.int32) >> 16))
        ulp = max(ulp, diff.max())
        la, lb = map(log_softmax, (a, b))
        kl = max(kl, 372.70415 * (np.exp(la) * (la - lb)).sum(-1).mean())
    print("MLA", q, err, ulp, kl)
    assert err <= 1e-12 and ulp <= 2 and kl < .01
