"""Grouped decode ABI checks and dense source snapshots."""
from dataclasses import replace
from hashlib import sha256
from inspect import signature
import sys

import pytest

from selkie.backends.cuda_cute import cascade_attn, emit
from selkie.lower import gqa_flash_decode as gqa
from selkie.lower import prefix_tree as pt


def prefix(*, p=4096, window=None, splits=1, **kwargs):
    return pt.plan_tree([-1], [0], [0], p, window, splits, profile=pt.B300_MIG1G,
                        H=32, KV=8, D=128, batch_size=4, **kwargs)


def ir(plan=None, dtype="bf16"):
    return gqa.GQAFlashDecodeIR(4, 1, 8, 4, 128, 128, gqa.Disjoint(None, None),
                                gqa.KVCodec(dtype), capacity=4096, prefix_plan=plan,
                                window=plan.window or 0 if plan else 0,
                                q_dtype=dtype if plan else "fp32")


def schedule(request):
    return gqa.select_split_kv(request, gqa.b300_mig_resources())


@pytest.mark.parametrize("sk,key,source", [
    (1, "e197c361983a7df295ca73afa14b40ad4488d7c8cba369c8d045c7b4c2f3f86f",
     "567b504e3eac01dc7935c7b73fbe5d93e99b293db8331e34940d0e93e2ee0549"),
    (4, "ccb2dfb91120a0f10ba545e365135aadaafa61110c9adcb4fbafd0a029aa72e0",
     "cc4e0e2c64ad86a8de9d97609a6736493f1b9ddbd1ba7abd5dc0e876097e9ca9"),
])
def test_dense_snapshots(sk, key, source):
    s = gqa.SplitKVSchedule(sk, 4, "direct" if sk == 1 else "split", direct_write=sk == 1,
                            workspace_bytes=0 if sk == 1 else 4 * 32 * sk * 520)
    assert gqa.compile_cache_key(ir(), s, arch="sm103") == key
    assert sha256(emit.emit_grouped_flash_decode(ir(), s, arch="sm103").encode()).hexdigest() == source


@pytest.mark.parametrize("p,sk,route,entries", [
    (0, 1, "direct", 1), (4096, 1, "cascade", 2), (4096, 4, "cascade", 2),
])
def test_segmented_dispatch(p, sk, route, entries):
    plan = prefix(p=p, splits=sk)
    request = ir(plan)
    s = schedule(request)
    assert s.route == route and s.split_k == sk
    desc = emit.lower_grouped_prefix_decode(request, s, arch="sm103")
    assert desc == cascade_attn.lower_prefix_tree_plan(plan, arch="sm103")
    assert desc["route"] == plan.mode and len(desc["kernels"]) == entries
    assert s.workspace_bytes == desc["partial_bytes"] == (4 * 32 * sk * 520 if p else 0)
    assert desc["source_key"] and all(k["name"] in desc["source"] for k in desc["kernels"])
    assert desc["source"] == emit.emit_grouped_flash_decode(request, s, arch="sm_103a")


@pytest.mark.parametrize("edit", [
    dict(q_dtype="fp32"), dict(q_dtype="fp16"), dict(out_dtype="bf16"), dict(window=64),
    dict(ring_capacity=1), dict(sink=0.), dict(n_sink_tokens=1), dict(gate=True),
    dict(layout="paged", paged_kv=gqa.PagedKV(16, 16)), dict(layout="BHSD"),
    dict(kv_source=gqa.ConcatAliased(None, None, 128)), dict(logit_scale=.25),
    dict(kv_codec=gqa.KVCodec("bf16", k_scale=2)), dict(kv_codec=gqa.KVCodec("bf16", v_scale=.5)),
    dict(kv_codec=gqa.KVCodec("bf16", scale_kind="head")), dict(batch=1), dict(m_tokens=2),
    dict(h_kv=4), dict(group_size=8), dict(d_v=64), dict(d_k=64),
])
def test_incompatible_bindings(edit):
    request = ir(prefix())
    with pytest.raises(ValueError):
        emit.emit_grouped_flash_decode(replace(request, **edit), schedule(request), arch="sm103")


def test_invalid_plan_or_schedule():
    request = ir(prefix())
    s = schedule(request)
    for wrong in (replace(s, split_k=2), replace(s, workspace_bytes=s.workspace_bytes - 1),
                  replace(s, route="split")):
        with pytest.raises(ValueError):
            emit.emit_grouped_flash_decode(request, wrong, arch="sm103")
    for plan in (replace(prefix(), mode=pt.FLAT_FALLBACK), replace(prefix(), z_tiles=0), prefix(p=0)):
        with pytest.raises(ValueError):
            emit.emit_grouped_flash_decode(ir(plan), s, arch="sm103")
    with pytest.raises(ValueError):
        emit.emit_grouped_flash_decode(request, s, arch="sm103", pdl_overlap=True)


def test_static_specializations_and_runtime_data():
    base = prefix(window=64)
    fixed = schedule(ir(base))

    def key(plan, controls=None):
        return gqa.compile_cache_key(ir(plan), fixed, arch="sm103", controls=controls)

    ctrl = pt.PrefixTreeControlIO(1, (64,)*4, (0,)*4, (1,)*4, (1,)*4)
    assert key(base) == key(replace(base, positions=(17,), control_io=ctrl),
                            gqa.DecodeControls(plen_ptr=1, pos_ptr=123, active_m_ptr=3, tree_ptr=4))
    assert key(base) != key(prefix(window=128))
    assert key(base) != key(replace(base, abi_version=3))
    assert key(prefix()) != key(prefix(splits=4))
    assert key(prefix()) != key(prefix(canon_lo=32))
    v3 = prefix(policy=pt.CascadePolicy("bf16_tc", "decode"))
    assert key(v3) != key(replace(v3, policy=replace(v3.policy, kernel_path="fp16_tc")))
    assert key(v3) != key(replace(v3, policy=replace(v3.policy, workload="verify")))

    def multilevel(cut):
        bands = (pt.PrefixBand(0, 4, 0, cut, 0), pt.PrefixBand(0, 4, cut, 4096, 1))
        return prefix(cascade_levels=3, bands=bands)

    a, b = multilevel(512), multilevel(1024)
    assert a.mode == b.mode == pt.TWO_STAGE_CASCADE and key(a) != key(b)
    assert a.abi_version == 3 and a.prefix_partial_bytes == 2 * 4 * 32 * 130 * 4
    assert schedule(ir(a)).workspace_bytes == 2 * 4 * 32 * 132 * 4


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_v3_binding_contract(dtype, monkeypatch):
    plan = prefix(policy=pt.CascadePolicy(dtype + "_tc", "decode"), splits=4)
    request = ir(plan, dtype)
    s = schedule(request)
    if "abi" not in signature(cascade_attn.lower_prefix_tree_plan).parameters:
        with pytest.raises(NotImplementedError, match="ABI v3"):
            emit.emit_grouped_flash_decode(request, s, arch="sm103")
    else:
        desc = emit.lower_grouped_prefix_decode(request, s, arch="sm103")
        assert desc["abi"] == 3
        records = plan.batch_size * plan.bucket_m * plan.n_heads * plan.splits
        assert s.workspace_bytes == records * (plan.head_dim + 4) * 4
        assert s.workspace_bytes >= desc["partial_bytes"]

    def lowering(bound, *, arch, abi, input_dtype):
        assert bound is plan and arch == "sm103" and abi == 3 and input_dtype == dtype
        return dict(abi=3, route=plan.mode, partial_bytes=plan.prefix_partial_bytes, source="prefix + merge",
                    source_key="test", kernels=[dict(name="prefix"), dict(name="merge")])

    monkeypatch.setattr(cascade_attn, "lower_prefix_tree_plan", lowering)
    assert emit.emit_grouped_flash_decode(request, s, arch="sm103") == "prefix + merge"


def test_framework_free():
    assert "torch" not in sys.modules and "mlx" not in sys.modules
