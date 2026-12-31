"""CPU checks of the actual shared Metal translation unit and serialized tapes."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from selkie.backends.metal4 import inkling_ms_spec_plan as spec
from selkie.backends.metal4.inkling_ms_spec_cascade_attn import small_m_strategy
from selkie.backends.metal4.inkling_ms_spec_gemv_sk import partial_workspace_bytes
from selkie.backends.metal4.inkling_ms_spec_glue_fuse import boundary_pre_policy, kernel_metadata
from selkie.backends.metal4.inkling_ms_spec_unified_gqa import unified_gqa_launch_specs
from selkie.backends.metal4.runner import plan_to_ext_specs
from selkie.lower.execution_plan import StorageClass
from contextlib import contextmanager
import math
import struct
from selkie.backends.metal4.runner import WipeReceipt


class _SpecRunner:
    """Record native requests and write only output triples and wipe acknowledgements."""

    def __init__(self):
        self.closed = False
        self.data = {}
        self.calls = []
        self.requests = []
        self.bad_row = self.corrupt = self.fail = None

    @contextmanager
    def open_episode(self, compiled, bindings):
        plan, = compiled.plans
        try:
            yield self
        finally:
            self.closed = True
            size = sum(s.nbytes for s in plan.slots if s.slot_id in plan.wipe_slots)
            self.wipe_receipt = WipeReceipt(plan.wipe_slots, True, True, size)

    def write_slot_bytes(self, slot, data):
        self.data[slot] = bytes(data)

    def read_slot_bytes(self, slot):
        return self.data[slot]

    def read_output(self):
        return self.data[1]

    def submit(self, m, rcb, *, plan_kind, sync, profile):
        assert m == 1 and sync and not self.closed
        self.calls.append(plan_kind)
        self.last_receipt = SimpleNamespace(kind=plan_kind, profile=profile)
        if plan_kind == self.fail:
            raise OSError("dispatch failed")
        if plan_kind in ("spec_wipe_slot", "spec_prefix_copy"):
            req = spec.SpecWipeCtrl.unpack(self.data[2])
            self.requests.append(req)
            if plan_kind == "spec_wipe_slot":
                self.data[2] = replace(req, verified_seq=req.wipe_seq,
                                       wipe_nonzero_u64=int(self.fail == "dirty")).pack()
        elif plan_kind not in ("spec_commit", "spec_pack_map162"):
            data = bytearray(self.data[1])
            live = struct.unpack_from("<I", data, 8)[0]
            for r in range(128):
                token = 31 + r if r < live else -1
                triple = (-1, math.nan, 1) if r == self.bad_row else (token, 0.5 if r < live else 0., 0)
                struct.pack_into("<ifI", data, 832 + 64*r + 28, *triple)
            if self.corrupt:
                struct.pack_into("<I", data, *self.corrupt)
            self.data[1] = bytes(data)

C = spec.InklingMSConfig()
OPTIONS = dict(max_ctx=4608, shared_prefix_cap=4096, nax_attn=True, moe_mode="map162")
WINNERS = {
    1: ("subsplit_8w_uint2", 16, True), 2: ("subsplit_4w", 24, True),
    4: ("uint2_16lpt", 24, True), 8: ("kv_shared_8w", 16, False),
}


@pytest.fixture(scope="module")
def plans():
    return spec.build_inkling_ms_spec_plans(C, **OPTIONS, include_commit_buf=True,
                                            suffix_kv=False, bma_head=True, nax_mxfp8=True)


def launches(plan):
    return [op for epoch in plan.epochs for op in epoch.ops]


def signatures(src):
    """Expand argument macros from this library, including nested LAYER and EXPERT."""
    macros = dict(re.findall(r"^#define (\w+) (.+)$", src, re.M))
    args = dict(re.findall(r"^#define (\w+)\(n,k\) (.+)$", src, re.M))
    kernels = re.findall(r"kernel void (\w+)\(([^{}]*?)\)\s*\{", src)
    assert len(kernels) == len(dict(kernels)) == src.count("kernel void ")
    result = {}
    for name, signature in kernels:
        for macro in ("ATTN", "EXPERT", "LAYER", "BASE"):
            signature = re.sub(rf"\b{macro}\b", macros[macro], signature)

        def expand(match):
            kind, var, i = match.groups()
            return re.sub(r"\bn\b", var, re.sub(r"\bk\b", i, args[kind]))

        signature = re.sub(r"\b(BF|FP|I8)\((\w+),(\d+)\)", expand, signature)
        params = re.findall(r"(\w+)\s*\[\[buffer\((\d+)\)\]\]", signature)
        assert len(params) == signature.count("[[buffer(")
        result[name] = [(key, int(i)) for key, i in params]
    return result


def check_library(plans):
    artifacts, buckets = plan_to_ext_specs((), named_plans=plans)
    src, = {k["source"] for k in artifacts.values()}
    assert len(buckets) == len(plans)
    assert "@" not in src and "$" not in src
    src = re.sub(r"//.*", "", src)
    for pattern in (r"\bstruct\s+(\w+)\s*\{", r"^#define (\w+)",
                    r"\binline\s+[\w<>, ]+?\s+(\w+\([^{}]*?\))\s*\{"):
        declarations = ["".join(s.split()) for s in re.findall(pattern, src, re.M)]
        assert declarations and len(set(declarations)) == len(declarations)
    # The common header intentionally overloads load4 for device and constant.
    helpers = Counter(re.findall(r"\binline\s+[\w<>, ]+?\s+(\w+)\(", src))
    assert {k: v for k, v in helpers.items() if v > 1} == {"load4": 2}
    extension = src[src.index("constant constexpr float UG_LOG2E"):]
    for var, struct in (("a", "Arena"), ("z", "Visit"), ("ctl", "SpecCtrl")):
        body = re.search(rf"struct {struct} \{{([^}}]*)\}};", src)[1]
        used = set(re.findall(rf"\b{var}\.(\w+)", extension))
        assert used and not used.difference(re.findall(r"\b\w+\b", body))
    abi = signatures(src)
    assert all(k["name"] == name and name in abi for name, k in artifacts.items())
    slots = next(iter(plans.values()))[0].slots
    for kind, (plan,) in plans.items():
        assert plan.slots == slots and 6 in plan.wipe_slots
        for op in launches(plan):
            params = abi[op.kernel_id]
            assert [i for _, i in params] == [b.arg_index for b in op.bindings] == list(range(len(params)))
            assert min(op.grid) >= 1 and max(op.threads) <= 1024
            kernel = op.kernel_id
            role = "gate" if "gate" in kernel else "down"
            visit = re.match(r"v(\d+)_", op.op_id)
            if visit:
                layer = C.visits[int(visit[1])]
            for (param, _), b in zip(params, op.bindings):
                slot = slots[b.slot_id].name
                if visit and "." in slot:
                    assert slot.startswith(f"{layer}.")
                if param == "ctl":
                    assert b.slot_id == (2 if op.kernel_id == "ms_prefix_copy" else 1)
                elif param in ("a", "tmp", "parts", "sq_part"):
                    assert b.slot_id == 6 and bool(b.byte_offset) == (param != "a")
                elif param == "z":
                    assert slot == "visits" and b.byte_offset == 128*int(op.op_id.split("_")[0][1:])
                elif param in ("priv", "cache", "prefix"):
                    shared = param == "prefix" and kind.endswith("_shared")
                    assert slot == ("shared_" if shared else "") + ("kv_slid" if C.sliding(layer) else "kv_glob")
                elif param == "matrix":
                    assert slot.endswith(".dyn_proj" if layer in C.dynamic_conv_layers else ".attn_norm")
                elif param in ("proj", "taps", "history", "scale", "os", "qgain", "rgain"):
                    expected = {"proj": "rel_proj", "history": "conv_hist", "scale": "o_scale",
                                "os": "o_scale", "qgain": "q_gain", "rgain": "rel_gain"}
                    assert slot.split(".")[-1] == expected.get(param, param)
                elif param in ("wq", "wk", "wv"):
                    assert slot.endswith("."+param[1]+("_row" if "gemv" in op.kernel_id else ""))
                elif param in ("sq", "sk", "sv"):
                    if op.kernel_id == "ms_glue_oproj_raw_conv_res":
                        assert slot in ("oproj_sk1", "oproj_sk8")
                    else:
                        assert slot.endswith("."+param[1]+"_scale")
                elif param == "bias":
                    assert slot.endswith(".conv_bias" if "conv" in op.kernel_id or "post_qkv" in op.kernel_id
                                         else ".bias")
                elif param.startswith("buf"):
                    assert b.slot_id == int(param[3:])
                elif param in ("gain", "query"):
                    assert slot.endswith("_norm" if param == "gain" else "_query")
                elif param == "w":
                    if "mix_" in kernel:
                        expected = "mix_down" if "mix_down" in kernel else "mix_up"
                    elif "oproj" in kernel:
                        expected = "o_row" if "gemv" in kernel else "o"
                    elif "head" in kernel or "router" in kernel:
                        expected = "head" if "head" in kernel else "router"
                    else:
                        expected = role+"_w"
                    assert slot.split(".")[-1] == expected
                elif param == "scales":
                    assert slot.endswith(role+("_idx" if "s1_map" in kernel else "_s"))
                elif param == "outer":
                    expected = role+("_beta" if "s1_map" in kernel else "_g")
                    assert slot.endswith(".bias" if "mxfp8" in kernel else expected)
                elif param in ("s", "idx", "beta"):
                    assert slot.endswith(role+"_"+param)
                else:
                    expected = {"ctrl": "inkling_ms_wipe_ctrl", "emb": "embedding", "sw": "head_scale",
                                "slid": "kv_slid", "glob": "kv_glob", "hist": "conv_hist",
                                "shared_hist": "shared_conv_hist", "shared_slid": "shared_kv_slid",
                                "shared_glob": "shared_kv_glob", "pairs": "map162_pairs"}
                    assert slot == expected.get(param, param)
    return src


def test_combined_abi_and_wipe(plans):
    src = check_library(plans)
    assert "RMAX=128u" in src and "raw=float(a.raw_vec[r*D+j])" in src
    assert "sum+=partials[(ulong(h)*RMAX+r)*D+j]" in src
    plan, = plans["spec_r8_shared"]
    arena = int(re.search(r"sizeof\(Arena\)==(\d+)", src)[1])
    views = sorted({(b.byte_offset, b.nbytes) for op in launches(plan)
                    for b in op.bindings if b.slot_id == 6 and b.byte_offset})
    assert [size for _, size in views] == [8*24*16*520, partial_workspace_bytes(128, 8600, 2304),
                                          3*128*(2304//8)*4]
    end = arena
    for start, size in views:
        assert start >= end and start % 16 == 0
        end = start+size
    assert end <= plan.slots[6].nbytes
    assert src.count(f"j<{plan.slots[6].nbytes//8}ul;") >= 2
    assert all(s.storage is StorageClass.WEIGHT_RO and s.align >= 16 for s in plan.slots
               if s.name.endswith("_row") or s.name.startswith("oproj_sk"))
    for m in (16, 32, 64, 128):
        ops = launches(plans[f"spec_r{m}_shared"][0])
        assert any("nax_cascade" in op.kernel_id for op in ops)
        assert not any(op.kernel_id.startswith(("ms_glue", "w32_", "ms_unified")) for op in ops)


@pytest.mark.parametrize("m", WINNERS)
def test_winners(plans, m):
    winner = small_m_strategy(m, 4096, 256, 80)
    assert (winner.variant, winner.sk, winner.parallel_merge) == WINNERS[m]
    plan, = plans[f"spec_r{m}_shared"]
    ops = launches(plan)
    counts = Counter(op.kernel_id for op in ops)
    for stage in unified_gqa_launch_specs(m):
        selected = [op for op in ops if op.kernel_id == stage.kernel]
        assert len(selected) == 48 and stage.tg_bytes <= 4160
        assert all(op.grid == stage.grid and op.threads[0] == stage.threads
                   and op.bindings[-1].nbytes >= stage.partial_bytes for op in selected)
    for k in ("ms_save", "ms_restore", "ms_rot128_quant_i8", "ms_glue_router_split_e",
              "ms_oproj_raw", "ms_moe_raw", "ms_glue_attn_read_pair_slid_cse_t1024"):
        assert not counts[k]
    assert counts["ms_router_gemv"] == counts["ms_glue_router_top8_t8"] == 48
    assert counts["ms_glue_attn_read_norm_t1024"] == counts["ms_glue_mlp_read_norm_t1024"] == 24
    assert counts["ms_glue_read_pair_t1024"] == counts["ms_mix_down"] == 48
    assert counts["ms_glue_read_mix_down_t1024"] == 0
    assert counts["ms_glue_mix_up_sqpart"] == counts["ms_glue_norm_from_sqpart_t1024"] == 48
    assert counts["ms_glue_oproj_raw_conv_res"] == counts["ms_glue_moe_raw_conv_res"] == 48
    assert counts["w32_proj6_gemv_char4_c8_t256" if m == 1 else "w32_proj6_panel_sk2"] == 48
    assert counts["w32_combine_proj6_sk2"] == (0 if m == 1 else 48)
    assert counts["w32_oproj_gemv_int4_vec16_c4_t128" if m <= 2 else "w32_oproj_panel_sk8"] == 48
    assert counts["ms_activate_gu"] == 4
    assert counts["w32_nvfp4_gate_t64_col8"] == counts["w32_nvfp4_down_tight_t128"] == 44
    policy = boundary_pre_policy(C)
    assert policy.save_into_read_visit == 6
    assert tuple(int(op.op_id.split("_")[0][1:]) for op in ops
                 if op.kernel_id == "ms_glue_messages_pre") == policy.direct_pre_visits == (18, 30)
    meta = kernel_metadata(C)
    for index, op in enumerate(ops):
        if op.kernel_id.startswith("ms_glue_"):
            assert meta[op.kernel_id].tg_mem_bytes < 16384
            assert op.threads[0] == meta[op.kernel_id].threads
        if op.kernel_id == "ms_glue_read_pair_t1024":
            assert meta[op.kernel_id].tg_mem_bytes == 800
            layer = C.visits[int(op.op_id.split("_")[0][1:])]
            stage = {3: "attn", 1: "mlp"}[op.grid[0]]
            assert op.grid[1:] == (m, 1)
            assert [b.slot_id for b in op.bindings[:2]] == [1, 6]
            assert [plan.slots[b.slot_id].name for b in op.bindings[2:]] == [
                "visits", f"{layer}.{stage}_query"]
            down, up, norm = ops[index+1:index+4]
            assert down.kernel_id == "ms_mix_down" and down.grid == (8, m, op.grid[0])
            assert up.kernel_id == "ms_glue_mix_up_sqpart" and up.grid == (288, (m+3)//4, op.grid[0])
            assert norm.kernel_id == "ms_glue_norm_from_sqpart_t1024" and norm.grid == op.grid
            assert up.bindings[-1].byte_offset == norm.bindings[-1].byte_offset > 0
        if op.kernel_id.startswith("w32_"):
            assert op.tg_mem_bytes == 0
        if op.kernel_id.endswith("_raw_conv_res"):
            assert op.grid == (72, 1, 1)
            if "oproj" in op.kernel_id:
                assert plan.slots[op.bindings[7].slot_id].name == ("oproj_sk1" if m <= 2 else "oproj_sk8")
        if op.kernel_id.startswith("w32_nvfp4_") or op.kernel_id == "ms_activate_gu":
            assert op.grid[1] == 8*m
        if op.kernel_id == "ms_head_kt2":
            assert op.grid == ((C.vocab_size+63)//64, 1, 1)
        if op.kernel_id == "ms_pack":
            assert op.grid == (128, 1, 1)


def test_small_arena_and_projection_control():
    plans = spec.build_inkling_ms_spec_plans(C, **OPTIONS, max_batch=1)
    assert "RMAX=16u" in check_library(plans)
    names = {op.kernel_id for op in launches(plans["spec_r2_shared"][0])}
    assert {"w32_proj6_panel_sk2", "w32_combine_proj6_sk2", "w32_oproj_gemv_int4_vec16_c4_t128"} <= names
    for op in launches(plans["spec_r2_shared"][0]):
        if op.kernel_id == "w32_proj6_panel_sk2":
            assert op.grid == (135, 2, 1) and op.bindings[-1].nbytes >= 4 * 275_200
    for opts in (dict(use_w32_small_m=False), dict(chunk_prefill=True, include_commit_buf=True)):
        stock = spec.build_inkling_ms_spec_plans(C, **OPTIONS, max_batch=1, **opts)
        assert "spec_r8_shared" not in stock
        plan, = stock["spec_r16_shared"]
        assert "w32_" not in plan.kernels[0].msl_source
        assert not any(s.name.endswith("_row") for s in plan.slots)


def test_cert_accuracy_tapes():
    opts = dict(OPTIONS, suffix_kv=True, attn_suffix_max=256, bma_head=True, bma_groups=0,
                export_lse=True, unpadded_vocab_size=200058)
    ref = spec.build_inkling_ms_spec_plans(
        C, **dict(opts, nax_attn=False), max_batch=1, max_rows=16, use_w32_small_m=False)
    artifacts, _ = plan_to_ext_specs((), named_plans=ref)
    assert {"ms_glob_spec", "ms_sliding_spec"} <= artifacts.keys()
    assert "spec_r1_shared" not in ref and not any("nax_attn" in k for k in artifacts)
    for mode in ("scalar", "map162"):
        opts["moe_mode"] = mode
        stock = spec.build_inkling_ms_spec_plans(C, **opts, use_w32_small_m=False)
        current = spec.build_inkling_ms_spec_plans(C, **opts)
        assert current["spec_r128_shared"][0].epochs == stock["spec_r128_shared"][0].epochs
        if mode == "scalar":
            check_library(current)
            assert all("map162" not in op.kernel_id for op in launches(current["spec_r128_shared"][0]))


class RecordingRunner(_SpecRunner):
    def submit(self, *args, grid_overrides=None, **kwargs):
        self.overrides = grid_overrides
        super().submit(*args, **kwargs)


def test_control_and_native_dispatch(monkeypatch):
    runner = RecordingRunner()
    # Keep the real plan construction and override table. Skip only weight uploads.
    def compile_buckets(_, *, mode, named_plans):
        plan, = named_plans["spec_r16_shared"]
        return SimpleNamespace(plans=(replace(plan, slots=tuple(
            s for s in plan.slots if s.storage is not StorageClass.WEIGHT_RO)),))
    runner.compile_buckets = compile_buckets
    monkeypatch.setattr(spec, "weight_specs", lambda c: {})
    engine = spec.InklingMSpecEngine(SimpleNamespace(config=C), **OPTIONS, max_batch=1, runner=runner)
    with engine.open_episode() as ep:
        ep.set_shared_prefix(4096, [0])
        for m in WINNERS:
            for live in range(1, m+1):
                rows = [spec.SpecRow(4096+r, 2, 0, r, max(-1,r-1), max(-1,r-2), max(-1,r-3),
                                     anc_len=r+1, anc=tuple(range(r+1))+(0,)*(15-r)) for r in range(live)]
                ctrl = spec.build_spec_ctrl(m, [4096], rows, shared_prefix=4096, max_ctx=4608)
                assert spec.SpecCtrl.unpack(ctrl.pack()) == ctrl
                with pytest.raises(ValueError):
                    replace(ctrl, live_rows=m+1).pack()
                out = ep.verify_step(ctrl)
                assert runner.calls[-1] == f"spec_r{m}_shared" and out.out_token[live] == -1
                if live < m:
                    assert len(runner.overrides) == 96
                    assert all(grid[1] == 8*live for grid in runner.overrides.values())
                else:
                    assert runner.overrides is None
                    ep.verify_step(replace(ctrl, bucket_rows=16))
                    assert runner.calls[-1] == f"spec_r{m}_shared"
