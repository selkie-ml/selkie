"""Graph pointer stability, dynamic visibility, and the private append ABI."""
from contextlib import closing
import ctypes as ct
from dataclasses import replace
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.cuda_cute import cascade_v3, pure_prefix_kernels as kernels
from selkie.backends.cuda_cute.pure_prefix import PrefixArena, PrefixEpisode, PrefixSessionSpec
from selkie.tests.test_w51_prefix_serve import model, plan, session


def test_verify_graph_dynamic_controls():
    with closing(PrefixArena(*model())) as arena:
        d = arena.driver
        h = arena.build([1, 2, 3, 4], namespace="a")
        digest = arena.prefix_digest(h)
        with closing(session(arena, h, p=4096, projection=12)) as ep:
            # Exercise warm-up before capture, including the padded lm_head.
            calls = []
            def gemm(*args, **kwargs):
                calls.append(d.capturing)
                return True
            d.blas = SimpleNamespace(gemm=gemm)
            stable = dict(ep.buf)
            for i in range(108):
                live = [(0, 1, 3, 4)[(i+b)%4] for b in range(2)]
                lengths = [i%10, (3*i)%9]
                plen = [1+i%4, 4-i%4]
                masks, positions = [], []
                for b, n in enumerate(live):
                    chain = (i//4+b)%2 == 0
                    start = plen[b]+lengths[b]
                    mask = [1, 3, 7, 15] if chain else [1, 3, 5, 13]
                    masks.extend(mask[:n]+[0]*(4-n))
                    positions.extend(start+x for x in ([0, 1, 2, 3] if chain else [0, 1, 1, 2]))
                ctrl = dict(plen=plen, slen_committed=lengths, active_m=live, tree_mask=masks)
                before = len(d.events)
                logits = ep.verify(np.arange(1, 9).reshape(2, 4), controls=ctrl, positions=positions)
                assert logits.shape == (2, 4, 37) and logits.dtype == np.float32
                events = d.events[before:]
                assert [e[0] for e in events] == (
                    ["write", "write"] + (["sync", "capture"] if not i else []) + ["replay", "read", "sync"])
                assert events[-3][1] is ep.graph and ep.buf == stable
                assert events[1] == ("write", stable["prefix_ctrl"],
                                     cascade_v3.pack_v3_controls(4, plen, lengths, live, positions, masks))
                slots = [(r+1, positions[r]) if r%4 < live[r//4] else (0, 0) for r in range(8)]
                assert events[0] == ("write", stable["slot"],
                                     b"".join(struct.pack("<ii", *slot) for slot in slots+[(0, 0)]*4))
                assert events[-2] == ("read", stable["logits"], 8*ep.vocab_pad*4)
                assert ep.committed_lengths == [0, 0]
            assert calls == [False, True]
            telemetry = ep.prefix_telemetry()
            assert (telemetry["captures"], telemetry["recaptures"], telemetry["replays"]) == (1, 0, 108)
            assert telemetry["output_dtype"] == "fp16" and telemetry["partial_stride"] == 132
            assert telemetry["partial_bytes"] > 0 and telemetry["source_key"].startswith("cascade-v3:")
            assert all(info["local_size_bytes"] == 0 for info in telemetry["kernel_attributes"].values())
            launch = [op for op in ep.graph if op[0].startswith("selkie_cascade_v3_")]
            assert len(launch) == ep.cfg.layers*2
            ctrl_ptrs = [stable["prefix_ctrl"]+ep.layout[k]
                         for k in ("plen", "slen", "active_m", "tree_mask", "positions")]
            for j, (name, ptrs, dims, grid, block, smem) in enumerate(launch):
                desc = ep.desc["kernels"][j%2]
                assert (name, grid, block, smem) == tuple(desc[k] for k in (
                    "name", "grid", "block", "dynamic_smem_bytes"))
                assert ptrs == (stable["q"], *arena.prefix_ptrs(h, j//2), *ep._private(j//2),
                                *ctrl_ptrs, stable["prefix_partial"], stable["context"])
                assert dims == (2, 4, h.length, 16, 0)
            assert arena.prefix_digest(h) == digest


def test_step_replay_and_module_specializations():
    with closing(PrefixArena(*model())) as arena:
        h = arena.build([2, 4], namespace="test")
        d = arena.driver
        with (closing(session(arena, h, m=1, p=4096, projection=4)) as first,
              closing(session(arena, h, m=1, p=4096, projection=4, cascade_output_dtype="fp32",
                              exact_pv=False, sanitize_poison=False, p2_variant="simt_direct")) as other):
            assert first.desc["p2_variant"] == "tc_keystripe"
            assert other.desc["p2_variant"] == "simt_direct" and not other.desc["exact_pv"]
            assert first.desc["source_key"] != other.desc["source_key"]
            for i, ep in enumerate((first, other, first)):
                ctrl = dict(plen=[1, 2], slen_committed=[i, i], active_m=[1, 0], tree_mask=[1, 0])
                assert ep.step([5, 6], controls=ctrl, positions=[2+i, 3+i]).shape == (2,)
                assert ep.committed_lengths == [i+1, i]
                assert d.events[-2] == ("read", ep.buf["token"], 8)
                assert sum(k[0] == "prefix_fp32_to_out" for k in ep.graph) == (
                    ep.cfg.layers if ep is other else 0)
                for k in ep.desc["kernels"]:
                    assert d.functions[k["name"]] is ep._functions[k["name"]]
            with closing(session(arena, h, m=1, p=4096, projection=4)) as same:
                assert same._functions == first._functions
            assert sum(e[0] == "compile" for e in d.events) == 3


def test_per_stream_prefix_planes_and_validation():
    args = model()
    with closing(PrefixArena(*args)) as arena:
        a, b = (arena.build([1, i], namespace="a") for i in (2, 3))
        spec = PrefixSessionSpec(plan(), (a, b), 8, 8)
        with closing(PrefixEpisode(*args, arena, spec)) as ep:
            for i in range(ep.cfg.layers):
                for ptr in ep._prefix[i]:
                    for j, handle in enumerate((a, b)):
                        addr = ptr+j*ep.P*arena.row_bytes
                        assert ct.string_at(addr, 512) == ct.string_at(arena.prefix_ptrs(handle, i)[0], 512)
            assert ep.S == ep.desc["max_suffix_len"] == 12
            ctrl = dict(plen=[2]*2, slen_committed=[0]*2, active_m=[4]*2, tree_mask=[1, 3, 5, 9]*2)
            for edit in (dict(plen=[3, 1]), dict(active_m=[5, 0]), dict(slen_committed=[9, 0]),
                         dict(tree_mask=[3]*8)):
                with pytest.raises(ValueError):
                    ep.verify([[1]*4]*2, controls=ctrl | edit, positions=[1]*8)
            for tokens, pos in (([1]*8, [0]*8), ([[37]*4]*2, [0]*8), ([[1]*4]*2, [0]*7)):
                with pytest.raises(ValueError):
                    ep.verify(tokens, controls=ctrl, positions=pos)
            assert ep.captures == 0
        for bad in (replace(spec, projection_rows=4), replace(spec, suffix_capacity=13),
                    replace(spec, projection_rows=9), replace(spec, handles=()),
                    replace(spec, handles=(a, arena.build([2], namespace="other")))):
            with pytest.raises(ValueError):
                PrefixEpisode(*args, arena, bad)


def test_source_guards_and_kernel_attributes():
    for bf16 in (True, False):
        src = kernels.source(128, bf16)
        append = src.split("void prefix_qknorm_rope_private_append(")[1].split("\n}")[0]
        assert all(word not in append for word in ("pk", "pv", "plen", "prefix"))
        for word in ("active_m[b]", "slen[b]", "b>=batch", "m>=live", "t>=S", "size_t", "b*S+t"):
            assert word in append
        assert "__shfl_xor_sync(0xffff,a0,8,16)" in src and "__fadd_rn(y,x)" in src
    d, c, *_ = model()
    attrs = []
    d.lib.cuFuncSetAttribute = lambda *args: attrs.append(args) or 0
    desc = cascade_v3.lower_prefix_tree_plan_v3(plan(), arch="sm103", input_dtype="fp16",
                                                p1_kv_tile=32)
    functions, _ = kernels.compile_prefix_module(d, c, False, desc)
    kernel, = desc["kernels"]
    assert kernel["dynamic_smem_bytes"] > 0
    assert attrs == [(functions[kernel["name"]], 8, kernel["dynamic_smem_bytes"])]
    d, c, *_ = model()
    d.kernel_attributes = lambda *args: dict(local_size_bytes=16)
    with pytest.raises(RuntimeError, match="local memory"):
        kernels.compile_prefix_module(d, c, False)
