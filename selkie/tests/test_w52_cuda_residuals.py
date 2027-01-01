"""Wave 52 CUDA residual contract and emitted source."""
from enum import Enum
from functools import cache
from itertools import product
import re
import sys
from types import SimpleNamespace

import pytest

from selkie import autodiff as ad
from selkie.backends.cuda_cute import bench_w52_l4 as bench
from selkie.backends.cuda_cute import train_emit as cuda
from selkie.contracts import VerificationError
from selkie.models import llama3_8b

SWI, RMS = "l0.swiglu", "l0.mlp_norm"
ONCE = "remat_once_transient"


class Action(Enum):
    REMAT = "REMAT_ONCE_TRANSIENT"


@cache
def _graph():
    spec = llama3_8b(layers=1, d_model=256, n_heads=4, kv_heads=2, head_dim=64,
                     ffn_dim=512, vocab=512)
    return ad.build_training_graph(spec, seq_len=8)


def _plan(actions, ids=(), codec="bf16"):
    remat = SimpleNamespace(op_actions=actions, recompute_op_ids=ids)
    return cuda.emit_cuda_training_plan(_graph(), remat, arch="sm89", codec=codec, pdl=False)


def test_production_codecs_and_keep():
    with pytest.raises(VerificationError, match="bf16 or fp8 training"):
        _plan({}, codec="fp16")
    for codec in ("bf16", "fp8"):
        plan = _plan({SWI: "KEEP"}, codec=codec)
        assert plan.remat_actions == ((SWI, "keep"),)
        assert next(d for d in plan.descriptors if d.op_id == SWI).remat_action == "keep"
        assert not plan.remat_ops and not plan.alias_proofs


@pytest.mark.parametrize("actions", [{SWI: ONCE, RMS: ONCE},
                                     ((SWI, Action.REMAT), (RMS, SimpleNamespace(value=ONCE)))])
def test_remat_once(actions):
    plan = _plan(actions, (SWI,))
    assert plan.remat_actions == ((SWI, ONCE), (RMS, ONCE))
    assert plan.remat_ops.count(SWI) == 1
    proof, = plan.alias_proofs
    assert proof.op_id == SWI and proof.in_place and proof.h_tmp_reused_for_rms
    assert proof.sources == ("l0.gate_proj", "l0.up_proj", "d.l0.swiglu")
    assert proof.destinations == ("d.l0.gate_proj", "d.l0.up_proj", SWI+".h_tmp")
    tape = {d.op_id: d for d in plan.descriptors}
    assert tape[SWI].op_kind == "swiglu_no_s"
    assert tape["bwd."+SWI].op_kind == "swiglu_bwd_emit_h"
    assert tape["remat."+RMS].op_kind == "rms_apply"
    assert "remat."+SWI not in tape
    for key in (SWI, "bwd."+SWI, "remat."+RMS):
        assert tape[key].remat_action == ONCE and tape[key].in_place_alias
    down = "bwd.l0.down_proj"
    dw = down+".dw.l0.down_proj.weight"
    assert not tape[dw].dw_fork
    start = list(tape).index(down)
    assert list(tape)[start:start+4] == [down, "bwd."+SWI, dw, "remat."+RMS]
    source = cuda.emit_cuda_training_source(plan)
    mask = re.search(r'char allow_alias\[\] = "([01]+)"', source).group(1)
    assert [k for k, bit in zip(tape, mask, strict=True) if bit == "1"] == ["bwd."+SWI, "remat."+RMS]
    assert not plan.stream_fuse_ops and not any(d.stream_fuse_async for d in plan.descriptors)


def test_other_action_uses_existing_replay():
    key = "l0.q_proj"
    plan = _plan({key: ONCE}, ids=("l0.k_proj",))
    remats = {d.op_id: d for d in plan.descriptors if d.phase == "remat"}
    assert set(remats) == {"remat."+key, "remat.l0.k_proj"}
    assert remats["remat."+key].remat_action == ONCE
    assert remats["remat.l0.k_proj"].remat_action == "recompute"


@pytest.mark.parametrize("actions,ids,reason", [
    ({SWI: "revolve_drop"}, (), "Revolve"),
    ({SWI: "offload_staged"}, (), "offload_staged"),
    ({SWI: "unknown"}, (), "unsupported CUDA RematAction"),
    ({SWI: "keep"}, (SWI,), "conflicts"),
    ({"bwd."+SWI: ONCE}, (), "unknown CUDA remat op_id"),
    (((SWI, ONCE), (SWI, ONCE)), (), "duplicate"),
    (((SWI,),), (), "invalid CUDA op_actions"),
])
def test_fail_closed(actions, ids, reason):
    with pytest.raises(VerificationError, match=reason):
        _plan(actions, ids)


def test_stream_fuse_async():
    for arch, m, f, drop in product(("sm80","sm_80","sm89","sm_89","sm_90","sm_100",
                                      "sm_103","sm_75","sm90","sm_86"), (0,1,2), (0,1), (False,True)):
        expected = m == 1 and f == 0 and arch in {"sm80","sm_80","sm89","sm_89"} and not drop
        assert cuda.can_stream_fuse_async(m_in=m, f_sfu=f, arch=arch, occupancy_drop=drop) is expected


def test_cuda_kernel_ordering_and_async_path():
    source = cuda.emit_cuda_training_source(_plan({SWI: ONCE, RMS: ONCE}))
    for name in ("swiglu_no_s", "swiglu_bwd_emit_h", "rms_apply"):
        body = source.split("void selkie_train_"+name+"(", 1)[1].split("\n}", 1)[0]
        assert "wait_dependency();" in body and "trigger_dependents();" in body
        assert source.index("void selkie_train_"+name) < source.index("__device__ float logit")
    assert "uint32_t(x) << 16" in source
    for src, name in ((source, "selkie_train_swiglu_bwd_emit_h"),
                      (bench._fp16_source(), "swiglu_bwd_emit_h_inplace")):
        kernel = src.split("void "+name+"(", 1)[1].split("\n}", 1)[0]
        assert "__restrict__" not in kernel
        last_read = max(kernel.index(f"({x}[i])") for x in ("gate","up","dh","dgate","dup","h_tmp"))
        assert last_read < min(kernel.index(f"{x}[i] =") for x in ("dgate","dup","h_tmp"))
        assert "beta_h ? hv + prev_h : hv" in kernel
        assert "selkie_check_inplace_alias(" in source
        prologue = src.split("auto issue =", 1)[1].split("auto mma_stage =", 1)[0]
        assert prologue.count("cp.async.cg.shared.global") == 4
        assert not re.search(r"\b[AB]\[|ld\.global|expf|swiglu|rms_apply|\*gptr", prologue)
    half = bench._fp16_source()
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in half
    assert "mma_stage_scalar" not in half
    steps = bench._schedule(bench.DEFAULT, bench.CAND)
    assert sum(op.name == "swiglu_bwd_emit_h_inplace" for op in steps) == 1
    assert sum(op.name == "rms_apply" for op in steps) == 1
    assert "torch" not in sys.modules and "mlx" not in sys.modules


def test_spill_parser_requires_every_entry():
    entry = "ptxas info : Compiling entry function 'a' for 'sm_89'\n"
    line = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
    first = entry + line
    second = entry.replace("'a'", "'b'")
    assert bench.check_zero_spills(first+second+line, ("a","b"))["all_zero"]
    bad = bench.check_zero_spills(first+second+line.replace("0 bytes spill loads", "4 bytes spill loads"))
    assert not bad["all_zero"] and bad["kernels"]["b"]["spill_loads"] == 4
    for log in ("", line, first, first+second, first+second+line+line):
        with pytest.raises(ValueError):
            bench.check_zero_spills(log, ("a","b"))
