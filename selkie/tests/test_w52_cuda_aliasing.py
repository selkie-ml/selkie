"""Pure legality checks plus verified graph schedules and CPU certificate."""
from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from selkie import autodiff as ad
from selkie.backends.cuda_cute import bench_w52_l4 as bench
from selkie.backends.cuda_cute import train_emit as cuda
from selkie.models import llama3_8b


SPANS = ((0,512), (512,512), (1024,512))
check = cuda.check_bijective_inplace_legality


def test_exact_alias():
    proof = check(src_spans=SPANS, dst_spans=SPANS, live_spans=((1536,256),),
                  src_shapes=((16,16),)*3, use_count={"g":1, "u":1, "dh":1})
    assert proof.in_place and proof.fallback_reason is None
    assert check(src_spans=((2,4),(6,4),(10,4)), alignment=2).in_place
    assert check(destinations=("g","u","dh")).in_place


@pytest.mark.parametrize("source", ("g", "u", "dh"))
def test_multiple_readers(source):
    counts = dict.fromkeys(("g","u","dh"), 1)
    counts[source] = 2
    assert not check(use_count=counts).in_place
    del counts[source]
    assert not check(use_count=counts).in_place


@pytest.mark.parametrize("options", [
    dict(src_spans=((0,512),(256,512),(1024,512))),
    dict(dst_spans=((0,768),(512,512),(1024,512))),
    dict(dst_spans=((0,512),(512,512),(512,512))),
    dict(live_spans=((511,2),)), dict(live_spans=((1024,512),)),
    dict(live_spans=((1535,2),)), dict(dst_spans=SPANS[::-1]),
    dict(src_storage=("a","a","b")), dict(dst_storage=("a","b","a")),
    dict(live_storage=("dh",)),
    dict(destinations=("dg","du","du")), dict(sources=("g","g","dh")),
    dict(destinations=("u","g","dh")), dict(mapping_matches=False),
    dict(src_spans=((2,256),(512,512),(1024,512))), dict(alignment=1),
    dict(dst_spans=((0,510),(512,512),(1024,512))),
    dict(src_shapes=((512,),)*3), dict(dst_shapes=((1,), (1,), (2,))),
    dict(dst_dtypes=("bf16","fp16","bf16")), dict(src_dtypes=("fp16","bf16","fp16")),
    dict(src_spans=()), dict(src_spans=((-256,256),(512,512),(1024,512))),
])
def test_unsafe_storage(options):
    proof = check(**dict({"src_spans": SPANS}, **options))
    assert not proof.in_place and proof.fallback_reason


@pytest.mark.parametrize("name", ("beta_gate", "beta_up", "beta_h"))
def test_accumulation(name):
    proof = check(**{name: 1})
    assert not proof.in_place and proof.fallback_reason == "accumulating_beta"


def _reuse(**options):
    defaults = dict(h_tmp_bytes=512, y_tmp_bytes=256, reader_completed=True)
    return cuda.can_reuse_h_tmp_for_rms(**dict(defaults, **options))


@pytest.mark.parametrize("name", ("dw_fork", "comm_stream", "pdl"))
def test_pending(name):
    kwargs = {name+"_pending": True}
    proof = check(**kwargs)
    assert not proof.in_place and proof.fallback_reason == "unsynchronized_"+name
    assert _reuse(**kwargs) == (False, proof.fallback_reason)


def test_rms_reuse():
    assert not check(src_spans=SPANS, live_spans=iter(((1024, 512),))).in_place
    assert not cuda.can_reuse_h_tmp_for_rms(
        h_tmp_bytes=512, y_tmp_bytes=256, reader_completed=True,
        live_spans=iter(((256, 128),)))[0]
    assert _reuse() == (True, None)
    assert _reuse(y_tmp_bytes=512, live_spans=((512,128), (640,128), (768,256))) == (True, None)
    assert _reuse(reader_completed=False) == (False, "unfinished_dw")
    assert _reuse(y_tmp_bytes=514) == (False, "insufficient_capacity")
    assert _reuse(h_offset=2) == (False, "misaligned")
    for alignment in (6, 0, 1, True, 2.0):
        assert _reuse(alignment=alignment, h_offset=6) == (False, "misaligned")
    assert _reuse(alignment=2, h_offset=6) == (True, None)
    assert _reuse(h_storage="x", live_storage=("x","inv","gamma")) == (False, "overlapping_storage")
    for j in range(3):
        live = [(512,128), (640,128), (768,256)]
        live[j] = (256,128)
        assert _reuse(live_spans=live) == (False, "overlapping_spans")


@pytest.mark.parametrize("case,reason", [
    ("beta", "accumulating_beta"), ("pdl", "unsynchronized_pdl"),
    ("comm", "unsynchronized_comm_stream"), ("fanout", "multiple_readers"),
])
def test_real_graph_fallback(case, reason):
    spec = llama3_8b(layers=1, d_model=256, n_heads=4, kv_heads=2,
                     head_dim=64, ffn_dim=256, vocab=512, max_batch=2)
    visit, = spec.visits
    ops = list(visit.ops)
    if case == "beta":
        # Residual writes d.gate first, so the SwiGLU contribution must add.
        ops[-1] = replace(ops[-1], inputs=("l0.gate_proj", "l0.down_proj"))
    if case == "fanout":
        # The up projection still needs the gate for its own later dW.
        ops[-4] = replace(ops[-4], inputs=("l0.gate_proj",))
    model = replace(spec, visits=(replace(visit, ops=tuple(ops)),))
    graph = ad.build_training_graph(model, seq_len=8, batch_size=2)
    remat = SimpleNamespace(op_actions=dict.fromkeys(("l0.swiglu","l0.mlp_norm"), "remat_once_transient"))
    shards = ad.ShardingPlan(fsdp=2 if case == "comm" else 1)
    plan = cuda.emit_cuda_training_plan(graph, remat, shards, pdl=case == "pdl")
    proof, = plan.alias_proofs
    assert not proof.in_place and proof.fallback_reason == reason
    desc = next(d for d in plan.descriptors if d.op_id == "bwd.l0.swiglu")
    assert not desc.in_place_alias and desc.alias_fallback_reason == reason
    assert desc.op_kind == "swiglu_bwd_emit_h"
    if case == "comm":
        assert not proof.h_tmp_reused_for_rms
    cuda.emit_cuda_training_source(plan)


def test_cpu_receipt():
    report = bench.self_test()
    memory = report["memory"]
    candidate = memory[bench.CAND]
    assert candidate["saved"] == ["g","r","u","x"]
    assert round(candidate["saved_act_mib"], 2) == 102.01
    assert round(memory[bench.STORE]["saved_act_mib"], 2) == 204.01
    assert round(report["peak_act_plus_transient_mib"], 2) == 145.01
    assert candidate["activation_allocation_mib"] <= 165
    assert round(memory[bench.SEPARATE]["activation_allocation_mib"], 2) == 306.01
    assert report["tile_address_bijection"] and report["small_fp64_max_rel_l2"] <= .00058
    assert set(report["small_fp64_rel_l2"]) == set(bench.OUTPUTS)
    assert report["zero_torch_mlx_ok"] and "torch" not in sys.modules and "mlx" not in sys.modules


def test_abba():
    samples = iter([10.,5.,5.,10., 10.,10.,10.,10., 9.,3.,3.,9.])
    order = []
    def time(run):
        run()
        return next(samples)
    device = SimpleNamespace(time=time, sync=lambda: None)
    report = bench._abba(device, lambda: order.append("a"), lambda: order.append("b"), 3, 1)
    assert "".join(order) == "ab"+"abba"*3
    assert report["paired_ratios"] == [2.,1.,3.]
    assert report["median_ratio"] == 2 and report["mad"] == 1 and report["three_mad"] == 3
    assert report["delta_within_3mad"]
    assert not bench._passes_abba_gate(report, 1.25, require_above_noise=True)
    noisy = dict(median_ratio=1.26, three_mad=1.20)
    assert not bench._passes_abba_gate(noisy, 1.25, require_above_noise=True)
    clean = dict(median_ratio=1.31, three_mad=0.01)
    assert bench._passes_abba_gate(clean, 1.25, require_above_noise=True)
    assert bench._passes_abba_gate(dict(median_ratio=1.015, three_mad=0.024), 1.0, require_above_noise=False)
    assert not bench._passes_abba_gate(dict(median_ratio=0.95, three_mad=0.02), 1.0, require_above_noise=False)
