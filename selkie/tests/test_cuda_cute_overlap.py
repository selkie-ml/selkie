"""No GPU needed. Exercise the emitted stream/event schedule and CUPTI ingestion."""
from dataclasses import replace
from contextlib import nullcontext
import inspect
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.cuda_cute import overlap_bench as bench
from selkie.backends.cuda_cute.train_emit import _host_source, emit_cuda_training_source


def test_cuda_linear_ready_and_join():
    plan = bench._plan()
    source = emit_cuda_training_source(plan)
    audit = bench._audit(plan, source)
    assert all(audit.values())
    assert audit["linear_forks"] > audit["auxiliary_reduce_scatters"] > 0
    for i, d in enumerate(plan.descriptors):
        if d.dw_fork:
            dx = plan.descriptors[i-1]
            assert d.phase == "dw" and d.op_kind == "Linear" and len(d.shape) == 2
            assert d.dw_fork == dx.op_id and dx.phase == "dx"
            assert "jepa." not in d.op_id
            assert not dx.uses_pdl and not d.uses_pdl
    # Do not permit a forged or stale producer ID in the emitted stream mask.
    i = next(i for i,d in enumerate(plan.descriptors) if d.dw_fork)
    bad = list(plan.descriptors)
    bad[i] = replace(bad[i], dw_fork=bad[i-2].op_id)
    with pytest.raises(ValueError, match="unsafe CUDA dW fork"):
        emit_cuda_training_source(replace(plan, descriptors=tuple(bad)))


def test_cuda_overlap_host_event_order(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a C++17 compiler")
    plan = bench._plan()
    # Execute the real host loop with synchronous event mocks. Each wait sees
    # the most recent record, including both waits on the dW writer event.
    stubs = r"""
#include <array>
#include <cassert>
#include <cstdint>
#include <cstddef>
#include <cstring>
using cudaError_t = int;
using cudaStream_t = int;
struct Trace { int stream, visit; };
using cudaEvent_t = Trace*;
struct dim3 { explicit dim3(int) {} };
constexpr int THREADS=256, cudaSuccess=0, cudaErrorUnknown=1, cudaErrorInvalidValue=2,
    cudaErrorNotSupported=3, cudaEventDisableTiming=2, cudaMemcpyDeviceToHost=2;
constexpr int compute=1, comm=2, aux=3;
int visits=0, ready_at=-1, joined=-1, consumed=-1, producer=-1, last_dw=-1;
int aux_count=0, aux_scatter=0;
bool drained=false;
uint32_t flag;
void selkie_verify_zero_u64_kernel() {}
int cudaMalloc(void** p,size_t) { *p=&flag; return 0; }
int cudaFree(void*) { return 0; }
int cudaEventCreateWithFlags(Trace** e,int) { *e=new Trace{}; return 0; }
int cudaEventDestroy(Trace* e) { delete e; return 0; }
int cudaEventRecord(Trace* e,int stream) { *e={stream,visits}; return 0; }
int cudaStreamWaitEvent(int stream,Trace* e,int) {
    if (stream==aux) {
        assert(e->stream==compute);
        ready_at=e->visit;
    } else if (stream==compute && e->stream==aux) joined=e->visit;
    else if (stream==comm) { consumed=e->visit; producer=e->stream; }
    return 0;
}
int cudaStreamSynchronize(int stream) { if(stream==aux) drained=true; return 0; }
int cudaMemcpyAsync(void* dst,void* src,size_t n,int,int) { memcpy(dst,src,n); return 0; }
int cudaMemsetAsync(void* dst,int value,size_t n,int) {
    if(dst != &flag) assert(drained);
    memset(dst,value,n);
    return 0;
}
int cudaLaunchKernel(const void*,dim3,dim3,void**,int,int) { return 0; }
"""
    checks = r"""
int main() {
    using namespace selkie;
    for(bool fail : {false,true}) {
        alignas(8) char data[16];
        Workspace scratch{data,sizeof(data)};
        visits=0; drained=false; last_dw=joined=-1;
        auto run = [&](int i,Submission s) {
            assert(visits++==i);
            assert(joined==last_dw);
            if(on_dw[i]=='1') {
                assert(s.stream==aux && ready_at==i-1);
                last_dw=visits;
                ++aux_count;
                if(fail) return 14;
            } else assert(s.stream==compute);
            if(i==first_opt) assert(joined==last_dw);
            return 0;
        };
        auto collective = [&](Transfer t, int stream) {
            if(t.kind==Kind::AnyInvalid) assert(stream==compute && joined==last_dw);
            else if(t.kind==Kind::ReduceScatter) {
                assert(consumed==t.at+1 && stream==comm);
                assert(producer==(on_dw[t.at]=='1'?aux:compute));
                if(producer==aux) ++aux_scatter;
            }
            return 0;
        };
        CallbackSupport support{true,true,true,true,true,true,true};
        auto result=selkie_training_step(compute,comm,scratch,run,collective,support,aux);
        assert(result==(fail?14:0) && scratch.quarantined==fail && drained);
        if(!fail) assert(aux_count>aux_scatter && aux_scatter>0);
    }
}
"""
    binary = tmp_path / "test_overlap"
    subprocess.run([compiler, "-std=c++17", "-x", "c++", "-", "-o", str(binary)],
                   input=stubs + _host_source(plan, False) + checks, text=True, check=True)
    subprocess.run([str(binary)], cwd=tmp_path, check=True)


def test_cuda_cupti_interval_acceptance():
    # 1.6 us summed service fits a 1 us event window only via true overlap.
    rows = [bench._Interval(1000,1800,1,8,7,8,128,24), bench._Interval(1200,2000,2,9,3,2,128,32)]
    result = bench._counters(rows, 1, 1., 1., (256,128,384))
    assert result["accepted"] and result["overlap_observed"] and result["validated_records"] == 2
    assert result["union_us"] == pytest.approx(1.)
    assert result["overlap_us"] == pytest.approx(.6)
    assert result["records"][0]["start_us"] == 0 and result["records"][1]["end_us"] == 1
    assert not bench._counters(rows, 1, .8, .8, (256,128,384))["fits_capture_window"]
    disturbed = bench._counters(rows, 1, 1., 1.2, (256,128,384))
    assert not disturbed["accepted"] and disturbed["rejected_records"] == 2
    rows[1].stream = 8
    with pytest.raises(ValueError, match="incomplete"):
        bench._counters(rows, 1, 1., 1., (256,128,384))
    rows[1].start, rows[1].end = 1800, 2600
    serial = bench._counters(rows, 1, 1.6, 1.6, (256,128,384), False)
    assert serial["accepted"] and not serial["overlap_observed"]


def test_cuda_overlap_preserves_measurements_on_cupti_error(monkeypatch):
    monkeypatch.setattr(bench, "device_arrays", lambda _arch, arrays: nullcontext(arrays))
    visits = []
    def trial(dy, x, w, dx, dw, m, n, k, parallel, pairs, ms):
        visits.append(parallel)
        def decode(a):
            return (a.astype(np.uint32) << 16).view(np.float32)
        dx[:] = decode(dy) @ decode(w)
        dw[:] = decode(dy).T @ decode(x)
        ms._obj.value = (2-parallel)*pairs
        return 0
    row = bench._benchmark(SimpleNamespace(overlap_trial=trial), "missing CUPTI", (8,10,12), True)
    assert visits == [0,1] + [0,1,1,0]*2
    assert row["serial_ms"] == 2 and row["overlap_ms"] == 1
    assert row["max_abs_err"] <= 1.e-4 and row["sampled_fp32_max_abs_err"] <= 1.e-4
    assert row["nonfinite_count"] == 0 and "missing CUPTI" in row["cupti_error"]


def test_cuda_overlap_cpu_plan_and_native_timing():
    section, cases = {}, []
    def case(section, meta, execute):
        execute(meta)
        cases.append(meta)
    bench.run(section, case, False, True)
    assert section["order"] == "ABBA" and len(cases) == 3
    assert all("speedup" not in c for c in cases)
    assert "torch." not in inspect.getsource(bench._benchmark)
    assert "cudaEventElapsedTime" in bench._HOST and "cudaStreamNonBlocking" in bench._HOST
    assert "selkie_train_dw<<<gw, THREADS, 0, writer>>>" in bench._HOST
