"""CPU and shape-only checks for the L4 suite. No device discovery."""
from dataclasses import replace
import json
import math
import random
import shutil
import subprocess

import pytest

from selkie.dsl import SharedPrefixAttnTile
from selkie.backends.cuda_cute import masked_dw_cuda, real_models_cert as cert, real_decode
from selkie.backends.cuda_cute.cascade_attn import (
    cascade_prefix_attn_reference as reference, emit_cascade_prefix_attn_source as source,
    lower_shared_prefix_attn_tile as lower, validate_cascade_tile as validate,
)


TILE = SharedPrefixAttnTile("test",shared_only=False,prefix_kv_splits=4,
                            suffix_mode="stream_grouped_cascade")
ARGS = dict(arch="sm89",head_dim=128,batch=16,verify_m=4)


@pytest.mark.parametrize("arch",["sm_80","sm89","sm90","sm100"])
def test_descriptor(arch):
    validate(TILE,**(ARGS | dict(arch=arch)))
    dims = dict(arch=arch,n_heads=32,kv_heads=8,head_dim=128,max_prefix_len=4096,
                max_suffix_len=256,max_batch=16,max_verify_m=4)
    plan = lower(TILE,**dims)
    assert plan["partial_bytes"] == 16*4*32*4*(128+2)*4
    assert [k['grid'] for k in plan['kernels']] == [(8,4,4),(8,16,1),(8,16,1)]
    code = source(arch,n_heads=32,kv_heads=8,head_dim=128,prefix_kv_splits=4)
    for k in plan['kernels']:
        assert f'extern "C" __global__ void {k["name"]}(' in code
        assert k['fp32_entry'] in code
    assert 'l_part > 0.0f' in code and '__shared__' in code
    assert not any(x in code for x in ('#include','malloc','cutlass'))
    fallback = lower(SharedPrefixAttnTile("ordinary"),**dims)
    assert fallback['route']=='ordered_scalar' and not fallback['partial_bytes']
    assert not fallback['kernels']


@pytest.mark.parametrize("bad",[dict(shared_only=True),dict(prefix_kv_splits=0),
                                dict(prefix_kv_splits=33),dict(partial_accum_dtype='bf16')])
def test_invalid_tile(bad):
    with pytest.raises(ValueError):
        validate(replace(TILE,**bad),**ARGS)
    with pytest.raises(ValueError):
        validate(TILE,**(ARGS | dict(arch='sm75')))


@pytest.mark.parametrize("p,s,ragged",[(17,9,False),(17,9,True),(0,6,False),(4,0,False),(0,0,True)])
def test_reference(p,s,ragged):
    rng = random.Random(21)
    def matrix(length,heads):
        return [[[rng.uniform(-3.,3.) for _ in range(5)] for _ in range(heads)] for _ in range(length)]
    q = [matrix(4,32) for _ in range(2)]
    pk,pv = matrix(p,8),matrix(p,8)
    sk,sv = [[matrix(s,8) for _ in range(2)] for _ in range(2)]
    ps,ss = [p,max(0,p-5*ragged)],[s,max(0,s-3*ragged)]
    tree = [[1,3,5,11]]*2
    for splits in (1,4,8,16):
        out = reference(q,pk,pv,sk,sv,prefix_len=ps,suffix_len=ss,ancestors=tree,
                        canon_lo=int(ragged),prefix_kv_splits=splits)
        for b in range(2):
            for m in range(4):
                for h in range(32):
                    idx = list(range(max(0,ss[b]-4)))
                    idx += [max(0,ss[b]-4)+j for j in range(min(ss[b],4)) if tree[b][m]&(1<<j)]
                    keys,values = (a[int(ragged):ps[b]]+[z[b][j] for j in idx] for a,z in ((pk,sk),(pv,sv)))
                    scores = [sum(x*y for x,y in zip(q[b][m][h],k[h//4]))/math.sqrt(5) for k in keys]
                    weights = [math.exp(x-max(scores)) for x in scores]
                    want = [sum(w*v[h//4][j] for v,w in zip(values,weights))/(sum(weights) or 1)
                            for j in range(5)]
                    assert out[b][m][h]==pytest.approx(want,abs=1e-12,rel=1e-12)


def test_extreme_logits_and_branch_isolation():
    q = [[[[1e8]]]*4]
    k = [[[[1e8]],[[1e8]],[[1e8]],[[1e8]]]]
    v = [[[[2.]],[[4.]],[[1000.]],[[6.]]]]
    out = reference(q,[[[-1e8]]],[[[10.]]],k,v,ancestors=[[15,3,5,11]],prefix_kv_splits=32)
    assert [r[0][0] for r in out[0]] == pytest.approx([2,3,501,4],abs=1e-12)


def test_full_dry_run(tmp_path):
    path = tmp_path/"receipt.json"
    rc = cert.main(["--mode","dry_run","--out",str(path)])
    result = json.loads(path.read_text())
    assert rc==0 and result["status"]=="pass"
    for k in cert.SECTIONS:
        r = result[k]
        assert r['status']==('skipped' if k=='counters' else 'pass')
        assert r['verdict'].startswith('✗' if k=='counters' else '✓')
    safety = result["safety"]
    assert safety['residency_detached'] and safety['scope'].startswith('CPU')
    assert not any(safety[k] for k in cert.SAFETY if k!='residency_detached')
    runs = result["decoder_training"]["runs"]
    assert {(r['d_model'],r['batch']) for r in runs}==set(cert.CONFIGS)
    assert len(runs)==14 and all(r['visits']==2 and r['seq_len']==2048 for r in runs)
    assert all(r['source_bytes'] > 0 and r['forward_ops'] > 0 and r['backward_ops'] > 0 for r in runs)
    dag = result['p03_cuda_graph_dag']['runs']
    assert len(dag)==4 and all(r['baseline']['concurrent_windows']==0 and
                              r['concurrent_windows']>0 and r['removed_join_edges']>0 for r in dag)
    assert all(result['p07_dx_dw_overlap']['plan'].values())
    assert len(result['p011_sparse_attn']['runs'])==10
    assert 'G.index_budget' in result['track28_bindings']
    for r in runs:
        assert r['estimated_bytes']>0 and r['raw_ms']>0 and 'ms_per_step' not in r
        assert r['native_fp8']==(r['codec']=='fp8') and r['descriptors']>r['forward_ops']
    models = result["serving_graphs"]["models"]
    assert [(s['layers'],s['visits'],s['d_model'],s['n_heads'],s['kv_heads'],s['head_dim'])
            for s in models]==[(32,32,4096,32,8,128),(48,48,2048,32,4,128),
                               (40,40,2048,16,2,256),(1,1,2048,16,2,256)]
    assert [r['weight_bytes_full_native'] for r in models]==[
        4517404672,17192710144,19738896640,1056007680]
    assert models[0]['weight_bytes_full_q4']==4517404672
    assert models[1]['weight_bytes_full_q4']<real_decode.LIMIT<models[1]['weight_bytes_full_fp8']
    assert models[2]['host_table_bytes']==0
    assert all(s['fits_vram'] and sum(s['weight_bytes_by_pack'])==s['weight_bytes_full_native'] for s in models)
    assert len(result["serving_graphs"]["runs"])==8
    assert len(result["cascade_attn"]["runs"])==32
    dw = result['masked_dw']
    assert dw['allow_real_exact_bounded_fp'] and len(dw['shapes'])==4
    assert dw['avoided_bytes']==452984832==dw['input_bytes']//2
    assert all(r['avoided_bytes']==r['m']*(2*r['k']+4*r['n'])//2 for r in dw['shapes'])
    calibration = result["train_sim_calibration"]
    assert calibration["raw_mape_pct"] is None and calibration['profile']=='l4_24gb_sm89'
    assert all(f['validated_records']>=6 and f['residuals'] for f in calibration['fits'])


def test_partial_receipt_before_failure(tmp_path,monkeypatch):
    path = tmp_path/"receipt.json"
    def fail():
        snapshot = json.loads(path.read_text())
        assert snapshot['decoder_training']['status']=='pass'
        raise AssertionError("synthetic witness failure")
    monkeypatch.setattr(masked_dw_cuda,"masked_plan",fail)
    rc = cert.main(["--mode","dry_run","--profile","quick","--out",str(path)])
    receipt = json.loads(path.read_text())
    assert rc!=0 and receipt['masked_dw']['status']=='fail'
    assert "synthetic witness failure" in receipt['masked_dw']['traceback']
    assert receipt['safety']['status']=='pass' and receipt['cascade_attn']['runs']


def test_calibration_holds_out_shape():
    rows = []
    for b in (1,4):
        meta = cert.training_plan(384,b,'bf16')[0]
        rows.append(dict(meta,status='pass',ms_per_step=meta['raw_ms']*1.1,
                         family_ms={k:v*1.1 for k,v in meta['predicted_family_ms'].items()}))
    result = cert.calibrate(rows,True)
    assert result['overlay_accepted']
    assert result['held_out_mape_pct']<result['raw_mape_pct']
    assert result['fitted_mape_pct']<result['raw_mape_pct']
    assert all(f['batch']!=f['held_out']['batch'] for f in result['fits'])


def test_full_decode_tensor_shapes(monkeypatch):
    torch = pytest.importorskip('torch')
    calls = set()
    def compile_mock(src,names):
        def launch(name,*args):
            if name not in names or name not in src:
                raise ValueError(name)
            calls.add(name)
        return launch
    monkeypatch.setattr(real_decode,'compile_kernels',compile_mock)
    with torch.device('meta'):
        for spec in real_decode.models():
            weights = {}
            for p in spec.weight_packs:
                for w in p.weights:
                    if w.placement!='device':
                        continue
                    shape = w.shape
                    if len(shape)==3 and shape[0]>8 and shape[1]>1:
                        parts = (torch.empty(1),)*3
                    elif w.codec=='q4_g64':
                        n,k = shape
                        parts = (torch.empty(n,k//2,dtype=torch.uint8),torch.empty(n,k//64),torch.empty(n,k//64))
                    elif w.codec=='w8a8':
                        parts = (torch.empty(*shape),torch.empty(shape[0]))
                    else:
                        parts = (torch.empty(*shape),)
                    weights[w.name] = parts
            m = 4
            pos = torch.arange(m)
            state = dict(tokens=pos,parents=pos.int(),active=pos.int(),pos=pos,hist=pos,channels=torch.arange(128),
                         features=torch.empty(m,8192),rotation=torch.empty(128,128))
            state.update({op.op_id:torch.empty(32,128,128) for op in spec.ops if op.op.value=='GatedDeltaNet'})
            assert real_decode.decode(spec,weights,state).shape==(m,spec.vocab)
    assert {'selkie_delta_verify_dk128','selkie_sparse_indexer_attention_d256',
            'selkie_q4_g64_linear_mr<4>','selkie_grouped_moe_down','selkie_flash_decode'}<=calls


def test_nvcc(tmp_path):
    nvcc = shutil.which('nvcc')
    if not nvcc:
        pytest.skip('local nvcc unavailable')
    sources = [source('sm89',n_heads=32,kv_heads=8,head_dim=128,prefix_kv_splits=8),
               masked_dw_cuda.SOURCE]
    for codec in ('fp8','bf16'):
        _,graph,plan,training = cert.training_plan(384,4,codec)
        sources.append(training)
    for i,src in enumerate(sources):
        path = tmp_path/f'kernel{i}.cu'
        path.write_text(src)
        subprocess.run([nvcc,'-std=c++17','-arch=sm_89','-c',path,'-o',tmp_path/'check.o'],check=True)


def test_failed_episode_scrubs_cycles_and_reports_missing_checks(monkeypatch):
    import weakref
    from contextlib import nullcontext
    from types import SimpleNamespace
    from selkie.backends.cuda_cute import real_cuda
    torch = pytest.importorskip('torch')
    seen = []
    class Allocation:
        pass

    def oom(row,pool):
        held = Allocation()
        held.cycle = held
        seen.append(weakref.ref(held))
        raise RuntimeError("simulated OOM")

    def scrub(pool,launch):
        if seen[0]() is not None:
            raise RuntimeError("episode frames still live")
        return dict(verify_zero_u64=0,allocation_count=0,leaked_bytes=0,residency_detached=True)

    monkeypatch.setattr(real_cuda,'compile_kernels',lambda *args: None)
    monkeypatch.setattr(real_cuda,'_scrub',scrub)
    for name in ('empty_cache','reset_peak_memory_stats','synchronize','max_memory_allocated'):
        monkeypatch.setattr(torch.cuda,name,lambda: 0)
    monkeypatch.setattr(torch.cuda,'use_mem_pool',lambda pool:nullcontext())
    monkeypatch.setattr(torch.cuda,'MemPool',lambda:SimpleNamespace(id=(1,2)))
    monkeypatch.setattr(torch.cuda,'memory_snapshot',lambda:[])
    monkeypatch.setattr(torch._C,'_cuda_clearCublasWorkspaces',lambda:None,raising=False)
    row = {}
    with pytest.raises(RuntimeError,match='simulated OOM'):
        real_cuda.episode(row,oom)
    assert row['safety_checked'] and row['residency_detached']
    assert not row['nonfinite_checked'] and row['nonfinite_count']==0
    legacy = dict(row,allocation_count=11,leaked_bytes=897581056,residency_detached=False)
    del legacy['nonfinite_count']
    result = cert.safety_summary([row,legacy])
    assert result['allocation_count']==11 and result['leaked_bytes']==897581056
    assert len(result['failed_episodes'])==2 and not result['residency_detached']
    assert 'nonfinite_count' in result['failed_episodes'][1]['missing']


def test_decode_runtime_abi(monkeypatch):
    torch = pytest.importorskip('torch')
    calls = []
    def compile_mock(source,names):
        def launch(name,grid,threads,*args):
            calls.append((name,grid,threads,args[-3:]))
        return launch
    monkeypatch.setattr(real_decode,'compile_kernels',compile_mock)
    with torch.device('meta'):
        n,k = 2304,2304
        for m in (1,4,5):
            x = torch.empty(m,k)
            real_decode.linear(x,(torch.empty(n,k),torch.empty(n)),'w8a8')
            assert calls[-1]==('selkie_dense_w8a8_tiled',(18,1),128,(m,n,k))
            real_decode.linear(x,(torch.empty(n,k//2),torch.empty(n,k//64),torch.empty(n,k//64)),'q4_g64')
            if m==1:
                assert calls[-1][:3]==('selkie_q4_g64_linear',(n,1),32)
            else:
                assert calls[-1]==('selkie_q4_g64_linear_mr<4>',(n,(m+3)//4),32,(m,n,k))


def test_swizzled_mma_fragments():
    """Model x4 Q/K loads, x2.trans V loads, and the C-to-A softmax handoff."""
    import numpy as np
    rng = np.random.default_rng(17)
    q,k,v = (rng.standard_normal((16,128)) for _ in range(3))

    def stage(x):
        shared = np.empty((16,16,8))
        for row in range(16):
            for col in range(16):
                shared[row,col^(row&7)] = x[row,8*col:8*col+8]
        return shared

    def load(shared,row,sector):
        return shared[row,sector^(row&7)]

    def matrix(rows):
        # Matrix addresses are contributed by successive groups of eight lanes.
        return np.stack(rows).reshape(-1,8,8)

    sq,sk,sv = map(stage,(q,k,v))
    scores = np.zeros((16,16))
    for d in range(8):
        a = matrix([load(sq,i%16,2*d+i//16) for i in range(32)])
        b = matrix([load(sk,i%8+8*(i//16),2*d+(i//8)%2) for i in range(32)])
        scores += np.block([[a[0],a[2]],[a[1],a[3]]]) @ np.block([[b[0],b[1]],[b[2],b[3]]]).T
    frag = np.empty((32,8))
    for lane in range(32):
        g,j = divmod(lane,4)
        for i in range(8):
            frag[lane,i] = scores[g+8*((i//2)%2),2*j+8*(i//4)+i%2]
    prob = np.empty_like(scores)
    for g in range(8):
        for r in range(2):
            block = frag[4*g:4*g+4].reshape(4,2,2,2)[:,:,r]
            weights = np.exp(block-block.max())
            prob[g+8*r] = weights.transpose(1,0,2).reshape(-1)/weights.sum()
    dst = np.empty_like(q)
    for f in range(16):
        panel = matrix([load(sv,i,f) for i in range(16)])
        dst[:,8*f:8*f+8] = prob@np.vstack(panel)
    ref = q@k.T
    ref = np.exp(ref-ref.max(1,keepdims=True))
    np.testing.assert_allclose(dst,(ref/ref.sum(1,keepdims=True))@v,atol=1e-12)
    for offset in range(0,64,8):
        banks = {((offset+lane//4)^((lane%4)*8))%32 for lane in range(32)}
        assert len(banks)==32


def test_split_bf16_long_dw():
    torch = pytest.importorskip('torch')
    gen = torch.Generator().manual_seed(43)
    x = torch.randn(16384,16,generator=gen,dtype=torch.bfloat16).float()
    dy = torch.randn(16384,16,generator=gen)*.01
    hi = dy.bfloat16().float()
    lo = (dy-hi).bfloat16().float()
    def panels(z):
        return z.view(-1,512,16)
    actual = sum((panels(z).transpose(1,2)@panels(x)).sum(0) for z in (hi,lo))
    torch.testing.assert_close(actual,dy.T@x,atol=1e-4,rtol=1e-4)


def test_nvrtc_device_sources():
    from pathlib import Path
    from selkie.backends.cuda_cute.live_cert import _nvrtc, _ptx

    lib, version = _nvrtc()
    if lib is None or version < (12, 0):
        pytest.skip("local Ada NVRTC unavailable")
    code = source("sm89", n_heads=24, kv_heads=8, head_dim=128, prefix_kv_splits=8)
    assert b"selkie_cascade_prefix_pass1" in _ptx(lib, "sm89", code)
    assert b"masked_dw" in _ptx(lib, "sm89", masked_dw_cuda.SOURCE)
    for codec, symbol in (("q4_g64", b"selkie_q4_g64_linear_mr"), ("w8a8", b"selkie_dense_w8a8_tiled")):
        assert symbol in _ptx(lib, "sm89", real_decode.projection(4, 2304, 2304, codec)[0])


def test_tiled_ce_direct_adjoint():
    torch = pytest.importorskip('torch')
    from selkie.backends.cuda_cute.torch_ops import tiled_ce
    from torch.nn import functional as F
    gen = torch.Generator().manual_seed(7)
    x,w,b = (torch.randn(*s,generator=gen,requires_grad=True) for s in ((2,7,16),(19,16),(19,)))
    y = torch.randint(19,(2,7),generator=gen)
    loss = tiled_ce(F.linear,8)(x,w,b,y)
    ref = F.cross_entropy(F.linear(x,w,b).flatten(0,1),y.flatten())
    torch.testing.assert_close(loss,ref)
    torch.testing.assert_close(torch.autograd.grad(loss,(x,w,b)),torch.autograd.grad(ref,(x,w,b)))


def test_partition_joint_adjoint_empty_rows():
    torch = pytest.importorskip('torch')
    from selkie.backends.cuda_cute.torch_ops import Partition
    z = torch.arange(12,dtype=torch.float32).reshape(3,4).requires_grad_()
    mask = torch.tensor([[False]*4,[True,False,True,False],[True]*4])
    p,l = Partition.apply(z,mask)
    live = z[1:].masked_fill(~mask[1:],-torch.inf)
    ref = live.softmax(-1)
    assert torch.isneginf(l[0]) and p[0].sum()==0
    torch.testing.assert_close(p[1:],ref)
    grad, = torch.autograd.grad(p.square().sum()+l[1:].sum(),z)
    want, = torch.autograd.grad(ref.square().sum()+live.logsumexp(-1).sum(),z)
    torch.testing.assert_close(grad,want)
