"""Offline planning and private tmpfs L4 certification with incremental receipts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

from selkie.autodiff import build_training_graph
from selkie.models.llama import decoder_fixture
from selkie.registry import DEFAULT_REGISTRY
from selkie.train_sim import TrainingConfig, simulate_training
from selkie.counters import KernelCounterRecord, ResidualCalibrator, validate_counter_records
from . import cascade_bench, masked_dw_cuda, real_decode, dag_bench, overlap_bench, sparse_bench
from .stage_remote import remote_dest_for_tag
from .cert_probe import sku_profile
from .counter_capture import _csv_rows, parse_ncu_csv
from .live_cert import _validate_live_path, _write
from .nvcc_probe import ram_cache_root
from .real_cuda import episode
from .train_emit import emit_cuda_training_plan, emit_cuda_training_source

SECTIONS = ('decoder_training','masked_dw','train_sim_calibration','serving_graphs',
            'cascade_attn','p03_cuda_graph_dag','p07_dx_dw_overlap','p011_sparse_attn',
            'track28_bindings','counters','safety')
CONFIGS = ((384,1),(384,4),(384,8),(384,16),(512,4),(512,8),(768,4))
SAFETY = ('verify_zero_u64','allocation_count','leaked_bytes','residency_detached','nonfinite_count')
PROBES = ('bf16','fp8','masked','llama','cascade')


def verdict(status,detail):
    return dict(status=status,verdict=('✓ ' if status=='pass' else '✗ ')+detail)


def write(out,receipt):
    # Keep failures with nonfinite measurements serializable without replacing
    # a failed measurement with a number.
    def safe(x):
        if isinstance(x,float) and not math.isfinite(x):
            return str(x)
        if isinstance(x,dict):
            return {k:safe(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):
            return [safe(v) for v in x]
        return x
    _write(out,safe(receipt))


def check_runtime():
    stage = Path(remote_dest_for_tag('live_pass3'))
    cache = Path('/dev/shm/.selkie_cache')
    if (Path.cwd()!=stage or not Path(__file__).resolve().is_relative_to(stage)
            or os.environ.get('SELKIE_CUDA_CACHE_ROOT')!=str(cache)):
        raise RuntimeError("live mode requires the marked RAM stage and cache")
    marker = _validate_live_path(stage/'.selkie_cuda_stage_marker')
    if marker.read_text().strip()!='selkie_cuda_cute_stage_v1':
        raise RuntimeError("unmarked stage")
    for key,expected in (('PYTHONDONTWRITEBYTECODE','1'),('TORCHINDUCTOR_FX_GRAPH_CACHE','0'),
                         ('TORCHINDUCTOR_AUTOGRAD_CACHE','0')):
        if os.getenv(key)!=expected:
            raise ValueError(key)
    paths = [cache,stage]
    for key in ('TMPDIR','TMP','TEMP','CUDA_CACHE_PATH','TRITON_CACHE_DIR',
                'TORCHINDUCTOR_CACHE_DIR','TORCH_EXTENSIONS_DIR','CUPTI_CACHE_DIR'):
        folder = Path(os.environ[key])
        if cache not in folder.parents:
            raise ValueError(key)
        paths.append(folder)
    for path in paths:
        _validate_live_path(path/'.probe')
        if path.stat().st_uid!=os.getuid() or path.stat().st_mode & 0o777 != 0o700:
            raise PermissionError(str(path))
    import torch
    if torch.cuda.get_device_capability()!=(8,9) or 'L4' not in torch.cuda.get_device_name().split():
        raise RuntimeError("requires an NVIDIA L4")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2026)
    torch.cuda.set_stream(torch.cuda.Stream())
    return dict(name=torch.cuda.get_device_name(),torch=str(torch.__version__),
                memory_bytes=torch.cuda.get_device_properties(0).total_memory)


def training_spec(width,batch):
    spec = decoder_fixture(width=width, max_batch=batch, vocab=8192)
    cfg = TrainingConfig(batch_size=batch,seq_len=2048)
    return spec,cfg


def training_plan(width,batch,codec):
    spec,cfg = training_spec(width,batch)
    graph = build_training_graph(spec,batch_size=batch,seq_len=cfg.seq_len,loss=cfg.loss,opt=cfg.opt)
    report = simulate_training(spec,sku_profile('sm89'),cfg)
    plan = emit_cuda_training_plan(graph,report.remat_plan,arch='sm89',pdl=False,codec=codec)
    source = emit_cuda_training_source(plan)
    meta = dict(model=spec.name,d_model=width,batch=batch,seq_len=cfg.seq_len,codec=codec,
                visits=len(spec.visits),forward_ops=len(graph.forward_ops),backward_ops=len(graph.backward_ops),
                parameters=len(graph.canonical_weights),descriptors=len(plan.descriptors),
                estimated_bytes=report.peak_mem_bytes,raw_ms=report.step_ms,
                predicted_family_ms=dict(report.breakdown_ms),source_bytes=len(source),
                remat_policy=report.remat_plan.policy,smem_bytes=plan.estimated_smem_peak_bytes,
                native_fp8=any(d.uses_fp8 for d in plan.descriptors))
    return meta,graph,plan,source


def calibrate(rows,live):
    """Fit one measured shape at a time and replay on the next distinct shape."""
    profile = sku_profile("sm89")
    result = dict(profile=profile.key.sku,table='nvidia_sm89.json',fits=[],overlay_accepted=None,
                  raw_mape_pct=None,fitted_mape_pct=None,held_out_mape_pct=None)
    raw,fit,held = [],[],[]
    for codec in ('bf16','fp8'):
        candidates = [r for r in rows if r.get('status')=='pass' and r['codec']==codec]
        if not live:
            candidates = candidates[:1]
        for i,r in enumerate(candidates):
            spec,cfg = training_spec(r['d_model'],r['batch'])
            observed = r['family_ms'] if live else r['predicted_family_ms']
            records = [KernelCounterRecord(k,k,'in_situ_whole_graph',1000*v,vendor='nvidia')
                       for k,v in observed.items() if v>0]
            accepted,rejected = validate_counter_records(records,profile)
            cal = ResidualCalibrator(profile)
            update = cal.fit_training_overlay(accepted,spec,cfg)
            attr = cal.attribute_training(records,spec,cfg)
            item = dict(width=r['d_model'],batch=r['batch'],codec=codec,
                        provenance='CUDA event spans including host gaps' if live else 'synthetic identity replay',
                        validated_records=len(accepted),rejected=len(rejected),overlay_accepted=update.accepted,
                        rejection_reason=update.rejection_reason,scales=update.family_scales,
                        coefficients=asdict(update.updated_coeffs),residuals=[asdict(x) for x in attr.residuals])
            result['fits'].append(item)
            if not live:
                continue
            coeffs = update.updated_coeffs if update.accepted else update.base_coeffs
            predicted = simulate_training(spec,profile,cfg,coeffs=coeffs).step_ms
            item.update(measured_ms=r['ms_per_step'],raw_ms=r['raw_ms'],fitted_ms=predicted)
            raw.append(abs(r['raw_ms']/r['ms_per_step']-1))
            fit.append(abs(predicted/r['ms_per_step']-1))
            if len(candidates)>1:
                other = candidates[(i+1)%len(candidates)]
                s,c = training_spec(other['d_model'],other['batch'])
                prediction = simulate_training(s,profile,c,coeffs=coeffs).step_ms
                item.update(held_out=dict(width=other['d_model'],batch=other['batch'],
                                          predicted_ms=prediction,measured_ms=other['ms_per_step']))
                held.append(abs(prediction/other['ms_per_step']-1))
    if raw:
        result.update(raw_mape_pct=100*statistics.mean(raw),fitted_mape_pct=100*statistics.mean(fit),
                      held_out_mape_pct=100*statistics.mean(held) if held else None,
                      overlay_accepted=any(x['overlay_accepted'] for x in result['fits']))
    if not result['fits']:
        raise ValueError("no usable training records")
    return result


_METRICS = ('gpu__time_duration.sum','dram__throughput.avg.pct_of_peak_sustained_elapsed',
            'dram__bytes_read.sum.per_second','dram__bytes_write.sum.per_second',
            'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
            'sm__warps_active.avg.pct_of_peak_sustained_active',
            'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct',
            'smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct',
            'smsp__warp_issue_stalled_barrier_per_warp_active.pct',
            'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum',
            'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum','launch__registers_per_thread')


def ncu(probe):
    regex = dict(masked='(dense_dw|masked_dw)',llama='selkie_q4_g64_linear_mr',
                 cascade='selkie_cascade_(prefix_pass1|suffix_merge_pass2)').get(
                     probe,'(selkie_train|expert)_(fwd|dx|dw)')
    out = ram_cache_root('ncu')/f'{probe}.json'
    out.unlink(missing_ok=True)
    cmd = ['ncu','--csv','--page','raw','--print-units','base','--cache-control','all',
           '--kernel-name-base','function','--kernel-name','regex:'+regex,
           '--launch-count','6' if probe in ('bf16','fp8') else '2','--metrics',','.join(_METRICS),
           sys.executable,'-B','-m','selkie.backends.cuda_cute.real_models_cert',
           '--mode','live','--out',str(out),'--probe',probe,'--profile','quick']
    try:
        proc = subprocess.run(cmd,capture_output=True,text=True,timeout=420,errors='replace')
    except (OSError,subprocess.TimeoutExpired) as exc:
        return dict(status='skipped',error=str(exc),stdout=str(getattr(exc,'stdout','')),
                    stderr=str(getattr(exc,'stderr','')))
    row = dict(stdout=proc.stdout,stderr=proc.stderr,returncode=proc.returncode,status='skipped')
    if out.is_file():
        child = json.loads(out.read_text())
        row['safety'] = child['safety']
        out.unlink()
    if 'ERR_NVGPUCTRPERM' in proc.stdout+proc.stderr:
        row['reason'] = 'restricted_permissions'
    elif not proc.returncode:
        try:
            row['metrics'] = [dict(kernel=r.get('Kernel Name'),
                                   **{key:r.get(key) for key in _METRICS}) for r in _csv_rows(proc.stdout)]
            records = parse_ncu_csv(proc.stdout,hw_or_profile=sku_profile('sm89'))
            row.update(records=[r.to_dict() for r in records],status='pass' if records else 'skipped')
        except Exception:
            row['parse_error'] = traceback.format_exc()
    return row


def _section(receipt,key,work,out):
    section = receipt[key]
    try:
        work(section)
        rows = section.get("runs",[])
        if any(r['status']=='fail' for r in rows):
            section.update(verdict('fail',key+' case failed'))
        elif 'runs' in section and not any(r['status']=='pass' for r in rows):
            section.update(verdict('skipped','no eligible cases'))
        elif section['status']=='pending':
            section.update(verdict('pass',key+(' offline' if receipt['mode']=='dry_run' else ' live')))
        json.dumps(section,allow_nan=False)
    except Exception:
        section.update(verdict('fail',key+' failed'),traceback=traceback.format_exc())
    write(out,receipt)


def run(args, *, registry=DEFAULT_REGISTRY):
    live = args.mode=='live'
    if live:
        os.umask(0o077)
        _validate_live_path(args.out)
    receipt = dict(mode=args.mode,arch='sm89',profile=args.profile,
                   **{k:verdict("pending","pending") for k in SECTIONS})
    write(args.out,receipt)
    if live:
        try:
            receipt['device'] = check_runtime()
        except Exception:
            for k in SECTIONS:
                receipt[k] = verdict('skipped','preflight failed')
            receipt['safety'] = dict(verdict('fail','live preflight failed'),traceback=traceback.format_exc())
            receipt.update(verdict('fail','live preflight failed'))
            write(args.out,receipt)
            return receipt
    probe = args.probe
    quick = args.profile=='quick'
    models = inventories = None
    offline = "offline plan" if not live else "live measurements"

    def case(section,meta,fn):
        row = dict(meta,**verdict('pending','running'))
        section.setdefault('runs',[]).append(row)
        try:
            fn(row)
            if row['status']=='pending':
                row.update(verdict('pass',offline))
            json.dumps(row,allow_nan=False)
        except Exception:
            row.update(verdict('fail','case failed'),traceback=traceback.format_exc())
        write(args.out,receipt)

    def training(section):
        section['runs'] = []
        section['vram_limit_bytes'] = real_decode.LIMIT
        def execute(row):
            meta,graph,plan,source = training_plan(row['d_model'],row['batch'],row['codec'])
            row.update(meta)
            if row['estimated_bytes'] > real_decode.LIMIT:
                row.update(verdict('skipped','skipped_vram'))
            elif live:
                hooks = registry.get_cert_hooks()
                if not hooks:
                    row.update(verdict('skipped','no CUDA training measurement hook registered'))
                for hook in hooks:
                    hook(row, graph, plan, source)
        for d,b in CONFIGS:
            if quick and (d,b) not in CONFIGS[:2] or probe and (d,b)!=(384,4):
                continue
            for codec in ('bf16','fp8'):
                if not probe or probe==codec:
                    case(section,dict(d_model=d,batch=b,codec=codec),execute)

    def masked(section):
        section.update(masked_dw_cuda.masked_plan())
        def execute(row):
            if live:
                episode(row,masked_dw_cuda.benchmark)
        for shape in section['shapes'][:1 if quick else None]:
            case(section,dict(shape,cupti_requested=args.cupti),execute)

    def serving(section):
        nonlocal models, inventories
        models = real_decode.models()
        inventories = [real_decode.inventory(m) for m in models]
        section['models'] = inventories
        for spec,meta in zip(models,inventories):
            def execute(row):
                if not meta['fits_vram']:
                    row.update(verdict('skipped','skipped_vram'))
                elif live:
                    episode(row,real_decode.benchmark,spec,3 if quick else 100,capture=True)
                else:
                    row.update(real_decode.mock_soak(row['m']),scope='mock graph lifecycle only')
            for m in ((4,) if probe else (1,4)):
                case(section,dict(meta,m=m,cupti_requested=args.cupti and m==1),execute)
            if probe:
                break

    def cascade(section):
        nonlocal inventories
        if inventories is None:
            inventories = [real_decode.inventory(m) for m in real_decode.models()[:2]]
        def execute(row):
            desc,source = cascade_bench.prepare(row)
            if live:
                episode(row,cascade_bench.benchmark,desc,source)
        for row in cascade_bench.cases(inventories):
            if probe and not (row['batch']==32 and not row['ragged'] and row['splits']==8):
                continue
            if quick and row['splits']!=8:
                continue
            row['cupti_requested'] = args.cupti and row['batch']==32 and row['splits']==8
            case(section,row,execute)
            if probe:
                break
        best = {}
        for r in section['runs']:
            if not live or r['status']!='pass' or r['batch']<16:
                continue
            key = f"{r['model']} B{r['batch']} "+('staggered' if r['ragged'] else 'aligned')
            if key not in best or best[key]['cascade_ms']>r['cascade_ms']:
                best[key] = {k:r[k] for k in ('splits','cascade_ms','speedup','baseline_ms')}
        section['best'] = best

    def calibration(section):
        section.update(calibrate(receipt['decoder_training']['runs'],live))

    def dag(section):
        section['order'] = 'ABBA'
        for spec in real_decode.models()[:2]:
            def execute(row):
                row.update(dag_bench.topology(spec,row['m']))
                if live:
                    episode(row,dag_bench.benchmark,spec,1 if quick else 5,capture=True)
            for m in (1,4):
                case(section,dict(model=spec.name,m=m,torch_ops_in_timed_step=0),execute)

    def overlap(section):
        overlap_bench.run(section,case,live,quick)

    def sparse(section):
        for meta in sparse_bench.cases():
            case(section,meta,lambda row:sparse_bench.benchmark(row,quick) if live else None)

    def bindings(section):
        section.update(sparse_bench.binding_report())

    def rows():
        return [r for key in SECTIONS for r in receipt[key].get('runs',[])]

    def counters(section):
        section['cupti'] = []
        for r in rows():
            if not r.get('cupti_requested'):
                continue
            top = r.get('cupti_gpu_us',{})
            section['cupti'].append(dict(model=r.get('model',r.get('operand')),codec=r.get('codec'),
                ragged=r.get('ragged'),top_gpu_us=top,largest_gpu_time_kernel=next(iter(top),None),
                error=r.get('cupti_error'),total_gpu_us=r.get('cupti_total_gpu_us'),
                profile_gap_pct_of_gpu=r.get('profile_gap_pct_of_gpu'),
                launch_overhead_pct_of_gpu=r.get('launch_overhead_pct_of_gpu')))
        section['ncu'] = {}
        if live and args.ncu:
            for name in PROBES:
                section['ncu'][name] = ncu(name)
                write(args.out,receipt)
                if section['ncu'][name].get('reason')=='restricted_permissions':
                    break
        if not (any(r['top_gpu_us'] for r in section['cupti']) or
                any(r['status']=='pass' for r in section['ncu'].values())):
            section.update(verdict('skipped','no hardware counters collected'))

    def safety(section):
        tests = [r for r in rows() if r.get('status')!='skipped'] if live else [real_decode.mock_soak(4)]
        section.update(safety_summary(tests,live),
                       scope="device episode pools and graph teardown" if live else "CPU mock lifecycle only")
        if not tests or section["failed_episodes"]:
            raise ValueError("safety gate failed")

    for k,fn,targets in zip(SECTIONS,(training,masked,calibration,serving,cascade,dag,overlap,
                                      sparse,bindings,counters,safety),
                            (('bf16','fp8'),('masked',),(),('llama',),('cascade',),
                             (),(),(),(),(),PROBES),strict=True):
        if probe and probe not in targets:
            receipt[k] = verdict('skipped','outside counter probe')
        else:
            _section(receipt,k,fn,args.out)
    failed = any(receipt[k]['status']=='fail' for k in SECTIONS)
    receipt.update(verdict('fail' if failed else 'pass',offline))
    write(args.out,receipt)
    return receipt


def safety_summary(tests, live=True):
    failures = []
    for i,r in enumerate(tests):
        missing = [k for k in SAFETY if r.get(k) is None]
        if live and not r.get('safety_checked'):
            missing.append('safety_checked')
        if not r.get('nonfinite_checked',True):
            missing.append('nonfinite_checked')
        if missing or not r.get('residency_detached') or any(r.get(k) for k in SAFETY if k!='residency_detached'):
            failures.append(dict(index=i, missing=missing, **{k:r[k] for k in
                (*SAFETY,'model','d_model','batch','codec','m','splits') if k in r}))
    summary = {k:sum(r.get(k) or 0 for r in tests) for k in SAFETY if k!='residency_detached'}
    return dict(summary, episodes=len(tests), failed_episodes=failures,
                residency_detached=bool(tests) and all(r.get('residency_detached',False) for r in tests))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('dry_run','live'),required=True)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--profile',choices=('quick','full'),default='full')
    parser.add_argument('--ncu',action='store_true')
    parser.add_argument('--cupti',action='store_true')
    parser.add_argument('--probe',choices=PROBES,help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    result = run(args)
    return int(result['status']=='fail')


if __name__=='__main__':
    raise SystemExit(main())
