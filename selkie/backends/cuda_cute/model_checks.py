"""Offline CUDA model inventory, source generation and calibration replay."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import traceback

from selkie.autodiff import build_training_graph
from selkie.dsl import SharedPrefixAttnTile
from selkie.models.llama import decoder_fixture
from selkie.train_sim import TrainingConfig, simulate_training
from selkie.counters import KernelCounterRecord, ResidualCalibrator, validate_counter_records
from .cascade_attn import emit_cascade_prefix_attn_source, lower_shared_prefix_attn_tile
from .sku import sku_profile
from .certification import _write
from . import decode_helpers, graph_planning, masked_dw, overlap_bench, sparse_bench
from .train_emit import emit_cuda_training_plan, emit_cuda_training_source

SECTIONS = ('decoder_training','masked_dw','train_sim_calibration','serving_graphs',
            'cascade_attn','p03_cuda_graph_dag','p07_dx_dw_overlap','p011_sparse_attn',
            'track28_bindings','counters','safety')
CONFIGS = ((384,1),(384,4),(384,8),(384,16),(512,4),(512,8),(768,4))
SAFETY = ('verify_zero_u64','allocation_count','leaked_bytes','residency_detached','nonfinite_count')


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


def cascade_cases(models):
    for model in models[:2]:
        h, kv, d = (model[key] for key in ("n_heads", "kv_heads", "head_dim"))
        for b in (16, 32):
            for ragged in (False, True):
                for splits in (4, 8, 16):
                    yield dict(model=model["name"], batch=b, m=4, prefix=4096, suffix=256,
                               n_heads=h, kv_heads=kv, head_dim=d, splits=splits, ragged=ragged)
        for p, s in ((0, 0), (0, 17), (31, 0), (73, 13)):
            yield dict(model=model["name"], batch=2, m=4, prefix=p, suffix=s, n_heads=h,
                       kv_heads=kv, head_dim=d, splits=8, ragged=True)


def prepare_cascade(row):
    tile = SharedPrefixAttnTile("verification", shared_only=False, prefix_kv_splits=row["splits"],
                                suffix_mode="stream_grouped_cascade", kv_tile=64)
    dims = {k: row[k] for k in ("n_heads", "kv_heads", "head_dim")}
    desc = lower_shared_prefix_attn_tile(tile, arch="sm89", **dims, max_prefix_len=row["prefix"],
                                        max_suffix_len=row["suffix"], max_batch=row["batch"],
                                        max_verify_m=row["m"])
    source = emit_cascade_prefix_attn_source("sm89", **dims, prefix_kv_splits=row["splits"],
                                             q_macro=desc["q_macro"], kv_tile=desc["kv_tile"])
    row.update(partial_bytes=desc["partial_bytes"], source_bytes=len(source),
               prefix_kv_bytes=4*row["prefix"]*row["kv_heads"]*row["head_dim"],
               suffix_kv_bytes=4*row["batch"]*row["suffix"]*row["kv_heads"]*row["head_dim"])
    return desc, source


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


def run(args):
    receipt = dict(mode=args.mode, arch="sm89", profile=args.profile,
                   **{k: verdict("pending", "pending") for k in SECTIONS})
    write(args.out, receipt)
    quick = args.profile == "quick"
    offline = "offline plan"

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
        section["vram_limit_bytes"] = decode_helpers.LIMIT
        def execute(row):
            meta, *_ = training_plan(row["d_model"], row["batch"], row["codec"])
            row.update(meta)
            if row["estimated_bytes"] > decode_helpers.LIMIT:
                row.update(verdict("skipped", "skipped_vram"))
        for width, batch in CONFIGS[:2 if quick else None]:
            for codec in ("bf16", "fp8"):
                case(section, dict(d_model=width, batch=batch, codec=codec), execute)

    def masked(section):
        section.update(masked_dw.masked_plan())
        for shape in section["shapes"][:1 if quick else None]:
            case(section, shape.copy(), lambda row: None)

    models = decode_helpers.models()
    inventories = [decode_helpers.inventory(model) for model in models]

    def serving(section):
        section["models"] = inventories
        def execute(row):
            if row["fits_vram"]:
                row.update(decode_helpers.mock_soak(row["m"]), scope="mock graph lifecycle only")
            else:
                row.update(verdict("skipped", "skipped_vram"))
        for meta in inventories:
            for m in (1, 4):
                case(section, dict(meta, m=m), execute)

    def cascade(section):
        for row in cascade_cases(inventories):
            if not quick or row["splits"] == 8:
                case(section, row, prepare_cascade)

    def calibration(section):
        section.update(calibrate(receipt["decoder_training"]["runs"], False))

    def dag(section):
        section["order"] = "ABBA"
        for spec in models[:2]:
            for m in (1, 4):
                case(section, dict(model=spec.name, m=m),
                     lambda row: row.update(graph_planning.topology(spec, row["m"])))

    def overlap(section):
        overlap_bench.run(section, case, False, quick)

    def sparse(section):
        for meta in sparse_bench.cases():
            case(section, meta, lambda row: None)

    def bindings(section):
        section.update(sparse_bench.binding_report())

    def counters(section):
        section.update(verdict("skipped", "no hardware counters collected"))

    def safety(section):
        section.update(safety_summary([decode_helpers.mock_soak(4)], False),
                       scope="CPU mock lifecycle only")
        if section["failed_episodes"]:
            raise ValueError("safety gate failed")

    for key, fn in zip(SECTIONS, (training, masked, calibration, serving, cascade, dag,
                                  overlap, sparse, bindings, counters, safety), strict=True):
        _section(receipt, key, fn, args.out)
    failed = any(receipt[k]["status"] == "fail" for k in SECTIONS)
    receipt.update(verdict("fail" if failed else "pass", offline))
    write(args.out, receipt)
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
    parser.add_argument('--mode',choices=('dry_run',),required=True)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--profile',choices=('quick','full'),default='full')
    args = parser.parse_args(argv)
    result = run(args)
    return int(result['status']=='fail')


if __name__=='__main__':
    raise SystemExit(main())
