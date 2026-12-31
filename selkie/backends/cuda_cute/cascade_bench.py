"""Paired L4 experiments with independent oracle samples and full output comparison."""
from selkie.dsl import SharedPrefixAttnTile
from .cascade_attn import (cascade_prefix_attn_reference, emit_cascade_prefix_attn_source,
                           lower_shared_prefix_attn_tile)
from .real_cuda import compile_kernels, errors, paired, profile_call


def cases(models):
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


def prepare(row):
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


def benchmark(row, pool, desc, source):
    import torch
    b, m, p, s, h, kv, d = (row[k] for k in ("batch", "m", "prefix", "suffix",
                                             "n_heads", "kv_heads", "head_dim"))
    splits = row["splits"]
    gen = torch.Generator(device="cuda").manual_seed(43)
    def random(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)
    q = random(b,m,h,d)
    pk, pv = random(p,kv,d), random(p,kv,d)
    sk, sv = random(b,s,kv,d), random(b,s,kv,d)
    lo = 3 if p and row["ragged"] else 0
    lengths = [[max(0,n-(i*7%41 if row["ragged"] else 0)) for i in range(b)] for n in (p,s)]
    pl, sl = [torch.tensor(r, device="cuda", dtype=torch.int32) for r in lengths]
    tree = torch.tensor([[1,3,5,11]]*b, device="cuda", dtype=torch.int32)
    partial = torch.empty(desc["partial_shape"], device="cuda")
    baseline, cascade = (torch.empty_like(q,dtype=torch.float32) for _ in range(2))
    names = tuple(k["name"] for k in desc["kernels"])
    launch = compile_kernels(source, names)
    def call(i, result):
        launch(names[i], desc["kernels"][i]["grid"], desc["kernels"][i]["block"][0], q,pk,pv,sk,sv,pl,sl,tree,
               partial,result,b,m,p,s,lo)
    def a():
        call(2,baseline)
    def both():
        call(0,cascade)
        call(1,cascade)
    samples, ams, bms = paired(a, both)
    # Count issued prefix rows per KV head. Physical DRAM traffic requires counters.
    reads = sum(max(0,x-lo) for x in lengths[0])
    issued = (p-lo)*desc["kernels"][0]["grid"][2]
    row.update(abba_ms=samples, baseline_ms=ams, cascade_ms=bms, speedup=ams/bms,
               prefix_kv_read_reduction_ratio=reads/issued if issued else None,
               read_scope="logical CTA loads before cache", ancestors=[1,3,5,11],
               **errors(cascade,baseline))
    # Sample all four tree positions of the final stream and one GQA head.
    group = kv-1
    sample = lambda x: x[:,group:group+1].float().cpu().tolist()
    oracle = cascade_prefix_attn_reference(q[-1:,:,-1:].float().cpu().tolist(),sample(pk),sample(pv),
        [sample(sk[-1])],[sample(sv[-1])], prefix_len=lengths[0][-1],suffix_len=lengths[1][-1],
        canon_lo=lo, ancestors=[[1,3,5,11]], prefix_kv_splits=splits)
    ref = torch.tensor(oracle, device="cuda")
    row["oracle_last_stream_head"] = errors(cascade[-1:,:,-1:],ref)
    profile_call(row, both)
    if not (torch.allclose(cascade,baseline,atol=1e-4,rtol=1e-4)
            and torch.allclose(cascade[-1:,:,-1:],ref,atol=1e-4,rtol=1e-4)):
        raise ValueError("cascade parity failed")
