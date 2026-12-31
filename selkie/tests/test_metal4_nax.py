"""Portable proofs for the Metal backend. No device SDK is required."""
from dataclasses import replace
from math import prod
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.base import BackendRunnerBase
from selkie.backends.metal4_nax.emit import OrderedIntrinsicStream, _flash_producer, collect_intrinsics, emit_checked
from selkie.backends.metal4_nax.superkernels import o_gate_nax_n64
from selkie.backends.metal_common import region_primitive as region
from selkie.backends.metal_common.runtime import _definition
from selkie.contracts import VerificationError
from selkie.ir import (BoundedLoop, Fence, IndexExpr, IntrinsicCall, Join, KernelSpec, Predicate, QuantizedContract,
                       Schedule, SegmentedGridUnion, Store, TensorSpec, kernel_recipe)
from selkie.lower.check import _ownership, verify_paired_qkv_owners, verify_typed_kernel
from selkie.lower.counters import BACKING_WORDS, STRIDE, paired_qkv_arrivals, verify_paired_qkv
from selkie.lower.signatures import kernel_signature, paired_qkv_owners, proj6_coeff_layout, validate_projection_split
from selkie.ops import CATALOG


def _projection(kind, groups, split, m=8, *, residual_dtype=None, nq=6552, emit_oq=True):
    """Minimal typed fixture for the projection, scratch and ownership checks."""
    sched = Schedule(simdgroups=groups, split_k=split, sync_mode="ltw_slab" if split > 1 else "none")
    paired = kind == "proj6_post_qkv_n64"
    dense = kind == "o_proj_int32_splitk_conv_res"
    p = dict(m=m, split_k=split, has_bias=False, tree_mode=True, hist_w=m+3)
    inputs, sram, body = (), {}, []
    arch = QuantizedContract("w8a8_nax", split_k=split)
    if dense:
        p.update(n=2304, k=3072, local_quant=True, has_residual=True)
        if residual_dtype:
            p["residual_dtype"] = residual_dtype
        inputs = (TensorSpec("residual", residual_dtype or "float32", (1, m, 2304)),)
        tiles = 36
        sram.update(staged=m*(3072//split), sx=4*m)
        body.extend((CATALOG["quantize_row"](writes=("staged", "sx")), Fence.TG))
    else:
        p.update(k=2304, nq=nq, nk=1024, nv=1024, h=24, hd=128, rel_dim=16,
                 kv_heads=8, shared_input=nq == 6552, sliding=False, dynamic_taps=True)
        if not emit_oq:
            p["emit_oq"] = False
        q_end = (nq + 63) // 64
        bounds = (q_end, q_end + 16, q_end + 32) if paired else (103, 119, 135, 143)
        arch = SegmentedGridUnion((arch,)*len(bounds), bounds)
        tiles = bounds[-1]
        if not paired:
            body.append(CATALOG["dyn_taps"]())
    spec = kernel_signature(kind, arch, inputs, (), sched, p, lpt_families=(),
                            slab_words=BACKING_WORDS, stride=STRIDE)
    body.append(CATALOG["nax_i8"]())
    post = []
    if spec.ltw:
        slots = spec.ltw.counter_slots
        owners = paired_qkv_owners(nq) if paired else tuple((t,) for t in range(slots))
        producers = tuple(tuple(z*tiles+t for z in range(split) for t in owner) for owner in owners)
        arrivals = tuple(map(len, producers)) if paired else split
        sram["winner"] = 4
        post.append(CATALOG["sum_partials"]())
    if paired or dense:
        sram["raw_tg"] = 2*m*(128 if paired else 64)
        post.extend((CATALOG["dequant"](writes=("raw_tg",)), Fence.TG))
        ops = ("query_scale", "dyn_taps", "lag_conv", "kv_pack") if paired else ("lag_conv",)
        post.extend(CATALOG[name]() for name in ops)
    else:
        post.append(CATALOG["dequant"]())
    if spec.ltw:
        body.append(Store("scratch", IndexExpr(0, prod(spec.outputs[0].shape))))
        body.append(Join(tuple(owner[0] for owner in owners), producers,
                         IndexExpr(0, slots*STRIDE, STRIDE), arrivals, ("scratch",), tuple(post)))
    else:
        if paired:
            tiles = len(spec.params["panel_owners"])
        body.extend(post)
    return kernel_recipe(spec, sched, grid=(tiles, 1, split), body=body, sram=sram)


def _projection_source(kernel, *, legacy_taps=False):
    def rebuild(spec, sched):
        if spec.name_prefix == "o_gate_nax_n64":
            return o_gate_nax_n64(spec, sched)
        p = spec.params
        expected = _projection(spec.name_prefix, sched.simdgroups, sched.split_k, m=p["m"],
                               residual_dtype=p.get("residual_dtype"), nq=p.get("nq", 6552),
                               emit_oq=p.get("emit_oq", True))
        if legacy_taps:
            expected = replace(expected, grid=(135 + 64 // sched.simdgroups, 1, 1))
        return expected

    def verify(candidate):
        return verify_typed_kernel(candidate, build_typed_kernel=rebuild)

    _, source, _ = emit_checked(verify(kernel), verify_typed_kernel=verify)
    groups = kernel.schedule.simdgroups
    assert f"Threads={groups*32}u, SG={groups}u" in source
    assert f"execution_simdgroups<{groups}>" in source
    assert source.count("{") == source.count("}")
    return source


@pytest.mark.parametrize("groups", [2, 4, 8])
@pytest.mark.parametrize("m", [1, 4, 8])
def test_paired_projection_rows(groups, m):
    source = _projection_source(_projection("proj6_post_qkv_n64", groups, 4, m))
    loop = source.split("for (uint row=warp; row<M; row+=SG) {")[1]
    query, kv = loop.split("bool is_key=plane==1;")
    assert "continue;" in query and "return;" not in loop
    assert "pack_rne(values" in kv and "threadgroup_barrier" not in loop
    assert sorted(row for warp in range(groups) for row in range(warp, m, groups)) == list(range(m))


@pytest.mark.parametrize("nq,q_end", [(3480, 55), (6552, 103)])
@pytest.mark.parametrize("split", [2, 3, 4, 6])
def test_paired_width_coverage(nq, q_end, split):
    owners = paired_qkv_owners(nq)
    verify_paired_qkv_owners(owners, nq)
    assert tuple(panel for group in owners for panel in group) == tuple(range(q_end + 32))
    assert owners[24:-16] == tuple((i,) for i in range(48, q_end))
    assert owners[-16] == (q_end, q_end + 1)
    assert owners[-8] == (q_end + 16, q_end + 17)
    counts = paired_qkv_arrivals(split, nq)
    verify_paired_qkv(counts, split, nq)
    assert counts == tuple(c for group in owners for c in ((2*split, 0) if len(group) == 2 else (split,)))
    with pytest.raises(VerificationError):
        verify_paired_qkv_owners(owners[:-1] + (owners[-2],), nq)
    with pytest.raises(VerificationError):
        verify_paired_qkv((*counts[:-1], 1), split, nq)
    kernel = _projection("proj6_post_qkv_n64", 4, split, nq=nq, emit_oq=False)
    source = _projection_source(kernel)
    assert kernel.grid == (q_end + 32, 1, split)
    assert kernel.spec.outputs[-1].shape == (split, 8, (q_end + 32)*64)
    assert f"QEnd={q_end}u, KEnd={q_end+16}u" in source
    assert f"BaseTiles={q_end+32}u, PStride={(q_end+32)*64}u" in source
    assert "raw_tg[item]=value;" in source and "oq" not in source
    assert "if (bad_col<H*HD) query[" in source
    assert "if (bad_col<H*(HD+R)) rel[" in source and "if (bad_col<H*(HD+R+1)) sinks[" in source
    join = kernel.body[-1]
    with pytest.raises(VerificationError, match="producer arrival coverage"):
        swapped = (join.producers[1], join.producers[0], *join.producers[2:])
        _projection_source(replace(kernel, body=(*kernel.body[:-1], replace(join, producers=swapped))))


def test_paired_width_validation():
    assert proj6_coeff_layout(True) == proj6_coeff_layout(True, 6552)
    assert paired_qkv_owners() == paired_qkv_owners(6552)
    assert paired_qkv_arrivals(4) == paired_qkv_arrivals(4, 6552)
    for func, args in ((proj6_coeff_layout, (False,)), (paired_qkv_owners, ()),
                       (verify_paired_qkv_owners, ((),)), (paired_qkv_arrivals, (4,)),
                       (verify_paired_qkv, ((), 4))):
        with pytest.raises(VerificationError, match="invalid paired QKV width"):
            func(*args, nq=3481)


@pytest.mark.parametrize("split", [1, 4])
@pytest.mark.parametrize("nq", [3480, 6552])
def test_optional_raw_query_output(split, nq):
    kernel = _projection("proj6_post_qkv_n64", 4, split, nq=nq, emit_oq=False)
    source = _projection_source(kernel)
    original = _projection_source(_projection("proj6_post_qkv_n64", 4, split, nq=nq))
    assert "oq[" in original and "oq" not in source
    assert [line for line in original.splitlines() if "oq[" not in line] == source.splitlines()
    assert f"auto sk=coeff+{nq};" in source and f"auto q_scale=coeff+{nq+2048};" in source
    assert "query[(head*M+row)*HD+lane+u*32]" in source
    assert "rel[(rh*M+row)*R+lane]" in source and "sinks[lane*M+row]" in source
    assert "tap_matrix+(is_key?0u:Taps*K)" in source
    if nq == 3480:
        assert "plane==0 ? xq : (plane==1 ? xk : xv)" in source
        assert "plane==0 ? aq : (plane==1 ? ak : av)" in source
    if split == 1:
        assert kernel.grid[0] == len(paired_qkv_owners(nq))
        assert "raw_tg[mr*width+col-left]=value;" in source and "base<left+width" in source
        assert "partials" not in source and "atomic_fetch" not in source
    else:
        assert "oq[bad_row*NQ+bad_col]" in original


@pytest.mark.parametrize("split", [1, 4])
@pytest.mark.parametrize("nq", [3480, 6552])
def test_paired_raw_query_signature(split, nq):
    kernel = _projection("proj6_post_qkv_n64", 4, split, m=4, nq=nq)
    spec = kernel.spec
    outputs = (TensorSpec("oq", "bfloat16", (1, 4, nq)),
               TensorSpec("query", "bfloat16", (1, 24, 4, 128)),
               TensorSpec("rel", "bfloat16", (1, 24, 4, 16)),
               TensorSpec("sinks", "float32", (1, 24, 4)),
               TensorSpec("k", "uint8", (1, 8, 4, 128)),
               TensorSpec("v", "uint8", (1, 8, 4, 128)),
               TensorSpec("k_history", "float32", (1, 7, 1024)),
               TensorSpec("v_history", "float32", (1, 7, 1024)))

    def signature(bindings, **flags):
        return kernel_signature(spec.name_prefix, spec.archetype, (), bindings, kernel.schedule,
                                dict(spec.params, **flags), lpt_families=(),
                                slab_words=BACKING_WORDS, stride=STRIDE)

    # The fixture's only output is the split scratch allocation, if any.
    assert signature(outputs).outputs == signature(outputs, emit_oq=True).outputs == outputs + spec.outputs
    reduced = signature(outputs, emit_oq=False)
    assert reduced.outputs == outputs[1:] + spec.outputs
    assert signature(outputs[1:], emit_oq=False) == reduced
    with pytest.raises(VerificationError, match="requires oq"):
        signature(outputs[1:])


def _gate(groups, split):
    m, k, n = 4, 2304, 3072
    sched = Schedule(simdgroups=groups, split_k=split, layout="col_panel64", matmul_engine="nax",
                     sync_mode="ltw_slab" if split > 1 else "none")
    inputs = (TensorSpec("xq", "int8", (m, k)), TensorSpec("aq", "float32", (m,)),
              TensorSpec("wg", "int8", (n//64, k, 64), layout="col_panel64"),
              TensorSpec("sg", "float32", (n,)))
    outputs = (TensorSpec("out", "bfloat16", (1, m, n)),)
    arch = QuantizedContract("w8a8_nax", split_k=split)
    spec = kernel_signature("o_gate_nax_n64", arch, inputs, outputs, sched, dict(m=m, k=k, n=n),
                            lpt_families=(), slab_words=BACKING_WORDS, stride=STRIDE)
    return o_gate_nax_n64(spec, sched)


@pytest.mark.parametrize("groups", [2, 4, 8])
@pytest.mark.parametrize("split", [1, 2, 4])
def test_output_gate(groups, split):
    kernel = _gate(groups, split)

    def verify(candidate):
        return verify_typed_kernel(candidate, build_typed_kernel=o_gate_nax_n64)

    plan = verify(kernel)
    _, source, _ = emit_checked(plan, verify_typed_kernel=verify)
    assert kernel.grid == (48, 1, split) and plan.threadgroup == (32*groups, 1, 1)
    assert plan.sram == ({"winner": 4} if split > 1 else {})
    assert "matmul2d_descriptor(16,64,dynamic_length_v<int>,false,false,false)" in source
    assert f"execution_simdgroups<{groups}>" in source and f"Piece={2304//split}u" in source
    assert "decltype(b),int32_t>" in source and "#pragma clang fp contract(off)" in source
    assert "history" not in source and "raw_tg" not in source
    assert source.count("{") == source.count("}")
    if split == 1:
        assert kernel.spec.ltw is None and not plan.scratch
        assert "out[mr*C+col]=bfloat(float(dot_i)*(aq[mr]*sg[col]));" in source
        assert all(word not in source for word in ("partials", "base_word", "slab", "scratch", "atomic_fetch"))
    else:
        assert kernel.spec.ltw.counter_slots == 48 and plan.scratch[0].shape == (split, 4, 3072)
        assert "out[bad_row*C+bad_col]=bfloat(NAN);" in source and "uint left=base;" in source
        assert "if (left+bad_sc<C) bad_s[" in source
        assert source.index("partials[(split*M+mr)*C+col]=dot_i;") < source.index("atomic_fetch_add_explicit")
        assert source.index("if (!is_last) return;") < source.index("total+=partials[(part*M+rr)*C+cc];")
        after_join = source.split("if (!is_last) return;", 1)[1]
        assert "#pragma clang fp contract(off)" in after_join
        assert after_join.index("#pragma clang fp contract(off)") < after_join.index(
            "out[rr*C+cc]=bfloat(float(total)*(aq[rr]*sg[cc]));")
        assert "out[rr*C+cc]=bfloat(float(total)*(aq[rr]*sg[cc]));" in source


def test_output_gate_validation():
    name = "o_gate_nax_n64"
    with pytest.raises(VerificationError, match="local quantization"):
        validate_projection_split(name, Schedule(), k=2304, m=4, local_quant=True)
    for split, sync, k in ((3, "ltw_slab", 2304), (2, "none", 2304), (1, "ltw_slab", 2304),
                           (4, "ltw_slab", 2336), (1, "none", 131072)):
        with pytest.raises(VerificationError):
            validate_projection_split(name, Schedule(split_k=split, sync_mode=sync), k=k, m=4)
    with pytest.raises(VerificationError, match="simdgroups"):
        _projection_source(_gate(1, 1))
    kernel = _gate(4, 2)
    with pytest.raises(VerificationError, match="tile coverage"):
        _projection_source(replace(kernel, grid=(47, 1, 2)))
    with pytest.raises(VerificationError, match="o_gate SRAM bounds"):
        _ownership(kernel, {}, {"winner": 4, "raw_tg": 4})
    with pytest.raises(VerificationError, match="o_gate dimensions"):
        spec = replace(kernel.spec, params=dict(kernel.spec.params, n=3071))
        _ownership(replace(kernel, spec=spec), {}, {"winner": 4})


@pytest.mark.parametrize("groups", [2, 4, 8])
@pytest.mark.parametrize("split", [1, 4])
def test_dynamic_tap_coverage(groups, split):
    kernel = _projection("proj6_nax", groups, split)
    source = _projection_source(kernel)
    assert "uint tap = (tile - BaseTiles) * 8u + warp" in source
    assert "tap < min((tile - BaseTiles + 1u) * 8u, 2u * Taps); tap += SG" in source
    assert ("if (split != 0u) return;" in source) == (split > 1)
    taps = [tap for tile in range(kernel.grid[0]-135) for warp in range(groups)
            for tap in range(tile*8+warp, min((tile+1)*8, 64), groups)]
    assert sorted(taps) == list(range(64))
    if split == 1 and groups < 8:
        # The original dispatch's excess tiles exit without projecting.
        _projection_source(replace(kernel, grid=(135 + 64//groups, 1, split)), legacy_taps=True)
    with pytest.raises(VerificationError, match="dynamic tap coverage"):
        _projection_source(replace(kernel, grid=(142, 1, split)))


@pytest.mark.parametrize("groups", [2, 4, 8])
@pytest.mark.parametrize("split", [4, 6, 12])
@pytest.mark.parametrize("dtype", [None, "bfloat16"])
def test_local_projection_residual(groups, split, dtype):
    kernel = _projection("o_proj_int32_splitk_conv_res", groups, split, residual_dtype=dtype)
    source = _projection_source(kernel)
    assert f"Piece={3072//split}u" in source and "staged[M * Piece]" in source
    term = "float(residual[row*C+c])" if dtype else "residual[row*C+c]"
    assert f"out[row*C+c]=conv+{term};" in source
    after_join = source.split("if (!is_last) return;", 1)[1]
    assert "#pragma clang fp contract(off)" in after_join
    assert after_join.index("#pragma clang fp contract(off)") < after_join.index("bf16_fence")
    wrong = "float32" if dtype else "bfloat16"
    buffers = tuple(replace(b, dtype=wrong) if b.name == "residual" else b for b in kernel.buffers)
    with pytest.raises(VerificationError, match="residual dtype"):
        _projection_source(replace(kernel, buffers=buffers))


def test_projection_ownership_limits():
    with pytest.raises(VerificationError, match="paired QKV ownership"):
        _projection_source(_projection("proj6_post_qkv_n64", 4, 4, m=2))
    for kind in ("proj6_post_qkv_n64", "proj6_nax", "o_proj_int32_splitk_conv_res"):
        with pytest.raises(VerificationError, match="ownership|tap coverage|local quantization"):
            _projection_source(_projection(kind, 1, 4))


def test_flash_static_probability_tile():
    source = _flash_producer(dict(tree_mode=True, capacity=4096, extent=256, splits=20, rel_dim=16))
    assert "pv_desc = matmul2d_descriptor(16, 128, 32," in source
    assert "prob[16 * 32]" in source and "kvbuf[32 * 128]" in source


@pytest.mark.parametrize("tree", [False, True])
def test_flash_key_prefetch(tree):
    p = dict(m=4, tree_mode=tree, capacity=4096, extent=256, splits=20, rel_dim=16)
    original = _flash_producer(p)
    assert _flash_producer(dict(p, prefetch_k=False)) == original and "kbits" not in original
    source = _flash_producer(dict(p, prefetch_k=True))
    start, full = source.split("for (long tile = split; tile < k; tile += Splits)")
    full, tail = full.split("// Without a boundary pass")
    assert tail == original.split("// Without a boundary pass")[1]
    assert "uint2 kbits[4];" in start and "if (split < k)" in start
    assert "long next_tile = tile + Splits;" in full and "if (next_tile < k)" in full
    assert "long(split) * 32" in start and "long(next_tile) * 32" in full
    for i in range(4):
        load = f"kbits[{i}] = *reinterpret_cast<device const uint2*>(keys + key_off + (tid + {128*i}) * 8);"
        assert start.count(load) == full.count(load) == 1
        assert f"flash_unpack8(kvbuf + (tid + {128*i}) * 8, kbits[{i}]);" in full
        assert full.index("qk.run(") < full.index(load) < full.index("pv.run(")
    assert "keys + kv_off" not in full and "values + kv_off" in full
    assert source.count("threadgroup ") == original.count("threadgroup ")
    buffers = {key: TensorSpec(key, "float32", (4, 24, 20, width))
               for key, width in (("part_o", 128), ("part_ml", 2))}
    sram = dict(qbuf=4096, kvbuf=8192, prob=1024, scores=2048, carry=64)
    spec = KernelSpec("flash_decoding_producer", None, (), (), dict(p, prefetch_k=True))
    kernel = kernel_recipe(spec, Schedule(), grid=(20, 8, 1), body=(), sram=sram)
    _ownership(kernel, buffers, sram)
    with pytest.raises(VerificationError, match="prefetch_k"):
        _ownership(replace(kernel, spec=replace(spec, params=dict(p, prefetch_k=1))), buffers, sram)
    with pytest.raises(VerificationError, match="SRAM"):
        _ownership(kernel, buffers, dict(sram, kbits=32))


def test_nested_occurrences_keep_reads_and_control_paths():
    a, b, c = [IntrinsicCall("matmul2d", (key,)) for key in ("first", "second", "third")]
    join = Join((0,), ((0, 1),), IndexExpr(0, 32), 2, ("scratch",), (c,))
    body = (BoundedLoop("tile", 3, (a, Predicate("live", (b,)))), join)
    calls = collect_intrinsics(body)
    assert isinstance(calls, OrderedIntrinsicStream)
    assert [(op.index, op.name) for op in calls] == [
        (0, "matmul2d"), (1, "matmul2d"), (2, "atomic_add_acq_rel"), (3, "matmul2d")]
    paths = [op.path for op in calls]
    assert len(set(paths)) == 4
    assert "loop" in paths[0] and "predicate" in paths[1]
    assert "publication" in paths[2] and "continuation" in paths[3]
    with pytest.raises(ValueError):
        calls.consume("atomic_add_acq_rel")
    assert calls.consume("matmul2d") is a
    assert calls.consume("matmul2d") is b
    with pytest.raises(ValueError):
        calls.assert_exhausted()
    assert calls.consume("atomic_add_acq_rel") is join.publication[1]
    assert calls.take_all("matmul2d") == (c,)
    calls.assert_exhausted()
    with pytest.raises(ValueError):
        calls.consume("matmul2d")
    with pytest.raises(ValueError):
        calls.consume("missing")
    assert collect_intrinsics(body).take_all("matmul2d") == (a, b, c)


def test_managed_encoder_only():
    source = Path(region.__file__).with_name("region_mlx.cpp").read_text()
    for token in ("enc.start_concurrent()", "enc.set_input_array", "enc.set_output_array",
                  "enc.add_temporaries", "MTLMathModeSafe", "verify_abi", "writable MLX alias",
                  "row_contiguous", "a.offset()", "buffer(a).length"):
        assert token in source
    for token in ("commit", "waitUntilCompleted", "endEncoding"):
        assert token not in source


def test_region_checks_epoch_dependencies():
    p = region.RegionBuilder()
    p.input("x", (32,), "int8")
    a = p.add("producer", "", "", {"x": "x"}, {"y": ("y", (32,), "float32")},
              (32, 1, 1), 32, keep=False)
    b = p.add("consumer", "", "", {"y": "y"}, {"z": ("z", (32,), "bool_")},
              (32, 1, 1), 32)
    p.epoch(a, b)
    with pytest.raises(ValueError, match="sibling"):
        p.lower()
    with pytest.raises(ValueError, match="duplicate"):
        p.input("x", (32,), "int8")
    assert not region.region_primitive_available(np)


@pytest.mark.parametrize("dtype", ["bool_", "int8", "uint8", "uint32", "int32", "float32", "bfloat16"])
def test_region_types_and_explicit_join(dtype):
    p = region.RegionBuilder()
    p.input("x", (32,), dtype)
    def copy(src, dst):
        return p.add(dst, "", "y[i] = x[i];", {"x": src}, {"y": (dst, (32,), dtype)},
                     (32, 1, 1), 32, keep=dst == "c")
    a, b = copy("x", "a"), copy("x", "b")
    p.epoch(a, b)
    p.epoch(copy("a", "c"))
    specs, ops, epochs = p.lower()
    assert epochs == ((True, (0, 1)), (False, (2,)))
    assert specs[-1] == ("c", (32,), dtype, True)
    assert ops[2][4][:ops[2][5]] == (1, 2)
    assert "region_edge0" in ops[2][1]
    assert p.lower("serial")[2] == tuple((False, (i,)) for i in range(3))


def test_definition_cache_accepts_only_static_metadata():
    sdk = SimpleNamespace(fast=SimpleNamespace(metal_kernel=lambda **kwargs: object()))
    args = ("name", "header", "source", ("x",), ("y",))
    try:
        assert _definition(sdk, *args) is _definition(sdk, *args)
        assert _definition.cache_info().hits == 1
        with pytest.raises(TypeError):
            _definition(sdk, *args[:-1], (np.ones(1),))
    finally:
        _definition.cache_clear()


def test_episode_wipes_writable_views_on_exception():
    x = np.ones(12, np.float32)
    snapshot = np.ones(12, np.float32)
    snapshot.flags.writeable = False
    with pytest.raises(RuntimeError):
        with BackendRunnerBase.episode(np) as owned:
            owned.append({"views": (x[::2], x[1::2]), "snapshot": snapshot})
            raise RuntimeError("aborted episode")
    assert not x.any() and snapshot.all() and not owned


def test_ltw_device_guard_bounds_and_reservation_subset():
    # Every counter tile accesses ctr[CounterBase + t * stride] for t in 0..slots-1.
    # On the 393,217-word slab (indices 0..393,216 inclusive, all cleared to 0),
    # max valid CounterBase is words - 1 - (slots - 1) * stride, so max index == 393,216 < 393,217
    # (preserving metal_forge's frozen test_compiled_ltw_disjoint_counters at off=LTW_SLAB_WORDS-33)
    # while static CounterAllocator reservations stay strictly within 0..393,216 - slots*stride <= last_base.
    from selkie.backends.metal4_nax.emit import _ltw_last_base
    from selkie.ir import KernelSpec, LastTileWins
    from selkie.lower.counters import CounterAllocator

    for slots in (1, 2, 36, 135, 12288):
        slab = TensorSpec("slab", "uint32", (BACKING_WORDS,))
        spec = KernelSpec("o_proj_int32_splitk_conv_res", None, (slab,), (),
                          ltw=LastTileWins(slots, 12, STRIDE))
        node = Join((), ((),), IndexExpr(0, slots * STRIDE, STRIDE), 12, (), ())
        last_base = _ltw_last_base(spec, node)
        assert last_base == BACKING_WORDS - 1 - (slots - 1) * STRIDE
        assert last_base % STRIDE == 0
        assert last_base + (slots - 1) * STRIDE == BACKING_WORDS - 1 < BACKING_WORDS
        assert last_base + slots * STRIDE >= BACKING_WORDS
        # Every static CounterAllocator base_word fits strictly inside the device guard.
        res = CounterAllocator.allocate([slots])[0]
        assert res.base_word <= last_base
    # 2-slot boundary used by frozen metal_forge test_compiled_ltw_disjoint_counters:
    spec2 = KernelSpec("o_proj_int32_splitk_conv_res", None,
                       (TensorSpec("slab", "uint32", (BACKING_WORDS,)),), (),
                       ltw=LastTileWins(2, 12, STRIDE))
    assert _ltw_last_base(spec2, Join((), ((),), IndexExpr(0, 2 * STRIDE, STRIDE), 12, (), ())) == BACKING_WORDS - 33
    # 36-slot boundary: max accessed index is 392,096 + 35*32 = 393,216 < 393,217.
    spec36 = KernelSpec("o_proj_int32_splitk_conv_res", None,
                        (TensorSpec("slab", "uint32", (BACKING_WORDS,)),), (),
                        ltw=LastTileWins(36, 12, STRIDE))
    assert _ltw_last_base(spec36, Join((), ((),), IndexExpr(0, 36 * STRIDE, STRIDE), 12, (), ())) == 392096
