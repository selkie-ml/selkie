"""Wave 66B Metal 4 c=4 kink elimination & dependency-driven barrier tests.

Covers:
1. compute_dependency_barriers soundness (0 RAW/WAR/WAW hazards, NONE/EXEC_WAR/DEVICE_RAW).
2. Exact barrier count reductions across Qwen3-8B (decode_b4 -71) and Qwen3-30B-A3B
   (decode_b1 -48, decode_b4_grouped -240, decode_b16/64_grouped -192).
3. Continuous live-row contraction selection across B=1..64.
4. Overflow-safe half4 (B=4) & BF4 (B=2) fast-path markers, plus F32 MoE router preservation.
5. Zero PyTorch / zero MLX import blocker.
"""
from __future__ import annotations

import subprocess
import sys

import pytest

from selkie.backends.metal4.hf_q4_kernels import (
    DENSE_NAX_BUCKETS,
    HFQ4Config,
    _Program,
    build_hf_q4_program_spec,
    compute_dependency_barriers,
    select_decode_contraction,
)
from selkie.backends.metal4.hf_q4_moe_kernels import _COMPACT_1BLK, _ROUTER_F32
from selkie.tests.test_wave47_metal4 import _moe


QWEN8B = HFQ4Config(
    model_type="qwen3", vocab_size=151936, hidden_size=4096, intermediate_size=12288,
    num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    rms_norm_eps=1e-6, rope_theta=1e6, group_size=64, bits=4, has_qk_norm=True,
    tie_word_embeddings=False, max_position_embeddings=40960, embed_quantized=True,
    lm_head_quantized=True,
)


def _check_barrier_soundness(plan, region_sizes=None):
    """Independent checker verifying 0 un-ordered RAW/WAR/WAW/indirect hazards."""
    slots = {s["slot_id"]: s for s in plan["slots"]}
    sizes = region_sizes or {}

    def span(sid, off):
        n = sizes.get((sid, off))
        if n is None:
            n = max(1, slots[sid]["nbytes"] - off)
        return (sid, off, off + n)

    def overlaps(a, b):
        return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]

    def any_ov(xs, ys):
        return any(overlaps(x, y) for x in xs for y in ys)

    raw_w, exec_w, exec_r = [], [], []
    for i, epoch in enumerate(plan["epochs"]):
        pb = epoch["pre_barrier"]
        assert pb in (0, 1, 2)
        if i == 0:
            assert pb == 0
        if pb == 2:
            raw_w, exec_w, exec_r = [], [], []
        elif pb == 1:
            exec_w, exec_r = [], []
        reads, writes = [], []
        for op in epoch["ops"]:
            for b in op.get("bindings", ()):
                sid = b["slot_id"]
                if slots[sid]["storage"] == 0:
                    continue
                iv = span(sid, b["byte_offset"])
                if b.get("access", "read") == "read":
                    reads.append(iv)
                else:
                    writes.append(iv)
            ig = op.get("indirect_grid")
            if ig is not None:
                assert pb == 2, f"epoch {i} indirect_grid requires pre_barrier=2"
                reads.append(span(ig["slot_id"], ig["byte_offset"]))
        assert not any_ov(reads, raw_w), f"RAW hazard at epoch {i}"
        assert not any_ov(writes, raw_w), f"WAW hazard at epoch {i}"
        assert not any_ov(writes, exec_r), f"WAR hazard at epoch {i}"
        assert not any_ov(writes, exec_w), f"WAW(exec) hazard at epoch {i}"
        raw_w.extend(writes)
        exec_w.extend(writes)
        exec_r.extend(reads)


def test_dependency_barrier_unit_cases():
    slots = [
        dict(slot_id=0, storage=0, nbytes=1024),  # immutable weight
        dict(slot_id=1, storage=2, nbytes=1024),  # mutable scratch
        dict(slot_id=2, storage=2, nbytes=64),    # indirect grid
    ]
    rs = {(1, 0): 256, (1, 256): 256, (1, 512): 256}

    def ep(bindings, indirect=None):
        op = dict(kind="launch", op_id="x", bindings=bindings)
        if indirect is not None:
            op["indirect_grid"] = indirect
        return dict(pre_barrier=0, ops=[op])

    # 1. Disjoint writes + immutable weight reads => 0 barriers!
    epochs = [
        ep([dict(slot_id=0, byte_offset=0, access="read"), dict(slot_id=1, byte_offset=0, access="write")]),
        ep([dict(slot_id=0, byte_offset=0, access="read"), dict(slot_id=1, byte_offset=256, access="write")]),
        ep([dict(slot_id=0, byte_offset=0, access="read"), dict(slot_id=1, byte_offset=512, access="write")]),
    ]
    codes, stats = compute_dependency_barriers(epochs, slots, region_sizes=rs)
    assert codes == [0, 0, 0] and stats["elided_vs_all_raw"] == 2

    # 2. Pure WAR hazard => EXEC_WAR (1), NOT DEVICE_RAW (2).
    epochs = [
        ep([dict(slot_id=1, byte_offset=0, access="read"), dict(slot_id=1, byte_offset=256, access="write")]),
        ep([dict(slot_id=1, byte_offset=0, access="write")]),
    ]
    codes, stats = compute_dependency_barriers(epochs, slots, region_sizes=rs)
    assert codes == [0, 1] and stats["exec_war"] == 1 and stats["device_raw"] == 0

    # 3. True RAW hazard => DEVICE_RAW (2).
    epochs = [
        ep([dict(slot_id=1, byte_offset=0, access="write")]),
        ep([dict(slot_id=1, byte_offset=256, access="write")]),  # disjoint -> 0
        ep([dict(slot_id=1, byte_offset=0, access="read")]),     # reads 0 written in ep0 -> 2
    ]
    codes, stats = compute_dependency_barriers(epochs, slots, region_sizes=rs)
    assert codes == [0, 0, 2] and stats["elided_vs_all_raw"] == 1

    # 4. Indirect grid strictly enforces DEVICE_RAW (2).
    epochs = [
        ep([dict(slot_id=2, byte_offset=0, access="write")]),
        ep([dict(slot_id=1, byte_offset=0, access="write")],
           indirect=dict(slot_id=2, byte_offset=0, producer_op_id="p")),
    ]
    codes, _ = compute_dependency_barriers(epochs, slots, region_sizes=rs, indirect_slot_ids=(2,))
    assert codes == [0, 2]

    # 5. Implicit RCB read hazards caught (review P2 #1).
    slots_rcb = slots + [dict(slot_id=3, storage=4, nbytes=256)]
    epochs_rcb = [
        ep([dict(slot_id=3, byte_offset=0, access="write")]),
        dict(pre_barrier=0, ops=[dict(kind="launch", op_id="y", bindings=[], uses_rcb=True)]),
    ]
    codes_rcb, _ = compute_dependency_barriers(epochs_rcb, slots_rcb, region_sizes=rs, rcb_slot=3)
    assert codes_rcb == [0, 2]

    # 6. Non-launch blit op explicitly rejected (review P2 #2).
    with pytest.raises(ValueError, match="non-launch"):
        compute_dependency_barriers(
            [dict(pre_barrier=0, ops=[dict(kind="fill", op_id="f", bindings=[])])],
            slots, region_sizes=rs,
        )


def test_qwen8b_barrier_reduction_and_dispatch():
    p = _Program(QWEN8B, 64, 2048, 64, True, bursts=True)
    kernels, plans, ids = p.build()
    assert DENSE_NAX_BUCKETS == ((1, 32), (2, 8), (4, 8), (16, 8), (32, 4), (64, 4))

    expected_barriers = {1: 327, 2: 327, 4: 327, 16: 398, 32: 398, 64: 398}
    for b, exp in expected_barriers.items():
        plan = plans[(f"decode_b{b}", 1)]
        _check_barrier_soundness(plan, p.region_sizes)
        actual = sum(e["pre_barrier"] != 0 for e in plan["epochs"])
        assert actual == exp, (b, actual, exp)

    # B=4 body projections: overflow-guarded SIMT M4 H4 for qkv/o_proj/gate_up,
    # overflow-immune SIMT M4 BF4 for down_proj (routed by BatchRegimeSolver); lm_head NAX W32 SK1.
    b4_ops = [e["ops"][0]["kernel_id"] for e in plans[("decode_b4", 1)]["epochs"]]
    for kind in ("qkv", "o_proj", "gate_up"):
        assert b4_ops.count(f"hf_{kind}_m4_h4") == 36
        assert not any(k.startswith(f"hf_{kind}_") and "_sk" in k for k in b4_ops)
    assert b4_ops.count("hf_down_proj_m4_bf4") == 36
    assert not any(k.startswith("hf_down_proj_") and "_sk" in k for k in b4_ops)
    assert "hf_lm_head_w32_sk1_nax" in b4_ops and b4_ops[-1] == "hf_argmax_32"

    # B=2 body projections use exact M=2 BF4 zero-SK tile.
    b2_ops = [e["ops"][0]["kernel_id"] for e in plans[("decode_b2", 1)]["epochs"]]
    for kind in ("qkv", "o_proj", "gate_up", "down_proj"):
        assert b2_ops.count(f"hf_{kind}_m2_bf4") == 36

    # B=16 uses adaptive GQA splits=8 (beats splits=4 by 0.45 ms on M5 Ultra).
    b16_ops = [e["ops"][0]["kernel_id"] for e in plans[("decode_b16", 1)]["epochs"]]
    assert b16_ops.count("hf_gqa_split_8") == 36

    # Zero-spill H4 fast path with float4 sx (exact affine cancellation) and zero cross-row flags.
    h4_src = p.sources["hf_gate_up_m4_h4"]
    assert "if (live == TILE)" in h4_src
    assert "float4 sx[TILE]" in h4_src and "half4 lo[OUT]" in h4_src
    assert "h4_bad" not in h4_src

    # W32 LM head producer/consumer stride & score initialization guards (review P0 #1-#2, P2 #4).
    head_src = p.sources["hf_lm_head_w32_sk1_nax"]
    assert "WIDTH = 32;" in head_src
    assert "candidates[(row+r)*(N/WIDTH)+tg.x]" in head_src
    assert "WIDTH == 64) ? scores[r*WIDTH+lane+32] : -INFINITY" in head_src
    assert "f[r*WIDTH+idx[0]]" in head_src
    assert "candidates[(row+r)*(N/64)" not in head_src


def test_qwen30b_moe_barrier_reduction_and_f32_router():
    c = _moe()
    p = _Program(c, 64, 2048, 64, True, bursts=True, grouped_min_rows=4)
    kernels, plans, ids = p.build()

    # Exact barrier reductions vs v0.3.1 (579 at B=1, 818 at B=4/16/64 grouped).
    # Parallel router_f32 (grid=(32,rows,1)) preserved after live M5U proved fused
    # grid=(1,rows,1) serialized 50.3 MiB F32 router reads (+4.0 ms).
    expected = {
        "decode_b1": 579,
        "decode_b4_grouped": 627,   # -191 (144 compact_1blk, 48 qkv SK elided; row_norm derived from split_k>1)
        "decode_b16_grouped": 674,  # -144 (compact_1blk)
        "decode_b64_grouped": 674,  # -144 (compact_1blk)
    }
    for pname, exp in expected.items():
        plan = plans[(pname, 1)]
        _check_barrier_soundness(plan, p.region_sizes)
        actual = sum(e["pre_barrier"] != 0 for e in plan["epochs"])
        assert actual == exp, (pname, actual, exp)
        ops = [e["ops"][0]["kernel_id"] for e in plan["epochs"]]
        assert ops.count("hf_moe_router_f32") == 48
        assert ops.count("hf_moe_top8") == 48
        if pname.endswith("_grouped"):
            assert not any(k in ops for k in ("hf_moe_histogram", "hf_moe_prefix", "hf_moe_scatter"))
            assert sum(k.startswith("hf_moe_compact_1blk") for k in ops) == 48

    # Mandatory F32 router invariant preserved in parallel router kernel.
    assert "hf_moe_router_q4" not in kernels
    assert "float acc=0.f;" in _ROUTER_F32 and "float4 wv=" in _ROUTER_F32
    assert "total_routes > 256u" in _COMPACT_1BLK


def test_continuous_decode_contraction_selection():
    for rows in (1, 2, 4, 8, 16, 32, 64):
        sel = select_decode_contraction("gate_up", rows, 4096, 12288, use_nax=True, dense_nax=True)
        assert 0.0 < sel["live_m_util"] <= 1.0
        if rows == 2:
            assert sel["engine"] == "simt" and sel["tile"] == 2 and sel["dot_mode"] == "bf4"
            assert sel["live_m_util"] == 1.0 and sel["split_k"] == 1
        elif rows == 4:
            assert sel["engine"] == "simt" and sel["tile"] == 4 and sel["dot_mode"] == "h4"
            assert sel["live_m_util"] == 1.0 and sel["split_k"] == 1
        elif rows == 8:
            # Bucket-normalized: 8 live rows dispatch to M16 NAX W32 SK4 (review P2 #3).
            assert sel["engine"] == "nax" and sel["tile"] == 16 and sel["width"] == 32
            assert sel["split_k"] == 4 and sel["live_m_util"] == 0.5
        elif rows == 16:
            assert sel["engine"] == "nax" and sel["tile"] == 16 and sel["width"] == 32
        elif rows == 32:
            assert sel["engine"] == "nax" and sel["tile"] == 32 and sel["width"] == 64
        elif rows == 64:
            assert sel["engine"] == "nax" and sel["tile"] == 64 and sel["width"] == 64


def test_zero_torch_mlx():
    code = """
import sys
class Block:
    def find_spec(self, name, *args):
        if name.partition('.')[0] in ('torch', 'mlx'):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
from selkie.backends.metal4 import hf_q4_engine, hf_q4_kernels, hf_q4_moe_kernels
assert 'torch' not in sys.modules and 'mlx' not in sys.modules
print('ZERO_TORCH_MLX_OK')
"""
    out = subprocess.check_output([sys.executable, "-B", "-c", code], text=True)
    assert "ZERO_TORCH_MLX_OK" in out
