"""Specializations for Apple10 that leave the pinned launch tables unchanged."""
from functools import cache
from importlib.resources import files
import json
from math import prod

from ..._schedule import Schedule
from ...contracts import OrderPolicy, require
from ...ir import BoundedLoop, Fence, IndexExpr, Join, Load, MemSpace, Predicate, Store, kernel_recipe
from ...lower.signatures import check_projection_params
from ...ops import CATALOG, bf16_round, rotate128


def _w4a8_schedule(m, k, splits, groups, double_buffer_x):
    require(type(m) is int and 1 <= m <= 8 and type(k) is int and 0 < k < 131072
            and k % 32 == 0, "invalid projection rows or K alignment")
    split = next(s for s in splits if (k // 32) % s == 0)
    return Schedule(split_k=split, simdgroups=groups, double_buffer_x=double_buffer_x,
                    sync_mode="ltw_slab" if split > 1 else "none",
                    layout="col_panel64", matmul_engine="nax")


def o_proj_w4a8_schedule(m: int, *, k: int = 3072) -> Schedule:
    """Choose the widest aligned output projection split up to six pieces."""
    groups = 2 if m == 1 else (8 if m <= 4 else 4)
    return _w4a8_schedule(m, k, (6, 4, 3, 2, 1), groups, False)


def proj6_w4a8_schedule(m: int, *, k: int = 2304) -> Schedule:
    """Choose the widest aligned QKV split up to four pieces."""
    return _w4a8_schedule(m, k, (4, 3, 2, 1), 2 if m == 1 else 8, m > 1)


@cache
def lm_head_m4() -> Schedule:
    """Measured four-row, single-panel configuration for the 80-core Ultra."""
    table = json.loads(files("selkie").joinpath("tables", "apple10.json").read_text("utf-8"))
    row = table["profiles"]["m5_ultra_80c"]
    sched = Schedule(**row["multipanel_nax_lm_head"]["4"])
    require(table["version"] == 4 and row["cores"] == 80 and
            sched == Schedule(layout="col_panel64", matmul_engine="nax", double_buffer_x=False,
                              epilogue_mode="logits_and_tile_stats"),
            "invalid four-row LM head overlay")
    return sched


@cache
def lm_head_sg2() -> Schedule:
    """Measured 2-SIMD-group single-panel LM head configuration for 1..8 rows on Apple10."""
    table = json.loads(files("selkie").joinpath("tables", "apple10.json").read_text("utf-8"))
    row = table["profiles"]["m5_ultra_80c"]
    sched = Schedule(**row["multipanel_nax_lm_head"]["8"])
    require(table["version"] == 4 and row["cores"] == 80 and
            sched == Schedule(simdgroups=2, panels_per_tg=1, layout="col_panel64",
                              matmul_engine="nax", double_buffer_x=False,
                              epilogue_mode="logits_and_tile_stats"),
            "invalid two-SIMD-group LM head overlay")
    return sched


def o_gate_nax_n64(spec, sched):
    """Project the output gate and round only after the complete INT32 dot."""
    p = spec.params
    require(spec.name_prefix == "o_gate_nax_n64", "expected an output gate")
    check_projection_params(spec.name_prefix, sched, p)
    m, k, n, splits = p["m"], p["k"], p["n"], sched.split_k
    require(type(n) is int and n > 0 and n % 64 == 0, "o_gate dimensions")
    tiles = n // 64
    inputs = (("xq", "int8", (m, k)), ("aq", "float32", (m,)),
              ("wg", "int8", (tiles, k, 64)), ("sg", "float32", (n,)))
    require(tuple((t.name, t.dtype, t.shape) for t in spec.inputs[:4]) == inputs
            and spec.inputs[2].layout == "col_panel64", "o_gate input bounds")
    require(spec.outputs and spec.outputs[0].name == "out" and spec.outputs[0].dtype == "bfloat16"
            and spec.outputs[0].shape in ((m, n), (1, m, n)), "o_gate output bounds")
    require(bool(spec.ltw) == (splits > 1)
            and tuple(t.name for t in spec.inputs[4:]) == (("slab", "base_word") if spec.ltw else ())
            and tuple(t.name for t in spec.outputs[1:]) == (("scratch",) if spec.ltw else ()),
            "o_gate split bindings")
    dot = CATALOG["nax_i8"](("xq", "wg"))
    scale = CATALOG["dequant"](("aq", "sg"))
    if not spec.ltw:
        return kernel_recipe(spec, sched, grid=(tiles, 1, 1), sram={}, body=(dot, scale))
    stride = spec.ltw.stride
    domain = tuple(range(tiles))
    producers = tuple(tuple(t + z * tiles for z in range(splits)) for t in domain)
    scratch = IndexExpr(0, prod(spec.outputs[1].shape))
    continuation = (Load("scratch", scratch),
                    BoundedLoop("part", splits, (CATALOG["sum_partials"](("scratch",)),)),
                    scale, Store("out", IndexExpr(0, m*n)))
    join = Join(domain, producers, IndexExpr(0, tiles * stride, stride), splits, ("scratch",), continuation)
    return kernel_recipe(spec, sched, grid=(tiles, 1, splits), sram={"winner": 4},
                         body=(dot, Store("scratch", scratch), join))


def merge_order(mode: str) -> OrderPolicy:
    require(type(mode) is str and mode in ("ordered_24m", "bounded_tree4"), "invalid merge mode")
    return OrderPolicy.BOUNDED if mode == "bounded_tree4" else OrderPolicy.ORDERED


def merge_schedule(mode: str, splits: int) -> Schedule:
    """The tree changes FP32 association and must always be requested explicitly."""
    require(type(splits) is int and 2 <= splits < 2**31, "invalid merge splits")
    if merge_order(mode) is OrderPolicy.BOUNDED:
        require(splits % 4 == 0, "tree merge needs four equal quarters")
        return Schedule(simdgroups=4)
    return Schedule(simdgroups=1)


def flash_decoding_merge_24m(spec, sched):
    """One threadgroup owns one head of one row, including its unsigned peak."""
    p = spec.params
    m, splits, mode = p["m"], p["splits"], p["merge_mode"]
    require(spec.name_prefix == "flash_decoding_merge_24m" and type(m) is int and 1 <= m <= 8
            and p["local_quant"] is True and p["quantize_o"] is True
            and sched == merge_schedule(mode, splits), "invalid per-head merge specialization")
    inputs = tuple(t.name for t in spec.inputs)
    merge = CATALOG["merge_softmax"]
    finish = (bf16_round(("packed",)), rotate128())
    if mode == "ordered_24m":
        sram = {}
        body = (merge(inputs), *finish)
    else:
        sram = {"s_ml": 32, "s_o": 2048}
        # Four disjoint quarter states. Only the first SIMD group folds
        # these against the sink and writes the final rotated head.
        fold = merge((*sram, *inputs[2:]))
        body = (merge(inputs[:2], tuple(sram)), Fence.TG,
                Predicate("first_warp", (fold, *finish), "UniformSG"))
    kernel = kernel_recipe(spec, sched, grid=(m, 24, 1), sram=sram, body=body)
    _check_merge_ownership(kernel)
    return kernel


def _check_merge_ownership(kernel):
    """Check the new ownership domain independently of the eight-stripe recipe."""
    spec, sched = kernel.spec, kernel.schedule
    p = spec.params
    m, splits = p["m"], p["splits"]
    tree = p["merge_mode"] == "bounded_tree4"
    require(kernel.grid == (m, 24, 1) and sched.simdgroups == (4 if tree else 1)
            and spec.threads == spec.tg_stride == sched.simdgroups * 32
            and (not tree or splits % 4 == 0), "per-head merge ownership")
    for partial, name, width in zip(spec.inputs[:2], ("part_o", "part_ml"), (128, 2), strict=True):
        require(partial.name == name and partial.dtype == "float32" and
                partial.shape == (m, 24, splits, width), "attention partial bounds")
    require(tuple((t.name, t.dtype, t.shape) for t in spec.outputs) ==
            (("rot", "float32", (m, 3072)), ("peaks", "uint32", (m, 24))),
            "per-head merge output bounds")
    sram = {b.name: b.nbytes for b in kernel.buffers if b.space is MemSpace.THREADGROUP}
    require(sram == ({"s_ml": 32, "s_o": 2048} if tree else {}), "per-head merge SRAM bounds")
