"""Closed Metal 4 lowering. Only verified dimensions, constants and schedules specialize code."""
from dataclasses import dataclass
from math import prod
import struct

from ...ir import BoundedLoop, CheckedPlan, Fence, IntrinsicCall, Join, Predicate
from ...lower.signatures import proj6_coeff_layout
from ..metal_common.headers import _FLASH_MATH, _FLASH_NAX, _HEADER, _NV, _PACKED, _ROTATE
from .superkernels import merge_order

_BARRIER = 'threadgroup_barrier(mem_flags::mem_threadgroup);'


def _float(number):
    return f"as_type<float>({struct.unpack('I', struct.pack('f', number))[0]}u)"


def _constants(**dims):
    return 'constexpr uint ' + ', '.join(f'{key}={val}u' for key, val in dims.items()) + ';\n'


@dataclass(frozen=True, slots=True)
class IntrinsicOccurrence:
    path: tuple
    index: int
    call: IntrinsicCall

    @property
    def name(self):
        return self.call.name


def _walk(body, path=()):
    """Visit each static call once, retaining both branches of a Join."""
    for pos, node in enumerate(body):
        here = (*path, pos)
        if isinstance(node, BoundedLoop):
            yield from _walk(node.body, (*here, "loop", node.var))
        elif isinstance(node, Predicate):
            yield from _walk(node.body, (*here, "predicate", node.condition))
        elif isinstance(node, Join):
            yield from _walk(node.publication, (*here, "publication"))
            yield from _walk(node.continuation_stmts, (*here, "continuation"))
        elif isinstance(node, IntrinsicCall):
            yield here, node


class OrderedIntrinsicStream:
    """Keep the entire source-order trace, even after a template consumes its calls."""

    def __init__(self, body):
        self.occurrences = tuple(IntrinsicOccurrence(path, i, call)
                                 for i, (path, call) in enumerate(_walk(body)))
        self._pending = list(self.occurrences)

    def __iter__(self):
        return iter(self.occurrences)

    def __contains__(self, name):
        return any(op.name == name for op in self._pending)

    def consume(self, name):
        first = self._pending[0] if self._pending else None
        if first is None or first.name != name:
            raise ValueError(f"expected {name}, found {first}")
        return self._pending.pop(0).call

    def take_all(self, name):
        matches = tuple(op.call for op in self._pending if op.name == name)
        self._pending = [op for op in self._pending if op.name != name]
        return matches

    def expect(self, *names):
        """Bind a template fragment in order, rejecting reordered operations."""
        for name in names:
            self.consume(name)

    def assert_exhausted(self):
        if self._pending:
            raise ValueError(f"unconsumed intrinsic {self._pending[0]}")


def collect_intrinsics(body):
    return OrderedIntrinsicStream(body)


def _instructions(body):
    """Flatten template fences, leaving the Join's publication to _ltw."""
    for node in body:
        if isinstance(node, (Predicate, BoundedLoop)):
            yield from _instructions(node.body)
        elif isinstance(node, Join):
            yield node
            yield from _instructions(node.continuation_stmts)
        elif isinstance(node, (IntrinsicCall, Fence)):
            yield node


def emit_checked(plan: CheckedPlan, *, verify_typed_kernel):
    """Lower a closed sequence to its fixed Metal intrinsic implementations."""
    if not isinstance(plan, CheckedPlan) or verify_typed_kernel(plan.kernel) != plan:
        raise ValueError("stale or altered checked plan")
    kernel = plan.kernel
    spec, sched = kernel.spec, kernel.schedule
    kind, p, threads = spec.name_prefix, spec.params, plan.threadgroup[0]
    header = _HEADER
    meta = dict(grid=plan.grid, sram=dict(plan.sram), est_vgprs=kernel.est_vgprs)
    if spec.stage or spec.outputs != plan.outputs:
        meta["outputs"] = tuple(t.name for t in plan.outputs)
    if spec.stage:
        meta["inputs"] = tuple(t.name for t in plan.inputs)
    source = _constants(M=p['m'], Threads=threads, SG=sched.simdgroups)
    calls = collect_intrinsics(kernel.body)
    if kind.startswith("flash_decoding_"):
        if "extent" not in p:
            raise ValueError("legacy FlashDecoding plans have no Metal implementation")
        header += _FLASH_MATH
        if kind == "flash_decoding_producer":
            tile = ("fp8_unpack", "matmul2d", "fp8_unpack", "bf16_round", "online_softmax_update", "matmul2d")
            calls.expect("hoist_rel", "stage_x", *tile, *tile, "stage_x", "online_softmax_update")
            calls.assert_exhausted()
            return header + _FLASH_NAX, source + _flash_producer(p), meta
        if "merge_mode" in p:
            meta["order_policy"] = merge_order(p["merge_mode"]).value
        if p.get("merge_mode") == "bounded_tree4":
            calls.expect("merge_softmax")
        calls.expect("merge_softmax", "bf16_round")
        if p["quantize_o"]:
            header += _ROTATE
            calls.expect("rotate128")
            if not p.get("local_quant"):
                calls.expect("quantize_row")
        calls.assert_exhausted()
        return header, source + _flash_merge(p), meta
    source += """uint tid=thread_position_in_threadgroup.x, lane=tid&31u, warp=tid>>5;
uint tile=threadgroup_position_in_grid.x, plane=threadgroup_position_in_grid.y;
"""
    instructions = tuple(_instructions(kernel.body))
    join = next((op for op in instructions if isinstance(op, Join)), None)
    if kind == "router_bitonic_lpt_schedule":
        calls.expect("route_select", "simd_sum", "bitonic_half", "bitonic_merge", "bitonic_split4",
                     "work_priority", "bitonic_half", "bitonic_merge")
        body = _router_lpt(plan)
    elif kind.startswith('moe_'):
        header += _PACKED + (_NV if 'nvfp4' in kind else '')
        if kind in ("moe_nvfp4_swiglu_lpt", "moe_nvfp4_down_conv_res_m8"):
            body = _moe_lpt(plan, calls)
        else:
            if "stage_x" in calls:
                calls.expect("stage_x")
            calls.expect("packed_dot")
            if p.get("fused_conv_res"):
                calls.expect("reduce_topk", "lag_conv")
            body = _moe(kind, p, sched, meta)
    elif "kv_pack" in calls and kind == "post_qkv_prep":
        header += _PACKED
        body = _post(p, calls)
    elif "route_partition" in calls:
        calls.expect("route_logits", "route_select", "route_order", "route_partition")
        body = _router(p)
    else:
        if p.get("codec") == "w4a8_nax":
            header += '#include <metal_packed_numeric>\n#include <metal_tensor>\n'
        header += '#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n'
        if kind in ('proj6_nax', 'proj6_post_qkv_n64'):
            if kind == 'proj6_post_qkv_n64':
                header += _PACKED
            body = _proj6(plan, join, calls, instructions)
        elif kind == 'o_gate_nax_n64':
            body = _o_gate(plan, join, calls)
        else:
            body = _dense(plan, join, calls, instructions)
    calls.assert_exhausted()
    return header, source + body, meta


def _prefetch_keys(tile):
    """One complete committed tile, four eight-byte reads per thread."""
    loads = "\n            ".join(
        f"kbits[{i}] = *reinterpret_cast<device const uint2*>(keys + key_off + (tid + {128*i}) * 8);"
        for i in range(4))
    return f"""if ({tile} < k) {{
            long key_off = (long(kv) * Capacity + long({tile}) * 32) * 128;
            {loads}
        }}"""


def _flash_visit(p, boundary):
    """Use the same MPP operands and softmax arithmetic for every complete tile."""
    anc_stride = 16 if p.get("m", 8) > 8 else 8
    prefetch = not boundary and p.get("prefetch_k", False)
    advance = "\n        long next_tile = tile + Splits;\n        " + _prefetch_keys("next_tile") if prefetch else ""
    offsets, keys, values, unpack = [], [], [], []
    for i in range(4):
        linear = f"(tid + {128*i}) * 8"
        off = f"kv_off + {linear}"
        if boundary:
            slot = f"tree_anc[lead * {anc_stride} + (time{i} - pos)]" if p["tree_mode"] else f"time{i} - pos"
            offsets.append(f"""
        int time{i} = base + (tid >> 4) + {i*8};
        long off{i} = time{i} < pos ? {off}
            : (long(kv) * M + ({slot})) * 128 + (tid & 15) * 8;""")
            kp = f"(time{i} < pos ? keys : block_k) + off{i}"
            vp = f"(time{i} < pos ? values : block_v) + off{i}"
        else:
            kp, vp = f"keys + {off}", f"values + {off}"
        bits = f"kbits[{i}]" if prefetch else f"*reinterpret_cast<device const uint2*>({kp})"
        keys.append(f"flash_unpack8(kvbuf + {linear}, {bits});")
        values.append(f"vbits[{i}] = *reinterpret_cast<device const uint2*>({vp});")
        unpack.append(f"flash_unpack8(kvbuf + {linear}, vbits[{i}]);")
    bias = "\n                    ".join(
        f"bias += dot(rq{i}, load4(proj_t + long(lag) * R + {4*i}));" for i in range(p["rel_dim"] // 4))
    logits = "".join(f"""
            {{
                int c = {8*i} + stripe, lag = end - base - c;
                float bias = 0.f;
                if (uint(lag) < Extent) {{
                    {bias}
                }}
                logits[{i}] = scores[r * 32 + c] * scale + float(bfloat(bias));
                next = fmax_nan(next, logits[{i}]);
            }}""" for i in range(4))
    probs = "".join(f"""
            float weight{i} = flash_weight(logits[{i}], next);
            subtotal += weight{i};
            prob[r * 32 + {8*i} + stripe] = half(weight{i});""" for i in range(4))
    if boundary:
        update = """
            auto coord = acc.get_multidimensional_index(el);
            int qr = coord[1];
            if (batch & (1u << (qr / 3))) {
                long idx = ((row0 + qr / 3) * 24 + kv * 3 + qr % 3) * long(Splits) + split;
                acc[el] = part_o[idx * 128 + coord[0]] * carry[qr];
            } else {
                acc[el] = 0.f;
            }"""
        skip = """ else if (r < active_rows) {
            if (!stripe) carry[r] = 0.f;
            for (int c = stripe; c < 32; c += 8) prob[r * 32 + c] = half(0);
        }"""
    else:
        update = "acc[el] *= carry[acc.get_multidimensional_index(el)[1]];"
        skip = ""
    indent = "\n        "
    return f"""
        long kv_off = (long(kv) * Capacity + base) * 128;{''.join(offsets)}
        {indent.join(keys)}
        {_BARRIER}
        qk.run(tq, tkv, ts);
        {_BARRIER}
        uint2 vbits[4];
        {indent.join(values)}
        if (r < active_rows && ({'batch' if boundary else 'valid_m'} & row_bit)) {{
            float4 logits;
            float next = peak;{logits}
            for (ushort step = 1; step < 8; step *= 2)
                next = fmax_nan(next, simd_shuffle_xor(next, step));
            float alpha = mass == 0.f ? 0.f : flash_weight(peak, next);
            if (!stripe) carry[r] = alpha;
            float subtotal = 0.f;{probs}
            for (ushort step = 1; step < 8; step *= 2)
                subtotal += simd_shuffle_xor(subtotal, step);
            mass = mass * alpha + subtotal;
            peak = next;
        }}{skip}
        {indent.join(unpack)}
        {_BARRIER}
        for (ushort el = 0; el < acc.get_capacity(); ++el) {{
            if (!acc.is_valid_element(el)) continue;
            {update}
        }}{advance}
        pv.run(tp, tkv, acc);
        {_BARRIER}
"""


def _flash_suffix(p):
    """One SIMD group per token, three heads with compile-time register indices."""
    init, update, store = [], [], []
    for h in range(3):
        init.append(f"""
        int src{h} = (kv * 3 + {h}) * M + row;
        float4 qtail{h} = load4(query + src{h} * 128 + 4 * lane);
        float relq{h} = lane < R ? float(rel[src{h} * R + lane]) : 0.f;
        int sr{h} = j * 3 + {h};
        long idx{h} = (row * 24 + kv * 3 + {h}) * long(Splits) + split;
        float2 state{h} = boundary ? ml[idx{h}] : local_ml[sr{h}];
        float4 num{h} = boundary ? out4[idx{h} * 32 + lane] : local_o[sr{h} * 32 + lane];""")
        update.append(f"""
            {{
                float bias = float(bfloat(simd_sum(coeff * relq{h})));
                float logit = simd_sum(dot(key4, qtail{h})) * scale + bias;
                float next = fmax_nan(state{h}.x, logit);
                float keep = state{h}.y == 0.f ? 0.f : flash_weight(state{h}.x, next);
                float add = flash_weight(logit, next);
                num{h} = num{h} * keep + val4 * add;
                state{h} = float2(next, state{h}.y * keep + add);
            }}""")
        store.append(f"""
        if (!lane) ml[idx{h}] = state{h};
        out4[idx{h} * 32 + lane] = num{h};""")
    return f"""
if (suffix_m) {{
    {_BARRIER}
    if (j < active_tokens && (suffix_m & (1u << j))) {{
        int row = row0 + j;
        int last = pos + {'tree_depth[row]' if p['tree_mode'] else 'row'};{''.join(init)}
        for (int t = (last / 32) * 32; t <= last; ++t) {{
            int slot = t < pos ? t : {'tree_anc[row * ' + str(16 if p.get('m', 8) > 8 else 8) + ' + (t - pos)]' if p['tree_mode'] else 't - pos'};
            long off = (long(kv) * (t < pos ? Capacity : M) + slot) * 128 + 4 * lane;
            float4 key4 = flash_unpack4((t < pos ? keys : block_k) + off);
            float4 val4 = flash_unpack4((t < pos ? values : block_v) + off);
            int distance = last - t;
            float coeff = lane < R && distance < Extent ? float(proj_t[long(distance)*R + lane]) : 0.f;
            {''.join(update)}
        }}
        {''.join(store)}
    }}
}}
"""


def _flash_producer(p):
    anc_stride = 16 if p.get("m", 8) > 8 else 8
    validate = group = ""
    preload = "\nuint2 kbits[4];\n" + _prefetch_keys("split") if p.get("prefetch_k", False) else ""
    if p["tree_mode"]:
        validate = f"""
    for (int d = 0; d <= depth; ++d) {{
        if (uint(tree_anc[physical * {anc_stride} + d]) >= M) {{
            fits = false;
            break;
        }}
    }}"""
        group = f"""
        int lead = row0 + int(ctz(rem));
        for (int candidate = 0; candidate < active_tokens; ++candidate) {{
            if (!(rem & (1u << candidate))) continue;
            for (int d = 0; d < prefix; ++d) {{
                if (tree_anc[(row0 + candidate) * {anc_stride} + d] != tree_anc[lead * {anc_stride} + d]) {{
                    batch &= ~(1u << candidate);
                    break;
                }}
            }}
        }}"""
    hoist = "".join(f"""
float4 rq{i} = live ? load4(rel + src * R + {4*i}) : float4(0.f);""" for i in range(p["rel_dim"] // 4))
    return f"""
constexpr int Capacity = {p['capacity']}, Splits = {p['splits']}, R = {p['rel_dim']}, Extent = {p['extent']};
int tid = int(thread_position_in_threadgroup.x), lane = tid & 31, j = tid >> 5;
int split = int(threadgroup_position_in_grid.x), kv = int(threadgroup_position_in_grid.y);
int row0 = int(threadgroup_position_in_grid.z) * 4;
int active_tokens = min(4, int(M) - row0), active_rows = active_tokens * 3;
int pos = position[0], k = max(pos, 0) / 32, stop = k * 32;
int prefix = 32 - (pos & 31), b_split = k % Splits, next_split = (k + 1) % Splits;
uint cross_m = 0u, stay_m = 0u;
for (int u = 0; u < active_tokens; ++u) {{
    int physical = row0 + u;
    int depth = {'tree_depth[physical]' if p['tree_mode'] else 'physical'};
    if (uint(depth) >= M || pos < 0 || pos > Capacity - 1 - depth) continue;
    bool fits = true;{validate}
    if (!fits) continue;
    if (depth >= prefix) cross_m |= 1u << u;
    else stay_m |= 1u << u;
}}
uint valid_m = cross_m | stay_m;
uint suffix_m = split == b_split ? stay_m : (split == next_split ? cross_m : 0u);
bool boundary = split == b_split && cross_m != 0u;
auto ml = reinterpret_cast<device float2*>(part_ml);
auto out4 = reinterpret_cast<device float4*>(part_o);
if (!valid_m || (split >= k && !boundary && !suffix_m)) {{
    if (j < active_tokens) {{
        for (int h = 0; h < 3; ++h) {{
            long idx = ((row0 + j) * 24 + kv * 3 + h) * long(Splits) + split;
            if (!lane) ml[idx] = float2(-INFINITY, 0.f);
            out4[idx * 32 + lane] = float4(0.f);
        }}
    }}
    return;
}}

alignas(16) threadgroup half qbuf[16 * 128], kvbuf[32 * 128], prob[16 * 32];
alignas(16) threadgroup float scores[16 * 32], carry[16];
constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, false);
constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32,
    false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk_desc, execution_simdgroups<4>> qk;
matmul2d<pv_desc, execution_simdgroups<4>> pv;
auto tq = tensor(qbuf, dextents<int,2>{{128,16}}, array<int,2>{{1,128}});
auto tkv = tensor(kvbuf, dextents<int,2>{{128,32}}, array<int,2>{{1,128}});
auto ts = tensor(scores, dextents<int,2>{{32,16}}, array<int,2>{{1,32}});
auto tp = tensor(prob, dextents<int,2>{{32,16}}, array<int,2>{{1,32}});
auto acc = pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tkv), float>();
for (ushort el = 0; el < acc.get_capacity(); ++el)
    if (acc.is_valid_element(el)) acc[el] = 0.f;

const float scale = rsqrt(128.f) / 16.f;
int r = tid >> 3, stripe = tid & 7;
int token = row0 + r / 3, src = (kv * 3 + r % 3) * M + token;
uint row_bit = 1u << (r / 3);
bool live = r < active_rows && (valid_m & row_bit);
int end = live ? pos + {'tree_depth[token]' if p['tree_mode'] else 'token'} : -1;
if (!live) {{
    if (!stripe) carry[r] = 0.f;
    for (int c = stripe; c < 32; c += 8) prob[r * 32 + c] = half(0);
}}{hoist}
for (int u = tid; u < 16 * 32; u += 128) {{
    int qr = u / 32;
    int qi = ((kv * 3 + qr % 3) * M + row0 + qr / 3) * 128 + 4 * (u % 32);
    reinterpret_cast<threadgroup half4*>(qbuf)[u] =
        qr < active_rows && (valid_m & (1u << (qr / 3))) ? half4(load4(query + qi)) : half4(0);
}}
{_BARRIER}
float peak = -INFINITY, mass = 0.f;{preload}
for (long tile = split; tile < k; tile += Splits) {{
        int base = int(tile * 32);
        {_flash_visit(p, False)}
}}

// Without a boundary pass the suffix can reuse the dead K/V and score tiles.
// Otherwise checkpoint all rows to this group's own disjoint output slices.
auto local_o = reinterpret_cast<threadgroup float4*>(kvbuf);
auto local_ml = reinterpret_cast<threadgroup float2*>(scores);
if (!stripe && r < active_rows) {{
    long idx = (token * 24 + kv * 3 + r % 3) * long(Splits) + split;
    if (!boundary && (suffix_m & row_bit)) local_ml[r] = float2(peak, mass);
    else ml[idx] = float2(peak, mass);
}}
for (ushort el = 0; el < acc.get_capacity(); ++el) {{
    if (!acc.is_valid_element(el)) continue;
    auto coord = acc.get_multidimensional_index(el);
    int qr = coord[1];
    if (qr >= active_rows) continue;
    uint bit = 1u << (qr / 3);
    long idx = ((row0 + qr / 3) * 24 + kv * 3 + qr % 3) * long(Splits) + split;
    if (!boundary && (suffix_m & bit))
        reinterpret_cast<threadgroup float*>(kvbuf)[qr * 128 + coord[0]] = acc[el];
    else part_o[idx * 128 + coord[0]] = (valid_m & bit) ? acc[el] : 0.f;
}}
if (boundary) {{
    threadgroup_barrier(mem_flags::mem_device);
    uint rem = cross_m;
    for (int pass = 0; pass < 4 && rem; ++pass) {{
        uint batch = rem;{group}
        rem &= ~batch;
        int base = stop;
        // Only matching rows update peak and mass. PV reloads their checkpoint
        // and clears every other accumulator before touching this path's V.
        {_flash_visit(p, True)}
        if (!stripe && (batch & row_bit)) {{
            long idx = (token * 24 + kv * 3 + r % 3) * long(Splits) + split;
            ml[idx] = float2(peak, mass);
        }}
        for (ushort el = 0; el < acc.get_capacity(); ++el) {{
            if (!acc.is_valid_element(el)) continue;
            auto coord = acc.get_multidimensional_index(el);
            int qr = coord[1];
            if (!(batch & (1u << (qr / 3)))) continue;
            long idx = ((row0 + qr / 3) * 24 + kv * 3 + qr % 3) * long(Splits) + split;
            part_o[idx * 128 + coord[0]] = acc[el];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_device);
}}
{_flash_suffix(p)}
"""


def _flash_fold(start="0", stop="Splits", *, shared=False):
    index = "" if shared else "        long idx = (row * 24 + h) * long(Splits) + s;\n"
    state = "s_ml[s]" if shared else "reinterpret_cast<device const float2*>(part_ml)[idx]"
    vector = "s_o[s][lane]" if shared else "reinterpret_cast<device const float4*>(part_o)[idx * 32 + lane]"
    return f"""    for (uint s = {start}; s < {stop}; ++s) {{
{index}        float2 state = {state};
        float pm = state.x, pl = state.y;
        if (pl == 0.f && is_neg_inf_b(pm)) continue;
        float next = fmax_nan(m, pm);
        float keep = flash_weight(m, next), add = flash_weight(pm, next);
        o = o * keep + {vector} * add;
        l = l * keep + pl * add;
        m = next;
    }}"""


def _flash_merge(p):
    sink = "-INFINITY"
    if p["explicit_sinks"]:
        sink = "sinks[h * M + row]"
    elif p["gate_offset"] >= 24:
        sink = "float(packed[gate_base - 24 + h])"
    quantize = p["quantize_o"]
    local = p.get("local_quant", False)
    wide = p.get("merge_mode", "default") != "default"
    tree = p.get("merge_mode") == "bounded_tree4"
    fold = _flash_fold()
    prologue = "threadgroup uint parts[8];\nuint bits = 0u;" if quantize else ""
    if local:
        prologue = "uint kv = threadgroup_position_in_grid.y;\nthreadgroup uint parts[3];"
    if wide:
        prologue = ""
    if tree:
        fold = _flash_fold(stop="4u", shared=True)
        prologue = f"""uint h = threadgroup_position_in_grid.y;
threadgroup float2 s_ml[4];
threadgroup float4 s_o[4][32];
uint warp = tid >> 5;
constexpr uint quarter = Splits / 4u;
{{
    float m = -INFINITY, l = 0.f;
    float4 o = float4(0.f);
{_flash_fold("warp * quarter", "(warp + 1u) * quarter")}
    if (!lane) s_ml[warp] = float2(m, l);
    s_o[warp][lane] = o;
}}
{_BARRIER}"""
    heads, stores = [], []
    for i in range(1 if local else 3):
        head = "kv * 3u + (tid >> 5)" if local else f"(tid >> 5) + {8*i}"
        if wide:
            head = "threadgroup_position_in_grid.y"
        consume = f"reinterpret_cast<device bfloat4*>(out)[row * 768 + tid + {256*i}] = rounded;"
        if local:
            consume = """float4 rotated0 = rotate128(float4(rounded), lane);
    uint4 a = as_type<uint4>(rotated0) & 0x7fffffffu;
    reinterpret_cast<device float4*>(rot)[(row * 24u + h) * 32u + lane] = rotated0;
    uint bits = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
    if (!lane) """ + ("peaks[row * 24u + h] = bits;" if wide else "parts[tid >> 5] = bits;")
        elif quantize:
            consume = f"""rotated{i} = rotate128(float4(rounded), lane);
    uint4 a = as_type<uint4>(rotated{i}) & 0x7fffffffu;
    bits = max(bits, max(max(a.x, a.y), max(a.z, a.w)));"""
            prologue += f"\nfloat4 rotated{i};"
            stores.append(f"q[tid + {256*i}] = bad ? char4(0) : char4(rint(clamp(rotated{i} * inv, -127.f, 127.f)));")
        begin = "if (warp == 0u) {" if tree else f"{{\n    uint h = {head};"
        heads.append(f"""
{begin}
    float m = {sink}, l = {'1.f' if sink != '-INFINITY' else '0.f'};
    float4 o = 0.f;
{fold}
    float4 result = (is_nan_b(m) || as_type<uint>(m) == 0x7f800000u)
        ? float4(as_type<float>(0x7fc00000u))
        : ((l == 0.f && is_neg_inf_b(m)) ? float4(0.f) : o / l);
    float4 gate = load4(packed + gate_base + h * 128 + lane * 4);
    bfloat4 rounded = bfloat4((result / 32.f) * (1.f / (1.f + exp(-gate))));
    {consume}
}}""")
    body = _constants(Splits=p["splits"], Stride=p["stride"], GateOffset=p["gate_offset"]) + f"""
uint row = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x, lane = tid & 31;
long gate_base = long(row) * Stride + GateOffset;
{prologue}
{''.join(heads)}
"""
    if not quantize or wide:
        return body
    if local:
        return body + """
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!tid) peaks[row * 8u + kv] = max(parts[0], max(parts[1], parts[2]));
"""
    return body + """
bits = simd_max(bits);
if (!lane) parts[tid >> 5] = bits;
threadgroup_barrier(mem_flags::mem_threadgroup);
bits = simd_max(lane < 8 ? parts[lane] : 0u);
bool bad = bits >= 0x7f800000u;
float peak = max(as_type<float>(bits), 1e-8f);
if (!tid) scales[row] = bad ? as_type<float>(0x7f800000u) : peak / 127.f;
float inv = 127.f / peak;
auto q = reinterpret_cast<device char4*>(dst) + row * 768;
""" + "\n".join(stores) + "\n"


def _router(p):
    m, e, r = p['m'], p['n_experts'], p['m'] * p['top_k']
    mask = 'leader_masks[0]=uint(heads); leader_masks[1]=uint(heads>>32);' if p['emit_leader_masks'] else ''
    init = ''.join(f'float acc{i}=0.f;\n' for i in range(m))
    dots = ''.join(f'if ({i}<active) acc{i}+=dot(load4(x+{i}*D+a),weight4);\n' for i in range(m))
    reduce = ''.join(f"""
    if ({i}<active) {{
        if (lane<D%4) acc{i}+=float(x[{i}*D+tail])*float(w[pair*D+tail]);
        float total{i}=simd_sum(acc{i});
        if (!lane) scores[{i}*E+pair]=total{i};
    }}""" for i in range(m))
    return _constants(E=e, D=p['d'], R=r, Top=p['top_k'], Limit=p['max_run_len']) + f"""
threadgroup float scores[M*E];
threadgroup uint chosen[R], ordered[R];
uint active=uint(clamp(int(active_M[0]),1,int(M))), live=active*Top;
for (uint pair=warp; pair<E; pair+=SG) {{
    {init}for (uint a=4*lane; a+3<D; a+=128) {{
        float4 weight4=load4(w+pair*D+a);
        {dots}}}
    uint tail=D-D%4+lane;{reduce}
}}
{_BARRIER}
if (!warp) {{
    bool good=active==uint(active_M[0]);
    for (uint check=lane; check<active*E; check+=32)
        good=good && finite_bits(scores[check]) && finite_bits(bias[check%E]);
    bool valid=simd_all(good);
    if (!lane) valid_flag[0]=uint(valid);
}}
if (warp<active) {{
    float ceiling=INFINITY;
    uint previous=0;
    for (uint rank=0; rank<Top; ++rank) {{
        float high=-INFINITY;
        uint best=E;
        for (uint candidate=lane; candidate<E; candidate+=32) {{
            float corrected=1.f/(1.f+exp(-scores[warp*E+candidate]))+bias[candidate];
            if ((as_type<uint>(corrected)&0x7fffffffu)>0x7f800000u) corrected=-INFINITY;
            if ((!rank || corrected<ceiling || (corrected==ceiling && candidate>previous))
                && (corrected>high || (corrected==high && candidate<best))) {{ high=corrected; best=candidate; }}
        }}
        ceiling=simd_max(high);
        previous=simd_min(high==ceiling ? best : E);
        if (!lane) chosen[warp*Top+rank]=previous;
    }}
}}
{_BARRIER}
uint route=warp*Top+lane;
float prob=lane<Top && route<live ? 1.f/(1.f+exp(-scores[warp*E+chosen[route]])) : 0.f;
float norm=simd_sum(prob)+1.e-20f;
if (lane<Top && warp<M) probs[route]=prob/norm*{_float(p['route_scale'])};
if (tid<live) {{
    uint expert=chosen[tid], pos=0;
    for (uint j=0; j<live; ++j) pos+=uint(chosen[j]<expert || (chosen[j]==expert && j<tid));
    experts[pos]=ordered[pos]=expert;
    lhs[pos]=tid/Top; inv[tid]=pos;
}} else if (tid<R) experts[tid]=lhs[tid]=inv[tid]=0;
{_BARRIER}
if (tid<R) {{
    uint count=0, start=0;
    ulong heads=0;
    while (start<live) {{
        uint end=start+1;
        while (end<live && end-start<Limit && ordered[end]==ordered[start]) ++end;
        if (count==tid) {{ run_start[tid]=start; run_expert[tid]=ordered[start]; run_len[tid]=end-start; }}
        heads|=1ul<<start; ++count; start=end;
    }}
    if (tid>=count) run_start[tid]=run_expert[tid]=run_len[tid]=0;
    if (!tid) {{ n_runs[0]=count; n_runs[1]=live; {mask} }}
}}
"""


def _conv(tree, current, previous, bias, dest, kv=False, dynamic=False, inactive=""):
    if tree:
        check = 'uint(cursor[0])<W && uint(cursor[1])<W && uint(cursor[2])<W'
        base, index, prior = 'uint(cursor[prefix])', 'uint(lags[row*4+lag])', 'uint(cursor[src])'
    else:
        check = 'uint(offset[0])<=W-3'
        base, index, prior = 'offset[0]+prefix', 'row+3-lag', 'offset[0]+src'
    hist, history, taps = ('past_in', 'past_out', 'weights') if kv else ('hist', 'history', 'taps')
    return f"""
bool cursor_ok={check};
for (uint extra=M+3+row; extra<W; extra+=M) {history}[extra*C+c]=0.f;
for (uint prefix=row; prefix<3; prefix+=M)
    {history}[prefix*C+c]=cursor_ok ? {hist}[({base})*C+c] : NAN;
{inactive}
float raw=cursor_ok ? float({current}) : NAN;
{history}[(3+row)*C+c]=raw;
float acc=0.f;
#pragma unroll
for (uint lag=0; lag<4; ++lag) {{
    uint src={index};
    if (src<3-lag || src>row+3-lag || (!lag && src!=row+3) || !cursor_ok) {{ acc=NAN; continue; }}
    float past=src<3 ? float({hist}[({prior})*C+c]) : float({previous});
    acc+=past*({taps}[lag*C+c]{'+dyn[lag]' if dynamic else ''});
}}
float conv=bf16_fence((acc{bias}+raw)*rsqrt({'9.f' if dynamic else '5.f'}));
{dest}
"""


def _ltw_last_base(spec, node) -> int:
    """Largest CounterBase keeping every accessed counter index strictly < slab words."""
    words = next(t.shape[0] for t in spec.inputs if t.name == 'slab')
    step = node.counter_expr.step
    last_base = words - 1 - (spec.ltw.counter_slots - 1) * step
    if last_base < 0:
        raise ValueError("LTW counter reservation exceeds slab capacity")
    return last_base


def _ltw(spec, node):
    """Publish coherent partials once per TG. Only the last arrival reduces."""
    release, arrival, acquire = node.publication
    atomic, winner = arrival.writes
    flags = {Fence.DEVICE: "mem_flags::mem_device",
             Fence.DEVICE_TG: "mem_flags::mem_device | mem_flags::mem_threadgroup"}
    last_base = _ltw_last_base(spec, node)
    affine = spec.params.get("codec") == "w4a8_nax"
    scalar, zero = ("float", "0.f") if affine else ("int", "0")
    if spec.name_prefix.startswith("proj6"):
        poison_scratch = f'bad_s[(threadgroup_position_in_grid.z*M+bad_sr)*PStride+tile*64u+bad_sc]={zero};'
    else:
        poison_scratch = f'if (left+bad_sc<C) bad_s[(threadgroup_position_in_grid.z*M+bad_sr)*C+left+bad_sc]={zero};'
    counter, arrivals = 'tile', 'S'
    # base_word can be a device value. Poison the tile on a bad offset without
    # reading it back on the host or accessing an unrelated counter.
    if spec.name_prefix == 'proj6_post_qkv_n64':
        counter, arrivals = 'leader', '(paired ? 2u*S : S)'
        left, height = 'base', 'W'
        poison_oq = '\n                oq[bad_row*NQ+bad_col]=bfloat(NAN);' if spec.params.get('emit_oq', True) else ''
        poison = """if (plane) {
                (plane==1 ? k_history : v_history)[bad_row*C+bad_col]=NAN;
                if (bad_row<M) (plane==1 ? k : v)[(bad_col/HD*M+bad_row)*HD+bad_col%HD]=0x7fu;
            } else if (bad_row<M) {""" + poison_oq + """
                if (bad_col<H*HD) query[(bad_col/HD*M+bad_row)*HD+bad_col%HD]=bfloat(NAN);
                else if (bad_col<H*(HD+R)) rel[((bad_col-H*HD)/R*M+bad_row)*R+bad_col%R]=bfloat(NAN);
                else if (bad_col<H*(HD+R+1)) sinks[(bad_col-H*(HD+R))*M+bad_row]=NAN;
            }"""
    elif spec.name_prefix == 'proj6_nax':
        poison = '(plane==0 ? oq : (plane==1 ? ok : ov))[bad_row*C+bad_col]=bfloat(NAN);'
        left, height = 'base', 'M'
    elif spec.name_prefix == 'o_gate_nax_n64':
        poison_scratch = 'if (left+bad_sc<C) bad_s[(threadgroup_position_in_grid.z*M+bad_sr)*C+left+bad_sc]=0;'
        poison = 'out[bad_row*C+bad_col]=bfloat(NAN);'
        left, height = 'base', 'M'
    else:
        poison = """history[bad_row*C+bad_col]=NAN;
            if (bad_row<M) out[bad_row*C+bad_col]=NAN;"""
        left, height = 'left', 'W'
    pointers = f"""
uint CounterBase=base_word[0];
if ((CounterBase & 31u) || CounterBase>{last_base}u) {{
    auto bad_s=reinterpret_cast<device coherent(device) {scalar}*>(scratch);
    for (uint bad_i=tid; bad_i<M*64u; bad_i+=Threads) {{
        uint bad_sr=bad_i/64u, bad_sc=bad_i%64u;
        {poison_scratch}
    }}
    if (threadgroup_position_in_grid.z==0u) {{
        for (uint bad=tid; bad<{height}*64u; bad+=Threads) {{
            uint bad_row=bad/64u, bad_col={left}+bad%64u;
            if (bad_col>=C) continue;
            {poison}
        }}
    }}
    return;
}}
device coherent(device) atomic_uint* ctr =
    reinterpret_cast<device coherent(device) atomic_uint*>(const_cast<device uint*>({atomic}));
device coherent(device) {scalar}* partials=reinterpret_cast<device coherent(device) {scalar}*>(scratch);
"""
    join = f"""
threadgroup uint {winner}[1];
threadgroup_barrier({flags[release]});
if (!tid) {{
    {winner}[0] = (atomic_fetch_add_explicit(&ctr[CounterBase + {counter} * {node.counter_expr.step}u],
        1u, memory_order_acq_rel, mem_flags::mem_device) == {arrivals} - 1u);
}}
threadgroup_barrier({flags[acquire]});
bool is_last={winner}[0];
if (!is_last) return;
"""
    return pointers, join


def _reduce_partials(left, index, write, *, affine=False):
    return f"""
for (uint item=tid; item<M*64u; item+=Threads) {{
    #pragma clang fp contract(off)
    uint rr=item>>6, off=item&63u, cc={left}+off;
    if (cc>=C) continue;
    {"float total=0.f;" if affine else "int total=0;"}
    for (uint part=0; part<S; ++part) total+=partials[{index}];
    {write}
}}
"""


def _local_quant(stripes, *, affine=False):
    declare = 'threadgroup float xsum[M];\n' if affine else ''
    init = '    float subtotal=0.f;\n' if affine else ''
    add = '        subtotal+=dot(float4(code),float4(1.f));\n' if affine else ''
    publish = '    float total=simd_sum(subtotal);\n    if (!lane) xsum[r]=total;\n' if affine else ''
    return f"""
alignas(16) threadgroup int8_t staged[M * Piece];
threadgroup float sx[M];
{declare}for (uint r = warp; r < M; r += SG) {{
    uint bits = simd_max(lane < {stripes}u ? peaks[r * {stripes}u + lane] : 0u);
    bool bad_peak = bits >= 0x7f800000u;
    float row_peak = max(as_type<float>(bits), 1e-8f);
    float gain = bad_peak ? as_type<float>(0x7f800000u) : row_peak / 127.f;
    if (!lane) sx[r] = gain;
{init}    #pragma unroll
    for (uint j = lane; j < Piece / 4; j += 32u) {{
        uint index4 = (r * K + split * Piece) / 4 + j;
        float4 v = float4(reinterpret_cast<device const packed_float4*>(rot)[index4]);
        char4 code = bad_peak ? char4(0) : char4(rint(clamp(v * (127.f / row_peak), -127.f, 127.f)));
        reinterpret_cast<threadgroup char4*>(staged)[r * (Piece / 4) + j] = code;
{add}    }}
{publish}}}
"""


_LOCAL_QUANT = _local_quant(8)


_XSUM = 'threadgroup float xsum[M];\n'
_SUM_CODES = """for (uint r=warp; r<M; r+=SG) {
    float subtotal=0.f;
    #pragma unroll
    for (uint j=lane; j<Piece/4; j+=32u) {
        char4 v=reinterpret_cast<device const char4*>(xp)[(r*K+split*Piece)/4+j];
        subtotal+=dot(float4(v),float4(1.f));
    }
    float total=simd_sum(subtotal);
    if (!lane) xsum[r]=total;
}
"""


def _nax_weights(weights, affine):
    """A 64-column panel has element strides even when its pointer is byte-addressed."""
    dtype = 'uchar' if affine else 'int8_t'
    pointer = f'auto wp=const_cast<device {dtype}*>(reinterpret_cast<device const {dtype}*>({weights}));\n'
    tensor = ('tensor<device int4b_format,dextents<int,2>,tensor_inline>(wp+(long(base)*K+split*Piece*64u)/2'
              if affine else 'tensor(wp+long(base)*K+split*Piece*64')
    return pointer, 'auto b=' + tensor + ',dextents<int,2>{64,int(Piece)},array<int,2>{1,64});\n'


def _hot_logits(hot_k, groups, softcap):
    write = f"""float value=float(dot_i)*(sx[mr]*hot_sw[hcol]), {softcap}
            uint dst=hot_ids[hcol];
            if (dst<C) logits[mr*C+dst]=value;"""
    return f"""constexpr uint BaseTiles=(C+63u)/64u, HotK={hot_k}u;
if (tile>=BaseTiles) {{
    uint hbase=(tile-BaseTiles)*64u;
    auto hwp=const_cast<device int8_t*>(reinterpret_cast<device const int8_t*>(hot_w));
    auto b=tensor(hwp+long(hbase)*K,dextents<int,2>{{64,int(Piece)}},array<int,2>{{1,64}});
""" + _nax_panel(write, groups, hot=True) + """
    return;
}
"""


def _dense(plan, node, calls, instructions):
    spec = plan.kernel.spec
    p, stage = spec.params, spec.stage
    lm, m = 'lm_scores' in calls, p['m']
    affine = p.get("codec") == "w4a8_nax"
    groups = plan.kernel.schedule.simdgroups
    if p.get("local_quant"):
        calls.expect("quantize_row")
    if stage != 2:
        calls.expect("nax_i4" if affine else "nax_i8")
    if node:
        calls.expect("atomic_add_acq_rel")
    panels = next((x.extent for x in plan.kernel.body if isinstance(x, BoundedLoop) and x.var == "panel"), 1)
    splits = node.arrival_count if node else plan.kernel.schedule.split_k
    fences = [_tg_fence(x) for x in instructions if isinstance(x, Fence)]
    sum_codes = ''
    if p.get('local_quant'):
        prep = _local_quant(p.get("peak_stripes", 8), affine=affine) + fences.pop(0)
        activation = 'tensor(staged,dextents<int,2>{int(Piece),int(M)},array<int,2>{1,int(Piece)})'
    else:
        if affine:
            sum_codes = _SUM_CODES + fences.pop(0) + '\n'
        prep = 'auto xp=const_cast<device int8_t*>(reinterpret_cast<device const int8_t*>(x));'
        activation = 'tensor(xp+split*Piece,dextents<int,2>{int(Piece),int(M)},array<int,2>{1,int(K)})'
    barrier = ''.join(fences)
    n, k, width = (p['vocab'], p['d'], panels*64) if lm else (p['n'], p['k'], 64)
    tiles = plan.kernel.grid[0]
    setup = _constants(C=n, K=k, Width=width, Tiles=tiles, S=splits, Piece=k//splits, W=p.get('hist_w',m+3)) + "uint left=tile*Width;\n"
    scratch, finish, hot = '', '', ''
    partial = 'float(dot_i)*sw[split*C+col]+xsum[mr]*bw[split*C+col]' if affine else 'dot_i'
    if stage==1:
        write = 'partials[(split*M+mr)*C+col]=dot_i;'
    elif lm:
        calls.expect("lm_scores")
        cap, arg = _float(p['softcap'] or 0), p['epilogue']=='argmax'
        softcap = f"""cap={cap};
if (cap>0.f && finite_bits(value)) value=cap*tanh(clamp(value/cap,-15.f,15.f));"""
        score = ('(float(dot_i)*sw[col]+xsum[mr]*bw[col])*sx[mr]' if affine
                 else 'float(dot_i)*(sx[mr]*sw[col])')
        write = f'float value={score}, {softcap}'
        if affine and p.get('hot_k', 0):
            hot = _hot_logits(p['hot_k'], groups, softcap)
            write = 'if (hot_mask[col]) continue;\n' + write
        if not arg:
            write += 'logits[mr*C+col]=value;'
        if 'lm_reduce' in calls:
            calls.expect("lm_reduce")
            scratch = 'threadgroup float scores[M*Width];'
            write += 'scores[mr*Width+col-left]=value;'
            peak, flags = (t.name for t in plan.outputs if t.name not in ('logits', 'winners'))
            finish = f"""
{barrier}
for (uint rr=warp; rr<M; rr+=SG) {{
    float high=-INFINITY;
    int winner=-1;
    uint fault=0;
    for (uint j=lane; j<Width && left+j<C; j+=32) {{
        float score=scores[rr*Width+j];
        if (!finite_bits(score)) fault|=1u;
        else {{
            if (score>high) {{ high=score; winner=int(left+j); }}
            if (fabs(score)>1.e30f) fault|=2u;
        }}
    }}
    float best=simd_max(high);
    int pick=simd_min(high==best ? winner : 0x7fffffff);
    uint bad=uint(simd_any(bool(fault&1u))) | (uint(simd_any(bool(fault&2u)))<<1);
    if (!lane) {{
        uint slot=rr*Tiles+tile;
        {peak}[slot]={'best' if arg else 'max(best,-FLT_MAX)'};
        {flags}[slot]={'bad&1u' if arg else 'bad'};
        {'winners[slot]=pick;' if arg else ''}
    }}
}}"""
    else:
        scratch = 'threadgroup bfloat raw_tg[M*Width];'
        def store(row, col, dot):
            scaled = f'{dot}*sx[{row}]' if affine else f'float({dot})*(sx[{row}]*sw[{col}])'
            return f'raw_tg[{row}*Width+{col}-left]=bfloat(bf16_fence({scaled}));'

        write = store('mr', 'col', f'({partial})' if affine else partial)
        residual = ''
        if p['has_residual']:
            residual = '+float(residual[row*C+c])' if p.get('residual_dtype') == 'bfloat16' else '+residual[row*C+c]'
        finish = barrier + """
for (uint idx=tid; idx<M*Width; idx+=Threads) {
    uint row=idx/Width, c=left+idx%Width;
    if (c>=C) continue;
""" + _conv(p['tree_mode'], 'raw_tg[idx]', 'raw_tg[(src-3)*Width+idx%Width]', '+bias[c]' if p['has_bias'] else '',
            f'out[row*C+c]=conv{residual};') + '}'
        if 'sum_partials' in calls:
            calls.expect("sum_partials", "dequant", "lag_conv")
            reduce = _reduce_partials('left', '(part*M+rr)*C+cc', store('rr', 'cc', 'total'), affine=affine)
            if stage==2:
                return setup + scratch + reduce + finish
            pointers, join = _ltw(spec, node)
            setup += pointers
            write = f'partials[(split*M+mr)*C+col]={partial};'
            finish = join + reduce + finish
        else:
            calls.expect("dequant", "lag_conv")
    wp, b = _nax_weights('w', affine)
    source = setup + scratch + """
uint split=threadgroup_position_in_grid.z;
""" + prep + '\n' + wp + 'auto a=' + activation + ';\n' + hot
    after_run = ''
    if affine:
        if panels == 1:
            after_run = _XSUM + sum_codes if sum_codes else ''
            return source + 'uint base=left;\n' + b + _nax_panel(write, groups, after_run) + finish
        # Panels share an activation. Publish once to avoid overwriting sums
        # while other SIMD groups still read them for the previous panel.
        source += _XSUM
        after_run = 'if (base==left) {\n' + sum_codes + '}\n'
    loop = 'for (uint base=left; base<left+Width && base<C; base+=64) {\n    '
    k_extent = 'int(Piece)' if (affine and panels > 1) else 'dynamic_length_v<int>'
    return source + loop + b + _nax_panel(write, groups, after_run, k_extent=k_extent) + '}' + finish


def _nax_panel(write, groups, after_run='', *, hot=False, k_extent='dynamic_length_v<int>'):
    base, col, limit = ('hbase', 'hcol', 'HotK') if hot else ('base', 'col', 'C')
    return f"""
    constexpr auto desc=matmul2d_descriptor(16,64,{k_extent},false,false,false);
    matmul2d<desc, execution_simdgroups<{groups}>> op;
    auto ct=op.template get_destination_cooperative_tensor<decltype(a),decltype(b),int32_t>();
    op.run(a,b,ct);
{after_run}    #pragma unroll
    for (int i=0; i<ct.get_capacity(); ++i) if (ct.is_valid_element(i)) {{
        auto coord=ct.get_multidimensional_index(i);
        uint mr=coord[1], {col}={base}+coord[0];
        if (mr<M && {col}<{limit}) {{
            #pragma clang fp contract(off)
            int dot_i=ct[i];
""" + write + '}}'


def _o_gate(plan, node, calls):
    spec, sched = plan.kernel.spec, plan.kernel.schedule
    p = spec.params
    calls.expect("nax_i8")
    setup = _constants(C=p['n'], K=p['k'], S=sched.split_k, Piece=p['k']//sched.split_k)
    setup += """
uint base=tile*64u, split=threadgroup_position_in_grid.z;
auto xp=const_cast<device int8_t*>(reinterpret_cast<device const int8_t*>(xq));
auto wp=const_cast<device int8_t*>(reinterpret_cast<device const int8_t*>(wg));
auto a=tensor(xp+split*Piece,dextents<int,2>{int(Piece),int(M)},array<int,2>{1,int(K)});
auto b=tensor(wp+long(base)*K+split*Piece*64,dextents<int,2>{64,int(Piece)},array<int,2>{1,64});
"""
    if node is None:
        calls.expect("dequant")
        write = 'out[mr*C+col]=bfloat(float(dot_i)*(aq[mr]*sg[col]));'
        return setup + _nax_panel(write, sched.simdgroups)
    calls.expect("atomic_add_acq_rel", "sum_partials", "dequant")
    pointers, join = _ltw(spec, node)
    producer = _nax_panel('partials[(split*M+mr)*C+col]=dot_i;', sched.simdgroups)
    reduce = _reduce_partials('base', '(part*M+rr)*C+cc',
                              'out[rr*C+cc]=bfloat(float(total)*(aq[rr]*sg[cc]));')
    return setup + 'uint left=base;\n' + pointers + producer + join + reduce


def _dynamic_taps(m, split, last_base=None):
    # Each grid tile owns eight taps regardless of the number of SIMD groups.
    # Reuse each weight vector across rows in the stock small-linear dot order.
    guard = f'bool tap_bad=(base_word[0]&31u) || base_word[0]>{last_base}u;\n    ' if last_base is not None else ''
    init = ''.join(f'float acc{i}=0.f;\n' for i in range(m))
    dots = ''.join(f'acc{i}+=dot(load4(features+{i}*K+z),weight4);\n' for i in range(m))
    val = (lambda i: f'tap_bad ? NAN : sum{i}') if last_base is not None else (lambda i: f'sum{i}')
    sums = ''.join(f"""
    float sum{i}=simd_sum(acc{i});
    if (!lane) {{
        if (tap<Taps) k_dyn[{i}*Taps+tap_row]={val(i)};
        else v_dyn[{i}*Taps+tap_row]={val(i)};
    }}""" for i in range(m))
    return f"""
if (tile>=BaseTiles) {{
    {'if (split != 0u) return;' if split else ''}
    {guard}for (uint tap = (tile - BaseTiles) * 8u + warp;
         tap < min((tile - BaseTiles + 1u) * 8u, 2u * Taps); tap += SG) {{
        uint tap_row=tap%Taps;
        auto features=tap<Taps ? k_in : v_in;
        auto matrix=tap<Taps ? k_weight : v_weight;
        {init}
        for (uint z=4*lane; z<K; z+=128) {{
            float4 weight4=load4(matrix+tap_row*K+z);
            {dots}
        }}
        {sums}
    }}
    return;
}}
"""


def _coeff_aliases(fields):
    aliases, offset = '', 0
    for name, shape in fields:
        aliases += f'auto {name}=coeff+{offset};\n'
        offset += prod(shape)
    return aliases


def _proj6(plan, node, calls, instructions):
    spec, groups = plan.kernel.spec, plan.kernel.schedule.simdgroups
    p = spec.params
    q_end, k_end, tiles = spec.archetype.bounds[:3]
    fused = spec.name_prefix == 'proj6_post_qkv_n64'
    affine = p.get("codec") == "w4a8_nax"
    fences = [_tg_fence(x) for x in instructions if isinstance(x, Fence)]
    splits = plan.kernel.schedule.split_k
    x = 'xq' if p['shared_input'] else 'plane==0 ? xq : (plane==1 ? xk : xv)'
    sx = 'aq' if p['shared_input'] else 'plane==0 ? aq : (plane==1 ? ak : av)'
    setup = _constants(K=p['k'], NQ=p['nq'], NK=p['nk'], NV=p['nv'], QEnd=q_end, KEnd=k_end,
                       S=splits, Piece=p['k']//splits, BaseTiles=tiles, PStride=tiles*64, Taps=4*p['kv_heads'])
    setup += 'uint split=threadgroup_position_in_grid.z;\n'
    if 'dyn_taps' in calls and not fused:
        calls.expect("dyn_taps")
        last_base = _ltw_last_base(spec, node) if node is not None else None
        setup += _dynamic_taps(p['m'], splits > 1, last_base)
    direct_pair = fused and node is None
    if direct_pair:
        # Invert the compact grid of Q heads, Q suffix panels and K/V heads.
        setup += """
tile=tile<24u ? 2u*tile : (tile<QEnd-24u ? tile+24u : QEnd+2u*(tile-(QEnd-24u)));
"""
    setup += """
plane=tile<QEnd ? 0u : (tile<KEnd ? 1u : 2u);
"""
    src, weights = 'src', 'weights'
    if fused:
        # K and V both start on odd global tiles. Pair relative to each plane.
        src, weights = 'src_i8', 'weights_i8'
        setup += _constants(H=p['h'], HD=p['hd'], R=p['rel_dim'], W=p['hist_w']) + """
uint panel=plane==0 ? tile : (plane==1 ? tile-QEnd : tile-KEnd);
"""
        if not direct_pair:
            setup += 'uint base=panel*64u;\n'
        setup += 'bool paired=plane!=0 || panel<2*H;\n'
        if direct_pair:
            setup += 'uint left=panel*64u, width=paired ? HD : 64u;\n'
        else:
            setup += """uint parity=paired ? panel&1u : 0u;
uint leader=tile-parity, left=base-parity*64u, width=paired ? HD : 64u;
"""
    else:
        setup += 'uint base=64u*(plane==0 ? tile : (plane==1 ? tile-QEnd : tile-KEnd));\n'
    if affine and fused:
        setup += _coeff_aliases(proj6_coeff_layout(p['has_bias'], p.get('nq', 6552),
                                                   codec='w4a8_nax', split_k=splits))
    wp, panel_b = _nax_weights(weights, affine)
    setup += f"""uint C=plane==0 ? NQ : (plane==1 ? NK : NV);
auto {src}={x};
auto sx={sx};
auto {weights}=plane==0 ? wq : (plane==1 ? wk : wv);
auto xp=const_cast<device int8_t*>(reinterpret_cast<device const int8_t*>({src}));
{wp}auto a=tensor(xp+split*Piece,dextents<int,2>{{int(Piece),int(M)}},array<int,2>{{1,int(K)}});
"""
    prepare = """
            float partial=plane==0 ? float(dot_i)*sq[split*NQ+col]+xsum[mr]*bq[split*NQ+col] :
                (plane==1 ? float(dot_i)*sk[split*NK+col]+xsum[mr]*bk[split*NK+col] :
                            float(dot_i)*sv[split*NV+col]+xsum[mr]*bv[split*NV+col]);
""" if affine else ''
    partial = 'partial' if affine else 'dot_i'

    def store(row, col, dot):
        value = f'bfloat value=bfloat({dot}*sx[{row}]);' if affine else f"""
            float sw=plane==0 ? sq[{col}] : (plane==1 ? sk[{col}] : sv[{col}]);
            bfloat value=bfloat(float({dot})*(sx[{row}]*sw));"""
        return value + f"""
            uint dst={row}*C+{col};
            if (plane==0) oq[dst]=value;
            else if (plane==1) ok[dst]=value;
            else ov[dst]=value;
"""
    calls.expect("nax_i4" if affine else "nax_i8")
    if direct_pair:
        calls.expect("dequant")
        after_run = ''
        if affine:
            setup += _XSUM
            after_run = 'if (base==left) {\n' + _SUM_CODES + fences.pop(0) + '\n}\n'
            write = prepare + """
            bfloat value=bfloat(partial*sx[mr]);
            raw_tg[mr*width+col-left]=value;
"""
        else:
            write = """
            bfloat value=bfloat(float(dot_i)*(sx[mr]*sw[col]));
            raw_tg[mr*width+col-left]=value;
"""
        if p.get('emit_oq', True):
            write += '            if (!plane) oq[mr*NQ+col]=value;\n'
        fence, = fences
        panels = ('\nfor (uint base=left; base<left+width; base+=64u) {\n' + panel_b
                  + _nax_panel(write, groups, after_run) + '\n}\n')
        return setup + _pair_post(p, calls, fence, panels)
    setup += panel_b
    after_run = _XSUM + _SUM_CODES + fences.pop(0) + '\n' if affine else ''
    if node is None:
        calls.expect("dequant")
        return setup + _nax_panel(prepare + store('mr', 'col', partial), groups, after_run)
    calls.expect("atomic_add_acq_rel", "sum_partials", "dequant")
    pointers, join = _ltw(spec, node)
    write = f'partials[(split*M+mr)*PStride+tile*64u+(col-base)]={partial};'
    producer = _nax_panel(prepare + write, groups, after_run)
    if fused:
        fence, = fences
        return setup + pointers + producer + join + _pair_post(p, calls, fence)
    reduce = _reduce_partials('base', '(part*M+rr)*PStride+tile*64u+off', store('rr', 'cc', 'total'), affine=affine)
    return setup + pointers + producer + join + reduce


def _query_factor(p):
    depth = 'float(tree_depth[row])' if p['tree_mode'] else 'float(row)'
    return '1.f' if p['sliding'] else f'1.f+config[3]*log(max(1.f,(float(position[0])+{depth}+1.f)/config[2]))'


def _head_taps(matrix, length):
    return f"""
auto features=is_key?k_in:v_in;
auto matrix={matrix};
float4 dyn=0.f;
#pragma unroll
for (uint t=0; t<4; ++t) {{
    float subtotal=0.f;
    for (uint z=lane*4; z<{length}; z+=128)
        subtotal+=dot(load4(features+row*{length}+z),load4(matrix+(head*4+t)*{length}+z));
    dyn[t]=simd_sum(subtotal);
}}"""


def _pair_post(p, calls, fence, panels=None):
    """The producer for each head or solo panel owns all of its rows."""
    affine = p.get("codec") == "w4a8_nax"
    aliases = '' if affine else _coeff_aliases(proj6_coeff_layout(p['has_bias'], p.get('nq', 6552)))
    if not affine:
        aliases += '\nauto sw=plane==0 ? sq : (plane==1 ? sk : sv);'
    total = 'float total=0.f;' if affine else 'int total=0;'
    scaled = 'total*sx[rr]' if affine else 'float(total)*(sx[rr]*sw[cc])'
    dynamic = 'dyn_taps' in calls
    calls.expect("query_scale")
    if dynamic:
        calls.expect("dyn_taps")
    calls.expect("lag_conv", "kv_pack")
    project = _head_taps('tap_matrix+(is_key?0u:Taps*K)', 'K') if dynamic else ''
    shift = 'auto shift=is_key?k_bias:v_bias;' if p['has_bias'] else ''
    conv = _conv(p['tree_mode'], 'raw_tg[row*HD+channel]', 'raw_tg[(src-3)*HD+channel]',
                 '+shift[c]' if shift else '', 'values[component]=conv;', True, dynamic)
    if panels is None:
        store_oq = '\n    if (!plane) oq[rr*NQ+cc]=value;' if p.get('emit_oq', True) else ''
        panels = f"""
for (uint item=tid; item<M*width; item+=Threads) {{
    #pragma clang fp contract(off)
    uint rr=item/width, off=item%width, cc=left+off;
    if (cc>=C) continue;
    {total}
    for (uint part=0; part<S; ++part)
        total+=partials[(part*M+rr)*PStride+leader*64u+off];
    bfloat value=bfloat({scaled});
    raw_tg[item]=value;{store_oq}
}}
"""
    return aliases + "\nthreadgroup bfloat raw_tg[M*HD];" + panels + fence + """
uint head=left/HD;
for (uint row=warp; row<M; row+=SG) {
if (!plane) {
""" + f"    float factor={_query_factor(p)};\n" + """
    if (paired) {
        float4 q_reg=0.f;
        float ss=0.f;
        #pragma unroll
        for (uint j=0; j<4; ++j) {
            uint qi=lane+j*32;
            q_reg[j]=float(raw_tg[row*HD+qi])*q_scale[left+qi];
            ss+=q_reg[j]*q_reg[j];
        }
        float qc=clip_norm(simd_sum(ss),config[0]);
        #pragma unroll
        for (uint u=0; u<4; ++u)
            query[(head*M+row)*HD+lane+u*32]=bfloat(bf16_fence(bf16_fence(q_reg[u]*qc)*factor));
    } else if (left<H*(HD+R)) {
        for (uint block=0; block<4; ++block) {
            uint rh=(left-H*HD)/R+block;
            float r=lane<R ? float(raw_tg[row*64+block*R+lane])*rel_scale[rh*R+lane] : 0.f;
            float rc=clip_norm(simd_sum(r*r),config[1]);
            if (lane<R) rel[(rh*M+row)*R+lane]=bfloat(bf16_fence(bf16_fence(r*rc)*factor));
        }
    } else if (left==H*(HD+R) && lane<H) sinks[lane*M+row]=float(raw_tg[row*64+lane]);
    continue;
}
bool is_key=plane==1;
auto past_in=is_key?k_hist:v_hist;
auto past_out=is_key?k_history:v_history;
auto weights=is_key?k_taps:v_taps;
""" + shift + project + """
float4 values=0.f;
#pragma unroll
for (uint component=0; component<4; ++component) {
    uint channel=lane*4+component, c=left+channel;
""" + conv + """
}
float energy=simd_sum(dot(values,values));
float norm=is_key ? clip_norm(energy,config[0]) : rsqrt(energy/float(HD)+config[4]);
#pragma unroll
for (uint idx=0; idx<4; ++idx) values[idx]=bf16_fence(values[idx]*norm);
reinterpret_cast<device uint*>(is_key?k:v)[(head*M+row)*(HD/4)+lane]=pack_rne(values*(is_key?16.f:32.f));
}
"""


def _post(p, calls):
    h, kv, tree = p['h'], p['kv'], p['tree_mode']
    dyn = 'dyn_taps' in calls or p['precomputed_dyn']
    calls.expect("query_scale")
    if "dyn_taps" in calls:
        calls.expect("dyn_taps")
    shared = 'packed' in calls.consume('lag_conv').reads
    calls.expect("kv_pack")
    q_width = h * (2 * p['hd'] + p['rel_dim'] + 1)
    c_width = kv * p['hd']
    p_stride = q_width + (2 * c_width if shared else 0)
    k_stride = p_stride if shared else c_width
    factor = _query_factor(p)
    project = ''
    if p['precomputed_dyn']:
        project = """
float4 dyn;
#pragma unroll
for (uint t=0; t<4; ++t)
    dyn[t]=(is_key ? k_dyn : v_dyn)[(row*KV+head)*4+t];"""
    elif dyn:
        project = _head_taps('is_key?k_weight:v_weight', 'D')
    conv = _conv(tree, 'proj[row*KS+c]', 'proj[(src-3)*KS+c]', '+shift[c]', 'values[a]=conv;', True, dyn)
    proj_sel = 'packed+(is_key?QW:QW+C)' if shared else 'is_key?k_proj:v_proj'
    return _constants(H=h, KV=kv, HD=p['hd'], R=p['rel_dim'], D=p['d'], C=c_width,
                      W=p['hist_w'], QW=q_width, PS=p_stride, KS=k_stride) + f"""
uint row=tile%M;
tile/=M;
if (tile>=2*KV) {{
    uint h=tile-2*KV, base=row*PS, dst=h*M+row, j=h*R+lane;
    float factor={factor}, ss=0.f;
    float4 q_reg=0.f;
    #pragma unroll
    for (uint i=0; i<4; ++i) {{
        uint col=h*HD+lane+i*32;
        if (lane+i*32<HD) q_reg[i]=float(packed[base+col])*q_scale[col];
        ss+=q_reg[i]*q_reg[i];
    }}
    float qc=clip_norm(simd_sum(ss),config[0]);
    #pragma unroll
    for (uint u=0; u<4; ++u)
        if (lane+u*32<HD) query[dst*HD+lane+u*32]=bfloat(bf16_fence(bf16_fence(q_reg[u]*qc)*factor));
    float r=lane<R ? float(packed[base+H*HD+j])*rel_scale[j] : 0.f;
    float rc=clip_norm(simd_sum(r*r),config[1]);
    if (lane<R) rel[dst*R+lane]=bfloat(bf16_fence(bf16_fence(r*rc)*factor));
    if (!lane) sinks[dst]=float(packed[base+H*(HD+R)+h]);
    return;
}}
bool is_key=tile<KV;
uint head=tile%KV;
auto past_in=is_key?k_hist:v_hist; auto past_out=is_key?k_history:v_history;
auto proj={proj_sel};
auto weights=is_key?k_taps:v_taps; auto shift=is_key?k_bias:v_bias;
{project}
float4 values=0.f;
if (lane*4<HD) {{
    #pragma unroll
    for (uint a=0; a<4; ++a) {{
        uint c=head*HD+lane*4+a;
        {conv}
    }}
}}
float energy=simd_sum(dot(values,values));
float norm=is_key ? clip_norm(energy,config[0]) : rsqrt(energy/float(HD)+config[4]);
for (uint b=0; b<4; ++b) values[b]=bf16_fence(values[b]*norm);
if (lane*4<HD) reinterpret_cast<device uint*>(is_key?k:v)[(head*M+row)*(HD/4)+lane]=pack_rne(values*(is_key?16.f:32.f));
"""


def _moe(kind, p, s, meta):
    nv, gate, fused = 'nvfp4' in kind, 'gate_cap' in p, p.get('fused_conv_res',False)
    n, k = (p['f'],p['d']) if gate else (p['d'],p['f'])
    r, limit, span = p['m']*p['top_k'], s.max_run_len, 8 if nv else 16
    per = 32//span//(1+gate)
    leader = s.route_mode=='leaders'
    setup = _constants(C=n,K=k,R=r,Top=p['top_k'],Limit=limit,E=p['n_experts'],Span=span,BK=256) + f"""
uint runs=n_runs[0], live=n_runs[1], part=lane/Span, sub=lane%Span;
{'' if fused else 'if (plane!=0 && plane>=runs) return;'}
uint block={'tile' if fused else 'tile*SG+warp'}, col=block*{per}+part%{per};
bool writer=sub==0 && col<C {'&& lane<16' if gate else ''};
bool ok=valid_flag[0]==1 && runs && runs<=live && live<=R && live%Top==0;
"""
    if fused:
        setup += _constants(W=p['hist_w']) + 'uint active=uint(active_M[0]); ok=ok && active>=1 && active<=M && live==active*Top;\n'
    if leader:
        setup += """
ulong heads = ulong(leader_masks[0]) | (ulong(leader_masks[1]) << 32);
ok=ok && (heads & 1ul) == 1ul && (live == 64 || (heads >> live) == 0ul)
    && popcount(leader_masks[0])+popcount(leader_masks[1])==runs;
"""
    if fused or not leader:
        # Checking lhs alone permits duplicate inverse slots for the same row.
        inverse = """uint slot=inv[check];
    ok=ok && slot<live && lhs[slot]==check/Top;
    if(slot<32) lo|=1u<<slot; else hi|=1u<<(slot&31u);""" if fused else ''
        runs = "" if leader else """if (check<runs) {
        uint first=run_start[check], len=run_len[check];
        uint end=check+1<min(runs,R) ? run_start[check+1] : live;
        ok=ok && run_expert[check]<E && (check || !first) && first<live && len && len<=Limit && first+len==end;
    }"""
        setup += f"""
{'uint lo=0, hi=0;' if fused else ''}
for (uint check=lane; check<min(R,live); check+=32) {{
    {inverse or ('ok=ok && lhs[check]<live/Top;' if gate or nv else '')}
    {runs}
}}
bool valid=simd_all(ok);
{'valid=popcount(simd_or(lo))+popcount(simd_or(hi))==live && valid;' if fused else ''}
"""
    else:
        setup += 'bool valid=ok;\n'
    if fused:
        if leader:
            setup += 'threadgroup uint status[SG];\n'
        setup += 'threadgroup bfloat values[R*4]; threadgroup float reduced[M*4];\nfor(uint run=warp; valid && run<runs; run+=SG){'
    else:
        setup += """
if (!plane && writer) for (uint pad=valid?live:0; pad<R; ++pad) out[pad*C+col]=valid?bfloat(0.f):bfloat(NAN);
if (!valid || plane>=runs) return;
uint run=plane;
"""
    if not nv and s.sram_stage:
        setup += f"threadgroup bfloat4 x_tg[{meta['sram']['x_tg']//8}];"
    setup += 'uint expert=run_expert[run], start=run_start[run], count=run_len[run];\n'
    if leader:
        # On a bad local run, poison only the interval owned by this leader.
        failure = 'break;' if fused else """
    for (uint skip=0; skip<run; ++skip) heads&=heads-1ul;
    uint from=uint(ctz(heads));
    heads&=heads-1ul;
    uint stop=heads ? uint(ctz(heads)) : live;
    if (writer) for (uint badrow=from; badrow<stop; ++badrow) out[badrow*C+col]=bfloat(NAN);
    return;"""
        check_lhs = """if (valid) {
    for (uint i = 0; i < count; ++i) valid = valid && lhs[start + i] < live / Top;
}""" if gate or nv else ''
        setup += f"""
ulong before=heads & ((1ul<<(start&63u))-1ul);
valid=expert<E && count && count<=Limit && start<live && start+count<=live && (run || !start)
    && popcount(uint(before))+popcount(uint(before>>32))==run
    && ((heads>>start)&((1ul<<count)-1ul))==1ul
    && (start+count==live || ((heads>>(start+count))&1ul))
    && start+count==(run+1<runs ? run_start[run+1] : live);
{check_lhs}
if (!valid) {{ {failure} }}
"""
    step, vec = ('((origin+BK>K ? sub*16 : sub*32)/32)',32) if nv else ('sub',16)
    setup += f"uint wr=expert*{1+gate}*C+min(col,C-1){'+(lane/16)*C' if gate else ''}; ulong words=ulong(wr)*(K/{vec});\n"
    load = f'origin+{step}*{vec}<K ? load_words<AlignedWeights>(w,words+origin/{vec}+{step}) : uint4(0)'
    if s.prefetch_stages:
        setup += f'uint origin=0; uint4 prefetched={load};\n'
        load = f'prefetched; origin=base+BK; prefetched={load}'
    src = 'lhs[start+{i}]' if gate else 'start+{i}'
    setup += ''.join(f'uint src{i}={i}<count ? ({src.format(i=i)})*K : 0; float sum{i}=0.f;\n' for i in range(limit))
    # Defer E8M0 zero's second factor until after the shuffle reduction.
    if not nv:
        setup += ''.join(f'float tiny{i}=0.f;\n' for i in range(limit))
    setup += f"for (uint base=0; base<K; base+=BK) {{ {'uint origin=base;' if not s.prefetch_stages else ''} uint4 bits={load};\n"
    if nv:
        scale = ('float2(as_type<float>(((codes&255u)<<20)+0x43000000u),'
                 'as_type<float>(((codes>>8)<<20)+0x43000000u))' if p['fast_scale'] else 'e4m3(codes).xy')
        setup += f"""
bool tail=base+BK>K;
uint pos=base+sub*(tail?16:32);
if (tail && (sub&1u)) bits.xy=bits.zw;
uint scale_idx=wr*(K/16)+pos/16;
uint codes=uint(scales[scale_idx]);
if (!tail) codes|=uint(scales[scale_idx+1])<<8;
float2 scales2={scale};
float4 wa,wb,wc,wd,we,wf,wg,wh;
decode_e2m1(bits.x,wa,wb);
decode_e2m1(bits.y,wc,wd);
if (!tail) {{
    decode_e2m1(bits.z,we,wf);
    decode_e2m1(bits.w,wg,wh);
}}
"""
        # Match the stock two-product expression so the compiler contracts the same FMA.
        for i in range(limit):
            setup += f"""if ({i}<count) {{
    auto ptr{i}=x+src{i}+pos;
    float d0_{i}=dot16(ptr{i},wa,wb,wc,wd);
    float d1_{i}=tail ? 0.f : dot16(ptr{i}+16,we,wf,wg,wh);
    sum{i}+=d0_{i}*scales2.x+d1_{i}*scales2.y;
}}
"""
    else:
        ptr = 'x+src{i}+at'
        terms = [f'dot(w{v},load4(ptr{{i}}+{4*j}))' for j,v in enumerate('abcd')]
        if s.sram_stage:
            select = ''.join(f'j/64=={i} ? src{i} : ' for i in range(limit-1)) + f'src{limit-1}'
            setup += f"""
uint page={'((base/BK)&1u)*512' if s.double_buffer_x else '0'};
for (uint j=tid; j<count*64; j+=Threads) {{
    uint packed_slot={select}, addr=base+4*(j%64);
    if (addr<K) x_tg[page+j]=bfloat4(load4(x+packed_slot+addr));
}}
{_BARRIER}
"""
            ptr = '&x_tg[page+{i}*64+sub*4]'
            terms = [f'dot(w{v},float4(ptr{{i}}[{j}]))' for j,v in enumerate('abcd')]
        setup += """
uint at=base+sub*16;
if (at<K) {
    uint code=scales[wr*(K/32)+at/32];
    float scale=code==255 ? NAN : as_type<float>((code==0 ? 63u : code)<<23);
    float4 wa=e4m3(bits.x)*scale, wb=e4m3(bits.y)*scale;
    float4 wc=e4m3(bits.z)*scale, wd=e4m3(bits.w)*scale;
"""
        dot = '+'.join(terms)
        for i in range(limit):
            add = f'float term{i}={dot.format(i=i)}; if(code) sum{i}+=term{i}; else tiny{i}+=term{i};'
            setup += f'if ({i}<count) {{ auto ptr{i}={ptr.format(i=i)}; {add} }}\n'
        setup += '}' + (_BARRIER if s.sram_stage and not s.double_buffer_x else '')
    setup += '}\n'
    if nv:
        setup += f"float gain=({_float(1 if p['fast_scale'] else 16384)}/2688.f)*global_scale[expert];\n"
    for i in range(limit):
        setup += f'if ({i}<count) {{\n'
        for var in ([f'sum{i}'] if nv else [f'sum{i}', f'tiny{i}']):
            setup += ''.join(f'{var}+=simd_shuffle_xor({var},ushort({delta}));\n' for delta in (8,4,2,1) if delta<span)
        if not nv:
            setup += f'sum{i}+=tiny{i}*as_type<float>(64u<<23);\n'
        rounded = f'float(bfloat(sum{i}*gain))' if nv else f'bf16_fence(sum{i})'
        setup += f'float val{i}={rounded};\n'
        if gate:
            caps = f"{_float(p['gate_cap'])}, {_float(p['up_cap'])}"
            setup += f'val{i}=swiglu(val{i},simd_shuffle_xor(val{i},ushort(16)),{caps});\n'
        dest = f'values[(start+{i})*4+part]' if fused else f'out[(start+{i})*C+col]'
        setup += f'if (writer) {dest}=bfloat(val{i}); }}\n'
    if not fused:
        return setup
    return setup + f"""
}}
{'if (!lane) status[warp]=uint(valid);' if leader else ''}
{_BARRIER}
{'valid=simd_all(lane>=SG || status[lane]);' if leader else ''}
uint row=tid/4, channel=tid%4, c=tile*4+channel;
if (row<M) {{
    float mix=0.f;
    if (valid && row*Top<live) {{
        #pragma unroll
        for (uint q=row*Top; q<(row+1)*Top; ++q) {{
            uint s=inv[q];
            if (s<live && lhs[s]==row) mix+=float(values[s*4+channel])*probs[q];
            else mix=NAN;
        }}
    }}
    reduced[tid]=valid ? bf16_fence(mix) : NAN;
}}
{_BARRIER}
if (row>=M) return;
""" + _conv(p.get("tree_mode", True), 'reduced[tid]', 'reduced[(src-3)*4+channel]', '+bias[c]' if p['has_bias'] else '',
            'out[row*C+c]=bfloat(bf16_fence(conv+residual[row*C+c]));',
            inactive='if (valid && row>=active) { history[(3+row)*C+c]=0.f; out[row*C+c]=bfloat(0.f); return; }')


def _tg_fence(node):
    return {Fence.TG: _BARRIER}[node]


def _bitonic64(key, half, publish, merge, tag):
    """Each SIMD half sorts locally before a single cross-group exchange."""
    exchange, = half.writes
    peer_buffer, = merge.reads
    return f"""
{{
    uint bv_{tag}={key};
    if (tid<64) {{
        #pragma unroll
        for (uint span_{tag}=2; span_{tag}<=32; span_{tag}<<=1) {{
            #pragma unroll
            for (uint step_{tag}=span_{tag}>>1; step_{tag}; step_{tag}>>=1) {{
                uint peer_{tag}=simd_shuffle_xor(bv_{tag}, ushort(step_{tag}));
                bv_{tag}=((tid&span_{tag})==0)==((tid&step_{tag})==0) ? min(bv_{tag},peer_{tag}) : max(bv_{tag},peer_{tag});
            }}
        }}
        {exchange}[tid]=bv_{tag};
    }}
    {_tg_fence(publish)}
    if (tid<64) {{
        uint mpeer_{tag}={peer_buffer}[tid^32u];
        bv_{tag}=tid<32 ? min(bv_{tag},mpeer_{tag}) : max(bv_{tag},mpeer_{tag});
        #pragma unroll
        for (uint mstep_{tag}=16; mstep_{tag}; mstep_{tag}>>=1) {{
            mpeer_{tag}=simd_shuffle_xor(bv_{tag}, ushort(mstep_{tag}));
            bv_{tag}=(tid&mstep_{tag})==0 ? min(bv_{tag},mpeer_{tag}) : max(bv_{tag},mpeer_{tag});
        }}
    }}
    {key}=bv_{tag};
}}
"""


def _router_lpt(plan: CheckedPlan):
    """Only selection sees the correction bias. The two sorts have distinct storage."""
    p = plan.kernel.spec.params
    (select, publish_slots, normalize, route_half, route_fence, route_merge,
     publish_order, split, publish_heads, priority, work_half, work_fence, work_merge
     ) = _instructions(plan.kernel.body)
    declarations = ''.join(
        f"threadgroup {'float' if name in normalize.reads else 'uint'} {name}[{size//4}];\n"
        for name, size in plan.sram.items())
    return _constants(E=p['n_experts'], Top=p['top_k'], R=plan.sram[select.writes[0]]//4) + declarations + f"""
uint active=uint(clamp(int(active_M[0]),1,int(M))), live=active*Top;
bool finite_row=true;
if (warp<active) {{
    float score[4], corrected[4];
    uint index[4];
    #pragma unroll
    for (uint i=0; i<4; ++i) {{
        uint e=lane+32*i;
        float z=e<E ? logits[warp*E+e] : 0.f;
        float correction=e<E ? bias[e] : 0.f;
        finite_row=finite_row && finite_bits(z) && finite_bits(correction);
        score[i]=1.f/(1.f+exp(-z));
        float v=score[i]+correction;
        corrected[i]=(as_type<uint>(v)&0x7fffffffu)>0x7f800000u ? -INFINITY : v;
        index[i]=min(e,E);
    }}
    for (uint rank=0; rank<Top; ++rank) {{
        uint best=E;
        float peak=-INFINITY;
        #pragma unroll
        for (uint k=0; k<4; ++k) {{
            if (index[k]<E && (corrected[k]>peak || (corrected[k]==peak && index[k]<best))) {{
                best=index[k];
                peak=corrected[k];
            }}
        }}
        float high=simd_max(peak);
        uint winner=simd_min(peak==high ? best : E);
        if (lane==(winner&31u)) {{
            uint pos=warp*Top+rank;
            chosen[pos]=winner;
            float picked=0.f;
            #pragma unroll
            for (uint j=0; j<4; ++j) {{
                if (j==(winner>>5)) {{
                    picked=score[j];
                    index[j]=E;
                }}
            }}
            selected[pos]=picked;
        }}
    }}
}}
bool good=simd_all(finite_row);
if (!lane && warp<M) token_ok[warp]=uint(good);
{_tg_fence(publish_slots)}
uint slot=warp*Top+lane;
float prob=(lane<Top && slot<live) ? selected[slot] : 0.f;
float norm=simd_sum(prob)+1.e-20f;
if (lane<Top && warp<M) probs[slot]=prob/norm*{_float(p['route_scale'])};
uint key=tid<live ? (chosen[tid]<<6)|tid : 0xffffffffu;
{_bitonic64('key', route_half, route_fence, route_merge, 'r')}
if (tid<64) {route_merge.writes[0]}[tid]=key;
{_tg_fence(publish_order)}
uint expert=key>>6;
bool leader=false;
if (tid<live) {{
    uint original=key&63u;
    experts[tid]=expert;
    lhs[tid]=original/Top;
    inv[original]=tid;
    // Each expert occurs at most once per token, hence at most eight times.
    leader=!tid || (ordered[tid-1]>>6)!=expert ||
        (tid>=4 && (ordered[tid-4]>>6)==expert && (tid==4 || (ordered[tid-5]>>6)!=expert));
}} else if (tid<R) {{
    experts[tid]=lhs[tid]=inv[tid]=0;
}}
uint ballot=uint(simd_vote::vote_t(simd_ballot(leader)));
if (!lane && warp<2) {split.writes[0]}[warp]=ballot;
{_tg_fence(publish_heads)}
ulong mask=ulong({priority.reads[0]}[0]) | (ulong({priority.reads[0]}[1])<<32);
uint count=popcount(heads[0])+popcount(heads[1]);
if (!tid) {{
    n_runs[0]=count;
    n_runs[1]=live;
    uint valid=uint(active==uint(active_M[0]));
    for (uint row=0; row<M; ++row) valid&=token_ok[row];
    valid_flag[0]=valid;
}}
if (tid>=count && tid<R) run_start[tid]=run_len[tid]=run_expert[tid]=0;
uint priority=0xffffffffu;
if (leader) {{
    ulong bit=1ul<<tid;
    ulong before=mask&(bit-1ul);
    ulong after=mask&~(bit|(bit-1ul));
    uint run=popcount(uint(before))+popcount(uint(before>>32));
    uint length=(after ? uint(ctz(after)) : live)-tid;
    run_start[run]=tid;
    run_len[run]=length;
    run_expert[run]=expert;
    // Sort by decreasing length, then (expert, original slot), then retain run.
    priority=((4u-length)<<19)|(key<<6)|run;
}}
{_bitonic64('priority', work_half, work_fence, work_merge, 'w')}
if (tid<64) work_idx[tid]=tid<count ? priority&63u : tid;
"""


def _lpt_valid(fused):
    """Defend the public raw-array ABI, including the two independent permutations."""
    inverse = """
        uint s=inv[i];
        ok=ok && s<live && lhs[s]==i/Top;
        if (s<32) lo|=1u<<s;
        else hi|=1u<<(s&31u);""" if fused else ''
    return f"""
uint runs=n_runs[0], live=n_runs[1];
{'' if fused else 'if (rank && rank>=runs) return;'}
bool ok=valid_flag[0]==1 && runs>0 && runs<=live && live<=R && live%Top==0;
{'uint active=uint(clamp(int(active_M[0]),1,int(M))), lo=0, hi=0; ok=ok && active==uint(active_M[0]) && live==active*Top;' if fused else ''}
#pragma unroll
for (uint i=lane; i<64; i+=32) {{
    if (i<min(live,R)) {{
        ok=ok && lhs[i]<live/Top;{inverse}
    }}
    uint work=work_idx[i];
    if (i<min(runs,R)) {{
        uint start=run_start[i], length=run_len[i], e=run_expert[i];
        uint end=i+1<min(runs,R) ? run_start[i+1] : live;
        ok=ok && start<live && (i || start==0) && length>0 && length<=4 && start+length==end && e<E;
        if (i) ok=ok && (run_expert[i-1]<e || (run_expert[i-1]==e && run_len[i-1]==4));
        // Strict ordering on (4-length, canonical run) proves bijection.
        ok=ok && work<runs;
        if (i) {{
            uint prev=work_idx[i-1];
            ok=ok && prev<runs && (run_len[prev]>run_len[work] ||
                (run_len[prev]==run_len[work] && prev<work));
        }}
    }} else ok=ok && work==i;
}}
bool valid=simd_all(ok);
{'valid=(popcount(simd_or(lo))+popcount(simd_or(hi))==live) && valid;' if fused else ''}
"""


def _lpt_codes(interleaved, gate):
    """Decode a 256-weight slab or a final half slab. All offsets are in bytes."""
    if interleaved:
        row = 'ulong(expert)*C+col'
        # The last 128 elements use 64 data bytes, 8 scale bytes, and 8 pad bytes.
        stride = '(K/256)*288' if gate else '(K/256)*144+(K%256 ? 80 : 0)'
        block = '(base/256)*288+(part/2)*144' if gate else '(base/256)*144'
        load = f"""
        ulong slab=({row})*({stride})+{block};
        auto wsrc=packed+slab+word*16;
        uint4 bits;
        if (AlignedWeights) bits=*reinterpret_cast<device const uint4*>(wsrc);
        else {{
            auto wq=reinterpret_cast<device const packed_uchar4*>(wsrc);
            bits=uint4(as_type<uint>(uchar4(wq[0])),as_type<uint>(uchar4(wq[1])),
                       as_type<uint>(uchar4(wq[2])),as_type<uint>(uchar4(wq[3])));
        }}
        auto sp=packed+slab+(tail ? 64 : 128)+(k-base)/16;"""
    else:
        row = 'ulong(expert)*2*C+col+(part/2)*C' if gate else 'ulong(expert)*C+col'
        load = f"""
        ulong row_id={row};
        uint4 bits=load_words<AlignedWeights>(w,row_id*(K/32)+base/32+word);
        auto sp=scales+row_id*(K/16)+k/16;"""
    return load + """
        if (tail && (sub&1u)) bits.xy=bits.zw;
        uint codes=uint(sp[0]);
        if (!tail) codes|=uint(sp[1])<<8;
        float2 scale=e4m3(codes).xy;"""


def _lpt_dot(p, gate, products, shuffles):
    """Preserve the stock two-product association, shuffle tree and BF16 boundaries."""
    unpack, dot = products.body
    load = _lpt_codes('packed' in dot.reads and 'packed' in unpack.reads, gate)
    tree = ''.join(f'        dot_acc[ro]+={shuffles.body[0].name}(dot_acc[ro],ushort({1<<i}));\n'
                   for i in reversed(range(shuffles.extent)))
    if gate:
        write = f"""
        float other=simd_shuffle_down(dot_acc[ro],ushort(16));
        if (writer) {{
            float gv=float(bfloat(dot_acc[ro]*gain)), uv=float(bfloat(other*gain));
            float gc={_float(p['gate_cap'])}, uc={_float(p['up_cap'])};
            float gate=tanh(clamp(gv/gc,-15.f,15.f))*gc;
            float up=tanh(clamp(uv/uc,-15.f,15.f))*uc;
            float value=gate*(1.f/(1.f+exp(-gv)))*up;
            if (!finite_bits(gv) || !finite_bits(uv)) value=NAN;
            out[(first+ro)*C+col]=bfloat(value);
        }}"""
    else:
        write = """
        if (writer) values[(first+ro)*Channels+stripe+part]=bfloat(dot_acc[ro]*gain);"""
    return f"""
    float dot_acc[4]={{}};
    for (uint base=0; base<{products.extent}u*256; base+=256) {{
        bool tail=base+256>K;
        uint k=base+sub*(tail ? 16 : 32);
        uint word=tail ? sub/2 : sub;
        {load}
        float4 a,b,c,d,e,f,g,h;
        decode_e2m1(bits.x,a,b);
        decode_e2m1(bits.y,c,d);
        if (!tail) {{
            decode_e2m1(bits.z,e,f);
            decode_e2m1(bits.w,g,h);
        }}
        #pragma unroll
        for (uint r=0; r<4; ++r) if (r<len) {{
            uint input_row={'lhs[first+r]' if gate else 'first+r'};
            auto ptr=x+input_row*K+k;
            float d0=dot16(ptr,a,b,c,d);
            float d1=tail ? 0.f : dot16(ptr+16,e,f,g,h);
            dot_acc[r]+=d0*scale.x+d1*scale.y;
        }}
    }}
    float gain=(16384.f/2688.f)*global_scale[expert];
    #pragma unroll
    for (uint ro=0; ro<4; ++ro) if (ro<len) {{
{tree}{write}
    }}
"""


def _lpt_ancestors(tree):
    inactive = """
if (valid && row>=active) {
    history[(3+row)*C+c]=0.f;
    out[row*C+c]=bfloat(0.f);
    return;
}
"""
    if not tree:
        return inactive
    return inactive + """
// Lag one defines the tree. Check every longer edge against that chain
// before reading any projected row, including when the edge is in bounds.
uint ancestor=row+3;
bool chain_ok=uint(lags[row*4])==ancestor;
#pragma unroll
for (uint depth=1; depth<4; ++depth) {
    if (ancestor>=3) {
        uint parent=uint(lags[(ancestor-3)*4+1]);
        if (ancestor==3 ? parent!=2 : (parent<3 || parent>=ancestor)) {
            chain_ok=false;
            break;
        }
        ancestor=parent;
    } else --ancestor;
    chain_ok=chain_ok && uint(lags[row*4+depth])==ancestor;
}
if (!chain_ok) {
    history[(3+row)*C+c]=NAN;
    out[row*C+c]=bfloat(NAN);
    return;
}
"""


def _moe_lpt(plan: CheckedPlan, calls=None):
    kernel = plan.kernel
    p = kernel.spec.params
    if calls is None:
        calls = collect_intrinsics(kernel.body)
    calls.expect("validate_partition", "fp8_unpack", "nvfp4_dot16", "simd_shuffle_xor")
    loops = tuple(node for node in kernel.body if isinstance(node, BoundedLoop))
    gate = 'swiglu' in calls
    n, k = (p['f'], p['d']) if gate else (p['d'], p['f'])
    setup = _constants(C=n, K=k, R=p['m']*p['top_k'], Top=p['top_k'], E=p['n_experts'])
    setup += 'uint part=lane/8, sub=lane%8;\n'
    fetch = """
    uint run=work_idx[rank];
    uint expert=run_expert[run], first=run_start[run], len=run_len[run];
"""
    if gate:
        calls.expect("simd_shuffle_down", "bf16_round", "swiglu")
        calls.assert_exhausted()
        products, shuffles = loops
        ranks = p['m'] * p['top_k']
        panels = kernel.grid[0] // ranks
        launch = (f'uint rank=tile/{panels}u, panel=tile%{panels}u;' if kernel.grid[1]==1
                  else 'uint rank=plane, panel=tile;')
        return setup + launch + _lpt_valid(False) + """
uint col=panel*8+warp*2+(part&1u);
bool writer=!sub && part<2;
if (!rank && writer)
    for (uint pad=valid ? live : 0; pad<R; ++pad) out[pad*C+col]=valid ? bfloat(0.f) : bfloat(NAN);
if (!valid || rank>=runs) return;
""" + fetch + _lpt_dot(p, True, products, shuffles)

    ranks, = loops
    stripe, = ranks.body
    products, shuffles, _ = stripe.body
    publish_values, publish_reduced = (node for node in kernel.body if isinstance(node, Fence))
    tree = 'validate_lags' in calls
    calls.expect("bf16_round", "reduce_topk")
    if tree:
        calls.expect("validate_lags")
    bias = 'bias' in calls.consume("lag_conv").reads
    calls.expect("bf16_round")
    calls.assert_exhausted()
    setup += _constants(W=p['hist_w'], Channels=4*stripe.extent, MaxRanks=ranks.extent*kernel.schedule.simdgroups)
    return setup + _lpt_valid(True) + f"""
threadgroup bfloat values[{plan.sram['values']//2}];
threadgroup float reduced[{plan.sram['reduced']//4}];
bool writer=!sub;
for (uint rank=warp; valid && rank<min(runs, MaxRanks); rank+=SG) {{
    {fetch}
    #pragma unroll
    for (uint stripe=0; stripe<Channels; stripe+=4) {{
        uint col=tile*Channels+stripe+part;
        if (col>=C) continue;
        {_lpt_dot(p, False, products, shuffles)}
    }}
}}
{_tg_fence(publish_values)}
uint row=tid/Channels, channel=tid%Channels, c=tile*Channels+channel;
if (row<M && c<C) {{
    float mix=0.f;
    if (valid && row<active) {{
        #pragma unroll
        for (uint tk=0; tk<Top; ++tk) {{
            uint q=row*Top+tk;
            mix+=float(values[inv[q]*Channels+channel])*probs[q];
        }}
    }}
    reduced[tid]=valid ? float(bfloat(mix)) : NAN;
}}
{_tg_fence(publish_reduced)}
if (row>=M || c>=C) return;
""" + _conv(tree, 'reduced[tid]', 'reduced[(src-3)*Channels+channel]',
            '+bias[c]' if bias else '',
            'out[row*C+c]=bfloat(conv+residual[row*C+c]);',
            inactive=_lpt_ancestors(tree))
