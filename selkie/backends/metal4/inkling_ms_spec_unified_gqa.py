"""Two dispatches for speculative decode with up to eight rows of 3:1 GQA.

Append unified_gqa_msl() once to the shared-cache spec_source translation
unit. Dispatch the scan then the merge with a device dependency between them.
External scratch is buffer index 6 in both kernels and must join the wipe set.
Each external [row, head] block holds [split, 128] FP32 numerators then
[split, 2] natural-log peaks and masses. Bind it at a 16-byte aligned offset.
Arena scratch retains the original interleaved 130-float records.

The default launch pair selects the fastest parity-clean unified candidate
for each measured row count. Pass use_external_parts=("parts" in scan.bindings)
to the source generator. The native half-product variant is experimental
and failed the accuracy gate. Only FP32 arithmetic is selected by default.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from string import Template

UNIFIED_MAX_QG = 24
UNIFIED_TG_LIMIT_BYTES = 4608
UNIFIED_ALLOWED_SKS = (16, 24, 32, 48, 64)
UNIFIED_PARTIAL_STRIDE = 130


@dataclass(frozen=True, slots=True)
class _Scan:
    words: int
    row_warps: int = 1
    sub_warps: int = 1
    rows_per_warp: int = 1
    half_q: bool = False
    native_product: bool = False
    splits_per_group: int = 1

    @property
    def tile(self) -> int:
        return self.row_warps * self.rows_per_warp

    @property
    def threads(self) -> int:
        return 32 * self.row_warps * self.sub_warps * self.splits_per_group


# Row warps issue independent reads to the same cache lines. Only sub-warps
# reducing a common split use shared scratch and synchronize after the scan.
_SCANS = {
    "uint4_8lpt": _Scan(4),
    "uint2_16lpt": _Scan(2),
    "row_shared": _Scan(2, rows_per_warp=2),
    "subsplit_4w": _Scan(2, sub_warps=4),
    "subsplit_4w_uint4": _Scan(4, sub_warps=4),
    "subsplit_8w_uint2": _Scan(2, sub_warps=8),
    "subsplit_8w_uint4": _Scan(4, sub_warps=8),
    "kv_shared_4w": _Scan(2, row_warps=4),
    "kv_shared_8w": _Scan(2, row_warps=8),
    "kv_shared_4w_uint4": _Scan(4, row_warps=4),
    "kv_shared_8w_uint4": _Scan(4, row_warps=8),
    "kv_shared_4w_2split": _Scan(2, row_warps=4, splits_per_group=2),
    "kv_shared_4w_uint": _Scan(1, row_warps=4),
    "kv_shared_8w_uint": _Scan(1, row_warps=8),
    "fp32q_multi_row": _Scan(1, row_warps=4, rows_per_warp=2),
    "fp16q_multi_row": _Scan(1, row_warps=4, rows_per_warp=2, half_q=True),
    "fp16q_native": _Scan(1, row_warps=4, rows_per_warp=2, half_q=True, native_product=True),
}
UNIFIED_VARIANTS = tuple(_SCANS)
UNIFIED_MERGE_THREADS = (256, 768)

# M5 Ultra, 4096 prefix + 256 private, 768-thread merge. The two 16-split
# winners use fewer than two grid waves. The dynamic chooser still respects
# the requested wave floor. The tuple fields are scan, splits, parallel merge.
_M5_DEFAULTS = {
    1: ("subsplit_8w_uint2", 16, True),
    2: ("subsplit_4w", 24, True),
    4: ("uint2_16lpt", 24, True),
    8: ("kv_shared_8w", 16, False),
}


def _profile(m_rows: int) -> tuple[str, int, bool]:
    return _M5_DEFAULTS.get(m_rows, ("uint2_16lpt", 32, False))


def _positive(n: int, name: str) -> int:
    if type(n) is not int or n <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return n


def _rows(m_rows: int) -> None:
    if _positive(m_rows, "m_rows") * 3 > UNIFIED_MAX_QG:
        raise ValueError("M * G must be <= 24")


def _split(sk: int) -> int:
    if type(sk) is not int or sk not in UNIFIED_ALLOWED_SKS:
        raise ValueError(f"unsupported split count {sk!r}")
    return sk


def unified_partial_elements(max_rows: int, n_heads: int, max_sk: int) -> int:
    return (_positive(max_rows, "max_rows") * _positive(n_heads, "n_heads")
            * _split(max_sk) * UNIFIED_PARTIAL_STRIDE)


def unified_partial_bytes(max_rows: int, n_heads: int, max_sk: int) -> int:
    return 4 * unified_partial_elements(max_rows, n_heads, max_sk)


def unified_tg_bytes(variant: str, merge_threads: int = 768) -> int:
    """Static array sizes. Each sub-split group recycles one head's scratch."""
    if variant == "merge":
        if type(merge_threads) is not int or merge_threads not in UNIFIED_MERGE_THREADS:
            raise ValueError("merge_threads must be 256 or 768")
        return 4 * (merge_threads // 32)
    if variant not in UNIFIED_VARIANTS:
        raise ValueError(f"unsupported scan variant {variant!r}")
    warps = _SCANS[variant].sub_warps
    return 4 * warps * UNIFIED_PARTIAL_STRIDE if warps > 1 else 0


def choose_unified_sk(total_keys: int, kv_heads: int = 8, cores: int = 80, m_rows: int = 1,
                      *, min_waves: float = 2.0, max_sk: int = 64,
                      allow_sk=UNIFIED_ALLOWED_SKS, variant: str | None = None) -> int:
    """Budget min_waves for the chosen scan geometry, then cap scan depth.

    Scale the measured splits with key count. Saturate at the caller's cap
    if the requested occupancy is impossible.
    """
    _rows(m_rows)
    if type(total_keys) is not int or total_keys < 0:
        raise ValueError("total_keys must be a nonnegative integer")
    if type(min_waves) not in (int, float) or not isfinite(min_waves) or min_waves <= 0:
        raise ValueError("min_waves must be finite and positive")
    _positive(max_sk, "max_sk")
    choices = sorted(s for s in map(_split, allow_sk) if s <= max_sk)
    if not choices:
        raise ValueError("no permitted split count within max_sk")
    if variant is None:
        variant = _profile(m_rows)[0]
    if variant not in _SCANS:
        raise ValueError("unknown unified GQA variant")
    layout = _SCANS[variant]
    groups = _positive(kv_heads, "kv_heads") * ceil(m_rows / layout.tile)
    waves = ceil(min_waves * _positive(cores, "cores") * layout.splits_per_group / groups)
    target = max(waves, ceil(total_keys * _profile(m_rows)[1] / 4352))
    return next((s for s in choices if s >= target), choices[-1])


@dataclass(frozen=True, slots=True)
class UnifiedGQAStrategy:
    sk: int
    variant: str = "uint2_16lpt"
    merge_threads: int = 768
    use_external_parts: bool = False
    parallel_merge: bool = False

    @classmethod
    def for_rows(cls, m_rows: int, *, max_rows: int = 16, sk: int | None = None,
                 variant: str | None = None, merge_threads: int = 768,
                 use_external_parts: bool | None = None,
                 parallel_merge: bool | None = None) -> UnifiedGQAStrategy:
        """Use measured defaults. Explicit split overrides retain Arena bounds checks."""
        _rows(m_rows)
        if type(max_rows) is not int or max_rows not in (16, 32, 64, 128) or m_rows > max_rows:
            raise ValueError("max_rows must be a supported Arena bucket covering m_rows")
        default_variant, default_sk, default_parallel = _profile(m_rows)
        if variant is None:
            variant = default_variant
        if use_external_parts is None:
            use_external_parts = sk is None
        if sk is None:
            sk = default_sk
        if parallel_merge is None:
            parallel_merge = default_parallel
        strategy = cls(sk, variant, merge_threads, use_external_parts, parallel_merge)
        if not use_external_parts and m_rows * sk > 8 * max_rows:
            raise ValueError("Arena.cascade_partial too small, use external parts")
        return strategy

    def __post_init__(self):
        _split(self.sk)
        if self.variant not in UNIFIED_VARIANTS:
            raise ValueError("unknown unified GQA variant")
        unified_tg_bytes("merge", self.merge_threads)
        if type(self.parallel_merge) is not bool:
            raise ValueError("parallel_merge must be boolean")
        if type(self.use_external_parts) is not bool:
            raise ValueError("use_external_parts must be boolean")


@dataclass(frozen=True, slots=True)
class UnifiedLaunchSpec:
    stage: str
    kernel: str
    grid: tuple[int, int, int]
    threads: int
    tg_bytes: int
    bindings: tuple[str, ...]
    partial_bytes: int

    @property
    def kernel_suffix(self) -> str:
        return self.kernel.removeprefix("ms_")


def unified_gqa_launch_specs(m_rows: int, sk: int | None = None, *, variant: str | None = None,
                             merge_threads: int = 768, use_external_parts: bool | None = None,
                             max_rows: int = 16, n_heads: int = 24, kv_heads: int = 8,
                             partial_bytes: int | None = None, parallel_merge: bool | None = None
                             ) -> tuple[UnifiedLaunchSpec, UnifiedLaunchSpec]:
    """Dispatch at least ctl.live rows. Size scratch for the dispatched rows.

    Omit sk for the Studio winners with external scratch. With an explicit
    sk the Arena is the default. Supply partial_bytes to validate an existing
    allocation. max_rows is the compiled Arena bucket RMAX.
    """
    strategy = UnifiedGQAStrategy.for_rows(m_rows, max_rows=max_rows, sk=sk, variant=variant,
                                            merge_threads=merge_threads,
                                            use_external_parts=use_external_parts,
                                            parallel_merge=parallel_merge)
    sk, variant = strategy.sk, strategy.variant
    if _positive(n_heads, "n_heads") != 3 * _positive(kv_heads, "kv_heads"):
        raise ValueError("expected three query heads per KV head")
    size = unified_partial_bytes(m_rows, n_heads, sk)
    if partial_bytes is not None and _positive(partial_bytes, "partial_bytes") < size:
        raise ValueError("insufficient partial_bytes")
    bindings = ("ctl", "a", "z", "priv", "prefix", "proj")
    if strategy.use_external_parts:
        bindings += ("parts",)
    layout = _SCANS[variant]
    suffix = "_parallel" if strategy.parallel_merge else ""
    tiles = (m_rows + layout.tile - 1) // layout.tile
    return (
        UnifiedLaunchSpec("scan", f"ms_unified_gqa_{variant}", (kv_heads, tiles, sk // layout.splits_per_group),
                          layout.threads,
                          unified_tg_bytes(variant), bindings, size),
        UnifiedLaunchSpec("merge", f"ms_unified_merge_rot128_quant_t{merge_threads}_sk{sk}{suffix}",
                          (m_rows, 1, 1), merge_threads,
                          unified_tg_bytes("merge", merge_threads), bindings, size),
    )


_SCAN = r"""
static_assert(G == 3 && H == KV * G);
constant constexpr float UG_LOG2E = 1.4426950408889634f;

// Slots for all splits of one head start at a multiple of 16 bytes.
// External buffers store numerators first, followed by (peak,mass) pairs.
// Arena callers retain the interleaved 130-float format.
inline uint ug_num(uint head, uint splits, uint sp) {
    return head * splits * 130 + sp * $stride;
}
inline uint ug_state(uint head, uint splits, uint sp) {
    return head * splits * 130 + $metadata;
}

template<uint Words, typename Q>
struct UGQuery {
    Q q[Words];
    float4 num[Words];
    float peak, mass;
    uint first, last, rel;
};

template<uint Words>
struct UGBlock { uint k[Words], v[Words]; };

template<uint Words>
inline UGBlock<Words> ug_load(device const uint *data, ulong off, ulong plane) {
    UGBlock<Words> b;
    if constexpr (Words == 1) {
        b.k[0] = data[off];
        b.v[0] = data[off + plane];
    } else if constexpr (Words == 2) {
        uint2 k = *reinterpret_cast<device const uint2*>(data + off);
        uint2 v = *reinterpret_cast<device const uint2*>(data + off + plane);
        #pragma unroll
        for (uint j = 0; j < 2; ++j) { b.k[j] = k[j]; b.v[j] = v[j]; }
    } else {
        uint4 k = *reinterpret_cast<device const uint4*>(data + off);
        uint4 v = *reinterpret_cast<device const uint4*>(data + off + plane);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) { b.k[j] = k[j]; b.v[j] = v[j]; }
    }
    return b;
}

// The native-half product is an experimental arm. The mixed arm widens
// both operands before multiplication. All reductions are FP32.
template<uint Words, uint Rows, typename Q, bool Native, bool Bias, bool Masked>
inline void ug_step(UGBlock<Words> block, uint t, uint end, uint col,
                    device const Arena &a, device const bfloat *proj, uint extent,
                    thread UGQuery<Words, Q> *state) {
    constexpr uint Lanes = 32 / Words;
    Q key[Words];
    float4 val[Words];
    #pragma unroll
    for (uint j = 0; j < Words; ++j) {
        key[j] = Q(exact_half(block.k[j]));
        val[j] = e4m3(block.v[j]);
    }
    #pragma unroll
    for (uint i = 0; i < Rows * G; ++i) {
        thread UGQuery<Words, Q> &u = state[i];
        bool valid = true;
        if constexpr (Masked) valid = t < end && t >= u.first && t <= u.last;
        float score = 0.f;
        #pragma unroll
        for (uint j = 0; j < Words; ++j) {
            if constexpr (Native) {
                float4 product = float4(u.q[j] * key[j]);
                score += (product.x + product.y) + (product.z + product.w);
            } else {
                score += dot(float4(u.q[j]), float4(key[j]));
            }
        }
        if constexpr (Words == 1) {
            score = simd_sum(score);
        } else {
            #pragma unroll
            for (ushort bit = 1; bit < Lanes; bit <<= 1)
                score += simd_shuffle_xor(score, bit);
        }
        if constexpr (Words != 2) score *= UG_LOG2E * rsqrt(128.f) / 16.f;
        if constexpr (Bias) {
            uint lag = u.last - t;
            float bias = 0.f;
            if (valid && lag < extent) {
                #pragma unroll
                for (uint d = col; d < 16; d += Lanes)
                    bias += float(a.proj[u.rel + d]) * float(proj[lag * 16 + d]);
            }
            #pragma unroll
            for (ushort bit = 1; bit < Lanes; bit <<= 1)
                bias += simd_shuffle_xor(bias, bit);
            score += float(bfloat(bias)) * UG_LOG2E;
        }
        float high = valid ? score : -FLT_MAX;
        #pragma unroll
        for (ushort bit = Lanes; bit < 32; bit <<= 1)
            high = fmax_nan(high, simd_shuffle_xor(high, bit));
        if (!(high <= u.peak)) {
            float next = fmax_nan(u.peak, high);
            float keep = exp2(u.peak - next);
            u.mass *= keep;
            #pragma unroll
            for (uint j = 0; j < Words; ++j) u.num[j] *= keep;
            u.peak = next;
        }
        if (valid) {
            float weight = exp2(score - u.peak);
            u.mass += weight;
            #pragma unroll
            for (uint j = 0; j < Words; ++j) u.num[j] += val[j] * weight;
        }
    }
}

template<uint Words, uint Rows, typename Q, bool Native, bool Bias>
inline void ug_segment(device const uint *data, ulong index, ulong plane,
                       uint begin, uint end, uint lane, device const Arena &a,
                       device const bfloat *proj, uint extent,
                       thread UGQuery<Words, Q> *state) {
    constexpr uint Lanes = 32 / Words;
    uint col = lane % Lanes, token = lane / Lanes;
    uint b = begin, stop = end;
    if constexpr (Rows > 1) {
        // Only the union fringes need individual row masks.
        uint first = max(state[0].first, state[G].first);
        stop = min(stop, min(state[0].last, state[G].last) + 1);
        for (; b < first && b < end; b += Words) {
            uint t = b + token;
            ulong off = index + (min(t, end - 1) - begin) * 32 + col * Words;
            ug_step<Words, Rows, Q, Native, Bias, true>(
                ug_load<Words>(data, off, plane), t, end, col, a, proj, extent, state);
        }
    }
    // Two independent packed loads before either batch is consumed.
    for (; b + 2 * Words <= stop; b += 2 * Words) {
        ulong off = index + (b + token - begin) * 32 + col * Words;
        auto p0 = ug_load<Words>(data, off, plane);
        auto p1 = ug_load<Words>(data, off + Words * 32, plane);
        ug_step<Words, Rows, Q, Native, Bias, false>(p0, b + token, end, col, a, proj, extent, state);
        ug_step<Words, Rows, Q, Native, Bias, false>(p1, b + token + Words, end, col, a, proj, extent, state);
    }
    if (b + Words <= stop) {
        ulong off = index + (b + token - begin) * 32 + col * Words;
        ug_step<Words, Rows, Q, Native, Bias, false>(
            ug_load<Words>(data, off, plane), b + token, end, col, a, proj, extent, state);
        b += Words;
    }
    for (; b < end; b += Words) {
        uint t = b + token;
        ulong off = index + (min(t, end - 1) - begin) * 32 + col * Words;
        ug_step<Words, Rows, Q, Native, Bias, true>(
            ug_load<Words>(data, off, plane), t, end, col, a, proj, extent, state);
    }
}

// Reject overflow, nonfinite and lossy BF16-to-half narrowing before the scan.
// Native products also need enough headroom for a maximal E4M3 key (448).
inline bool ug_half_ok(device const Arena &a, uint r, uint head, uint lane, float limit) {
    bool bad = false;
    #pragma unroll
    for (uint h = 0; h < G; ++h) {
        float4 q = load4(a.proj + r * P + (head * G + h) * 128 + lane * 4);
        bad = bad || any(abs(q) > limit) || any(float4(half4(q)) != q);
    }
    return !simd_any(bad);
}

template<uint Words, uint Rows, uint Warps, typename Q, bool Native>
inline void ug_scan(device SpecCtrl &ctl, device Arena &a, constant Visit &z,
                    device const uint *priv, device const uint *prefix,
                    device const bfloat *proj, device float *out,
                    uint3 g, uint lane, uint warp, uint splits, uint row,
                    threadgroup float *scratch) {
    constexpr uint Lanes = 32 / Words;
    uint col = lane % Lanes, stream = ctl.rows[row].stream;
    uint start = ctl.stream_base_pos[stream], stop = 0;
    thread UGQuery<Words, Q> state[Rows * G];
    #pragma unroll
    for (uint i = 0; i < Rows * G; ++i) {
        uint r = row + i / G, h = g.x * G + i % G;
        thread UGQuery<Words, Q> &u = state[i];
        u.last = ctl.rows[r].pos;
        u.first = first_key(u.last, z.sliding);
        start = min(start, u.first);
        stop = max(stop, min(ctl.stream_base_pos[stream], u.last + 1));
        u.rel = r * P + A + h * 16;
        u.peak = -FLT_MAX;
        u.mass = 0.f;
        #pragma unroll
        for (uint j = 0; j < Words; ++j) {
            uint k = r * P + h * 128 + 4 * (col * Words + j);
            // The two-word FP32 kernels retain the pre-scaled control.
            float4 q = load4(a.proj + k);
            if constexpr (Words == 2) q *= UG_LOG2E * rsqrt(128.f) / 16.f;
            u.q[j] = Q(q);
            u.num[j] = float4(0);
        }
    }
    uint count = max(start, stop) - start;
    uint lo = start + count * g.z / splits;
    uint hi = start + count * (g.z + 1) / splits;
    uint cursor = lo + (hi - lo) * warp / Warps;
    uint limit = lo + (hi - lo) * (warp + 1) / Warps;
    // Source selection and ring arithmetic occur once per contiguous run.
    while (cursor < limit) {
        bool shared = cursor < ctl.prefix;
        uint stride = shared ? (z.sliding ? W : CAP) : (z.sliding ? PS : PG);
        uint off = shared ? cursor : cursor - ctl.prefix;
        uint end = shared ? min(limit, ctl.prefix) : limit;
        if (z.sliding && stride == W) {
            off %= W;
            end = min(end, cursor + W - off);
        }
        ulong index = kv_index(shared ? 0u : stream, z.local, 0, g.x, off, stride, z.sliding ? NS : NG);
        device const uint *data = shared ? prefix : priv;
        ulong plane = ulong(KV) * stride * 32;
        if ($extent > 0u) {
            ug_segment<Words, Rows, Q, Native, true>(
                data, index, plane, cursor, end, lane, a, proj, $extent, state);
        } else {
            ug_segment<Words, Rows, Q, Native, false>(
                data, index, plane, cursor, end, lane, a, proj, 0u, state);
        }
        cursor = end;
    }
    #pragma unroll
    for (uint i = 0; i < Rows * G; ++i) {
        thread UGQuery<Words, Q> &u = state[i];
        #pragma unroll
        for (ushort bit = Lanes; bit < 32; bit <<= 1) {
            u.mass += simd_shuffle_xor(u.mass, bit);
            #pragma unroll
            for (uint j = 0; j < Words; ++j)
                u.num[j] += simd_shuffle_xor(u.num[j], bit);
        }
        uint h = g.x * G + i % G;
        uint head = (row + i / G) * H + h;
        uint dst = ug_num(head, splits, g.z);
        uint meta = ug_state(head, splits, g.z);
        float peak = u.mass == 0.f ? -FLT_MAX : u.peak / UG_LOG2E;
        if constexpr (Warps == 1) {
            if (lane < Lanes) {
                #pragma unroll
                for (uint j = 0; j < Words; ++j)
                    *reinterpret_cast<device $vector*>(out + dst + (lane * Words + j) * 4)
                        = $vector(u.num[j]);
            }
            if (!lane) { out[meta] = peak; out[meta + 1] = u.mass; }
        } else {
            // Sub-split warps exchange partials, after all KV reads.
            if (i) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < Lanes) {
                #pragma unroll
                for (uint j = 0; j < Words; ++j)
                    *reinterpret_cast<threadgroup float4*>(scratch + warp * 128 + (lane * Words + j) * 4)
                        = u.num[j];
            }
            if (!lane) {
                scratch[Warps * 128 + 2 * warp] = peak;
                scratch[Warps * 128 + 2 * warp + 1] = u.mass;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!warp) {
                Partial p = {float4(0), -FLT_MAX, 0.f};
                #pragma unroll
                for (uint w = 0; w < Warps; ++w) {
                    uint k = Warps * 128 + 2 * w;
                    float4 v = *reinterpret_cast<threadgroup float4*>(scratch + w * 128 + lane * 4);
                    cascade_merge(p, v, scratch[k], scratch[k + 1]);
                }
                *reinterpret_cast<device $vector*>(out + dst + lane * 4) = $vector(p.num);
                if (!lane) { out[meta] = p.peak; out[meta + 1] = p.mass; }
            }
        }
    }
}
"""


_MERGE = r"""
// Sink already supplies unit mass. An unordered peak must poison the row,
// including when the incoming mass would otherwise describe an empty split.
inline void ug_fold(thread Partial &p, float4 n, float pk, float mass) {
    if (is_nan_b(pk) || is_nan_b(mass)) {
        p = {float4(NAN), NAN, NAN};
        return;
    }
    if (!(mass > 0.f)) return;
    if (!(pk <= p.peak)) {
        float next = fmax_nan(p.peak, pk);
        float scale = exp2((p.peak - next) * UG_LOG2E);
        p.num = p.num * scale + n;
        p.mass = p.mass * scale + mass;
        p.peak = next;
    } else {
        float weight = exp2((pk - p.peak) * UG_LOG2E);
        p.num += n * weight;
        p.mass += mass * weight;
    }
}

inline void ug_fold_splits(thread Partial &p, device const float *parts,
                           uint head, uint lane, uint splits) {
    for (uint sp = 0; sp < splits; sp += 4) {
        float4 n[4];
        float2 meta[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint k = ug_num(head, splits, sp + j) + lane * 4;
            uint m = ug_state(head, splits, sp + j);
            n[j] = float4(*reinterpret_cast<device const $vector*>(parts + k));
            meta[j] = float2(*reinterpret_cast<device const $pair*>(parts + m));
        }
        #pragma unroll
        for (uint j = 0; j < 4; ++j) ug_fold(p, n[j], meta[j].x, meta[j].y);
    }
}

// Each lane reads one or two adjacent-array entries. Broadcast their weights
// to the 32 independent numerator lanes after a single warp-wide maximum.
inline void ug_parallel_fold(thread Partial &p, device const float *parts,
                             uint head, uint lane, uint splits) {
    float2 meta[2];
    float high = p.peak;
    bool bad = is_nan_b(high);
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        uint sp = lane + 32 * j;
        uint k = ug_state(head, splits, sp);
        meta[j] = sp < splits ? float2(*reinterpret_cast<device const $pair*>(parts + k))
                              : float2(-FLT_MAX, 0.f);
        bad = bad || is_nan_b(meta[j].x) || is_nan_b(meta[j].y);
        if (meta[j].y > 0.f) high = max(high, meta[j].x);
    }
    if (simd_any(bad)) {
        p = {float4(NAN), NAN, NAN};
        return;
    }
    high = simd_max(high);
    float w[2], mass = 0.f;
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        w[j] = meta[j].y > 0.f ? exp2((meta[j].x - high) * UG_LOG2E) : 0.f;
        mass += w[j] * meta[j].y;
    }
    p.mass = simd_sum(mass) + exp2((p.peak - high) * UG_LOG2E);
    p.peak = high;
    float4 acc[4] = {float4(0), float4(0), float4(0), float4(0)};
    for (uint sp = 0; sp < splits; sp += 4) {
        float weight = sp < 32 ? w[0] : w[1];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint k = ug_num(head, splits, sp + j) + lane * 4;
            float4 n = float4(*reinterpret_cast<device const $vector*>(parts + k));
            acc[j] += n * simd_shuffle(weight, ushort((sp + j) & 31u));
        }
    }
    p.num = (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

template<uint Warps, bool Parallel>
inline void ug_merge(device SpecCtrl &ctl, device Arena &a, constant Visit &z,
                     device const bfloat *proj, device const float *parts,
                     uint r, uint tid, uint splits, threadgroup uint *peaks) {
    LANES;
    constexpr uint Packs = (H + Warps - 1) / Warps;
    float4 v[Packs];
    bool live = r < ctl.live;
    uint peak = 0;
    #pragma unroll
    for (uint j = 0; j < Packs; ++j) {
        uint h = warp + j * Warps;
        if (h >= H) break;
        uint k = h * 128 + 4 * lane;
        v[j] = float4(0);
        if (live) {
            Partial p = sink(a, r, h);
            if constexpr (Parallel) ug_parallel_fold(p, parts, r * H + h, lane, splits);
            else ug_fold_splits(p, parts, r * H + h, lane, splits);
            uint pos = ctl.rows[r].pos, base = ctl.stream_base_pos[ctl.rows[r].stream];
            float4 q = load4(a.proj + r * P + k);
            for (uint t = max(base, first_key(pos, z.sliding)); t <= pos; ++t) {
                uint ancestor = uint(ctl.rows[r].anc[t - base]);
                uint idx = (ancestor * KV + h / G) * 32 + lane;
                float score = simd_sum(dot(q, e4m3(a.spec_k[idx]))) * (rsqrt(128.f) / 16.f);
                if (pos - t < $extent) {
                    float term = lane < 16 ? float(a.proj[r * P + A + h * 16 + lane])
                                * float(proj[(pos - t) * 16 + lane]) : 0.f;
                    score += float(bfloat(simd_sum(term)));
                }
                cascade_merge(p, e4m3(a.spec_v[idx]), score, 1.f);
            }
            float4 gate = load4(a.proj + r * P + GATE + k);
            bfloat4 y = bfloat4(p.num / p.mass / 32.f * (1.f / (1.f + exp(-gate))));
            $write
            v[j] = rotate128(float4(y), lane);
        }
        uint4 bits = as_type<uint4>(v[j]) & 0x7fffffffu;
        peak = max(peak, max(max(bits.x, bits.y), max(bits.z, bits.w)));
    }
    peak = simd_max(peak);
    if (!lane) peaks[warp] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = simd_max(lane < Warps ? peaks[lane] : 0u);
    bool bad = peak >= 0x7f800000u;
    float top = max(as_type<float>(peak), 1.e-8f);
    if (!tid) a.osx[r] = live ? (bad ? INFINITY : top / 127.f) : 0.f;
    #pragma unroll
    for (uint j = 0; j < Packs; ++j) {
        uint h = warp + j * Warps;
        if (h >= H) break;
        *reinterpret_cast<device char4*>(a.ocodes + r * A + h * 128 + 4 * lane)
            = bad ? char4(0) : char4(rint(clamp(v[j] * (127.f / top), -127.f, 127.f)));
    }
}
"""


def _scan_kernel(variant: str, arg: str, parts: str) -> str:
    layout = _SCANS[variant]
    warps = layout.sub_warps
    scratch = "scratch" if warps > 1 else "nullptr"
    allocation = f"alignas(16) threadgroup float scratch[{warps} * 130];" if warps > 1 else ""
    sub = "warp" if warps > 1 else "0u"
    params = f"ctl, a, z, priv, prefix, proj, {parts}, g, lane, {sub}, shape.z"
    pair = layout.rows_per_warp == 2

    def call(rows, row, half=False):
        q = "half4" if half else "float4"
        native = "true" if half and layout.native_product else "false"
        return (f"ug_scan<{layout.words}, {rows}, {warps}, {q}, {native}>"
                f"({params}, {row}, {scratch});")

    body = call(1, "r")
    if pair:
        paired = call(2, "r")
        if layout.half_q:
            limit = "128.f" if layout.native_product else "60000.f"
            paired = f"""if (ug_half_ok(a, r, g.x, lane, {limit}) &&
            ug_half_ok(a, r + 1, g.x, lane, {limit})) {{
            {call(2, "r", True)}
        }} else {{
            {paired}
        }}"""
        body = f"""if (r + 1 < ctl.live && ctl.rows[r].stream == ctl.rows[r + 1].stream) {{
        {paired}
    }} else {{
        {body}
        if (r + 1 < ctl.live) {call(1, "r + 1")}
    }}"""
    # Two adjacent independent splits per TG need no cross-warp reduction.
    remap = ""
    if layout.splits_per_group == 2:
        remap = "g.z = 2 * g.z + (warp & 1u); shape.z *= 2;"
    return f"""
kernel void ms_unified_gqa_{variant}(ATTN{arg}, GRID, uint3 shape [[threadgroups_per_grid]]) {{
    LANES;
    {allocation}
    uint r = g.y * {layout.tile}u + (warp / {warps * layout.splits_per_group}u) * {layout.rows_per_warp}u;
    if (r >= ctl.live) return;
    {remap}
    {body}
}}
"""


def unified_gqa_msl(*, has_rel_bias: bool = True, write_attn: bool = True,
                    use_external_parts: bool = False, variants=UNIFIED_VARIANTS,
                    sk_values=UNIFIED_ALLOWED_SKS, merge_threads=UNIFIED_MERGE_THREADS,
                    parallel_merges=(False, True)) -> str:
    """Append to spec_source(..., nax_attn=True, cap>0) for tree decode.

    Runtime ctl.prefix may be zero. The host translation unit supplies ATTN,
    GRID, LANES, first_key, exact_half, sink and cascade_merge. No private
    NAX macros remain in scope at this splice point. Grid.z counts groups
    containing one or two splits. Include the selected parallel_merge mode
    when emitting a subset of kernels.
    """
    if any(type(flag) is not bool for flag in (has_rel_bias, write_attn, use_external_parts)):
        raise ValueError("source options must be boolean")
    scans = tuple(variants)
    splits = tuple(map(_split, sk_values))
    widths = tuple(merge_threads)
    modes = tuple(parallel_merges)
    if not modes or any(type(mode) is not bool for mode in modes):
        raise ValueError("parallel_merges must contain booleans")
    if not scans or not splits or not widths or any(v not in UNIFIED_VARIANTS for v in scans):
        raise ValueError("expected nonempty supported variants, sk_values and merge_threads")
    extent = "z.extent" if has_rel_bias else "0u"
    write = "for (uint d = 0; d < 4; ++d) a.attn[r * A + k + d] = y[d];" if write_attn else ""
    parts = "parts" if use_external_parts else "a.cascade_partial"
    scan_arg = ", device float *parts [[buffer(6)]]" if use_external_parts else ""
    merge_arg = ", FP(parts,6)" if use_external_parts else ""
    layout = (dict(stride=128, metadata="splits * 128 + sp * 2", vector="float4", pair="float2")
              if use_external_parts else
              dict(stride=130, metadata="sp * 130 + 128", vector="packed_float4", pair="packed_float2"))
    src = [Template(_SCAN + _MERGE).substitute(extent=extent, write=write, **layout)]
    src.extend(_scan_kernel(v, scan_arg, parts) for v in dict.fromkeys(scans))
    for threads in dict.fromkeys(widths):
        unified_tg_bytes("merge", threads)
        warps = threads // 32
        for sk in dict.fromkeys(splits):
            for parallel in dict.fromkeys(modes):
                suffix = "_parallel" if parallel else ""
                src.append(f"""
kernel void ms_unified_merge_rot128_quant_t{threads}_sk{sk}{suffix}(ATTN{merge_arg}, GRID) {{
    threadgroup uint peaks[{warps}];
    ug_merge<{warps}, {str(parallel).lower()}>(ctl, a, z, proj, {parts}, g.x, tid, {sk}u, peaks);
}}
""")
    return "".join(src)
