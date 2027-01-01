"""Native shared KV prefixes and graph-stable speculative verification."""
from __future__ import annotations

from contextlib import ExitStack
import ctypes as ct
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import count
import struct

import numpy as np

from selkie.lower import gqa_flash_decode as gqa
from selkie.lower.prefix_tree import PrefixBand, PrefixTreeControlIO, PrefixTreePlan
from . import cascade_v3, emit
from .pure_prefix_kernels import compile_prefix_module
from .pure_serve_engine import Episode, _Z, _ceil, _check, _fast_layout
from .w69b_stream import KV_HELPERS, check_policy

_STREAM_COPY = "prefix_kv_copy_stream_cs"


def streaming_kv_copy_source(bf16, *, cache_policy: str = "default"):
    """Bitwise prefix copy. Launch ceil(n/8) threads for n 16-bit elements."""
    stream = check_policy(cache_policy) != "default"
    copy = ("store_streaming(d+i, load_streaming(s+i));" if stream else "d[i]=s[i];")
    signature = (f"{_STREAM_COPY}(const unsigned short* src, unsigned short* dst, int n)"
                 if stream else "streaming_kv_copy(const unsigned short* src, unsigned short* dst, size_t n)")
    return (f"#define IS_BF16 {int(bf16)}\n" + (KV_HELPERS if stream else "") + r"""
extern "C" __global__ void SIGNATURE {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= n/8 + (n%8 != 0)) return;
    if (((size_t(src) | size_t(dst)) & 15) || i == n/8) {
        for (size_t j = i*8; j < n && j-i*8 < 8; ++j) dst[j] = src[j];
    } else {
        auto s = reinterpret_cast<const uint4*>(src);
        auto d = reinterpret_cast<uint4*>(dst);
        COPY_VECTOR
    }
}
""".replace("SIGNATURE", signature).replace("COPY_VECTOR", copy))


@dataclass(frozen=True, slots=True)
class PrefixHandle:
    arena_id: int
    generation: int
    length: int
    model_epoch: int
    dtype: str
    namespace: str


@dataclass(frozen=True, slots=True)
class PrefixSessionSpec:
    plan: PrefixTreePlan
    handles: tuple[PrefixHandle, ...]
    suffix_capacity: int
    projection_rows: int
    cascade_output_dtype: str | None = None


def _tokens(ids, vocab):
    return tuple(cascade_v3._integer(t, 0, vocab-1) for t in ids)


def _copy(driver, dst, src, size, *, cache_policy="default"):
    # Both callers hold the bound driver's lock during eager materialization.
    # Mutable KV stays coherent even when immutable weights use .cs.nc.
    if check_policy(cache_policy) != "default" and size > 0 and not ((src | dst | size) & 15):
        if _STREAM_COPY not in driver.functions:
            source = streaming_kv_copy_source(driver.bf16, cache_policy="stream_cs")
            driver.functions.update(driver._module(source, (_STREAM_COPY,)))
        # launch() marshals dimensions as signed 32-bit integers.
        while size:
            chunk = min(size, (1 << 32)-16)
            driver.launch(_STREAM_COPY, _ceil(chunk//16, 256), 256, (src, dst), (chunk//2,))
            src, dst, size = src+chunk, dst+chunk, size-chunk
        return
    _check(driver.lib.cuMemcpyDtoDAsync_v2, ct.c_uint64(dst), ct.c_uint64(src), _Z(size), driver.stream)


def _planes(base, stride, layer):
    k = base + 2 * layer * stride
    return k, k + stride


def _append_args(ep, layer, planes):
    b = ep.buf
    name = f"model.layers.{layer}.self_attn."
    return (b["q"], b["k"], b["v"], *planes, b["angles"],
            ep.weights.get(name+"q_norm.weight"), ep.weights.get(name+"k_norm.weight"))


def _prefill(ep, ids, prefix_len, shared, private, *, materialize=False, cache_policy="default"):
    """Process only the new segment. Parent KV, if any, stays read-only."""
    c, w, b, driver = ep.cfg, ep.weights, ep.buf, ep.driver
    t, d, f = len(ids), c.width, c.ffn
    h, kv, dim = c.heads, c.kv_heads, c.head_dim
    op = driver.launch
    x, y = b["x"], b["norm"]
    struct.pack_into(f"<ii{t}i", (ct.c_char*ep.host_size).from_address(ep.host), 0, 0, prefix_len, *ids)
    ep._host_busy = True
    driver.write(b["slot"], ep.host, 8)
    driver.write(b["ids"], ep.host+8, 4*t)
    op("embed_lookup", _ceil(t*d, 256), 256, (w["model.embed_tokens.weight"], b["ids"], x), (t*d, d))
    op("angles", _ceil(t*dim//2, 256), 256, (w["freq"], b["slot"], b["angles"]), (t*dim//2,))

    def norm(name):
        op("rmsnorm", t, 256, (x, w[name+".weight"], y), (d, c.eps))

    offset = prefix_len if materialize else 0
    for i in range(c.layers):
        layer = f"model.layers.{i}."
        attn, mlp = layer+"self_attn.", layer+"mlp."
        norm(layer+"input_layernorm")
        for p, heads in (("q", h), ("k", kv), ("v", kv)):
            ep._linear(attn+p+"_proj", y, b[p], t, heads*dim, d)
        pk, pv = shared[i] if prefix_len else (None, None)
        sk, sv = private[i]
        if offset:
            for dst, src in ((sk, pk), (sv, pv)):
                _copy(driver, dst, src, offset*kv*dim*2, cache_policy=cache_policy)
        op("prefix_qknorm_rope_append", t*(h+kv), 16, _append_args(ep, i, (sk, sv)),
           (h, kv, offset, c.eps))
        start = offset*kv*dim*2
        op("prefix_prefill_causal_attn", t*h, 32,
           (b["q"], pk, pv, sk+start, sv+start, b["context"]), (h, kv, prefix_len))
        ep._linear(attn+"o_proj", b["context"], y, t, d, h*dim, residual=True)
        norm(layer+"post_attention_layernorm")
        for p in ("gate", "up"):
            ep._linear(mlp+p+"_proj", y, b[p], t, f, d)
        op("swiglu", _ceil(t*f, 256), 256, (b["gate"], b["up"]), (t*f,))
        ep._linear(mlp+"down_proj", b["gate"], y, t, d, f, residual=True)
    if materialize:
        driver.sync()
        ep._host_busy = False
        return
    op("rmsnorm", 1, 256, (x+(t-1)*d*2, w["model.norm.weight"], y), (d, c.eps))
    op("gemv", _ceil(ep.vocab, 4), 128, (y, w["lm_head.weight"], None, b["logits"]), (ep.vocab, d))
    driver.read(ep.host, b["logits"], 4*ep.vocab)
    return np.ctypeslib.as_array((ct.c_float*ep.vocab).from_address(ep.host)).copy()


class _PrefixStorage:
    def __init__(self, driver, key, size):
        self.driver, self.key, self.size = driver, key, size
        self.leases = 0
        self.owner = ExitStack()
        self.base = driver.alloc(size, self.owner)
        self._device_wiped = self._device_quarantined = False

    def close(self):
        if self.leases:
            raise RuntimeError("prefix is leased")
        if not self._device_wiped:
            self._device_quarantined = True
            self.driver.wipe(self.base, self.size)
            self._device_wiped, self._device_quarantined = True, False
        self.owner.close()


class PrefixArena:
    """Sealed per-model KV allocations. Generations are never reused, even after eviction."""
    _ids = count(1)

    def __init__(self, driver, cfg, weights, vocab, *, model_epoch=0, adapter_id="",
                 dtype=None, max_prefix_len=None, cache_policy: str = "default"):
        self.cache_policy = check_policy(cache_policy)
        self.driver, self.cfg, self.weights, self.vocab = driver, cfg, weights, vocab
        self.dtype = "bf16" if driver.bf16 else "fp16"
        if dtype is not None and dtype != self.dtype:
            raise ValueError("prefix dtype must match the loaded module")
        if cfg.moe_experts:
            raise ValueError("prefix serving requires a dense decoder")
        self.max_prefix_len = (2**31-1 if max_prefix_len is None
                               else cascade_v3._integer(max_prefix_len, 1))
        self.arena_id = next(self._ids)
        self.model_epoch, self.adapter_id = model_epoch, adapter_id
        self._generations = count(1)
        self._entries = {}
        self._cache = {}
        self._quarantine = []
        self.closed = self._closing = self._device_quarantined = self._device_wiped = False
        self.row_bytes = 2 * cfg.kv_heads * cfg.head_dim

    def _check_open(self):
        if self._closing or self.closed or self._device_quarantined:
            raise RuntimeError("prefix arena closed or quarantined")

    def _key(self, tokens, namespace):
        c = self.cfg
        device = getattr(self.driver, "device", getattr(self.driver, "device_id", 0))
        return (self.model_epoch, tokens, self.adapter_id, c.quant_format, c.group_size,
                c.theta, c.scaling, c.eps, self.dtype, getattr(device, "value", device), namespace)

    def _entry(self, handle):
        self._check_open()
        entry = self._entries.get(handle)
        if (entry is None or entry._device_quarantined
                or entry.key != self._key(entry.key[1], handle.namespace)):
            raise ValueError("stale or foreign prefix handle")
        return entry

    def _dispose(self, resource):
        try:
            resource.close()
        except BaseException:
            self._quarantine.append(resource)
            self._device_quarantined = True
            raise

    def build(self, token_ids, *, namespace: str, parent: PrefixHandle | None = None) -> PrefixHandle:
        with self.driver.lock:
            self._check_open()
            ids = _tokens(token_ids, self.vocab)
            if not ids or not isinstance(namespace, str) or not namespace:
                raise ValueError("non-empty prefix and namespace required")
            prev = ()
            if parent is not None:
                prev = self._entry(parent).key[1]
                if parent.namespace != namespace:
                    raise ValueError("foreign prefix namespace")
            tokens = prev + ids
            if len(tokens) > self.max_prefix_len:
                raise ValueError("prefix exceeds arena capacity")
            key = self._key(tokens, namespace)
            if key in self._cache:
                handle = self._cache[key]
                if self._entry(handle).key[1] != tokens:
                    raise RuntimeError("prefix cache token mismatch")
                return handle

            d, c = self.driver, self.cfg
            d.bind()
            functions, _ = compile_prefix_module(d, c, d.bf16)
            d.functions.update(functions)
            stride = len(tokens) * self.row_bytes
            storage = _PrefixStorage(d, key, 2*c.layers*stride)
            try:
                work = Episode(d, c, self.weights, len(ids), len(ids), self.vocab, prefix_workspace={})
                try:
                    shared = [self.prefix_ptrs(parent, i) for i in range(c.layers)] if prev else ()
                    dst = [_planes(storage.base, stride, i) for i in range(c.layers)]
                    _prefill(work, ids, len(prev), shared, dst, materialize=True,
                             cache_policy=self.cache_policy)
                finally:
                    self._dispose(work)
            except BaseException:
                self._dispose(storage)
                raise
            handle = PrefixHandle(self.arena_id, next(self._generations), len(tokens),
                                  self.model_epoch, self.dtype, namespace)
            self._entries[handle] = storage
            self._cache[key] = handle
            return handle

    def prefix_ptrs(self, handle: PrefixHandle, layer: int) -> tuple[int, int]:
        with self.driver.lock:
            base = self._entry(handle).base
            return _planes(base, handle.length*self.row_bytes,
                           cascade_v3._integer(layer, 0, self.cfg.layers-1))

    def prefix_digest(self, handle):
        with self.driver.lock, ExitStack() as owner:
            storage = self._entry(handle)
            d = self.driver
            d.bind()
            size = min(storage.size, 1 << 20)
            host = d.pinned(size, owner)
            digest = sha256()
            try:
                for offset in range(0, storage.size, size):
                    n = min(size, storage.size-offset)
                    d.read(host, storage.base+offset, n)
                    digest.update((ct.c_char*n).from_address(host))
                return digest.hexdigest()
            finally:
                ct.memset(host, 0, size)

    def acquire(self, handle):
        with self.driver.lock:
            self._entry(handle).leases += 1

    def release(self, handle):
        with self.driver.lock:
            entry = self._entries.get(handle)
            if entry is None or not entry.leases:
                raise ValueError("no such prefix lease")
            entry.leases -= 1

    def evict(self, handle):
        with self.driver.lock:
            entry = self._entry(handle)
            if entry.leases:
                raise RuntimeError("prefix is leased")
            self.driver.bind()
            del self._cache[entry.key], self._entries[handle]
            self._dispose(entry)

    def close(self):
        with self.driver.lock:
            if self.closed:
                return
            self.driver.bind()
            # A failed episode constructor can still hold leases. Retry its
            # private wipe before deciding which sealed allocations may go.
            pending, self._quarantine = self._quarantine, []
            errors = []
            for resource in pending:
                try:
                    self._dispose(resource)
                except BaseException as exc:
                    errors.append(exc)
            for handle, entry in tuple(self._entries.items()):
                if not entry.leases:
                    del self._cache[entry.key], self._entries[handle]
                    try:
                        self._dispose(entry)
                    except BaseException as exc:
                        errors.append(exc)
            self._closing = not self._entries
            if errors:
                raise errors[0]
            self._device_quarantined = False
            if self._entries:
                raise RuntimeError("prefix arena still has leases")
            self._device_wiped = self.closed = True


def _descriptor(plan, driver, dtype, capacity, distinct, **options):
    arch = f"sm{driver.compute_major}{driver.compute_minor}"
    dim = plan.head_dim
    ir = gqa.GQAFlashDecodeIR(plan.batch_size, plan.bucket_m, plan.kv_heads,
                              plan.n_heads//plan.kv_heads, dim, dim, gqa.Disjoint(None, None),
                              gqa.KVCodec(dtype), prefix_plan=plan, q_dtype=dtype,
                              window=plan.window or 0, capacity=plan.prefix+plan.suffix_len+plan.bucket_m)
    direct = plan.pass0_skipped
    schedule = gqa.SplitKVSchedule(plan.splits, ir.recommended_g_cta()[0],
                                   "direct" if direct else "cascade", direct_write=direct,
                                   workspace_bytes=plan.prefix_partial_bytes)
    # Check the original planner binding before specializing storage and output.
    emit.lower_grouped_prefix_decode(ir, schedule, arch=arch)
    if distinct and not plan.bands:
        bands = tuple(PrefixBand(i, i+1, 0, plan.prefix, 0) for i in range(plan.batch_size))
        plan = replace(plan, bands=bands)
    return cascade_v3.lower_prefix_tree_plan_v3(
        replace(plan, suffix_len=capacity), arch=arch, input_dtype=dtype, **options)


class PrefixEpisode(Episode):
    """A fixed projection bucket with dynamic per-stream visibility and positions."""
    def __init__(self, driver, cfg, weights, vocab, arena: PrefixArena, spec: PrefixSessionSpec,
                 *, kernel_profile=None, attn_splits_override=None, cascade_output_dtype=None,
                 exact_pv=None, sanitize_poison=None, p2_variant="auto", awq_mode=None,
                 cache_policy: str = "default"):
        self.cache_policy = check_policy(cache_policy)
        if (arena.driver is not driver or arena.cfg != cfg or arena.weights is not weights
                or arena.vocab != vocab or arena.dtype != ("bf16" if driver.bf16 else "fp16")):
            raise ValueError("prefix arena belongs to another model")
        if not _fast_layout(cfg, "model.layers.0.self_attn.q_proj.weight.pairs" in weights):
            raise ValueError("native prefix decode requires the D=128 fast projection layout")
        plan = spec.plan
        if (plan.n_heads, plan.kv_heads, plan.head_dim) != (cfg.heads, cfg.kv_heads, cfg.head_dim):
            raise ValueError("prefix geometry differs from decoder")
        self.arena, self.spec = arena, spec
        self.B, self.M = plan.batch_size, plan.bucket_m
        self.rows = self.B*self.M
        projection = cascade_v3._integer(spec.projection_rows, self.rows, 64)
        cap = cascade_v3._integer(spec.suffix_capacity, 0, plan.suffix_len)
        self.S = cap+self.M
        handles = tuple(spec.handles)
        if len(handles) not in (1, self.B):
            raise ValueError("expected a shared handle or one handle per stream")
        self.handles = handles*self.B if len(handles) == 1 else handles
        dtype = cascade_output_dtype or spec.cascade_output_dtype or arena.dtype
        if dtype not in (arena.dtype, "fp32"):
            raise ValueError("cascade output must be FP32 or the serving dtype")
        with driver.lock, ExitStack() as leases:
            driver.bind()
            for handle in handles:
                arena.acquire(handle)
                leases.callback(arena.release, handle)
                if handle.namespace != handles[0].namespace or handle.length > plan.prefix:
                    raise ValueError("prefix namespace or length mismatch")
            self.desc = desc = _descriptor(
                plan, driver, arena.dtype, cap, len(set(handles)) > 1, output_dtype=dtype,
                exact_pv=True if exact_pv is None else exact_pv,
                sanitize_poison=True if sanitize_poison is None else sanitize_poison,
                p2_variant=p2_variant)
            self.layout = desc["control_layout"]
            self._functions, self.kernel_attributes = compile_prefix_module(driver, cfg, driver.bf16, desc)
            self._plane_bytes = self.B*self.S*arena.row_bytes
            sizes = dict(prefix_cache=2*cfg.layers*self._plane_bytes,
                         prefix_ctrl=self.layout["total_bytes"],
                         prefix_partial=max(256, desc["partial_bytes"]),
                         prefix_commit_scratch=2*self.M*arena.row_bytes,
                         prefix_commit_idx=4*self.M)
            if dtype == "fp32":
                sizes["prefix_context_fp32"] = self.rows*cfg.heads*cfg.head_dim*4
            if desc["bands"]:
                sizes["prefix_bands"] = 2*cfg.layers*len(desc["bands"])*plan.prefix*arena.row_bytes
            super().__init__(driver, cfg, weights, self.S, max(1, cap), vocab, batch_size=projection,
                             kernel_profile=kernel_profile, attn_splits_override=attn_splits_override,
                             prefix_workspace=sizes, prefix_runtime=self, awq_mode=awq_mode)
            self._leases = leases.pop_all()
            try:
                # Zero padded context and unused history before any variable-length reads.
                driver.wipe(self.base, self.size)
                self._bind_prefix()
            except BaseException:
                arena._dispose(self)
                raise
        self.committed_lengths = [0]*self.B
        self._last_verify = None
        self.captures = self.recaptures = self.replays = 0

    def _bind_prefix(self):
        arena, bands = self.arena, self.desc["bands"]
        self._shared = [[arena.prefix_ptrs(h, i) for i in range(self.cfg.layers)] for h in self.handles]
        if not bands:
            # Pass 1 physically reads P rows even if plen is smaller.
            self.P = self.handles[0].length
            self._prefix = self._shared[0]
            return
        # ABI v3 addresses each radix band as its own full P-stride plane.
        self.P = self.spec.plan.prefix
        stride = self.P*arena.row_bytes
        self._prefix = [_planes(self.buf["prefix_bands"], len(bands)*stride, i)
                        for i in range(self.cfg.layers)]
        for plane, (first, stop, lo, hi, _) in enumerate(bands):
            source = max(range(first, stop), key=lambda b: self.handles[b].length)
            tokens = arena._entry(self.handles[source]).key[1]
            for h in self.handles[first:stop]:
                # Even a later band's KV depends on all preceding tokens.
                if arena._entry(h).key[1][:hi] != tokens[:min(hi, h.length)]:
                    raise ValueError("different tokens in shared prefix band")
            size = (min(hi, len(tokens))-lo)*arena.row_bytes
            if size > 0:
                start = lo*arena.row_bytes
                for pair, src in zip(self._prefix, self._shared[source]):
                    for dst, ptr in zip(pair, src):
                        _copy(self.driver, dst+plane*stride+start, ptr+start, size,
                              cache_policy=self.cache_policy)
        self.driver.sync()

    def _private(self, layer, stream=0, offset=0):
        start = self.buf["prefix_cache"] + (stream*self.S+offset)*self.arena.row_bytes
        return _planes(start, self._plane_bytes, layer)

    def _ready(self):
        if self.closed or self._closing or self._host_busy:
            raise RuntimeError("prefix episode closed or awaiting cleanup")
        for handle in dict.fromkeys(self.handles):
            self.arena._entry(handle)
        self.driver.bind()
        # Different output specializations export the same CUDA entry names.
        self.driver.functions.update(self._functions)

    def forward(self, *args, **kwargs):
        raise TypeError("use prefill_suffix, step or verify for prefix episodes")

    def prefill_suffix(self, prompts, *, eager: bool = False) -> np.ndarray:
        """Variable-length prefill is always eager and never changes the decode graph."""
        with self.driver.lock:
            self._ready()
            prompts = tuple(_tokens(p, self.vocab) for p in prompts)
            if len(prompts) != self.B or any(len(p) > self.spec.suffix_capacity for p in prompts):
                raise ValueError("invalid suffix prompt count or length")
            result = np.zeros((self.B, self.vocab), dtype=np.float32)
            needs_wipe = self._last_verify is not None or any(self.committed_lengths)
            self._host_busy = True
            self._last_verify = None
            self.committed_lengths = [0]*self.B
            if needs_wipe:
                self.driver.wipe(self.buf["prefix_cache"], 2*self.cfg.layers*self._plane_bytes)
            for b, ids in enumerate(prompts):
                if ids:
                    private = [self._private(i, b) for i in range(self.cfg.layers)]
                    result[b] = _prefill(self, ids, self.handles[b].length, self._shared[b], private)
            self.committed_lengths = list(map(len, prompts))
            self._host_busy = False
            return result

    def record_layer(self, episode, layer_idx, batch):
        d, b, c = self.driver, self.buf, self.cfg
        sk, sv = self._private(layer_idx)
        plen, slen, live, tree, pos = (b["prefix_ctrl"] + self.layout[key]
                                      for key in ("plen", "slen", "active_m", "tree_mask", "positions"))
        d.launch("prefix_qknorm_rope_private_append", self.rows*(c.heads+c.kv_heads), 16,
                 (*_append_args(episode, layer_idx, (sk, sv)), slen, live),
                 (c.heads, c.kv_heads, self.B, self.M, self.S, c.eps))
        out = b.get("prefix_context_fp32", b["context"])
        args = (b["q"], *self._prefix[layer_idx], sk, sv, plen, slen, live, tree, pos,
                b["prefix_partial"], out)
        dims = (self.B, self.M, self.P, self.S, self.desc["canon_lo"])
        for kernel in self.desc["kernels"]:
            d.launch_grid(kernel["name"], kernel["grid"], kernel["block"], args, dims,
                          kernel["dynamic_smem_bytes"])
        if "prefix_context_fp32" in b:
            count = self.rows*c.heads*c.head_dim
            d.launch("prefix_fp32_to_out", _ceil(count, 256), 256, (out, b["context"]), (count,))

    def _record(self):
        self._decode(self.batch_size)

    def _stage_and_run(self, tokens, controls, positions, *, eager: bool, is_verify: bool):
        d, b, batch = self.driver, self.buf, self.batch_size
        self._ready()
        if isinstance(controls, dict):
            try:
                controls = PrefixTreeControlIO(
                    controls.get("bucket_m", self.M),
                    *(cascade_v3._vector(controls[k], self.B) for k in ("plen", "slen_committed", "active_m")),
                    cascade_v3._matrix(controls["tree_mask"], self.B, self.M, 0, 2**64-1))
            except KeyError as error:
                raise ValueError("missing prefix controls") from error
        if (not isinstance(controls, PrefixTreeControlIO) or controls.bucket_m != self.M
                or controls.batch_size != self.B):
            raise ValueError("invalid prefix controls")
        committed, active = controls.slen_committed, controls.active_m
        for i, n in enumerate(active):
            if (controls.plen[i] > self.handles[i].length or committed[i] > self.spec.suffix_capacity
                    or committed[i]+n > self.S):
                raise ValueError("prefix or suffix length exceeds allocation")
        ids = np.asarray(tokens, dtype=object)
        if ids.shape != (self.B, self.M) and not (self.M == 1 and ids.shape == (self.B,)):
            raise ValueError("expected [B,M] tokens")
        ids = _tokens(ids.flat, self.vocab)
        pos = cascade_v3._matrix(positions, self.B, self.M, 0, 2**31-1)
        packed = cascade_v3.pack_v3_controls(self.M, controls.plen, committed, active, pos, controls.tree_mask)
        slots = (ct.c_int32*(2*batch)).from_address(self.host)
        ct.memset(self.host, 0, 8*batch)
        for r, token in enumerate(ids):
            if r % self.M < active[r//self.M]:
                slots[2*r], slots[2*r+1] = token, pos[r]
        ctrl = self.host+8*batch
        ct.memmove(ctrl, packed, len(packed))
        self._host_busy = True
        d.write(b["slot"], self.host, 8*batch)
        d.write(b["prefix_ctrl"], ctrl, len(packed))
        if eager:
            self._record()
        else:
            if self.graph is None:
                if batch > 1 and d.blas:
                    self._record()
                    d.sync()
                self.graph = d.capture(self._record, self.owner)
                self.captures += 1
            d.replay(self.graph)
            self.replays += 1
        return committed, active, controls.tree_mask if is_verify else None

    def _read_rows(self, greedy):
        if greedy:
            self.driver.read(self.host, self.buf["token"], self.rows*4)
            data = np.ctypeslib.as_array((ct.c_int32*self.rows).from_address(self.host))
            result = data.reshape(self.B, self.M).copy()
        else:
            count = self.rows*self.vocab_pad
            self.driver.read(self.host, self.buf["logits"], count*4)
            data = np.ctypeslib.as_array((ct.c_float*count).from_address(self.host))
            result = data.reshape(self.B, self.M, self.vocab_pad)[:, :, :self.vocab].copy()
        self._host_busy = False
        return result

    def step(self, tokens, *, controls, positions, eager: bool = False, greedy: bool = True) -> np.ndarray:
        with self.driver.lock:
            committed, active, _ = self._stage_and_run(tokens, controls, positions, eager=eager, is_verify=False)
            rows = self._read_rows(greedy)
            self.committed_lengths = [n+m for n, m in zip(committed, active)]
            self._last_verify = None
            return rows[np.arange(self.B), np.maximum(0, np.asarray(active)-1)]

    def verify(self, tokens, *, controls, positions, eager: bool = False) -> np.ndarray:
        with self.driver.lock:
            pending = self._stage_and_run(tokens, controls, positions, eager=eager, is_verify=True)
            rows = self._read_rows(False)
            self._last_verify = pending
            return rows

    def commit(self, paths: tuple[tuple[int, ...], ...]) -> None:
        with self.driver.lock:
            self._ready()
            if self._last_verify is None:
                raise RuntimeError("commit requires a pending verification")
            committed, active, masks = self._last_verify
            if not isinstance(paths, tuple) or len(paths) != self.B:
                raise ValueError("one accepted path per stream required")
            for b, path in enumerate(paths):
                if not isinstance(path, tuple):
                    raise ValueError("expected tuple of candidate indices")
                ancestors = 0
                for j in path:
                    j = cascade_v3._integer(j, 0, active[b]-1)
                    if masks[b*self.M+j] & ((1 << j)-1) != ancestors:
                        raise ValueError("path must follow a contiguous chain from a root")
                    ancestors |= 1 << j
            d = self.driver
            scratch, idx = self.buf["prefix_commit_scratch"], self.buf["prefix_commit_idx"]
            width = self.arena.row_bytes//2
            self._host_busy = True
            for b, path in enumerate(paths):
                count = len(path)*width
                rejected = (active[b]-len(path))*width
                if path:
                    # Disjoint host slices stay live until the stream finishes.
                    host = self.host+4*b*self.M
                    (ct.c_int32*len(path)).from_address(host)[:] = path
                    d.write(idx, host, len(path)*4)
                for i in range(self.cfg.layers):
                    sk, sv = self._private(i, b, committed[b])
                    if count:
                        d.launch("prefix_commit_gather", _ceil(count, 256), 256,
                                 (sk, sv, idx, scratch), (width, count))
                        d.launch("prefix_commit_scatter", _ceil(count, 256), 256,
                                 (sk, sv, scratch), (count,))
                    if rejected:
                        d.launch("prefix_wipe_range", _ceil(rejected, 256), 256,
                                 (sk+2*count, sv+2*count), (rejected,))
            d.wipe(scratch, 2*self.M*self.arena.row_bytes)
            d.wipe(idx, self.M*4)
            d.sync()
            self._host_busy = False
            self.committed_lengths = [n+len(path) for n, path in zip(committed, paths)]
            self._last_verify = None

    def close(self):
        with self.driver.lock:
            try:
                super().close()
            finally:
                if self.closed:
                    self._leases.close()

    def prefix_telemetry(self) -> dict:
        return dict(captures=self.captures, recaptures=self.recaptures, replays=self.replays,
                    kernel_attributes=self.kernel_attributes,
                    **{k: self.desc[k] for k in ("source_key", "p2_variant", "output_dtype",
                                                 "partial_bytes", "partial_stride")})
