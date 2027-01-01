"""Wave 58 projections and per-request state for verified HF CoreIR graphs."""
from __future__ import annotations

import os
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from math import prod
from threading import Event, RLock

import numpy as np

from selkie.core_ir import CoreOp, CoreTrapError, interp, verify_graph
from selkie.frontend import lower_hf_config_to_coreir, parse_hf_config
from selkie.numeric import bf16_fence_np
from selkie.pack import pack_q4_g64
from selkie.serve.engine import BackendChecks, EngineError, LogitsEngine
from selkie.serve.hf_loader import (
    BackendCapability, LoadedHFModel, _FORMATS, adapter_options, capability, load_hf_model,
)
from selkie.weight_bundle import PackedPlanes, decode_bf16, decode_packed
from selkie.weight_stream import aligned_buffer
from . import load_cpu_sme_ext
from .decode_plan import native_steps


def available() -> bool:
    from . import available as cpu_available
    return cpu_available()


def supports_hf_family(family_name: str, quant_format: str = "bf16", *,
                       ple_layer_ids=(), tensor_names=()) -> BackendCapability:
    return capability("cpu_sme", family_name, quant_format, _FORMATS,
                      "Verified CoreIR with Wave 58 panels. Other codecs decode to floating weights.",
                      ple_layer_ids=ple_layer_ids, tensor_names=tensor_names)


def _owner(array):
    while isinstance(array.base, np.ndarray):
        array = array.base
    return array


class _Episode:
    """One batch with a scalar logical position. No state is shared across requests."""

    def __init__(self, engine):
        self.engine = engine
        self.state = {}
        self.slabs = []
        self.scratch = {}
        self.persistent = set()
        self.pos = 0
        self.closed = False

    def __enter__(self):
        with self.engine._lock:
            if self.engine._closed:
                raise EngineError("CPU engine closed")
            self.engine._executor.ext.open_episode()
            self.engine._active.add(self)
        return self

    def empty(self, shape, dtype=np.float32, *, persistent=False):
        slab = aligned_buffer(prod(shape) * np.dtype(dtype).itemsize, 64)
        if persistent:
            self.slabs.append(slab)
            self.persistent.add(id(_owner(slab)))
        else:
            self.scratch[id(_owner(slab))] = slab
        return slab.view(dtype).reshape(shape)

    def track(self, value):
        # Track NumPy primitive results as well as aligned native panels. A
        # view borrows its allocation, including split and transposed results.
        base = _owner(value)
        key = id(base)
        if (key not in self.persistent and key not in self.scratch and base.flags.owndata
                and base.flags.writeable and base.size):
            self.scratch[key] = base.ravel(order="K").view(np.uint8)
        return value

    def release(self, live=()):
        keep = {id(_owner(a)) for a in live if a is not None}
        self._release_except(keep)

    def _release_except(self, keep):
        dead = [self.scratch.pop(key) for key in self.scratch.keys() - keep]
        self.engine.stats["scratch_wipe_bytes"] += sum(map(len, dead))
        self._wipe(dead)

    @contextmanager
    def workspace(self):
        keep = set(self.scratch)
        try:
            yield
        finally:
            self._release_except(keep)

    def copy(self, x, dtype=np.float32):
        result = self.empty(x.shape, dtype)
        np.copyto(result, x, casting="unsafe")
        return result

    def reserve_slot(self, name, shape, dtype):
        old = self.state.get(name)
        if old is None or old.shape != shape or old.dtype != np.dtype(dtype):
            new = self.empty(shape, dtype, persistent=True)
            new.fill(0)
            if old is not None:
                # Capacity grows before wrapping, so committed rows are in order.
                new[:len(old)] = old
            self.state[name] = new
        return self.state[name]

    def reserve(self, slots):
        for slot in slots:
            self.reserve_slot(slot.name, slot.shape, slot.dtype)

    def _wipe(self, slabs):
        if slabs:
            status = self.engine._executor.ext.wipe(tuple(slabs), False)
            self.engine.stats["last_wipe_nz"] = status
            if status:
                raise EngineError("CPU episode wipe verification failed")
            slabs.clear()

    def stage(self, prompts):
        tokens = self.empty((len(prompts), len(prompts[0])), np.int64)
        for i, prompt in enumerate(prompts):
            tokens[i] = prompt
        return tokens

    def forward(self, tokens, cancel, next_ids, destination=None):
        with self.engine._lock:
            if self.closed or cancel.is_set():
                raise _Cancelled
            try:
                logits = self.engine._executor.forward(self, tokens, cancel)
                if cancel.is_set():
                    raise _Cancelled
                np.argmax(logits, axis=1, out=next_ids[:, 0])
                if destination is None:
                    return logits[0].copy()
                result, rows, step = destination
                result[rows, step] = logits
            finally:
                self.release()

    def close(self):
        with self.engine._lock:
            if self.closed:
                return
            self.closed = True
            self.engine._active.discard(self)
            self.state.clear()
            self.release()
            self.engine.stats["last_wipe_bytes"] = sum(map(len, self.slabs))
            self._wipe(self.slabs)
            self.engine.stats["wipe_count"] += 1

    def __exit__(self, *exc):
        self.close()


class _Cancelled(Exception):
    pass


def _float32(x):
    return decode_bf16(x) if x.dtype == np.uint16 else x.astype(np.float32, copy=False)


def _native_projection(graph, node):
    if node.op != CoreOp.IndexedContraction or len(node.inputs) != 2:
        return False
    p = dict(node.params)
    return ("accum_dtype" not in p and "out_dtype" not in p and not node.meta.rounding_fence
            and all(graph.values[i].dtype.startswith(("f", "bf")) for i in node.inputs + node.outputs))


class _CpuCoreIRExecutor:
    """Specialize only the concrete, verified HF serving ABI.

    Only closed subgraphs of verified primitives can bypass the interpreter.
    Ring updates retain the frontend's snapshot semantics across chunk wraps.
    """

    # Region-only callers may use the evaluator without a native runtime.
    use_native_ops = False

    def __init__(self, loaded, ext, workers, stats, limit, quant, dtype, *,
                 calibration=None, choice_policy=None, explicit_workers=None, use_native_ops: bool | None = None):
        self.ext, self.workers, self.stats = ext, workers, stats
        self.use_native_ops = (os.environ.get("SELKIE_CPU_NATIVE_OPS", "1") != "0"
                               if use_native_ops is None else use_native_ops) and ext is not None
        self.calibration, self.choice_policy = calibration, choice_policy
        self.explicit_workers = explicit_workers
        self.dictionaries = {}
        self.config, self.limit = loaded.hf_config, limit
        self.nvfp4_weights = getattr(loaded.lowered, "nvfp4_weights", None)
        rope = self.config.params.get("rope_scaling") or {}
        if (rope.get("rope_type", rope.get("type")) in ("longrope", "su")
                and limit > rope["original_max_position_embeddings"]):
            # Lowering uses ring capacity to choose a basis. Keep the small
            # initial ring but use the episode's long basis from position zero.
            raw = self.config.to_dict()
            raw["rope_scaling"]["short_factor"] = raw["rope_scaling"]["long_factor"]
            self.config = parse_hf_config(raw)
        self.panels, self.packed, self.experts = {}, {}, {}
        graph = loaded.lowered.expand()
        discrete = {graph.values[i].name: graph.values[i].dtype for i in graph.inputs
                    if graph.values[i].dtype in interp._INDEX_DTYPES or graph.values[i].dtype == "bool"}
        projections = {graph.values[node.inputs[1]].name: dict(node.params)["equation"]
                       for node in graph.nodes if _native_projection(graph, node)
                       and dict(node.params).get("equation") in ("...i,oi->...o", "...i,io->...o", "bti,ei->bte")}
        for node in graph.nodes:
            if node.op == CoreOp.IndexedContraction and not _native_projection(graph, node):
                for i in node.inputs:
                    projections.pop(graph.values[i].name, None)
        self.projections = projections
        self.plan = lru_cache(maxsize=16)(self._plan)
        self.expert_panel = lru_cache(maxsize=16)(self._expert_panel)

        def consume(name, w):
            if name in discrete:
                return False
            if (quant == "q4_g64" and loaded.source_format != quant and ".experts." in name
                    and w.ndim == 3 and w.shape[-1] % 64 == 0):
                self.packed[name] = ("q4", *pack_q4_g64(_float32(w), scale_dtype=np.float32))
                return True
            if name not in projections or name in self.packed:
                return False
            if projections[name] == "...i,io->...o":
                w = w.T
            n, k = w.shape
            if loaded.source_format != quant and k % 64 == 0 and name.endswith("_proj.weight"):
                w = _float32(w)
                if quant == "q4_g64":
                    self.packed[name] = ("q4", *pack_q4_g64(w, scale_dtype=np.float32))
                    return True
                if quant == "q8":
                    groups = w.reshape(n, -1, 64)
                    scale = np.max(np.abs(groups), axis=2) / 127
                    scale[scale == 0] = 1.
                    codes = np.rint(groups / scale[..., None]).astype(np.int8).reshape(n, k)
                    self._pack_int8(name, codes, scale)
                    return True
            if k % 4 or n < 4:
                return False
            # Feed BF16 wire bits directly into the panel packer.
            if dtype == "bf16" and w.dtype == np.uint16:
                kind = 0
            else:
                w = _float32(w)
                kind = int(dtype != "bf16" or not np.array_equal(w, bf16_fence_np(w)))
            choice = self._choice(1, n, k, kind)
            if choice and choice.packing == "inline":
                weight = np.array(w, order="C", copy=True)
                weight.flags.writeable = False
                self.panels[name] = kind, weight
                return name != "embed_tokens.weight"
            panel = self._pack(kind, np.ascontiguousarray(w), choice=choice)
            self.panels[name] = kind, panel
            if kind == 0 and self.calibration and self.calibration.get("enable_dictionary"):
                from .cost_model import gated_dictionary
                plan = gated_dictionary(self.ext, panel, n, k, choice, 16)
                if plan is not None:
                    self.dictionaries[id(panel)] = plan
            return name != "embed_tokens.weight"

        # Preserve BF16 expert banks and only expand the rows chosen by TopK.
        self.weights = loaded._bind(None, self._borrow, consume)
        if quant == "q8":
            packed = {name for name, entry in self.packed.items() if entry[0] == "q8"}
            targets = set(projections) | {name for name, w in self.weights.items()
                                          if ".experts." in name and w.ndim == 3}
            stats["q8_packed_projections"] = len(packed)
            stats["q8_float_projections"] = len(targets - packed)
            stats["q8_float_names"] = tuple(sorted(targets - packed))
        for key, value in self.weights.items():
            if key in loaded.lowered.weights.aliases:
                self.weights[key] = self.weights[loaded.lowered.weights.aliases[key]]
                continue
            if key in discrete:
                self.weights[key] = value = interp.cast_with_rounding(value, discrete[key])
            elif value.dtype not in (np.float32, np.float64) and not (value.ndim == 3 and ".experts." in key):
                self.weights[key] = value = _float32(value)
            _owner(value).flags.writeable = False

    def _borrow(self, name, parts, source, scheme, planes):
        part = parts[0]
        if source.expert is not None and scheme.format == "mlx_affine_g64":
            if name not in self.packed:
                rows = slice(*source.rows)
                self.packed[name] = ("q4", planes.codes[:, rows].copy(),
                                     _float32(planes.scales[:, rows]).copy(),
                                     _float32(planes.biases[:, rows]).copy())
            return True
        if part.role == "blocks" and planes.codes.ndim == 3:
            # Keep GPT-OSS in MXFP4. Only selected experts are expanded, and
            # gate/up rows are deinterleaved in compressed storage.
            rows = slice(part.offset, None, part.stride)
            self.experts[name] = (scheme, planes.codes[:, rows].copy(), planes.scales[:, rows].copy())
            return True
        if (len(parts) != 1 or source.expert is not None or part.transpose or name not in self.projections
                or self.projections[name] == "...i,io->...o"):
            return False
        rows = slice(*part.rows) if part.rows else slice(None)
        if scheme.format == "mlx_affine_g64":
            self.packed[name] = ("q4", planes.codes[rows].copy(), _float32(planes.scales[rows]).copy(),
                                 _float32(planes.biases[rows]).copy())
        elif scheme.format == "q8" and scheme.group_size < 131072:
            self._pack_int8(name, planes.codes[rows], _float32(planes.scales[rows]).copy())
        return name in self.packed and name != "embed_tokens.weight"

    def _expert_weight(self, name, idx):
        if name in self.experts:
            scheme, codes, scales = self.experts[name]
            return decode_packed(scheme, PackedPlanes(codes[idx], scales[idx]))
        return _float32(self.weights[name][idx])

    def _expert_panel(self, name, idx):
        return self._pack(1, np.ascontiguousarray(self._expert_weight(name, idx)))

    def _routed(self, ep, name, ids, x, shape):
        # Fuse the gather with its sole contraction, avoiding [B,T,top,N,K]
        # copies. Each visited expert handles all its rows in a single GEMM.
        k, n = x.shape[-1], shape[-1]
        if name in self.packed:
            # Gate/up share one activation across top-k. Down has one per route.
            routes = ids.reshape(-1, ids.shape[-1] if x.ndim == 3 else 1)
            result = ep.empty((*routes.shape, n))
            choice = self._choice(len(routes), n, k, "q4")
            self.ext.moe(0, ep.copy(x.reshape(-1, k)), ep.copy(routes, np.int32),
                         *self.packed[name][1:], None, result, choice.workers if choice else self.workers)
            self.stats["native_moe_calls"] += 1
            self.stats["native_projections"][name] += 1
            self.stats["q4_calls"] += 1
            return result.reshape(shape)
        if x.ndim == 3:
            x = np.broadcast_to(x[:, :, None, :], (*ids.shape, k))
        result = ep.empty(shape)
        for idx in ep.track(np.unique(ids)):
            with ep.workspace():
                rows = ep.track(ids == idx)
                selected = ep.track(x[rows])
                if k % 4 == 0 and n >= 4:
                    panel = self.expert_panel(name, int(idx))
                    result[rows] = self._gemm(ep, 1, ep.copy(selected), panel, n)
                    self.stats["native_projections"][name] += 1
                else:
                    result[rows] = ep.track(selected @ self._expert_weight(name, idx).T)
                    self.stats["fallback_gemm_calls"] += 1
        return result

    def _pack_int8(self, name, codes, scales):
        scales = scales.reshape(len(codes), -1)
        panels = tuple(self._pack(2, np.ascontiguousarray(group))
                       for group in np.split(codes, scales.shape[1], axis=1))
        self.packed[name] = ("q8", panels, scales)

    def _choice(self, m, n, k, kind, dictionary=None):
        if self.calibration is None and self.choice_policy is None:
            return None
        from .cost_model import execution_choice
        precision = kind if isinstance(kind, str) else ("bf16", "fp32", "q8")[kind]
        choice = execution_choice(
            m, n, k, precision, calibration=self.calibration, policy=self.choice_policy, workers=self.explicit_workers,
            default_workers=self.workers, reuse=16, dictionary=dictionary)
        self.stats["last_choice"] = choice
        return choice

    def _pack(self, kind, matrix, episode=None, *, choice=None):
        m, k = matrix.shape
        step = (2, 1, 4)[kind]
        alloc = episode.empty if episode else np.empty
        panel = alloc(((m+31)//32, (k+step-1)//step, 32, step), (np.uint16, np.float32, np.int8)[kind])
        if choice is None and episode is None:
            choice = self._choice(1, m, k, kind)
        if choice:
            self.ext.pack(kind, matrix, panel, False, choice.workers, choice.fast_only)
        else:
            self.ext.pack(kind, matrix, panel, False, self.workers)
        return panel

    def _gemm(self, ep, kind, x, panel, n, *, out=None, packed=None):
        dictionary = self.dictionaries.get(id(panel))
        choice = self._choice(len(x), n, x.shape[1], kind, dictionary)
        if panel.ndim == 2:
            panel = self._pack(kind, panel, ep, choice=choice)
        if out is None:
            out = ep.empty((len(x), n), np.int32 if kind == 2 else np.float32)
        if packed is None:
            packed = self._pack(kind, x, ep, choice=choice)
        elif choice:
            self.ext.pack(kind, x, packed, False, choice.workers, choice.fast_only)
        else:
            self.ext.pack(kind, x, packed, False, self.workers)
        if choice is None:
            self.ext.gemm(kind, packed, panel, out, x.shape[1], self.workers)
        elif choice.packing == "dictionary":
            dictionary.run(packed, out)
        else:
            from .cost_model import run_panels
            run_panels(self.ext, kind, packed, panel, out, x.shape[1], choice)
        self.stats["native_gemm_calls"] += 1
        self.stats[("bf16", "f32", "int8")[kind] + "_gemm_calls"] += 1
        return out

    def _int8(self, ep, x, panels, scales):
        # Four signed base-128 digits preserve FP32 activations without imposing
        # a single lossy W8A8 rounding fence on the CoreIR projection.
        out = ep.empty((len(x), len(scales)), np.float64)
        out.fill(0)
        for group, (part, panel) in enumerate(zip(np.split(x, len(panels), axis=1), panels)):
            with ep.workspace():
                residual = ep.copy(part, np.float64)
                work = ep.empty(part.shape, np.float64)
                digits = ep.empty(part.shape, np.int8)
                packed = ep.empty(((len(x)+31)//32, (part.shape[1]+3)//4, 32, 4), np.int8)
                acc = ep.empty(out.shape, np.int32)
                scaled = ep.empty(out.shape, np.float64)
                step = ep.empty((len(x), 1), np.float64)
                zero = ep.empty(step.shape, np.bool_)
                for _ in range(4):
                    np.abs(residual, out=work)
                    np.max(work, axis=1, keepdims=True, out=step)
                    step /= 127
                    np.equal(step, 0, out=zero)
                    step[zero] = 1.
                    np.divide(residual, step, out=work)
                    np.rint(work, out=work)
                    digits[:] = work
                    self._gemm(ep, 2, digits, panel, len(scales), out=acc, packed=packed)
                    np.multiply(acc, step, out=scaled)
                    scaled *= scales[:, group]
                    out += scaled
                    np.multiply(digits, step, out=work)
                    residual -= work
        self.stats["q8_calls"] += 1
        return out

    def _linear(self, ep, name, x, n):
        x = ep.track(x.reshape(-1, x.shape[-1]))
        if name in self.packed and self.packed[name][0] == "q8":
            return self._int8(ep, x, *self.packed[name][1:])
        x = ep.copy(x)
        if name in self.packed:
            planes = self.packed[name][1:]
            ids = ep.empty((len(x), 1), np.int32)
            ids.fill(0)
            out = ep.empty((len(x), 1, n))
            # Wave 58's affine U4 kernel is routed. A dense matrix is one expert.
            choice = self._choice(len(x), n, x.shape[1], "q4")
            self.ext.moe(0, x, ids, *(a[None] for a in planes), None, out,
                         choice.workers if choice else self.workers)
            self.stats["native_moe_calls"] += 1
            self.stats["q4_calls"] += 1
            return out[:, 0]
        kind, panel = self.panels[name]
        out = self._gemm(ep, kind, x, panel, n)
        if kind == 0:
            # Correct BF16 activation rounding with two progressively smaller
            # residual panels. The weights themselves are exactly BF16.
            for _ in range(2):
                x -= ep.track(bf16_fence_np(x))
                if not x.any():
                    break
                out += self._gemm(ep, kind, x, panel, n)
        return out

    def _plan(self, batch, seq, capacity):
        graph = lower_hf_config_to_coreir(self.config, batch=batch, seq=seq,
                                         ring_cap=capacity, verify=True, nvfp4_weights=self.nvfp4_weights).expand()
        verify_graph(graph, allow_boundary=False)
        routed, fused = {}, set()
        for i, node in enumerate(graph.nodes):
            if _native_projection(graph, node) and dict(node.params).get("equation") in (
                    "bti,btkoi->btko", "btki,btkoi->btko"):
                gather = graph.nodes[i-1]
                if gather.op != CoreOp.RaggedGather or gather.outputs != node.inputs[1:]:
                    raise EngineError("Expected expert gather before routed projection")
                fused.add(i-1)
                base = gather.inputs[0]
                fence = graph.nodes[i-2]
                # GPT-OSS marks decoded MXFP4 with an identity precision
                # fence. Decode selected rows before their first arithmetic.
                if (fence.op == CoreOp.QuantDequant and fence.outputs == (base,)
                        and dict(fence.params)["codec"] == "identity"):
                    base = fence.inputs[0]
                    fused.add(i-2)
                routed[i] = (graph.values[base].name, gather.inputs[1])
        steps, skipped = native_steps(graph, capacity) if self.use_native_ops else ({}, set())
        fused.update(skipped)
        lazy = {step.params[0] for step in steps.values() if step.op in ("attention", "mla_attention")}
        slots = tuple(slot for slot in graph.state_slots if slot.name not in lazy)
        # Keep all inputs live until their fused consumer runs. Skipped
        # intermediates never enter the episode's allocation or retirement sets.
        last = {}
        for i, node in enumerate(graph.nodes):
            if i in fused:
                continue
            inputs = steps[i].inputs if i in steps else node.inputs
            for key in inputs + node.outputs:
                last[key] = i
            if i in routed:
                last[routed[i][1]] = i
        retire = defaultdict(list)
        for key, i in last.items():
            if key not in graph.outputs:
                retire[i].append(key)
        schedule = tuple((i, node, tuple(graph.values[v] for v in node.outputs), steps.get(i))
                         for i, node in enumerate(graph.nodes) if i not in fused)
        return graph, routed, schedule, retire, slots

    def _capacity(self, end):
        return min(self.limit, 1 << max(3, (end - 1).bit_length()))

    def forward(self, ep, tokens, cancel):
        batch, seq = tokens.shape
        end = ep.pos + seq
        if seq < 1 or end > self.limit:
            raise ValueError("Invalid CPU episode length")
        capacity = self._capacity(end)
        graph, routed, schedule, retire, slots = self.plan(batch, seq, capacity)
        ep.reserve(slots)
        self.stats["decode_calls" if ep.pos else "prefill_calls"] += 1
        self.stats["tokens_processed"] += batch * seq
        self.stats["max_batch"] = max(batch, self.stats["max_batch"])
        feed = dict(self.weights, tokens=tokens, logical_pos=ep.track(np.asarray(ep.pos)))
        # Packed matrices are resolved by the projection kernel using the key.
        values = {i: feed.get(graph.values[i].name) for i in graph.inputs}
        for index, (i, node, out, step) in enumerate(schedule):
            if index and index % 64 == 0:
                ep.release(values.values())
            if cancel.is_set():
                raise _Cancelled
            if step is not None:
                result = self._native(ep, step, tuple(values[j] for j in step.inputs), out[0].shape, capacity)
            elif i in routed:
                name, ids = routed[i]
                result = self._routed(ep, name, values[ids], values[node.inputs[0]], out[0].shape)
            else:
                args = tuple(values[j] for j in node.inputs)
                result = self._evaluate(ep, graph, i, node, args, out, cancel)
            if not isinstance(result, tuple):
                result = (result,)
            for t, a in zip(out, result, strict=True):
                a = ep.track(np.asarray(a))
                if a.shape != t.shape:
                    raise EngineError(f"CPU {node.op} produced {a.shape}, expected {t.shape}")
                values[t.id] = a
            for key in retire.get(i, ()):
                values.pop(key, None)
        logits = ep.copy(values[graph.outputs[0]][:, -1, :ep.engine.info.vocab_size])
        if not ep.track(np.isfinite(logits)).all():
            raise EngineError("Nonfinite CPU logits")
        ep.pos = end
        return logits

    @staticmethod
    def _contiguous(ep, x, dtype=None):
        dtype = dtype or x.dtype
        return x if x.flags.c_contiguous and x.flags.aligned and x.dtype == dtype else ep.copy(x, dtype)

    def _native(self, ep, step, args, shape, capacity):
        dtype = args[0].dtype
        if len(args) > 1 and step.op in ("activation", "attention", "mla_attention"):
            dtype = np.result_type(args[0], args[1])
        x = self._contiguous(ep, args[0], dtype)
        y = ep.empty(shape, x.dtype)
        if step.op == "rmsnorm":
            width = shape[-1]
            self.ext.ops_rmsnorm(x.reshape(-1, width), self._contiguous(ep, args[1]),
                                 y.reshape(-1, width), *step.params, workers=self.workers)
        elif step.op == "rope":
            freq, *params = step.params
            self.ext.ops_rope(x, self._contiguous(ep, args[1]), freq, y, *params, workers=self.workers)
        elif step.op == "activation":
            kind, p, q = step.params
            up = self._contiguous(ep, args[1], x.dtype) if len(args) == 2 else None
            self.ext.ops_activation(kind, x, up, y, p, q, workers=self.workers)
            self.stats["native_vector_calls"] += 1
        else:
            self._attention(ep, step, x, args[1:], y, capacity)
        self.stats["native_" + step.op + "_calls"] += 1
        return y

    def _attention(self, ep, step, q, args, y, capacity):
        slot, scale, window, softcap, width = step.params
        mla = step.op == "mla_attention"
        if q.ndim == 6:
            b, t, kv, group, _, _ = q.shape
            q = q.reshape(b, t, kv*group, width)
            args = tuple(self._contiguous(ep, a, q.dtype).reshape(b, t, kv, width) for a in args)
        batch, time, heads, _ = q.shape
        out = y.reshape(batch, time, heads, -1)
        data = self._contiguous(ep, args[0], q.dtype)
        extra = 1 if slot or mla else 2
        aux = self._contiguous(ep, args[extra], q.dtype) if len(args) > extra else None
        ring = None
        if slot:
            ring = ep.reserve_slot(slot, (capacity, batch, *data.shape[2:]), q.dtype)

        def attend(query, new, dest, pos):
            if ring is not None:
                self.ext.ops_kv_commit(ring, new, None, pos, workers=self.workers)
                self.stats["native_kv_commit_calls"] += 1
            k = new if ring is None else None
            if mla:
                self.ext.ops_mla_attention(query, k, dest, width, scale, pos, window, softcap,
                                           ring_kv=ring, uv=aux, workers=self.workers)
            else:
                v = self._contiguous(ep, args[1], q.dtype) if ring is None else None
                self.ext.ops_attention(query, k, v, dest, scale, pos, window, softcap,
                                       sinks=aux, ring_kv=ring, workers=self.workers)

        # Committing a whole wrapping chunk could evict keys still needed by
        # its first queries. Publish one token at a time only in that case.
        if slot and time > 1 and ep.pos + time > capacity:
            for t in range(time):
                with ep.workspace():
                    part = ep.empty((batch, 1, heads, out.shape[-1]), q.dtype)
                    attend(self._contiguous(ep, q[:, t:t+1]), self._contiguous(ep, data[:, t:t+1]),
                           part, ep.pos+t)
                    out[:, t:t+1] = part
        else:
            attend(q, data, out, ep.pos if slot else 0)

    def _region(self, ep, graph, args, cancel):
        """Keep region intermediates in the same wipe domain as the outer graph."""
        values = dict(zip(graph.inputs, args, strict=True))
        for i, node in enumerate(graph.nodes):
            if cancel.is_set():
                raise _Cancelled
            inputs = tuple(values[j] for j in node.inputs)
            outputs = tuple(graph.values[j] for j in node.outputs)
            result = self._evaluate(ep, graph, i, node, inputs, outputs, cancel)
            if not isinstance(result, tuple):
                result = (result,)
            for key, value in zip(node.outputs, result, strict=True):
                values[key] = ep.track(np.asarray(value))
        return tuple(values[key] for key in graph.outputs)

    def _evaluate(self, ep, graph, index, node, args, out, cancel):
        op, p = node.op, dict(node.params)
        x = args[0] if args else None
        axis = p.get("axis", 0)
        shape = out[0].shape if out else ()
        if op == CoreOp.IndexedContraction:
            if "equation" not in p or not _native_projection(graph, node):
                return interp._contraction(args, p, out_dtype=out[0].dtype)
            eq = p["equation"]
            name = graph.values[node.inputs[1]].name
            if eq in ("...i,oi->...o", "...i,io->...o", "bti,ei->bte") and (
                    name in self.panels or name in self.packed):
                self.stats["native_projections"][name] += 1
                return self._linear(ep, name, x, shape[-1]).reshape(shape)
            if name or "btkoi" in eq:
                self.stats["fallback_gemm_calls"] += 1
            return interp._contraction(args, p, out_dtype=out[0].dtype)
        if op == CoreOp.SemiringMap:
            if (self.use_native_ops and p == {"op": "add"} and not node.meta.rounding_fence
                    and len(args) == 2 and shape and x.shape == shape and x.dtype.char in "fd"
                    and args[1].dtype.char in "fd" and args[1].shape in (shape, shape[-1:])
                    and out[0].dtype.startswith("f")):
                dtype = np.result_type(x, args[1])
                result = ep.empty(shape, dtype)
                self.ext.ops_residual_add(self._contiguous(ep, x, dtype),
                                          self._contiguous(ep, args[1], dtype), result, workers=self.workers)
                self.stats["native_residual_add_calls"] += 1
                return result
            result = interp._map(args, p, out_dtype=out[0].dtype)
            return interp._map_output(result, p, out[0].dtype)
        if (self.use_native_ops and op in (CoreOp.Reduce, CoreOp.TopK) and x.ndim and x.dtype.char in "fd"
                and not node.meta.rounding_fence and p.get("axis", -1) in (-1, x.ndim-1)
                and p.get("out_dtype") in (None, "f32", "fp32", "float32", "f64", "fp64", "float64")):
            target = p.get("out_dtype")
            dtype = np.dtype(interp._DTYPE_NAMES.get(target, target)) if target else x.dtype
            if p.get("op") == "softmax" and p.keys() <= {"op", "axis", "safe", "out_dtype"}:
                data = self._contiguous(ep, x, np.promote_types(x.dtype, dtype)).reshape(-1, x.shape[-1])
                result = ep.empty(data.shape, data.dtype)
                self.ext.ops_softmax(data, result, p.get("safe", True), workers=self.workers)
                self.stats["native_softmax_calls"] += 1
                return self._contiguous(ep, result.reshape(shape), dtype)
            if (op == CoreOp.TopK and p.get("largest", True) and not p.get("nan_high")
                    and p.keys() <= {"k", "axis", "largest", "nan_high", "out_dtype"}):
                data = self._contiguous(ep, x, dtype).reshape(-1, x.shape[-1])
                k = shape[-1]
                top = ep.empty((len(data), k), dtype)
                ids = ep.empty(top.shape, np.int64)
                self.ext.ops_topk(data, top, ids, k, workers=self.workers)
                self.stats["native_topk_calls"] += 1
                return (top.reshape(shape), ids.reshape(shape)) if len(out) == 2 else top.reshape(shape)
        if op == CoreOp.Reduce:
            return interp._reduce(node, x, p)
        if op == CoreOp.AssociativeScan:
            return interp._scan(args, p)
        if op == CoreOp.TopK:
            top, ids = interp._topk(x, p, interp.resolve(p["k"], {}, None), ep.track)
            return (top, ids) if len(out) == 2 else top
        if op == CoreOp.StateRead:
            return ep.state[node.effects[0].slot]
        if op == CoreOp.StateWrite:
            np.copyto(ep.state[node.effects[0].slot], x)
            return ()
        if op in (CoreOp.RaggedGather, CoreOp.RaggedScatter):
            def trap(code, lane=0, bad=0):
                raise CoreTrapError(code, index, lane, bad)
            scatter = op == CoreOp.RaggedScatter
            mask = args[2+int(scatter)] if len(args) > 2+int(scatter) else True
            active = np.broadcast_to(mask, args[1].shape)
            if not scatter and len(args) == 2:
                interp._check_indices(args[1], active, x.shape[axis], False, trap)
                return np.take(x, args[1].astype(np.intp, copy=False), axis=axis)
            return interp._ragged(scatter, args, shape, p, active, trap)
        if op == CoreOp.StructuredCond:
            return self._region(ep, node.regions[0 if x.item() else 1], args[1:], cancel)
        if op == CoreOp.StructuredWhile:
            test, body = node.regions
            outer = set(ep.scratch)
            while self._region(ep, test, args, cancel)[0].item():
                args = self._region(ep, body, args, cancel)
                ep._release_except(outer | {id(_owner(a)) for a in args})
            return args
        if op == CoreOp.View:
            return x.transpose(p["perm"]) if "perm" in p else x.reshape(shape)
        if op == CoreOp.Broadcast:
            return np.broadcast_to(x, shape)
        if op == CoreOp.Pad:
            return interp._pad(x, p, tuple, out_dtype=out[0].dtype)
        if op == CoreOp.Concat:
            return np.concatenate(args, axis=axis)
        if op == CoreOp.Split:
            return tuple(np.split(x, np.cumsum([t.shape[axis] for t in out])[:-1], axis=axis))
        if op == CoreOp.Iota:
            def trap(code, lane, bad):
                raise CoreTrapError(code, index, lane, bad)
            return interp._iota(shape, axis, interp.resolve(p.get("start", 0), {}, None),
                                interp.resolve(p.get("step", 1), {}, None),
                                p.get("dtype", out[0].dtype), trap)
        if op == CoreOp.Const:
            return interp._constant(shape, p["value"], p.get("dtype", out[0].dtype))
        if op == CoreOp.Cast:
            return interp.cast_with_rounding(x, out[0].dtype)
        if op == CoreOp.QuantDequant:
            return interp._quant(args, p)
        if op == CoreOp.SelectSample:
            return interp._sample(x, p)
        raise EngineError(f"Unsupported HF operation {op}")


class CpuSmeServeEngine(LogitsEngine):
    def __init__(self, loaded, *, workers, dtype, calibration="auto", choice_policy=None,
                 use_native_ops: bool | None = None, **options):
        super().__init__(model_path=loaded.model_path, backend="cpu_sme", **options)
        if workers is not None and (type(workers) is not int or workers < 1):
            raise ValueError("workers must be a positive integer")
        checks = BackendChecks("cpu_sme", "CPU")
        with checks.require("cannot load Wave 58", "CPU extension", "Check the local C++ toolchain."):
            ext = load_cpu_sme_ext()
        from .cost_model import resolve_calibration
        calibration = resolve_calibration(calibration)
        self.workers = ext.worker_count(0, workers or 0)
        self._active = set()
        self._lock = RLock()
        self._closed = False
        self.stats = defaultdict(int, workers=self.workers, native_projections=defaultdict(int),
                                 wipe_count=0, last_wipe_bytes=0, native_gemm_calls=0)
        self._executor = _CpuCoreIRExecutor(loaded, ext, self.workers, self.stats,
                                           self.info.max_model_len, self.info.quant, dtype,
                                           calibration=calibration, choice_policy=choice_policy,
                                           explicit_workers=workers, use_native_ops=use_native_ops)
        self.use_native_ops = self._executor.use_native_ops

    @property
    def wipe_count(self):
        return self.stats["wipe_count"]

    @property
    def last_wipe_bytes(self):
        return self.stats["last_wipe_bytes"]

    def reset(self):
        with self._lock, ExitStack() as stack:
            for ep in tuple(self._active):
                stack.callback(ep.close)

    def close(self):
        with self._lock:
            if not self._closed:
                self.reset()
                self._closed = True
                self._executor.plan.cache_clear()
                self._executor.expert_panel.cache_clear()
                self._executor.weights.clear()
                self._executor.panels.clear()
                self._executor.packed.clear()
                self._executor.experts.clear()
                self._executor = None

    def _logits(self, prompt_ids, cancel_event):
        cancel = cancel_event or Event()
        try:
            with _Episode(self) as ep:
                with self._lock:
                    if ep.closed or cancel.is_set():
                        return
                    chunk = ep.stage([prompt_ids])
                    del prompt_ids
                    next_ids = ep.empty((1, 1), np.int64, persistent=True)
                while ep.pos < self.info.max_model_len and not cancel.is_set():
                    token = yield ep.forward(chunk, cancel, next_ids)
                    with self._lock:
                        if cancel.is_set() or ep.closed:
                            return
                        if token is not None:
                            next_ids[0, 0] = token
                        del token
                        chunk = next_ids
        except _Cancelled:
            return

    def batch_logits(self, prompts, max_new_tokens=1, cancel_event=None):
        """Greedy [B,V] for one step or [B,steps,V]. Bucket by logical position."""
        cancel = cancel_event or Event()
        if not len(prompts) or max_new_tokens < 1:
            raise ValueError("Expected prompts and a positive step count")
        groups = defaultdict(list)
        for i, prompt in enumerate(prompts):
            if not len(prompt) or len(prompt)+max_new_tokens-1 > self.info.max_model_len:
                raise ValueError("Invalid batch context length")
            groups[len(prompt)].append(i)
        try:
            with self._lock, _Episode(self) as ep:
                result = ep.empty((len(prompts), max_new_tokens, self.info.vocab_size), persistent=True)
                for rows in groups.values():
                    ep.state.clear()
                    ep.pos = 0
                    chunk = ep.stage([prompts[i] for i in rows])
                    next_ids = ep.empty((len(rows), 1), np.int64, persistent=True)
                    for step in range(max_new_tokens):
                        ep.forward(chunk, cancel, next_ids, (result, rows, step))
                        chunk = next_ids
                if not cancel.is_set():
                    return (result[:, 0] if max_new_tokens == 1 else result).copy()
        except _Cancelled:
            return None


def from_hf_bundle(loaded_hf: LoadedHFModel, *, max_model_len=None, served_model_name=None,
                   dtype="auto", workers=None, quant=None, calibration="auto",
                   choice_policy=None, **kwargs) -> CpuSmeServeEngine:
    options = adapter_options(loaded_hf, "cpu_sme", dict(
        max_model_len=max_model_len, served_model_name=served_model_name, quant=quant, **kwargs))
    return CpuSmeServeEngine(loaded_hf, workers=workers, calibration=calibration, choice_policy=choice_policy,
                             dtype=loaded_hf.dtype if dtype == "auto" else dtype, **options)


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096,
                        served_model_name=None, tokenizer=None, workers=None, **kwargs) -> CpuSmeServeEngine:
    return load_hf_model(model_path, backend="cpu_sme", quant=quant, max_model_len=max_model_len,
                         served_model_name=served_model_name, tokenizer=tokenizer, workers=workers,
                         instantiate_engine=True, **kwargs)
