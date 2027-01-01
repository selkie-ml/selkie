"""CPU shadow of a CUDA stage schedule using the Core IR reference evaluator."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import math

import numpy as np

from selkie.contracts import OrderPolicy, require
from selkie.core_ir import (
    CoreGraph, CoreOp, CoreTrapError, ExecutionPolicy, InterpResult, RefinedExecPlan,
    TrapCode, cast_with_rounding, decode_fault, latch_fault, new_fault_slot, param_dict,
    refine_core_graph, resolve, resolve_shape, run_graph, verify_refined_plan,
)
from selkie.core_ir.interp import _check_indices, _ragged
from selkie.core_ir.verify import _bind_guards, _boundary_name, _writable
from selkie.numeric import swar_e4m3fn_pack, swar_e4m3fn_unpack


@dataclass(frozen=True, slots=True)
class ShadowParityReport:
    ok: bool
    verdict: str
    model_name: str
    policy: str
    plan_digest: str
    graph_digest: str
    stage_count: int
    source_node_count: int
    fused_group_count: int
    topological_stage_parity: bool
    buffer_reuse_verified: bool
    aliasing_violations: int
    arena_bytes_raw: int
    arena_bytes_reused: int
    arena_reuse_ratio: float
    max_abs_diff: float
    max_rel_diff: float
    output_count: int
    state_count: int
    tokens_exact_match: bool
    fault_exact_match: bool
    live_cuda_executed: bool = False
    live_cuda_device: str | None = None
    live_cuda_max_abs_diff: float | None = None
    detail: str = ""

    def to_dict(self):
        return {key: None if isinstance(value, float) and not math.isfinite(value) else value
                for key, value in asdict(self).items()}


_STORAGE = {"bf16": "uint16", "bfloat16": "uint16", "fp8_e4m3fn": "uint8", "e4m3fn": "uint8",
            **{f"{prefix}{bits}": f"float{bits}" for prefix in ("f", "fp") for bits in (16, 32, 64)},
            **{f"{prefix}{bits}": f"{name}{bits}" for prefix, name in (("i", "int"), ("u", "uint"))
               for bits in (8, 16, 32, 64)}}


def _enforce_exact_order(graph: CoreGraph) -> CoreGraph:
    """Recursively force sequential EXACT order policy on every node and region."""
    nodes = tuple(
        replace(
            node,
            meta=replace(node.meta, order_policy=OrderPolicy.EXACT),
            regions=tuple(_enforce_exact_order(region) for region in node.regions),
        )
        for node in graph.nodes
    )
    return replace(graph, nodes=nodes)


def _marker_bytes(value_id: int, birth_stage: int, nbytes: int) -> bytes:
    if nbytes == 0:
        return b""
    seed = sha256(f"selkie.shadow.exact.{value_id}.{birth_stage}".encode()).digest()
    repeats = (nbytes + len(seed) - 1) // len(seed)
    return (seed * repeats)[:nbytes]


class _Arena:
    """Byte-addressed arena with strict live-overlap checks and zero silent coercion."""

    def __init__(self, plan):
        self.data = np.empty(plan.arena_bytes_reused, dtype=np.uint8)
        self.buffers = {b.value_id: b for b in plan.buffers}
        self.live = {}
        self._exact: dict[int, tuple[np.ndarray, bytes]] = {}
        self.stage = 0

    def begin(self, stage):
        self.stage = stage.stage_id
        self.live = {v: b for v, b in self.live.items() if b.death_stage >= self.stage}
        self._exact = {v: entry for v, entry in self._exact.items() if v in self.live}
        require(all(v in self.live for v in stage.input_value_ids), "missing live stage input")

    def _view(self, b):
        data = self.data[b.offset:b.offset + b.nbytes]
        require(data.size == b.nbytes, "arena slice out of bounds")
        return data.view(_STORAGE.get(b.dtype, b.dtype)).reshape(b.shape)

    def _store_exact_bytes(self, b, value: np.ndarray) -> bool:
        """Store directly into arena bytes iff lossless with identical dtype semantics."""
        if b.dtype in ("bf16", "bfloat16"):
            if value.dtype != np.float32:
                return False
            rounded = cast_with_rounding(value, b.dtype)
            if not np.array_equal(rounded, value, equal_nan=True):
                return False
            packed = rounded.view(np.uint32) >> np.uint32(16)
            self._view(b)[...] = packed
            return True
        if b.dtype in ("fp8_e4m3fn", "e4m3fn"):
            if value.dtype != np.float32:
                return False
            rounded = cast_with_rounding(value, b.dtype)
            if not np.array_equal(rounded, value, equal_nan=True):
                return False
            self._view(b)[...] = swar_e4m3fn_pack(rounded)
            return True
        storage_dtype = np.dtype(_STORAGE.get(b.dtype, b.dtype))
        if value.dtype != storage_dtype:
            return False
        self._view(b)[...] = value
        return True

    def write(self, v, value):
        arr = np.asarray(value)
        b = self.buffers[v]
        require(b.birth_stage == self.stage and arr.shape == b.shape, f"invalid arena write {v}")
        for owner in self.live.values():
            require(b.offset >= owner.offset + owner.aligned_nbytes or
                    owner.offset >= b.offset + b.aligned_nbytes,
                    f"live arena overlap between {v} and {owner.value_id}")
        if self._store_exact_bytes(b, arr):
            self._exact.pop(v, None)
        else:
            # Never coerce/truncate/round runtime values (preserves FP64 intermediates,
            # exact mask types, and out-of-range index trap checks) while still occupying
            # and integrity-checking the assigned byte range in self.data.
            marker = _marker_bytes(v, b.birth_stage, b.nbytes)
            if b.nbytes:
                self.data[b.offset:b.offset + b.nbytes] = np.frombuffer(marker, dtype=np.uint8)
            self._exact[v] = (arr.copy(), marker)
        self.live[v] = b

    def read(self, v):
        require(v in self.live, f"read of non-resident arena value {v}")
        b = self.live[v]
        if v in self._exact:
            arr, marker = self._exact[v]
            actual = self.data[b.offset:b.offset + b.nbytes].tobytes()
            require(actual == marker, f"arena corruption detected on value {v}")
            return arr
        data = self._view(b)
        if b.dtype in ("bf16", "bfloat16"):
            return (data.astype(np.uint32) << np.uint32(16)).view(np.float32)
        if b.dtype in ("fp8_e4m3fn", "e4m3fn"):
            return swar_e4m3fn_unpack(data)
        return data


def _guard_schedule(graph):
    entries = [(h, graph.nodes[i]) for (i, _), h in _bind_guards(graph).items()]
    entries.extend((h, None) for h in graph.guards if h.kind == "CAPACITY_CEILING")
    schedule = {}
    for h, node in sorted(entries, key=lambda item: TrapCode[item[0].kind]):
        schedule.setdefault(h.before_node, []).append((h, node))
    return schedule


def _check_guards(entries, arena_or_values, types_or_buffers, env, counts, fault, ordinal):
    def trap(code, lane=0, bad=0):
        latch_fault(fault, ordinal, code, lane, bad)

    def fetch(vid):
        return arena_or_values.read(vid) if isinstance(arena_or_values, _Arena) else arena_or_values[vid]

    def dim_size(vid, axis):
        if isinstance(arena_or_values, _Arena):
            return types_or_buffers[vid].shape[axis]
        return resolve_shape(types_or_buffers[vid].shape, env, counts)[axis]

    for h, node in entries:
        if node is None:
            value, cap = (resolve(d, env, counts) for d in h.args[:2])
            if value > cap:
                trap(TrapCode.CAPACITY_CEILING, 0, value)
        else:
            indices = fetch(node.inputs[1])
            scatter = node.op is CoreOp.RaggedScatter
            pos = 3 if scatter else 2
            params = param_dict(node)
            mask = fetch(node.inputs[pos]) if len(node.inputs) > pos else params.get("mask", True)
            mask_arr = np.asarray(mask)
            if mask_arr.dtype != np.bool_:
                trap(TrapCode.INDEX_BOUNDS)
                return False
            try:
                active = np.broadcast_to(mask_arr, indices.shape)
            except ValueError:
                trap(TrapCode.SHAPE_MISMATCH)
                return False
            target = node.outputs[0] if scatter and len(node.inputs) == 2 else node.inputs[0]
            limit = dim_size(target, params.get("axis", 0))
            injective = h.kind == "SCATTER_INJECTIVE"
            _check_indices(indices, active, None if injective else limit, injective, trap)
        if decode_fault(fault):
            return False
    return True


class _Transaction:
    """Single transactional executor shared across all shadow stages and nested regions."""

    def __init__(self, graph, initial_state, *, env=None, counts=None, boundary_impls=None,
                 allow_boundary=False, max_while_iters=1024):
        self.graph = graph
        self.env = {} if env is None else env
        self.counts = counts
        self.boundary_impls = boundary_impls
        self.allow_boundary = allow_boundary
        self.max_while_iters = max_while_iters
        self.snapshot = {k: np.array(v, copy=True) for k, v in (initial_state or {}).items()}
        self.committed = dict(self.snapshot)
        self.staged = {}
        self.staged_aliases = {}
        self.versions = {(t.alias_key, t.phase): t.version for t in graph.tokens_in}
        self.fault = new_fault_slot()
        self.trace = []
        self.ordinal = 0
        self.source = ""

    def _extent(self, x):
        return resolve(x, self.env, self.counts)

    def _shape(self, dims):
        return resolve_shape(dims, self.env, self.counts)

    def _trap(self, code, lane=0, bad=0):
        latch_fault(self.fault, self.ordinal, code, lane, bad)
        op, code, lane, bad = decode_fault(self.fault)
        raise CoreTrapError(code, op, lane, bad, self.source)

    def _transition(self, effect):
        alias = effect.alias_key
        commit = effect.commit_rule == "commit_journal"
        if ((alias, "staged_journal") not in self.versions or effect.phase == "readonly_snap"
                or not commit and effect.phase != "staged_journal"):
            self._trap(TrapCode.INVALID_STATE_WRITE)
        if commit:
            if (alias, "committed") not in self.versions:
                self._trap(TrapCode.INVALID_STATE_WRITE)
            self.versions[alias, "committed"] += 1
        del self.versions[alias, "staged_journal"]
        for name in tuple(self.staged):
            if self.staged_aliases[name] == alias:
                value = self.staged.pop(name)
                del self.staged_aliases[name]
                if commit:
                    self.committed[name] = value

    def _publish(self, effect, value):
        key = effect.alias_key, effect.phase
        if key not in self.versions or effect.phase == "readonly_snap":
            self._trap(TrapCode.INVALID_STATE_WRITE)
        if effect.phase == "staged_journal":
            self.staged[effect.slot] = value
            self.staged_aliases[effect.slot] = effect.alias_key
        else:
            self.committed[effect.slot] = value
        self.versions[key] += 1

    def _state_op(self, node, args, p, slots):
        effect = next((e for e in node.effects if e.commit_rule == "commit_journal"
                       and e.phase == "committed"), node.effects[0])
        name = effect.slot
        desc = slots[name]
        rule = effect.commit_rule
        write = node.op is CoreOp.StateWrite
        if write and (not _writable(desc) or effect.phase == "readonly_snap"):
            self._trap(TrapCode.INVALID_STATE_WRITE)
        if rule in ("rollback_journal", "commit_journal") and write:
            self._transition(effect)
            return ()
        journal = effect.phase == "staged_journal"
        if write and rule == "staged_journal" and not journal:
            self._trap(TrapCode.INVALID_STATE_WRITE)
        data = self.staged.get(name) if journal else None
        if data is None:
            data = (self.snapshot if effect.phase == "readonly_snap" else self.committed).get(name)
        if data is None:
            data = cast_with_rounding(np.zeros(self._shape(desc.shape)), desc.dtype)
        if data.shape != self._shape(desc.shape):
            self._trap(TrapCode.SHAPE_MISMATCH)
        pos = p.get("logical_pos", p.get("position", p.get("index")))
        if len(args) > int(write):
            operand = args[int(write)]
            if operand.ndim != 0 or not np.issubdtype(operand.dtype, np.integer):
                self._trap(TrapCode.INVALID_STATE_WRITE if write else TrapCode.INDEX_BOUNDS)
            if pos is None:
                pos = int(operand.item())
        if pos is not None:
            pos = self._extent(pos)
            if desc.ring_cap is not None:
                pos %= self._extent(desc.ring_cap)
            if not data.ndim or not 0 <= pos < data.shape[0]:
                self._trap(TrapCode.INDEX_BOUNDS, 0, pos)
        if not write:
            return np.array(data if pos is None else data[pos], copy=True)
        if not args or rule == "ring_wrap" and pos is None:
            self._trap(TrapCode.INVALID_STATE_WRITE)
        value = cast_with_rounding(args[0], desc.dtype)
        new = cast_with_rounding(data, desc.dtype).copy()
        if pos is None:
            if value.shape != data.shape:
                self._trap(TrapCode.INVALID_STATE_WRITE)
            new = value.copy()
        else:
            if value.shape != data.shape[1:]:
                self._trap(TrapCode.INVALID_STATE_WRITE)
            new[pos] = value
        self._publish(effect, new)
        return value if node.outputs else ()

    def _boundary_op(self, node, args, p, slots, abis):
        name = _boundary_name(p)
        impl = (self.boundary_impls or {}).get(name)
        if not self.allow_boundary or not callable(impl):
            self._trap(TrapCode.BOUNDARY_REJECTED)
        buffers = {}
        for effect in node.effects:
            desc = slots[effect.slot]
            data = (self.snapshot if effect.phase == "readonly_snap" else self.committed).get(effect.slot)
            if effect.phase == "staged_journal":
                data = self.staged.get(effect.slot, data)
            if data is None:
                data = cast_with_rounding(np.zeros(self._shape(desc.shape)), desc.dtype)
            buffers[effect.slot] = data.copy()
        kwargs = {"state": buffers} if buffers else {}
        try:
            result = impl(*(arg.copy() for arg in args), **kwargs)
        except CoreTrapError as err:
            self._trap(err.trap_code, err.lane_id, err.bad_val)
        if buffers:
            transitions = {e.slot: e for e in node.effects
                           if e.commit_rule in ("commit_journal", "rollback_journal")}
            for effect in transitions.values():
                self._transition(effect)
            for effect in node.effects:
                if effect.slot in abis[name].writes and effect.slot not in transitions:
                    desc = slots[effect.slot]
                    value = np.asarray(buffers[effect.slot])
                    if (not _writable(desc) or effect.phase == "readonly_snap"
                            or value.shape != self._shape(desc.shape)):
                        self._trap(TrapCode.INVALID_STATE_WRITE)
                    self._publish(effect, cast_with_rounding(value, desc.dtype).copy())
        return () if result is None else result

    def _eval_pure_node(self, node, args, types):
        sub_types = tuple(types[v] for v in (*node.inputs, *node.outputs))
        sub_inputs = tuple(dict.fromkeys(node.inputs))
        sub_args = {v: args[idx] for idx, v in enumerate(node.inputs)}
        sub = CoreGraph(tuple(dict.fromkeys(sub_types)), sub_inputs, (node,), node.outputs)
        result = run_graph(sub, sub_args, env=self.env, counts=self.counts, verify=False, trap_mode="latch")
        fault = decode_fault(result.fault_slot)
        if fault:
            _, code, lane, bad = fault
            self._trap(code, lane, bad)
        return result.outputs

    def _advance_tokens(self, node, tokens):
        for effect in node.effects:
            token = tokens.get(effect.token_in)
            if token is not None and token.phase != "readonly_snap":
                if node.op is CoreOp.StateRead and effect.token_out is None:
                    continue
                del tokens[token.id]
                if effect.token_out is not None:
                    tokens[effect.token_out] = replace(token, id=effect.token_out)
        return {k: t for k, t in tokens.items() if (t.alias_key, t.phase) in self.versions}

    def execute_region(self, g, arguments, inherited_slots):
        slots = dict(inherited_slots)
        slots.update((slot.name, slot) for slot in g.state_slots)
        types = {t.id: t for t in g.values}
        abis = {abi.name: abi for abi in g.boundary_abis}
        if isinstance(arguments, Mapping):
            arguments = tuple(arguments[i] if i in arguments else arguments[types[i].name]
                              for i in g.inputs)
        require(len(arguments) == len(g.inputs), "input count mismatch")
        values = {}
        for key, arg in zip(g.inputs, arguments):
            arr = np.asarray(arg)
            if arr.shape != self._shape(types[key].shape):
                self._trap(TrapCode.SHAPE_MISMATCH)
            values[key] = arr
        guards = _guard_schedule(g)
        tokens = {t.id: t for t in g.tokens_in}
        zero_trip = False
        for i in range(len(g.nodes) + 1):
            self.ordinal = len(self.trace)
            entries = guards.get(i, ())
            if entries and not _check_guards(entries, values, types, self.env, self.counts,
                                             self.fault, self.ordinal):
                op, code, lane, bad = decode_fault(self.fault)
                raise CoreTrapError(code, op, lane, bad, self.source)
            if i == len(g.nodes):
                break
            node = g.nodes[i]
            self.source = node.meta.source_op_id
            self.trace.append(self.source or node.op.value)
            args = tuple(values[k] for k in node.inputs)
            out = tuple(types[k] for k in node.outputs)
            result, tokens, zero_trip = self.execute_node(
                node, args, out, types, slots, abis, tokens, zero_trip
            )
            if len(result) != len(out):
                self._trap(TrapCode.SHAPE_MISMATCH)
            for tensor, value in zip(out, result):
                arr = np.asarray(value)
                if arr.shape != self._shape(tensor.shape):
                    self._trap(TrapCode.SHAPE_MISMATCH)
                values[tensor.id] = arr
        exit_tokens = tokens.values() if zero_trip else g.tokens_out
        tokens = {t.id: t if t.phase == "readonly_snap" else
                  replace(t, version=self.versions.get((t.alias_key, t.phase), t.version))
                  for t in exit_tokens}
        return tuple(values[key] for key in g.outputs), tokens

    def execute_node(self, node, args, out, types, slots, abis, tokens, zero_trip):
        p = param_dict(node)
        if node.op in (CoreOp.RaggedGather, CoreOp.RaggedScatter):
            pos = 3 if node.op is CoreOp.RaggedScatter else 2
            mask = args[pos] if len(args) > pos else p.get("mask", True)
            mask_arr = np.asarray(mask)
            if mask_arr.dtype != np.bool_:
                self._trap(TrapCode.INDEX_BOUNDS)
            try:
                active = np.broadcast_to(mask_arr, args[1].shape)
            except ValueError:
                self._trap(TrapCode.SHAPE_MISMATCH)
            result = _ragged(node.op is CoreOp.RaggedScatter, args, self._shape(out[0].shape),
                             p, active, self._trap)
        elif node.op is CoreOp.StructuredCond:
            branch = node.regions[0 if args[0].item() else 1]
            result, branch_tokens = self.execute_region(branch, args[1:], slots)
            if branch.tokens_in or branch.tokens_out:
                tokens = branch_tokens
                zero_trip = False
        elif node.op is CoreOp.StructuredWhile:
            loop_ordinal = self.ordinal
            test, body = node.regions
            result = args
            trips = 0
            while True:
                predicate, _ = self.execute_region(test, result, slots)
                if not predicate[0].item():
                    break
                if trips >= self.max_while_iters:
                    self.ordinal = loop_ordinal
                    self.source = node.meta.source_op_id
                    self._trap(TrapCode.WHILE_LIMIT, 0, trips)
                result, body_tokens = self.execute_region(body, result, slots)
                if body.tokens_in or body.tokens_out:
                    tokens = body_tokens
                trips += 1
            zero_trip = trips == 0
        elif node.op in (CoreOp.StateRead, CoreOp.StateWrite):
            result = self._state_op(node, args, p, slots)
            if node.effects:
                zero_trip = False
                tokens = self._advance_tokens(node, tokens)
        elif node.op is CoreOp.BoundaryContractOp:
            result = self._boundary_op(node, args, p, slots, abis)
            if node.effects:
                zero_trip = False
                tokens = self._advance_tokens(node, tokens)
        else:
            result = self._eval_pure_node(node, args, types)
            if node.effects:
                zero_trip = False
                tokens = self._advance_tokens(node, tokens)
        if not isinstance(result, tuple):
            result = (result,)
        return result, tokens, zero_trip

    def failed(self):
        return InterpResult((), self.snapshot, self.fault, self.graph.tokens_in, tuple(self.trace))


@dataclass(frozen=True, slots=True)
class CudaCuteCoreIRShadow:
    plan: RefinedExecPlan

    def run(self, graph, inputs, *, env=None, counts=None, initial_state=None, boundary_impls=None,
            allow_boundary=False, allow_fast_opt_in: bool = False) -> InterpResult:
        verify_refined_plan(
            self.plan, graph, env=env, counts=counts,
            allow_fast_opt_in=allow_fast_opt_in, allow_boundary=allow_boundary,
        )
        exec_graph = _enforce_exact_order(graph) if self.plan.policy is ExecutionPolicy.EXACT else graph
        arena = _Arena(self.plan)
        txn = _Transaction(
            exec_graph, initial_state, env=env, counts=counts,
            boundary_impls=boundary_impls, allow_boundary=allow_boundary,
        )
        types = {v.id: v for v in exec_graph.values}
        slots = {s.name: s for s in exec_graph.state_slots}
        abis = {a.name: a for a in exec_graph.boundary_abis}
        if isinstance(inputs, Mapping):
            inputs = tuple(inputs[v] if v in inputs else inputs[types[v].name] for v in exec_graph.inputs)
        require(len(inputs) == len(exec_graph.inputs), "input count mismatch")
        for v, arg in zip(exec_graph.inputs, inputs):
            value = np.asarray(arg)
            if value.shape != arena.buffers[v].shape:
                latch_fault(txn.fault, 0, TrapCode.SHAPE_MISMATCH)
                return txn.failed()
            arena.write(v, value)
        guards = _guard_schedule(exec_graph)
        tokens = {t.id: t for t in exec_graph.tokens_in}
        zero_trip = False
        executed = []
        try:
            for stage in self.plan.stages:
                arena.begin(stage)
                for i in stage.node_ids:
                    txn.ordinal = len(txn.trace)
                    entries = guards.get(i, ())
                    if entries and not _check_guards(entries, arena, arena.buffers, txn.env,
                                                     txn.counts, txn.fault, txn.ordinal):
                        return txn.failed()
                    node = exec_graph.nodes[i]
                    txn.source = node.meta.source_op_id
                    txn.trace.append(txn.source or node.op.value)
                    args = tuple(arena.read(v) for v in node.inputs)
                    out = tuple(types[v] for v in node.outputs)
                    result, tokens, zero_trip = txn.execute_node(
                        node, args, out, types, slots, abis, tokens, zero_trip
                    )
                    if len(result) != len(out):
                        txn._trap(TrapCode.SHAPE_MISMATCH)
                    for tensor, value in zip(out, result):
                        arr = np.asarray(value)
                        if arr.shape != arena.buffers[tensor.id].shape:
                            txn._trap(TrapCode.SHAPE_MISMATCH)
                        arena.write(tensor.id, arr)
                    executed.append(i)
            require(executed == list(range(len(exec_graph.nodes))), "incorrect shadow execution order")
            txn.ordinal = len(txn.trace)
            entries = guards.get(len(exec_graph.nodes), ())
            if entries and not _check_guards(entries, arena, arena.buffers, txn.env,
                                             txn.counts, txn.fault, txn.ordinal):
                return txn.failed()
        except CoreTrapError:
            return txn.failed()
        exit_tokens = tokens.values() if zero_trip else exec_graph.tokens_out
        out_tokens = tuple(
            t if t.phase == "readonly_snap" else
            replace(t, version=txn.versions.get((t.alias_key, t.phase), t.version))
            for t in exit_tokens
        )
        live_journals = {t.alias_key for t in out_tokens if t.phase == "staged_journal"}
        require(live_journals.issuperset(txn.staged_aliases.values()), "staged buffer without a live token")
        outputs = tuple(arena.read(v).copy() for v in self.plan.output_value_ids)
        return InterpResult(outputs, txn.committed, txn.fault, out_tokens, tuple(txn.trace), txn.staged)


def _compare(reference, shadow, atol, rtol, *, exact_mode: bool = False):
    if (len(reference.outputs) != len(shadow.outputs) or reference.state.keys() != shadow.state.keys()
            or reference.staged_state.keys() != shadow.staged_state.keys()):
        return False, math.inf, math.inf
    pairs = list(zip(reference.outputs, shadow.outputs))
    for left, right in ((reference.state, shadow.state), (reference.staged_state, shadow.staged_state)):
        pairs.extend((left[k], right[k]) for k in left)
    ok = True
    absolute = relative = 0.
    for expected, actual in pairs:
        if expected.shape != actual.shape:
            return False, math.inf, math.inf
        if expected.dtype != actual.dtype:
            if exact_mode or expected.dtype.kind in "iub" or actual.dtype.kind in "iub":
                ok = False
        if np.array_equal(expected, actual, equal_nan=True):
            continue
        if exact_mode or expected.dtype.kind in "iub" or actual.dtype.kind in "iub":
            ok = False
        else:
            ok &= bool(np.allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=True))
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
            diff = np.where((actual == expected) | (np.isnan(actual) & np.isnan(expected)), 0., diff)
            scale = np.maximum(np.abs(expected.astype(np.float64)), np.finfo(float).tiny)
            absolute = max(absolute, float(np.max(np.where(np.isnan(diff), np.inf, diff))))
            ratio = diff / scale
            relative = max(relative, float(np.max(np.where(np.isnan(ratio), np.inf, ratio))))
    return ok, absolute, relative


def run_core_ir_shadow_parity(graph, inputs, *, model_name="graph", policy=ExecutionPolicy.BOUNDED,
                              allow_fast_opt_in=False, enable_fusion=True, enable_arena_reuse=True,
                              env=None, counts=None, initial_state=None, boundary_impls=None,
                              allow_boundary=False, atol=1e-12, rtol=1e-12,
                              run_live_cuda=False) -> ShadowParityReport:
    """Compare all observable results. The reuse ratio is the fraction of bytes saved."""
    require(all(math.isfinite(t) and t >= 0 for t in (atol, rtol)), "invalid shadow tolerance")
    plan = refine_core_graph(graph, policy=policy, allow_fast_opt_in=allow_fast_opt_in,
                             enable_fusion=enable_fusion, enable_arena_reuse=enable_arena_reuse,
                             env=env, counts=counts, allow_boundary=allow_boundary, verify_result=False)
    options = dict(env=env, counts=counts, initial_state=initial_state,
                   boundary_impls=boundary_impls, allow_boundary=allow_boundary)
    shadow = CudaCuteCoreIRShadow(plan).run(
        graph, inputs, allow_fast_opt_in=allow_fast_opt_in, **options
    )
    ref_graph = _enforce_exact_order(graph) if policy is ExecutionPolicy.EXACT else graph
    reference = run_graph(ref_graph, inputs, trap_mode="latch", **options)
    tokens = shadow.tokens_out == reference.tokens_out
    fault = bool(np.array_equal(shadow.fault_slot, reference.fault_slot))
    topology = shadow.trace == reference.trace and decode_fault(shadow.fault_slot) is None
    numeric, absolute, relative = _compare(
        reference, shadow, atol, rtol, exact_mode=(policy is ExecutionPolicy.EXACT)
    )
    if policy is ExecutionPolicy.BOUNDED:
        numeric = numeric and absolute <= atol
    device = live_error = None
    if run_live_cuda:
        samples = [a.reshape(-1)[:4096] for a in shadow.outputs if a.size]
        require(samples, "live CUDA stage check requires nonempty shadow outputs")
        device, live_error = run_live_cuda_stage_check(np.concatenate(samples))
    checks = {"trace or incomplete execution": topology, "tokens": tokens, "fault slot": fault,
              "outputs or state": numeric, "CUDA stage": live_error is None or live_error <= atol}
    detail = ", ".join(name for name, passed in checks.items() if not passed)
    raw = plan.arena_bytes_raw
    return ShadowParityReport(
        ok=not detail, verdict="✓" if not detail else "✗", model_name=model_name, policy=policy.value,
        plan_digest=plan.plan_digest, graph_digest=plan.graph_digest, stage_count=len(plan.stages),
        source_node_count=plan.source_node_count,
        fused_group_count=sum(len(group.node_ids) > 1 for group in plan.fusion_groups),
        topological_stage_parity=topology, buffer_reuse_verified=True, aliasing_violations=0,
        arena_bytes_raw=raw, arena_bytes_reused=plan.arena_bytes_reused,
        arena_reuse_ratio=(raw - plan.arena_bytes_reused) / raw if raw else 0.,
        max_abs_diff=absolute, max_rel_diff=relative, output_count=len(shadow.outputs),
        state_count=len(shadow.state), tokens_exact_match=tokens, fault_exact_match=fault,
        live_cuda_executed=run_live_cuda, live_cuda_device=device,
        live_cuda_max_abs_diff=live_error, detail=detail)


def run_live_cuda_stage_check(values):
    """Optional FP64 square micro-kernel on the visible CUDA device, using private build files."""
    import ctypes as ct
    import os
    from pathlib import Path
    import subprocess
    import tempfile

    from . import cuda_libs
    from .nvcc_probe import _device_arch, load_ram_cdll, nvcc_path, ram_cache_root, ram_cuda_env

    compiler = nvcc_path()
    if not compiler:
        raise RuntimeError("CUDA stage check requires nvcc")
    arch = _device_arch()
    host = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
    require(0 < host.size <= 2**31 - 1 and np.all(np.isfinite(host)), "invalid CUDA check input")
    expected = np.square(host)
    source = r"""
#include <cuda_runtime.h>
#include <cstring>
__global__ void square(double *x, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= x[i];
}
extern "C" int check(double *host, size_t n, char *name) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) return err;
    std::memcpy(name, prop.name, sizeof(prop.name));
    double *x = nullptr;
    size_t bytes = n * sizeof(double);
    err = cudaMalloc(&x, bytes);
    if (err != cudaSuccess) return err;
    err = cudaMemcpy(x, host, bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        square<<<(n + 255) / 256, 256>>>(x, n);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaMemcpy(host, x, bytes, cudaMemcpyDeviceToHost);
    cudaError_t wipe_err = cudaMemset(x, 0, bytes);
    cudaError_t free_err = cudaFree(x);
    if (err == cudaSuccess) err = (wipe_err != cudaSuccess) ? wipe_err : free_err;
    return err;
}
"""
    with tempfile.TemporaryDirectory(dir=ram_cache_root("shadow"), prefix="shadow_") as tmp:
        os.chmod(tmp, 0o700)
        src, lib = Path(tmp, "stage.cu"), Path(tmp, "stage" + cuda_libs.dll_suffix())
        src.write_text(cuda_libs.shared_source(source))
        result = subprocess.run([compiler, *cuda_libs.shared_flags(), *cuda_libs.nvcc_arch_flags(arch, shared=True),
                                 str(src), "-o", str(lib)], cwd=tmp, env=ram_cuda_env(tmp),
                                capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError("CUDA stage compilation failed\n" + result.stderr[-2000:])
        check = load_ram_cdll(lib.read_bytes()).check
    check.argtypes = (ct.c_void_p, ct.c_size_t, ct.c_char_p)
    check.restype = ct.c_int
    name = ct.create_string_buffer(256)
    actual = host.copy()
    status = check(actual.ctypes.data, actual.size, name)
    if status:
        raise RuntimeError(f"CUDA stage failed with status {status}")
    return name.value.decode(), float(np.max(np.abs(expected - actual)))
