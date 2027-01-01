"""Translate verified whole-round tapes and lease Metal storage for one episode."""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from math import isfinite
from statistics import median
import struct
from time import perf_counter_ns
from typing import Literal

from ...contracts import require
from ...lower.execution_plan import (
    RCB_INACTIVE_ANC, RCB_INACTIVE_TOKEN, RCB_SIZE, RCB_STRUCT_FORMAT,
    BarrierKind, ExecutionPlan, LaunchNode, RoundControlBlock,
    StorageClass, verify_execution_plan,
)
from ...ops import OpKind
from ..base import (
    BackendRunnerBase, CompiledBuckets, EpisodeBindings, RoundReceipt, RoundTicket, WipeReceipt,
)
from .build_ext import load_metal4_ext
from . import multi_cb_runner
from .runner_common import _managed_episode, _op_spec, _validate_wipe

_RCB_STRUCT = struct.Struct(RCB_STRUCT_FORMAT)


def select_metal4_mode(profile_or_hw, **kwargs) -> Literal["direct_m4", "hybrid_icb4"]:
    """Translate the portable command-buffer decision to a runner mode."""
    if not kwargs:
        return "direct_m4"

    from ...lower.hw_solver import select_command_buffer_mode

    plan = select_command_buffer_mode(profile_or_hw, **kwargs)
    return "hybrid_icb4" if plan.mode == "indirect_cb" else "direct_m4"


def _check_kind(kind):
    require(type(kind) is str and "\0" not in kind, "expected a plan kind string without NULs")
    kind.encode("utf-8")


def _requires_fixed_rows(plan):
    """Recognize the standalone projection even if its window was stripped."""
    if plan.physical is not None:
        sources = plan.physical.model.ops
        if len(sources) == 1 and sources[0].op is OpKind.Linear and sources[0].inputs == ("x",):
            return True
    # The physical proof is optional on generic tapes. The standalone Linear
    # writes argument 2 to control I/O, unlike decoder scratch projections.
    linear = {k.kernel_id for k in plan.kernels if k.entry_name == "selkie_linear"}
    return any(op.work_window is not None or (
        isinstance(op, LaunchNode) and op.kernel_id in linear
        and any(b.arg_index == 2 and plan.slots[b.slot_id].storage is StorageClass.CTRL_IO
                for b in op.bindings)
    ) for e in plan.epochs for op in e.ops)


def _verify_windowed_abi(plan):
    """Check the concrete dispatch again at the final serialization boundary.

    The trusted emitter reconstructs the source in apply_causal_slice_to_plan.
    Here we check the physical ABI independently and reject stale artifacts.
    """
    from ...lower.execution_plan import verify_projection_abi
    from .projection import expected_projection_kernel

    require(plan.physical is not None and len(plan.physical.model.ops) == len(plan.kernels) == 1
            and len(plan.epochs) == len(plan.epochs[0].ops) == 1,
            "unsupported Metal work window")
    source, = plan.physical.model.ops
    launch, = plan.epochs[0].ops
    kernel, = plan.kernels
    require(isinstance(launch, LaunchNode) and launch.work_window is not None,
            "missing Metal projection work window")
    verify_projection_abi(plan, source, launch.work_window, plan.bucket_m, launch)
    require(kernel == expected_projection_kernel(plan.physical.model),
            "unsupported Metal projection artifact")


def _verified_buckets(plans, named_plans, *, cache_line_bytes=128):
    """Preserve default bucket keys and order named groups deterministically."""
    require(type(plans) is tuple, "expected a tuple of execution plans")
    require(type(cache_line_bytes) is int and cache_line_bytes > 0, "invalid Metal cache line size")
    if named_plans is None:
        named_plans = {}
    require(isinstance(named_plans, Mapping), "expected a mapping of named plans")
    groups = [("", plans)]
    for kind, group in named_plans.items():
        _check_kind(kind)
        require(kind and type(group) is tuple and group, "expected a nonempty plan kind and plan tuple")
        groups.append((kind, group))
    buckets = {}
    for kind, group in sorted(groups, key=lambda pair: pair[0]):
        for plan in group:
            verify_execution_plan(plan, cache_line_bytes=cache_line_bytes)
            require(not any(getattr(op, "pdl_overlap", False) for e in plan.epochs for op in e.ops),
                    "unsupported Metal barrier (PDL overlap)")
            if _requires_fixed_rows(plan):
                _verify_windowed_abi(plan)
            key = (kind, plan.bucket_m) if kind else plan.bucket_m
            require(key not in buckets, "duplicate bucket_m within plan kind")
            buckets[key] = plan
    require(buckets, "expected at least one execution plan")
    return buckets


def _shared_slots(plans):
    first = plans[0]
    require(first.rcb_slot != first.out_slot and first.slots[first.rcb_slot].nbytes == RCB_SIZE,
            "Metal requires a distinct 256-byte RCB slot")
    slots = list(first.slots)
    for plan in plans[1:]:
        require((plan.rcb_slot, plan.out_slot, plan.ltw_slab_slot) ==
                (first.rcb_slot, first.out_slot, first.ltw_slab_slot),
                "bucket control slots differ")
        require(len(slots) == len(plan.slots), "bucket slot counts differ")
        for i, slot in enumerate(plan.slots):
            other = slots[i]
            if slot.storage in (StorageClass.SCRATCH_TEMP, StorageClass.LTW_SLAB):
                require(replace(slot, nbytes=other.nbytes) == other, f"incompatible shared slot {slot.name}")
                slots[i] = max(slot, other, key=lambda s: s.nbytes)
            else:
                require(slot == other, f"incompatible shared slot {slot.name}")
    return slots


def _specs(plans):
    slots = [asdict(s) | {"storage": s.storage.value} for s in _shared_slots(tuple(plans.values()))]
    kernels, buckets, threads = {}, {}, {}
    for key, p in plans.items():
        epochs = []
        for e in p.epochs:
            require(e.pre_barrier is not BarrierKind.PDL_OVERLAP, "unsupported Metal barrier")
            epochs.append(dict(epoch_id=e.epoch_id, concurrent=e.concurrent,
                               pre_barrier=e.pre_barrier.value, barrier_slots=e.barrier_slots,
                               ops=[_op_spec(op, threads, p, slots) for op in e.ops]))
        buckets[key] = dict(bucket_m=p.bucket_m, slots=slots, rcb_slot=p.rcb_slot,
                            out_slot=p.out_slot, ltw_slab_slot=p.ltw_slab_slot,
                            epochs=epochs, segments=[asdict(s) for s in p.segments],
                            wipe_slots=list(p.wipe_slots))
        if _requires_fixed_rows(p):
            buckets[key]["fixed_rows"] = True
    for p in plans.values():
        for k in p.kernels:
            dims = threads.get(k.kernel_id, k.required_threads)
            require(k.msl_source.strip() and all(dims), f"missing Metal source or threads for {k.kernel_id}")
            spec = dict(source=k.msl_source, name=k.entry_name, threads=dims,
                        support_icb=k.support_icb)
            require(kernels.setdefault(k.kernel_id, spec) == spec
                    and k.required_threads in ((0, 0, 0), dims),
                    f"conflicting kernel definition for {k.kernel_id}")
    return kernels, buckets


def plan_to_ext_specs(plans: tuple[ExecutionPlan, ...], *,
                      named_plans: Mapping[str, tuple[ExecutionPlan, ...]] | None = None,
                      cache_line_bytes=128) -> tuple[dict, dict]:
    """Return kernels and buckets keyed by width or (plan kind, width)."""
    return _specs(_verified_buckets(plans, named_plans, cache_line_bytes=cache_line_bytes))


def _bindings(plans, bindings):
    slots = _shared_slots(plans)
    values, exports = {}, {}
    for i, value in (bindings.items() if isinstance(bindings, Mapping) else bindings.slots):
        require(type(i) is int and 0 <= i < len(slots) and i not in values,
                "unknown or duplicate slot binding")
        if isinstance(value, tuple):
            require(len(value) == 3 and value[0] in ("owned", "dlpack", "weight_buf"),
                    "invalid slot binding")
            if value[0] == "weight_buf":
                require(slots[i].storage is StorageClass.WEIGHT_RO and value[2] is None,
                        "weight_buf requires a read-only weight slot and None initializer")
        else:
            require(callable(getattr(value, "__dlpack__", None)), "expected a DLPack exporter")
            exports[i] = value
        values[i] = value
    for slot in slots:
        if slot.slot_id not in values:
            require(slot.storage is not StorageClass.WEIGHT_RO, f"missing weight {slot.name}")
            storage = "shared" if slot.storage is StorageClass.CTRL_IO else "private"
            values[slot.slot_id] = ("owned", storage, None)
    for i, owner in exports.items():
        values[i] = ("dlpack", owner.__dlpack__(dl_device=(8, 0), copy=False), owner)
    return values


def _round_options(bucket_m, profile, grid_overrides, plan_kind):
    require(type(bucket_m) is int, "bucket_m must be int")
    require(type(profile) is bool or profile in ("off", "hw", "full"),
            "profile must be bool or 'off'/'hw'/'full'")
    _check_kind(plan_kind)
    options = dict(profile=profile, grid_overrides=grid_overrides)
    if plan_kind:
        options["plan_kind"] = plan_kind
    return options


def _pack_control(rcb):
    """Validate both submission paths against the same packed control fields."""
    if isinstance(rcb, RoundControlBlock):
        require(len(rcb.tokens) == len(rcb.anc) == len(rcb.row_pos) == len(rcb.tree_mask) == 8,
                "RCB vectors require eight rows")
        data = rcb.pack()
    else:
        data = rcb
    if type(rcb) is RoundControlBlock:
        # Only the canonical encoder guarantees the field layout and zero padding.
        pos, active_m, control_m = rcb.pos, rcb.active_M, rcb.bucket_M
        ring_cursor, kv_span, flash_splits = rcb.ring_cursor, rcb.kv_span, rcb.flash_splits
        flags, max_ctx, rsv0 = rcb.flags, rcb.max_ctx, rcb._rsv0
        tokens, anc, padding = rcb.tokens, rcb.anc, ()
    else:
        if type(data) is not bytes:
            data = RoundControlBlock.unpack(data).pack()
        require(len(data) == RCB_SIZE, "RCB must be exactly 256 bytes")
        vals = _RCB_STRUCT.unpack(data)
        pos, active_m, control_m = vals[0], vals[3], vals[4]
        ring_cursor, kv_span, flash_splits, flags, max_ctx, rsv0 = vals[7:13]
        tokens, anc, padding = vals[13:21], vals[21:29], vals[45:]
    require(control_m in (1, 4, 8) and 1 <= active_m <= control_m
            and ring_cursor < 1024 and ring_cursor == (pos & 1023)
            and 0 < max_ctx <= (1 << 29) and kv_span <= max_ctx
            and flash_splits <= 1024 and rsv0 == 0 and (flags & ~0x0f) == 0,
            "invalid RCB control fields")
    require(all(x == RCB_INACTIVE_TOKEN for x in tokens[active_m:])
            and all(x == RCB_INACTIVE_ANC for x in anc[active_m:])
            and not any(padding),
            "invalid inactive RCB lane or padding")
    return control_m, data


def _close_single(ext, capsule, compiled):
    raw = ext.close_episode(capsule)
    slots = _shared_slots(compiled.plans)
    mutable_bytes = sum(s.nbytes for s in slots if s.storage is not StorageClass.WEIGHT_RO)
    try:
        wiped_slots = raw.get("wiped_slots")
        require(isinstance(wiped_slots, (list, tuple)) and all(type(i) is int for i in wiped_slots)
                and tuple(wiped_slots) == compiled.plans[0].wipe_slots,
                "native wipe slot evidence missing or incomplete")
        receipt = WipeReceipt(
            tuple(wiped_slots), raw["wipe_verified"], raw["residency_detached"],
            raw["wiped_bytes"], raw["verify_zero_status"], raw["allocation_count"],
            raw["quarantine_triggered"])
    except (KeyError, TypeError) as exc:
        raise RuntimeError("Metal episode cleanup failed: missing teardown evidence") from exc
    return _validate_wipe(receipt, mutable_bytes)


@dataclass(frozen=True, slots=True)
class _MetalBuckets(CompiledBuckets):
    direct_kinds: frozenset = frozenset()


class Metal4EpisodeSession:
    """An episode owns all live bindings. Tickets are local to this session."""

    def __init__(self, ext, episode_capsule, compiled: CompiledBuckets):
        self.ext = ext
        self.episode_capsule = episode_capsule
        self.compiled = compiled
        self.external_queue_crossings = 0
        self.last_receipt = None
        self.closed = False
        self.wipe_receipt = None
        self._pending = {}
        self._recent = {}
        self._burst = None
        self._collecting = False

    @property
    def live_episodes(self):
        return int(not self.closed)

    def _live(self):
        if self.closed:
            raise RuntimeError("episode is closed")
        if self._burst is not None:
            raise RuntimeError("outstanding burst")
        return self.episode_capsule

    def _complete(self, ticket, result, start):
        wall_ms = (perf_counter_ns() - start) / 1e6
        require(result["completed"] and result["ticket_id"] == ticket.sequence
                and result.get("bucket_m", ticket.bucket_m) == ticket.bucket_m, "invalid completion receipt")
        done = ticket if ticket.completed else replace(ticket, completed=True)
        alloc_bytes = result.get("allocator_bytes")
        if alloc_bytes is None:
            alloc_bytes = self.stats().get("allocator_bytes", 0)
        receipt = RoundReceipt(done, result.get("hw_gpu_ms"), result.get("agx_gpu_ms"), wall_ms,
                               ticket.cpu_encode_us, alloc_bytes, self.external_queue_crossings)
        self.last_receipt = receipt
        return receipt

    def _record(self, bucket_m, result, start):
        seq = result["ticket_id"]
        ticket = RoundTicket(seq, bucket_m, result.get("ring_slot", 0),
                             result["cpu_encode_us"], result["completed"])
        # Synchronous submissions already have a receipt. Asynchronous ones
        # retain their start time until the native wait supplies the timings.
        self._pending[seq] = (ticket, self._complete(ticket, result, start) if ticket.completed else start)
        return ticket

    def submit(self, bucket_m: int, rcb: bytes | RoundControlBlock, *, sync=True,
               profile: bool | str = False, grid_overrides=None, plan_kind: str = "") -> RoundTicket:
        ep = self._live()
        options = _round_options(bucket_m, profile, grid_overrides, plan_kind)
        control_m, data = _pack_control(rcb)
        require(control_m == bucket_m, "RCB bucket_M disagrees with bucket_m")
        start = perf_counter_ns()
        result = self.ext.submit(ep, bucket_m, data, sync=sync, **options)
        return self._record(bucket_m, result, start)

    def submit_burst(self, bucket_m, rcb, *, k=8, plan_kind="", inputs=None,
                     init_kind="", advance_kind="", publish_kind="", profile=False):
        episode = self._live()
        require(type(k) is int and 1 <= k <= 16, "expected 1..16 burst steps")
        require(self.compiled.mode == "direct_m4" and not self._pending and not self._collecting,
                "burst requires idle exclusive direct episode")
        _round_options(bucket_m, profile, None, plan_kind)
        require(plan_kind.strip(), "missing burst plan")
        for kind in (plan_kind, init_kind, advance_kind, publish_kind):
            _check_kind(kind)
            require(not kind or (kind.strip() and (kind, bucket_m) in getattr(self.compiled, "direct_kinds", ())),
                    "unknown or non-compute burst plan")
        plan = self.compiled.plans[0]
        require(inputs is None or (type(inputs) is dict and all(
            type(i) is int and 0 <= i < len(plan.slots) and i not in (plan.out_slot, plan.rcb_slot)
            and plan.slots[i].storage != StorageClass.WEIGHT_RO and type(v) is bytes
            and len(v) <= plan.slots[i].nbytes for i, v in inputs.items())), "invalid burst inputs")
        control_m, data = _pack_control(rcb)
        require(control_m == bucket_m, "RCB bucket_M disagrees with bucket_m")
        start = perf_counter_ns()
        self._burst = True  # Exclude reentrant submission while native code releases the GIL.
        try:
            result = self.ext.submit_burst(episode, bucket_m, data, k, inputs or {},
                                           plan_kind, init_kind, advance_kind, publish_kind, profile)
        except BaseException:
            self._burst = None
            raise
        self._burst = self._record(bucket_m, result, start)
        return self._burst

    def _collect_burst(self, ticket, block):
        require(ticket is not None and ticket is self._burst and not self._collecting, "unknown or busy burst ticket")
        collect = self.ext.wait_burst if block else self.ext.try_collect_burst
        self._collecting = True
        try:
            result = collect(self.episode_capsule, ticket.sequence)
        except BaseException:
            self._burst = None
            self._pending.pop(ticket.sequence, None)
            raise
        finally:
            self._collecting = False
        if result is not None:
            self._burst = None
            return self._complete(ticket, result, self._pending.pop(ticket.sequence)[1])

    def try_collect_burst(self, ticket):
        return self._collect_burst(ticket, False)

    def wait_burst(self, ticket):
        return self._collect_burst(ticket, True)

    def capture_window(self, bucket_m: int, rcb: bytes | RoundControlBlock, *,
                       start_op: int = 0, window_size: int = 32,
                       grid_overrides=None, plan_kind: str = "") -> dict:
        """Capture windowed Precise per-dispatch GPU timestamps without changing ticket state."""
        ep = self._live()
        require(type(bucket_m) is int, "bucket_m must be int")
        require(type(start_op) is int and start_op >= 0, "start_op must be a nonnegative int")
        require(type(window_size) is int and 1 <= window_size <= 64, "window_size must be in [1, 64]")
        require(all(t.completed for t, _ in self._pending.values()),
                "cannot run capture_window while asynchronous round tickets are pending")
        _check_kind(plan_kind)
        control_m, data = _pack_control(rcb)
        require(control_m == bucket_m, "RCB bucket_M disagrees with bucket_m")
        return self.ext.capture_window(ep, bucket_m, data, start_op=start_op,
                                       window_size=window_size, grid_overrides=grid_overrides,
                                       plan_kind=plan_kind)

    def prepare_round(self, ring_slot: int, bucket_m: int, *, grid_overrides=None,
                      profile: bool | str = False, use_rcb_copy: bool = False,
                      plan_kind: str = "") -> dict:
        """Encode into a ring slot without submitting work or advancing the ticket sequence."""
        ep = self._live()
        options = _round_options(bucket_m, profile, grid_overrides, plan_kind)
        return self.ext.prepare_round(ep, ring_slot, bucket_m, use_rcb_copy=use_rcb_copy, **options)

    def commit_prepared(self, ring_slot: int, rcb: bytes | RoundControlBlock, *,
                        sync: bool = True) -> RoundTicket:
        """Supply the control block and submit a previously encoded round once."""
        ep = self._live()
        bucket_m, data = _pack_control(rcb)
        start = perf_counter_ns()
        result = self.ext.commit_prepared(ep, ring_slot, data, sync=sync)
        return self._record(bucket_m, result, start)

    def wait(self, ticket: RoundTicket) -> RoundReceipt:
        ep = self._live()
        original, receipt = self._recent.get(ticket.sequence, (None, None))
        if original is ticket or (receipt is not None and receipt.ticket is ticket):
            return receipt
        pending, value = self._pending.get(ticket.sequence, (None, None))
        require(pending is ticket, "unknown or expired round ticket")
        receipt = value if ticket.completed else self._complete(ticket, self.ext.wait(ep, ticket.sequence), value)
        del self._pending[ticket.sequence]
        # Bound only receipts that have already been waited on.
        self._recent[ticket.sequence] = (ticket, receipt)
        if len(self._recent) > 64:
            del self._recent[next(iter(self._recent))]
        return receipt

    def read_output(self) -> memoryview:
        return self.ext.read_output(self._live())

    def read_slot_bytes(self, slot_id: int) -> bytes:
        return self.ext.read_slot_bytes(self._live(), slot_id)

    def write_slot_bytes(self, slot_id: int, data: bytes) -> None:
        self.ext.write_slot_bytes(self._live(), slot_id, data)

    def read_slot_range(self, slot_id: int, offset: int, nbytes: int) -> bytes:
        return self.ext.read_slot_range(self._live(), slot_id, offset, nbytes)

    def write_slot_range(self, slot_id: int, offset: int, data: bytes | memoryview) -> None:
        self.ext.write_slot_range(self._live(), slot_id, offset, data)

    def stats(self) -> dict:
        return self.ext.episode_stats(self.episode_capsule)

    def close(self) -> WipeReceipt:
        require(self._burst is None, "collect outstanding burst before close")
        if not self.closed:
            self.closed = True
            self._pending.clear()
            self._recent.clear()
            self.wipe_receipt = _close_single(self.ext, self.episode_capsule, self.compiled)
        if self.wipe_receipt is None:
            raise RuntimeError("episode cleanup failed")
        return self.wipe_receipt


class Metal4Runner(BackendRunnerBase):
    """Cache unbound native programs. Load Metal on the first verified compile."""

    def __init__(self, *, mode="direct_m4", ext=None):
        self.mode = mode
        self._ext = ext
        self._programs = {}

    @property
    def ext(self):
        if self._ext is None:
            self._ext = load_metal4_ext()
        return self._ext

    def compile_buckets(self, plans: tuple[ExecutionPlan, ...], *, mode=None,
                        cache_line_bytes=128,
                        named_plans: Mapping[str, tuple[ExecutionPlan, ...]] | None = None) -> CompiledBuckets:
        # The physical proof is independent of the digest. Recheck even on cache hits.
        buckets = _verified_buckets(plans, named_plans, cache_line_bytes=cache_line_bytes)
        mode = self.mode if mode is None else mode
        require(mode in ("hybrid_icb4", "direct_m4"), "unknown Metal mode")
        key = mode, tuple((k, p.plan_digest) for k, p in buckets.items())
        if key not in self._programs:
            specs = _specs(buckets)
            self._programs[key] = self.ext.compile_program(*specs, mode=mode)
        direct = frozenset(k for k, p in buckets.items() if isinstance(k, tuple)
                           and all(isinstance(op, LaunchNode) for e in p.epochs for op in e.ops))
        return _MetalBuckets(tuple(buckets.values()), mode, self._programs[key], direct)

    @contextmanager
    def open_episode(self, compiled: CompiledBuckets, bindings: EpisodeBindings):
        values = _bindings(compiled.plans, bindings)
        readonly = {s.slot_id for s in compiled.plans[0].slots if s.storage is StorageClass.WEIGHT_RO}
        with multi_cb_runner._GUARD.claim(values, readonly, single_ext=self.ext) as guard_state:
            with _managed_episode(self, guard_state, (compiled.handle, values),
                                  Metal4EpisodeSession, compiled, _close_single) as session:
                del values, bindings
                yield session

    def close_episode(self, session: Metal4EpisodeSession) -> WipeReceipt:
        return session.close()

    def compile_and_verify(self, plan: ExecutionPlan) -> bool:
        """Verify a tape and compile its pipelines. Numerical checks need a bound episode."""
        self.compile_buckets((plan,))
        return True

    def benchmark_abba(self, incumbent, candidate, *, blocks=8) -> tuple[float, float]:
        """Median paired GPU ms for (session, bucket_m, rcb) triples or timing callables."""
        require(type(blocks) is int and blocks > 0, "expected positive blocks")

        def measure(arm):
            if callable(arm):
                ms = arm()
            else:
                session, m, control = arm
                ms = session.wait(session.submit(m, control, profile=True)).gpu_ms
            require(ms is not None and isfinite(ms) and ms >= 0, "missing GPU time")
            return ms

        arms = (incumbent, candidate)
        samples = ([], [])
        for block in range(blocks):
            outer, inner = (0, 1) if block % 2 == 0 else (1, 0)
            a, b, c, d = (measure(arms[i]) for i in (outer, inner, inner, outer))
            samples[outer].append((a + d) / 2)
            samples[inner].append((b + c) / 2)
        return median(samples[0]), median(samples[1])
