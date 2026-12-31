"""Coarse inter-engine scheduling, event verification and replay admission."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import MISSING, asdict, dataclass, fields, replace
from enum import Enum
from graphlib import CycleError, TopologicalSorter
from itertools import pairwise

import selkie.sim as sim
from selkie.algebra.resource_fabric import EngineNode, HandoffLink, ResourceFabricGraph, Scope
from selkie.algebra.ring import RingProtocol, verify_ring_credits
from selkie.algebra.timeline import (
    SyncEdge, TimelineEvalReport, TimelineGraph, TimelineNode, evaluate_timeline,
)
from selkie.hw_knowledge import EngineLink, FabricSpec


M5U_PER_HOP_HANDOFF_US = 70.58984422683717
M5U_HANDOFF_MARGIN_MULTIPLIER = 2.0
THIRD_ENGINE_MIN_WIN_FRAC = 0.05
UINT64_MAX = (1 << 64) - 1


class UnisonVerificationError(ValueError):
    def __init__(self, violations: tuple[str, ...]):
        self.violations = violations
        super().__init__("Invalid unison schedule\n" + "\n".join(f"- {v}" for v in violations))


class EngineRole(str, Enum):
    GPU = "gpu"
    CPU_SME2 = "cpu_sme2"
    NPU_ANE = "npu_ane"


class CoherencyProtocol(str, Enum):
    PLAIN_DEVICE_FLAG = "plain_device_flag"
    ATOMIC_UINT_RELEASE_WAIT_EVENT_ACQUIRE = "atomic_uint_release_wait_event_acquire"
    DEVICE_ACQ_REL = "device_acq_rel"
    COHERENT_DEVICE_QUALIFIER = "coherent_device_qualifier"


class HandoffDirection(str, Enum):
    GPU_TO_CPU = "gpu_to_cpu"
    CPU_TO_GPU = "cpu_to_gpu"
    GPU_TO_NPU = "gpu_to_npu"
    NPU_TO_GPU = "npu_to_gpu"
    CPU_TO_NPU = "cpu_to_npu"
    NPU_TO_CPU = "npu_to_cpu"


@dataclass(frozen=True, slots=True)
class UnisonBranch:
    """One region. Program order spans all command buffers on the queue."""

    branch_id: str
    op_ids: tuple[str, ...]
    engine: EngineNode
    role: EngineRole
    queue_id: str
    cmdbuf_id: str
    program_order: int
    solo_us: float
    dram_bytes: int = 0
    sram_bytes: int = 0
    wipes_scratch_on_exit: bool = True
    cross_episode_state: bool = False
    is_gpu_claimed_as_host_pool: bool = False
    predecessors: tuple[str, ...] = ()
    depends_on_handoffs: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.engine, EngineNode):
            raise ValueError("expected an EngineNode")
        for ids in (self.op_ids, self.predecessors, self.depends_on_handoffs):
            if type(ids) is not tuple or any(type(i) is not str for i in ids):
                raise ValueError("expected immutable tuples of identifiers")


@dataclass(frozen=True, slots=True)
class UnisonHandoff:
    """An event dependency with command-buffer-local signal and wait positions.

    Each measured latency covers one complete hop.
    """

    handoff_id: str
    src_branch: str
    dst_branch: str
    src_engine_id: str
    dst_engine_id: str
    src_queue_id: str
    dst_queue_id: str
    src_cmdbuf_id: str
    dst_cmdbuf_id: str
    event_id: str
    event_value: int
    signal_order: int
    wait_order: int
    coherency: CoherencyProtocol = CoherencyProtocol.DEVICE_ACQ_REL
    gpu_to_cpu_atomic_word: bool = False
    uses_wait_for_event_acquire: bool = False
    uses_plain_noncoherent_flag: bool = False
    handoff_bytes: int = 0
    cast_or_copy: bool = False
    measured_handoff_us: float | None = None
    asynchronous: bool = False
    hops: int = 1
    scope: Scope = Scope.DEVICE


@dataclass(frozen=True, slots=True)
class UnisonAdmissionResult:
    admitted: bool
    reason: str
    overlap_us: float
    handoff_us: float
    required_overlap_us: float
    predicted_replay_us: float
    baseline_us: float
    predicted_speedup: float
    third_engine_gain_frac: float | None = None


@dataclass(frozen=True, slots=True)
class UnisonVerificationReport:
    passed: bool
    violations: tuple[str, ...]
    checked_rules: tuple[str, ...]
    distinct_queues: int
    distinct_cmdbufs: int
    schedule_digest: str


@dataclass(frozen=True, slots=True)
class UnisonSchedule:
    """A candidate with cached replay timings for selection without a fabric."""

    schedule_id: str
    target_arch: str
    branches: tuple[UnisonBranch, ...]
    handoffs: tuple[UnisonHandoff, ...]
    baseline_us: float
    zero_handoff_makespan_us: float
    replay_us: float
    two_engine_replay_us: float | None = None
    noise_us: float = 0.0
    per_hop_handoff_us: float | None = None
    wipes_scratch_on_exit: bool = True
    cross_episode_state: bool = False
    ring_protocols: tuple[RingProtocol, ...] = ()
    schedule_digest: str = ""

    def __post_init__(self):
        for items, kind in ((self.branches, UnisonBranch), (self.handoffs, UnisonHandoff),
                            (self.ring_protocols, RingProtocol)):
            if type(items) is not tuple or any(not isinstance(i, kind) for i in items):
                raise ValueError(f"expected a tuple of {kind.__name__} records")
        if self.schedule_digest == "":
            object.__setattr__(self, "schedule_digest", compute_schedule_digest(self))


def compute_schedule_digest(schedule_or_fields: UnisonSchedule | Mapping[str, object]) -> str:
    """Hash every field except the digest itself, preserving sequence order."""
    if isinstance(schedule_or_fields, UnisonSchedule):
        data = asdict(schedule_or_fields)
    else:
        data = {f.name: f.default for f in fields(UnisonSchedule) if f.default is not MISSING}
        data.update(schedule_or_fields)
    data.pop("schedule_digest", None)
    encoded = json.dumps(data, default=asdict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _uint(value: object) -> bool:
    return type(value) is int and value >= 0


def _name(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _duration(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _checked_us(value: float) -> float:
    if not _duration(value):
        raise ValueError("duration must be finite and nonnegative")
    return float(value)


def observed_per_hop_handoff_us(
    overlapped_wall_ms: float, gpu_solo_ms: float, cpu_solo_ms: float, hops: int,
) -> float:
    """Signed residual of a serialized chain. Overlapped runs cannot price a hop."""
    if not _uint(hops) or not hops:
        raise ValueError("hops must be a positive integer")
    if not all(map(_duration, (overlapped_wall_ms, gpu_solo_ms, cpu_solo_ms))):
        raise ValueError("invalid observation")
    residual = 1000 * (overlapped_wall_ms - gpu_solo_ms - cpu_solo_ms) / hops
    if not math.isfinite(residual):
        raise ValueError("nonfinite handoff residual")
    return residual


_Link = EngineLink | HandoffLink | None
_Payload = tuple[tuple[int, bool], ...]


def estimate_handoff_us(
    fabric: FabricSpec, link: _Link, payload: _Payload, *, asynchronous: bool = False,
    return_leg: tuple[_Link, _Payload] | None = None, measured_floor_us: float | None = None,
) -> float:
    """A protocol measurement already includes its payload and any return leg."""
    if type(asynchronous) is not bool:
        raise ValueError("asynchronous must be boolean")
    for buffers in (payload, return_leg[1] if return_leg else ()):
        if any(not _uint(size) or type(cast) is not bool for size, cast in buffers):
            raise ValueError("invalid handoff payload")
    if measured_floor_us is not None:
        return _checked_us(measured_floor_us)
    return _checked_us(sim._handoff_us(fabric, link, payload, asynchronous=asynchronous,
                                       return_leg=return_leg))


def admit_unison(
    solo_us: Iterable[float], zero_handoff_makespan_us: float, handoff_us: Iterable[float],
    replay_us: float, baseline_us: float, *, noise_us: float = 0.0,
    two_engine_replay_us: float | None = None, num_engines: int = 2,
    min_third_engine_win_frac: float = THIRD_ENGINE_MIN_WIN_FRAC,
) -> UnisonAdmissionResult:
    """Charge each hop once. The factor of two is solely the admission margin.

    At 70.589844 us per hop, one hop requires 141.18 us of overlap and
    sixteen require 2258.88 us, even when a hop includes a return fence.
    """
    if not _uint(num_engines) or not num_engines:
        raise ValueError("num_engines must be a positive integer")
    if not _duration(min_third_engine_win_frac) or min_third_engine_win_frac > 1:
        raise ValueError("invalid third engine win fraction")
    for value in (zero_handoff_makespan_us, replay_us, baseline_us, noise_us):
        _checked_us(value)
    if two_engine_replay_us is not None:
        _checked_us(two_engine_replay_us)
    solo = _checked_us(sum(map(_checked_us, solo_us)))
    total = _checked_us(sum(map(_checked_us, handoff_us)))
    overlap = max(0.0, solo - zero_handoff_makespan_us)
    required = _checked_us(M5U_HANDOFF_MARGIN_MULTIPLIER * total)
    speedup = baseline_us / replay_us if replay_us else (math.inf if baseline_us else 1.0)
    failures = []
    if overlap <= required:
        failures.append("insufficient overlap for handoff margin")
    if replay_us + noise_us >= baseline_us:
        failures.append("replay plus noise must strictly beat baseline")
    gain = None
    if num_engines >= 3:
        if two_engine_replay_us is None or two_engine_replay_us == 0:
            failures.append("third engine requires positive two_engine_replay_us")
        else:
            gain = (two_engine_replay_us - replay_us) / two_engine_replay_us
            # Compare replay times directly to avoid cancellation at the inclusive boundary.
            required_saving = min_third_engine_win_frac * two_engine_replay_us
            if replay_us > two_engine_replay_us - required_saving:
                failures.append(f"third engine gain below {min_third_engine_win_frac:.2%}")
    return UnisonAdmissionResult(not failures, ", ".join(failures) or "admitted", overlap,
                                 total, required, replay_us, baseline_us, speedup, gain)


_RULES = ("structure", "H4_ZERO_GPU", "queue_order", "deadlock", "event_values",
          "coherency", "ring_credits", "static_isolation", "schedule_digest")
_KINDS = {
    EngineRole.GPU: ("gpu",),
    EngineRole.CPU_SME2: ("pool", "other"),
    EngineRole.NPU_ANE: ("chain", "other"),
}
_DIRECTIONS = {
    (EngineRole.GPU, EngineRole.CPU_SME2): HandoffDirection.GPU_TO_CPU,
    (EngineRole.CPU_SME2, EngineRole.GPU): HandoffDirection.CPU_TO_GPU,
    (EngineRole.GPU, EngineRole.NPU_ANE): HandoffDirection.GPU_TO_NPU,
    (EngineRole.NPU_ANE, EngineRole.GPU): HandoffDirection.NPU_TO_GPU,
    (EngineRole.CPU_SME2, EngineRole.NPU_ANE): HandoffDirection.CPU_TO_NPU,
    (EngineRole.NPU_ANE, EngineRole.CPU_SME2): HandoffDirection.NPU_TO_CPU,
}


def _program_edges(branches: tuple[UnisonBranch, ...]) -> Iterable[tuple[str, str]]:
    """Adjacent queue edges imply every earlier-to-later pair by transitivity."""
    queues = defaultdict(list)
    for b in branches:
        for parent in b.predecessors:
            yield parent, b.branch_id
        if _uint(b.program_order):
            queues[b.queue_id].append(b)
    for queue in queues.values():
        # Tuple order breaks ties between submissions at the same position.
        for a, b in pairwise(sorted(queue, key=lambda b: b.program_order)):
            yield a.branch_id, b.branch_id


def _check_liveness(schedule: UnisonSchedule, errors: list[str]) -> dict:
    parents = defaultdict(set)
    for src, dst in _program_edges(schedule.branches):
        parents[dst].add(src)

    # Expand each branch dependency into producer -> signal -> wait -> consumer.
    # Command order must agree with dependencies in both directions.
    commands = defaultdict(list)
    for h in schedule.handoffs:
        signal, wait = ("signal", h.handoff_id), ("wait", h.handoff_id)
        parents[signal].add(h.src_branch)
        parents[wait].add(signal)
        parents[h.dst_branch].add(wait)
        if _uint(h.signal_order) and _uint(h.wait_order):
            commands[h.src_queue_id, h.src_cmdbuf_id].append((h.signal_order, signal))
            commands[h.dst_queue_id, h.dst_cmdbuf_id].append((h.wait_order, wait))
    for buffer in commands.values():
        for (_, previous), (_, command) in pairwise(sorted(buffer)):
            parents[command].add(previous)
    try:
        TopologicalSorter(parents).prepare()
    except CycleError as exc:
        errors.append(f"deadlock cycle through {exc.args[1]}")
    return parents


def _signal_precedes(a: UnisonHandoff, b: UnisonHandoff, parents: dict) -> bool:
    """Local command positions alone cannot order signals across buffers."""
    source = ("signal", a.handoff_id)
    pending = [("signal", b.handoff_id)]
    seen = set()
    while pending:
        node = pending.pop()
        if node == source:
            return True
        if node not in seen:
            seen.add(node)
            pending.extend(parents.get(node, ()))
    return False


def _check_isolation(record: UnisonSchedule | UnisonBranch, name: str, errors: list[str]) -> None:
    if record.cross_episode_state is not False:
        errors.append(f"{name} forbids cross_episode_state")
    if record.wipes_scratch_on_exit is not True:
        errors.append(f"{name} requires wipes_scratch_on_exit")


def _check_branches(schedule: UnisonSchedule, branches: dict[str, UnisonBranch],
                    errors: list[str]) -> None:
    if not branches:
        errors.append("expected non-empty branches")
    if len(branches) != len(schedule.branches):
        errors.append("duplicate branch_id")
    operations = set()
    engines = {}
    destinations = {h.handoff_id: h.dst_branch for h in schedule.handoffs}
    for b in schedule.branches:
        name = b.branch_id
        _check_isolation(b, name, errors)
        if not all(_name(i) for i in (name, b.queue_id, b.cmdbuf_id)) or not b.op_ids:
            errors.append(f"{name} invalid branch identifiers or empty op_ids")
        for op in b.op_ids:
            if not _name(op) or op in operations:
                errors.append(f"{name} invalid or duplicate op_id {op!r}")
            operations.add(op)
        if not _duration(b.solo_us):
            errors.append(f"{name} invalid solo_us")
        if not all(map(_uint, (b.program_order, b.dram_bytes, b.sram_bytes))):
            errors.append(f"{name} invalid program_order, dram_bytes or sram_bytes")
        if (not isinstance(b.role, EngineRole) or b.engine.kind not in _KINDS[b.role]
                or b.is_gpu_claimed_as_host_pool is not False):
            errors.append(f"{name} engine role mismatch or GPU claimed as host pool (H4_ZERO_GPU)")
        if engines.setdefault(b.engine.engine_id, (b.engine, b.role)) != (b.engine, b.role):
            errors.append(f"{name} inconsistent engine definition")
        for parent in b.predecessors:
            if parent not in branches:
                errors.append(f"{name} unknown predecessor {parent!r}")
        for hid in b.depends_on_handoffs:
            if destinations.get(hid) != name:
                errors.append(f"{name} unknown or misdirected handoff {hid!r}")


def _check_apple_coherency(h: UnisonHandoff, direction: HandoffDirection | None,
                           errors: list[str]) -> None:
    if h.coherency == CoherencyProtocol.COHERENT_DEVICE_QUALIFIER:
        errors.append(f"{h.handoff_id} unsupported coherent(device) qualifier")
    ordered = h.coherency in (CoherencyProtocol.ATOMIC_UINT_RELEASE_WAIT_EVENT_ACQUIRE,
                              CoherencyProtocol.DEVICE_ACQ_REL)
    if direction == HandoffDirection.GPU_TO_CPU and not (ordered and h.gpu_to_cpu_atomic_word):
        errors.append(f"{h.handoff_id} GPU to CPU requires atomic_uint release")
    if direction == HandoffDirection.CPU_TO_GPU and not (ordered and h.uses_wait_for_event_acquire):
        errors.append(f"{h.handoff_id} CPU to GPU requires waitForEvent acquire")


def _check_handoffs(schedule: UnisonSchedule, branches: dict[str, UnisonBranch],
                    parents: dict, errors: list[str]) -> None:
    arch = schedule.target_arch
    apple = _name(arch) and arch.strip().lower().startswith(("apple10", "m5"))
    seen = set()
    signals = defaultdict(list)
    directions = set()
    cpu_gpu = []
    for h in schedule.handoffs:
        name = h.handoff_id
        if not _name(name) or name in seen:
            errors.append(f"invalid or duplicate handoff_id {name!r}")
        seen.add(name)
        if not _uint(h.hops) or h.hops == 0:
            errors.append(f"{name} hops must be a positive integer")
        if not _uint(h.handoff_bytes) or (
            h.measured_handoff_us is not None and not _duration(h.measured_handoff_us)
        ):
            errors.append(f"{name} invalid handoff_bytes or measured_handoff_us")
        if not all(type(flag) is bool for flag in (
            h.gpu_to_cpu_atomic_word, h.uses_wait_for_event_acquire,
            h.uses_plain_noncoherent_flag, h.cast_or_copy, h.asynchronous,
        )):
            errors.append(f"{name} invalid handoff flags")
        if h.scope is not Scope.DEVICE or not isinstance(h.coherency, CoherencyProtocol):
            errors.append(f"{name} expected device scope and a coherency protocol")
        if h.uses_plain_noncoherent_flag or h.coherency == CoherencyProtocol.PLAIN_DEVICE_FLAG:
            errors.append(f"{name} plain noncoherent device flag")
        if not _name(h.event_id):
            errors.append(f"{name} invalid event_id")
        if not _uint(h.event_value) or not 1 <= h.event_value <= UINT64_MAX:
            errors.append(f"{name} event_value must be a nonzero uint64 (ABA or overflow)")
        if not _uint(h.signal_order) or not _uint(h.wait_order):
            errors.append(f"{name} invalid signal_order or wait_order")
        else:
            if _uint(h.event_value):
                signals[h.event_id].append(h)
            if h.src_cmdbuf_id == h.dst_cmdbuf_id and h.wait_order <= h.signal_order:
                errors.append(f"{name} command buffer deadlock, wait must strictly follow signal")
        src, dst = branches.get(h.src_branch), branches.get(h.dst_branch)
        if src is None or dst is None:
            errors.append(f"{name} unknown handoff branch")
            continue
        if src.engine.engine_id == dst.engine.engine_id:
            errors.append(f"{name} self-handoff")
        if ((h.src_engine_id, h.src_queue_id, h.src_cmdbuf_id)
                != (src.engine.engine_id, src.queue_id, src.cmdbuf_id)
                or (h.dst_engine_id, h.dst_queue_id, h.dst_cmdbuf_id)
                != (dst.engine.engine_id, dst.queue_id, dst.cmdbuf_id)):
            errors.append(f"{name} handoff endpoint does not match branch placement")
        direction = _DIRECTIONS.get((src.role, dst.role))
        if apple:
            _check_apple_coherency(h, direction, errors)
        if direction in (HandoffDirection.GPU_TO_CPU, HandoffDirection.CPU_TO_GPU):
            directions.add(direction)
            cpu_gpu.append((src, dst))

    for event, group in signals.items():
        for a, b in pairwise(sorted(group, key=lambda h: h.event_value)):
            if a.event_value == b.event_value:
                errors.append(f"{event} duplicate event value {a.event_value} (ABA)")
            elif a.signal_order == b.signal_order or not _signal_precedes(a, b, parents):
                errors.append(f"{event} event values must be strictly increasing in causal signal order")
    if len(directions) == 2:
        # Unrelated accelerator queues cannot make a ping-pong independent.
        if any(a.queue_id == b.queue_id or a.cmdbuf_id == b.cmdbuf_id for a, b in cpu_gpu):
            errors.append("bidirectional GPU/CPU handoffs require independent queues and command buffers")


def verify_unison_schedule(
    schedule: UnisonSchedule, *, strict: bool = True,
) -> UnisonVerificationReport:
    """Check placement, event liveness and isolation before pricing any candidate."""
    errors: list[str] = []
    if not _name(schedule.schedule_id) or not _name(schedule.target_arch):
        errors.append("invalid schedule_id or target_arch")
    for name in ("baseline_us", "zero_handoff_makespan_us", "replay_us", "noise_us",
                 "two_engine_replay_us", "per_hop_handoff_us"):
        value = getattr(schedule, name)
        if value is None and name in ("two_engine_replay_us", "per_hop_handoff_us"):
            continue
        if not _duration(value):
            errors.append(f"{name} must be finite and nonnegative")
    _check_isolation(schedule, schedule.schedule_id, errors)
    branches = {b.branch_id: b for b in schedule.branches}
    _check_branches(schedule, branches, errors)
    parents = _check_liveness(schedule, errors)
    _check_handoffs(schedule, branches, parents, errors)
    for i, protocol in enumerate(schedule.ring_protocols):
        try:
            verify_ring_credits(protocol)
        except ValueError as exc:
            errors.append(f"ring {i} credit violation ({exc})")
    digest = compute_schedule_digest(schedule)
    if digest != schedule.schedule_digest:
        errors.append("schedule_digest mismatch")
    if strict and errors:
        raise UnisonVerificationError(tuple(errors))
    return UnisonVerificationReport(
        not errors, tuple(errors), _RULES, len({b.queue_id for b in schedule.branches}),
        len({b.cmdbuf_id for b in schedule.branches}), digest,
    )


_Latencies = Mapping[tuple[str, str] | str, float]


def _measured_price(schedule: UnisonSchedule, h: UnisonHandoff) -> float | None:
    price = h.measured_handoff_us
    if price is None:
        price = schedule.per_hop_handoff_us
    return None if price is None else _checked_us(price * h.hops)


def _handoff_edges(schedule: UnisonSchedule, graph: ResourceFabricGraph,
                   latencies: _Latencies) -> Iterable[SyncEdge]:
    main = graph.main_tier()
    # Graphs expose combined read/write throughput for an unmeasured cast or copy.
    fabric = FabricSpec(main.full_hit_bytes, graph.bus.cap_gbs, graph.bus.joint_eff,
                        graph.bus.marginal_conc_kappa, (1.0,), main.rw_gbs, 0.0)
    for h in schedule.handoffs:
        cost = _measured_price(schedule, h)
        if cost is None:
            pair = h.src_engine_id, h.dst_engine_id
            link = graph.link(*pair)
            latency = latencies.get(h.handoff_id, latencies.get(pair))
            if latency is not None:
                link = HandoffLink(*pair, latency, latency, link is None or link.zero_copy)
            if link is None:
                raise ValueError(f"missing directed handoff price for {pair}")
            cost = h.hops * estimate_handoff_us(
                fabric, link, ((h.handoff_bytes, h.cast_or_copy),), asynchronous=h.asynchronous,
            )
        yield SyncEdge(h.src_branch, h.dst_branch, h.scope, "handoff", cost)


def _engine_count(schedule: UnisonSchedule) -> int:
    return len({b.engine.engine_id for b in schedule.branches})


def evaluate_unison_plan(
    schedule: UnisonSchedule, fabric_graph: ResourceFabricGraph, *,
    noise_us: float | None = None, link_latencies_us: _Latencies | None = None,
) -> tuple[UnisonAdmissionResult, TimelineEvalReport]:
    """Replay with and without boundary latency on the same contended fabric.

    Complete per-hop measurements take precedence over link-only latencies.
    Latencies can be keyed by handoff ID or directed engine pair, in that order.
    """
    verify_unison_schedule(schedule)
    nodes = []
    for i, b in enumerate(schedule.branches):
        engine = b.engine.engine_id
        if fabric_graph.engine(engine).kind != b.engine.kind:
            raise ValueError(f"fabric engine kind mismatch for {engine}")
        nodes.append(TimelineNode(
            b.branch_id, i, engine, engine, b.queue_id, b.cmdbuf_id, b.program_order,
            solo_compute_us=b.solo_us, dram_bytes=b.dram_bytes, sram_bytes=b.sram_bytes,
            wipes_on_exit=b.wipes_scratch_on_exit,
        ))
    program = tuple(SyncEdge(src, dst, Scope.DEVICE, "data")
                    for src, dst in _program_edges(schedule.branches))
    handoffs = tuple(_handoff_edges(schedule, fabric_graph, link_latencies_us or {}))
    timeline = TimelineGraph(tuple(nodes), program + handoffs, label=schedule.schedule_id)
    replay = evaluate_timeline(timeline, fabric_graph, mode="unison")
    zero = replay
    if replay.handoff_overhead_us:
        edges = program + tuple(replace(edge, handoff_us=0.0) for edge in handoffs)
        zero = evaluate_timeline(replace(timeline, edges=edges), fabric_graph, mode="zero_handoff")
    result = admit_unison(
        (b.solo_us for b in schedule.branches), zero.makespan_us, (replay.handoff_overhead_us,),
        replay.makespan_us, schedule.baseline_us,
        noise_us=schedule.noise_us if noise_us is None else noise_us,
        two_engine_replay_us=schedule.two_engine_replay_us, num_engines=_engine_count(schedule),
    )
    return result, replay


def select_unison_schedule(
    candidates: Iterable[UnisonSchedule], *, baseline_us: float,
    two_engine_replay_us: float | None = None, strict_verify: bool = True,
) -> tuple[UnisonSchedule | None, UnisonAdmissionResult]:
    """Rank verified cached replays, keeping the baseline on a tie.

    Without a fabric each crossing needs a recorded price. An unpriced
    candidate cannot establish the overlap margin. A faster admitted GPU/CPU
    candidate tightens the supplied third-engine comparison.
    """
    _checked_us(baseline_us)
    if two_engine_replay_us is not None:
        _checked_us(two_engine_replay_us)
    verified = []
    for schedule in candidates:
        if verify_unison_schedule(schedule, strict=strict_verify).passed:
            verified.append(schedule)

    best = None
    fastest_pair = None
    reason = "no verified candidates"
    for schedule in sorted(verified, key=_engine_count):
        costs = []
        for h in schedule.handoffs:
            price = _measured_price(schedule, h)
            if price is None:
                reason = "missing handoff price"
                break
            costs.append(price)
        if len(costs) != len(schedule.handoffs):
            continue
        count = _engine_count(schedule)
        pair = two_engine_replay_us if two_engine_replay_us is not None else schedule.two_engine_replay_us
        if pair is not None and fastest_pair is not None:
            pair = min(pair, fastest_pair)
        result = admit_unison(
            (b.solo_us for b in schedule.branches), schedule.zero_handoff_makespan_us,
            costs, schedule.replay_us, baseline_us, noise_us=schedule.noise_us,
            two_engine_replay_us=pair, num_engines=count,
        )
        if (count == 2 and result.admitted
                and {b.role for b in schedule.branches} == {EngineRole.GPU, EngineRole.CPU_SME2}):
            if fastest_pair is None or schedule.replay_us < fastest_pair:
                fastest_pair = schedule.replay_us
        key = (not result.admitted, schedule.replay_us, schedule.schedule_digest)
        if best is None or key < best[0]:
            best = key, schedule, result
    if best is None:
        return None, UnisonAdmissionResult(False, reason, 0.0, 0.0, 0.0, baseline_us, baseline_us, 1.0)
    _, schedule, result = best
    return (schedule if result.admitted else None), result
