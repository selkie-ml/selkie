"""Concurrent serving over caller-owned Metal sessions and injected auxiliary engines."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
from operator import index
from threading import Event, Lock, local
from time import monotonic_ns
from typing import Literal

from ...hw_knowledge import reference_hw_knowledge
from ...runtime.credit_kkt import allocate_ragged_trees
from ...runtime.types import SpecCurve
from ...runtime.unified_serving import (
    EngineWipeStatus, ServingTickPlan, TickExecutionResult, UnifiedTeardownError, UnifiedWholeChipServer,
)
from ...runtime.whole_chip_conc import (
    EngineClass, WholeChipFabric, attach_aux_engines, fabric_from_hardware_knowledge,
)
from ...speculate.tier0 import Tier0Speculator
from ...target import M5U_CHIP_BW_GBS, M5U_GPU_PORT_BW_GBS
from .whole_m5u_pipeline import Cohorts, EngineOutput


def default_m5u_whole_chip_fabric(
    *, gpu_port_bw_gbs: float = M5U_GPU_PORT_BW_GBS, chip_bw_gbs: float = M5U_CHIP_BW_GBS,
    gpu_units: int = 80, cpu_bw_gbs: float = 465.0, cpu_units: int = 12,
    accel_bw_gbs: float = 305.0, accel_units: int = 2,
) -> WholeChipFabric:
    base = fabric_from_hardware_knowledge(
        reference_hw_knowledge("m5_ultra_80c"), gpu_port_bw_gbs=gpu_port_bw_gbs,
        gpu_units=gpu_units,
    )
    return attach_aux_engines(replace(base, chip_bw_gbs=chip_bw_gbs),
                              cpu_bw_gbs, cpu_units, accel_bw_gbs, accel_units)


def _get(source, name, default=None):
    return source.get(name, default) if isinstance(source, Mapping) else getattr(source, name, default)


def _quarantined(source) -> bool:
    for name in ("quarantine_triggered", "quarantined", "is_quarantined"):
        flag = _get(source, name, False)
        if callable(flag):
            flag = flag()
        if flag:
            return True
    return False


def _live_resources(receipt, info, role: str, session=None) -> dict[str, int]:
    # A session-local zero must never mask a device-wide leak.
    bridge_keys = ("live_iosurfaces", "live_events", "live_models")
    expected = bridge_keys if role == "accel" else ("live_episodes",)
    live = dict.fromkeys(expected, -1)
    for key in ("live_episodes", *bridge_keys, "live_buffers", "outstanding_waits",
                "unsatisfied_gpu_waits", "ane_temp_dirs_remaining"):
        counts = [index(v) for v in (_get(receipt, key), _get(info, key), _get(session, key)) if v is not None]
        if counts:
            live[key] = max(counts, key=abs)
    return live


def _wipe_status(receipt, role: str, engine_id: str, info=None, *, metal4=False, session=None) -> EngineWipeStatus:
    count = index(_get(receipt, "allocation_count", -1))
    verified = _get(receipt, "verified_zero", _get(receipt, "wipe_verified", False))
    size = _get(receipt, "wiped_bytes")
    slots = _get(receipt, "wiped_slots", ())
    wiped = len(slots) if metal4 else _get(receipt, "wiped_allocation_count", 0) or count
    expected_bytes = _get(receipt, "allocated_bytes", _get(receipt, "expected_wipe_bytes", 0))
    coverage = (type(size) is int and type(wiped) is int and wiped > 0 and size > wiped
                and type(expected_bytes) is int and 0 <= expected_bytes <= size
                and (metal4 or count in (0, wiped)) and len(set(slots)) == len(slots))
    if role == "accel":
        temp = _get(receipt, "temp_wipe_status")
        coverage = (coverage and type(temp) is int and temp == 0
                    and _get(info, "temp_wipe_status", 0) == 0
                    and not _get(receipt, "cleanup_errors") and not _get(info, "cleanup_errors"))
    status = EngineWipeStatus(
        engine_role=role, engine_id=engine_id,
        verified_zero=verified is True and count >= 0 and coverage,
        verify_zero_status=index(_get(receipt, "verify_zero_status", _get(receipt, "verify_zero_u64", 1))),
        residency_detached=_get(receipt, "residency_detached") is True,
        allocation_count=(count if count >= 0 else 1) if metal4 else 0,
        wiped_allocation_count=max(0, wiped),
        live_resources=_live_resources(receipt, info, role, session), wiped_bytes=size if type(size) is int else 0,
        quarantined=_quarantined(receipt) or _quarantined(info),
    )
    # Only Metal4 reports remaining allocations. Other receipts count wiped buffers.
    if not metal4 and not status.clean:
        return replace(status, allocation_count=max(1, count))
    return status


def wipe_status_from_metal4(receipt, *, engine_id="gpu", live_episodes=0,
                            quarantined=False) -> EngineWipeStatus:
    return _wipe_status(receipt, "gpu", engine_id,
                        dict(live_episodes=live_episodes, quarantined=quarantined), metal4=True)


def wipe_status_from_multi_cb(receipt, *, engine_id="gpu", device_info=None) -> EngineWipeStatus:
    return _wipe_status(receipt, "gpu", engine_id, device_info)


def wipe_status_from_ane_bridge(receipt, *, engine_id="accel", device_info=None) -> EngineWipeStatus:
    return _wipe_status(receipt, "accel", engine_id, device_info)


def wipe_status_from_cpu_sme(receipt, *, engine_id="cpu", live_episodes=0,
                             quarantined=False) -> EngineWipeStatus:
    return _wipe_status(receipt, "cpu", engine_id,
                        dict(live_episodes=live_episodes, quarantined=quarantined))


@dataclass(frozen=True, slots=True)
class M5UEngineTeardownReport:
    gpu: EngineWipeStatus | None
    accel: EngineWipeStatus | None
    cpu: EngineWipeStatus | None
    speculator_wiped: bool
    speculator_verified_zero: bool
    speculator_wiped_bytes: int
    statuses: tuple[EngineWipeStatus, ...]
    all_clean: bool
    speculator_error: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _timed(fn: Callable[[], object]) -> tuple[object, dict]:
    start = monotonic_ns()
    value = fn()
    end = monotonic_ns()
    return value, dict(start_ns=start, end_ns=end, ms=(end - start) / 1e6)


# A late native completion cannot establish safe reuse. Pin the entire ownership
# graph until process exit, including sessions held only by submitted closures.
_QUARANTINE = []
_WORKER = local()


class WholeM5UServingRuntime:
    """Serialize lifecycle operations while running each tick's callbacks in parallel.

    Callbacks take no arguments and must drain their submitted work before returning.
    The runtime closes drained sessions and pins uncertain owners until exit.
    Workers may observe cancelled to stop early. No engine may publish directly.
    """

    def __init__(
        self, server: UnifiedWholeChipServer | None = None, *, gpu_session=None,
        gpu_receipt_kind: Literal["metal4", "multi_cb", "custom"] = "multi_cb",
        gpu_device_info_fn=None, gpu_close_fn=None, ane_bridge=None, cpu_runner=None,
        cpu_session=None, speculator: Tier0Speculator | None = None,
    ):
        if gpu_receipt_kind not in ("metal4", "multi_cb", "custom"):
            raise ValueError("invalid GPU receipt kind")
        self.server = server or UnifiedWholeChipServer(default_m5u_whole_chip_fabric())
        self.gpu_session = gpu_session
        self.gpu_receipt_kind = gpu_receipt_kind
        self.gpu_device_info_fn = gpu_device_info_fn
        self.gpu_close_fn = gpu_close_fn
        self.ane_bridge = ane_bridge
        self.cpu_runner = cpu_runner
        self.cpu_session = cpu_session
        self.speculator = speculator
        self.quarantined = False
        self.last_teardown: M5UEngineTeardownReport | None = None
        self._lifecycle = Lock()
        self.state = "IDLE"
        self.state_history = deque([self.state], maxlen=64)
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="whole-m5")
        self.cancelled = Event()
        self.cohorts = Cohorts()

    def _transition(self, state):
        self.state = state
        self.state_history.append(state)

    def _check_caller(self):
        if getattr(_WORKER, "runtime", None) is self:
            raise RuntimeError("worker lifecycle re-entry")

    def set_cohorts(self, roots, initial=None):
        self._check_caller()
        pair = Cohorts(roots, initial)
        with self._lifecycle:
            if self.state != "IDLE":
                raise RuntimeError("runtime busy")
            self.cohorts = pair

    def _admitted(self, plan, slot, callback, chunk_id=None):
        kind = EngineClass.OOO_CPU if slot == "host_bg" else EngineClass.DMA_ACCEL
        engines = {e.engine_id for e in self.server.fabric.engines if e.engine_class == kind}
        matches = [c for c in plan.bg_plans if c.slot_kind == slot and c.engine_id in engines
                   and c.demand.engine_id == c.engine_id and c.chunk_id
                   and c.engine_id == getattr(callback, "engine_id", c.engine_id)
                   and c.chunk_id == getattr(callback, "chunk_id", c.chunk_id)
                   and (chunk_id is None or chunk_id == c.chunk_id)]
        if len(matches) != 1:
            return None
        return matches[0]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        report = self.close_all()
        if not report.all_clean and not isinstance(exc, UnifiedTeardownError):
            raise UnifiedTeardownError("Serving teardown failed", original_error=exc,
                                       wipe_statuses=report.statuses) from exc

    def run_tick(
        self, plan: ServingTickPlan, *, gpu_fn: Callable[[], object], ane_inputs=None,
        ane_depth: int = 4, cpu_fn: Callable[[], object] | None = None,
        tier0_root: int | None = None, kkt_curves: Sequence[SpecCurve] | None = None,
        kkt_row_budget: int = 64, timeout_s: float = 30.0,
        cpu_chunk_id: str | None = None, ane_chunk_id: str | None = None,
    ) -> dict:
        """Return callback outputs, per-engine intervals and their common overlap.

        Relative timeouts below 2 ms still expire at the requested instant.
        The lifecycle budget has a 2 ms minimum for worker notification and
        cancellation. Absolute deadlines on the coarse APIs have no minimum.
        """
        def cpu_work():
            value = cpu_fn() if cpu_fn is not None else None
            candidates = trees = None
            if tier0_root is not None:
                if self.speculator is None:
                    raise ValueError("tier0_root requires a speculator")
                candidates = self.speculator.candidates(tier0_root)
            if kkt_curves is not None:
                trees = allocate_ragged_trees(kkt_curves, kkt_row_budget)
            return value, candidates, trees

        def reserve():
            work = {"gpu": gpu_fn}
            if ane_inputs is not None and self._admitted(plan, "accel_bg", ane_inputs, ane_chunk_id):
                bridge = self.ane_bridge
                waits = getattr(bridge, "max_unsatisfied_gpu_waits", 0)
                mode = getattr(getattr(bridge, "mode", None), "value", None)
                allowed = ((waits == 1 and mode == "burst_d4_autonomous")
                           or (waits == 0 and getattr(bridge, "placement", None) == "dual_unbound"))
                if getattr(bridge, "lanes", 0) != 2 or type(waits) is not int or not allowed:
                    raise ValueError("expected a two-lane autonomous engine")
                inputs = list(ane_inputs)
                work["ane"] = lambda: bridge.run_autonomous_burst(inputs, depth=ane_depth)
            if ((cpu_fn is not None or tier0_root is not None or kkt_curves is not None)
                    and self._admitted(plan, "host_bg", cpu_fn, cpu_chunk_id)):
                work["cpu"] = cpu_work
            return work

        def publish(result):
            cpu, candidates, trees = result.get("cpu", (None, None, None))
            result.update(cpu=cpu, ane=result.get("ane"), tier0_candidates=candidates, kkt_plan=trees)
            return result

        return self._execute(plan, reserve, publish, timeout_s=timeout_s)

    def _invoke(self, fn):
        _WORKER.runtime = self
        try:
            return _timed(fn)
        except BaseException:
            self.cancelled.set()
            raise
        finally:
            del _WORKER.runtime

    def _execute(self, plan, reserve, publish, *, deadline_ns=None, timeout_s=None):
        self._check_caller()
        with self._lifecycle:
            if self.state != "IDLE" or self.quarantined:
                raise RuntimeError("busy, closed or quarantined serving runtime")
            self._transition("RESERVED")
        futures = {}
        work = {}
        try:
            if self.server.quarantined or plan.max_unsatisfied_gpu_waits > 1:
                raise ValueError("quarantined server or excessive GPU waits")
            work = reserve()
            if not all(callable(fn) for fn in work.values()):
                raise ValueError("expected engine callbacks")
            start = monotonic_ns()
            drain_reserve = 0
            if timeout_s is not None:
                budget = int(timeout_s * 1e9)
                if budget <= 0:
                    raise TimeoutError("expired serving deadline")
                drain_reserve = max(0, 2_000_000 - budget)
                deadline_ns = start + budget + drain_reserve
            if start >= deadline_ns:
                raise TimeoutError("expired serving deadline")
            self._transition("RUNNING")
            # One active tick, one submission per engine, at most three outstanding.
            for name, fn in work.items():
                if self.cancelled.is_set():
                    break
                if monotonic_ns() >= deadline_ns:
                    raise TimeoutError("serving deadline during submission")
                futures[name] = self._pool.submit(self._invoke, fn)
            remaining = max(0, deadline_ns - monotonic_ns() - drain_reserve)
            done, pending = wait(futures.values(), remaining / 1e9, return_when=FIRST_EXCEPTION)
            self._transition("DRAINING")
            for future in done:
                future.result()
            if pending or monotonic_ns() + drain_reserve > deadline_ns:
                raise TimeoutError("serving tick timed out")
            values, timings = {}, {}
            for name, future in futures.items():
                values[name], timings[name] = future.result()
            overlap = 0
            if len(timings) > 1:
                overlap = (min(t["end_ns"] for t in timings.values())
                           - max(t["start_ns"] for t in timings.values()))
            result = publish(dict(values, tick_id=plan.tick_id, timings=timings,
                                  union_ms=(monotonic_ns() - start) / 1e6,
                                  overlap_ms=max(0, overlap) / 1e6))
        except BaseException as exc:
            self.cancelled.set()
            self._transition("FAILED")
            pending = [f for f in futures.values() if not f.done()]
            if pending:
                remaining = max(0, deadline_ns - monotonic_ns())
                if remaining:
                    wait(pending, remaining / 1e9)
            uncertain = any(not f.done() or f.cancelled() or
                            (f.exception() is not None and f.exception() is not exc)
                            for f in futures.values())
            if uncertain:
                self._pool.shutdown(wait=False, cancel_futures=True)
                self.server.quarantined = self.quarantined = True
                _QUARANTINE.append((self, work, futures))
                failed = EngineWipeStatus.failed("runtime", "undrained", exc)
                report = M5UEngineTeardownReport(None, None, None, False, False, 0, (failed,), False)
                with self._lifecycle:
                    self.last_teardown = report
                    self._transition("QUARANTINED")
            else:
                report = self._close_drained()
            raise UnifiedTeardownError("Serving tick failed", original_error=exc,
                                       wipe_statuses=report.statuses) from exc
        with self._lifecycle:
            self._transition("IDLE")
        return result

    def run_prefill_decode(self, plan, *, prefill, decode, deadline_ns):
        """Run independent zero-argument engines. EngineOutput carries per-job credit."""
        return self._coarse(plan, prefill, decode, deadline_ns, speculative=False)

    def run_verify_draft(self, plan, *, verify, draft, deadline_ns):
        """Call verify(root, sealed_suffix) and draft(other_root) on separate workers."""
        return self._coarse(plan, verify, draft, deadline_ns, speculative=True)

    def _coarse(self, plan, primary, background, deadline_ns, *, speculative):
        def reserve():
            if len(plan.bg_plans) != 1 or plan.primary.demand is None:
                raise ValueError("expected a primary and one admitted background chunk")
            chunk = plan.bg_plans[0]
            if not self._admitted(plan, chunk.slot_kind, background):
                raise ValueError("background engine or chunk mismatch")
            name = "cpu" if chunk.slot_kind == "host_bg" else "ane"
            if not speculative:
                return {"gpu": primary, name: background}
            left, right, sealed = self.cohorts.snapshot()
            if (sealed.cohort, sealed.version) != (left.cohort, left.version):
                # Never hand the verifier a stale KV handle.
                return {"gpu": lambda: sealed, name: lambda: background(right)}
            return {"gpu": lambda: primary(left, sealed), name: lambda: background(right)}

        def publish(result):
            chunk = plan.bg_plans[0]
            name = "cpu" if chunk.slot_kind == "host_bg" else "ane"
            accepted, prefilled = {}, {}
            if speculative:
                checked = result.pop("gpu")
                pair, verdict = self.cohorts.resolve(checked, result.pop(name))
                # A stale or rejected suffix must not escape through the raw callback results.
                n = len(verdict["emitted"])
                result["gpu"] = replace(checked, tokens=checked.tokens[:n], kv=checked.kv[:n]) if n else None
                result[name] = pair.pending
                result.update(verdict)
                if verdict["emitted"]:
                    accepted[verdict["cohort"]] = len(verdict["emitted"])
            else:
                for key, counts in (("gpu", prefilled), (name, accepted)):
                    if isinstance(result[key], EngineOutput):
                        counts.update(result[key].tokens)
                        result[key] = result[key].value
                if accepted.keys() & prefilled.keys():
                    raise ValueError("prefill and decode require independent requests")
            primary_ms = result["timings"]["gpu"]["ms"]
            union = result["union_ms"]
            serial = plan.predicted_serial_ms
            receipt = TickExecutionResult(plan.tick_id, primary_ms, union, serial,
                                          primary_ms / plan.primary.demand.solo_ms, serial / union,
                                          accepted, prefilled, (chunk.chunk_id,),
                                          not result.get("stale_draft", False))
            self.server.record_tick(plan, receipt, plan.now_ms + union)
            if speculative:
                self.cohorts = pair
            return dict(result, receipt=receipt, gpu_waits=0)

        return self._execute(plan, reserve, publish, deadline_ns=deadline_ns)

    def _close_gpu(self) -> EngineWipeStatus:
        receipt = self.gpu_close_fn() if self.gpu_close_fn is not None else self.gpu_session.close()
        info = self.gpu_device_info_fn() if self.gpu_device_info_fn is not None else self.gpu_session
        if self.gpu_receipt_kind == "custom":
            if not isinstance(receipt, EngineWipeStatus):
                raise TypeError("custom GPU close must return EngineWipeStatus")
            live = dict(receipt.live_resources)
            for name, count in _live_resources(live, info, "gpu").items():
                live[name] = max(live.get(name, 0), count, key=abs)
            return replace(receipt, live_resources=live, quarantined=receipt.quarantined or _quarantined(info))
        # Direct Metal receipts count remaining allocations. The session owns
        # the episode count even when a separate device snapshot is supplied.
        metal4 = self.gpu_receipt_kind == "metal4"
        return _wipe_status(receipt, "gpu", self.server.primary_engine_id, info,
                            metal4=metal4, session=self.gpu_session if metal4 else None)

    def _close_cpu(self) -> EngineWipeStatus:
        runner = self.cpu_runner
        if self.cpu_session is not None:
            receipt = self.cpu_session.close()
            if runner is None:
                runner = getattr(self.cpu_session, "runner", None)
        else:
            # A borrowed runner without a session must already be idle.
            idle = getattr(runner, "_episode", None) is None
            receipt = dict(verified_zero=idle, verify_zero_status=int(not idle),
                           residency_detached=idle, allocation_count=0)
        return wipe_status_from_cpu_sme(receipt, quarantined=_quarantined(runner),
                                        live_episodes=int(getattr(runner, "_episode", None) is not None))

    def close_all(self) -> M5UEngineTeardownReport:
        """Attempt every close independently and cache even a failed report."""
        with self._lifecycle:
            self._check_caller()
            if self.last_teardown is not None:
                return self.last_teardown
            if self.state != "IDLE":
                raise RuntimeError("serving runtime busy")
            self._transition("CLOSING")
        return self._close_drained()

    def _close_drained(self):
        self._pool.shutdown(wait=True)
        self.cohorts = Cohorts()

        def attempt(role, engine_id, close):
            try:
                return close()
            except BaseException as exc:
                return EngineWipeStatus.failed(role, engine_id, exc)

        gpu = accel = cpu = None
        if self.gpu_session is not None or self.gpu_close_fn is not None:
            gpu = attempt("gpu", self.server.primary_engine_id, self._close_gpu)
        if self.ane_bridge is not None:
            accel = attempt("accel", "accel", lambda: wipe_status_from_ane_bridge(
                self.ane_bridge.close(), device_info=self.ane_bridge))
        if self.cpu_session is not None or self.cpu_runner is not None:
            cpu = attempt("cpu", "cpu", self._close_cpu)

        wiped = verified = False
        size = 0
        error = ""
        if self.speculator is not None:
            try:
                proof = self.speculator.wipe()
                wiped = True
                size = index(proof.wiped_bytes)
                verified = size > 0 and proof.all_zero is True and proof.cross_episode_matches == 0
                if not verified:
                    error = "speculator zero verification failed"
            except BaseException as exc:
                error = EngineWipeStatus.failed("speculator", "speculator", exc).detail
        statuses = tuple(s for s in (gpu, accel, cpu) if s is not None)
        clean = (bool(statuses) and all(s.clean and s.wiped_bytes > 0 for s in statuses)
                 and (self.speculator is None or verified))
        if not clean:
            self.server.quarantined = self.quarantined = True
        with self._lifecycle:
            self.last_teardown = M5UEngineTeardownReport(
                gpu, accel, cpu, wiped, verified, size, statuses, clean, error,
            )
            self._transition("CLOSED" if clean else "QUARANTINED")
        return self.last_teardown
