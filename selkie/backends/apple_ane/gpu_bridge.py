"""Episode-scoped GPU/ANE execution with one outstanding GPU wait.

Inputs are packed FP16 buffers. Writable inputs are consumed when scrub is enabled. The bridge owns the mutable output
buffers and zeros them at close. Consume them within the context manager.
"""
import atexit
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading

import numpy as np

from ..base import WipeReceipt
from .build_ext import _require_platform, build_command as _ane_build_command
from .mil_emit import MilArtifact
from .mil_verify import verify_package


_NAME = "_selkie_ane_gpu_bridge"
_SOURCE = Path(__file__).with_name("gpu_bridge_ext.cpp").resolve()
_OWNER_PID = os.getpid()
_BUILD_LOCK = threading.Lock()
_SINGLE_WAIT = threading.Lock()
_ZERO_CHUNK = memoryview(bytes(4096))


def _zero_buffer_inplace(buf):
    try:
        if isinstance(buf, np.ndarray):
            buf.fill(0)
        else:
            view = memoryview(buf).cast("B")
            for start in range(0, len(view), len(_ZERO_CHUNK)):
                chunk = view[start:start + len(_ZERO_CHUNK)]
                chunk[:] = _ZERO_CHUNK[:len(chunk)]
        return True
    except BaseException:
        return False


def _verify_buffer_zero(buf):
    try:
        if isinstance(buf, np.ndarray):
            return not np.any(buf)
        view = memoryview(buf).cast("B")
        for start in range(0, len(view), len(_ZERO_CHUNK)):
            chunk = view[start:start + len(_ZERO_CHUNK)]
            if chunk != _ZERO_CHUNK[:len(chunk)]:
                return False
        return True
    except BaseException:
        return False


def build_command(output, *, source=_SOURCE, python_include=None):
    command = _ane_build_command(output, source=source, python_include=python_include)
    return command + ["-framework", "Metal"]


@lru_cache(maxsize=1)
def _extension():
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or sys.implementation.name != "cpython" or not shutil.which("xcrun")
            or int(platform.mac_ver()[0].split(".")[0] or 0) < 15):
        return None, "GPU/ANE bridge requires arm64 macOS 15+, CPython and xcrun"
    try:
        with tempfile.TemporaryDirectory(prefix="selkie_ane_gpu_") as tmp:
            output = Path(tmp, _NAME + sysconfig.get_config_var("EXT_SUFFIX"))
            result = subprocess.run(build_command(output), capture_output=True, text=True,
                                    env=dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp),
                                    timeout=90)
            if result.returncode:
                return None, result.stderr[-8000:]
            spec = importlib.util.spec_from_file_location(_NAME, output)
            if spec is None or spec.loader is None:
                return None, "Missing CPython extension loader"
            ext = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ext)
            atexit.register(ext._shutdown)
            return ext, None
    except (OSError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
        return None, str(exc)


def _check_process():
    if os.getpid() != _OWNER_PID:
        raise RuntimeError("GPU/ANE bridge inherited across fork")


def load_ane_gpu_bridge_ext():
    _require_platform()
    _check_process()
    with _BUILD_LOCK:
        ext, reason = _extension()
    if ext is None:
        raise RuntimeError(reason)
    return ext


def ane_gpu_bridge_available() -> bool:
    try:
        info = load_ane_gpu_bridge_ext().device_info()
        return bool(info["has_ane"] and not info["quarantined"])
    except RuntimeError:
        return False


class BridgeMode(str, Enum):
    SINGLE_SHOT_PREARMED = "single_shot_prearmed"
    BURST_D4_AUTONOMOUS = "burst_d4_autonomous"


@dataclass(frozen=True, slots=True)
class AneGpuWipeReceipt(WipeReceipt):
    live_models: int = 0
    live_iosurfaces: int = 0
    live_events: int = 0
    temp_files_wiped: int = 0
    temp_wipe_status: int = 0
    wiped_allocation_count: int = 0


def _check_options(lanes, depth, scrub, max_unsatisfied_gpu_waits):
    if type(max_unsatisfied_gpu_waits) is not int or max_unsatisfied_gpu_waits != 1:
        raise ValueError("max_unsatisfied_gpu_waits must be 1")
    if type(lanes) is not int or lanes not in (1, 2):
        raise ValueError("expected one or two ANE lanes")
    if type(depth) is not int or not 1 <= depth <= 4 or type(scrub) is not bool:
        raise ValueError("expected depth 1 to 4 and a boolean scrub flag")


class AneGpuBridge:
    """Borrow native programs until close. Use compile_and_arm_mil for owned programs."""

    def __init__(self, programs, *, mode=BridgeMode.SINGLE_SHOT_PREARMED,
                 depth=4, scrub=True, max_unsatisfied_gpu_waits=1, ext=None):
        _require_platform()
        _check_process()
        programs = tuple(programs)
        _check_options(len(programs), depth, scrub, max_unsatisfied_gpu_waits)
        self._programs = programs
        self.scrub = scrub
        self.mode = BridgeMode(mode)
        self.lanes = len(programs)
        self.depth = depth
        self.max_unsatisfied_gpu_waits = max_unsatisfied_gpu_waits
        self.spatial_bucket = None
        self.receipt = None
        self._ticket = None
        self._vtable_exported = False
        self._lock = threading.Lock()
        self._outputs = []
        self._wipe_failed = False
        self._resources = ExitStack()
        self._unload_receipts = []
        self._ext = ext if ext is not None else load_ane_gpu_bridge_ext()
        self._bridge = self._ext.open_bridge(programs, depth=depth, scrub=scrub)

    @property
    def closed(self):
        return self._bridge is None

    def _check(self, mode):
        if self.closed:
            raise RuntimeError("GPU/ANE bridge is closed")
        if self._vtable_exported:
            raise RuntimeError("GPU/ANE bridge is reserved by a native engine")
        if self.mode != mode:
            raise ValueError(f"operation requires {mode.value}")

    def __enter__(self):
        _check_process()
        self._check(self.mode)
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        # A dropped armed bridge must drain before another GPU wait can start.
        if getattr(self, "_bridge", None) is not None and os.getpid() == _OWNER_PID:
            if self._vtable_exported:
                # The capsule retains the native bridge through its final fence.
                self._wipe_outputs()
            else:
                self.close()

    def _wipe_outputs(self):
        outputs_zero = not self._wipe_failed
        for buf in self._outputs:
            outputs_zero &= _zero_buffer_inplace(buf)
            outputs_zero &= _verify_buffer_zero(buf)
        if outputs_zero:
            self._outputs.clear()
        return outputs_zero

    def _own_many(self, outputs):
        # Publication transfers the entire batch, including any buffers we
        # haven't reached when a conversion or view allocation fails.
        buffers = outputs
        try:
            buffers = list(outputs)
            for i, buf in enumerate(buffers):
                if isinstance(buf, bytes):
                    buffers[i] = bytearray(buf)
            start = len(self._outputs)
            self._outputs.extend(buffers)
            for i, buf in enumerate(buffers, start):
                # A live export prevents resizing before the episode wipe.
                self._outputs[i] = np.frombuffer(buf, dtype=np.uint8)
            return buffers
        except BaseException:
            for buf in buffers:
                if not isinstance(buf, bytes):
                    self._wipe_failed |= not (_zero_buffer_inplace(buf) & _verify_buffer_zero(buf))
            raise

    def _own(self, output):
        return self._own_many([output])[0]

    def arm_single_shot(self, lane, input_bytes):
        _check_process()
        with self._lock:
            self._check(BridgeMode.SINGLE_SHOT_PREARMED)
            if type(lane) is not int or not 0 <= lane < self.lanes:
                raise ValueError("invalid ANE lane")
            if not _SINGLE_WAIT.acquire(blocking=False):
                raise RuntimeError("only one unsatisfied GPU wait may be armed")
            try:
                ticket = self._ext.arm_single_shot(self._bridge, lane, input_bytes)
                if type(ticket) is not int or ticket <= 0:
                    raise RuntimeError("invalid native GPU/ANE ticket")
                self._ticket = ticket
                return ticket
            except BaseException:
                _SINGLE_WAIT.release()
                raise

    def _release_ticket(self):
        if self._ticket is not None:
            self._ticket = None
            _SINGLE_WAIT.release()

    def trigger_gpu_roundtrip(self, ticket, *, use_m4_queue=False):
        # Truth conversion may re-enter close(). Check the bridge afterwards.
        use_m4_queue = bool(use_m4_queue)
        _check_process()
        with self._lock:
            self._check(BridgeMode.SINGLE_SHOT_PREARMED)
            if type(ticket) is not int or ticket != self._ticket:
                raise ValueError("stale or foreign GPU/ANE ticket")
            # An uncertain native wait stays reserved until close drains it.
            result = self._ext.trigger_gpu_roundtrip(self._bridge, ticket, use_m4_queue=use_m4_queue)
            self._release_ticket()
            output = result["output_bytes"]
            try:
                result["output_bytes"] = self._own(output)
            except BaseException:
                # Even allocating the single-item list can fail.
                if not isinstance(output, bytes):
                    self._wipe_failed |= not (_zero_buffer_inplace(output) & _verify_buffer_zero(output))
                raise
            return result

    def run_autonomous_burst(self, inputs_list, *, depth=None):
        # Materialize caller iterables outside the bridge lock to prevent
        # re-entrant close() deadlocks when a generator exits or closes.
        items = list(inputs_list)
        _check_process()
        with self._lock:
            self._check(BridgeMode.BURST_D4_AUTONOMOUS)
            depth = self.depth if depth is None else depth
            if type(depth) is not int or not 1 <= depth <= self.depth:
                raise ValueError("invalid burst depth")
            if not _SINGLE_WAIT.acquire(blocking=False):
                raise RuntimeError("cannot burst with an unsatisfied GPU wait")
            try:
                result = self._ext.run_autonomous_burst(self._bridge, items, depth=depth)
            finally:
                _SINGLE_WAIT.release()
            result["outputs"] = self._own_many(result["outputs"])
            return result

    def program_info(self):
        with self._lock:
            self._check(self.mode)
            return tuple(self._ext.program_info(p) for p in self._programs)

    def last_perf_stats(self) -> dict:
        """Return the last completed request's counters, or an empty dict when disabled."""
        _check_process()
        with self._lock:
            self._check(self.mode)
            return self._ext.last_perf_stats(self._bridge)

    def export_engine_vtable(self, inputs_list, depth=4, engine_id="accel",
                             ref_output=None, unload_programs=True):
        """Freeze one burst for exclusive native execution until session close.

        Supply a single packed reference shared by all items or one per item.
        Session close unloads the programs by default, including borrowed ones.
        """
        if type(depth) is not int or not 1 <= depth <= self.depth:
            raise ValueError("invalid burst depth")
        if type(unload_programs) is not bool or type(engine_id) is not str:
            raise ValueError("expected a boolean unload flag and a string engine name")
        items = tuple(inputs_list)
        if ref_output is not None and not isinstance(ref_output, (bytes, bytearray)):
            ref_output = tuple(ref_output)
        _check_process()
        with self._lock:
            self._check(BridgeMode.BURST_D4_AUTONOMOUS)
            if self._wipe_failed or not self._wipe_outputs():
                self._wipe_failed = True
                raise RuntimeError("cannot export after a GPU/ANE output wipe failure")
            cap = self._ext.export_engine_vtable(
                self._bridge, items, depth=depth, engine_id=engine_id,
                ref_output=ref_output, unload_programs=unload_programs)
            self._vtable_exported = True
            return cap

    def vtable_last_stats(self, cap):
        """Read the last native burst and cleanup result, including after close."""
        _check_process()
        return self._ext.vtable_last_stats(cap)

    def close(self) -> AneGpuWipeReceipt:
        _check_process()
        with self._lock:
            unload_error = None
            if not self.closed:
                bridge, self._bridge = self._bridge, None
                raw = None
                try:
                    # Drain before unloading, even when exiting with a pending ticket.
                    with self._resources:
                        raw = self._ext.close_bridge(bridge)
                except RuntimeError as exc:
                    if raw is None:
                        raise
                    # Native unload can fail after close_bridge returned its snapshot.
                    unload_error = exc
                finally:
                    self._release_ticket()
                    outputs_zero = self._wipe_outputs()
                info = self._ext.device_info()
                slots = tuple(raw["wiped_slots"])
                status = raw["verify_zero_status"]
                receipts = self._unload_receipts
                files = (sum(r.get("temp_files_wiped", 0) for r in receipts)
                         if receipts else int(raw.get("temp_files_wiped", 0)))
                temp_status = raw.get("temp_wipe_status", 0) or next(
                    (r["temp_wipe_status"] for r in receipts if r.get("temp_wipe_status")), 0)
                if unload_error is not None and not temp_status:
                    temp_status = info.get("temp_wipe_status", 0)
                    if not temp_status:
                        raise unload_error
                self.receipt = AneGpuWipeReceipt(
                    slots, bool(raw["verified_zero"]) and outputs_zero, raw["residency_detached"],
                    raw["wiped_bytes"], status if outputs_zero else (status or 1),
                    raw.get("allocation_count", len(slots)),
                    raw.get("quarantine_triggered", False) or raw.get("quarantined", False)
                    or info["quarantined"],
                    info["live_models"], info["live_iosurfaces"], info["live_events"],
                    temp_files_wiped=files, temp_wipe_status=temp_status,
                    wiped_allocation_count=raw.get("wiped_allocation_count",
                                                   raw.get("allocation_count", len(slots))))
            receipt = self.receipt
            if (receipt is None or not receipt.wiped_slots or receipt.wiped_bytes <= 0
                    or not receipt.verified_zero or receipt.verify_zero_status != 0
                    or not receipt.residency_detached or receipt.quarantine_triggered
                    or receipt.temp_wipe_status != 0):
                raise RuntimeError("GPU/ANE bridge wipe failed") from unload_error
            return receipt


def compile_and_arm_mil(artifact: MilArtifact, *, mode=BridgeMode.SINGLE_SHOT_PREARMED,
                        lanes=None, depth=4, scrub=True, max_unsatisfied_gpu_waits=1,
                        ext=None, perf_stats_mask: int = 0,
                        perf_stats_mode: str = "readback") -> AneGpuBridge:
    """Open a verified MIL bridge. A nonzero mask enables request counter readback.

    Use perf_stats_mode="attach" to try an explicit performance IOSurface. Single
    shots still need an input to arm a wait.
    """
    mode = BridgeMode(mode)
    if lanes is None:
        lanes = 2 if mode == BridgeMode.BURST_D4_AUTONOMOUS else 1
    _check_options(lanes, depth, scrub, max_unsatisfied_gpu_waits)
    if type(perf_stats_mask) is not int or not 0 <= perf_stats_mask < 2**32:
        raise ValueError("expected an unsigned 32-bit perf_stats_mask")
    if perf_stats_mode not in ("readback", "attach"):
        raise ValueError("expected readback or attach for perf_stats_mode")
    perf_args = (perf_stats_mask, perf_stats_mode) if perf_stats_mask else ()
    verify_package(artifact)
    ext = ext if ext is not None else load_ane_gpu_bridge_ext()
    unload_receipts = []

    def unload(program):
        receipt = ext.unload_program(program)
        if isinstance(receipt, Mapping):
            unload_receipts.append(receipt)

    with ExitStack() as resources:
        programs = []
        for _ in range(lanes):
            program = ext.compile_program(artifact.mil_text, artifact.weight_blob,
                                          artifact.input_shape, artifact.output_shape, *perf_args)
            resources.callback(unload, program)
            programs.append(program)
        bridge = AneGpuBridge(programs, mode=mode, depth=depth, scrub=scrub,
                              max_unsatisfied_gpu_waits=max_unsatisfied_gpu_waits, ext=ext)
        bridge._unload_receipts = unload_receipts
        bridge._resources = resources.pop_all()
        bridge.spatial_bucket = artifact.spatial_bucket
        return bridge


@dataclass(frozen=True, slots=True)
class DraftPlan:
    cpu_cores: int
    ane_lanes: int
    fw_events_per_round: int


@dataclass(frozen=True, slots=True)
class PhaseGatedDraftHelper:
    """Gate a CPU callback and one autonomous dual-lane burst per draft round.

    With a WholeChipFabric, pass the measured primary GPU demand and optional
    cpu and ane WorkloadDemands to plan or run_round. An injected policy may
    instead accept phase, sp and gpu_bw_saturated and return cpu_cores and
    ane_lanes as attributes or mapping keys. The CPU callback must respect
    the supplied core budget and owns its own outputs.
    """

    fabric: object = None
    cpu_cores: int = 12
    fw_events_per_round: int = 2
    per_visit_ping_pong: bool = False

    def __post_init__(self):
        if type(self.cpu_cores) is not int or not 0 <= self.cpu_cores <= 12:
            raise ValueError("CPU work is capped at 12 cores")
        if (self.per_visit_ping_pong or type(self.fw_events_per_round) is not int
                or not 0 <= self.fw_events_per_round <= 2):
            raise ValueError("at most two firmware events per round, no per-visit ping-pong")

    def plan(self, *, phase: str, sp: int, gpu_bw_saturated: bool,
             primary=None, cpu=None, ane=None) -> DraftPlan:
        if type(sp) is not int or sp <= 0 or type(gpu_bw_saturated) is not bool:
            raise ValueError("expected a positive spatial width and boolean GPU saturation")
        cores = 0 if gpu_bw_saturated else self.cpu_cores
        lanes = 2 if self.fw_events_per_round and (not gpu_bw_saturated or sp >= 256) else 0
        decide = getattr(self.fabric, "decide", self.fabric)
        if callable(decide):
            decision = decide(phase=phase, sp=sp, gpu_bw_saturated=gpu_bw_saturated)
            if isinstance(decision, Mapping):
                budget, units = decision["cpu_cores"], decision["ane_lanes"]
            else:
                budget, units = decision.cpu_cores, decision.ane_lanes
            if (type(budget) is not int or budget < 0
                    or type(units) is not int or units not in (0, 1, 2)):
                raise ValueError("invalid fabric CPU or ANE budget")
            cores, lanes = min(cores, budget), lanes if units == 2 else 0
        elif self.fabric is not None:
            from ...runtime.whole_chip_conc import admit_bg_engines

            if primary is None:
                raise ValueError("WholeChipFabric requires a primary GPU demand")
            caps = {e.engine_id: e.unit_cap for e in self.fabric.engines}
            candidates = []
            if cpu is not None and cores:
                cores = min(cores, caps[cpu.engine_id], cpu.threads_or_tgs)
                candidates.append(cpu)
            if ane is not None and lanes and caps[ane.engine_id] >= 2:
                candidates.append(ane)
            admitted = admit_bg_engines(self.fabric, primary, candidates).bg_admitted
            if cpu is None or cpu.engine_id not in admitted:
                cores = 0
            if ane is None or ane.engine_id not in admitted:
                lanes = 0
        # The native burst publishes one GPU-visible event after joining both lanes.
        return DraftPlan(cores, lanes, int(bool(lanes)))

    def run_round(self, bridge, inputs_list, *, phase, sp, gpu_bw_saturated,
                  cpu_work=None, primary=None, cpu=None, ane=None):
        plan = self.plan(phase=phase, sp=sp, gpu_bw_saturated=gpu_bw_saturated,
                         primary=primary, cpu=cpu if cpu_work is not None else None, ane=ane)
        if plan.ane_lanes:
            if (bridge is None or bridge.mode != BridgeMode.BURST_D4_AUTONOMOUS
                    or bridge.lanes != 2 or bridge.spatial_bucket not in (None, sp)):
                raise ValueError("expected a matching dual-lane autonomous bridge")
        cpu_result = burst = None
        if cpu_work is not None and plan.cpu_cores:
            if plan.ane_lanes:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(cpu_work, plan.cpu_cores)
                    burst = bridge.run_autonomous_burst(inputs_list)
                    cpu_result = future.result()
            else:
                cpu_result = cpu_work(plan.cpu_cores)
        elif plan.ane_lanes:
            burst = bridge.run_autonomous_burst(inputs_list)
        return {"plan": plan, "cpu_result": cpu_result, "burst": burst}
