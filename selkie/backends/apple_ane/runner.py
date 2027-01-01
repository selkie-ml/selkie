"""Reusable MIL programs and episode-scoped ANE execution.

Only the native extension owns requests and surfaces. The caller lends input
arrays. Output arrays and views are valid until the episode closes.
"""
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from math import isfinite
from statistics import median
from time import perf_counter_ns
from typing import Literal

import numpy as np

from ..base import (BackendRunnerBase, CompiledBuckets, EpisodeBindings, RoundReceipt,
                    RoundTicket, WipeReceipt)
from .build_ext import _require_platform, apple_ane_available, load_apple_ane_ext
from .lane_manager import wipeable_inputs
from .mil_emit import MilArtifact
from .mil_verify import eval_mil_numpy, verify_package


def available() -> bool:
    return apple_ane_available()


@dataclass(frozen=True, slots=True)
class EngineLane:
    """A loaded program. Independent requests do not prove hardware affinity."""
    index: int
    placement: Literal["single", "dual_unbound", "dual_verified"]
    artifact: MilArtifact
    program: object


@dataclass(slots=True)
class _Programs:
    owner: object
    lanes: tuple[EngineLane, ...]
    resources: ExitStack | None
    active: int = 0


@dataclass(frozen=True, slots=True)
class AppleAneWipeReceipt(WipeReceipt):
    live_models: int = 0
    live_iosurfaces: int = 0
    temp_files_wiped: int = 0
    temp_wipe_status: int = 0


def _check_input(x, shape):
    if (not isinstance(x, np.ndarray) or x.dtype != np.float16 or x.shape != shape
            or not x.flags.c_contiguous):
        raise ValueError(f"expected a C-contiguous FP16 input of shape {shape}")


def _matches_reference(actual, expected):
    """Check absolute error, relative L2 and projection onto the reference."""
    if (actual.shape != expected.shape or actual.dtype != np.float16
            or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
        return False
    y, ref = actual.astype(np.float32), expected.astype(np.float32)
    diff = y - ref
    norm_sq = np.sum(ref * ref, dtype=np.float64)
    return bool(np.max(np.abs(diff)) <= .005
                and np.sum(diff * diff, dtype=np.float64) <= .005**2 * norm_sq
                and abs(np.sum(y * ref, dtype=np.float64) - norm_sq) <= .005 * norm_sq)


class AppleAneEpisodeSession:
    """For MIL rounds, bucket_m is spatial width and rcb holds packed FP16 input."""

    def __init__(self, runner, compiled):
        # Native waits release the GIL. Keep the lock through publication, and
        # allow synchronous submit to call wait on the same thread.
        self._lock = threading.RLock()
        self.runner = runner
        self.compiled = compiled
        self.receipt = None
        self.closed = False
        self._episodes = {}
        self._shapes = {}
        self._owned = []
        self._pending = {}
        self._recent = {}
        self._sequence = 0
        self._published_sequence = 0
        self._output = None

    def _open(self):
        lanes = self.compiled.handle.lanes
        groups = [(lane,) for lane in lanes] if self.compiled.mode == "single" else [lanes]
        for group in groups:
            shape = group[0].artifact.input_shape
            width = shape[-1]
            self._shapes[width] = shape
            self._episodes[width] = self.runner.ext.open_episode(
                tuple(lane.program for lane in group), self.runner.depth, self.runner.scrub)

    def _live(self, width):
        if self.closed or self.runner.quarantined:
            raise RuntimeError("closed or quarantined ANE episode")
        if width not in self._episodes:
            raise ValueError("unknown spatial bucket")
        return self._episodes[width]

    @property
    def episode_capsule(self):
        with self._lock:
            if len(self._episodes) != 1:
                raise RuntimeError("expected one live ANE bucket")
            return self._live(next(iter(self._episodes)))

    def _input(self, x):
        if not isinstance(x, np.ndarray) or x.ndim != 4:
            raise ValueError("expected an NCHW array")
        width = x.shape[-1]
        ep = self._live(width)
        _check_input(x, self._shapes[width])
        return ep

    def _own(self, output):
        with self._lock:
            if self.closed:
                output.view(np.uint8).fill(0)
                raise RuntimeError("ANE episode closed")
            # Keep a writable view even if the consumer makes its array read-only.
            self._owned.append(output.view(np.uint8))
            self._output = output
            return output

    def _discard(self, outputs, previous, owned_count):
        # A failed batch can include outputs that never reached _own.
        for output in outputs:
            output.view(np.uint8).fill(0)
        if not self.closed:
            del self._owned[owned_count:]
            self._output = previous

    def submit(self, bucket_m, rcb, *, sync=True, profile=False) -> RoundTicket:
        with self._lock:
            ep = self._live(bucket_m)
            if self.compiled.mode == "cout":
                raise ValueError("use eval_dual_sharded for split output channels")
            shape = self._shapes[bucket_m]
            lane = self._sequence % 2 if self.compiled.mode in ("spatial", "replicated") else 0
            seq = self._sequence + 1
            start = perf_counter_ns()
            if self.runner.scrub and not isinstance(rcb, bytes):
                with wipeable_inputs((rcb,), shape) as (x,):
                    native_id = self.runner.ext.submit_async(ep, lane, x)
            else:
                x = np.frombuffer(rcb, dtype=np.float16).reshape(shape)
                native_id = self.runner.ext.submit_async(ep, lane, x)
            try:
                encode_us = (perf_counter_ns() - start) / 1000
                ticket = RoundTicket(seq, bucket_m, cpu_encode_us=encode_us)
                self._pending[seq] = (ticket, native_id)
            except BaseException:
                # No caller can wait on an unpublished native request.
                self._pending.pop(seq, None)
                try:
                    output, _ = self.runner.ext.wait_async(ep, native_id)
                    output.fill(0)
                except BaseException:
                    self.runner.quarantined = True
                raise
            self._sequence = seq
            return self.wait(ticket).ticket if sync else ticket

    def wait(self, ticket) -> RoundReceipt:
        with self._lock:
            ep = self._live(ticket.bucket_m)
            seq = ticket.sequence
            prior, receipt = self._recent.get(seq, (None, None))
            if prior is ticket or receipt is not None and receipt.ticket is ticket:
                return receipt
            original, native_id = self._pending.get(seq, (None, None))
            if original is not ticket:
                raise ValueError("foreign or expired ANE ticket")
            previous, owned_count = self._output, len(self._owned)
            output = None
            try:
                output, elapsed_us = self.runner.ext.wait_async(ep, native_id)
                self._own(output)
                receipt = RoundReceipt(replace(ticket, completed=True), wall_ms=elapsed_us / 1000,
                                       cpu_encode_us=ticket.cpu_encode_us)
                self._recent[seq] = (ticket, receipt)
                if len(self._recent) > 64:
                    del self._recent[next(iter(self._recent))]
                if seq > self._published_sequence:
                    self._published_sequence = seq
                else:
                    self._output = previous
                return receipt
            except BaseException:
                if output is not None:
                    self._discard((output,), previous, owned_count)
                raise
            finally:
                # Native waits consume the ticket even when completion reports an error.
                self._pending.pop(seq, None)

    def read_output(self) -> memoryview:
        with self._lock:
            if self.closed or self._pending or self._output is None:
                raise RuntimeError("expected a completed round in a live ANE episode")
            return memoryview(self._output).cast("B").toreadonly()

    def close(self) -> AppleAneWipeReceipt:
        with self._lock:
            return self._close_locked()

    def _close_locked(self):
        if not self.closed:
            raw = []
            failure = None
            self.closed = True
            try:
                # Cleanup must not depend on allocating callbacks. Try every
                # bucket and host buffer even if another cleanup failed.
                for ep in self._episodes.values():
                    try:
                        raw.append(self.runner.ext.close_episode(ep))
                    except BaseException as exc:
                        if failure is None:
                            failure = exc
                for buf in self._owned:
                    try:
                        buf.fill(0)
                    except BaseException as exc:
                        if failure is None:
                            failure = exc
                if failure is not None:
                    raise failure
                if raw:
                    self.receipt = _combine_receipts(raw)
            except BaseException:
                self.runner.quarantined = True
                raise
            finally:
                self._episodes.clear()
                self._pending.clear()
                self._recent.clear()
                self._owned.clear()
                self._output = None
                self.compiled.handle.active -= 1
        result = self.receipt
        if (result is None or not result.wiped_slots or result.wiped_bytes <= 0
                or not result.verified_zero or result.verify_zero_status != 0
                or not result.residency_detached or result.quarantine_triggered
                or result.temp_wipe_status != 0):
            self.runner.quarantined = True
            raise RuntimeError("ANE episode wipe failed, runner quarantined")
        return result


def _combine_receipts(raw):
    slots = tuple(slot for r in raw for slot in r["wiped_slots"])
    if len(raw) > 1:
        # Each native bucket numbers its own allocations from zero.
        slots = tuple(range(len(slots)))
    return AppleAneWipeReceipt(
        slots, all(r["verified_zero"] for r in raw), all(r["residency_detached"] for r in raw),
        sum(r["wiped_bytes"] for r in raw),
        next((r["verify_zero_status"] for r in raw if r["verify_zero_status"]), 0),
        sum(r.get("allocation_count", len(r["wiped_slots"])) for r in raw),
        any(r["quarantine_triggered"] for r in raw),
        raw[-1]["live_models"], raw[-1]["live_iosurfaces"],
        max(int(r.get("temp_files_wiped", 0)) for r in raw),
        next((int(r.get("temp_wipe_status", 0)) for r in raw if r.get("temp_wipe_status")), 0))


class AppleAneRunner(BackendRunnerBase):
    """Compile immutable MIL packages, then explicitly unload after the last episode."""
    available = staticmethod(available)

    def __init__(self, *, depth=4, scrub=False, ext=None):
        _require_platform()
        if type(depth) is not int or not 1 <= depth <= 4 or type(scrub) is not bool:
            raise ValueError("expected depth 1 to 4 and a boolean scrub flag")
        self.depth = depth
        self.scrub = scrub
        self._ext = ext
        self.quarantined = False

    @property
    def ext(self):
        if self._ext is None:
            self._ext = load_apple_ane_ext()
        return self._ext

    def _compile(self, artifacts, mode):
        if self.quarantined:
            raise RuntimeError("ANE runner quarantined")
        if not artifacts or not all(isinstance(a, MilArtifact) for a in artifacts):
            raise TypeError("expected verified MIL artifacts")
        for artifact in artifacts:
            verify_package(artifact)
        if mode == "single" and len({a.spatial_bucket for a in artifacts}) != len(artifacts):
            raise ValueError("duplicate spatial bucket")
        placement = "single" if mode == "single" else "dual_unbound"
        lanes = []
        with ExitStack() as resources:
            for i, a in enumerate(artifacts):
                program = self.ext.compile_program(a.mil_text, a.weight_blob,
                                                   a.input_shape, a.output_shape)
                resources.callback(self.ext.unload_program, program)
                lanes.append(EngineLane(0 if mode == "single" else i, placement, a, program))
            handle = _Programs(self, tuple(lanes), resources.pop_all())
        # MIL packages live on the handle. There is no portable kernel tape.
        return CompiledBuckets((), mode, handle)

    def compile_artifact(self, artifact, *, lanes=1):
        if type(lanes) is not int or lanes not in (1, 2):
            raise ValueError("expected one or two lanes")
        return self._compile((artifact,) * lanes, "single" if lanes == 1 else "replicated")

    def compile_sharded_pair(self, artifacts, *, shard_mode="cout"):
        left, right = artifacts
        if shard_mode not in ("cout", "spatial"):
            raise ValueError("expected cout or spatial sharding")
        if left.input_shape != right.input_shape:
            raise ValueError("expected matching shard inputs")
        if shard_mode == "cout" and left.output_shape[-1] != right.output_shape[-1]:
            raise ValueError("expected matching shard output spatial widths")
        if shard_mode == "spatial" and left.digest_sha256 != right.digest_sha256:
            raise ValueError("expected identical projections for spatial sharding")
        return self._compile((left, right), shard_mode)

    def compile_buckets(self, plans, *, mode="single") -> CompiledBuckets:
        if mode != "single":
            raise ValueError("use compile_sharded_pair for sharding")
        return self._compile(tuple(plans), mode)

    def _handle(self, compiled):
        handle = compiled.handle
        if not isinstance(handle, _Programs) or handle.owner is not self:
            raise ValueError("foreign ANE program")
        return handle

    def program_info(self, compiled):
        return tuple(self.ext.program_info(lane.program) for lane in self._handle(compiled).lanes)

    def unload(self, compiled):
        handle = self._handle(compiled)
        if handle.active:
            raise RuntimeError("cannot unload programs during an episode")
        if handle.resources is not None:
            resources, handle.resources = handle.resources, None
            try:
                resources.close()
            except BaseException:
                self.quarantined = True
                raise
        return self.ext.device_info()

    @contextmanager
    def open_episode(self, compiled, bindings=EpisodeBindings()):
        handle = self._handle(compiled)
        if self.quarantined or handle.resources is None:
            raise RuntimeError("unloaded or quarantined ANE program")
        if not isinstance(bindings, EpisodeBindings) or bindings.slots:
            raise ValueError("ANE uses owned surfaces and per-submission FP16 inputs")
        session = AppleAneEpisodeSession(self, compiled)
        handle.active += 1
        try:
            with session._lock:
                session._open()
            yield session
        finally:
            with session._lock:
                if session._episodes or session.closed:
                    self.close_episode(session)
                else:
                    handle.active -= 1

    def close_episode(self, session):
        if session.runner is not self:
            raise ValueError("foreign ANE session")
        return session.close()

    def _check_session(self, session, *, sharded):
        if session.runner is not self or session._pending:
            raise ValueError("expected an idle ANE session owned by this runner")
        if (session.compiled.mode == "cout") != sharded:
            raise ValueError("sharding mode disagrees with requested operation")

    def eval_sync(self, session, x):
        return self._eval(session, x, sharded=False)

    def eval_dual_sharded(self, session, x):
        return self._eval(session, x, sharded=True)

    def _eval(self, session, x, *, sharded):
        with session._lock:
            self._check_session(session, sharded=sharded)
            ep = session._input(x)
            evaluate = self.ext.eval_dual_sharded if sharded else self.ext.eval_sync
            previous, owned_count = session._output, len(session._owned)
            output = None
            try:
                output = evaluate(ep, x)
                return session._own(output)
            except BaseException:
                if output is not None:
                    session._discard((output,), previous, owned_count)
                raise

    def eval_wipeable_batch(self, session, inputs, *, depth=None):
        if not self.scrub or len(session._shapes) != 1:
            raise ValueError("expected one bucket and scrub=True")
        with wipeable_inputs(inputs, next(iter(session._shapes.values()))) as arrays:
            return self.eval_async_batch(session, arrays, depth=depth)

    def eval_async_batch(self, session, inputs, *, depth=None):
        with session._lock:
            self._check_session(session, sharded=False)
            depth = self.depth if depth is None else depth
            if type(depth) is not int or not 1 <= depth <= self.depth:
                raise ValueError("invalid pipeline depth")
            inputs = list(inputs)
            if not inputs:
                raise ValueError("empty ANE batch")
            ep = session._input(inputs[0])
            for x in inputs[1:]:
                _check_input(x, inputs[0].shape)
            previous, owned_count = session._output, len(session._owned)
            outputs = ()
            try:
                outputs, stats = self.ext.run_async_pipeline(ep, inputs, depth)
                if len(outputs) != len(inputs):
                    raise RuntimeError("incomplete ANE pipeline")
                for y in outputs:
                    session._own(y)
                return outputs, dict(stats, placement=session.compiled.handle.lanes[0].placement)
            except BaseException:
                session._discard(outputs, previous, owned_count)
                raise

    def compile_and_verify(self, plan) -> bool:
        compiled = self.compile_artifact(plan)
        try:
            with self.episode(np) as owned, self.open_episode(compiled) as session:
                x = np.random.default_rng(0).uniform(-.25, .25, plan.input_shape).astype(np.float16)
                owned.append(x)
                expected = eval_mil_numpy(plan, x)
                owned.append(expected)
                actual = self.eval_sync(session, x)
                return _matches_reference(actual, expected)
        finally:
            self.unload(compiled)

    def benchmark_abba(self, incumbent, candidate, *, blocks=8) -> tuple[float, float]:
        """Paired medians in wall ms for timing callables or (session, width, bytes)."""
        if type(blocks) is not int or blocks < 1:
            raise ValueError("expected positive blocks")

        def measure(arm):
            if callable(arm):
                ms = arm()
            else:
                session, width, data = arm
                ms = session.wait(session.submit(width, data, profile=True)).wall_ms
            if not isfinite(ms) or ms <= 0:
                raise ValueError("invalid ANE duration")
            return ms

        samples = ([], [])
        arms = (incumbent, candidate)
        for i in range(blocks):
            a, b = i % 2, 1 - i % 2
            t, u, v, w = (measure(arms[j]) for j in (a, b, b, a))
            samples[a].append((t + w) / 2)
            samples[b].append((u + v) / 2)
        return median(samples[0]), median(samples[1])
