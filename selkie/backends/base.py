"""Backend runners own episode buffers only until verification or timing returns."""
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import ContextManager, Protocol, runtime_checkable

import numpy as np

from ..lower.execution_plan import ExecutionPlan


def wipe_buffers(xp, *items):
    """Zero episode-owned array handles before releasing their containers.

    Pass only owned buffers, never a cache object or shared model weights.
    Nested pending KV, tree metadata and replay snapshots can alias one
    another. Write each handle once and leave immutable NumPy data alone.
    """
    arrays = {}

    def collect(value):
        if isinstance(value, Mapping):
            for item in value.values():
                collect(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                collect(item)
        elif isinstance(value, np.ndarray):
            if value.flags.writeable:
                arrays[id(value)] = value
        elif (hasattr(value, "block_until_ready") and hasattr(value, "delete")
              or hasattr(value, "dtype") and hasattr(value, "shape")
              and not isinstance(value, np.generic) and not hasattr(value, "__setitem__")):
            raise TypeError("Immutable device buffers require "
                            "selkie.backends.tpu_pallas.wipe.wipe_jax_buffers")
        elif xp is not np and isinstance(value, xp.array):
            arrays[id(value)] = value

    collect(items)
    buffers = list(arrays.values())
    if not buffers:
        return
    device = [buf for buf in buffers if isinstance(buf, xp.array)] if xp is not np else []
    saved_exc = None
    if device:
        # Finish lazy reads before overwriting their sources. On async failure,
        # attempt synchronization independently and forbid host writes unless fenced.
        fenced = True
        try:
            xp.eval(*device)
        except Exception as exc:
            saved_exc = exc
            fenced = False
        try:
            xp.synchronize()
        except Exception as exc:
            if saved_exc is None:
                saved_exc = exc
            fenced = False
        if fenced:
            for buf in device:
                if isinstance(buf, np.ndarray):
                    continue
                view = None
                try:
                    bf16 = getattr(xp, "bfloat16", None)
                    backing = buf.view(xp.uint16) if bf16 is not None and getattr(buf, "dtype", None) == bf16 else buf
                    view = memoryview(backing)
                    if not view.readonly and view.nbytes:
                        if view.c_contiguous:
                            np.frombuffer(view.cast("B"), dtype=np.uint8).fill(0)
                        else:
                            np.asarray(view).fill(0)
                except (TypeError, BufferError, ValueError):
                    # Some bfloat16 or non-contiguous views may lack a writable NumPy
                    # PEP-3118 dtype; device-side `buf[...] = 0` below still zeroes them.
                    pass
                except Exception as exc:
                    if saved_exc is None:
                        saved_exc = exc
                finally:
                    if view is not None:
                        view.release()
    scrubbed = []
    for buf in buffers:
        try:
            buf[...] = 0
            if xp is not np and isinstance(buf, xp.array):
                scrubbed.append(buf)
        except Exception as exc:
            if saved_exc is None:
                saved_exc = exc
    if scrubbed:
        if saved_exc is None:
            try:
                failed = xp.any(xp.stack([xp.any(buf != 0) for buf in scrubbed]))
                xp.eval(*scrubbed, failed)
                xp.synchronize()
                if failed.item():
                    raise RuntimeError("Failed to zero episode buffers")
            except Exception as exc:
                saved_exc = exc
        if saved_exc is not None:
            for buf in scrubbed:
                try:
                    xp.eval(buf)
                except Exception:
                    pass
            try:
                xp.synchronize()
            except Exception:
                pass
    if saved_exc is not None:
        raise saved_exc


class BackendRunnerBase(ABC):
    """Implementations may cache compiled definitions, never episode arrays."""
    __slots__ = ()

    @staticmethod
    @contextmanager
    def episode(xp):
        owned = []
        try:
            yield owned
        finally:
            try:
                wipe_buffers(xp, owned)
            finally:
                owned.clear()

    @abstractmethod
    def compile_and_verify(self, plan) -> bool:
        """Check a candidate and its numerical contract on the target."""

    @abstractmethod
    def benchmark_abba(self, incumbent, candidate, *, blocks=8) -> tuple[float, float]:
        """Return paired GPU times in milliseconds per round."""


@dataclass(frozen=True, slots=True)
class RoundTicket:
    """Identify a submission within its episode."""
    sequence: int
    bucket_m: int
    ring_slot: int = 0
    cpu_encode_us: float = 0.0
    completed: bool = False


@dataclass(frozen=True, slots=True)
class RoundReceipt:
    ticket: RoundTicket
    gpu_ms: float | None = None
    agx_gpu_ms: float | None = None
    wall_ms: float = 0.0
    cpu_encode_us: float = 0.0
    allocator_bytes: int = 0
    external_queue_crossings: int = 0


@dataclass(frozen=True, slots=True)
class WipeReceipt:
    wiped_slots: tuple[int, ...]
    verified_zero: bool
    residency_detached: bool
    wiped_bytes: int = 0
    verify_zero_status: int = 0
    allocation_count: int = 0
    quarantine_triggered: bool = False

    @property
    def slot_count(self) -> int:
        return len(self.wiped_slots)

    @property
    def all_bitwise_zero(self) -> bool:
        return self.verified_zero


@dataclass(frozen=True, slots=True)
class CompiledBuckets:
    """Reusable plan metadata, independent of episode buffer ownership."""
    plans: tuple[ExecutionPlan, ...]
    mode: str = "hybrid_icb4"
    handle: object = None


@dataclass(frozen=True, slots=True)
class EpisodeBindings:
    """Pairs of slot IDs and borrowed buffer owners for one episode."""
    slots: tuple[tuple[int, object], ...] = ()
    max_seq: int = 4096
    seed: int = 0


@runtime_checkable
class EpisodeSession(Protocol):
    def submit(self, bucket_m: int, rcb: bytes, *, sync: bool = True, profile: bool = False) -> RoundTicket: ...
    def wait(self, ticket: RoundTicket) -> RoundReceipt: ...
    def read_output(self) -> memoryview: ...


@runtime_checkable
class RoundRunner(Protocol):
    def compile_buckets(self, plans: tuple[ExecutionPlan, ...], *, mode: str = "hybrid_icb4") -> CompiledBuckets: ...
    def open_episode(self, compiled: CompiledBuckets, bindings: EpisodeBindings) -> ContextManager[EpisodeSession]: ...
    def close_episode(self, session: EpisodeSession) -> WipeReceipt: ...
