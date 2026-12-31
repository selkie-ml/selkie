"""Synchronous Metal training in a single wipe-verified episode."""
from collections.abc import Mapping
from dataclasses import dataclass
from functools import wraps
from math import isfinite
import struct
from threading import RLock
from time import perf_counter_ns

import numpy as np

from ...contracts import require
from ...lower.execution_plan import StorageClass, make_rcb
from ...numeric import bf16_fence_np
from ..base import CompiledBuckets, EpisodeBindings, WipeReceipt
from .runner import Metal4Runner
from .train_emit import Metal4TrainTape, emit_chunked_ce_v2_tape

__all__ = ("Metal4TrainingRunner", "Metal4TrainSession", "TrainStepReceipt",
           "emit_chunked_ce_v2_tape")

_CTRL = struct.Struct("<I6fI")
_RESULT = struct.Struct("<2f")
_RCB = make_rcb(tokens=(0,), anc=(-1,), tree_mask=(1,)).pack()


@dataclass(frozen=True, slots=True)
class TrainStepReceipt:
    """Throughput uses profiled GPU time when available, otherwise end-to-end time."""
    step: int
    loss: float
    gpu_ms: float | None
    wall_ms: float
    cpu_encode_us: float
    tok_per_s: float
    achieved_tflops: float
    mutable_mem_bytes: int
    nonfinite: bool


@dataclass(frozen=True, slots=True)
class _CompiledTraining:
    tape: Metal4TrainTape
    buckets: CompiledBuckets


def _live_bytes(value, name):
    """Bound conversion scratch even for a full 200K-vocabulary output matrix."""
    flat = np.ascontiguousarray(value, dtype=np.float32).reshape(-1)
    live = np.empty(flat.size, dtype="<u2")
    for start in range(0, flat.size, 1 << 22):
        block = slice(start, start + (1 << 22))
        rounded = bf16_fence_np(flat[block])
        require(np.isfinite(rounded).all(), f"nonfinite BF16 value in {name}")
        live[block] = rounded.view(np.uint32) >> 16
    return live.tobytes()


def _initial_bindings(tape, weights):
    require(isinstance(weights, Mapping) and set(weights) == set(tape.param_shapes),
            "weights must cover the tape's parameter names exactly")
    initial = {}
    for name, shape in tape.param_shapes.items():
        value = np.asarray(weights[name])
        require(value.shape == shape and value.dtype.kind == "f",
                f"expected floating point {name} of shape {shape}")
        value = np.ascontiguousarray(value, dtype="<f4")
        initial["live." + name] = _live_bytes(value, name)
        if not tape.ce_only or "master." + name in tape.slots:
            master = value.tobytes()
            initial["master." + name] = master
            for prefix in ("ema0.", "ema1."):
                if prefix + name in tape.slots:
                    initial[prefix + name] = master

    # Initialize momentum and variance explicitly. No optimizer state is
    # borrowed from the caller or retained by the compiled program.
    bindings = []
    for slot in tape.plan.slots:
        if slot.storage is StorageClass.EPISODE_RW:
            data = initial.pop(slot.name, None)
            if data is None:
                data = bytes(slot.nbytes)
            require(len(data) == slot.nbytes, f"wrong byte count for {slot.name}")
            bindings.append((slot.slot_id, ("owned", "private", data)))
    require(not initial, "unbound mutable parameter slots")
    return EpisodeBindings(tuple(bindings))


class Metal4TrainingRunner:
    """Cache unbound programs by the verified digests of both execution plans."""

    def __init__(self, *, ext=None):
        self._runner = Metal4Runner(mode="direct_m4", ext=ext)

    def compile(self, tape: Metal4TrainTape) -> _CompiledTraining:
        require(tape.plan.bucket_m == tape.backward_plan.bucket_m == 1,
                "training expects a width-one tape")
        buckets = self._runner.compile_buckets(
            (tape.plan,), named_plans={"forward_backward": (tape.backward_plan,)})
        return _CompiledTraining(tape, buckets)

    def open_session(self, tape: Metal4TrainTape | _CompiledTraining,
                     weights: Mapping[str, np.ndarray]) -> "Metal4TrainSession":
        compiled = tape if isinstance(tape, _CompiledTraining) else self.compile(tape)
        return Metal4TrainSession(self._runner, compiled, weights)


def _serialized(method):
    """Keep the shared slots owned through the last host copy of a call."""
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


class Metal4TrainSession:
    """One private set of parameters and moments shared by both plans."""

    def __init__(self, runner, compiled, weights):
        self._lock = RLock()
        self.tape = compiled.tape
        plan = self.tape.plan
        self._mutable_bytes = sum(plan.slots[i].nbytes for i in plan.wipe_slots)
        self._has_pe6 = False
        self._context = runner.open_episode(compiled.buckets, _initial_bindings(self.tape, weights))
        self._episode = self._context.__enter__()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    @property
    def closed(self):
        return self._episode.closed

    @property
    def wipe_receipt(self) -> WipeReceipt | None:
        return self._episode.wipe_receipt

    def _check_open(self):
        if self.closed:
            raise RuntimeError("training episode is closed")

    @_serialized
    def close(self) -> WipeReceipt:
        if not self.closed:
            self._context.__exit__(None, None, None)
        receipt = self.wipe_receipt
        if (receipt is None or not receipt.verified_zero or not receipt.residency_detached
                or receipt.wiped_slots != self.tape.plan.wipe_slots
                or receipt.wiped_bytes < self._mutable_bytes
                or receipt.verify_zero_status != 0 or receipt.allocation_count != 0
                or receipt.quarantine_triggered):
            raise RuntimeError(f"Metal training episode cleanup failed: {receipt}")
        return receipt

    @_serialized
    def read_slot_bytes(self, slot_id: int) -> bytes:
        """Copy a diagnostic slot after synchronous execution."""
        return self._episode.read_slot_bytes(slot_id)

    def _read_f32(self, name, shape):
        data = self.read_slot_bytes(self.tape.slots[name])
        return np.frombuffer(data, dtype="<f4").reshape(shape).copy()

    @_serialized
    def read_weights(self) -> dict[str, np.ndarray]:
        """Copy FP32 masters to caller-owned arrays before teardown."""
        self._check_open()
        return {name: self._read_f32("master." + name, shape)
                for name, shape in self.tape.param_shapes.items()
                if "master." + name in self.tape.slots}

    @_serialized
    def read_pe6(self, name: str) -> np.ndarray:
        """Read a raw orthogonalized matrix before the Muon variance rescaling."""
        self._check_open()
        require(self._has_pe6 and name in self.tape.pe6, "no PE6 result for this parameter")
        slot, index = self.tape.pe6[name]
        rows, cols = self.tape.param_shapes[name]
        size = rows * cols * 2
        data = self._episode.read_slot_range(self.tape.slots[slot], index * size, size)
        bits = np.frombuffer(data, dtype="<u2")
        x = np.left_shift(bits, 16, dtype=np.uint32).view(np.float32)
        return x.reshape(cols, rows).T if rows > cols else x.reshape(rows, cols)

    def _inputs(self, tokens_or_x, targets):
        cfg = self.tape.config
        n = cfg.batch_size * cfg.seq_len
        rows = ((n,), (cfg.batch_size, cfg.seq_len))
        y = np.asarray(targets)
        require(y.dtype.kind in "iu" and y.shape in rows, "expected one integer label per token")
        if self.tape.strict_labels:
            # Validate in the original dtype before a wide label can alias a class
            # or the graph's ignore_index through int32 truncation.
            require(np.all((y == cfg.ignore_index) | ((y >= 0) & (y < cfg.vocab_size))),
                    "Invalid CE label")
        # Preserve both ignored-label cases for the GPU mask. Prevent wide
        # integers from wrapping to valid int32 classes during transfer.
        labels = y.astype("<i4", copy=False)
        if not self.tape.strict_labels and not np.can_cast(y.dtype, np.int32, casting="safe"):
            labels[(y < 0) | (y >= cfg.vocab_size)] = -1
        x = np.asarray(tokens_or_x)
        use_x = x.dtype.kind == "f"
        if use_x:
            require(x.shape[-1:] == (cfg.d_model,) and x.shape[:-1] in rows,
                    "expected one hidden vector per token")
            data = _live_bytes(x, "x")
        else:
            require(not self.tape.ce_only and x.dtype.kind in "iu" and x.shape in rows
                    and x.min() >= 0 and x.max() < cfg.vocab_size, "invalid token IDs")
            data = x.astype("<i4", copy=False).tobytes()
        write = self._episode.write_slot_bytes
        slots = self.tape.slots
        write(slots["targets"], labels.tobytes())
        write(slots["x" if use_x else "tokens"], data)
        if not self.tape.ce_only:
            write(slots["use_x"], struct.pack("<I", use_x))
        return x.shape if use_x else None

    def _run(self, tokens_or_x, targets, lr, wd, step_idx, profile, plan_kind):
        self._check_open()
        cfg = self.tape.config
        require(type(step_idx) is int and 0 <= step_idx < 2**32, "invalid zero-based step index")
        require(all(isfinite(x) and 0 <= x <= np.finfo(np.float32).max for x in (lr, wd)),
                "expected finite nonnegative learning rate and weight decay")
        # Match the FP32 moment coefficients, then exponentiate in host precision.
        b1, b2 = float(np.float32(cfg.beta1)), float(np.float32(cfg.beta2))
        ctrl = _CTRL.pack(step_idx, lr, wd, b1, b2,
                          1 - b1**(step_idx + 1), 1 - b2**(step_idx + 1), 0)
        shape = self._inputs(tokens_or_x, targets)
        self._episode.write_slot_bytes(self.tape.slots["ctrl"], ctrl)
        self._has_pe6 = False
        ticket = self._episode.submit(1, _RCB, sync=True, profile=profile, plan_kind=plan_kind)
        timing = self._episode.wait(ticket)
        loss, flag = _RESULT.unpack_from(self.read_slot_bytes(self.tape.plan.out_slot))
        nonfinite = bool(flag) or not isfinite(loss)
        self._has_pe6 = not plan_kind and not nonfinite
        return loss, nonfinite, timing, shape

    @_serialized
    def forward_backward(self, tokens_or_x, targets) -> tuple[float, dict[str, np.ndarray]]:
        """Run the gradient-only plan without touching optimizer state or weights."""
        loss, nonfinite, _, shape = self._run(tokens_or_x, targets, 0., 0., 0, False, "forward_backward")
        if nonfinite:
            raise FloatingPointError("nonfinite Metal loss or gradient")
        grads = {name: self._read_f32("grad." + name, dims)
                 for name, dims in self.tape.param_shapes.items()}
        if shape is not None:
            grads["x"] = self._read_f32("dx", shape)
        for grad in grads.values():
            flat = grad.reshape(-1)
            for start in range(0, flat.size, 1 << 22):
                if not np.isfinite(flat[start:start + (1 << 22)]).all():
                    raise FloatingPointError("nonfinite Metal gradient")
        return loss, grads

    @_serialized
    def step(self, tokens_or_x, targets, *, lr, wd, step_idx, profile=False) -> TrainStepReceipt:
        """Use zero-based bias correction. Standalone CE tapes benchmark gradients only."""
        start = perf_counter_ns()
        loss, nonfinite, timing, _ = self._run(tokens_or_x, targets, lr, wd, step_idx, profile, "")
        wall_ms = (perf_counter_ns() - start) / 1e6
        elapsed_ms = timing.gpu_ms or wall_ms
        n = self.tape.config.batch_size * self.tape.config.seq_len
        return TrainStepReceipt(step_idx, loss, timing.gpu_ms, wall_ms, timing.cpu_encode_us,
                                n * 1e3 / elapsed_ms, self.tape.flops / (elapsed_ms * 1e9),
                                self._mutable_bytes, nonfinite)
