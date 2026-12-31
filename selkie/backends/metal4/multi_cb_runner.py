"""Two independently encoded Metal 4 tapes sharing a single episode lifetime.

Import and tape translation are portable. Only the first native operation needs
macOS. Callers supplying DLPack exports must fence their producer before opening
the episode and relinquish access through the verified wipe.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from os import getpid
from threading import Lock

from ...contracts import require
from .runner_common import _managed_episode, _op_spec, _validate_wipe


_BUILD_LOCK = Lock()


def _build_extension():
    import importlib.util
    import json
    import os
    from pathlib import Path
    import subprocess
    import sysconfig
    import tempfile

    from .build_ext import _build_root

    source = Path(__file__).resolve().with_name("multi_cb_ext.cpp")
    name = "_selkie_multi_cb"
    with tempfile.TemporaryDirectory(prefix="selkie_multi_cb_", dir=_build_root()) as tmp:
        os.chmod(tmp, 0o700)
        shader = source.with_name("zero_verify_msl.h").read_text(encoding="utf-8")
        Path(tmp, "zero_verify.h").write_text(
            f"static const char kZeroVerifySource[] = {json.dumps(shader)};\n", encoding="utf-8")
        output = Path(tmp, name + sysconfig.get_config_var("EXT_SUFFIX"))
        cmd = [
            "xcrun", "clang++", "-x", "objective-c++", "-std=c++17", "-O3", "-DNDEBUG",
            "-Wall", "-Wextra", "-Werror",
            "-shared", "-undefined", "dynamic_lookup", "-fobjc-arc", "-fobjc-arc-exceptions",
            "-fblocks", "-mmacosx-version-min=26.0", f"-I{sysconfig.get_path('include')}",
            f"-I{source.parent}", f"-I{tmp}", str(source), "-framework", "Metal",
            "-framework", "Foundation", "-o", str(output),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                                env=dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp))
        if result.returncode:
            raise RuntimeError(f"Metal pair extension compilation failed\n{result.stderr[-8000:]}")
        spec = importlib.util.spec_from_file_location(name, output)
        if spec is None or spec.loader is None:
            raise ImportError(f"No extension loader for {output}")
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        return ext


@lru_cache(maxsize=1)
def _extension():
    import platform
    import shutil
    import subprocess
    import sys

    if (sys.platform != "darwin" or sys.implementation.name != "cpython"
            or int(platform.mac_ver()[0].split(".")[0] or 0) < 26 or not shutil.which("xcrun")):
        raise RuntimeError("Metal 4 requires macOS 26 or later, CPython and xcrun")
    try:
        return _build_extension()
    except (ImportError, OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not load the Metal pair extension: {exc}") from exc


def load_multi_cb_ext():
    """Build and load one native module even on concurrent first use."""
    with _BUILD_LOCK:
        return _extension()


def multi_cb_ext_available() -> bool:
    try:
        ext = load_multi_cb_ext()
        return bool(ext.device_info()["supports_metal4"] and not ext.is_quarantined())
    except RuntimeError:
        return False


def bounded_prefill_tgs(core_cap: int, decode_tgs: int, n_tiles: int) -> int:
    """Reserve decode capacity while allowing a nonempty prefill to progress."""
    require(type(core_cap) is int and core_cap > 0 and type(decode_tgs) is int
            and decode_tgs >= 0 and type(n_tiles) is int and n_tiles >= 0,
            "expected a positive core cap and nonnegative decode and tile counts")
    return min(n_tiles, max(1, core_cap - decode_tgs))


@dataclass(frozen=True, slots=True)
class MultiCbWipeReceipt:
    verified_zero: bool
    verify_zero_status: int
    wiped_bytes: int
    allocation_count: int
    residency_detached: bool
    quarantine_triggered: bool
    live_episodes: int


@dataclass(frozen=True, slots=True)
class MultiCbPairTicket:
    sequence: int
    arm: str
    dep_event: bool


@dataclass(frozen=True, slots=True)
class _Program:
    handle: object
    readonly: frozenset[int]
    mutable_bytes: int


def _builtin_mutable_bytes(arm, default_kind):
    """Mirror Program::builtins' payload sizes, excluding its read-only config."""
    params = arm or {}
    kind = params.get("kind") or default_kind
    if kind == "prefill":
        m, n, k = params.get("m", 128), params.get("n", 1024), params.get("k", 1024)
        return 2 * (m + n) * k + 4 * m * n
    if kind == "moe":
        layer = params.get("expert_bytes", 65536) * params.get("n_experts", 16)
        layer += 4 * params.get("n_unique", 4)
    else:
        layer = params.get("layer_bytes", 1048576)
    return layer * params.get("layers", 2) + 16 * params.get("tgs", 16)


def _pair_bindings(bindings):
    values = {}
    if bindings is None:
        return values
    for i, value in (bindings.items() if isinstance(bindings, Mapping) else bindings.slots):
        require(type(i) is int and i >= 0 and i not in values, "invalid or duplicate slot id")
        if isinstance(value, tuple):
            require(len(value) == 3 and value[0] in ("owned", "dlpack"), "invalid pair binding")
        else:
            require(callable(getattr(value, "__dlpack__", None)), "expected a DLPack exporter")
            value = ("dlpack", value.__dlpack__(dl_device=(8, 0), copy=False), value)
        values[i] = value
    return values


class _LeaseGuard:
    """Bridge the separate native interval tables at the two Python entry points."""

    def __init__(self):
        self.lock = Lock()
        self.active = {}
        self.quarantined = False
        self.unidentified = set()
        self.buffer_identity = None

    @contextmanager
    def claim(self, values, readonly, *, pair_ext=None, single_ext=None):
        external = [(slot, cap, owner) for slot, (kind, cap, owner) in values.items()
                    if kind == "dlpack"]
        del values
        if not external:
            yield
            return
        native_identity = getattr(pair_ext, "dlpack_buffer_identity", None)
        with self.lock:
            require(not self.quarantined,
                    "Metal external buffer guard is quarantined after failed teardown")
            # Publish the resolver even when this first paired borrow is refused.
            # An already-consumed capsule cannot be identified retrospectively.
            if self.buffer_identity is None:
                self.buffer_identity = native_identity
            if pair_ext is not None:
                require(not self.unidentified,
                        "close pre-existing Metal4Runner episodes before borrowing pair buffers")
            identify = self.buffer_identity
        # Native DLPack identity catches two different exporters of the same
        # MTLBuffer. Injected extensions may only have a Python owner identity.
        claims = {}
        for slot, cap, owner in external:
            require(owner is not None, "expected a live DLPack owner")
            keys = [("owner", id(owner))]
            if identify is not None and type(cap).__name__ == "PyCapsule":
                keys.append(("buffer", identify(cap)))
            for key in keys:
                claims[key] = claims.get(key, False) or slot not in readonly
        token = object()
        state = {"pin": False}
        with self.lock:
            require(not self.quarantined,
                    "Metal external buffer guard is quarantined after failed teardown")
            # A first pair may have raced identity collection outside the lock.
            require(identify is self.buffer_identity,
                    "Metal buffer identity became available during borrow, retry the episode")
            for key, writable in claims.items():
                others = self.active.get(key, {})
                require(not others or not (writable or any(others.values())),
                        "writable external buffer aliases another live Metal episode")
            if single_ext is not None and identify is None:
                self.unidentified.add(token)
            self.active[token] = claims
            for key, writable in claims.items():
                self.active.setdefault(key, {})[token] = writable
        try:
            yield state
        except BaseException:
            if not state["pin"]:
                try:
                    state["pin"] = any(getattr(ext, "is_quarantined", lambda: False)()
                                       for ext in (pair_ext, single_ext) if ext is not None)
                except BaseException:
                    # Preserve the original exception and fail closed on an uncertain query.
                    state["pin"] = True
            raise
        finally:
            with self.lock:
                if state["pin"]:
                    # Uncertain GPU work remains pinned natively; retain claims
                    # and block subsequent external borrows across both runners.
                    self.quarantined = True
                else:
                    self.unidentified.discard(token)
                    for key in self.active.pop(token):
                        del self.active[key][token]
                        if not self.active[key]:
                            del self.active[key]


_GUARD = _LeaseGuard()


def _close_pair(ext, capsule, mutable_bytes):
    raw = ext.close_episode(capsule)
    try:
        receipt = MultiCbWipeReceipt(**raw)
    except TypeError as exc:
        raise RuntimeError("Metal pair episode cleanup failed: invalid teardown evidence") from exc
    return _validate_wipe(receipt, mutable_bytes)


class MultiCbEpisodeSession:
    """Hold a pair of tapes, their leases and episode-local completion tickets."""

    def __init__(self, ext, episode_capsule, mutable_bytes=1):
        self.ext = ext
        self.episode_capsule = episode_capsule
        self._mutable_bytes = mutable_bytes
        self._owner = getpid()
        self._lock = Lock()
        self._close_error = None
        self.closed = False
        self.wipe_receipt = None
        self._pending = {}

    def _check_owner(self):
        if self._owner != getpid():
            raise RuntimeError("cannot use an inherited Metal episode after fork")

    def _live(self):
        self._check_owner()
        if self.closed:
            raise RuntimeError("episode is closed")
        return self.episode_capsule

    def submit_pair(self, arm="both", dep_event=False) -> MultiCbPairTicket:
        require(arm in ("both", "a", "b") and type(dep_event) is bool, "invalid pair submission")
        sequence = self.ext.submit_pair(self._live(), arm, dep_event)
        ticket = MultiCbPairTicket(sequence, arm, dep_event)
        self._pending[sequence] = ticket
        return ticket

    def wait(self, ticket: MultiCbPairTicket, timeout_ms=5000) -> dict:
        ep = self._live()
        require(isinstance(ticket, MultiCbPairTicket) and self._pending.get(ticket.sequence) is ticket,
                "unknown or expired pair ticket")
        require(type(timeout_ms) is int and timeout_ms > 0, "expected a positive timeout")
        result = self.ext.wait(ep, ticket.sequence, timeout_ms)
        require(result["sequence"] == ticket.sequence, "mismatched pair completion")
        del self._pending[ticket.sequence]
        return result

    def read_slot_bytes(self, slot_id, offset=0, nbytes=0) -> bytes:
        return self.ext.read_slot_bytes(self._live(), slot_id, offset, nbytes)

    def write_slot_bytes(self, slot_id, data, offset=0) -> None:
        self.ext.write_slot_bytes(self._live(), slot_id, data, offset)

    def clear_slot(self, slot_id) -> None:
        self.ext.clear_slot(self._live(), slot_id)

    def export_engine_vtable(self, arm="both", dep_event=False, timeout_ms=5000,
                             clear_outputs=True, ref_a=None, ref_b=None, engine_id="gpu"):
        """Hand an idle, owned episode to the runtime until its verified wipe.

        Built-in output slots 1 and 11 can be checked against reference bytes.
        Custom tapes require clear_outputs=False and manage their own outputs.
        Close the runtime before leaving the episode context.
        """
        return self.ext.export_engine_vtable(self._live(), arm, dep_event, timeout_ms,
                                             clear_outputs, ref_a, ref_b, engine_id)

    def vtable_last_timing(self) -> dict:
        """Read the last completed native tick, including after teardown."""
        self._check_owner()
        return self.ext.vtable_last_timing(self.episode_capsule)

    def close(self) -> MultiCbWipeReceipt:
        self._check_owner()
        with self._lock:
            if not self.closed:
                self.closed = True
                self._pending.clear()
                try:
                    self.wipe_receipt = _close_pair(self.ext, self.episode_capsule, self._mutable_bytes)
                except BaseException as exc:
                    self._close_error = exc
                    raise
            if self._close_error is not None:
                raise self._close_error
            return self.wipe_receipt

    close_episode = close


class MultiCbRunner:
    """Compile unbound pairs, then bind and wipe storage per episode."""

    def __init__(self, *, ext=None):
        self._ext = ext

    @property
    def ext(self):
        if self._ext is None:
            self._ext = load_multi_cb_ext()
        return self._ext

    def device_info(self):
        return self.ext.device_info()

    def is_quarantined(self):
        return self.ext.is_quarantined()

    def compile_builtin_pair_program(self, config=None):
        config = {} if config is None else config
        handle = self.ext.compile_builtin_pair_program(config)
        mutable = (_builtin_mutable_bytes(config.get("arm_a"), "cold")
                   + _builtin_mutable_bytes(config.get("arm_b"), "prefill"))
        return _Program(handle, frozenset((3, 13)), mutable)

    def compile_custom_pair_program(self, kernels, arm_a, arm_b, slot_specs):
        """Use flat launch dictionaries with explicit access and optional byte ranges."""
        slots = [dict(spec) for spec in slot_specs]
        readonly = frozenset(s["slot_id"] for s in slots if s["storage"] == 0)
        mutable_bytes = sum(s["nbytes"] for s in slots if s["storage"] != 0)
        return _Program(self.ext.compile_custom_pair_program(kernels, arm_a, arm_b, slots),
                        readonly, mutable_bytes)

    compile_builtin = compile_builtin_pair_program
    compile_custom = compile_custom_pair_program

    def run_builtin_pair_cert(self, config=None, mode="1q", repeats=1):
        return self.ext.run_builtin_pair_cert({} if config is None else config, mode, repeats)

    def cross_cb_event_hops(self, hops=64):
        return self.ext.cross_cb_event_hops(hops)

    @contextmanager
    def open_episode(self, program, bindings=None, *, mode="1q", queues=None):
        """Supply slot IDs mapped to owned tuples, DLPack tuples or fenced exporters."""
        queues = mode if queues is None else queues
        require(queues in ("1q", "2q") or type(queues) is int and queues in (1, 2),
                "expected one or two Metal queues")
        values = _pair_bindings(bindings)
        with _GUARD.claim(values, program.readonly, pair_ext=self.ext) as guard_state:
            with _managed_episode(self, guard_state, (program.handle, values, queues),
                                  MultiCbEpisodeSession, program.mutable_bytes, _close_pair) as session:
                yield session

    def close_episode(self, session):
        return session.close()


def stagger_pair_specs(report, profile_or_hw):
    """Recheck the lowering proof and split by ordered operation IDs, never epoch positions."""
    from ...lower.execution_plan import build_execution_plan
    from ...lower.stagger import StaggerMode, _tape_recipe, verify_stagger_plan

    verify_stagger_plan(report, profile_or_hw)
    plan = report.plan
    groups = plan.command_buffer_groups
    require(plan.mode is StaggerMode.MULTI_CB_ISOLATED and len(groups) == 2,
            "expected two isolated stagger command buffers")
    tape = report.tape
    if tape is None:
        slots, epochs, kernels = _tape_recipe(plan)
        tape = build_execution_plan(report.replay_bucket_m, slots, epochs, kernels,
                                    rcb_slot=0, out_slot=slots[-1].slot_id, auto_barriers=False)
    slots = [dict(slot_id=s.slot_id, storage=s.storage.value, nbytes=s.nbytes, align=s.align)
             for s in tape.slots]
    ops, threads = {}, {}
    for epoch in tape.epochs:
        for op in epoch.ops:
            spec = _op_spec(op, threads, tape, slots)
            spec.update(pre_barrier=epoch.pre_barrier.value, rcb_slot=tape.rcb_slot)
            for binding, view in zip(spec["bindings"], op.bindings, strict=True):
                binding["nbytes"] = view.nbytes
            ops[op.op_id] = spec
    arm_a, arm_b = ([ops[name] for name in group] for group in groups)
    return arm_a, arm_b, slots


def execute_stagger_pair_plan(report, profile_or_hw, kernels, bindings=None, *,
                              runner=None, ext=None, mode="1q", queues=None, timeout_ms=5000):
    """Run a verified isolated schedule with caller-provided attention and FFN kernels.

    Stagger reports describe launch geometry and views, without shader bodies.
    Supply Metal kernel dictionaries keyed by phase. Results contain timing and
    wipe receipts only. For in-episode readback use stagger_pair_specs directly.
    """
    arm_a, arm_b, slots = stagger_pair_specs(report, profile_or_hw)
    require(runner is None or ext is None, "supply one runner or extension")
    if runner is None:
        runner = MultiCbRunner(ext=ext)
    program = runner.compile_custom_pair_program(kernels, arm_a, arm_b, slots)
    with runner.open_episode(program, bindings, mode=mode, queues=queues) as session:
        timing = session.wait(session.submit_pair(), timeout_ms)
    return {**timing, "wipe": asdict(session.wipe_receipt)}
