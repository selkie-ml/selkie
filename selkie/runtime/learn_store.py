"""Explicitly opened private learning store. No import-time I/O."""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import secrets
import stat
import time

from .. import _platform
from .._platform import IS_WINDOWS, atomic_replace, fsync_dir, lock_file, unlock_file
from ..learn_math import (Evidence, canonical_json, check_digest, digest_json, evidence_from_dict,
                          evidence_to_dict, merge)
from ..target import LearnKey
from ..representation_contracts import TranslationHierarchy, validate_translation_hierarchy
from .w69b_translation_model import (
    TRANSLATION_TTL_NS, preserves_coverage, seal_translation, unseal_translation,
)
from .learn_contracts import (CHANNEL_FIELDS, Control, LifetimeLedger, PhysicalCache, REASON_CODES,
                              channel_digest, channel_freshness, physical_regime_digest)


_CONTROL = "control.v1.json"
_EVIDENCE = "evidence.v1.json"
_PHYSICAL = "physical.v2.json"
_TRANSLATION = "translation.v1.json"
_SCHEMAS = {_EVIDENCE: ("selkie.learn.evidence.v1", "CORRUPT_EVIDENCE"),
            _CONTROL: ("selkie.learn.control.v1", "CORRUPT_CONTROL"),
            _PHYSICAL: ("selkie.learn.physical_cache.v2", "CORRUPT_PHYSICAL")}
_LEDGER = "lifetime.json"
_MIB = 1024**2
if not IS_WINDOWS:
    import fcntl

    _FILE_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK
    _DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_LOCK_DEADLINE = ContextVar("learning_lock_deadline", default=None)


@contextmanager
def lock_budget(deadline_ns):
    """Carry a session budget through nested evidence, control and artifact I/O."""
    outer = _LOCK_DEADLINE.get()
    token = _LOCK_DEADLINE.set(min(outer, deadline_ns) if outer is not None else deadline_ns)
    try:
        yield
    finally:
        _LOCK_DEADLINE.reset(token)


class IncompatibleSchema(ValueError):
    """The record must be left untouched until a compatible reader is available."""


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON key")
    return data


def _integer(token):
    if len(token.lstrip("-")) > 256:
        raise ValueError("oversize integer")
    return int(token)


def _number(token):
    x = float(token)
    if not math.isfinite(x):
        raise ValueError("nonfinite number")
    return x


def _decode(raw, validate):
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_int=_integer,
                          parse_float=_number, parse_constant=_number)
        return validate(data)
    except (TypeError, KeyError, OverflowError, RecursionError, AttributeError) as exc:
        raise ValueError("malformed learning record") from exc


@dataclass(frozen=True)
class _WindowsDirectory:
    path: Path
    identity: tuple[int, int, int]

    def verify(self):
        try:
            _platform.win_verify_dir_path(self.path, self.identity)
        except FileNotFoundError as exc:
            raise PermissionError("learning directory disappeared") from exc

    def __fspath__(self):
        # os.listdir accepts directory fds on POSIX and paths on Windows.
        self.verify()
        return str(self.path)


def _pin_directory(stack, path):
    if _platform.win_is_reparse(path):
        raise PermissionError("unsafe learning directory")
    handle, identity = _platform.win_open_dir_handle(path)
    stack.callback(_platform.win_close_handle, handle)
    return _WindowsDirectory(path, identity)


def _windows_file_id(parent, name, *, missing_ok=False, verify_parent: bool = True):
    if verify_parent:
        parent.verify()
    try:
        st = (parent.path / name).lstat()
    except FileNotFoundError:
        if not missing_ok:
            raise
        return None
    if (not stat.S_ISREG(st.st_mode) or
            getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT or st.st_nlink != 1):
        raise PermissionError("unsafe learning file")
    # BY_HANDLE_FILE_INFORMATION exposes the 32-bit volume serial and 64-bit
    # file index even on Python versions with wider FILE_ID_INFO stat fields.
    return st.st_dev & 0xffffffff, (st.st_ino >> 32) & 0xffffffff, st.st_ino & 0xffffffff


def _windows_fd_id(fd):
    attrs, links, volume, high, low = _platform.win_fd_identity(fd)
    unsafe = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT | stat.FILE_ATTRIBUTE_DEVICE
    if attrs & unsafe or links != 1 or not stat.S_ISREG(os.fstat(fd).st_mode):
        raise PermissionError("expected regular learning file")
    return volume, high, low


def _open_file(parent, name, flags):
    if IS_WINDOWS:
        before = _windows_file_id(parent, name, missing_ok=bool(flags & os.O_CREAT), verify_parent=False)
        fd = os.open(parent.path / name, flags | getattr(os, "O_BINARY", 0), 0o600)
        try:
            opened = _windows_fd_id(fd)
            if ((before is not None and before != opened) or
                    _windows_file_id(parent, name, verify_parent=False) != opened):
                raise PermissionError("learning file replaced")
            return fd
        except BaseException:
            os.close(fd)
            raise
    return os.open(name, flags | _FILE_FLAGS, 0o600, dir_fd=parent)


def _replace(parent, src, destination, dst, *, source_id=None):
    if IS_WINDOWS:
        if source_id is None:
            source_id = _windows_file_id(parent, src)

        def verify():
            if _windows_file_id(parent, src) != source_id:
                raise PermissionError("learning file replaced")
            _windows_file_id(destination, dst, missing_ok=True)

        atomic_replace(parent.path / src, destination.path / dst, before_replace=verify)
    else:
        atomic_replace(src, dst, src_dir_fd=parent, dst_dir_fd=destination, fsync_parent=True)


def _private(fd, *, directory=False):
    if IS_WINDOWS:
        # _pin_directory validates directories and _open_file validates files.
        return fd
    st = os.fstat(fd)
    if (st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) != (0o700 if directory else 0o600)
            or not directory and (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1)):
        raise PermissionError("expected private, owned learning storage")
    return fd


def _root_path(root):
    if root is None:
        root = os.environ.get("SELKIE_LEARN_DIR")
        if root is None:
            local = os.environ.get("LOCALAPPDATA") if IS_WINDOWS else None
            base = Path(local) if local else Path.home() / ".cache"
            root = base / "selkie" / "learn"
    path = Path(root)
    if IS_WINDOWS and any(part.endswith((" ", ".")) for part in path.parts[1:]):
        raise ValueError("ambiguous Windows learning root")
    if (not path.is_absolute() or len(path.parts) < 2 or ".." in path.parts or "\0" in str(path)
            or ("selkie", "tables") in zip(path.parts, path.parts[1:])):
        raise ValueError("unsafe learning root")
    tables = Path(__file__).resolve().parents[1] / "tables"
    if path.resolve(strict=False).is_relative_to(tables.resolve()):
        raise ValueError("learning storage inside installed tables")
    return path


def _directory(stack, parent, name, create):
    if IS_WINDOWS:
        # The transaction keeps every ancestor pinned against rename and deletion.
        path = parent.path / name
        if create:
            path.mkdir(exist_ok=True)
        try:
            return _pin_directory(stack, path)
        except FileNotFoundError:
            if not create:
                return None
            raise
    if create:
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent)
            fsync_dir(parent)
        except FileExistsError:
            pass
    try:
        fd = os.open(name, _DIR_FLAGS, dir_fd=parent)
    except FileNotFoundError:
        if not create:
            return None
        raise
    stack.callback(os.close, fd)
    return fd


def _walk(stack, path, create):
    if IS_WINDOWS:
        parent = _pin_directory(stack, Path(path.anchor))
    else:
        parent = os.open("/", _DIR_FLAGS)
        stack.callback(os.close, parent)
    for part in path.parts[1:]:
        parent = _directory(stack, parent, part, create)
        if parent is None:
            return None
    return _private(parent, directory=True)


def _lock(stack, parent, readonly, deadline_ns=None, *, name=".lock"):
    flags = os.O_RDONLY if readonly else os.O_RDWR | os.O_CREAT
    try:
        fd = _open_file(parent, name, flags)
    except FileNotFoundError:
        if readonly and not os.listdir(parent):
            return None
        raise
    stack.callback(os.close, fd)
    _private(fd)
    deadline = time.monotonic_ns() + 5_000_000_000
    if _LOCK_DEADLINE.get() is not None:
        deadline = min(deadline, _LOCK_DEADLINE.get())
    if deadline_ns is not None:
        deadline = min(deadline, deadline_ns)
    while True:
        if time.monotonic_ns() >= deadline:
            raise TimeoutError("learning lock unavailable")
        try:
            if IS_WINDOWS:
                lock_file(fd, shared=readonly, nonblocking=True)
                stack.callback(unlock_file, fd)
            else:
                fcntl.flock(fd, (fcntl.LOCK_SH if readonly else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            if time.monotonic_ns() >= deadline:
                raise TimeoutError("learning lock deadline expired")
            return fd
        except BlockingIOError:
            time.sleep(min(.005, max(0, deadline - time.monotonic_ns()) / 1e9))


def _read(parent, name, limit=_MIB, *, exact_size=False):
    if parent is None:
        return None
    try:
        fd = _open_file(parent, name, os.O_RDONLY)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        _private(fd)
        if exact_size and os.fstat(fd).st_size != limit:
            raise ValueError("learning record size mismatch")
        raw = stream.read(limit+1)
        if len(raw) > limit:
            raise ValueError("learning record too large")
        return raw


def _publish_bytes(parent, name, raw, *, validate=None, limit=_MIB):
    temp = ".tmp-" + secrets.token_hex(16)
    fd = _open_file(parent, temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    source_id = None
    try:
        with os.fdopen(fd, "wb") as stream:
            _private(fd)
            if IS_WINDOWS:
                source_id = _windows_fd_id(fd)
            stream.write(raw)
            stream.flush()
            os.fsync(fd)
        if validate is not None:
            written = _read(parent, temp, limit)
            if written != raw:
                raise ValueError("temporary record changed")
            _decode(written, validate)
        _replace(parent, temp, parent, name, source_id=source_id)
    finally:
        try:
            if IS_WINDOWS:
                if _windows_file_id(parent, temp) == source_id:
                    (parent.path / temp).unlink()
            else:
                os.unlink(temp, dir_fd=parent)
        except FileNotFoundError:
            pass


def _publish(parent, name, data, validate, limit=_MIB):
    raw = canonical_json(data).encode("ascii")
    if len(raw) > limit:
        raise ValueError("learning record too large")
    _publish_bytes(parent, name, raw, validate=validate, limit=limit)


def _tombstone(parent, digest, reason):
    check_digest(digest)
    if reason not in REASON_CODES:
        raise ValueError("unknown quarantine reason")
    with ExitStack() as stack:
        q = _private(_directory(stack, parent, "quarantine", True), directory=True)
        name = digest + ".json"
        if _read(q, name) is None:
            data = dict(digest=digest, schema_rev=1, reason=reason)
            def validate(record):
                if record != data:
                    raise ValueError("invalid tombstone")
            _publish(q, name, data, validate)


def validate_publication(old, current):
    """Validate under the store CAS lock, including callers bypassing the facade."""
    fit = current.fit
    if (not fit.persistable or not fit.ceilings or not fit.regime_identity_digest or
            current.validation_digest != fit.evidence_digest or
            fit.regime_digest != physical_regime_digest(fit.key_digest, fit.regime_identity_digest,
                fit.stock_profile_digest, fit.ceilings, current.measurement_contract_digest, fit.regime_payload)):
        raise ValueError("INVALID_PUBLICATION")
    if any(d.accepted and ("DIAGNOSTIC_QUALITY" in d.reasons or "PROVIDER_DIAGNOSTIC" in d.reasons)
           for d in fit.decisions):
        raise ValueError("DIAGNOSTIC_CHANNEL")
    if any(d.accepted and channel_digest(fit, d.channel) != d.validated_model_digest for d in fit.decisions):
        raise ValueError("UNVALIDATED_MODEL")
    prior = old.current.fit if old and old.current else None
    if not prior or prior.regime_digest != fit.regime_digest:
        return
    if prior.design_digest != fit.design_digest:
        raise ValueError("DESIGN_MISMATCH")
    freshness = channel_freshness(prior, now_ns=current.created_unix_ns,
                                  clock_core_mhz=current.clock_core_mhz,
                                  clock_memory_mhz=current.clock_memory_mhz)
    for channel, state in old.drift:
        if state.status == "REGIME_RECALIBRATE":
            freshness[channel] = "expired"
    for decision in fit.decisions:
        c = decision.channel
        if not decision.accepted:
            if c in prior.channels and freshness[c] != "expired":
                raise ValueError("INCOMPLETE_CHANNEL_REPLACEMENT")
            continue
        if freshness[c] == "expired":
            continue
        before = channel_digest(prior, c)
        if before == channel_digest(fit, c):
            continue
        for field in CHANNEL_FIELDS[c]:
            a, b = getattr(prior, field), getattr(fit, field)
            if a and b and abs(math.log(b / a)) > .06:
                raise ValueError("REFRESH_TRUST_REGION")
        if (decision.incumbent_digest != before or decision.incumbent_mape is None or
                decision.candidate_mape >= decision.incumbent_mape - 1e-4):
            raise ValueError("UNVALIDATED_REFRESH")


class LearnStore:
    """Reopen and verify the path on every transaction. Never lock across fits."""
    @classmethod
    def open(cls, key: LearnKey, *, root: Path | None = None, readonly: bool = False,
             deadline_ns: int | None = None):
        if type(key) is not LearnKey:
            raise ValueError("expected LearnKey")
        return cls.open_physical(key.digest, root=root, readonly=readonly, deadline_ns=deadline_ns, key=key)

    @classmethod
    def open_physical(cls, key_digest, *, root=None, readonly=False, deadline_ns=None, key=None):
        """Open a sealed fit's namespace without reconstructing a LearnKey."""
        self = cls()
        self._digest = check_digest(key_digest)
        self.key, self.root, self.readonly = key, _root_path(root), readonly
        self._closed = False
        self._identity = {}
        with self._transaction(opening=True, deadline_ns=deadline_ns):
            pass
        return self

    @property
    def key_digest(self):
        return self._digest

    def __enter__(self):
        if self._closed:
            raise ValueError("closed learning store")
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._closed = True

    def _verify(self, label, fd):
        if IS_WINDOWS:
            ident = fd.identity
        else:
            st = os.fstat(fd)
            ident = (st.st_dev, st.st_ino)
        if self._identity.setdefault(label, ident) != ident:
            raise PermissionError("learning directory replaced")

    @contextmanager
    def _transaction(self, *, write=False, opening=False, root_only=False, deadline_ns=None):
        if deadline_ns is not None and time.monotonic_ns() >= deadline_ns:
            raise TimeoutError("learning deadline exceeded")
        if self._closed:
            raise ValueError("closed learning store")
        if write and self.readonly:
            raise PermissionError("read-only learning store")
        create = opening and not self.readonly
        with ExitStack() as stack:
            root = _walk(stack, self.root, create)
            if root is None:
                if not self.readonly:
                    raise FileNotFoundError("missing learning root")
                yield None, None
                return
            self._verify("root", root)
            lock = _lock(stack, root, self.readonly, deadline_ns)
            # Any opener can win the first flock. Decide under that lock and
            # mark initialization durably before handing out a namespace.
            # Even deletion of both ledger and namespaces leaves this marker.
            if create and os.fstat(lock).st_size == 0:
                if set(os.listdir(root)) == {".lock"}:
                    _publish(root, _LEDGER, LifetimeLedger().to_dict(), LifetimeLedger.from_dict)
                os.write(lock, b"1")
                os.fsync(lock)
            namespace = None
            if not root_only:
                namespace = _directory(stack, root, self._digest, create)
                if namespace is not None:
                    _private(namespace, directory=True)
                    self._verify("namespace", namespace)
                    _lock(stack, namespace, self.readonly, deadline_ns)
                elif not self.readonly:
                    raise FileNotFoundError("missing namespace")
            yield root, namespace

    def _record(self, parent, name, validate):
        def checked(data):
            schema = _SCHEMAS[name][0]
            if isinstance(data, dict) and "schema" in data and data["schema"] != schema:
                raise IncompatibleSchema("unsupported learning record schema")
            return validate(data)

        raw = None
        try:
            raw = _read(parent, name, 16*_MIB if name == _EVIDENCE else _MIB)
            if raw is None:
                return None
            return _decode(raw, checked)
        except IncompatibleSchema:
            raise
        except ValueError:
            if not self.readonly:
                digest = sha256(raw if raw is not None else secrets.token_bytes(32)).hexdigest()
                _tombstone(parent, digest, _SCHEMAS[name][1])
                if name == _PHYSICAL:
                    with ExitStack() as stack:
                        q = _private(_directory(stack, parent, "quarantine", False), directory=True)
                        _replace(parent, name, q, digest + ".bad")
                    if not IS_WINDOWS:
                        fsync_dir(parent)
            raise

    def _admitted(self, parent, expected_generation):
        cache = self._record(parent, _PHYSICAL, self._physical)
        if not cache or not cache.current or not cache.current.fit.channels:
            return None
        validate_publication(None, cache.current)
        if all(state == "expired" for state in channel_freshness(cache.current).values()):
            return None
        if expected_generation is not None and cache.current.generation != expected_generation:
            return None
        return cache.current

    def _physical_fit_digest(self, physical) -> str:
        return digest_json(physical.fit.to_dict())

    def _translation(self, parent, physical):
        try:
            raw = _read(parent, _TRANSLATION, 65536)
            if raw:
                obj, record = unseal_translation(raw.decode("ascii"), self._digest)
                if (obj["physical_generation"] == physical.generation
                        and obj["physical_regime"] == physical.fit.regime_digest
                        and obj["physical_fit_digest"] == self._physical_fit_digest(physical)):
                    return obj, record
        except (OSError, ValueError, TypeError, OverflowError, RecursionError):
            pass  # Optional, independently refreshable evidence.
        return None

    def translation_snapshot(self, *, deadline_ns=None, expected_generation=None):
        """Read admission and evidence under one lock. Recheck generation at publication."""
        with self._transaction(deadline_ns=deadline_ns) as (_, parent):
            physical = self._admitted(parent, expected_generation)
            if not physical:
                return None, None
            old = self._translation(parent, physical)
            if old and old[0]["created_ns"] <= time.time_ns() < old[0]["expires_ns"]:
                return physical.generation, old[1]
            return physical.generation, None

    def read_translation_sidecar(self, *, deadline_ns=None, expected_generation=None) -> TranslationHierarchy | None:
        return self.translation_snapshot(deadline_ns=deadline_ns, expected_generation=expected_generation)[1]

    def write_translation_sidecar(self, hierarchy: TranslationHierarchy, *, deadline_ns=None,
                                  expected_generation=None, ttl_ns=TRANSLATION_TTL_NS):
        validate_translation_hierarchy(hierarchy)
        with self._transaction(write=True, deadline_ns=deadline_ns) as (_, parent):
            physical = self._admitted(parent, expected_generation)
            if not physical:
                raise ValueError("translation requires physical admission")
            if hierarchy.key_digest != self._digest or type(ttl_ns) is not int or ttl_ns <= 0:
                raise ValueError("invalid translation namespace or lifetime")
            old = self._translation(parent, physical)
            now = time.time_ns()
            if old:
                obj, incumbent = old
                if obj["created_ns"] <= now < obj["expires_ns"]:
                    return incumbent
                if not preserves_coverage(incumbent, hierarchy):
                    return None
            payload = seal_translation(hierarchy, generation=old[0]["generation"]+1 if old else 1,
                                       created_ns=now, expires_ns=now+ttl_ns,
                                       physical_generation=physical.generation,
                                       physical_regime=physical.fit.regime_digest,
                                       physical_fit_digest=self._physical_fit_digest(physical))

            def validate(data):
                unseal_translation(canonical_json(data), self._digest)
                if deadline_ns is not None and time.monotonic_ns() >= deadline_ns:
                    raise TimeoutError("translation publication deadline")

            _publish(parent, _TRANSLATION, json.loads(payload), validate, 65536)
            return hierarchy

    def _physical(self, data):
        for name in ("current", "previous"):
            item = data.get(name)
            fit = item.get("fit") if isinstance(item, dict) else None
            if isinstance(fit, dict) and "schema" in fit and fit["schema"] != "selkie.learn.physical.v2":
                raise IncompatibleSchema("unsupported physical fit schema")
        cache = PhysicalCache.from_dict(data)
        if cache.key_digest != self._digest:
            raise ValueError("physical namespace mismatch")
        return cache

    def read_physical(self, *, deadline_ns: int | None = None) -> PhysicalCache | None:
        with self._transaction(deadline_ns=deadline_ns) as (_, parent):
            return self._record(parent, _PHYSICAL, self._physical)

    def compare_exchange_physical(self, expected_generation: int, new: PhysicalCache, *,
                                  deadline_ns: int | None = None) -> bool:
        if type(expected_generation) is not int or expected_generation < 0:
            raise ValueError("invalid expected generation")
        with self._transaction(write=True, deadline_ns=deadline_ns) as (_, parent):
            old = self._record(parent, _PHYSICAL, self._physical)
            if expected_generation != (old.generation if old else 0):
                return False
            if (type(new) is not PhysicalCache or new.key_digest != self._digest
                    or new.generation != expected_generation + 1
                    or old and not set(old.quarantined_digests) <= set(new.quarantined_digests)):
                raise ValueError("invalid physical transition")
            if new.previous and (not old or (new.previous, new.previous_drift) not in (
                    (old.current, old.drift), (old.previous, old.previous_drift))):
                raise ValueError("invalid rollback target")
            rollback = (old and old.previous and old.current and new.previous is None and
                        new.current == replace(old.previous, generation=new.generation) and
                        old.current.fit.evidence_digest in new.quarantined_digests and
                        new.drift == old.previous_drift)
            if new.current and not rollback:
                validate_publication(old, new.current)
            _publish(parent, _PHYSICAL, new.to_dict(), self._physical)
            return True

    def rollback_physical(self, expected_generation: int, reason: str, *,
                          deadline_ns: int | None = None) -> bool:
        if type(expected_generation) is not int or expected_generation < 0:
            raise ValueError("invalid expected generation")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("missing rollback reason")
        old = self.read_physical(deadline_ns=deadline_ns)
        if not old or old.generation != expected_generation or not old.current or not old.previous:
            return False
        generation = expected_generation + 1
        bad = old.current.fit.evidence_digest
        if bad == old.previous.fit.evidence_digest:
            return False
        new = replace(old, generation=generation, previous=None,
                      current=replace(old.previous, generation=generation),
                      drift=old.previous_drift, previous_drift=(),
                      quarantined_digests=(*old.quarantined_digests, bad))
        return self.compare_exchange_physical(expected_generation, new, deadline_ns=deadline_ns)

    def read_evidence(self, *, design=None, deadline_ns=None) -> Evidence:
        with self._transaction(deadline_ns=deadline_ns) as (_, parent):
            current = self._record(parent, _EVIDENCE,
                                   lambda d: evidence_from_dict(d, key=self.key, design=design))
            return current or Evidence(self.key.digest, design.design_digest if design else "", (), ())

    def merge_evidence(self, delta, *, design, deadline_ns=None) -> Evidence:
        def validate(data):
            return evidence_from_dict(data, key=self.key, design=design)
        evidence_to_dict(delta, self.key, design=design)
        with self._transaction(write=True, deadline_ns=deadline_ns) as (_, parent):
            current = self._record(parent, _EVIDENCE, validate)
            result = delta if current is None else merge(current, delta, design=design)
            _publish(parent, _EVIDENCE, evidence_to_dict(result, self.key), validate, 16*_MIB)
            return result

    def reserve_comparison(self, comparison: str) -> int:
        check_digest(comparison)
        with self._transaction(write=True, root_only=True) as (root, _):
            raw = _read(root, _LEDGER)
            if raw is None:
                raise ValueError("missing lifetime ledger")
            ledger = _decode(raw, LifetimeLedger.from_dict)
            new = LifetimeLedger(ledger.last_reserved+1)
            _publish(root, _LEDGER, new.to_dict(), LifetimeLedger.from_dict)
            return new.last_reserved

    def _control(self, data):
        control = Control.from_dict(data)
        if control.key_digest != self.key.digest:
            raise ValueError("control namespace mismatch")
        return control

    def read_control(self, *, deadline_ns=None) -> Control:
        with self._transaction(deadline_ns=deadline_ns) as (_, parent):
            return self._record(parent, _CONTROL, self._control) or Control(self.key.digest)

    def compare_exchange_control(self, expected_generation: int, new: Control) -> bool:
        with self._transaction(write=True) as (_, parent):
            current = self._record(parent, _CONTROL, self._control) or Control(self.key.digest)
            if current.generation != expected_generation:
                return False
            if type(new) is not Control or new.generation != current.generation+1:
                raise ValueError("invalid control generation")
            monitored = {m.context_digest for m in new.monitors}
            if (not set(current.quarantine).issubset(new.quarantine)
                    or any((m.status == "active" or m.trigger_digest is not None)
                           and m.context_digest not in monitored for m in current.monitors)):
                raise ValueError("cannot drop active monitor or quarantine")
            _publish(parent, _CONTROL, new.to_dict(), self._control)
            return True

    def update_control(self, transition, *, attempts=8) -> Control:
        """Reapply a pure transition to the latest generation on CAS contention."""
        for _ in range(attempts):
            current = self.read_control()
            updated = transition(current)
            if self.compare_exchange_control(current.generation, updated):
                return updated
        raise TimeoutError("learning control contention")

    @contextmanager
    def deployment_lock(self, context, *, recovery=False):
        """Serialize context publication and checkpoint restores outside the namespace lock."""
        token = _LOCK_DEADLINE.set(None) if recovery else None
        try:
            with ExitStack() as stack:
                with self._transaction(write=True) as (_, parent):
                    if IS_WINDOWS:
                        directory = _pin_directory(stack, parent.path)
                        self._verify("namespace", directory)
                    else:
                        directory = os.dup(parent)
                        stack.callback(os.close, directory)
                _lock(stack, directory, False, name=".deploy-" + check_digest(context))
                yield
        finally:
            if token is not None:
                _LOCK_DEADLINE.reset(token)

    def fail_candidate(self, candidate, *, comparison_index=0, reason="SAFETY_FAILED", prior_monitor=None):
        """Durably release a failed reservation even if the measurement budget expired."""
        ctx, digest = candidate.context_digest, candidate.schedule_digest

        def transition(current):
            campaigns = tuple(replace(c, activation_reserved=False, reservation_owner=None,
                                      reservation_expires_ns=None)
                              if c.comparison_index == comparison_index and c.candidate_digest == digest
                              else c for c in current.campaigns)
            blocked = set(current.quarantine)
            blocked.add((ctx, digest, reason, comparison_index))
            # Atomic rename may already be visible when a directory fsync fails
            # or the publish deadline expires. Undo only this publication.
            monitors = tuple((prior_monitor or replace(m, status="rollback", trigger_digest=None))
                             if comparison_index and (m.context_digest, m.selected_digest, m.comparison_index)
                             == (ctx, digest, comparison_index) else m for m in current.monitors)
            decisions = tuple(replace(d, e_outcome="rolled_back") if comparison_index
                              and d.comparison_index == comparison_index and d.e_outcome == "promoted"
                              else d for d in current.decisions)
            return replace(current, generation=current.generation + 1, campaigns=campaigns,
                           monitors=monitors, decisions=decisions,
                           quarantine=tuple(sorted(blocked)))

        token = _LOCK_DEADLINE.set(None)
        try:
            return self.update_control(transition)
        finally:
            _LOCK_DEADLINE.reset(token)

    def quarantine(self, digest: str, reason: str) -> None:
        with self._transaction(write=True) as (_, parent):
            _tombstone(parent, digest, reason)
