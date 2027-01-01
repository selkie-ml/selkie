"""Explicitly opened private POSIX learning store. No import-time I/O."""
from contextlib import ExitStack, contextmanager
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import secrets
import stat
import time

from ..learn_math import (Evidence, canonical_json, check_digest, evidence_from_dict,
                          evidence_to_dict, merge)
from ..target import LearnKey
from .learn_contracts import Control, LifetimeLedger, REASON_CODES


_CONTROL = "control.v1.json"
_EVIDENCE = "evidence.v1.json"
_LEDGER = "lifetime.json"
_MIB = 1024**2
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK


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


def _private(fd, *, directory=False):
    st = os.fstat(fd)
    if (st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) != (0o700 if directory else 0o600)
            or not directory and (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1)):
        raise PermissionError("expected private, owned learning storage")
    return fd


def _root_path(root):
    if root is None:
        root = os.environ.get("SELKIE_LEARN_DIR")
        if root is None:
            root = Path.home()/".cache"/"selkie"/"learn"
    path = Path(root)
    if (not path.is_absolute() or len(path.parts) < 2 or ".." in path.parts or "\0" in str(path)
            or ("selkie", "tables") in zip(path.parts, path.parts[1:])):
        raise ValueError("unsafe learning root")
    tables = Path(__file__).resolve().parents[1] / "tables"
    if path.resolve(strict=False).is_relative_to(tables.resolve()):
        raise ValueError("learning storage inside installed tables")
    return path


def _directory(stack, parent, name, create):
    if create:
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent)
            os.fsync(parent)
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
    parent = os.open("/", _DIR_FLAGS)
    stack.callback(os.close, parent)
    for part in path.parts[1:]:
        parent = _directory(stack, parent, part, create)
        if parent is None:
            return None
    return _private(parent, directory=True)


def _lock(stack, parent, readonly):
    flags = os.O_RDONLY if readonly else os.O_RDWR | os.O_CREAT
    try:
        fd = os.open(".lock", flags | _FILE_FLAGS, 0o600, dir_fd=parent)
    except FileNotFoundError:
        if readonly and not os.listdir(parent):
            return None
        raise
    stack.callback(os.close, fd)
    _private(fd)
    deadline = time.monotonic()+5.
    while True:
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if readonly else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("learning lock unavailable") from None
            time.sleep(.005)


def _read(parent, name, limit=_MIB):
    if parent is None:
        return None
    try:
        fd = os.open(name, os.O_RDONLY | _FILE_FLAGS, dir_fd=parent)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        _private(fd)
        raw = stream.read(limit+1)
        if len(raw) > limit:
            raise ValueError("learning record too large")
        return raw


def _publish(parent, name, data, validate, limit=_MIB):
    raw = canonical_json(data).encode("ascii")
    if len(raw) > limit:
        raise ValueError("learning record too large")
    temp = ".tmp-" + secrets.token_hex(16)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_FLAGS, 0o600, dir_fd=parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            _private(fd)
            stream.write(raw)
            stream.flush()
            os.fsync(fd)
        written = _read(parent, temp, limit)
        if written != raw:
            raise ValueError("temporary record changed")
        _decode(written, validate)
        os.replace(temp, name, src_dir_fd=parent, dst_dir_fd=parent)
        os.fsync(parent)
    finally:
        try:
            os.unlink(temp, dir_fd=parent)
        except FileNotFoundError:
            pass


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


class LearnStore:
    """Reopen and verify the path on every transaction. Never lock across fits."""
    @classmethod
    def open(cls, key: LearnKey, *, root: Path | None = None, readonly: bool = False):
        if type(key) is not LearnKey:
            raise ValueError("expected LearnKey")
        self = cls()
        self.key, self.root, self.readonly = key, _root_path(root), readonly
        self._closed = False
        self._identity = {}
        with self._transaction(opening=True):
            pass
        return self

    def __enter__(self):
        if self._closed:
            raise ValueError("closed learning store")
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._closed = True

    def _verify(self, label, fd):
        st = os.fstat(fd)
        ident = (st.st_dev, st.st_ino)
        if self._identity.setdefault(label, ident) != ident:
            raise PermissionError("learning directory replaced")

    @contextmanager
    def _transaction(self, *, write=False, opening=False, root_only=False):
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
            lock = _lock(stack, root, self.readonly)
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
                namespace = _directory(stack, root, self.key.digest, create)
                if namespace is not None:
                    _private(namespace, directory=True)
                    self._verify("namespace", namespace)
                    _lock(stack, namespace, self.readonly)
                elif not self.readonly:
                    raise FileNotFoundError("missing namespace")
            yield root, namespace

    def _record(self, parent, name, validate):
        raw = _read(parent, name, 16*_MIB if name == _EVIDENCE else _MIB)
        if raw is None:
            return None

        def checked(data):
            schema = "selkie.learn.evidence.v1" if name == _EVIDENCE else "selkie.learn.control.v1"
            if isinstance(data, dict) and "schema" in data and data["schema"] != schema:
                raise IncompatibleSchema("unsupported learning record schema")
            return validate(data)

        try:
            return _decode(raw, checked)
        except IncompatibleSchema:
            raise
        except ValueError:
            if not self.readonly:
                reason = "CORRUPT_EVIDENCE" if name == _EVIDENCE else "CORRUPT_CONTROL"
                _tombstone(parent, sha256(raw).hexdigest(), reason)
            raise

    def read_evidence(self, *, design=None) -> Evidence:
        with self._transaction() as (_, parent):
            current = self._record(parent, _EVIDENCE,
                                   lambda d: evidence_from_dict(d, key=self.key, design=design))
            return current or Evidence(self.key.digest, design.design_digest if design else "", (), ())

    def merge_evidence(self, delta, *, design) -> Evidence:
        def validate(data):
            return evidence_from_dict(data, key=self.key, design=design)
        evidence_to_dict(delta, self.key, design=design)
        with self._transaction(write=True) as (_, parent):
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

    def read_control(self) -> Control:
        with self._transaction() as (_, parent):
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

    def quarantine(self, digest: str, reason: str) -> None:
        with self._transaction(write=True) as (_, parent):
            _tombstone(parent, digest, reason)
