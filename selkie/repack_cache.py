"""Header-keyed local cache of immutable packed buffers.

The normal lookup reads only the small manifest and file attributes. An
explicit audit also hashes the stored bytes. Hold a pin while mapping a path.
"""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
from time import time_ns
from weakref import WeakValueDictionary

from ._platform import IS_WINDOWS, atomic_replace, fsync_dir, lock_file, unlock_file
from .weight_bundle import WeightBundle, read_bundle_header_manifest


_DOMAIN = b"selkie.repack_cache.v2\0"
_LOCKS = WeakValueDictionary()
_PINS = Counter()
_GUARD = Lock()


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def cache_key(manifest):
    return sha256(_DOMAIN + _canonical(manifest)).hexdigest()


def build_manifest(path, *, arch_atom_id, codec, atom_digest, schema_version=2,
                   packer_version=1, gain_norm_version=1, source_format_tag=None,
                   source_quant_scheme_digest=None, route_kind=None, zero_mode=None,
                   scale_dtype=None, bias_dtype=None, bundle=None,
                   transform_manifest_sha256: str | None = None, **metadata):
    if transform_manifest_sha256 is not None:
        if (not isinstance(transform_manifest_sha256, str)
                or not re.fullmatch("[0-9a-f]{64}", transform_manifest_sha256)):
            raise ValueError("invalid transform_manifest_sha256")
        metadata["transform_manifest_sha256"] = transform_manifest_sha256
    if isinstance(path, WeightBundle):
        bundle, path = path, path.path
    path = Path(path).resolve()
    if bundle is not None and bundle.path != path:
        raise ValueError("bundle path mismatch")
    source = bundle.source_manifest() if bundle is not None else read_bundle_header_manifest(path)
    if not path.is_dir():
        source.pop("shards")
        source.pop("shard_headers")
    if source_format_tag is not None:
        source["source_format_tag"] = source_format_tag
    if source_quant_scheme_digest is not None:
        source["source_quant_scheme_digest"] = source_quant_scheme_digest
    source.update(schema_version=schema_version, packer_version=packer_version,
                  gain_norm_version=gain_norm_version, arch_atom_id=arch_atom_id,
                  codec=codec, atom_digest=atom_digest, route_kind=route_kind,
                  zero_mode=zero_mode, scale_dtype=scale_dtype, bias_dtype=bias_dtype)
    return dict(source, **metadata)


def _signature(path):
    stat = path.stat()
    # These survive atomic rename. ctime changes at publication.
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino]


def _stamp(path):
    # Implicit filesystem timestamps can tie across many successive hits.
    now = time_ns()
    os.utime(path, ns=(now, now))


def _buffers(payload):
    try:
        view = memoryview(payload)
    except TypeError:
        for part in payload:
            yield memoryview(part).cast("B")
    else:
        yield view.cast("B")


def _checksum(path):
    digest = sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            digest.update(chunk)
    return digest.hexdigest()


class RepackCache:
    def __init__(self, root, max_bytes=8 << 30, *, verify_payload_sha256=False, strict=False):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("invalid cache budget")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.verify_payload_sha256 = verify_payload_sha256
        self.strict = strict
        self._pins = {}
        self.over_budget_pinned = False
        self.cleanup()
        self.evict_to_budget()

    @contextmanager
    def _locked(self, key, *, blocking=True):
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("invalid cache key")
        path = self.root / (key + ".lock")
        with _GUARD:
            lock = _LOCKS.setdefault(path, Lock())
        if not lock.acquire(blocking):
            yield False
            return
        try:
            with path.open("a+b") as f:
                try:
                    lock_file(f.fileno(), nonblocking=not blocking)
                except BlockingIOError:
                    yield False
                    return
                try:
                    yield True
                finally:
                    unlock_file(f.fileno())
        finally:
            lock.release()

    def cleanup(self):
        for path in self.root.glob(".tmp.*"):
            key = path.name.split(".")[2]
            if re.fullmatch("[0-9a-f]{64}", key):
                with self._locked(key, blocking=False) as acquired:
                    if acquired:
                        path.unlink(missing_ok=True)
            else:
                # Writers always include their complete key before the random suffix.
                path.unlink(missing_ok=True)
        for path in self.root.glob("*.bin"):
            if re.fullmatch("[0-9a-f]{64}", path.stem) and not path.with_suffix(".json").exists():
                with self._locked(path.stem, blocking=False) as acquired:
                    if acquired and not path.with_suffix(".json").exists() and not self._pinned(path):
                        path.unlink(missing_ok=True)

    def _read(self, key, verify, strict):
        verify = self.verify_payload_sha256 if verify is None else verify
        strict = self.strict if strict is None else strict
        payload = self.root / (key + ".bin")
        record = payload.with_suffix(".json")
        if not record.exists():
            return None
        try:
            info = json.loads(record.read_bytes())
            if (cache_key(info["manifest"]) != key or info["signature"] != _signature(payload)
                    or not re.fullmatch("[0-9a-f]{64}", info["sha256"])):
                raise ValueError("stale cache entry")
            if verify and _checksum(payload) != info["sha256"]:
                raise ValueError("payload checksum mismatch")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            if strict:
                raise ValueError(f"corrupt cache entry {key}") from exc
            return None
        _stamp(record)
        return payload

    def lookup(self, key, *, verify_payload_sha256=None, strict=None):
        """Return the payload path, or None on a miss."""
        with self._locked(key):
            return self._read(key, verify_payload_sha256, strict)

    def get(self, key, *, verify_payload_sha256=None, strict=None):
        with self._locked(key):
            path = self._read(key, verify_payload_sha256, strict)
            return None if path is None else path.read_bytes()

    def put(self, key, manifest, payload_bytes_or_buffers):
        if key != cache_key(manifest):
            raise ValueError("manifest does not match cache key")
        payload = self.root / (key + ".bin")
        with self._locked(key):
            if self._pinned(payload):
                raise RuntimeError("cannot replace pinned entry")
            temps = []
            try:
                digest = sha256()
                with NamedTemporaryFile(dir=self.root, prefix=f".tmp.{key}.", delete=False) as f:
                    temps.append(Path(f.name))
                    for view in _buffers(payload_bytes_or_buffers):
                        f.write(view)
                        digest.update(view)
                    f.flush()
                    _stamp(temps[0])
                    os.fsync(f)
                info = dict(manifest=manifest, signature=_signature(temps[0]), sha256=digest.hexdigest())
                with NamedTemporaryFile(dir=self.root, prefix=f".tmp.{key}.", delete=False) as f:
                    temps.append(Path(f.name))
                    f.write(_canonical(info))
                    f.flush()
                    _stamp(temps[1])
                    os.fsync(f)
                atomic_replace(temps[0], payload)
                atomic_replace(temps[1], payload.with_suffix(".json"))
                fsync_dir(self.root)
            finally:
                for tmp in temps:
                    tmp.unlink(missing_ok=True)
        self.evict_to_budget()
        return payload

    @staticmethod
    def _pinned(path):
        if _PINS[path]:
            return True
        if path.exists():
            with path.open("rb") as f:
                try:
                    lock_file(f.fileno(), nonblocking=True)
                except BlockingIOError:
                    return True
                unlock_file(f.fileno())
        return False

    @contextmanager
    def pin(self, key):
        with self._locked(key):
            path = self._read(key, None, None)
            if path is None:
                raise KeyError(key)
            handle = path.open("rb")
            try:
                lock_file(handle.fileno(), shared=True)
            except OSError:
                handle.close()
                raise
            self._pins.setdefault(key, []).append(handle)
            _PINS[path] += 1
        try:
            yield path
        finally:
            self.unpin(key)

    def unpin(self, key):
        with self._locked(key):
            handles = self._pins[key]
            with handles.pop() as handle:
                # LOCK_UN would also release a forked parent's flock.
                if IS_WINDOWS:
                    unlock_file(handle.fileno())
            if not handles:
                del self._pins[key]
            path = self.root / (key + ".bin")
            _PINS[path] -= 1
            if not _PINS[path]:
                del _PINS[path]
        self.evict_to_budget()

    def _index(self):
        for path in self.root.glob("*.json"):
            if not re.fullmatch("[0-9a-f]{64}", path.stem):
                continue
            try:
                yield path.stat().st_mtime_ns, path.stem, path.with_suffix(".bin").stat().st_size
            except FileNotFoundError:
                continue

    def evict_to_budget(self):
        entries = sorted(self._index())
        total = sum(size for _, _, size in entries)
        for stamp, key, size in entries:
            if total <= self.max_bytes:
                break
            with self._locked(key, blocking=False) as acquired:
                if not acquired:
                    continue
                record = self.root / (key + ".json")
                payload = record.with_suffix(".bin")
                if not record.exists():
                    total -= size
                    continue
                if record.stat().st_mtime_ns != stamp or self._pinned(payload):
                    continue
                record.unlink()
                payload.unlink(missing_ok=True)
                total -= size
        self.over_budget_pinned = total > self.max_bytes

    def stats(self):
        entries = list(self._index())
        return dict(entries=len(entries), total_bytes=sum(size for _, _, size in entries),
                    max_bytes=self.max_bytes, over_budget_pinned=self.over_budget_pinned)
