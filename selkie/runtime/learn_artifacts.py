"""Private, content-checked executable artifacts and SDK-free backend bindings."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import os
from pathlib import Path
import secrets
import time
from typing import Callable

from ..learn_math import check_digest, closed, digest_json
from ..target import LearnKey
from . import learn_store as store
from .learn_contracts import (ArtifactManifest, CandidateRef, CompiledGroup, CompileRequest,
                              LifetimeLedger, LiveIdentity, MatchedBlock, RoofPacket,
                              RoofRequest, SafetyProof, _checked, _seal)


_BINDINGS = "selkie.learn.bindings.v1"


def _bindings(data, manifest):
    _checked(data, _BINDINGS, "artifact_digest executable_digest candidates")
    digest = _manifest_key(manifest)
    if (data["artifact_digest"] != digest or data["executable_digest"] != manifest.executable_digest
            or type(data["candidates"]) is not list):
        raise ValueError("artifact binding mismatch")
    refs = []
    for item in data["candidates"]:
        closed(item, "context_digest schedule_digest artifact_digest executable")
        ref = CandidateRef(**item)
        check_digest(ref.context_digest)
        check_digest(ref.schedule_digest)
        if ref.artifact_digest != digest or type(ref.executable) is not bool:
            raise ValueError("invalid candidate binding")
        refs.append(ref)
    return tuple(refs)


def _requested(request, digest, candidates):
    legal = {(e.context_digest, e.schedule_digest) for e in request.experiments if e.legal is True}
    return tuple(c for c in candidates if type(c) is CandidateRef and c.executable is True
                 and c.artifact_digest == digest and (c.context_digest, c.schedule_digest) in legal)


def _key(key_digest, schedule_digest, source_digest, abi_digest, backend):
    return digest_json(dict(key_digest=check_digest(key_digest), schedule_digest=check_digest(schedule_digest),
                            source_digest=check_digest(source_digest), abi_digest=check_digest(abi_digest),
                            backend=backend))


def artifact_key(key: LearnKey, *, schedule_digest: str, source_digest: str,
                 abi_digest: str, backend: str) -> str:
    return _key(key.digest, schedule_digest, source_digest, abi_digest, backend)


def _manifest_key(m: ArtifactManifest) -> str:
    return _key(m.key_digest, m.schedule_digest, m.source_digest, m.abi_digest, m.backend)


def _payload_digest(payload: bytes) -> str:
    if type(payload) is not bytes or not payload or payload.startswith((b"\x80\x04", b"\x80\x05")):
        raise ValueError("invalid executable bytes")
    return sha256(payload).hexdigest()


def _validate(m: ArtifactManifest, payload: bytes):
    if _payload_digest(payload) != m.executable_digest or len(payload) != m.byte_count:
        raise ValueError("executable mismatch")


def _publish_binary(parent: int, name: str, payload: bytes):
    temp = ".tmp-" + secrets.token_hex(16)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | store._FILE_FLAGS, 0o600, dir_fd=parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            store._private(fd)
            stream.write(payload)
            stream.flush()
            os.fsync(fd)
        os.replace(temp, name, src_dir_fd=parent, dst_dir_fd=parent)
        os.fsync(parent)
    finally:
        try:
            os.unlink(temp, dir_fd=parent)
        except FileNotFoundError:
            pass


class ArtifactCache:
    def __init__(self, root: Path | None = None):
        self.root = store._root_path(root)

    @contextmanager
    def _directory(self, key_digest: str, create: bool):
        with ExitStack() as stack:
            root = store._walk(stack, self.root, create)
            if root is None:
                yield None
                return
            if create:
                # Preserve LearnStore's first-opener invariant even for a bare manifest.
                lock = store._lock(stack, root, False)
                if os.fstat(lock).st_size == 0:
                    if set(os.listdir(root)) == {".lock"}:
                        store._publish(root, store._LEDGER, LifetimeLedger().to_dict(), LifetimeLedger.from_dict)
                    os.write(lock, b"1")
                    os.fsync(lock)
            parent = root
            for name in (check_digest(key_digest), "artifacts"):
                parent = store._directory(stack, parent, name, create)
                if parent is None:
                    yield None
                    return
                store._private(parent, directory=True)
            store._lock(stack, parent, not create)
            yield parent

    def put(self, manifest: ArtifactManifest, payload: bytes, *, key_obj: LearnKey | None = None,
            bindings: tuple[CandidateRef, ...] = ()) -> Path:
        if key_obj is not None and manifest.key_digest != key_obj.digest:
            raise ValueError("artifact identity mismatch")
        _validate(manifest, payload)
        name = _manifest_key(manifest)
        sidecar = _seal(_BINDINGS, artifact_digest=name, executable_digest=manifest.executable_digest,
                        candidates=[asdict(c) for c in bindings])
        _bindings(sidecar, manifest)
        with self._directory(manifest.key_digest, True) as parent:
            store._publish(parent, name + ".bindings.json", sidecar, lambda data: _bindings(data, manifest))
            _publish_binary(parent, name + ".bin", payload)
            store._publish(parent, name + ".json", manifest.to_dict(), ArtifactManifest.from_dict)
        return self.root / manifest.key_digest / "artifacts" / (name + ".bin")

    def load_bindings(self, manifest: ArtifactManifest) -> tuple[CandidateRef, ...]:
        try:
            with self._directory(manifest.key_digest, False) as parent:
                raw = store._read(parent, _manifest_key(manifest) + ".bindings.json")
                return () if raw is None else store._decode(raw, lambda data: _bindings(data, manifest))
        except (ValueError, OSError, OverflowError):
            return ()

    def load(self, key: LearnKey, artifact_digest: str) -> tuple[ArtifactManifest, bytes] | None:
        try:
            name = check_digest(artifact_digest)
            with self._directory(key.digest, False) as parent:
                raw = store._read(parent, name + ".json")
                if raw is None:
                    return None
                m = store._decode(raw, ArtifactManifest.from_dict)
                if m.key_digest != key.digest or _manifest_key(m) != name:
                    return None
                if os.stat(name + ".bin", dir_fd=parent, follow_symlinks=False).st_size != m.byte_count:
                    return None
                payload = store._read(parent, name + ".bin", m.byte_count)
                _validate(m, payload)
                return m, payload
        except (ValueError, OSError, OverflowError):
            return None


def _deadline(deadline_ns: int, clock_ns=time.monotonic_ns):
    if clock_ns() >= deadline_ns:
        raise TimeoutError("deadline_exceeded")


def get_or_compile(request: CompileRequest, *, cache: ArtifactCache, deadline_ns: int,
                   compile_fn: Callable, format_name: str, verify_fn: Callable | None = None,
                   clock_ns=time.monotonic_ns) -> CompiledGroup:
    _deadline(deadline_ns, clock_ns)
    digest = artifact_key(request.key, schedule_digest=request.schedule_digest, source_digest=request.source_digest,
                          abi_digest=request.abi_digest, backend=request.backend)
    hit = cache.load(request.key, digest)
    if hit is not None:
        manifest, payload = hit
        try:
            valid = (manifest.backend == request.backend and manifest.format == format_name
                     and (verify_fn is None or verify_fn(manifest, payload)))
        except ValueError:
            valid = False
        if valid:
            _deadline(deadline_ns, clock_ns)
            refs = _requested(request, digest, cache.load_bindings(manifest))
            _deadline(deadline_ns, clock_ns)
            return CompiledGroup(manifest, refs, True)
    _deadline(deadline_ns, clock_ns)
    payload, candidates = compile_fn(request, deadline_ns=deadline_ns)
    _deadline(deadline_ns, clock_ns)
    manifest = ArtifactManifest(request.key.digest, request.schedule_digest, request.source_digest,
                                request.abi_digest, _payload_digest(payload), request.backend,
                                format_name, len(payload))
    if verify_fn is not None and not verify_fn(manifest, payload):
        raise ValueError("artifact verification failed")
    _deadline(deadline_ns, clock_ns)
    inventory = tuple(c for c in candidates if type(c) is CandidateRef and c.artifact_digest == digest)
    cache.put(manifest, payload, key_obj=request.key, bindings=inventory)
    return CompiledGroup(manifest, _requested(request, digest, inventory), False)


@dataclass(frozen=True, slots=True)
class RoofProbeRow:
    name: str
    launches: int
    barriers: int
    read_bytes: int
    write_bytes: int
    validation: bool = False


def physical_roof_plan(l2_bytes: int) -> tuple[RoofProbeRow, ...]:
    if type(l2_bytes) is not int or l2_bytes <= 0:
        raise ValueError("expected positive cache size")
    align = 16 * 1024
    q = (8 * l2_bytes + align - 1) // align * align
    return (RoofProbeRow("P0", 8, 0, 0, 0), RoofProbeRow("P1", 32, 0, 0, 0),
            RoofProbeRow("P2", 32, 31, 0, 0), RoofProbeRow("P3", 2, 0, 3*q//4, q//4),
            RoofProbeRow("P4", 2, 0, q//4, 3*q//4), RoofProbeRow("P5", 2, 0, q//2, q//2, True),
            RoofProbeRow("P6", 2, 0, q, q, True))


class BoundLearningBackend:
    """Inject workload-specific bindings. No candidate is safe or measurable by default."""
    backend: str
    format_name: str

    def __init__(self, *, identity: LiveIdentity | None = None, cache: ArtifactCache | None = None,
                 compile_fn=None, source_fn=None, verify_artifact_fn=None, verify_fn=None, measure_fn=None,
                 activate_fn=None, restore_fn=None, close_fn=None, roof_fn=None,
                 clock_ns=time.monotonic_ns):
        self._identity, self.cache = identity, cache
        self._source = source_fn
        self._compile, self._verify_artifact = compile_fn, verify_artifact_fn
        self._verify, self._measure = verify_fn, measure_fn
        self._activate, self._restore, self._close = activate_fn, restore_fn, close_fn
        self._roof, self._clock, self._closed = roof_fn, clock_ns, False

    def _require(self, binding):
        if self._closed or binding is None:
            raise RuntimeError(f"{self.backend} live device binding unavailable")
        return binding

    def identity(self) -> LiveIdentity:
        return self._require(self._identity)

    def source_digest_for(self, ref, experiment):
        if self._source is None:
            return ref.context_digest
        key = self.identity().key
        draft = CompileRequest(key, ref.schedule_digest, "", key.compiler_hash, self.backend, (experiment,))
        return sha256(self._require(self._source)(draft).encode("utf-8")).hexdigest()

    def roof_packet(self, request: RoofRequest, *, deadline_ns: int) -> RoofPacket:
        _deadline(deadline_ns, self._clock)
        return self._require(self._roof)(request, deadline_ns=deadline_ns)

    def calibration_packet(self, request: RoofRequest, *, deadline_ns: int) -> RoofPacket:
        """Adapt existing provider overrides without bypassing their proof checks."""
        return self.roof_packet(request, deadline_ns=deadline_ns)

    def fit_calibration(self, packet: RoofPacket, *, records=(), anchors=()) -> dict:
        return {}

    def compile_group(self, request: CompileRequest, *, deadline_ns: int) -> CompiledGroup:
        if request.backend != self.backend or (self._identity and self._identity.key != request.key):
            raise ValueError("compile identity mismatch")
        if self.cache is None:
            self.cache = ArtifactCache()
        return get_or_compile(request, cache=self.cache, deadline_ns=deadline_ns,
                              compile_fn=self._require(self._compile), format_name=self.format_name,
                              verify_fn=self._verify_artifact, clock_ns=self._clock)

    def verify(self, candidate: CandidateRef) -> SafetyProof:
        proof = self._require(self._verify)(candidate)
        if not isinstance(proof, SafetyProof) or proof.context_digest != candidate.context_digest:
            raise ValueError("invalid verification binding")
        return proof

    def measure_block(self, baseline: CandidateRef, candidate: CandidateRef, *,
                      order: str, deadline_ns: int) -> MatchedBlock:
        if order not in ("ABBA", "BAAB") or baseline.context_digest != candidate.context_digest:
            raise ValueError("invalid matched comparison")
        measure = self._require(self._measure)
        slots, starts, proofs = [], [], []
        matched = telemetry = True
        for letter in order:
            ref = baseline if letter == "A" else candidate
            if not ref.executable:
                raise ValueError("unbound candidate")
            start = self._clock()
            if start >= deadline_ns:
                raise TimeoutError("deadline_exceeded")
            duration, state_ok, telemetry_ok = measure(ref, deadline_ns=deadline_ns)
            starts.append(start)
            slots.append(duration)
            matched &= state_ok is True
            telemetry &= telemetry_ok is True
            proofs.append(self.verify(ref))
        _deadline(deadline_ns, self._clock)
        return MatchedBlock(order, tuple(slots), tuple(starts), baseline.context_digest,
                            matched, telemetry, tuple(proofs))

    def activate(self, candidate: CandidateRef, *, checkpoint: CandidateRef) -> bool:
        if not candidate.executable or not checkpoint.executable or candidate.context_digest != checkpoint.context_digest:
            raise ValueError("invalid activation")
        self._require(self._restore)
        result = self._require(self._activate)(candidate, checkpoint=checkpoint)
        return result is not False

    def restore(self, checkpoint: CandidateRef) -> None:
        self._require(self._restore)(checkpoint)

    def close(self) -> None:
        if not self._closed and self._close is not None:
            self._close()
        self._closed = True
