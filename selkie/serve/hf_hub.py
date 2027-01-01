"""Small, stdlib-only Hub snapshot client for serving checkpoints."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


_COMPONENT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")
_SIDECARS = {"config.json", "generation_config.json", "tokenizer.model", "special_tokens_map.json",
             "vocab.json", "merges.txt", "chat_template.jinja"}


def _valid_id(value):
    return (isinstance(value, str) and value.count("/") == 1 and ".." not in value
            and all(_COMPONENT.fullmatch(part) for part in value.split("/")))


def is_hf_repo_id(spec: str | Path) -> bool:
    """Existing files and explicit Path objects always stay local."""
    return _valid_id(spec) and not Path(spec).exists()


def validate_relative_path(filename: str) -> PurePosixPath:
    if (not isinstance(filename, str) or any(c in filename for c in ("\\", "\0", ":"))
            or any(part in ("", ".", "..") for part in filename.split("/"))):
        raise ValueError(f"Unsafe Hub file path {filename!r}")
    return PurePosixPath(filename)


def _within(root, filename, *, blobs=None):
    relative = validate_relative_path(filename)
    path = root / relative
    # Only existing snapshot files may link to the repository's blob store.
    # Never follow links for directories, locks, refs or partial writes.
    if any((root / parent).is_symlink() for parent in relative.parents):
        raise ValueError(f"Unsafe Hub cache path {filename!r}")
    if path.is_symlink():
        if blobs is None or blobs.is_symlink() or not path.is_file() or blobs.resolve() not in path.resolve().parents:
            raise ValueError(f"Unsafe Hub cache path {filename!r}")
    elif root.resolve() not in path.resolve().parents:
        raise ValueError(f"Unsafe Hub cache path {filename!r}")
    return path


def hf_cache_dir() -> Path:
    home = Path(os.getenv("HF_HOME") or "~/.cache/huggingface").expanduser()
    return Path(os.getenv("HF_HUB_CACHE") or home / "hub").expanduser()


def _files(siblings, allow_patterns):
    names = [validate_relative_path(item["rfilename"]) for item in siblings]
    if allow_patterns is not None:
        return [str(p) for p in names if any(p.match(pattern) for pattern in allow_patterns)]
    # Only the root checkpoint is loaded by the directory adapter.
    files = [p.name for p in names if len(p.parts) == 1]
    safe = [n for n in files if n.endswith((".safetensors", ".safetensors.index.json"))]
    gguf = [n for n in files if n.lower().endswith(".gguf")]
    if not safe and len(gguf) > 1:
        raise RuntimeError("Multiple GGUF files. Select one with allow_patterns.")
    return [n for n in files if n in _SIDECARS or n.startswith("tokenizer") and n.endswith(".json")] + (safe or gguf)


class _HubRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, loopback=None):
        self.loopback = loopback

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        local = (target.scheme == "http" and self.loopback is not None
                 and target.netloc == self.loopback)
        if not target.hostname or target.username is not None or (target.scheme != "https" and not local):
            raise ValueError("Unsafe Hub redirect, expected HTTPS without credentials")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        # Hub LFS responses often supply validators on the redirect to a CDN.
        # Keep them local to this request chain, outside the outgoing headers.
        if hasattr(req, "hub_links"):
            redirected.hub_links = req.hub_links
            req.hub_links.append(headers)
        return redirected


def _open(opener, url, token, offset=0, etag=None, links=None):
    req = urllib.request.Request(url)
    if links is not None:
        req.hub_links = links
    if token:
        # Signed CDN redirects must never receive the Hub bearer token.
        req.add_unredirected_header("Authorization", "Bearer " + token)
    if offset:
        req.add_header("Range", f"bytes={offset}-")
        if etag:
            req.add_header("If-Range", etag)
    return opener.open(req, timeout=60)


def _atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(text.encode("utf-8"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def _exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:
        # Exclusive creation also serializes processes. Never break another
        # writer's lock on timeout, even if the owner appears to have exited.
        guard = path.with_suffix(".busy")
        deadline = time.monotonic() + 300
        while True:
            try:
                guard.touch(exist_ok=False)
                break
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Timed out waiting for Hub download lock")
                time.sleep(.1)
        try:
            yield
        finally:
            guard.unlink()
    else:
        # Keep the inode stable for callers already blocked in flock.
        with path.open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield


class _IntegrityError(RuntimeError):
    pass


def _consistent(label, *values):
    known = [value for value in values if value is not None]
    if known and any(item != known[0] for item in known):
        raise _IntegrityError(f"Conflicting Hub {label}")
    return known[0] if known else None


def _size(value):
    if value is None:
        return None
    if not re.fullmatch(r"[0-9]{1,20}", str(value)):
        raise _IntegrityError("Invalid Hub file size")
    return int(value)


def _digest(value):
    if value is not None and (not isinstance(value, str) or not re.fullmatch("[0-9a-fA-F]{64}", value)):
        raise _IntegrityError("Invalid Hub SHA-256")
    return value.lower() if value else None


def _resume(part, sidecar, size, digest):
    if not part.is_file() or not sidecar.is_file():
        return 0, {}
    try:
        saved = json.loads(sidecar.read_text())
        offset = part.stat().st_size
        total = _consistent("size", size, _size(saved["size"]))
        _consistent("SHA-256", digest, _digest(saved["sha256"]))
        etag = saved["etag"]
        if etag is not None and (not isinstance(etag, str) or not etag.isprintable()):
            return 0, {}
        if (etag or digest or saved["sha256"]) and offset and (total is None or offset < total):
            return offset, saved
    except (ValueError, TypeError, KeyError, _IntegrityError):
        pass
    return 0, {}


def _response_meta(response, offset, saved, size, digest, links):
    headers = response.headers
    linked = [*links, headers]
    tags = [h["X-Linked-Etag"] for h in linked if h.get("X-Linked-Etag")]
    etag = _consistent("linked ETag", *tags) or headers.get("ETag")
    if headers.get("ETag"):
        tags.append(headers["ETag"])
    hashes = [tag.strip('"').lower() for tag in tags if re.fullmatch("[0-9a-fA-F]{64}", tag.strip('"'))]
    length = _size(headers.get("Content-Length"))
    total = None
    if response.status == 206 and offset:
        span = re.fullmatch(r"bytes ([0-9]{1,20})-([0-9]{1,20})/([0-9]{1,20})", headers.get("Content-Range", ""))
        if not span or int(span[1]) != offset or int(span[2])+1 != int(span[3]) or int(span[3]) <= offset:
            raise _IntegrityError("Invalid partial response Content-Range")
        total = int(span[3])
        if saved["etag"] and etag and saved["etag"] != etag:
            raise _IntegrityError("Hub ETag changed during resume")
    elif response.status == 200:
        offset, saved = 0, {}
    else:
        raise _IntegrityError(f"Unexpected HTTP status {response.status} for Hub download")
    size = _consistent("size", size, total, _size(saved.get("size")), *(_size(h.get("X-Linked-Size")) for h in linked),
                       offset+length if length is not None else None)
    digest = _consistent("SHA-256", digest, _digest(saved.get("sha256")), *hashes)
    return offset, dict(etag=etag or saved.get("etag"), size=size, sha256=digest)


def _download(snapshot, filename, url, token, opener, item):
    root = snapshot.parent.parent
    key = hashlib.sha256(f"{snapshot.name}/{filename}".encode()).hexdigest()
    lock = _within(root, f".selkie-locks/{key}.lock")
    with _exclusive(lock):
        dest = _within(snapshot, filename, blobs=root/"blobs")
        if dest.is_file():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = _within(snapshot, filename + ".part")
        sidecar = _within(snapshot, filename + ".part.meta")
        try:
            lfs = item.get("lfs") or {}
            size = _consistent("size", _size(lfs.get("size")), _size(item.get("size")))
            digest = _digest(lfs.get("sha256"))
            offset, saved = _resume(part, sidecar, size, digest)
            links = []
            with _open(opener, url, token, offset, saved.get("etag"), links) as response:
                offset, meta = _response_meta(response, offset, saved, size, digest, links)
                with part.open("ab" if offset else "wb") as stream:
                    _atomic_write(sidecar, json.dumps(meta))
                    shutil.copyfileobj(response, stream, length=1024*1024)
                if meta["size"] is not None and part.stat().st_size != meta["size"]:
                    raise _IntegrityError(f"Incomplete or oversized Hub download of {filename}")
                if meta["sha256"]:
                    with part.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
                            raise _IntegrityError(f"SHA-256 mismatch for {filename}")
            os.replace(part, dest)
            sidecar.unlink(missing_ok=True)
        except _IntegrityError:
            part.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)
            raise


_MANIFEST = ".selkie_manifest.json"


def _complete(snapshot, patterns):
    if not snapshot.is_dir():
        return False
    blobs = snapshot.parent.parent/"blobs"
    present = set()
    for path in snapshot.rglob("*"):
        name = path.relative_to(snapshot).as_posix()
        _within(snapshot, name, blobs=blobs)
        if name.endswith((".part", ".part.meta")):
            return False
        if path.is_file() and name != _MANIFEST:
            present.add(name)
    manifest = _within(snapshot, _MANIFEST)
    if manifest.is_file():
        try:
            record = json.loads(manifest.read_text())
            if (record["sha"] != snapshot.name or not record["files"]
                    or not present.issuperset(record["files"])):
                return False
            if record["allow_patterns"] is not None and record["allow_patterns"] != patterns:
                return False
            present = set(record["files"])
        except (KeyError, ValueError, TypeError):
            return False
    if patterns is not None:
        return any(PurePosixPath(name).match(p) for name in present for p in patterns)
    return "config.json" in present or any(name.lower().endswith(".gguf") for name in present)


def resolve_or_download_hf_repo(repo_id: str, *, revision: str = "main", allow_patterns=None,
                                token: str | None = None, cache_dir: Path | None = None,
                                endpoint: str | None = None) -> Path:
    """Resolve a branch to a pinned snapshot, publishing the ref after all files finish."""
    if not _valid_id(repo_id):
        raise ValueError(f"Invalid Hub repository {repo_id!r}")
    if not isinstance(revision, str) or ".." in revision or not _COMPONENT.fullmatch(revision):
        raise ValueError(f"Invalid Hub revision {revision!r}")
    cache = Path(cache_dir) if cache_dir is not None else hf_cache_dir()
    root = _within(cache, "models--" + repo_id.replace("/", "--"))
    ref = _within(root, "refs/" + revision)
    patterns = None if allow_patterns is None else (
        [allow_patterns] if isinstance(allow_patterns, str) else sorted(allow_patterns))

    def snapshot_for(sha):
        if not isinstance(sha, str) or ".." in sha or not _COMPONENT.fullmatch(sha):
            raise ValueError("Invalid Hub commit id")
        return _within(root, "snapshots/" + sha)

    if os.getenv("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        snapshot = snapshot_for(ref.read_text().strip() if ref.is_file() else revision)
        if _complete(snapshot, patterns):
            return snapshot
        raise RuntimeError(f"HF_HUB_OFFLINE=1 is set and {repo_id}@{revision} is not cached locally")

    base = (endpoint or os.getenv("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    loopback = (parsed.netloc if endpoint and parsed.scheme == "http"
                and parsed.hostname in ("localhost", "127.0.0.1", "::1") else None)
    if (not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment
            or (parsed.scheme != "https" and not loopback)):
        raise ValueError("Expected an HTTPS Hub endpoint")
    opener = urllib.request.build_opener(_HubRedirect(loopback))
    token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    try:
        with _open(opener, f"{base}/api/models/{repo_id}/revision/{revision}?blobs=true", token) as response:
            info = json.load(response)
        sha = info["sha"]
        snapshot = snapshot_for(sha)
        items = {item["rfilename"]: item for item in info["siblings"]}
        files = _files(info["siblings"], patterns)
        if not files:
            raise RuntimeError(f"No matching model files in {repo_id}@{revision}")
        if any(name == _MANIFEST or name.endswith((".part", ".part.meta")) for name in files):
            raise ValueError("Reserved Hub snapshot filename")
        snapshot.mkdir(parents=True, exist_ok=True)
        manifest = _within(snapshot, _MANIFEST)
        # An interrupted first download must not look like an external cache.
        manifest.touch(exist_ok=True)
        for filename in files:
            url = f"{base}/{repo_id}/resolve/{sha}/{urllib.parse.quote(filename)}"
            _download(snapshot, filename, url, token, opener, items[filename])
        _atomic_write(manifest, json.dumps(dict(sha=sha, files=files, allow_patterns=patterns)))
        _atomic_write(ref, sha)
    except (http.client.HTTPException, urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"Hub download failed for {repo_id}@{revision}: {exc}") from exc
    return snapshot
