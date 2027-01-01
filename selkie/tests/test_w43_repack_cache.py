"""Cache publication, integrity, recency and pinning without device libraries."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from threading import Event

import pytest

from selkie import repack_cache as cache
from selkie.repack_cache import RepackCache, build_manifest, cache_key


def manifest(i=0):
    return dict(schema_version=1, packer_version=1, realpath="/weights", file_size=1000,
                mtime_ns=i, safetensors_header_sha256="ab"*32, arch_atom_id="sm89_lop3_col4",
                codec="q4_g64", atom_digest="cd"*32, source_abi="row_major",
                target_abi="col4", tensor_names=["a", "b"], conversion="exact")


def put(c, i, data=b"1234"):
    m = manifest(i)
    key = cache_key(m)
    c.put(key, m, data)
    return key


def test_key():
    m = manifest()
    first = cache_key(m)
    assert first == cache_key(dict(reversed(list(m.items()))))
    for field in m:
        assert first != cache_key(dict(m, **{field: "changed"}))
    with pytest.raises(ValueError):
        cache_key(dict(m, score=float("nan")))


def test_header_only_hit(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    raw = b'{"a":{"dtype":"U8","shape":[8192],"data_offsets":[0,8192]}}'
    frame = len(raw).to_bytes(8, "little") + raw
    path.write_bytes(frame + bytes(8192))
    options = dict(arch_atom_id="sm89_lop3_col4", codec="q4_g64", atom_digest="a"*64)
    m = build_manifest(path, **options)
    assert m["safetensors_header_sha256"] == sha256(frame).hexdigest()
    assert m["file_size"] == path.stat().st_size and m["mtime_ns"] == path.stat().st_mtime_ns
    c = RepackCache(tmp_path / "cache")
    key = cache_key(m)
    payload = c.put(key, m, [b"packed", memoryview(b" bytes")])
    checks, offsets = [], []
    checksum = cache._checksum
    original = Path.open

    def spy(p, *args, **kwargs):
        if p == payload:
            pytest.fail("payload opened during lookup")
        f = original(p, *args, **kwargs)
        if p == path:
            read = f.read

            def counted(size=-1):
                part = read(size)
                offsets.append(f.tell())
                return part

            f.read = counted
        return f

    monkeypatch.setattr(cache, "_checksum", lambda p: checks.append(p) or checksum(p))
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", spy)
        assert c.lookup(cache_key(build_manifest(path, **options))) == payload
    assert max(offsets) == len(frame)
    assert c.get(key) == b"packed bytes" and not checks
    assert c.get(key, verify_payload_sha256=True) == b"packed bytes" and checks == [payload]


@pytest.mark.parametrize("bad", [b"abc", b"123", b"1235", b"12345"])
def test_corrupt(tmp_path, bad):
    c = RepackCache(tmp_path)
    key = put(c, 1)
    p = c.lookup(key)
    before_mtime_ns = p.stat().st_mtime_ns
    p.write_bytes(bad)
    if sys.platform == "win32":
        # A same-size overwrite can leave the signature unchanged within one tick.
        st = p.stat()
        if st.st_mtime_ns == before_mtime_ns:
            os.utime(p, ns=(st.st_atime_ns, before_mtime_ns + 1_000_000_000))
    assert c.lookup(key) is None
    assert c.get(key, verify_payload_sha256=True) is None
    with pytest.raises(ValueError, match="corrupt"):
        c.get(key, strict=True)


def test_explicit_audit(tmp_path):
    c = RepackCache(tmp_path)
    key = put(c, 1)
    path = c.lookup(key).with_suffix(".json")
    info = json.loads(path.read_text())
    info["sha256"] = "0"*64
    path.write_text(json.dumps(info))
    assert c.get(key, verify_payload_sha256=True) is None
    with pytest.raises(ValueError):
        RepackCache(tmp_path, verify_payload_sha256=True, strict=True).get(key)


def test_rollback_and_cleanup(tmp_path):
    c = RepackCache(tmp_path)
    key = put(c, 1)

    def broken():
        yield b"partial"
        raise OSError("disk full")

    with pytest.raises(OSError):
        put(c, 1, broken())
    assert c.get(key) == b"1234" and not list(tmp_path.glob(".tmp.*"))
    for prefix in (".tmp.crash", f".tmp.{key}.crash"):
        (tmp_path / prefix).write_bytes(b"partial")
    c = RepackCache(tmp_path)
    assert c.get(key) == b"1234" and not list(tmp_path.glob(".tmp.*"))
    with pytest.raises(ValueError):
        c.put(key, manifest(2), b"bad key")


def test_locked_temp_survives_reopen(tmp_path):
    c = RepackCache(tmp_path)
    started, resume = Event(), Event()

    def slow():
        yield b"first"
        started.set()
        assert resume.wait(5)
        yield b"second"

    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(put, c, 1, slow())
        try:
            assert started.wait(5)
            other = RepackCache(tmp_path)
            assert len(list(tmp_path.glob(".tmp.*"))) == 1
        finally:
            resume.set()
        key = job.result()
    assert other.get(key) == b"firstsecond"


def test_concurrent_writers(tmp_path):
    c = RepackCache(tmp_path, verify_payload_sha256=True, strict=True)
    values = [bytes([i])*1024 for i in range(16)]

    def write(data):
        key = put(RepackCache(tmp_path), 2, (data for _ in range(4)))
        assert c.get(key) in [value*4 for value in values]

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(write, values))
    assert not list(tmp_path.glob(".tmp.*")) and c.stats()["entries"] == 1


def test_lru_and_nested_pins(tmp_path):
    c = RepackCache(tmp_path, max_bytes=8)
    a, b = put(c, 1), put(c, 2)
    assert c.get(a)
    d = put(c, 3)
    assert c.lookup(b) is None and c.get(d) and c.get(a)
    with c.pin(a) as p, c.pin(a):
        with c.pin(d):
            c.max_bytes = 1
            c.evict_to_budget()
            assert c.stats()["over_budget_pinned"] and c.stats()["total_bytes"] == 8
            other = RepackCache(tmp_path, max_bytes=0)
            assert p.exists() and other.get(d)
            with pytest.raises(RuntimeError):
                put(other, 1)
        assert c.lookup(d) is None and p.exists() and c.stats()["over_budget_pinned"]
    assert not p.exists() and not c.stats()["over_budget_pinned"]


def test_skip_pinned_oldest(tmp_path):
    c = RepackCache(tmp_path, max_bytes=8)
    a = put(c, 1)
    with c.pin(a):
        b, d = put(c, 2), put(c, 3)
        assert c.get(a) and c.get(d) and not c.get(b)
