"""Validated safetensors manifests and borrowed, aligned chunks of raw bytes."""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import prod
import mmap
import os
from pathlib import Path

import numpy as np


_DTYPES = {
    "U4": "u1", "U8": "u1", "I8": "i1", "U16": "<u2", "U32": "<u4",
    "F8_E4M3": "u1", "FP8": "u1", "BF16": "<u2", "F16": "<f2",
    "F32": "<f4", "I32": "<i4", "I64": "<i8",
    "F8_E4M3FN": "u1", "F8_E4M3FNUZ": "u1", "F8_E8M0": "u1",
}


@dataclass(frozen=True, slots=True)
class TensorEntry:
    path: Path
    name: str
    dtype: str
    shape: tuple[int, ...]
    header_len: int
    data_offsets: tuple[int, int]

    @property
    def nbytes(self):
        return self.data_offsets[1] - self.data_offsets[0]


def tensor_data_offset(entry):
    return 8 + entry.header_len + entry.data_offsets[0]


def check_alignment(offset, alignment):
    if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("alignment must be a positive power of two")
    return offset >= 0 and offset % alignment == 0


def require_alignment(offset, alignment):
    if not check_alignment(offset, alignment):
        raise ValueError(f"offset {offset} is not aligned to {alignment} bytes")


def aligned_buffer(size, alignment):
    require_alignment(0, alignment)
    if type(size) is not int or size < 0:
        raise ValueError("invalid storage size")
    raw = np.empty(size + alignment - 1, np.uint8)
    start = -raw.ctypes.data % alignment
    return raw[start:start + size]


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _shards(path):
    if not path.is_dir():
        return path.parent, [path.name], None
    index = path / "model.safetensors.index.json"
    if index.exists():
        if index.resolve().parent != path.resolve():
            raise ValueError("invalid index path")
        doc = json.loads(index.read_bytes(), object_pairs_hook=_unique)
        files = doc.get("weight_map") if isinstance(doc, dict) else None
        if not isinstance(files, dict) or not files or not all(isinstance(x, str) for x in files.values()):
            raise ValueError("invalid weight index")
        return path, sorted(set(files.values())), files
    names = [p.name for p in path.glob("*.safetensors")]
    if len(names) != 1:
        raise ValueError("expected one shard or model.safetensors.index.json")
    return path, names, None


def _entries(path, size, raw, length):
    header = json.loads(raw.decode("utf8"), object_pairs_hook=_unique)
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    meta = header.pop("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
        raise ValueError("invalid safetensors metadata")
    entries = []
    for key, info in header.items():
        if not isinstance(info, dict):
            raise ValueError(f"invalid entry {key}")
        dtype, shape, offsets = (info.get(k) for k in ("dtype", "shape", "data_offsets"))
        if (not isinstance(dtype, str) or dtype not in _DTYPES or not isinstance(shape, list)
                or not all(type(i) is int and i >= 0 for i in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or not all(type(i) is int for i in offsets)):
            raise ValueError(f"invalid dtype, shape or offsets for {key}")
        count = prod(shape) * np.dtype(_DTYPES[dtype]).itemsize
        if dtype == "U4":
            if not shape or shape[-1] % 2:
                raise ValueError("packed U4 requires an even last dimension")
            count //= 2
        if offsets[1] - offsets[0] != count:
            raise ValueError(f"wrong byte count for {key}")
        entries.append(TensorEntry(path, key, dtype, tuple(shape), size, tuple(offsets)))
    cursor = 0
    for entry in sorted(entries, key=lambda e: e.data_offsets):
        if entry.data_offsets[0] != cursor:
            raise ValueError("non-contiguous safetensors offsets")
        cursor = entry.data_offsets[1]
        yield entry
    if 8 + size + cursor != length:
        raise ValueError("truncated or trailing data in safetensors file")


class WeightStream:
    """Parse once. Each iterator's chunk is valid until the next iteration."""

    def __init__(self, path, *, strict_alignment=None):
        root, names, files = _shards(Path(path))
        self.entries = {}
        self.peak_buffer_bytes = self.total_bytes_read = 0
        self.shard_stats = []
        self.shard_headers = {}
        digest = sha256()
        if files is not None:
            digest.update(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())
        for name in names:
            shard = root / name
            if (Path(name).name != name or "\\" in name or not name.endswith(".safetensors")
                    or shard.resolve().parent != root.resolve()):
                raise ValueError("invalid safetensors shard name")
            with shard.open("rb", buffering=0) as f:
                stat = os.fstat(f.fileno())
                prefix = f.read(8)
                size = int.from_bytes(prefix, "little")
                if not 2 <= size <= min(100_000_000, stat.st_size - 8):
                    raise ValueError("invalid safetensors header length")
                raw = f.read(size)
            self.shard_stats.append((name, stat.st_size, stat.st_mtime_ns))
            shard_digest = sha256(prefix)
            shard_digest.update(raw)
            self.shard_headers[name] = shard_digest.hexdigest()
            digest.update(prefix)
            digest.update(raw)
            for entry in _entries(shard, size, raw, stat.st_size):
                if entry.name in self.entries or files is not None and files.get(entry.name) != name:
                    raise ValueError("duplicate or incorrectly indexed tensor")
                if strict_alignment is not None:
                    require_alignment(tensor_data_offset(entry), strict_alignment)
                self.entries[entry.name] = entry
        if files is not None and files.keys() != self.entries.keys():
            raise ValueError("missing indexed tensor")
        self.header_sha256 = digest.hexdigest()

    def stream_tensor_chunks(self, entry_or_name, *, chunk_bytes=4 << 20, alignment=256,
                             dontneed: bool = True):
        entry = self.entries[entry_or_name] if isinstance(entry_or_name, str) else entry_or_name
        if entry != self.entries[entry.name]:
            raise ValueError("foreign tensor entry")
        for offset, part, last in stream_tensor_chunks(entry, chunk_bytes=chunk_bytes,
                                                       alignment=alignment, dontneed=dontneed):
            self.peak_buffer_bytes = max(self.peak_buffer_bytes, part.nbytes)
            self.total_bytes_read += part.nbytes
            yield offset, part, last


def madvise_dontneed(mm, offset: int, length: int) -> None:
    if length > 0 and hasattr(mm, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        page = offset - offset % mmap.PAGESIZE
        try:
            mm.madvise(mmap.MADV_DONTNEED, page, offset + length - page)
        except (OSError, ValueError):
            pass


def stream_tensor_chunks(entry, *, chunk_bytes=4 << 20, alignment=256, dontneed: bool = True):
    """Stream one TensorEntry. Use WeightStream.stream_tensor_chunks for names."""
    if type(chunk_bytes) is not int or not 64 <= chunk_bytes <= 64 << 20:
        raise ValueError("chunk size must be between 64 bytes and 64 MiB")
    buf = aligned_buffer(min(chunk_bytes, entry.nbytes), alignment)
    start = tensor_data_offset(entry)
    with entry.path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if start + entry.nbytes > len(mm):
            raise ValueError("truncated tensor")
        for offset in range(0, entry.nbytes, chunk_bytes):
            length = min(chunk_bytes, entry.nbytes - offset)
            pos = start + offset
            buf[:length] = np.frombuffer(mm, np.uint8, length, pos)
            if dontneed:
                madvise_dontneed(mm, pos, length)
            yield offset, buf[:length], offset + length == entry.nbytes


def safetensors_header_sha256(path):
    return WeightStream(path).header_sha256
