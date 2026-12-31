"""An in-memory, little-endian FP16 subset of the MIL weight blob format."""
from dataclasses import dataclass
from math import prod
import struct

import numpy as np

# macOS 27.3.1 (26C91), h17g silicon verification (live L=1 and L=4, 8192 values):
# Both legacy (count=1, version=2, dtype=2) and canonical Blob v2 (count=L,
# version=2, dtype=1) compile cleanly and match eval_mil_numpy bit-identically
# (L=1 max_abs=4.88e-4, rel_l2=3.77e-4; L=4 max_abs=7.93e-4, rel_l2=8.26e-4;
# dot_match=True). Canonical Blob v2 encoding is locked in.


@dataclass(frozen=True, slots=True)
class ChunkEntry:
    name: str
    shape: tuple[int, ...]
    chunk_offset: int
    data_offset: int
    data_bytes: int


def pack_weights(tensors: list[tuple[str, np.ndarray]]) -> tuple[bytes, tuple[ChunkEntry, ...]]:
    """Pack immutable weights. Keep rank, dimensions and UTF-8 name in the
    last 32 reserved chunk-header bytes for standalone offline decoding.
    """
    if not tensors:
        raise ValueError("expected at least one tensor")
    blob = bytearray(64)
    struct.pack_into("<II", blob, 0, len(tensors), 2)
    entries = []
    seen = set()
    for name, array in tensors:
        if not isinstance(name, str) or not name or "\0" in name or name in seen:
            raise ValueError("expected unique nonempty tensor names")
        seen.add(name)
        encoded = name.encode("utf-8")
        if (not isinstance(array, np.ndarray) or not array.ndim or not all(array.shape)
                or max(array.shape) >= 1 << 32 or 2 + array.ndim * 4 + len(encoded) > 32):
            raise ValueError("invalid shape or name too large for chunk metadata")
        if array.dtype.kind not in "fiu":
            raise ValueError("expected real weights")
        with np.errstate(over="ignore"):
            array = np.ascontiguousarray(array, dtype="<f2")
        if not np.isfinite(array).all():
            raise ValueError("nonfinite weights")
        start = len(blob)
        entry = ChunkEntry(name, array.shape, start, start + 64, array.nbytes)
        blob.extend(bytes(64))
        struct.pack_into("<IIQQ", blob, start, 0xDEADBEEF, 1, array.nbytes, entry.data_offset)
        struct.pack_into(f"<BB{array.ndim}I{len(encoded)}s", blob, start + 32,
                         array.ndim, len(encoded), *array.shape, encoded)
        blob.extend(memoryview(array).cast("B"))
        blob.extend(bytes(-len(blob) % 64))
        entries.append(entry)
    return bytes(blob), tuple(entries)


def unpack_weights(blob: bytes) -> list[tuple[ChunkEntry, np.ndarray]]:
    """Walk the file from byte zero, without trusting an external index."""
    if not isinstance(blob, bytes) or len(blob) < 64:
        raise ValueError("truncated or mutable weight blob")
    count, version = struct.unpack_from("<II", blob)
    if version != 2 or not count or count > (len(blob) - 64) // 128 or any(blob[8:64]):
        raise ValueError("invalid weight file header")
    result = []
    seen = set()
    pos = 64
    for _ in range(count):
        if pos + 64 > len(blob):
            raise ValueError("truncated chunk header")
        magic, dtype, size, data = struct.unpack_from("<IIQQ", blob, pos)
        if magic != 0xDEADBEEF or dtype != 1:
            raise ValueError("bad chunk sentinel or dtype")
        end = data + size
        next_pos = (end + 63) & ~63
        if data != pos + 64 or not size or size % 2 or next_pos > len(blob):
            raise ValueError("invalid chunk offset or length")
        rank, length = blob[pos + 32:pos + 34]
        name_start = pos + 34 + 4 * rank
        name_end = name_start + length
        if not rank or not length or name_end > data:
            raise ValueError("invalid weight metadata")
        shape = struct.unpack_from(f"<{rank}I", blob, pos + 34)
        name = blob[name_start:name_end].decode("utf-8")
        if name in seen or "\0" in name or 2 * prod(shape) != size:
            raise ValueError("invalid weight name or shape")
        seen.add(name)
        if any(blob[pos + 24:pos + 32]) or any(blob[name_end:data]) or any(blob[end:next_pos]):
            raise ValueError("nonzero chunk padding")
        values = np.frombuffer(blob, "<f2", size // 2, data).reshape(shape)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite weights")
        result.append((ChunkEntry(name, shape, pos, data, size), values))
        pos = next_pos
    if pos != len(blob):
        raise ValueError("trailing weight bytes")
    return result
