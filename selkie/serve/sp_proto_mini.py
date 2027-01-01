"""Read SentencePiece ModelProto data and Darts-clone normalization tables."""
from dataclasses import dataclass
import math
import struct


def _varint(data, pos):
    value = 0
    for shift in range(0, 70, 7):
        if pos == len(data):
            raise ValueError("truncated varint")
        byte = data[pos]
        pos += 1
        if shift == 63 and byte > 1:
            raise ValueError("varint overflow")
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("varint overflow")


def _fields(data):
    pos = 0
    while pos < len(data):
        tag, pos = _varint(data, pos)
        field, wire = divmod(tag, 8)
        if not 0 < field < 2**29:
            raise ValueError("invalid field number")
        if wire == 0:
            value, pos = _varint(data, pos)
        else:
            if wire == 2:
                size, pos = _varint(data, pos)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError("unsupported wire type")
            if size > len(data) - pos:
                raise ValueError("truncated field")
            value = data[pos:pos + size]
            pos += size
        yield (field, wire), value


class PrecompiledCharsMap:
    """Match the longest byte prefix at each UTF-8 character boundary."""

    def __init__(self, blob: bytes):
        self.units = ()
        if not blob:
            return
        size = int.from_bytes(blob[:4], "little")
        if not size or size % 4 or 4 + size > len(blob):
            raise ValueError("invalid trie size")
        self.units = struct.unpack_from(f"<{size // 4}I", blob, 4)
        pool = blob[4 + size:]
        if pool and pool[-1]:
            raise ValueError("unterminated string pool")
        self.strings = {}
        pos = 0
        while pos < len(pool):
            end = pool.index(0, pos)
            self.strings[pos] = pool[pos:end].decode("utf-8")
            pos = end + 1
        if self.units[0] & 0x800001FF:
            raise ValueError("invalid trie root")
        for i, unit in enumerate(self.units):
            if unit & 0x80000000:
                if (unit & 0x7FFFFFFF) not in self.strings:
                    raise ValueError("invalid pool offset")
            elif unit & 256 and not self._unit(self._base(i)) & 0x80000000:
                raise ValueError("missing trie leaf")
        self._base(0)

    def _unit(self, index):
        if index >= len(self.units):
            raise ValueError("trie index out of bounds")
        return self.units[index]

    def _base(self, index):
        unit = self.units[index]
        base = index ^ ((unit >> 10) << ((unit >> 6) & 8))
        self._unit(base)
        return base

    def normalize(self, text: str) -> str:
        if not self.units:
            return text
        data = text.encode()
        out = []
        start = 0
        while start < len(data):
            base = self._base(0)
            stop = start
            for j in range(start, len(data)):
                byte = data[j]
                if not byte:
                    break
                index = base ^ byte
                unit = self._unit(index)
                if unit & 0x800000FF != byte:
                    break
                base = self._base(index)
                if unit & 256:
                    stop = j + 1
                    replacement = self.strings[self._unit(base) & 0x7FFFFFFF]
            if stop == start:
                stop += 1
                while stop < len(data) and data[stop] & 192 == 128:
                    stop += 1
                replacement = data[start:stop].decode()
            elif stop < len(data) and data[stop] & 192 == 128:
                raise ValueError("trie match splits UTF-8 character")
            out.append(replacement)
            start = stop
        return "".join(out)

    __call__ = normalize


@dataclass
class Model:
    pieces: list[tuple[str, float, int]]
    trainer: dict
    normalizer: dict


def _byte_ids(pieces, spec):
    ids = {w: i for i, (w, _, k) in enumerate(pieces) if k == 6}
    if spec["byte_fallback"] and ids.keys() != {f"<0x{i:02X}>" for i in range(256)}:
        raise ValueError("incomplete byte vocabulary")
    return ids


def parse_model(data: bytes) -> Model:
    pieces, trainer, norm = [], {}, {}
    active = set()
    for tag, value in _fields(data):
        if tag == (1, 2):
            record = dict(_fields(value))
            word = record.get((1, 2), b"").decode()
            score, = struct.unpack("<f", record.get((2, 5), bytes(4)))
            kind = record.get((3, 0), 1)
            if not word or not math.isfinite(score) or kind not in range(1, 7):
                raise ValueError("invalid piece")
            if kind != 5:
                if word in active:
                    raise ValueError("duplicate piece")
                active.add(word)
            pieces.append((word, score, kind))
        elif tag == (2, 2):
            trainer.update(_fields(value))
        elif tag == (3, 2):
            norm.update(_fields(value))
    spec = dict(model_type=trainer.get((3, 0), 1), byte_fallback=bool(trainer.get((35, 0), 0)))
    if not active or spec["model_type"] not in (1, 2):
        raise ValueError("expected a nonempty Unigram or BPE model")
    for field, name, default in ((40, "unk_id", 0), (41, "bos_id", 1),
                                 (42, "eos_id", 2), (43, "pad_id", -1)):
        raw = trainer.get((field, 0), default)
        index = ((raw + 2**31) & 0xFFFFFFFF) - 2**31
        if not -1 <= index < len(pieces):
            raise ValueError(f"invalid {name}")
        spec[name] = index
    flags = {key: bool(norm.get((i, 0), 1)) for i, key in enumerate(
        ("add_dummy_prefix", "remove_extra_whitespaces", "escape_whitespaces"), 3)}
    flags["precompiled_charsmap"] = norm.get((2, 2), b"")
    PrecompiledCharsMap(flags["precompiled_charsmap"])
    _byte_ids(pieces, spec)
    return Model(pieces, spec, flags)


def convert(model: Model) -> tuple[dict, dict]:
    pieces, spec = model.pieces, model.trainer
    unused = {i: w for i, (w, _, k) in enumerate(pieces) if k == 5}
    unk = spec["unk_id"]
    inner = dict(unused_tokens=unused, byte_fallback=spec["byte_fallback"],
                 byte_ids=_byte_ids(pieces, spec), unk_id=unk if unk >= 0 and unk not in unused else None)
    if spec["model_type"] == 1:
        inner.update(type="Unigram", vocab=[[w, s] for w, s, k in pieces if k != 5],
                     token_ids=[i for i in range(len(pieces)) if i not in unused],
                     normal_tokens={w for w, _, k in pieces if k == 1})
    elif spec["model_type"] == 2:
        merge_scores = {w: s for w, s, k in pieces if k == 1}
        for w, s, k in pieces:
            if k == 5 and w not in merge_scores:
                merge_scores[w] = s
        inner.update(type="BPE", vocab={w: i for i, (w, _, k) in enumerate(pieces) if k != 5},
                     sp_scores={w: s for w, s, k in pieces if k == 1},
                     sp_merge_scores=merge_scores)
    else:
        raise ValueError("unsupported model type")
    added = [dict(content=w, id=i, special=k == 3) for i, (w, _, k) in enumerate(pieces)
             if k in (3, 4)]
    options = dict(add_bos_token=False, add_eos_token=False, sp_normalizer=model.normalizer.copy())
    for name in ("bos", "eos", "pad", "unk"):
        i = spec[name + "_id"]
        if i >= 0 and i not in unused:
            options[name + "_token_id"] = i
            options[name + "_token"] = pieces[i][0]
    return dict(model=inner, added_tokens=added), options


def read_model(data: bytes) -> tuple[dict, dict]:
    return convert(parse_model(data))
