"""Extract one bounded text image from an ELF64 or Mach-O64 relocatable object.

Use --begin and --end for symbol boundaries (defaults to the full text section).
Each --marker VALUE:INDEX[:COUNT[:BITS]] specifies an exact immediate, ABI
value index, expected multiplicity and MOV width. Integers accept 0x prefixes.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import struct

X86, ARM = 1, 2
IMM32, MOV32, MOV64, BRANCH26, PAGE21, PAGEOFF12 = range(1, 7)
LANDING_PAD, LOCAL_RELOCS = 1, 2
WIDTH = {IMM32: 4, MOV32: 8, MOV64: 16, BRANCH26: 4, PAGE21: 4, PAGEOFF12: 4}


@dataclass(frozen=True)
class Marker:
    value: int
    value_index: int
    count: int = 1
    bits: int = 32


@dataclass(frozen=True, order=True)
class Hole:
    offset: int
    kind: int
    value_index: int
    addend: int = 0


@dataclass(frozen=True)
class Image:
    isa: int
    code: bytes
    holes: tuple[Hole, ...]
    flags: int


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _block(data, offset, size, alignment=1):
    _check(0 <= offset <= len(data) and 0 <= size <= len(data) - offset, "out of bounds")
    _check(alignment > 0 and not alignment & (alignment - 1) and not offset % alignment,
           "bad alignment")
    return data[offset:offset + size]


def _read(fmt, data, offset=0):
    record = struct.Struct("<" + fmt)
    return record.unpack(_block(data, offset, record.size))


def _string(table, index):
    _check(0 <= index < len(table), "bad string index")
    end = table.find(b"\0", index)
    _check(end >= 0, "unterminated string")
    return table[index:end].decode("utf8")


def _word(data, pos):
    return _read("I", data, pos)[0]


def _bounds(text, symbols, begin, end, isa):
    def find(name):
        results = [value for label, value in symbols if label == name]
        _check(len(results) == 1, "missing or ambiguous text symbol")
        return results[0]

    start = find(begin) if begin is not None else 0
    stop = find(end) if end is not None else len(text)
    _check(0 <= start < stop <= len(text) and stop - start <= 2048, "invalid image size")
    _check(isa == X86 or not (start | stop) & 3, "unaligned text")
    return start, stop


def _scale(w):
    if w & 0xffc00000 == 0x91000000:
        return 0
    _check(w & 0x3b000000 == 0x39000000, "bad page offset opcode")
    size = w >> 30
    if w & (1 << 23):
        if w & (1 << 26):
            _check(size == 0, "invalid SIMD size")
            return 4
        _check(size < 2 or (size == 2 and not w & (1 << 22)), "invalid load/store")
    return size


def _reloc(text, start, stop, pos, kind, target):
    _check(start <= pos <= stop - 4 and not pos % 4, "bad relocation offset")
    _check(start <= target < stop, "non-local relocation target")
    w = _word(text, pos)
    if kind == BRANCH26:
        _check(w & 0x7c000000 == 0x14000000 and not target % 4, "invalid branch")
    elif kind == PAGE21:
        _check(w & 0x9f000000 == 0x90000000, "invalid ADRP")
    else:
        _check(not (target - start) % (1 << _scale(w)), "unaligned page offset")
    return Hole(pos - start, kind, 0, target - start)


def _elf(data, begin, end):
    (ident, obj, machine, version, _, phoff, shoff, _, ehsize, _, phnum,
     entsize, count, names) = _read("16sHHIQQQIHHHHHH", data)
    _check(ident[:7] == b"\x7fELF\x02\x01\x01" and obj == version == 1
           and machine in (62, 183), "unsupported ELF object")
    _check(ehsize == 64 and not phnum and not phoff and entsize == 64
           and shoff >= 64 and 0 < names < count, "bad ELF tables")
    isa = X86 if machine == 62 else ARM
    sections = list(struct.iter_unpack("<IIQQQQIIQQ", _block(data, shoff, count * 64, 8)))
    bodies = []
    for _, typ, _, _, offset, length, link, _, align, stride in sections:
        _check(link < count and (not stride or length % stride == 0), "bad ELF section")
        bodies.append(_block(data, offset, length if typ != 8 else 0, align or 1))
    _check(sections[names][1] == 3, "bad section name table")
    labels = [_string(bodies[names], s[0]) for s in sections]
    _check(labels.count(".text") == 1, "missing or duplicate text")
    index = labels.index(".text")
    sec = sections[index]
    _check(sec[1] == 1 and sec[2] & 4 and not sec[3] and (isa == X86 or sec[8] >= 4),
           "invalid text section")
    text = bodies[index]
    tables, symbols = {}, []
    for i, sec in enumerate(sections):
        if sec[1] != 2:
            continue
        link = sec[6]
        _check(sec[9] == 24 and sections[link][1] == 3 and not sec[4] % 8
               and sec[7] <= sec[5] // 24, "invalid symbol table")
        table = tables[i] = []
        for key, _, _, owner, value, length in struct.iter_unpack("<IBBHQQ", bodies[i]):
            label = _string(bodies[link], key)
            _check(owner < count or owner in (0xfff1, 0xfff2), "invalid symbol section")
            if 0 < owner < count:
                _check(value + length <= sections[owner][5], "symbol outside section")
            if owner == index:
                symbols.append((label, value))
            table.append((owner, value))
    start, stop = _bounds(text, symbols, begin, end, isa)
    holes = []
    types = {275: PAGE21, 277: PAGEOFF12, 282: BRANCH26, 283: BRANCH26}
    for i, sec in enumerate(sections):
        if sec[1] not in (4, 9):
            continue
        link, owner = sec[6:8]
        stride = 24 if sec[1] == 4 else 16
        _check(0 < owner < count and link in tables and sec[9] == stride
               and not sec[4] % 8, "invalid relocation table")
        if owner != index:
            continue
        _check(isa == ARM and sec[1] == 4, "unsupported text relocations")
        for pos, info, addend in struct.iter_unpack("<QQq", bodies[i]):
            typ, sym = info & 0xffffffff, info >> 32
            _check(typ in types and sym < len(tables[link]), "unsupported relocation")
            section, value = tables[link][sym]
            _check(section == index, "external symbol")
            w = _word(text, pos)
            if typ == 277:
                _check(w & 0xffc00000 == 0x91000000, "expected ADD")
            if typ in (282, 283):
                _check(w >> 31 == typ - 282, "branch relocation mismatch")
            holes.append(_reloc(text, start, stop, pos, types[typ], value + addend))
    return isa, text[start:stop], holes


def _signed(value, bits):
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def _mach_reloc(text, address, index, entries, start, stop, sym_table=()):
    holes, pending = [], None
    for pos, info in entries:
        symbol = info & 0xffffff
        pcrel, width, external, typ = (info >> 24) & 1, (info >> 25) & 3, (info >> 27) & 1, info >> 28
        _check(width == 2, "wrong-width Mach relocation")
        if typ == 10:
            _check(pending is None and not pcrel and not external, "bad addend pair")
            pending = pos, _signed(symbol, 24)
            continue
        _check(typ in (2, 3, 4) and pcrel == (typ != 4), "unsupported Mach relocation")
        addend = 0
        if pending is not None:
            _check(pending[0] == pos, "unpaired addend")
            addend = pending[1]
            pending = None
        if not (start <= pos <= stop - 4):
            _check(0 <= pos <= len(text) - 4 and not pos % 4, "bad relocation offset")
            continue
        if external:
            _check(symbol < len(sym_table), "external Mach relocation")
            owner, sym_offset = sym_table[symbol]
            _check(owner == index and sym_offset is not None, "external Mach relocation")
            target = sym_offset
        else:
            _check(symbol == index, "unsupported Mach relocation")
            w = _word(text, pos)
            if typ == 2:
                target = pos + 4 * _signed(w & 0x3ffffff, 26)
            elif typ == 3:
                pages = ((w >> 29) & 3) | ((w >> 5) & 0x7ffff) << 2
                target = ((address + pos) & ~4095) + (_signed(pages, 21) << 12) - address
            else:
                target = (((w >> 10) & 4095) << _scale(w)) - (address & 4095)
        holes.append(_reloc(text, start, stop, pos, typ + 2, target + addend))
    _check(pending is None, "unpaired addend")
    return holes


def _mach(data, begin, end):
    magic, cpu, _, obj, ncmd, size, _, _ = _read("8I", data)
    _check((magic, cpu, obj) == (0xfeedfacf, 0x0100000c, 1), "unsupported Mach object")
    cmds = _block(data, 32, size)
    offset, sections, symtab = 0, [], None
    for _ in range(ncmd):
        cmd, length = _read("II", cmds, offset)
        _check(length >= 8 and not length % 8, "bad load command")
        body = _block(cmds, offset, length)
        offset += length
        if cmd == 0x19:
            _, _, _, _, _, fileoff, filesize, _, _, count, _ = _read("II16s4Q4I", body)
            _block(data, fileoff, filesize)
            _check(length == 72 + 80 * count, "bad segment size")
            for i in range(count):
                name, seg, addr, n, off, power, rel, nr, flags, _, _, _ = _read(
                    "16s16sQQ8I", body, 72 + i * 80)
                _check(power <= 31 and addr % (1 << power) == 0, "bad section alignment")
                zero = flags & 255 in (1, 12, 18)
                if not zero:
                    _check(32 + size <= fileoff <= off and off + n <= fileoff + filesize,
                           "section outside segment")
                code = _block(data, off, 0 if zero else n, 1 << power)
                entries = _block(data, rel, nr * 8, 4)
                sections.append((name.rstrip(b"\0"), seg.rstrip(b"\0"), addr, n, code, entries))
        elif cmd == 2:
            _check(symtab is None and length == 24, "bad symbol command")
            syms, count, strings, n = _read("4I", body, 8)
            symtab = _block(data, syms, count * 16, 8), _block(data, strings, n)
    _check(offset == size, "bad command size")
    indices = [i for i, sec in enumerate(sections, 1) if sec[:2] == (b"__text", b"__TEXT")]
    _check(len(indices) == 1, "missing or duplicate text")
    index = indices[0]
    _, _, address, _, text, entries = sections[index - 1]
    _check(not address % 4, "unaligned Mach text")
    symbols, sym_table = [], []
    if symtab is not None:
        for key, typ, owner, _, value in struct.iter_unpack("<IBBHQ", symtab[0]):
            name = _string(symtab[1], key).removeprefix("_")
            _check(owner <= len(sections), "invalid symbol section")
            sym_offset = None
            if typ & 0xe == 0xe:
                _check(owner > 0, "missing symbol section")
                base, length = sections[owner - 1][2:4]
                _check(base <= value <= base + length, "invalid symbol value")
                if owner == index:
                    sym_offset = value - address
                    symbols.append((name, sym_offset))
            sym_table.append((owner, sym_offset))
    start, stop = _bounds(text, symbols, begin, end, ARM)
    holes = _mach_reloc(text, address, index, struct.iter_unpack("<iI", entries), start, stop,
                        sym_table)
    return ARM, text[start:stop], holes


def _terminal(isa, code):
    if isa == ARM:
        _check(not len(code) % 4, "unaligned text")
        words = [w for w, in struct.iter_unpack("<I", code)]
        _check(not {0xd503233f, 0xd50323bf}.intersection(words), "PAC instruction")
        while words and words[-1] in (0, 0xd503201f):
            words.pop()
        _check(words and words[-1] == 0xd65f03c0, "missing RET")
        return len(words) * 4 - 4
    end = len(code)
    padding = ("660f1f840000000000", "0f1f840000000000", "0f1f8000000000",
               "660f1f440000", "0f1f440000", "0f1f4000", "0f1f00", "6690", "90", "00")
    while end and code[end-1] != 0xc3:
        for pad in padding:
            if code.endswith(bytes.fromhex(pad), 0, end):
                end -= len(pad) // 2
                break
        else:
            raise ValueError("missing RET")
    _check(end > 0, "missing RET")
    return end - 1


_X86_LEGACY = frozenset((0x66, 0x67, 0xf0, 0xf2, 0xf3, 0x26, 0x2e, 0x36, 0x3e, 0x64, 0x65))


def _x86_modrm_end(code, pos):
    if pos >= len(code):
        return None
    modrm = code[pos]
    pos += 1
    mod, rm = modrm >> 6, modrm & 7
    if mod != 3 and rm == 4:
        if pos >= len(code):
            return None
        sib = code[pos]
        pos += 1
        if mod == 0 and (sib & 7) == 5:
            pos += 4
    pos += 1 if mod == 1 else (4 if mod == 2 or (mod == 0 and rm == 5) else 0)
    return pos if pos <= len(code) else None


def _x86_mov_imm32_offsets(code):
    """Return exact imm32 operand offsets for decoded mov r32/rm32, imm32 instructions.

    Returns None if an unknown opcode prevents proving exact instruction boundaries.
    """
    pos = 0
    found = []
    while pos < len(code):
        if code[pos:pos + 4] == b"\xf3\x0f\x1e\xfa":
            pos += 4
            continue
        p66 = False
        while pos < len(code) and code[pos] in _X86_LEGACY:
            if code[pos] == 0x66:
                p66 = True
            pos += 1
        rex_w = False
        if pos < len(code) and (code[pos] & 0xf0) == 0x40:
            rex_w = bool(code[pos] & 0x08)
            pos += 1
        if pos >= len(code):
            return None
        op = code[pos]
        pos += 1
        if (op & 0xf8) == 0xb8:
            imm = 8 if rex_w else (2 if p66 else 4)
            if pos + imm > len(code):
                return None
            if not p66 and not rex_w:
                found.append(pos)
            pos += imm
        elif op == 0xc7:
            if pos >= len(code):
                return None
            reg = (code[pos] >> 3) & 7
            end = _x86_modrm_end(code, pos)
            if end is None:
                return None
            imm = 2 if p66 else 4
            if end + imm > len(code):
                return None
            if not p66 and not rex_w and reg == 0:
                found.append(end)
            pos = end + imm
        elif op == 0x83:
            end = _x86_modrm_end(code, pos)
            if end is None or end + 1 > len(code):
                return None
            pos = end + 1
        elif op in (0x05, 0x0d, 0x15, 0x1d, 0x25, 0x2d, 0x35, 0x3d):
            imm = 2 if p66 else 4
            if pos + imm > len(code):
                return None
            pos += imm
        elif op in (0x01, 0x03, 0x09, 0x0b, 0x21, 0x23, 0x29, 0x2b,
                    0x31, 0x33, 0x39, 0x3b, 0x89, 0x8b, 0x8d):
            end = _x86_modrm_end(code, pos)
            if end is None:
                return None
            pos = end
        elif op == 0x0f and pos < len(code) and code[pos] == 0x1f:
            end = _x86_modrm_end(code, pos + 1)
            if end is None:
                return None
            pos = end
        elif op in (0x90, 0xc3) or (op & 0xf0) == 0x50:
            pass
        else:
            return None
    return found


def _markers(isa, code, markers):
    x86_offsets = _x86_mov_imm32_offsets(code) if isa == X86 else None
    for marker in markers:
        bits, value = marker.bits, marker.value
        _check(bits in (32, 64) and (isa == ARM or bits == 32) and 0 <= value < (1 << bits)
               and 0 < marker.count <= 16 and 0 <= marker.value_index < 8, "bad marker")
        found = []
        if isa == X86:
            if x86_offsets is not None:
                found = [pos for pos in x86_offsets if _word(code, pos) == value]
            else:
                for pos in range(1, len(code) - 3):
                    if _word(code, pos) != value:
                        continue
                    if code[pos - 1] & 0xf8 == 0xb8:
                        opcode = pos - 1
                    elif pos >= 2 and code[pos - 2] == 0xc7 and code[pos - 1] & 0xf8 == 0xc0:
                        opcode = pos - 2
                    else:
                        continue
                    k = opcode
                    bad = False
                    while k and (code[k - 1] & 0xf0) == 0x40:
                        if code[k - 1] & 0x08:
                            bad = True
                            break
                        k -= 1
                    while k and not bad and code[k - 1] in _X86_LEGACY:
                        if code[k - 1] == 0x66:
                            bad = True
                            break
                        k -= 1
                    if bad:
                        continue
                    found.append(pos)
            kind = IMM32
        else:
            kind = MOV64 if bits == 64 else MOV32
            for pos in range(0, len(code) - WIDTH[kind] + 1, 4):
                rd = _word(code, pos) & 31
                for i in range(bits // 16):
                    opcode = (0x72800000 if i else 0x52800000) | ((bits == 64) << 31)
                    w = opcode | (i << 21) | (((value >> (16*i)) & 65535) << 5) | rd
                    if _word(code, pos + 4*i) != w:
                        break
                else:
                    found.append(pos)
        _check(len(found) == marker.count, "marker multiplicity mismatch")
        for pos in found:
            yield Hole(pos, kind, marker.value_index)


def _validate(image):
    _check(1 <= len(image.code) <= 2048 and len(image.holes) <= 16, "image capacity")
    end = _terminal(image.isa, image.code)
    prev = 4 if image.flags & LANDING_PAD else 0
    for h in image.holes:
        _check(h.kind in WIDTH and h.offset >= prev and 0 <= h.value_index < 8,
               "invalid or overlapping holes")
        prev = h.offset + WIDTH[h.kind]
        _check(prev <= end, "hole beyond body")


def extract(data: bytes, begin=None, end=None, markers=(), require_landing_pad=True) -> Image:
    parse = _elf if data.startswith(b"\x7fELF") else _mach
    isa, code, holes = parse(data, begin, end)
    pad = b"\xf3\x0f\x1e\xfa" if isa == X86 else b"\x5f\x24\x03\xd5"
    _check(not require_landing_pad or code.startswith(pad), "missing landing pad")
    flags = (LANDING_PAD if code.startswith(pad) else 0) | (LOCAL_RELOCS if holes else 0)
    holes.extend(_markers(isa, code, markers))
    image = Image(isa, code, tuple(sorted(holes)), flags)
    _validate(image)
    return image


def header(images: dict[str, Image], source: bytes) -> str:
    """Emit in lexical order with no path, clock or host-specific metadata."""
    lines = ["#pragma once", '#include "abi.h"', "namespace sj_generated {",
             "// source sha256 " + sha256(source).hexdigest(),
             "// generator sha256 " + sha256(Path(__file__).read_bytes()).hexdigest()]
    for name, image in sorted(images.items()):
        _check(re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", name), "bad stencil name")
        _validate(image)
        lines.append("// object-text sha256 " + sha256(image.code).hexdigest())
        lines.append(f"inline constexpr uint8_t {name}_bytes[] = {{")
        for i in range(0, len(image.code), 16):
            lines.append("    " + ", ".join(map(str, image.code[i:i+16])) + ",")
        lines.append("};")
        holes = "nullptr"
        if image.holes:
            holes = name + "_holes"
            lines.append(f"inline constexpr SjHole {holes}[] = {{")
            for h in image.holes:
                lines.append(f"    {{{h.offset}, {h.kind}, {h.value_index}, {h.addend}}},")
            lines.append("};")
        lines.append(f"inline constexpr SjStencil {name} = {{{name}_bytes, {holes}, "
                     f"{len(image.code)}, {len(image.holes)}, {image.isa}, {image.flags}}};")
    return "\n".join([*lines, "} // namespace sj_generated", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--begin")
    parser.add_argument("--end")
    parser.add_argument("--marker", action="append", default=[])
    parser.add_argument("--require-landing-pad", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        markers = [Marker(*(int(field, 0) for field in m.split(":"))) for m in args.marker]
        image = extract(args.object.read_bytes(), args.begin, args.end, markers, args.require_landing_pad)
        args.output.write_bytes(header({args.name: image}, args.source.read_bytes()).encode())
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
