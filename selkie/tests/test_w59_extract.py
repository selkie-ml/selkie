"""Small relocatable objects for all three targets, independent of host tools."""
from hashlib import sha256
import importlib.util
from pathlib import Path
from struct import pack
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools/w59/extract.py"
spec = importlib.util.spec_from_file_location("w59_extract", SCRIPT)
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

BTI = 0xd503245f
RET = 0xd65f03c0
END = bytes.fromhex("f30f1efa")


def words(*items):
    return pack(f"<{len(items)}I", *items)


def elf(code, relocs=(), machine=183, owner=1, value=0):
    names = b"\0.text\0.shstrtab\0.symtab\0.strtab\0.rela.text\0"
    strings = b"\0start\0stop\0target\0"
    symbols = b"".join(pack("<IBBHQQ", key, 0, 0, sec, pos, 0) for key, sec, pos in
                       [(0, 0, 0), (1, 1, 0), (7, 1, len(code)), (12, owner, value)])
    rela = b"".join(pack("<QQq", off, 3 << 32 | kind, add) for off, kind, add in relocs)
    data = bytearray(64)
    secs = [bytes(64)]
    for name, typ, flags, content, link, info, stride in [
        (b".text", 1, 6, code, 0, 0, 0), (b".shstrtab", 3, 0, names, 0, 0, 0),
        (b".symtab", 2, 0, symbols, 4, 4, 24), (b".strtab", 3, 0, strings, 0, 0, 0),
        (b".rela.text", 4, 0, rela, 3, 1, 24),
    ]:
        if typ == 4 and not content:
            continue
        data.extend(bytes(-len(data) % 8))
        secs.append(pack("<IIQQQQIIQQ", names.index(name), typ, flags, 0, len(data),
                         len(content), link, info, 8, stride))
        data.extend(content)
    data.extend(bytes(-len(data) % 8))
    data[:64] = pack("<16sHHIQQQIHHHHHH", b"\x7fELF\2\1\1", 1, machine, 1,
                     0, 0, len(data), 0, 64, 0, 0, 64, len(secs), 2)
    return bytes(data) + b"".join(secs)


def mach(code, relocs=()):
    offset = 32 + 152 + 24
    header = words(0xfeedfacf, 0x0100000c, 0, 1, 2, 176, 0, 0)
    segment = pack("<II16s4Q4I", 25, 152, b"", 0, len(code), offset, len(code), 7, 7, 1, 0)
    section = pack("<16s16sQQ8I", b"__text", b"__TEXT", 0, len(code), offset, 2,
                   offset + len(code), len(relocs), 0x80000400, 0, 0, 0)
    body = code + b"".join(words(pos, info) for pos, info in relocs)
    body += bytes(-len(body) % 8)
    strings = b"\0_start\0__stop\0"
    syms = pack("<IBBHQ", 1, 14, 1, 0, 0) + pack("<IBBHQ", 8, 14, 1, 0, len(code))
    symoff = offset + len(body)
    return (header + segment + section + words(2, 24, symoff, 2, symoff + 32, len(strings))
            + body + syms + strings)


def test_x86_marker_and_deterministic_header(tmp_path):
    code = END + bytes.fromhex("41b931415926c7c731415926c30f1f400000")
    data = elf(code, machine=62)
    marker = ex.Marker(0x26594131, 3, 2)
    image = ex.extract(data, "start", "stop", [marker])
    assert image.holes == (ex.Hole(6, 1, 3), ex.Hole(12, 1, 3))
    for count in (1, 3):
        with pytest.raises(ValueError, match="multiplicity"):
            ex.extract(data, markers=[ex.Marker(marker.value, 3, count)])
    with pytest.raises(ValueError, match="overlap"):
        ex.extract(data, markers=[marker, marker])
    with pytest.raises(ValueError):
        ex.extract(elf(code, [(6, 1, 0)], machine=62))
    source = b"source bytes"
    text = ex.header({"z": image, "a": image}, source)
    assert text == ex.header({"a": image, "z": image}, source)
    for blob in (source, code, Path(ex.__file__).read_bytes()):
        assert sha256(blob).hexdigest() in text
    assert str(tmp_path) not in text and "243, 15, 30, 250" in text
    subprocess.run(["c++", "-std=c++20", "-I", Path(ex.__file__).parents[2] / "selkie/jit",
                    "-x", "c++", "-fsyntax-only", "-"], input="namespace preamble {}\n" +
                   text.removeprefix("#pragma once\n"), text=True, check=True)


def test_mov_widths_and_local_rela():
    code = words(BTI, 0x52800003, 0x72a00023, 0xd2800025, 0xf2a00045, 0xf2c00065,
                 0xf2e00085, 0x90000000, 0x91000000, 0x14000000, 0x94000000, RET, 0xd503201f, 0)
    relocs = [(40, 283, 4), (36, 282, 0), (32, 277, 8), (28, 275, 8)]
    data = elf(code, relocs)
    image = ex.extract(data, markers=[ex.Marker(0x4000300020001, 7, bits=64), ex.Marker(65536, 0)])
    assert image.flags == 3
    assert [h.kind for h in image.holes] == [2, 3, 5, 6, 4, 4]
    assert [h.addend for h in image.holes] == [0, 0, 8, 8, 0, 4]
    with pytest.raises(ValueError, match="multiplicity"):
        ex.extract(elf(words(BTI, 0x52800003, 0x72a00024, RET)), markers=[ex.Marker(65536, 0)])


def test_cli_output_stitches_at_final_rx_address(tmp_path):
    source, obj = tmp_path / "source.s", tmp_path / "input.o"
    source.write_bytes(b"local labels")
    code = words(BTI, 0x90000001, 0x91000021, 0x14000000, 0x52800040, 0x72a00000, RET)
    obj.write_bytes(elf(code, [(4, 275, 16), (8, 277, 16), (12, 282, 24)]))
    outputs = [tmp_path / name for name in ("first.h", "second.h")]
    for output in outputs:
        subprocess.run([sys.executable, "-B", SCRIPT, obj, "--name", "example", "--source", source,
                        "--begin", "start", "--end", "stop", "--marker", "2:1", "-o", output],
                       check=True)
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    assert str(tmp_path) not in outputs[0].read_text()
    exe = tmp_path / "check"
    subprocess.run(["c++", "-std=c++20", "-I", SCRIPT.parents[2] / "selkie/jit", "-I", tmp_path,
                    "-x", "c++", "-", "-o", exe], text=True, check=True, input=r"""
#include "first.h"
#include "stitch.hpp"
#include <cassert>
int main() {
    uint64_t values[8]{99, 42};
    uint8_t scratch[28];
    assert(sj::stitch(sj_generated::example, values, scratch, 0x12345ff8) == SJ_OK);
    assert(sj::word(scratch + 4) == 0xb0000001);
    assert(sj::word(scratch + 8) == 0x91002021);
    assert(sj::word(scratch + 12) == 0x14000003);
    assert(sj::word(scratch + 16) == 0x52800540);
}
""")
    subprocess.run([exe], check=True)


@pytest.mark.parametrize("kind,owner,add", [(257, 1, 0), (311, 1, 0), (282, 0, 0), (282, 1, -4),
                                            (282, 1, 12), (282, 1, 1), (283, 1, 0), (275, 1, 0)])
def test_rela_rejections(kind, owner, add):
    with pytest.raises(ValueError):
        ex.extract(elf(words(BTI, 0x14000000, RET), [(4, kind, add)], owner=owner))


def test_mach_local_relocations_and_signed_pairs():
    code = words(BTI, 0x14000000, 0x90000000, 0x91000000, RET)
    relocs = [(12, 0xa4000008), (12, 0x44000001), (8, 0x35000001),
              (4, 0xa4fffffc), (4, 0x25000001)]
    data = mach(code, relocs)
    image = ex.extract(data, "start", "_stop")
    assert image.holes == (ex.Hole(4, 4, 0, 0), ex.Hole(8, 5, 0, 0), ex.Hole(12, 6, 0, 8))
    with pytest.raises(ValueError):
        ex.extract(data, "start", "stop")


@pytest.mark.parametrize("info", [0x2d000001, 0x21000001, 0x25000002, 0x55000001, 0xa4000001,
                                  0x25000000, 0x35000001, 0x45000001])
def test_mach_invalid(info):
    with pytest.raises(ValueError):
        ex.extract(mach(words(BTI, 0x14000000, RET), [(4, info)]))


def test_limits_and_truncated_tables():
    for make in (elf, mach):
        data = make(words(BTI, RET))
        for n in (0, 4, 31, 64, len(data) - 1):
            with pytest.raises(ValueError):
                ex.extract(data[:n])
        for body in (words(BTI), words(RET), words(BTI, 0xd503233f, RET),
                     words(BTI, 0xd50323bf, RET), words(BTI, RET) + bytes(2044)):
            with pytest.raises(ValueError):
                ex.extract(make(body))
        assert ex.extract(make(words(RET)), require_landing_pad=False).flags == 0
        assert len(ex.extract(make(words(BTI, RET) + bytes(2040))).code) == 2048
    with pytest.raises(ValueError):
        ex.extract(elf(END + bytes.fromhex("b82a000000") * 17 + b"\xc3", machine=62),
                   markers=[ex.Marker(42, 0, 17)])
    with pytest.raises(ValueError):
        ex.extract(elf(END + b"\x90", machine=62))
    # 66 41 b8 is 16-bit MOV r8w, imm16 and must not match an IMM32 marker.
    with pytest.raises(ValueError, match="multiplicity"):
        ex.extract(elf(END + bytes.fromhex("6641b831415926c3"), machine=62),
                   markers=[ex.Marker(0x26594131, 0)])
    # A prior instruction ending in immediate byte 0x66 must not reject a valid MOV r32, imm32.
    valid_after_66 = ex.extract(elf(END + bytes.fromhex("83c066b831415926c3"), machine=62),
                                markers=[ex.Marker(0x26594131, 2)])
    assert valid_after_66.holes == (ex.Hole(8, 1, 2),)
