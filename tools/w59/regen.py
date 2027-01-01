"""Compile, extract and verify the five native stencils for the current host."""
import argparse
import hashlib
import re
import struct
import subprocess
import tempfile
from pathlib import Path

if __package__:
    from . import extract as objects, spec
else:
    import extract as objects
    import spec

GUARDS = {"linux_aarch64": "defined(__linux__) && defined(__aarch64__)",
          "linux_x86_64": "defined(__linux__) && defined(__x86_64__)",
          "macos_arm64": "defined(__APPLE__) && defined(__aarch64__)"}
LEAF = set("""add and asr bit bti ccmp cmp cset dup fabs fadd fcmgt fcmp fcmpe fcsel
              fdiv fmov fmul ldp ldr lsl lsr mov movi movk nop ret str sub subs tst ubfiz""".split())


def markers(code, expected):
    spec.check_limits(len(code), expected)
    if len(code) % 4 or not code.startswith(bytes.fromhex("5f2403d5")) or not code.endswith(
            bytes.fromhex("c0035fd6")):
        raise ValueError("missing landing pad or terminal RET")
    words = struct.unpack(f"<{len(code)//4}I", code)
    holes = []
    for i, w in enumerate(words):
        if w & ~127 == 0x528b2000:
            if i + 1 == len(words) or words[i+1] != 0x72b62b20 | (w & 31) or w & 31 == 31:
                raise ValueError("invalid MOV32 pair")
            holes.append((i * 4, (w >> 5) & 3))
    if sorted(index for _, index in holes) != list(range(expected)):
        raise ValueError("unexpected marker multiplicity")
    return holes


def extract(obj):
    data = obj.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<HH", data, 16) != (1, 183):
        raise ValueError("expected ELF64 AArch64 relocatable object")
    sections = subprocess.check_output(["readelf", "-SW", obj], text=True)
    match = re.search(r"\[\s*(\d+)\] \.text +PROGBITS +0+ ([\da-f]+) ([\da-f]+)", sections)
    if not match:
        raise ValueError("missing text section")
    idx, offset, size = match.groups()
    for line in sections.splitlines():
        if re.search(r"\bREL[A]?\b", line) and line.split()[-2] == idx:
            raise ValueError("unexpected text relocation")
    text = data[int(offset, 16):][:int(size, 16)]
    dis = subprocess.check_output(["objdump", "-d", "-j", ".text", obj], text=True)
    insns = {int(pc, 16): (int(word, 16), op, args) for pc, word, op, args in re.findall(
        r"^ *([\da-f]+):\s+([\da-f]{8})[ \t]+(\S+)(.*)$", dis, re.M)}
    symbols = subprocess.check_output(["readelf", "-sW", obj], text=True)
    images = {}
    for name, count in sorted(spec.MARKERS.items()):
        (addr, n), = re.findall(rf"\s([\da-f]+)\s+(\d+) FUNC +GLOBAL DEFAULT +{idx} stencil_{name}$",
                               symbols, re.M)
        start, length = int(addr, 16), int(n)
        end = start + length
        if start % 4 or end > len(text):
            raise ValueError("bad function extent")
        code = text[start:end]
        holes = markers(code, count)
        for pc in range(start, end, 4):
            word, op, args = insns[pc]
            if struct.unpack_from("<I", text, pc)[0] != word or re.search(
                    r"\b(w?sp|[xw]18)\b", args):
                raise ValueError("unsafe register or inconsistent disassembly")
            if op in {"cbnz", "cbz", "tbz", "tbnz", "b"} or op.startswith("b."):
                dest = int(args.split("<")[0].split(",")[-1], 16)
                if not start <= dest < end or dest % 4:
                    raise ValueError("external branch")
            elif op not in LEAF or (op in {"ldr", "ldp", "str"} and "[" not in args):
                raise ValueError(f"unsupported instruction {op}")
        images[name + "_loop"] = code, holes
    return images, hashlib.sha256(text).hexdigest()


# Preserve the original generator attribution in the frozen Linux Arm artifact.
# The certification harness separately hashes the current generator and parser.
ARM_GENERATOR = "23ebe63fc2e1f65fe6fe0adf8777ef16ab5e847b626be50135a37d421abc5094"
KINDS = (None, "SJ_X86_IMM32", "SJ_A64_MOV32", "SJ_A64_MOV64",
         "SJ_A64_BRANCH26", "SJ_A64_PAGE21", "SJ_A64_PAGEOFF12")
SOURCES = {"linux_aarch64": "stencils.cpp", "linux_x86_64": "stencils_x86_64.cpp",
           "macos_arm64": "stencils_macos_arm64.cpp"}


def compiler(target):
    return ["xcrun", "clang++"] if target == "macos_arm64" else ["g++"]


def flags_for(target):
    if target == "linux_aarch64":
        return spec.STENCIL_FLAGS.copy()
    arch = (["-fcf-protection=branch", "-fno-align-functions"] if target == "linux_x86_64"
            else ["-mbranch-protection=bti", "-ffixed-x18"])
    common = [flag for flag in spec.STENCIL_FLAGS
              if flag not in ("-mbranch-protection=none", "-ffixed-x18", "-c")]
    return [*common, *arch, "-fno-unwind-tables", "-fno-jump-tables", "-c"]


def native_images(data, symbols, target):
    isa = objects.X86 if target == "linux_x86_64" else objects.ARM
    if sorted(symbols) != sorted("stencil_" + name for name in spec.MARKERS):
        raise ValueError("wrong stencil symbols")
    if data.startswith(b"\x7fELF") != (isa == objects.X86):
        raise ValueError("wrong object format")
    images = {}
    for begin, end in zip(symbols, symbols[1:] + [None]):
        name = begin.removeprefix("stencil_")
        expected = [objects.Marker(0xb1595900 + i, i) for i in range(spec.MARKERS[name])]
        image = objects.extract(data, begin=begin, end=end, markers=expected, require_landing_pad=True)
        spec.check_limits(len(image.code), len(image.holes))
        if image.isa != isa or not image.code.endswith(
                b"\xc3" if isa == objects.X86 else bytes.fromhex("c0035fd6")):
            raise ValueError(f"wrong ISA or missing terminal RET in {name}")
        if isa == objects.ARM:
            for w, in struct.iter_unpack("<I", image.code):
                if w >> 26 == 0x25 or w & 0xfffffc1f == 0xd63f0000:
                    raise ValueError("non-leaf stencil")
        images[name + "_loop"] = image
    return images


def extract_native(obj, target):
    nm = subprocess.check_output(["nm", "-n", obj], text=True)
    symbols = re.findall(r"^[0-9a-fA-F]+\s+T\s+_?(stencil_\w+)$", nm, re.M)
    if target == "linux_x86_64":
        dis = subprocess.check_output(["objdump", "-d", "-j", ".text", obj], text=True)
        if re.search(r"\b(callq?|pushq?|popq?)\b|%rip|%rsp", dis):
            raise ValueError("call, stack or RIP-relative access in stencil")
    return native_images(obj.read_bytes(), symbols, target)


def render(target, flags, images, text_hash):
    frozen = target == "linux_aarch64"
    lines = ["// Generated by tools.w59.regen. Do not edit.", "#pragma once", "#if " + GUARDS[target]]
    if not frozen:
        lines.append("#define SJ_HAS_GENERATED_STENCILS 1")
    abi = spec.HERE/"mock_abi.h" if frozen else spec.JIT/"abi.h"
    generator = ARM_GENERATOR if frozen else spec.digest(
        Path(__file__), spec.HERE/"spec.py", spec.HERE/"extract.py")
    lines += ["namespace sj_generated {", "// triple: " + spec.TRIPLES[target],
              "// flags: " + " ".join(flags),
              "// source_sha256: " + spec.digest(spec.HERE/SOURCES[target], abi),
              "// object_text_sha256: " + text_hash, "// generator_sha256: " + generator,
              "inline constexpr bool PENDING_TARGET_REGEN = false;",
              f"inline constexpr unsigned stencil_count = {len(images)};",
              "inline constexpr unsigned stack_bytes = 0;"]
    for name, image in sorted(images.items()):
        code, holes = image.code, image.holes
        lines.append(f"inline constexpr uint8_t {name}_bytes[] = {{")
        for i in range(0, len(code), 16):
            lines.append("    " + ", ".join(map(str, code[i:i+16])) + ",")
        lines += ["};", f"inline constexpr SjHole {name}_holes[] = {{"]
        lines += [f"    {{{h.offset}, {KINDS[h.kind]}, {h.value_index}, {h.addend}}}," for h in holes]
        lines += ["};", f"inline constexpr SjStencil {name} = {{",
                  f"    {name}_bytes, {name}_holes, {len(code)}, {len(holes)}, {image.isa}, {image.flags}}};"]
    return "\n".join(lines + ["}  // namespace sj_generated", "#endif", ""]).encode()


def verify(tmp, target, header):
    # Build against the candidate before replacing the installed file.
    generated = tmp / "generated"
    generated.mkdir()
    (generated / f"{target}_stencils_gen.hpp").write_bytes(header)
    (tmp / "kernels.cpp").write_bytes((spec.JIT / "kernels.cpp").read_bytes())
    names = ", ".join("&" + name + "_loop" for name in spec.MARKERS)
    source = tmp / "verify.cpp"
    source.write_text(f"""
#include "stitch.hpp"
#include "generated/{target}_stencils_gen.hpp"
int main() {{
    using namespace sj_generated;
    uint8_t scratch[SJ_MAX_CODE_BYTES];
    uint64_t values[SJ_MAX_VALUES]{{}};
    for (auto* image : {{{names}}})
        if (sj::stitch(*image, values, scratch, 4096) != SJ_OK) return 1;
}}
""")
    exe = tmp / "verify"
    subprocess.run([*compiler(target), *spec.FLAGS, "-I", spec.JIT, source, tmp/"kernels.cpp",
                    spec.JIT/"probe.cpp", spec.JIT/"runtime.cpp", spec.JIT/"aot.cpp", "-o", exe],
                   check=True)
    subprocess.run([exe], check=True)


def generate(target, *, verify_build=False):
    if spec.host_target() != target:
        raise RuntimeError(f"native {target} compiler required")
    flags = flags_for(target)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        obj = tmp / "stencils.o"
        subprocess.run([*compiler(target), *flags, "-Wall", "-Wextra", "-Werror", SOURCES[target],
                        "-o", obj], cwd=spec.HERE, check=True)
        if target == "linux_aarch64":
            original, text_hash = extract(obj)
            images = {name: objects.Image(objects.ARM, code, tuple(
                objects.Hole(off, objects.MOV32, index) for off, index in holes), objects.LANDING_PAD)
                      for name, (code, holes) in original.items()}
        else:
            images = extract_native(obj, target)
            text_hash = hashlib.sha256(b"".join(image.code for image in images.values())).hexdigest()
        header = render(target, flags, images, text_hash)
        if verify_build:
            verify(tmp, target, header)
        return header


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=("auto", *spec.TARGETS), default="auto")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    target = spec.host_target() if args.target == "auto" else args.target
    dest = spec.JIT / "generated" / f"{target}_stencils_gen.hpp"
    data = generate(target, verify_build=True)
    if args.check:
        if not dest.exists() or dest.read_bytes() != data:
            raise SystemExit(f"stale {dest.name}")
    else:
        dest.write_bytes(data)
    print(f"{dest.name} {'byte-identical' if args.check else 'generated'} "
          f"sha256={hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
