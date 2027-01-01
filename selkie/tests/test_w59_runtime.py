"""ABI, publication and cross-ISA patching checks."""
import ctypes as c
from pathlib import Path
import platform
import subprocess
import sys

import pytest

from selkie.jit import build_ext as build

JIT = Path(build.__file__).parent
U64, U32 = c.c_uint64, c.c_uint32
P = c.c_void_p


class Args(c.Structure):
    _fields_ = [(name, P) for name in ("x", "rhs", "out", "meta", "params", "context")] + [
        ("n", U64), ("rows", U64)]


Kernel = c.CFUNCTYPE(U64, c.POINTER(Args))
Invoke = c.CFUNCTYPE(U64, Kernel, c.POINTER(Args))


class Hole(c.Structure):
    _fields_ = [("offset", U32), ("kind", c.c_uint16), ("index", c.c_uint16), ("addend", c.c_int64)]


class Stencil(c.Structure):
    _fields_ = [("code", P), ("holes", c.POINTER(Hole)), ("size", U32), ("count", U32),
                ("isa", U32), ("flags", U32)]


class Variant(c.Structure):
    _fields_ = [("stencil", c.POINTER(Stencil)), ("aot", Kernel), ("invoke", Invoke),
                ("values", U64 * 8)]


@Invoke
def invoke(fn, args):
    return fn(args)


@Kernel
def aot(args):
    return args.contents.n + 3


@pytest.fixture(scope="module")
def native():
    lib = build.load_native()
    assert lib and lib.sj_abi_version() == 1
    assert list(map(c.sizeof, (Hole, Stencil, Args, Variant, build._Frame))) == [16, 32, 64, 88, 48]
    ticket = c.POINTER(U64)
    lib.sj_create.argtypes = [U32, U32, c.POINTER(Variant), U32, c.POINTER(P)]
    lib.sj_publish.argtypes = [P, c.POINTER(Variant), ticket]
    lib.sj_select.argtypes = [P, U32, ticket]
    lib.sj_call.argtypes = [P, c.POINTER(Args), ticket, ticket]
    lib.sj_drained.argtypes = [P, U64]
    lib.sj_destroy.argtypes = [P]
    return lib


def test_abi_rejects_invalid_calls(native):
    s, t = P(), U64()
    for args in ((2, 88, None, 0), (1, 87, None, 0), (1, 88, None, 2),
                 (1, 88, None, 1), (1, 88, (Variant * 2)(), 2)):
        assert native.sj_create(*args, c.byref(s)) == 3
        assert not s.value
    assert native.sj_create(1, 88, None, 0, None) == 3
    assert native.sj_probe_all(None) == 3
    assert native.sj_destroy(None) == 3
    assert native.sj_create(1, 88, None, 0, c.byref(s)) == 0
    try:
        assert native.sj_call(s, Args(), U64(), t) == 1
        assert native.sj_select(s, 0, t) == 3
        assert native.sj_publish(s, Variant(invoke=invoke), t) == 3
        assert native.sj_publish(s, Variant(aot=aot), t) == 3
        assert native.sj_drained(s, 0) == 3
    finally:
        assert native.sj_destroy(s) == 0


def test_fixed_aot_and_recursive_call(native):
    s, t, result = P(), U64(), U64()
    statuses = []

    @Kernel
    def nested(args):
        statuses.append(native.sj_call(s, args, U64(), U64()))
        return 99

    pair = (Variant * 2)(Variant(aot=aot, invoke=invoke), Variant(aot=nested, invoke=invoke))
    assert native.sj_create(1, 88, pair, 2, c.byref(s)) == 0
    try:
        assert native.sj_call(s, Args(n=2), result, t) == 0 and result.value == 5
        first = t.value
        assert first & ((1 << 40) - 1) == 64
        assert native.sj_select(s, 2, t) == native.sj_publish(s, pair, t) == 3
        assert native.sj_select(s, 1, t) == 0 and t.value == first + 65
        assert native.sj_call(s, Args(), result, t) == 0 and result.value == 99
        assert statuses == [2]
        assert native.sj_drained(s, first) == native.sj_drained(s, t) == 0
        for invalid in (0, first - 64, first + (1 << 40), first + 128, first + 64):
            assert native.sj_drained(s, invalid) == 3
    finally:
        assert native.sj_destroy(s) == 0


def test_live_jit_and_invalid_republish(native):
    if not build.jit_probe_all().available:
        pytest.skip("execution policy")
    if platform.machine() in ("aarch64", "arm64"):
        code = (U32 * 4)(0xd503245f, 0x52800000, 0x72a00000, 0xd65f03c0)
        h, isa = Hole(4, 2, 7, -1), 2
    else:
        code = c.create_string_buffer(bytes.fromhex("f30f1efab800000000c3"))
        h, isa = Hole(5, 1, 7, -1), 1
    st = Stencil(c.addressof(code), c.pointer(h), c.sizeof(code), 1, isa, 1)
    v = Variant(stencil=c.pointer(st), invoke=invoke)
    s, t, got, result = P(), U64(), U64(), U64()
    assert native.sj_create(1, 88, None, 0, c.byref(s)) == 0
    try:
        for i, value in enumerate((43, 0, 0xcafebeef, 314), 1):
            v.values[7] = value
            assert native.sj_publish(s, v, t) == 0
            assert t.value >> 6 & ((1 << 34) - 1) == i
            h.index = 8
            assert native.sj_publish(s, v, got) == 3
            h.index = 7
            assert native.sj_call(s, Args(), result, got) == 0
            assert got.value == t.value and result.value == (value - 1) % (1 << 32)
        if sys.platform.startswith("linux"):
            aliases = [line.split()[1] for line in Path("/proc/self/maps").read_text().splitlines()
                       if "memfd:selkie-jit" in line]
            assert sorted(aliases) == ["r-xs", "rw-s"]
    finally:
        assert native.sj_destroy(s) == 0


def test_slice_capacity_and_reuse(native):
    if not build.jit_probe_all().available:
        pytest.skip("execution policy")
    if platform.machine() in ("aarch64", "arm64"):
        code = (U32 * 4)(0xd503245f, 0x52800000, 0x72a00000, 0xd65f03c0)
        h, isa = Hole(4, 2, 0, 0), 2
    else:
        code = c.create_string_buffer(bytes.fromhex("f30f1efab800000000c3"))
        h, isa = Hole(5, 1, 0, 0), 1
    st = Stencil(c.addressof(code), c.pointer(h), c.sizeof(code), 1, isa, 1)
    v_jit = Variant(stencil=c.pointer(st), invoke=invoke)
    v_aot = Variant(aot=aot, invoke=invoke)
    slots, aot_slots = [], []
    try:
        # Dynamic AOT-only slots must not consume JIT arena slices.
        for _ in range(80):
            s, t = P(), U64()
            assert native.sj_create(1, 88, None, 0, c.byref(s)) == 0
            assert native.sj_publish(s, v_aot, t) == 0
            aot_slots.append(s)
        for _ in range(64):
            s, t = P(), U64()
            assert native.sj_create(1, 88, None, 0, c.byref(s)) == 0
            assert native.sj_publish(s, v_jit, t) == 0
            slots.append(s)
        extra, t = P(), U64()
        assert native.sj_create(1, 88, None, 0, c.byref(extra)) == 0
        assert native.sj_publish(extra, v_jit, t) == 4
        assert native.sj_publish(extra, v_aot, t) == 0
        assert native.sj_destroy(slots.pop()) == 0
        assert native.sj_publish(extra, v_jit, t) == 0
        slots.append(extra)
    finally:
        for s in slots + aot_slots:
            assert native.sj_destroy(s) == 0


def test_c_header():
    subprocess.run(["cc", "-std=c11", "-Werror", "-I", JIT, "-x", "c", "-fsyntax-only", "-"],
                   input='#include "abi.h"\n_Static_assert(sizeof(SjVariant)==88,"layout");',
                   text=True, check=True)


def test_stitch_and_overflow(tmp_path):
    path = tmp_path / "checks"
    subprocess.run([*build._compiler(), "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pthread",
                    "-I", JIT, "-x", "c++", "-", "-o", path], text=True, check=True, input=r"""
#include "slot.hpp"
#include <cassert>
#include <array>
using namespace sj;
int main() {
    uint32_t words[] = {0xd503245f, 0xd2800007, 0xf2a00007, 0xf2c00007, 0xf2e00007};
    SjHole h[2]{{4, SJ_A64_MOV64, 0, 0}, {8, SJ_A64_PAGE21, 0, 0}};
    SjStencil s{reinterpret_cast<uint8_t *>(words), h, 20, 1, 2, 1};
    uint64_t values[8]{0x0123456789abcdef};
    std::array<uint8_t, 2048> dst{};
    constexpr uintptr_t pc = 0x200001000;
    auto run = [&]{ return stitch(s, values, dst, pc-4); };
    auto reject = [&]{ auto old = dst; assert(run() == SJ_INVALID && old == dst); };
    assert(run() == SJ_OK);
    for (unsigned i=0; i<4; ++i)
        assert(word(dst.data()+4+4*i) == (words[i+1] | (((values[0] >> (i*16)) & 65535) << 5)));
    words[4] ^= 1; reject(); words[4] ^= 1;
    s.size = 0; reject(); s.size = 2049; reject(); s.size = 20;
    assert(stitch(s, values, std::span(dst).first(19), pc-4) == SJ_INVALID);
    s.hole_count = 17; reject(); s.hole_count = 1;
    h[0].offset = UINT32_MAX; reject(); h[0].offset = 5; reject(); h[0].offset = 4;
    words[0] = 0; reject(); words[0] = 0xd503245f;
    h[0].kind = SJ_A64_BRANCH26;
    words[1] = 0x94000000;
    values[0] = pc + (1 << 27); reject();
    values[0] -= 4; assert(!run() && word(dst.data()+4) == 0x95ffffff);
    values[0] = pc - (1 << 27); assert(!run() && word(dst.data()+4) == 0x96000000);
    values[0] -= 4; reject(); values[0] = pc + 1; reject();
    h[0].kind = SJ_A64_PAGE21;
    words[1] = 0x90000009;
    values[0] = pc + 4096; assert(!run() && word(dst.data()+4) == 0xb0000009);
    values[0] = pc + (1ULL << 32); reject(); --values[0]; assert(!run());
    values[0] = pc - (1ULL << 32); assert(!run()); --values[0]; reject();
    h[1] = h[0]; s.hole_count = 2; ++values[0]; reject(); s.hole_count = 1;
    h[0].kind = SJ_A64_PAGEOFF12;
    for (auto [op, scale] : {std::pair{0x91000000u,0}, {0xf9400000u,3},
                            {0xb9000000u,2}, {0x3dc00000u,4}, {0x3d800000u,4}}) {
        words[1] = op;
        values[0] = 4096+48;
        assert(!run() && word(dst.data()+4) == (op | ((48u >> scale) << 10)));
        if (scale) { ++values[0]; reject(); }
    }
    words[1] = 0x91400000; reject();
    uint8_t x[] = {0xf3,15,30,250,65,199,193,0,0,0,0,195};
    h[0] = {7, SJ_X86_IMM32, 0, -1};
    s = {x, h, 12, 1, 1, 1}; values[0] = 0;
    assert(!run() && word(dst.data()+7) == UINT32_MAX);
    x[6] = 200; reject();
    // 16-bit MOV with 0x66 + REX.B must be rejected; prior imm8==0x66 must be accepted.
    uint8_t x16[] = {0xf3, 0x0f, 0x1e, 0xfa, 0x66, 0x41, 0xb8, 1, 2, 3, 4, 0xc3};
    SjHole hx{7, SJ_X86_IMM32, 0, 0};
    SjStencil sx16{x16, &hx, sizeof x16, 1, 1, 1};
    assert(stitch(sx16, values, dst, pc - 4) == SJ_INVALID);
    uint8_t xok[] = {0xf3, 0x0f, 0x1e, 0xfa, 0x83, 0xc0, 0x66, 0xb8, 0, 0, 0, 0, 0xc3};
    hx.offset = 8;
    SjStencil sxok{xok, &hx, sizeof xok, 1, 1, 1};
    values[0] = 0x11223344;
    assert(stitch(sxok, values, dst, pc - 4) == SJ_OK && word(dst.data() + 8) == 0x11223344);
    AtomicJitSlot slot;
    uint64_t ticket;
    slot.writer.test_and_set();
    assert(slot.update(nullptr, 0, ticket) == SJ_BUSY);
    slot.writer.clear();
    slot.generation = generation_limit - 1;
    slot.fixed = true;
    assert(slot.update(nullptr, 0, ticket) == SJ_OVERFLOW);
    AtomicJitSlot throwing;
    throwing.slot_id = 1;
    SjVariant v{};
    v.invoke = [](SjKernel fn, const SjArgs *args) { return fn(args); };
    v.aot = [](const SjArgs *) -> uint64_t { throw 42; };
    assert(!throwing.update(&v, 0, ticket));
    uint64_t result;
    SjArgs args{};
    try { throwing.call(&args, result, ticket); assert(false); }
    catch (int n) { assert(n == 42); }
    assert(!registration.active && !registration.reader->live.load() && throwing.begin_retire());
}
""")
    subprocess.run([path], check=True)
