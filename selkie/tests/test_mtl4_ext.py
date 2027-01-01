"""Source checks everywhere and end-to-end native execution on Apple10."""
import ctypes
import importlib.util
from pathlib import Path
import platform
import re
import struct
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1] / "backends" / "metal4"
# The raw extension and its build have no dependency on the Python runner.
_spec = importlib.util.spec_from_file_location("metal4_build", ROOT / "build_ext.py")
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)


def test_build_command():
    cmd = build.build_command("build dir/mod.so", source="runner.cpp", python_include="py include")
    assert cmd[:4] == ["xcrun", "clang++", "-x", "objective-c++"]
    assert {"-std=c++17", "-O3", "-DNDEBUG", "-shared", "-fobjc-arc", "-fobjc-arc-exceptions",
            "-fblocks", "-mmacosx-version-min=26.0", "-Ipy include", "-Ibuild dir"} <= set(cmd)
    assert {("-undefined", "dynamic_lookup"), ("-framework", "Metal"), ("-framework", "Foundation")
            } <= set(zip(cmd, cmd[1:]))
    assert cmd[-2:] == ["-o", "build dir/mod.so"]
    assert cmd.count("runner.cpp") == 1 and "leases.h" not in cmd
    assert not any("mlx" in arg.lower() for arg in cmd)


@pytest.mark.skipif(sys.platform == "darwin", reason="non-macOS path")
def test_unavailable_off_mac():
    assert not build.metal4_ext_available()
    with pytest.raises(RuntimeError, match="macOS"):
        build.load_metal4_ext()


def _code(name):
    source = (ROOT / name).read_text()
    # Ignore braces inside messages, character literals and both styles of comment.
    code = re.sub(r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""",
                  " ", source, flags=re.S)
    stack = []
    pairs = {")": "(", "}": "{", "]": "["}
    for token in re.findall(r"[][(){}]", code):
        if token in pairs:
            assert stack and stack.pop() == pairs[token], (name, token)
        else:
            stack.append(token)
    assert not stack, name
    return code


def test_metal4_source_contract():
    runner, leases, shader = map(_code, ("runner.cpp", "leases.h", "zero_verify_msl.h"))
    native = runner + leases
    for token in ("newMTL4CommandQueue", "beginCommandBufferWithAllocator:", "MTL4Compiler",
                  "MTL4ArgumentTable", "optimizeIndirectCommandBuffer:", "executeCommandsInBuffer:",
                  "MTL4VisibilityOptionDevice", "MTL4VisibilityOptionNone", "MTLResidencySet",
                  "removeResidencySet:", "endResidency", "removeAllAllocations", "allocationCount",
                  "fillBuffer:", "dispatchThreads:", "dispatchThreadgroups:", "setBarrier", "MTLMathModeSafe",
                  "kZeroVerifySource", "kDLMetal", "quarantined"):
        assert token in native, token
    assert re.search(r"static_assert\(sizeof\(RoundControlBlock\)==256[,)]", re.sub(r"\s", "", runner))
    assert "PyCapsule_SetName" in leases and '"used_dltensor"' in (ROOT / "leases.h").read_text()
    assert "verify_zero_u64" in shader and "atomic_fetch_or_explicit" in shader
    # Production submissions must retain a plain commit path without feedback options.
    assert re.search(r"commit:\s*&\w+\s+count:\s*1\s*\]", runner)
    assert runner.count("addFeedbackHandler:") == 1
    assert re.search(r"if\s*\(profile\)\s*\{[^{}]*addFeedbackHandler:\^\(id<MTL4CommitFeedback>", runner)


def test_metal4_msl_version_fallback_contract():
    runner = (ROOT / "runner.cpp").read_text()
    multi = (ROOT / "multi_cb_ext.cpp").read_text()
    leases = (ROOT / "leases.h").read_text()
    probe = (ROOT.parent / "metal_common" / "probe_driver.py").read_text()

    assert "selkie_compile_msl4_library(device, compiler, source)" in runner
    assert "selkie_compile_msl4_library(dev, compiler, source)" in multi
    for name, src in (("runner.cpp", runner), ("multi_cb_ext.cpp", multi),
                      ("probe_driver.py", probe)):
        assert "(4 << 16) + 1" not in src, name

    for token in ("SELKIE_METAL_LANG_VERSION", '"auto"', '"4.0"', '"4.1"',
                  "g_msl_lang_cache", "supportsFamily:(MTLGPUFamily)1010",
                  "selkie_record_msl_minor", "fallback"):
        assert token in leases, token
    for name, src in (("probe_driver.py", probe),):
        for token in ("SELKIE_METAL_LANG_VERSION", "lang_cache", "supportsFamily:(MTLGPUFamily)1010"):
            assert token in src, (name, token)


@pytest.fixture(scope="module")
def ext():
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or int(platform.mac_ver()[0].split(".")[0]) < 26):
        pytest.skip("requires macOS 26+ on Apple silicon")
    # A compiler error on the Studio must fail the test, never turn into a skip.
    module = build.load_metal4_ext()
    assert module is build.load_metal4_ext()
    info = module.device_info()
    if not info["supports_apple10"]:
        pytest.skip("requires Apple10")
    assert info["supports_metal4"] and info["name"] and info["registry_id"]
    assert info["max_buffer_length"] > 0 and not info["quarantined"]
    assert build.metal4_ext_available()
    return module


_SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct alignas(128) RoundControlBlock {
    ulong pos, seed, ltw_epoch;
    uint active_M, bucket_M, tree_depth, conv_cursor, ring_cursor, kv_span;
    uint flash_splits, flags, max_ctx, reserved;
    int tokens[8], anc[8];
    uint row_pos[8];
    ushort tree_mask[8];
    uint pad[20];
};
static_assert(sizeof(RoundControlBlock) == 256, "RCB ABI");
kernel void start_round(device const uint *weights [[buffer(0)]],
                        device const uint *slab [[buffer(1)]],
                        device uint *scratch [[buffer(2)]],
                        constant RoundControlBlock &rcb [[buffer(30)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < rcb.active_M)
        scratch[i] = weights[i] + slab[i] + uint(rcb.pos) + uint(rcb.tokens[i]);
}
kernel void reverse_round(device const uint *scratch [[buffer(0)]],
                          device uint *mixed [[buffer(1)]],
                          constant RoundControlBlock &rcb [[buffer(30)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < rcb.active_M)
        mixed[i] = scratch[rcb.active_M - 1 - i] + rcb.bucket_M;
}
kernel void finish_round(device const uint *scratch [[buffer(0)]],
                         device uint *out [[buffer(1)]],
                         device uint *history [[buffer(2)]],
                         constant RoundControlBlock &rcb [[buffer(30)]],
                         uint total [[threads_per_grid]],
                         uint i [[thread_position_in_grid]]) {
    if (i < 8 && rcb.ltw_epoch < 64) {
        uint result = scratch[i] + uint(rcb.seed) + uint(rcb.tree_mask[i]) + total;
        out[i] = result;
        history[uint(rcb.ltw_epoch) * 8 + i] = result;
    }
}
"""
_THREADS = (32, 1, 1)
_WEIGHT, _RW, _TEMP, _SLAB, _CTRL = range(5)
_RCB, _OUT, _WEIGHTS, _COPY, _LTW, _SCRATCH, _HISTORY, _ODD = range(8)
_SLOTS = [(_CTRL, 256, 128), (_CTRL, 32, 4), (_WEIGHT, 32, 4), (_TEMP, 32, 4),
          (_SLAB, 128, 128), (_TEMP, 32, 4), (_RW, 2048, 4), (_TEMP, 17, 1)]


def _launch(name, args, direct):
    bindings = [dict(arg_index=i, slot_id=slot, byte_offset=0, access=access)
                for i, (slot, access) in enumerate(args)]
    return dict(kind="launch", op_id=name, kernel_id=name, threads=_THREADS,
                grid=(8 if direct else 1, 1, 1), dispatch_threads=direct, tg_mem_bytes=0,
                bindings=bindings, uses_rcb=True)


def _specs(extra=()):
    slots = [dict(slot_id=i, name=f"slot_{i}", storage=s, nbytes=n, align=a, dtype="uint8",
                  shape=(n,), wipe_on_exit=s != _WEIGHT)
             for i, (s, n, a) in enumerate([*_SLOTS, *extra])]
    kernels = {name: dict(source=_SOURCE, name=name, threads=_THREADS, support_icb=name != "finish_round")
               for name in ("start_round", "reverse_round", "finish_round")}
    steps = [
        (0, [dict(kind="fill", op_id="clear", slot_id=_LTW, offset=0, nbytes=128, value=0),
             dict(kind="copy", op_id="copy", src_slot=_WEIGHTS, src_off=0, dst_slot=_COPY,
                  dst_off=0, nbytes=32)]),
        (3, [_launch("start_round", [(_COPY, "read"), (_LTW, "read"), (_SCRATCH, "write")], False)]),
        # Within the ICB, this barrier orders the scratch read and reuse of the weight copy.
        (2, [_launch("reverse_round", [(_SCRATCH, "read"), (_COPY, "write")], False)]),
        (2, [_launch("finish_round", [(_COPY, "read"), (_OUT, "write"), (_HISTORY, "write")], True)]),
    ]
    epochs = [dict(epoch_id=i, concurrent=False, pre_barrier=b, barrier_slots=(), ops=ops)
              for i, (b, ops) in enumerate(steps)]
    segments = [dict(kind=kind, start_epoch=start, end_epoch=end)
                for kind, start, end in (("blit", 0, 1), ("icb", 1, 3), ("direct", 3, 4))]
    bucket = dict(bucket_m=8, slots=slots, rcb_slot=_RCB, out_slot=_OUT, ltw_slab_slot=_LTW,
                  epochs=epochs, segments=segments, wipe_slots=[s["slot_id"] for s in slots if s["wipe_on_exit"]])
    return kernels, bucket


def _program(ext, mode="hybrid_icb4", extra=()):
    kernels, bucket = _specs(extra)
    return ext.compile_program(kernels, {8: bucket}, mode=mode)


def _bindings():
    bindings = {i: ("owned", "shared" if s == _CTRL else "private", bytes([0xAB]) * n)
                for i, (s, n, _) in enumerate(_SLOTS)}
    bindings[_WEIGHTS] = ("owned", "private", struct.pack("<8I", *range(8)))
    return bindings


def _rcb(r):
    return struct.pack("<3Q10I8i8i8I8H80x", 1023 + r, 7 * r, r,
                       8, 8, 1, 0, (1023+r) % 1024, 1023+r, 20, 0, 4096, 0,
                       *range(r, r+8), *([-1] * 8), *range(1023+r, 1031+r), *range(8))


def _result(r, width=8):
    return struct.pack(f"<{width}I", *(1023 + 9*r + 2*(7-i) + 8 + i + width for i in range(width)))


def _close(ext, ep, extra_bytes=0):
    receipt = ext.close_episode(ep)
    assert receipt["wiped_bytes"] == sum(n for s, n, _ in _SLOTS if s != _WEIGHT) + 1024 + extra_bytes
    assert receipt["wipe_verified"] and receipt["verify_zero_status"] == 0
    assert receipt["residency_detached"] and receipt["allocation_count"] == 0
    assert not receipt["quarantine_triggered"] and not ext.is_quarantined()
    assert ext.episode_stats(ep)["closed"]
    assert ext.close_episode(ep) == receipt


@pytest.mark.parametrize("mode", ["hybrid_icb4", "direct_m4"])
def test_native_rounds(ext, mode):
    ep = ext.open_episode(_program(ext, mode), _bindings())
    try:
        stats = ext.episode_stats(ep)
        assert stats["mode"] == mode and stats["residency_count"] > 0
        assert stats["icb_count"] == int(mode == "hybrid_icb4")
        for size in (255, 257):
            with pytest.raises(ValueError, match="256"):
                ext.submit(ep, 8, bytes(size))
        assert ext.episode_stats(ep)["next_ticket"] == stats["next_ticket"]
        assert ext.read_slot_bytes(ep, _WEIGHTS) == struct.pack("<8I", *range(8))
        with pytest.raises(ValueError, match="read-only weight"):
            ext.write_slot_bytes(ep, _WEIGHTS, bytes(32))
        ext.write_slot_bytes(ep, _SCRATCH, bytes(32))
        assert ext._verify_slot_for_test(ep, _SCRATCH) == 0
        assert ext._verify_slot_for_test(ep, _LTW) != 0
        ext.write_slot_bytes(ep, _ODD, bytes(17))
        assert ext._verify_slot_for_test(ep, _ODD) == 0
        ext.write_slot_bytes(ep, _ODD, bytes(16) + b"\x80")
        assert ext._verify_slot_for_test(ep, _ODD) != 0

        # Warm all allocator slots, then wrap both the allocator and RCB rings repeatedly.
        for r in range(6):
            ticket = ext.submit(ep, 8, _rcb(r), sync=True, profile=r < 3)
            assert ticket["completed"] and ticket["cpu_encode_us"] >= 0
            if r < 3:
                assert ticket["hw_gpu_ms"] is not None and ticket["hw_gpu_ms"] >= 0
            else:
                assert ticket["hw_gpu_ms"] is ticket["agx_gpu_ms"] is None
            out = ext.read_output(ep)
            assert out.readonly and bytes(out) == _result(r)
            del out
        warm = [ext.submit(ep, 8, _rcb(r), sync=False, profile=True) for r in range(6, 9)]
        with pytest.raises(RuntimeError, match="wait"):
            ext.read_output(ep)
        for ticket in warm:
            done = ext.wait(ep, ticket["ticket_id"])
            assert done["completed"] and done["hw_gpu_ms"] is not None
        sizes = []
        for r in range(9, 59):
            ticket = ext.submit(ep, 8, _rcb(r), sync=False, profile=False,
                                grid_overrides={"finish_round": (8, 1, 1)})
            sizes.append(ext.episode_stats(ep)["allocator_bytes"])
        done = ext.wait(ep, ticket["ticket_id"])
        assert done["ticket_id"] == ticket["ticket_id"] and done["hw_gpu_ms"] is None
        allocator_span_bytes = max(sizes) - min(sizes)
        assert allocator_span_bytes == 0
        assert bytes(ext.read_output(ep)) == _result(58)
        assert ext.read_slot_bytes(ep, _HISTORY)[:59*32] == b"".join(_result(r) for r in range(59))
        ext.submit(ep, 8, _rcb(59), grid_overrides={"finish_round": (3, 1, 1)})
        retained_output = ext.read_output(ep)
        assert bytes(retained_output) == _result(59, 3) + _result(58)[12:]
        assert ext.read_slot_bytes(ep, _LTW) == bytes(128)
    finally:
        _close(ext, ep)
    assert bytes(retained_output) == bytes(32)
    with pytest.raises(RuntimeError):
        ext.submit(ep, 8, _rcb(0))


def test_native_named_plans_and_default_mode(ext):
    kernels, bucket = _specs()
    _, short = _specs()
    short["epochs"][-1]["ops"][0]["grid"] = (3, 1, 1)
    kind = "préfill"
    program = ext.compile_program(kernels, {8: bucket, (kind, 8): short})
    ep = ext.open_episode(program, _bindings())
    try:
        stats = ext.episode_stats(ep)
        assert stats["mode"] == "direct_m4" and stats["icb_count"] == 0
        ext.submit(ep, 8, _rcb(0))
        ext.submit(ep, 8, _rcb(1), plan_kind=kind)
        assert bytes(ext.read_output(ep)) == _result(1, 3) + _result(0)[12:]
        prepared = ext.prepare_round(ep, 2, 8, plan_kind=kind)
        assert prepared["plan_kind"] == kind and not prepared["use_rcb_copy"]
        ext.commit_prepared(ep, 2, _rcb(2))
        assert bytes(ext.read_output(ep)) == _result(2, 3) + _result(0)[12:]
        with pytest.raises(ValueError, match="plan_kind"):
            ext.submit(ep, 8, _rcb(3), plan_kind="unknown")
        with pytest.raises(ValueError, match="plan_kind"):
            ext.prepare_round(ep, 1, 8, plan_kind="unknown")
        with pytest.raises(ValueError):
            ext.prepare_round(ep, 1, 4, plan_kind=kind)
        assert ext.episode_stats(ep)["next_ticket"] == 3
    finally:
        _close(ext, ep)

    for key in (("", 8), ("nul\0", 8), (None, 8), ("bad",), ("bad", 2), ("bad", "8"), True):
        with pytest.raises(ValueError):
            ext.compile_program(kernels, {key: bucket})
    short["slots"][_OUT]["nbytes"] += 4
    with pytest.raises(ValueError, match="layouts"):
        ext.compile_program(kernels, {8: bucket, (kind, 8): short})


@pytest.mark.parametrize("mode", ["hybrid_icb4", "direct_m4"])
def test_native_prepared_ticket_order_and_reuse(ext, mode):
    ep = ext.open_episode(_program(ext, mode), _bindings())
    try:
        def prepare(slot, profile, copy=True):
            result = ext.prepare_round(ep, slot, 8, profile=profile, use_rcb_copy=copy)
            assert result["ring_slot"] == slot and result["bucket_m"] == 8
            assert result["plan_kind"] == "" and result["use_rcb_copy"] is copy
            assert result["prepare_encode_us"] >= 0 and result["allocator_bytes"] >= 0
            return result

        def commit(prep, r):
            ticket = ext.commit_prepared(ep, prep["ring_slot"], _rcb(r), sync=False)
            assert not ticket["completed"] and ticket["cpu_encode_us"] >= 0
            for key in ("ring_slot", "bucket_m", "prepare_encode_us", "allocator_bytes"):
                assert ticket[key] == prep[key]
            return ticket

        hw = prepare(0, "hw")
        live = prepare(1, False, copy=False)
        full = prepare(2, True)
        assert ext.episode_stats(ep)["next_ticket"] == 0
        first = commit(full, 0)
        second = commit(hw, 1)
        again = prepare(2, 1)
        assert ext.episode_stats(ep)["completed_ticket"] == first["ticket_id"]
        third = commit(again, 2)
        fourth = ext.submit(ep, 8, _rcb(3), sync=False)
        assert fourth["ring_slot"] == 0
        last = commit(live, 4)
        assert ext.episode_stats(ep)["completed_ticket"] == fourth["ticket_id"]
        with pytest.raises(RuntimeError, match="wait"):
            ext.read_output(ep)
        for ticket in (last, second, first, third, fourth):
            done = ext.wait(ep, ticket["ticket_id"])
            assert done["completed"] and done["ring_slot"] == ticket["ring_slot"]
            assert done["cpu_encode_us"] == ticket["cpu_encode_us"]
            if ticket is not fourth:
                assert done["prepare_encode_us"] == ticket["prepare_encode_us"]
            assert (done["hw_gpu_ms"] is not None) == ticket["profile"]
            if ticket is second:
                assert done["agx_gpu_ms"] is None
        assert bytes(ext.read_output(ep)) == _result(4)
        assert ext.read_slot_bytes(ep, _HISTORY)[:5*32] == b"".join(_result(r) for r in range(5))
        for copy in (False, True):
            prepare(2, 2, copy=copy)
            done = ext.commit_prepared(ep, 2, _rcb(5))
            assert done["completed"] and done["hw_gpu_ms"] is not None and done["agx_gpu_ms"] is None
            assert bytes(ext.read_output(ep)) == _result(5)
            assert ext.wait(ep, done["ticket_id"]) == done
            ext.submit(ep, 8, _rcb(5))
            assert bytes(ext.read_output(ep)) == _result(5)
    finally:
        _close(ext, ep)


def test_native_prepared_validation_and_invalidation(ext):
    kernels, bucket = _specs()
    bucket["epochs"][1]["ops"][0]["op_id"] = "lm_head"
    bucket["epochs"][1]["ops"][0]["grid"] = (2, 1, 1)
    bucket["epochs"][-1]["ops"][0]["op_id"] = "global_attn_producer"
    ep = ext.open_episode(ext.compile_program(kernels, {8: bucket}), _bindings())
    try:
        for slot in (-1, 3):
            with pytest.raises(ValueError):
                ext.prepare_round(ep, slot, 8)
            with pytest.raises(ValueError):
                ext.commit_prepared(ep, slot, _rcb(0))
        for profile in (3, "bad"):
            with pytest.raises(ValueError):
                ext.prepare_round(ep, 1, 8, profile=profile)
        for name, width in (("global_attn_producer", 9), ("lm_head", 1), ("unknown", 1)):
            with pytest.raises(ValueError):
                ext.prepare_round(ep, 0, 8, grid_overrides={name: (width, 1, 1)})

        def control(splits, bucket_m=8):
            data = bytearray(_rcb(0))
            struct.pack_into("<I", data, 28, bucket_m)
            struct.pack_into("<I", data, 48, splits)
            return bytes(data)

        grids = {"global_attn_producer": (8, 1, 1)}
        ext.prepare_round(ep, 1, 8, grid_overrides=grids)
        grids.clear()  # The encoded override remains authoritative.
        for bad in (bytes(255), control(0), control(9), control(7), control(8, 4), control(8)[:-1] + b"\x01"):
            with pytest.raises(ValueError):
                ext.commit_prepared(ep, 1, bad)
        assert ext.episode_stats(ep)["next_ticket"] == 0
        ext.commit_prepared(ep, 1, control(8))
        assert bytes(ext.read_output(ep)) == _result(0)
        with pytest.raises(ValueError, match="prepared"):
            ext.commit_prepared(ep, 1, control(8))
        ext.prepare_round(ep, 0, 8)
        ext.prepare_round(ep, 1, 8)
        ext._verify_slot_for_test(ep, _SCRATCH)  # Maintenance takes slot 0.
        with pytest.raises(ValueError, match="prepared"):
            ext.commit_prepared(ep, 0, control(8))
        assert ext.submit(ep, 8, control(8))["ring_slot"] == 1
        with pytest.raises(ValueError, match="prepared"):
            ext.commit_prepared(ep, 1, control(8))
    finally:
        _close(ext, ep)


class _ManagedTensor(ctypes.Structure):
    # DLPack uint8, one lane. The Python owner retains the descriptor and buffer.
    _fields_ = [("data", ctypes.c_void_p), ("device_type", ctypes.c_int),
                ("device_id", ctypes.c_int), ("ndim", ctypes.c_int),
                ("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16),
                ("shape", ctypes.POINTER(ctypes.c_int64)), ("strides", ctypes.c_void_p),
                ("byte_offset", ctypes.c_uint64), ("manager_ctx", ctypes.c_void_p),
                ("deleter", ctypes.c_void_p)]


@pytest.fixture
def shared_buffer(ext):
    """Allocate shared MTLBuffers and expose byte views for lease tests."""
    ptr = ctypes.c_void_p
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    metal.MTLCreateSystemDefaultDevice.restype = ptr
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ptr
    objc.objc_release.argtypes = [ptr]
    objc.objc_release.restype = None
    device = metal.MTLCreateSystemDefaultDevice()
    assert device
    allocated = []

    def allocate(values):
        data = bytes(values)
        create = ctypes.CFUNCTYPE(ptr, ptr, ptr, ctypes.c_size_t, ctypes.c_size_t)(
            ("objc_msgSend", objc))
        buf = create(device, objc.sel_registerName(b"newBufferWithLength:options:"), len(data), 0)
        assert buf
        allocated.append(buf)
        contents = ctypes.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", objc))
        address = contents(buf, objc.sel_registerName(b"contents"))
        assert address
        storage = (ctypes.c_uint8 * len(data)).from_address(address)
        storage.buffer = buf
        view = memoryview(storage).cast("B")
        view[:] = data
        return view

    try:
        yield allocate
    finally:
        for buf in allocated:
            objc.objc_release(buf)
        objc.objc_release(device)


def _borrow(arrays):
    capsule = ctypes.pythonapi["PyCapsule_New"]
    capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    capsule.restype = ctypes.py_object
    bindings = {}
    for i, view in enumerate(arrays, len(_SLOTS)):
        offset = ctypes.addressof(ctypes.c_uint8.from_buffer(view)) - ctypes.addressof(view.obj)
        shape = ctypes.c_int64(len(view))
        tensor = _ManagedTensor(view.obj.buffer, 8, 0, 1, 1, 8, 1, ctypes.pointer(shape), None, offset)
        bindings[i] = ("dlpack", capsule(ctypes.byref(tensor), b"dltensor", None), (view, tensor))
    return bindings


def _out_of_bounds(capsule):
    pointer = ctypes.pythonapi["PyCapsule_GetPointer"]
    pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    pointer.restype = ctypes.POINTER(_ManagedTensor)
    view = pointer(capsule, b"dltensor").contents
    assert (view.device_type, view.device_id) == (8, 0)
    view.byte_offset = 1 << 62


def test_dlpack_lease_guards(ext, shared_buffer):
    base = shared_buffer(list(range(128)))
    # A writable view overlaps the outer weight but misses the nested weight.
    extra = [(_WEIGHT, 64, 1), (_WEIGHT, 8, 1), (_RW, 16, 4), (_RW, 16, 4)]
    program = _program(ext, extra=extra)
    for start, stop, reason in [(48, 64, "overlap"), (72, 88, "overlap"),
                                (89, 105, "misaligned"), (96, 111, "size")]:
        arrays = [base[:64], base[8:16], base[64:80], base[start:stop]]
        with pytest.raises(ValueError, match=reason):
            ext.open_episode(program, _bindings() | _borrow(arrays))
    arrays = [base[:64], base[8:16], base[64:80], base[80:96]]
    invalid = _borrow(arrays)
    _out_of_bounds(invalid[len(_SLOTS) + 3][1])
    with pytest.raises(ValueError, match="bounds"):
        ext.open_episode(program, _bindings() | invalid)
    assert base.tolist() == list(range(128))
    ep = ext.open_episode(program, _bindings() | _borrow(arrays))
    try:
        assert ext.read_slot_bytes(ep, len(_SLOTS)) == bytes(range(64))
    finally:
        _close(ext, ep, 32)
    assert base.tolist() == [*range(64), *([0] * 32), *range(96, 128)]


def test_capsule_destructor_drains_and_wipes(ext, shared_buffer):
    base = shared_buffer([0xAA] * 2056)
    bindings = _bindings()
    bindings[_HISTORY] = _borrow([base[4:-4]])[len(_SLOTS)]
    ep = ext.open_episode(_program(ext), bindings)
    ext.submit(ep, 8, _rcb(1), sync=False)
    del ep  # Only the CPython capsule destructor can drain this ticket.
    assert base.tolist() == [0xAA] * 4 + [0] * 2048 + [0xAA] * 4
    assert not ext.is_quarantined()


def test_verify_odd_subranges(ext, shared_buffer):
    lengths = (1, 6, 7, 13, 17, 33)
    extra = [(_RW, n, 1) for n in lengths]
    bases = [shared_buffer([0x5A] * (n+6)) for n in lengths]
    arrays = [base[3:3+n] for base, n in zip(bases, lengths)]
    ep = ext.open_episode(_program(ext, extra=extra), _bindings() | _borrow(arrays))
    try:
        for slot, n in enumerate(lengths, len(_SLOTS)):
            ext.write_slot_bytes(ep, slot, bytes(n))
            assert ext._verify_slot_for_test(ep, slot) == 0  # both flanking guards are nonzero
            # Byte 12 is the high byte of the first aligned ulong after a 5-byte head.
            for index in sorted({0, n//2, min(12, n-1), n-1}):
                poison = bytearray(n)
                poison[index] = 0x80
                ext.write_slot_bytes(ep, slot, bytes(poison))
                assert ext._verify_slot_for_test(ep, slot) != 0
    finally:
        _close(ext, ep, sum(lengths))
    for base, n in zip(bases, lengths):
        assert base.tolist() == [0x5A] * 3 + [0] * n + [0x5A] * 3


def test_cross_episode_overlap_and_grid_and_rcb_and_hw_profile(ext, shared_buffer):
    ro_buf = shared_buffer(list(range(32)))
    rw_buf = shared_buffer([0x33] * 2048)
    prog = _program(ext, mode="hybrid_icb4")
    b1 = _bindings()
    b1[_WEIGHTS] = _borrow([ro_buf])[len(_SLOTS)]
    b1[_HISTORY] = _borrow([rw_buf])[len(_SLOTS)]
    ep1 = ext.open_episode(prog, b1)
    try:
        # Second episode sharing the same writable buffer must be rejected.
        b2 = _bindings()
        b2[_WEIGHTS] = _borrow([ro_buf])[len(_SLOTS)]
        b2[_HISTORY] = _borrow([rw_buf])[len(_SLOTS)]
        with pytest.raises(ValueError, match="overlap"):
            ext.open_episode(prog, b2)
        # Second episode sharing ONLY read-only weights with distinct mutable storage succeeds.
        b3 = _bindings()
        b3[_WEIGHTS] = _borrow([ro_buf])[len(_SLOTS)]
        ep3 = ext.open_episode(prog, b3)
        _close(ext, ep3)
        # Oversized grid override must be rejected.
        with pytest.raises(ValueError, match="bounds"):
            ext.submit(ep1, 8, _rcb(0), sync=True, grid_overrides={"finish_round": (9, 1, 1)})
        # Invalid RCB (max_ctx == 0) must be rejected in C++.
        bad_rcb = struct.pack("<3Q10I8i8i8I8H80x", 0, 0, 0, 8, 8, 0, 0, 0, 0, 20, 0, 0, 0,
                              *range(8), *([-1] * 8), *range(8), *range(8))
        with pytest.raises(ValueError, match="RCB"):
            ext.submit(ep1, 8, bad_rcb, sync=True)
        # profile="hw" collects hardware timestamps WITHOUT MTL4CommitFeedback.
        t_hw = ext.submit(ep1, 8, _rcb(0), sync=True, profile="hw")
        assert t_hw["completed"] and t_hw["hw_gpu_ms"] is not None and t_hw["hw_gpu_ms"] >= 0
        assert t_hw["agx_gpu_ms"] is None
    finally:
        _close(ext, ep1, 2048 - 2048)  # _HISTORY replaced in-place with same 2048 size
    assert ro_buf.tolist() == list(range(32))
    assert rw_buf.tolist() == [0] * 2048


def test_native_weight_buffer_exports(ext):
    for nbytes in (False, -1, 0, ext.device_info()["max_buffer_length"] + 1, 1 << 100):
        with pytest.raises(ValueError):
            ext.alloc_weight_buffer(nbytes)
    weight = ext.alloc_weight_buffer(nbytes=17)
    assert type(weight) is ext.WeightBuffer and weight.nbytes == 17 and not weight.sealed
    with pytest.raises(AttributeError):
        weight.sealed = True
    with pytest.raises(AttributeError):
        weight.nbytes = 1
    with memoryview(weight) as view:
        assert not view.readonly and view.nbytes == 17
        view[:] = bytes(range(17))
        tail = view[16:]
        with pytest.raises(BufferError, match="writable"):
            weight.seal()
    with tail:
        with pytest.raises(BufferError, match="writable"):
            ext.seal_weight_buffer(weight)
        tail[0] = 255
    weight.seal()
    assert weight.sealed
    with memoryview(weight) as view:
        assert view.readonly and bytes(view) == bytes(range(16)) + b"\xff"
        with pytest.raises(TypeError):
            view[0] = 1
        with pytest.raises((TypeError, BufferError)):
            ctypes.c_ubyte.from_buffer(weight)


def test_native_weight_buffer_binding_and_lifetime(ext):
    program = _program(ext, "direct_m4")
    weight = ext.alloc_weight_buffer(32)
    data = struct.pack("<8I", *range(8))
    with memoryview(weight) as view:
        view[:] = data
    binding = ("weight_buf", weight, None)
    bindings = _bindings() | {_WEIGHTS: binding}
    with pytest.raises(ValueError, match="sealed"):
        ext.open_episode(program, bindings)
    weight.seal()
    small = ext.alloc_weight_buffer(31)
    small.seal()
    for bad in (("weight_buf", small, None), ("weight_buf", data, None),
                ("weight_buf", weight, data), ("weight_buf", weight)):
        with pytest.raises(ValueError):
            ext.open_episode(program, bindings | {_WEIGHTS: bad})
    # A later failure must release the already accepted weight.
    before = sys.getrefcount(weight)
    with pytest.raises(ValueError, match="read-only weight"):
        ext.open_episode(program, bindings | {_SCRATCH: binding})
    assert sys.getrefcount(weight) == before
    ep = ext.open_episode(program, bindings)
    try:
        assert sys.getrefcount(weight) == before + 1
        assert ext.read_slot_bytes(ep, _WEIGHTS) == data
        assert ext.read_slot_range(ep, _WEIGHTS, 1, 7) == data[1:8]
        with pytest.raises(ValueError, match="read-only weight"):
            ext.write_slot_range(ep, _WEIGHTS, 0, b"x")
        ext.submit(ep, 8, _rcb(0))
        assert bytes(ext.read_output(ep)) == _result(0)
    finally:
        _close(ext, ep)
    assert sys.getrefcount(weight) == before
    assert bytes(weight) == data


def test_native_slot_ranges(ext):
    ep = ext.open_episode(_program(ext, "direct_m4"), _bindings())
    try:
        ticket = ext.submit(ep, 8, _rcb(0), sync=False)
        assert ext.read_slot_range(ep, _OUT, 1, 7) == _result(0)[1:8]
        assert ext.episode_stats(ep)["completed_ticket"] == ticket["ticket_id"]
        ext.wait(ep, ticket["ticket_id"])
        ticket = ext.submit(ep, 8, _rcb(1), sync=False)
        ext.write_slot_range(ep, _HISTORY, 32, b"x")
        assert ext.episode_stats(ep)["completed_ticket"] == ticket["ticket_id"]
        ext.wait(ep, ticket["ticket_id"])
        assert ext.read_slot_range(ep, _HISTORY, 32, 32) == b"x" + _result(1)[1:]
        for slot in (_OUT, _SCRATCH, _ODD):
            n = _SLOTS[slot][1]
            expected = bytearray(range(n))
            ext.write_slot_bytes(ep, slot, bytes(expected))
            for offset, data in ((4, b"abcd"), (3, b"1234"), (8, b"xyz"), (n - 1, b"!")):
                ext.write_slot_range(ep, slot, offset, data_bytes=data)
                expected[offset:offset + len(data)] = data
                assert ext.read_slot_range(ep, slot, offset, nbytes=len(data)) == data
                assert ext.read_slot_bytes(ep, slot) == bytes(expected)
            for offset, size in ((0, 0), (-1, 1), (n, 1), (n - 1, 2), (1 << 100, 1), (2**64 - 1, 2)):
                with pytest.raises(ValueError):
                    ext.read_slot_range(ep, slot, offset, size)
                with pytest.raises(ValueError):
                    ext.write_slot_range(ep, slot, offset, bytes(size))
            for size in (-1, sys.maxsize, 1 << 100):
                with pytest.raises(ValueError):
                    ext.read_slot_range(ep, slot, 2, size)
            assert ext.read_slot_bytes(ep, slot) == bytes(expected)
        with pytest.raises(ValueError, match="read-only weight"):
            ext.write_slot_range(ep, _WEIGHTS, 1, b"!")
        # A one-byte private transfer must leave the full verification span intact.
        ext.write_slot_bytes(ep, _ODD, bytes(16) + b"!")
        ext.write_slot_range(ep, _ODD, 0, b"\0")
        assert ext._verify_slot_for_test(ep, _ODD) != 0
    finally:
        _close(ext, ep)
