"""Run with python3 -B -m selkie.backends.cuda_cute.live_cert --mode dry_run."""
from __future__ import annotations

import argparse
import ctypes as ct
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

from selkie.autodiff import build_training_graph
from selkie.dsl import WorkWindow
from selkie.lower.plan import lower
from selkie.models.llama import decoder_fixture
from .causal_slice_lower import emit_causal_zero_fill_kernels
from .emit import emit_certification_bundle
from .graph_runner import (
    CudaGraphSession, CudaKernelBinding, LiveCudaGraphDriver, MockCudaGraphDriver, build_causal_zero_fill_plan,
    build_cuda_graph_plan, compile_cuda_library, verify_zero_u64,
)
from .nvcc_probe import arch_capabilities, ram_cache_root, ram_cuda_env
from .ops_cuh import pack_round_control_block
from .runtime import CudaBackendRunner
from .train_emit import emit_cuda_training_plan, emit_cuda_training_source


_ARCHES = ("sm80", "sm89", "sm90", "sm100", "sm103")
_PASS, _FAIL = "✓", "✗"


def _check(ok, message):
    if not ok:
        raise RuntimeError(message)


def _capture(fn, *args):
    """Keep exceptions and invalid metrics local to the check that produced them."""
    try:
        result = dict(fn(*args))
        result.setdefault("verdict", _FAIL if result.get("error") else _PASS)
        _check(result["verdict"] in (_PASS, _FAIL), "invalid verdict")
        if result["verdict"] == _FAIL:
            result.setdefault("error", "check reported failure")
        json.dumps(result, allow_nan=False)
        return result
    except (Exception, SystemExit) as exc:
        return {"verdict": _FAIL, "error": f"{type(exc).__name__}: {exc}"[:1500]}


def _verdict(checks):
    return _PASS if all(item["verdict"] == _PASS for item in checks.values()) else _FAIL


def _hardware(arch, live):
    if live:
        sys.dont_write_bytecode = True
        tmp = ram_cache_root("live_cert")
        os.environ.update(ram_cuda_env(tmp), TORCH_HOME=str(tmp), XDG_CACHE_HOME=str(tmp),
                          PYTORCH_KERNEL_CACHE_PATH=str(tmp))
        tempfile.tempdir = str(tmp)
    from .cert_probe import hardware_probe

    info = hardware_probe(arch, live)
    _check(arch is None or info["arch"] == arch, "hardware architecture mismatch")
    _check(info["capabilities"] == arch_capabilities(info["arch"], info["nvcc_version"]),
           "hardware capabilities disagree with the toolkit")
    return info


def _nvrtc():
    # Avoid compiler-based library discovery, which can create files on disk.
    names = ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2"]
    for root in (os.getenv("CUDA_HOME"), os.getenv("CUDA_PATH"), "/usr/local/cuda"):
        if root:
            names.extend(Path(root, "lib64").glob("libnvrtc.so*"))
    for root in sys.path:
        for package in ("cu13", "cuda_nvrtc"):
            names.extend(Path(root, "nvidia", package, "lib").glob("libnvrtc.so*"))
    for name in names:
        try:
            lib = ct.CDLL(name)
        except OSError:
            continue
        major, minor = ct.c_int(), ct.c_int()
        _check(lib.nvrtcVersion(ct.byref(major), ct.byref(minor)) == 0, "NVRTC version failed")
        return lib, (major.value, minor.value)
    return None, None


def _ptx(lib, arch, source):
    program = ct.c_void_p()
    options = (ct.c_char_p * 2)(b"--std=c++17", f"--gpu-architecture=compute_{arch[2:]}".encode())
    status = lib.nvrtcCreateProgram(ct.byref(program), source.encode(), b"bundle.cu", 0, None, None)
    _check(status == 0, f"NVRTC create failed ({status})")
    try:
        status = lib.nvrtcCompileProgram(program, len(options), options)
        field = "ProgramLog" if status else "PTX"
        size = ct.c_size_t()
        _check(getattr(lib, f"nvrtcGet{field}Size")(program, ct.byref(size)) == 0 and size.value,
               f"NVRTC {arch} failed to size {field}")
        data = ct.create_string_buffer(size.value)
        _check(getattr(lib, f"nvrtcGet{field}")(program, data) == 0, f"NVRTC missing {field}")
        if status:
            raise RuntimeError(f"NVRTC {arch} ({status}) {data.value.decode(errors='replace')}")
        return data.value
    finally:
        _check(lib.nvrtcDestroyProgram(ct.byref(program)) == 0, "NVRTC destroy failed")


def _check_source(source, entries):
    """Structural checks also cover host code excluded from NVRTC."""
    _check(not re.search(r"@\w+|\$\{|\b(?:TODO|FIXME|PLACEHOLDER|NotImplemented)\b", source),
           "unfinished CUDA source")
    code = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', "", source, flags=re.S)
    stack = []
    for char in re.findall(r"[(){}\[\]]", code):
        if char in "([{":
            stack.append(char)
        else:
            _check(stack and stack.pop() == {")": "(", "]": "[", "}": "{"}[char],
                   "mismatched CUDA delimiters")
    _check(not stack, "unclosed CUDA delimiters")
    for entry in entries:
        _check(source.count('extern "C" ' + entry + "(") == 1, f"missing or duplicate {entry}")


def _bundle(arch, live):
    if live:
        from .cert_parity import bundle_parity

        return bundle_parity(arch)
    lib, version = _nvrtc()
    if lib is None:
        return _dry_bundle(None, None)
    # NVRTC is in-process. Apply the same tmpfs settings as nvcc for the
    # duration of compilation without changing the caller's environment.
    env = ram_cuda_env(ram_cache_root("nvrtc"))
    env["CUDA_CACHE_DISABLE"] = "1"
    previous = {k: os.environ.get(k) for k, v in env.items() if os.environ.get(k) != v}
    try:
        os.environ.update({k: env[k] for k in previous})
        return _dry_bundle(lib, version)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _dry_bundle(lib, version):
    entries = ("e4m3fn_roundtrip", "rotate128", "w8a8_mma_int32", "q4_g64_linear",
               "deltanet_verify_commit", "flash_decode", "verify_zero_u64")
    targets = {}
    minimum = {"sm80": (11, 0), "sm89": (11, 8), "sm90": (11, 8), "sm100": (12, 8), "sm103": (12, 9)}
    for target in _ARCHES:
        source = emit_certification_bundle(target)
        _check_source(source, ["int selkie_cert_" + name for name in entries])
        kernels = set(re.findall(r"__global__\s+void\s+(\w+)\s*\(", source))
        calls = set(re.findall(r"\b(\w+)(?:<\d+>)?<<<", source))
        _check(calls and calls <= kernels, f"{target} unresolved launches {calls - kernels}")
        row = targets[target] = {"symbols": len(entries), "ptx_bytes": None}
        if lib is None:
            row["skip_ptx"] = "NVRTC unavailable"
        elif version < minimum[target]:
            row["skip_ptx"] = "unsupported compiler target"
        else:
            ptx = _ptx(lib, target, source)
            for kernel in ("cert_rotate", "cert_roundtrip", "selkie_dense_w8a8",
                           "selkie_verify_zero_u64_kernel", "selkie_flash_decode",
                           "selkie_delta_verify_dk128"):
                _check(kernel.encode() in ptx, f"{target} missing PTX symbol {kernel}")
            row["ptx_bytes"] = len(ptx)
    return {"nvrtc_version": version, "targets": targets}


def _controls(graph, epoch=1):
    return pack_round_control_block(bucket_m=graph.bucket_m, ltw_epoch=epoch,
                                    flash_splits=graph.flash_splits, max_ctx=graph.max_ctx)


def _graphs(hardware, live):
    physical = lower(decoder_fixture())
    targets = {}
    for arch in (hardware["arch"],) if live else _ARCHES:
        pdl = (hardware["capabilities"] if live else arch_capabilities(arch))["pdl"]
        if not live and not pdl:
            try:
                build_cuda_graph_plan(physical, arch=arch, pdl_overlap=True)
            except ValueError as exc:
                _check("PDL" in str(exc), f"unexpected rejection {exc}")
            else:
                raise RuntimeError(f"{arch} accepted unsupported PDL")
        graph = build_cuda_graph_plan(physical, arch=arch, pdl_overlap=pdl, pdl_raw=pdl)
        edges = sum(edge.kind == "PDL_OVERLAP" for edge in graph.edges)
        _check(graph.has_pdl == bool(edges) == pdl, f"{arch} incorrect PDL dispatch")
        if live:
            from .cert_probe import sku_profile

            driver = LiveCudaGraphDriver(arch)
            runner = CudaBackendRunner(sku_profile(arch, hardware["name"]), driver=driver)
            _check(runner.verify_topology_and_wipe(graph), "topology or canary wipe failed")
        else:
            driver = MockCudaGraphDriver()
        mismatches = 0
        with CudaGraphSession(graph, driver=driver) as session:
            for i in range(200):
                rcb = _controls(graph, i + 1)
                receipt = session.launch_round(rcb, staging_offset=(i // 50) * 256)
                _check(receipt.round_index == i and receipt.rcb_epoch == i + 1
                       and receipt.recaptures == 0 and receipt.exec_updates == i // 50,
                       f"{arch} invalid graph replay at round {i + 1}")
                if live:
                    mismatches += driver.check_eager()
                    _check(mismatches == 0, f"{arch} eager mismatch at round {i + 1}")
                else:
                    _check(driver.buffers[graph.rcb_slot].tobytes() == rcb, "stale control block")
        _check(session.wipe_receipt.passed, "graph soak wipe failed")
        targets[arch] = dict(rounds=session.round_index, recaptures=session.recaptures,
                             exec_updates=session.exec_updates, pdl_edges=edges)
        if live:
            targets[arch]["eager_mismatches"] = mismatches
    return {"topology_only": True, "targets": targets}


def _causal_binding(lib, node, reference):
    guard = node.causal_guard
    address = lib.selkie_causal_kernel_address(guard.copy_kind_id())
    _check(address, f"missing kernel address for {guard.kernel_name}")

    def bind(node, pointer):
        return address, (pointer(node.src_slot), pointer(node.dst_slot),
                         ct.c_uint32(guard.bucket_m), ct.c_uint32(guard.row_bytes),
                         ct.c_uint32(guard.lo), ct.c_uint32(guard.hi), ct.c_uint64(guard.row_mask_u64))

    def verify(node, session):
        return np.array_equal(session.read_slot(node.dst_slot).reshape(reference.shape), reference)

    return CudaKernelBinding(node.grid, node.threads, node.shared_bytes, bind, verify,
                             copy_kind=guard.copy_kind)


def _causal(arch, live):
    if live:
        lib = compile_cuda_library(emit_causal_zero_fill_kernels(arch), arch)
        lib.selkie_causal_kernel_address.argtypes = [ct.c_int]
        lib.selkie_causal_kernel_address.restype = ct.c_void_p
        driver = LiveCudaGraphDriver(arch)
    else:
        driver = MockCudaGraphDriver()

    targets = {}
    for target in (arch,) if live else ("sm75", *_ARCHES):
        caps = arch_capabilities(target)
        aligned = "cp_async_zero_fill" if caps["cp_async"] else "checked_zero_fill"
        cases = (("contiguous", 0b01111110, 4112, caps["causal_copy_kind"]),
                 ("holey", 0b01010010, 64, aligned),
                 ("unaligned", 0b01111110, 37, "checked_zero_fill"))
        dispatch = targets[target] = {}
        for name, mask, width, expected in cases:
            window = WorkWindow(name, 1, 7, mask)
            graph = build_causal_zero_fill_plan(window, arch=target, bucket_m=8, row_bytes=width)
            node = graph.nodes[1]
            guard = node.causal_guard
            _check(guard.copy_kind == expected and guard.kernel_name == "selkie_causal_" + expected
                   and node.kernel_name == guard.kernel_name, f"{target} {name} dispatch mismatch")
            src = np.arange(8 * width, dtype=np.uint8).reshape(8, width)
            dst = np.full_like(src, 0xA5)
            ref = guard.zero_fill_reference(src)
            active = [(mask >> row) & 1 for row in range(8)]
            _check(np.array_equal(ref, src * np.array(active, np.uint8)[:, None]),
                   f"{target} {name} invalid reference")
            buffers = {node.src_slot: src, node.dst_slot: dst}
            bindings = {node.op_id: _causal_binding(lib, node, ref)} if live else None
            with CudaGraphSession(graph, driver=driver, episode_buffers=buffers,
                                  kernel_bindings=bindings) as session:
                replay = session.launch_round(_controls(graph))
                if live:
                    _check(not replay.is_topology_only and bindings[node.op_id].reference_check(node, session),
                           f"{target} {name} wrong device bytes")
                else:
                    _check(driver.executed_causal_guards == [(node.op_id, expected, guard.kernel_name)]
                           and np.array_equal(dst, ref), f"{target} {name} mock copy failed")
            _check(session.wipe_receipt.passed, f"{target} {name} causal wipe failed")
            dispatch[name] = dict(copy_kind=guard.copy_kind, tensor_map_eligible=guard.tensor_map_eligible,
                                  executed_copy_mechanism=guard.executed_copy_mechanism, wipe_passed=True)
    return {"targets": targets}


def _training(hardware, live):
    graph = build_training_graph(decoder_fixture(), seq_len=8)
    targets = {}
    for arch in (hardware["arch"],) if live else ("sm80", "sm89", "sm90"):
        caps = hardware["capabilities"] if live else arch_capabilities(arch)
        pdl = caps["pdl"]
        for codec in ("bf16", "fp8") if caps["fp8_mma"] else ("bf16",):
            plan = emit_cuda_training_plan(graph, arch=arch, codec=codec, pdl=pdl)
            desc = plan.descriptors
            _check((plan.arch, plan.codec) == (arch, codec)
                   and all(d.arch == arch and d.threads > 0 and d.threads % 32 == 0 for d in desc)
                   and {d.op_id for d in desc if d.phase == "fwd"} == {op.op_id for op in graph.forward_ops}
                   and {"fwd", "dx", "dw", "opt"} <= {d.phase for d in desc}
                   and any(d.uses_pdl for d in desc) == bool(plan.pdl_edges) == pdl
                   and any(d.uses_fp8 for d in desc) == (codec == "fp8"),
                   f"{arch} {codec} invalid training plan")
            source = emit_cuda_training_source(plan)
            _check(source.startswith(f"// CUDA C++17 {arch} {codec}:"), "wrong training target")
            entries = ("fwd", "dx", "dw", "rmsnorm_bwd", "swiglu_bwd", "ce_bwd",
                       "adamw_step", "muon_pe6_step")
            _check_source(source, ["__global__ void selkie_train_" + name for name in entries])
            for intrinsic in ("cudaGridDependencySynchronize", "cudaTriggerProgrammaticLaunchCompletion"):
                _check((intrinsic + "();" in source) == pdl, f"{arch} unexpected PDL code")
            if pdl:
                _check("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900" in source,
                       f"{arch} training code lacks PDL guard")
            row = targets.setdefault(arch, {})[codec] = dict(descriptors=len(desc), pdl=pdl)
            if live:
                from .cert_parity import training_parity

                row["parity"] = training_parity(arch, codec, source)
    return {"targets": targets}


def _probe(arch, live, profile, skip_stage1):
    from .cert_probe import probe_check

    return probe_check(arch, live, profile, skip_stage1)


def _compile(hardware, live, args):
    arch = hardware["arch"]
    checks = {
        "emit_certification_bundle": _capture(_bundle, arch, live),
        "graph_cu_and_driver": _capture(_graphs, hardware, live),
        "probe_cu_and_driver": _capture(_probe, arch, live, args.profile, args.skip_stage1_probe),
        "causal_slice_lower": _capture(_causal, arch, live),
        "train_emit": _capture(_training, hardware, live),
    }
    failed = [name for name, result in checks.items() if result["verdict"] == _FAIL]
    if failed:
        return dict(checks, verdict=_FAIL, error="Failed " + ", ".join(failed))
    return checks


def _fault_quarantine(graph):
    driver = MockCudaGraphDriver(inject_wipe_fault=True)
    session = CudaGraphSession(graph, driver=driver)
    try:
        with session:
            session.write_canary()
    except RuntimeError:
        _check(driver.quarantined and session.quarantined and session.wipe_receipt.verify_zero_status
               and not session.wipe_receipt.passed and not driver.buffers and not driver.active,
               "failed wipe did not quarantine the driver")
    else:
        raise RuntimeError("injected wipe fault went undetected")
    try:
        with CudaGraphSession(graph, driver=driver):
            pass
    except RuntimeError as exc:
        _check("quarantined" in str(exc), "unrelated error reopening quarantined driver")
        return True
    raise RuntimeError("quarantined driver admitted an episode")


def _native_vram_used():
    free, total = ct.c_size_t(), ct.c_size_t()
    info = ct.CDLL("libcuda.so.1").cuMemGetInfo_v2
    info.argtypes = [ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
    code = info(ct.byref(free), ct.byref(total))
    _check(not code and 0 < total.value and free.value <= total.value,
           f"cuMemGetInfo_v2 failed ({code})")
    return total.value - free.value


def _wipe(arch, live):
    graph = build_cuda_graph_plan(lower(decoder_fixture()), arch=arch)
    driver = LiveCudaGraphDriver(arch) if live else MockCudaGraphDriver()
    if live:
        import torch

        # Load the graph kernels and initialize runtime state before measuring
        # the steady-state allocation baseline.
        with CudaGraphSession(graph, driver=driver) as warmup:
            warmup.launch_round(_controls(graph))
        _check(warmup.wipe_receipt.passed, "warmup wipe failed")
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        native_baseline = _native_vram_used()

    result = dict(verify_zero_u64=0, allocation_count=0, residency_detached=True,
                  leaked_bytes=0, wiped_slots=0, episodes=0,
                  scope="graph_episodes_and_vram_delta" if live else "mock_graph_episodes")
    for epoch, byte in enumerate((0xA5, 0x5A, 0xFF), 1):
        session = CudaGraphSession(graph, driver=driver)
        readback = None
        try:
            with session:
                session.launch_round(_controls(graph, epoch))
                session.write_canary(byte)
                readback = session.read_slot(graph.rcb_slot)
                _check(readback[0] == byte, "canary did not reach the control slot")
        except Exception as exc:
            # Close publishes the actual scan and leak counters before raising.
            if session.wipe_receipt is None:
                raise
            result.update(verdict=_FAIL, error=f"{type(exc).__name__}: {exc}")
        receipt = session.wipe_receipt
        result["verify_zero_u64"] |= receipt.verify_zero_status
        if readback is not None:
            result["verify_zero_u64"] |= verify_zero_u64(readback)
        result["leaked_bytes"] += receipt.leaked_bytes
        result["wiped_slots"] += receipt.wiped_slots
        result["episodes"] += 1
        result["allocation_count"] += len(driver.indices if live else driver.buffers)
        result["residency_detached"] &= (
            receipt.graph_destroyed and receipt.stream_destroyed and not session.episode_buffers
            and not driver.active and not driver.lease.locked()
        )
        if (not receipt.passed or receipt.wiped_slots != len(graph.wipe_spans)
                or result["verify_zero_u64"] or result["allocation_count"]
                or result["leaked_bytes"] or not result["residency_detached"] or "error" in result):
            result.setdefault("error", "incomplete episode wipe")
            break
    if live:
        torch.cuda.synchronize()
        delta = torch.cuda.memory_allocated() - baseline
        native_delta = _native_vram_used() - native_baseline
        result["torch_memory_delta_bytes"] = delta
        result["native_vram_delta_bytes"] = native_delta
        # Native usage includes PyTorch and is device-wide. A change invalidates
        # the baseline but cannot by itself be attributed to this session.
        if native_delta:
            result.setdefault("error", "native VRAM did not return to baseline")
        if delta:
            result.setdefault("error", "torch allocation did not return to baseline")
    elif "error" not in result:
        result["fault_quarantined"] = _fault_quarantine(graph)
    if result["leaked_bytes"]:
        result.setdefault("error", "episode leaked memory")
    return result


def _benchmark(hardware, live, blocks):
    from .cert_benchmark import benchmark
    from .cert_probe import sku_profile

    _check(blocks > 0, "ABBA blocks must be positive")
    arch = hardware["arch"]
    return benchmark(arch, live, blocks, sku_profile(arch, hardware["name"] if live else ""))


def _staging():
    from .stage_remote import (
        assert_allowlist_safe, build_remote_exec_script, collect_selkie_cuda_allowlist,
        pack_tarball_bytes, remote_dest_for_tag,
    )

    files = collect_selkie_cuda_allowlist()
    assert_allowlist_safe(files)
    _check("selkie/tables/apple10_cpu_ane.json" in files, "missing shared target import dependency")
    manifest, data = pack_tarball_bytes()
    _check(files == manifest and len(files) == len(set(files))
           and "selkie/backends/cuda_cute/live_cert.py" in files, "invalid staging manifest")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        _check(archive.getnames() == files and all(m.isfile() and m.mode == 0o600 for m in archive),
               "archive contents or permissions disagree with manifest")
    dest = remote_dest_for_tag("cert")
    script = build_remote_exec_script(dest)
    exports = dict(re.findall(r"^export (\w+)=(\S+)$", script, re.M))
    root = "/dev/shm/.selkie_cache"
    _check(exports["SELKIE_CUDA_CACHE_ROOT"] == root and exports["PYTHONDONTWRITEBYTECODE"] == "1"
           and exports["TORCHINDUCTOR_FX_GRAPH_CACHE"] == exports["TORCHINDUCTOR_AUTOGRAD_CACHE"] == "0"
           and "umask 077" in script and "tmpfs" in script and "/tmp/" not in script,
           "unsafe staging environment")
    private = {path for group in re.findall(r"^chmod 0?700 (.+)$", script, re.M)
               for path in group.split()}
    _check(root in private, "cache root is not private")
    for key in ("TMPDIR", "TMP", "TEMP", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUPTI_CACHE_DIR"):
        path = exports[key]
        _check(path in private and path.startswith(root + "/") and ".." not in Path(path).parts,
               f"unprotected cache {key}")
    return dict(files=len(files), archive_bytes=len(data), cache_root=root, cache_mode="0700",
                forbidden_files=0, standalone=True,
                scope="default allowlist and script environment")


def _validate_live_path(path):
    path = Path(path)
    if (Path("/dev/shm") not in path.parents or ".." in path.parts or
            any(p.is_symlink() for p in (path, *path.parents)) or path.resolve() != path):
        raise ValueError("live receipt must be strictly inside /dev/shm without symlinks")
    existing = next(p for p in (path, *path.parents) if p.exists())
    fs = subprocess.check_output(["df", "-T", "--", str(existing)], text=True, timeout=5)
    if fs.splitlines()[-1].split()[1] != "tmpfs":
        raise ValueError("live receipt requires tmpfs")
    if path.exists() and not path.is_file():
        raise ValueError("live receipt must be a regular file")
    return path


def _receipt_path(out, live):
    if not live:
        return out if out is not None else Path("summary.json")
    if out is None:
        root = Path(os.environ.get("SELKIE_CUDA_CACHE_ROOT", "/dev/shm/.selkie_cache"))
        _validate_live_path(root / "receipts" / "summary.json")
        out = ram_cache_root("receipts") / "summary.json"
    return _validate_live_path(out)


def _write(out, receipt):
    payload = json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if receipt["mode"] == "live":
        _validate_live_path(out)
        for parent in reversed(out.parents):
            if Path("/dev/shm") in parent.parents:
                parent.mkdir(mode=0o700, exist_ok=True)
        _validate_live_path(out)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=out.parent, delete=False)
    try:
        with tmp:
            tmp.write(payload)
        os.replace(tmp.name, out)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("dry_run", "live"), default="dry_run")
    parser.add_argument("--arch")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--abba-blocks", type=int, default=8)
    parser.add_argument("--skip-stage1-probe", action="store_true")
    parser.add_argument("--profile", choices=("fast", "full"), default="fast")
    args = parser.parse_args(argv)
    live = args.mode == "live"
    out = _receipt_path(args.out, live)
    hardware = _capture(_hardware, args.arch, live)
    arch = hardware.get("arch", args.arch)
    sections = {"hardware_probe": hardware}
    for name, fn, params in (
        ("compile_and_parity", _compile, (hardware, live, args)),
        ("static_isolation_wipe", _wipe, (arch, live)),
        ("abba_and_counters", _benchmark, (hardware, live, args.abba_blocks)),
    ):
        if hardware["verdict"] == _PASS:
            sections[name] = _capture(fn, *params)
        else:
            sections[name] = {"verdict": _FAIL, "error": "hardware probe failed"}
    sections["staging_audit"] = _capture(_staging)
    receipt = dict(mode=args.mode, arch=arch, profile=args.profile, abba_blocks=args.abba_blocks,
                   skip_stage1_probe=args.skip_stage1_probe, sections=sections, verdict=_verdict(sections))
    _write(out, receipt)
    for name, result in sections.items():
        error = " ".join(str(result.get("error", "")).split())[:160]
        print(f"{result['verdict']} {name}" + (f" — {error}" if error else ""))
    print(f"{receipt['verdict']} overall ({args.mode}, {arch})")
    return int(receipt["verdict"] != _PASS)


if __name__ == "__main__":
    raise SystemExit(main())
