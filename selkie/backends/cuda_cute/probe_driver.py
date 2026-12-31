"""CUDA discovery with device-only cubins and portable receipt ingestion.

Adapted from the Stage-1 T4 discovery battery. Each measurement is timed with
CUDA events on a dedicated stream and checked outside the timed region. Only
hardware observations, driver metadata and verification results leave the probe.
"""
from contextlib import ExitStack, contextmanager
import ctypes as ct
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Literal

from selkie.target import DeviceKey, JoinDelta, ProbeMeasurement, TargetProfile, flat_drain_us
from . import nvcc_probe
from .nvcc_probe import (
    NvccProbeDriver, _Device, _Trial, _build, _call, _check_toolkit, _device_arch,
    _differences, _domains, _measurements, _plan_cuda_probe, _profile_from_cuda_measurements,
    _rate, _tiles, arch_capabilities, cuda_available, load_ram_cdll, probe_cuda_source,
    ram_cache_root, ram_cuda_env,
)

MiB = 1 << 20
P, I, U, Z = ct.c_void_p, ct.c_int, ct.c_uint, ct.c_size_t


def nvcc_path():
    return nvcc_probe.nvcc_path()


def nvcc_version(compiler: str | None = None) -> tuple[int, int] | None:
    """Return the toolkit release reported by nvcc, if known."""
    return nvcc_probe.nvcc_version(compiler or nvcc_path())


def _active_device():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("a live CUDA device is required for CUDA discovery")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    arch = f"sm{properties.major}{properties.minor}"
    if arch not in nvcc_probe._ARCHES:
        raise RuntimeError(f"unsupported CUDA device architecture {arch}")
    return device, arch


def _toolchain(active):
    compiler = nvcc_path()
    if not compiler:
        raise RuntimeError("CUDA probe requires nvcc and a live NVIDIA GPU")
    device, arch = _active_device() if active else (None, _device_arch())
    return device, nvcc_probe._checked_toolchain(compiler, arch)


def _sm(device):
    major, minor = device["sm"]
    if type(major) is not int or type(minor) is not int or major < 1 or not 0 <= minor < 10:
        raise ValueError("invalid CUDA compute capability")
    return f"{major}{minor}"


def _compiler_flags(device, source=""):
    code = _sm(device)
    if code == "103" and "tcgen05." in source:
        code += "a"
    return ["--cubin", f"-arch=sm_{code}", "-O3", "--ptxas-options=-v", "-std=c++17"]


def _device_key(report):
    dev = report["device"]
    arch = "sm" + _sm(dev)
    name = re.sub("[^a-z0-9]+", "_", dev["name"].lower()).strip("_").removeprefix("nvidia_")
    if not name:
        raise ValueError("missing CUDA device name")
    uuid = dev.get("uuid") or dev.get("device_uuid")
    if not uuid:
        match = re.search(r"\buuid=([a-fA-F0-9-]{32,36})\b", dev.get("torch_properties", ""))
        identity = (name, arch, dev["sm_count"], dev["memory_bytes"], dev.get("pci_bus_id"))
        uuid = match[1] if match else sha256(json.dumps(identity).encode()).hexdigest()
    return DeviceKey("cuda_cute", uuid, f"{name}_{arch}", arch, dev["sm_count"], 1,
                     dev.get("partition", "full"), dev.get("os_build", "stage1"),
                     str(dev["driver_version"]), dev["torch_version"], dev["cuda_version"],
                     report["nvcc_version"].strip(), tuple(_compiler_flags(dev)), 1, 1)


def _drain(report):
    return flat_drain_us(report["issue_us"]["median"], report["drain_us"]["median"])


def _join(row, removed):
    # Stage-1 preserved the entire block at median J-Q. Rebase only the
    # collapse term on the flat edge, preserving all measured contrasts.
    if row.get("identity_verified") is False or not math.isclose(
            row["bypass_us"] + row["election_us"] + row["collapse_us"] - row["removed_us"],
            row["delta_us"], rel_tol=0, abs_tol=1e-8):
        raise ValueError("invalid CUDA join contrast")
    collapse = row["collapse_us"] + (removed - row["removed_us"])
    return JoinDelta(row["family"], row["fanin"], row["domains"], row["partial_bytes"],
                     row["reducers"], row["bypass_us"], row["election_us"], collapse,
                     removed, row["delta_us"])


def _matrix_rates(hw):
    # Match the reference profile's atom tags. Also expose sustained and
    # paired resident/reload slopes by precision for legacy prefix lookups.
    rates = {atom.tag: atom.sustained_tops for atom in hw.atoms}
    for atom in hw.atoms:
        tag = atom.tag if atom.tag == "fp16_f16" else atom.a_dtype
        rates[tag + "_sustained"] = atom.sustained_tops
        # Legacy resident is the paired slope. The atom also retains the
        # long resident observation separately.
        rates[tag + "_resident"] = atom.burst_tops
        rates[tag + "_reload"] = atom.reload_tops
    return tuple(rates.items())


def _law_inputs(report):
    # Clock-locked devices may show no idle penalty, or boost above their
    # nominal clock. Bound only the modeled costs, retaining all raw samples.
    dvfs = report["dvfs"]
    pairs, boost = dvfs["pairs"], dvfs["boost"]
    try:
        mhz = float(boost.get("sm_mhz", "nan"))
    except ValueError:
        mhz = math.nan
    if not math.isfinite(mhz) or mhz <= 0:
        raise ValueError(f"nvidia-smi failed to measure the SM clock: {boost}")
    nominal = report["device"]["attributes"]["clockRate"] / 1000
    if mhz > nominal:
        boost = dict(boost, sm_mhz=nominal)
    first = pairs[0]
    if 0 < first["cold"]["us"] < first["boosted"]["us"]:
        cold = dict(first["cold"], us=first["boosted"]["us"])
        pairs = [dict(first, cold=cold), *pairs[1:]]
    event = report["event_us"]
    if event["median"] < 0:
        event = dict(event, median=0.)
    return dict(report, dvfs=dict(dvfs, boost=boost, pairs=pairs), event_us=event)


def _profile(report):
    from selkie.hw_knowledge import hw_from_cuda_stage1_receipt, validate_cuda_stage1_receipt

    validate_cuda_stage1_receipt(report)
    key = _device_key(report)
    dev, dram = report["device"], report["dram"]
    attr = dev["attributes"]
    sweep = tuple((r["footprint_bytes"], r["gbs"]) for r in report["cache_sweep"])
    issue, drain = report["issue_us"]["median"], _drain(report)
    joins = tuple(_join(j, issue + drain) for j in report["joins"])
    hw = hw_from_cuda_stage1_receipt(_law_inputs(report))
    tags = {a.tag for a in hw.atoms}
    active = sorted(r["active_ctas_per_sm"] for r in report["warp_ilp"] if r["dtype"] in tags)
    cache = hw.memory.outer_cache()
    limits = hw.execution
    return TargetProfile(
        key=key, warp_size=attr["warpSize"], max_threads=attr["maxThreadsPerBlock"],
        shared_bytes=attr.get("sharedMemPerBlockOptin") or attr["sharedMemPerBlock"],
        max_vgprs=limits.max_regs_per_thread, max_bindings=limits.max_bindings,
        ram_bytes=dev["memory_bytes"], has_pdl=hw.sync.has_pdl,
        dram_read_gbs=dram["stream_read_f4"]["gbs"], dram_write_gbs=dram["store_f4"]["gbs"],
        dram_rw_gbs=dram["copy_f4"]["gbs"], cache_sweep=sweep,
        cache_bytes=cache.full_hit_bytes if cache else None, cache_gbs=cache.read_gbs if cache else None,
        alu_f32_tops=report["alu_f32"]["tops"], matrix_tops=_matrix_rates(hw),
        bw_coh_1tg_gbs=report["bw_coh_1tg_gbs"], issue_us=issue, serial_drain_us=drain,
        scope_us=hw.sync.scope_us, enc_switch_us=hw.sync.enc_switch_us, graph_us=hw.sync.graph_launch_us,
        event_us=max(report["event_us"]["median"], 0.),
        residency=(("light", active[-1]), ("medium", active[len(active)//2]), ("heavy", active[0])),
        joins=joins, hw=hw)


def ingest_stage1_receipt(path) -> TargetProfile:
    """Build a measured profile on any host, without loading the CUDA runtime."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        return _profile(report)
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("incomplete CUDA receipt") from exc


def _on_release(stack, release, *args):
    """Run every release and keep the first failure as the primary exception."""
    def cleanup(_type, primary, _traceback):
        try:
            release(*args)
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note(f"CUDA cleanup failed: {error!r}")

    stack.push(cleanup)


class CudaWipeError(RuntimeError):
    """The session can no longer be reused safely."""


def _wipe_ranges(buffers):
    """Return disjoint address ranges and in-bounds storage slices for verification."""
    ranges, slices = [], []
    for ptr, storage in sorted(buffers.items()):
        end = ptr + storage.nbytes()
        offset = 0
        if ranges and ptr < ranges[-1][1]:
            start, previous_end = ranges[-1]
            if end <= previous_end:
                continue
            offset = previous_end - ptr
            ranges[-1] = (start, end)
        else:
            ranges.append((ptr, end))
        slices.append((storage, offset, end - ptr - offset))
    return ranges, slices


def wipe_cuda_buffers(*items, stream=None) -> dict:
    """Fence and erase exclusively owned CUDA storages, including padding.

    Register only episode-owned buffers. A view transfers ownership of its
    entire backing storage. Overlapping aliases in nested dicts, lists or tuples
    count as one range per device. Discard the session on synchronization failure.
    """
    import torch

    devices = {}

    def collect(item):
        if isinstance(item, dict):
            for value in item.values():
                collect(value)
        elif isinstance(item, (list, tuple)):
            for value in item:
                collect(value)
        elif isinstance(item, torch.Tensor):
            if not item.is_cuda:
                raise ValueError("wipe requires CUDA tensors")
            storage = item.untyped_storage()
            if storage.nbytes():
                buffers = devices.setdefault(item.device, {})
                ptr = storage.data_ptr()
                if ptr not in buffers or storage.nbytes() > buffers[ptr].nbytes():
                    buffers[ptr] = storage
        else:
            raise TypeError(f"unsupported CUDA wipe buffer type: {type(item).__name__}")

    collect(items)
    if stream is not None and any(device != stream.device for device in devices):
        raise ValueError("wipe stream must belong to the buffers' device")
    count = total = words = nonzero = 0
    failures = []
    for device, buffers in devices.items():
        try:
            ranges, slices = _wipe_ranges(buffers)
            with torch.cuda.device(device), torch.cuda.stream(stream), torch.inference_mode():
                # A pending asynchronous error can surface on the first fence.
                # Retry once before abandoning a device with outstanding writers.
                try:
                    torch.cuda.synchronize(device)
                except Exception as exc:
                    failures.append((device, exc))
                    torch.cuda.synchronize(device)
                cu = driver(wipe_only=True)
                current = P(torch.cuda.current_stream(device).cuda_stream)
                with ExitStack() as pending:
                    _on_release(pending, cu.cuStreamSynchronize, current)
                    for ptr, end in ranges:
                        size = end - ptr
                        try:
                            cu.cuMemsetD8Async(ptr, 0, size, current)
                        except Exception as exc:
                            failures.append((device, exc))
                            continue
                        count += 1
                        total += size
                        words += (size + 7) // 8
                # An offset alias can be unaligned. Verify all bytes on device,
                # without resizing a short storage to span an overlapping one.
                for storage, offset, size in slices:
                    data = torch.empty(0, device=device, dtype=torch.uint8).set_(storage, offset, (size,))
                    nonzero += int(torch.count_nonzero(data).item())
        except Exception as exc:
            failures.append((device, exc))
    if failures:
        detail = "; ".join(f"{device}: {exc}" for device, exc in failures)
        if nonzero:
            detail += f"; {nonzero} nonzero bytes"
        raise CudaWipeError(f"CUDA wipe failed, discard this session: {detail}") from failures[0][1]
    if nonzero:
        raise AssertionError(f"CUDA wipe left {nonzero} nonzero bytes")
    return dict(buffers=count, bytes=total, words=words, nonzero_u64_words=0)


def control_source():
    return r"""
extern "C" __global__ void word(const unsigned *src, unsigned *dst) {
    if (threadIdx.x == 0) dst[0] = src[0] + 1u;
}

extern "C" __global__ void wide_word(const unsigned *src, unsigned *dst,
                                      const uint4 *pool) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned n = gridDim.x * blockDim.x;
    uint4 p = pool[i];
    dst[i] = src[(i + n/2) % n] + 1u + p.x + p.y + p.z + p.w;
}

__device__ __forceinline__ float4 join_read(const float4 *ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr) : "memory");
    return v;
}

template<bool cg>
__device__ __forceinline__ float4 join_fold(const float4 *ptr, int fanin) {
    float4 s = make_float4(0,0,0,0);
    for (int f = 0; f < fanin; ++f) {
        float4 v = cg ? join_read(ptr + 256*f) : ptr[256*f];
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    return s;
}

// Q uses normal loads and stores. X and C use the same L1 bypass as
// A and J. Each partial occupies 256 float4 vectors (4096 bytes).
template<bool cg, bool elect, bool fold>
__device__ __forceinline__ void join_produce(float4 *rows, float4 *out,
                                             unsigned *counts, int fanin) {
    int g = blockIdx.x, t = threadIdx.x, d = g / fanin;
    float x = float(g + 1);
    float4 *ptr = rows + 256*g + t;
    if (cg) {
        asm volatile("st.global.cg.v4.f32 [%0], {%1,%1,%1,%1};"
                     :: "l"(ptr), "f"(x) : "memory");
    } else {
        *ptr = make_float4(x,x,x,x);
    }
    if (!elect) return;
    __shared__ int winner;
    // Every writing lane publishes before its leader increments the
    // domain counter. Acquire after the RMW before distributing the result.
    __threadfence();
    __syncthreads();
    if (t == 0) {
        unsigned rank = atomicAdd(counts + 32*d, 1u);
        __threadfence();
        winner = rank + 1 == fanin;
    }
    __syncthreads();
    if (!winner) return;
    if (t == 0) out[256*(gridDim.x/fanin) + d] = make_float4(x,x,x,x);
    if (fold) out[256*d + t] = join_fold<true>(rows + d*fanin*256 + t, fanin);
}

#define JOIN_KERNEL(name, cg, elect, fold) \
extern "C" __global__ void name(float4 *r, float4 *o, unsigned *c, int f) { \
    join_produce<cg, elect, fold>(r, o, c, f); \
}
JOIN_KERNEL(join_Q, false, false, false)
JOIN_KERNEL(join_C, true,  false, false)
JOIN_KERNEL(join_A, true,  true,  false)
JOIN_KERNEL(join_J, true,  true,  true)
#undef JOIN_KERNEL

// One vector stripe for fan-in up to 16. Four scalar stripes for 64.
extern "C" __global__ void join_striped(const float4 *rows, float4 *out,
                                        int fanin, int bypass) {
    int i = 256*blockIdx.x + threadIdx.x;
    if (fanin <= 16) {
        const float4 *p = rows + blockIdx.x*fanin*256 + threadIdx.x;
        out[i] = bypass ? join_fold<true>(p, fanin) : join_fold<false>(p, fanin);
    } else {
        const float *p = (const float*)rows + (i/1024)*fanin*1024 + (i%1024);
        float s = 0;
        for (int f = 0; f < fanin; ++f) {
            float v;
            if (bypass) {
                asm volatile("ld.global.cg.f32 %0, [%1];"
                             : "=f"(v) : "l"(p + f*1024) : "memory");
            } else {
                v = p[1024*f];
            }
            s += v;
        }
        ((float*)out)[i] = s;
    }
}

extern "C" __global__ void verify_zero_u64(const unsigned long long *buf,
                                           unsigned *nonzero_count) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned n = __syncthreads_count(buf[i] != 0ull);
    if (threadIdx.x == 0) atomicAdd(nonzero_count, n);
}
"""


def _control_sequence(calls):
    def issue():
        for call in calls:
            call()
    return issue


@contextmanager
def _control_graph(b, capture):
    cu = b.cu
    graph, executable = P(), P()
    with ExitStack() as resources:
        def end_capture():
            cu.cuStreamEndCapture(b.stream, ct.byref(graph))
            _on_release(resources, cu.cuGraphDestroy, graph)

        cu.cuStreamSynchronize(b.stream)
        with ExitStack() as recording:
            cu.cuStreamBeginCapture_v2(b.stream, 1)  # thread-local capture
            _on_release(recording, end_capture)
            capture()
        cu.cuGraphInstantiateWithFlags(ct.byref(executable), graph, 0)
        _on_release(resources, cu.cuGraphExecDestroy, executable)
        yield lambda: cu.cuGraphLaunch(executable, b.stream)


def _word_controls(b, report):
    import torch

    cu, s = b.cu, b.stream
    src = torch.empty(64, dtype=torch.int32, device="cuda")
    torch.arange(1, 65, out=src)
    dst = torch.empty_like(src)
    calls = [b.kernel("word", 1, 32, src[i:], dst[i:]) for i in range(64)]
    eager = {n: _control_sequence(calls[:n]) for n in (16, 64)}
    checksums = {}

    def reset(name):
        dst.zero_()

    def verify(name, _):
        n = int(name.split("_")[-1])
        got = dst.tolist()
        checksums[name] = sum(got)
        ok = got == list(range(2, n+2)) + [0]*(64-n)
        b.require(ok, f"{name} word checksum")
        return ok

    with ExitStack() as stack:
        events = [P() for _ in range(64)]
        for event in events:
            cu.cuEventCreate(ct.byref(event), 2)  # disable timing
            _on_release(stack, cu.cuEventDestroy_v2, event)
        # PyTorch owns the pooled stream. Fence its pending work on every exit.
        helper = torch.cuda.Stream()
        _on_release(stack, helper.synchronize)
        streams = (s, P(helper.cuda_stream))
        hops = [b.kernel("word", 1, 32, src[i:], dst[i:], stream=streams[i%2])
                for i in range(64)]

        def handoff(n):
            # Even n always joins the timing stream before the stop event.
            for i in range(n):
                hops[i]()
                cu.cuEventRecord(events[i], streams[i%2])
                cu.cuStreamWaitEvent(streams[(i+1)%2], events[i], 0)

        arms = {"eager_16": eager[16], "eager_64": eager[64],
                "event_16": lambda: handoff(16), "event_64": lambda: handoff(64)}
        for n in (1, 64):
            capture = _control_sequence(calls[:n])
            arms[f"graph_{n}"] = stack.enter_context(_control_graph(b, capture))
        samples = b.measure(arms, verify, prepare=reset, runway=True)
        for name, times in samples.items():
            n = int(name.split("_")[-1])
            b.record("dispatch", (32,), name, times, checksums[name], dispatches=n,
                     read=n*4, write=n*4)

    def slope(kind, i):
        return (samples[kind+"_64"][i] - samples[kind+"_16"][i])/48

    issue = [slope("eager", i) for i in range(b.blocks)]
    report["issue_us"] = stats(issue)
    report["event_us"] = stats([slope("event", i)-issue[i] for i in range(b.blocks)])
    report["graph_us"] = {key: stats(samples[key])
                          for key in ("graph_1", "graph_64", "eager_64")}
    report["control_timings"] = {"word_us": samples, "word_checksums": checksums}

    def snapshot():
        cu.cuStreamSynchronize(s)
        free, total = Z(), Z()
        cu.cuMemGetInfo_v2(ct.byref(free), ct.byref(total))
        return dict(free_bytes=free.value, total_bytes=total.value,
                    allocated_bytes=torch.cuda.memory_allocated())

    def round_trip():
        reset("soak_64")
        with _control_graph(b, eager[64]) as launch:
            launch()
            cu.cuStreamSynchronize(s)
            return verify("soak_64", None)

    # Establish the steady state with identical capture and destruction.
    for _ in range(2):
        round_trip()
    before = snapshot()
    good = sum(round_trip() for _ in range(200))
    after = snapshot()
    delta = {k: after[k]-before[k] for k in before}
    report["graph_soak"] = dict(rounds=200, nodes=64, verified=good, before=before,
                                after=after, delta=delta, zero_leak=not any(delta.values()))
    b.require(good == 200 and not any(delta.values()), "graph lifecycle checksum or memory drift")
    return statistics.median(issue)


def _wide_controls(b, report):
    import torch

    grid = 4*b.cores
    width = grid*256
    # Share one read-only slice across independent launches so both arms read a
    # single L2-hot vector per launch, and flush L2 before every arm so large-L2
    # GPUs (e.g. L4 48 MiB) do not carry cache state across ABBA block reversals.
    src = torch.empty((1, width), dtype=torch.int32, device="cuda")
    torch.arange(1, width+1, out=src.view(-1))
    dst = torch.empty((64, width), dtype=torch.int32, device="cuda")
    # One disjoint slice per launch, scaled to the active device.
    pool = torch.empty((64, width, 4), dtype=torch.int32, device="cuda")
    l2_bytes = int(report.get("device", {}).get("attributes", {}).get("l2CacheSize", 0) or 0)
    flush = torch.empty(max(2*l2_bytes, 64*MiB), dtype=torch.uint8, device="cuda")
    steps = torch.empty((64,), dtype=torch.int32, device="cuda")
    torch.arange(1, 65, out=steps)
    steps = steps[:, None]
    pool.copy_(steps[:, :, None])
    lanes = src[:1] - 1
    expected = {
        "wide": src.roll(width//2, dims=1) + 4*steps + 1,
        "raw": (lanes + (steps % 2)*(width//2)) % width + 1 + 2*steps*(steps+1) + steps,
    }
    arms, checksums = {}, {}
    for kind in expected:
        calls = [b.kernel("wide_word", grid, 256,
                          dst[i-1] if i and kind == "raw" else src[0], dst[i], pool[i])
                 for i in range(64)]
        for n in (16, 64):
            arms[f"{kind}_{n}"] = _control_sequence(calls[:n])

    def prepare(_name):
        dst.zero_()
        flush.zero_()

    def verify(name, _):
        kind, count = name.split("_")
        n = int(count)
        checksums[name] = int(dst[:n].sum().item())
        b.require(torch.equal(dst[:n], expected[kind][:n]), f"{name} wide checksum")

    t = b.measure(arms, verify, prepare=prepare, runway=True)
    for name, times in t.items():
        n = int(name.split("_")[-1])
        b.record("dispatch", (width,), name, times, checksums[name], dispatches=n,
                 read=n*width*20, write=n*width*4)
    drain = [(t["raw_64"][i]-t["raw_16"][i]-t["wide_64"][i]+t["wide_16"][i])/48
             for i in range(b.blocks)]
    report["control_timings"].update(wide_us=t, wide_checksums=checksums,
                                     cold_pool_bytes=pool.numel()*4, grid=[grid, 256])
    report["drain_us"] = stats(drain)
    report["raw_drain_us"] = statistics.median(drain)
    report["serial_drain_us"] = _drain(report)
    return report["serial_drain_us"]


def _atomic_join(b, fanin, domains, h0):
    import torch

    reducers = domains * (4 if fanin > 16 else 1)
    rows = torch.empty((domains, fanin, 1024), device="cuda", dtype=torch.float32)
    out = torch.empty((domains*1028,), device="cuda", dtype=torch.float32)
    counts = torch.empty((domains, 32), device="cuda", dtype=torch.int32)
    ref = torch.empty((domains*fanin,), device="cuda", dtype=torch.int32)
    torch.arange(1, domains*fanin+1, out=ref)
    ref = ref.view(domains, fanin, 1)
    reduced = ref.sum(dim=1)
    checksums = {}
    kernels = {a: b.kernel("join_"+a, domains*fanin, 256, rows, out, counts, fanin)
               for a in "QCAJ"}
    arms = {}
    for a in "QXCAJ":
        if a in "QX":
            fold = b.kernel("join_striped", reducers, 256, rows, out, fanin, int(a == "X"))
            arms[a] = _control_sequence([kernels["C" if a == "X" else "Q"], fold])
        else:
            arms[a] = kernels[a]

    def prepare(a):
        rows.zero_()
        out.zero_()
        counts.zero_()

    def verify(a, _):
        # Integer-valued payloads and sums are exactly representable for
        # every shape. Check every element and the separate election marker.
        payload = out[:domains*1024].view(domains, 1024)
        marker = out[domains*1024:].view(domains, 4)
        ok = (rows == ref).all()
        ok &= (payload == (reduced if a in "QXJ" else 0)).all()
        ok &= (counts[:, 0] == (fanin if a in "AJ" else 0)).all()
        ok &= (counts[:, 1:] == 0).all()
        if a in "AJ":
            ok &= ((marker >= ref[:, 0]) & (marker <= ref[:, -1])
                   & (marker == marker[:, :1]) & (marker == marker.floor())).all()
        else:
            ok &= (marker == 0).all()
        checksums[a] = int((payload if a in "QXJ" else rows).sum(dtype=torch.int64).item())
        b.require(bool(ok.item()), f"join {fanin}x{domains} {a} checksum")

    times = b.measure(arms, verify, prepare=prepare, runway=True)
    size = fanin*domains*4096
    for arm, samples in times.items():
        b.record("ltw", (fanin, domains, 4096), arm, samples, checksums[arm],
                 dispatches=2 if arm in "QX" else 1, read=size if arm in "QXJ" else 0,
                 write=size + domains*((4096 if arm in "QXJ" else 0) + (16 if arm in "AJ" else 0)))
    blocks = []
    for i in range(b.blocks):
        q, x, c, a, j = (times[k][i] for k in "QXCAJ")
        bypass, election = x-q, a-c
        collapse = (j-a) - (x-c-h0)
        delta = j-q
        ok = math.isclose(delta, bypass+election+collapse-h0, rel_tol=0, abs_tol=1e-8)
        b.require(ok and min(q, x, c, a, j, h0) > 0, "invalid join contrast")
        blocks.append(dict(block=i, bypass_us=bypass, election_us=election,
                           collapse_us=collapse, removed_us=h0, delta_us=delta,
                           identity_verified=ok))
    # Preserve the whole block at median J-Q, as in the Metal driver.
    center = sorted(blocks, key=lambda item: item["delta_us"])[len(blocks)//2]
    return dict(family="striped", fanin=fanin, domains=domains, partial_bytes=4096,
                reducers=reducers, arm_us=times, checksums=checksums, blocks=blocks, **center)


def _wipe_control(b, report):
    import torch

    size = 64*MiB
    buf = torch.empty(size//8, device="cuda", dtype=torch.int64)
    count = torch.empty(1, device="cuda", dtype=torch.int32)
    scan = b.kernel("verify_zero_u64", buf.numel()//256, 256, buf, count)
    pattern = 0x5A5A5A5A5A5A5A5A
    nonzero = []

    def verify_count():
        count.zero_()
        scan()
        return int(count.item())

    def prepare(name):
        buf.fill_(pattern)
        b.require(verify_count() == buf.numel(), "wipe pattern positive control")

    def wipe():
        b.cu.cuMemsetD8Async(buf.data_ptr(), 0, size, b.stream)

    def verify(name, _):
        nonzero.append(verify_count())
        b.require(nonzero[-1] == 0, "wipe left nonzero words")

    t = b.measure({"wipe": wipe}, verify, prepare=prepare, runway=True)
    b.record("wipe", (size,), "wipe", t["wipe"], nonzero[-1], write=size)
    buf.fill_(pattern)
    status = wipe_cuda_buffers(buf)
    b.require(verify_count() == 0, "public CUDA wipe verification")
    report["wipe"] = dict(bytes=size, pattern=hex(pattern), wipe_us=stats(t["wipe"]),
                          words=size//8, nonzero_count=max(nonzero), counts=nonzero,
                          nonzero_u64_words=status["nonzero_u64_words"])


def control_suite(b, report):
    issue = _word_controls(b, report)
    drain = _wide_controls(b, report)
    report["joins"] = [_atomic_join(b, f, d, issue+drain)
                       for f, d in ((4, b.cores), (16, 16), (16, b.cores), (64, 16), (64, 1))]
    _wipe_control(b, report)


def stats(samples):
    """Ranks 2 and 6 give exact 87.5% median coverage for n=7."""
    values = sorted(samples)
    n = len(values)
    trim = 1 if n >= 5 else 0
    tail = sum(math.comb(n, k) for k in range(trim + 1))
    return dict(median=statistics.median(values), ci=[values[trim], values[-1-trim]],
                coverage=1 - 2*tail/(2**n), samples=list(samples))


def parse_ptxas(log):
    result = {}
    for match in re.finditer(r"Compiling entry function \W+(\w+)\W"
                             r"(.*?)(?=Compiling entry function|\Z)", log, re.S):
        name, body = match.groups()
        regs = re.search(r"Used\s+(\d+)\s+registers?", body)
        if not regs:
            raise RuntimeError(f"missing ptxas register count for {name}")
        row = result[name] = dict(registers=int(regs[1]))
        for label in ("lmem", "smem", "stack frame", "spill stores", "spill loads"):
            field = re.search(r"(\d+)\s+bytes?\s+" + label, body)
            row[label.replace(" ", "_") + "_bytes"] = int(field[1]) if field else 0
    if not result:
        raise RuntimeError("no ptxas kernel resource records")
    return result


class _UnsupportedAtom(RuntimeError):
    """The device compiler or driver rejected an optional CUDA instruction."""


def compile_cuda(source, label, report, compiler):
    root = ram_cache_root()
    flags = _compiler_flags(report["device"], source)
    info = report["compilation"][label] = dict(flags=flags, tmpdir=str(root))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        src = Path(tmp) / (label + ".cu")
        src.write_text(source)
        # Keep even the GPU ELF payload off the noexec mount. nvcc/ptxas
        # write the cubin through an anonymous RAM file descriptor.
        fd = os.memfd_create(label + ".cubin", os.MFD_CLOEXEC)
        with os.fdopen(fd, "w+b") as cubin:
            dest = f"/proc/self/fd/{fd}"
            before = time.monotonic()
            proc = subprocess.run([compiler, *flags, src.name, "-o", dest], cwd=tmp,
                                  pass_fds=(fd,), capture_output=True, text=True,
                                  env=ram_cuda_env(tmp))
            info.update(seconds=time.monotonic()-before, stderr=proc.stderr,
                        stdout=proc.stdout, returncode=proc.returncode)
            if proc.returncode:
                error = f"{label} nvcc failed\n{proc.stderr[-2000:]}"
                if proc.returncode > 0 and ("ptxas" in proc.stderr or "error:" in proc.stderr):
                    raise _UnsupportedAtom(error)
                raise RuntimeError(error)
            cubin.seek(0)
            data = cubin.read()
    if not data:
        raise RuntimeError(f"{label} empty device image")
    info["bytes"] = len(data)
    kernels = parse_ptxas(proc.stderr)
    report["ptxas"].update(kernels)
    return data, kernels


def driver(*, wipe_only=False):
    cu = ct.CDLL("libcuda.so.1")
    charp = ct.c_char_p
    cu.cuGetErrorString.argtypes = [I, ct.POINTER(charp)]

    def checked(code, func, args):
        if code:
            reason = charp()
            cu.cuGetErrorString(code, ct.byref(reason))
            message = f"{func.__name__} ({code}) {reason.value!r}"
            if func.__name__ == "cuModuleLoadData" and code in (200, 209, 218, 222):
                raise _UnsupportedAtom(message)
            raise RuntimeError(message)
        return None

    signatures = {
        "cuCtxGetCurrent": [P], "cuCtxGetDevice": [P], "cuDriverGetVersion": [P],
        "cuDeviceGetAttribute": [P, I, I], "cuDeviceGetPCIBusId": [P, I, I],
        "cuModuleLoadData": [P, P], "cuModuleGetFunction": [P, P, ct.c_char_p],
        "cuModuleUnload": [P], "cuFuncGetAttribute": [P, I, P],
        "cuOccupancyMaxActiveBlocksPerMultiprocessor": [P, P, I, Z],
        "cuLaunchKernel": [P, U, U, U, U, U, U, U, P, P, P],
        "cuEventCreate": [P, U], "cuEventRecord": [P, P], "cuEventSynchronize": [P],
        "cuEventElapsedTime": [P, P, P], "cuEventDestroy_v2": [P],
        "cuStreamSynchronize": [P], "cuStreamWaitEvent": [P, P, U],
        "cuStreamBeginCapture_v2": [P, I], "cuStreamEndCapture": [P, P],
        "cuGraphInstantiateWithFlags": [P, P, ct.c_ulonglong],
        "cuGraphLaunch": [P, P], "cuGraphExecDestroy": [P], "cuGraphDestroy": [P],
        "cuMemsetD8Async": [P, ct.c_ubyte, Z, P], "cuMemGetInfo_v2": [P, P],
    }
    for name, args in signatures.items():
        if wipe_only and name not in ("cuMemsetD8Async", "cuStreamSynchronize"):
            continue
        fn = getattr(cu, name)
        fn.restype, fn.argtypes, fn.errcheck = I, args, checked
    return cu


# Matrix probes. Names in the timing rows also index the compiler resource report.
_TC_TYPES = {
    "fp16_f32": ("half", "float"),
    "fp16_f16": ("half", "half"),
    "bf16_f32": ("__nv_bfloat16", "float"),
    "s8_s32": ("signed char", "int"),
}
_MATRIX_TYPES = ("fp16_f32", "s8_s32")
_WARP_ILP = tuple((w, i) for w in (1, 2, 4, 8) for i in (1, 2, 4))
_TC_PASSES = (16, 128)


def _tile(warps, ilp):
    warp_rows = 2 if warps >= 4 else 1
    return (16 * warp_rows * (2 if ilp > 1 else 1),
            16 * (warps // warp_rows) * (2 if ilp == 4 else 1))


def _matrix_name(kind, mode, warps=4, ilp=4, step=16):
    return f"tc_{kind}_{mode}_w{warps}_i{ilp}_k{step}"


def compute_source(types):
    source = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

namespace matrix_probe {
namespace wm = nvcuda::wmma;

template<class T, int R, int K, int PAD, int W>
__device__ __forceinline__ void stage(T *dst, const T *src, int stride) {
    // One aligned 128-bit transaction per vector. Padding changes only the
    // shared pitch. B is stored transposed, so it uses this same copy.
    constexpr int V = 16 / sizeof(T);
    #pragma unroll
    for (int t = threadIdx.x; t < R * K / V; t += 32 * W) {
        const int r = t / (K / V), k = (t % (K / V)) * V;
        // For s8, a 16-column step would misalign alternate WMMA
        // pointers. Store separate K panels in both address spaces.
        if constexpr (sizeof(T) == 1) {
            *reinterpret_cast<int4 *>(dst + ((k/16)*R + r)*(16 + PAD)) =
                *reinterpret_cast<const int4 *>(src + k*stride + r*16);
        } else {
            *reinterpret_cast<int4 *>(dst + r * (K + PAD) + k) =
                *reinterpret_cast<const int4 *>(src + r * stride + k);
        }
    }
}

template<class T, class Acc, int W, int I>
struct WarpTile {
    static constexpr int X = I == 1 ? 1 : 2;
    static constexpr int Y = I == 4 ? 2 : 1;
    static constexpr int WR = W >= 4 ? 2 : 1;
    static constexpr int WC = W / WR;
    static constexpr int M = 16 * X * WR;
    static constexpr int N = 16 * Y * WC;
    wm::fragment<wm::matrix_a, 16, 16, 16, T, wm::row_major> a[X];
    wm::fragment<wm::matrix_b, 16, 16, 16, T, wm::col_major> b[Y];
    wm::fragment<wm::accumulator, 16, 16, 16, Acc> c[X][Y];

    __device__ __forceinline__ int row(int i) {
        return 16 * ((threadIdx.x / 32 / WC) * X + i);
    }
    __device__ __forceinline__ int col(int j) {
        return 16 * ((threadIdx.x / 32 % WC) * Y + j);
    }
    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int i = 0; i < X; ++i) {
            #pragma unroll
            for (int j = 0; j < Y; ++j) wm::fill_fragment(c[i][j], Acc(0));
        }
    }
    __device__ __forceinline__ void load(const T *A, const T *Bt, int ld) {
        #pragma unroll
        for (int i = 0; i < X; ++i) wm::load_matrix_sync(a[i], A + row(i) * ld, ld);
        #pragma unroll
        for (int j = 0; j < Y; ++j) wm::load_matrix_sync(b[j], Bt + col(j) * ld, ld);
    }
    __device__ __forceinline__ void mma() {
        #pragma unroll
        for (int i = 0; i < X; ++i) {
            #pragma unroll
            for (int j = 0; j < Y; ++j) wm::mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
    }
    __device__ __forceinline__ void store(Acc *C, int ld) {
        #pragma unroll
        for (int i = 0; i < X; ++i) {
            #pragma unroll
            for (int j = 0; j < Y; ++j)
                wm::store_matrix_sync(C + row(i) * ld + col(j), c[i][j], ld, wm::mem_row_major);
        }
    }
};

// A resident CTA stages one tile in shared memory and keeps its fragments
// in registers through the MMA chain. Reload reads fresh addresses every
// pass, with the same values as the resident tile and the same arithmetic.
template<class T, class Acc, int W, int I, bool RELOAD>
__device__ __forceinline__ void repeat(const T *A, const T *Bt, Acc *C, int passes) {
    using Tile = WarpTile<T, Acc, W, I>;
    constexpr int M = Tile::M, N = Tile::N;
    Tile t;
    t.clear();
    A += blockIdx.x * M * 16;
    Bt += blockIdx.x * N * 16;
    if constexpr (!RELOAD) {
        __shared__ __align__(32) T sa[M * 16], sb[N * 16];
        stage<T,M,16,0,W>(sa, A, 16);
        stage<T,N,16,0,W>(sb, Bt, 16);
        __syncthreads();
        t.load(sa, sb, 16);
    }
    #pragma unroll 4
    for (int p = 0; p < passes; ++p) {
        if constexpr (RELOAD) {
            t.load(A + p * gridDim.x * M * 16, Bt + p * gridDim.x * N * 16, 16);
        }
        t.mma();
    }
    t.store(C + blockIdx.x * M * N, N);
}

template<class T, class Acc, int W, int I, int K, int PAD>
__device__ __forceinline__ void gemm(const T *A, const T *Bt, Acc *C, int n, int group) {
    using Tile = WarpTile<T, Acc, W, I>;
    constexpr int M = Tile::M, N = Tile::N;
    // All input dimensions are exact multiples of the tile and group sizes.
    const int span = (n / N) * group, id = blockIdx.x;
    const int m0 = (id / span * group + id % group) * M;
    const int n0 = (id % span / group) * N;
    constexpr bool panels = sizeof(T) == 1;
    const int pitch = panels ? 16 : n;
    A += m0 * pitch;
    Bt += n0 * pitch;
    Tile t;
    t.clear();
    #pragma unroll 1
    for (int k = 0; k < n; k += K) {
        int base = panels ? k*n : k;
        if constexpr (PAD < 0) {
            // This specialization has neither shared storage nor CTA barriers.
            t.load(A + base, Bt + base, pitch);
            t.mma();
        } else {
            constexpr int LD = (panels ? 16 : K) + PAD;
            constexpr int S = panels ? (K/16)*LD : LD;
            __shared__ __align__(32) T sa[M * S], sb[N * S];
            stage<T,M,K,PAD,W>(sa, A + base, n);
            stage<T,N,K,PAD,W>(sb, Bt + base, n);
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < K; j += 16) {
                t.load(sa + (panels ? j/16*M*LD : j), sb + (panels ? j/16*N*LD : j), LD);
                t.mma();
            }
            __syncthreads();
        }
    }
    t.store(C + m0 * n + n0, n);
}
} // namespace matrix_probe
"""
    wrappers = []
    for kind, (t, acc) in types.items():
        args = f"const {t} *a, const {t} *bt, {acc} *c"
        for w, i in (_WARP_ILP if kind in _MATRIX_TYPES else [(4, 4)]):
            for mode in (("resident", "global_reload") if (w, i) == (4, 4) else ("resident",)):
                name = _matrix_name(kind, mode, w, i)
                reload = "true" if mode == "global_reload" else "false"
                wrappers.append(
                    f'extern "C" __global__ void {name}({args}, int p) {{\n'
                    f'  matrix_probe::repeat<{t},{acc},{w},{i},{reload}>(a,bt,c,p);\n}}\n')
            if kind not in _MATRIX_TYPES:
                continue
            variants = [("direct_global", 16, -1)]
            if (w, i) == (4, 4):
                variants.append(("smem_unpadded", 32, 0))
                variants.extend(("smem_padded", k, 8 if t == "half" else 16) for k in (16, 32, 64))
            for mode, step, pad in variants:
                name = _matrix_name(kind, mode, w, i, step)
                wrappers.append(
                    f'extern "C" __global__ void {name}({args}, int n, int g) {{\n'
                    f'  matrix_probe::gemm<{t},{acc},{w},{i},{step},{pad}>(a,bt,c,n,g);\n}}\n')
    if "bf16_f32" in types:
        source = "#include <cuda_bf16.h>\n" + source
    return source + "".join(wrappers)


def s4_source():
    return r"""
#include <cuda_runtime.h>

template<bool RELOAD>
__device__ __forceinline__ void repeat_s4(const int *packed, int *out, int passes) {
    // 4 warps per CTA, 2x2 independent 8x8 results per warp. A lane
    // consumes eight signed nibbles per operand and produces two int32s.
    const int lane = threadIdx.x, base = blockIdx.x * 4 * 128 + lane;
    int a[2], b[2], d[4][2] = {};
    if constexpr (!RELOAD) {
        __shared__ int panel[4][128];
        #pragma unroll
        for (int i = 0; i < 4; ++i) panel[i][lane] = packed[base + i * 128];
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            a[i] = panel[i][lane];
            b[i] = panel[i + 2][lane];
        }
    }
    #pragma unroll 4
    for (int p = 0; p < passes; ++p) {
        if constexpr (RELOAD) {
            const int off = base + p * gridDim.x * 4 * 128;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                a[i] = packed[off + i * 128];
                b[i] = packed[off + (i + 2) * 128];
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
                         "{%0, %1}, {%2}, {%3}, {%0, %1};"
                         : "+r"(d[i][0]), "+r"(d[i][1]) : "r"(a[i/2]), "r"(b[i%2]));
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        out[(blockIdx.x * 8 + i) * 128 + lane] = d[i/2][i%2];
}

extern "C" __global__ void tc_s4_s32_resident(const int *a, int *c, int p) {
    repeat_s4<false>(a,c,p);
}
extern "C" __global__ void tc_s4_s32_global_reload(const int *a, int *c, int p) {
    repeat_s4<true>(a,c,p);
}
"""


def _matrix_samples(b, calls, rows, output, refs):
    """Check every result before recycling storage, outside the event pair."""
    import torch

    def poison(key):
        if output is not None:
            output.fill_(float("nan") if output.is_floating_point() else -(1 << 30))

    def verify(key, result):
        row = rows[key]
        actual = output if output is not None else result
        ref = refs[key]
        error = (actual.float() - ref.float()).abs().amax().item()
        checksum = actual.sum(dtype=torch.float64).item()
        expected = row["expected_checksum"]
        # Integer-valued dots, including the longest half accumulator, have
        # a known exact sum. Check each element as well to catch tile swaps.
        ok = (math.isfinite(error) and error <= 1e-5
              and math.isclose(checksum, expected, rel_tol=0, abs_tol=1e-5))
        row["checksum"] = checksum if math.isfinite(checksum) else None
        if math.isfinite(error):
            row["max_abs_err"] = max(row.get("max_abs_err", 0.0), error)
        else:
            row["nonfinite"] = True
        row["verified"] = row.get("verified", True) and ok
        b.require(ok, f"{key} incorrect matrix, checksum {checksum} vs {expected}, error {error}")

    for key, ref in refs.items():
        rows[key]["expected_checksum"] = ref.sum(dtype=torch.float64).item()
    # Spend about 16 ms per matrix arm per block (including validation).
    # Keep expensive shapes at one trial and amortize noise on fast shapes.
    trials = {}
    times = b.measure(calls, verify, prepare=poison, matrix_trials=trials)
    for key, samples in times.items():
        row = rows[key]
        if "tile_m" in row and "passes" in row:
            shape = (row["tile_m"], row["tile_n"], row["tile_k"])
        else:
            n = row["n"]
            shape = (row.get("m", n), n, row.get("k", n))
        b.record("matrix", shape, key, samples, row["checksum"], ops=row["ops"],
                 passes=row.get("passes", 1), read=row.get("input_bytes", 0))
        row["trials_us"] = trials[key]
        row["timing_us"] = stats(samples)
        row["teraops_s"] = row["ops"] / (1e6 * statistics.median(samples))
    return rows


def _tc_row(b, name, kind, mode, grid, w, i, ops):
    active = b.occupancy(name, w * 32)
    return dict(kernel=name, dtype=kind, mode=mode, grid=grid, warps_per_cta=w, ilp=i,
                active_ctas_per_sm=active, active_warps_per_sm=active*w, ops=ops)


def _matrix_input(shape, kind):
    import torch

    dtype = {"s8_s32": torch.int8, "bf16_f32": torch.bfloat16}.get(kind, torch.float16)
    return torch.randint(-1, 2, shape, device="cuda", dtype=torch.int8).to(dtype)


def _tc_probe(b, kind, w=4, i=4, sweep=False):
    import torch

    # S4 uses four independent 16x16 warp tiles, each made of four m8n8 dots.
    if kind == "s4_s32":
        if (w, i) != (4, 4):
            raise ValueError("repeat_s4 requires four warps and four tiles per warp")
        m, n = 32, 32
    else:
        m, n = _tile(w, i)
    # Resident geometry sweep has exactly 2048^2 outputs and K=2048.
    # K repeats the same resident 16-wide panel 128 times per CTA.
    grid = 2048**2 // (m*n) if sweep else b.cores * 64 // w
    modes = ("resident",) if sweep else ("resident", "global_reload")
    passes = (_TC_PASSES[-1],) if sweep else _TC_PASSES
    if kind == "s4_s32":
        # Each 8x8 tile has a separate random pair of signs. Broadcast a
        # sign across a warp so the reference is independent of lane layout.
        sign = torch.randint(0, 2, (grid, 4, 4), device="cuda", dtype=torch.int32) * 2 - 1
        packed = torch.where(sign > 0, 0x11111111, -1).to(torch.int32)
        panel = packed.unsqueeze(-1).expand(-1, -1, -1, 32).contiguous()
        products = sign[:, :2, None, :] * sign[:, None, 2:, :]
        one = products.reshape(grid, 4, 1, 4, 1).expand(-1, -1, 2, -1, 32).contiguous() * 32
        inputs, k = (panel,), 32
        dtype = torch.int32
    else:
        a = _matrix_input((grid, m, 16), kind)
        bt = _matrix_input((grid, n, 16), kind)
        one = torch.bmm(a.float(), bt.float().transpose(1, 2))
        inputs, k = (a, bt), 16
        dtype = {"fp16_f16": torch.float16, "s8_s32": torch.int32}.get(kind, torch.float32)
    out = torch.empty_like(one, dtype=dtype)
    refs, calls, rows = {}, {}, {}
    for mode in modes:
        args = inputs
        if mode == "global_reload":
            args = tuple(t.unsqueeze(0).expand(max(passes), *t.shape).contiguous() for t in inputs)
        name = f"tc_s4_s32_{mode}" if kind == "s4_s32" else _matrix_name(kind, mode, w, i)
        for p in passes:
            key = f"{name}_p{p}"
            ops = 2 * grid * m * n * k * p
            rows[key] = dict(_tc_row(b, name, kind, mode, grid, w, i, ops),
                             passes=p, tile_m=m, tile_n=n, tile_k=k,
                             effective_k=k*p, output_elements=grid*m*n,
                             input_bytes=sum(t.numel()*t.element_size() for t in inputs) *
                             (p if mode == "global_reload" else 1))
            calls[key] = b.kernel(name, grid, w*32, *args, out, p)
            refs[key] = one * p
    return list(_matrix_samples(b, calls, rows, out, refs).values())


def _tensor_cores(b):
    tc = {}
    for kind in (*_TC_TYPES, "s4_s32"):
        if kind in b.unsupported:
            tc[kind] = dict(supported=False, reason=b.unsupported[kind])
        else:
            tc[kind] = dict(supported=True, rows=_tc_probe(b, kind))
    rates = {(kind, row["mode"], row["passes"]): row["teraops_s"]
             for kind in _TC_TYPES for row in tc[kind].get("rows", ())}
    tc["fp16_f16_over_fp16_f32"] = {
        mode: {str(p): rates["fp16_f16", mode, p] / rates["fp16_f32", mode, p] for p in _TC_PASSES}
        for mode in ("resident", "global_reload")}
    for mode in ("resident", "global_reload"):
        for kind in (*_TC_TYPES, "s4_s32"):
            item = tc[kind]
            if not item["supported"]:
                continue
            short, long = [r for r in item["rows"] if r["mode"] == mode]
            delta = stats([hi-lo for lo, hi in zip(short["timing_us"]["samples"],
                                                   long["timing_us"]["samples"])])
            item[mode+"_delta_us"] = delta
            work = (long["ops"] - short["ops"])/1e6
            valid = delta["median"] > 0
            b.require(valid, f"{kind} {mode} unresolved tensor core slope")
            item[mode+"_tops"] = work / delta["median"] if valid else None
        f16, f32 = (tc[k][mode+"_tops"] for k in ("fp16_f16", "fp16_f32"))
        tc["fp16_f16_over_fp16_f32"][mode]["paired"] = f16/f32 if f16 and f32 else None
    return tc


def _fp8_skip_reason(report) -> str | None:
    """Only a known pre-Ada device rules out a native FP8 library probe."""
    try:
        device = report.get("device", {})
        if not isinstance(device.get("sm"), (list, tuple)):
            return None
        arch_sm = int(_sm(device))
    except (AttributeError, TypeError, ValueError):
        return None
    if arch_sm < 89:
        return f"native FP8 tensor cores require sm89+ (device is sm{arch_sm})"
    return None


def _fatal_precision_error(message):
    return any(token in message for token in (
        "illegal memory", "illegal instruction", "device-side assert", "out of memory",
        "launch failure", "misaligned address", "driver error", "cuda driver",
        "execution_failed", "execution failed", "initialization error", "device lost",
        "cublas_status_invalid_value", "internal_error", "alloc_failed"))


def _retry_fp8(exc):
    message = str(exc).lower()
    if _fatal_precision_error(message):
        return False
    return _unsupported_precision(exc) or any(token in message for token in (
        "out_dtype", "output dtype", "output type", "no heuristic", "one-element vector",
        "scalar scale", "scale shape", "scale must", "scale_a must", "scale_b must",
        "scale_a should", "scale_b should", "scale tensor"))


def _make_fp8_op(torch):
    """Select the scale shape and output dtype on the first, untimed call."""
    selected = None

    def scaled(x, y, scale, out_dtype):
        value = torch._scaled_mm(x, y, scale_a=scale, scale_b=scale, out_dtype=out_dtype)
        return value[0] if isinstance(value, tuple) else value

    def op(x, y):
        nonlocal selected
        if selected is not None:
            return scaled(x, y, *selected)
        for shape in ((), (1,)):
            try:
                scale = torch.ones(shape, dtype=torch.float32, device="cuda")
            except (TypeError, RuntimeError, ValueError) as exc:
                if shape or not _retry_fp8(exc):
                    raise
                continue
            for out_dtype in (torch.float16, torch.bfloat16):
                try:
                    value = scaled(x, y, scale, out_dtype)
                except (TypeError, RuntimeError, ValueError) as exc:
                    if not _retry_fp8(exc) or (shape == (1,) and out_dtype == torch.bfloat16):
                        raise
                    continue
                selected = scale, out_dtype
                return value

    return op


def _unsupported_precision(exc):
    message = str(exc).lower()
    if _fatal_precision_error(message):
        return False
    unsupported = ("not_supported", "not supported", "unsupported", "not implemented",
                   "arch_mismatch", "no attribute", "only supported", "only supports",
                   "compute capability", "unexpected keyword", "requires cuda",
                   "not compiled", "not available", "cublas_status_not_supported",
                   "cublas_status_arch_mismatch", "sm89", "sm_89", "sm90", "sm_90")
    return any(token in message for token in unsupported)


def _precision_cliff(b):
    import torch

    from selkie.hw_knowledge import detect_emulated_cliff

    result = dict(is_bf16_supported=torch.cuda.is_bf16_supported(),
                  bf16_native="bf16_f32" not in b.unsupported, rows=[])
    fp8_skip = _fp8_skip_reason(b.report)
    shapes = ((4096, 4096, 4096), (512, 8192, 2304), (64, 8192, 2304), (16, 8192, 2304))
    for m, n, k in shapes:
        a = _matrix_input((m, k), "s8_s32")
        bt = _matrix_input((n, k), "s8_s32")
        ref = torch.mm(a.float(), bt.float().t())
        for label, dtype in (("fp32", torch.float32), ("fp16", torch.float16),
                             ("bf16", torch.bfloat16), ("int8", torch.int8),
                             ("fp8", getattr(torch, "float8_e4m3fn", None))):
            key = f"torch_{label}_{m}_{n}_{k}"
            row = dict(m=m, n=n, k=k, dtype=label, ops=2*m*n*k,
                       operation="torch._int_mm" if label == "int8" else "torch.mm")
            out_dtype = torch.int32 if label == "int8" else dtype
            try:
                if label == "fp8":
                    row["operation"] = "torch._scaled_mm"
                    if fp8_skip is not None:
                        row.update(supported=False, skip_reason="arch_unsupported", reason=fp8_skip)
                        result["rows"].append(row)
                        continue
                    if dtype is None or not hasattr(torch, "_scaled_mm"):
                        raise NotImplementedError("unsupported FP8 GEMM API")
                    op = _make_fp8_op(torch)
                else:
                    op = torch._int_mm if label == "int8" else torch.mm
                left, right = a.to(dtype), bt.to(dtype).t()
                if label == "fp8":
                    out_dtype = op(left, right).dtype
                if label == "int8" and m == 16:
                    try:
                        op(left, right)
                    except RuntimeError as err:
                        # Some Torch builds enforce M > 16 in _int_mm.
                        # Retain the direct rejection and time the padded path.
                        row.update(direct_error=str(err), executed_m=32)
                        left = torch.nn.functional.pad(left, (0, 0, 0, 16))
                # Compare against a single output rounding of the exact FP32 dot.
                target = ref.to(out_dtype)
                _matrix_samples(b, {key: lambda: op(left, right)[:m]}, {key: row}, None, {key: target})
                if label == "fp8" and m == n == k:
                    # Verify a legal library tile separately. A timed large
                    # square GEMM cannot establish a native fragment size.
                    x, y = a[:16, :32].contiguous(), bt[:16, :32].contiguous()
                    tile = op(x.to(dtype), y.to(dtype).t())
                    expected = torch.mm(x.float(), y.float().t()).to(out_dtype)
                    b.require((tile.float() - expected.float()).abs().max().item() <= 1e-5,
                              "FP8 tile checksum")
                    row.update(tile_m=16, tile_n=16, tile_k=32)
                row["supported"] = True
                if label != "int8":
                    row["tflops"] = row["teraops_s"]
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                if label not in ("bf16", "int8", "fp8") or not _unsupported_precision(exc):
                    raise
                row.update(supported=False, reason=str(exc))
            if label == "bf16" and not row["supported"]:
                emulated = dict(m=m, n=n, k=k, ops=row["ops"], operation="explicit FP32 casts and mm")
                left, right = a.to(dtype), bt.to(dtype).t()
                target = ref.to(dtype)
                def fallback():
                    return torch.mm(left.float(), right.float()).to(torch.bfloat16)
                _matrix_samples(b, {key: fallback}, {key: emulated}, None, {key: target})
                emulated["tflops"] = emulated["teraops_s"]
                row["explicit_bf16_emulation"] = emulated
            result["rows"].append(row)
    large = {r["dtype"]: r for r in result["rows"] if r["m"] == r["n"] == r["k"]}
    bf = large["bf16"]
    rate = bf if bf["supported"] else bf["explicit_bf16_emulation"]
    result["bf16_emulated"] = not bf["supported"] or detect_emulated_cliff(
        rate["teraops_s"], b.report["alu_f32"]["tops"], large["fp16"]["teraops_s"])
    return result


def _gemm_sweeps(b, report, kind, n):
    import torch

    a, bt = (_matrix_input((n, n), kind) for _ in range(2))
    # Signed ternary data makes the full FP32 PyTorch reference exact.
    ref = torch.mm(a.float(), bt.float().t())
    out = torch.empty_like(ref, dtype=torch.int32 if kind == "s8_s32" else torch.float32)
    if kind == "s8_s32":
        # Same aligned layout for direct and both staged kernels. No
        # packing in the measured region. Reference uses original A, B.
        a, bt = (x.view(n, n//16, 16).transpose(0, 1).contiguous() for x in (a, bt))
    rows, calls = {}, {}

    def add(mode, w=4, i=4, step=16, group=1):
        m_tile, n_tile = _tile(w, i)
        if n % (m_tile * group) or n % n_tile or n % step:
            raise ValueError("incomplete GEMM tile")
        grid = n*n // (m_tile*n_tile)
        kernel = _matrix_name(kind, mode, w, i, step)
        key = f"{kernel}_n{n}_g{group}"
        if key not in rows:
            pad = (16 if kind == "s8_s32" else 8) if mode == "smem_padded" else 0
            rows[key] = dict(_tc_row(b, kernel, kind, mode, grid, w, i, 2*n**3),
                             n=n, tile_m=m_tile, tile_n=n_tile, k_step=step,
                             layout="K16 panels" if kind == "s8_s32" else "row A, column B",
                             padding_elements=pad, swizzle_group=group)
            calls[key] = b.kernel(kernel, grid, 32*w, a, bt, out, n, group)
        return key

    groups = {"staging": [add("direct_global"), add("smem_unpadded", step=32),
                          add("smem_padded", step=32)]}
    if n == 2048:
        groups["warp_ilp"] = [add("direct_global", w, i) for w, i in _WARP_ILP]
        groups["k_step"] = [add("smem_padded", step=k) for k in (16, 32, 64)]
    elif kind == "fp16_f32":
        groups["swizzle"] = [add("smem_padded", step=32, group=g) for g in (1, 4, 8, 16)]
    _matrix_samples(b, calls, rows, out, dict.fromkeys(calls, ref))
    for section, keys in groups.items():
        report[section].extend(rows[key] for key in keys)


def compute_suite(b, report):
    report["tensor_cores"] = _tensor_cores(b)
    report["precision_cliff"] = _precision_cliff(b)
    report.update(staging=[], warp_ilp=[], k_step=[], swizzle=[])
    for kind in _MATRIX_TYPES:
        if kind in b.unsupported:
            continue
        for w, i in _WARP_ILP:
            report["warp_ilp"].extend(_tc_probe(b, kind, w, i, sweep=True))
        for n in (2048, 4096):
            _gemm_sweeps(b, report, kind, n)


class Bench:
    def __init__(self, blocks, report):
        import torch

        self.blocks, self.report = blocks, report
        self.cu = driver()
        self.stream = P(torch.cuda.current_stream().cuda_stream)
        self.functions = {}
        self.unsupported = {}
        self.device = torch.cuda.current_device()
        self.cores = report["device"]["sm_count"]
        self.rows = []
        self.events = P(), P()
        with ExitStack() as resources:
            for event in self.events:
                self.cu.cuEventCreate(ct.byref(event), 0)
                _on_release(resources, self.cu.cuEventDestroy_v2, event)
            self._resources = resources.pop_all()

    def require(self, condition, message):
        if not condition:
            self.report["failures"].append(message)
            raise ValueError(message)

    def load(self, data, kernels):
        module = P()
        self.cu.cuModuleLoadData(ct.byref(module), ct.c_char_p(data))
        _on_release(self._resources, self.cu.cuModuleUnload, module)
        for name, row in kernels.items():
            fn = P()
            self.cu.cuModuleGetFunction(ct.byref(fn), module, name.encode())
            self.functions[name] = fn
            for attr, key in [(1, "smem_bytes"), (3, "lmem_bytes"), (4, "registers")]:
                val = I()
                self.cu.cuFuncGetAttribute(ct.byref(val), attr, fn)
                row["driver_" + key] = val.value

    def occupancy(self, name, threads):
        value = I()
        self.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ct.byref(value), self.functions[name], threads, 0)
        return value.value

    def kernel(self, name, grid, threads, *args, stream=None):
        import torch

        def pack(x):
            if isinstance(x, torch.Tensor):
                if not x.is_cuda or x.device.index != self.device:
                    raise ValueError("kernel tensor on wrong device")
                return P(x.data_ptr())
            if isinstance(x, int):
                return I(x)
            if isinstance(x, float):
                return ct.c_float(x)
            return x

        values = [pack(arg) for arg in args]
        params = (P * len(args))(*(ct.addressof(x) for x in values))
        launch = self.cu.cuLaunchKernel
        call = (self.functions[name], grid, 1, 1, threads, 1, 1, 0,
                self.stream if stream is None else stream, params, None)

        def run(_keep=(args, values)):
            launch(*call)
        return run

    def timed(self, run, runway=False):
        import torch

        start, stop = self.events
        if runway:
            torch.cuda._sleep(3_000_000)
        wall = time.perf_counter_ns()
        self.cu.cuEventRecord(start, self.stream)
        output = run()
        self.cu.cuEventRecord(stop, self.stream)
        self.cu.cuEventSynchronize(stop)
        self.wall_ns = time.perf_counter_ns() - wall
        ms = ct.c_float()
        self.cu.cuEventElapsedTime(ct.byref(ms), start, stop)
        return ms.value*1000, output

    def measure(self, arms, check, prepare=None, runway=False, matrix_trials=None):
        storage = getattr(self, "trial_storage", None)
        samples = {key: [] for key in arms}
        self.wall = {key: [] for key in arms}
        repeats = dict.fromkeys(arms, 1)
        for block in range(-2, self.blocks):
            for key in (reversed(arms) if block % 2 else arms):
                start = time.perf_counter()
                trials, walls = [], []
                for _ in range(repeats[key]):
                    if prepare:
                        prepare(key)
                    if storage is not None:
                        mark = storage.mark()
                    try:
                        us, output = self.timed(arms[key], runway)
                        walls.append(self.wall_ns)
                        check(key, output)
                        del output
                    finally:
                        if storage is not None:
                            storage.wipe(mark)
                    trials.append(us)
                if block == -1 and matrix_trials is not None:
                    cost = max(1e-6, time.perf_counter()-start)
                    repeats[key] = max(1, min(64, round(.016/cost)))
                    matrix_trials[key] = []
                if block >= 0:
                    if matrix_trials is not None:
                        matrix_trials[key].append(trials)
                    samples[key].append(statistics.median(trials))
                    self.wall[key].append(round(statistics.median(walls)))
        return samples

    def record(self, kind, shape, key, samples, checksum, *, dispatches=1, passes=1,
               read=0, write=0, ops=0):
        gpu = tuple(round(us*1000) for us in samples)
        self.rows.append(ProbeMeasurement(kind, shape, key, self.blocks, dispatches, passes,
                                          read, write, ops, gpu, tuple(self.wall[key]),
                                          int(checksum), valid=True, synthetic=False))

    def close(self):
        if self._resources is not None:
            resources, self._resources = self._resources, None
            _on_release(resources, self.cu.cuStreamSynchronize, self.stream)
            # Also preserve errors for callers that close in a finally block.
            resources.__exit__(*sys.exc_info())



def bandwidth_source():
    return r"""
#include <cuda_runtime.h>

// The scale is a runtime parameter, so ptxas cannot reduce these to adds.
extern "C" __global__ void alu_f32(float4 *out, float scale, int loops) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    float a = float(i & 31), b = a+1, c = a+2, d = a+3;
    #pragma unroll 16
    for (int p = 0; p < loops; ++p) {
        a = fmaf(a, scale, 1.f);
        b = fmaf(b, scale, 2.f);
        c = fmaf(c, scale, 3.f);
        d = fmaf(d, scale, 4.f);
    }
    out[i] = make_float4(a,b,c,d);
}

__device__ __forceinline__ float4 read_cg(const float4 *p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void accumulate(float4 &a, float4 b) {
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
}

// The vector count is an exact multiple of gridDim.x * 256. Rotate
// assignment of whole 256-vector pages on each pass. Every pass visits
// every page exactly once, including for non-power-of-two footprints.
extern "C" __global__ void stream_read_f4(const float4 *src, float4 *out,
                                         int pages, int passes) {
    int tid = blockIdx.x*256 + threadIdx.x;
    float4 acc[4] = {};
    int page = blockIdx.x;
    for (int p = 0; p < passes; ++p) {
        int iters = pages / gridDim.x;
        #pragma unroll 4
        for (int j = 0; j < iters; ++j) {
            int idx = page*256 + threadIdx.x;
            accumulate(acc[j & 3], read_cg(src + idx));
            page += gridDim.x;
            if (page >= pages) page -= pages;
        }
        page += 17;
        if (page >= pages) page -= pages;
    }
    accumulate(acc[0], acc[1]);
    accumulate(acc[2], acc[3]);
    accumulate(acc[0], acc[2]);
    out[tid] = acc[0];
}

extern "C" __global__ void store_f4(float4 *dst, int n, int seed) {
    for (int i = blockIdx.x*256 + threadIdx.x; i < n; i += 256*gridDim.x) {
        float x = float(seed + (i & 31));
        dst[i] = make_float4(x, x+1, x+2, x+3);
    }
}

extern "C" __global__ void copy_f4(const float4 *src, float4 *dst, int n) {
    for (int i = blockIdx.x*256 + threadIdx.x; i < n; i += 256*gridDim.x)
        dst[i] = src[i];
}

// Exactly eight shared instructions per thread per iteration. Each
// vector warp access splits into four conflict-free 128-byte transactions.
// Explicit volatile loads prevent invariant-load hoisting or forwarding.
template<int WIDTH, int STRIDE>
__device__ __forceinline__ void smem_read(float4 *out, int loops, int seed) {
    __shared__ __align__(16) float buf[8192];
    int t = threadIdx.x;
    for (int i = t; i < 8192; i += 256) buf[i] = float(seed + (i & 3));
    __syncthreads();
    unsigned a = (unsigned)__cvta_generic_to_shared(buf + t * STRIDE * WIDTH);
    float4 sums[4] = {};
    #pragma unroll 1
    for (int p = 0; p < loops; ++p) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 v;
            if constexpr (WIDTH == 4) {
                asm volatile("ld.volatile.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                    : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                    : "r"(a + j*4096) : "memory");
                accumulate(sums[j & 3], v);
            } else {
                // The conflicted warp reads 32 distinct words in bank j.
                asm volatile("ld.volatile.shared.f32 %0, [%1];"
                    : "=f"(v.x) : "r"(a + j*(STRIDE == 1 ? 1024 : 4)) : "memory");
                sums[j & 3].x += v.x;
            }
        }
    }
    accumulate(sums[0], sums[1]);
    accumulate(sums[2], sums[3]);
    accumulate(sums[0], sums[2]);
    out[blockIdx.x*256 + t] = sums[0];
}

extern "C" __global__ void shared_f4(float4 *out, int n, int seed) {
    smem_read<4,1>(out,n,seed);
}
extern "C" __global__ void shared_f1(float4 *out, int n, int seed) {
    smem_read<1,1>(out,n,seed);
}
extern "C" __global__ void shared_conflict(float4 *out, int n, int seed) {
    smem_read<1,32>(out,n,seed);
}
"""


def lane_pattern(seed):
    import torch

    host = torch.tensor([[seed + i + j for j in range(4)] for i in range(32)],
                        dtype=torch.float32)
    return torch.empty((32, 4), dtype=torch.float32, device="cuda").copy_(host)


def paired_rate(b, name, arms, output, refs, work, unit, kind, shape, counts):
    """Work is incremental bytes (GB/s), or ops/1000 (TOP/s)."""
    import torch

    checks = {}

    def verify(key, _):
        expected = refs[key]
        checksum = output.sum(dtype=torch.float64).item()
        error = (output - expected).abs().amax().item()
        ok = math.isfinite(error) and error <= 1e-5 and checksum == expected.sum(
            dtype=torch.float64).item()
        b.require(ok, f"{name} {key} checksum")
        checks[key] = dict(checksum=checksum, max_abs_err=error, verified=ok)

    t = b.measure(arms, verify, prepare=lambda _: output.fill_(float("nan")))
    for (key, samples), passes in zip(t.items(), counts, strict=True):
        total = round(work * (1000 if unit in ("tops", "tbs") else 1)
                      * passes / (counts[1] - counts[0]))
        b.record(kind, shape, key, samples, checks[key]["checksum"], passes=passes,
                 ops=total if unit == "tops" else 0, read=0 if unit == "tops" else total,
                 write=output.numel()*output.element_size())
    delta = stats([v-u for u, v in zip(t["short"], t["long"])])
    lo, hi = delta["ci"]
    b.require(lo > 0, f"{name} unresolved timing interval")
    rate = work / 1000
    return dict(kernel=name, timing_us=t, delta_us=delta, checks=checks,
                **{unit: rate / delta["median"] if delta["median"] > 0 else None,
                   unit+"_ci": [rate / hi, rate / lo] if lo > 0 else None})


def alu_probe(b, loops):
    import torch

    threads = 8*b.cores*256
    output = torch.empty((threads, 4), device="cuda", dtype=torch.float32)
    arms, refs = {}, {}
    for key, n in zip(("short", "long"), loops):
        arms[key] = b.kernel("alu_f32", 8*b.cores, 256, output, 1.0, n)
        # CPU reference for four independent exact integer recurrences.
        cpu = [[i + j + (j+1)*n for j in range(4)] for i in range(32)]
        refs[key] = torch.tensor(cpu, device="cuda", dtype=torch.float32).repeat(threads//32, 1)
    result = paired_rate(b, "alu_f32", arms, output, refs,
                         threads*8*(loops[1]-loops[0])/1000, "tops", "alu", (threads, 4), loops)
    return dict(result, loops=loops)


def dram_probe(b):
    import torch

    size = 256*MiB
    n = size//16
    # Exactly 128 CTAs per 512 KiB page group. Use a power of two for
    # the 256 MiB window so every CTA has the same iteration count.
    grid = 512
    src = torch.empty((4, n, 4), device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    out = torch.empty((grid*256, 4), device="cuda", dtype=torch.float32)
    kernels, checks, refs = {}, {}, []
    for w in range(4):
        pattern = lane_pattern(1+4*w)
        src[w].view(-1, 32, 4).copy_(pattern)
        refs.append(pattern.repeat(grid*8, 1) * (n//(grid*256)))
        kernels[w] = {
            "stream_read_f4": b.kernel("stream_read_f4", grid, 256, src[w], out, n//256, 1),
            "store_f4": b.kernel("store_f4", grid, 256, dst[w], n, 1+4*w),
            "copy_f4": b.kernel("copy_f4", grid, 256, src[w], dst[w], n),
        }
    window = -1
    order = []

    def prepare(key):
        nonlocal window
        window = (window+1) % 4
        order.append([key, window])
        target = out if key == "stream_read_f4" else dst[window]
        target.fill_(float("nan"))

    def verify(key, _):
        read = key == "stream_read_f4"
        actual, expected = (out, refs[window]) if read else (dst[window], src[window])
        value = actual.sum(dtype=torch.float64).item()
        ok = value == n * (4*(1+4*window+15.5)+6) and (actual == expected).all().item()
        b.require(ok, f"{key} window {window} checksum")
        checks.setdefault(key, {})[window] = value

    arms = {k: (lambda k=k: kernels[window][k]()) for k in kernels[0]}
    samples = b.measure(arms, verify, prepare=prepare)
    result = dict(window_bytes=size, windows=4, order_including_warmups=order)
    for key, times in samples.items():
        b.record("dram", (size,), key, times, sum(checks[key].values()),
                 read=0 if key == "store_f4" else size,
                 write=0 if key == "stream_read_f4" else size)
        traffic = size * (2 if key == "copy_f4" else 1)
        result[key] = dict(gbs=traffic/(1000*statistics.median(times)),
                           timing_us=stats(times), checksums=checks[key])
    return result


def stream_sweep(b, single):
    import torch

    grid = 1 if single else 128
    sizes = (1, 2, 4) if single else (.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40,
                                      48, 50, 64, 72, 80, 96, 112, 128, 192, 256)
    pattern = lane_pattern(1)
    src = torch.empty((max(sizes)*MiB//16, 4), device="cuda", dtype=torch.float32)
    src.view(-1, 32, 4).copy_(pattern)
    output = torch.empty((grid*256, 4), device="cuda", dtype=torch.float32)
    rows = []
    for mb in sizes:
        size = int(mb*MiB)
        short = max(2, int((8 if single else 128)/mb))
        passes = [short, short + math.ceil((64 if single else 768)/mb)]
        arms, refs = {}, {}
        for key, p in zip(("short", "long"), passes):
            arms[key] = b.kernel("stream_read_f4", grid, 256, src, output, size//4096, p)
            refs[key] = pattern.repeat(grid*8, 1)*(p*size//(grid*4096))
        row = paired_rate(b, "stream_read_f4", arms, output, refs,
                          size*(passes[1]-passes[0]), "gbs",
                          "coherent" if single else "l2", (size,), passes)
        rows.append(dict(row, grid=grid, footprint_bytes=size, passes=passes))
    return rows


def shared_probe(b, grid):
    import torch

    output = torch.empty((grid*256, 4), device="cuda", dtype=torch.float32)
    rows = {}
    for name, width, stride in (("shared_f4", 4, 1), ("shared_f1", 1, 1),
                                ("shared_conflict", 1, 32)):
        loops = (128, 1024)
        refs, arms = {}, {}
        for key, p in zip(("short", "long"), loops):
            arms[key] = b.kernel(name, grid, 256, output, p, 1)
            ref = refs[key] = torch.empty_like(output).zero_()
            if width == 4:
                ref.copy_(lane_pattern(1)[0]*8*p)
            elif stride == 32:
                ref[:, 0] = 20*p
            else:
                ref.view(-1, 4, 4)[:, :, 0].copy_(lane_pattern(1)[0]*8*p)
        work = grid*256*width*4*8*(loops[1]-loops[0])
        row = paired_rate(b, name, arms, output, refs, work/1000, "tbs",
                          "shared", (grid, width, stride), loops)
        smem = b.report["ptxas"][name]["driver_smem_bytes"]
        b.require(smem == 32768, f"{name} shared allocation {smem}")
        rows[name] = dict(row, stride=stride, width=width, smem_bytes=smem,
                          max_active_ctas_per_sm=b.occupancy(name, 256))
    free, conflict = rows["shared_f1"]["tbs"], rows["shared_conflict"]["tbs"]
    return dict(grid=grid, submitted_ctas_per_sm=grid//b.cores, loops=loops, rows=rows,
                bank_conflict_slowdown=free/conflict if free and conflict else None)


def memory_suite(b, report):
    from selkie.hw_knowledge import detect_cache_knees

    report["dram"] = dram_probe(b)
    rows = report["cache_sweep"] = stream_sweep(b, False)
    points = [(r["footprint_bytes"], r["gbs"]) for r in rows]
    bands = [r["gbs_ci"] for r in rows]
    full, tail, hot, partial = detect_cache_knees(points, bands)
    report.update(full_hit_bytes=full, partial_hit_tail_bytes=tail, full_hit_gbs=hot,
                  partial_hit_tail_gbs=partial, cache_knee_point_only_bytes=detect_cache_knees(points)[0],
                  cache_knee_bytes=full)
    report["shared"] = [shared_probe(b, grid) for grid in (2*b.cores, 4*b.cores)]
    rows = report["coherent"] = stream_sweep(b, True)
    rates = [r["gbs"] for r in rows]
    report["bw_coh_1tg_gbs"] = statistics.median(rates) if all(rates) else None


def metadata(cu, ordinal):
    import torch

    prop = torch.cuda.get_device_properties(ordinal)
    device, version, ctx = I(), I(), P()
    cu.cuCtxGetCurrent(ct.byref(ctx))
    cu.cuCtxGetDevice(ct.byref(device))
    cu.cuDriverGetVersion(ct.byref(version))
    if not ctx or device.value != ordinal:
        raise RuntimeError("Torch CUDA context missing or on wrong device")
    fields = dict(warpSize=10, maxThreadsPerBlock=1, maxThreadsPerMP=39,
                  sharedMemPerBlock=8, sharedMemPerBlockOptin=97, sharedMemPerMP=81,
                  regsPerMP=82, l2CacheSize=38, asyncEngineCount=40, clockRate=13,
                  memClockRate=36, memoryBusWidth=37)
    attributes = {}
    for name, field in fields.items():
        val = I()
        cu.cuDeviceGetAttribute(ct.byref(val), field, device)
        attributes[name] = val.value
    bus = ct.create_string_buffer(32)
    cu.cuDeviceGetPCIBusId(bus, len(bus), device)
    partition = re.search(r"\bMIG\s+(\d+g\.\d+gb)\b", prop.name, re.IGNORECASE)
    return dict(torch_properties=str(prop), name=prop.name, sm=[prop.major, prop.minor],
                partition=partition[1].lower() if partition else "full",
                sm_count=prop.multi_processor_count, memory_bytes=prop.total_memory,
                pci_bus_id=bus.value.decode(), driver_version=version.value,
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                python=sys.version, attributes=attributes, os_build=platform.release(),
                uuid=str(getattr(prop, "uuid", "") or ""))


def clocks(report):
    names = ("clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "pstate")

    def query(device):
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", device,
             "--query-gpu=" + ",".join(names), "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT, timeout=5)
        return dict(zip(("sm_mhz", "memory_mhz", "power_w", "temp_c", "pstate"),
                        raw.strip().split(", "), strict=True))

    try:
        try:
            return query(report["device"]["pci_bus_id"])
        except (subprocess.CalledProcessError, ValueError):
            return query("0")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(error=str(exc))


def dvfs_suite(b, report):
    import torch

    results = report["dvfs"] = {"method": "load induced boost, no administrative clock changes"}
    loops = (512, 4096)
    # Warm the exact kernel first, then let clocks settle before each pair.
    out = torch.empty((8*b.cores*256, 4), device="cuda", dtype=torch.float32)
    run = b.kernel("alu_f32", 8*b.cores, 256, out, 1.0, loops[1])
    ref = torch.tensor([[i+j+(j+1)*loops[1] for j in range(4)] for i in range(32)],
                       device="cuda", dtype=torch.float32).repeat(8*b.cores*8, 1)
    a = torch.empty((4096, 4096), dtype=torch.float16, device="cuda").fill_(0.125)
    c = torch.empty_like(a)
    def contrast(label):
        us, _ = b.timed(run)
        err = (ref-out).abs().max().item()
        b.require(err <= 1e-5, f"{label} ALU checksum")
        row = dict(us=us, checksum=out.sum(dtype=torch.float64).item(), max_abs_err=err)
        out.fill_(float("nan"))
        return row

    def burn_step():
        c.fill_(float("nan"))
        us, _ = b.timed(lambda: torch.mm(a, a, out=c))
        b.require((c-64).abs().max().item() <= 1e-5, "GEMM burn checksum")
        return us

    for _ in range(2):
        contrast("warmup")
        burn_step()
    pairs = results["pairs"] = []
    for i in range(b.blocks):
        torch.cuda.synchronize()
        time.sleep(1.0)
        if i == 0:
            results["idle"] = clocks(report)
        cold = contrast("cold")
        elapsed = 0
        count = 0
        while elapsed < 300_000:
            elapsed += burn_step()
            count += 1
        if i == 0:
            results["boost"] = clocks(report)
        boosted = contrast("boosted")
        pairs.append(dict(cold=cold, boosted=boosted, burn_us=elapsed, burn_gemms=count,
                          burn_checksum=c.sum(dtype=torch.float64).item()))
    results["time_ratio"] = stats([p["cold"]["us"]/p["boosted"]["us"] for p in pairs])
    results["cold_over_boosted"] = results["time_ratio"]["median"]
    report["alu_f32"] = alu_probe(b, (2048, 16384))


def _identity(ordinal, arch, output):
    import torch

    # Ensure the current thread has a primary context before any driver calls.
    torch.empty(1, dtype=torch.uint8, device=f"cuda:{ordinal}")
    device = metadata(driver(), ordinal)
    if "sm" + _sm(device) != arch:
        raise RuntimeError("Torch CUDA architecture changed during discovery")
    return dict(device=device, nvcc_version=output)


def _load_kernels(b, compiler):
    # Compile optional instruction sets independently. A ptxas rejection for
    # one atom must not invalidate unrelated hardware measurements.
    required = {k: _TC_TYPES[k] for k in ("fp16_f32", "fp16_f16")}
    main = "\n".join((bandwidth_source(), control_source(), compute_source(required)))
    b.load(*compile_cuda(main, "main", b.report, compiler))
    for kind in ("s8_s32", "bf16_f32", "s4_s32"):
        source = s4_source() if kind == "s4_s32" else compute_source({kind: _TC_TYPES[kind]})
        try:
            b.load(*compile_cuda(source, kind, b.report, compiler))
        except _UnsupportedAtom as exc:
            b.unsupported[kind] = str(exc)
            b.report["compilation"][kind]["error"] = str(exc)


class CudaProbeDriver(NvccProbeDriver):
    """Prefer active discovery on an idle PyTorch CUDA device when available."""

    def __init__(self, mode: Literal["auto", "nvcc", "active"] = "auto"):
        if mode not in ("auto", "nvcc", "active"):
            raise ValueError(f"unknown CUDA probe mode {mode!r}")
        self.mode = mode
        self.compile_s = 0.0
        self.probe_elapsed_s = 0.0
        self.last_report = None

    def _use_active(self):
        if self.mode != "auto":
            return self.mode == "active"
        try:
            import torch
            return torch.cuda.is_available()
        except (ImportError, OSError, RuntimeError):
            return False

    def available(self) -> bool:
        if not self._use_active():
            return nvcc_probe.cuda_available()
        try:
            _toolchain(True)
            return True
        except (AttributeError, ImportError, OSError, RuntimeError):
            return False

    def _start(self):
        self.compile_s = self.probe_elapsed_s = 0.
        self.last_report = None
        return _toolchain(self._use_active())

    def device_key(self) -> DeviceKey:
        device, toolchain = self._start()
        if device is not None:
            _, arch, _, output = toolchain
            return _device_key(_identity(device, arch, output))
        return self._nvcc_device_key(*toolchain, _build, _call)

    def probe(self) -> tuple[TargetProfile, tuple[ProbeMeasurement, ...]]:
        device, toolchain = self._start()
        if device is not None:
            compiler, arch, _, output = toolchain
            return self._probe_active(device, compiler, arch, output)
        key = self._nvcc_device_key(*toolchain, _build, _call)
        return self._probe_nvcc(key, _plan_cuda_probe, _call, _measurements,
                                _profile_from_cuda_measurements)

    def _probe_active(self, device, compiler, arch, output):
        import torch

        start = time.monotonic()
        report = self.last_report = dict(
            verdict="✗", blocks=7, warmups=2, seed=2026, compilation={}, ptxas={},
            suite_seconds={}, errors={}, failures=[],
            protocol="CUDA events (us), alternating block order, checks outside timing")
        suite = "setup"
        try:
            report.update(_identity(device, arch, output))
            with ExitStack() as resources:
                resources.enter_context(torch.cuda.stream(torch.cuda.Stream()))
                resources.enter_context(torch.inference_mode())
                resources.enter_context(torch.autocast("cuda", enabled=False))
                resources.enter_context(torch.random.fork_rng(devices=[device]))
                torch.cuda.manual_seed(report["seed"])
                b = Bench(report["blocks"], report)
                _on_release(resources, b.close)
                _load_kernels(b, compiler)
                for suite, run in (("dvfs", dvfs_suite), ("memory", memory_suite),
                                   ("compute", compute_suite), ("control", control_suite)):
                    before = time.monotonic()
                    run(b, report)
                    report["suite_seconds"][suite] = time.monotonic() - before
                    if suite == "compute":
                        report["dvfs"]["mid_run"] = clocks(report)
                report["peak_torch_bytes"] = torch.cuda.max_memory_allocated()
            suite = "profile"
            report["verdict"] = "✓"
            return _profile(report), tuple(b.rows)
        except BaseException as exc:
            report["verdict"] = "✗"
            report["errors"][suite] = str(exc)
            raise
        finally:
            self.compile_s = sum(c.get("seconds", 0.0) for c in report["compilation"].values())
            self.probe_elapsed_s = report["elapsed_s"] = max(0., time.monotonic() - start - self.compile_s)
