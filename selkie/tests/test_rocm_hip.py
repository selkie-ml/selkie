"""CPU-only tests for the open HIP package, profiler and numerical contracts."""

import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from selkie.backends.rocm_hip import counter_capture as capture
from selkie.backends.rocm_hip import kernels
from selkie.backends.rocm_hip import real_model as real
from selkie.backends.rocm_hip import stage_open as stage
from selkie.counters import KernelCounterRecord, validate_counter_records
from selkie.lower.counter_guided import diagnose_rewrites
from selkie.target import SYNTHETIC_M5U_PROFILE


def test_source_and_tar_gate(tmp_path):
    denied = tuple(
        "".join(pair)
        for pair in (
            ("geo", "meter"),
            ("frontier", "_4way"),
            ("geo", "meter_frontier"),
            ("lex", "_slots"),
            ("meso", "_cues"),
            ("role", "_binder"),
            ("lbf", "_gate"),
            ("Lane", "Carrier"),
            ("fox", "_attn"),
            ("Mass", "Router"),
            ("Partition", "Merge"),
            ("Ngram", "PLE"),
            ("Brain", "-in-a-Box"),
            ("verify_brain_", "in_a_box"),
            ("wsd", "_remat"),
            ("/Users/", "smat"),
            ("/home/", "lod"),
        )
    )
    denied_tokens = ("l" + "cs",)
    assert set(denied) == set(stage.DENIED)
    assert set(denied_tokens) == set(stage.DENIED_TOKENS)
    paths = [
        Path(__file__),
        stage.ROOT / "tables" / stage.TABLE,
        *(
            p
            for p in (stage.ROOT / stage.BACKEND).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        ),
    ]
    for path in paths:
        text = path.name + "\n" + path.read_text()
        assert not stage._has_denied(text), path.name
    audit, payload = stage.build()
    assert audit["hits"] == 0
    assert "selkie/lower/gqa_flash_decode.py" in audit["files"]
    assert all(word.lower().encode() not in payload.lower() for word in stage.DENIED)
    assert not stage._has_denied(payload.decode(errors="ignore"))
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        assert set(archive.getnames()) == stage.ALLOW == set(audit["files"])
        assert all(m.isfile() and m.mode == 0o600 for m in archive)
        assert all(name.endswith((".py", ".hip", ".cpp", "/" + stage.TABLE)) for name in stage.ALLOW)
        archive.extractall(tmp_path, filter="data")

    # Import in a fresh interpreter with no access to the checkout via PYTHONPATH.
    probe = """
import json
from selkie.lower import gqa_flash_decode
from selkie.models import llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b, qwen4_mtp
from selkie.backends.rocm_hip import live_cert, numcheck, counter_capture, real_model
assert len(real_model.MODELS) == 3 and "torch" not in __import__("sys").modules
assert numcheck.registry().list_cases()
assert counter_capture.parse_rocprof_json({"kernel_name":"test","gpu_us":1})[0].vendor == "amd"
def describe(spec):
    return [[op.op.value for op in spec.ops], [repr(b) for b in spec.commit_bindings]]
print(json.dumps([describe(f()) for f in (llama3_8b,qwen3_30b_a3b,qwen4_35b_a3b,qwen4_mtp)]))
"""
    from selkie.models.llama import llama3_8b
    from selkie.models.qwen3 import qwen3_30b_a3b
    from selkie.models.qwen4 import qwen4_35b_a3b, qwen4_mtp

    result = subprocess.check_output(
        [sys.executable, "-E", "-B", "-c", probe], cwd=tmp_path,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    factories = (llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b, qwen4_mtp)
    for factory, (ops, bindings) in zip(factories, json.loads(result), strict=True):
        spec = factory()
        assert ops == [o.op.value.replace(stage.LOOKUP, "TokenLookup") for o in spec.ops]
        assert bindings == [repr(b) for b in spec.commit_bindings]


def test_default_deny_and_script(monkeypatch):
    files = stage.manifest()
    for path in ("selkie/surprise.py", "selkie/models/other.py", "../foo", "selkie/notes.md"):
        with pytest.raises(ValueError, match="entry"):
            stage.gate({**files, path: b""})
    for word in (*stage.DENIED, *stage.DENIED_TOKENS):
        with pytest.raises(ValueError, match="excluded"):
            stage.gate({**files, "selkie/__init__.py": ("# " + word.swapcase()).encode()})
    for allowed in ("inkling", "dspark", "InkLing", "DsPaRk", "calcs"):
        assert stage.gate({**files, "selkie/__init__.py": f"# {allowed}".encode()})["hits"] == 0
    monkeypatch.setattr(stage, "reserved_identifier", lambda data: b"reservedprobe" in data.lower())
    with pytest.raises(ValueError, match="excluded"):
        stage.gate({**files, "selkie/__init__.py": b"# ReservedProbe"})
    with pytest.raises(ValueError):
        stage.script("../bad", "all")
    body = stage.script("dry", "numcheck", 1, True, True)
    subprocess.run(["bash", "-n"], input=body, text=True, check=True)
    assert "df -T /dev/shm" in body and "tmpfs" in body
    assert "trap 'rm -rf \"$STAGE_DIR\"' EXIT" in body
    assert "STAGE_DIR=/dev/shm/selkie_rocm_dry" in body
    assert body.index("mkdir -p -m 0700") < body.index("/rocm-venv/bin/python3 -B")
    assert "--mode numcheck --variant 1 --abba --write-table receipts/" in body


def test_clean_check(monkeypatch):
    def reply(cmd):
        assert "amd-smi process --json" in cmd[-1] and "selkie_rocm_*" in cmd[-1]
        return json.dumps([{"gpu": 0, "process_list": processes}])

    processes = []
    monkeypatch.setattr(subprocess, "check_output", reply)
    stage.verify_clean("mock")
    processes.append({"pid": 100})
    with pytest.raises(RuntimeError):
        stage.verify_clean("mock")


def test_transport_preserves_failed_receipts(monkeypatch, tmp_path):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for name, body in (("kernels.json", b'{"ok":false}'), ("raw/counters.csv", b"partial")):
            item = tarfile.TarInfo(name)
            item.size = len(body)
            archive.addfile(item, io.BytesIO(body))

    class Remote:
        stdout = io.BytesIO(b"READY\n")
        returncode = 3

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def communicate(self, input):
            with tarfile.open(fileobj=io.BytesIO(input)) as archive:
                assert set(archive.getnames()) == stage.ALLOW
            return data.getvalue(), None

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: Remote())
    with pytest.raises(SystemExit) as exc:
        stage.main(["--host", "mock", "--mode", "kernels", "--out-dir", str(tmp_path)])
    assert exc.value.code == 3
    assert json.loads((tmp_path / "kernels.json").read_text()) == {"ok": False}
    assert (tmp_path / "raw/counters.csv").read_bytes() == b"partial"
    assert json.loads((tmp_path / "kernels_stage.json").read_text())["ssh_rc"] == 3


@pytest.mark.parametrize("name", ("../outside.csv", "/outside.json", "executable.so"))
def test_receipts_cannot_escape(tmp_path, name):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        archive.addfile(tarfile.TarInfo(name))
    with pytest.raises(ValueError):
        stage._receive(data.getvalue(), tmp_path.resolve())


def test_hardware_profile_matches_receipt():
    data = json.loads((stage.ROOT / "tables" / stage.TABLE).read_text())
    baseline = json.loads((stage.ROOT / "tables/nvidia_sm103_mig1g.json").read_text())
    assert data["version"] == baseline["version"] and data["arch"] == "gfx942"
    assert data["warp_size"] == 64 and data["mma_shapes"]
    profile = data["profiles"]["mi300x_gfx942"]
    assert profile["cores"] == 304 and profile["ram_gib"] >= 180
    status = profile["status"]
    assert data["calibration"]["status"] == status
    assert {
        "dram_read_gbs",
        "dram_write_gbs",
        "dram_rw_gbs",
        "l2_gbs",
        "issue_us",
        "matrix_tops",
        "graph_us",
    } <= profile.keys()
    keys = [k for k in profile if k.endswith(("_gbs", "_us"))]
    if status == "pending_live_calibration":
        assert all(profile[k] is None for k in (*keys, "alu_f32_tops"))
        assert all(value is None for value in profile["matrix_tops"].values())
        return
    receipt = data["calibration"]["measurements"]
    assert receipt["ok"] and receipt["xor_errors"] == 0
    assert receipt["device"]["gcnArchName"].split(":")[0] == data["arch"]
    measured = data["calibration"]["measurements_comp_bench"]
    assert profile["matrix_tops_8192"] == measured["matrix_tops_8192"]
    assert profile["graph_replay_us_per_k"] == measured["graph_replay_us_per_k"] == 1.818499993532896
    assert profile["dram_read_gbs"] == real.HBM_GBS
    assert measured["dram_4gib"]["dram_read_gbs"] == 3963.6861222308244
    for key in keys:
        source = measured if key in measured else receipt
        assert profile[key] == source[key] and np.isfinite(profile[key]) and profile[key] > 0
    rates = receipt["reference"]
    assert status == ("calibrated" if all(r["status"] == "ok" for r in rates.values()) else "partial")
    assert profile["alu_f32_tops"] == rates["float32"].get("tops")
    for tag, dtype in (
        ("s8", "int8"),
        ("bf16", "bfloat16"),
        ("fp16", "float16"),
        ("fp8_e4m3", "float8_e4m3fnuz"),
        ("fp8_e5m2", "float8_e5m2fnuz"),
    ):
        key = tag + "_" + "x".join(map(str, data["mma_shapes"][tag]))
        assert profile["matrix_tops"][key] == rates[dtype].get("tops")
        if rates[dtype]["status"] == "ok":
            assert np.isfinite(rates[dtype]["tops"]) and rates[dtype]["tops"] > 0


CSV = """Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value,Start_Timestamp,End_Timestamp
1,matrix,SQ_WAVES,40,1000,3000
1,matrix,SQ_INSTS_MFMA,80,1000,3000
1,matrix,SQ_BUSY_CU_CYCLES,200,1000,3000
1,matrix,SQ_INSTS_LDS,80,1000,3000
1,matrix,SQ_LDS_BANK_CONFLICT,16,1000,3000
1,matrix,TCC_HIT_sum,75,1000,3000
1,matrix,TCC_MISS_sum,25,1000,3000
1,matrix,FETCH_SIZE,4,1000,3000
1,matrix,WRITE_SIZE,1,1000,3000
2,matrix,SQ_WAVES_EQ_64,0,3100,3500
"""


def test_csv_dispatch_and_rewrites():
    records = capture.parse_rocprof_csv(CSV)
    assert isinstance(records, tuple)
    full, sparse = records
    assert full.gpu_us == 2 and full.granularity == "dispatch" and full.vendor == "amd"
    assert full.bytes_accessed == 5120 and full.dram_read_gbs == pytest.approx(2.048)
    assert full.dram_write_gbs == pytest.approx(0.512)
    assert full.tensor_unit_pct == 40 and full.cache_hit_pct == 75
    assert full.smem_bank_conflict_pct == 20 and dict(full.extra_vendor_metrics)["SQ_WAVES"] == 40
    assert KernelCounterRecord.from_dict(json.loads(json.dumps(full.to_dict()))) == full
    assert sparse.cache_hit_pct is sparse.dram_read_gbs is sparse.tensor_unit_pct is None
    assert sparse.smem_bank_conflict_pct is sparse.bytes_accessed is None
    assert dict(sparse.extra_vendor_metrics)["SQ_WAVES_EQ_64"] == 0
    accepted, rejected = validate_counter_records(records, SYNTHETIC_M5U_PROFILE)
    assert len(accepted) == 2 and not rejected
    proposals = capture.diagnose_rocm_counters(records, SYNTHETIC_M5U_PROFILE)
    assert proposals and proposals == diagnose_rewrites(records, SYNTHETIC_M5U_PROFILE)


def test_json_dispatch_formats():
    raw = {
        "SQ_INSTS_VALU_MFMA_F16": 10,
        "SQ_INSTS_VALU_MFMA_F32": 5,
        "GRBM_COUNT": 60,
        "TCC_EA0_RDREQ": 32,
        "TCC_EA0_WRREQ": 1,
        "SQ_LDS_ADDR_CONFLICT": 2,
        "SQ_INSTS_LDS": 40,
        "TA_BUSY_avr": 33,
        "TCC_HIT": 0,
        "TCC_MISS": 10,
    }
    row = {
        "kernel_name": "test",
        "duration_ns": 1000,
        "counters": raw,
        "grid_size": 1024,
        "workgroup_size": 64,
    }
    (rec,) = capture.parse_rocprof_json(json.dumps([row]))
    assert rec.bytes_accessed == 2112 and rec.cache_hit_pct == 0
    assert rec.grid == (16, 1, 1) and rec.threads == (64, 1, 1)
    assert rec.smem_bank_conflict_pct == 5 and rec.tensor_unit_pct == 25
    assert dict(rec.extra_vendor_metrics) == raw
    (resources,) = capture.parse_rocprof_json(
        dict(row, arch_vgpr_count=96, accum_vgpr_count=64, private_segment_size=0)
    )
    assert resources.registers_per_thread == 96
    assert dict(resources.extra_vendor_metrics)["ACCUM_VGPR_COUNT"] == 64
    assert dict(resources.extra_vendor_metrics)["PRIVATE_SEGMENT_SIZE"] == 0
    info = {
        "dispatch_id": 3,
        "kernel_id": 7,
        "grid_size": {"x": 1024, "y": 1, "z": 1},
        "workgroup_size": {"x": 64, "y": 1, "z": 1},
    }
    sdk = {
        "counters": [{"id": {"handle": i}, "name": key} for i, key in enumerate(raw)],
        "kernel_symbols": [{"kernel_id": 7, "kernel_name": "test"}],
        "callback_records": {
            "counter_collection": [
                {
                    "dispatch_data": {"dispatch_info": info},
                    "records": [
                        {"counter_id": {"handle": i}, "value": v} for i, v in enumerate(raw.values())
                    ],
                }
            ]
        },
        "buffer_records": {
            "kernel_dispatch": [
                {
                    "dispatch_info": info,
                    "start_timestamp": 2000,
                    "end_timestamp": 3000,
                }
            ]
        },
    }
    assert capture.parse_rocprof_json({"rocprofiler-sdk-tool": [sdk]}) == (rec,)
    for bad in (float("nan"), -1, True):
        with pytest.raises(ValueError):
            capture.parse_rocprof_json(dict(row, counters={"SQ_WAVES": bad}))
    with pytest.raises(ValueError):
        capture.parse_rocprof_json(dict(row, duration_ns=0))


@pytest.mark.parametrize("variant", (1, 2))
def test_capture_uses_fresh_receipts(monkeypatch, tmp_path, variant):
    def run(cmd, *, check):
        assert cmd[:2] == ["/usr/bin/rocprofv3", "--pmc"] and check
        assert cmd[-10:] == [
            "--output-format",
            "csv",
            "--",
            "bench",
            "--kernel",
            "matrix",
            "--variant",
            str(variant),
            "--iters",
            "3",
        ]
        out = Path(cmd[cmd.index("--output-directory") + 1]) / "pass_1"
        out.mkdir()
        (out / "7_counter_collection.csv").write_text(CSV)

    monkeypatch.setattr(subprocess, "run", run)
    (tmp_path / "old_counter_collection.csv").write_text(CSV)
    rows = capture.run_rocprof_capture("bench", "matrix", tmp_path, variant=variant)
    assert len(rows) == 2 and all(r.capture_mode == "hot_isolated_invalid" for r in rows)


def test_fp8_fnuz():
    codes = np.arange(256, dtype=np.uint8)
    decoded = kernels.fp8_decode(codes)
    assert np.isnan(decoded[128]) and np.isfinite(decoded).sum() == 255
    np.testing.assert_allclose(decoded[[1, 8, 64, 127, 255]], [2**-10, 2**-7, 1, 240, -240], rtol=1e-5)
    np.testing.assert_array_equal(kernels.fp8_encode(decoded), codes)
    np.testing.assert_array_equal(
        kernels.fp8_encode([-0.0, 1.0625, 1.1875, np.inf, -999]), [0, 64, 66, 127, 255]
    )


@pytest.mark.parametrize("dtype", (np.float16, np.float32))
def test_q4_groups(dtype):
    row = np.concatenate([np.tile(np.arange(16), 4), np.full(64, -4)]).astype(np.float32)
    packed, scales, biases = kernels.pack_q4_g64(row, scale_dtype=dtype)
    assert packed.dtype == np.uint32 and packed[0] == 0x76543210
    assert scales.shape == biases.shape == (2,)
    np.testing.assert_allclose(kernels.unpack_q4_g64(packed, scales, biases), row, atol=1e-5)
    with pytest.raises(ValueError):
        kernels.pack_q4_g64(row[1:])


def test_delta_commit():
    state = np.array([[[2.0, 4.0]]])
    q = k = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
    v = np.array([[[5.0]], [[7.0]]])
    beta = gamma = np.full((2, 1), 0.5)
    for accepted, expected in enumerate(([2.0, 4.0], [3.0, 2.0], [1.5, 4.0])):
        result = kernels.delta_reference(state, q, k, v, beta, gamma, accepted)
        np.testing.assert_allclose(result["y"].ravel(), [3.0, 4.0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["u"].ravel(), [2.0, 3.0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["committed"].ravel(), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(state.ravel(), [2.0, 4.0], atol=1e-12, rtol=0)


def test_registry_cpu():
    from selkie.backends.rocm_hip.numcheck import registry
    from selkie.numcheck import NumcheckRegistry
    from selkie.numcheck.bank import ALL_LANES, make_two_pass_inputs

    reg = registry()
    assert isinstance(reg, NumcheckRegistry) and "rocm_hip" in reg.list_backends()
    assert set(kernels.OPS) <= set(reg.list_cases())
    for name in kernels.OPS:
        case = reg.get_case(name)
        inputs, masks = case.make_inputs(0, dict(case.default_shape), ALL_LANES)
        clean, poisoned = make_two_pass_inputs(inputs, masks)
        oracle = case.make_reference()
        result, replayed = oracle(clean), oracle(poisoned)
        assert all(np.isfinite(array).all() for array in result.values())
        for key, value in result.items():
            np.testing.assert_allclose(replayed[key], value, rtol=0, atol=1e-12)


@pytest.mark.parametrize("variant", (0, 1, 2))
def test_open_decode_lowering_without_device(variant):
    """Exercise descriptor lowering with virtual addresses. No kernel math is run."""
    from selkie.backends.rocm_hip.live_cert import Decode, workloads

    class Trace:
        cursor = 4096

        def alloc(self, size):
            assert size > 0
            self.cursor += size
            return self.cursor - size

        def upload(self, values):
            return self.alloc(values.nbytes)

        def fill(self, *args):
            pass

        def launch(self, op, *args):
            self.ops.append(op)

        serve_op = launch

    windows = []
    for _, spec, prefix in workloads():
        trace = Trace()
        trace.ops = []
        decode = Decode(trace, spec, prefix, variant)
        trace.ops.clear()
        decode.execute()
        assert "q4_g64_gemm" in trace.ops and "check_finite" in trace.ops
        if variant == 2:
            assert "argmax_advance" in trace.ops
        windows.append((spec.max_verify_m, prefix))
    assert sorted(windows) == [(1, 0)] * 4 + [(4, 0)] * 4 + [(4, 4096)]


@pytest.mark.parametrize("op,fragment", (("bf16_gemm", 4), ("fp8_gemm", 8), ("i8_gemm", 8)))
def test_wave64_operand_and_output_layout(op, fragment):
    """Reconstruct the dot products from lane registers with asymmetric inputs."""
    rng = np.random.default_rng(911)
    lane = np.arange(64)
    col, group = lane % 16, lane // 16
    a, b = rng.normal(size=(2, 16, 4 * fragment))
    if op == "i8_gemm":
        a, b = np.rint(a * 15).astype(np.int8), np.rint(b * 25).astype(np.int8)
    elif op == "bf16_gemm":
        a, b = kernels._bf16(a), kernels._bf16(b)
    else:
        a, b = kernels.fp8_encode(a), kernels.fp8_encode(b)

    def expand(raw):
        if op == "bf16_gemm":
            return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        if op == "fp8_gemm":
            return kernels.fp8_decode(raw).astype(np.float64)
        return raw.astype(np.int64)

    def registers(raw):
        # A and B both have 16 major rows of four 64-bit register fragments.
        bits = raw.view(np.uint64)[col, group]
        return expand(bits.view(raw.dtype).reshape(4, 16, fragment))

    lhs, rhs = registers(a), registers(b)
    rows = group[:, None] * 4 + np.arange(4)
    major = np.broadcast_to(col[:, None], rows.shape)
    out = np.full((16, 16), np.nan)
    out[rows, major] = (lhs[:, rows, :] * rhs[:, major, :]).sum(axis=(0, 3))
    np.testing.assert_allclose(out, expand(a) @ expand(b).T, atol=1e-12, rtol=0)


def test_capture_write_size_retry(monkeypatch, tmp_path):
    attempts = []

    def run(cmd, *, check):
        attempts.append(cmd)
        if "WRITE_SIZE" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        assert "TCC_EA0_WRREQ" in cmd and check
        out = Path(cmd[cmd.index("--output-directory") + 1])
        (out / "counter_collection.csv").write_text(
            "Kernel_Name,Duration_Ns,Counter_Name,Counter_Value\ngemm,1000,TCC_EA0_WRREQ,10\n"
        )

    monkeypatch.setattr(subprocess, "run", run)
    (row,) = capture.run_rocprof_capture("bench", "bf16_gemm", tmp_path, iters=1)
    assert len(attempts) == 2
    assert row.dram_write_gbs == pytest.approx(0.64)


def test_failed_mode_writes_json(monkeypatch, tmp_path):
    from selkie.backends.rocm_hip import live_cert

    def fail():
        raise RuntimeError("capture failed")

    monkeypatch.setattr(live_cert.hip, "soak", fail)
    assert live_cert.main(["--mode", "graph-soak", "--out-dir", str(tmp_path)]) == 4
    report = json.loads((tmp_path / "graph-soak.json").read_text())
    assert not report["ok"] and "capture failed" in report["error"]


def test_abba_timing_order():
    events = []

    class Clock:
        @staticmethod
        def sync():
            events.clear()

        @staticmethod
        def time_ms(callback, iters):
            callback()
            return 10.0

    def a(n=1):
        events.append(("a", n))

    def b(n=1):
        events.append(("b", n))

    samples = kernels.paired_abba(Clock(), a, b)
    assert samples.shape == (12, 4)
    assert events == [(name, 10) for name in "abba" * 12]
    np.testing.assert_allclose(samples, 1.0, atol=1e-12)


def test_asymmetric_delta_matches_numpy_journal():
    from selkie.numpy_ref import (
        ref_gated_deltanet_commit_journal,
        ref_gated_deltanet_verify_journal,
    )

    rng = np.random.default_rng(953)
    q, k = rng.normal(size=(2, 1, 4, 2, 8))
    state = rng.normal(size=(1, 4, 7, 8))
    v = rng.normal(size=(1, 4, 4, 7))
    a, b = rng.normal(size=(2, 1, 4, 4))
    log_a, bias = rng.normal(size=(2, 4))
    y, journal = ref_gated_deltanet_verify_journal(state, q, k, v, a, b, log_a, bias)
    expected = ref_gated_deltanet_commit_journal(state, journal, [(0, 1, 2)])

    def normalized(x):
        return x[0] / np.sqrt((x[0] ** 2).sum(-1, keepdims=True) + 1e-6)

    beta = 1 / (1 + np.exp(-b[0]))
    gamma = np.exp(-np.exp(log_a) * np.logaddexp(0.0, a[0] + bias))
    got = kernels.delta_reference(state[0], normalized(q) / np.sqrt(8), normalized(k), v[0], beta, gamma, 3)
    for key, target in (("y", y), ("u", journal["u"]), ("committed", expected)):
        np.testing.assert_allclose(got[key], target[0], atol=1e-12, rtol=0)


def test_partial_ceilings_are_saved(monkeypatch, tmp_path):
    from selkie.backends.rocm_hip import live_cert

    device = {"totalGlobalMem": 192 * 2**30, "multiProcessorCount": 304}
    monkeypatch.setattr(live_cert.hip, "calibrate", lambda: {"ok": True, "device": device, "graph_us": 7.5})
    rates = {
        name: {"status": "ok", "tops": 42.0}
        for name in ("float32", "float16", "bfloat16", "float8_e4m3fnuz", "int8")
    }
    rates["float8_e5m2fnuz"] = {"status": "error", "error": "unsupported"}
    monkeypatch.setattr(live_cert, "_cold_reference", lambda: rates)
    path = tmp_path / "calibration.json"
    assert live_cert.main(["--mode", "stage1", "--out-dir", str(tmp_path), "--write-table", str(path)]) == 0
    table = json.loads(path.read_text())
    profile = table["profiles"]["mi300x_gfx942"]
    assert profile["status"] == "partial" and profile["graph_us"] == 7.5
    assert profile["matrix_tops"]["fp8_e5m2_16x16x32"] is None
    assert table["calibration"]["measurements"]["reference"] == rates


@pytest.mark.parametrize("m,n", [(32, 32), (128, 64), (128, 128)])
def test_panel_fragments_and_bank_phases(m, n):
    """Eight 16-byte accesses per LDS phase should cover all 32 banks."""
    assert (m + n) * 8 * 16 <= 32768

    def slot(pair, fragment):
        return 16 * pair + 8 * (fragment % 2) + ((fragment // 2) ^ (pair % 8))

    def distinct_banks(addresses):
        assert len({4 * (addr % 8) + j for addr in addresses for j in range(4)}) == 32

    for rows in (m, n):
        panel = np.empty((rows * 8, 2), dtype=np.int32)
        for pair in range(rows // 2):
            row = pair // 16 * 32 + pair % 16
            for half in (0, 1):
                addresses = [slot(pair, 2 * j + half) for j in range(8)]
                distinct_banks(addresses)
                for j, addr in enumerate(addresses):
                    panel[addr] = [16 * r + 2 * j + half for r in (row, row + 16)]
        for base in range(0, rows, 32):
            for step in range(0, 16, 4):
                addresses = []
                for lane in range(64):
                    row, frag = base + lane % 16, step + lane // 16
                    addr = 8 * base + slot(lane % 16, frag)
                    assert tuple(panel[addr]) == (row * 16 + frag, (row + 16) * 16 + frag)
                    addresses.append(addr)
                for start in (0, 32):
                    for i, j in ((0, 20), (4, 16), (8, 28), (12, 24)):
                        distinct_banks([addresses[start + off + k] for off in (i, j) for k in range(4)])


def test_abba_suite_sizes_and_dispatch(monkeypatch):
    from contextlib import nullcontext

    from selkie.backends.rocm_hip import graph_runner

    planned = []

    def record(driver, name, rows, variants):
        planned.append((name, rows, variants))
        return {"verdict": "✓"}

    monkeypatch.setattr(
        graph_runner, "LiveHipGraphDriver", lambda: nullcontext(type("Driver", (), {"leaked_bytes": 0}))
    )
    monkeypatch.setattr(kernels, "_benchmark_case", record)
    receipt = kernels.benchmark(variant=1, abba=True)
    assert receipt["blocks"] == 12 and receipt["ok"]
    assert len(planned) == 18 and all(pair == (0, 1) for _, _, pair in planned)
    for op in kernels.OPS:
        rows = [r for name, r, _ in planned if name == op]
        if op in kernels.GEMMS:
            assert rows == [512, 2048, 4096]
            a, _ = kernels.fixture(op, 1, large=True, rows=512)
            assert kernels._layout(op, a)[0][0].dims[:3] == (512, 512, 512)
        else:
            assert rows == ([1, 4] if op == kernels.Q4 else [4])
    planned.clear()
    kernels.benchmark(abba_pair=(1, 2))
    assert len(planned) == 18 and all(pair == (1, 2) for _, _, pair in planned)


def test_large_serve_residency_guard(monkeypatch):
    from selkie.backends.rocm_hip import live_cert

    scopes = []

    def resident(name, spec, prefix, variants, ceiling):
        scopes.append(variants)
        return {"ok": True, "ms_per_round": 10 / variants[0]}

    monkeypatch.setattr(live_cert, "_serve_resident", resident)
    for m in (1, 4):
        scopes.clear()
        data = live_cert._serve_one(f"qwen4_35b_a3b_m{m}", None, 0, (1, 2), 1)
        assert scopes == [(1,), (2,)]
        assert data["ok"] and data["paired_mode"] == "sequential_vram_guard"
        assert data["ratio_a_over_b"] == 2 and "abba_ms" not in data
    scopes.clear()
    live_cert._serve_one("llama3_8b_m1", None, 0, (1, 2), 1)
    assert scopes == [(1, 2)]


def test_paired_cascade_storage():
    calls = []

    class Driver:
        def alloc(self, size):
            return object()

        def write(self, *args):
            pass

        def fill(self, *args):
            pass

        def launch(self, op, ptrs, dims, floats, variant):
            calls.append((op, ptrs, dims, variant))

    inputs = {
        key: np.broadcast_to(np.float32(0), shape)
        for key, shape in (("q", (7, 32, 128)), ("k", (4103, 8, 128)), ("v", (4103, 8, 128)))
    }
    case = kernels.Prepared(Driver(), kernels.ATTN, inputs)
    for arm in (0, 1):
        case.launch(arm)
    assert [dims[-1] for _, _, dims, _ in calls] == [16, 16, 76, 76]
    assert all(ptrs == calls[0][1] for _, ptrs, _, _ in calls)
    assert case.sizes["tmp"] == 4 * 32 * 76 * 130 * 4
    calls.clear()
    case = kernels.Prepared(Driver(), kernels.ATTN, inputs, variants=(1, 2))
    for arm in (1, 2):
        case.launch(arm)
    assert [dims[-1] for _, _, dims, _ in calls] == [76, 76, 76, 76]
    assert all(ptrs == calls[0][1] for _, ptrs, _, _ in calls)
    assert case.sizes["tmp"] == 4 * 32 * 76 * 130 * 4
    assert 4 * 8 * 76 == 304 * 8


def test_expert_route_multiplicity():
    """Validate the reference on groups of 1, 2, 3 and 4 matching route slots."""
    a, _ = kernels.fixture(kernels.MOE, 5, rows=5)
    a["ids"][:] = [[0, 1], [0, 2], [0, 1], [0, 3], [1, 2]]
    ref = kernels.reference(kernels.MOE, a)
    for i in range(5):
        single = {
            **a,
            "x": np.vstack((a["x"][i : i + 1], a["x"][-3:])),
            "ids": a["ids"][i : i + 1],
            "probs": a["probs"][i : i + 1],
        }
        row = kernels.reference(kernels.MOE, single)
        for key, values in ref.items():
            np.testing.assert_allclose(values[i], row[key][0], rtol=1e-12, atol=1e-12)


def test_v2_cli_and_legacy_pair(tmp_path, monkeypatch):
    from selkie.backends.rocm_hip import live_cert

    assert kernels.benchmark_variants(2, True) == (0, 1)
    assert kernels.benchmark_variants(0, abba_pair="1,2") == (1, 2)
    assert "--abba-pair 1,2" in stage.script("dry", "serve", abba_pair=(1, 2))
    body = stage.script("dry", "real-models", 2, models="Qwen3-8B", codecs="bf16")
    assert "--variant 2 --models Qwen3-8B --codecs bf16" in body
    for bad in (
        {"models": "x"},
        {"codecs": "bf16,"},
        {"abba_pair": "2,2"},
        {"abba_pair": "1,2;pwd"},
        {"models": "../Qwen3-8B"},
        {"variant": 3},
    ):
        with pytest.raises(ValueError):
            stage.script("dry", "real-models", **bad)
    calls = []

    def run(models, codecs, variant):
        calls.append((models, codecs, variant))
        return {"ok": True}

    monkeypatch.setattr(real, "run_real_models", run)
    args = ["--variant", "2", "--mode", "real-models", "--out-dir", str(tmp_path)]
    assert live_cert.main(args) == 0
    assert calls == [(tuple(real.MODELS), real.CODECS, 2)]


def _shard(path, name, data):
    header = json.dumps(
        {
            name: {"shape": data.shape, "dtype": "BF16", "data_offsets": [0, data.nbytes]},
            "__metadata__": {"format": "pt"},
        }
    ).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + data.tobytes())


def test_mapped_checkpoint(tmp_path):
    a = np.array([[0, -1], [1.5, 20]], np.float32)
    first = tmp_path / "a.safetensors"
    _shard(first, "a", kernels._bf16(a))
    with real.SafetensorsShardReader(tmp_path) as reader:
        buf = reader._files[first.name]
        view = reader.get_tensor_view("a")
        assert not view.flags.writeable and np.shares_memory(view, reader.get_tensor_view("a"))
        np.testing.assert_allclose(real.bf16_to_fp32(view), a, atol=1e-5)
        del view
    assert buf.closed
    second = tmp_path / "b.safetensors"
    _shard(second, "b", kernels._bf16(a.T))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": first.name, "b": second.name}}))
    with real.SafetensorsShardReader(tmp_path) as reader:
        np.testing.assert_allclose(real.bf16_to_fp32(reader.get_tensor_view("b")), a.T, atol=1e-5)
    index.write_text(json.dumps({"weight_map": {"a": "../a.safetensors"}}))
    with pytest.raises(ValueError, match="path"):
        real.SafetensorsShardReader(tmp_path)
    first.write_bytes(first.read_bytes()[:-1])
    with pytest.raises(ValueError, match="payload"):
        real.SafetensorsShardReader(first)
    second.write_bytes((1000).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="header"):
        real.SafetensorsShardReader(second)


@pytest.mark.parametrize("n", [128, 256])
def test_pingpong_wave_mapping(n):
    def slot(pair, frag):
        p = pair % 4
        return pair // 8 * 64 + ((p * 16 + frag % 2 * 8 + (frag // 2 ^ p)) ^ (pair & 4))

    assert 2 * (128 + n) * 4 * 16 <= 65536
    panel = np.full((2, n * 4, 2), -1)
    for step in range(3):
        tile = panel[step & 1]
        for tid in range(2 * n):
            pair = tid // 32 * 8 + (tid & 4) + ((tid // 8) & 3)
            row = pair // 16 * 32 + pair % 16
            for half in range(2):
                frag = tid % 4 * 2 + half
                tile[slot(pair, frag)] = [step * 8192 + r * 8 + frag for r in (row, row + 16)]
        for row in range(0, n, 32):
            for lane in range(64):
                for offset in (0, 4):
                    frag = offset + lane // 16
                    addr = row * 4 + slot(lane % 16, frag)
                    first = step * 8192 + (row + lane % 16) * 8 + frag
                    assert tuple(tile[addr]) == (first, first + 128)
    counts = np.zeros((128, n), np.int32)
    for wave in range(n // 32):
        y, x = divmod(wave, n // 64)
        for lane in range(64):
            for i in range(4):
                r = y * 64 + i * 16 + lane // 16 * 4
                counts[r : r + 4, x * 64 + lane % 16 : (x + 1) * 64 : 16] += 1
    assert (counts == 1).all()
    for ny in (1, 3, 8, 16, 32):
        for nx in (1, 4, 17, 32):
            indices = np.arange(ny * nx)
            if ny % 8 == 0:
                local = indices // 8 + (indices % 8) * (ny // 8) * nx
                indices = (local // 8 // nx * 8 + local % 8) * nx + (local // 8) % nx
            np.testing.assert_array_equal(np.sort(indices), np.arange(ny * nx))


@pytest.mark.parametrize("m,k", [(1, 192), (4, 192), (5, 192), (8, 768), (1, 4096), (2, 14336)])
def test_vector_lane_dots(m, k):
    rng = np.random.default_rng(5)
    x = real.bf16_to_fp32(kernels._bf16(rng.normal(size=(m, k))))
    w = real.bf16_to_fp32(kernels._bf16(rng.normal(size=(37, k)) / np.sqrt(k)))
    # One wave per weight row. Each block in Y covers up to four tokens.
    lanes = np.zeros((64, m, 37), np.float32)
    for j in range(k // 8):
        sl = slice(j * 8, j * 8 + 8)
        for first in range(0, m, 4):
            tile = slice(first, first + 4)
            lanes[j % 64, tile] += x[tile, sl] @ w[:, sl].T
    np.testing.assert_allclose(lanes.sum(0), x.astype(float) @ w.astype(float).T, atol=1e-4, rtol=1e-4)

    packed, s, z = kernels.pack_q4_g64(w, scale_dtype=np.float16)
    meta = np.stack((s, z), -1).view(np.uint32).reshape(37, -1)
    lanes.fill(0)
    for j in range(k // 32):
        group = x[:, 32 * j : 32 * (j + 1)]
        words = packed[:, 4 * j : 4 * (j + 1)]
        q = ((words[:, :, None] >> (np.arange(8, dtype=np.uint32) * 4)) & 15).reshape(37, 32)
        scale, bias = meta[:, j // 2].copy().view(np.float16).reshape(-1, 2).astype(np.float32).T
        lanes[j % 64] += (group @ q.astype(np.float32).T) * scale + group.sum(1, keepdims=True) * bias
    expected = x.astype(float) @ kernels.unpack_q4_g64(packed, s, z).astype(float).T
    np.testing.assert_allclose(lanes.sum(0), expected, atol=1e-4, rtol=1e-4)


def test_q4_half_parameter_rounding():
    # Compare the affine packing contract with a double-precision oracle.
    values = np.stack([
        np.full(64, -1.25),
        np.tile([-2**-30, 2**-30], 32),
        np.tile([-65280, 65280], 32),
        np.r_[0, np.arange(62) % 15 + 0.5, 15],
        np.linspace(-0.51, 0.17, 64),
    ])
    x = real.bf16_to_fp32(kernels._bf16(values)).astype(np.float64)
    low, high = x.min(1), x.max(1)
    scale = ((high - low) / 15).astype(np.float16).astype(float)
    scale[(high > low) & (scale == 0)] = 2**-24
    bias = low.astype(np.float16).astype(float)
    codes = np.rint((x - bias[:, None]) / np.where(scale > 0, scale, 1)[:, None]).clip(0, 15)
    packed, s, z = kernels.pack_q4_g64(x, scale_dtype=np.float16)
    unpacked = ((packed[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).reshape(x.shape)
    np.testing.assert_array_equal(unpacked, codes)
    np.testing.assert_array_equal(s[:, 0], scale)
    np.testing.assert_array_equal(z[:, 0], bias)


def test_batched_half_split_cache():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 3, 4, 128))
    w = rng.normal(size=128)
    normed = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w
    cache = np.full((2, 11, 4, 128), np.nan)
    for row, value in enumerate(x.reshape(-1, 4, 128)):
        pos = 7 + row % 3
        a, b = np.split(value, 2, axis=-1)
        scale = 1 / np.sqrt((a * a + b * b).sum(-1, keepdims=True) / 128 + 1e-6)
        angle = pos * 1e6 ** (-np.arange(64) / 64)
        rotated = (a * w[:64] + 1j * b * w[64:]) * scale * np.exp(1j * angle)
        cache.reshape(-1, 4, 128)[row // 3 * 11 + pos] = np.concatenate((rotated.real, rotated.imag), -1)
    theta = np.arange(7, 10)[:, None, None] * 1e6 ** (-2 * np.tile(np.arange(64), 2) / 128)
    half = np.concatenate((-normed[..., 64:], normed[..., :64]), -1)
    np.testing.assert_allclose(cache[:, 7:10], normed * np.cos(theta) + half * np.sin(theta), atol=1e-12)
    assert np.isnan(cache[:, :7]).all() and np.isnan(cache[:, 10:]).all()


def test_v2_numcheck_shapes_and_interleaving():
    from selkie.backends.rocm_hip.numcheck import registry
    from selkie.numcheck.bank import ALL_LANES

    reg = registry(2)
    assert len(reg.cases) == 11
    case = reg.get_case(kernels.Q4)
    a, _ = case.make_inputs(0, dict(case.default_shape), ALL_LANES)
    expected = case.make_reference()(a)
    assert {k: v.shape for k, v in expected.items()} == {"y": (5, 37), "y_m1": (1, 37), "y_m4": (4, 37)}

    class Driver:
        def alloc(self, size):
            return object()

        def write(self, ptr, values):
            buffers[ptr] = values

        def fill(self, *args):
            pass

        def launch(self, name, ptrs, dims, floats, variant):
            assert name == kernels.Q4 and dims[1:] == (37, 192, variant)
            if variant == 2:
                assert not ptrs[3]
                np.testing.assert_array_equal(buffers[ptrs[2]], np.stack([a["w_s"], a["w_z"]], -1))
            else:
                assert ptrs[3]
            calls.append((variant, dims[0]))

    buffers, calls = {}, []
    prepared = kernels.Prepared(Driver(), kernels.Q4, a, variants=(1, 2), q4_rows=(1, 4))
    prepared.launch(1)
    prepared.launch(2)
    assert calls == [(v, m) for v in (1, 2) for m in (5, 1, 4)]


def test_reference_metrics():
    for name, ref in real.REFERENCES.items():
        assert len(ref["generated_ids"]) == 16
        for i in real.CHECKS:
            assert ref["top5"][str(i)][0][0] == ref["generated_ids"][i]
        assert max(ref["prompt_ids"]) < real.MODELS[name].vocab
    x = np.arange(7, 0, -1, dtype=np.float32)
    logp = x - np.log(np.exp(x).sum())
    top = [(i, float(logp[i])) for i in range(5)]
    record = {"generated_ids": [0] * 16, "top5": {str(i): top for i in real.CHECKS}}
    logits = {i: x for i in real.CHECKS}
    diff = real.parity_metrics(record, logits, record)
    assert diff["first_mismatch_pos"] is None and diff["top5_logprob_max_abs_diff"] < 1e-5
    other = {
        "generated_ids": [0, 1] + [0] * 14,
        "top5": {**record["top5"], "1": [(1, 0), *top[2:], (6, -7)]},
    }
    diff = real.parity_metrics(other, logits, record)
    assert diff["first_mismatch_pos"] == 1 and diff["exact_token_match_rate"] == 15 / 16
    assert diff["top5_overlap"] == pytest.approx(0.95) and diff["top1_match_rate"] == 0.75
    vs = real.compare_codecs(other, logits, record, {i: 3 * x - 1 for i in logits})
    assert vs["q4_vs_bf16_logit_corr"] == pytest.approx(1) and vs["q4_vs_bf16_top1_match"] == 0.75
    shifted = real.compare_codecs(other, {**logits, 1: -x, 2: -x, 4: -x}, record, logits)
    assert shifted["q4_vs_bf16_logit_corr_by_position"]["4"] == pytest.approx(-1)
    assert shifted["q4_vs_bf16_shared_prefix_logit_corr"] == pytest.approx(0)
    assert shifted["q4_vs_bf16_logit_corr"] == pytest.approx(-0.5)


@pytest.mark.parametrize("experts", [0, 4])
@pytest.mark.parametrize("codec,head_bf16", [("bf16", False), ("q4_g64", False), ("q4_g64", True)])
def test_real_graph_lifetime_and_traffic(experts, codec, head_bf16, monkeypatch):
    """Exercise the real loader, lowering, replay and cleanup with virtual device spans."""
    monkeypatch.delenv("GFX942_Q4_M4_MFMA", raising=False)
    monkeypatch.delenv("GFX942_ATTN_M4_SPLITS", raising=False)
    c = real.Shape("small", 1, 128, 64, 1, 256, experts=experts, top=2 if experts else 0, heads=4)
    calls, replays = [], []

    class Reader:
        def get_tensor_view(self, key):
            name = key.split(".")[-2]
            shape = {
                "embed_tokens": (256, 128),
                "lm_head": (256, 128),
                "q_proj": (512, 128),
                "o_proj": (128, 512),
                "k_proj": (128, 128),
                "v_proj": (128, 128),
                "gate": (experts, 128),
                "gate_proj": (64, 128),
                "up_proj": (64, 128),
                "down_proj": (128, 64),
            }.get(name, (128,))
            return np.zeros(shape, np.uint16)

    class Driver:
        cursor = 256
        stream = 1
        captures = 0
        live = False

        def __init__(self):
            self.spans, self.values = {}, {}

        @property
        def leaked_bytes(self):
            return sum(self.spans.values())

        def alloc(self, size):
            assert not self.live
            ptr = self.cursor
            self.cursor += (size + 255) // 256 * 256
            self.spans[ptr] = size
            return ptr

        def write(self, ptr, data):
            assert data.nbytes <= self.spans[ptr]
            self.values[ptr] = int(data[0]) if data.shape == (1,) else None

        def call(self, name, dest, src, size, kind, stream):
            assert name == "hipMemcpyAsync" and kind == 1
            assert any(base <= dest and dest + size <= base + n for base, n in self.spans.items())

        def sync(self):
            assert not self.live

        def fill(self, ptr, size):
            assert size == self.spans[ptr]
            self.values[ptr] = 0

        def verify_zero_u64(self, ptr, size):
            assert not self.live and size == self.spans[ptr] and self.values[ptr] == 0
            return 0

        def free(self, ptr):
            del self.spans[ptr]

        def download(self, ptr, shape, dtype):
            if isinstance(shape, tuple):
                return np.broadcast_to(np.arange(shape[-1]) % 2, shape)
            return np.array([self.values[ptr]], dtype)

        def launch(self, op, p, d, f, variant):
            assert variant == 2
            calls.append((op, d))
            if op == "argmax_advance":
                self.pos = p[3]
                if not self.live:
                    self.values[self.pos] += 1
            if op in ("qk_norm_rope_kv_bf16", "qk_norm_rope_kv_table_bf16"):
                assert bool(p[7]) == self.live
                assert d[:2] == ([4, 1] if self.live else [4, 32])

        def time_ms(self, fn, iters):
            assert iters == 1
            fn()
            return 128.0

        def capture(self, fn):
            self.live = True
            self.captures += 1
            fn()

            class Graph:
                launches = 0

                def replay(graph, count=1):
                    self.values[self.pos] += count
                    graph.launches += count
                    replays.append(count)

                def close(graph):
                    self.live = False

            return Graph()

    driver, receipt = Driver(), {}
    with real._storage(driver, receipt) as (alloc, _):
        weights = real.Weights(driver, alloc, Reader(), c, codec, 2, receipt, lm_head_bf16=head_bf16)
        packed_head = codec == "q4_g64" and not head_bf16
        assert (weights.head.meta is not None) == packed_head
        assert driver.spans[weights.head.data] == c.d * c.vocab * (0.5 if packed_head else 2)
        for projection in ("q", "k", "v", "o", "gate", "up", "down"):
            assert (weights.layers[0][projection].meta is not None) == (codec == "q4_g64")
        resident = driver.leaked_bytes
        data, _ = real._episode(driver, weights, np.zeros((4, 32), np.int32), resident, 1000)
        assert data["tpot_ms"] == 2 and data["decode_tok_s"] == 2000 and data["speedup_vs_vllm"] == 2
        assert replays == [20, 64] and data["recaptures"] == data["leaked_bytes"] == 0
        assert data["nonfinite_count"] == data["verify_zero_u64"] == 0
        ops = [op for op, _ in calls]
        head_op = "q4_g64_gemv_bf16" if packed_head else "bf16_gemv_vec"
        head_dims = [4, c.vocab, c.d, 1, 0, 0]
        assert [op for op, dims in calls if dims == head_dims] == [head_op, head_op]
        assert ("bf16_matmul_bf16w" in ops) == (codec == "bf16")
        assert ("q4_g64_mfma_gemm" in ops) == (codec == "q4_g64")
        assert "dequantize_q4_g64_to_bf16" not in ops
        assert ("quantize_bf16_to_q4_g64" in ops) == (codec == "q4_g64")
        assert ("moe_bf16_decode" in ops or "moe_bf16_grouped" in ops) == bool(experts)
        assert ("q4_g64_gemv_dual" in ops) == (not experts and codec == "q4_g64")
        assert ("bf16_gemv_gate_up_silu" in ops) == (not experts and codec == "bf16")
        qkv = "q4_g64_gemv_qkv" if codec == "q4_g64" else "bf16_gemv_qkv"
        assert [dims for op, dims in calls if op.endswith("_qkv")] == [[4, 512, 128, 128]]
        assert ops.count(qkv) == 1
        assert [d[-1] for op, d in calls if op == "gqa_decode_attn_bf16"] == [1, 32]
        per_weight = 2 if codec == "bf16" else 9 / 16
        inactive = 2 * 3 * 128 * 64 * per_weight if experts else 0
        expected = resident - 2 * 128 * (256 - 4) - inactive + 4 * 4 * 128 * (32 + 20 + 32.5)
        assert data["compulsory_bytes_per_tok"] == expected / 4
    assert driver.leaked_bytes == receipt["verify_zero_u64"] == 0


@pytest.mark.parametrize("group", (4, 8))
def test_split_attention_causal_end_and_empty_splits(group):
    rng = np.random.default_rng(808)
    q = rng.normal(size=(group, 128))
    k, v = rng.normal(size=(2, 37, 128))
    k[31:] = v[31:] = np.nan
    scores = q @ k[:31].T / np.sqrt(128)
    weights = np.exp(scores - scores.max(1, keepdims=True))
    expected = weights @ v[:31] / weights.sum(1, keepdims=True)

    def merge(parts):
        if not parts:
            return None
        peaks, masses, sums = map(np.stack, zip(*parts, strict=True))
        peak = peaks.max(0)
        scales = np.exp(peaks - peak)
        return peak, (scales * masses).sum(0), (scales * sums).sum(0)

    for splits in (1, 8, 32, 64):
        pieces = []
        for j in range(splits):
            start, end = 31 * j // splits, 31 * (j + 1) // splits
            lanes = []
            for i in range(start, min(start + 4, end)):
                logits = q @ k[i:end:4].T / np.sqrt(128)
                peak = logits.max(1, keepdims=True)
                mass = np.exp(logits - peak)
                lanes.append((peak, mass.sum(1, keepdims=True), mass @ v[i:end:4]))
            if lanes:
                pieces.append(merge(lanes))
        _, total, value = merge(pieces)
        np.testing.assert_allclose(value / total, expected, atol=1e-12, rtol=0)


def test_parity_prefill_is_token_zero():
    from types import SimpleNamespace

    step = 0
    snapshots = []

    class Driver:
        def launch(self, op, ptrs, dims, floats, variant):
            assert op == "log_softmax_top5"
            snapshots.append(step)

        def download(self, ptr, count, dtype=np.float32):
            return np.full(count, step, dtype)

    class Graph:
        def replay(self):
            nonlocal step
            step += 1

    weights = SimpleNamespace(shape=real.MODELS["Llama-3-8B"], variant=2, q4=False)
    session = real.Session(Driver(), lambda size: 256, weights, 1, 15)
    record, logits = session.parity(Graph())
    assert record["generated_ids"] == list(range(16))
    assert tuple(snapshots) == tuple(logits) == real.CHECKS and step == 15
    assert all(logits[i].shape == (weights.shape.vocab,) for i in real.CHECKS)


@pytest.mark.parametrize("batch,pad", [(4, False), (4, True), (16, False), (48, False), (64, False)])
def test_pass5_session_storage_and_dispatch(batch, pad, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.delenv("GFX942_Q4_M4_MFMA", raising=False)
    monkeypatch.delenv("GFX942_Q4_M4_SPLITS", raising=False)
    monkeypatch.delenv("GFX942_ATTN_M4_SPLITS", raising=False)
    monkeypatch.delenv("GFX942_GQA_B4_T4", raising=False)
    if pad:
        monkeypatch.setenv("GFX942_Q4_M4_MFMA", "1")
    c = real.MODELS["Qwen3-8B"]
    spans, calls = {}, []

    def alloc(size):
        ptr = (len(spans) + 1) << 36
        spans[ptr] = size
        return ptr

    kv = c.kv * c.hd
    weights = _one_layer_q4(2)
    driver = SimpleNamespace(launch=lambda *args: calls.append(args))
    session = real.Session(driver, alloc, weights, batch, 1024, capacity=2048)
    assert session.pad_decode is pad
    assert session.capacity == 2048
    assert session.gqa_b4_t4 and session.gqa_heads == (2 if batch == 16 else 4)
    plan = session.residency_plan
    assert plan.workspace_bytes == plan.dequant_count == 0 and session.expanded is None
    assert all(r.mode == "direct_packed" for _, r in plan.realizations)
    assert spans[session.cache] == 4 * c.layers * batch * 2048 * kv
    for prefill in (True, False):
        calls.clear()
        session.forward(prefill)
        names = [name for name, *_ in calls]
        attention = "gqa_prefill_attn_bf16" if prefill else "gqa_decode_attn_bf16"
        attn = next(d for op, _, d, *_ in calls if op == attention)
        splits = {4: 32, 16: 8, 48: 1, 64: 1}[batch]
        assert attn == [batch, 1024 if prefill else 1, 32, 8, 128, 2048, 0, 1 if prefill else splits]
        assert (session.split_tmp is None) == (splits == 1)
        if splits > 1:
            assert spans[session.split_tmp] == batch * c.heads * splits * 528
        assert names.count("dequantize_q4_g64_to_bf16") == plan.dequant_count
        assert names.count("bf16_matmul_bf16w") == plan.dequant_count
        assert names.count("silu_mul_bf16") == int(prefill)
        large = batch >= 16
        vector = not large and not pad
        if not prefill:
            path = "gemv" if vector else "mfma"
            assert f"q4_g64_{path}_qkv" in names and f"q4_g64_{path}_dual" in names
            partial = [(p, d) for op, p, d, *_ in calls if op == "q4_g64_mfma_split"]
            assert [d[7] for _, d in partial] == ([4, 8] if large else [])
            for p, d in partial:
                assert d[6] == (32 if batch == 16 else 6432)
                assert d[3:6] == [2, 1, 1] and spans[p[6]] >= 4 * batch * c.d * d[7]
        fused = [d for op, _, d, *_ in calls if op == "q4_g64_mfma_gemm"]
        gemv = [(p, d) for op, p, d, *_ in calls if op == "q4_g64_gemv_bf16"]
        split4 = [(p, d) for op, p, d, *_ in calls if op == "q4_g64_gemv_m4_split"]
        if vector:
            assert len(fused) == (7 if prefill else 0) and session.q4_partial is None
            assert [d for _, d in gemv] == ([[4, c.vocab, c.d, 1, 0, 0]] if prefill else [
                [4, c.d, c.d, 1, 1, 1], [4, c.d, c.f, 1, 1, 1], [4, c.vocab, c.d, 1, 0, 0],
            ])
            assert split4 == []
        else:
            assert not split4 and not gemv and fused[-1] == [batch, c.vocab, c.d, 2, 0, 0, 0]
            assert len(fused) == (8 if prefill else 1 if large else 3)
        if prefill:
            assert [d[5] for d in fused[:7]] == [0, 0, 0, 1, 0, 0, 1]
    if vector:
        for count in (1, 2, 4):
            monkeypatch.setenv("GFX942_Q4_M4_SPLITS", str(count))
            small = real.Session(driver, alloc, weights, 4, 14)
            assert (small.q4_partial is None) == (count == 1)
            calls.clear()
            small.forward(True)
            assert [op for op, *_ in calls].count("q4_g64_2col") == 7
            calls.clear()
            small.forward(False)
            split4 = [d[6] for op, _, d, *_ in calls if op == "q4_g64_gemv_m4_split"]
            assert split4 == ([] if count == 1 else [count, count])
            assert [op for op, *_ in calls].count("q4_g64_gemv_bf16") == (3 if count == 1 else 1)
        monkeypatch.setenv("GFX942_Q4_M4_SPLITS", "3")
        with pytest.raises(ValueError, match="GFX942_Q4_M4_SPLITS"):
            real.Session(driver, alloc, weights, 4, 14)
        monkeypatch.delenv("GFX942_Q4_M4_SPLITS")
    short = real.Session(driver, alloc, weights, 1, 14)
    assert (short.splits, short.gqa_heads) == (32, 4) and not short._use_q4_mfma(14)
    assert short._use_q4_mfma(4) and not short._use_q4_mfma(1)
    assert real.Session(driver, alloc, weights, 8, 14)._use_q4_mfma(8)
    long = real.Session(driver, alloc, weights, 1, 1024)
    assert (long.splits, long.gqa_heads) == (64, 1)
    monkeypatch.setenv("GFX942_Q4_M4_MFMA", "0")
    assert not real.Session(driver, alloc, weights, 4, 14)._use_q4_mfma(4)
    weights.variant = 1
    calls.clear()
    with pytest.raises(ValueError, match="variant changed"):
        session.linear(session.norm, weights.head, session.logits, batch, logits=True)
    assert not calls
    assert real.Session(driver, alloc, weights, 1, 14).capacity == 14 + real.WARMUP + real.STEPS


def _one_layer_q4(variant):
    from types import SimpleNamespace

    c = real.MODELS["Qwen3-8B"]
    kv = c.kv * c.hd

    def matrix(n, k):
        return real.Matrix(128, 256, n, k)

    layer = dict(pre=16, post=16, qw=16, kw=16, q=matrix(c.d, c.d),
                 k=matrix(kv, c.d), v=matrix(kv, c.d), o=matrix(c.d, c.d),
                 gate=matrix(c.f, c.d), up=matrix(c.f, c.d), down=matrix(c.d, c.f))
    return SimpleNamespace(shape=c, variant=variant, q4=True, embed=16, norm=16,
                           layers=[layer], head=matrix(c.vocab, c.d))


def test_hip_availability_uses_runtime(monkeypatch):
    import ctypes as ct
    from types import SimpleNamespace

    from selkie.backends.rocm_hip.island_kernels import probe_hip_available

    def count(ptr):
        ct.cast(ptr, ct.POINTER(ct.c_int))[0] = devices
        return status

    monkeypatch.setattr(ct, "CDLL", lambda name: SimpleNamespace(hipGetDeviceCount=count))
    for status, devices in ((0, 1), (0, 0), (1, 1)):
        assert probe_hip_available() is (status == 0 and devices > 0)


def test_hip_adapter_plans_active_prefix():
    from contextlib import ExitStack
    from threading import Event
    from unittest.mock import Mock

    from selkie.backends.rocm_hip.serve_adapter import _HipEngine
    from selkie.serve.tokenizer import EchoTokenizer

    driver = Mock()
    driver.alloc.side_effect = lambda size: size << 16
    driver.verify_zero_u64.return_value = 0
    driver.capture.side_effect = lambda fn: fn() or Mock()
    weights = _one_layer_q4(0)
    engine = _HipEngine(EchoTokenizer(), "test", driver, weights, ExitStack(),
                        quant="q4_g64", max_model_len=4224)
    episode = engine._logits([3, 2, 1], Event())
    try:
        next(episode)
        episode.send(7)
        launches = [call.args for call in driver.launch.call_args_list]
        assert [d[0] for op, _, d, *_ in launches if op == "embed_bf16"] == [3, 1]
        attention = [d for op, _, d, *_ in launches if op == "gqa_decode_attn_bf16"]
        assert [(d[1], d[5]) for d in attention] == [(3, 4224), (1, 4224)]
        assert driver.write.call_args_list[-1].args[1].tolist() == [7]
    finally:
        episode.close()
        engine.close()


@pytest.mark.parametrize("prefix", [1, 2, 3, 4, 5, 8, 9, 14, 15, 16])
def test_short_prefill_matches_solo_projection_family(prefix, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.delenv("GFX942_Q4_M4_MFMA", raising=False)
    calls = []
    driver = SimpleNamespace(launch=lambda op, *args: calls.append(op))
    weights = _one_layer_q4(2)
    for batch in range(1, 17):
        session = real.Session(driver, int, weights, batch, prefix, capacity=4224)
        calls.clear()
        session.forward(True)
        mfma = prefix == 4 or prefix >= 16
        name = ("q4_g64_mfma_gemm" if mfma else
                "q4_g64_2col" if batch * prefix >= 16 else "q4_g64_gemv_bf16")
        assert session.residency_plan.for_weight("prefill.0.q").kernel_key == name
        assert calls[:-2].count(name) == (5 if prefix <= 8 else 7)
        assert ("silu_mul_bf16" in calls) == (prefix > 8)
        assert session.expanded is None
        calls.clear()
        session.forward(False)
        assert ("q4_g64_mfma_qkv" in calls) == (batch > 4)
        assert ("q4_g64_mfma_split" in calls) == (batch == 16)


def test_pass5_fallback_head_workspace():
    from types import SimpleNamespace

    c = real.MODELS["Qwen3-8B"]
    calls = []
    weights = SimpleNamespace(shape=c, variant=1, q4=True, layers=[],
                              head=real.Matrix(128, 256, c.vocab, c.d))
    driver = SimpleNamespace(launch=lambda *args: calls.append(args))
    session = real.Session(driver, lambda size: size, weights, 64, 1)
    assert session.expanded == session.residency_plan.workspace_bytes == 2 * c.vocab * c.d
    assert session.residency_plan.for_weight("logits.head").mode == "transient_expanded"
    session.linear(session.norm, weights.head, session.logits, 64, logits=True)
    assert [op for op, *_ in calls] == ["dequantize_q4_g64_to_bf16", "bf16_matmul_bf16w"]
    assert calls[0][1][-1] == session.expanded


def test_gqa_decode_head_groups(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    def schedule(heads, kv):
        shape = replace(real.MODELS["Qwen3-8B"], heads=heads, kv=kv)
        weights = SimpleNamespace(shape=shape, variant=2, q4=False)
        session = real.Session(None, int, weights, 4, 512)
        return session.gqa_b4_t4, session.gqa_heads, session.splits

    monkeypatch.delenv("GFX942_GQA_B4_T4", raising=False)
    assert schedule(32, 8) == (True, 4, 32)
    assert schedule(24, 4) == (True, 2, 32)
    assert schedule(24, 8) == (True, 1, 22)
    assert schedule(64, 8) == (True, 4, 32)
    monkeypatch.setenv("GFX942_GQA_B4_T4", "0")
    assert schedule(32, 8) == (False, 2, 32)
    assert schedule(64, 8) == (False, 2, 16)


def test_m4_attention_override_and_variant_isolation(monkeypatch):
    from types import SimpleNamespace

    c = real.MODELS["Qwen3-8B"]
    weights = SimpleNamespace(shape=c, variant=2, q4=True, layers=[],
                              head=real.Matrix(128, 256, c.vocab, c.d))
    monkeypatch.setenv("GFX942_ATTN_M4_SPLITS", "48")
    monkeypatch.setenv("GFX942_Q4_M4_MFMA", "1")

    def session(batch):
        return real.Session(None, lambda size: size, weights, batch, 1024)

    four = session(4)
    assert four.splits == 48 and four.gqa_heads == 2 and four.split_tmp == 4 * 4 * c.heads * 48 * 132
    assert [session(b).splits for b in (1, 16, 64)] == [64, 8, 1]
    monkeypatch.setenv("GFX942_ATTN_M4_SPLITS", "1")
    assert session(4).split_tmp is None
    for bad in ("0", "-1", "65536", "abc"):
        monkeypatch.setenv("GFX942_ATTN_M4_SPLITS", bad)
        with pytest.raises(ValueError, match="GFX942_ATTN_M4_SPLITS"):
            session(4)
    for weights.variant in (0, 1):
        four = session(4)
        assert four.splits == 64 and not four.pad_decode and not four._use_q4_mfma(4)


@pytest.mark.parametrize("head_bf16", [False, True])
@pytest.mark.parametrize("long_context", [False, True])
def test_pass4_cert_schema_and_gates(monkeypatch, tmp_path, head_bf16, long_context):
    from contextlib import nullcontext

    from selkie.backends.rocm_hip import live_cert

    monkeypatch.setattr(real, "SafetensorsShardReader", lambda path: nullcontext(None))
    llama_inputs = []

    def load(reader, shape, codec, variant, receipt, *, lm_head_bf16):
        assert lm_head_bf16 == head_bf16
        return nullcontext((shape, (codec, variant), 1))

    def episode(driver, weights, tokens, resident, target=None, *, capacity=None, benchmark=False):
        llama = driver == real.MODELS["Llama-3-8B"]
        ref = real.REFERENCES["Llama-3-8B" if llama else "Qwen3-8B"]
        if target is not None:
            if llama:
                assert weights[0] == "q4_g64" and tokens.shape == (1, 512)
                assert target == ref["vllm_targets"]["B1_P512"]
                llama_inputs.append(tokens.copy())
                return {"decode_tok_s": 400 if weights[1] == 1 else llama_speed}, None
            assert weights == ("q4_g64", 2) and tokens.shape == (4, 512)
            return {"decode_tok_s": speed}, None
        if benchmark:
            assert weights == ("q4_g64", 2) and capacity == tokens.shape[1] + 1024
            assert tokens.shape[1] == 1024 or (long_context and tokens.shape[1] == 8192)
            return dict(ttft_ms=7, tpot_ms=2, effective_gbs=100, hbm_ceiling_pct=3), None
        assert list(tokens[0]) == ref["prompt_ids"]
        ids = list(ref["generated_ids"])
        if weights == ("q4_g64", 1) and mismatch and not llama:
            ids[-1] += 1
        values = np.arange(120000, dtype=np.float32) / 10000
        logits = {i: values for i in real.CHECKS}
        if drift and tokens.shape[0] == 16:
            logits[2] = -values
        return dict(generated_ids=ids, top5=ref["top5"]), logits

    monkeypatch.setattr(real, "_loaded_weights", load)
    monkeypatch.setattr(real, "_episode", episode)
    assert "pass4-cert" not in kernels.DEFAULT_MODES
    script = stage.script("dry", "pass4-cert", lm_head_bf16=head_bf16, include_8k1k=long_context)
    assert "--mode pass4-cert" in script
    assert ("--lm-head-bf16" in script) == head_bf16 and ("--include-8k1k" in script) == long_context
    speed, mismatch, llama_speed, drift = 640.0 if head_bf16 else 388.7, False, 400, False
    flags = (["--lm-head-bf16"] if head_bf16 else []) + (["--include-8k1k"] if long_context else [])
    assert live_cert.main(["--mode", "pass4-cert", "--out-dir", str(tmp_path), *flags]) == 0
    data = json.loads((tmp_path / "pass4-cert.json").read_text())
    assert data["ok"] and data["parity"]["q4_v2"]["matches_vs_v1"] == 16
    assert data["lm_head_bf16"] == head_bf16 and data["include_8k1k"] == long_context
    assert ("benchmarks_8k1k" in data) == long_context
    if long_context:
        assert list(data["benchmarks_8k1k"]) == ["1", "4", "16"]
    llama = data["llama_q4_b1"]
    assert llama["floor_tok_s"] == (314 if head_bf16 else 241.6)
    assert data["moe"]["floor_tok_s"] == speed
    assert llama["ok"] and llama["parity"]["matches_vs_v1"] == 16
    assert llama["B1_P512"]["decode_tok_s"] == llama["q4_v1"]["B1_P512"]["decode_tok_s"] == 400
    assert len(llama_inputs) == 2 and np.array_equal(*llama_inputs)
    for batch in ("4", "16", "64"):
        row = data["parity"]["batched"][batch]
        for key in ("vs_q4_b1", "vs_bf16_b1"):
            assert row[key]["top1_match"] and row[key]["cosine_corr"] == pytest.approx(1)
            assert row[key]["max_abs"] == row[key]["kl"] == 0
    chart = data["pareto_1k1k"]
    identity = dict(engine="selkie", model="Qwen3-8B-Q4", label="4bit")
    rows = chart.pop("results")
    assert chart == dict(**identity, schema_version=1, host_tag="mi300x", engine_version="pass5-pareto")
    for b, row in zip((1, 4, 16, 64), rows, strict=True):
        assert row == dict(
            **identity, host="mi300x", profile="1k1k", isl=1024, osl=1024, concurrency=b,
            failed_requests=0, interactivity_tok_s_per_user=500, output_throughput_tok_s=b * 500,
            ttft_ms=7, tpot_ms=2, effective_gbs=100, hbm_ceiling_pct=3,
        )
    if head_bf16:
        llama_speed = 399
    else:
        speed, mismatch = 388.69, True
    failed = real.run_pass4_cert(lm_head_bf16=head_bf16, include_8k1k=long_context)
    assert not failed["ok"]
    assert failed["parity"]["ok"] == failed["moe"]["ok"] == head_bf16
    assert failed["llama_q4_b1"]["ok"] == (llama_speed >= 400)
    if head_bf16 and not long_context:
        llama_speed, drift = 400, True
        failed = real.run_pass4_cert(lm_head_bf16=True)
        assert not failed["ok"] and not failed["parity"]["batched"]["16"]["ok"]


def test_pass5_prefill_and_decode_thresholds():
    point = dict(cosine_corr=0.99997, kl=0.0005, top1_match=True)
    metrics = dict(point, cosine_corr=0.99998, kl=0.0001, decode_by_position={"4": point})
    row = {"vs_q4_b1": metrics}
    parity = {"batched": {"64": row}}
    real._check_batched_parity(parity)
    assert row["ok"] and parity["min_prefill_cosine"] == 0.99998
    assert parity["min_decode_cosine"] == 0.99997 and parity["max_kl"] == 0.0005
    for target, key, value in (
        (metrics, "cosine_corr", 0.999979), (point, "cosine_corr", 0.999969),
        (metrics, "kl", 0.000501), (point, "kl", 0.000501),
        (metrics, "top1_match", False), (point, "top1_match", False),
    ):
        before, target[key] = target[key], value
        real._check_batched_parity(parity)
        assert not row["ok"]
        target[key] = before


def test_optional_stalls_are_independent(monkeypatch, tmp_path):
    def attempt(bench, kernel, out, variant, iters, counters):
        if len(counters) != 1:
            return ("main",)
        if counters[0] == "SQ_WAIT_INST_LDS":
            raise subprocess.CalledProcessError(1, "rocprofv3")
        return counters

    monkeypatch.setattr(capture, "_pass", attempt)
    rows = capture.capture_with_stalls("bench", "q4_bf16_m64", tmp_path)
    assert rows == ("main", "SQ_INSTS_VALU", "SQ_WAIT_INST_VMEM")


def test_q4_gfx942_private_segment(tmp_path):
    """Check register spills and LDS usage in compiler output without launching a GPU."""
    import re
    import shutil
    from tempfile import TemporaryDirectory

    compiler = shutil.which("hipcc")
    if not compiler:
        pytest.skip("hipcc unavailable for offline gfx942 scratch verification")
    source = stage.ROOT / stage.BACKEND / "gfx942_kernels.hip"
    with TemporaryDirectory(dir=tmp_path) as folder:
        output = Path(folder) / "kernels.s"
        subprocess.run(
            [
                compiler, "--offload-arch=gfx942", "--offload-device-only", "-O3",
                "-std=c++17", "-x", "hip", "-S", source, "-o", output,
            ],
            cwd=folder, check=True,
        )
        descriptors = re.findall(
            r"\.amdhsa_kernel\s+(\S*(?:q4_g64_mfma_|q4_split_reduce|bf16_mfma_gemm_smallm|"
            r"q4_g64_gemv_(?:dual_|qkv_)?m4|q4_m4_split_reduce|bf16_gemv_m4|bf16_gemv_vec|"
            r"q4_vec_2col|q4_vec_v2|moe_stream_v2|expertsI|experts_grouped_mfma|"
            r"experts_grouped_vec|moe_group_build|rotate_table|gqa_prefill_attn_bf16|"
            r"transformer\d+attn_(?:split|reduce)|gqa_cta_split|norm_vec|silu_mul_vec|"
            r"router_scores|router_select|dequantize_q4_g64_to_bf16_vec)\S*)\s+(.*?)\.end_amdhsa_kernel",
            output.read_text(), re.DOTALL,
        )
    assert sum("q4_g64_mfma_gemm" in name for name, _ in descriptors) == 6 * 3
    assert sum("q4_g64_mfma_qkv" in name for name, _ in descriptors) == 2
    assert sum("q4_g64_mfma_dual" in name for name, _ in descriptors) == 2
    assert sum("bf16_mfma_gemm_smallm" in name for name, _ in descriptors) == 3
    assert sum("attn_split_v2" in name for name, _ in descriptors) == 3
    for kernel in ("gqa_cta_split", "gqa_prefill_attn_bf16", "attn_reduce",
                   "moe_group_build", "rotate_table", "experts_grouped_mfma",
                   "experts_grouped_vec"):
        assert any(kernel in name for name, _ in descriptors)
    for kernel, count in (("q4_g64_gemv_m4", 8), ("q4_g64_gemv_m4_flat", 8), ("q4_g64_gemv_dual_m4", 6),
                          ("q4_g64_gemv_qkv_m4", 6), ("bf16_gemv_m4", 1), ("q4_m4_split_reduce", 1)):
        assert sum(kernel in name and not (kernel == "q4_g64_gemv_m4" and "_m4_flat" in name)
                   for name, _ in descriptors) == count
    for name, descriptor in descriptors:
        size = re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", descriptor)
        assert size and int(size.group(1)) == 0, (name, descriptor)
        if "_m4" in name:
            group = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", descriptor)
            assert group and int(group.group(1)) == 0, (name, descriptor)
        if any(kernel in name for kernel in ("q4_g64_mfma_", "attn_", "gqa_cta_split")):
            group = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", descriptor)
            assert group and int(group.group(1)) <= 32768, (name, descriptor)


def test_streamk_partitions_lds_phases_and_q4_launches(tmp_path):
    """Use the actual HIP dispatch and address functions without linking to a driver."""
    import shutil
    from tempfile import TemporaryDirectory

    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("Linux host compiler unavailable")
    assert kernels.streamk_workspace_bytes(4096, 4096) == 303 * 128 * 128 * 4
    assert kernels.streamk_workspace_bytes(8192, 8192) == 303 * 128 * 128 * 4
    assert kernels.streamk_workspace_bytes(128, 128) == 0
    assert kernels.streamk_workspace_bytes(7 * 128, 13 * 128) == 0
    assert kernels.streamk_workspace_bytes(19 * 128, 32 * 128) == 0
    with pytest.raises(ValueError):
        kernels.streamk_workspace_bytes(128, 129)
    backend = stage.ROOT / stage.BACKEND
    with TemporaryDirectory(dir=tmp_path) as folder:
        stub = Path(folder) / "hip"
        stub.mkdir()
        (stub / "hip_fp16.h").touch()
        (stub / "hip_runtime.h").write_text(_HOST_HIP)
        for flags in ([], ["-DPROF_BENCH", "-DGFX942_Q4_M4_MFMA=1"],
                      ["-DGFX942_Q4_M4_MFMA=0", "-DGFX942_Q4_CACHED_LOAD=0"]):
            subprocess.run(
                [compiler, "-std=c++17", "-I", folder, "-x", "c++", "-fsyntax-only", "-Werror", *flags,
                 backend / "gfx942_kernels.hip", backend / "hip_graph.cpp"], check=True,
            )
        check = Path(folder) / "check"
        for flags, expected in (([], "attn_split_v2<4>"), (["-DGFX942_GQA_B4_T4=0"], "attn_split_v2<2>")):
            subprocess.run(
                [compiler, "-std=c++17", *flags, "-I", folder, "-I", backend, "-x", "c++", "-", "-o", check],
                input=_HOST_CHECK.replace("TARGET_LIST", json.dumps(kernels.PASS5_TARGETS)[1:-1]),
                text=True, check=True,
            )
            subprocess.run([check, expected], check=True)


# Record kernel selections, but type-check the entire launch expression.
_HOST_HIP = r"""
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using std::isnan; using std::isfinite;
#define __device__
#define __global__
#define __host__
#define __shared__ static
#define __launch_bounds__(...)
#define ext_vector_type(n) vector_size(16)
using __half=_Float16;
using hipError_t=int;
using hipStream_t=void*;
constexpr int hipSuccess=0, hipErrorInvalidValue=1;
struct dim3 {unsigned x,y,z; constexpr dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
inline dim3 blockIdx,blockDim,gridDim,threadIdx;
struct alignas(16) uint4 {unsigned x,y,z,w;};
struct alignas(8) uint2 {unsigned x,y;};
struct alignas(16) float4 {float x,y,z,w;};
struct alignas(8) float2 {float x,y;};
inline float4 make_float4(float a,float b,float c,float d){return {a,b,c,d};}
inline uint4 make_uint4(unsigned a,unsigned b,unsigned c,unsigned d){return {a,b,c,d};}
inline float rsqrtf(float x){return 1/std::sqrt(x);}
inline unsigned __float_as_uint(float x){return __builtin_bit_cast(unsigned,x);}
inline float __uint_as_float(unsigned x){return __builtin_bit_cast(float,x);}
inline void __syncthreads(){}
inline long long __ballot(bool b){return b;}
template<class T> T __shfl(T v,int,int){return v;}
template<class T> T __shfl_xor(T v,int,int){return v;}
template<class T> T __shfl_down(T v,int,int){return v;}
template<class T> void atomicAdd(T*,T){}
template<class T> void atomicOr(T*,T){}
inline const char *hipGetErrorString(int){return "stub";}
inline std::vector<std::string> calls;
#define hipLaunchKernelGGL(kernel,grid,block,sz,stream,...) do { \
    if(false) kernel(__VA_ARGS__); gridDim=dim3(grid); blockDim=dim3(block); \
    calls.emplace_back(#kernel); } while(0)
inline int hipGetLastError(){return 0;}
using hipEvent_t=void*;
using hipGraph_t=void*;
using hipGraphExec_t=void*;
constexpr int hipStreamCaptureModeThreadLocal=1,hipMemcpyHostToDevice=1;
struct hipDeviceProp_t {
    char name[256],gcnArchName[256];
    int multiProcessorCount,totalGlobalMem,l2CacheSize,warpSize,clockRate,memoryClockRate,
        memoryBusWidth,regsPerBlock,sharedMemPerBlock;
};
#define HIP_STUB(name) inline int name(...){return 0;}
HIP_STUB(hipGetDevice) HIP_STUB(hipGetDeviceProperties) HIP_STUB(hipStreamBeginCapture)
HIP_STUB(hipStreamEndCapture) HIP_STUB(hipGraphInstantiate) HIP_STUB(hipGraphDestroy)
HIP_STUB(hipGraphLaunch) HIP_STUB(hipEventRecord) HIP_STUB(hipEventDestroy)
HIP_STUB(hipStreamSynchronize) HIP_STUB(hipStreamDestroy) HIP_STUB(hipFree)
inline int hipMalloc(void **p,size_t bytes){
    alignas(16) static int buffer[4];
    if (!bytes) return hipErrorInvalidValue;
    *p=buffer;
    return hipSuccess;
}
HIP_STUB(hipMemsetAsync) HIP_STUB(hipMemcpy) HIP_STUB(hipStreamCreate)
HIP_STUB(hipEventCreate) HIP_STUB(hipEventSynchronize) HIP_STUB(hipEventElapsedTime)
"""

_HOST_CHECK = r"""
#define PROF_BENCH
#define main bench_main
#include "gfx942_kernels.hip"
#undef main
#include <cassert>
#include <algorithm>

void partition(int ny, int nx, int steps, unsigned expected_prefix) {
    unsigned tiles = ny * nx;
    auto plan = streamk_plan(tiles, steps);
    unsigned groups = plan.groups, total = plan.tail_iters;
    assert(plan.prefix == expected_prefix && total == (tiles - expected_prefix) * steps);
    assert(groups == (total ? 304u : 0u));
    assert(plan.scratch_tiles() == (total ? 303u : 0u));
    std::vector<unsigned char> seen(tiles * steps);
    std::vector<int> boundaries(tiles - plan.prefix);
    auto mark = [&](unsigned index, unsigned step) {
        int y, x;
        tile_origin(index, ny, nx, y, x);
        assert(y % 128 == 0 && x % 128 == 0 && y / 128 < ny && x / 128 < nx);
        unsigned tile = y / 128 * nx + x / 128;
        assert(++seen.at(tile * steps + step) == 1);
    };
    for (unsigned id = 0; id < plan.prefix; ++id) {
        unsigned tile = dp_tile(id, plan.prefix, ny);
        assert(tile < plan.prefix);
        if (ny % 8 == 0 && id >= 8)
            assert(tile == dp_tile(id - 8, plan.prefix, ny) + 1);
        for (int step = 0; step < steps; ++step) mark(tile, step);
    }
    for (unsigned g = 0; g < groups; ++g) {
        unsigned lo = stream_boundary(g, total, groups);
        unsigned hi = stream_boundary(g+1, total, groups);
        assert(hi - lo >= unsigned(steps) && hi - lo <= (total + groups - 1) / groups);
        if (lo % steps) {
            assert(g - 1 < plan.scratch_tiles());
            assert(++boundaries.at(lo / steps) == 1);
        }
        for (unsigned pos = lo; pos < hi; ++pos)
            mark(plan.prefix + pos / steps, pos % steps);
    }
    assert(std::all_of(seen.begin(), seen.end(), [](int x){return x == 1;}));
    printf("Stream-K %dx%dx%d: %u whole tiles, %u tail iterations, no gaps or duplicates\n",
           ny, nx, steps, plan.prefix, total);
}

template<int V>
void weight_banks(int rows) {
    std::vector<int> writes(rows * V * 8);
    for (int first = 0; first < rows * V; first += 16) {
        for (int part = 0; part < 8; ++part) {
            unsigned mask = 0;
            for (int lane = first; lane < first + 16; ++lane) {
                int slot = q4_b_slot<V>(lane / V, (lane % V) * 8 + part);
                assert(++writes.at(slot) == 1);
                mask |= 3u << (2 * (slot % 16));
            }
            assert(mask == ~0u);
        }
    }
    for (int first = 0; first < rows; first += 16) {
        for (int frag = 0; frag < 8 * V; ++frag) {
            unsigned mask = 0;
            for (int row = first; row < first + 16; ++row)
                mask |= 3u << (2 * (q4_b_slot<V>(row, frag) % 16));
            assert(mask == ~0u);
        }
    }
}

void banks() {
    weight_banks<2>(128);
    weight_banks<8>(16);
    weight_banks<8>(32);
    weight_banks<4>(128);
    // One bit per bank, four per RowPair or two per u64. Each phase must be a permutation.
    for (int wave = 0; wave < 4; ++wave) {
        for (int half = 0; half < 2; ++half) {
            for (int first = 0; first < 64; first += 8) {
                unsigned mask = 0;
                for (int lane = first; lane < first + 8; ++lane) {
                    threadIdx.x = wave * 64 + lane;
                    int pair = GemmPanel<128,256,4>{}.pair_id(0);
                    int addr = ping_slot(pair, 2 * (lane % 4) + half);
                    mask |= 15u << (4 * (addr % 8));
                    int row, word;
                    direct_source(addr, 0, row, word);
                    assert(row == pair / 16 * 32 + pair % 16 && word == 4 * (lane % 4) + 2 * half);
                    direct_source(addr, 3, row, word);
                    assert(row == pair / 16 * 32 + pair % 16 + 16 && word == 4 * (lane % 4) + 2 * half + 1);
                }
                assert(mask == ~0u);
            }
        }
    }
    for (int base : {0,32}) for (int k : {0,4}) for (int a : {0,4,8,12}) {
        unsigned mask = 0;
        for (int start : {a, a ^ 20}) for (int j = 0; j < 4; ++j) {
            int lane = base + start + j;
            int addr = ping_slot(lane % 16, k + lane / 16);
            mask |= 15u << (4 * (addr % 8));
        }
        assert(mask == ~0u);
    }
    // One float4 partial per lane, and one u64 value strip per 16 lanes.
    for (int a : {0,4,8,12}) {
        unsigned partial = 0, values = 0;
        for (int start : {a, a ^ 20}) for (int j = 0; j < 4; ++j)
            partial |= 15u << (4 * ((start+j) % 8));
        for (int i = 0; i < 16; ++i)
            values |= 3u << (2 * ((a*32 + i) % 16));
        assert(partial == ~0u && values == ~0u);
    }
    puts("LDS: 32/32 banks per modeled phase, 0 conflicts");
}

void check_m4() {
    alignas(16) int span[64]{};
    void *p[10];
    int linear[] = {4,4096,4096,1,1,1}, qkv[] = {4,4096,1024,4096};
    int head[] = {4,151936,4096,1,0,0};
    auto check = [&](const char *op, int *d, const char *kernel, unsigned grid, int variant=2) {
        for (auto &ptr : p) ptr = span;
        if (d == linear) p[3]=p[6]=nullptr;
        calls.clear();
        assert(!launch(op,nullptr,p,d,nullptr,variant));
        assert(calls.size()==1 && calls.front().find(kernel)!=std::string::npos);
        assert(gridDim.x==grid && gridDim.y==1 && blockDim.x==256);
    };
    for (auto mode : {"1col","2col","w32"}) {
        setenv("GFX942_Q4_M4_MODE",mode,1);
        bool half=!strcmp(mode,"w32"), pair=!strcmp(mode,"2col");
        check("q4_g64_gemv_bf16",linear,"q4_g64_gemv_m4",half || pair ? 512 : 1024);
        check("q4_g64_gemv_dual",linear,half ? "q4_g64_gemv_dual_m4" : "q4_g64_gemv_m4_flat",half || pair ? 512 : 1024);
        check("q4_g64_gemv_qkv",qkv,half ? "gemv_qkv_m4<32," : pair ? "gemv_qkv_m4<64, " : "gemv_qkv_m4<64,",pair || half ? 768 : 1536);
    }
    auto streaming=[](auto flag){return int(decltype(flag)::value);};
    assert(q4_m4_load_policy(streaming)==1);
    setenv("GFX942_Q4_M4_STREAM","0",1);
    assert(q4_m4_load_policy(streaming)==0);
    unsetenv("GFX942_Q4_M4_STREAM");
    p[3]=nullptr;
    int split[]={4,4096,4096,1,1,1,2};
    for(int s : {2,4,3,0}){
        split[6]=s;
        calls.clear();
        int status=launch("q4_g64_gemv_m4_split",nullptr,p,split,nullptr,2);
        if(s==2 || s==4){
            assert(!status && calls.size()==2 && calls.back()=="q4_m4_split_reduce");
            assert(gridDim.x==64 && gridDim.y==1);
        } else assert(status==hipErrorInvalidValue && calls.empty());
    }
    split[6]=2;
    p[6]=nullptr;
    assert(launch("q4_g64_gemv_m4_split",nullptr,p,split,nullptr,2)==hipErrorInvalidValue);
    linear[0]=56;
    calls.clear();
    assert(!launch("q4_g64_2col",nullptr,p,linear,nullptr,2));
    assert(calls.front().find("q4_vec_v2<4")!=std::string::npos && gridDim.y==14);
    linear[0]=4;
    setenv("GFX942_Q4_M4_MODE","2col",1);
    linear[1]=4095;
    check("q4_g64_gemv_bf16",linear,"q4_g64_gemv_m4",1024);
    linear[1]=4096;
    setenv("GFX942_Q4_M4_MFMA","1",1);
    check("q4_g64_gemv_bf16",linear,"q4_g64_mfma_gemm",256);
    check("q4_g64_gemv_dual",linear,"q4_g64_mfma_dual",128);
    check("q4_g64_gemv_qkv",qkv,"q4_g64_mfma_qkv",384);
    check("bf16_gemv_vec",head,"bf16_gemv_m4",18992);
    setenv("GFX942_BF16_M4_MODE","1col",1);
    check("bf16_gemv_vec",head,"bf16_gemv_vec<4",37984);
    setenv("GFX942_BF16_M4_MODE","mfma",1);
    check("bf16_gemv_vec",head,"bf16_mfma_gemm_smallm<16>",1187);
    for (int variant : {0,1}) {
        check("q4_g64_gemv_bf16",linear,"q4_vec_v2",1024,variant);
        check("q4_g64_gemv_dual",linear,"q4_vec_v2",1024,variant);
        check("q4_g64_gemv_qkv",qkv,"gemv_qkv<Rows, Fast>",1024,variant);
        check("bf16_gemv_vec",head,"bf16_gemv_vec<4",37984,variant);
    }
}

int main(int argc, char **argv) {
    assert(argc==2);
    unsetenv("GFX942_Q4_M4_MODE");
    unsetenv("GFX942_Q4_M4_MFMA");
    unsetenv("GFX942_Q4_M4_STREAM");
    unsetenv("GFX942_Q4_M4_SPLITS");
    unsetenv("GFX942_BF16_M4_MODE");
    for (auto name : {TARGET_LIST}) {
        Bench bench;
        bench.variant=2;
        assert(!bench.prepare(name));
        calls.clear();
        assert(!bench.step());
        if(strstr(name,"_split")) assert(calls.size()==2 && calls.back()=="q4_split_reduce");
        else if(strstr(name,"down_m4") || strstr(name,"_o_m4")){
            assert(calls.size()==2 && calls.back()=="q4_m4_split_reduce");
            assert(bench.d[6]==(strstr(name,"down_m4") ? 4 : 2));
        }
        else assert(calls.size()==1);
        bool m4 = bench.d[0] == 4;
        const char *kernel = strstr(name,"lmhead") ? (m4 ? "bf16_gemv_m4" : "bf16_mfma_gemm_smallm") :
                             m4 && strstr(name,"qkv") ? "q4_g64_gemv_qkv_m4" :
                             m4 && strstr(name,"dual") ? "q4_g64_gemv_m4_flat" :
                             strstr(name,"qkv") ? "q4_g64_mfma_qkv" :
                             strstr(name,"dual") ? "q4_g64_mfma_dual" :
                             strstr(name,"m1_vec") ? "q4_vec_2col" :
                             m4 && !strstr(name,"mfma") ? "q4_g64_gemv_m4" : "q4_g64_mfma_gemm";
        assert(calls.front().find(kernel)!=std::string::npos);
        if(strstr(name,"lmhead")) assert(gridDim.x==(m4 ? 18992 : 1187) && !bench.d[4]);
        if(strstr(name,"qkv")) assert(gridDim.x==(m4 ? 768 : 384));
        if(strstr(name,"dual")) assert(gridDim.x==(m4 ? 1536 : 384));
        if(strstr(name,"down")) assert(bench.d[2]==12288 && bench.d[5] && gridDim.x==64);
    }
    partition(32,32,128,608);
    partition(64,64,256,3648);
    partition(32,32,64,608);
    partition(64,64,128,3648);
    partition(17,23,37,0);
    partition(7,13,5,91);
    partition(19,32,7,608);
    partition(32,32,1,1024);
    partition(8,114,17,912);
    partition(8,115,17,608);
    partition(31,32,7,608);
    banks();
    alignas(16) int span[64]{};
    void *p[] = {span,span+4,span+8,nullptr,span+16,span+20};
    int d[] = {1,4096,4096,2,1,0,0};
    auto check = [&](const char *op, const char *kernel) {
        calls.clear();
        assert(launch(op, nullptr, p, d, nullptr, 2) == hipSuccess);
        assert(!calls.empty() && calls.front().find(kernel) != std::string::npos);
    };
    for (int mode : {0,1,2}) {
        d[3] = mode;
        p[3] = mode == 2 ? nullptr : span+12;
        for (int m : {1,4}) {
            d[0] = m;
            check("q4_g64_gemm", m == 1 ? "q4_stream<1, 64, true" : "q4_stream<4, 64, true");
        }
        for (int tile : {16,32,64,128}) {
            d[6] = tile;
            check("q4_g64_mfma_gemm", "q4_g64_mfma_gemm");
            assert(gridDim.x == (tile == 128 ? 32u : tile == 32 ? 128u : 256u));
            assert(blockDim.x == 256);
        }
    }
    assert(q4_tile_hint(16,4096,0) == 16 && q4_tile_hint(16,12288,0) == 32);
    assert(q4_tile_hint(32,4096,0) == 64 && q4_tile_hint(32,12288,0) == 6432);
    assert(q4_tile_hint(64,4096,0) == 64 && q4_tile_hint(64,12288,0) == 6432);
    assert(q4_tile_hint(65,4096,0) == 64 && q4_tile_hint(128,4096,0) == 128);
    d[3] = 1;
    for (int m : {1,4,8,15,16,64,65536}) for (int out : {0,1}) {
        d[0] = m;
        d[4] = out;
        check("q4_g64_gemv_bf16", m == 1 ? "q4_vec_2col" :
              m == 4 ? "q4_g64_gemv_m4" : m >= 16 ? "q4_g64_mfma_gemm" : "q4_vec_v2");
    }
    void *args[12];
    for (auto &ptr : args) ptr=span;
    args[3]=nullptr;
    int dims[]={64,4096,12288,2,1,1,6432,8};
    calls.clear();
    assert(!launch("q4_g64_mfma_split",nullptr,args,dims,nullptr,2));
    assert(calls.size()==2 && calls[1]=="q4_split_reduce");
    args[6]=nullptr;
    assert(launch("q4_g64_mfma_split",nullptr,args,dims,nullptr,2)==hipErrorInvalidValue);
    for(auto &ptr : args) ptr=span;
    int small[]={1024,1024,4096,1,1,0};
    calls.clear();
    assert(!launch("bf16_matmul_bf16w",nullptr,args,small,nullptr,2));
    assert(calls.front().find("bf16_mfma_gemm_smallm<64,64>")!=std::string::npos);
    assert(gridDim.x==16 && gridDim.y==16);
    small[1]=4096;
    calls.clear();
    assert(!launch("bf16_matmul_bf16w",nullptr,args,small,nullptr,2));
    assert(calls.front().find("pingpong_gemm")!=std::string::npos);
    auto decode = [&](int batch, int splits, const char *kernel, int heads=32, int kv=8) {
        int attn[]={batch,1,heads,kv,128,2048,0,splits};
        calls.clear();
        args[5]=splits==1 ? nullptr : span;
        assert(!launch("gqa_decode_attn_bf16",nullptr,args,attn,nullptr,2));
        assert(calls.front().find(kernel)!=std::string::npos);
        if(splits==1){
            assert(calls.size()==1 && gridDim.x==batch*heads/4 && blockDim.x==512);
        } else {
            assert(calls.size()==2 && calls.back()=="attn_reduce");
            assert(gridDim.x==batch*heads && gridDim.y==1 && blockDim.x==64);
        }
        args[5]=span;
    };
    decode(1,64,"attn_split_v2<1>");
    decode(1,32,"attn_split_v2<4>");
    decode(4,32,argv[1]);
    decode(4,64,"attn_split_v2<2>");
    decode(16,8,"attn_split_v2<2>");
    decode(48,2,"attn_split_v2<2>");
    decode(48,4,"attn_split_v2<2>");
    decode(48,1,"gqa_cta_split<4, 8>");
    decode(64,1,"gqa_cta_split<4, 8>");
    decode(4,32,"attn_split_v2<2>",24,4);
    decode(4,32,"attn_split_v2<1>",24,8);
    decode(2049,2,"attn_split_v2<2>");
    int router_dims[]={16,128,8,2048,1,4224,47};
    for (int variant : {0,2}) {
        calls.clear();
        assert(!launch("moe_router_topk",nullptr,args,router_dims,nullptr,variant));
        assert(calls.back()==(variant ? "router_select" : "router") && gridDim.x==16);
        args[5]=nullptr;
        assert(launch("moe_router_topk",nullptr,args,router_dims,nullptr,variant)==hipErrorInvalidValue);
        args[5]=span;
    }
    int moe_dims[]={16*4224,128,8,2048,768,0};
    calls.clear();
    assert(!launch("moe_bf16_decode",nullptr,args,moe_dims,nullptr,2));
    assert(calls.size()==3 && calls.back()=="combine" && gridDim.y==33792 && gridDim.z==2);
    int qkv[]={16,4096,1021,4096};
    calls.clear();
    assert(!launch("q4_g64_mfma_qkv",nullptr,args,qkv,nullptr,2));
    assert(calls.front().find("q4_g64_gemv_qkv")!=std::string::npos);
    for (int variant : {0,1}) {
        assert(launch("q4_g64_mfma_qkv",nullptr,args,qkv,nullptr,variant)!=hipSuccess);
        d[0]=4;
        calls.clear();
        assert(!launch("q4_g64_gemv_bf16",nullptr,p,d,nullptr,variant));
        assert(calls.front().find("q4_vec_v2")!=std::string::npos);
    }
    d[0] = 4096;
    d[3] = 0;
    p[3] = span+12;
    check("p3_bf16_gemm", "p3_pingpong_gemm");
    check("bf16_gemm", "pingpong_gemm<F>");
    for (int side : {4096,8192}) {
        d[0] = d[1] = d[2] = side;
        for (auto op : {"bf16_gemm_streamk", "fp8_gemm_streamk", "i8_gemm_streamk"}) {
            check(op, "pingpong_gemm_dp");
            assert(calls.size() == 3 && calls[1].find("pingpong_gemm_streamk") != std::string::npos);
            assert(calls.back().find("streamk_reduce") != std::string::npos && gridDim.x == 303);
        }
    }
    d[0] = 17*128;
    d[1] = 23*128;
    check("bf16_gemm_streamk", "pingpong_gemm_streamk");
    assert(calls.size() == 2);
    d[0] = 19*128;
    d[1] = 32*128;
    p[3] = nullptr;
    check("bf16_gemm_streamk", "pingpong_gemm_dp");
    assert(calls.size() == 1 && gridDim.x == 608);
    check_m4();
    puts("Dispatch: FP32 Q4 staging, BF16 Q4 routing and dense A/B passed");
}
"""



@pytest.fixture
def wave_compiler(tmp_path):
    import shutil

    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("Linux host compiler unavailable")
    backend = stage.ROOT / stage.BACKEND
    stub = tmp_path / "hip"
    stub.mkdir()
    (stub / "hip_fp16.h").touch()
    header = _HOST_HIP.replace(",threadIdx;", "; inline thread_local dim3 threadIdx;")
    header = header[:header.index("inline void __syncthreads")] + _WAVES + header[
        header.index("template<class T> T __shfl_down"):
    ]
    (stub / "hip_runtime.h").write_text(header)
    return [compiler, "-std=c++17", "-pthread", "-fno-strict-aliasing", "-ffp-contract=off",
            "-I", tmp_path, "-I", backend, "-x", "c++", "-"]


def test_gqa_cta_lds_cap(wave_compiler):
    source = """
#include "gfx942_kernels.hip"
auto kernel = &transformer::gqa_cta_split<HEADS, 8>;
"""
    for heads in (4, 8):
        result = subprocess.run(
            [*wave_compiler, "-fsyntax-only", f"-DHEADS={heads}"],
            input=source, text=True, capture_output=True,
        )
        if heads == 4:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode != 0
            assert "static assertion failed: gqa_cta_split LDS exceeds 32 KiB cap" in result.stderr


def test_gqa_wave64_decode(tmp_path, wave_compiler):
    """Compare actual Wave64 producers and the 528-byte reducer with the FP32 oracle."""
    from selkie.lower.gqa_flash_decode import OnlineLSEState, flash_decode_split_fp32, merge_partials_ascending
    from selkie.numeric import bf16_fence_np

    check = tmp_path / "decode"
    subprocess.run([*wave_compiler, "-O1", "-o", check], input=_HOST_GQA, text=True, check=True)

    def bits(x):
        return (bf16_fence_np(x).view(np.uint32) >> 16).astype(np.uint16)

    rng = np.random.default_rng(44)
    for start in (-1, 8, 9, 2, 7):
        end = start + 1 if 0 <= start < 8 else 0
        splits = 32 if end else 8
        q = bf16_fence_np(rng.normal(size=(1, 1, 4, 128)))
        k, v = bf16_fence_np(rng.normal(size=(2, 1, 8, 1, 128)))
        k[:, end:] = v[:, end:] = np.nan
        if not end:
            q.fill(np.nan)
        expected = bits(flash_decode_split_fp32(q, k, v, split_k=splits, seq_len=end))
        if not end:
            assert not expected.any()
        raw = subprocess.check_output(
            [check, "decode", str(start), str(splits)],
            input=b"".join(bits(x).tobytes() for x in (q, k, v)), timeout=60,
        )
        # Both producers with and without splitting, then the eight-wave CTA.
        actual = np.frombuffer(raw, np.uint16).reshape(5, 4, 128)
        assert np.all((actual & 0x7f80) != 0x7f80)
        np.testing.assert_array_equal(actual, np.broadcast_to(expected.reshape(4, 128), actual.shape))

    def reduce(records):
        raw = subprocess.check_output([check, "reduce", str(len(records))], input=records.tobytes(), timeout=30)
        return np.frombuffer(raw, np.uint16)

    def reference(records):
        states = [OnlineLSEState(row[0], row[1], row[4:]) for row in records]
        return merge_partials_ascending(states)[0]

    records = np.zeros((9, 132), np.float32)
    records[:, 1] = 1
    records[:, 4:] = np.array([1, 2**-25, 0, 0, 0, 0, 0, 0, -1])[:, None]
    canonical = reference(records)
    assert not canonical.view(np.uint32).any()
    np.testing.assert_array_equal(reduce(records), bits(canonical))

    records = rng.normal(size=(37, 132)).astype(np.float32)
    records[:, 1] = rng.uniform(1, 8, len(records))
    records[:, 2:4] = 0
    expected = bits(reference(records))
    np.testing.assert_array_equal(reduce(records), expected)
    # Invalid statistics must be rejected before touching the poisoned values.
    bad = np.full((6, 132), np.nan, np.float32)
    bad[:, :2] = [(0, np.nan), (0, np.inf), (0, -1), (-np.inf, 1), (np.inf, 1), (np.nan, 1)]
    np.testing.assert_array_equal(reduce(np.vstack((bad, records, bad))), expected)


def test_hip_grouped_rope_and_causal_slots(tmp_path, wave_compiler):
    """Run rectangular sub-batches of ragged requests, then one cursor-driven decode."""
    from selkie.numeric import bf16_fence_np

    check = tmp_path / "slots"
    subprocess.run([*wave_compiler, "-O1", "-o", check], input=_HOST_GQA, text=True, check=True)
    rng = np.random.default_rng(49)
    for batch in (4, 16):
        lengths = np.resize([3, 2, 2, 3], batch)
        inputs = bf16_fence_np(rng.normal(size=(3, batch, 4, 128)))
        for t in np.unique(lengths):
            rows = np.flatnonzero(lengths == t)
            x = inputs[:, rows, :t+1]
            data = (x.view(np.uint32) >> 16).astype(np.uint16)
            raw = subprocess.check_output([check, "slots", str(len(rows)), str(t)],
                                          input=data.tobytes(), timeout=60)
            got = real.bf16_to_fp32(np.frombuffer(raw, np.uint16)).reshape(4, len(rows), t+1, 128)
            q, k, v = x.astype(np.float64)
            angle = np.arange(t+1)[:, None] * 1e6 ** (-np.arange(64) / 64)
            for src, actual in zip((q, k), got[:2]):
                lo, hi = np.split(src, 2, axis=-1)
                rotated = np.concatenate([lo*np.cos(angle) - hi*np.sin(angle),
                                          hi*np.cos(angle) + lo*np.sin(angle)], axis=-1)
                np.testing.assert_allclose(actual, rotated, rtol=.004, atol=1e-6)
            np.testing.assert_array_equal(got[2], v)
            q, k = got[:2].astype(np.float64)
            scores = q @ k.swapaxes(-2, -1) / np.sqrt(128)
            scores[:, *np.triu_indices(t+1, 1)] = -np.inf
            prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
            expected = (prob / prob.sum(axis=-1, keepdims=True)) @ v
            np.testing.assert_allclose(got[3], expected, rtol=.004, atol=2e-6)


_HOST_GQA = r"""
#include "gfx942_kernels.hip"
#include <climits>
using namespace transformer;
using std::vector;
static_assert(33 * sizeof(float4) == 528);

template<class T> void read_input(vector<T> &data){
    assert(fread(data.data(),sizeof(T),data.size(),stdin)==data.size());
}
void output(const vector<u64> &y){
    assert(fwrite(y.data(),sizeof(u64),y.size(),stdout)==y.size());
}
void reduce_heads(const vector<float4> &tmp, int heads, int splits){
    vector<u64> y(32*heads,~u64(0));
    for(int h=0;h<heads;++h)
        run(64,[&]{attn_reduce(tmp.data(),y.data(),splits);},h,0,heads);
    output(y);
}
int main(int argc,char **argv){
    if(!strcmp(argv[1],"slots")){
        int b=atoi(argv[2]), t=atoi(argv[3]), cap=t+2, cursor=t-1;
        int count=b*(t+1)*32;
        vector<u64> inputs(3*count),result(4*count),kc(b*cap*32,~u64(0)),vc=kc;
        read_input(inputs);
        auto vec=[](u64 *p){return reinterpret_cast<uint4*>(p);};
        auto bits=[](u64 *p){return reinterpret_cast<bf*>(p);};
        for(int pass=0;pass<2;pass++){
            int len=pass ? 1 : t;
            Context ctx{len,1,1,cap,0,pass ? &cursor : nullptr};
            vector<u64> q(b*len*32),k(q.size()),v(q.size()),y(q.size());
            for(int r=0;r<b;r++){
                int src=(r*(t+1)+pass*t)*32;
                for(auto dst : {&q,&k,&v}){
                    std::copy_n(inputs.data()+src,len*32,dst->data()+r*len*32);
                    src+=count;
                }
            }
            for(int row=0;row<b*len;row++) for(int head=0;head<2;head++){
                blockIdx=dim3(head,row,0);
                for(int lane=0;lane<64;lane++){
                    threadIdx.x=lane;
                    rotate<false>(bits(q.data()),bits(k.data()),bits(v.data()),nullptr,nullptr,
                                  bits(kc.data()),bits(vc.data()),ctx,1e6f,1e-6f);
                }
            }
            auto attn=pass ? attn_split_v2<1> : attn_split<1>;
            for(int row=0;row<b*len;row++) run(64,[&]{
                attn(vec(q.data()),vec(kc.data()),vec(vc.data()),y.data(),nullptr,ctx,1);
            },row,0,b*len);
            vector<Chunk> tmp(b);
            vector<int> out(b,-1),tokens(b,-1);
            for(int r=0;r<b;r++){
                int dst=(r*(t+1)+pass*t)*32;
                std::copy_n(q.data()+r*len*32,len*32,result.data()+dst);
                std::copy_n(y.data()+r*len*32,len*32,result.data()+3*count+dst);
                tmp[r]={{1.f,11+r},0};
                run(64,[&]{advance(tmp.data(),out.data(),tokens.data(),&cursor,nullptr,1);},r,0,b);
                assert(tokens[r]==11+r && out[r]==tokens[r]);
            }
            assert(cursor==t+pass);
        }
        int dst=count;
        for(auto cache : {&kc,&vc}) for(int r=0;r<b;r++){
            auto p=cache->data()+r*cap*32;
            std::copy_n(p,(t+1)*32,result.data()+dst);
            dst+=(t+1)*32;
            for(int i=(t+1)*32;i<cap*32;i++) assert(p[i]==~u64(0));
        }
        output(result);
        return 0;
    }
    if(!strcmp(argv[1],"reduce")){
        int splits=atoi(argv[2]);
        vector<float4> tmp(33*splits);
        read_input(tmp);
        reduce_heads(tmp,1,splits);
        return 0;
    }
    Context bounds{4,4,1,2,0,nullptr};
    assert(bounds.position(-1)==-1 && bounds.position(1)==1 && bounds.position(3)==-1);
    bounds.capacity=INT_MAX;
    bounds.base=INT_MAX-1;
    assert(bounds.position(0)==INT_MAX-1 && bounds.position(3)==-1);
    bounds.tokens=0;
    assert(bounds.position(0)==-1);
    const float4 poison{NAN,NAN,NAN,NAN};
    for(float m : {0.f,-1.f,INFINITY,NAN}) assert(normalized_pack(poison,m)==0);

    int start=atoi(argv[2]), splits=atoi(argv[3]);
    int end=start>=0 && start<8 ? start+1 : 0;
    Context ctx{1,4,1,8,0,&start};
    assert(ctx.position(0)==end-1);
    vector<uint4> q(4*16), k(8*16), v(8*16);
    read_input(q);
    read_input(k);
    read_input(v);
    const float4 identity{-INFINITY,0.f,0.f,0.f};
    const float4 zero{};
    for(auto producer : {attn_split<4>,attn_split_v2<4>}){
        vector<u64> y(4*32,~u64(0));
        run(64,[&]{producer(q.data(),k.data(),v.data(),y.data(),nullptr,ctx,1);});
        output(y);
        vector<float4> tmp(4*splits*33,poison);
        for(int s=0;s<splits;++s){
            bool empty=end*s/splits==end*(s+1)/splits;
            run(64,[&]{
                // A null query also catches speculative reads on empty tail splits.
                producer(empty && end ? nullptr : q.data(),k.data(),v.data(),nullptr,tmp.data(),ctx,splits);
            },0,s,1,splits);
            for(int h=0;h<4;++h){
                auto src=tmp.data()+(h*splits+s)*33;
                if(empty){
                    assert(!memcmp(src,&identity,sizeof(float4)));
                    for(int i=1;i<33;++i){
                        assert(!memcmp(src+i,&zero,sizeof(float4)));
                        src[i]=poison;
                    }
                } else {
                    assert(isfinite(src[0].x) && src[0].y==1.f && !src[0].z && !src[0].w);
                }
            }
        }
        reduce_heads(tmp,4,splits);
    }
    vector<u64> y(4*32,~u64(0));
    run(512,[&]{gqa_cta_split<4,8>(q.data(),k.data(),v.data(),y.data(),ctx);});
    output(y);
}
"""


def test_pass5_host_math(tmp_path, wave_compiler):
    """Run actual kernel bodies with CPU wave shuffles and software BF16 MFMA."""
    backend = stage.ROOT / stage.BACKEND
    source = (backend / "gfx942_kernels.hip").read_text()
    # Replace only the no-op host arm of the matrix intrinsic.
    marker = "#else\n    return c;\n#endif"
    assert source.count(marker) == 1
    source = source.replace(marker, "#else\n    if constexpr (F == BF16) return host_mma(a,b,c);\n"
                                    "    return c;\n#endif")
    check = tmp_path / "math"
    subprocess.run(
        [*wave_compiler, "-O1", "-no-pie", "-fsanitize=address,undefined",
         "-fno-sanitize-recover=all", "-o", check],
        input=source + _HOST_MATH, text=True, check=True,
    )
    env = os.environ.copy()
    if not Path(f"/proc/{os.getpid()}/task").is_dir():
        # LeakSanitizer needs the numeric task directory to suspend other threads.
        env["LSAN_OPTIONS"] = env.get("LSAN_OPTIONS", "") + ":detect_leaks=0"
    subprocess.run([check], check=True, timeout=120, env=env)


_WAVES = r"""
#include <cassert>
#include <algorithm>
#include <thread>
#include <pthread.h>

struct Barrier {
    pthread_barrier_t state;
    explicit Barrier(int n) { assert(!pthread_barrier_init(&state,nullptr,n)); }
    ~Barrier() { pthread_barrier_destroy(&state); }
    void wait() { pthread_barrier_wait(&state); }
};
template<int N> struct FixedBarrier : Barrier { FixedBarrier():Barrier(N){} };
inline FixedBarrier<64> waves[8];
inline FixedBarrier<32> halves[16];
inline FixedBarrier<16> groups[32];
inline Barrier cta(256), large_cta(512);
inline void __syncthreads(){(blockDim.x==512 ? large_cta : cta).wait();}
inline uint64_t __ballot(bool b){
    static bool slots[512];
    int i=threadIdx.x;
    slots[i]=b;
    waves[i/64].wait();
    uint64_t mask=0;
    for(int j=0;j<64;++j) mask |= uint64_t(slots[i/64*64+j])<<j;
    waves[i/64].wait();
    return mask;
}
template<class T> T __shfl(T x,int src,int width) {
    static T slots[512];
    int i=threadIdx.x;
    Barrier &sync=width==64 ? static_cast<Barrier&>(waves[i/64]) :
                  width==32 ? static_cast<Barrier&>(halves[i/32]) : groups[i/16];
    slots[i]=x;
    sync.wait();
    T y=slots[i/width*width+src];
    sync.wait();
    return y;
}
template<class T> T __shfl_xor(T x,int mask,int width){
    return __shfl(x,(threadIdx.x%width)^mask,width);
}
inline float unpack_one(uint64_t x,int j){return __uint_as_float(unsigned(x>>(16*j))<<16);}
template<class V> V host_mma(uint64_t a,uint64_t b,V c) {
    static uint64_t left[512],right[512];
    int i=threadIdx.x, base=i/64*64, lane=i%64;
    left[i]=a; right[i]=b;
    waves[i/64].wait();
    for(int r=0;r<4;++r) for(int h=0;h<4;++h) for(int j=0;j<4;++j){
        float x=unpack_one(left[base+16*h+lane/16*4+r],j);
        float y=unpack_one(right[base+16*h+lane%16],j);
        c[r]=fmaf(x,y,c[r]);
    }
    waves[i/64].wait();
    return c;
}

template<class Fn> void run(int threads,Fn fn,int bx=0,int by=0,int nx=1,int ny=1,int bz=0){
    blockIdx=dim3(bx,by,bz); gridDim=dim3(nx,ny); blockDim=dim3(threads);
    std::vector<std::thread> workers;
    for(int t=0;t<threads;t++) workers.emplace_back([&,t]{threadIdx=dim3(t,0,0); fn();});
    for(auto &worker:workers) worker.join();
}
"""


_HOST_MATH = r"""
using namespace transformer;
using std::vector;
using B = vector<bf>;
uint4 *vec(B &x){return reinterpret_cast<uint4*>(x.data());}
u64 *frag(B &x){return reinterpret_cast<u64*>(x.data());}
B input(int size,int seed){
    B x(size);
    for(int i=0;i<size;i++) x[i]=mat_bf16((int(mix_bits(i,seed)%31)-15)/32.f);
    return x;
}
struct Weights {
    vector<u32> data;
    vector<Q4Params<__half>> meta;
    Weights(int size,int seed):data(size/8),meta(size/64) {
        for(unsigned i=0;i<data.size();++i) data[i]=mix_bits(i,seed);
        for(unsigned i=0;i<meta.size();++i)
            meta[i]={__half((1+i%3)/64.f),__half(-(1+int(i%5))/32.f)};
    }
    HalfPanel panel(){return {reinterpret_cast<uint4*>(data.data()),
                               reinterpret_cast<__half*>(meta.data()),nullptr};}
    float at(int i) {
        auto p=meta[i/64];
        return mat_f32(mat_bf16(fmaf(float(data[i/8]>>(4*(i%8))&15),float(p.scale),float(p.offset))));
    }
    float dot(const B &x,int row,int col,int k){
        float s=0;
        for(int j=0;j<k;j++) s+=mat_f32(x[row*k+j])*at(col*k+j);
        return s;
    }
};

template<int BM,int BN> void projection(int m,int n,int k,int splits=1){
    B x=input(m*k,1), residual=input(m*n,2), y(m*n,0xffff);
    Weights w(n*k,3);
    vector<float> partial(m*n*splits);
    for(int part=0;part<splits;++part)
        run(256,[&]{
            q4_g64_mfma_gemm<BM,BN,true>(vec(x),w.panel(),
                splits>1 ? (void*)partial.data() : (void*)y.data(),
                splits>1 ? nullptr : residual.data(),m,n,k,splits==1,splits);
        },0,part,1,splits);
    if(splits>1) for(int i=0;i<m*n+256;++i){
        blockIdx.x=i/256;threadIdx.x=i%256;
        q4_split_reduce(partial.data(),y.data(),residual.data(),m*n,splits,true);
    }
    for(int i=0;i<m*n;i++)
        assert(y[i]==mat_bf16(w.dot(x,i/n,i%n,k)+mat_f32(residual[i])));
}

template<int BM> void fused(){
    int m=BM-1,k=192,n=29;
    B x=input(m*k,4), y(m*n);
    Weights g(n*k,1),u(n*k,2);
    run(256,[&]{q4_g64_mfma_dual<BM>(vec(x),g.panel(),u.panel(),y.data(),m,n,k);});
    for(int i=0;i<m*n;++i){
        float a=mat_f32(mat_bf16(g.dot(x,i/n,i%n,k)));
        float b=mat_f32(mat_bf16(u.dot(x,i/n,i%n,k)));
        assert(y[i]==mat_bf16(gated(a,b)));
    }
    Weights q(32*k,10),key(16*k,11),v(16*k,12);
    B yq(m*32),yk(m*16),yv(m*16);
    for(int i=0;i<4;i++) run(256,[&]{
        q4_g64_mfma_qkv<BM>(vec(x),q.panel(),key.panel(),v.panel(),yq.data(),yk.data(),yv.data(),
                             m,32,16,k);
    },i,0,4);
    for(int i=0;i<m*32;i++) assert(yq[i]==mat_bf16(q.dot(x,i/32,i%32,k)));
    for(int i=0;i<m*16;i++){
        assert(yk[i]==mat_bf16(key.dot(x,i/16,i%16,k)));
        assert(yv[i]==mat_bf16(v.dot(x,i/16,i%16,k)));
    }
}

template<int BM,int BN=128> void head(){
    int m=BM-1,k=96,n=BN;
    B x=input(m*k,4), w=input(n*k,5), y(m*n), res=input(m*n,7);
    vector<float> z(m*n), add(m*n,.125f);
    run(256,[&]{bf16_mfma_gemm_smallm<BM,BN>(vec(x),vec(w),z.data(),add.data(),m,n,k,false);});
    run(256,[&]{bf16_mfma_gemm_smallm<BM,BN>(vec(x),vec(w),y.data(),res.data(),m,n,k,true);});
    for(int i=0;i<m*n;i++){
        float s=0;
        for(int j=0;j<k;j++) s+=mat_f32(x[i/n*k+j])*mat_f32(w[i%n*k+j]);
        assert(z[i]==s+add[i] && y[i]==mat_bf16(s+mat_f32(res[i])));
    }
}

template<int Rows,bool Dual> void columns(int m){
    int k=2112,n=7;
    B x=input(m*k,3);
    Weights a(n*k,7),b(n*k,11);
    vector<float> ref(n*m), y(n*m);
    for(int i=0;i<2;i++) run(256,[&]{
        q4_vec_v2<Rows,Dual,true>(x.data(),a.panel(),b.panel(),ref.data(),nullptr,m,n,k,false);
    },i,0,2);
    if constexpr (Rows == 1) {
        run(256,[&]{
            q4_vec_2col<Rows,Dual,true>(x.data(),a.panel(),b.panel(),y.data(),nullptr,m,n,k,false);
        });
    } else for(int i=0;i<2;++i) run(256,[&]{
        q4_vec_v2<Rows,Dual,true,bf,__half,true>(
            x.data(),a.panel(),b.panel(),y.data(),nullptr,m,n,k,false);
    },i,0,2);
    assert(!memcmp(ref.data(),y.data(),y.size()*sizeof(float)));
}

template<int Width,int Cols> void decode_four(){
    // Cross a full K stripe and leave partially populated Q, K and V blocks.
    constexpr int k=2112,n=Cols==2 ? 6 : 3,nk=1;
    B x=input(4*k,4),res=input(4*n,5),y(4*n),dual(4*n),q(4*n),key(4*nk),v(4*nk);
    Weights a(n*k,7),b(n*k,11),c(nk*k,19);
    vector<float> logits(4*n,NAN);
    run(256,[&]{
        q4_g64_gemv_m4<Width,Cols,true>(x.data(),a.panel(),logits.data(),nullptr,n,k,k/32,false);
        q4_g64_gemv_m4<Width,Cols,false>(x.data(),a.panel(),y.data(),res.data(),n,k,k/32,true);
        q4_g64_gemv_dual_m4<Width,Cols,true>(x.data(),a.panel(),b.panel(),dual.data(),n,k);
    });
    for(int i=0;i<4*n;i++){
        float z=a.dot(x,i/n,i%n,k);
        assert(logits[i]==z && y[i]==mat_bf16(z+mat_f32(res[i])));
        assert(dual[i]==mat_bf16(gated(z,b.dot(x,i/n,i%n,k))));
    }
    if constexpr (Cols==1) {
        int grid=blocks(n,256/Width)+2*blocks(nk,256/Width);
        for(int bx=0;bx<grid;bx++) run(256,[&]{
            q4_g64_gemv_qkv_m4<Width,true>(x.data(),a.panel(),b.panel(),c.panel(),
                                            q.data(),key.data(),v.data(),n,nk,k);
        },bx,0,grid);
        for(int i=0;i<4*n;i++) assert(q[i]==mat_bf16(logits[i]));
        for(int i=0;i<4*nk;i++){
            assert(key[i]==mat_bf16(b.dot(x,i/nk,i%nk,k)));
            assert(v[i]==mat_bf16(c.dot(x,i/nk,i%nk,k)));
        }
    } else {
        B w=input(n*k,17);
        vector<float> ref(4*n,NAN);
        run(256,[&]{bf16_gemv_m4(vec(x),vec(w),logits.data(),n,k);});
        for(int bx=0;bx<2;bx++) run(256,[&]{
            bf16_gemv_vec<4>(x.data(),vec(w),ref.data(),nullptr,4,n,k,false);
        },bx,0,2);
        assert(logits==ref);
    }
}

void m4_split_math(){
    constexpr int n=6,count=4*n;
    for(int k : {4096,12288}) {
        B x=input(4*k,31),res=input(count,19),y(count);
        Weights a(n*k,13);
        for(int splits : {2,4}){
            vector<float> tmp(splits*count,NAN),out(count,NAN);
            for(int s=0;s<splits;s++) run(256,[&]{
                q4_g64_gemv_m4<64,2,true>(x.data(),a.panel(),tmp.data(),nullptr,
                                          n,k,k/(32*splits),false);
            },0,s,1,splits);
            blockIdx=dim3(0,0);
            for(int i=0;i<256;i++){
                threadIdx.x=i;
                q4_m4_split_reduce(tmp.data(),out.data(),nullptr,count,splits,false);
                q4_m4_split_reduce(tmp.data(),y.data(),res.data(),count,splits,true);
            }
            for(int i=0;i<count;i++){
                float expected=a.dot(x,i/n,i%n,k);
                assert(out[i]==expected && y[i]==mat_bf16(expected+mat_f32(res[i])));
            }
        }
    }
    // Distinguish ascending FP32 accumulation from a balanced reduction.
    float values[]={0x1p25f,1.f,-0x1p25f,1.f}, z=0;
    threadIdx.x=0;
    q4_m4_split_reduce(values,&z,nullptr,1,4,false);
    assert(z==1.f);
}

void m4_vs_single(){
    // Non-exact chains expose changes in FMA order that the dyadic fixtures miss.
    constexpr int k=4096,n=4,nk=2;
    B x=input(4*k,23),w=input(n*k,17),dual(4*n),q(4*n),key(4*nk),v(4*nk);
    for(unsigned i=0;i<x.size();i++) x[i]=mat_bf16(mat_f32(x[i])/(1+(i%37)));
    Weights a(n*k,1),b(n*k,2),c(nk*k,3);
    for(auto weights : {&a,&b,&c}) for(auto &meta : weights->meta){
        meta.scale=__half(float(meta.scale)*.197f);
        meta.offset=__half(float(meta.offset)*.431f);
    }
    vector<float> y(4*n),head(4*n),ref(n);
    B gate(n),rq(n),rk(nk),rv(nk);
    run(256,[&]{
        q4_g64_gemv_m4<64,2,true>(x.data(),a.panel(),y.data(),nullptr,n,k,k/32,false);
        q4_g64_gemv_dual_m4<64,2,false>(x.data(),a.panel(),b.panel(),dual.data(),n,k);
        bf16_gemv_m4(vec(x),vec(w),head.data(),n,k);
    });
    for(int bx=0;bx<3;bx++) run(256,[&]{
        q4_g64_gemv_qkv_m4<64,false>(x.data(),a.panel(),b.panel(),c.panel(),
                                     q.data(),key.data(),v.data(),n,nk,k);
    },bx,0,3);
    for(int r=0;r<4;r++){
        auto row=x.data()+r*k;
        run(256,[&]{
            q4_vec_2col<1,false,true>(row,a.panel(),a.panel(),ref.data(),nullptr,1,n,k,false);
            q4_vec_2col<1,true,true>(row,a.panel(),b.panel(),gate.data(),nullptr,1,n,k,true);
            q4_g64_gemv_qkv<1,true>(row,a.panel(),b.panel(),c.panel(),
                                    rq.data(),rk.data(),rv.data(),1,n,nk,k);
        });
        auto close_f = [](float x, float y) { return std::fabs(x - y) <= 2e-5f * (1.f + std::fabs(y)); };
        auto close_b = [&](uint16_t x, uint16_t y) { return close_f(mat_f32(x), mat_f32(y)); };
        for(int i=0;i<n;i++) assert(close_f(ref[i], y[r*n+i]));
        for(int i=0;i<n;i++) assert(close_b(gate[i], dual[r*n+i]));
        for(int i=0;i<n;i++) assert(close_b(rq[i], q[r*n+i]));
        for(int i=0;i<nk;i++) assert(close_b(rk[i], key[r*nk+i]));
        for(int i=0;i<nk;i++) assert(close_b(rv[i], v[r*nk+i]));
        run(256,[&]{bf16_gemv_vec<1>(row,vec(w),ref.data(),nullptr,1,n,k,false);});
        assert(std::equal(ref.begin(),ref.end(),head.begin()+r*n));
    }
}

template<bool Gate> void expert_math(){
    constexpr int n=8, k=192, e=4, top=2, routes=8;
    int ids[routes]={0,1,0,2,0,1,0,3};
    B x=input(k*(Gate ? routes/top : routes),19), active(n*routes);
    vector<float> xf(x.size()), out(n*routes,NAN), partial(n*routes,NAN);
    std::transform(x.begin(),x.end(),xf.begin(),mat_f32);
    Weights both(e*n*k*(Gate ? 2 : 1),5),w(e*n*k,7),up(e*n*k,9);
    for(int r=0;r<routes;r++){
        run(256,[&]{
            moe_stream_v2<Gate,true>(xf.data(),ids,both.panel(),out.data(),e,top,n,k,routes);
        },0,r,1,routes);
        run(256,[&]{
            experts<Gate,true,true>(x.data(),ids,w.panel(),up.panel(),
                Gate ? (void*)active.data() : (void*)partial.data(),e,top,n,k,routes);
        },0,r,1,routes);
    }
    for(int r=0;r<routes;r++) for(int c=0;c<n;c++){
        int row=Gate ? r/top : r, col=ids[r]*n+c, i=r*n+c;
        int combined=ids[r]*n*(Gate ? 2 : 1)+c;
        float a=both.dot(x,row,combined,k),b=w.dot(x,row,col,k);
        if constexpr(Gate){
            a=gated(a,both.dot(x,row,combined+n,k));
            assert(active[i]==mat_bf16(gated(b,up.dot(x,row,col,k))));
        } else assert(partial[i]==b);
        assert(out[i]==a);
    }
}

// Two nonzero codes in a [0,1] group. GEMV cancels 15*s - 15*s
// exactly. Rounding each operand for MFMA changes the eighth expert.
void q4_router_boundary(){
    constexpr int k=64, e=9, top=8;
    B x(16*k), single(k), four(4*k), many(16*k), w(e*k);
    Weights a(k*k,1);
    std::fill(a.data.begin(),a.data.end(),0);
    std::fill(a.meta.begin(),a.meta.end(),Q4Params<__half>{__half(1.f/15),0});
    a.data[0]=0xf1;
    a.data[k/8]=0xf00;
    for(int i=0;i<16;i++){
        x[i*k]=mat_bf16(15); x[i*k+1]=mat_bf16(-1); x[i*k+2]=mat_bf16(1);
    }
    for(int i=0;i<7;i++) w[i*k+1]=mat_bf16(1);
    w[7*k]=mat_bf16(1);
    run(256,[&]{
        q4_vec_2col<1,false,true>(x.data(),a.panel(),a.panel(),single.data(),nullptr,1,k,k,true);
        q4_g64_gemv_m4_flat<2,false,true>(vec(x),a.panel().words,a.meta.data(),
                                           nullptr,nullptr,four.data(),nullptr,k,k);
        q4_g64_mfma_gemm<16,16,true>(vec(x),a.panel(),many.data(),nullptr,16,k,k,true,1);
    });
    assert(!single[0] && !four[0] && mat_f32(many[0])==-1.f/256);
    for(auto src : {single.data(),four.data(),many.data()}){
        int ids[top]; float p[top];
        run(256,[&]{router(src,vec(w),ids,p,e,top,k,true,nullptr,nullptr,0,0);});
        assert(ids[7]==(src==many.data() ? 8 : 7));
    }
}

B moe_batch(int m){
    constexpr int k=64,e=12,top=8,n=8;
    int cursor=2, routes=m*top;
    B x=input(m*k,14), w=input(e*k,42), res=input(m*n,12), y(m*n);
    vector<int> ids(routes,-1),trace(8*routes,-1);
    vector<float> scores(m*e,NAN),p(routes,NAN),partial(routes*n,NAN);
    for(int r=0;r<m;r++){
        for(int j=0;j<e/4;j++) run(64,[&]{
            router_scores(x.data(),vec(w),scores.data(),e,k);
        },j,r,e/4,m);
        run(64,[&]{router_select(scores.data(),ids.data(),p.data(),e,top,true,
                                 trace.data(),&cursor,4,1);},r,0,m);
        vector<int> order;
        for(int j=0;j<e;j++){
            double dot=0;
            for(int i=0;i<k;i++) dot+=double(mat_f32(x[r*k+i]))*mat_f32(w[j*k+i]);
            assert(scores[r*e+j]==dot);
            order.push_back(j);
        }
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return scores[r*e+a]>scores[r*e+b];});
        double mass=0;
        for(int j=0;j<top;j++) mass+=std::exp(double(scores[r*e+order[j]]));
        for(int j=0;j<top;j++){
            int i=r*top+j;
            assert(ids[i]==order[j] && trace[6*routes+i]==ids[i]);
            assert(std::abs(p[i]-std::exp(double(scores[r*e+order[j]]))/mass)<1e-6);
        }
    }
    assert(std::count(trace.begin(),trace.end(),-1)==7*routes);
    // Exercise the first output tile of both projections with independent
    // inputs. Split the grid inside a ballot window, including a padded CTA.
    B active=input(routes*k,22),gate(routes*n,0xffff);
    Weights a(e*n*k,7),b(e*n*k,9);
    int height=routes/2+1;
    for(int i=0;i<2*height;i++) run(256,[&]{
        experts<true,true,true>(x.data(),ids.data(),a.panel(),b.panel(),gate.data(),e,top,n,k,routes);
        experts<false,true,true>(active.data(),ids.data(),a.panel(),{},partial.data(),e,top,n,k,routes);
    },0,i%height,1,height,i/height);
    for(int r=0;r<m;r++) for(int c=0;c<n;c++){
        blockIdx=dim3(0,r%2,r/2); gridDim=dim3(1,2); threadIdx.x=c;
        combine(partial.data(),p.data(),y.data(),res.data(),top,n,m);
        double sum=mat_f32(res[r*n+c]);
        for(int j=0;j<top;j++){
            int i=r*top+j, col=ids[i]*n+c;
            assert(gate[i*n+c]==mat_bf16(gated(a.dot(x,r,col,k),b.dot(x,r,col,k))));
            double down=a.dot(active,i,col,k);
            assert(partial[i*n+c]==down);
            sum+=p[i]*down;
        }
        assert(std::abs(mat_f32(y[r*n+c])-sum)<=.004*std::abs(sum)+1e-6);
    }
    return B(y.begin(),y.begin()+n);
}

template<int Count> void pointwise(int n=Count*2048){
    B x=input(n,3),w=input(n,10),y(n);
    run(256,[&]{norm_vec<Count>(vec(x),vec(w),vec(y),1e-6f,n/8);});
    double sum=0;
    for(bf a:x) sum+=mat_f32(a)*mat_f32(a);
    float scale=rsqrtf(float(sum/n)+1e-6f);
    for(int i=0;i<n;i++) assert(y[i]==mat_bf16(mat_f32(x[i])*scale*mat_f32(w[i])));
    Weights a(n,3);
    for(int i=0;i<n/8+8;i++){
        threadIdx.x=i%256; blockIdx.x=i/256;
        silu_mul_vec(vec(x),vec(w),vec(y),n/8);
    }
    for(int i=0;i<n;i++) assert(y[i]==mat_bf16(gated(mat_f32(x[i]),mat_f32(w[i]))));
    for(int i=0;i<n/8+8;i++){
        threadIdx.x=i%256; blockIdx.x=i/256;
        dequantize_q4_g64_to_bf16_vec(a.data.data(),a.meta.data(),vec(y),n/8);
    }
    for(int i=0;i<n;i++) assert(mat_f32(y[i])==a.at(i));
    for(unsigned word=0;word<65536;word++){
        float s=.0173f,z=-.0432f;
        u64 bits=q4_b_frag(word,s,z);
        for(int j=0;j<4;j++) assert(bf(bits>>(16*j))==mat_bf16(fmaf(float(word>>(4*j)&15),s,z)));
    }
}

void routing(int e,bool tied,bool renorm){
    int k=192,top=8,cursor=1;
    B x=input(k,6),w=input(e*k,5);
    if(tied) std::fill(w.begin(),w.end(),0);
    vector<int> ids(top),ref(top),trace(32,-1),expected(32,-1);
    vector<float> p(top),gold(top),scores(e);
    run(256,[&]{router(x.data(),vec(w),ref.data(),gold.data(),e,top,k,renorm,
                       expected.data(),&cursor,2,1);});
    for(int i=0;i<(e+3)/4;i++) run(64,[&]{router_scores(x.data(),vec(w),scores.data(),e,k);},i);
    run(64,[&]{router_select(scores.data(),ids.data(),p.data(),e,top,renorm,
                             trace.data(),&cursor,2,1);});
    assert(ids==ref && trace==expected && !memcmp(p.data(),gold.data(),top*sizeof(float)));
    if(tied) for(int i=0;i<top;i++) assert(ids[i]==i);
}

template<int H> void attention_math(int tokens,int past,int splits,bool prefill){
    int cap=tokens+past;
    B q=input(tokens*H*128,9),k=input(cap*128,11),v=input(cap*128,17),y(q.size(),0xffff);
    Context ctx{tokens,H,1,cap,past,nullptr};
    if(prefill){
        // One head in the second CTA tile tests both head and query-row offsets.
        for(int tile=0;tile<(tokens+63)/64;tile++)
            run(256,[&]{gqa_prefill_attn_bf16(frag(q),vec(k),frag(v),frag(y),ctx);},
                tile*H+H-1,0,H*((tokens+63)/64));
    } else {
        vector<float4> tmp(splits*H*33);
        for(int i=0;i<splits;i++) run(64,[&]{
            attn_split_v2<H>(vec(q),vec(k),vec(v),frag(y),tmp.data(),ctx,splits);
        },0,i,1,splits);
        if(splits>1) for(int h=0;h<H;h++)
            run(64,[&]{attn_reduce(tmp.data(),frag(y),splits);},h,0,H);
    }
    for(int row=0;row<tokens;row++) for(int h=prefill?H-1:0;h<H;h++){
        int off=(row*H+h)*128;
        double mass=0,acc[128]={};
        for(int t=0;t<=past+row;t++){
            double dot=0;
            for(int j=0;j<128;j++) dot+=double(mat_f32(q[off+j]))*mat_f32(k[t*128+j]);
            double p=std::exp(dot/std::sqrt(128.));
            mass+=p;
            for(int j=0;j<128;j++) acc[j]+=p*mat_f32(v[t*128+j]);
        }
        for(int j=0;j<128;j++){
            double expected=acc[j]/mass;
            assert(std::abs(mat_f32(y[off+j])-expected)<=.004*std::abs(expected)+5e-6);
        }
    }
}

template<int BK> void dense_banks(){
    for(int row=0;row<16;row++) for(int f=0;f<BK/4;f++){
        unsigned read=0,write=0;
        for(int l=0;l<16;l++){
            int t=(row*(BK/8)+f/2)/16*16+l;
            int i=dense_slot<BK>(l,f),j=dense_slot<BK>(t/(BK/8),2*(t%(BK/8))+f%2);
            assert(i>=0 && i<4*BK && j>=0 && j<4*BK);
            read|=3u<<(2*(i%16)); write|=3u<<(2*(j%16));
        }
        assert(read==~0u && write==~0u);
    }
}

template<int BN,int Panels,int Loaders> void staged_banks(){
    using T=Q4Tile<64,BN,Panels>;
    static_assert(T::Loaders==Loaders && sizeof(typename T::Storage)<=32768);
    constexpr int F=Loaders/8;
    vector<int> written(BN*Panels*T::BK/4);
    for(int first=0;first<256;first+=16) for(int j=0;j<F;j++){
        unsigned mask=0;
        for(int tid=first;tid<first+16;tid++){
            int v=T::vector_id(tid), t=tid%64/Loaders*F+j;
            int slot=strip_b_slot<T::BK,BN,Panels>(v/T::V,8*(v%T::V)+t);
            assert(++written.at(slot)==1);
            mask|=3u<<(2*(slot%16));
        }
        assert(mask==~0u);
    }
    for(int first=0;first<BN*Panels;first+=16) for(int t=0;t<T::BK/4;t++){
        unsigned mask=0;
        for(int r=first;r<first+16;r++){
            int slot=strip_b_slot<T::BK,BN,Panels>(r,t);
            assert(written.at(slot)==1);
            mask|=3u<<(2*(slot%16));
        }
        assert(mask==~0u);
    }
}

int main(){
    dense_banks<32>(); dense_banks<64>(); dense_banks<128>(); dense_banks<256>(); dense_banks<512>();
    staged_banks<16,1,8>(); staged_banks<32,1,16>(); staged_banks<64,1,32>();
    staged_banks<32,2,32>(); staged_banks<128,1,32>();
    for(int n:{1,3,8,17,128,384,1187}){
        gridDim.x=n;
        vector<int> seen(n);
        for(int i=0;i<n;i++){blockIdx.x=i; assert(++seen.at(xcd_column())==1);}
    }
    projection<16,16>(4,15,1088); projection<16,32>(16,31,576);
    projection<64,16>(61,13,320); projection<64,32>(64,32,320);
    projection<64,64>(63,61,192); projection<64,128>(62,127,192);
    projection<16,32>(16,31,768,4); projection<64,32>(64,29,768,4);
    fused<16>(); fused<64>(); head<16>(); head<64>(); head<64,64>();
    expert_math<true>(); expert_math<false>();
    columns<1,false>(1); columns<1,true>(1); columns<4,false>(3); columns<4,true>(4);
    decode_four<64,1>(); decode_four<64,2>(); decode_four<32,1>();
    m4_split_math(); m4_vs_single();
    pointwise<1>(); pointwise<2>(); pointwise<1>(192); pointwise<2>(3136);
    routing(128,false,true); routing(69,true,false);
    q4_router_boundary();
    auto solo=moe_batch(1);
    for(int m : {4,16}) assert(moe_batch(m)==solo);
    attention_math<1>(1,74,1,false); attention_math<2>(1,57,3,false);
    attention_math<1>(1,3,7,false); attention_math<2>(1,8,1,false);
    attention_math<4>(1,30,1,false); attention_math<8>(1,12,3,false);
    attention_math<4>(1,2,5,false); attention_math<4>(67,0,1,true);
    attention_math<8>(17,5,1,true);
    puts("Pass 5 host math, ragged bounds, wave routing and LDS phases passed");
}
"""
