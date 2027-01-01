from copy import deepcopy
import importlib
import json
import subprocess
import sys

import pytest

from selkie._audit import reserved_identifier
from selkie.jit import policy

cert, check, regen, spec = (importlib.import_module("tools.w59." + name)
                           for name in ("cert", "check", "regen", "spec"))


def command(module, *args, **kw):
    return subprocess.run([sys.executable, "-m", "tools.w59." + module, *args],
                          cwd=spec.ROOT, text=True, capture_output=True, **kw)


def test_regeneration():
    result = command("regen", "--target", "auto", "--check")
    assert result.returncode == 0, result.stderr
    for target in spec.TARGETS:
        header = (spec.JIT / "generated" / f"{target}_stencils_gen.hpp").read_text()
        assert "#if " + regen.GUARDS[target] in header
        assert "PENDING_TARGET_REGEN = false" in header and "stencil_count = 5" in header
        if target != "linux_aarch64":
            assert "#define SJ_HAS_GENERATED_STENCILS 1" in header
    for size, count in [(0, 1), (2049, 0), (2048, 17)]:
        with pytest.raises(ValueError):
            spec.check_limits(size, count)
    spec.check_limits(2048, 16)
    with pytest.raises(ValueError):
        regen.markers(bytes.fromhex("5f2403d501208b52222bb672c0035fd6"), 1)


def test_all_headers_stitch(tmp_path):
    # Stitch is ISA-independent. Check every foreign image without executing it.
    source = ['#include "stitch.hpp"', '#include <cassert>']
    calls = []
    for target in spec.TARGETS:
        header = (spec.JIT / "generated" / f"{target}_stencils_gen.hpp").read_text()
        body = header.split("namespace sj_generated {", 1)[1].split("}  // namespace", 1)[0]
        source.append(f"namespace {target} {{" + body + "}")
        for name, count in spec.MARKERS.items():
            calls.append(f"check({target}::{name}_loop, {count});")
    source.append(r"""
void check(SjStencil image, unsigned count) {
    uint64_t values[SJ_MAX_VALUES]{1, 2, 3, 4};
    uint8_t out[SJ_MAX_CODE_BYTES];
    assert(sj::stitch(image, values, out, 4096) == SJ_OK);
    unsigned seen = 0;
    for (unsigned i = 0; i < image.hole_count; ++i) {
        auto h = image.holes[i];
        if (h.kind >= SJ_A64_BRANCH26) continue;
        assert(h.value_index < count && !(seen & (1u << h.value_index)));
        seen |= 1u << h.value_index;
        if (image.isa == SJ_ISA_X86_64) {
            assert(h.kind == SJ_X86_IMM32);
            assert(sj::word(image.bytes + h.offset) == 0xb1595900u + h.value_index);
            assert(sj::word(out + h.offset) == values[h.value_index]);
            // Force the fallback decoder with a preceding XORPS.
            uint8_t bytes[SJ_MAX_CODE_BYTES]{0xf3, 15, 30, 250, 15, 87, 192};
            assert(image.size + 3 <= sizeof bytes);
            std::memcpy(bytes + 7, image.bytes + 4, image.size - 4);
            h.offset += 3;
            SjStencil copy{bytes, &h, image.size + 3, 1, image.isa, image.flags};
            assert(sj::x86_check_mov_imm32(bytes, copy.size, h.offset) < 0);
            assert(sj::stitch(copy, values, out, 4096) == SJ_OK);
            assert(sj::word(out + h.offset) == values[h.value_index]);
            assert(sj::stitch(image, values, out, 4096) == SJ_OK);
        } else {
            assert(h.kind == SJ_A64_MOV32);
            assert(((sj::word(out + h.offset) >> 5) & 65535) == values[h.value_index]);
        }
    }
    assert(seen == (1u << count) - 1);
}
""")
    source.append("int main() {" + "\n".join(calls) + "}")
    exe = tmp_path / "stitch"
    subprocess.run([*regen.compiler(spec.host_target()), "-std=c++20", "-Wall", "-Wextra", "-Werror",
                    "-I", spec.JIT, "-x", "c++", "-", "-o", exe],
                   text=True, input="\n".join(source), check=True)
    subprocess.run([exe], check=True)


def test_allowlist():
    assert not (check.A & check.B)
    assert len(check.B) == 25
    for owner, allowed in (("a", check.A), ("b", check.B), ("merged", check.A | check.B)):
        assert command("check", "paths", "--owner", owner, input="\n".join(allowed)).returncode == 0
    for path in ("selkie/serve/engine.py", "selkie/jit/abi.h", "tools/w59/../w59/cert.py",
                 "selkie/backends/example.py", "selkie/cli.py"):
        assert command("check", "paths", "--owner", "b", input=path).returncode != 0


@pytest.fixture(scope="module")
def receipt(tmp_path_factory):
    path = tmp_path_factory.mktemp("w59") / "reports" / "receipt.json"
    result = command("cert", "--suite", "all", "--warmup", "4", "--rounds", "15",
                     "--batch", "64", "--stress-calls", "100000", "--stress-swaps", "1000",
                     "--stress-readers", "4", "--output", str(path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert command("check", "receipts", str(path)).returncode == 0
    return json.loads(path.read_text())


def test_schema(receipt, monkeypatch, tmp_path):
    assert cert.validate_receipt(receipt)
    kw = dict(target=spec.host_target(), op="fused", shape=(4096,))
    assert policy.validate_receipt(receipt, **kw)
    assert not policy.validate_receipt(receipt, **kw, compiler="different compiler")
    assert not policy.validate_receipt(receipt, **kw, features=[])
    assert not policy.validate_receipt(receipt, **dict(kw, shape=(2048,)))
    assert receipt["negative"]["forced_aot"]
    assert receipt["runtime_mode"] == "real_runtime"
    p = receipt["probe"]
    assert p["method"] in ("memfd", "map_jit") if p["available"] else p["method"] == "none"
    stress = receipt["stress"]
    assert (stress["calls"], stress["swaps"], stress["readers"]) == (100000, 1000, 4)
    assert 0 <= stress["p50_us"] <= stress["p95_us"] <= stress["max_us"]
    real = tmp_path / "real.json"
    real.write_text(json.dumps(receipt))
    monkeypatch.setenv("SELKIE_W59_RECEIPT", str(real))
    for case in receipt["cases"]:
        enabled = policy.certified(case["op"], case["shape"], case["expected_reuse"], case["regime"])
        assert enabled == (case["selected"] == "jit")
    from selkie.jit import build_ext
    monkeypatch.setattr(build_ext, "jit_probe_all",
                        lambda: build_ext.Probe(False, "none", "EXECUTE", 0, 0, 0, 0, 0))
    for case in receipt["cases"]:
        assert not policy.certified(case["op"], case["shape"], case["expected_reuse"], case["regime"])
    path = tmp_path / "mock.json"
    path.write_text(json.dumps(dict(receipt, runtime_mode="mock_runtime_standalone")))
    monkeypatch.setenv("SELKIE_W59_RECEIPT", str(path))
    assert not policy.certified("telemetry", (4096,), 10000)


def test_persistent_readers_and_concurrent_close():
    import threading
    import numpy as np
    from selkie.jit import _native
    # > 62 sequential persistent threads must never exhaust idle reader registrations.
    p = _native.Plan.create(_native.FUSED, jit=False)
    assert p is not None
    x = np.ones(16, np.float32)
    r = np.zeros(16, np.float32)
    y = np.empty(16, np.float32)
    errors = []
    threads = []
    hold = threading.Event()
    for _ in range(80):
        ran = threading.Event()
        def worker(ran=ran):
            try:
                p.run(x, r, y)
            except Exception as exc:
                errors.append(exc)
            finally:
                ran.set()
                hold.wait(5)
        t = threading.Thread(target=worker)
        t.start()
        assert ran.wait(5)
        threads.append(t)
    hold.set()
    for t in threads:
        t.join(5)
    assert not errors
    # Second concurrent close() must wait until borrower exits and destruction completes.
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    order = []

    def borrower():
        with p.borrow():
            entered.set()
            assert release.wait(5)
            order.append("borrow_exit")

    def closer(label):
        p.close()
        order.append(label)
        if label == "c2":
            done.set()

    tb = threading.Thread(target=borrower)
    tb.start()
    assert entered.wait(5)
    t1 = threading.Thread(target=closer, args=("c1",))
    t2 = threading.Thread(target=closer, args=("c2",))
    t1.start()
    t2.start()
    assert not done.wait(0.05)
    release.set()
    tb.join(5)
    t1.join(5)
    t2.join(5)
    assert done.is_set() and order[0] == "borrow_exit" and p.destroyed


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(runtime_mode="mock_runtime_standalone"),
    lambda r: r["probe"].update(method="mock_memfd_bench"),
    lambda r: r["probe"].update(page_size=1),
    lambda r: r["stress"].update(max_us=-1),
    lambda r: r["stress"].update(calls=0),
    lambda r: r["measurement"].update(stress_calls=0),
    lambda r: r.pop("harness_sha256"),
    lambda r: r.pop("measurement"),
    lambda r: r.pop("checksum"),
    lambda r: r.update(stencil_sha256="0"*64),
    lambda r: r.update(source_sha256="0"*64),
    lambda r: r.update(target="unknown"),
    lambda r: r["host"].update(features=[]),
    lambda r: r["host"].pop("compiler"),
    lambda r: r["cases"].pop(),
    lambda r: r["cases"].clear(),
    lambda r: r["cases"][0].update(jit_ns=None),
    lambda r: r["cases"][0]["speedups"].update(table=float("nan")),
    lambda r: r["cases"][0].update(code_bytes=2049),
    lambda r: r["cases"][0]["baselines_ns"].update(table=42),
    lambda r: r["cases"][0]["n_star"].update(ranges=9999),
    lambda r: r["cases"][0].pop("mismatches"),
    lambda r: r["telemetry"].update(post_switch_increments=1),
    lambda r: r["stress"].update(torn=1),
    lambda r: r["latency_us"]["jit"].update(p50=float("inf")),
])
def test_reject_tampering(receipt, mutate, monkeypatch, tmp_path):
    r = deepcopy(receipt)
    mutate(r)
    assert not cert.validate_receipt(r)
    assert not policy.validate_receipt(r, target=spec.host_target(), op="dfa", shape=(12, 151936))
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(r))
    monkeypatch.setenv("SELKIE_W59_RECEIPT", str(path))
    assert not policy.certified("telemetry", (4096,), 10000)


def test_reserved_identifiers():
    for name in check.B:
        assert not reserved_identifier(name.encode()), name
        assert not reserved_identifier((spec.ROOT / name).read_bytes()), name


def test_clean_import():
    snippet = """
import sys
from selkie.jit import dfa_filter, telemetry, micro_ops, policy, _native
from selkie.serve.dfa_sampling import sample_dfa_token
assert not {'torch', 'mlx', 'jax'}.intersection(sys.modules)
assert 'selkie.jit.build_ext' not in sys.modules
assert _native._load.cache_info().currsize == 0
print('ZERO_TORCH_MLX_OK')
"""
    assert subprocess.check_output([sys.executable, "-c", snippet], cwd=spec.ROOT,
                                   text=True).strip() == "ZERO_TORCH_MLX_OK"
