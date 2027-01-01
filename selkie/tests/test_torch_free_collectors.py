"""Check registration and offline collection before any frameworks can be imported."""

from pathlib import Path
import subprocess
import sys


def test_torch_free_collectors():
    subprocess.run([sys.executable, "-B", "-c", _CHECK], check=True,
                   cwd=Path(__file__).resolve().parents[2])


_CHECK = r'''
import sys
assert "torch" not in sys.modules
torch_import_attempted = False
attempts = []


class Sentinel:
    def find_spec(self, fullname, path=None, target=None):
        global torch_import_attempted
        if fullname == "torch" or fullname.startswith("torch."):
            torch_import_attempted = True
        if fullname.split(".")[0] in ("torch", "scipy", "mlx", "jax"):
            attempts.append(fullname)
            raise AssertionError(f"unexpected framework import {fullname}")


sys.meta_path.insert(0, Sentinel())
import selkie
selkie._cuda_available()
selkie._register_drivers("auto")
selkie._register_drivers("cuda_cute")

from types import SimpleNamespace
from selkie.backends.cuda_cute import counter_driver as driver, counter_capture as cuda
from selkie.backends.metal4 import counter_capture as metal
from selkie.backends.tpu_pallas import counter_capture as tpu
from selkie.target import SkuFingerprint

assert isinstance(driver.cuda_driver_available(), bool)
# Exercise both branches even on hosts without a CUDA driver.
driver.cuda_driver_available = lambda: False
selkie._register_drivers("auto")
driver.cuda_driver_available = lambda: True
selkie._register_drivers("cuda_cute")
assert isinstance(selkie._hardware.get_probe_driver("cuda_cute"), selkie.backends.cuda_cute.NvccProbeDriver)

sku = SkuFingerprint("nvidia", "sm_89", "l4", 58, 50331648, 12)
ids = dict(sku=sku, kernel_class="k", group_id="g", candidate_id="c")
csv = "Kernel Name,gpu_us\nk,10\n"
def run(*args, **kwargs):
    return SimpleNamespace(stdout=csv, stderr="", returncode=0)

assert driver.collect_ncu_diagnostic(["example"], sku=sku, run_fn=run)[0]
driver.device_timer_sample(**ids, baseline_us=[10], instrumented_us=[11])
r, = cuda.parse_ncu_csv(csv)
cuda.cuda_record_to_counter_sample(r, **ids)
cuda.parse_ncu_json({"name": "k", "gpu_us": 10})
cuda.parse_cupti_records([{"name": "k", "gpu_us": 10}])

ids["sku"] = SkuFingerprint("apple", "apple10", "m5", 10, 0, 1)
trace = metal.parse_xctrace_gpu_counters_xml(
    "<node><row><start>0</start><duration>1000</duration><name>GPU Bandwidth</name>"
    "<value>100</value></row></node>")
metal.normalize_xctrace_summary(trace["counters"], gpu_us=1, op_name="k", kernel_family="k")
metal.profile13_to_counter_sample(trace, **ids)
report = metal.aggregate_dispatch_windows(
    [dict(total_ops=1, cb_gpu_ms=1, ops=[dict(index=0, op_id="k", gpu_us=999)])],
    baseline_uninst_us=1000)
metal.dispatch_windows_to_counter_samples(report, **ids)
metal.stage_timestamp_to_counter_sample(**ids, start_ticks=10, end_ticks=20, tick_freq_hz=1e6)

ids["sku"] = SkuFingerprint("google", "v5e", "v5e", 1, 0, 0)
rows = tpu.parse_xprof_trace({"events": [dict(name="k", offset_ps=0, duration_ps=2000)]})
tpu.xprof_to_counter_samples(rows, **ids)
tpu.tpu_compiled_sample(**ids, duration_us=10)
assert torch_import_attempted is False
assert "torch" not in sys.modules
assert "scipy" not in sys.modules
assert not attempts, attempts
'''
