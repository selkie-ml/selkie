"""Native checks for the standalone SM103 archive."""
import json
import sys

from . import cert_parity, nvcc_probe


def run(mode):
    from . import certification, decode_helpers

    if mode not in ("all", "probe", "kernels", "serving"):
        raise ValueError(f"unknown native check {mode!r}")
    arch = nvcc_probe._device_arch()
    if arch != "sm103" or not nvcc_probe.cuda_available():
        raise RuntimeError("requires SM103 and a compatible CUDA toolkit")
    report = dict(arch=arch, toolkit=nvcc_probe.nvcc_version())
    if mode in ("all", "kernels"):
        report["kernels"] = cert_parity.bundle_parity(arch)
    if mode in ("all", "serving"):
        report["causal"] = certification._causal(arch, True)
        report["graph_arch"] = decode_helpers.graph_plan(4, arch=arch).arch
    return report


if __name__ == "__main__":
    print(json.dumps(dict(run(sys.argv[1]), verdict="✓"), allow_nan=False))
