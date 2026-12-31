"""Lazy entry points for the gfx942 HIP backend."""

from importlib import import_module

_EXPORTS = {
    "LiveHipGraphDriver": "graph_runner",
    "benchmark": "kernels",
    "fp8_encode": "kernels",
    "fp8_decode": "kernels",
    "run_numcheck": "numcheck",
    "run_rocprof_capture": "counter_capture",
    "diagnose_rocm_counters": "counter_capture",
}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
