"""CPU-only Selkie backend. Importing this package does not build the extension."""
from .build_ext import available, device_info, load_cpu_sme_ext, sme2_available
from .runner import Contract58, CpuSmeRunner, EpisodeArena
from .probe_driver import CpuSmeProbeDriver

__all__ = ("Contract58", "emit_custom_op", "CpuSmeRunner", "CpuSmeProbeDriver", "EpisodeArena", "available", "device_info",
           "load_cpu_sme_ext", "sme2_available")


def emit_custom_op(node, *args, registry=None, **kwargs):
    """Emit a registered custom kernel for this backend."""
    from ...registry import emit_custom_op as emit
    return emit(node, "cpu_sme", *args, registry=registry, **kwargs)
