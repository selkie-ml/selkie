"""Metal 4 probe entry point. Importing the driver does not initialize MLX."""
from selkie.backends.metal_common.probe_driver import MetalProbeDriver
from selkie.probe import register_probe_driver

register_probe_driver("metal4_nax", MetalProbeDriver)

__all__ = ["MetalProbeDriver"]
