"""TPU backend. Import runtime or probe_driver explicitly to initialize JAX."""
import sys


def _require_platform():
    if sys.platform == "win32":
        from selkie.serve.engine import BackendUnavailableError
        raise BackendUnavailableError("TPU Pallas is unavailable on Windows", backend="tpu_pallas")


def optional_sdks():
    """Report package discovery without initializing the TPU runtime."""
    from importlib.util import find_spec

    try:
        return {"jax": find_spec("jax") is not None}
    except (ImportError, OSError, ValueError):
        return {"jax": False}


def emit_custom_op(node, *args, registry=None, **kwargs):
    """Emit a registered custom kernel for this backend."""
    from ...registry import emit_custom_op as emit
    return emit(node, "tpu_pallas", *args, registry=registry, **kwargs)
