"""TPU backend. Import runtime or probe_driver explicitly to initialize JAX."""


def emit_custom_op(node, *args, registry=None, **kwargs):
    """Emit a registered custom kernel for this backend."""
    from ...registry import emit_custom_op as emit
    return emit(node, "tpu_pallas", *args, registry=registry, **kwargs)
