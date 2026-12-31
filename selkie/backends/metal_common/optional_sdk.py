"""Optional MLX capability probe and Qwen4 checkpoint preparation."""
from importlib import import_module


def require_mlx():
    """Surface a broken installation before reading a large checkpoint."""
    return import_module("mlx.core")


def _available_mlx():
    try:
        mx = require_mlx()
        if mx.metal.is_available():
            return mx
    except (ImportError, OSError, RuntimeError):
        pass
    return None


def metal_available():
    return _available_mlx() is not None


def checkpoint_backend():
    import numpy as np

    mx = _available_mlx()
    return np if mx is None else mx
