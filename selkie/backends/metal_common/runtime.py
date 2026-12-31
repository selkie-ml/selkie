"""One definition cache per active Metal SDK. Launch arguments are never cached."""
from functools import lru_cache
from threading import RLock


def metal_available():
    try:
        import mlx.core as mx
        return mx.metal.is_available()
    except (ImportError, OSError, RuntimeError):
        return False


class _PipelineCache:
    def __init__(self):
        self._lock = RLock()
        self._factory = None
        self._lookup = lru_cache(maxsize=256)(self._compile)

    def _compile(self, name, header, source, inputs, outputs):
        return self._factory(name=name, header=header, source=source,
                             input_names=list(inputs), output_names=list(outputs))

    def __call__(self, mx, name, header, source, inputs, outputs):
        inputs, outputs = tuple(inputs), tuple(outputs)
        if not all(isinstance(s, str) for s in (name, header, source, *inputs, *outputs)):
            raise TypeError("Metal definitions require source strings and binding names")
        with self._lock:
            factory = mx.fast.metal_kernel
            if self._factory != factory:
                self._lookup.cache_clear()
                self._factory = factory
            return self._lookup(name, header, source, inputs, outputs)

    def cache_clear(self):
        with self._lock:
            self._lookup.cache_clear()
            self._factory = None

    def cache_info(self):
        return self._lookup.cache_info()


_definition = _PipelineCache()
