"""Capability-based provider selection. Import only the chosen live adapter."""
from __future__ import annotations

from dataclasses import dataclass
from dis import get_instructions
from functools import lru_cache
from importlib import import_module
from inspect import isfunction, signature
import os
import sys
import time

from ..representation_contracts import TranslationProbeProvider
from .w69b_translation_model import TRANSLATION_TTL_NS
from .learn_artifacts import BoundLearningBackend
from .learn_contracts import CHANNELS, CalibrationBackend, LearningCapabilities, LiveIdentity


CALIBRATION_MODULES: dict[str, str] = {
    "cuda_cute": "selkie.backends.cuda_cute.learn",
    "rocm_hip": "selkie.backends.rocm_hip.learn",
    "metal4": "selkie.backends.metal4.learn",
    "metal4_nax": "selkie.backends.metal4.learn",
    "metal3_simdgroup": "selkie.backends.metal4.learn",
    "tpu_pallas": "selkie.backends.tpu_pallas.learn",
    "cpu_sme": "selkie.backends.cpu_sme.learn",
    "host_cpu": "selkie.backends.cpu_sme.learn",
}


@dataclass(frozen=True, slots=True)
class LearningRegistration:
    name: str
    aliases: tuple[str, ...]
    platform: str
    module: str
    factory: str


def attach_translation_sidecar(store, *, key_digest, deadline_ns, cache_only=False,
                               provider=None, expected_generation=None, discover=None):
    if key_digest != store.key_digest:
        raise ValueError("translation namespace mismatch")
    generation, cached = store.translation_snapshot(deadline_ns=deadline_ns,
                                                    expected_generation=expected_generation)
    if not generation or cached is not None or cache_only:
        return cached
    if provider is None and discover:
        provider = discover()
    if provider is None or time.monotonic_ns() >= deadline_ns:
        return None
    result = provider.probe_translation(key_digest, deadline_ns=deadline_ns, cache_only=False)
    if result is None or time.monotonic_ns() >= deadline_ns:
        return None
    return store.write_translation_sidecar(result, deadline_ns=deadline_ns, expected_generation=generation,
                                           ttl_ns=getattr(provider, "ttl_ns", TRANSLATION_TTL_NS))


def translation_hooks(package, *, factory=None):
    """Backend-owned discovery. Preparation is explicit, outside measurement."""
    @lru_cache(1)
    def discover_translation_provider() -> TranslationProbeProvider | None:
        if not factory:
            return None
        module, name = factory.split(":")
        return getattr(import_module(module, package), name)()

    def attach(store, **kwargs):
        return attach_translation_sidecar(store, discover=discover_translation_provider, **kwargs)

    return discover_translation_provider, attach


def post_admission_translation(backend, store, *, deadline_ns, cache_only=False, expected_generation=None):
    """Load only the selected learning registration, after a cache miss."""
    def discover():
        registration = _registry.get(getattr(backend, "backend", ""))
        if registration:
            factory = getattr(import_module(registration.module), "discover_translation_provider", None)
            return factory() if factory else None

    provider = backend if isinstance(backend, TranslationProbeProvider) else None
    return attach_translation_sidecar(store, key_digest=store.key_digest, deadline_ns=deadline_ns,
                                      cache_only=cache_only, provider=provider, discover=discover,
                                      expected_generation=expected_generation)


_registry = {}


def register_learning_backend(registration: LearningRegistration) -> None:
    names = (registration.name, *registration.aliases)
    if (type(registration.aliases) is not tuple or len(set(names)) != len(names) or
            any(not isinstance(v, str) or not v.strip() for v in
                (*names, registration.module, registration.factory, registration.platform)) or
            any(name in _registry or name == "auto" for name in names)):
        raise ValueError("invalid registration or ambiguous alias")
    _registry.update(dict.fromkeys(names, registration))


for _name, _aliases, _platform in (
        ("cuda_cute", (), "nvidia_cuda"), ("rocm_hip", (), "amd_rocm"),
        ("metal4", ("metal4_nax", "metal3_simdgroup"), "apple_silicon"),
        ("tpu_pallas", (), "google_tpu"), ("cpu_sme", ("host_cpu",), "host_cpu")):
    register_learning_backend(LearningRegistration(_name, _aliases, _platform,
                              CALIBRATION_MODULES[_name], "open_calibration_backend"))


@lru_cache(128)
def _placeholder(fn):
    """Recognize empty and explicitly unimplemented Python methods without probing a device."""
    ops = [op for op in get_instructions(fn) if op.opname not in ("RESUME", "NOP", "CACHE")]
    if not ops:
        return True
    if ops[0].argval == "NotImplementedError" and ops[-1].opname == "RAISE_VARARGS":
        return True
    if len(ops) <= 2:
        return ops[0].opname in ("LOAD_CONST", "RETURN_CONST") or ops[0].argval == "NotImplemented"
    return False


def packet_method(backend):
    """Resolve a concrete probe without executing a protocol stub or an unbound adapter."""
    for name in ("calibration_packet", "roof_packet"):
        method = getattr(backend, name, None)
        fn = getattr(method, "__func__", method)
        if (not callable(method) or fn is getattr(CalibrationBackend, name) or
                getattr(fn, "__isabstractmethod__", False) is True):
            continue
        if fn is BoundLearningBackend.calibration_packet:
            continue  # Forwarder to the same roof_packet checked below.
        if fn is BoundLearningBackend.roof_packet and getattr(backend, "_roof", None) is None:
            continue
        if isfunction(fn) and _placeholder(fn):
            continue
        return method
    return None


def inspect_capabilities(backend) -> LearningCapabilities:
    def bound(name, binding=None):
        return callable(getattr(backend, name, None)) and (
            not binding or getattr(backend, binding, True) is not None)

    declared = getattr(backend, "capabilities", None)
    caps = declared() if callable(declared) else declared
    if caps is not None and not isinstance(caps, LearningCapabilities):
        raise ValueError("invalid learning capabilities")
    roof = packet_method(backend) is not None
    compile_ok = bound("compile_group", "_compile") and getattr(backend, "source_fn", True) is not None
    channels = caps.roof_channels if caps else frozenset(CHANNELS)
    return LearningCapabilities(channels if roof else frozenset(),
        compile_ok and (not caps or caps.workload_compile),
        bound("verify", "_verify") and (not caps or caps.workload_verify),
        bound("measure_block", "_measure") and (not caps or caps.matched_measurement),
        bound("activate", "_activate") and (not caps or caps.activation),
        bound("restore", "_restore") and (not caps or caps.rollback),
        caps.static_resources if caps else bound("kernel_attrs"),
        caps.diagnostics if caps else bound("diagnostics"))


def _selected_backend():
    # No runtime initialization to enumerate devices.
    if sys.platform == "darwin":
        return "metal4"
    if os.environ.get("TPU_NAME") or os.environ.get("TPU_WORKER_ID"):
        return "tpu_pallas"
    if os.path.exists("/dev/nvidiactl"):
        return "cuda_cute"
    if os.path.exists("/dev/kfd"):
        return "rocm_hip"
    return "host_cpu"


def resolve_learning_backend(target, *, deadline_ns=None, learning_mode="auto", identity=None,
                             clock_ns=None) -> CalibrationBackend | None:
    if learning_mode == "prediction_only":
        return None
    if learning_mode != "auto":
        raise ValueError("invalid learning mode")
    key = getattr(target, "key", None)
    name = target if isinstance(target, str) else getattr(key, "backend", None)
    if name == "auto":
        name = identity.profile.key.backend if identity else _selected_backend()
    registration = _registry.get(name)
    clock = clock_ns or time.monotonic_ns
    if not registration or deadline_ns is not None and clock() >= deadline_ns:
        return None
    candidate = None
    try:
        module = import_module(registration.module)
        for factory_name in dict.fromkeys((registration.factory, "open_learning_backend")):
            if deadline_ns is not None and clock() >= deadline_ns:
                return None
            factory = getattr(module, factory_name, None)
            if not callable(factory):
                continue
            kwargs = {}
            for arg, value in (("identity", identity), ("clock_ns", clock_ns)):
                if value is not None:
                    try:
                        signature(factory).bind_partial(target, **{arg: value})
                    except TypeError:
                        continue
                    kwargs[arg] = value
            candidate = factory(target, **kwargs)
            if candidate is not None:
                break
        if candidate is None or not callable(getattr(candidate, "close", None)):
            return None
        if (deadline_ns is not None and clock() >= deadline_ns) or not inspect_capabilities(candidate).roof_channels:
            return None
        live = candidate.identity()
        if (not isinstance(live, LiveIdentity) or identity and live != identity or
                key and live.profile.key != key or
                _registry.get(getattr(candidate, "backend", name)) != registration or
                live.profile.key.backend != "synthetic" and _registry.get(live.profile.key.backend) != registration or
                deadline_ns is not None and clock() >= deadline_ns):
            return None
        result, candidate = candidate, None
        return result
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return None
    finally:
        if candidate is not None and callable(getattr(candidate, "close", None)):
            candidate.close()


resolve_calibration_backend = resolve_learning_backend
