"""Immutable extension points. Building the registry does no device discovery."""
from dataclasses import dataclass, replace
from typing import Callable

from .types import BackendAdapter, CaseSpec, Pairs


@dataclass(frozen=True, slots=True)
class _Backend:
    name: str
    factory: Callable[[], BackendAdapter]
    metadata: Pairs = ()


@dataclass(frozen=True, slots=True)
class NumcheckRegistry:
    cases: tuple[CaseSpec, ...] = ()
    backends: tuple[_Backend, ...] = ()

    def __post_init__(self):
        for entries in (self.cases, self.backends):
            if not isinstance(entries, tuple):
                raise TypeError("registry entries must be tuples")
            if len({e.name for e in entries}) != len(entries):
                raise ValueError("duplicate registry name")
            for entry in entries:
                if not entry.name or not isinstance(entry.metadata, tuple):
                    raise ValueError("expected a name and tuple metadata")
                hash(entry.metadata)

    def register_case(self, spec):
        return replace(self, cases=(*self.cases, spec))

    def register_backend(self, name, factory, *, metadata=()):
        if not callable(factory):
            raise TypeError("expected adapter factory")
        return replace(self, backends=(*self.backends, _Backend(name, factory, metadata)))

    def clone(self):
        return replace(self)

    def list_cases(self):
        return tuple(spec.name for spec in self.cases)

    def list_backends(self):
        return tuple(entry.name for entry in self.backends)

    def get_case(self, name):
        for entry in self.cases:
            if entry.name == name:
                return entry
        raise KeyError(f"unknown case {name}")

    def resolve_backend(self, name):
        for entry in self.backends:
            if entry.name == name:
                return entry.factory()
        raise KeyError(f"unknown backend {name}")


class CPUAdapter:
    name = "cpu"

    def available(self):
        return True

    def info(self):
        return {"needs_compile": False, "synchronization": "synchronous"}

    def run_case(self, spec, *, shape, arch, cold):
        return spec.make_candidate()


def default_registry(registry=None):
    from .cases import builtin_cases, priority_cases

    if isinstance(registry, NumcheckRegistry):
        return registry
    if registry is None:
        from ..registry import DEFAULT_REGISTRY
        registry = DEFAULT_REGISTRY
    cases = NumcheckRegistry((*builtin_cases(), *priority_cases()))
    for ext in registry.custom_ops:
        if ext.numcheck_case is not None:
            case = ext.numcheck_case()
            if not isinstance(case, CaseSpec):
                raise TypeError(f"{ext.op_type} must supply a CaseSpec")
            cases = cases.register_case(case)
    return cases.register_backend("cpu", CPUAdapter)
