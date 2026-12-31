"""Immutable extension registries. Loading third-party code is explicit."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from importlib import metadata
from math import isfinite
import re
from types import MappingProxyType
from typing import Any

from .models.dspark import dspark
from .models.inkling import inkling_2_mini
from .models.llama import llama3_8b, decoder_fixture
from .models.synthetic import training_moe, shortlist_decoder, sparse_decoder, training_decoder
from .models.qwen3 import qwen3_30b_a3b
from .models.qwen4 import qwen4_35b_a3b, qwen4_mtp


def _key(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a nonempty registry name")
    return name.strip().lower().replace("-", "_")


@dataclass(frozen=True, slots=True)
class CustomOpCost:
    """Global work and traffic for one invocation, plus serial latency per rank."""
    flops: int
    read_bytes: int
    write_bytes: int
    latency_us: float = 0.

    def __post_init__(self):
        if (any(type(x) is not int or x < 0 for x in (self.flops, self.read_bytes, self.write_bytes))
                or not isfinite(self.latency_us) or self.latency_us < 0):
            raise ValueError("Invalid custom operation cost")


@dataclass(frozen=True, slots=True)
class CustomOpExtension:
    """Trusted hooks kept outside serialized graphs.

    A selkie.plugins entry point takes a ModelRegistry and returns
    registry.register_custom_op(extension). Pass the returned registry to
    verification, simulation, execution and numerical checks. CLI discovery
    is opt-in with `selkie numcheck --plugins`.

    Kernel inputs and weights are in the node's declared order.

    schema(node, spec) and verify(node, spec) raise or return False to reject.
    cost_model(node, *, rows, context, backward, profile) returns CustomOpCost.
    numpy_ref(inputs, weights, attrs) returns an array or tuple of arrays.
    autodiff_vjp(inputs, weights, attrs, cotangents) returns one gradient per
    input then per weight. numcheck_case() supplies a CaseSpec. Each backend
    emitter receives the node followed by backend-specific arguments.
    """
    op_type: str
    schema: Callable
    verify: Callable | None = None
    cost_model: Callable | None = None
    numpy_ref: Callable | None = None
    autodiff_vjp: Callable | None = None
    numcheck_case: Callable | None = None
    emitters: Mapping[str, Callable] = field(default_factory=dict)
    byte_effects: Callable | None = None
    fusion_contract: Any | None = None
    workspace_bytes: Callable | None = None

    def __post_init__(self):
        if type(self.op_type) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", self.op_type):
            raise ValueError("Expected a nonempty op_type identifier such as namespace.op_name")
        if not callable(self.schema):
            raise TypeError("schema must be callable")
        for name in ("verify", "cost_model", "numpy_ref", "autodiff_vjp", "numcheck_case",
                     "byte_effects", "workspace_bytes"):
            hook = getattr(self, name)
            if hook is not None and not callable(hook):
                raise TypeError(f"{name} must be callable")
        emitters = dict(self.emitters)
        for name, fn in emitters.items():
            _key(name)
            if not callable(fn):
                raise TypeError(f"Emitter for {name} must be callable")
        object.__setattr__(self, "emitters", MappingProxyType(emitters))

    def require_hook(self, name):
        hook = getattr(self, name)
        if hook is None:
            raise ValueError(f"CustomOp {self.op_type!r} has no {name}")
        return hook


@dataclass(frozen=True, slots=True)
class ModelRegistry:
    """Registering a value produces a new registry, preserving existing callers."""

    models: tuple[tuple[str, Callable], ...] = ()
    cost_profiles: tuple[tuple[str, object], ...] = ()
    cert_hooks: tuple[tuple[str, Callable], ...] = ()
    kernels: tuple[tuple[str, Callable], ...] = ()
    plan_validators: tuple[tuple[str, Callable], ...] = ()
    custom_ops: tuple[CustomOpExtension, ...] = ()

    def register_custom_op(self, ext):
        if not isinstance(ext, CustomOpExtension):
            raise TypeError("Expected CustomOpExtension")
        if ext.op_type in self.list_custom_ops():
            raise ValueError(f"Duplicate CustomOp {ext.op_type!r}")
        return replace(self, custom_ops=(*self.custom_ops, ext))

    def get_custom_op(self, op_type):
        for ext in self.custom_ops:
            if ext.op_type == op_type:
                return ext
        raise KeyError(f"Unregistered CustomOp {op_type!r}")

    def list_custom_ops(self):
        return tuple(ext.op_type for ext in self.custom_ops)

    def _add(self, field, name, value):
        key = _key(name)
        entries = getattr(self, field)
        if key in dict(entries):
            raise ValueError(f"Duplicate {field} entry {key!r}")
        if field != "cost_profiles" and not callable(value):
            raise TypeError(f"{field} entries must be callable")
        return replace(self, **{field: (*entries, (key, value))})

    def register_model(self, name, builder):
        return self._add("models", name, builder)

    def get_model(self, name):
        return dict(self.models)[_key(name)]

    def list_models(self):
        return tuple(dict(self.models))

    def register_cost_profile(self, name, profile):
        return self._add("cost_profiles", name, profile)

    def get_cost_profile(self, name):
        return dict(self.cost_profiles)[_key(name)]

    def list_cost_profiles(self):
        return tuple(dict(self.cost_profiles))

    def register_kernel(self, name, emitter):
        return self._add("kernels", name, emitter)

    def get_kernel(self, name):
        return dict(self.kernels)[_key(name)]

    def list_kernels(self):
        return tuple(dict(self.kernels))

    def register_cert_hook(self, name, hook):
        return self._add("cert_hooks", name, hook)

    def get_cert_hooks(self):
        return tuple(hook for _, hook in self.cert_hooks)

    def list_cert_hooks(self):
        return tuple(dict(self.cert_hooks))

    def register_plan_validator(self, name, validator):
        return self._add("plan_validators", name, validator)

    def validate_plan(self, session, plan_kind):
        for _, validate in self.plan_validators:
            validate(session, plan_kind)

    def load_entry_point_plugins(self, group: str = "selkie.plugins"):
        result = self
        for point in sorted(metadata.entry_points(group=group), key=lambda ep: ep.name):
            result = point.load()(result)
            if not isinstance(result, ModelRegistry):
                raise TypeError(f"Plugin {point.name!r} must return a ModelRegistry")
        return result


DEFAULT_REGISTRY = (ModelRegistry()
                    .register_model("dspark", dspark)
                    .register_model("inkling_2_mini", inkling_2_mini)
                    .register_model("llama3_8b", llama3_8b)
                    .register_model("qwen3_30b_a3b", qwen3_30b_a3b)
                    .register_model("qwen4_35b_a3b", qwen4_35b_a3b)
                    .register_model("qwen4_mtp", qwen4_mtp)
                    .register_model("decoder_fixture", decoder_fixture)
                    .register_model("training_moe", training_moe)
                    .register_model("training_decoder", training_decoder)
                    .register_model("shortlist_decoder", shortlist_decoder)
                    .register_model("sparse_decoder", sparse_decoder))


def load_entry_point_plugins(group: str = "selkie.plugins") -> ModelRegistry:
    return DEFAULT_REGISTRY.load_entry_point_plugins(group)


def custom_extension(op_type, registry=None):
    return (DEFAULT_REGISTRY if registry is None else registry).get_custom_op(op_type)


def custom_op_cost(node, *, rows, context, profile, backward=False, registry=None):
    ext = custom_extension(dict(node.attrs)["op_type"], registry)
    cost = ext.require_hook("cost_model")(node, rows=rows, context=context,
                                          backward=backward, profile=profile)
    if not isinstance(cost, CustomOpCost):
        raise TypeError(f"{ext.op_type} cost_model must return CustomOpCost")
    return cost


def dispatch_custom_op_emitter(op_type, backend, *args, registry=None, **kwargs):
    ext = custom_extension(op_type, registry)
    if backend not in ext.emitters:
        raise ValueError(f"CustomOp {op_type!r} has no emitter for backend {backend!r}")
    return ext.emitters[backend](*args, **kwargs)


def emit_custom_op(node, backend, *args, registry=None, **kwargs):
    from .ops import OpKind
    if node.op is not OpKind.CustomOp:
        raise ValueError("Expected a CustomOp node")
    return dispatch_custom_op_emitter(dict(node.attrs)["op_type"], backend, node, *args,
                                      registry=registry, **kwargs)
