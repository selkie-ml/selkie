"""Pure logical definitions for carrying deferred row reductions between launches."""
from dataclasses import dataclass, field

import numpy as np

from .contracts import OrderPolicy, require
from .ir import TensorSpec
from .ops import REDUCTION_RULES


def _names(values):
    return type(values) is tuple and values and all(type(v) is str and v for v in values)


@dataclass(frozen=True, slots=True)
class MapValue:
    outputs: tuple[str, ...]
    op: str
    inputs: tuple[str, ...]

    def __post_init__(self):
        signatures = {"bf16_fence": (1, 1), "rotate128": (1, 1), "quantize_i8": (2, 2),
                      "attention_gate_bf16": (2, 1), "rms_weight_bf16": (2, 1)}
        require(_names(self.outputs) and _names(self.inputs) and type(self.op) is str
                and signatures.get(self.op) == (len(self.inputs), len(self.outputs))
                and len(set(self.outputs)) == len(self.outputs), "invalid carrier map signature")


@dataclass(frozen=True, slots=True)
class DeferredReduction:
    output: str
    rule: str
    inputs: tuple[str, ...]
    axis: int
    order: OrderPolicy = OrderPolicy.EXACT
    reassociate: bool = False
    bounded_opt_in: bool = False
    certificate: str = ""
    crosses_bf16_fence: bool = False

    def __post_init__(self):
        require(type(self.output) is str and self.output and _names(self.inputs)
                and type(self.axis) is int and self.axis >= 0 and type(self.rule) is str
                and self.rule in REDUCTION_RULES, "invalid deferred reduction")
        require(self.crosses_bf16_fence is False, "cannot move a reduction across a bf16_fence")
        require(type(self.reassociate) is bool and type(self.bounded_opt_in) is bool
                and type(self.certificate) is str, "invalid reassociation metadata")
        if self.order is OrderPolicy.BOUNDED:
            require(REDUCTION_RULES[self.rule] is OrderPolicy.ORDERED
                    and self.bounded_opt_in and self.certificate.strip(),
                    "BOUNDED reassociation requires explicit opt-in and a certificate")
        else:
            require(self.order is REDUCTION_RULES[self.rule], "incompatible reduction order policy")
            require(self.order is OrderPolicy.EXACT or not self.reassociate,
                    "ORDERED reductions must preserve the reduction tree")


@dataclass(frozen=True, slots=True)
class SliceDep:
    """A consumer channel interval and the row partials needed by its scale."""
    start: int
    stop: int
    partials: tuple[int, ...] | None = None

    def __post_init__(self):
        require(type(self.start) is int and type(self.stop) is int and 0 <= self.start < self.stop,
                "invalid carrier slice")
        require(self.partials is None or type(self.partials) is tuple
                and all(type(i) is int and i >= 0 for i in self.partials), "invalid peak partials")


@dataclass(frozen=True, slots=True)
class FactorizedTensor:
    inputs: tuple[TensorSpec, ...]
    definitions: tuple[MapValue | DeferredReduction, ...]
    outputs: tuple[TensorSpec, ...]

    def __post_init__(self):
        require(all(type(ts) is tuple and ts and all(type(t) is TensorSpec for t in ts)
                    for ts in (self.inputs, self.outputs)) and type(self.definitions) is tuple,
                "invalid factorized tensor")
        initial = {t.name for t in self.inputs}
        require(len(initial) == len(self.inputs), "duplicate carrier input")
        known = initial.copy()
        for value in self.definitions:
            require(type(value) in (MapValue, DeferredReduction) and set(value.inputs) <= known,
                    "undefined carrier input")
            outputs = value.outputs if type(value) is MapValue else (value.output,)
            require(known.isdisjoint(outputs), "duplicate carrier definition")
            known.update(outputs)
        result = {t.name for t in self.outputs}
        require(len(result) == len(self.outputs) and result <= known - initial,
                "invalid carrier output")


@dataclass(frozen=True, slots=True)
class DeferredCarrier:
    channels: int
    rows: int
    partial_width: int
    slices: tuple[SliceDep, ...]
    rot128: bool = True
    monoid: str = "max_abs_bits"
    order: OrderPolicy = OrderPolicy.EXACT
    reassociate: bool = False
    bounded_opt_in: bool = False
    certificate: str = ""
    crosses_bf16_fence: bool = False
    reduction: DeferredReduction = field(init=False)

    def __post_init__(self):
        require(all(type(n) is int and n > 0 for n in (self.channels, self.rows, self.partial_width))
                and type(self.rot128) is bool, "invalid carrier dimensions")
        require(type(self.slices) is tuple and self.slices
                and all(type(s) is SliceDep for s in self.slices), "missing carrier slices")
        alignment = 128 if self.rot128 else 32
        cursor = 0
        for dep in sorted(self.slices, key=lambda d: d.start):
            require(dep.start == cursor, "gap or overlap in carrier slices")
            require(dep.stop % alignment == 0, f"carrier slices require {alignment}-channel alignment")
            require(dep.partials is None or (len(dep.partials) == self.partial_width
                    and dep.partials == tuple(range(self.partial_width))),
                    "consumer requires all peak partials")
            cursor = dep.stop
        require(cursor == self.channels, "incomplete carrier coverage")
        reduction = DeferredReduction("peak", self.monoid, ("rot",), 1, self.order, self.reassociate,
                                      self.bounded_opt_in, self.certificate, self.crosses_bf16_fence)
        object.__setattr__(self, "reduction", reduction)


def fold_peaks(rot, peaks):
    """Reference consumer prologue. NaN and infinity poison every code in a row."""
    values, partials = np.asarray(rot, np.float32), np.asarray(peaks)
    require(values.ndim == partials.ndim == 2 and values.shape[0] == partials.shape[0]
            and partials.shape[1] > 0 and partials.dtype == np.uint32, "invalid peak carrier ABI")
    bits = partials.max(axis=1)
    poison = bits >= 0x7f800000
    bound = np.where(poison, np.float32(np.inf), np.maximum(bits.view(np.float32), np.float32(1e-8)))
    clean = np.where(poison[:, None], np.float32(0), values)
    codes = np.rint(clean * (np.float32(127) / bound)[:, None])
    return codes.clip(-127, 127).astype(np.int8), bound / np.float32(127)
