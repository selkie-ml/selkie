"""Static-buffer TPU roof executable with runtime-only probe selection."""
from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Sequence

import numpy as np

from ...runtime.learn_artifacts import BoundLearningBackend, RoofProbeRow, physical_roof_plan
from ...runtime.learn_contracts import LiveIdentity

_PROVENANCE = "diagnostic_only_synthetic_sync"


def build_tpu_roof_plan(l2_bytes: int) -> tuple[RoofProbeRow, ...]:
    return physical_roof_plan(l2_bytes)


@dataclass(frozen=True, slots=True)
class TpuParameterizedProbeSpec:
    max_vec_len: int = 1 << 20
    selectors: tuple[int, ...] = tuple(range(7))
    runtime_scalars: tuple[str, ...] = ("probe_selector", "repeat_count", "active_vec_len")
    static_argnums: tuple[int, ...] = ()
    checksum_output: bool = True
    diagnostic_only: bool = True
    provenance: str = _PROVENANCE

    def __post_init__(self):
        if (self.diagnostic_only is not True or self.provenance != _PROVENANCE
                or type(self.max_vec_len) is not int or self.max_vec_len <= 0
                or self.selectors != tuple(range(7)) or self.static_argnums or not self.checksum_output
                or self.runtime_scalars != ("probe_selector", "repeat_count", "active_vec_len")):
            raise ValueError("invalid TPU roof signature")

    @property
    def buffer_shape(self) -> tuple[int, int]:
        return self.max_vec_len, 4

    def validate(self, probe_selector: int, repeat_count: int, active_vec_len: int):
        if (any(type(x) is not int for x in (probe_selector, repeat_count, active_vec_len))
                or probe_selector not in self.selectors or repeat_count < 1
                or not 0 <= active_vec_len <= self.max_vec_len):
            raise ValueError("invalid runtime probe scalars")


def verify_single_executable_contract(trace_events: Sequence[dict], *,
                                      physical: bool = False) -> tuple[bool, tuple[str, ...]]:
    """Check executable reuse only. Arithmetic P2 cannot certify physical synchronization."""
    reasons, selectors, signatures = set(), set(), set()
    compiles = 0
    try:
        for event in trace_events:
            kind = event.get("event", event.get("kind"))
            count = event.get("compile_count", 0)
            retraces = event.get("retrace_count", 0)
            if type(count) is not int or count < 0 or type(retraces) is not int:
                raise ValueError
            if kind == "compile":
                compiles += 1
            compiles = max(compiles, count)
            if retraces or kind == "retrace" or event.get("retrace"):
                reasons.add("retrace")
            if (kind in ("static_arg_change", "static_args_changed") or event.get("static_args_changed")
                    or event.get("static_arg_changed") or event.get("dynamic_static_args")
                    or event.get("static_arg_change") or event.get("static_arg_changes")):
                reasons.add("static_args_changed")
            if kind in ("compile", "retrace") and "probe_selector" not in event and "selector" not in event:
                continue
            signatures.add(repr((event.get("static_args"), event.get("buffer_shape"), event.get("executable_id"))))
            selector = event.get("probe_selector", event.get("selector"))
            if physical and (selector == 2 or event.get("diagnostic_only") or event.get("provenance") == _PROVENANCE):
                reasons.add("diagnostic_only")
            if ("provenance" in event or "diagnostic_only" in event) and (
                    event.get("provenance") != _PROVENANCE or event.get("diagnostic_only") is not True):
                reasons.add("invalid_provenance")
            if type(selector) is not int or not 0 <= selector < 7:
                reasons.add("invalid_selector")
            else:
                selectors.add(selector)
            checksum = event.get("checksum")
            if not checksum or (isinstance(checksum, float) and not math.isfinite(checksum)):
                reasons.add("missing_checksum")
    except (AttributeError, TypeError, ValueError):
        reasons.add("malformed_trace")
    if compiles != 1:
        reasons.add("compile_count")
    if len(signatures) > 1:
        reasons.add("static_args_changed")
    if selectors != set(range(7)):
        reasons.add("selector_coverage")
    return not reasons, tuple(sorted(reasons))


class TpuPallasLearningBackend(BoundLearningBackend):
    backend = "tpu_pallas"
    format_name = "xla"

    def __init__(self, **bindings):
        super().__init__(**bindings)
        self.single_executable_compile_count = 0
        self.retrace_count = 0
        self._spec = self._executable = None
        self.trace_events: list[dict] = []

    def compile_probe(self, spec: TpuParameterizedProbeSpec):
        if self._closed:
            raise RuntimeError("closed TPU backend")
        if self._executable is not None:
            if self._spec != spec:
                self.retrace_count += 1
                raise RuntimeError("static probe signature changed")
            return self._executable
        jax = sys.modules.get("jax")
        if jax is None:
            raise RuntimeError("live TPU probes require an explicitly initialized JAX runtime")
        jnp = jax.numpy
        if jax.default_backend() != "tpu":
            raise RuntimeError("live TPU probes require a TPU device")

        def probe(src, dst, probe_selector, repeat_count, active_vec_len):
            # Diagnostic parameterized probe: runtime loop bounds keep buffer shapes
            # and the single compiled executable fixed. P2 substitutes arithmetic for
            # cross-core synchronization and MUST be treated as diagnostic_only.
            read = jnp.array([0, 0, 0, 3, 1, 2, 4], jnp.int32)[probe_selector] * active_vec_len // 4
            write = jnp.array([0, 0, 0, 1, 3, 2, 4], jnp.int32)[probe_selector] * active_vec_len // 4

            def repeat(i, state):
                out, checksum = state
                def read_one(j, acc):
                    return acc ^ src[j]

                def write_one(j, buf):
                    return jax.lax.dynamic_update_index_in_dim(buf, checksum + jnp.uint32(j), j, axis=0)

                checksum = jax.lax.fori_loop(0, read, read_one, checksum)
                out = jax.lax.fori_loop(0, write, write_one, out)
                barriers = jnp.where(probe_selector == 2, 31, 0)
                checksum = jax.lax.fori_loop(0, barriers, lambda _, v: v * 1664525 + 1013904223, checksum)
                return out, checksum + jnp.uint32(i + 1)

            initial = jnp.arange(4, dtype=jnp.uint32) + jnp.uint32(probe_selector + 1)
            out, checksum = jax.lax.fori_loop(0, repeat_count, repeat, (dst, initial))
            return out, jnp.sum(checksum, dtype=jnp.uint32)

        buf = jax.ShapeDtypeStruct(spec.buffer_shape, jnp.uint32)
        scalar = jax.ShapeDtypeStruct((), jnp.int32)
        self._executable = jax.jit(probe).lower(buf, buf, scalar, scalar, scalar).compile()
        self._spec = spec
        self.single_executable_compile_count += 1
        return self._executable

    def run_probe(self, spec: TpuParameterizedProbeSpec, src, dst, *, probe_selector: int,
                  repeat_count: int, active_vec_len: int):
        spec.validate(probe_selector, repeat_count, active_vec_len)
        if any(buf.shape != spec.buffer_shape or buf.dtype != np.uint32 for buf in (src, dst)):
            raise ValueError("static probe buffer mismatch")
        executable = self.compile_probe(spec)
        output, checksum = executable(src, dst, np.int32(probe_selector), np.int32(repeat_count),
                                      np.int32(active_vec_len))
        value = int(checksum)
        event = dict(probe_selector=probe_selector, checksum=value, buffer_shape=spec.buffer_shape,
                     compile_count=self.single_executable_compile_count, retrace_count=self.retrace_count,
                     diagnostic_only=spec.diagnostic_only, provenance=spec.provenance)
        self.trace_events.append(event)
        return output, value, event.copy()

    def close(self) -> None:
        self._executable = None
        super().close()


def open_learning_backend(target="auto", **bindings) -> TpuPallasLearningBackend | None:
    """Use only an explicitly requested, already initialized TPU runtime."""
    jax = sys.modules.get("jax")
    identity = bindings.get("identity")
    if (target != "tpu_pallas" or jax is None or not isinstance(identity, LiveIdentity)
            or identity.profile.tpu is None):
        return None
    try:
        return TpuPallasLearningBackend(**bindings) if jax.default_backend() == "tpu" else None
    except (AttributeError, OSError, RuntimeError):
        return None
