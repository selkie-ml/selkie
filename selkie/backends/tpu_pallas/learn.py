"""Diagnostic static-buffer executable and independent v6e stream calibration."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import math
from pathlib import Path
from statistics import median
import sys
from time import monotonic_ns
from typing import Sequence

import numpy as np

from ...runtime.learn_artifacts import BoundLearningBackend, RoofProbeRow, physical_roof_plan
from ...runtime.learn_contracts import LearningCapabilities, LiveIdentity, RoofPacket, SafetyProof
from ...runtime.learn_registry import translation_hooks

discover_translation_provider, attach_translation_sidecar = translation_hooks(__package__)


from . import _require_platform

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
        _require_platform()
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
    if sys.platform == "win32":
        return None
    jax = sys.modules.get("jax")
    identity = bindings.get("identity")
    if (target != "tpu_pallas" or jax is None or not isinstance(identity, LiveIdentity)
            or identity.profile.tpu is None):
        return None
    try:
        return TpuPallasLearningBackend(**bindings) if jax.default_backend() == "tpu" else None
    except (AttributeError, OSError, RuntimeError):
        return None


def _probe_digest():
    source = sha256()
    for name in ("learn.py", "probe_driver.py", "dma_dense.py", "counter_capture.py", "wipe.py"):
        source.update(Path(__file__).with_name(name).read_bytes())
    return source.hexdigest()


def _selkie_version() -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("selkie-ml")
    except PackageNotFoundError:
        return "0.5.1"


def _identity_for(profile, digest):
    from ...learn_math import digest_json
    from ...runtime.learn_calibration import v2_topology_digest
    from ...target import LearnKey, SkuFingerprint

    profile = replace(profile, projection_fixture=None)
    sku = SkuFingerprint.from_target_profile(profile)
    key = LearnKey.from_live(sku, profile.key, selkie_version=_selkie_version(),
        driver_version=profile.key.driver, ram_bytes=profile.ram_bytes,
        toolchain_digest=digest_json((profile.key.runtime, profile.key.sdk)),
        topology_digest=v2_topology_digest(profile), probe_source_digest=digest,
        estimator_revision="wave67c.tpu.v2")
    return LiveIdentity(key, profile, sku)


def _drift_pct(raw):
    split = len(raw)//2
    return 100*(median(raw[-split:])/median(raw[:split])-1)


def _stable_dispatch(result):
    from ...counters import timing_quality

    spread = result["block_spread"]["dispatch_us"]
    if spread is None or spread >= .03:
        return False
    for block in result["blocks"]:
        for raw in block["dispatch"].values():
            stats = timing_quality(raw)
            if (abs(_drift_pct(raw)) > 2 or stats["iqr_over_median"] > .03
                    or stats["p95_over_median"] > 1.06):
                return False
    return True


class TpuLearningBackend(TpuPallasLearningBackend):
    """Unprofiled micro-roofs. The inherited synthetic-sync probe remains diagnostic."""
    cold_proof = "streaming"
    capabilities = LearningCapabilities(frozenset(("bw", "direct_launch")), False, False,
                                        False, False, False, False, True)

    def __init__(self, *, identity=None, probe_driver=None, clock_ns=None, blocks=3, repeats=15):
        from .probe_driver import TpuProbeDriver
        from ...target import TPU_HARDWARE_PROFILES

        self.probe_source_digest = _probe_digest()
        if probe_driver is None:
            found = _identity_for(TpuProbeDriver()._template, self.probe_source_digest)
            if identity is not None and identity != found:
                raise ValueError("TPU device identity mismatch")
            identity = found
        elif identity is None:
            # Keep injected measurements out of any live device's learning namespace.
            p = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
            key = replace(p.key, backend=self.backend, device_uuid="injected-v6e", driver="injected")
            identity = _identity_for(replace(p, key=key), self.probe_source_digest)
        p = identity.profile
        if (not p.tpu or p.tpu.chips != 1 or p.key.arch != "v6e" or
                p.key.sku not in ("tpu_v6e", "tpu_v6e_1") or p.key.backend != self.backend or
                not (p.key.partition == "full" or p.key.partition.endswith("-chip"))):
            raise ValueError("expected single-chip TPU v6e")
        identity.sku.verify_profile(p)
        super().__init__(identity=identity, clock_ns=clock_ns or monotonic_ns)
        self.regime_payload = dict(dma_slots=4, double_buffer=True, timer_domain="host_wall",
                                   vmem_bytes=p.tpu.mosaic_limit_bytes)
        self._driver, self._blocks, self._repeats = probe_driver, blocks, repeats
        self.quarantined = False

    def calibration_packet(self, request, *, deadline_ns) -> RoofPacket:
        from ...runtime.learn_calibration import calibration_regime
        from .counter_capture import tpu_compiled_sample
        from .probe_driver import (_FAST_POINTS, _STREAM_BYTES, ProbeWipeError,
                                   run_tpu_calibration_probes)

        if self.quarantined:
            raise ProbeWipeError("TPU calibration quarantined after wipe failure")
        identity = self.identity()
        key = identity.key.digest
        regime = calibration_regime(identity, self.probe_source_digest, self.regime_payload)
        if (request.key_digest != key or request.implementation_digest != self.probe_source_digest or
                request.regime_digest not in (None, regime) or request.cold_proof != self.cold_proof):
            raise ValueError("TPU calibration request mismatch")
        if _STREAM_BYTES < 2 * identity.sku.l2_bytes:
            raise ValueError("insufficient TPU streaming footprint")
        try:
            result = run_tpu_calibration_probes(deadline_ns=deadline_ns, clock_ns=self._clock,
                driver=self._driver, blocks=self._blocks, repeats=self._repeats,
                dma_tile=(512, 512) if self._driver is None else (256, 256))
        except ProbeWipeError:
            self.quarantined = True
            self.close()
            raise
        training, validation = [], []
        # 67A treats drift as packet-wide. Keep an unstable dispatch campaign
        # entirely diagnostic, without dropping individual outliers or blocks.
        direct = _stable_dispatch(result)
        for block, points in enumerate(result["blocks"]):
            for name in ("read", "write", "dispatch"):
                dispatch = name == "dispatch"
                if dispatch and not direct:
                    continue
                for count, ns in points[name].items():
                    n = int(count)
                    raw = tuple(t/1000 for t in ns)
                    read = n*_STREAM_BYTES if name == "read" else 0
                    write = n*_STREAM_BYTES if name == "write" else 0
                    attrs = dict(pure=True, synthetic=True, flush_ok=True, block_id=block,
                        read_bytes=read, write_bytes=write, launches=n if dispatch else 1,
                        dispatch_mode="direct" if dispatch else "device", timer_domain="host_wall",
                        streaming_proof=True, streaming_bytes=read+write, regime_digest=regime,
                        provenance="jax_dispatch" if dispatch else "xla_hbm_stream",
                        passes=n, bytes_per_pass=0 if dispatch else _STREAM_BYTES)
                    if name == "read" and n == _FAST_POINTS[name][0]:
                        attrs["dma_tile"] = result["dma_tile"]
                        attrs["tpu_aux_ns"] = {k: points[k] for k in ("dma2", "dma4", "rw", "bf16", "int8", "step")}
                        if not direct:
                            attrs["tpu_aux_ns"]["dispatch"] = points["dispatch"]
                    dest = validation if n == _FAST_POINTS[name][-1] else training
                    dest.append(tpu_compiled_sample(sku=identity.sku, kernel_class="stream",
                        group_id=f"tpu.{block}.{name}.{count}", candidate_id=name, raw_us=raw,
                        duration_us=median(raw), parity_ok=result["parity_ok"], anchor_drift_pct=_drift_pct(raw),
                        static_attrs=attrs))
        proof = SafetyProof(True, result["parity_ok"], 0, None, result["wipe_ok"], 0,
                            True, True, True, True, key)
        return RoofPacket(key, request.design_digest, self.probe_source_digest,
            tuple(training), tuple(validation), proof, "selkie.learn.roof.v2",
            ("bw", "direct_launch"), regime, self.regime_payload)

    def fit_calibration(self, packet, *, records=(), anchors=()) -> dict:
        from ...runtime.learn_fit import _safe
        from .probe_driver import calibration_rates
        from .xprof_calibrate import fit_live_logo_cv

        if (not _safe(packet.safety) or packet.key_digest != self.identity().key.digest or
                packet.implementation_digest != self.probe_source_digest):
            raise ValueError("invalid TPU calibration proof")
        blocks = {}
        for sample in packet.training + packet.validation:
            a = sample.static_attrs
            if (sample.diagnostic_only or sample.tier != "tier0_calibration" or
                    sample.parity_ok is not True or sample.record is not None or
                    a.get("diagnostic_only") or a.get("provenance") == _PROVENANCE):
                raise ValueError("invalid TPU calibration evidence")
            points = blocks.setdefault(a["block_id"], {})
            points.update(a.get("tpu_aux_ns", {}))
            points.setdefault(sample.candidate_id, {})[str(a["passes"])] = tuple(t*1000 for t in sample.raw_us)
        physical = calibration_rates(blocks.values())
        physical["dma_tile"] = next(s.static_attrs["dma_tile"] for s in packet.training
                                    if "dma_tile" in s.static_attrs)
        physical["dispatch_diagnostic_only"] = not any(s.candidate_id == "dispatch" for s in packet.training)
        records = tuple(records)
        report = fit_live_logo_cv(records, physical=physical, anchors=anchors)
        if not records:
            # 67A applies this veto to physical channels only. LOGO ranking
            # stays prediction_only until competing workloads are validated.
            report["decision"] = "enabled"
        return report


def open_calibration_backend(target, *, identity=None, clock_ns=None, probe_driver=None):
    """Explicit registry entry point. No discovery or SDK initialization at import."""
    name = target if isinstance(target, str) else getattr(getattr(target, "key", None), "backend", None)
    if sys.platform == "win32" or name not in ("tpu_pallas", "auto"):
        return None
    try:
        return TpuLearningBackend(identity=identity, clock_ns=clock_ns, probe_driver=probe_driver)
    except (ImportError, OSError, RuntimeError, ValueError, IndexError):
        return None
