"""One Metal library for all physical learning probes."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

from ...runtime.learn_artifacts import BoundLearningBackend, RoofProbeRow, physical_roof_plan


def build_metal_roof_plan(l2_bytes: int) -> tuple[RoofProbeRow, ...]:
    return physical_roof_plan(l2_bytes)


def load_roof_probe_source() -> str:
    return Path(__file__).with_name("learn_probes.metal").read_text(encoding="utf-8")


def roof_probe_source_digest() -> str:
    return sha256(load_roof_probe_source().encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Metal4LibraryBundle:
    source_digest: str
    functions: tuple[str, ...] = ("selkie_roof_launch_noop", "selkie_roof_raw_barrier",
                                  "selkie_roof_stream_rw", "selkie_roof_flush")
    threads_per_threadgroup: int = 256

    @classmethod
    def roof(cls) -> Metal4LibraryBundle:
        return cls(roof_probe_source_digest())


class Metal4LearningBackend(BoundLearningBackend):
    backend = "metal4"
    format_name = "metallib"

    def _require(self, binding):
        if binding is None and sys.platform != "darwin":
            raise RuntimeError("live Metal 4 learning requires a Metal device on macOS")
        return super()._require(binding)

    def compile_roof_library(self, device=None):
        """Build all pipelines from the same MTLLibrary on the caller's device."""
        library, error = self._require(device).newLibraryWithSource_options_error_(
            load_roof_probe_source(), None, None)
        if library is None:
            raise RuntimeError(f"Metal roof compilation failed: {error}")
        pipelines = {}
        for name in Metal4LibraryBundle.roof().functions:
            fn = library.newFunctionWithName_(name)
            pipeline, error = device.newComputePipelineStateWithFunction_error_(fn, None)
            if pipeline is None:
                raise RuntimeError(f"Metal pipeline {name} failed: {error}")
            pipelines[name] = pipeline
        return library, pipelines
