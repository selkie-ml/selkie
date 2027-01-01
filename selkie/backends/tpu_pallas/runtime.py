"""Episode-scoped execution of the closed TPU kernel catalog."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from ...lower.tpu_plan import verify_tpu_execution_plan
from ...lower.tpu_schedule import load_tpu_v1
from ...verifier import build_episode_storage_plan
from .emit import emit

from . import _require_platform

if TYPE_CHECKING:
    from .host_ple import HostPleTable

jax = None


def _compile_kernel(launch, arch, interpret, static):
    # The per-runner cache scopes the executable to one device profile.
    # JAX specializes this callable on argument pytrees, shapes, dtypes and sharding.
    options = {key: value for key, _, value in static}
    return jax.jit(emit(launch, arch=arch, interpret=interpret, **options))


def _host_indices(x):
    # Keep invalid host paths and expert IDs invalid when jit narrows to i32.
    if jax is not None and isinstance(x, jax.Array):
        return x
    x = np.asarray(x)
    if not x.size:
        return x.astype(np.int32)
    if x.dtype.kind not in "iu" or x.itemsize <= 4:
        return x
    live = x <= np.iinfo(np.int32).max
    if not np.issubdtype(x.dtype, np.unsignedinteger):
        live &= x >= -1
    return np.where(live, x.astype(np.int32), np.int32(-2))


class TpuBackendRunner:
    """Own output buffers until teardown. Inputs are borrowed unless registered.

    Use episode() for each item and round() for each host lookup. Register
    mutable input state with own(), leaving immutable weight trees unregistered.
    """
    def __init__(self, profile, *, interpret=False, host_ple: HostPleTable | None = None):
        # Keep the runtime bindings injectable and the launch metadata SDK-free.
        _require_platform()
        global jax, TpuEpisodeWiper, lower_to_tpu_mlir
        if jax is None:
            from .kernels.primitives import lower_to_tpu_mlir
            from .wipe import TpuEpisodeWiper
            import jax

        self.arch = load_tpu_v1(profile).arch
        if not interpret and jax.default_backend() != "tpu":
            raise RuntimeError("TPU execution requires a live TPU or explicit interpret=True")
        self.profile = profile
        self.interpret = interpret
        self.host_ple = host_ple
        self.wiper = TpuEpisodeWiper()
        self._compiled = lru_cache(maxsize=128)(_compile_kernel)
        self._active = self._round = self._host_failed = False

    @property
    def quarantined(self):
        return self.wiper.quarantined or self._host_failed

    def _require_active(self):
        if self.quarantined or not self._active:
            raise RuntimeError("requires a live, non-quarantined episode")

    @contextmanager
    def episode(self):
        if self.quarantined:
            raise RuntimeError("TPU executor quarantined")
        with self.wiper:
            self._active = True
            try:
                yield self
            finally:
                self._active = False
                if not self._host_failed:
                    self._clear_host()

    def _clear_host(self):
        if self.host_ple is not None:
            try:
                self.host_ple.wipe_round()
            except BaseException:
                # Let the independent device wiper finish even on host failure.
                self._host_failed = True
                raise

    @contextmanager
    def round(self):
        self._require_active()
        if self._round:
            raise RuntimeError("a TPU round is already active")
        self._round = True
        try:
            yield self
        finally:
            self._round = False
            self._clear_host()

    def prefetch_ple(self, rows):
        self._require_active()
        if not self._round or self.host_ple is None:
            raise RuntimeError("PLE prefetch requires a table and an active round")
        return self.host_ple.gather_rows(rows)

    def own(self, state):
        self._require_active()
        return self.wiper.own(state)

    def run(self, launch, *args, **options):
        self._require_active()
        if getattr(launch, "dma_slots", None) is not None:
            if launch.schedule.vmem_limit_bytes > self.profile.tpu.mosaic_limit_bytes:
                raise ValueError("DMA schedule exceeds runtime VMEM limit")
        # A pre-repeat journal may return the original input key. Preserve
        # borrowed inputs, including those already registered by the caller.
        borrowed = {id(x) for x in jax.tree.leaves((args, options))}
        family = getattr(launch, "family", launch)
        if family in ("commit_delta", "ragged_gmm_moe"):
            key = "path" if family == "commit_delta" else "ids"
            if len(args) >= 3:
                args = (*args[:2], _host_indices(args[2]), *args[3:])
            elif key in options:
                options[key] = _host_indices(options[key])
        if isinstance(options.get("parents"), list):
            options["parents"] = tuple(options["parents"])
        static, operands = [], {}
        for key, value in sorted(options.items()):
            if key in ("active_m", "path") or any(hasattr(x, "dtype") for x in jax.tree.leaves(value)):
                operands[key] = value
            else:
                # Include types so e.g. True cannot reuse a verified split_k=1.
                static.append((key, type(value), value))
        fn = self._compiled(launch, self.arch, self.interpret, tuple(static))
        outputs = fn(*args, **operands)
        self.own(tuple(x for x in jax.tree.leaves(outputs) if id(x) not in borrowed))
        return outputs

    def verify_plan(self, plan):
        verify_tpu_execution_plan(plan, self.profile)
        staging = sum(slot.nbytes for slot in self.host_ple.slots) if self.host_ple else 0
        return build_episode_storage_plan(plan.portable.model, host_staging_bytes=staging)

    def compile_and_verify(self, launch, *avals, **options):
        """Verify the production kernel signature and export TPU StableHLO."""
        fn = emit(launch, arch=self.arch, **options)
        return lower_to_tpu_mlir(fn, *avals, tpu_arch=self.arch,
                                 vmem_limit_bytes=self.profile.tpu.mosaic_limit_bytes)
