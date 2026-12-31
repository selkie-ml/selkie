"""Episode-scoped execution of the closed TPU kernel catalog."""
from contextlib import contextmanager

import jax

from ...lower.tpu_plan import verify_tpu_execution_plan
from ...lower.tpu_schedule import load_tpu_v1
from ...verifier import build_episode_storage_plan
from .emit import emit
from .host_ple import HostPleTable
from .kernels.primitives import lower_to_tpu_mlir
from .wipe import TpuEpisodeWiper


class TpuBackendRunner:
    """Own output buffers until teardown. Inputs are borrowed unless registered.

    Use episode() for each item and round() for each host lookup. Register
    mutable input state with own(), leaving immutable weight trees unregistered.
    """
    def __init__(self, profile, *, interpret=False, host_ple: HostPleTable | None = None):
        self.arch = load_tpu_v1(profile).arch
        if not interpret and jax.default_backend() != "tpu":
            raise RuntimeError("TPU execution requires a live TPU or explicit interpret=True")
        self.profile = profile
        self.interpret = interpret
        self.host_ple = host_ple
        self.wiper = TpuEpisodeWiper()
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
        fn = emit(launch, arch=self.arch, interpret=self.interpret, **options)
        # A pre-repeat journal may return the original input key. Preserve
        # borrowed inputs, including those already registered by the caller.
        borrowed = {id(x) for x in jax.tree.leaves((args, options))}
        outputs = fn(*args)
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
