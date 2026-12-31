"""CUDA backend admission, episode verification and paired graph timing."""
from statistics import mean

from selkie.backends.base import BackendRunnerBase
from selkie.lower.plan import cuda_row_positions, verify_cuda_geometry
from selkie.schedule import schedule_arch
from selkie.target import TargetProfile
from .emit import SUPPORTED_CUDA_ARCHES
from .graph_runner import (
    CudaGraphPlan, CudaGraphSession, CudaWipeReceipt, LiveCudaGraphDriver,
    MockCudaGraphDriver, build_cuda_graph_plan, CudaGraphNodeKind, _validate_bindings,
)
from .ops_cuh import pack_round_control_block


def _physical(plan):
    if hasattr(plan, "cuda_launches"):
        return plan
    physical = getattr(plan, "physical_plan", None)
    return plan if physical is None else physical


def _checked_bindings(graph, bindings):
    if not bindings:
        raise ValueError("live CUDA verification and timing require real kernel bindings")
    bindings = dict(bindings)
    _validate_bindings(graph, bindings, require_reference=True)
    return bindings


def _matches_reference(session, bindings):
    return all(bindings[node.op_id].reference_check(node, session) is True
               for node in session.plan.nodes if node.kind is CudaGraphNodeKind.KERNEL)


def _round_controls(plan, graph, epoch):
    """Use a causal chain of verification rows for the chosen decode workload."""
    active = getattr(plan, "speculative_m", graph.bucket_m)
    max_ctx = graph.max_ctx
    ctx = getattr(plan, "ctx", max_ctx)
    positions = cuda_row_positions(active, graph.bucket_m, ctx, max_ctx)
    pos = positions[0]
    return pack_round_control_block(
        pos=pos, ltw_epoch=epoch, active_m=active, bucket_m=graph.bucket_m,
        tree_depth=active, conv_cursor=pos % 4, ring_cursor=pos % 1024,
        kv_span=ctx, flash_splits=graph.flash_splits, max_ctx=max_ctx,
        tokens=range(active), anc=range(-1, active - 1), row_pos=positions,
        tree_mask=tuple((2 << i) - 1 for i in range(active)),
    )


class CudaBackendRunner(BackendRunnerBase):
    """Cache only unbound launch descriptions, scoped to a target fingerprint."""

    def __init__(self, profile: TargetProfile, *, driver=None, allow_mock: bool = False,
                 binding_factory=None):
        self.profile = profile
        self.arch = schedule_arch(profile)
        if self.arch not in SUPPORTED_CUDA_ARCHES:
            raise ValueError("expected an NVIDIA CUDA target")
        if type(allow_mock) is not bool:
            raise TypeError("expected explicit mock opt-in")
        if binding_factory is not None and not callable(binding_factory):
            raise TypeError("expected callable binding_factory")
        if driver is None:
            driver = MockCudaGraphDriver() if allow_mock else LiveCudaGraphDriver(self.arch)
        self.driver = driver
        self.allow_mock = allow_mock and isinstance(driver, MockCudaGraphDriver)
        self.binding_factory = binding_factory
        self._cache = {}

    def compile_plan(self, plan, *, bucket_m=None, pdl_overlap=False,
                     flash_splits: int | None = None, pdl_proofs=()) -> CudaGraphPlan:
        if pdl_overlap and not self.profile.has_pdl:
            raise ValueError("profile does not support PDL")
        splits = getattr(plan, "flash_splits", None) if flash_splits is None else flash_splits
        graph = build_cuda_graph_plan(_physical(plan), arch=self.arch, bucket_m=bucket_m,
                                      pdl_overlap=pdl_overlap, flash_splits=splits,
                                      profile=self.profile, pdl_proofs=pdl_proofs)
        self._check_target(graph)
        key = (graph.plan_digest, graph.arch, self.profile.key.fingerprint_sha256())
        return self._cache.setdefault(key, graph)

    def _check_target(self, graph_plan):
        if (graph_plan.arch != self.arch or graph_plan.has_pdl and not self.profile.has_pdl
                or graph_plan.profile_fingerprint is not None
                and graph_plan.profile_fingerprint != self.profile.key.fingerprint_sha256()):
            raise ValueError("graph and CUDA target disagree")
        for node in graph_plan.nodes:
            if node.kind is CudaGraphNodeKind.KERNEL:
                verify_cuda_geometry(node.grid, node.threads, node.shared_bytes, self.profile)

    def open_episode(self, graph_plan, *, episode_buffers=None, kernel_bindings=None) -> CudaGraphSession:
        self._check_target(graph_plan)
        return CudaGraphSession(graph_plan, driver=self.driver, episode_buffers=episode_buffers,
                                kernel_bindings=kernel_bindings).open_episode()

    def close_episode(self, session: CudaGraphSession) -> CudaWipeReceipt:
        if session.driver is not self.driver:
            raise ValueError("foreign CUDA session")
        return session.close_episode()

    def _graph(self, plan):
        splits = getattr(plan, "flash_splits", None)
        physical = _physical(plan)
        if isinstance(physical, CudaGraphPlan):
            self._check_target(physical)
            return physical
        return self.compile_plan(physical, flash_splits=splits)

    def _resolve_bindings(self, graph, bindings):
        if bindings is None and self.binding_factory is not None:
            bindings = self.binding_factory(graph)
        return _checked_bindings(graph, bindings)

    def verify_topology_and_wipe(self, plan) -> bool:
        """Replay the demo DAG twice and verify both independent canary wipes."""
        return self._verify(plan, self._graph(plan), None)

    def compile_and_verify(self, plan, *, bindings=None, allow_topology_only=False) -> bool:
        """Require reference-checked kernels for live verification by default."""
        if type(allow_topology_only) is not bool:
            raise TypeError("expected explicit topology-only opt-in")
        if bindings is None and self.binding_factory is None and (self.allow_mock or allow_topology_only):
            return self.verify_topology_and_wipe(plan)
        graph = self._graph(plan)
        return self._verify(plan, graph, self._resolve_bindings(graph, bindings))

    def _verify(self, plan, graph, bindings):
        topology = bindings is None
        for epoch, value in enumerate((0xA5, 0x5A), 1):
            rcb = _round_controls(plan, graph, epoch)
            with self.open_episode(graph, kernel_bindings=bindings) as session:
                receipt = session.launch_round(rcb)
                if receipt.is_topology_only != topology or receipt.recaptures:
                    return False
                if topology:
                    if isinstance(self.driver, LiveCudaGraphDriver) and self.driver.check_eager():
                        return False
                elif not _matches_reference(session, bindings):
                    return False
                session.write_canary(value)
            wipe = session.wipe_receipt
            if not wipe.passed or wipe.verify_zero_status or wipe.leaked_bytes:
                return False
        return True

    def benchmark_abba(self, incumbent, candidate, *, blocks=8, bindings=None) -> tuple[float, float]:
        """Return paired milliseconds. Bindings may be shared or a pair of mappings.

        Offline optimizer candidates carry SelkieSim's prediction for their
        exact schedule vector. A bare mock graph has only synthetic timing.
        """
        if type(blocks) is not int or blocks < 1:
            raise ValueError("expected positive ABBA block count")
        plans = incumbent, candidate
        graphs = tuple(self._graph(plan) for plan in plans)
        if self.driver.quarantined:
            raise RuntimeError("driver quarantined")
        # Validate both arms before a first replay or the mock prediction shortcut.
        controls = tuple(_round_controls(plan, graph, 0) for plan, graph in zip(plans, graphs))
        if self.allow_mock and bindings is None and self.binding_factory is None:
            if all(hasattr(plan, "gpu_ms_per_round") for plan in plans):
                return incumbent.gpu_ms_per_round, candidate.gpu_ms_per_round
            pair = None, None
        else:
            pair = bindings if isinstance(bindings, tuple) else (bindings, bindings)
            pair = tuple(self._resolve_bindings(graph, mapping)
                         for graph, mapping in zip(graphs, pair, strict=True))
        samples = ([], [])
        for block in range(blocks):
            for arm in (0, 1, 1, 0):
                graph = graphs[arm]
                rcb = _round_controls(plans[arm], graph, block) if block else controls[arm]
                with self.open_episode(graph, kernel_bindings=pair[arm]) as session:
                    session.launch_round(rcb)
                    receipt = session.launch_round(rcb)
                    if not self.allow_mock and (receipt.is_topology_only or
                                                not _matches_reference(session, pair[arm])):
                        raise RuntimeError("CUDA benchmark failed kernel reference verification")
                    samples[arm].append(receipt.gpu_us / 1000)
        return mean(samples[0]), mean(samples[1])
