"""Immutable launch metadata. No bound arrays or device handles live here."""
from dataclasses import dataclass

from .._schedule import Schedule
from ..contracts import require
from ..dsl import (
    AttentionTileContract, BatchTopology, DeploymentOverlay, MoeRoutingContract, SyncContract,
    _route_pair, verify_overlay_structure,
)
from ..ir import (
    AccessMode, BoundedLoop, BufferDecl, CheckedPlan, Fence, IndexExpr, IntrinsicCall,
    Join, KernelSpec, Load, MemSpace, ModelSpec, Predicate, Statement, Store, TypedKernel,
)
from .counters import CounterReservation


@dataclass(frozen=True, slots=True)
class LaunchPolicy:
    """Binding and dependency requirements for a specialized backend launch."""
    batch: BatchTopology | None = None
    attention: AttentionTileContract | None = None
    routing: MoeRoutingContract | None = None
    waits: tuple[SyncContract, ...] = ()
    pdl_trigger: bool = False

    def __post_init__(self):
        require((self.batch is None or type(self.batch) is BatchTopology)
                and (self.attention is None or type(self.attention) is AttentionTileContract)
                and (self.routing is None or type(self.routing) is MoeRoutingContract
                     and self.routing.renormalize and not self.routing.prune_taus)
                and type(self.waits) is tuple and all(type(e) is SyncContract
                    and e.kind in ("barrier_device", "barrier_war", "pdl_overlap") for e in self.waits)
                and type(self.pdl_trigger) is bool, "unsupported backend launch policy")


def launch_policies(model, overlay):
    """Resolve routing at both stages and waits at exactly their consumer launches."""
    nodes = {op.op_id: op for op in model.ops}
    tiles = {t.op_id: t for t in overlay.attention_tiles}
    routes = {op.op_id: route for route in overlay.moe_routing for op in _route_pair(nodes, route)}
    triggers, waits = set(), {}
    for edge in sorted(overlay.sync_contracts, key=lambda e: e.edge_id):
        if edge.kind == "pdl_overlap":
            triggers.update(edge.producers)
        for consumer in edge.consumers:
            waits.setdefault(consumer, []).append(edge)
    return {key: LaunchPolicy(overlay.batch, tiles.get(key), routes.get(key),
                              tuple(waits.get(key, ())),
                              key in triggers) for key in nodes}


def verify_launch_policies(model, policies, *, has_pdl):
    """Recheck embedded policies when replaying a serialized or replaced plan."""
    require(policies.keys() == {op.op_id for op in model.ops}
            and all(type(p) is LaunchPolicy for p in policies.values()), "invalid launch policy map")
    batch = next(iter(policies.values())).batch if policies else None
    require(not batch or (batch.max_streams, batch.verify_width_per_stream)
            == (model.max_batch, model.max_verify_m), "unspecialized batch")
    edges = tuple(dict.fromkeys(e for p in policies.values() for e in p.waits))
    pairs = [(src, dst) for e in edges for src in e.producers for dst in e.consumers]
    require(len(pairs) == len(set(pairs)), "multiple synchronization contracts for one dependency")
    require(has_pdl or not any(e.kind == "pdl_overlap" for e in edges), "PDL unavailable")
    tiles = tuple(p.attention for p in policies.values() if p.attention)
    routes = tuple(dict.fromkeys(p.routing for p in policies.values() if p.routing))
    overlay = DeploymentOverlay(batch=batch, sync_contracts=edges, attention_tiles=tiles,
                                moe_routing=routes)
    verify_overlay_structure(model, overlay)
    require(launch_policies(model, overlay) == policies, "misplaced deployment policy")


@dataclass(frozen=True, slots=True)
class EncoderWindow:
    op_ids: tuple[str, ...]
    concurrent: bool = False


def verify_sibling_state_order(model, groups, *, delayed=False):
    """Keep RAW, WAR and WAW edges when siblings move to their first or last member."""
    if not groups:
        return
    ops = model.ops
    order = {op.op_id: i for i, op in enumerate(ops)}
    scheduled = order.copy()
    for group in groups:
        epoch = (max if delayed else min)(order[name] for name in group)
        for name in group:
            scheduled[name] = epoch

    storage = {s.name: s.alias_group or s.name for s in model.state_slots}
    writers, accesses = {}, {}
    for op in ops:
        epoch = scheduled[op.op_id]
        reads = {storage[k] for k in op.state_reads}
        writes = {storage[k] for k in op.state_writes}
        for slot in reads | writes:
            prior = accesses if slot in writes else writers
            require(prior.get(slot, -1) < epoch, "sibling scheduling violates state dependency")
            accesses[slot] = max(accesses.get(slot, -1), epoch)
            if slot in writes:
                writers[slot] = epoch


def encoder_windows(model):
    """Physical windows launch a sibling group at its earliest member."""
    groups = tuple(group for v in model.visits for group in v.sibling_epochs)
    verify_sibling_state_order(model, groups)
    siblings = {name: group for group in groups for name in group}
    emitted = set()
    for op in model.ops:
        if op.op_id not in emitted:
            group = siblings.get(op.op_id, (op.op_id,))
            emitted.update(group)
            yield EncoderWindow(group, len(group) > 1)


@dataclass(frozen=True, slots=True)
class PhysicalPlan:
    model: ModelSpec
    choices: tuple[Schedule, ...]
    windows: tuple[EncoderWindow, ...]
    counters: tuple[CounterReservation, ...]
    wipe_manifest: tuple[tuple[str, int, int], ...]
    persistent_handles: tuple = ()
