"""Ordered verification journals and a one-row-lag target-to-draft feature bus."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from importlib import import_module
from math import prod
import re

import numpy as np

from selkie.contracts import require

from .types import WipeReceipt


# Storage planning is optional for portable decoding. Keep the module names
# literal so the layer and cycle checks can resolve every dependency.
ir = import_module("selkie.ir")
ops = import_module("selkie.ops")
verifier = import_module("selkie.verifier_core")


PAIRED_STORAGE_VERSION = 3
PAIRED_STORAGE_LAG = 1
PAIRED_BUS_SOURCE = "target.wide_hidden.rows"
PAIRED_BUS_DESTINATION = "draft.wide_hidden"
PAIRED_BUS_RULE = "refresh_from_verified_target"
ORDERED_DELTA_RULE = "delta_ordered_prefix"


@dataclass(frozen=True, slots=True)
class PairedEpisodeStoragePlan:
    target: ir.EpisodeStoragePlan
    draft: ir.EpisodeStoragePlan
    source: str = PAIRED_BUS_SOURCE
    destination: str = PAIRED_BUS_DESTINATION
    version: int = PAIRED_STORAGE_VERSION
    lag: int = PAIRED_STORAGE_LAG
    dtype: str = "bf16"
    endpoint: str = "last_accepted_ancestor"
    before: str = "release_round"
    repair: str = "previous_verified_target"


def _scratch(name, size, space="device"):
    return ir.Allocation(name, space, size, 64, "round_temp", True)


def _storage(allocations, bindings):
    spans = tuple(ir.WipeSpan(a.name, 0, a.nbytes) for a in allocations)
    scratch = tuple(span for a, span in zip(allocations, spans) if a.lifetime == "round_temp")
    return ir.EpisodeStoragePlan(allocations, scratch, spans, bindings)


def build_ordered_target_storage_plan(spec: ir.ModelSpec) -> ir.EpisodeStoragePlan:
    """Replace each normalized rank-one journal with its four ordered BF16 inputs."""
    stock = verifier.build_episode_storage_plan(spec)
    row_bytes = 2 * spec.max_batch * spec.max_verify_m
    payloads = {t.name: t for op in spec.ops for t in op.outputs}
    projections = {}
    for op in spec.ops:
        if op.op is ops.OpKind.GatedDeltaNet:
            p = dict(op.attrs)
            key_w = p["H_k"] * p["D_k"]
            val_w = p["H_v"] * p["D_v"]
            widths = (key_w, val_w, p["H_v"], p["H_v"])
            expected_inputs = (2 * key_w + val_w, p["H_v"], p["H_v"])
            for src_name, expected_w in zip(op.inputs[:3], expected_inputs, strict=True):
                tensor = payloads.get(src_name)
                require(
                    tensor is not None and tensor.dtype == "bf16"
                    and tensor.shape == (spec.max_batch, spec.max_verify_m, expected_w),
                    "ordered delta replay requires native BF16 post-fence operands",
                )
            projections[op.outputs[1].name] = tuple(
                _scratch(f"{op.op_id}.{suffix}", row_bytes * width)
                for suffix, width in zip("kvab", widths)
            )
    allocations = tuple(a for src in stock.allocations for a in projections.get(src.name, (src,)))
    require(len({a.name for a in allocations}) == len(allocations), "duplicate ordered allocation")
    bindings = tuple(
        replace(b, rule=ORDERED_DELTA_RULE, values=tuple(a.name for a in projections[b.values[0]]))
        if b.rule == "delta_rank1_prefix" else b for b in stock.commit_bindings
    )
    return _storage(allocations, bindings)


def _wide_dim(pair):
    require(pair.target_hidden == "wide_hidden" and pair.draft_hidden == "features",
            "invalid paired hidden interface")
    target, draft = pair.target, pair.draft
    hidden = next(t for op in target.ops for t in op.outputs if t.name == pair.target_hidden)
    wide = hidden.shape[-1]
    require(hidden.dtype == "bf16" and hidden.shape == (target.max_batch, target.max_verify_m, wide),
            "invalid verified target rows")
    for model, key in ((target, "target.wide_hidden"), (draft, PAIRED_BUS_DESTINATION)):
        slot = next((s for s in model.state_slots if s.name == key), None)
        require(slot is not None and slot.kind == "recurrent" and slot.dtype == "bf16"
                and slot.lifetime == "episode" and slot.shape[0] == model.max_batch
                and prod(slot.shape[1:]) == wide, "invalid paired recurrent slot")
    for op in draft.ops:
        if pair.draft_hidden in op.inputs:
            require(op.outputs[0].shape == (draft.max_batch, draft.max_verify_m, wide)
                    and op.outputs[0].dtype == "bf16", "invalid draft feature width or dtype")
    return wide


def _assemble(pair, branches, host_bytes):
    target = build_ordered_target_storage_plan(pair.target)
    draft = verifier.build_episode_storage_plan(pair.draft, extra_allocations=branches)
    rows = _scratch(PAIRED_BUS_SOURCE, 2 * pair.target.max_batch * pair.target.max_verify_m * _wide_dim(pair))
    require(type(host_bytes) is int and host_bytes >= 0,
            "invalid or missing host PLE staging")
    host = (_scratch("ple.slots", host_bytes, "host_ram"),) if host_bytes else ()
    bindings = tuple(
        ir.CommitBinding(b.slot, PAIRED_BUS_RULE, (PAIRED_BUS_SOURCE,), "target.wide_hidden",
                      "target.position", "ancestors") if b.slot == PAIRED_BUS_DESTINATION else b
        for b in draft.commit_bindings
    )
    return PairedEpisodeStoragePlan(
        _storage((*target.allocations, rows, *host), target.commit_bindings),
        replace(draft, commit_bindings=bindings),
    )


def build_paired_storage_plan_v3(
    pair: ir.SpeculativePair, *, branch_allocations: Mapping[str, int] | None = None,
    host_ple_bytes: int | None = None,
) -> PairedEpisodeStoragePlan:
    verifier.verify_speculative_pair(pair)
    if host_ple_bytes is None:
        host_ple_bytes = 0
    require(branch_allocations is None or isinstance(branch_allocations, Mapping), "invalid branches")
    branches = tuple(_scratch(k, n) for k, n in (branch_allocations or {}).items())
    plan = _assemble(pair, branches, host_ple_bytes)
    validate_paired_storage_plan_v3(pair, plan)
    return plan


def _matches(actual, expected):
    """Compare closed records strictly, including bool versus int and nested tuples."""
    if type(actual) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(actual) == len(expected) and all(_matches(a, b) for a, b in zip(actual, expected))
    if type(expected) in (str, int, bool):
        return actual == expected
    return all(_matches(getattr(actual, f.name), getattr(expected, f.name)) for f in fields(expected))


def validate_paired_storage_plan_v3(pair: ir.SpeculativePair, plan: PairedEpisodeStoragePlan) -> None:
    """Re-derive every fixed record. Only branch names/sizes and host bytes are configurable."""
    verifier.verify_speculative_pair(pair)
    require(type(plan) is PairedEpisodeStoragePlan, "invalid paired storage descriptor")
    names = {key for model in (pair.target, pair.draft) for pack in model.weight_packs
             for w in pack.weights for key in (w.name, w.alias_group) if key}
    for storage in (plan.target, plan.draft):
        require(type(storage) is ir.EpisodeStoragePlan and type(storage.allocations) is tuple,
                "invalid paired episode storage")
        for a in storage.allocations:
            require(type(a) is ir.Allocation and type(a.name) is str
                    and re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.]*", a.name) and a.name not in names
                    and type(a.nbytes) is int and a.nbytes > 0 and type(a.alignment) is int
                    and a.alignment >= 64 and not a.alignment & (a.alignment - 1)
                    and a.writable is True and type(a.alias_group) is str and not a.alias_group,
                    "invalid or aliased paired allocation")
            names.add(a.name)
    draft = verifier.build_episode_storage_plan(pair.draft)
    host_bytes = next((a.nbytes for a in plan.target.allocations if a.name == "ple.slots"), 0)
    extras = plan.draft.allocations[len(draft.allocations):]
    require(all(a.name != "ple.slots" for a in extras), "misplaced PLE staging")
    branches = tuple(_scratch(a.name, a.nbytes) for a in extras)
    expected = _assemble(pair, branches, host_bytes)
    require(_matches(plan, expected), "paired storage differs from canonical bindings, allocations or wipes")


class PairedWideHiddenBus:
    """In-memory reference. Only the published draft feature survives release_round."""

    def __init__(self, batch_size: int, max_verify_m: int, wide_dim: int):
        if not all(type(n) is int and n > 0 for n in (batch_size, max_verify_m, wide_dim)):
            raise ValueError("Expected positive bus dimensions")
        self._target_rows = np.zeros((batch_size, max_verify_m, wide_dim), np.float32)
        self._draft_wide_hidden = np.zeros((batch_size, wide_dim), np.float32)
        self.staged = self.published = False
        self._quarantined = False
        self._in_op = False

    @property
    def target_rows(self) -> np.ndarray:
        view = self._target_rows.view()
        view.flags.writeable = False
        return view

    @property
    def draft_wide_hidden(self) -> np.ndarray:
        view = self._draft_wide_hidden.view()
        view.flags.writeable = False
        return view

    def _check_healthy(self):
        if self._quarantined:
            raise RuntimeError("Paired bus is quarantined after failed wipe")

    def stage_target_rows(self, rows: np.ndarray) -> None:
        if self._in_op:
            raise RuntimeError("Reentrant bus operation is forbidden")
        self._check_healthy()
        if self.staged:
            raise RuntimeError("Release the previous round before staging rows")
        self._in_op = True
        try:
            arr = np.array(rows, dtype=np.float32, copy=True)
            self._check_healthy()
            if self.staged:
                raise RuntimeError("Release the previous round before staging rows")
            if arr.shape != self._target_rows.shape or not np.isfinite(arr).all():
                raise ValueError("Invalid verified feature rows")
            self._target_rows[:] = arr
            self.staged = True
        finally:
            self._in_op = False

    def repair_and_publish(
        self, accepted_paths: Sequence[Sequence[int]], *, parents: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._in_op:
            raise RuntimeError("Reentrant bus operation is forbidden")
        self._check_healthy()
        if not self.staged or self.published:
            raise RuntimeError("Publish exactly once after staging")
        self._in_op = True
        try:
            batch, width, _ = self._target_rows.shape
            try:
                raw_paths = tuple(tuple(path) for path in accepted_paths)
            except TypeError as exc:
                raise ValueError("Expected one accepted path per batch row") from exc
            if len(raw_paths) != batch:
                raise ValueError("Expected one accepted path per batch row")
            ancestry = None
            if parents is not None:
                p_tuple = tuple(parents)
                if (len(p_tuple) != width or p_tuple[0] != -1
                        or any(isinstance(p, (bool, np.bool_))
                               or not isinstance(p, (int, np.integer)) for p in p_tuple)):
                    raise ValueError("Invalid tree parent metadata")
                ancestry = [(0,)]
                for idx in range(1, width):
                    par = int(p_tuple[idx])
                    if not 0 <= par < idx:
                        raise ValueError("Non-topological parent metadata")
                    ancestry.append(ancestry[par] + (idx,))
            paths = []
            for path in raw_paths:
                if not path:
                    raise ValueError("Expected nonempty accepted path")
                canon = []
                for elem in path:
                    if (isinstance(elem, (bool, np.bool_, np.timedelta64, np.datetime64))
                            or not isinstance(elem, (int, np.integer))):
                        raise ValueError("Expected integer path indices")
                    iv = int(elem)
                    if not 0 <= iv < width:
                        raise ValueError("Path index out of range")
                    canon.append(iv)
                canon_t = tuple(canon)
                if canon_t[0] != 0 or len(set(canon_t)) != len(canon_t):
                    raise ValueError("Accepted path must start at root 0 with unique indices")
                if ancestry is not None and canon_t != ancestry[canon_t[-1]]:
                    raise ValueError("Accepted path violates tree ancestry")
                paths.append(canon_t)
            # Gather and finite-check the entire batch before publishing any row.
            repair = self._draft_wide_hidden.copy()
            next_draft = np.empty_like(self._draft_wide_hidden)
            for b, path in enumerate(paths):
                if len(path) > 1:
                    repair[b] = self._target_rows[b, path[-2]]
                next_draft[b] = self._target_rows[b, path[-1]]
            if not np.isfinite(repair).all() or not np.isfinite(next_draft).all():
                raise ValueError("Nonfinite staged or draft feature encountered")
            self._draft_wide_hidden[:] = next_draft
            self.published = True
            return repair, self._draft_wide_hidden.copy()
        finally:
            self._in_op = False

    def _clear(self, *buffers):
        wiped_bytes = 0
        all_zero = True
        for buffer in buffers:
            try:
                buffer.fill(0)
                if buffer.view(np.uint8).any():
                    all_zero = False
                else:
                    wiped_bytes += buffer.nbytes
            except Exception:
                all_zero = False
        self.staged = self.published = False
        if not all_zero:
            self._quarantined = True
        return WipeReceipt(wiped_bytes, all_zero, 0)

    def release_round(self) -> WipeReceipt:
        self._check_healthy()
        if self.staged and not self.published:
            raise RuntimeError("Publish verified features before releasing target rows")
        return self._clear(self._target_rows)

    def wipe(self) -> WipeReceipt:
        return self._clear(self._target_rows, self._draft_wide_hidden)
