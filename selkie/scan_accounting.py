"""Weight traffic for a verified exposure, scoped to one dispatch cohort."""
from dataclasses import dataclass

from .contracts import require
from .dsl import (
    AlgebraicRuleId as Rule, algebraic_certificate_digest, codec_weight_nbytes, weight_spec_nbytes,
)
from .ir import ModelSpec


@dataclass(frozen=True, slots=True)
class ScanCredit:
    rule_id: Rule
    operand: str
    flops_saved: int
    row_stream_weight_bytes: int
    channel_first_scan_bytes: int
    cohort_union_bytes: int
    panel_bytes: int
    panels_removed: int
    rows_removed: int
    distinct_runs: int
    unproved_panels: bool
    scope_note: str


@dataclass(frozen=True, slots=True)
class ScanAccountingReport:
    credits: tuple[ScanCredit, ...]
    total_flops_saved: int
    total_row_stream_bytes: int
    total_channel_first_scan_bytes: int
    total_cohort_union_bytes: int


def dispatch_run_count(mask: int) -> int:
    require(type(mask) is int and mask >= 0, "invalid row mask")
    return (mask & ~(mask << 1)).bit_count()


def contiguous_runs(mask: int) -> tuple[tuple[int, int], ...]:
    """Pair rising and falling edges in linear time, even for sparse long contexts."""
    require(type(mask) is int and mask >= 0, "invalid row mask")
    edges = mask ^ (mask << 1)

    def positions():
        for i, byte in enumerate(edges.to_bytes((edges.bit_length() + 7) // 8, "little")):
            while byte:
                yield 8 * i + (byte & -byte).bit_length() - 1
                byte &= byte - 1

    it = positions()
    return tuple(zip(it, it, strict=True))


def build_complete_weight_shapes(spec: ModelSpec) -> dict[str, tuple[int, ...]]:
    return {w.name: w.shape for pack in spec.weight_packs for w in pack.weights}


def validate_weight_shape_map(op, shapes, *, context="") -> dict[str, tuple[int, ...]]:
    for name in op.weights:
        shape = shapes.get(name) if hasattr(shapes, "get") else None
        if type(shape) is not tuple or not shape or any(type(i) is not int or i <= 0 for i in shape):
            raise ValueError(f"{context} {op.op_id}: missing or invalid weight shape for {name!r}")
    return shapes


def compute_index_budget_scan_credit(op, matrix, *, mask, demand, streams, width,
                                     panel_bytes=None) -> ScanCredit:
    runs = dispatch_run_count(mask)
    retained = dispatch_run_count(demand)
    require(not demand & ~mask and type(streams) is int and streams > 0
            and type(width) is int and 0 < width <= matrix.shape[0], "invalid query panel")
    if panel_bytes is None:
        panel_bytes = codec_weight_nbytes((width, matrix.shape[-1]), matrix.codec, matrix.scale_dtype)
    require(type(panel_bytes) is int and panel_bytes > 0, "invalid panel bytes")
    rows = streams * (mask ^ demand).bit_count()
    panels = max(0, runs - retained)
    return ScanCredit(
        Rule.INDEX_BUDGET, op.outputs[0].name, 2 * rows * width * matrix.shape[-1],
        rows * panel_bytes, panels * panel_bytes, panel_bytes if demand else 0,
        panel_bytes, panels, rows, runs, False, "one query panel per contiguous dispatch",
    )


def compute_shortlist_scan_credit(op, matrix, *, mask, streams, static_n, ring_n,
                                  unproved_panels=False, panel_rows=None) -> ScanCredit:
    """Count the static list once and each private ring at most once per active row.

    Explicit certified panel rows can narrow this upper bound for overlapping rings.
    An unproved gather gets no scan credit, even when it saves arithmetic.
    """
    runs = dispatch_run_count(mask)
    n, k = matrix.shape
    require(all(type(i) is int and i >= 0 for i in (static_n, ring_n, streams))
            and streams and 0 < static_n + ring_n <= n, "invalid shortlist geometry")
    count = static_n + ring_n
    rows = streams * mask.bit_count()
    full = weight_spec_nbytes(matrix)

    def packed(size):
        return codec_weight_nbytes((size, k), matrix.codec, matrix.scale_dtype) if size else 0

    compact = packed(count)
    union = min(n, static_n + rows * ring_n) if rows else 0
    if panel_rows is not None:
        ids = set(panel_rows)
        require(all(type(i) is int and 0 <= i < n for i in ids)
                and int(bool(rows)) <= len(ids) <= union, "invalid certified panel union")
        union = len(ids)
    fetched = full if rows and unproved_panels else packed(union)
    saved = full - fetched if rows else 0
    return ScanCredit(
        Rule.SHORTLIST_DOT, op.outputs[0].name, 2 * rows * (n - count) * k,
        rows * (full - compact), saved, fetched, full, int(saved == full), 0, runs,
        unproved_panels, "one packed vocabulary union across the cohort",
    )


def account_exposure_scans(spec, sliced_plan, certificate) -> ScanAccountingReport:
    require(certificate.verified and certificate.witness_digest == algebraic_certificate_digest(certificate),
            "unverified exposure")
    ops = {o.op_id: o for o in spec.ops}
    weights = {w.name: w for pack in spec.weight_packs for w in pack.weights}
    rows = dict(sliced_plan.certificate.rows)
    contract = sliced_plan.contract
    credits = []
    for w in certificate.rewrites:
        if w.rule_id not in (Rule.INDEX_BUDGET, Rule.SHORTLIST_DOT):
            continue
        op = ops[w.before_ops[0]]
        matrix = weights[op.weights[0]]
        mask = rows[w.operand]
        if w.rule_id is Rule.INDEX_BUDGET:
            credit = compute_index_budget_scan_credit(
                op, matrix, mask=mask, demand=w.dimensions[0], streams=contract.streams,
                width=op.outputs[0].shape[-1])
        else:
            credit = compute_shortlist_scan_credit(
                op, matrix, mask=mask, streams=contract.streams, static_n=w.dimensions[0],
                ring_n=w.dimensions[1], unproved_panels=contract.unproved_panels)
        credits.append(credit)
    return ScanAccountingReport(
        tuple(credits), sum(c.flops_saved for c in credits),
        sum(c.row_stream_weight_bytes for c in credits),
        sum(c.channel_first_scan_bytes for c in credits), sum(c.cohort_union_bytes for c in credits),
    )
