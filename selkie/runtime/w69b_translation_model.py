"""Translation evidence and memory service in bytes, ns and decimal GB/s."""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Literal

from selkie.counters import timing_quality
from selkie.representation_contracts import (
    TRANSLATION_SIDECAR_SCHEMA, StreamProtection, TranslationHierarchy, WalkerKnee,
    canonical_json, digest_json, strict_loads_json,
)
from selkie.target import directional_memory_us


def translation_coverage(record):
    """Identify usable measurement channels independently of the cache key."""
    channels = {field for field in ("l1i_bytes", "l1d_bytes", "l2_bytes", "tlb_l1_entries",
                                    "tlb_l2_entries", "walk_hit_ns", "walk_miss_ns")
                if getattr(record, field)}
    for k in record.walker_knees:
        if min(k.per_chain_ns) <= 0 or len(k.levels) < 2:
            continue
        regime = (k.axis, k.mode, k.stride_bytes, k.span_bytes, k.active_lanes)
        channels.add(("sweep", regime))
        if k.capacity_walks_per_ns and k.service_ns:
            channels.add(("capacity", regime))
        if k.cliff_detected:
            channels.add(("cliff", regime))
    for s in record.stream_protection:
        if s.overlap_ok and s.repeats >= 5 and min(s.solo_ns, s.normal_ns, s.hinted_ns) > 0:
            regime = (s.hint, s.direction, s.stride_bytes, s.span_bytes, s.stream_bytes)
            channels.add(("stream", regime))
            if s.bw_matched:
                channels.add(("matched", regime))
            if s.eta_nt is not None:
                channels.add(("fit", regime))
    return channels


TRANSLATION_TTL_NS = 86_400_000_000_000


def preserves_coverage(incumbent, candidate):
    return ((incumbent.source != "live" or candidate.source == "live")
            and translation_coverage(incumbent) <= translation_coverage(candidate))


_FIELDS = {"schema", "key_digest", "generation", "created_ns", "expires_ns", "record",
           "evidence_digest", "physical_generation", "physical_regime", "physical_fit_digest",
           "payload_sha256"}


def seal_translation(record, *, generation, created_ns, expires_ns,
                     physical_generation=0, physical_regime="", physical_fit_digest=""):
    if not translation_coverage(record) or not record.evidence_digest or record.source == "unknown":
        raise ValueError("missing translation evidence")
    obj = dict(schema=TRANSLATION_SIDECAR_SCHEMA, key_digest=record.key_digest,
               physical_generation=physical_generation, physical_regime=physical_regime,
               physical_fit_digest=physical_fit_digest,
               generation=generation, created_ns=created_ns, expires_ns=expires_ns,
               record=record.to_dict(), evidence_digest=record.evidence_digest)
    return canonical_json(dict(obj, payload_sha256=digest_json(obj)))


def unseal_translation(text, key):
    obj = strict_loads_json(text)
    if type(obj) is not dict or obj.keys() != _FIELDS:
        raise ValueError("invalid translation envelope")
    checksum = obj.pop("payload_sha256")
    # A writer holding the directory lock must inspect the incumbent even
    # when the cache directory has been reused for a different identity.
    if key is None:
        key = obj["key_digest"]
    if (obj["schema"] != TRANSLATION_SIDECAR_SCHEMA or obj["key_digest"] != key
            or type(obj["physical_generation"]) is not int or not 0 <= obj["physical_generation"] < 2**64
            or type(obj["physical_regime"]) is not str
            or type(obj["physical_fit_digest"]) is not str
            or bool(obj["physical_generation"]) != bool(obj["physical_regime"])
            or bool(obj["physical_generation"]) != bool(obj["physical_fit_digest"])
            or not key or checksum != digest_json(obj)
            or any(type(obj[k]) is not int or not 0 < obj[k] < 2**64
                   for k in ("generation", "created_ns", "expires_ns"))
            or obj["created_ns"] >= obj["expires_ns"]):
        raise ValueError("invalid translation identity, digest or lifetime")
    record = TranslationHierarchy.from_dict(obj["record"])
    if (not translation_coverage(record) or record.key_digest != key
            or record.source == "unknown" or not record.evidence_digest
            or record.evidence_digest != obj["evidence_digest"]):
        raise ValueError("unverified translation evidence")
    return obj, record


def _mad(samples):
    center = median(samples)
    return median(abs(x - center) for x in samples)


def _stable(samples):
    if min(samples) <= 0:
        return False
    quality = timing_quality(samples)
    return quality["iqr_over_median"] <= .10 and quality["p95_over_median"] <= 1.30


def stream_protection(solo, normal, hinted, *, normal_gbs, hinted_gbs, overlap_ok,
                      hint, stride_bytes, span_bytes, stream_bytes, backend="cpu",
                      direction="read", engine=None, bw_tol=.10,
                      pressure_fit_eta: float | None = None):
    """Only an independently validated pressure-curve fit can grant credit.

    A scalar rate describes a fixed rate across all trials. Live probes pass
    per-window rates so an outlier cannot hide behind the median.
    """
    if not solo or len(solo) != len(normal) or len(normal) != len(hinted):
        raise ValueError("expected paired stream samples")
    if pressure_fit_eta is not None and not 0 <= pressure_fit_eta <= 1:
        raise ValueError("invalid pressure fit")

    def rates(values):
        if isinstance(values, (int, float)):
            return (values,)*len(solo)
        if len(values) != len(solo):
            raise ValueError("expected a rate for each paired trial")
        return values

    nb, hb = rates(normal_gbs), rates(hinted_gbs)
    if not 0 <= bw_tol <= 1 or any(not isfinite(x) or x < 0 for seq in
                                   (solo, normal, hinted, nb, hb) for x in seq):
        raise ValueError("invalid timing or rate")
    ev = [n-s for n, s in zip(normal, solo)]
    saved = [n-h for n, h in zip(normal, hinted)]
    e, p, mad = median(ev), median(saved), _mad(ev)
    floor = max(2., .05*median(solo), 3*1.4826*mad)
    matched = all(min(a, b) > 0 and abs(a-b)/max(a, b) <= bw_tol for a, b in zip(nb, hb))
    raw = p/e if overlap_ok and e > floor else None
    eta = None
    if (pressure_fit_eta is not None and len(ev) >= 5 and raw is not None and matched
            and hint != "none" and engine != "metal" and not backend.lower().startswith("metal")
            and p > 3*1.4826*_mad(saved) and all(map(_stable, (solo, normal, hinted)))):
        eta = pressure_fit_eta
    cell = StreamProtection(hint, direction, stride_bytes, span_bytes, stream_bytes,
                            median(solo), median(normal), median(hinted), median(nb),
                            median(hb), len(ev), mad, overlap_ok, matched, e, p, floor,
                            raw, eta, backend)
    cell.to_dict()
    return cell


def detect_walker_knee(levels, per_chain_ns, *, axis, stride_bytes, span_bytes,
                       active_lanes=1, mode="solo", miss_frac_ref=None, service_ns=None):
    levels, times = tuple(levels), tuple(per_chain_ns)
    if (not levels or len(times) != len(levels) or min(times) <= 0 or
            (miss_frac_ref is not None and not 0 <= miss_frac_ref <= 1)):
        raise ValueError("invalid walker observations")
    x = [n*active_lanes/t for n, t in zip(levels, times)]
    cliff = next((i for i in range(1, len(x)) if x[i] < .70*max(x[:i])), None)
    # A collapse does not confirm a plateau. Require a second near-peak
    # observation with at most 5% further throughput gain.
    stop = cliff or len(x)
    peak = max(x[:stop])
    idx = next((i for i in range(1, stop-1)
                if min(x[i:i+2]) >= .90*peak and peak <= x[i]*1.05), None)
    capacity = x[idx]*miss_frac_ref if idx is not None and miss_frac_ref else None
    knee = WalkerKnee(axis, mode, stride_bytes, span_bytes, active_lanes, levels, times,
                      knee=levels[-1 if idx is None else idx], censored=idx is None,
                      cliff_detected=cliff is not None, cliff_level=levels[cliff] if cliff else None,
                      safe_max_level=levels[cliff-1] if cliff else None,
                      capacity_walks_per_ns=capacity, service_ns=service_ns)
    knee.to_dict()
    return knee


@dataclass(frozen=True, slots=True)
class TranslationDemand:
    """One mapping class per window. Page counts include any one-pass streams.

    Runs are (first page, count). Only explicit mapping identities establish
    aliases. Supply separate demands for disjoint sparse and stream mappings.
    """
    page_bytes: int
    unique_pages: int
    page_references: int
    sparse_resident_bytes: int = 0
    stream_read_bytes: int = 0
    stream_write_bytes: int = 0
    code_bytes: int = 0
    code_passes: int = 1
    window_ns: float = 1.
    axis: Literal["mlp", "threads", "warps", "blocks"] = "mlp"
    concurrency: int = 1
    active_lanes: int = 1
    stride_bytes: int | None = None
    span_bytes: int | None = None
    page_runs: tuple[tuple[int, int], ...] = ()
    mapping_id: str | None = None
    hint: str = "default"
    mode: str | None = None
    stream_unique_bytes: int | None = None

    def __post_init__(self):
        if (self.page_bytes <= 0 or self.page_bytes.bit_count() != 1
                or min(self.unique_pages, self.page_references, self.sparse_resident_bytes,
                       self.stream_read_bytes, self.stream_write_bytes, self.code_bytes,
                       self.code_passes, self.stream_unique_bytes or 0) < 0
                or min(self.concurrency, self.active_lanes) <= 0 or not 0 < self.window_ns < float("inf")
                or any(first < 0 or count <= 0 for first, count in self.page_runs)
                or any(x is not None and x <= 0 for x in (self.stride_bytes, self.span_bytes))):
            raise ValueError("invalid translation demand")


@dataclass(frozen=True, slots=True)
class TranslationCost:
    unique_pages: int
    pte_bytes: float
    ifetch_bytes: float
    ifetch_footprint_bytes: float
    effective_stream_pressure_bytes: float
    footprint_bytes: float
    cache_hit: float
    eta_nt: float
    l1_miss_frac: float
    tlb_miss_frac: float
    walks: float
    l2_tlb_hits: float
    walk_service_ns: float
    walker_capacity: float | None
    walker_utilization: float
    cache_port_bytes: float
    dram_read_bytes: float
    dram_write_bytes: float
    directional_ns: float
    port_ns: float
    dependent_ns: float
    unqueued_ns: float
    queue_ns: float
    memory_ns: float
    cliff_violation: bool
    safe_max_concurrency: int | None

    @property
    def queue_us(self):
        return self.queue_ns / 1000

    @property
    def dram_bytes(self):
        return self.dram_read_bytes + self.dram_write_bytes


def _union(runs):
    end = total = 0
    for start, count in sorted(runs):
        total += max(0, start+count-max(start, end))
        end = max(end, start+count)
    return total


def _runs(d):
    if d.page_runs:
        return d.page_runs
    stream = d.stream_read_bytes + d.stream_write_bytes
    if d.stream_unique_bytes is not None:
        stream = min(stream, d.stream_unique_bytes)
    pages = (stream+d.page_bytes-1)//d.page_bytes
    return ((0, max(d.unique_pages, pages)),)


def _mapping(d, i):
    # Without ranges a mapping identity does not establish aliasing.
    return (d.page_bytes, d.mapping_id if d.page_runs and d.mapping_id is not None else i)


def _groups(demands):
    groups = defaultdict(list)
    for i, d in enumerate(demands):
        groups[_mapping(d, i)].extend(_runs(d))
    return groups.values()


def unique_pages(demands):
    return sum(map(_union, _groups(demands)))


def _pte_footprint(demands, line, entry, fanout, fractions):
    total = 0.
    for runs in _groups(demands):
        for j, q in enumerate(fractions):
            width = (line//entry)*fanout**j
            total += line*q*_union((a//width, (a+n-1)//width-a//width+1)
                                   for a, n in runs if n)
    return total


def _supports(h, mode):
    if mode in ("normal", "solo"):
        return h.engine != "unknown"
    if mode == "cs":
        return h.engine == "cuda" and h.supports_cuda_cs is True
    if mode == "ldnp":
        return h.engine == "cpu" and h.supports_arm_ldnp is True
    return (mode == "movnt" and h.engine == "cpu") or (mode == "hip_nt" and h.engine == "rocm")


def _same_geometry(h, d, cell):
    return (h.page_bytes == d.page_bytes and d.stride_bytes == cell.stride_bytes
            and d.span_bytes == cell.span_bytes)


def stream_eta(h, d, direction, size):
    if not size or not _supports(h, d.hint):
        return 0.
    matches = [s for s in h.stream_protection if s.hint == d.hint and s.direction == direction
               and s.stream_bytes == size and _same_geometry(h, d, s)]
    if len(matches) != 1:
        return 0.
    s = matches[0]
    backend = s.backend.lower()
    if (s.repeats < 5 or not s.overlap_ok or not s.bw_matched or s.eviction_ns <= s.floor_ns
            or s.protection_ns <= 0
            or backend and not (backend.startswith(h.engine) or h.engine == "cpu" and backend == "host_cpu")):
        return 0.
    return s.eta_nt or 0.


def _resident(h, d):
    return max(0, d.sparse_resident_bytes-(h.l1d_bytes or 0))


def _footprints(pairs):
    """Data union, instruction footprint, stream pressure and transferred bytes."""
    data = defaultdict(int)
    ranges = defaultdict(list)
    code = fetch = pressure = streams = saved = 0.
    for i, (h, d) in enumerate(pairs):
        key = _mapping(d, i)
        data[key] += _resident(h, d)
        if d.mapping_id is not None and d.page_runs and d.sparse_resident_bytes:
            ranges[key].extend(d.page_runs)
        if h.ifetch_shares_cache and h.l1i_bytes and d.code_passes:
            spill = max(0, d.code_bytes-h.l1i_bytes)
            fetch += d.code_bytes + spill*(d.code_passes-1)
            code += d.code_bytes
        size = d.stream_read_bytes + d.stream_write_bytes
        protected = sum(n*stream_eta(h, d, direction, n) for direction, n in
                        (("read", d.stream_read_bytes), ("write", d.stream_write_bytes)))
        u = size if d.stream_unique_bytes is None else min(size, d.stream_unique_bytes)
        pressure += (size-protected)*(u/size) if size else 0.
        streams += size
        saved += protected
    for key, runs in ranges.items():
        data[key] = min(data[key], key[0]*_union(runs))
    return sum(data.values()), code, fetch, pressure, saved/streams if streams else 0.


def _stream_mode(h, d):
    hint = d.mode or d.hint
    return hint if _supports(h, hint) else "normal"


def matching_knees(h, d, backgrounds=()):
    if ((d.axis == "threads" and h.engine != "cpu") or
            (d.axis in ("warps", "blocks") and h.engine not in ("cuda", "rocm", "metal"))):
        return []
    modes = set(backgrounds)
    if d.mode:
        modes.add(d.mode)
    elif d.stream_read_bytes or d.stream_write_bytes or d.hint not in ("none", "default"):
        modes.add(_stream_mode(h, d))
    else:
        modes.add("solo")
    return [k for k in h.walker_knees if k.axis == d.axis and k.mode in modes
            and _supports(h, k.mode) and k.active_lanes == d.active_lanes and _same_geometry(h, d, k)]


def walk_service_ns(h, hit, shares):
    service = h.walk_hit_ns if h.walk_hit_ns is not None else h.walk_miss_ns or 0.
    if shares and h.walk_miss_ns is not None:
        service = hit*service + (1-hit)*h.walk_miss_ns
    return service


def miss_fractions(h, local, domain):
    m2 = max(0., 1-h.tlb_l2_entries/max(1, domain)) if h.tlb_l2_entries else 0.
    m1 = max(0., 1-h.tlb_l1_entries/max(1, local)) if h.tlb_l1_entries else m2
    return m1, min(m1, m2)


def price_translation(hierarchy: TranslationHierarchy, demands: tuple[TranslationDemand, ...], *,
                      cache_bytes: int, cache_gbs: float, dram_read_gbs: float, dram_write_gbs: float,
                      line_bytes=64, pte_bytes=None, pt_levels=1, pt_fanout=512,
                      pte_cache_access_frac=None, l1_tlb_miss_ns=0., turnaround=None,
                      cache_hit_override=None, external_bytes=0., shared_tlb_pages=None,
                      cache_peers=(), walker_peers=()) -> TranslationCost:
    """Price this job's traffic with optional (hierarchy, demand) cache co-tenants.

    Unknown TLB geometry admits only compulsory walks. Explicit PTE sharing
    alone uses a one-level 8-byte leaf proxy. Omit unverified upper levels.
    """
    h = hierarchy
    if (min(cache_bytes, cache_gbs, external_bytes, l1_tlb_miss_ns) < 0
            or min(dram_read_gbs, dram_write_gbs, line_bytes, pt_levels, pt_fanout) <= 0
            or (cache_hit_override is not None and not 0 <= cache_hit_override <= 1)):
        raise ValueError("invalid memory service parameters")
    entry = 8 if pte_bytes is None else pte_bytes
    fractions = (1.,)*pt_levels if pte_cache_access_frac is None else tuple(pte_cache_access_frac)
    if (entry <= 0 or line_bytes % entry or len(fractions) != pt_levels
            or any(not 0 <= q <= 1 for q in fractions)):
        raise ValueError("invalid page table geometry")
    pairs = [(h, d) for d in demands]
    data, code, fetch, pressure, eta = _footprints(pairs)
    all_pairs = pairs + list(cache_peers)
    resident, insn, _, streams, _ = _footprints(all_pairs)
    backgrounds = {_stream_mode(owner, peer) for owner, peer in all_pairs + list(walker_peers)
                   if peer.stream_read_bytes or peer.stream_write_bytes}

    def shares(owner):
        return owner.pte_shares_cache or (owner.pte_shares_cache is None and pte_bytes is not None)

    pte = _pte_footprint([d for owner, d in all_pairs if shares(owner)],
                         line_bytes, entry, pt_fanout, fractions)
    footprint = resident + insn + streams + pte + external_bytes
    hit = min(1., cache_bytes/max(1., footprint)) if cache_hit_override is None else cache_hit_override
    pages = unique_pages(demands)
    domain_pages = max(pages, shared_tlb_pages or 0)
    service = walk_service_ns(h, hit, shares(h))
    walks = hits = dep = m1_sum = m2_sum = refs = 0.
    capacity = cap = None
    seen = defaultdict(list)
    concurrency = defaultdict(int)
    for i, d in enumerate(demands):
        runs = _runs(d)
        local = _union(runs)
        previous = seen[_mapping(d, i)]
        cold = _union(previous+list(runs))-_union(previous)
        previous.extend(runs)
        q = max(local, d.page_references)
        m1, miss = miss_fractions(h, local, domain_pages)
        w = cold + (q-cold)*miss
        l2 = (q-cold)*(m1-miss)
        walks += w
        hits += l2
        m1_sum += m1*q
        m2_sum += miss*q
        refs += q
        dep += (w*service + l2*l1_tlb_miss_ns)/(d.concurrency*d.active_lanes)
        for k in matching_knees(h, d, backgrounds):
            if k.cliff_detected:
                concurrency[k] += d.concurrency
                cap = min(cap or k.safe_max_level, k.safe_max_level)
            if k.capacity_walks_per_ns and not k.censored and k.service_ns:
                slots = k.capacity_walks_per_ns*k.service_ns
                capacity = min(capacity or slots, slots)
    reads = sum(d.stream_read_bytes for d in demands)
    writes = sum(d.stream_write_bytes for d in demands)
    pte_traffic = walks*line_bytes*sum(fractions) if shares(h) else 0.
    port_bytes = data*hit + fetch + pte_traffic + reads + writes
    dram = reads + (data + fetch + pte_traffic)*(1-hit)
    directional = 1000*directional_memory_us(dram, writes, dram_read_gbs, dram_write_gbs, turnaround)
    if cache_gbs:
        directional += data*hit/cache_gbs
    port = port_bytes/cache_gbs if cache_gbs else 0.
    base = max(directional, port, dep)
    offered = walks*service/base if base else 0.
    rho = offered/capacity if capacity else 0.
    queue = base*max(0., rho-1)
    return TranslationCost(pages, pte, fetch, code, pressure, footprint, hit, eta,
                           m1_sum/max(1, refs), m2_sum/max(1, refs), walks, hits, service,
                           capacity, rho, port_bytes, dram, writes, directional, port, dep,
                           base, queue, base+queue,
                           any(n > k.safe_max_level for k, n in concurrency.items()), cap)
