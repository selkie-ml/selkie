"""Immutable, JSON-safe hardware measurements. Rates use bytes/ns and TOP/s."""
from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json
from math import ceil, isclose, isfinite, log2, prod
import os
from pathlib import Path
import re
from statistics import median
import tempfile
from types import MappingProxyType
from typing import Any, Literal

from .learn_math import check_digest, check_version, digest_json
from .hw_knowledge import graph_runtime_supported, parse_runtime_version
from .hw_knowledge import (CalibrationPoint, ChainLaw, EngineBinding, EngineLink, EngineSpec,
                           FabricSpec, GatherLaw, HardwareKnowledge, HardwareProfile,
                           M5U_REALIZED_BW_GBS, PlatformKnowledge, PoolLaw, RateEntry,
                           REFERENCE_HW_NAMES, _T4_CACHE_SWEEP,
                           _cache_level, _legacy_matrix_atoms, _mma_rate_key, _vmem_levels,
                           hw_from_legacy_profile, hw_from_nvidia_table, reference_hw_knowledge)
from .schedule import (NVIDIA_ARCHES, SM103_SKU_ALIASES, _nvidia_table, _sm103_sku,
                       is_schedule_arch, load_nvidia_table, load_v4, schedule_arch)


def _positive_int(*values):
    if any(type(v) is not int or v <= 0 for v in values):
        raise ValueError("expected positive integer dimensions")


def _numbers(*values, lower=None, upper=None):
    for v in values:
        if (type(v) not in (int, float) or not isfinite(v)
                or lower is not None and v < lower or upper is not None and v > upper):
            raise ValueError("invalid numeric measurement")


def _rates(*values):
    _numbers(*values)
    if min(values) <= 0:
        raise ValueError("rates and durations must be positive")


def directional_memory_us(read_bytes, write_bytes, read_gbs, write_gbs, turnaround=None, *, efficiency=1.):
    """Directional service time plus one mixed-traffic turnaround charge."""
    service = (read_bytes / read_gbs + write_bytes / write_gbs) / (1000 * efficiency)
    if turnaround is not None and read_bytes > 0 and write_bytes > 0:
        service += min(read_bytes, write_bytes) / 1e9 * turnaround
    return service


def flat_drain_us(issue_us: float, raw_us: float) -> float:
    """Expose a positive drain duration while the hardware retains the RAW contrast."""
    _numbers(issue_us, raw_us)
    _rates(issue_us, issue_us + raw_us)
    return raw_us if raw_us > 0 else issue_us + raw_us


def detect_cache_knee(sweep, intervals=None) -> int | None:
    """Last hot footprint with two or more slower, separated cold samples.

    Search from the cold end. An earlier, steeper L2 transition can coexist
    with a second, smaller step out of the shared last-level cache.
    """
    samples = tuple(sweep)
    bands = tuple(intervals) if intervals is not None else tuple((v, v) for _, v in samples)
    previous = 0
    for (size, rate), (lo, hi) in zip(samples, bands, strict=True):
        _positive_int(size)
        _rates(rate, lo, hi)
        if size <= previous or not lo <= rate <= hi:
            raise ValueError("invalid bandwidth sweep")
        previous = size
    for i in range(len(samples)-3, -1, -1):
        size, hot = samples[i]
        if (hot >= 1.25*samples[-1][1]
                and max(rate for _, rate in samples[i+1:]) <= .90*hot
                and max(hi for _, hi in bands[i+1:]) < bands[i][0]):
            return size
    return None


def cache_plateau_gbs(sweep, knee: int | None) -> float | None:
    """Median of the tier ending at the knee, excluding faster inner caches."""
    if knee is None:
        return None
    tier = [(size, rate) for size, rate in sweep if size <= knee]
    if not tier or tier[-1][0] != knee:
        raise ValueError("cache knee must be a measured footprint")
    # Starting from the outside, stop at the first sustained tier boundary.
    # The same 1.25x separation rejects small dips within the hot plateau.
    rates = [tier[-1][1]]
    for _, rate in reversed(tier[:-1]):
        if rate >= 1.25*max(rates):
            break
        rates.append(rate)
    return median(rates)


def _strings(*values):
    if any(type(v) is not str or not v.strip() for v in values):
        raise ValueError("expected nonempty names")


def _pairs(items):
    if type(items) is not tuple or any(type(x) is not tuple or len(x) != 2 for x in items):
        raise ValueError("expected a tuple of pairs")
    if len(dict(items)) != len(items):
        raise ValueError("duplicate measurement key")
    return items


def _tuples(value):
    return tuple(map(_tuples, value)) if isinstance(value, list) else value


class _Record:
    __slots__ = ()

    def to_dict(self):
        return json.loads(json.dumps(asdict(self), sort_keys=True, allow_nan=False))

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.keys() != {f.name for f in fields(cls)}:
            raise ValueError(f"incorrect {cls.__name__} fields")
        args = {k: _tuples(v) for k, v in data.items()}
        if "key" in args:
            args["key"] = DeviceKey.from_dict(args["key"])
        if "joins" in args:
            args["joins"] = tuple(JoinDelta.from_dict(j) for j in args["joins"])
        return cls(**args)


@dataclass(frozen=True, slots=True)
class DeviceKey(_Record):
    backend: str
    device_uuid: str
    sku: str
    arch: str
    cores: int
    dies: int
    partition: str
    os_build: str
    driver: str
    runtime: str
    sdk: str
    compiler: str
    flags: tuple[str, ...]
    abi: int
    probe_rev: int

    def __post_init__(self):
        _positive_int(self.cores, self.dies, self.abi, self.probe_rev)
        if type(self.flags) is not tuple:
            raise ValueError("compiler flags must be a tuple")
        _strings(self.backend, self.device_uuid, self.sku, self.arch, self.partition,
                 self.os_build, self.driver, self.runtime, self.sdk, self.compiler, *self.flags)

    def fingerprint_sha256(self):
        data = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return sha256(data.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ProbeMeasurement(_Record):
    kind: str
    shape: tuple[int, ...]
    variant: str
    blocks: int
    dispatches: int
    passes: int
    read_bytes: int
    write_bytes: int
    ops: int
    gpu_ns: tuple[int, ...]
    wall_ns: tuple[int, ...]
    checksum: int
    valid: bool
    synthetic: bool

    def __post_init__(self):
        _strings(self.kind, self.variant)
        if any(type(t) is not tuple for t in (self.shape, self.gpu_ns, self.wall_ns)):
            raise ValueError("expected immutable measurement vectors")
        _positive_int(self.blocks, self.dispatches, self.passes, *self.shape,
                      *self.gpu_ns, *self.wall_ns)
        if len(self.gpu_ns) != self.blocks or len(self.wall_ns) != self.blocks:
            raise ValueError("missing timing blocks")
        if any(type(v) is not int or v < 0 for v in (self.read_bytes, self.write_bytes, self.ops)):
            raise ValueError("expected nonnegative work counts")
        if type(self.checksum) is not int or type(self.valid) is not bool or type(self.synthetic) is not bool:
            raise ValueError("invalid checksum or provenance")


@dataclass(frozen=True, slots=True)
class JoinDelta(_Record):
    family: str
    fanin: int
    domains: int
    partial_bytes: int
    reducers: int
    bypass_us: float
    election_us: float
    collapse_us: float
    removed_us: float
    delta_us: float

    def __post_init__(self):
        _strings(self.family)
        _positive_int(self.fanin, self.domains, self.partial_bytes, self.reducers)
        _numbers(self.bypass_us, self.election_us, self.collapse_us, self.delta_us)
        _rates(self.removed_us)
        if not isclose(self.bypass_us + self.election_us + self.collapse_us - self.removed_us,
                       self.delta_us, abs_tol=1e-8):
            raise ValueError("inconsistent paired LTW contrast")


@dataclass(frozen=True, slots=True)
class TpuCapabilities(_Record):
    """Per-core resources and optional directional interconnect rates."""
    vmem_bytes: int
    mosaic_limit_bytes: int
    mxu_dim: int
    mxus_per_core: int
    vmem_gbs: float
    dma_overlap_eff: float
    host_ram_bytes: int
    ltw_enabled: bool = False
    ici_bw_gbs: float | None = None
    ici_latency_us: float | None = None
    h2d_gbs: float | None = None
    d2h_gbs: float | None = None
    h2d_latency_us: float | None = None
    d2h_latency_us: float | None = None
    chips: int = 1
    mesh: tuple[int, ...] = (1,)
    vpu_tops: tuple[tuple[str, float], ...] = ()
    small_m_rates: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if type(self.mesh) is not tuple or not self.mesh:
            raise ValueError("expected immutable TPU mesh")
        _positive_int(self.vmem_bytes, self.mosaic_limit_bytes, self.mxu_dim,
                      self.mxus_per_core, self.host_ram_bytes, self.chips, *self.mesh)
        if (self.mxu_dim not in (128, 256) or self.ltw_enabled is not False
                or self.mosaic_limit_bytes > min(self.vmem_bytes, 48 << 20)
                or prod(self.mesh) != self.chips):
            raise ValueError("invalid TPU geometry, launch limit or LTW")
        _numbers(self.dma_overlap_eff, lower=0., upper=1.)
        _rates(self.vmem_gbs)
        for rate in (self.ici_bw_gbs, self.h2d_gbs, self.d2h_gbs):
            if rate is not None:
                _rates(rate)
        for latency in (self.ici_latency_us, self.h2d_latency_us, self.d2h_latency_us):
            if latency is not None:
                _numbers(latency, lower=0.)
        for items in (self.vpu_tops, self.small_m_rates):
            for name, rate in _pairs(items):
                _strings(name)
                _rates(rate)


@lru_cache(maxsize=128)
def _legacy_knowledge(profile):
    """Reuse the immutable lift across simulations of the same measured profile."""
    return hw_from_legacy_profile(profile)


@dataclass(frozen=True, slots=True)
class TargetProfile(_Record):
    key: DeviceKey
    warp_size: int
    max_threads: int
    shared_bytes: int
    max_vgprs: int
    max_bindings: int
    ram_bytes: int
    has_pdl: bool
    dram_read_gbs: float
    dram_write_gbs: float
    dram_rw_gbs: float
    cache_bytes: int | None
    cache_gbs: float | None
    cache_sweep: tuple[tuple[int, float], ...]
    alu_f32_tops: float
    matrix_tops: tuple[tuple[str, float], ...]
    bw_coh_1tg_gbs: float
    issue_us: float
    serial_drain_us: float
    scope_us: float
    enc_switch_us: float | None
    graph_us: float
    event_us: float
    residency: tuple[tuple[str, int], ...]
    joins: tuple[JoinDelta, ...]
    measurement_basis: Literal["probed_realized"] = "probed_realized"
    tpu: TpuCapabilities | None = None
    hw: HardwareKnowledge | None = None
    schedule_arch: str | None = None
    has_graph: bool | None = None
    projection_fixture: str | None = None
    direct_launch_us: float | None = field(default=None, kw_only=True)
    rw_turnaround_us_per_gb: float | None = field(default=None, kw_only=True)
    direct_serial_drain_us: float | None = field(default=None, kw_only=True)
    graphed_serial_drain_us: float | None = field(default=None, kw_only=True)

    @property
    def graphed_issue_us(self) -> float:
        return self.issue_us

    @property
    def knowledge(self) -> HardwareKnowledge:
        hw = self.hw if self.hw is not None else _legacy_knowledge(self)
        if self.direct_launch_us is not None and hw.sync.eager_dispatch_us != self.direct_launch_us:
            return replace(hw, sync=replace(hw.sync, eager_dispatch_us=self.direct_launch_us))
        return hw

    @property
    def resolved_schedule_arch(self) -> str:
        """Expose the schedule family to portable consumers without a layer dependency."""
        return schedule_arch(self)

    @property
    def ltw_enabled(self) -> bool:
        return self.tpu is None

    def to_dict(self):
        data = super(TargetProfile, self).to_dict()
        if self.direct_launch_us is None:
            del data["direct_launch_us"]
        if self.rw_turnaround_us_per_gb is None:
            del data["rw_turnaround_us_per_gb"]
        if self.direct_serial_drain_us is None:
            del data["direct_serial_drain_us"]
        if self.graphed_serial_drain_us is None:
            del data["graphed_serial_drain_us"]
        if self.tpu is None:
            del data["tpu"]
        if self.hw is None:
            del data["hw"]
        return data

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("incorrect TargetProfile fields")
        caps = TpuCapabilities.from_dict(data["tpu"]) if "tpu" in data else None
        hw = HardwareKnowledge.from_dict(data["hw"]) if "hw" in data else None
        defaults = dict(schedule_arch=None, has_graph=None, projection_fixture=None, direct_launch_us=None,
                        rw_turnaround_us_per_gb=None, direct_serial_drain_us=None, graphed_serial_drain_us=None)
        profile = super(TargetProfile, cls).from_dict({**defaults, **data, "tpu": caps, "hw": hw})
        # Only the containing profile has enough geometry to migrate legacy
        # memory records. An explicitly serialized false always takes priority.
        if (hw is not None and "unified_host_memory" not in data["hw"]["memory"]
                and caps is None and profile.max_bindings <= 32 and profile.warp_size == 32
                and not profile.has_pdl and hw.memory.host_level() is None):
            profile = replace(profile, hw=replace(hw, memory=replace(hw.memory, unified_host_memory=True)))
        # Old serialized projections predate the explicit provenance marker.
        if "projection_fixture" not in data and profile.key.backend == "synthetic":
            fixture = HARDWARE_PROFILES.get(profile.key.sku)
            if fixture and profile.key.device_uuid == fixture.projection_fixture:
                profile = replace(profile, projection_fixture=fixture.projection_fixture)
        if "schedule_arch" not in data and profile.schedule_arch is None:
            arch = schedule_arch(profile)
            if is_schedule_arch(arch):
                profile = replace(profile, schedule_arch=arch)
        return profile

    def __post_init__(self):
        if type(self.key) is not DeviceKey or self.measurement_basis != "probed_realized":
            raise ValueError("expected a realized device profile")
        # Capture the schedule family once so renaming a device preserves its capabilities.
        arch = self.schedule_arch if self.schedule_arch is not None else self.key.arch
        if is_schedule_arch(arch):
            object.__setattr__(self, "schedule_arch", arch)
        elif self.schedule_arch is not None:
            raise ValueError("invalid schedule architecture")
        if self.tpu is not None:
            if (type(self.tpu) is not TpuCapabilities or self.key.cores not in (1, 2)
                    or self.has_pdl is not False or self.cache_bytes is not None
                    or self.cache_gbs is not None or self.cache_sweep != () or self.joins != ()):
                raise ValueError("incompatible TPU profile")
        if self.hw is not None and type(self.hw) is not HardwareKnowledge:
            raise ValueError("expected immutable hardware knowledge")
        if self.projection_fixture is not None:
            _strings(self.projection_fixture)
        if self.has_graph is not None and (type(self.has_graph) is not bool
                or self.hw is not None and self.has_graph != self.hw.sync.has_graph):
            raise ValueError("invalid or inconsistent graph capability")
        if type(self.has_pdl) is not bool:
            raise ValueError("unsupported PDL capability")
        if self.hw is not None:
            limits = self.hw.execution
            sp = self.hw.memory.scratchpad()
            cache = self.hw.memory.outer_cache()
            checks = [
                ("cores", self.key.cores, limits.cores),
                ("dies", self.key.dies, limits.dies),
                ("warp_size", self.warp_size, limits.warp_size),
                ("max_threads", self.max_threads, limits.max_threads_per_group),
                ("max_vgprs", self.max_vgprs, limits.max_regs_per_thread),
                ("max_bindings", self.max_bindings, limits.max_bindings),
                ("ram_bytes", self.ram_bytes, self.hw.memory.main_level().full_hit_bytes),
                ("cache_bytes", self.cache_bytes, cache.full_hit_bytes if cache is not None else None),
                ("has_pdl", self.has_pdl, self.hw.sync.has_pdl),
            ]
            if sp is not None:
                checks.append(("shared_bytes", self.shared_bytes, sp.alloc_cap_bytes or sp.full_hit_bytes))
            for name, flat, nested in checks:
                if flat != nested:
                    raise ValueError(f"inconsistent hardware limit {name}")
        elif self.has_pdl and self.schedule_arch not in ("sm90", "sm100", "sm103"):
            raise ValueError("unsupported PDL capability")
        _positive_int(self.warp_size, self.max_threads, self.shared_bytes, self.max_vgprs,
                      self.max_bindings, self.ram_bytes)
        _rates(self.dram_read_gbs, self.dram_write_gbs, self.dram_rw_gbs, self.alu_f32_tops,
               self.bw_coh_1tg_gbs, self.issue_us, self.serial_drain_us)
        _numbers(self.scope_us, self.graph_us, self.event_us, lower=0)
        if self.direct_launch_us is not None:
            _rates(self.direct_launch_us)
        if self.rw_turnaround_us_per_gb is not None:
            _numbers(self.rw_turnaround_us_per_gb, lower=0.)
        if self.direct_serial_drain_us is not None:
            _rates(self.direct_serial_drain_us)
        if self.graphed_serial_drain_us is not None:
            _rates(self.graphed_serial_drain_us)
        if self.enc_switch_us is not None:
            _numbers(self.enc_switch_us, lower=0)
        if self.cache_bytes is not None:
            _positive_int(self.cache_bytes)
            _rates(self.cache_gbs)
        elif self.cache_gbs is not None:
            _rates(self.cache_gbs)
        last = 0
        for size, rate in _pairs(self.cache_sweep):
            _positive_int(size)
            _rates(rate)
            if size <= last:
                raise ValueError("footprints must increase")
            last = size
        for name, rate in _pairs(self.matrix_tops):
            _strings(name)
            _rates(rate)
            if self.tpu is not None and (("_issued_" in name) == ("_useful_" in name)):
                raise ValueError("TPU matrix rates require an unambiguous work basis")
        for name, count in _pairs(self.residency):
            _strings(name)
            _positive_int(count)
        if type(self.joins) is not tuple or any(type(j) is not JoinDelta for j in self.joins):
            raise ValueError("expected immutable join measurements")

    def matrix_rate_exact(self, key: str) -> float:
        _strings(key)
        return dict(self.matrix_tops)[key]

    def matrix_rate(self, key_prefix: str) -> float:
        if self.tpu is not None:
            return self.matrix_rate_exact(key_prefix)
        _strings(key_prefix)
        for tag, rate in self.matrix_tops:
            if tag.startswith(key_prefix):
                return rate
        raise KeyError(key_prefix)

    def _join_model(self, f, d, b):
        # Chip-wide bypass traffic, then one serial fold per winner wave.
        # 14 ns/step is a prior for an ordered dependent load and reduction.
        chip = self.cache_gbs or self.dram_rw_gbs
        waves = ceil(d / self.key.cores)
        return (.07 * log2(f) + f*d*b / (1000 * chip)
                + waves*f * (b / (1000 * self.bw_coh_1tg_gbs) + .014)
                - self.issue_us - self.serial_drain_us)

    def ltw_delta_us(self, fanin: int, domains: int, partial_bytes: int) -> float:
        """Interpolate measured contrasts while keeping bytes and elections distinct.

        A slow striped reduction at 4 KiB per producer can save more than one
        launch. Its payload-dependent saving cannot apply unchanged to a tiny
        router record. Election cost depends on contention, even for small records.
        """
        _positive_int(fanin, domains, partial_bytes)
        if not self.ltw_enabled:
            raise ValueError("LTW is unavailable on TPU")
        base = self._join_model(fanin, domains, partial_bytes)
        total = correction = elections = election_weight = 0.
        for j in self.joins:
            if (j.fanin, j.domains, j.partial_bytes) == (fanin, domains, partial_bytes):
                return j.delta_us
            geometry = log2(fanin/j.fanin)**2 + log2(domains/j.domains)**2
            distance = geometry + log2(partial_bytes/j.partial_bytes)**2
            election = j.election_us - .07*log2(j.fanin)
            # Election takes one atomic per arrival for every payload size.
            w = 1 / max(1., geometry**2)
            elections += w * election
            election_weight += w
            # Keep the eliminated edge measured in this block separate from
            # the profile's chain slope when extrapolating to a new grid.
            model = self._join_model(j.fanin, j.domains, j.partial_bytes)
            body = j.delta_us + j.removed_us - (model + self.issue_us + self.serial_drain_us)
            weight = 1 / distance**2
            correction += weight * (body - election) * min(1., partial_bytes/j.partial_bytes)
            total += weight
        # Decay toward the analytical model outside measured support.
        return base + elections/max(1., election_weight) + correction/max(1., total)


def _profile_memory(profile, changes):
    memory = profile.hw.memory
    main, cache, scratch = memory.main_level(), memory.outer_cache(), memory.scratchpad()
    levels = list(memory.levels)

    def resize(level, size):
        # A distinct tail is a separate measurement, bounded below by the new knee.
        tail = level.partial_hit_tail_bytes
        return dict(full_hit_bytes=size, partial_hit_tail_bytes=(
            size if tail == level.full_hit_bytes else max(size, tail)))

    dram = {k.removeprefix("dram_"): changes[k] for k in
            ("dram_read_gbs", "dram_write_gbs", "dram_rw_gbs") if k in changes}
    if "ram_bytes" in changes:
        dram.update(resize(main, changes["ram_bytes"]))
    if dram:
        levels[levels.index(main)] = replace(main, **dram)
    if "cache_bytes" in changes or "cache_gbs" in changes:
        size = changes.get("cache_bytes", profile.cache_bytes)
        rate = changes.get("cache_gbs", profile.cache_gbs)
        if cache is None and size is not None:
            levels.append(_cache_level(size, rate))
        elif cache is not None and size is None:
            levels.remove(cache)
        elif cache is not None:
            updates = resize(cache, size)
            if "cache_gbs" in changes:
                updates.update(read_gbs=rate, write_gbs=rate, rw_gbs=rate)
            levels[levels.index(cache)] = replace(cache, **updates)

    caps = changes.get("tpu")
    if caps is not None:
        vmem, *hosts = _vmem_levels(caps.vmem_bytes, caps.mosaic_limit_bytes, caps.vmem_gbs,
                                    caps.dma_overlap_eff, caps.host_ram_bytes, caps.h2d_gbs,
                                    caps.d2h_gbs, caps.h2d_latency_us or 0.)
        for old, new in ((scratch, vmem), (memory.host_level(), hosts[0] if hosts else None)):
            if old is None and new is not None:
                levels.append(new)
            elif old is not None and new is None:
                levels.remove(old)
            elif old is not None:
                levels[levels.index(old)] = replace(
                    old, full_hit_bytes=new.full_hit_bytes, partial_hit_tail_bytes=new.partial_hit_tail_bytes,
                    alloc_cap_bytes=new.alloc_cap_bytes, read_gbs=new.read_gbs, write_gbs=new.write_gbs,
                    rw_gbs=new.rw_gbs, dma_overlap_eff=new.dma_overlap_eff, latency_us=new.latency_us)
    elif "shared_bytes" in changes and scratch is not None:
        size = changes["shared_bytes"]
        # A per-group allocation cap can be smaller than physical storage.
        physical = max(size, scratch.full_hit_bytes)
        levels[levels.index(scratch)] = replace(scratch, alloc_cap_bytes=size,
                                                **resize(scratch, physical))
    return replace(memory, levels=tuple(levels),
                   coherent_1tg_gbs=changes.get("bw_coh_1tg_gbs", memory.coherent_1tg_gbs))


def _issued_key(tag, old_dim, dim):
    old = f"_issued_{old_dim}x{old_dim}x{old_dim}"
    if tag.endswith(old):
        return tag.removesuffix(old) + f"_issued_{dim}x{dim}x{dim}"
    return tag


def _normalize_tpu_changes(profile, changes):
    caps = changes.get("tpu", profile.tpu)
    if caps is None:
        return
    if "tpu" in changes:
        if changes.setdefault("shared_bytes", caps.mosaic_limit_bytes) != caps.mosaic_limit_bytes:
            raise ValueError("inconsistent TPU shared_bytes and mosaic_limit_bytes")
    elif "shared_bytes" in changes:
        changes["tpu"] = replace(caps, mosaic_limit_bytes=changes["shared_bytes"])
    if profile.tpu is not None and profile.tpu.mxu_dim != caps.mxu_dim:
        def rekey(rows):
            return tuple((_issued_key(k, profile.tpu.mxu_dim, caps.mxu_dim), v) for k, v in rows)

        changes["matrix_tops"] = rekey(changes.get("matrix_tops", profile.matrix_tops))
        changes["tpu"] = replace(caps, small_m_rates=rekey(caps.small_m_rates))


def _profile_atoms(profile, changes):
    caps = changes.get("tpu", profile.tpu)
    old = dict(profile.matrix_tops)
    if caps is not None and profile.tpu is not None and caps.mxu_dim != profile.tpu.mxu_dim:
        old = {_issued_key(k, profile.tpu.mxu_dim, caps.mxu_dim): v for k, v in old.items()}
    matrix = dict(changes.get("matrix_tops", ()))
    rates = {key: rate for key, rate in matrix.items() if old.get(key) != rate}
    for atom in profile.hw.atoms:
        # Legacy matrix rows store sustained rates. Resident, burst and reload
        # probes can be independent and must survive changes to a single row.
        updates = {}
        if atom.tag == "fp32" and "alu_f32_tops" in changes:
            updates["resident_tops"] = changes["alu_f32_tops"]
        if atom.tag in rates:
            updates["sustained_tops"] = rates[atom.tag]
        mma_key = _mma_rate_key(atom.tag, atom.atom_m, atom.atom_n, atom.atom_k)
        if mma_key in rates:
            updates["sustained_tops"] = rates[mma_key]
        for suffix, field in (("_sustained", "sustained_tops"), ("_resident", "burst_tops"),
                              ("_reload", "reload_tops")):
            key = atom.tag + suffix
            if key not in old and key not in rates and atom.a_dtype + "_sustained" in matrix:
                key = atom.a_dtype + suffix
            if key in rates:
                updates[field] = rates[key]
        if caps is not None and atom.operand_spaces == ("scratchpad",):
            d = caps.mxu_dim
            tile = f"{atom.a_dtype}_issued_{d}x{d}x{d}"
            large = f"{atom.a_dtype}_issued_4096x4096x4096"
            if tile in rates:
                updates["resident_tops"] = rates[tile]
            if large in rates or (large not in old and tile in rates):
                updates["sustained_tops"] = rates.get(large, rates.get(tile))
            if d != atom.atom_k:
                updates.update(tag=_issued_key(atom.tag, atom.atom_k, d), atom_m=d, atom_n=d, atom_k=d)
        yield replace(atom, **updates) if updates else atom
    new = matrix.keys() - old.keys() - {a.tag for a in profile.hw.atoms}
    if new:
        known_dtypes = {a.a_dtype for a in profile.hw.atoms}
        for atom in _legacy_matrix_atoms(matrix, caps):
            if atom.tag not in new or atom.tag.endswith(("_resident", "_sustained")):
                continue
            if caps is None or atom.a_dtype not in known_dtypes:
                yield atom


def replace_profile_consistent(profile: TargetProfile, *, direct_launch_us: float | None = None,
                               update_eager_dispatch: bool | None = None,
                               drain_kind: str | None = None, drain_mode: str | None = None,
                               **changes) -> TargetProfile:
    """Apply flat edits and their hardware counterparts in one validated replacement."""
    if drain_kind not in (None, "incremental", "total_step"):
        raise ValueError("unknown drain kind")
    if direct_launch_us is not None:
        changes["direct_launch_us"] = direct_launch_us
    if profile.hw is None and (direct_launch_us is not None or update_eager_dispatch is False):
        profile = replace(profile, hw=profile.knowledge)
    if drain_kind and profile.hw and profile.hw.sync.serial_drain_us <= 0:
        # The nested value is a signed RAW contrast. Neither an absolute
        # duration nor a contrast from another dispatch scope can replace it.
        changes.pop("serial_drain_us", None)
    elif drain_kind == "total_step" and "serial_drain_us" in changes:
        _rates(changes["serial_drain_us"])
        issue = changes.get("issue_us", profile.issue_us)
        if drain_mode == "direct":
            issue = direct_launch_us or profile.knowledge.sync.eager_dispatch_us
        if changes["serial_drain_us"] > issue:
            changes["serial_drain_us"] -= issue
        else:
            changes.pop("serial_drain_us")
    if (update_eager_dispatch is False and "issue_us" in changes and
            changes["issue_us"] + profile.knowledge.sync.serial_drain_us <= 0):
        changes.pop("issue_us")
    _normalize_tpu_changes(profile, changes)
    hw = changes.get("hw", profile.hw)
    caps = changes.get("tpu", profile.tpu)
    if hw is not None and caps is not None and ("tpu" in changes or "hw" in changes):
        hw = replace(hw, mesh=caps.mesh, ici_bw_gbs=caps.ici_bw_gbs,
                     ici_latency_us=caps.ici_latency_us)
        if "hw" in changes:
            changes["hw"] = hw
    if hw is None or "hw" in changes:
        return replace(profile, **changes)

    limits = {nested: changes[flat] for flat, nested in (
        ("warp_size", "warp_size"), ("max_threads", "max_threads_per_group"),
        ("max_vgprs", "max_regs_per_thread"), ("max_bindings", "max_bindings")) if flat in changes}
    if "key" in changes:
        limits.update(cores=changes["key"].cores, dies=changes["key"].dies)
    if changes.keys() & {"alu_f32_tops", "matrix_tops", "tpu"}:
        hw = replace(hw, atoms=tuple(_profile_atoms(profile, changes)))
    resized = caps is not None and profile.tpu is not None and caps.mxu_dim != profile.tpu.mxu_dim
    if "matrix_tops" in changes or resized:
        # Preserve staging efficiency relative to each changed weight dtype.
        ratios = {a.b_dtype: a.sustained_tops / old.sustained_tops
                  for old, a in zip(profile.hw.atoms, hw.atoms)
                  if a.sustained_tops != old.sustained_tops}
        limits["staging_laws"] = tuple(
            replace(law, best_k_step=(caps.mxu_dim if resized and law.mode == "vmem_dma_double_buf"
                                      else law.best_k_step),
                    realized_tops=law.realized_tops * ratios.get(law.dtype_key, 1.))
            for law in hw.execution.staging_laws)
    if limits:
        hw = replace(hw, execution=replace(hw.execution, **limits))
    if changes.keys() & {"ram_bytes", "cache_bytes", "cache_gbs", "shared_bytes", "dram_read_gbs",
                         "dram_write_gbs", "dram_rw_gbs", "bw_coh_1tg_gbs", "tpu"}:
        hw = replace(hw, memory=_profile_memory(profile, changes))

    sync = {k: changes[k] for k in ("issue_us", "scope_us", "event_us", "has_pdl", "has_graph")
            if k in changes}
    if "issue_us" in changes and update_eager_dispatch is False:
        sync["graph_node_us"] = changes["issue_us"]
    if "serial_drain_us" in changes and drain_kind:
        # v2 measurements are absolute centers, converted above to incremental cost.
        sync["serial_drain_us"] = changes["serial_drain_us"]
    elif "serial_drain_us" in changes and changes["serial_drain_us"] != profile.serial_drain_us:
        # A positive flat duration can represent a signed RAW contrast. The
        # measured offset survives edits, including profiles from older probes.
        _rates(changes["serial_drain_us"])
        delta = changes["serial_drain_us"] - profile.serial_drain_us
        sync["serial_drain_us"] = hw.sync.serial_drain_us + delta
    if direct_launch_us is not None:
        sync["eager_dispatch_us"] = direct_launch_us
    elif "issue_us" in changes and (update_eager_dispatch is True or (
            update_eager_dispatch is None and profile.direct_launch_us is None
            and hw.sync.eager_dispatch_us == hw.sync.issue_us)):
        sync["eager_dispatch_us"] = changes["issue_us"]
    if "enc_switch_us" in changes:
        sync["enc_switch_us"] = changes["enc_switch_us"] or 0.
    if "graph_us" in changes:
        sync["graph_launch_us"] = changes["graph_us"]
    if sync:
        hw = replace(hw, sync=replace(hw.sync, **sync))
    return replace(profile, hw=hw, **changes)


Pairs = tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class CalibrationCoeffs(_Record):
    key: DeviceKey
    training_digest: str = "unit"
    family_beta: Pairs = ()
    overlap_rho: Pairs = ()
    host_us: Pairs = ()
    cache_fraction: float = .50

    def __post_init__(self):
        if type(self.key) is not DeviceKey:
            raise ValueError("expected a device key")
        _strings(self.training_digest)
        _numbers(self.cache_fraction, lower=.25, upper=.85)
        for items, lo, hi in ((self.family_beta, .50, 1.35), (self.overlap_rho, 0., 1.),
                              (self.host_us, 0., None)):
            for name, value in _pairs(items):
                _strings(name)
                _numbers(value, lower=lo, upper=hi)

    def beta(self, family):
        return dict(self.family_beta).get(family, 1.)


@dataclass(frozen=True, slots=True)
class PhysicsGapAlert(_Record):
    observation: str
    actual_ms: float
    pred_ms: float
    rel_err: float
    abs_err_us: float
    dominant_term: str
    breakdown: Pairs
    suspected_gap: str

    def __post_init__(self):
        _strings(self.observation, self.dominant_term, self.suspected_gap)
        _rates(self.actual_ms, self.pred_ms)
        _numbers(self.rel_err)
        _numbers(self.abs_err_us, lower=0)
        for name, value in _pairs(self.breakdown):
            _strings(name)
            _numbers(value)


def _projection(sku, cores, dies, arch, ram_gib, mib, read, write, rw, cache, alu,
                matrix, issue, drain, switch, coherent):
    key = DeviceKey("synthetic", "projection-" + sku, sku, arch, cores, dies, "full",
                    "fixture", "fixture", "fixture", "fixture", "fixture", (), 1, 1)
    sweep = tuple((int(size * 2**20), cache if size <= mib else read)
                  for size in sorted({2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, mib}))
    sm80 = arch == "sm80"
    max_vgprs = 255 if sm80 else 128
    if arch == "apple9":
        max_vgprs = load_v4(sku).max_vgprs
    profile = TargetProfile(
        key, 32, 1024, 163840 if sm80 else 32768, max_vgprs,
        64 if sm80 else 31, int(ram_gib * 2**30), False, read, write, rw, int(mib * 2**20), cache,
        sweep, alu, tuple(zip(("s8_16x64x256", "s8_32x64x128", "bf16_32x64x128"), matrix)),
        coherent, issue, drain, 0. if sm80 else .05, switch, 1. if sm80 else 0.,
        .5 if sm80 else 0., (("light", 4), ("medium", 2), ("heavy", 1)), (),
        projection_fixture=key.device_uuid if arch == "apple10" else None)
    joins = []
    for f in (2, 4, 8, 16, 32, 64, 256, 1024):
        for d in (1, 16, cores):
            b = 4096
            bypass = round(f*d*b / (1000*cache), 3)
            election = round(.07 * log2(f), 3)
            collapse = round(f * (b / (1000*coherent) + .014), 3)
            joins.append(JoinDelta("striped", f, d, b, min(4*cores, ceil(f/16)*d),
                                   bypass, election, collapse, issue+drain,
                                   bypass + election + collapse - issue - drain))
    return replace(profile, joins=tuple(joins))


NVIDIA_SKU_ALIASES = MappingProxyType({
    "l4_sm89": "l4_24gb_sm89",
    "l40s_sm89": "l40s_48gb_sm89",
    "rtx4090_sm89": "rtx4090_24gb_sm89",
    "h100_sm90": "h100_80gb_sm90",
    "b200_sm100": "b200_180gb_sm100",
    "b300_sm100": "b300_288gb_sm100",
    **SM103_SKU_ALIASES,
})


CUDA_CONDITIONAL_MINIMUM = {"sm89": (12, 4), "sm90": (12, 4), "sm100": (12, 8), "sm103": (12, 9)}


def normalize_cuda_version(version):
    if type(version) is str and not re.fullmatch(r"(?:CUDA-)?[0-9]+(?:\.[0-9]+)*", version):
        return None
    return parse_runtime_version(version)


def cuda_conditional_arch(arch):
    return arch.replace("sm_", "sm").removesuffix("a") if isinstance(arch, str) else ""


def cuda_conditional_graph_supported(profile, *, driver_cuda_version=None, arch=None) -> bool:
    """Static eligibility. A toolkit-only check still requires a known version."""
    arch = cuda_conditional_arch(arch if arch is not None else getattr(profile, "schedule_arch", None))
    if arch not in CUDA_CONDITIONAL_MINIMUM:
        return False
    if profile is None:
        version = normalize_cuda_version(driver_cuda_version)
        return version is not None and version >= CUDA_CONDITIONAL_MINIMUM[arch]
    if (not isinstance(profile, TargetProfile) or profile.key.backend not in ("cuda_cute", "synthetic")
            or profile.key.arch != profile.schedule_arch or profile.has_graph is False
            or profile.schedule_arch != arch):
        return False
    version = profile.key.driver if driver_cuda_version is None else driver_cuda_version
    return normalize_cuda_version(version) is not None and graph_runtime_supported(profile.knowledge, version, arch=arch)


cuda_conditional_graph_capability = cuda_conditional_graph_supported


def representation_capability_digest(profile, *, translation=None,
                                     driver_cuda_version=None) -> str:
    if translation is not None:
        from .representation_contracts import validate_translation_hierarchy
        validate_translation_hierarchy(translation)
    return digest_json(("representation.capabilities.v1", profile.to_dict(), normalize_cuda_version(driver_cuda_version),
                        cuda_conditional_graph_supported(profile, driver_cuda_version=driver_cuda_version),
                        translation.canonical_digest() if translation else None))


def cuda_resource_arch(profile) -> str | None:
    """Admit extended limits only for matching CUDA devices or catalog projections."""
    if (type(profile) is not TargetProfile or type(profile.key) is not DeviceKey
            or profile.tpu is not None or profile.warp_size != 32 or profile.max_bindings <= 32):
        return None
    key = profile.key
    if (key.arch not in ("sm100", "sm103") or key.arch != profile.schedule_arch
            or key.backend not in ("cuda_cute", "synthetic")):
        return None
    sku = NVIDIA_SKU_ALIASES.get(key.sku, key.sku)
    if key.backend == "synthetic":
        row = _nvidia_table(key.arch)["profiles"].get(sku)
        if not row or (key.cores, key.partition) != (row["cores"], row.get("partition", "full")):
            return None
    elif key.arch == "sm103":
        try:
            _sm103_sku(sku, key.cores, key.partition)
        except ValueError:
            return None
    return key.arch


def load_nvidia_sku(sku: str) -> tuple[str, dict]:
    sku = NVIDIA_SKU_ALIASES.get(sku, sku)
    for arch in NVIDIA_ARCHES:
        profiles = load_nvidia_table(arch)["profiles"]
        if sku in profiles:
            return arch, profiles[sku]
    raise ValueError(f"Unknown NVIDIA SKU {sku!r}")


def nvidia_profile_from_table(sku: str) -> TargetProfile:
    """Project a synthetic device key, cache sweep and joins from the table rates."""
    arch, row = load_nvidia_sku(sku)
    table = load_nvidia_table(arch)
    profile = _projection(
        sku, row["cores"], row.get("dies", 1), arch, row["ram_gib"], row["l2_mib"],
        row["dram_read_gbs"], row["dram_write_gbs"], row["dram_rw_gbs"], row["l2_gbs"],
        row["alu_f32_tops"], row["matrix_tops"].values(), row["issue_us"],
        row["serial_drain_us"], None, row["bw_coh_1tg_gbs"],
    )
    # Sample small hot plateaus and retain two cold samples beyond large L2s.
    sweep = profile.cache_sweep
    if row["l2_mib"] <= 4 and sweep[0][0] > 1 << 20:
        sweep = ((1 << 20, row["l2_gbs"]),) + sweep
    if sweep[-2][0] <= profile.cache_bytes:
        sweep += tuple((sweep[-1][0] * factor, profile.dram_read_gbs) for factor in (2, 4))
    return replace(
        profile, key=replace(profile.key, partition=row.get("partition", "full")),
        warp_size=table["warp_size"], max_threads=table["max_threads"],
        shared_bytes=table["shared_bytes"], max_vgprs=table["max_vgprs"],
        max_bindings=table["max_bindings"], has_pdl=table["has_pdl"],
        cache_sweep=sweep, matrix_tops=tuple(row["matrix_tops"].items()),
        scope_us=0., graph_us=row["graph_us"], event_us=row["event_us"],
        hw=hw_from_nvidia_table(table, row),
    )


# W32-S1B separates the chip ceiling and GPU port from realized DRAM streams.
# The 64-core projection shares the 80-core memory system.
M5U_CHIP_BW_GBS = 1228.8
M5U_GPU_PORT_BW_GBS = 1111.5520422825996

# W32-S1B barrier costs depend on M. Warm Metal 4 MTLSharedEvent handoff
# (755a746c v1, 1,280/1,280 exact hops) is separate from cold-queue round-trip
# and historical Metal 4 graph launch/drain measurements.
M5U_BARRIER_US_M1 = 4.06  # exec_war 4.0569, device_raw 4.0631
M5U_BARRIER_US_M4 = 6.41  # exec_war 6.3885, device_raw 6.4139
M5U_HANDOFF_US_WARM = 38.322  # warm chained Metal 4 MTLSharedEvent (755a746c v1)
M5U_HANDOFF_US_OVERLAPPED = 14.478  # warm overlapped async net (755a746c v1)
M5U_HANDOFF_US_COLD_QUEUE = 273.9  # W32-S1B cold-queue shared_event_spin median 273.8958


# Fixtures are projections of realized rates. Their synthetic keys cannot hit a live cache.
HARDWARE_PROFILES = MappingProxyType({p.key.sku: p for p in (
    _projection("m5_ultra_80c", 80, 2, "apple10", 256, 64, *M5U_REALIZED_BW_GBS, 2200.,
                26., (24., 22., 18.), .43, 6.5, .43, 35.),
    _projection("m5_ultra_64c", 64, 2, "apple10", 128, 64, *M5U_REALIZED_BW_GBS, 1850.,
                20.8, (19.2, 17.6, 14.4), .43, 6.5, .43, 35.),
    _projection("m5_max_40c", 40, 1, "apple10", 64, 32, 420., 380., 390., 1100.,
                13., (12., 11., 9.), .43, 6., .43, 35.),
    _projection("m5_pro_20c", 20, 1, "apple10", 24, 16, 210., 190., 195., 550.,
                6.5, (6., 5.5, 4.5), .43, 6., .43, 35.),
    _projection("m4_max_40c", 40, 1, "apple9", 64, 48, 380., 340., 355., 980.,
                11., (6., 5.5, 5.), .45, 6., .43, 30.),
    # Legacy fixtures retain the flat serialization contract.
    replace(nvidia_profile_from_table("a100_sm80"), hw=None),
)})
SYNTHETIC_M5U_PROFILE = HARDWARE_PROFILES["m5_ultra_80c"]


def _tpu_projection(arch, chips):
    """Synthetic per-chip rates for offline search, including small-M fixtures."""
    v6 = arch == "v6e"
    hw = reference_hw_knowledge(f"tpu_{arch}_1")
    main, scratch, host = hw.memory.main_level(), hw.memory.scratchpad(), hw.memory.host_level()
    atoms = {a.tag: a for a in hw.atoms}
    d = atoms["bf16"].atom_m
    sku = f"tpu_{arch}_{chips}"
    key = DeviceKey("synthetic", "projection-" + sku, sku, arch, 1, 1, f"{chips}-chip",
                    "fixture", "fixture", "fixture", "fixture", "XLA/Mosaic", (), 2, 2)
    matrix = tuple((kind, atoms[kind].sustained_tops) for kind in ("bf16", "s8"))
    issued = tuple((f"{kind}_issued_{d}x{d}x{d}", rate) for kind, rate in matrix)
    small = tuple((f"{kind}_useful_m{m}_n2048_k2048", rate * min(m, d) / d)
                  for kind, rate in matrix for m in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256))
    f32 = atoms["fp32"].sustained_tops
    # The legacy allocation budget stays at 16 MiB even with a larger reference ceiling.
    caps = TpuCapabilities(
        scratch.full_hit_bytes, 16 << 20, d, 2 if v6 else 4,
        scratch.read_gbs, scratch.dma_overlap_eff, host.full_hit_bytes,
        ici_bw_gbs=300. if chips > 1 else None, ici_latency_us=2. if chips > 1 else None,
        h2d_gbs=host.read_gbs, d2h_gbs=host.write_gbs, h2d_latency_us=host.latency_us, d2h_latency_us=20.,
        chips=chips, mesh=(2, 2) if chips == 4 else (chips,),
        vpu_tops=(("f32", f32), ("fp32", f32), ("unpack", f32), ("exp", f32/4)),
        small_m_rates=small)
    return TargetProfile(key, 1, 1, caps.mosaic_limit_bytes, 1, 1, main.full_hit_bytes,
                         False, main.read_gbs, main.write_gbs, main.rw_gbs, None, None, (), f32,
                         issued + small, caps.vmem_gbs, hw.sync.issue_us, hw.sync.serial_drain_us,
                         0., None, 0., 0., (("heavy", 1),), (), tpu=caps)


TPU_HARDWARE_PROFILES = MappingProxyType({p.key.sku: p for p in (
    _tpu_projection("v6e", 1), _tpu_projection("v6e", 4), _tpu_projection("v5e", 1),
)})


def build_reference_profile(name: str) -> TargetProfile:
    """Expose the reference measurements under a distinct synthetic cache key."""
    hw = reference_hw_knowledge(name)
    scratch = hw.memory.scratchpad()
    shared = scratch.alloc_cap_bytes or scratch.full_hit_bytes
    if name in TPU_HARDWARE_PROFILES:
        # Keep the issued/useful work distinction and directional link rates.
        p = TPU_HARDWARE_PROFILES[name]
        caps = replace(p.tpu, mosaic_limit_bytes=shared)
        return replace(p, key=replace(p.key, device_uuid="reference-" + name),
                       tpu=caps, shared_bytes=shared, hw=hw)

    limits, sync = hw.execution, hw.sync
    main, cache = hw.memory.main_level(), hw.memory.outer_cache()
    arch = HARDWARE_PROFILES[name].key.arch if name in HARDWARE_PROFILES else name.rsplit("_", 1)[1]
    key = DeviceKey("synthetic", "reference-" + name, name, arch, limits.cores, limits.dies,
                    "full", "fixture", "fixture", "fixture", "fixture", "fixture", (), 1, 1)
    alu = next(a.resident_tops for a in hw.atoms if a.tag == "fp32")
    drain = flat_drain_us(sync.issue_us, sync.serial_drain_us)
    return TargetProfile(
        key, limits.warp_size, limits.max_threads_per_group, shared,
        limits.max_regs_per_thread, limits.max_bindings, main.full_hit_bytes,
        sync.has_pdl, main.read_gbs, main.write_gbs, main.rw_gbs,
        cache.full_hit_bytes, cache.read_gbs,
        _T4_CACHE_SWEEP if name == "tesla_t4_sm75" else (), alu,
        tuple((a.tag, a.sustained_tops) for a in hw.atoms),
        hw.memory.coherent_1tg_gbs, sync.issue_us, drain, sync.scope_us,
        sync.enc_switch_us, sync.graph_launch_us, sync.event_us, (("heavy", 1),), (), hw=hw)


REFERENCE_TARGET_PROFILES = MappingProxyType({
    name: build_reference_profile(name) for name in REFERENCE_HW_NAMES
})


def load_hardware_profile(name: str = "apple10_cpu_ane") -> HardwareProfile:
    """Load a composite profile offline. HardwareProfile validates GPU flags and bindings."""
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("expected a hardware profile resource name")
    if name == "m5_ultra_cpu_ane":
        name = "apple10_cpu_ane"
    path = files("selkie").joinpath("tables", f"{name}.json")
    if not path.is_file():
        raise ValueError(f"unknown hardware profile {name!r}")
    return HardwareProfile.from_dict(json.loads(path.read_text("utf-8")))


_CPU_ANE_PROFILE = load_hardware_profile()
HETEROGENEOUS_PROFILES = MappingProxyType({
    "apple10_cpu_ane": _CPU_ANE_PROFILE,
    "m5_ultra_cpu_ane": _CPU_ANE_PROFILE,
})


# Physical calibration records are independent of the counter capture backends.
def _digest_json(value):
    payload = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def _record_args(cls, data):
    names = {f.name for f in fields(cls) if f.init}
    required = {f.name for f in fields(cls) if f.init and f.default is MISSING
                and f.default_factory is MISSING}
    if not isinstance(data, Mapping) or not required <= data.keys() <= names:
        raise ValueError(f"incorrect {cls.__name__} fields")
    return dict(data)


def _sequence(value):
    if not isinstance(value, (tuple, list)):
        raise ValueError("expected a sequence")
    return tuple(value)


def _named_values(value):
    items = value.items() if isinstance(value, Mapping) else _sequence(value)
    pairs = _pairs(tuple(_sequence(item) for item in items))
    _strings(*(key for key, _ in pairs))
    return tuple(sorted(pairs))


def _physical_params(value):
    pairs = _named_values(value)
    if pairs:
        _rates(*(v for _, v in pairs))
    return tuple((k, float(v)) for k, v in pairs)


def _json_tree(value, *, freeze):
    """Copy JSON evidence recursively without coercing keys or nonfinite numbers."""
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ValueError("expected string JSON keys")
        result = {key: _json_tree(item, freeze=freeze) for key, item in value.items()}
        return MappingProxyType(result) if freeze else result
    if isinstance(value, (tuple, list)):
        return (tuple if freeze else list)(_json_tree(item, freeze=freeze) for item in value)
    if value is not None and type(value) not in (str, bool):
        _numbers(value)
    return value


class SkuFingerprintMismatch(ValueError):
    """Calibration evidence belongs to a different device or driver."""


@dataclass(frozen=True, slots=True)
class SkuFingerprint(_Record):
    vendor: str
    arch: str
    norm_device_name: str
    n_cores: int
    l2_bytes: int
    driver_major: int

    def __post_init__(self):
        for value in (self.vendor, self.arch, self.norm_device_name):
            _strings(value)
            if value != " ".join(value.lower().split()):
                raise ValueError("expected lowercase, whitespace-normalized SKU fields")
        _positive_int(self.n_cores)
        if any(type(v) is not int or v < 0 for v in (self.l2_bytes, self.driver_major)):
            raise ValueError("invalid L2 size or driver major")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SkuFingerprint":
        return cls(**_record_args(cls, data))

    @property
    def device_key_sha256(self) -> str:
        return _digest_json((self.vendor, self.arch, self.norm_device_name,
                             self.n_cores, self.l2_bytes, self.driver_major))

    @property
    def sku_id(self) -> str:
        label = re.sub("[^a-z0-9]+", "_", f"{self.vendor}_{self.arch}_{self.norm_device_name}")
        return (f"{label}_{self.n_cores}c_l2-{self.l2_bytes}_d{self.driver_major}_"
                f"{self.device_key_sha256[:12]}")

    def matches(self, other: "SkuFingerprint") -> bool:
        return type(other) is SkuFingerprint and self == other

    def verify_profile(self, profile: TargetProfile) -> None:
        """Check the physical fields available even on a synthetic projection."""
        projected = SkuFingerprint.from_target_profile(profile)
        if projected.driver_major and self.driver_major != projected.driver_major:
            raise SkuFingerprintMismatch("live profile driver major mismatch")
        # Catalog architecture names and CUDA compilation targets use different spellings.
        arches = {projected.arch}
        if projected.arch in NVIDIA_ARCHES:
            device_arch = "sm_" + projected.arch[2:]
            arches.add(device_arch)
            if projected.arch in ("sm90", "sm100", "sm103"):
                arches.add(device_arch + "a")
        if (self.arch not in arches
                or (self.vendor, self.n_cores, self.l2_bytes) !=
                (projected.vendor, projected.n_cores, projected.l2_bytes)):
            raise SkuFingerprintMismatch("profile geometry or architecture mismatch")
        if self.norm_device_name != projected.norm_device_name:
            # Live devices use descriptive names. Catalog keys, when supplied,
            # also distinguish equal-geometry memory variants and TPU meshes.
            name = NVIDIA_SKU_ALIASES.get(self.norm_device_name, self.norm_device_name)
            target = NVIDIA_SKU_ALIASES.get(projected.norm_device_name, projected.norm_device_name)
            if name != target and (name in TPU_HARDWARE_PROFILES or name in HARDWARE_PROFILES
                                   or name in REFERENCE_TARGET_PROFILES or
                                   (projected.arch in NVIDIA_ARCHES and
                                    name in _nvidia_table(projected.arch)["profiles"])):
                raise SkuFingerprintMismatch("catalog SKU mismatch")

    @classmethod
    def from_target_profile(cls, profile: TargetProfile, *, driver_major: int | None = None,
                            norm_device_name: str | None = None,
                            vendor: str | None = None) -> "SkuFingerprint":
        key = profile.key
        if driver_major is None:
            # Native CUDA probes expose cuDriverGetVersion as digits or CUDA-<digits>.
            version = key.driver.removeprefix("CUDA-")
            driver_major = int(version) // 1000 if key.backend == "cuda_cute" and version.isdecimal() else 0
        if vendor is None:
            if key.arch in NVIDIA_ARCHES or key.backend == "cuda_cute":
                vendor = "nvidia"
            elif profile.tpu is not None:
                vendor = "google"
            elif key.arch in ("apple9", "apple10"):
                vendor = "apple"
            else:
                vendor = key.backend.lower()
        if norm_device_name is None:
            norm_device_name = " ".join(key.sku.lower().split())
        return cls(vendor, key.arch.lower(), norm_device_name, key.cores,
                   profile.cache_bytes or 0, driver_major)


@dataclass(frozen=True, slots=True)
class LearnKey(_Record):
    """Local learning namespace, independent of the v1 overlay SKU ABI."""
    selkie_version: str
    sku_fingerprint: str
    driver_version: str
    compiler_hash: str

    def __post_init__(self):
        check_version(self.selkie_version)
        check_version(self.driver_version)
        check_digest(self.sku_fingerprint)
        check_digest(self.compiler_hash)

    @property
    def digest(self) -> str:
        return digest_json(self.to_dict())

    @classmethod
    def from_live(cls, sku: SkuFingerprint, device: DeviceKey, *, selkie_version: str,
                  driver_version: str, toolchain_digest: str, ram_bytes: int,
                  topology_digest: str, probe_source_digest: str = "",
                  estimator_revision: str = "wave49.v1") -> "LearnKey":
        _positive_int(ram_bytes)
        check_digest(toolchain_digest)
        check_digest(topology_digest)
        if probe_source_digest != "":
            check_digest(probe_source_digest)
        check_version(estimator_revision)
        if device.backend == "synthetic" or device.cores != sku.n_cores:
            raise ValueError("live device required for learning")
        geometry = (sku.device_key_sha256, device.backend, device.dies, device.partition,
                    ram_bytes, topology_digest)
        compiler = (device.compiler, device.runtime, device.sdk, device.flags, device.abi,
                    device.probe_rev, toolchain_digest, probe_source_digest, estimator_revision)
        return cls(selkie_version, digest_json(geometry), driver_version, digest_json(compiler))


@dataclass(frozen=True, slots=True)
class CounterSample:
    """Tiered evidence. IQR/median is a fraction (0.03 = 3%), p95/median a ratio.

    Perturbation and anchor drift are in percentage points. Opaque records are
    serialized as JSON evidence without importing their backend record types.
    """
    tier: Literal["tier0_calibration", "tier1_diagnostic"]
    sku: SkuFingerprint
    kernel_class: str
    group_id: str
    candidate_id: str
    duration_us: float | None = None
    perturbation_pct: float | None = None
    anchor_drift_pct: float | None = None
    iqr_over_median: float | None = None
    p95_over_median: float | None = None
    diagnostic_only: bool = False
    static_attrs: Mapping[str, Any] = field(default_factory=dict)
    record: Any = None
    raw_us: tuple[float, ...] = ()
    parity_ok: bool | None = None
    schema: str = "selkie.counter_sample.v1"

    def __post_init__(self):
        _strings(self.schema, self.tier, self.kernel_class, self.group_id, self.candidate_id)
        if (self.schema != "selkie.counter_sample.v1" or type(self.sku) is not SkuFingerprint
                or self.tier not in ("tier0_calibration", "tier1_diagnostic")):
            raise ValueError("invalid counter sample schema, SKU or tier")
        if (type(self.diagnostic_only) is not bool
                or self.parity_ok is not None and type(self.parity_ok) is not bool):
            raise ValueError("expected boolean sample flags")
        raw = _sequence(self.raw_us)
        if raw:
            _rates(*raw)
        object.__setattr__(self, "raw_us", raw)
        if self.duration_us is not None:
            _rates(self.duration_us)
        for value in (self.perturbation_pct, self.anchor_drift_pct):
            if value is not None:
                _numbers(value)
        for value in (self.iqr_over_median, self.p95_over_median):
            if value is not None:
                _numbers(value, lower=0)
        if not isinstance(self.static_attrs, Mapping):
            raise ValueError("expected static attribute mapping")
        object.__setattr__(self, "static_attrs", _json_tree(self.static_attrs, freeze=True))
        if self.record is not None:
            data = self.record.to_dict() if hasattr(self.record, "to_dict") else self.record
            object.__setattr__(self, "record", _json_tree(data, freeze=True))

    def to_dict(self) -> dict[str, Any]:
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data["sku"] = self.sku.to_dict()
        return _json_tree(data, freeze=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CounterSample":
        args = _record_args(cls, data)
        if "schema" not in args:
            raise ValueError("missing sample schema")
        args["sku"] = SkuFingerprint.from_dict(args["sku"])
        return cls(**args)


@dataclass(frozen=True, slots=True)
class RegimeCalibration(_Record):
    """One kernel class. All errors and regrets are fractions (0.015 = 1.5%)."""
    kernel_class: str
    decision: Literal["enabled", "prediction_only", "diagnostic"]
    params: tuple[tuple[str, float], ...]
    logo_mape: float | None = None
    logo_regret: float | None = None
    n_groups: int = 0
    n_samples: int = 0
    logo_smape: float | None = None
    max_group_regret: float | None = None
    baseline_logo_regret: float | None = None
    baseline_logo_smape: float | None = None
    n_fitted_dof: int = 0
    pinned_params: tuple[str, ...] = ()
    fisher_clamped: tuple[str, ...] = ()
    rejection_reasons: tuple[str, ...] = ()
    ci90: tuple[tuple[str, tuple[float, float]], ...] = ()

    def __post_init__(self):
        _strings(self.kernel_class, self.decision)
        if self.decision not in ("enabled", "prediction_only", "diagnostic"):
            raise ValueError("invalid regime decision")
        object.__setattr__(self, "params", _physical_params(self.params))
        for v in (self.logo_mape, self.logo_regret, self.logo_smape, self.max_group_regret,
                  self.baseline_logo_regret, self.baseline_logo_smape):
            if v is not None:
                _numbers(v, lower=0)
        if (any(type(n) is not int or n < 0 for n in (self.n_groups, self.n_samples, self.n_fitted_dof))
                or self.n_groups > self.n_samples or self.n_fitted_dof > len(self.params)):
            raise ValueError("invalid regime counts")
        for key in ("pinned_params", "fisher_clamped", "rejection_reasons"):
            names = _sequence(getattr(self, key))
            _strings(*names)
            object.__setattr__(self, key, names)
        bounds = []
        for name, interval in _named_values(self.ci90):
            lo, hi = _sequence(interval)
            _numbers(lo, hi)
            if lo > hi or name not in self.params_map():
                raise ValueError("invalid parameter interval")
            bounds.append((name, (lo, hi)))
        object.__setattr__(self, "ci90", tuple(bounds))

    def param(self, name: str, default: float | None = None) -> float | None:
        return self.params_map().get(name, default)

    def params_map(self) -> dict[str, float]:
        return dict(self.params)

    @classmethod
    def from_dict(cls, data):
        return cls(**_record_args(cls, data))


@dataclass(frozen=True, slots=True)
class CusumDriftState(_Record):
    """Persisted drift statistics. A quarantined shift stays outside the sums."""
    s_pos: float = 0.
    s_neg: float = 0.
    n_clean_batches: int = 0
    suspect_batches: int = 0
    driver_major: int | None = None
    status: str = "OK"
    suspect_z: float = 0.

    def __post_init__(self):
        _numbers(self.s_pos, self.s_neg, lower=0)
        _numbers(self.suspect_z)
        counts = (self.n_clean_batches, self.suspect_batches)
        if self.driver_major is not None:
            counts += (self.driver_major,)
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("invalid CUSUM counts or driver")
        if self.status not in ("OK", "SUSPECT_CONTENTION", "REGIME_RECALIBRATE"):
            raise ValueError("invalid CUSUM status")

    @classmethod
    def from_dict(cls, data):
        return cls(**_record_args(cls, data))


_TIER_B_FIELDS = MappingProxyType({
    "bw_stream_read_gbs": "dram_read_gbs", "bw_write_gbs": "dram_write_gbs",
    "tau_launch_us": "issue_us", "raw_barrier_us": "serial_drain_us",
})


@dataclass(frozen=True, slots=True)
class PhysicalCalibrationOverlay:
    sku: SkuFingerprint
    tier_b_params: tuple[tuple[str, float], ...]
    regimes: tuple[RegimeCalibration, ...]
    accepted: bool
    rejection_reasons: tuple[str, ...] = ()
    cusum_state: tuple[tuple[str, Any], ...] = ()
    created_utc: str = ""
    schema: str = "selkie.physical_calibration.v1"
    payload_sha256: str = field(init=False)

    def __post_init__(self):
        if (self.schema != "selkie.physical_calibration.v1" or type(self.sku) is not SkuFingerprint
                or type(self.accepted) is not bool or type(self.created_utc) is not str):
            raise ValueError("invalid physical calibration header")
        params = _physical_params(self.tier_b_params)
        if any(k not in _TIER_B_FIELDS for k, _ in params):
            raise ValueError("unsupported Tier-B parameter")
        object.__setattr__(self, "tier_b_params", params)
        regimes = _sequence(self.regimes)
        if (any(type(r) is not RegimeCalibration for r in regimes)
                or len({r.kernel_class for r in regimes}) != len(regimes)):
            raise ValueError("invalid or duplicate regime")
        object.__setattr__(self, "regimes", regimes)
        reasons = _sequence(self.rejection_reasons)
        _strings(*reasons)
        if self.accepted and reasons:
            raise ValueError("accepted overlay cannot have rejection reasons")
        object.__setattr__(self, "rejection_reasons", reasons)
        state = CusumDriftState.from_dict(dict(_named_values(self.cusum_state)))
        if state.driver_major is None:
            state = replace(state, driver_major=self.sku.driver_major)
        if state.driver_major != self.sku.driver_major:
            raise SkuFingerprintMismatch("CUSUM driver_major")
        if self.accepted and state.status != "OK":
            raise ValueError("cannot accept physical overlay during " + state.status)
        object.__setattr__(self, "cusum_state", _named_values(state.to_dict()))
        object.__setattr__(self, "payload_sha256", _digest_json(self._payload()))

    def regime(self, kernel_class: str) -> RegimeCalibration | None:
        return next((r for r in self.regimes if r.kernel_class == kernel_class), None)

    def tier_b_map(self) -> dict[str, float]:
        return dict(self.tier_b_params)

    def verify_sku(self, expected_sku: SkuFingerprint) -> None:
        if not self.sku.matches(expected_sku):
            raise SkuFingerprintMismatch(f"unexpected physical overlay SKU {self.sku.sku_id}")

    def _payload(self):
        return dict(schema=self.schema, sku=self.sku.to_dict(),
                    sku_fingerprint_sha256=self.sku.device_key_sha256,
                    tier_b_params=self.tier_b_map(), regimes=[r.to_dict() for r in self.regimes],
                    accepted=self.accepted, rejection_reasons=list(self.rejection_reasons),
                    cusum_state=dict(self.cusum_state), created_utc=self.created_utc)

    def to_dict(self) -> dict[str, Any]:
        return self._payload() | {"payload_sha256": self.payload_sha256}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, expected_sku: SkuFingerprint | None = None
                  ) -> "PhysicalCalibrationOverlay":
        if not isinstance(data, Mapping) or data.get("schema") != "selkie.physical_calibration.v1":
            raise ValueError("incorrect physical calibration schema")
        payload = dict(data)
        digest = payload.pop("payload_sha256", None)
        args = dict(payload)
        fingerprint = args.pop("sku_fingerprint_sha256", None)
        args = _record_args(cls, args)
        sku = SkuFingerprint.from_dict(args["sku"])
        if expected_sku is not None and not sku.matches(expected_sku):
            raise SkuFingerprintMismatch("unexpected physical overlay SKU")
        if fingerprint != sku.device_key_sha256:
            raise SkuFingerprintMismatch("sku_fingerprint_sha256")
        if digest != _digest_json(payload):
            raise ValueError("physical overlay payload_sha256 mismatch")
        args["sku"] = sku
        args["regimes"] = tuple(RegimeCalibration.from_dict(r) for r in _sequence(args["regimes"]))
        return cls(**args)


def _atomic_json(path, data, validate=None):
    """Sync a complete same-directory file before publishing its directory entry."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                         encoding="utf-8") as stream:
            temp = Path(stream.name)
            json.dump(data, stream, allow_nan=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        if validate is not None:
            validate(temp)
        temp.replace(path)
        temp = None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _reject_constant(value):
    raise ValueError(f"nonfinite JSON number {value}")


def _unique_object(pairs):
    return dict(_pairs(tuple(pairs)))


def load_physical_overlay(path: str | Path, expected_sku: SkuFingerprint | None = None
                          ) -> PhysicalCalibrationOverlay:
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        data = json.load(stream, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    return PhysicalCalibrationOverlay.from_dict(data, expected_sku=expected_sku)


def save_physical_overlay(overlay: PhysicalCalibrationOverlay, path: str | Path) -> Path:
    original = Path(path).expanduser().absolute()
    target = original.resolve()
    protected = (Path(__file__).resolve().parent / "tables").resolve()
    # A link can pass through a protected directory and then point back out.
    # Check the intermediate link destinations as well as the final file.
    pending, seen = [original], set()
    while pending:
        current = pending.pop()
        for part in (current, *current.parents):
            if part in seen:
                continue
            seen.add(part)
            resolved = part.resolve()
            if (resolved.is_relative_to(protected)
                    or any(("selkie", "tables") in zip(p.parts, p.parts[1:]) for p in (part, resolved))):
                raise ValueError("Refusing to write physical overlay inside protected selkie/tables/ directory")
            if part.is_symlink():
                pending.append(part.parent / part.readlink())
    _atomic_json(target, overlay.to_dict(), lambda tmp: load_physical_overlay(tmp, expected_sku=overlay.sku))
    return target


def apply_tier_b_overlay(profile: TargetProfile, overlay: PhysicalCalibrationOverlay, *,
                         expected_sku: SkuFingerprint | None = None) -> TargetProfile:
    """An explicit live fingerprint may supply a device name absent from a table projection."""
    if expected_sku is None:
        expected_sku = SkuFingerprint.from_target_profile(profile, driver_major=overlay.sku.driver_major)
    overlay.verify_sku(expected_sku)
    overlay.sku.verify_profile(profile)
    if not overlay.accepted:
        raise ValueError("cannot apply rejected physical overlay")
    edits = {_TIER_B_FIELDS[key]: value for key, value in overlay.tier_b_params}
    return replace_profile_consistent(profile, **edits)
