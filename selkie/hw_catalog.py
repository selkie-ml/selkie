"""Packaged hardware priors and deterministic matching of device observations."""
from dataclasses import asdict, dataclass, fields, replace
from importlib.resources import files
import json
from math import log
import re
from sys import float_info

from .hw_detect import HardwareProbeResult, parse_mig_slice


PARAM_NAMES = (
    "dram_read_gbs", "dram_write_gbs", "dram_rw_gbs", "l2_gbs",
    "bf16_tops", "fp8_tops", "fp4_tops", "issue_us", "barrier_us", "handoff_us",
)
_ARCHES = {
    "apple_silicon": ("apple7", "apple8", "apple9", "apple10"),
    "nvidia_cuda": ("sm_86", "sm_89", "sm_120", "sm_80", "sm_90", "sm_100a", "sm_103a"),
    "amd_rocm": ("gfx1100", "gfx1201", "gfx1151", "gfx90a", "gfx942", "gfx950"),
    "google_tpu": ("v4", "v5e", "v5p", "v6e"),
    "host_cpu": ("x86_64_avx2", "x86_64_avx512", "x86_64_amx_xeon",
                 "x86_64_epyc_genoa_turin", "arm64_neon", "arm64_sve2_grace",
                 "arm64_apple_sme2"),
}


def _positive(value):
    return type(value) in (int, float) and 0 < value <= float_info.max


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _require_fields(data, expected, name):
    if not isinstance(data, dict) or data.keys() != expected:
        raise ValueError(f"incorrect {name} fields, expected {sorted(expected)}")


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key in hardware catalog")
    return obj


class _Record:
    __slots__ = ()

    def to_dict(self):
        return json.loads(json.dumps(asdict(self), allow_nan=False))


@dataclass(frozen=True, slots=True)
class ParamPrior(_Record):
    """Arithmetic mean and standard deviation in natural log space."""

    mean: float
    sigma_log: float
    spec_ceiling: float | None = None
    unit: str = ""

    def __post_init__(self):
        if not _positive(self.mean) or not _positive(self.sigma_log):
            raise ValueError("mean and sigma_log must be positive and finite")
        if self.spec_ceiling is not None and (
            not _positive(self.spec_ceiling) or self.spec_ceiling < self.mean
        ):
            raise ValueError("spec_ceiling must be finite and at least the mean")
        if not isinstance(self.unit, str):
            raise ValueError("unit must be a string")

    def to_log_normal(self) -> tuple[float, float]:
        return log(self.mean) - self.sigma_log ** 2 / 2, self.sigma_log


@dataclass(frozen=True, slots=True)
class HardwarePrior(_Record):
    id: str
    platform: str
    vendor: str
    display_name: str
    arch: str
    aliases: tuple[str, ...]
    compute_units: int | None
    memory_gib: float | None
    l2_mib: float | None
    shared_bytes: int | None
    calibrated: bool
    source: str
    params: dict[str, ParamPrior | None]
    metadata: dict

    def __post_init__(self):
        if not all(map(_text, (self.id, self.platform, self.vendor, self.display_name,
                               self.arch, self.source))):
            raise ValueError("hardware identifiers and source must be nonempty strings")
        if self.arch not in _ARCHES.get(self.platform, ()):
            raise ValueError(f"invalid platform or architecture {self.platform}/{self.arch}")
        if (not isinstance(self.aliases, tuple) or not all(map(_text, self.aliases))
                or len(set(self.aliases)) != len(self.aliases)):
            raise ValueError("expected distinct aliases")
        for value in (self.compute_units, self.shared_bytes):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError("expected positive integer hardware dimensions")
        for value in (self.memory_gib, self.l2_mib):
            if value is not None and not _positive(value):
                raise ValueError("expected finite positive hardware capacities")
        if type(self.calibrated) is not bool or not isinstance(self.metadata, dict):
            raise ValueError("expected boolean calibrated and object metadata")
        if type(self.metadata.get("binned", False)) is not bool:
            raise ValueError("binned must be boolean")
        try:
            json.dumps(self.metadata, allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise ValueError("metadata must be JSON serializable") from exc
        if not isinstance(self.params, dict) or any(
            not _text(key) or value is not None and not isinstance(value, ParamPrior)
            for key, value in self.params.items()
        ):
            raise ValueError("expected named parameter priors or nulls")

    @classmethod
    def from_dict(cls, data):
        _require_fields(data, {f.name for f in fields(cls)}, "hardware prior")
        if not isinstance(data["aliases"], list):
            raise ValueError("aliases must be an array")
        if not isinstance(data["params"], dict) or not set(PARAM_NAMES) <= data["params"].keys():
            raise ValueError("missing required parameter keys")
        if not any(data["params"][key] is not None for key in PARAM_NAMES):
            raise ValueError("missing all modeled parameters")
        params = {}
        for key, entry in data["params"].items():
            if entry is not None:
                _require_fields(entry, {f.name for f in fields(ParamPrior)}, key)
                if not _text(entry["unit"]):
                    raise ValueError(f"missing unit for {key}")
                unit = {"gbs": "GB/s", "tops": "TOPS", "us": "us"}.get(key.rsplit("_", 1)[-1])
                if unit and entry["unit"] != unit:
                    raise ValueError(f"expected {unit} for {key}")
                entry = ParamPrior(**entry)
            params[key] = entry
        return cls(**{**data, "aliases": tuple(data["aliases"]), "params": params})


@dataclass(frozen=True, slots=True)
class CatalogMatch(_Record):
    prior: HardwarePrior
    match_kind: str
    confidence: float
    scale_factor: float
    partition_kind: str | None
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HardwareCatalog:
    priors: tuple[HardwarePrior, ...]

    def __post_init__(self):
        if not self.priors or not all(isinstance(p, HardwarePrior) for p in self.priors):
            raise ValueError("expected a nonempty collection of hardware priors")
        if len({p.id for p in self.priors}) != len(self.priors):
            raise ValueError("duplicate hardware id")
        names = {}
        for prior in self.priors:
            for name in (prior.id, prior.display_name, *prior.aliases):
                key = (prior.platform, _name(name))
                if not key[1] or names.setdefault(key, prior.id) != prior.id:
                    raise ValueError(f"empty or ambiguous hardware name {name!r}")

    @classmethod
    def from_dict(cls, document):
        """Validate one platform document, including explicit null parameters."""
        _require_fields(document, {"schema_version", "platform", "skus"}, "catalog")
        platform = document["platform"]
        if type(document["schema_version"]) is not int or document["schema_version"] != 1:
            raise ValueError("unsupported hardware catalog schema_version")
        if not _text(platform) or platform not in _ARCHES:
            raise ValueError("unknown hardware platform")
        if not isinstance(document["skus"], list):
            raise ValueError("skus must be an array")
        priors = []
        for row in document["skus"]:
            if not isinstance(row, dict) or "platform" in row:
                raise ValueError("expected a SKU object with platform inherited from the catalog")
            priors.append(HardwarePrior.from_dict(dict(row, platform=platform)))
        return cls(tuple(priors))

    @classmethod
    def load_default(cls):
        root = files("selkie.tables.catalog")
        priors = []
        for platform in _ARCHES:
            text = root.joinpath(platform + ".json").read_text(encoding="utf-8")
            catalog = cls.from_dict(json.loads(text, object_pairs_hook=_unique_object))
            if catalog.priors[0].platform != platform:
                raise ValueError(f"incorrect platform in {platform}.json")
            priors.extend(catalog.priors)
        return cls(tuple(priors))

    def match_hardware(self, probe: HardwareProbeResult) -> CatalogMatch | None:
        return match_hardware(probe, self)


def load_legacy_calibrated_tables() -> dict[str, dict]:
    """Return unchanged top-level JSON tables keyed by filename stem."""
    return {
        path.name[:-5]: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(files("selkie.tables").iterdir(), key=lambda p: p.name)
        if path.name.endswith(".json") and path.is_file()
    }


def _name(text):
    return re.sub("[^a-z0-9]+", "", (text or "").casefold())


def _arch_name(text):
    name = _name(text)
    return name.removesuffix("a") if name.startswith("sm") else name


def _name_match(priors, raw):
    name = _name(raw)
    for prior in priors:
        if name in (_name(prior.id), _name(prior.display_name)):
            return prior, "exact"
    for prior in priors:
        short = name.removeprefix(_name(prior.vendor))
        if any(_name(alias) in (name, short) for alias in prior.aliases):
            return prior, "alias"
    return None, None


def _nearest(priors, probe):
    """Use relative distances so memory size and compute count have equal weight."""
    candidates = []
    for p in priors:
        if not probe.arch or _arch_name(p.arch) != _arch_name(probe.arch):
            continue
        distances = [abs(log(observed / expected)) for observed, expected in (
            (probe.compute_units, p.compute_units), (probe.memory_gib, p.memory_gib),
        ) if _positive(observed) and expected]
        if distances:
            candidates.append((sum(distances) / len(distances), p.id, p))
    return min(candidates)[2] if candidates else None


def _adjust(prior, spread, compute=1., memory=1.):
    """Scale aggregate rates and their ceilings together. Latencies stay per operation."""
    params = {}
    for key, param in prior.params.items():
        if param is None:
            params[key] = None
            continue
        factor = 1.
        if key.startswith("dram_"):
            factor = memory
        elif key.endswith(("_tops", "_gbs")):
            factor = compute
        ceiling = None if param.spec_ceiling is None else factor * param.spec_ceiling
        params[key] = replace(param, mean=factor * param.mean, spec_ceiling=ceiling,
                              sigma_log=spread * param.sigma_log)
    return replace(prior, params=params, calibrated=prior.calibrated and compute == memory == 1.)


def _apple_match(priors, probe):
    # A family name alone often describes multiple GPU core configurations.
    def family(name):
        match = re.match(r"(?:apple[\s_-]*)?(m\d+)[\s_-]*(pro|max|ultra)?", (name or "").lower())
        return match.groups() if match else None

    raw = family(probe.raw_name)
    if not raw:
        return None, None, 1.
    siblings = [p for p in priors if family(p.display_name) == raw and p.compute_units]
    if not siblings:
        return None, None, 1.
    count = re.search(r"(\d+)\s*[- ]?c(?:ores?)?\b", probe.raw_name, re.I)
    units = probe.compute_units or (int(count[1]) if count else None)
    if not _positive(units):
        return None, None, 1.
    for p in siblings:
        if p.compute_units == units:
            named, kind = _name_match([p], probe.raw_name)
            return p, kind if named else "alias", 1.
    parent = max(siblings, key=lambda p: p.compute_units)
    if 0 < units < parent.compute_units:
        return parent, "scaled", units / parent.compute_units
    return None, None, 1.


def _partition_match(priors, probe, kind, profile):
    """Prefer a calibrated slice. Otherwise estimate the share of the parent."""
    raw = probe.raw_name or ""
    parents = [p for p in priors if "mig" not in p.id]
    base = re.split(r"\b(?:MIG|VF|CPX|SR[- ]?IOV)\b|\d+g\.", raw, flags=re.I)[0].strip()
    parent, _ = _name_match(parents, base)
    if kind == "mig":
        slices = [p for p in priors if "mig" in p.id]
        exact, _ = _name_match(slices, raw)
        if not exact and profile:
            for p in slices:
                same_parent = (p.metadata.get("parent_id") == parent.id if parent
                               else _arch_name(p.arch) == _arch_name(probe.arch))
                if same_parent and parse_mig_slice(p.display_name) == profile:
                    exact = p
                    break
        if exact:
            return CatalogMatch(_adjust(exact, 1.5), "partition", min(.9, probe.confidence),
                                1., kind, ("Catalog slice with extra partition uncertainty",))
    parent = parent or _nearest(parents, probe)
    if not parent:
        return None
    compute = memory = None
    if parent.compute_units and _positive(probe.compute_units):
        compute = min(1., probe.compute_units / parent.compute_units)
    if parent.memory_gib and _positive(probe.memory_gib):
        memory = min(1., probe.memory_gib / parent.memory_gib)
    if profile:
        # A full MIG device exposes seven compute slices. Prefer measured counts
        # and sizes over labels, which may describe nominal rather than usable RAM.
        if compute in (None, 1.):
            compute = min(1., profile[0] / 7)
        if memory in (None, 1.) and parent.memory_gib:
            memory = min(1., profile[1] / parent.memory_gib)
    xcds = parent.metadata.get("xcds")
    measured_xcds = probe.diagnostics.get("num_xcd") if isinstance(probe.diagnostics, dict) else None
    if compute in (None, 1.) and _positive(xcds):
        if _positive(measured_xcds) and measured_xcds < xcds:
            compute = measured_xcds / xcds
        elif kind == "cpx":
            compute = 1 / xcds
    if compute in (None, 1.):
        compute = memory or 1.
    if memory in (None, 1.):
        memory = compute
    prior = replace(
        _adjust(parent, 2., compute, memory),
        calibrated=False,
        compute_units=max(1, round(parent.compute_units * compute)) if parent.compute_units else None,
        memory_gib=parent.memory_gib * memory if parent.memory_gib else None,
        l2_mib=parent.l2_mib * compute if parent.l2_mib else None,
    )
    return CatalogMatch(prior, "partition", min(.6, probe.confidence), compute, kind,
                        (f"Parent fractions compute={compute:.4g}, memory={memory:.4g}",))


def match_hardware(probe: HardwareProbeResult, catalog: HardwareCatalog | None = None
                   ) -> CatalogMatch | None:
    """Match a probe without performing detection or changing the source catalog."""
    if probe is None or probe.detection_failed or probe.platform not in _ARCHES:
        return None
    catalog = catalog or HardwareCatalog.load_default()
    priors = sorted((p for p in catalog.priors if p.platform == probe.platform),
                    key=lambda p: p.id)
    label = f"{probe.raw_name or ''} {probe.partition_label or ''}"
    if probe.platform == "nvidia_cuda":
        profile = parse_mig_slice(label)
        if profile or "mig" in label.lower() or probe.is_mig_or_partitioned:
            return _partition_match(priors, probe, "mig", profile)
        priors = [p for p in priors if "mig" not in p.id]
    if probe.platform == "amd_rocm":
        marker = re.search(r"\b(CPX|VF|SR[- ]?IOV)\b", label, re.I)
        if marker or probe.is_mig_or_partitioned:
            kind = "cpx" if marker and marker[0].lower() == "cpx" else "vf"
            return _partition_match(priors, probe, kind, None)

    prior, kind = _name_match(priors, probe.raw_name)
    if prior and probe.platform == "amd_rocm" and prior.metadata.get("xcds"):
        # A driver may expose only a fraction of the device without naming
        # the partition. Allow for normal VRAM reservations on a full card.
        if ((_positive(probe.compute_units) and probe.compute_units < prior.compute_units)
                or (_positive(probe.memory_gib) and probe.memory_gib < .95 * prior.memory_gib)):
            return _partition_match(priors, probe, "partition", None)
    if not prior and probe.platform in ("host_cpu", "google_tpu"):
        prior = next((p for p in priors if p.arch == probe.arch), None)
        kind = "alias"
    if probe.platform == "apple_silicon":
        variant, variant_kind, scale = _apple_match(priors, probe)
        if variant_kind == "scaled":
            prior = replace(_adjust(variant, 1.75, scale),
                            compute_units=round(variant.compute_units * scale),
                            memory_gib=probe.memory_gib or variant.memory_gib)
            return CatalogMatch(prior, "scaled", min(.75, probe.confidence), scale, None,
                                ("Scaled GPU rates by the observed core count",))
        if variant:
            prior, kind = variant, variant_kind
    if prior:
        if prior.metadata.get("binned"):
            return CatalogMatch(_adjust(prior, 1.25), kind, min(.9, probe.confidence), 1., None,
                                ("Binned GPU with extra clock uncertainty",))
        return CatalogMatch(prior, kind, probe.confidence, 1., None, ())
    nearest = _nearest(priors, probe)
    if nearest:
        return CatalogMatch(_adjust(nearest, 2.), "structural", .6 * probe.confidence, 1., None,
                            ("Nearest same-architecture device by compute and memory",))
    return None


# Active-port ceilings (decimal GB/s), independent of realized table priors.
M5_ULTRA_CHIP_GBS = 1228.8
M5_ULTRA_GPU_PORT_GBS = 1111.552
VERIFIED_DRAM_CEILINGS = {
    "b300_mig1g_sm103": 917.1, "b300_mig_1g_34gb": 917.1,
    "l4_24gb_sm89": 300., "l4_sm89": 300., "l4": 300.,
    "tpu_v6e": 1440., "tpu_v6e_1": 1440., "tpu_v6e_4": 1440.,
    **dict.fromkeys(("m5_ultra", "m5_ultra_64c", "m5_ultra_80c"), M5_ULTRA_GPU_PORT_GBS),
}


def exact_dram_ceiling(sku, partition):
    """Return directional rates and provenance, never a scaled partition estimate."""
    name, part = sku.lower(), partition.lower()
    value = VERIFIED_DRAM_CEILINGS.get(name)
    if name in ("b300_mig1g_sm103", "b300_mig_1g_34gb"):
        if part in ("1g.34gb", "mig 1g.34gb", "mig_1g_34gb", "mig"):
            return value, value, "partition_exact"
    elif part in ("full", "none", "whole", "full_device") or (
            name.startswith("tpu_") and part.endswith("-chip")):
        if value:
            return value, value, "documented_port" if name.startswith("m5_ultra") else "catalog_exact"
        for prior in HardwareCatalog.load_default().priors:
            if prior.id == name:
                read, write = (prior.params[k] for k in ("dram_read_gbs", "dram_write_gbs"))
                if read and write and read.spec_ceiling and write.spec_ceiling:
                    return read.spec_ceiling, write.spec_ceiling, "catalog_exact"
    return None, None, "unknown"
