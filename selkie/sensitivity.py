"""One-at-a-time decode sensitivities and projections across device profiles."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache, partial
from math import isfinite
from time import perf_counter

from . import model_sim
from .ir import ModelSpec
from .model_sim import (DEFAULT_PROJECTION_CHIPS, SUPPORTED_CODECS as _CODECS,
                        ModelSimReport, resolve_profile, simulate_model)
from .models import build_model_spec
from .schedule import schedule_arch
from .target import TargetProfile, replace_profile_consistent


DEFAULT_MODELS = ("llama3_8b", "qwen3_30b_a3b", "qwen4_35b_a3b")
_CODEC_COMPARISONS = (
    ("bf16", "w8a8"), ("w8a8", "q4_g64"), ("q4_g64", "nvfp4"),
    ("bf16", "mxfp8"), ("bf16", "nvfp4"), ("w8a8", "w4a8"),
    ("q4_g64", "w4a8"), ("nvfp4", "w4a8"),
)
_UNITS = {
    "dram_read_gbs": ("DRAM read bandwidth", "GB/s"),
    "cache_gbs": ("Cache bandwidth", "GB/s"),
    "matrix_tops": ("Matrix throughput", "TOP/s"),
    "alu_f32_tops": ("FP32 throughput", "TOP/s"),
    "issue_us": ("Issue time", "us"),
    "serial_drain_us": ("Serial drain", "us"),
    "host_us": ("Host gap", "us"),
    "e_l": ("Mean accepted length", "tokens/round"),
}


@dataclass(frozen=True, slots=True)
class LeverSensitivity:
    name: str
    category: str
    baseline_value: float | str
    perturbed_value: float | str
    delta_label: str
    delta_ms_per_round: float
    delta_tok_per_s: float
    pct_tok_per_s: float
    elasticity_tok_per_s: float
    pct_tok_per_s_per_10pct: float
    is_discrete: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BuyTwentyItem:
    rank: int
    lever: str
    category: str
    action: str
    required_change: str
    delta_ms_per_round: float
    projected_tok_per_s: float
    tok_per_s_gain_pct: float
    feasible: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _table(header: tuple[str, ...], rows: Iterable[tuple[str, ...]]) -> str:
    lines = [header, *rows]
    widths = [max(map(len, column)) for column in zip(*lines, strict=True)]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(line, widths)).rstrip()
                     for line in lines)


@dataclass(frozen=True, slots=True)
class SensitivityReport:
    model_name: str
    target_sku: str
    backend: str
    baseline: ModelSimReport
    hardware_levers: tuple[LeverSensitivity, ...]
    algorithmic_levers: tuple[LeverSensitivity, ...]
    ranked_bottlenecks: tuple[LeverSensitivity, ...]
    next_20pct_table: tuple[BuyTwentyItem, ...]
    elapsed_ms: float
    arch_insights: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return dict(model_name=self.model_name, target_sku=self.target_sku, backend=self.backend,
                    baseline=self.baseline.to_dict(), elapsed_ms=self.elapsed_ms,
                    arch_insights=list(self.arch_insights),
                    hardware_levers=[x.to_dict() for x in self.hardware_levers],
                    algorithmic_levers=[x.to_dict() for x in self.algorithmic_levers],
                    ranked_bottlenecks=[x.to_dict() for x in self.ranked_bottlenecks],
                    next_20pct_table=[x.to_dict() for x in self.next_20pct_table])

    def format_table(self) -> str:
        b = self.baseline
        sections = [
            f"{self.model_name} on {self.target_sku} ({self.backend})\n"
            f"Baseline  {b.tok_per_s:.2f} tok/s  {b.wall_ms_per_round:.3f} ms/r  "
            f"M={b.m}  E[L]={b.e_l:g}  context={b.ctx}  weights={b.codec}  KV={b.kv_codec}"
            + ("" if b.fits_ram else "  OOM")
        ]
        if b.used_calibrated_draft:
            sections.append("Codec, KV cache, sibling overlap and architecture comparisons use the "
                            "uncalibrated simulator on both sides.")
        if self.arch_insights:
            sections.append("Architectural constraints & strengths\n" +
                            "\n".join(f"  • {line}" for line in self.arch_insights))
        for title, levers in (("Hardware", self.hardware_levers), ("Algorithmic", self.algorithmic_levers)):
            rows = ((x.name, x.delta_label, f"{x.delta_ms_per_round:+.4f}",
                     f"{x.delta_tok_per_s:+.2f}", f"{x.pct_tok_per_s:+.2f}%",
                     "discrete" if x.is_discrete else f"{x.pct_tok_per_s_per_10pct:+.2f}%")
                    for x in levers)
            sections.append(title + " levers\n" + _table(
                ("Lever", "Change", "Δ ms/r", "Δ tok/s", "Gain", "Per +10%"), rows))
        actions = ((str(x.rank), x.action, f"{x.delta_ms_per_round:+.4f}",
                    f"{x.projected_tok_per_s:.2f}", f"{x.tok_per_s_gain_pct:+.2f}%",
                    "yes" if x.feasible else "no") for x in self.next_20pct_table)
        sections.append("What buys the next +20% tok/s?\n" + _table(
            ("Rank", "Action", "Δ ms/r", "tok/s", "Gain", "Feasible"), actions))
        return "\n\n".join(sections)


@dataclass(frozen=True, slots=True)
class CrossChipMatrix:
    models: tuple[str, ...]
    chips: tuple[str, ...]
    ctx: int
    entries: tuple[ModelSimReport, ...]
    elapsed_ms: float

    def to_dict(self) -> dict:
        return dict(models=list(self.models), chips=list(self.chips), ctx=self.ctx,
                    entries=[x.to_dict() for x in self.entries], elapsed_ms=self.elapsed_ms)

    def get(self, model: str, chip: str) -> ModelSimReport:
        try:
            return self.entries[self.models.index(model) * len(self.chips) + self.chips.index(chip)]
        except ValueError:
            raise KeyError((model, chip)) from None

    def format_table(self) -> str:
        def cell(x: ModelSimReport) -> str:
            return f"{x.tok_per_s:.1f} tok/s {x.wall_ms_per_round:.2f} ms/r" + (
                "" if x.fits_ram else " OOM")

        rows = ((model, *(cell(self.get(model, chip)) for chip in self.chips)) for model in self.models)
        return f"Decode projections at context {self.ctx}\n" + _table(("Model", *self.chips), rows)


@lru_cache(maxsize=16)
def _built(name: str) -> ModelSpec:
    # Materialize each immutable model graph once, shared by both entry points.
    return build_model_spec(name)


def cross_chip_projection(
    models: Iterable[ModelSpec | str] | None = None,
    chips: Iterable[TargetProfile | str] | None = None, *,
    m: int = 1, ctx: int = 2048, e_l: float = 1.0,
    codec_override: str | None = None, kv_codec_override: str | None = None,
) -> CrossChipMatrix:
    """Project a model-major grid, retaining the caller's row and column keys."""
    start = perf_counter()
    if isinstance(models, str):
        models = (models,)
    if isinstance(chips, str):
        chips = (chips,)
    models = DEFAULT_MODELS if models is None else tuple(models)
    chips = DEFAULT_PROJECTION_CHIPS if chips is None else tuple(chips)
    specs = tuple(_built(x) if isinstance(x, str) else x for x in models)
    profiles = tuple(resolve_profile(x) for x in chips)
    entries = []
    for spec in specs:
        token = model_sim.summary_token(spec)
        extrapolate = m > spec.max_verify_m or ctx > spec.max_len
        entries.extend(simulate_model(
            spec, profile, m=m, ctx=ctx, e_l=e_l, codec_override=codec_override,
            kv_codec_override=kv_codec_override, allow_extrapolation=extrapolate, _summary_token=token,
        ) for profile in profiles)
    return CrossChipMatrix(tuple(x if isinstance(x, str) else x.name for x in models),
                           tuple(x if isinstance(x, str) else x.key.sku for x in chips),
                           ctx, tuple(entries), (perf_counter() - start) * 1000)


@dataclass(frozen=True, slots=True)
class _ModelKey:
    # Hold the graph alive to prevent id reuse. Its token already includes its hash.
    spec: ModelSpec = field(compare=False)
    token: tuple[int, int]


@lru_cache(maxsize=256)
def _hardware_projection(model: _ModelKey, **options) -> ModelSimReport:
    return simulate_model(model.spec, _summary_token=model.token, **options)


@lru_cache(maxsize=256)
def _scaled(p: TargetProfile, name: str, scale: float) -> TargetProfile:
    """Move one resource together with all measurements of that resource."""
    tpu = p.tpu
    if name == "cache_bytes":
        if tpu:
            ceiling = (16 if schedule_arch(p) == "v5e" else 48) << 20
            limit = min(round(tpu.mosaic_limit_bytes * scale), ceiling)
            caps = replace(tpu, vmem_bytes=round(tpu.vmem_bytes * scale), mosaic_limit_bytes=limit)
            return replace_profile_consistent(p, tpu=caps, shared_bytes=limit)
        return replace_profile_consistent(
            p, cache_bytes=round((p.cache_bytes or 0) * scale),
            cache_sweep=tuple((round(n * scale), v) for n, v in p.cache_sweep))
    if name == "cache_gbs":
        if tpu:
            return replace_profile_consistent(
                p, tpu=replace(tpu, vmem_gbs=tpu.vmem_gbs * scale),
                bw_coh_1tg_gbs=p.bw_coh_1tg_gbs * scale)
        sweep = tuple((n, v * scale if n <= (p.cache_bytes or 0) else v) for n, v in p.cache_sweep)
        return replace_profile_consistent(p, cache_gbs=(p.cache_gbs or 0) * scale, cache_sweep=sweep)
    if name == "matrix_tops":
        if tpu:
            tpu = replace(tpu, small_m_rates=tuple((k, v * scale) for k, v in tpu.small_m_rates))
        return replace_profile_consistent(
            p, matrix_tops=tuple((k, v * scale) for k, v in p.matrix_tops), tpu=tpu)
    if name == "alu_f32_tops" and tpu:
        return replace_profile_consistent(
            p, alu_f32_tops=p.alu_f32_tops * scale,
            tpu=replace(tpu, vpu_tops=tuple((k, v * scale) for k, v in tpu.vpu_tops)))
    # Issue and drain must be strictly positive in a valid measured profile.
    return replace_profile_consistent(p, **{name: getattr(p, name) * max(scale, 1e-12)})


def _measure(name: str, category: str, old: float | str, new: float | str, label: str,
             before: ModelSimReport, after: ModelSimReport, step: float | None = None) -> LeverSensitivity:
    delta = after.tok_per_s - before.tok_per_s
    fraction = delta / before.tok_per_s
    if step is None:
        elasticity = fraction
    else:
        # Cache capacity advances by whole bytes even for a fractional step.
        measured = (float(new) - float(old)) / float(old) if name == "cache_bytes" else step
        elasticity = fraction / measured
    normalized = 100 * fraction if step in (None, .1) else 10 * elasticity
    return LeverSensitivity(name, category, old, new, label,
                            after.wall_ms_per_round - before.wall_ms_per_round,
                            delta, 100 * fraction, elasticity, normalized, step is None)


def _proposal(name: str, category: str, action: str, change: str,
              before: ModelSimReport, after: ModelSimReport) -> BuyTwentyItem:
    gain = 100 * (after.tok_per_s - before.tok_per_s) / before.tok_per_s
    feasible = after.tok_per_s >= 1.2 * before.tok_per_s and after.fits_ram
    return BuyTwentyItem(0, name, category, action, change,
                         after.wall_ms_per_round - before.wall_ms_per_round,
                         after.tok_per_s, gain, feasible)


def _search(name: str, value: float, baseline: ModelSimReport,
            project: Callable[[float], ModelSimReport], min_scale: float = 0.) -> tuple[float, BuyTwentyItem]:
    """Keep the successful side of the bracket, or the ceiling if it falls short."""
    label, unit = _UNITS[name]
    if name == "e_l":
        # A fixed-width verifier cannot physically accept more than M tokens.
        target = min(baseline.m, value * 1.2)
        capped = value * 1.2 > baseline.m
        action = f"{label} {value:g} -> {target:g} {unit}"
        action += f" (+20% exceeds M={baseline.m})" if capped else " (+20%)"
        item = _proposal(name, "algorithmic", action, "+20%", baseline, project(1.2))
        # E[L] scales throughput exactly, avoiding threshold drift from rounding.
        return .2, replace(item, feasible=not capped and baseline.fits_ram,
                           tok_per_s_gain_pct=item.tok_per_s_gain_pct if capped else 20.)
    low, scale = 1., min_scale if name.endswith("_us") else 5.
    result = project(scale)
    goal = 1.2 * baseline.tok_per_s
    if result.tok_per_s >= goal:
        for _ in range(6):
            mid = (low + scale) / 2
            trial = project(mid)
            if trial.tok_per_s >= goal:
                scale, result = mid, trial
            else:
                low = mid
    change = f"{scale - 1:+.2%}"
    action = f"{label} {value:.5g} -> {value * scale:.5g} {unit} ({change})"
    return abs(scale - 1), _proposal(name, "hardware", action, change, baseline, result)


def _siblings(spec: ModelSpec) -> tuple[tuple[str, str], ...]:
    if spec.name.startswith("Qwen4"):
        return (("moe", "shared_expert"),)
    if spec.name.startswith("Qwen3"):
        # Grouped experts fuse the gate and up projections.
        return (("q_proj", "k_proj"),)
    if spec.name.startswith("Llama"):
        return (("q_proj", "k_proj"), ("gate_proj", "up_proj"))
    return ()


def _arch_insights(profile: TargetProfile, laws: model_sim.ArchLaws) -> tuple[str, ...]:
    atom = f"{laws.atom_m}×{laws.atom_n}"
    tiers = model_sim.dtype_pair_tiers(profile)
    throughput = "Matrix throughput (TOP/s)  " + ", ".join(
        f"{codec} {tiers[codec]:.4g}" for codec in _CODECS)
    if profile.key.backend == "cpu_sme":
        return (f"CPU {profile.key.arch} uses a {atom} matrix tile.", throughput)
    if profile.tpu:
        geometry = f"TPU {profile.key.arch} uses a {atom} MXU."
    elif profile.key.arch == "apple10":
        geometry = f"Apple10 uses a {atom} atom. M=8 fills {8 / laws.atom_m:.3f}× of its rows."
    elif profile.key.arch == "apple9":
        geometry = f"Apple9 uses an {atom} SIMD-group atom."
    else:
        geometry = f"CUDA {profile.key.arch} uses a {atom} tensor core atom."
    lines = [geometry]
    if profile.key.arch == "apple10":
        lines.append("Apple10 supports w4a8 with s8×int4b→s32.")
    if laws.arch == "apple10" and laws.manual_loop_k_min == 256:
        lines.extend((
            f"G9 avoids K-loop stack spills. Use a single K call or K >= {laws.manual_loop_k_min} "
            "per manual loop call. Keep dynamic K out of the loop.",
            f"G10 requires S <= atoms // 2 and accum_ilp <= {laws.max_accum_ilp}. "
            "A 16×64 tile has four atoms and supports up to two SIMD groups.",
        ))
    staging = f"Preferred operand staging is {laws.staging_policy}."
    if laws.staging_policy == "cp_async_smem":
        staging = "CUDA requires cp_async_smem for asynchronous shared-memory staging."
    elif laws.direct_device_preferred:
        staging += " Direct loads use 0 B SRAM and 0 barriers."
    lines.append(staging)
    if laws.swizzle_rows > 0:
        lines.append(f"2D swizzle groups {laws.swizzle_rows} rows for SLC/L2 locality "
                     f"({laws.swizzle_llc_boost:.3f}× modeled cache bandwidth).")
    lines.append(throughput)
    codec = {"apple10": "w8a8", "sm89": "mxfp8", "sm90": "mxfp8", "sm100": "nvfp4"}.get(laws.arch)
    if codec:
        lines.append(f"Modeled {codec} matrix throughput is {tiers[codec] / tiers['bf16']:.2f}× BF16.")
    return tuple(lines)


def analyze_sensitivity(
    spec: ModelSpec | str, target: TargetProfile | str = "auto", *,
    m: int | None = None, ctx: int = 2048, e_l: float | None = None,
    codec_override: str | None = None, kv_codec_override: str | None = None,
    host_us: float | None = None, step_frac: float = .10, probe_fn=None,
) -> SensitivityReport:
    """Rank wall-throughput responses and simulate single changes targeting +20%."""
    start = perf_counter()
    if not isfinite(step_frac) or step_frac <= 0:
        raise ValueError("step_frac must be finite and positive")
    m = 1 if m is None else m
    e_l = 1. if e_l is None else e_l
    if isinstance(e_l, bool) or not 0 < e_l <= m:
        raise ValueError("Expected 0 < e_l <= m")
    if isinstance(spec, str):
        spec = _built(spec)
    profile = resolve_profile(target, probe_fn=probe_fn)
    token = model_sim.summary_token(spec)
    options = dict(profile=profile, m=m, ctx=ctx, e_l=e_l,
                   allow_extrapolation=m > spec.max_verify_m or ctx > spec.max_len,
                   codec_override=codec_override, kv_codec_override=kv_codec_override, host_us=host_us)
    run = partial(simulate_model, spec, _summary_token=token, **options)
    b = run()
    hardware = partial(_hardware_projection, _ModelKey(spec, token), **options)
    levers: list[LeverSensitivity] = []
    choices: list[tuple[float, BuyTwentyItem]] = []

    def limit_for(result: ModelSimReport) -> str:
        if result.m > spec.max_verify_m:
            return f" (exceeds model limit M={spec.max_verify_m})"
        if result.ctx > spec.max_len:
            return f" (exceeds model limit context={spec.max_len})"
        return ""

    def offer(change: float, item: BuyTwentyItem, limit: str) -> None:
        if limit:
            item = replace(item, action=item.action + limit, feasible=False)
        choices.append((change, item))

    def vary(name: str, value: float | None) -> None:
        if value is None:
            levers.append(_measure(name, "hardware", "unavailable", "unavailable",
                                   "No measured value", b, b))
            return
        if name == "host_us" and not value:
            levers.append(_measure(name, "hardware", 0., 100., "+100 us host gap", b, hardware(host_us=100.)))
            return

        def project(scale: float) -> ModelSimReport:
            if name == "host_us":
                return hardware(host_us=b.host_us * scale)
            if name == "e_l":
                return run(e_l=min(m, b.e_l * scale))
            return hardware(profile=_scaled(profile, name, scale))

        if name == "e_l":
            if e_l >= m:
                levers.append(LeverSensitivity(name, "algorithmic", e_l, e_l,
                                               f"capped at M={m} (requires M>{m})",
                                               0., 0., 0., 0., 0., True))
            else:
                # At fixed M, round time is constant and throughput scales exactly with E[L].
                eff_step = min(step_frac, (m - e_l) / e_l)
                new = min(m, e_l + e_l * eff_step)
                levers.append(LeverSensitivity(name, "algorithmic", e_l, new, f"+{100 * eff_step:g}%",
                                               0., b.tok_per_s * eff_step, 100 * eff_step, 1., 10., False))
            offer(*_search(name, value, b, project), limit_for(b))
            return

        new = value * (1 + step_frac)
        label = f"+{step_frac * 100:g}%"
        if name == "cache_bytes":
            new = value + max(1, round(value * step_frac))
            if profile.tpu:
                label += " vmem_bytes"
        scale = 1 + step_frac
        if name == "cache_bytes" and round(value * scale) != new:
            scale = new / value
        changed = project(scale)
        levers.append(_measure(name, "hardware", value, new, label, b, changed, step_frac))
        if name in _UNITS:
            # Both edits subtract their flat delta from the same dependent
            # duration. After an issue edit this can be less than flat drain.
            minimum = 0.
            if name in ("issue_us", "serial_drain_us") and profile.hw:
                sync = profile.hw.sync
                dependent = sync.issue_us + sync.serial_drain_us
                minimum = min(1., max(0., 1. - dependent / value + 1e-12))
            offer(*_search(name, value, b, project, minimum), limit_for(b))

    vary("dram_read_gbs", profile.dram_read_gbs)
    vary("cache_bytes", profile.tpu.vmem_bytes if profile.tpu else profile.cache_bytes)
    vary("cache_gbs", profile.tpu.vmem_gbs if profile.tpu else profile.cache_gbs)
    vary("matrix_tops", max((v for _, v in profile.matrix_tops), default=None))
    vary("alu_f32_tops", profile.alu_f32_tops)
    vary("issue_us", profile.issue_us)
    vary("serial_drain_us", profile.serial_drain_us)
    vary("host_us", b.host_us)
    vary("e_l", e_l)

    def compare(name: str, old: str | float, new: str | float, label: str, action: str,
                after: ModelSimReport, *, before: ModelSimReport = b, recommend: bool = True) -> None:
        if name == "speculative_m":
            label += limit_for(after)
        lever = _measure(name, "algorithmic", old, new, label, before, after)
        levers.append(lever)
        if recommend and lever.pct_tok_per_s > .5:
            if before is not b:
                action += f" (from {before.tok_per_s:.2f} uncalibrated tok/s)"
            offer(0., _proposal(name, "algorithmic", action, label, before, after), limit_for(after))

    if m == 1:
        widths = ((4, 2.4), (8, 2.8))
    else:
        other = 4 if m == 8 else 8
        widths = ((1, 1.), (other, min(other, e_l * other / m)))
    for width, accepted in widths:
        label = f"M={m} -> {width}, E[L]={e_l:g} -> {accepted:g}"
        after = run(m=width, e_l=accepted,
                    allow_extrapolation=width > spec.max_verify_m or ctx > spec.max_len)
        compare("speculative_m", m, width, label, "Speculative decoding " + label, after)
        if m == 1 and width == 4:
            levers.append(replace(levers[-1], name="speculative_decode_m4"))

    # Hold the simulation path fixed across each pair, including native Sparse MoE.
    generic = partial(run, use_calibrated_draft=False)
    base = generic() if b.used_calibrated_draft else b
    results = {codec: base if codec == codec_override else generic(codec_override=codec)
               for codec in _CODECS}
    # The reported native codec names the first linear layer. Experts and
    # embeddings can use other formats, unlike a uniform codec override.
    source = b.codec
    if codec_override is None and b.codec in results and results[b.codec] != base:
        source = f"native mix ({b.codec})"
    for codec, after in results.items():
        if codec != source:
            label = f"{source} -> {codec}"
            compare("weight_codec", source, codec, label, "Weight codec " + label, after, before=base)
    for old, new in _CODEC_COMPARISONS:
        if old != source:
            label = f"{old} -> {new}"
            compare("weight_codec", old, new, label, "Weight codec " + label, results[new],
                    before=results[old], recommend=False)

    laws = model_sim.arch_laws(profile)
    insights = _arch_insights(profile, laws)

    def compare_setting(name: str, field: str, old: str | bool, new: str | bool) -> None:
        # Keep the paired cost visible when the baseline already uses the faster
        # setting. Only a change from the actual setting can be offered.
        current = getattr(base, field)
        if field == "operand_staging" and current == "direct_device_l1":
            current = "direct_device"
        before = base if current == old else generic(**{field: old})
        after = base if current == new else generic(**{field: new})
        label = f"{old} -> {new}"
        if current == new:
            label += " (already enabled)"
        compare(name, old, new, label, f"{name} {label}", after, before=before,
                recommend=current == old)

    if not profile.tpu:
        compare_setting("weight_layout", "weight_layout", "col_panel64", "nt")
        if profile.key.arch == "apple10" and m >= 4:
            insights += ("For M>=4, NT measured -23.8% kernel time versus col_panel64. "
                         "The layout row estimates the whole round.",)
    if profile.key.arch == "apple10" and laws.direct_device_preferred:
        compare_setting("operand_staging", "operand_staging", "threadgroup_sram", "direct_device")
    elif laws.staging_policy == "cp_async_smem":
        compare_setting("operand_staging", "operand_staging", "direct_device", "cp_async_smem")
    if laws.swizzle_rows > 0:
        compare_setting("slc_swizzle_2d", "swizzle_2d", False, True)
    if laws.arch == "apple10" and laws.manual_loop_k_min == 256:
        compare("g9_k_loop_spill", "single call", "manual K=64",
                "single call -> manual K=64 (spill diagnostic)", "",
                generic(manual_k_loop=True, k_per_call=64),
                before=generic(manual_k_loop=False), recommend=False)
        tile_m = model_sim.matrix_tile_m(profile, m)
        compare("g10_tile_sg_ilp", "S=2, accum_ilp=1", "S=8, accum_ilp=4",
                f"{tile_m}×64 (S=2, ILP=1) -> (S=8, ILP=4) (diagnostic)", "",
                generic(simdgroups=8, accum_ilp=4),
                before=generic(simdgroups=2, accum_ilp=1), recommend=False)

    kv = "fp8" if b.kv_codec == "bf16" else "bf16"
    label = f"{b.kv_codec} -> {kv}"
    compare("kv_cache", b.kv_codec, kv, label, "KV cache " + label,
            generic(kv_codec_override=kv), before=base)
    pairs = _siblings(spec)
    siblings = ", ".join(f"{a} + {c}" for a, c in pairs)
    compare("concurrent_overlap", "serial", "concurrent", "enable sibling overlap",
            f"Serial -> concurrent ({siblings})", generic(concurrent_pairs=pairs), before=base)
    compare("elim_enc_switch_host", "baseline", "off", "zero enc_switch + host",
            f"Encoder switch {profile.enc_switch_us or 0:g} us and host {b.host_us:g} us -> 0 us",
            run(eliminate_enc_switch=True, host_us=0.))

    levers.sort(key=lambda x: -abs(x.pct_tok_per_s))
    choices.sort(key=lambda x: (not x[1].feasible, x[0] if x[1].feasible else 0., -x[1].tok_per_s_gain_pct))
    ranked = tuple(replace(item, rank=i) for i, (_, item) in enumerate(choices, 1))
    return SensitivityReport(b.model_name, b.target_sku, b.backend, b,
                             tuple(x for x in levers if x.category == "hardware"),
                             tuple(x for x in levers if x.category == "algorithmic"),
                             tuple(x for x in levers if x.name != "speculative_decode_m4"),
                             ranked, (perf_counter() - start) * 1000, insights)


sensitivity = analyze_sensitivity
