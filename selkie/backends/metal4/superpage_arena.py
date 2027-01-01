"""Expert-major storage for Sparse MoE and Qwen4 MoE weights.

Live Stage-1 on M5 Ultra (AGXMetalG17X, Darwin 27.3.0) showed that Metal
does not preserve 2 MiB VA alignment. Even posix_memalign(2 MiB) followed
by newBufferWithBytesNoCopy gave mod2M=524288. MMU Limiter tracked raw
LLC-miss bandwidth (~0.044%/(GB/s)). Apple10 therefore skips repacking.

The same layout can serve va_preserves_superpage=True targets such as
NVIDIA SM80–100 (2 MiB) or TPU HBM when the hardware solver recommends it.
The allocator on each target remains responsible for base VA alignment.
"""
from dataclasses import dataclass, replace
from math import prod
from typing import Mapping

import numpy as np

from ...lower.hw_solver import select_superpage_arena
from ...representation_contracts import TranslationHierarchy, validate_translation_hierarchy

METAL_LIVE_NEGATIVE_RECEIPT = dict(device="M5 Ultra", gpu="AGXMetalG17X",
                                   mod2M=524288, superpage_bytes=2 << 20,
                                   va_preserves_superpage=False, eta_nt_credit=None)


def _dtype(name):
    return np.dtype("uint16" if name in ("bf16", "bfloat16") else name)


@dataclass(frozen=True, slots=True)
class ExpertLayoutDesc:
    """Each entry gives the name, storage dtype and shape *without* the expert axis."""
    name: str
    n_experts: int
    entries: tuple[tuple[str, str, tuple[int, ...]], ...]
    align_bytes: int = 16

    def __post_init__(self):
        if type(self.n_experts) is not int or self.n_experts < 1:
            raise ValueError("expected a positive expert count")
        a = self.align_bytes
        if type(a) is not int or a < 1 or a & (a - 1):
            raise ValueError("align_bytes must be a positive power of two")
        entries = tuple((key, dtype, tuple(shape)) for key, dtype, shape in self.entries)
        if not entries or len({key for key, _, _ in entries}) != len(entries):
            raise ValueError("expected a nonempty layout with unique names")
        for key, dtype, shape in entries:
            if not isinstance(key, str) or not key or not isinstance(dtype, str):
                raise ValueError("expected a name and storage dtype")
            if _dtype(dtype).kind not in "uif" or any(type(n) is not int or n < 1 for n in shape):
                raise ValueError(f"invalid storage dtype or dimensions for {key}")
        object.__setattr__(self, "entries", entries)


def mixed_expert_layout(config, *, layer: int = 0) -> ExpertLayoutDesc:
    """Layer-local names from Sparse MoE's weight specs, including NVFP4 global scales."""
    d, f = config.d_model, config.expert_dim
    nv = layer < getattr(config, "mxfp8_start_layer", 1)
    entries = []
    for key, rows, k in (("gate", 2 * f, d), ("down", d, f)):
        if k % (16 if nv else 32):
            raise ValueError("incomplete Sparse MoE quantization group")
        entries.append((key + "_w", "uint32", (rows, k // (8 if nv else 4))))
        entries.append((key + "_s", "uint8", (rows, k // (16 if nv else 32))))
        if nv:
            entries.append((key + "_g", "float32", ()))
    return ExpertLayoutDesc("sparse_moe", config.n_experts, tuple(entries))


def qwen4_expert_layout(n_experts, gu_w_shape, gu_s_shape, dn_w_shape, dn_s_shape, *,
                        weight_dtype="uint32", scale_dtype="float16", include_biases=False,
                        align_bytes=16) -> ExpertLayoutDesc:
    """Per-expert gate/up and down panels. Native Q4 biases share each scale shape."""
    entries = []
    for key, w, s in (("gu", gu_w_shape, gu_s_shape), ("dn", dn_w_shape, dn_s_shape)):
        entries.extend(((key + "_w", weight_dtype, w), (key + "_s", scale_dtype, s)))
        if include_biases:
            entries.append((key + "_b", scale_dtype, s))
    return ExpertLayoutDesc("qwen4", n_experts, tuple(entries), align_bytes)


@dataclass(frozen=True, slots=True)
class InterleavedSlabPlan:
    """Offsets are (byte offset within an expert, unpadded byte length).

    expert_aligned_bytes rounds the combined payload once. expert_stride also
    accounts for gaps between entries. Neither is rounded to a superpage.
    """
    total_bytes: int
    superpage_bytes: int
    expert_stride: int
    offsets: dict[str, tuple[int, int]]
    expert_aligned_bytes: int
    enabled: bool
    rationale: str


@dataclass(frozen=True, slots=True)
class SuperpageEligibility:
    enabled: bool
    supported: bool
    superpage_bytes: int | None
    va_remainder: int | None
    rationale: str
    fallback: str | None = None
    eta_nt_credit: float | None = None


def select_superpage_arena_for_translation(layout, *, profile_or_hw=None,
                                           translation: TranslationHierarchy | None = None,
                                           gpu_address: int | None = None,
                                           force_enable: bool = False) -> SuperpageEligibility:
    plan = _base_plan(layout, profile_or_hw)
    return _eligibility(plan, profile_or_hw, translation, gpu_address, force_enable)


def _eligibility(plan, profile_or_hw, translation, gpu_address, force_enable):
    if translation is None:
        page, supported, reason = plan.superpage_bytes, plan.enabled, plan.rationale
    else:
        validate_translation_hierarchy(translation)
        page = translation.superpage_bytes
        supported = bool(page and translation.engine != "metal"
                         and translation.va_preserves_superpage is True)
        reason = ("Target preserves superpage VA" if supported else
                  "Metal VA preservation unsupported (M5 Ultra mod2M=524288)"
                  if translation.engine == "metal" else "No verified superpage VA preservation")
        if supported and len(plan.offsets) < 2:
            supported, reason = False, "Pooling requires at least two buffers"
        elif supported and plan.total_bytes < page:
            supported, reason = False, "Combined allocation is smaller than one superpage"
        elif supported and profile_or_hw is not None:
            if not plan.enabled:
                supported, reason = False, plan.rationale
            elif plan.superpage_bytes != page:
                supported, reason = False, "Superpage size disagrees with hardware profile"
    remainder = None
    if gpu_address is not None and page:
        remainder = va_alignment_report(gpu_address, page)["mod_superpage"]
        if remainder:
            supported, reason = False, f"GPU VA remainder {remainder} bytes"
    # An explicit packing preference cannot override a negative mapping receipt.
    if force_enable and supported:
        reason = f"Explicit packing requested ({reason})"
    return SuperpageEligibility(supported, supported, page, remainder, reason,
                                None if supported else "independent_16k_buffers")


def plan_superpage_arena(layout: ExpertLayoutDesc, profile_or_hw=None, *,
                         force_enable=False, translation: TranslationHierarchy | None = None,
                         gpu_address: int | None = None) -> InterleavedSlabPlan:
    """Compute geometry even when the target declines repacking."""
    plan = _base_plan(layout, profile_or_hw)
    if translation is not None or gpu_address is not None:
        decision = _eligibility(plan, profile_or_hw, translation, gpu_address, force_enable)
        return replace(plan, enabled=decision.enabled, superpage_bytes=decision.superpage_bytes or 0,
                       rationale=decision.rationale)
    if force_enable:
        return replace(plan, enabled=True, rationale=f"Explicit packing requested ({plan.rationale})")
    return plan


def _base_plan(layout, profile_or_hw):
    a = layout.align_bytes

    def aligned(size):
        return (size + a - 1) // a * a

    offsets = {}
    stride = payload = 0
    for key, dtype, shape in layout.entries:
        size = prod(shape) * _dtype(dtype).itemsize
        offsets[key] = stride, size
        payload += size
        stride += aligned(size)
    total = layout.n_experts * stride
    enabled, page, reason = False, 0, "No target supplied"
    if profile_or_hw is not None:
        decision = select_superpage_arena(profile_or_hw, n_buffers=len(offsets), total_bytes=total)
        enabled, page, reason = decision.enabled, decision.superpage_bytes, decision.rationale
    return InterleavedSlabPlan(total, page, stride, offsets, aligned(payload), enabled, reason)


def _validate_tensors(tensors, layout):
    expected_keys = {key for key, _, _ in layout.entries}
    extra = sorted(set(tensors) - expected_keys)
    missing = sorted(expected_keys - set(tensors))
    if missing or extra:
        raise ValueError(f"tensor keys mismatch (missing={missing}, unexpected={extra})")
    for key, dtype, shape in layout.entries:
        source = tensors[key]
        expected = (layout.n_experts, *shape)
        if source.shape != expected or source.dtype != _dtype(dtype):
            raise ValueError(f"{key} requires {_dtype(dtype)} {expected}")


def _write_slab(slab, tensors, layout, plan):
    _validate_tensors(tensors, layout)
    rows = slab.reshape(layout.n_experts, plan.expert_stride)
    end = 0
    for key, dtype, shape in layout.entries:
        source = tensors[key]
        expected = (layout.n_experts, *shape)
        start, size = plan.offsets[key]
        rows[:, end:start] = 0
        end = start + size
        rows[:, start:end].view(source.dtype).reshape(expected)[:] = source
    rows[:, end:] = 0


def pack_interleaved_slab(tensors: Mapping[str, np.ndarray], layout: ExpertLayoutDesc, *,
                          align_bytes=16) -> tuple[np.ndarray, InterleavedSlabPlan]:
    """Pack explicitly on CPU. A nondefault alignment overrides the layout."""
    if align_bytes != 16:
        layout = replace(layout, align_bytes=align_bytes)
    plan = plan_superpage_arena(layout, force_enable=True)
    slab = np.empty(plan.total_bytes, dtype=np.uint8)
    _write_slab(slab, tensors, layout, plan)
    return slab, plan


def unpack_interleaved_slab(slab: np.ndarray, layout: ExpertLayoutDesc,
                            plan: InterleavedSlabPlan) -> dict[str, np.ndarray]:
    """Recover independent C-order arrays, preserving BF16 as raw uint16 bits."""
    if slab.dtype != np.uint8 or slab.shape != (plan.total_bytes,):
        raise ValueError("expected a flat uint8 slab matching the planned byte size")
    rows = slab.reshape(layout.n_experts, plan.expert_stride)
    tensors = {}
    for key, dtype, shape in layout.entries:
        start, size = plan.offsets[key]
        field = rows[:, start:start + size].copy()
        tensors[key] = field.view(_dtype(dtype)).reshape(layout.n_experts, *shape)
    return tensors


def va_alignment_report(gpu_address: int, superpage_bytes: int = 2 << 20) -> dict:
    """Report observed GPU VA alignment independently of host alignment."""
    if gpu_address < 0 or superpage_bytes <= 0:
        raise ValueError("expected a nonnegative GPU address and positive page size")
    remainder = gpu_address % superpage_bytes
    return dict(mod_16k=gpu_address % (16 << 10), mod_superpage=remainder,
                is_superpage_aligned=remainder == 0)


def allocate_metal_superpage_slab(runner, tensors, layout, *, profile_or_hw=None):
    """Return (sealed WeightBuffer, plan) or (None, plan) without packing if disabled."""
    plan = plan_superpage_arena(layout, profile_or_hw)
    if not plan.enabled:
        return None, plan
    _validate_tensors(tensors, layout)
    allocate = getattr(getattr(runner, "ext", None), "alloc_weight_buffer", None)
    if allocate is None:
        raise RuntimeError("Metal allocation requires runner.ext.alloc_weight_buffer")
    buffer = allocate(plan.total_bytes)
    # Fill shared storage directly and end every writable export before sealing.
    buf_view = None
    try:
        with memoryview(buffer) as view:
            buf_view = np.frombuffer(view, dtype=np.uint8)
            _write_slab(buf_view, tensors, layout, plan)
            del buf_view
            buf_view = None
        buffer.seal()
    except BaseException:
        if buf_view is not None:
            buf_view.fill(0)
            del buf_view
            buf_view = None
        with memoryview(buffer) as view:
            arr = np.frombuffer(view, dtype=np.uint8)
            arr.fill(0)
            del arr
        raise
    return buffer, plan
