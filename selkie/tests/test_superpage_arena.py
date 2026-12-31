"""CPU-only checks of the physical expert layout and Metal allocation gate."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.metal4.superpage_arena import (
    ExpertLayoutDesc, allocate_metal_superpage_slab, mixed_expert_layout,
    pack_interleaved_slab, plan_superpage_arena, qwen4_expert_layout,
    unpack_interleaved_slab, va_alignment_report,
)
from selkie.target import SYNTHETIC_M5U_PROFILE


def _weights(layout):
    rng = np.random.default_rng(123)
    tensors = {}
    for key, dtype, shape in layout.entries:
        array = np.empty((layout.n_experts, *shape), "uint16" if dtype == "bfloat16" else dtype)
        array.view("uint8")[:] = np.frombuffer(rng.bytes(array.nbytes), "uint8").reshape(
            array.view("uint8").shape)
        tensors[key] = array[::-1]  # Exercise noncontiguous input and arbitrary payload bits.
    return tensors


@pytest.mark.parametrize("layout", [
    mixed_expert_layout(SimpleNamespace(d_model=256, expert_dim=128, n_experts=8)),
    qwen4_expert_layout(3, (4, 8), (4, 1), (2, 8), (2, 1), include_biases=True),
    ExpertLayoutDesc("mixed", 3, (("a", "uint8", (3,)), ("b", "bfloat16", (5,)),
                                  ("c", "uint32", (2, 1)), ("d", "float32", ()))),
])
@pytest.mark.parametrize("alignment", [1, 16, 32])
def test_interleaved_slab(layout, alignment):
    tensors = _weights(layout)
    slab, plan = pack_interleaved_slab(tensors, layout, align_bytes=alignment)
    rows = slab.reshape(layout.n_experts, plan.expert_stride)
    assert plan.total_bytes == slab.nbytes == layout.n_experts * plan.expert_stride
    expected_offset = 0
    for key, source in tensors.items():
        offset, size = plan.offsets[key]
        assert (offset, size) == (expected_offset, source.nbytes // layout.n_experts)
        assert rows[:, offset:offset + size].tobytes() == source.tobytes()
        expected_offset += (size + alignment - 1) // alignment * alignment
        assert not rows[:, offset + size:expected_offset].any()
    assert plan.expert_stride == expected_offset
    recovered = unpack_interleaved_slab(slab, layout, plan)
    for key, actual in recovered.items():
        expected = tensors[key]
        assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype)
        assert actual.tobytes() == expected.tobytes()


def test_mixed_expert_layout_scale_groups():
    config = SimpleNamespace(n_experts=4, expert_dim=128, d_model=256, mxfp8_start_layer=1)
    for layer, group in enumerate((16, 32)):
        layout = mixed_expert_layout(config, layer=layer)
        entries = {name: shape for name, _, shape in layout.entries}
        assert entries["gate_s"] == (256, 256 // group)
        assert entries["down_s"] == (256, 128 // group)
        assert ("gate_g" in entries) == (layer == 0)


def test_allocation_gate_and_seal():
    class Buffer(bytearray):
        sealed = False

        def seal(self):
            self.append(0)  # Fails if a writable memoryview or ndarray is still alive.
            self.pop()
            self.sealed = True

    sizes = []

    def allocate(size):
        sizes.append(size)
        return Buffer(size)

    runner = SimpleNamespace(ext=SimpleNamespace(alloc_weight_buffer=allocate))
    layout = qwen4_expert_layout(4, (128, 1024), (128, 128), (64, 1024), (64, 128))
    for target in (None, SYNTHETIC_M5U_PROFILE):
        buf, plan = allocate_metal_superpage_slab(runner, {}, layout, profile_or_hw=target)
        assert buf is None and not plan.enabled and not sizes
        assert plan_superpage_arena(layout, target, force_enable=True).enabled

    hw = SYNTHETIC_M5U_PROFILE.knowledge
    hw = replace(hw, memory=replace(hw.memory, superpage_bytes=2 << 20,
                                    va_preserves_superpage=True, mmu_tlb_sensitive=True))
    tensors = _weights(layout)
    buf, plan = allocate_metal_superpage_slab(runner, tensors, layout, profile_or_hw=hw)
    assert plan.enabled and plan.superpage_bytes == 2 << 20
    assert buf.sealed and sizes == [plan.total_bytes]
    assert buf == pack_interleaved_slab(tensors, layout)[0].tobytes()
    with pytest.raises(RuntimeError, match="alloc_weight_buffer"):
        allocate_metal_superpage_slab(None, tensors, layout, profile_or_hw=hw)


def test_observed_va_and_rejected_storage():
    assert va_alignment_report((2 << 20) + 524288) == {
        "mod_16k": 0, "mod_superpage": 524288, "is_superpage_aligned": False,
    }
    assert va_alignment_report(2 << 20)["is_superpage_aligned"]
    layout = ExpertLayoutDesc("bf16", 2, (("a", "bfloat16", (5,)),))
    for wrong in (np.zeros((2, 5), "float16"), np.zeros((5, 2), "uint16")):
        with pytest.raises(ValueError, match="uint16"):
            pack_interleaved_slab({"a": wrong}, layout)
    with pytest.raises(ValueError, match="align_bytes"):
        replace(layout, align_bytes=0)
    with pytest.raises(ValueError, match="unique"):
        replace(layout, entries=layout.entries * 2)
