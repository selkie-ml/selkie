"""Pass 16 default-ON dma_slots=4 ring depth and pipelined two_stage_moe retention."""
import sys

import pytest

jax = pytest.importorskip("jax")
j = jax.numpy
shape = jax.ShapeDtypeStruct

from selkie.backends.tpu_pallas import q4_decode as dec
from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe
from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir
from selkie.tests.test_tpu_v6e_pass12 import WIDE, kernel_eqns
from selkie.tests.test_tpu_v6e_pass14 import SPECS, abstract_weights


def test_recommended_dma_slots():
    assert dec.recommended_dma_slots("v6e") == 4
    assert dec.recommended_dma_slots("v5e") == 2
    with pytest.raises(ValueError, match="v6e or v5e"):
        dec.recommended_dma_slots("unknown")


@pytest.mark.parametrize("spec", SPECS)
def test_default_dma_slots_4_export(spec):
    b = 64
    weights = abstract_weights(spec, 128)
    args = (shape((b, spec.d_model), j.float32), weights, shape((), j.int32),
            shape((spec.layers, 2, b, spec.kv_heads, 1, 1), j.float32),
            shape((spec.layers, 2, b, spec.kv_heads, 1024, 128), j.float8_e5m2))
    cfg = dec.recommended_decode_config(b, group_size=128)
    fn = dec.make_decode_burst(spec, cfg.mode, burst_steps=16, backend=cfg.backend,
                               group_size=cfg.group_size, fuse_post_qkv="split",
                               fuse_qkv_norm=True, fuse_o_residual_norm=bool(spec.experts),
                               two_stage_moe=bool(spec.experts), k_chunk=512, expert_chunk=512,
                               moe_workers=1)
    module = lower_to_tpu_mlir(fn, *args, vmem_limit_bytes=48 << 20)
    assert module.count("@tpu_custom_call") == (4 if spec.experts else 3)
    assert module.count("stablehlo.while") >= 2
    report = audit_mosaic_jaxpr(fn, *args, vmem_limit_bytes=48 << 20)
    assert report["vmem_bytes"] < 48 << 20


def test_two_stage_moe_retains_pipelined_load():
    # Live v6e-1 8L Qwen3-30B-A3B g128 confirmed pipelined 32 KiB load(c)
    # hides behind 2.5 MiB panel DMA (57.17 / 195.27 / 302.99 us/L vs
    # 62.09 / 210.37 / 316.75 us/L for resident src + _bf16_dot gather).
    spec = dec.QWEN3_30B_A3B
    w = abstract_weights(spec, 128).experts
    args = (shape((64, 2048), j.float32), w, shape((64, 8), j.int32),
            shape((64, 8), j.float32), shape((), j.int32))

    def run(x, weights, ids, p, layer):
        return moe.ragged_gmm_moe(x, weights, ids, p, layer_idx=layer, q4_decode=WIDE, k_chunk=512,
                                   two_stage_moe=True, moe_workers=1, dma_slots=4)

    eqns = kernel_eqns(run, *args)
    assert sum(e.primitive.name == "dma_start" for e in eqns) == 2 * 4 + 2


def test_no_torch_or_mlx():
    assert "torch" not in sys.modules and "mlx" not in sys.modules
