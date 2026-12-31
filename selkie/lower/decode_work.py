"""Static contraction counts and region-local I/O floors for bounded decoders."""
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod

from ..contracts import require
from ..dsl import _tensor_bytes
from ..ir import ModelSpec, WeightSpec
from ..model_sim import weight_nbytes
from ..ops import OpKind
from .fusion import FusedOp
from .io_floor import (
    ClassicalGemm, IOAccess, IOFloor, QuantizedGemm, attention_io_floor, compute_io_floor,
    quantized_gemm_io_floor,
)


@dataclass(frozen=True, slots=True)
class AttentionWork:
    """A shared QK score costs one dot per pair, a scalar loop costs HD dots."""
    shared_scores: bool = True
    # Padded [batch, KV heads, folded query rows, key rows], if tiled.
    padded_shape: tuple[int, int, int, int] | None = None

    def issued_flops(self, terms: int, head_dim: int) -> int:
        if self.padded_shape is not None:
            terms = prod(self.padded_shape) * head_dim
        return 2 * ((1 if self.shared_scores else head_dim) + 1) * terms


def folded_attention_work(*, batch: int, m: int, heads: int, kv: int, length: int,
                          tile: int, tile_q: int, tile_kv: int) -> AttentionWork:
    """Mirror the BF16 Pallas grid with explicit query and KV schedule caps."""
    require(min(batch, m, heads, kv, length, tile_q, tile_kv) > 0 and heads % kv == 0
            and tile in (128, 256) and tile_q % 8 == 0 and tile_kv % 128 == 0,
            "invalid folded attention geometry")
    rows = m * (heads // kv)
    bq = min(rows + -rows % 8, tile // 2, 128, tile_q)
    return AttentionWork(padded_shape=(batch, kv, rows + -rows % bq, length + -length % tile_kv))


def decoder_operand_bytes(model: ModelSpec) -> dict[str, int]:
    """Logical data ports before arena coloring, excluding backend control blocks."""
    sizes = {t.name: _tensor_bytes(t) for op in model.ops for t in op.outputs}
    sizes.update((s.name, s.nbytes) for s in model.state_slots)
    sizes["tokens"] = 4 * model.max_batch * model.max_verify_m
    return sizes


def region_io_floor(region: FusedOp, weights: Mapping[str, WeightSpec], sizes: Mapping[str, int],
                    max_len: int, fast: int) -> IOFloor:
    """Estimate one region's external data, excluding internal edges and workspace."""
    first = region.ops[0]
    attrs = dict(first.attrs)
    if (len(region.ops) == 1 and first.op is OpKind.GQAAttention
            and attrs["kv_codec"] == "bf16"):
        batch, m = first.outputs[0].shape[:2]
        return attention_io_floor(
            batch=batch, query_len=m, past_len=max(0, max_len - m), n_q_heads=attrs["H"],
            n_kv_heads=attrs["KV"], head_dim_k=attrs["HD"], head_dim_v=attrs["HD"],
            window_size=attrs["window"] or None, fast_memory_bytes=fast, certified=False)

    gemm = None
    if first.op is OpKind.Linear and first.weights:
        shape = first.outputs[0].shape
        w = weights[first.weights[0]]
        m, n, k = prod(shape[:-1]), shape[-1], w.shape[-1]
        if (len(region.ops) == len(first.weights) == len(first.outputs) == 1
                and w.codec == "q4_g64" and first.outputs[0].dtype == "bf16"):
            # Affine groups carry both a scale and a bias.
            bits = 32 if w.scale_dtype in ("float16", "fp16") else 64
            return quantized_gemm_io_floor(QuantizedGemm(m, n, k, 2, 2, 4, 64, bits),
                                           fast_memory_bytes=fast, certified=False)
        if w.codec == "bf16":
            if region.pattern == "fanout_linear":
                n = sum(t.shape[-1] for t in region.outputs)
            gemm = ClassicalGemm(m, n, k, 2)

    ports = [IOAccess(name, 0, 0, sizes[name], "read")
             for name in region.inputs + region.state_reads if name in sizes]
    for name in region.weights:
        w = weights[name]
        while w.tied_to:
            w = weights[w.tied_to]
        size = weight_nbytes(w)
        if first.op is OpKind.EmbeddingLookup:
            size = min(size, _tensor_bytes(first.outputs[0]))
        ports.append(IOAccess(w.name, 0, 0, size, "read"))
    ports.extend(IOAccess(t.name, 0, 0, _tensor_bytes(t), "write") for t in region.outputs)
    for name in region.state_writes:
        size = sizes[name]
        if first.op is OpKind.TreeVerifyCommit:
            size = size * first.outputs[0].shape[-1] // max_len
        ports.append(IOAccess(name, 0, 0, size, "write"))

    return compute_io_floor(tuple(ports), fast_memory_bytes=fast, gemm=gemm, certified=False)
