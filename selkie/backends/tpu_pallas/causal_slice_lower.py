"""Static Pallas grids with runtime scalar-prefetched row and expert guards."""
from dataclasses import dataclass
from math import gcd
from numbers import Integral

from ...contracts import require
from ...dsl import WorkWindow


@dataclass(frozen=True, slots=True)
class PallasWorkWindow:
    arch: str
    bucket_m: int
    tile_m: int
    experts: int
    # Fixed-length uint32 payload. Varying values must be operands, never
    # Python constants captured by a compiled kernel.
    metadata: tuple[int, ...]

    @property
    def grid(self):
        return ((self.bucket_m + self.tile_m - 1) // self.tile_m, self.experts)

    @property
    def compile_key(self):
        return self.arch, self.bucket_m, self.tile_m, self.experts

    def scalar_operand(self):
        """Pass this fixed-shape array to pallas_call, outside the compiled closure."""
        import numpy as np

        return np.asarray(self.metadata, dtype=np.uint32)

    def row_active(self, scalars, row):
        """Use on padded edge lanes before arithmetic, including holes in a tile."""
        start = 2 + (self.experts + 31) // 32 + self.grid[0]
        if isinstance(row, Integral):
            word = scalars[start + int(row) // 32]
            if isinstance(word, Integral):
                return (int(word) >> (int(row) % 32)) & 1 != 0
        from jax import lax
        import jax.numpy as jnp
        import numpy as np

        if isinstance(scalars, (tuple, np.ndarray)):
            scalars = jnp.asarray(scalars, jnp.uint32)
        row_i32 = jnp.asarray(row, jnp.int32)
        index = lax.shift_right_logical(row_i32, jnp.int32(5))
        shift = (row_i32 & jnp.int32(31)).astype(jnp.uint32)
        word = scalars[start + index]
        return (lax.shift_right_logical(word, shift) & jnp.uint32(1)) != 0

    def row_mask_bits(self, scalars, tile):
        """Expand packed row bits with scalar-only SMEM reads, even across words."""
        import jax.numpy as jnp

        start = 2 + (self.experts + 31) // 32 + self.grid[0]
        # Read at literal SMEM offsets. Select the appropriate scalar in the
        # program, never gather an array of row-dependent indices from SMEM.
        words = tuple(scalars[i] for i in range(start, len(self.metadata)))
        tile = jnp.asarray(tile, jnp.int32)
        # Each group fits in a single word at every possible tile alignment.
        width = gcd(self.tile_m, 32)
        lanes = jnp.arange(width, dtype=jnp.int32).astype(jnp.uint32)
        groups = []
        for offset in range(0, self.tile_m, width):
            bits = jnp.uint32(0)
            for i in range(self.grid[0]):
                index, shift = divmod(i * self.tile_m + offset, 32)
                word = jnp.asarray(words[index], jnp.uint32)
                bits = jnp.where(tile == i, word >> jnp.uint32(shift), bits)
            groups.append((bits >> lanes) & jnp.uint32(1))
        return jnp.concatenate(groups)

    def row_mask(self, scalars, tile):
        return self.row_mask_bits(scalars, tile) != 0

    def grid_spec(self, **kwargs):
        from jax.experimental.pallas import tpu as pltpu

        return pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, grid=self.grid, **kwargs)

    def issue_dma(self, tile: int, expert: int) -> bool:
        require(0 <= tile < self.grid[0] and 0 <= expert < self.experts, "invalid grid index")
        lo, hi, *words = self.metadata
        return bool(lo <= tile < hi and words[expert // 32] >> (expert % 32) & 1
                    and words[(self.experts + 31) // 32 + tile])

    def guarded_dma(self, scalars, tile, expert, source, scratch, semaphore, *, zero_fill: bool = False):
        """Pallas kernel hook for explicit HBM refs. Guard both DMA phases.

        Return the uniform predicate for the matching compute guard. Inactive
        owners must publish initialized neutral output, never stale scratch.
        """
        from jax import lax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        tile_i32 = jnp.asarray(tile, jnp.int32)
        tile_u32 = tile_i32.astype(jnp.uint32)
        expert_i32 = jnp.asarray(expert, jnp.int32)
        word_idx = lax.shift_right_logical(expert_i32, jnp.int32(5))
        bit_shift = (expert_i32 & jnp.int32(31)).astype(jnp.uint32)
        selected = lax.shift_right_logical(scalars[2 + word_idx], bit_shift) & jnp.uint32(1)
        active = ((tile_u32 >= scalars[0]) & (tile_u32 < scalars[1]) & (selected != 0)
                  & (scalars[2 + (self.experts + 31) // 32 + tile_i32] != 0))

        @pl.when(active)
        def copy():
            dma = pltpu.make_async_copy(source, scratch, semaphore)
            dma.start()
            dma.wait()

        if zero_fill:
            @pl.when(~active)
            def clear():
                scratch[...] = jnp.zeros(scratch.shape, scratch.dtype)

        return active


def guarded_copy(window: PallasWorkWindow, scalars, source, *, interpret=False):
    """Exercise guarded DMA with one full HBM tile per (tile, expert) owner."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    shape = (window.tile_m, 128)
    require(source.shape == (*window.grid, *shape), "expected padded tile and expert planes")
    require(scalars.shape == (len(window.metadata),) and scalars.dtype == jnp.uint32,
            "expected uint32 work window metadata")

    def kernel(meta, src, out, scratch, sem):
        tile, expert = pl.program_id(0), pl.program_id(1)
        # A skipped zero fill must be observable independently of the row mask.
        scratch[...] = jnp.ones(shape, scratch.dtype)
        active = window.guarded_dma(meta, tile, expert, src.at[tile, expert], scratch, sem,
                                    zero_fill=True)
        # Mosaic cannot shape-cast a rank-one predicate into a column.
        bits = window.row_mask_bits(meta, tile)
        rows = jnp.broadcast_to(((~active).astype(jnp.uint32) | bits)[:, None], shape)
        out[...] = jnp.where(rows != 0, scratch[...], jnp.zeros(shape, scratch.dtype))

    grid = window.grid_spec(
        in_specs=(pl.BlockSpec(memory_space=pl.ANY),),
        out_specs=pl.BlockSpec((None, None, *shape), lambda i, j, meta: (i, j, 0, 0)),
        scratch_shapes=(pltpu.VMEM(shape, source.dtype), pltpu.SemaphoreType.DMA))
    return pl.pallas_call(
        kernel, name="guarded_copy", grid_spec=grid, interpret=interpret,
        out_shape=jax.ShapeDtypeStruct(source.shape, source.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
    )(scalars, source)


def lower_pallas_work_window(window: WorkWindow, *, arch: str, bucket_m: int,
                             tile_m: int = 128, experts: int = 1,
                             expert_mask: int | None = None) -> PallasWorkWindow:
    require(arch in ("v5e", "v6e") and 0 <= window.lo <= window.hi <= bucket_m
            and all(type(n) is int and n > 0 for n in (tile_m, experts, bucket_m))
            and tile_m % 8 == 0,
            "invalid Pallas bucket")
    if expert_mask is None:
        expert_mask = (1 << experts) - 1 if window.expert_mask is None else window.expert_mask
    require(type(expert_mask) is int and 0 <= expert_mask < 1 << experts, "invalid expert mask")
    words = tuple((expert_mask >> offset) & 0xffffffff for offset in range(0, experts, 32))
    tiles = tuple(int(bool(window.mask >> row & ((1 << tile_m) - 1)))
                  for row in range(0, bucket_m, tile_m))
    # Row masks also guard partial tiles and non-contiguous tree rows before
    # arithmetic. Edge DMA requires a padded initialized bucket.
    padded = len(tiles) * tile_m
    rows = tuple((window.mask >> offset) & 0xffffffff for offset in range(0, padded, 32))
    hi = (window.hi + tile_m - 1) // tile_m
    metadata = (window.lo // tile_m, hi, *words, *tiles, *rows)
    return PallasWorkWindow(arch, bucket_m, tile_m, experts, metadata)
