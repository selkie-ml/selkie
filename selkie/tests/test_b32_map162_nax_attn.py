"""CPU checks for speculative Metal tapes, their ABI and the synchronous episode."""
from types import SimpleNamespace
import pytest

from selkie.backends.metal4.cascade_schedule import (
    SPEC_BUCKETS, spec_private_attn_row_tile, cascade_private_attn_tiles as spec_private_attn_tiles,
)

R_MAX = max(SPEC_BUCKETS)


@pytest.mark.parametrize("group,tile", [(1, 16), (2, 8), (3, 5), (4, 4)])
@pytest.mark.parametrize("batch", [16, 32])
def test_private_attn_tile_bound(group, tile, batch):
    # Sparse MoEMSConfig currently permits groups up to three. Exercise the
    # full query tile independently of that model-specific restriction.
    c = SimpleNamespace(n_heads=2*group, kv_heads=2)
    assert spec_private_attn_row_tile(c) == tile

    # Maximize the number of tiles over all legal ragged partitions. Each
    # stream may be empty or take up to 16 of the available rows.
    best = [0] * (R_MAX + 1)
    for _ in range(batch):
        best = [max(best[r-n] + (n+tile-1)//tile for n in range(min(16, r)+1))
                for r in range(R_MAX+1)]
    for rows in SPEC_BUCKETS:
        bound = spec_private_attn_tiles(rows, batch, tile)
        # Without the per-stream cap, many singletons and one long stream
        # attain the bound. Only a 16-row tile can overprovision legal inputs.
        streams = min(rows, batch)
        counts = [1] * (streams-1) + [rows-streams+1]
        assert bound == sum((n+tile-1)//tile for n in counts)
        assert best[rows] == (streams if tile == 16 else bound)
        assert best[rows] <= bound <= rows


def test_invalid_private_attn_geometry():
    for heads, kv in ((2, 0), (3, 2), (10, 2)):
        with pytest.raises(ValueError):
            spec_private_attn_row_tile(SimpleNamespace(n_heads=heads, kv_heads=kv))
    for args in ((48, 16, 5), (16, 0, 5), (16, 32, 0)):
        with pytest.raises(ValueError):
            spec_private_attn_tiles(*args)
