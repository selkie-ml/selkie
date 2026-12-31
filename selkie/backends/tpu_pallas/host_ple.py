"""Round-scoped BF16 staging for explicitly addressed immutable host rows."""
from collections.abc import Mapping

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from ml_dtypes import bfloat16
import numpy as np

from .wipe import TpuEpisodeWiper



class HostPleTable:
    """Preload numerical shards once. Gather results expire at the round fence."""

    def __init__(self, shards, *, shard_rows, device=None):
        device = device if device is not None else jax.devices()[0]
        if device.platform not in ("cpu", "tpu") or type(shard_rows) is not int or shard_rows < 1:
            raise ValueError("expected a CPU or TPU and a positive shard size")
        self._device = device
        self.shard_rows = shard_rows
        self.sharding = None
        if device.platform == "tpu":
            mesh = Mesh(np.asarray([device]), ("chip",))
            self.sharding = NamedSharding(mesh, PartitionSpec(), memory_kind="pinned_host")
        if isinstance(shards, np.ndarray) and shards.ndim == 2:
            shards = (shards,)
        if isinstance(shards, Mapping):
            keys = sorted(shards, key=int)
            if list(map(int, keys)) != list(range(len(keys))):
                raise ValueError("expected unique, consecutive numerical shards")
            shards = tuple(shards[k] for k in keys)
        arrays = []
        for shard in shards:
            if shard.shape != (shard_rows, 128) or shard.dtype != bfloat16:
                raise ValueError("expected [shard_rows, 128] BF16 shards")
            # Immutable host RAM copy detaches any writable caller view and never
            # allocates device HBM; only the <=16 KiB gathered slot uses pinned_host.
            array = np.array(shard, copy=True)
            array.flags.writeable = False
            arrays.append(array)
        if not arrays:
            raise ValueError("empty PLE table")
        self.shards = tuple(arrays)
        self.slots = tuple(np.zeros((4, 16, 128), bfloat16) for _ in range(2))
        self._owner = TpuEpisodeWiper()
        self._used = 0

    def gather_rows(self, rows):
        rows = np.asarray(rows)
        limit = len(self.shards) * self.shard_rows
        if (rows.shape[-1:] != (16,) or rows.size not in (16, 32, 48, 64)
                or rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= limit)):
            raise ValueError("PLE row outside the logical table or staging capacity")
        if self._used >= 2:
            raise RuntimeError("both PLE staging slots busy, wipe round before reuse")
        slot = self._owner.own_host(self.slots[self._used])
        self._used += 1
        try:
            # Bounded by 64 rows. Write directly into the two scrubbed slots
            # without temporary concatenations of the immutable table.
            dest = slot.reshape(-1, 128)
            for i, row in enumerate(rows.flat):
                shard, local = divmod(int(row), self.shard_rows)
                dest[i] = self.shards[shard][local]
            shape = (*rows.shape, 128)
            active = slot[:rows.size // 16].reshape(shape)
            if self.sharding is None:
                return active
            # Reserve the full slot but transfer only the 4 KiB per active token.
            pinned = self._owner.own(jax.device_put(active, self.sharding, may_alias=False))
            return self._owner.own(jax.device_put(pinned, self._device, may_alias=False))
        except BaseException:
            self.wipe_round()
            raise

    def wipe_round(self):
        self._owner.own_host(self.slots)
        self._owner.wipe()
        self._used = 0

    def wipe_episode(self):
        self.wipe_round()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if not self._owner.quarantined:
            self.wipe_episode()
