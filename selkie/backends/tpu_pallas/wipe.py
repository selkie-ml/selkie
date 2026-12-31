"""Exclusive ownership and teardown of episode-local JAX and host arrays."""
from collections.abc import Mapping
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np


@lru_cache(maxsize=32)
def _zero(sharding):
    # Without keep_unused JAX drops the input to zeros_like *and* its donation.
    return jax.jit(jnp.zeros_like, donate_argnums=(0,), keep_unused=True,
                   out_shardings=sharding)


@jax.jit
def _device_bits(value):
    bits = value.view(np.dtype(f"u{value.dtype.itemsize}"))
    return jnp.bitwise_or.reduce(bits, axis=None, initial=0)


def verify_zero_u64(value) -> int:
    """OR the unsigned bit patterns. Only the scalar result leaves the device."""
    if isinstance(value, jax.Array):
        if getattr(value.sharding, "memory_kind", None) == "pinned_host":
            # Pinned-host buffers live in host RAM; inspect on CPU to avoid
            # XLA E1200 host-offload output layout mismatches on TPU.
            array = np.asarray(value)
            bits = array.view(np.dtype(f"u{array.dtype.itemsize}"))
            return int(np.bitwise_or.reduce(bits, axis=None, initial=0))
        # A 64-bit buffer may outlive the x64 context that created it.
        if value.dtype.itemsize == 8:
            with jax.enable_x64():
                return int(_device_bits(value).block_until_ready())
        return int(_device_bits(value).block_until_ready())
    array = np.asarray(value)
    if isinstance(value, bytes):
        array = np.frombuffer(value, np.uint8)
    bits = array.view(np.dtype(f"u{array.dtype.itemsize}"))
    return int(np.bitwise_or.reduce(bits, axis=None, initial=0))


def _buffer_pointer(value):
    try:
        return value.unsafe_buffer_pointer()
    except (RuntimeError, NotImplementedError):
        # Some device runtimes do not expose addresses to the host.
        return None


def _wipe_one(value, receipt=None):
    if receipt is None:
        receipt = _new_receipt()
    # Donation can silently copy borrowed storage and invalidate the handle.
    check_address = value.size > 0 and len(value.devices()) == 1
    address = _buffer_pointer(value) if check_address else None
    if value.dtype.itemsize == 8:
        with jax.enable_x64():
            zero = _zero(value.sharding)(value)
    else:
        zero = _zero(value.sharding)(value)
    try:
        zero.block_until_ready()
        after = _buffer_pointer(zero) if check_address else None
        checked = address is not None and after is not None
        if not value.is_deleted() or (checked and address != after):
            raise RuntimeError("JAX buffer donation did not preserve exclusive storage")
        bits = verify_zero_u64(zero)
        receipt["verify_zero_u64"] |= bits
        if bits:
            raise RuntimeError("nonzero bytes after episode wipe")
        receipt["buffers_wiped"] += 1
        receipt["bytes_wiped"] += zero.nbytes
        return checked
    finally:
        zero.delete()


def _storage_leaves(tree):
    # JAX treats unregistered mapping types as opaque leaves. Walk mapping
    # values explicitly, including wrappers nested inside registered pytrees.
    for leaf in jax.tree.leaves(tree, is_leaf=lambda x: isinstance(x, Mapping)):
        if isinstance(leaf, Mapping):
            yield from _storage_leaves(tuple(leaf.values()))
        else:
            yield leaf


def _owned_leaves(tree):
    """Pin the registered storage even if the caller replaces or releases a view."""
    leaves = []
    for leaf in _storage_leaves(tree):
        if isinstance(leaf, jax.Array):
            leaves.append(leaf)
        elif isinstance(leaf, (np.ndarray, bytearray, memoryview)):
            view = leaf.view() if isinstance(leaf, np.ndarray) else np.frombuffer(leaf, np.uint8)
            if not view.flags.writeable:
                raise ValueError("cannot own read-only host storage for episode wiping")
            leaves.append(view)
    return leaves


def _new_receipt():
    return dict(passed=False, pointer_verified=False, verify_zero_u64=0, buffers_wiped=0, bytes_wiped=0,
                host_buffers_wiped=0, host_bytes_wiped=0)


def wipe_jax_buffers(*items, host_buffers=()):
    """Fence owned pytrees, scrub each handle once, and invalidate device handles.

    Inputs must be exclusively owned, including any outputs of donated calls.
    Register the current owner, never a stale handle or immutable model weights.
    This low-level helper skips read-only static host leaves. Episode ownership
    rejects such leaves at registration.
    """
    _wipe_buffers((items, host_buffers), _new_receipt())


def _wipe_buffers(items, receipt):
    arrays, host = {}, {}
    for leaf in _storage_leaves(items):
        if isinstance(leaf, jax.Array):
            arrays[id(leaf)] = leaf
        elif isinstance(leaf, np.ndarray) and leaf.flags.writeable:
            # Ownership pins views, including repeated registrations.
            host[leaf.ctypes.data, leaf.shape, leaf.strides, leaf.itemsize] = leaf
        elif isinstance(leaf, (bytearray, memoryview)) and not memoryview(leaf).readonly:
            host[id(leaf)] = np.frombuffer(leaf, dtype=np.uint8)
    jax.block_until_ready(tuple(arrays.values()))
    failure = None
    pointers_match = True
    for value in arrays.values():
        try:
            nonempty = value.size > 0
            checked = _wipe_one(value, receipt)
            if nonempty and not checked:
                pointers_match = False
        except BaseException as exc:
            pointers_match = False
            failure = failure or exc
    # Empty and host-only wipes supply no evidence of device storage reuse.
    receipt["pointer_verified"] = pointers_match and receipt["bytes_wiped"] > 0
    for value in host.values():
        try:
            value.fill(0)
            bits = verify_zero_u64(value)
            receipt["verify_zero_u64"] |= bits
            if bits:
                raise RuntimeError("failed host staging wipe")
            receipt["host_buffers_wiped"] += 1
            receipt["host_bytes_wiped"] += value.nbytes
        except BaseException as exc:
            failure = failure or exc
    if failure is not None:
        raise failure
    receipt["passed"] = True


class TpuEpisodeWiper:
    """An executor owns one reusable wiper. Fence failures permanently retire it."""

    def __init__(self, *items, host_buffers=(), fence=None):
        self._items = _owned_leaves(items)
        self._host = _owned_leaves(host_buffers)
        self._fence = fence
        self._active = False
        self.quarantined = False
        self.last_wipe_receipt: dict | None = None

    def _check(self):
        if self.quarantined:
            raise RuntimeError("episode executor quarantined after wipe or fence failure")

    def __enter__(self):
        self._check()
        if self._active:
            raise RuntimeError("episode already active")
        self._active = True
        return self

    def own(self, item):
        self._check()
        self._items.extend(_owned_leaves(item))
        return item

    def own_host(self, item):
        self._check()
        self._host.extend(_owned_leaves(item))
        return item

    def wipe(self):
        self._check()
        self.last_wipe_receipt = _new_receipt()
        try:
            if self._fence is not None:
                self._fence()
            _wipe_buffers((self._items, self._host), self.last_wipe_receipt)
        except BaseException:
            self.quarantined = True
            raise
        self._host.clear()
        self._items.clear()
        self._active = False

    def cancel(self):
        self.wipe()

    def run_two_episode_canary(self, step_fn, state_factory):
        return _canary(self, step_fn, state_factory)

    def __exit__(self, *exc):
        if not self.quarantined and (self._active or self._items or self._host):
            self.wipe()


def run_two_episode_canary(step_fn, state_factory):
    """Compare the same synthetic step on a fresh executor and after teardown."""
    return TpuEpisodeWiper().run_two_episode_canary(step_fn, state_factory)


def _canary(executor, step_fn, state_factory):
    def run(owner):
        with owner:
            state = owner.own(state_factory())
            result = owner.own(step_fn(state))
            return jax.tree.map(lambda x: np.array(x, copy=True), result)

    fresh = run(executor)
    try:
        reused = run(executor)
        try:
            if jax.tree.structure(fresh) != jax.tree.structure(reused):
                raise AssertionError("episode output structure changed")
            leak_bytes = 0
            for x, y in zip(jax.tree.leaves(fresh), jax.tree.leaves(reused), strict=True):
                if x.shape != y.shape or x.dtype != y.dtype:
                    raise AssertionError("episode output layout changed")
                leak_bytes += int(np.count_nonzero(
                    x.ravel().view(np.uint8) != y.ravel().view(np.uint8)))
            if leak_bytes:
                raise AssertionError(f"episode canary mismatch in {leak_bytes} bytes")
            return dict(leak_bytes=leak_bytes, exact=True, passed=True)
        finally:
            wipe_jax_buffers(host_buffers=reused)
    finally:
        wipe_jax_buffers(host_buffers=fresh)
