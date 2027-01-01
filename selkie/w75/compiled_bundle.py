"""Offline whole-row weight compilation and read-only sealed bundle access."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
import stat

import numpy as np

from selkie.numeric import bf16_fence_np
from selkie.quality_uplift import kv_fwht_b64
from selkie.rl_contracts import (
    BundleTensorEntry, CompiledBundleV1, ContractValidationError, FisherRowSlabSpec,
    FP16_ENDPOINT_MAX, SUPPORTED_BUNDLE_CODECS,
    canonical_json, strict_loads_json, verify_fp16_endpoint_certificate,
)


def _safe_path(name):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name) or ".." in name:
        raise ContractValidationError("unsafe tensor name")
    return f"tensors/{name}.bin"


def _dtype(value):
    try:
        dtype = np.dtype(value)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError("invalid dtype") from exc
    if dtype.kind not in "biufc":
        raise ContractValidationError("expected primitive numeric tensor")
    return dtype


def write_compiled_bundle(bundle_dir, *, bundle_id, model_digest, tokenizer_digest, plan_digest,
                          launch_geometry_digest, tensors, slab_specs=None, codecs=None, metadata=()):
    """Create a new bundle. Publish the manifest checksum last, never overwrite a seal."""
    root = Path(bundle_dir)
    if root.is_symlink():
        raise ContractValidationError("symlink bundle")
    root.mkdir(parents=True, exist_ok=True)
    (root / "tensors").mkdir()
    entries = []
    for name, tensor in sorted(tensors.items()):
        path = _safe_path(name)
        arr = np.asarray(tensor)
        dtype = _dtype(arr.dtype)
        spec = (slab_specs or {}).get(name)
        codec = (codecs or {}).get(name, "dense")
        if codec not in SUPPORTED_BUNDLE_CODECS:
            raise ContractValidationError(f"unsupported bundle codec {codec!r}")
        logical = (spec.total_rows, spec.cols) if spec else arr.shape
        data = arr.tobytes(order="C")
        entry = BundleTensorEntry(name, path, logical, arr.shape, codec,
                                  dtype.str, len(data), hashlib.sha256(data).hexdigest(), spec)
        with (root / path).open("xb") as f:
            f.write(data)
        entries.append(entry)
    manifest = CompiledBundleV1(bundle_id, model_digest, tokenizer_digest, plan_digest,
                                launch_geometry_digest, tuple(entries), tuple(metadata))
    data = canonical_json(manifest.to_dict()).encode("ascii")
    with (root / "manifest.json").open("xb") as f:
        f.write(data)
    with (root / "bundle.sha256").open("xb") as f:
        f.write(hashlib.sha256(data).hexdigest().encode("ascii"))
    return manifest


@contextmanager
def _open_root_nofollow(path: Path):
    """Walk every ancestor component with dir_fd + O_DIRECTORY + O_NOFOLLOW to defeat parent symlinks."""
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise ContractValidationError("platform lacks O_NOFOLLOW/O_DIRECTORY support")
    parts = path.parts
    if not parts:
        raise ContractValidationError("empty bundle path")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
    if path.is_absolute():
        anchor = parts[0]
        rest = parts[1:]
    else:
        anchor = "."
        rest = parts
    for comp in rest:
        if comp in ("", ".", ".."):
            raise ContractValidationError(f"unsafe bundle path component: {comp!r}")
    try:
        cur_fd = os.open(anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK)
    except OSError as exc:
        raise ContractValidationError(f"unreadable bundle anchor: {anchor}") from exc
    try:
        for comp in rest:
            try:
                next_fd = os.open(comp, flags, dir_fd=cur_fd)
            except OSError as exc:
                raise ContractValidationError(f"symlink or unreadable ancestor in bundle: {comp}") from exc
            os.close(cur_fd)
            cur_fd = next_fd
        yield cur_fd
    finally:
        os.close(cur_fd)


@contextmanager
def _open_child(name: str, parent_fd: int, *, directory=False):
    """Open a single child name strictly below parent_fd without following symlinks."""
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise ContractValidationError("platform lacks O_NOFOLLOW/O_DIRECTORY support")
    if name in ("", ".", "..") or "/" in name or "\\" in name:
        raise ContractValidationError(f"unsafe child path: {name!r}")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if directory:
        flags |= os.O_DIRECTORY
    try:
        fd = os.open(name, flags, dir_fd=parent_fd)
        try:
            if not directory and not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ContractValidationError("expected regular file")
            yield fd
        finally:
            os.close(fd)
    except OSError as exc:
        raise ContractValidationError(f"unreadable bundle path: {name}") from exc


def _read_child(name: str, parent_fd: int, length=None):
    with _open_child(name, parent_fd) as fd:
        if length is not None and os.fstat(fd).st_size != length:
            raise ContractValidationError("incorrect file size")
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read()


class CompiledBundleReader:
    """Eagerly verify every payload with zero filesystem writes and no symlink traversal."""

    def __init__(self, bundle_dir):
        self.root = Path(bundle_dir)
        self._manifest_bytes = None
        with self._sealed_files() as (raw, folder):
            self.manifest = CompiledBundleV1.from_dict(strict_loads_json(raw))
            self._manifest_bytes = canonical_json(self.manifest.to_dict()).encode()
            if self._manifest_bytes != raw:
                raise ContractValidationError("noncanonical manifest")
            self._entries = {t.name: t for t in self.manifest.tensors}
            for entry in self.manifest.tensors:
                self._load(entry, folder)

    @contextmanager
    def _sealed_files(self):
        with _open_root_nofollow(self.root) as root_fd:
            raw = _read_child("manifest.json", root_fd)
            seal = _read_child("bundle.sha256", root_fd, 64)
            if hashlib.sha256(raw).hexdigest().encode() != seal:
                raise ContractValidationError("bundle checksum mismatch")
            if self._manifest_bytes is not None and raw != self._manifest_bytes:
                raise ContractValidationError("bundle replaced after open")
            with _open_child("tensors", root_fd, directory=True) as folder_fd:
                yield raw, folder_fd

    def _load(self, entry, folder_fd):
        if entry.rel_path != _safe_path(entry.name):
            raise ContractValidationError("unexpected tensor path")
        dtype = _dtype(entry.dtype)
        if math.prod(entry.physical_shape) * dtype.itemsize != entry.byte_length:
            raise ContractValidationError("inconsistent tensor layout")
        child_name = entry.rel_path.split("/", 1)[1]
        data = _read_child(child_name, folder_fd, entry.byte_length)
        if len(data) != entry.byte_length or hashlib.sha256(data).hexdigest() != entry.sha256:
            raise ContractValidationError("tensor checksum mismatch")
        return np.frombuffer(data, dtype=dtype).reshape(entry.physical_shape)

    def verify(self):
        with self._sealed_files() as (_, folder_fd):
            for entry in self.manifest.tensors:
                self._load(entry, folder_fd)

    def load_tensor(self, name):
        with self._sealed_files() as (_, folder_fd):
            return self._load(self._entries[name], folder_fd)


def open_compiled_bundle(bundle_dir):
    return CompiledBundleReader(bundle_dir)


def _quantize(w, bits, *, check_global_certificate=True):
    """Return codes and stored FP16 metadata. One affine map per 64 lanes."""
    groups = w.reshape(*w.shape[:-1], -1, 64)
    lo = groups.min(axis=-1)
    hi = groups.max(axis=-1)
    limit = (1 << bits) - 1
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()
            and float(lo.min()) >= -FP16_ENDPOINT_MAX and float(hi.max()) <= FP16_ENDPOINT_MAX):
        raise ContractValidationError("unsafe or nonfinite weights")
    scale = ((hi - lo) / limit).astype("<f2")
    bias = lo.astype("<f2")
    # Per-group paired endpoint certificate (always required for every quantized group).
    b32 = bias.astype(np.float32)
    s32 = scale.astype(np.float32)
    if not (np.isfinite(b32).all() and np.isfinite(s32).all() and float(s32.min()) >= 0.0):
        raise ContractValidationError("nonfinite or negative FP16 scale/bias")
    hi_ep = b32 + limit * s32
    if float(np.max(np.maximum(np.abs(b32), np.abs(hi_ep)))) > FP16_ENDPOINT_MAX:
        raise ContractValidationError("unsafe paired FP16 endpoint")
    if check_global_certificate:
        verify_fp16_endpoint_certificate(float(bias.min()), float(bias.max()), float(scale.max()), limit)
    denom = s32.copy()
    denom[denom == 0] = 1
    q = groups - b32[..., None]
    q /= denom[..., None]
    np.rint(q, out=q)
    np.clip(q, 0, limit, out=q)
    return q.astype(np.uint8), scale, bias


def _planes(q, bits):
    def plane(bit):
        packed = np.packbits(q & (1 << bit), axis=-1, bitorder="little")
        return packed.view("<u8")[..., 0]
    return tuple(plane(bit) for bit in range(bits))


def pack_q3_g64_bitplanar(w_f32):
    """Pack each group as three little-endian u64 planes and two FP16 values."""
    w = np.asarray(w_f32, np.float32)
    if not w.size or not w.ndim or w.shape[-1] % 64:
        raise ValueError("expected complete 64-channel groups")
    codes, scales, biases = _quantize(w, 3, check_global_certificate=True)
    return (*_planes(codes, 3), scales, biases)


def unpack_q3_g64_bitplanar(b0, b1, b2, scales, biases):
    if (not scales.size or scales.dtype != "<f2" or biases.dtype != "<f2"
            or biases.shape != scales.shape or scales.min() < 0
            or any(b.shape != scales.shape or b.dtype != "<u8" for b in (b0, b1, b2))):
        raise ContractValidationError("invalid Q3 planes")
    verify_fp16_endpoint_certificate(float(biases.min()), float(biases.max()), float(scales.max()), 7)
    codes = np.zeros((*scales.shape, 64), np.uint8)
    for i, b in enumerate((b0, b1, b2)):
        raw = np.ascontiguousarray(b).reshape(-1, 1).view(np.uint8)
        codes |= np.unpackbits(raw, axis=-1, bitorder="little").reshape(codes.shape) << i
    w = codes * scales.astype(np.float32)[..., None] + biases.astype(np.float32)[..., None]
    return w.reshape(*scales.shape[:-1], -1)


@dataclass(frozen=True)
class FisherRowSlabResult:
    spec: FisherRowSlabSpec
    scores: np.ndarray
    protected_rows: np.ndarray
    quantized_rows: np.ndarray
    physical_to_logical: np.ndarray
    logical_to_physical: np.ndarray
    protected_slab: np.ndarray
    quantized_slab: tuple[np.ndarray, ...]


# Materialize the fixed basis once. Batched BLAS avoids six full matrix copies.
_FWHT64 = kv_fwht_b64(np.eye(64, dtype=np.float64))


def _rotate(x):
    return (x.reshape(-1, 64) @ _FWHT64).astype(np.float32).reshape(x.shape)


def _bf16_bits(x):
    arr = np.asarray(x, np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite BF16 input")
    with np.errstate(over="ignore"):
        fenced = bf16_fence_np(arr)
    if not np.isfinite(fenced).all():
        raise ValueError("BF16 rounding overflowed to nonfinite")
    return (fenced.view(np.uint32) >> np.uint32(16)).astype("<u2")


def score_fisher_row_slabs(W, X, fisher_row_weights=None, *, target_protected_fraction=.05,
                           align_multiple=64, bits=3, rotation_kind="fwht_b64") -> FisherRowSlabResult:
    """Rank whole logical rows by Fisher-weighted mean square output error.

    Both operands use the same orthogonal basis. The protected slab stays in the
    original basis, with round-to-nearest-even BF16 storage. Candidate groups are
    checked by paired endpoints; the conservative aggregate endpoint certificate is
    enforced on the final cold slab.
    """
    w, x = np.asarray(W, np.float32), np.asarray(X, np.float32)
    if (w.ndim != 2 or x.ndim != 2 or not x.size or x.shape[1] != w.shape[1]
            or not 0 <= target_protected_fraction <= 1):
        raise ValueError("invalid calibration geometry or fraction")
    rows, cols = w.shape
    hot = int(rows * target_protected_fraction) // 64 * 64
    spec = FisherRowSlabSpec(rows, hot, cols, bits, rotation_kind, align_multiple=align_multiple)
    if rotation_kind == "fwht_b64":
        rotated, x = _rotate(w), _rotate(x)
    else:
        rotated = w
    q, scales, biases = _quantize(rotated, bits, check_global_certificate=False)
    delta = q.astype(np.float32)
    delta *= scales.astype(np.float32)[..., None]
    delta += biases.astype(np.float32)[..., None]
    delta = delta.reshape(w.shape)
    delta -= rotated
    errors = delta @ x.T
    scores = np.einsum("ij,ij->i", errors, errors) / len(x)
    if fisher_row_weights is not None:
        fisher = np.asarray(fisher_row_weights, np.float32)
        if fisher.shape != (rows,) or np.any(fisher < 0):
            raise ValueError("invalid row weights")
        scores *= fisher
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite calibration")
    mask = np.zeros(rows, bool)
    mask[np.argsort(-scores, kind="stable")[:hot]] = True
    dtype = np.uint16 if rows <= 65536 else np.int64
    protected = np.flatnonzero(mask).astype(dtype)
    cold = np.flatnonzero(~mask).astype(dtype)
    physical = np.concatenate((protected, cold))
    logical = np.empty_like(physical)
    logical[physical] = np.arange(rows, dtype=dtype)
    scales, biases = scales[cold], biases[cold]
    if cold.size:
        spec = FisherRowSlabSpec(rows, hot, cols, bits, rotation_kind,
                                 float(biases.min()), float(biases.max()), float(scales.max()),
                                 align_multiple=align_multiple)
    quantized = (*_planes(q[cold], bits), scales, biases)
    return FisherRowSlabResult(spec, scores, protected, cold, physical, logical,
                               _bf16_bits(w[protected]), quantized)


def _arrays(value):
    planes = value if isinstance(value, tuple) else (value,)
    if not planes or any(not isinstance(a, np.ndarray) or a.dtype.hasobject for a in planes):
        raise ValueError("expected numeric weight planes")
    return planes


def assert_non_aliasing(owner, tied):
    sources, targets = _arrays(owner), _arrays(tied)
    if len(sources) != len(targets) or any(np.shares_memory(a, b) for a in sources for b in targets):
        raise ValueError("invalid or aliased tied weight")


def clone_tied_weight_non_aliasing(owner):
    copies = tuple(a.copy() for a in _arrays(owner))
    tied = copies if isinstance(owner, tuple) else copies[0]
    assert_non_aliasing(owner, tied)
    return tied


def apply_pre_fwht_ffn_gauge_permutation(W_gate, W_up, W_down, row_importance=None, *,
                                         perm=None, block_size=32):
    """Move entire intermediate blocks intact before any input rotation."""
    m = W_gate.shape[0]
    if (W_gate.ndim != 2 or W_up.shape != W_gate.shape or W_down.ndim != 2
            or W_down.shape[1] != m or block_size not in (32, 64) or not m or m % block_size):
        raise ValueError("invalid FFN geometry")
    if perm is None:
        scores = np.asarray(row_importance, np.float64)
        if scores.shape != (m,) or not np.isfinite(scores).all():
            raise ValueError("expected finite row importance")
        blocks = scores.reshape(-1, block_size).sum(axis=1)
        perm = np.arange(m).reshape(-1, block_size)[np.argsort(-blocks, kind="stable")].ravel()
    perm = np.asarray(perm)
    if (perm.dtype.kind not in "iu" or perm.shape != (m,) or not np.array_equal(np.sort(perm), np.arange(m))
            or np.any(np.ptp(perm.reshape(-1, block_size) // block_size, axis=1))
            or not np.array_equal(perm % block_size, np.arange(m) % block_size)):
        raise ValueError("expected an intact block-aligned bijection")
    return W_gate[perm], W_up[perm], W_down[:, perm], perm


def verify_ffn_gauge_invariance(W_gate, W_up, W_down, W_gate_p, W_up_p, W_down_p, x, *,
                                apply_input_fwht=True):
    """Return dense max error using order-independent FP64 sums for the permuted axis."""
    inputs = np.asarray(x, np.float64).reshape(-1, W_gate.shape[1])
    if apply_input_fwht:
        inputs = kv_fwht_b64(inputs)

    def forward(gate, up, down):
        gate, up, down = (np.ascontiguousarray(a, np.float64) for a in (gate, up, down))
        if apply_input_fwht:
            gate, up = kv_fwht_b64(gate), kv_fwht_b64(up)
        g = inputs @ gate.T
        hidden = (g / (1 + np.exp(-g))) * (inputs @ up.T)
        return np.array([[math.fsum(row * h) for row in down] for h in hidden])

    a, b = forward(W_gate, W_up, W_down), forward(W_gate_p, W_up_p, W_down_p)
    return float(np.max(np.abs(a - b)))
