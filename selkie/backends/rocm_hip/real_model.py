"""Read-only BF16 checkpoint streaming and fixed-length greedy HIP Graph runs."""

from __future__ import annotations

import json
import math
import mmap
import os
import struct
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ...weight_residency import (
    QuantizedResidencyPlanner, WeightResidencyCandidate, WeightUse, direct_packed,
)
from .graph_runner import LiveHipGraphDriver, capture_guarded_loop, validate_q4_arguments
from .kernels import CODECS, selections

try:
    from ...representation_contracts import (Q4LaunchV1, canonical_q4_launch, digest_json,
                                              moe_group_workspace_bytes, q4_binding_digest, q4_default_hint, Q4_TILES)
except ModuleNotFoundError as error:
    # The frozen standalone Wave 66 archive omits Wave 69 wire contracts.
    if error.name != "selkie.representation_contracts":
        raise
    Q4LaunchV1 = None

try:
    from ...lower.w71c_binding import (
        W71BindingConfig, bind_dense_q4_launch, bind_flash_decode_launch,
        bind_moe_grouped_launch, resolve_cu_count, verify_bf16_pack_finite_endpoints,
    )
except ModuleNotFoundError as error:
    if error.name not in ("selkie.lower.w71c_binding", "selkie.lower.launch_geometry",
                          "selkie.representation_contracts"):
        raise
    W71BindingConfig = None

try:
    from ...lower.batch_regime_solver import BatchRegimeSolver, RegimeQuery, calibrated_backend_caps, gfx942_caps
except ModuleNotFoundError as error:
    # stage_open ships the wire contracts without the offline solver.
    if error.name not in ("selkie.lower.batch_regime_solver", "selkie.representation_contracts",
                          "selkie.lower.io_floor", "selkie.lower.kink_detector"):
        raise
    BatchRegimeSolver = None

ROOT = Path(os.environ.get("SELKIE_HF_MODELS_DIR", os.path.expanduser("~/hf_models")))
HBM_GBS = 4524.866499920121
STEPS, WARMUP = 64, 20
CHECKS = (0, 1, 2, 4)


def resolve_models_root(models_root=None, *, model_folder: str | None = None) -> Path:
    if models_root is not None:
        return Path(models_root)
    configured = os.getenv("SELKIE_HF_MODELS_ROOT") or os.getenv("HF_MODELS_ROOT")
    if configured:
        return Path(configured)
    local = Path("/var/tmp/hf_models")
    if local.is_dir():
        if model_folder is not None:
            if (local / model_folder).is_dir():
                return local
        elif any(local.iterdir()):
            return local
    return ROOT


@dataclass(frozen=True)
class Shape:
    folder: str
    layers: int
    d: int
    f: int
    kv: int
    vocab: int
    eps: float = 1e-6
    theta: float = 1000000.0
    qk_norm: bool = True
    experts: int = 0
    top: int = 0
    heads: int = 32
    hd: int = 128


MODELS = {
    "Llama-3-8B": Shape("NousResearch__Meta-Llama-3-8B", 32, 4096, 14336, 8, 128256, 1e-5, 500000, False),
    "Qwen3-8B": Shape("Qwen__Qwen3-8B", 36, 4096, 12288, 8, 151936),
    "Qwen3-30B-A3B": Shape("Qwen__Qwen3-30B-A3B", 48, 2048, 768, 4, 151936, experts=128, top=8),
}
_QWEN = [785, 1376, 9423, 315, 264, 1099, 11320, 4771, 369, 3078, 460, 46719, 47116, 374]
# Public vLLM 0.32.1 greedy fingerprints. Keys count generated tokens, starting at zero.
REFERENCES = {
    "Llama-3-8B": {
        "prompt_ids": [
            128000,
            791,
            1401,
            9610,
            315,
            264,
            1118,
            11572,
            4876,
            369,
            3154,
            461,
            47819,
            48216,
            374,
        ],
        "generated_ids": [
            430,
            433,
            6276,
            369,
            11297,
            15638,
            2065,
            315,
            279,
            48216,
            1920,
            13,
            763,
            420,
            5684,
            11,
        ],
        "top5": {
            "0": [(430, -0.42217), (279, -1.92217), (1202, -2.92217), (264, -4.29717), (311, -4.29717)],
            "1": [(433, -0.85972), (279, -1.79722), (584, -2.29722), (682, -3.92222), (11, -3.98472)],
            "2": [(6276, -1.19569), (649, -1.94569), (20682, -2.32069), (374, -2.69569), (3727, -3.44569)],
            "4": [(11297, -2.27199), (264, -2.39699), (279, -2.58449), (15638, -2.89699), (5043, -3.70949)],
        },
        "vllm_targets": {
            "B1_P512": 215.8276,
            "B4_P512": 701.4203,
            "B8_P512": 1280.6996,
            "B1_P4096": 209.1098,
            "B4_P4096": 554.8828,
        },
    },
    "Qwen3-8B": {
        "prompt_ids": _QWEN,
        "generated_ids": [
            429,
            432,
            6147,
            369,
            11050,
            15279,
            2022,
            315,
            279,
            47116,
            1882,
            13,
            758,
            419,
            6505,
            11,
        ],
        "top5": {
            "0": [(429, -0.25254), (1181, -2.37754), (279, -2.62754), (311, -5.25254), (4628, -5.62754)],
            "1": [(432, -0.17248), (279, -2.67248), (582, -3.92248), (498, -4.67248), (1817, -4.79748)],
            "2": [
                (6147, -0.33312),
                (20081, -1.95812),
                (646, -3.45812),
                (54852, -3.83312),
                (5707, -4.70812),
            ],
            "4": [(11050, -1.40326), (279, -1.52826), (15279, -1.77826), (803, -2.65326), (4124, -3.40326)],
        },
        "vllm_targets": {
            "B1_P512": 220.4210,
            "B4_P512": 663.4152,
            "B8_P512": 1251.9212,
            "B1_P4096": 201.0278,
            "B4_P4096": 523.5113,
        },
    },
    "Qwen3-30B-A3B": {
        "prompt_ids": _QWEN,
        "generated_ids": [
            429,
            432,
            6147,
            369,
            11050,
            15279,
            2022,
            315,
            279,
            34447,
            11,
            892,
            646,
            11941,
            4628,
            705,
        ],
        "top5": {
            "0": [(429, -0.23605), (279, -2.11105), (1181, -3.11105), (311, -5.23605), (264, -5.61105)],
            "1": [(432, -0.33844), (279, -1.83844), (582, -3.71344), (498, -4.33844), (11, -4.46344)],
            "2": [(6147, -0.7005), (20081, -1.4505), (646, -2.3255), (54852, -4.0755), (374, -4.2005)],
            "4": [(11050, -1.15153), (279, -2.27653), (15279, -2.52653), (803, -2.77653), (264, -3.15153)],
        },
        "vllm_targets": {
            "B1_P512": 215.6523,
            "B4_P512": 240.8223,
            "B8_P512": 1267.0041,
            "B1_P4096": 210.0847,
        },
    },
}


def bf16_to_fp32(u16):
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)


_DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "F64": "<f8", "I32": "<i4", "I64": "<i8"}


def _unique(fields):
    obj = dict(fields)
    if len(obj) != len(fields):
        raise ValueError("duplicate key in checkpoint")
    return obj


class SafetensorsShardReader:
    """Views borrow their read-only mapping. Drop them before leaving the context."""

    def __init__(self, directory):
        path = Path(directory)
        self._files = {}
        self._tensors = {}
        index = path / "model.safetensors.index.json"
        if path.is_file():
            paths, names = [path], None
        elif index.exists():
            names = json.loads(index.read_bytes(), object_pairs_hook=_unique)["weight_map"]
            if not isinstance(names, dict) or not names:
                raise ValueError("empty weight map")
            leaves = sorted(set(names.values()))
            if any(Path(leaf).name != leaf for leaf in leaves):
                raise ValueError("invalid shard path")
            paths = [path / leaf for leaf in leaves]
        else:
            paths, names = list(path.glob("*.safetensors")), None
            if len(paths) != 1:
                raise ValueError("expected one checkpoint or a weight index")
        try:
            for shard in paths:
                if shard.suffix != ".safetensors" or shard.is_symlink():
                    raise ValueError("invalid shard")
                with shard.open("rb") as source:
                    buf = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
                self._files[shard.name] = buf
                self._parse(shard.name, buf)
            if names is not None and names != {k: v[0] for k, v in self._tensors.items()}:
                raise ValueError("weight index disagrees with shards")
        except BaseException:
            self.close()
            raise

    def _parse(self, shard, buf):
        if len(buf) < 8:
            raise ValueError("truncated shard")
        size = struct.unpack_from("<Q", buf)[0]
        if not 2 <= size <= min(len(buf) - 8, 100_000_000):
            raise ValueError("invalid header length")
        header = json.loads(buf[8 : 8 + size], object_pairs_hook=_unique)
        if not isinstance(header, dict) or not header:
            raise ValueError("invalid checkpoint header")
        spans = []
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(info, dict) or not {"shape", "dtype", "data_offsets"} <= info.keys():
                raise ValueError(f"incomplete header for {name}")
            shape = tuple(info["shape"])
            kind = info["dtype"]
            start, stop = info["data_offsets"]
            if (
                name in self._tensors
                or kind not in _DTYPES
                or any(type(i) is not int or i < 0 for i in (*shape, start, stop))
                or stop - start != math.prod(shape) * np.dtype(_DTYPES[kind]).itemsize
            ):
                raise ValueError(f"invalid tensor {name}")
            spans.append((start, stop))
            self._tensors[name] = (shard, kind, shape, 8 + size + start)
        cursor = 0
        for start, stop in sorted(spans):
            if start != cursor:
                raise ValueError("overlap or hole in shard")
            cursor = stop
        if cursor + size + 8 != len(buf):
            raise ValueError("incorrect payload length")

    def get_tensor_view(self, name):
        shard, kind, shape, offset = self._tensors[name]
        return np.frombuffer(self._files[shard], _DTYPES[kind], math.prod(shape), offset).reshape(shape)

    def close(self):
        for buf in self._files.values():
            try:
                buf.close()
            except BufferError:
                # An external ndarray still owns this export. Its final release closes the mapping.
                pass
        self._files.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@contextmanager
def _storage(driver, receipt):
    """Destroy graphs before releasing their storage, including after a failed capture."""
    owned = []
    graphs = []

    def alloc(nbytes):
        ptr = driver.alloc(nbytes)
        owned.append((ptr, nbytes))
        return ptr

    def capture(callback):
        graph = driver.capture(callback)
        graphs.append(graph)
        return graph

    body_exc = None
    cleanup_errors = []
    try:
        yield alloc, capture
    except BaseException as exc:
        body_exc = exc
        raise
    finally:
        try:
            for graph in reversed(graphs):
                try:
                    graph.close()
                except BaseException as exc:
                    cleanup_errors.append(exc)
        finally:
            flag = 0
            nonzero = 0
            for ptr, size in owned:
                try:
                    driver.fill(ptr, size)
                except BaseException as exc:
                    flag |= 1
                    cleanup_errors.append(exc)
            for ptr, size in owned:
                try:
                    nonzero |= driver.verify_zero_u64(ptr, size)
                except BaseException as exc:
                    flag |= 1
                    cleanup_errors.append(exc)
                finally:
                    try:
                        driver.free(ptr)
                    except BaseException as exc:
                        cleanup_errors.append(exc)
            flag |= nonzero
            receipt["verify_zero_u64"] = receipt.get("verify_zero_u64", 0) | flag
            if nonzero:
                cleanup_errors.append(RuntimeError("nonzero device memory after wipe"))

        if body_exc is not None:
            for error in cleanup_errors:
                body_exc.add_note(f"ROCm storage cleanup failed: {error!r}")
        elif len(cleanup_errors) == 1:
            raise cleanup_errors[0]
        elif cleanup_errors:
            raise BaseExceptionGroup("ROCm storage cleanup failed", cleanup_errors)


@dataclass(frozen=True)
class Matrix:
    data: int
    meta: int | None
    n: int
    k: int
    finite_certified: bool = False
    finite_max_endpoint: float | None = None
    metadata_digest: str | None = None


class Weights:
    """One allocation per projection, with experts contiguous in expert ID order."""

    def __init__(self, driver, alloc, reader, shape, codec, variant, receipt, *, lm_head_bf16=False):
        self.shape, self.variant = shape, variant
        self.q4 = codec == "q4_g64"
        certify = self.q4 and W71BindingConfig is not None
        if certify:
            summary = receipt["q4_finite_cert"] = dict(
                certified=True, matrices=0, certified_matrices=0, group_count=0,
                max_endpoint_magnitude=0., failures=[])
        c = shape
        q, kv = c.heads * c.hd, c.kv * c.hd

        def view(name, dims):
            array = reader.get_tensor_view(name + ".weight")
            if array.dtype != np.uint16 or array.shape != dims:
                raise ValueError(f"expected BF16 {dims} for {name}, got {array.dtype} {array.shape}")
            return array

        def raw(name, *dims):
            data = view(name, dims)
            ptr = alloc(data.nbytes)
            driver.write(ptr, data)
            return ptr

        self.embed = raw("model.embed_tokens", c.vocab, c.d)
        self.norm = raw("model.norm", c.d)
        self.layers = []
        with _storage(driver, receipt) as (temp, _):
            # A single reusable conversion span, bounded by the largest input matrix.
            largest = max(q, c.f, 0 if lm_head_bf16 else c.vocab)
            staging = temp(2 * c.d * largest) if self.q4 else None

            def matrix(name, n, k, count=1):
                finite, peak = certify, 0.
                proofs = []
                size = n * k
                stride = size // 2 if self.q4 else 2 * size
                data = alloc(count * stride)
                meta = alloc(count * size // 16) if self.q4 else None
                # Copies and quantization share a stream, so a single staging
                # span can be reused in order. Keep borrowed views until sync.
                chunk = 16 if variant == 2 else 1
                for first in range(0, count, chunk):
                    views = [view(name.format(i), (n, k))
                             for i in range(first, min(count, first + chunk))]
                    try:
                        for i, arr in enumerate(views, first):
                            if certify:
                                proof = verify_bf16_pack_finite_endpoints(arr)
                                proofs.append(proof.metadata_digest)
                                finite &= proof.certified
                                peak = max(peak, proof.max_endpoint_magnitude)
                                summary["group_count"] += proof.group_count
                            dest = data + i * stride
                            driver.call(
                                "hipMemcpyAsync", staging or dest, arr.ctypes.data,
                                arr.nbytes, 1, driver.stream,
                            )
                            if self.q4:
                                driver.launch(
                                    "quantize_bf16_to_q4_g64",
                                    [staging, dest, meta + i * size // 16, None],
                                    [n, k], (), variant,
                                )
                    finally:
                        driver.sync()
                if certify:
                    summary["matrices"] += 1
                    summary["certified_matrices"] += int(finite)
                    if not finite:
                        summary["certified"] = False
                        summary["failures"].append(name)
                    if summary["max_endpoint_magnitude"] is not None:
                        summary["max_endpoint_magnitude"] = (
                            max(summary["max_endpoint_magnitude"], peak) if math.isfinite(peak) else None)
                digest = (proofs[0] if count == 1 else digest_json(proofs)) if certify else None
                return Matrix(data, meta, n, k, finite, peak if certify and math.isfinite(peak) else None,
                              digest)

            if self.q4 and lm_head_bf16:
                self.head = Matrix(raw("lm_head", c.vocab, c.d), None, c.vocab, c.d)
            else:
                self.head = matrix("lm_head", c.vocab, c.d)
            for i in range(c.layers):
                prefix = f"model.layers.{i}."
                attn = prefix + "self_attn."
                mlp = prefix + "mlp."
                layer = {
                    "pre": raw(prefix + "input_layernorm", c.d),
                    "post": raw(prefix + "post_attention_layernorm", c.d),
                    "q": matrix(attn + "q_proj", q, c.d),
                    "k": matrix(attn + "k_proj", kv, c.d),
                    "v": matrix(attn + "v_proj", kv, c.d),
                    "o": matrix(attn + "o_proj", c.d, q),
                    "qw": raw(attn + "q_norm", c.hd) if c.qk_norm else None,
                    "kw": raw(attn + "k_norm", c.hd) if c.qk_norm else None,
                }
                if c.experts:
                    layer["router"] = raw(mlp + "gate", c.experts, c.d)
                    mlp += "experts.{}."
                count = c.experts or 1
                layer.update(
                    gate=matrix(mlp + "gate_proj", c.f, c.d, count),
                    up=matrix(mlp + "up_proj", c.f, c.d, count),
                    down=matrix(mlp + "down_proj", c.d, c.f, count),
                )
                self.layers.append(layer)


MI300X_CUS = 304


def _tile(m, n):
    if Q4LaunchV1 is not None:
        return Q4_TILES[q4_default_hint(m, n)]
    if m <= 16:
        return 16, 16 if n <= 4096 else 32
    if m >= 128 and n >= 128:
        return 64, 128
    return 64, 64 if n >= 16384 else 32 if n > 4096 else 16


def q4_decode_unsplit_blocks(m, n):
    bm, bn = _tile(m, n)
    return ((m + bm - 1) // bm) * ((n + bn - 1) // bn)


def _gfx942_solver(cu_count, *, calibrated_profile=None, calibration_fit=None):
    caps = calibrated_backend_caps(gfx942_caps(), calibrated_profile, calibration_fit)
    # Only the solo and four-row kernels cover a decode batch in one vector pass.
    # Calibrated on live MI300X (Qwen3-8B B=4): unsplit Cols=2 m4_flat (512 CTAs)
    # beats m4_split by +8.96% (+6.4 us/op across 72 O/DOWN ops) and beats
    # padded BM=16 MFMA (which pays LDS staging + BF16 dequant overhead).
    kernels = tuple(
        replace(cap, bm_choices=(1, 4)) if cap.symbol == "q4_g64_gemv_bf16"
        else replace(cap, priority_bias_us=6.4) if cap.symbol == "q4_g64_gemv_m4_split"
        else replace(cap, priority_bias_us=0.1) if cap.symbol == "q4_g64_mfma_gemm"
        else cap
        for cap in caps.kernels
    )
    return BatchRegimeSolver(replace(caps, cores=cu_count, kernels=kernels))


def build_q4_launch(op, kernel, m, n, k, *, variant, model_dim, m4_splits=None,
                    experts=0, expert_projection=False, split_moe_o=False,
                    m4_mode=None, m4_stream=None, top=1, bindings_digest=None,
                    cu_count=MI300X_CUS, unified_split_k=False, solve_regime=None):
    """Resolve dispatch before hashing the launch and allocating scratch."""
    split, hint = 1, 0
    grouped = kernel == "moe_bf16_grouped"
    if op.startswith("decode.") and variant == 2:
        if kernel == "q4_g64_gemv_bf16" and m == 4 and n <= 4096 and k >= 4096:
            if m4_splits is None and BatchRegimeSolver is not None and k % 64 == 0:
                solve = solve_regime or _gfx942_solver(cu_count).solve
                run, = solve(RegimeQuery("dense_proj", m, (n,), k, "q4_g64")).runs
                if run.symbol == "q4_g64_gemv_m4_split":
                    m4_splits = run.split_k
            if m4_splits in (2, 4) and k % (64 * m4_splits) == 0:
                kernel, split, hint = "q4_g64_gemv_m4_split", m4_splits, 4
        elif (kernel == "q4_g64_mfma_gemm" and n == model_dim and 16 <= m <= 64 and k % 256 == 0
              and (unified_split_k or not experts or (split_moe_o and op.endswith(".o")))
              and q4_decode_unsplit_blocks(m, n) < cu_count):
            kernel = "q4_g64_mfma_split"
            split = 8 if k >= 8192 and k % 512 == 0 else 4
            hint = 32 if m <= 16 else 6432
    if Q4LaunchV1 is not None and kernel in ("q4_g64_mfma_gemm", "q4_g64_mfma_split",
                                            "q4_g64_gemv_m4_split", "moe_bf16_decode", "moe_bf16_grouped"):
        expert = kernel.startswith("moe_")
        if expert and (not experts or not 1 <= top <= min(8, experts)):
            raise ValueError("invalid routing dimensions")
        if bindings_digest is None:
            if kernel == "q4_g64_gemv_m4_split":
                bindings_digest = digest_json(("gfx942", variant, op, m4_mode, m4_stream))
            else:
                bindings_digest = q4_binding_digest(op, variant=variant, top=top if expert else 1)
        return canonical_q4_launch(m=m*top if expert else m, n=n, k=k, tile_hint=hint, split_k=split,
                                   expert_count=experts if expert else 0, grouped=grouped,
                                   bindings_digest=bindings_digest)
    if "mfma" in kernel:
        bm, bn = _tile(m, n)
        if hint or kernel.endswith("_dual"):
            bn = 32
        elif kernel.endswith("_qkv"):
            bn = 16
        bk = (512 if bn == 16 else 256) if bm == 16 else (32 if bn == 128 else 64)
    elif kernel == "bf16_matmul_bf16w":
        bm, bn, bk = 16, 16, 32
    elif grouped:
        bm, bn, bk = 16, 16 if n % 32 else 32, 64
    else:
        bm, bk = (4 if m == 4 else 1), 64
        if m == 4 and variant == 2 and m4_mode == "2col":
            bn = 2 if n % 2 == 0 else 1
        else:
            bn = 1
    workspace_bytes = (moe_group_workspace_bytes(m * top, experts) if grouped
                       else 4 * m * n * split if split > 1 else 0)
    fields = dict(
        op=op, kernel_key=kernel, m=m, n=n, k=k, bm=bm, bn=bn, bk=bk,
        tile_hint=hint, split_k=split, workspace_bytes=workspace_bytes,
        weight_layout="interleaved_fp16", quant_codec="q4_g64",
        expert_count=experts if expert_projection else 0, grouped=grouped)
    if Q4LaunchV1 is None:
        from types import SimpleNamespace
        return SimpleNamespace(**fields)
    policy = (m4_mode, m4_stream) if m == 4 and variant == 2 else ()
    launch = Q4LaunchV1(**fields, bindings_digest=digest_json(("gfx942", variant, fields, policy)))
    launch.to_dict()
    return launch


if Q4LaunchV1 is None:  # Frozen Wave 66 archive
    def moe_group_workspace_bytes(routes, experts):
        if routes < 1 or not 1 <= experts <= 128:
            raise ValueError("invalid MoE grouping shape")
        tiles = min(routes, experts + 1 + routes // 16)
        return 4 * (sum((n+3) & ~3 for n in (experts+1, experts+2, routes)) + 4 + 4*tiles)


class Session:
    """A fixed batch and cache capacity. Decode reads the current position from device RAM."""

    def __init__(self, driver, alloc, weights, batch, prefix, capacity=None, *, split_moe_o=True,
                 w71_config: W71BindingConfig | None = None, w71_binding: bool | None = None,
                 capabilities: frozenset[str] | None = None, trace_routes: bool | None = None,
                 calibrated_profile=None, calibration_fit=None):
        self.driver = driver
        self._alloc = alloc
        self.w = weights
        c = weights.shape
        self.trace_routes = bool(c.experts) if trace_routes is None else trace_routes
        self.routes = None
        self.w71_config = None
        if W71BindingConfig:
            cfg = w71_config or W71BindingConfig(
                use_mfma_flash_decode=os.getenv("W71B_ATTN_MFMA") == "1",
                use_fused_moe_router=os.getenv("SELKIE_W71_FUSED_ROUTER") == "1",
            )
            enabled = w71_binding
            if enabled is None:
                env = os.getenv("SELKIE_W71_BINDING")
                enabled = env == "1" if env in ("0", "1") else cfg.enabled
            self.w71_config = replace(cfg, enabled=enabled)
        self.w71_binding = bool(self.w71_config and self.w71_config.enabled)
        probe = weights.variant == 2 and w71_binding is not False
        self.cu_count = resolve_cu_count(driver) if W71BindingConfig and probe else MI300X_CUS
        self._regime_solver = (_gfx942_solver(self.cu_count, calibrated_profile=calibrated_profile,
                                              calibration_fit=calibration_fit)
                               if weights.variant == 2 and BatchRegimeSolver is not None else None)
        self._solve_regime = lru_cache(None)(self._regime_solver.solve) if self._regime_solver else None
        if capabilities is None and probe:
            query = getattr(driver, "w71b_capabilities", None)
            capabilities = query() if callable(query) else query
        self._live_caps = frozenset(capabilities or ()) if probe else frozenset()
        self.capabilities = self._live_caps if self.w71_binding else frozenset()
        self.batch, self.prefix = batch, prefix
        self.capacity = prefix + WARMUP + STEPS if capacity is None else capacity
        if batch < 1 or prefix < 1 or self.capacity < prefix:
            raise ValueError("invalid batch, prefix or cache capacity")
        self.splits = 32 if prefix <= 512 else 64
        self._m4_mfma = os.getenv("GFX942_Q4_M4_MFMA")
        self.pad_decode = batch == 4 and weights.variant == 2 and self._m4_mfma == "1"
        self.gqa_b4_t4 = os.getenv("GFX942_GQA_B4_T4") != "0"
        ratio = c.heads // c.kv
        self.gqa_heads = 8 if ratio == 8 else 4 if ratio % 4 == 0 else 1
        if weights.variant == 2 and batch == 1 and self.capacity >= 256:
            self.gqa_heads = 4 if self.splits <= 32 and ratio % 4 == 0 else 1
        if weights.variant == 2 and batch > 1:
            # Match launch_attention. Large batches fill the device with
            # independent heads and need no partial softmax buffers.
            total = batch * c.heads
            if self.gqa_b4_t4 and batch == 4 and ratio % 4 == 0:
                heads = 4
            else:
                heads = 2 if ratio % 2 == 0 else 1
            waves = total // heads
            cap = 16 if batch >= 16 else 32
            self.splits = 1 if total >= 1536 else min(cap, (2048 + waves - 1) // waves)
            if batch == 4 and (override := os.getenv("GFX942_ATTN_M4_SPLITS")) is not None:
                if not override.isdecimal() or not 1 <= int(override) <= 65535:
                    raise ValueError("GFX942_ATTN_M4_SPLITS must be in [1, 65535]")
                self.splits = int(override)
                if self.splits > 32 and heads == 4:
                    heads = 2
            self.gqa_heads = 4 if self.splits == 1 and total >= 1024 and ratio % 4 == 0 else heads
        rows = batch * prefix
        q, kv = c.heads * c.hd, c.kv * c.hd
        self.cache_stride = 2 * batch * self.capacity * kv
        self.cache = alloc(2 * c.layers * self.cache_stride)
        self.prompt = alloc(rows * 4)
        self.tokens, self.out = alloc(batch * 4), alloc(batch * 4)
        self.pos, self.nf = alloc(4), alloc(4)
        self.x, self.norm, self.mid = (alloc(2 * rows * c.d) for _ in range(3))
        self.q, self.attn = alloc(2 * rows * q), alloc(2 * rows * q)
        self.k, self.v = alloc(2 * rows * kv), alloc(2 * rows * kv)
        self.attn_binding = None
        # Use the combined producer/reducer independently of the projection
        # opt-in. Non-power-of-two legacy sweeps require the original ABI.
        power_of_two = self.splits & (self.splits - 1) == 0
        live_attn = (not self.w71_binding and power_of_two
                     and "gqa_decode_attn_w71b_bf16" in self._live_caps)
        self._attn_flags = None
        if live_attn:
            total = batch * c.heads
            v2h4 = 128 < total < 1536 and self.splits > 1 and ratio % 4 == 0
            swizzle_ok = self.w71_config is None or self.w71_config.topology.supports_domain_swizzle
            xcd = total >= 1536 and bool(c.experts) and ratio % 4 == 0 and swizzle_ok
            self._attn_flags = (4 if v2h4 else 0) | (2 if xcd else 0)
            if v2h4 or (batch == 1 and self.splits <= 32 and ratio % 4 == 0):
                self.gqa_heads = 4
        # Legacy sweeps allow arbitrary split counts outside the gfx942 contract.
        if self.w71_config and (self.w71_binding or power_of_two):
            self.attn_binding = bind_flash_decode_launch(
                "decode.attn", batch=batch, heads=c.heads, kv_heads=c.kv, head_dim=c.hd,
                prefix=prefix, capacity=self.capacity, experts=c.experts, cu_count=self.cu_count,
                variant=weights.variant, default_splits=self.splits, default_gqa_heads=self.gqa_heads,
                config=self.w71_config, capabilities=self.capabilities)
            self.gqa_heads, self.splits = self.attn_binding.gqa_heads, self.attn_binding.split_kv
            if live_attn:
                from ...lower.launch_geometry import validate_launch_geometry
                geom = self.attn_binding.geometry
                geom = replace(geom, domain_swizzle=xcd,
                               swizzle_group=self.w71_config.topology.n_cache_domains if xcd else 1,
                               provenance_digest=digest_json((geom.provenance_digest,
                                                              "gqa_decode_attn_w71b_bf16", self._attn_flags)))
                validate_launch_geometry(geom, topology=self.w71_config.topology)
                self.attn_binding = replace(
                    self.attn_binding, geometry=geom, dispatch_kernel="gqa_decode_attn_w71b_bf16",
                    dispatch_flags=self._attn_flags, reduce_kernel="attn_reduce_coop" if self.splits > 1 else "none")
            elif self.attn_binding.dispatch_kernel == "gqa_decode_attn_w71b_bf16":
                self._attn_flags = self.attn_binding.dispatch_flags
        split_bytes = (self.attn_binding.workspace_bytes if self.attn_binding
                       else 4 * batch * c.heads * self.splits * 132)
        self.split_tmp = alloc(split_bytes) if self.splits > 1 else None
        self.split_moe_o = split_moe_o
        self.m4_splits = None
        self.m4_mode = None
        self.m4_stream = None
        if weights.variant == 2 and weights.q4 and batch == 4 and not self.pad_decode:
            # Mode and load policy are consumed by HIP at capture. Reject
            # misspelled sweep settings before timing a different configuration.
            for option, choices in (
                ("GFX942_Q4_M4_MODE", ("2col", "1col", "w32")),
                ("GFX942_Q4_M4_STREAM", ("1", "0")),
                ("GFX942_BF16_M4_MODE", ("2col", "1col", "mfma")),
            ):
                if os.getenv(option, choices[0]) not in choices:
                    raise ValueError(f"{option} must be one of {choices}")
            self.m4_mode = os.getenv("GFX942_Q4_M4_MODE", "2col")
            self._m4_stream_env = os.getenv("GFX942_Q4_M4_STREAM")
            self.m4_stream = self._m4_stream_env or "1"
            override = os.getenv("GFX942_Q4_M4_SPLITS")
            if override is not None:
                if override not in ("1", "2", "4"):
                    raise ValueError("GFX942_Q4_M4_SPLITS must be 1, 2 or 4")
                self.m4_splits = int(override)
        self.rope_cos = self.rope_sin = None
        if weights.variant == 2 and c.hd == 128 and hasattr(driver, "write"):
            # Match transformer.hip's FP32 powf/phase precision (see selkie/rope.py:106).
            inv_freq = np.power(
                np.float32(c.theta),
                -np.arange(64, dtype=np.float32) / np.float32(64.0),
            ).astype(np.float32)
            angles = np.arange(self.capacity, dtype=np.float32)[:, None] * inv_freq[None, :]
            cos_tab = np.cos(angles).astype(np.float32)
            sin_tab = np.sin(angles).astype(np.float32)
            self.rope_cos = alloc(cos_tab.nbytes)
            self.rope_sin = alloc(sin_tab.nbytes)
            driver.write(self.rope_cos, cos_tab)
            driver.write(self.rope_sin, sin_tab)
        self.router_logits = None
        self.moe_work = None
        self.moe_work_bytes = 0
        if c.experts:
            if weights.variant == 2:
                self.router_logits = alloc(4 * rows * c.experts)
            self.ids, self.probs = (alloc(4 * rows * c.top) for _ in range(2))
            self.active = alloc(2 * rows * c.top * c.f)
            self.partial = alloc(4 * rows * c.top * c.d)
            if self.trace_routes:
                route_bytes = 4 * c.layers * self.capacity * batch * c.top
                self.routes = alloc(route_bytes)
                if hasattr(driver, "fill"):
                    try:
                        driver.fill(self.routes, route_bytes, 0xFF)
                    except TypeError:
                        # Older drivers only support zero-fill.
                        driver.write(self.routes, np.full(route_bytes // 4, -1, np.int32))
        else:
            self.gate, self.up = (alloc(2 * rows * c.f) for _ in range(2))
        self._planned_variant = weights.variant
        self.residency_plan, self._dispatch = self._plan_residency()
        self.moe_work_bytes = max((q.workspace_bytes for q in self.q4_launches.values()
                                   if q.grouped), default=0)
        if self.moe_work_bytes:
            self.moe_work = alloc(self.moe_work_bytes)
        self.q4_partial_bytes = max((launch.workspace_bytes for launch in self.q4_launches.values() if launch.split_k > 1), default=0)
        # Preserve the eight-way MoE output scratch capacity for split decode.
        if not self.w71_binding and c.experts and batch >= 16 and self.q4_partial_bytes:
            self.q4_partial_bytes = max(self.q4_partial_bytes, 4 * 8 * batch * c.d)
        self.q4_partial = alloc(self.q4_partial_bytes) if self.q4_partial_bytes else None
        self.expanded_bytes = self.residency_plan.workspace_bytes
        self.expanded = alloc(self.expanded_bytes) if self.expanded_bytes else None
        self.logits = alloc(4 * batch * c.vocab)
        self.argmax_tmp = alloc(4 * batch * ((c.vocab + 1023) // 1024) * 3)
        self.top_ids, self.top_logprobs = (alloc(4 * batch * 5) for _ in range(2))

    def op(self, name, ptrs, dims, floats=()):
        self.driver.launch(name, ptrs, dims, floats, self.w.variant)

    def _vector_grid(self, bound, grid, tag=None):
        """Keep the canonical tile key while reporting the native vector CTA count."""
        waves = math.ceil(grid / self.cu_count)
        geom = replace(bound.geometry, waves=waves, cu_fill_fraction=grid / (waves * self.cu_count),
                       provenance_digest=digest_json((bound.geometry.provenance_digest, grid, tag)))
        return replace(bound, geometry=geom)

    def _bind_projections(self, matrices):
        c = self.w.shape
        dense, moe, geometries, operands = {}, {}, {}, {}
        if self.attn_binding:
            geometries[self.attn_binding.op] = self.attn_binding.geometry
        for key, q in self.q4_launches.items():
            scope, _, name = key.rpartition(".")
            # One native dispatch reads all members of each fused projection.
            members = (name,)
            if q.expert_count:
                members = ("gate", "up", "down")
            elif q.kernel_key.endswith("_qkv"):
                members = ("q", "k", "v")
            elif q.kernel_key.endswith("_dual"):
                members = ("gate", "up")
            group = tuple(matrices[f"{scope}.{part}"] for part in members)
            operands[key] = group
            if self.w71_config:
                finite = all(mat.finite_certified for mat in group)
                options = dict(cu_count=self.cu_count, config=self.w71_config,
                               capabilities=self.capabilities, finite_certified=finite)
                proofs = tuple(mat.metadata_digest for mat in group)
                if any(proofs):
                    options["provenance_digest"] = digest_json((key, q.cache_key(), proofs, finite))
                if q.expert_count:
                    bound = bind_moe_grouped_launch(
                        key, q, batch=q.m // c.top, experts=c.experts, top=c.top,
                        d_model=c.d, f_dim=c.f, **options)
                    if q.grouped and q.m // c.top < 16:
                        # Both experts_grouped_vec launches use BN=16, even
                        # when a 32-column grouped MFMA tile would fit.
                        tiles = min(q.m, c.experts + 1 + q.m // 16)
                        bound = self._vector_grid(bound, tiles * math.ceil(q.n / 16))
                    moe[key] = bound
                else:
                    extra_n = sum(mat.n for mat in group[1:]) if q.kernel_key.endswith("_qkv") else 0
                    bound = bind_dense_q4_launch(
                        key, q, batch=q.m, extra_n=extra_n, variant=self.w.variant, **options)
                    if q.kernel_key == "q4_g64_gemv_m4_split":
                        # Canonical vector BN counts columns per CTA. The legacy
                        # binding treats BN as columns per wave for M4.
                        cols = 8 if self.m4_mode == "w32" or (self.m4_mode == "2col" and q.n % 2 == 0) else 4
                        bound = self._vector_grid(bound, math.ceil(q.n / cols) * q.split_k,
                                                  (self.m4_mode, self.m4_stream))
                    elif (q.m == 4 and self.w.variant == 2 and not self.pad_decode
                            and not self.w71_config.use_b1_b4_stream_nt
                            and getattr(self, "_m4_stream_env", None) != "1"
                            and bound.dispatch_kernel + "_cached" in self._live_caps):
                        bound = replace(bound, dispatch_kernel=bound.dispatch_kernel + "_cached")
                    dense[key] = bound
                geometries[key] = bound.geometry
        self._planned_operands = MappingProxyType(operands)
        self.q4_bindings = MappingProxyType(dense)
        self.moe_bindings = MappingProxyType(moe)
        self.launch_geometries = MappingProxyType(geometries)

    def _projection(self, key, ptrs, dims, *, operands=None):
        if self.w.variant != self._planned_variant:
            raise ValueError("projection variant changed since residency planning")
        planned = self._planned_operands.get(key)
        if operands is not None:
            if planned is None or len(operands) != len(planned):
                raise ValueError("projection operands absent from residency plan")
            for actual, expected in zip(operands, planned, strict=True):
                if (actual.data != expected.data or actual.meta != expected.meta
                        or actual.n != expected.n or actual.k != expected.k
                        or actual.finite_certified != expected.finite_certified
                        or actual.metadata_digest != expected.metadata_digest):
                    raise ValueError("projection operands changed since residency planning")
        launch = self.q4_launches[key]
        if any(type(d) is not int or not 0 <= d < 2**31 for d in dims):
            raise ValueError("invalid projection dimensions")
        if launch.kernel_key.endswith("_qkv"):
            if len(ptrs) != 10 or not all(ptrs) or len(dims) != 4:
                raise ValueError("invalid fused QKV arguments")
        elif launch.kernel_key.endswith("_dual"):
            if (len(ptrs) != 8 or not all(ptrs[i] for i in (0, 1, 2, 4, 5, 7))
                    or ptrs[3] is not None or ptrs[6] is not None or len(dims) != 5):
                raise ValueError("invalid dual Q4 arguments")
        elif launch.kernel_key in ("q4_g64_gemv_bf16", "q4_g64_gemv_m4_split", "q4_g64_2col"):
            split = launch.split_k > 1
            if (len(ptrs) != 6 + split or not all(ptrs[i] for i in (0, 1, 2, 4))
                    or ptrs[3] is not None or (split and not ptrs[6]) or len(dims) != 6 + split):
                raise ValueError("invalid Q4 GEMV arguments")
        binding = self.q4_bindings.get(key) or self.moe_bindings.get(key)
        if binding is None:
            op = launch.kernel_key
            if (launch.m == 4 and self.w.variant == 2 and not self.pad_decode
                    and getattr(self, "_m4_stream_env", None) != "1"
                    and op + "_cached" in self._live_caps):
                op += "_cached"
            self.op(op, ptrs, dims)
            return
        # Optional parent-launch controls follow the eight legacy dimension words.
        parallel = key in self.moe_bindings and binding.group_build_kernel == "moe_group_build_warp_lds"
        if binding.finite_dequant_active or parallel:
            dims = [*dims, *([0] * (8 - len(dims))), int(binding.finite_dequant_active), int(parallel)]
        self.op(binding.dispatch_kernel, ptrs, dims)

    def geometry_receipt(self) -> dict:
        summaries = {}
        for key, geom in sorted(self.launch_geometries.items()):
            row = summaries[key] = dict(geom.to_dict(), digest=geom.canonical_digest())
            bound = self.q4_bindings.get(key) or self.moe_bindings.get(key)
            if bound:
                row.update(dispatch_kernel=bound.dispatch_kernel, dispatch_flags=sorted(bound.dispatch_flags),
                           workspace_bytes=bound.workspace_bytes, finite_dequant_active=bound.finite_dequant_active,
                           metadata_digests=[mat.metadata_digest for mat in self._planned_operands[key]])
                if key in self.moe_bindings:
                    row.update(router_kernel=bound.router_kernel, group_build_kernel=bound.group_build_kernel,
                               fusion=bound.fusion.to_dict())
            else:
                attn = self.attn_binding
                row.update(attn_kernel=attn.attn_kernel, reduce_kernel=attn.reduce_kernel,
                           dispatch_kernel=attn.dispatch_kernel, dispatch_flags=attn.dispatch_flags,
                           gqa_heads=attn.gqa_heads, workspace_bytes=attn.workspace_bytes)
        return dict(enabled=self.w71_binding, cu_count=self.cu_count, capabilities=sorted(self.capabilities),
                    geometries=summaries, geometry_digest=digest_json(summaries) if summaries else None)

    def route_trace_summary(self, start=None, steps=None) -> dict:
        if self.routes is None or not self.trace_routes:
            raise ValueError("route tracing disabled")
        start = self.prefix if start is None else start
        if not hasattr(self.driver, "download"):
            raise ValueError("missing decode trace cursor")
        end = self.integer(self.pos)
        if not self.prefix < end <= self.capacity:
            raise ValueError("invalid completed decode step count")
        if steps is None:
            steps = end - start
        if start < self.prefix or steps < 1 or start + steps > end:
            raise ValueError("invalid decode trace window")
        c = self.w.shape
        shape = (c.layers, self.capacity, self.batch * c.top)
        ids = self.driver.download(self.routes, shape, np.int32)[:, start:start + steps]
        if W71BindingConfig is None:
            # Older archives include only the traffic measurement.
            if ids.min() < 0 or ids.max() >= c.experts:
                raise RuntimeError("invalid expert trace")
            unique = 1 + np.count_nonzero(np.diff(np.sort(ids, axis=-1), axis=-1), axis=-1)
            expert_bytes = 3 * c.d * c.f * (9 / 16 if self.w.q4 else 2)
            return dict(compulsory_moe_bytes_per_step=float(unique.mean()) * c.layers * expert_bytes)
        from .w71c_cert import summarize_moe_route_trace
        return summarize_moe_route_trace(
            ids, experts=c.experts, layers=c.layers, d_model=c.d, f_dim=c.f, q4=self.w.q4,
            batch=self.batch, top=c.top).to_dict()

    def _use_q4_mfma(self, rows, *, prefill=False):
        if not self.w.q4 or self.w.variant != 2:
            return False
        # Match solo prefill, including its padded four-token prompt. MFMA
        # rounds decoded weights to BF16, while vector dots use FP32 affine sums.
        if prefill and not self.pad_decode:
            return self.prefix == 4 or self.prefix >= 16
        if rows < 4:
            return False  # Solo and partial vector tiles keep FP32 affine dots.
        if rows == self.batch and not prefill and self._solve_regime:
            if rows == 4 and self._m4_mfma in ("0", "1"):
                return self.pad_decode
            c = self.w.shape
            run, = self._solve_regime(RegimeQuery("dense_proj", rows, (c.d,), c.heads * c.hd, "q4_g64")).runs
            return run.engine_family != "simt_vec"
        padded = (rows == 4 and (self.batch != 4 or self.pad_decode)) or (rows == self.batch and rows > 4)
        return rows >= 16 or padded

    def _group_experts(self, rows):
        if self.w.variant != 2:
            return False
        if self._solve_regime is None:
            return rows >= 16
        c = self.w.shape
        query = RegimeQuery("moe_proj", rows, (c.f, c.f), c.d, "q4_g64",
                            num_experts=c.experts, top_k=c.top)
        return self._solve_regime(query).mode != "direct_indexed_simt"

    def _dual_q4(self, rows, prefill):
        # A fused vector gate applies SiLU before the BF16 store.
        if prefill and self.w.variant == 2 and not self.pad_decode:
            return self.prefix <= 8
        return rows <= 8 or (not prefill and self._use_q4_mfma(rows))

    def _plan_residency(self):
        """Inventory the two fixed passes. All generic projections share one stream."""
        uses, candidates, keys, launches, matrices = [], {}, {}, {}, {}

        def describe(key, kernel, m, matrix, expert=False):
            matrices[key] = matrix
            launches[key] = build_q4_launch(
                key, kernel, m, matrix.n, matrix.k, variant=self.w.variant,
                model_dim=self.w.shape.d, m4_splits=self.m4_splits, solve_regime=self._solve_regime,
                experts=self.w.shape.experts, expert_projection=expert, split_moe_o=self.split_moe_o,
                cu_count=self.cu_count, unified_split_k=self.w71_binding and self.w71_config.use_unified_split_k,
                m4_mode=self.m4_mode, m4_stream=self.m4_stream, top=self.w.shape.top if expert else 1)
            return launches[key].kernel_key

        def add(phase, name, matrix, m, fused=None):
            if not matrix.meta:  # A BF16 vocabulary head needs no Q4 workspace.
                return
            n, k = matrix.n, matrix.k
            index = len(uses)
            key = f"{phase}.{name}"
            uses.append(WeightUse(key, "rocm_hip", "gfx942", "q4_g64", "interleaved_fp16",
                                  m, n, k, phase, 2 if phase == "logits" else 1,
                                  "exact", index, index, 2 * n * k))
            storage = dict(codec="q4_g64", layout="interleaved_fp16", align_k=64,
                           packed_bytes=n*k//2, metadata_bytes=n*k//16)
            mfma = self._use_q4_mfma(m, prefill=phase == "prefill")
            kernel = fused or ("q4_g64_mfma_gemm" if mfma else "q4_g64_gemv_bf16")
            # The generic HIP GEMV launcher promotes M >= 16 to MFMA.
            force_vec = not fused and not mfma and self.w.variant == 2 and m >= 16
            if force_vec:
                kernel = "q4_g64_2col"
            if k % 64 == 0:
                kernel = describe(key, kernel, m, matrix)
            tile = (16 if m <= 16 else 64) if mfma else 1
            options = []
            if k % 64 == 0 and (fused or mfma or force_vec or m < 64):
                options.append(direct_packed(kernel, tile_m=tile, **storage))
            if not fused:
                keys[phase == "prefill", id(matrix), m, n, k, phase == "logits"] = key
                if m >= 64 and not force_vec:
                    # The scalar variant's native order is dequantize then BF16.
                    options.append(WeightResidencyCandidate(
                        "transient_expanded", "bf16_matmul_bf16w", tile_m=16,
                        exact_order=not mfma, **storage))
            candidates[key] = tuple(options)

        if self.w.q4:
            for phase, m in (("prefill", self.batch * self.prefix), ("decode", self.batch)):
                decode = phase == "decode"
                family = "mfma" if self._use_q4_mfma(m, prefill=not decode) else "gemv"
                qkv = f"q4_g64_{family}_qkv" if decode else None
                dual = self._dual_q4(m, not decode)
                grouped = self.w.shape.experts and self._group_experts(m)
                for i, layer in enumerate(self.w.layers):
                    for name in ("q", "k", "v", "o"):
                        add(phase, f"{i}.{name}", layer[name], m, qkv if name != "o" else None)
                    if self.w.shape.experts:
                        for name in ("gate", "up", "down"):
                            describe(f"{phase}.{i}.{name}",
                                     "moe_bf16_grouped" if grouped else "moe_bf16_decode",
                                     m, layer[name], True)
                    else:
                        for name in ("gate", "up", "down"):
                            fused = f"q4_g64_{family}_dual" if dual and name != "down" else None
                            add(phase, f"{i}.{name}", layer[name], m, fused)
            # Both passes project only the last token of each sequence.
            add("logits", "head", self.w.head, self.batch)
        plan = QuantizedResidencyPlanner.inventory(uses, candidate_fn=lambda u: candidates[u.weight_id])
        selected = dict(plan.realizations)
        for name, choice in selected.items():
            if choice.mode == "transient_expanded":
                old = launches[name]
                launches[name] = build_q4_launch(
                    name, choice.kernel_key, old.m, old.n, old.k,
                    variant=self.w.variant, model_dim=self.w.shape.d)
        self.q4_launches = MappingProxyType(launches)
        self._bind_projections(matrices)
        return plan, MappingProxyType({key: (selected[name], launches[name], name)
                                       for key, name in keys.items()})

    def linear(self, x, matrix, y, rows, residual=None, logits=False, *, prefill=False):
        w, meta, n, k = matrix.data, matrix.meta, matrix.n, matrix.k
        flags = [int(not logits), int(residual is not None)]
        expand = False
        if self.w.variant != self._planned_variant:
            raise ValueError("projection variant changed since residency planning")
        if meta:
            entry = self._dispatch.get((prefill and not logits, id(matrix), rows, n, k, logits))
            if entry is None:
                raise ValueError("Q4 projection or shape absent from residency plan")
            choice, launch, key = entry
            expand = choice.mode == "transient_expanded"
        dims = [rows, n, k, 1, *flags]
        if meta and not expand:
            ptrs = [x, w, meta, None, y, residual]
            if launch.kernel_key in ("q4_g64_mfma_gemm", "q4_g64_mfma_split"):
                # Preserve the native auto-selector for incumbent unsplit launches.
                dims = [rows, n, k, 2, *flags, launch.tile_hint if launch.split_k > 1 else 0]
            if launch.split_k > 1:
                if not self.q4_partial or not 0 < launch.workspace_bytes <= self.q4_partial_bytes:
                    raise ValueError("missing or undersized planned split workspace")
                ptrs.append(self.q4_partial)
                dims.append(launch.split_k)
            if Q4LaunchV1 is not None and launch.kernel_key in (
                    "q4_g64_mfma_gemm", "q4_g64_mfma_split", "q4_g64_gemv_m4_split"):
                extra = (dict(op=key, variant=self.w.variant, batch=rows,
                              m4_policy=(self.m4_mode, self.m4_stream))
                         if launch.kernel_key == "q4_g64_gemv_m4_split" else {})
                validate_q4_arguments(launch, ptrs, dims, workspace_bytes=self.q4_partial_bytes, **extra)
            self._projection(key, ptrs, dims, operands=(matrix,))
        else:
            if meta:
                if (not expand or not self.expanded or self.expanded_bytes < 2 * n * k
                        or choice.workspace_bytes < 2 * n * k):
                    raise ValueError("missing or undersized planned Q4 expansion workspace")
                dequant = "dequantize_q4_g64_to_bf16"
                if (matrix.finite_certified and self.w71_binding and self.w71_config.use_finite_dequant
                        and dequant + "_finite" in self.capabilities):
                    dequant += "_finite"
                self.op(dequant, [w, meta, self.expanded], [n, k])
                w = self.expanded
            name = launch.kernel_key if meta else ("bf16_gemv_vec" if rows <= 8 else "bf16_matmul_bf16w")
            self.op(name, [x, w, y, residual], dims)

    def capture_guarded_loop(self, *, k, max_steps, eos=-1, enabled=False):
        """Start after prefill and close the graph inside the owning storage scope.

        Guarded decode owns per-row cursors in loop_state and step-major loop_history.
        The scalar prefill cursor is a read-only seed for this path.
        """
        if (type(k) is not int or not 1 <= k <= 16 or type(max_steps) is not int
                or not 0 <= max_steps <= self.capacity or type(eos) is not int
                or not -1 <= eos < self.w.shape.vocab):
            raise ValueError("invalid guarded loop bounds")
        def fallback():
            self.forward(False)

        if not enabled or self.w.variant != 2 or self.batch > 65535:
            budget = min(max_steps, max(0, self.capacity - self.prefix))
            if budget < k or eos >= 0:
                raise ValueError("unguarded fallback cannot enforce device EOS, max_steps, or capacity")
            return capture_guarded_loop(self.driver, fallback, k=k, max_steps=budget)
        b = self.batch
        state = self.loop_state = self._alloc(16*b)
        history = self.loop_history = self._alloc(4*b*max(1, max_steps))
        selected, bad = self._alloc(4*b), self._alloc(4*b)
        cfg = [b, self.w.shape.vocab, self.capacity, max_steps, eos]
        self.op("hip_loop_init", [state, self.pos, self.tokens], cfg)

        def forward():
            self.forward(False, loop=(state, selected, bad))

        def advance():
            self.op("hip_loop_advance", [state, selected, bad, self.tokens, self.out, history], cfg)

        return capture_guarded_loop(self.driver, forward, advance, k=k, enabled=True)

    def forward(self, prefill, *, loop=None):
        c = self.w.shape
        b, t = self.batch, self.prefix if prefill else 1
        m = b * t
        pos = loop[0] if loop else None if prefill else self.pos
        attn_dims = [b, t, c.heads, c.kv, c.hd, self.capacity, 0]
        self.op(
            "hip_loop_embed" if loop else "embed_bf16",
            [self.prompt if prefill else self.tokens, self.w.embed, self.x]
            + ([None, None, pos] if loop else []),
            [m, c.vocab, c.d, 0],
        )
        for i, layer in enumerate(self.w.layers):
            scope = f"{'prefill' if prefill else 'decode'}.{i}."
            self.op("rmsnorm_bf16", [self.x, layer["pre"], self.norm, None], [m, c.d, 0, 0, 0], [c.eps])
            q, k, v = layer["q"], layer["k"], layer["v"]
            if prefill:
                self.linear(self.norm, q, self.q, m, prefill=prefill)
                self.linear(self.norm, k, self.k, m, prefill=prefill)
                self.linear(self.norm, v, self.v, m, prefill=prefill)
            elif self.w.q4:
                self._projection(
                    scope+"q",
                    [self.norm, q.data, q.meta, k.data, k.meta, v.data, v.meta, self.q, self.k, self.v],
                    [m, q.n, k.n, c.d],
                    operands=(q, k, v),
                )
            else:
                self.op(
                    "bf16_gemv_qkv",
                    [self.norm, q.data, k.data, v.data, self.q, self.k, self.v],
                    [m, q.n, k.n, c.d],
                )
            kc = self.cache + i * 2 * self.cache_stride
            vc = kc + self.cache_stride
            self.op(
                ("hip_loop_rope_table" if self.rope_cos is not None else "hip_loop_rope") if loop else
                "qk_norm_rope_kv_table_bf16" if self.rope_cos is not None else "qk_norm_rope_kv_bf16",
                [self.q, self.k, self.v, layer["qw"], layer["kw"], kc, vc, pos]
                + ([self.rope_cos, self.rope_sin] if self.rope_cos is not None else []),
                attn_dims,
                [c.theta, c.eps],
            )
            attention = "gqa_decode_attn_bf16"
            dims = [*attn_dims, 1 if prefill else self.splits]
            if (not prefill and self._attn_flags is not None
                    and (not loop or "hip_loop_attention_w71b" in self._live_caps)):
                attention = "hip_loop_attention_w71b" if loop else "gqa_decode_attn_w71b_bf16"
                dims.append(self._attn_flags)
            elif loop:
                attention = "hip_loop_attention"
            elif prefill:
                if self.w.variant == 2 and t >= 64:
                    attention = "gqa_prefill_attn_bf16"
            elif self.w71_binding:
                attention = self.attn_binding.dispatch_kernel
                fast = b == 1 and self.w71_config.use_b1_fast_attn_reduce and "attn_reduce_fast" in self.capabilities
                v2h4_active = b == 16 and self.gqa_heads == 4 and "gqa_v2h4_s8" in self.capabilities
                if fast or v2h4_active:
                    dims.extend((self.gqa_heads, int(fast)))
            self.op(attention, [self.q, kc, vc, self.attn, pos, None if prefill else self.split_tmp], dims)
            self.linear(self.attn, layer["o"], self.mid, m, self.x, prefill=prefill)
            self.op("rmsnorm_bf16", [self.mid, layer["post"], self.norm, None], [m, c.d, 0, 0, 0], [c.eps])
            gate, up, down = layer["gate"], layer["up"], layer["down"]
            if c.experts:
                moe = self.moe_bindings.get(scope+"gate")
                self.op(
                    moe.router_kernel if moe and m <= 65535 else "moe_router_topk",
                    [
                        self.norm,
                        layer["router"],
                        self.ids,
                        self.probs,
                        None if prefill or loop or not self.trace_routes else self.routes,
                        pos,
                        self.router_logits,
                    ],
                    [m, c.experts, c.top, c.d, 1, self.capacity, i],
                )
                moe_ptrs = [
                    self.norm,
                    self.ids,
                    self.probs,
                    gate.data,
                    up.data,
                    down.data,
                    self.active,
                    self.partial,
                    self.x,
                    self.mid,
                    gate.meta,
                    up.meta,
                    down.meta,
                ]
                moe_dims = [m, c.experts, c.top, c.d, c.f, int(self.w.q4)]
                if self.w.q4 and self.q4_launches[scope+"gate"].grouped:
                    moe_ptrs.append(self.moe_work)
                    moe_dims = [m, c.experts, c.top, c.d, c.f, 2, self.moe_work_bytes]
                    launch = self.q4_launches[scope+"gate"]
                    if Q4LaunchV1 is not None:
                        validate_q4_arguments(launch, moe_ptrs, moe_dims, workspace_bytes=self.moe_work_bytes,
                                              op=scope+"gate", variant=self.w.variant, batch=m, top=c.top)
                if self.w.q4:
                    self._projection(scope+"gate", moe_ptrs, moe_dims, operands=(gate, up, down))
                else:
                    self.op("moe_bf16_decode", moe_ptrs, moe_dims)
            else:
                if self.w.q4 and self.q4_launches[scope+"gate"].kernel_key.endswith("_dual"):
                    self._projection(
                        scope+"gate",
                        [self.norm, gate.data, gate.meta, None, up.data, up.meta, None, self.gate],
                        [m, c.f, c.d, 1, 1],
                        operands=(gate, up),
                    )
                elif not prefill and not self.w.q4:
                    self.op(
                        "bf16_gemv_gate_up_silu",
                        [self.norm, gate.data, up.data, self.gate],
                        [m, c.f, c.d],
                    )
                else:
                    self.linear(self.norm, gate, self.gate, m, prefill=prefill)
                    self.linear(self.norm, up, self.up, m, prefill=prefill)
                    self.op("silu_mul_bf16", [self.gate, self.up, self.gate], [m * c.f, 0, 0])
                self.linear(self.gate, down, self.x, m, self.mid, prefill=prefill)
        # Only the final prompt row of each sequence is needed by the vocabulary projection.
        if prefill:
            for seq in range(b):
                x = self.x + ((seq + 1) * t - 1) * c.d * 2
                self.op(
                    "rmsnorm_bf16",
                    [x, self.w.norm, self.norm + seq * c.d * 2, None],
                    [1, c.d, 0, 0, 0],
                    [c.eps],
                )
        else:
            self.op("rmsnorm_bf16", [self.x, self.w.norm, self.norm, None], [b, c.d, 0, 0, 0], [c.eps])
        self.linear(self.norm, self.w.head, self.logits, b, logits=True)
        if loop:
            state, selected, bad = loop
            self.op("hip_loop_select", [self.logits, selected, bad, self.argmax_tmp, state],
                    [b, c.vocab])
            return
        self.op(
            "argmax_advance",
            [self.logits, self.out, self.tokens, self.pos, self.nf, self.argmax_tmp],
            [b, c.vocab],
        )

    def integer(self, ptr):
        return int(self.driver.download(ptr, 1, np.int32)[0])

    def begin(self, prompt):
        if prompt.shape != (self.batch, self.prefix) or prompt.dtype != np.int32:
            raise ValueError("invalid prompt batch")
        if prompt.min() < 0 or prompt.max() >= self.w.shape.vocab:
            raise ValueError("token out of range")
        self.driver.write(self.prompt, prompt)
        self.driver.write(self.pos, np.array([self.prefix - 1], np.int32))
        self.driver.fill(self.nf, 4)

    def parity(self, graph, *, independent=None):
        c = self.w.shape
        generated, top5, logits = [], {}, {}
        reports = []
        if independent is not None:
            from .w71c_cert import verify_independent_reference_parity
            source, ref_ids, ref_logits = independent
            if ref_ids.shape != (16, self.batch) or ref_logits.shape != (16, self.batch, c.vocab):
                raise ValueError("incomplete independent reference trace")
        for step in range(16):
            if step:
                graph.replay()
            if independent is not None:
                tokens = self.driver.download(self.out, self.batch, np.int32)
                scores = self.driver.download(self.logits, (self.batch, c.vocab))
                reports.append(verify_independent_reference_parity(
                    scores, ref_logits[step], tokens, ref_ids[step],
                    candidate_digest="selkie-hip-q4-v2", reference_digest=source))
                generated.append(int(tokens[0]))
            else:
                generated.append(self.integer(self.out))
            if step in CHECKS:
                self.op("log_softmax_top5", [self.logits, self.top_ids, self.top_logprobs], [1, c.vocab])
                ids = self.driver.download(self.top_ids, 5, np.int32)
                probs = self.driver.download(self.top_logprobs, 5)
                top5[str(step)] = list(zip(ids.tolist(), probs.tolist(), strict=True))
                logits[step] = (scores[0].copy() if independent is not None
                                else self.driver.download(self.logits, c.vocab))
        record = {"generated_ids": generated, "top5": top5}
        if reports:
            record["independent_reference"] = dict(
                reference_digest=source, tokens=self.batch * len(reports),
                passed=all(r.passed for r in reports),
                raw_max_kl_mbpb=max(r.raw_max_kl_mbpb for r in reports),
                zero_zero_mbpb_claim_admitted=all(r.can_claim_zero_zero_mbpb for r in reports))
        return record, logits

    def traffic(self, resident, *, route_trace=None):
        """Minimum logical reads per step. Weights shared across batch, KV private per sequence."""
        c = self.w.shape
        b = self.batch
        weights = resident - 2 * c.d * (c.vocab - b)
        if c.experts:
            if route_trace is None:
                route_trace = self.route_trace_summary(self.prefix + WARMUP, STEPS)
            expert_bytes = 3 * c.d * c.f * (9 / 16 if self.w.q4 else 2)
            weights -= c.experts * c.layers * expert_bytes
            weights += route_trace["compulsory_moe_bytes_per_step"]
        # Read both caches through the current position, inclusive.
        avg_len = self.prefix + WARMUP + (STEPS + 1) / 2
        return weights + 4 * b * c.layers * c.kv * c.hd * avg_len


def parity_metrics(record, logits, reference):
    got, expected = record["generated_ids"], reference["generated_ids"]
    mismatches = [i for i, (a, b) in enumerate(zip(got, expected, strict=True)) if a != b]
    hits, overlap, errors = [], [], []
    for i in CHECKS:
        actual, target = record["top5"][str(i)], reference["top5"][str(i)]
        hits.append(actual[0][0] == target[0][0])
        overlap.append(len(dict(actual).keys() & dict(target).keys()) / 5)
        # Score all five reference IDs, even when a token fell out of our top five.
        shifted = logits[i].astype(np.float64) - float(logits[i].max())
        logp = shifted - np.log(np.exp(shifted).sum())
        errors.extend(abs(float(logp[token]) - value) for token, value in target)
    return {
        "exact_token_match_rate": 1 - len(mismatches) / len(got),
        "first_mismatch_pos": mismatches[0] if mismatches else None,
        "top1_match_rate": sum(hits) / len(hits),
        "top5_overlap": sum(overlap) / len(overlap),
        "top5_logprob_max_abs_diff": max(errors),
    }


def compare_codecs(record, logits, baseline, bf_logits):
    matches = [a == b for a, b in zip(record["generated_ids"], baseline["generated_ids"], strict=True)]
    corr = []
    for i in CHECKS:
        x, y = logits[i].astype(np.float64), bf_logits[i].astype(np.float64)
        x -= x.mean()
        y -= y.mean()
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        if not denom or not np.isfinite(denom):
            raise ValueError("invalid logit variance")
        corr.append(float(x @ y / denom))
    # Prediction i sees tokens [0, i). Include the first disagreement itself,
    # then separate subsequent predictions conditioned on different histories.
    shared = [v for i, v in zip(CHECKS, corr, strict=True) if all(matches[:i])]
    return {
        "q4_vs_bf16_token_match_rate": sum(matches) / len(matches),
        "q4_vs_bf16_top1_match": sum(matches[i] for i in CHECKS) / len(CHECKS),
        "q4_vs_bf16_logit_corr": sum(corr) / len(corr),
        "q4_vs_bf16_logit_corr_by_position": dict(zip(map(str, CHECKS), corr, strict=True)),
        "q4_vs_bf16_shared_prefix_logit_corr": sum(shared) / len(shared),
    }


def _episode(driver, weights, prompt, resident, target=None, *, capacity=None, benchmark=False,
             w71_config=None, w71_binding=None, independent=None):
    b, prefix = prompt.shape
    benchmark = benchmark or target is not None
    expected = WARMUP + STEPS if benchmark else 15
    if capacity is not None and capacity < prefix + expected:
        raise ValueError("cache capacity too small for replay window")
    receipt, logits = {}, None
    before, captures = driver.leaked_bytes, driver.captures
    with _storage(driver, receipt) as (alloc, capture):
        session = Session(driver, alloc, weights, b, prefix, capacity,
                          w71_config=w71_config, w71_binding=w71_binding)
        receipt.update(batch=b, prefix=prefix, capacity=session.capacity)
        if session.w71_binding:
            receipt["geometry"] = session.geometry_receipt()
        session.begin(prompt)
        if target is not None and (b, prefix) == (1, 512):
            # Warm the GPU on the same stream before TTFT without advancing the KV cache.
            driver.write(session.norm, np.zeros(weights.shape.d, np.uint16))
            for _ in range(8):
                session.linear(session.norm, weights.head, session.logits, b, logits=True)
        receipt["ttft_ms"] = driver.time_ms(lambda: session.forward(True), iters=1)
        if not math.isfinite(receipt["ttft_ms"]) or receipt["ttft_ms"] <= 0:
            raise RuntimeError("invalid prefill timing")
        if session.integer(session.pos) != prefix:
            raise RuntimeError("prefill position did not advance")
        graph = capture(lambda: session.forward(False))
        if not benchmark:
            record, logits = session.parity(graph, independent=independent)
            receipt.update(record)
        else:
            graph.replay(WARMUP)
            elapsed = driver.time_ms(lambda: graph.replay(STEPS), iters=1)
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("invalid decode timing")
            tpot = elapsed / STEPS
            rate = b * 1000 / tpot
            if weights.shape.experts:
                receipt["route_trace"] = session.route_trace_summary(prefix + WARMUP, STEPS)
            compulsory = session.traffic(resident, route_trace=receipt.get("route_trace"))
            bandwidth = compulsory / tpot / 1e6
            receipt.update(
                tpot_ms=tpot,
                decode_tok_s=rate,
                effective_gbs=bandwidth,
                compulsory_bytes_per_tok=compulsory / b,
                hbm_ceiling_pct=100 * bandwidth / HBM_GBS,
                warmup_steps=WARMUP,
                decode_steps=STEPS,
            )
            if target is not None:
                receipt.update(vllm_decode_tok_s=target, speedup_vs_vllm=rate / target)
        if graph.launches != expected or session.integer(session.pos) != prefix + expected:
            raise RuntimeError("unexpected decode replay count or cache position")
        receipt.update(
            nonfinite_count=session.integer(session.nf), recaptures=driver.captures - captures - 1
        )
    receipt["leaked_bytes"] = driver.leaked_bytes - before
    if any(receipt[k] for k in ("leaked_bytes", "nonfinite_count", "recaptures", "verify_zero_u64")):
        raise RuntimeError(f"invalid decode run: {receipt}")
    return receipt, logits


@contextmanager
def _loaded_weights(reader, shape, codec, variant, receipt, *, lm_head_bf16=False):
    with LiveHipGraphDriver() as driver:
        with _storage(driver, receipt) as (alloc, _):
            weights = Weights(
                driver, alloc, reader, shape, codec, variant, receipt, lm_head_bf16=lm_head_bf16
            )
            resident = receipt["resident_weight_bytes"] = driver.leaked_bytes
            yield driver, weights, resident
        receipt.update(leaked_bytes=driver.leaked_bytes, recaptures=driver.recaptures)
        if receipt["leaked_bytes"] or receipt["recaptures"] or receipt["verify_zero_u64"]:
            raise RuntimeError("unclean model teardown")


def run_real_models(models=tuple(MODELS), codecs=CODECS, variant=0, models_root=None):
    """Always obtain a BF16 parity reference before Q4, even for Q4-only timing."""
    models, codecs = selections(models, MODELS), selections(codecs, CODECS)
    if type(variant) is not int or variant not in (0, 1, 2):
        raise ValueError("unknown variant")
    result = {
        "ok": True,
        "variant": variant,
        "reference": "vLLM 0.32.1",
        "scope": "Completion and memory checks determine ok. Token parity is reported independently.",
        "bandwidth": "Unique active weights and BF16 KV reads per batch, averaged over timed steps.",
        "hbm_read_gbs": HBM_GBS,
        "benchmark_prompts": "independent seeded token IDs, excluding special tokens",
        "models": {},
    }
    for name in models:
        c, ref = MODELS[name], REFERENCES[name]
        prompt = np.array([ref["prompt_ids"]], np.int32)
        runs = result["models"][name] = {}
        with SafetensorsShardReader(resolve_models_root(models_root, model_folder=c.folder) / c.folder) as reader:
            for codec in CODECS:
                if codec == "q4_g64" and codec not in codecs:
                    continue
                run = runs[codec] = {"benchmarks": {}}
                with _loaded_weights(reader, c, codec, variant, run) as (driver, weights, resident):
                    record, logits = _episode(driver, weights, prompt, resident)
                    record.update(parity_metrics(record, logits, ref))
                    record["exact_match"] = record["first_mismatch_pos"] is None
                    record["prompt_ids"] = ref["prompt_ids"]
                    run["parity"] = record
                    if codec == "bf16":
                        baseline, bf_logits = record, logits
                    else:
                        record.update(compare_codecs(record, logits, baseline, bf_logits))
                    if codec in codecs:
                        for label, target in ref["vllm_targets"].items():
                            b, prefix = map(int, label[1:].split("_P"))
                            tokens = np.random.default_rng(42).integers(
                                0, 120000, (b, prefix), dtype=np.int32
                            )
                            bench, _ = _episode(driver, weights, tokens, resident, target)
                            run["benchmarks"][label] = bench
    return result


def logit_metrics(actual, reference):
    """Compare a single vocabulary row. KL is reference to actual, in nats."""
    x, y = np.asarray(actual, np.float64), np.asarray(reference, np.float64)
    if x.ndim != 1 or x.shape != y.shape or not x.size:
        raise ValueError("expected two aligned logit vectors")
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if not denom or not math.isfinite(denom):
        raise ValueError("invalid logit norm")

    def log_probs(values):
        shifted = values - values.max()
        return shifted - np.log(np.exp(shifted).sum())

    p, q = log_probs(y), log_probs(x)
    return {
        "max_abs": float(np.max(np.abs(x - y))),
        "kl": max(0.0, float(np.exp(p) @ (p - q))),
        "cosine_corr": float(x @ y / denom),
        "top1_match": bool(x.argmax() == y.argmax()),
    }


def _batched_parity(driver, weights, resident, prompt, batch, baselines, *, reference=None):
    # Keep row zero identical and use independent neighbors to expose cross-row reads.
    tokens = np.random.default_rng(42).integers(0, 120000, (batch, prompt.size), dtype=np.int32)
    tokens[0] = prompt[0]
    record, logits = _episode(driver, weights, tokens, resident, **_reference_options(reference, tokens))
    for name, (baseline, reference) in baselines.items():
        record[name] = logit_metrics(logits[0], reference[0])
        record[name]["decode_by_position"] = {
            str(i): logit_metrics(logits[i], reference[i])
            for i in CHECKS
            if i and record["generated_ids"][:i] == baseline["generated_ids"][:i]
        }
    return record


def _pareto_1k1k(benchmarks):
    identity = dict(engine="selkie", model="Qwen3-8B-Q4", label="4bit")
    results = []
    for batch, bench in benchmarks.items():
        tpot = bench["tpot_ms"]
        results.append(
            dict(
                **identity,
                host="mi300x",
                profile="1k1k",
                isl=1024,
                osl=1024,
                concurrency=int(batch),
                failed_requests=0,
                interactivity_tok_s_per_user=1000 / tpot,
                output_throughput_tok_s=int(batch) * 1000 / tpot,
                ttft_ms=bench["ttft_ms"],
                tpot_ms=tpot,
                effective_gbs=bench["effective_gbs"],
                hbm_ceiling_pct=bench["hbm_ceiling_pct"],
            )
        )
    return dict(
        **identity, schema_version=1, host_tag="mi300x", engine_version="pass5-pareto", results=results
    )


def _compare_q4_variants(record, prior):
    record["matches_vs_v1"] = sum(
        a == b for a, b in zip(record["generated_ids"], prior["generated_ids"], strict=True)
    )
    record["exact_match_vs_v1"] = record["exact_match"] = record["matches_vs_v1"] == 16


def _llama_q4_b1(storage, lm_head_bf16, models_root=None):
    """Measure the matched Q4 reference locally. The vLLM timing is a separate comparison."""
    name = "Llama-3-8B"
    shape, ref = MODELS[name], REFERENCES[name]
    prompt = np.array([ref["prompt_ids"]], np.int32)
    tokens = np.random.default_rng(42).integers(0, 120000, (1, 512), dtype=np.int32)
    result = {
        "model": name,
        "prompt_ids": ref["prompt_ids"],
        "reference": "Matched Q4 variant 1 with the same output head, prompts and replay window",
    }
    with SafetensorsShardReader(resolve_models_root(models_root, model_folder=shape.folder) / shape.folder) as reader:
        for variant in (1, 2):
            key = f"llama_q4_v{variant}"
            storage[key] = {}
            with _loaded_weights(
                reader, shape, "q4_g64", variant, storage[key], lm_head_bf16=lm_head_bf16
            ) as (driver, weights, resident):
                record, logits = _episode(driver, weights, prompt, resident)
                record.update(parity_metrics(record, logits, ref))
                record["exact_match_vs_vllm"] = record["generated_ids"] == ref["generated_ids"]
                bench, _ = _episode(driver, weights, tokens, resident, ref["vllm_targets"]["B1_P512"])
                if variant == 1:
                    result["q4_v1"] = {"parity": record, "B1_P512": bench}
                else:
                    _compare_q4_variants(record, result["q4_v1"]["parity"])
                    result.update(parity=record, B1_P512=bench)
    rate = result["B1_P512"]["decode_tok_s"]
    baseline = result["q4_v1"]["B1_P512"]["decode_tok_s"]
    floor = 314.0 if lm_head_bf16 else 241.6
    result.update(speedup_vs_v1=rate / baseline, floor_tok_s=floor,
                  nonregression=rate >= max(floor, baseline))
    result["ok"] = result["parity"]["exact_match_vs_v1"] and result["nonregression"]
    return result


def _profile_benchmarks(driver, weights, resident, prefix, batches):
    results = {}
    for batch in batches:
        tokens = np.random.default_rng(42).integers(0, 120000, (batch, prefix), dtype=np.int32)
        results[str(batch)], _ = _episode(
            driver, weights, tokens, resident, capacity=prefix + 1024, benchmark=True
        )
    return results


def _check_batched_parity(parity):
    """Gate row zero against Q4 B=1 at prefill and shared-prefix decode positions."""
    prefill, decode = [], []

    def passes(point, floor):
        return point["cosine_corr"] >= floor and point["kl"] <= 0.0005 and point["top1_match"]

    for row in parity["batched"].values():
        metrics = row["vs_q4_b1"]
        positions = metrics["decode_by_position"].values()
        prefill.append(metrics)
        decode.extend(positions)
        row["ok"] = bool(positions) and passes(metrics, 0.99998) and all(
            passes(point, 0.99997) for point in positions
        )
    parity.update(
        min_prefill_cosine=min(point["cosine_corr"] for point in prefill),
        min_decode_cosine=min((point["cosine_corr"] for point in decode), default=None),
        max_kl=max(point["kl"] for point in prefill + decode),
    )


def _reference_options(reference, prompt):
    """Read one batch at a time. NPZ logits and IDs are step-major, including prefill."""
    if reference is None:
        return {}
    path, model, tokenizer_digest, head_bf16 = reference
    batch = len(prompt)
    with np.load(path, allow_pickle=False) as data:
        for key, value in (("model", model), ("tokenizer_digest", tokenizer_digest),
                           ("quant", "q4_g64"), ("lm_head_bf16", head_bf16)):
            if data[key].item() != value:
                raise ValueError(f"independent reference {key} mismatch")
        if not np.array_equal(data[f"prompt_ids_{batch}"], prompt):
            raise ValueError("independent reference prompts mismatch")
        return dict(independent=(data["reference_digest"].item(), data[f"token_ids_{batch}"],
                                 data[f"logits_{batch}"]))


def run_pass4_cert(lm_head_bf16=False, include_8k1k=False, models_root=None, *, w71_reference=None):
    """Certify greedy tokens and measure a fixed decode window with 1,024 output slots.

    Wave 71 certification requires a separately produced NPZ on the execution host.
    Scalar fields are model ("Qwen3-8B"), quant ("q4_g64"), lm_head_bf16 (bool),
    tokenizer_digest (SHA-256 of tokenizer.json) and reference_digest (source tag).
    For B in 1, 4, 16, 64 provide prompt_ids_B [B, prefix], token_ids_B [16, B]
    and logits_B [16, B, vocab]. Use the fixed prompt and _batched_parity neighbors.
    """
    name = "Qwen3-8B"
    c, ref = MODELS[name], REFERENCES[name]
    prompt = np.array([ref["prompt_ids"]], np.int32)
    wave71 = os.getenv("SELKIE_W71_BINDING", "1") != "0"
    reference = None
    if w71_reference is not None:
        tokenizer = resolve_models_root(models_root) / c.folder / "tokenizer.json"
        reference = (w71_reference, name, sha256(tokenizer.read_bytes()).hexdigest(), lm_head_bf16)
    parity = {"prompt_ids": ref["prompt_ids"], "reference": "vLLM 0.32.1", "batched": {}}
    storage = {}
    with SafetensorsShardReader(resolve_models_root(models_root) / c.folder) as reader:
        for key, codec, variant in (("bf16", "bf16", 2), ("q4_v1", "q4_g64", 1), ("q4_v2", "q4_g64", 2)):
            storage[key] = {}
            with _loaded_weights(
                reader, c, codec, variant, storage[key], lm_head_bf16=lm_head_bf16
            ) as (driver, weights, resident):
                options = _reference_options(reference, prompt) if key == "q4_v2" else {}
                record, logits = _episode(driver, weights, prompt, resident, **options)
                parity[key] = record
                record.update(parity_metrics(record, logits, ref))
                record["exact_match_vs_vllm"] = record["generated_ids"] == ref["generated_ids"]
                if codec == "bf16":
                    record["exact_match"] = record["exact_match_vs_vllm"]
                    baseline, bf_logits = record, logits
                    continue
                record.update(compare_codecs(record, logits, baseline, bf_logits))
                if variant == 1:
                    continue
                _compare_q4_variants(record, parity["q4_v1"])
                baselines = {"vs_q4_b1": (record, logits), "vs_bf16_b1": (baseline, bf_logits)}
                for b in (4, 16, 64):
                    parity["batched"][str(b)] = _batched_parity(
                        driver, weights, resident, prompt, b, baselines, reference=reference
                    )
                benchmarks = _profile_benchmarks(driver, weights, resident, 1024, (1, 4, 16, 64))
                if include_8k1k:
                    long_benchmarks = _profile_benchmarks(
                        driver, weights, resident, 8192, (1, 4, 16)
                    )

    moe_name = "Qwen3-30B-A3B"
    c = MODELS[moe_name]
    storage["moe"] = {}
    with SafetensorsShardReader(resolve_models_root(models_root) / c.folder) as reader:
        with _loaded_weights(
            reader, c, "q4_g64", 2, storage["moe"], lm_head_bf16=lm_head_bf16
        ) as (driver, weights, resident):
            tokens = np.random.default_rng(42).integers(0, 120000, (4, 512), dtype=np.int32)
            target = REFERENCES[moe_name]["vllm_targets"]["B4_P512"]
            moe, _ = _episode(driver, weights, tokens, resident, target)
            if wave71:
                moe["benchmarks_1k1k"] = _profile_benchmarks(driver, weights, resident, 1024, (16, 64))
    moe.update(model=moe_name, floor_tok_s=640.0 if lm_head_bf16 else 388.7)
    moe["ok"] = moe["decode_tok_s"] >= moe["floor_tok_s"]
    _check_batched_parity(parity)
    parity["ok"] = (
        parity["bf16"]["exact_match_vs_vllm"] and parity["q4_v2"]["exact_match_vs_v1"]
        and all(row["ok"] for row in parity["batched"].values())
    )
    if wave71 or reference is not None:
        rows = [parity["q4_v2"], *(parity["batched"][str(b)] for b in (4, 16, 64))]
        checks = [row.get("independent_reference", {}) for row in rows]
        parity["independent_reference_passed"] = all(check.get("passed") for check in checks)
        parity["ok"] &= parity["independent_reference_passed"]
        parity["zero_zero_mbpb_claim_admitted"] = parity["ok"] and all(
            check.get("zero_zero_mbpb_claim_admitted") for check in checks)
    llama = _llama_q4_b1(storage, lm_head_bf16, models_root=models_root)
    result = {
        "ok": parity["ok"] and moe["ok"] and llama["ok"],
        "model": name,
        "codec": "q4_g64",
        "lm_head_bf16": lm_head_bf16,
        "include_8k1k": include_8k1k,
        "variant": 2,
        "scope": "1k1k reserves 1,024 output slots. Rates use 64 graph steps after 20 warmups. "
        "Baseline comparisons sample row zero. Independent Q4 checks cover all 16 tokens of every row.",
        "hbm_read_gbs": HBM_GBS,
        "parity": parity,
        "storage": storage,
        "benchmarks": benchmarks,
        "pareto_1k1k": _pareto_1k1k(benchmarks),
        "moe": moe,
        "llama_q4_b1": llama,
    }
    if include_8k1k:
        result["benchmarks_8k1k"] = long_benchmarks
    return result
