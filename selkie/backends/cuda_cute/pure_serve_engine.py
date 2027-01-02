"""Single and batched CUDA inference. All mutable device state belongs to an episode."""
from __future__ import annotations

from contextlib import ExitStack
import ctypes as ct
from dataclasses import dataclass
import json
import math
import mmap
import os
from pathlib import Path
import struct
from threading import RLock

import numpy as np

from selkie.pack import pack_q4_g64
from . import cuda_libs, pure_decode, pure_moe, pure_wave48, tcgen05_w4a16


@dataclass(frozen=True)
class _Decoder:
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    theta: float
    scaling: float | tuple[float, ...]
    shapes: dict[str, tuple[int, ...]]
    width: int
    ffn: int
    group_size: int = 0
    moe_experts: int = 0
    moe_top_k: int = 0
    moe_ffn: int = 0
    norm_topk_prob: bool = False
    quant_format: str = ""
    sliding_window: int = 0


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate checkpoint JSON key")
    return obj


def _float32(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32, copy=False)


def _cast(a: np.ndarray, bf16: bool) -> np.ndarray:
    dtype = np.uint16 if bf16 else np.float16
    if a.dtype == dtype:
        return a
    x = _float32(a)
    if not bf16:
        return x.astype(np.float16)
    bits = x.view(np.uint32)
    # Round to nearest even and keep NaNs distinct from infinity.
    rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    rounded[np.isnan(x)] = 0x7fc0
    return rounded


def _pack_panel(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Four adjacent output rows per uint4, with one FP16 scale/bias pair per group."""
    n, k = a.shape
    if n % 4 or k % 64:
        raise ValueError("Q4 panels require N divisible by 4 and K divisible by 64")
    codes, scale, bias = pack_q4_g64(_float32(a))
    pairs = np.stack((scale, bias), -1).view(np.uint32)
    return tuple(x.reshape(n // 4, 4, -1).transpose(0, 2, 1).copy() for x in (codes, pairs))


# AutoAWQ GEMM stores even columns first. Index by logical output column.
_AWQ_SHIFTS = (0, 4, 1, 5, 2, 6, 3, 7)


def _dequant_awq(qweight: np.ndarray, qzeros: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Host reference in [K, N] order."""
    def unpack(words):
        codes = (words.view(np.uint32)[..., None] >> (4 * np.array(_AWQ_SHIFTS))) & 15
        return codes.reshape(len(words), -1).astype(np.float32)

    q = unpack(qweight).reshape(len(scales), -1, scales.shape[1])
    return ((q - unpack(qzeros)[:, None]) * _float32(scales)[:, None]).reshape(len(qweight), -1)


def _shards(path: Path, shapes: dict):
    """Validate all headers and file boundaries before allocating any device weights."""
    index = path / "model.safetensors.index.json"
    if index.exists():
        index_data = json.loads(index.read_bytes(), object_pairs_hook=_unique)
        files = index_data.get("weight_map") if isinstance(index_data, dict) else None
        if (not isinstance(files, dict) or files.keys() != shapes.keys()
                or not all(isinstance(name, str) for name in files.values())):
            raise ValueError("weight index does not match config.json")
        names = sorted(set(files.values()))
    else:
        files = None
        names = [p.name for p in path.glob("*.safetensors")]
        if len(names) != 1:
            raise ValueError("provide a single .safetensors file or model.safetensors.index.json")
    types = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "I32": np.int32, "I64": np.int64}
    seen, shards = set(), {}
    for name in names:
        shard = path / name
        if (Path(name).name != name or "\\" in name or not name.endswith(".safetensors")
                or shard.resolve().parent != path.resolve()):
            raise ValueError("invalid safetensors shard name")
        with shard.open("rb") as f:
            length = os.fstat(f.fileno()).st_size
            size = int.from_bytes(f.read(8), "little")
            if not 2 <= size <= min(100_000_000, length - 8):
                raise ValueError(f"invalid safetensors header length in {name}")
            header = json.loads(f.read(size), object_pairs_hook=_unique)
        if not isinstance(header, dict):
            raise ValueError(f"invalid safetensors header in {name}")
        metadata = header.pop("__metadata__", {})
        if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
            raise ValueError(f"invalid safetensors metadata in {name}")
        for key, info in header.items():
            if (not isinstance(info, dict) or not isinstance(info.get("dtype"), str)
                    or not isinstance(info.get("shape"), list)
                    or not isinstance(info.get("data_offsets"), list) or len(info["data_offsets"]) != 2
                    or not all(type(i) is int for i in info["data_offsets"])):
                raise ValueError(f"invalid safetensors entry {key} in {name}")
        entries = shards[shard] = []
        offset = 0
        for key, info in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
            start, end = info["data_offsets"]
            dtype = types.get(info["dtype"])
            if (key not in shapes or key in seen or (files is not None and files[key] != name)
                    or dtype is None or (dtype == np.int64) != key.endswith(".weight_shape")
                    or (dtype == np.int32) != key.endswith((".qweight", ".qzeros", ".weight_packed", ".g_idx"))
                    or (key.endswith((".scales", ".weight_scale")) and dtype == np.float32)
                    or not all(type(i) is int for i in info["shape"]) or tuple(info["shape"]) != shapes[key]
                    or start != offset
                    or end - start != np.dtype(dtype).itemsize * math.prod(shapes[key])
                    or end + size + 8 > length):
                raise ValueError(f"unsupported or invalid safetensors entry {key} in {name}")
            entries.append((key, dtype, 8 + size + start))
            offset = end
            seen.add(key)
        if offset + size + 8 != length:
            raise ValueError(f"unexpected trailing data in {name}")
    if shapes.keys() - seen:
        raise ValueError(f"checkpoint is missing {min(shapes.keys() - seen)}")
    return shards


def _awq_panel(n: int, k: int) -> bool:
    return n % 4 == 0 and k % 8 == 0


def _fast_layout(cfg, q4):
    return (cfg.head_dim == 128 and cfg.width % 8 == cfg.ffn % 8 == 0
            and not q4 and cfg.group_size % 8 == 0)


def select_kernel_profile(driver, cfg, bf16, requested=None):
    """Resolve the module before the first checkpoint tensor is repacked."""
    if requested is not None and requested not in pure_wave48.DEVICES.values():
        pure_decode.profile_config(requested)
        return requested
    eligible = pure_wave48.eligible_profile(driver, cfg, bf16=bf16,
                                            pair_packed=cfg.group_size == 128 and not bf16)
    if eligible and requested in (None, eligible):
        return eligible
    return pure_decode.device_profile(driver.compute_major, driver.compute_minor)


def _vocab_stride(vocab):
    return (vocab + 127) // 128 * 128


def _upload_awq(driver, cfg: _Decoder, key: str, a: np.ndarray) -> int:
    """Repack each component independently, including when split across shards."""
    prefix, kind = key.rsplit(".", 1)
    k, words = cfg.shapes[prefix + ".qweight"]
    n = words * 8
    if not _awq_panel(n, k):
        return driver.upload(a)
    mode = ("qweight", "qzeros", "scales").index(kind)
    cols = k // 8 if mode == 0 else k // cfg.group_size
    count = (n // 4) * cols
    dst = driver.alloc(count * (16, 4, 8)[mode], driver.stack)
    with ExitStack() as staging:
        src = driver.upload(a, staging)
        kernel = "repack_awq_pair" if mode == 0 and getattr(driver, "pair_packed", False) else "repack_awq"
        driver.launch(kernel, _ceil(count, 256), 256, (src, dst), (n, cols, mode))
        driver.sync()
    return dst


def load_weights(driver, path: Path, cfg: _Decoder, bf16: bool, q4: bool) -> dict[str, int]:
    weights = {}
    shards = _shards(path, cfg.shapes)
    embed, head = "model.embed_tokens.weight", "lm_head.weight"
    vocab = cfg.shapes[embed][0]
    # Serial-only layouts always use GEMV and can retain tied storage.
    pad = _vocab_stride(vocab) - vocab if _fast_layout(cfg, q4) else 0
    head_source = head if head in cfg.shapes else embed
    if cfg.group_size:
        driver.load_kernels(cfg, bf16)
    if cfg.moe_experts:
        weights = pure_moe.load_weights(driver, cfg, shards, pad)
        shards = {}
    coalesce = (not cfg.group_size and not q4 and not cfg.moe_experts
                and hasattr(driver, "copy_d2d"))
    # Hold coalescible layer projections in temporary stacks so peak stays <= +1 layer.
    temp_stacks: dict[tuple[int, str], ExitStack] = {}
    temp_keys: dict[tuple[int, str], list[tuple[str, int, int]]] = {}
    try:
        for shard, entries in shards.items():
            with shard.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                for key, dtype, offset in entries:
                    a = np.ndarray(cfg.shapes[key], dtype=dtype, buffer=data, offset=offset)
                    if pad and key == head_source:
                        a = _cast(a, bf16)
                        if key == embed:
                            weights[embed] = driver.upload(a)
                        weights[head] = driver.upload(np.pad(a, ((0, pad), (0, 0))))
                    elif cfg.group_size and key.endswith((".qweight", ".qzeros", ".scales")):
                        weights[key] = _upload_awq(driver, cfg, key, a if dtype == np.int32 else _cast(a, bf16))
                    elif q4 and key.endswith("_proj.weight"):
                        codes, pairs = _pack_panel(a)
                        weights[key] = driver.upload(codes)
                        weights[key + ".pairs"] = driver.upload(pairs)
                        del codes, pairs
                    elif coalesce and key.endswith("_proj.weight"):
                        parts = key.split(".")
                        if len(parts) == 6 and parts[0] == "model" and parts[1] == "layers" and parts[5] == "weight":
                            li = int(parts[2])
                            proj = parts[4]
                            grp = "qkv" if proj in ("q_proj", "k_proj", "v_proj") else (
                                "gu" if proj in ("gate_proj", "up_proj") else None)
                            if grp is not None:
                                prefix = f"model.layers.{li}.{parts[3]}."
                                names = ("q", "k", "v") if grp == "qkv" else ("gate", "up")
                                no_bias = not any(prefix + nm + "_proj.bias" in cfg.shapes for nm in names)
                                sizes_ok = all(
                                    (prefix + nm + "_proj.weight" in cfg.shapes
                                     and math.prod(cfg.shapes[prefix + nm + "_proj.weight"]) * 2 % 256 == 0)
                                    for nm in names
                                )
                                if no_bias and sizes_ok:
                                    gid = (li, grp)
                                    st = temp_stacks.setdefault(gid, ExitStack())
                                    arr = _cast(a, bf16)
                                    ptr = driver.upload(arr, st)
                                    weights[key] = ptr
                                    temp_keys.setdefault(gid, []).append((key, ptr, arr.nbytes))
                                    if len(temp_keys[gid]) == len(names):
                                        ordered = [(prefix + nm + "_proj.weight") for nm in names]
                                        by_k = {k: (p, nb) for k, p, nb in temp_keys[gid]}
                                        total = sum(by_k[k][1] for k in ordered)
                                        dst = driver.alloc(total, driver.stack)
                                        off = 0
                                        for k in ordered:
                                            p, nb = by_k[k]
                                            driver.copy_d2d(dst + off, p, nb)
                                            weights[k] = dst + off
                                            off += nb
                                        out_name = "qkv_proj.weight" if grp == "qkv" else "gate_up_proj.weight"
                                        weights[prefix + out_name] = dst
                                        driver.sync()
                                        st.close()
                                        del temp_stacks[gid], temp_keys[gid]
                                    del a
                                    continue
                        weights[key] = driver.upload(a if dtype == np.int32 else _cast(a, bf16))
                    else:
                        weights[key] = driver.upload(a if dtype == np.int32 else _cast(a, bf16))
                    del a
    finally:
        for st in temp_stacks.values():
            st.close()
    weights.setdefault(head, weights[embed])
    freq = cfg.theta ** (-np.arange(0, cfg.head_dim, 2, dtype=np.float32) / cfg.head_dim)
    if isinstance(cfg.scaling, tuple):
        factor, low, high, context = cfg.scaling
        blend = np.clip((context * freq / (2 * math.pi) - low) / (high - low), 0, 1)
        freq *= blend + (1 - blend) / factor
    weights["freq"] = driver.upload(freq.astype(np.float32))
    return weights


_P, _Z, _ref = ct.c_void_p, ct.c_size_t, ct.byref


def _library():
    return cuda_libs.load_nvrtc()


def _check(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} returned {status}")


def _optional_query(lib, name, *args):
    fn = getattr(lib, name, None)
    if fn is None:
        return False
    try:
        return fn(*args) == 0
    except (AttributeError, OSError, RuntimeError, TypeError, ct.ArgumentError):
        return False


def _attributes(lib, query, handle, fields):
    result = {}
    for name, index in fields.items():
        value = ct.c_int()
        if _optional_query(lib, query, _ref(value), index, handle):
            result[name] = value.value
    return result


def _compile(source: str, major: int, minor: int) -> bytes:
    """Compile in memory with NVRTC. No host executable or shared object is built."""
    cc = major * 10 + minor
    targets = [f"sm_{cc}a" if cc in (100, 103) else f"sm_{cc}"]
    if major == 10:
        targets.append("sm_100")
    targets.append(f"compute_{min(cc, 89)}")
    return _compile_targets(source, targets)


def _compile_tcgen05(source: str, major: int, minor: int) -> bytes:
    if (major, minor) not in tcgen05_w4a16.SUPPORTED_CC:
        raise ValueError("unsupported tcgen05 compute capability")
    cc = major * 10 + minor
    return _compile_targets(source, [f"sm_{cc}a", f"compute_{cc}a"])


def _compile_targets(source, targets):
    root = cuda_libs.toolkit_root()
    rtc = _library()
    errors = []
    for target in targets:
        ptx = target.startswith("compute")
        prog = _P()
        _check(rtc.nvrtcCreateProgram, _ref(prog), source.encode(), b"serve.cu", 0, None, None)
        try:
            opts = (ct.c_char_p * 3)(b"--std=c++17", f"-I{root}/include".encode(),
                                     f"--gpu-architecture={target}".encode())
            if not rtc.nvrtcCompileProgram(prog, len(opts), opts):
                kind = "PTX" if ptx else "CUBIN"
                size = _Z()
                _check(getattr(rtc, f"nvrtcGet{kind}Size"), prog, _ref(size))
                buf = ct.create_string_buffer(size.value)
                _check(getattr(rtc, f"nvrtcGet{kind}"), prog, buf)
                return buf.raw
            size = _Z()
            _check(rtc.nvrtcGetProgramLogSize, prog, _ref(size))
            log = ct.create_string_buffer(size.value)
            _check(rtc.nvrtcGetProgramLog, prog, log)
            errors.append(log.value.decode(errors="replace"))
        finally:
            _check(rtc.nvrtcDestroyProgram, _ref(prog))
    raise RuntimeError("CUDA compilation failed: " + "\n".join(errors))


class _CublasLtMatmulAlgo(ct.Structure):
    _fields_ = [("data", ct.c_uint64 * 8)]


class _CublasLtMatmulHeuristicResult(ct.Structure):
    _fields_ = [
        ("algo", _CublasLtMatmulAlgo),
        ("workspaceSize", ct.c_size_t),
        ("state", ct.c_int),
        ("wavesCount", ct.c_float),
        ("reserved", ct.c_int * 4),
    ]


_CUBLASLT_WORKSPACE_BYTES = 16 << 20
_CUBLASLT_WORKSPACE_MIN_FREE = 128 << 20


class _Blas:
    """Column-major Y[N,T] = W[K,N]^T X[K,T] (+ beta*C), with FP32 accumulation and cached algorithms."""
    def __init__(self, stack: ExitStack, bf16: bool, driver=None):
        self.lib = lib = cuda_libs.load_cublaslt()
        self.stack, self.dtype, self.driver = stack, 14 if bf16 else 2, driver
        self.handle, self.desc = _P(), _P()
        _check(lib.cublasLtCreate, _ref(self.handle))
        stack.callback(_check, lib.cublasLtDestroy, self.handle)
        _check(lib.cublasLtMatmulDescCreate, _ref(self.desc), 68, 0)  # COMPUTE_32F, R_32F
        stack.callback(_check, lib.cublasLtMatmulDescDestroy, self.desc)
        _check(lib.cublasLtMatmulDescSetAttribute, self.desc, 3, _ref(ct.c_int(1)), _Z(4))
        # The driver owns a single stream. Captured graphs retain this address
        # for their entire lifetime, including across episode boundaries.
        self.workspace_ptr = self.workspace_bytes = 0
        if driver is not None and hasattr(driver, "alloc"):
            free_mem = _free_memory(driver)
            if free_mem is None or free_mem >= _CUBLASLT_WORKSPACE_BYTES + _CUBLASLT_WORKSPACE_MIN_FREE:
                try:
                    self.workspace_ptr = driver.alloc(_CUBLASLT_WORKSPACE_BYTES, stack)
                except (MemoryError, OSError, RuntimeError):
                    pass  # A failed reservation still permits zero-workspace algorithms.
                if self.workspace_ptr:
                    self.workspace_bytes = _CUBLASLT_WORKSPACE_BYTES
                    if hasattr(driver, "wipe"):
                        stack.callback(self._wipe_workspace)
        self.pref = _P()
        self.pref_ws0 = _P()
        self.has_heuristic = False
        self.has_pref_ws0 = False
        if (hasattr(lib, "cublasLtMatmulPreferenceCreate")
                and hasattr(lib, "cublasLtMatmulAlgoGetHeuristic")):
            try:
                _check(lib.cublasLtMatmulPreferenceCreate, _ref(self.pref))
                stack.callback(_check, lib.cublasLtMatmulPreferenceDestroy, self.pref)
                _check(lib.cublasLtMatmulPreferenceSetAttribute, self.pref, 1,
                       _ref(ct.c_size_t(self.workspace_bytes)), _Z(ct.sizeof(ct.c_size_t)))
                if self.workspace_bytes > 0:
                    _check(lib.cublasLtMatmulPreferenceCreate, _ref(self.pref_ws0))
                    stack.callback(_check, lib.cublasLtMatmulPreferenceDestroy, self.pref_ws0)
                    _check(lib.cublasLtMatmulPreferenceSetAttribute, self.pref_ws0, 1,
                           _ref(ct.c_size_t(0)), _Z(ct.sizeof(ct.c_size_t)))
                    self.has_pref_ws0 = True
                self.has_heuristic = True
            except (AttributeError, OSError, RuntimeError):
                self.has_heuristic = False
        self.layouts = {}
        self.algo_cache: dict[tuple, _CublasLtMatmulAlgo | None] = {}
        self.algo_ws_cache: dict[tuple, int] = {}

    def _wipe_workspace(self):
        try:
            self.driver.wipe(self.workspace_ptr, self.workspace_bytes)
        except (AttributeError, OSError, RuntimeError):
            pass  # The device context may already be gone during shutdown.

    def _workspace_args(self):
        ws_bytes = getattr(self, "workspace_bytes", 0)
        ws_ptr = _P(self.workspace_ptr) if getattr(self, "workspace_ptr", 0) and ws_bytes else None
        return ws_ptr, ws_bytes

    def layout(self, rows, cols, fp32=False):
        dtype = 0 if fp32 else self.dtype  # CUDA_R_32F for logits
        key = (rows, cols, dtype)
        if key not in self.layouts:
            layout = _P()
            _check(self.lib.cublasLtMatrixLayoutCreate, _ref(layout), dtype,
                   ct.c_uint64(rows), ct.c_uint64(cols), ct.c_int64(rows))
            self.stack.callback(_check, self.lib.cublasLtMatrixLayoutDestroy, layout)
            self.layouts[key] = layout
        return self.layouts[key]

    def _select_algo(self, stream, w, x, y, t, n, k, fp32, beta_one):
        cache = getattr(self, "algo_cache", None)
        if cache is None:
            return None
        key = (t, n, k, fp32, beta_one)
        if key in cache:
            return cache[key]
        if (not getattr(self, "has_heuristic", False) or getattr(self, "driver", None) is None
                or getattr(self.driver, "_in_capture", False)):
            return None
        a, b, c = self.layout(k, n), self.layout(k, t), self.layout(n, t, fp32)
        ws_ptr, ws_bytes = self._workspace_args()
        cands: list[tuple[_CublasLtMatmulAlgo, int]] = []
        seen: set[tuple[bytes, int]] = set()
        prefs = [(self.pref, ws_bytes)]
        if ws_bytes > 0 and getattr(self, "has_pref_ws0", False):
            prefs.append((self.pref_ws0, 0))
        for pref, limit in prefs:
            results = (_CublasLtMatmulHeuristicResult * 16)()
            returned = ct.c_int(0)
            rc = self.lib.cublasLtMatmulAlgoGetHeuristic(
                self.handle, self.desc, a, b, c, c, pref, len(results), results, _ref(returned)
            )
            if rc != 0 or returned.value <= 0:
                continue
            for i in range(returned.value):
                req_ws = int(results[i].workspaceSize)
                if results[i].state == 0 and req_ws <= limit:
                    cand = _CublasLtMatmulAlgo()
                    ct.memmove(_ref(cand), _ref(results[i].algo), ct.sizeof(_CublasLtMatmulAlgo))
                    use_ws = ws_bytes if req_ws > 0 else 0
                    sig = (bytes(cand), use_ws)
                    if sig not in seen:
                        seen.add(sig)
                        cands.append((cand, use_ws))
        if not cands:
            self.algo_cache[key] = None
            return None
        alpha = ct.c_float(1.0)
        beta = ct.c_float(1.0 if beta_one else 0.0)
        best_algo = None
        best_ws = 0
        best_ms = float("inf")
        alloc_bytes = max(256, (t * n * (4 if fp32 else 2) + 3) // 4 * 4)
        with ExitStack() as tmp_stack:
            try:
                tmp_y = self.driver.alloc(alloc_bytes, tmp_stack)
            except (MemoryError, OSError, RuntimeError):
                cache[key] = None
                return None
            try:
                self.driver.wipe(tmp_y, alloc_bytes)
                for cand, use_ws in cands:
                    c_ws_ptr = ws_ptr if use_ws > 0 else None
                    trial = (
                        self.handle, self.desc, _ref(alpha), _P(w), a, _P(x), b,
                        _ref(beta), _P(tmp_y), c, _P(tmp_y), c, _ref(cand), c_ws_ptr, _Z(use_ws), stream,
                    )
                    if self.lib.cublasLtMatmul(*trial) != 0:
                        continue
                    ok = True
                    for _ in range(3):
                        if self.lib.cublasLtMatmul(*trial) != 0:
                            ok = False
                            break
                    if not ok:
                        continue
                    ev0 = self.driver.event(tmp_stack)
                    for _ in range(8):
                        if self.lib.cublasLtMatmul(*trial) != 0:
                            ok = False
                            break
                    if not ok:
                        continue
                    ev1 = self.driver.event(tmp_stack)
                    ms = self.driver.elapsed_ms(ev0, ev1)
                    if ms < best_ms:
                        best_ms = ms
                        best_algo = cand
                        best_ws = use_ws
            finally:
                # Wipe request-derived activations/logits before freeing temp scratch.
                try:
                    self.driver.wipe(tmp_y, alloc_bytes)
                finally:
                    if ws_ptr is not None and hasattr(self.driver, "wipe"):
                        self.driver.wipe(self.workspace_ptr, ws_bytes)
        cache[key] = best_algo
        ws_cache = getattr(self, "algo_ws_cache", None)
        if ws_cache is not None:
            ws_cache[key] = best_ws
        return best_algo

    def gemm(self, stream, w, x, y, t, n, k, fp32=False, beta_one=False) -> bool:
        a, b, c = self.layout(k, n), self.layout(k, t), self.layout(n, t, fp32)
        algo = self._select_algo(stream, w, x, y, t, n, k, fp32, beta_one)
        beta = ct.c_float(1.0 if beta_one else 0.0)
        algo_ptr = _ref(algo) if algo is not None else None
        ws_ptr, ws_bytes = self._workspace_args()
        key = (t, n, k, fp32, beta_one)
        ws_cache = getattr(self, "algo_ws_cache", None)
        if algo is not None and ws_cache is not None and key in ws_cache:
            use_ws = ws_cache[key]
            c_ws_ptr = ws_ptr if use_ws > 0 else None
        else:
            use_ws = ws_bytes
            c_ws_ptr = ws_ptr
        status = self.lib.cublasLtMatmul(self.handle, self.desc, _ref(ct.c_float(1)), _P(w), a, _P(x), b,
                                        _ref(beta), _P(y), c, _P(y), c, algo_ptr, c_ws_ptr, _Z(use_ws), stream)
        if status in (7, 8, 15):  # unsupported layout, architecture or algorithm
            return False
        if status:
            raise RuntimeError(f"cublasLtMatmul returned {status}")
        return True


class Driver:
    """One retained primary context and nonblocking stream per loaded model."""
    def __init__(self, stack: ExitStack):
        # Keep a stable owner for layouts created lazily after the adapter takes
        # ownership of the outer stack with pop_all().
        self.stack = stack = stack.enter_context(ExitStack())
        self.lock = RLock()
        self.allocated_bytes = self.peak_allocated_bytes = 0
        self.lib = lib = cuda_libs.load_cuda_driver()
        _check(lib.cuInit, 0)
        device = ct.c_int()
        _check(lib.cuDeviceGet, _ref(device), 0)
        self.device = device
        self.ctx, self.stream = _P(), _P()
        _check(lib.cuDevicePrimaryCtxRetain, _ref(self.ctx), device)
        stack.callback(_check, lib.cuDevicePrimaryCtxRelease_v2, device)
        self.bind()
        _check(lib.cuStreamCreate, _ref(self.stream), 1)
        stack.callback(_check, lib.cuStreamDestroy_v2, self.stream)

        def attr(index):
            value = ct.c_int()
            _check(lib.cuDeviceGetAttribute, _ref(value), index, device)
            return value.value

        self.compute_major, self.compute_minor, self.sm_count = map(attr, (75, 76, 16))

        def opt_attr(index, default):
            value = ct.c_int()
            return value.value if _optional_query(lib, "cuDeviceGetAttribute", _ref(value), index, device) else default

        self.max_smem_per_block = opt_attr(8, 49152)
        self.max_smem_per_block_optin = opt_attr(97, self.max_smem_per_block)
        self.max_smem_per_sm = opt_attr(81, max(self.max_smem_per_block_optin, 49152))
        self.max_threads_per_sm = opt_attr(39, 1024)
        self.regs_per_sm = opt_attr(82, 65536)
        self.free_mem, self.total_mem = self.memory()
        self.functions = {}
        self.kernel_profile = None
        self._in_capture = False

    def memory(self) -> tuple[int, int]:
        free, total = _Z(), _Z()
        _check(self.lib.cuMemGetInfo_v2, _ref(free), _ref(total))
        return free.value, total.value

    def device_telemetry(self):
        lib, device = getattr(self, "lib", None), getattr(self, "device", 0)
        info = _attributes(lib, "cuDeviceGetAttribute", device, dict(
            compute_major=75, compute_minor=76, sm_count=16, l2_cache_bytes=38,
            clock_khz=13, mem_clock_khz=36, bus_width_bits=37, max_threads_per_sm=39,
            max_shared_bytes_per_sm=81, async_engine_count=40, warp_size=10, max_registers_per_sm=82))
        name = ct.create_string_buffer(256)
        if _optional_query(lib, "cuDeviceGetName", name, len(name), device):
            info["device_name"] = name.value.decode(errors="replace")
        free, total = _Z(), _Z()
        if _optional_query(lib, "cuMemGetInfo_v2", _ref(free), _ref(total)):
            info.update(free_mem_bytes=free.value, total_mem_bytes=total.value)
        if info.get("mem_clock_khz") and info.get("bus_width_bits"):
            info["theoretical_dram_gbs"] = 2.0 * info["mem_clock_khz"] * 1000 * (info["bus_width_bits"]/8) / 1e9
        return info

    def kernel_attributes(self, name, block_threads, dynamic_smem=0):
        info = dict(block_threads=block_threads, dynamic_smem_bytes=dynamic_smem)
        fn = getattr(self, "functions", {}).get(name)
        if fn is None:
            return info
        lib = getattr(self, "lib", None)
        info.update(_attributes(lib, "cuFuncGetAttribute", fn, dict(
            max_threads_per_block=0, shared_bytes=1, const_bytes=2, local_bytes=3,
            num_regs=4, ptx_version=5, binary_version=6, max_dynamic_shared_bytes=8)))
        if "local_bytes" in info:
            info["local_size_bytes"] = info["local_bytes"]
        blocks = ct.c_int()
        if _optional_query(lib, "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                           _ref(blocks), fn, block_threads, _Z(dynamic_smem)):
            info["active_blocks_per_sm"] = blocks.value
        return info

    def bind(self):
        _check(self.lib.cuCtxSetCurrent, self.ctx)

    def load_kernels(self, cfg: _Decoder, bf16: bool, kernel_profile=None):
        if kernel_profile is None:
            kernel_profile = select_kernel_profile(self, cfg, bf16, getattr(self, "kernel_profile", None))
        self.bf16 = bf16
        self.pair_packed = cfg.group_size == 128 and not bf16
        src = _source(cfg.head_dim, bf16, cfg.group_size or 128, pair_packed=self.pair_packed,
                      kernel_profile=kernel_profile, window=cfg.sliding_window)
        names = dict.fromkeys(_BASE_KERNELS + pure_decode.kernel_names(kernel_profile))
        self.functions = self._module(src, names)
        if cfg.moe_experts:
            self.moe_functions = self._module(pure_moe.source(), pure_moe.KERNELS)
            self.functions.update(self.moe_functions)
        self.tcgen05_functions = {}
        self.tcgen05_error = None
        if kernel_profile != "p3" and tcgen05_w4a16.supports_model(
                self, cfg, bf16=bf16, pair_packed=self.pair_packed):
            try:
                self.tcgen05_functions = self._module(tcgen05_w4a16.source(), tcgen05_w4a16.KERNELS,
                                                      compiler=_compile_tcgen05)
                self.functions.update(self.tcgen05_functions)
            except (OSError, RuntimeError) as exc:
                self.tcgen05_error = str(exc)
        self.kernel_profile = kernel_profile

    def _module(self, src, names, *, compiler=None):
        binary = (compiler or _compile)(src, self.compute_major, self.compute_minor)
        module = _P()
        _check(self.lib.cuModuleLoadData, _ref(module), binary)
        self.stack.callback(_check, self.lib.cuModuleUnload, module)
        functions = {}
        optin = getattr(self, "max_smem_per_block_optin", 0)
        set_attr = getattr(self.lib, "cuFuncSetAttribute", None)
        for name in names:
            fn = _P()
            _check(self.lib.cuModuleGetFunction, _ref(fn), module, name.encode())
            smem = tcgen05_w4a16.KERNEL_SMEM.get(name, 0)
            if name.startswith("attention_decode_gqa_tc_swz_w4_"):
                smem = pure_decode.tc_gqa_smem_bytes(4)
            if smem > 49152:
                if set_attr is None or optin < smem:
                    continue
                # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
                if set_attr(fn, 8, ct.c_int(smem)) != 0:
                    continue
            functions[name] = fn
        return functions

    def copy_d2d(self, dst: int, src: int, size: int):
        async_fn = getattr(self.lib, "cuMemcpyDtoDAsync_v2", None)
        if async_fn is not None:
            _check(async_fn, ct.c_uint64(dst), ct.c_uint64(src), _Z(size), self.stream)
        else:
            _check(self.lib.cuMemcpyDtoD_v2, ct.c_uint64(dst), ct.c_uint64(src), _Z(size))
            _check(self.lib.cuStreamSynchronize, None)

    def prepare(self, cfg: _Decoder, bf16: bool):
        # Pageable uploads can return as soon as the driver has staged the bytes.
        _check(self.lib.cuStreamSynchronize, None)
        if not self.functions:
            self.load_kernels(cfg, bf16)
        try:
            self.blas = _Blas(self.stack, bf16, driver=self)
        except (OSError, AttributeError, RuntimeError):
            self.blas = None

    def alloc(self, size: int, owner: ExitStack) -> int:
        p = ct.c_uint64()
        _check(self.lib.cuMemAlloc_v2, _ref(p), _Z(size))
        self.allocated_bytes += size
        self.peak_allocated_bytes = max(self.peak_allocated_bytes, self.allocated_bytes)
        owner.callback(self._free, p, size)
        return p.value

    def _free(self, ptr, size):
        _check(self.lib.cuMemFree_v2, ptr)
        self.allocated_bytes -= size

    def upload(self, a: np.ndarray, staging: ExitStack | None = None) -> int:
        assert a.flags.c_contiguous
        p = self.alloc(a.nbytes, staging if staging is not None else self.stack)
        _check(self.lib.cuMemcpyHtoD_v2, ct.c_uint64(p), _P(a.ctypes.data), _Z(a.nbytes))
        if staging is not None:
            # The repack kernel runs on a nonblocking stream.
            _check(self.lib.cuStreamSynchronize, None)
        return p

    def pinned(self, size: int, owner: ExitStack) -> int:
        p = _P()
        _check(self.lib.cuMemHostAlloc, _ref(p), _Z(size), 0)
        owner.callback(_check, self.lib.cuMemFreeHost, p)
        return p.value

    def write(self, dst: int, src: int, size: int):
        _check(self.lib.cuMemcpyHtoDAsync_v2, ct.c_uint64(dst), _P(src), _Z(size), self.stream)

    def launch_grid(self, name: str, grid: tuple, block: tuple, pointers: tuple,
                    dims: tuple = (), dynamic_smem: int = 0):
        def xyz(shape):
            if (not isinstance(shape, tuple) or not 1 <= len(shape) <= 3
                    or any(type(n) is not int or not 0 < n < 2**31 for n in shape)):
                raise ValueError("invalid CUDA launch dimensions")
            return shape + (1,) * (3 - len(shape))

        grid, block = xyz(grid), xyz(block)
        if max(grid[1:]) > 65535 or type(dynamic_smem) is not int or not 0 <= dynamic_smem < 2**32:
            raise ValueError("invalid CUDA grid or shared memory size")
        args = [ct.c_uint64(p or 0) for p in pointers]
        for v in dims:
            if type(v) is float:
                args.append(ct.c_float(v))
            elif type(v) is int and -2**31 <= v < 2**31:
                args.append(ct.c_int(v))
            else:
                raise ValueError("invalid CUDA kernel scalar argument")
        params = (_P * len(args))(*(ct.addressof(x) for x in args))
        _check(self.lib.cuLaunchKernel, self.functions[name], *grid, *block, dynamic_smem,
               self.stream, params, None)

    def read(self, dst: int, src: int, size: int):
        _check(self.lib.cuMemcpyDtoHAsync_v2, _P(dst), ct.c_uint64(src), _Z(size), self.stream)
        self.sync()

    def sync(self):
        _check(self.lib.cuStreamSynchronize, self.stream)

    def wipe(self, p: int, size: int):
        _check(self.lib.cuMemsetD32Async, ct.c_uint64(p), 0, _Z(size // 4), self.stream)
        self.sync()

    def launch(self, name: str, blocks: int, threads: int, pointers: tuple, dims: tuple = ()):
        args = [ct.c_uint64(p or 0) for p in pointers]
        args.extend(ct.c_float(v) if isinstance(v, float) else ct.c_int(v) for v in dims)
        params = (_P * len(args))(*(ct.addressof(x) for x in args))
        _check(self.lib.cuLaunchKernel, self.functions[name], blocks, 1, 1, threads, 1, 1, 0,
               self.stream, params, None)

    def capture(self, record, owner: ExitStack):
        lib, graph, executable = self.lib, _P(), _P()
        _check(lib.cuStreamBeginCapture_v2, self.stream, 1)
        prev_capture = getattr(self, "_in_capture", False)
        self._in_capture = True
        try:
            try:
                record()
            finally:
                self._in_capture = prev_capture
                _check(lib.cuStreamEndCapture, self.stream, _ref(graph))
            if getattr(lib, "cuGraphInstantiateWithFlags", None):
                _check(lib.cuGraphInstantiateWithFlags, _ref(executable), graph, ct.c_uint64(0))
            else:
                instantiate = getattr(lib, "cuGraphInstantiate_v2", None) or lib.cuGraphInstantiate
                _check(instantiate, _ref(executable), graph, None, None, 0)
            owner.callback(_check, lib.cuGraphExecDestroy, executable)
        finally:
            if graph:
                _check(lib.cuGraphDestroy, graph)
        return executable

    def replay(self, graph):
        _check(self.lib.cuGraphLaunch, graph, self.stream)

    def event(self, owner: ExitStack):
        event = _P()
        _check(self.lib.cuEventCreate, _ref(event), 0)
        owner.callback(_check, self.lib.cuEventDestroy_v2, event)
        _check(self.lib.cuEventRecord, event, self.stream)
        return event

    def elapsed_ms(self, start, end) -> float:
        ms = ct.c_float()
        _check(self.lib.cuEventSynchronize, end)
        elapsed = getattr(self.lib, "cuEventElapsedTime_v2", None) or self.lib.cuEventElapsedTime
        _check(elapsed, _ref(ms), start, end)
        return ms.value


_BASE_KERNELS = ("embed_lookup", "rmsnorm", "angles", "rope_kv_append", "attention", "merge",
                 "swiglu", "add_residual", "bias_add", "gemv", "gemm", "awq_gemv", "panel_gemv",
                 "expand_awq", "expand_panel", "argmax", "repack_awq", "repack_awq_pair",
                 "awq_panel_gemv", "expand_awq_panel")
_KERNELS = _BASE_KERNELS + pure_decode.KERNELS

_POINTWISE = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
using B = STORAGE;
constexpr int LANES=32;
__device__ float warp_sum(float v) {
    #pragma unroll
    for(int i=16;i;i/=2) v+=__shfl_xor_sync(0xffffffff,v,i);
    return v;
}
__device__ int tid() { return blockIdx.x*blockDim.x+threadIdx.x; }

extern "C" __global__ void embed_lookup(const B* w, const int* ids, B* x, int count, int d) {
    int i=tid();
    if(i<count) x[i]=w[size_t(ids[i/d])*d+i%d];
}

extern "C" __global__ void rmsnorm(const B* x, const B* w, B* y, int d, float eps) {
    __shared__ float partial[8];
    int t=threadIdx.x, base=blockIdx.x*d;
    float sum=0;
    for(int j=t;j<d;j+=256) {
        float a=float(x[base+j]);
        sum=fmaf(a,a,sum);
    }
    sum=warp_sum(sum);
    if(!(t&31)) partial[t/32]=sum;
    __syncthreads();
    if(t<32) {
        float var=warp_sum(t<8 ? partial[t] : 0.f);
        if(!t) partial[0]=rsqrtf(var/d+eps);
    }
    __syncthreads();
    for(int j=t;j<d;j+=256) y[base+j]=B(float(x[base+j])*partial[0]*float(w[j]));
}

extern "C" __global__ void angles(const float* freq, const int* slot, float2* table, int count) {
    int i=tid();
    if(i<count) {
        float phase=float(slot[1]+i/(D/2))*freq[i%(D/2)];
        sincosf(phase,&table[i].y,&table[i].x);
    }
}

extern "C" __global__ void rope_kv_append(B* q, const B* k, const B* v, B* keys, B* values,
        const float2* table, const int* slot, int T, int H, int KV, int cap) {
    int i=tid(), r=i/((H+KV)*(D/2)), h=i/(D/2)%(H+KV), j=i%(D/2);
    if(r>=T) return;
    bool key=h>=H;
    int src=key ? (r*KV+h-H)*D+j : (r*H+h)*D+j;
    int dst=key ? ((h-H)*cap+slot[1]+r)*D+j : src;
    const B* x=key ? k : q;
    B* y=key ? keys : q;
    float2 cs=table[r*(D/2)+j];
    float a=float(x[src]), b=float(x[src+D/2]);
    y[dst]=B(__fsub_rn(__fmul_rn(a,cs.x),__fmul_rn(b,cs.y)));
    y[dst+D/2]=B(__fadd_rn(__fmul_rn(a,cs.y),__fmul_rn(b,cs.x)));
    if(key) {
        values[dst]=v[src];
        values[dst+D/2]=v[src+D/2];
    }
}

extern "C" __global__ void swiglu(B* gate, const B* up, int count) {
    int i=tid();
    if(i<count) {
        float g=float(gate[i]);
        gate[i]=B((g/(1.f+expf(-g)))*float(up[i]));
    }
}
extern "C" __global__ void add_residual(B* x, const B* y, const B* bias, int count, int d) {
    int i=tid();
    if(i<count) x[i]=B(float(x[i])+(float(y[i])+(bias ? float(bias[i%d]) : 0.f)));
}
extern "C" __global__ void bias_add(B* y, const B* bias, int count, int d) {
    int i=tid();
    if(i<count) y[i]=B(float(y[i])+float(bias[i%d]));
}
extern "C" __global__ void argmax(const float* x, int* out, int n) {
    x+=size_t(blockIdx.x)*n;
    out+=blockIdx.x;
    __shared__ int idx[256];
    int t=threadIdx.x, best=0;
    for(int i=t;i<n;i+=256)
        if(x[i]>x[best]) best=i;
    idx[t]=best;
    __syncthreads();
    for(int step=128;step;step/=2) {
        if(t<step) {
            int a=idx[t], b=idx[t+step];
            if(x[b]>x[a] || (x[b]==x[a] && b<a)) idx[t]=b;
        }
        __syncthreads();
    }
    if(!t) *out=idx[0];
}
"""

# One warp owns one query and a contiguous interval of tokens. A causal
# prefill writes directly to [T,H,D]. Decode writes ordered FP32 partials.
_ATTENTION = r"""
#ifndef SELKIE_WINDOW
#define SELKIE_WINDOW 0
#endif
constexpr int ITEMS=(D+LANES-1)/LANES;
extern "C" __global__ void attention(const B* q, const B* keys, const B* values,
        const int* slot, B* out, float* parts, int T, int H, int KV, int cap, int splits) {
    constexpr int window=SELKIE_WINDOW;
    int warp=tid()/LANES, lane=tid()%LANES;
    int h=warp%H, row=splits ? 0 : warp/H;
    int pos=slot[1]+row, end=pos+1;
    int begin=window>0 ? max(0,end-window) : 0;
    if(splits) {
        int len=end-begin, s=warp/H, active=min(len,splits);
        if(s>=active) return;
        end=begin+int((long long)(s+1)*len/active);
        begin+=int((long long)s*len/active);
    } else if(row>=T) return;
    int base=(row*H+h)*D, offset=(h/(H/KV))*cap*D;
    float query[ITEMS]={}, num[ITEMS]={};
    #pragma unroll
    for(int j=0;j<ITEMS;++j) {
        int c=lane+j*LANES;
        if(c<D) query[j]=float(q[base+c]);
    }
    float peak=-3.402823466e38f, mass=0.f;
    for(int t=begin;t<end;++t) {
        int src=offset+t*D;
        float dot=0.f;
        #pragma unroll
        for(int j=0;j<ITEMS;++j) {
            int c=lane+j*LANES;
            if(c<D) dot=fmaf(query[j],float(keys[src+c]),dot);
        }
        float score=warp_sum(dot)*rsqrtf(float(D));
        float next=fmaxf(peak,score);
        float a=expf(__fsub_rn(peak,next)), b=expf(__fsub_rn(score,next));
        mass=__fadd_rn(__fmul_rn(mass,a),b);
        #pragma unroll
        for(int j=0;j<ITEMS;++j) {
            int c=lane+j*LANES;
            if(c<D) num[j]=fmaf(num[j],a,__fmul_rn(float(values[src+c]),b));
        }
        peak=next;
    }
    if(splits && !lane) {
        parts[warp*(D+2)+D]=peak;
        parts[warp*(D+2)+D+1]=mass;
    }
    #pragma unroll
    for(int j=0;j<ITEMS;++j) {
        int c=lane+j*LANES;
        if(c<D) {
            if(splits) parts[warp*(D+2)+c]=num[j];
            else out[base+c]=B(num[j]/mass);
        }
    }
}

extern "C" __global__ void merge(const float* parts, const int* slot, B* out, int H, int splits) {
    int h=tid()/LANES, lane=tid()%LANES;
    if(h>=H) return;
    float peak=-3.402823466e38f, mass=0.f, num[ITEMS]={};
    int len=SELKIE_WINDOW>0 ? min(slot[1]+1,SELKIE_WINDOW) : slot[1]+1;
    for(int s=0;s<min(len,splits);++s) {
        const float* p=parts+(s*H+h)*(D+2);
        float next=fmaxf(peak,p[D]);
        float a=expf(__fsub_rn(peak,next)), b=expf(__fsub_rn(p[D],next));
        // Round the incoming product before fusing the running rescale.
        mass=fmaf(mass,a,__fmul_rn(p[D+1],b));
        #pragma unroll
        for(int j=0;j<ITEMS;++j) {
            int c=lane+j*LANES;
            if(c<D) num[j]=fmaf(num[j],a,__fmul_rn(p[c],b));
        }
        peak=next;
    }
    #pragma unroll
    for(int j=0;j<ITEMS;++j) {
        int c=lane+j*LANES;
        if(c<D) out[h*D+c]=B(num[j]/mass);
    }
}
"""

_Q4_UNPACK = r"""
// In [2^23, 2^24) the FP32 spacing is one. Subtracting two biased
// mantissas recovers q-z exactly, including for the unsigned Q4 case z=0.
__device__ __forceinline__ float q4_digit(unsigned word, unsigned zero=0) {
    unsigned bits;
    asm("lop3.b32 %0,%1,%2,0x4b000000,0xea;" : "=r"(bits) : "r"(word), "r"(15u));
    return __uint_as_float(bits)-__uint_as_float(0x4b000000u|zero);
}
"""

_AWQ_PANEL = r"""
// One thread copies four adjacent output channels. Only the input words
// use the even/odd column permutation. Scales are copied bit for bit.
extern "C" __global__ void repack_awq(const unsigned* src, void* dst, int N, int cols, int mode) {
    int i=tid(), p=i/cols, j=i%cols;
    if(p>=N/4) return;
    if(mode==2) {
        ((uint2*)dst)[i]=((const uint2*)src)[j*(N/4)+p];
        return;
    }
    constexpr int shifts[8]={AWQ_SHIFTS};
    if(mode==1) {
        unsigned z=src[j*(N/8)+p/2], bytes=0;
        #pragma unroll
        for(int r=0;r<4;++r)
            bytes|=((z>>(4*shifts[(p%2)*4+r]))&15u)<<(8*r);
        ((unsigned*)dst)[i]=bytes;
        return;
    }
    unsigned words[4]={};
    #pragma unroll
    for(int c=0;c<8;++c) {
        unsigned q=src[(8*j+c)*(N/8)+p/2];
        #pragma unroll
        for(int r=0;r<4;++r)
            words[r]|=((q>>(4*shifts[(p%2)*4+r]))&15u)<<(4*c);
    }
    ((uint4*)dst)[i]=make_uint4(words[0],words[1],words[2],words[3]);
}

// Match each low/high nibble pair with two adjacent half activations.
__device__ __forceinline__ int pair_nibble(int c) { return (c>>1)+4*(c&1); }
__device__ __forceinline__ int awq_nibble(int c) {
#if AWQ_PAIR
    return pair_nibble(c);
#else
    return c;
#endif
}
extern "C" __global__ void repack_awq_pair(const unsigned* src, void* dst, int N, int cols, int mode) {
    int i=tid(), p=i/cols, j=i%cols;
    if(p>=N/4) return;
    constexpr int shifts[8]={AWQ_SHIFTS};
    unsigned words[4]={};
    #pragma unroll
    for(int c=0;c<8;++c) {
        unsigned q=src[(8*j+c)*(N/8)+p/2];
        #pragma unroll
        for(int r=0;r<4;++r)
            words[r]|=((q>>(4*shifts[(p%2)*4+r]))&15u)<<(4*pair_nibble(c));
    }
    ((uint4*)dst)[i]=make_uint4(words[0],words[1],words[2],words[3]);
}

struct AwqMeta { unsigned zero; uint2 scale; };
__device__ __forceinline__ AwqMeta awq_meta(const unsigned* zeros, const uint2* scales, int pos) {
    int g=pos/AWQ_GROUP;
    return {zeros[g],scales[g]};
}

__device__ __forceinline__ float awq_value(unsigned word, int c, int r, AwqMeta meta) {
    unsigned z=(meta.zero>>(8*r))&15u;
    float s=float(((const B*)&meta.scale)[r]);
    return q4_digit(word>>(4*awq_nibble(c)),z)*s;
}

extern "C" __global__ void awq_panel_gemv(const uint4* x, const uint4* w,
        const unsigned* zeros, const uint2* scales, B* y, int N, int K) {
    int p=tid()/32, lane=tid()%32;
    if(p>=N/4) return;
    float sums[4]={};
    // For G=128 the two half-warps each broadcast one metadata tuple.
    // Larger whole-warp groups reuse that tuple across all their words.
    constexpr int step=AWQ_GROUP%256==0 ? AWQ_GROUP/8 : 32;
    for(int base=0;base<K/8;base+=step) {
        int j=base+lane;
        if(j>=K/8) break;
        AwqMeta meta=awq_meta(zeros,scales,p*K+8*j);
        #pragma unroll 2
        for(int u=0;u<step;u+=32) {
            uint4 words=w[p*(K/8)+j+u], a=x[j+u];
            #pragma unroll
            for(int c=0;c<8;++c) {
                if constexpr(AWQ_GROUP%8!=0) meta=awq_meta(zeros,scales,p*K+8*j+c);
                float v=float(((B*)&a)[c]);
                #pragma unroll
                for(int r=0;r<4;++r)
                    sums[r]=fmaf(v,awq_value(((unsigned*)&words)[r],c,r,meta),sums[r]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<4;++r) {
        float v=warp_sum(sums[r]);
        if(!lane) y[4*p+r]=B(v);
    }
}

extern "C" __global__ void expand_awq_panel(const uint4* w, const unsigned* zeros,
        const uint2* scales, uint4* out, int N, int K) {
    int i=tid(), cols=K/8, p=i/cols, j=i%cols;
    if(p>=N/4) return;
    uint4 words=w[i];
    AwqMeta meta=awq_meta(zeros,scales,8*i);
    #pragma unroll
    for(int r=0;r<4;++r) {
        uint4 row;
        #pragma unroll
        for(int c=0;c<8;++c) {
            if constexpr(AWQ_GROUP%8!=0) meta=awq_meta(zeros,scales,8*i+c);
            ((B*)&row)[c]=B(awq_value(((unsigned*)&words)[r],c,r,meta));
        }
        out[(4*p+r)*cols+j]=row;
    }
}
"""

_LINEAR = r"""
extern "C" __global__ void gemv(const B* x, const B* w, B* y, float* logits, int N, int K) {
    int n=tid()/32, lane=tid()%32;
    if(n>=N) return;
    w+=size_t(n)*K;
    float sum=0;
    if(K%8==0) {
        for(int j=lane;j<K/8;j+=32) {
            uint4 a=((const uint4*)x)[j], b=((const uint4*)w)[j];
            #pragma unroll
            for(int c=0;c<8;++c)
                sum=fmaf(float(((B*)&a)[c]),float(((B*)&b)[c]),sum);
        }
    } else {
        for(int j=lane;j<K;j+=32) sum=fmaf(float(x[j]),float(w[j]),sum);
    }
    sum=warp_sum(sum);
    if(!lane) {
        if(logits) logits[n]=sum;
        else y[n]=B(sum);
    }
}

extern "C" __global__ void gemm(const B* x, const B* w, B* y, int T, int N, int K) {
    __shared__ float a[16][16], b[16][17];
    int r=threadIdx.x/16, c=threadIdx.x%16, tiles=(N+15)/16;
    int m=blockIdx.x/tiles*16+r, n0=blockIdx.x%tiles*16;
    float sum=0;
    for(int k=0;k<K;k+=16) {
        a[r][c]=(m<T && k+c<K) ? float(x[m*K+k+c]) : 0.f;
        b[r][c]=(n0+r<N && k+c<K) ? float(w[(n0+r)*K+k+c]) : 0.f;
        __syncthreads();
        #pragma unroll
        for(int i=0;i<16;++i) sum=fmaf(a[r][i],b[c][i],sum);
        __syncthreads();
    }
    if(m<T && n0+c<N) y[m*N+n0+c]=B(sum);
}

__device__ float awq(unsigned q, unsigned z, float scale, int c) {
    constexpr int shifts[8]={AWQ_SHIFTS};
    int s=4*shifts[c];
    return (int((q>>s)&15)-int((z>>s)&15))*scale;
}

// A CTA processes four adjacent packed words across 32 K lanes.
extern "C" __global__ void awq_gemv(const B* x, const unsigned* w, const unsigned* zeros,
        const B* scales, B* y, int N, int K, int G) {
    __shared__ float tmp[32][32];
    int t=threadIdx.x, lane=t/4, col=(t%4)*8, n=blockIdx.x*32+col;
    float sums[8]={};
    if(n<N) {
        for(int k=lane;k<K;k+=32) {
            unsigned q=w[k*(N/8)+n/8], z=zeros[(k/G)*(N/8)+n/8];
            float a=float(x[k]);
            #pragma unroll
            for(int c=0;c<8;++c) {
                float v=awq(q,z,float(scales[k/G*N+n+c]),c);
                sums[c]=fmaf(a,v,sums[c]);
            }
        }
    }
    #pragma unroll
    for(int c=0;c<8;++c) tmp[lane][col+c]=sums[c];
    __syncthreads();
    float v=0;
    for(int r=t/32;r<32;r+=4) v+=tmp[r][t%32];
    __syncthreads();
    tmp[t/32][t%32]=v;
    __syncthreads();
    if(t<32 && blockIdx.x*32+t<N)
        y[blockIdx.x*32+t]=B((tmp[0][t]+tmp[1][t])+(tmp[2][t]+tmp[3][t]));
}

extern "C" __global__ void expand_awq(const unsigned* w, const unsigned* zeros,
        const B* scales, B* out, int N, int K, int G) {
    // Transpose 32x32 so both the packed input and dense output are coalesced.
    __shared__ float tile[32][33];
    int t=threadIdx.x, col=t%32, row=t/32, tiles=(N+31)/32;
    int n=blockIdx.x%tiles*32, k=blockIdx.x/tiles*32;
    for(int i=row;i<32;i+=8) {
        if(n+col<N && k+i<K) {
            int j=(k+i)/G*N+n+col;
            tile[i][col]=awq(w[((k+i)*N+n+col)/8],zeros[j/8],float(scales[j]),col%8);
        }
    }
    __syncthreads();
    for(int i=row;i<32;i+=8)
        if(n+i<N && k+col<K) out[(n+i)*K+k+col]=B(tile[col][i]);
}

__device__ float panel_value(unsigned w, unsigned pair, int c) {
    float2 sb=__half22float2(*((__half2*)&pair));
    return fmaf(q4_digit(w>>(4*c)),sb.x,sb.y);
}

extern "C" __global__ void panel_gemv(const B* x, const uint4* w, const uint4* pairs,
        B* y, int N, int K) {
    int p=tid()/32, lane=tid()%32;
    if(p>=N/4) return;
    float sums[4]={};
    for(int j=lane;j<K/8;j+=32) {
        uint4 words=w[p*(K/8)+j], meta=pairs[p*(K/64)+j/8], a=((const uint4*)x)[j];
        #pragma unroll
        for(int r=0;r<4;++r) {
            #pragma unroll
            for(int c=0;c<8;++c) {
                float val=panel_value(((unsigned*)&words)[r],((unsigned*)&meta)[r],c);
                sums[r]=fmaf(float(((B*)&a)[c]),val,sums[r]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<4;++r) {
        float v=warp_sum(sums[r]);
        if(!lane) y[4*p+r]=B(v);
    }
}

extern "C" __global__ void expand_panel(const unsigned* w, const unsigned* pairs, B* out, int N, int K) {
    int i=tid(), n=i/K, k=i%K;
    if(n>=N) return;
    unsigned word=w[(n/4*(K/8)+k/8)*4+n%4], pair=pairs[(n/4*(K/64)+k/64)*4+n%4];
    out[i]=B(panel_value(word,pair,k%8));
}
"""


def _source(dim: int, bf16: bool, group_size: int = 128, *, pair_packed=False,
            kernel_profile=pure_decode.DEFAULT_PROFILE, window=0) -> str:
    src = (f"#define SELKIE_WINDOW {int(window)}\n"
           f"#define AWQ_PAIR {int(pair_packed)}\nconstexpr int D={dim}, AWQ_GROUP={group_size};\n"
           + _POINTWISE + _ATTENTION + _Q4_UNPACK + _AWQ_PANEL + _LINEAR
           + pure_decode.source(bf16, pair_packed, profile=kernel_profile))
    return src.replace("STORAGE", "__nv_bfloat16" if bf16 else "__half").replace(
        "AWQ_SHIFTS", ",".join(map(str, _AWQ_SHIFTS)))


def _ceil(n: int, block: int) -> int:
    return (n + block - 1) // block


def _free_memory(driver) -> int | None:
    mem = getattr(driver, "memory", None)
    if mem is None:
        return None
    try:
        return mem()[0]
    except (AttributeError, OSError, RuntimeError):
        return None


def _attention(driver, q, keys, values, slot, out, parts, length, heads, kv_heads, capacity, splits):
    if not (heads > 0 and kv_heads > 0 and heads % kv_heads == 0 and 0 < length <= capacity):
        raise ValueError("invalid grouped attention dimensions")
    if splits and length != 1:
        raise ValueError("split attention requires single-token decode")
    driver.launch("attention", _ceil(heads * (splits or length), 4), 128,
                  (q, keys, values, slot, out, parts), (length, heads, kv_heads, capacity, splits))
    if splits:
        driver.launch("merge", _ceil(heads, 4), 128, (parts, slot, out), (heads, splits))


def _tc_gqa_plan(driver, cfg, batch, capacity, *, kernel_profile, splits_override=None):
    """Select default-ON Tensor-Core GQA Flash-Decode plan when supported."""
    if kernel_profile == "p3" or cfg.head_dim != 128 or cfg.heads % cfg.kv_heads:
        return None
    major = getattr(driver, "compute_major", 0)
    if major < 8:
        return None
    g = cfg.heads // cfg.kv_heads
    if not (1 <= g <= 16):
        return None
    fns = getattr(driver, "functions", {})
    if "merge_log2_fast" not in fns:
        return None
    sm_count = getattr(driver, "sm_count", 0)
    if not sm_count:
        return None
    max_blk_smem = getattr(driver, "max_smem_per_block_optin",
                           getattr(driver, "max_smem_per_block", pure_decode.TC_GQA_STATIC_SMEM_LIMIT))
    max_sm_smem = getattr(driver, "max_smem_per_sm", max(max_blk_smem, pure_decode.TC_GQA_STATIC_SMEM_LIMIT))
    regs_per_sm = getattr(driver, "regs_per_sm", 65536)
    max_warps_per_sm = getattr(driver, "max_threads_per_sm", 1024) // 32
    g_rows = pure_decode.tc_gqa_g_tier(g)
    live_bps = {}
    kattr = getattr(driver, "kernel_attributes", None)
    can_grid = hasattr(driver, "launch_grid")
    for w in pure_decode.TC_GQA_WARPS:
        nm = pure_decode.tc_gqa_kernel_name(w, g_rows)
        if nm not in fns:
            continue
        smem = pure_decode.tc_gqa_smem_bytes(w)
        dyn = smem if smem > pure_decode.TC_GQA_STATIC_SMEM_LIMIT else 0
        if dyn > 0 and not can_grid:
            live_bps[w] = 0
            continue
        if kattr is not None:
            info = kattr(nm, w * 32, dyn)
            bps = info.get("active_blocks_per_sm")
            if isinstance(bps, int):
                live_bps[w] = bps
    hbm_gbs = None
    tel = getattr(driver, "device_telemetry", None)
    if tel is not None:
        try:
            hbm_gbs = tel().get("theoretical_dram_gbs")
        except Exception:
            hbm_gbs = None
    plan = pure_decode.select_tc_gqa_plan(
        compute_major=major,
        sm_count=sm_count,
        max_smem_per_block=max_blk_smem,
        max_smem_per_sm=max_sm_smem,
        batch=batch,
        h_kv=cfg.kv_heads,
        group_size=g,
        head_dim=cfg.head_dim,
        seq_len=capacity,
        regs_per_sm=regs_per_sm,
        max_warps_per_sm=max_warps_per_sm,
        live_blk_per_sm=live_bps or None,
        splits_override=splits_override,
        hbm_gbs=hbm_gbs,
    )
    if plan is None or plan["kernel"] not in fns:
        return None
    return plan


class Episode:
    """One aligned arena, including KV, all graph arguments and the prefill workspace."""
    def __init__(self, driver: Driver, cfg: _Decoder, weights: dict[str, int], capacity: int,
                 prompt_len: int, vocab: int, *, fast_path=None, awq_mode=None, kv_splits=1,
                 batch_size=1, kernel_profile=None, moe_b4_mode="auto",
                 attn_splits_override: dict[int, int] | None = None,
                 prefix_workspace: dict[str, int] | None = None, prefix_runtime=None,
                 wave50_fusion: bool = False):
        self.prefix_runtime = prefix_runtime
        if kv_splits not in (1, 2, 4):
            raise ValueError("expected 1, 2 or 4 KV splits")
        # Legacy drivers expose only the Pass 3 entry points. A loaded module
        # must use the same geometry at capture time as at compilation.
        loaded = getattr(driver, "kernel_profile", None)
        self.kernel_profile = kernel_profile if kernel_profile is not None else loaded or "p3"
        self.profile = pure_decode.profile_config(self.kernel_profile)
        if loaded is not None and loaded != self.kernel_profile:
            raise ValueError("kernel profile differs from the loaded CUDA module")
        wave48 = (self.kernel_profile in pure_wave48.DEVICES.values()
                  and pure_wave48.eligible_profile(driver, cfg, bf16=getattr(driver, "bf16", False),
                                                  pair_packed=getattr(driver, "pair_packed", True))
                  == self.kernel_profile)
        batches = pure_wave48.EXTENDED_BATCHES if wave48 else pure_decode.BATCHES
        if not 0 < prompt_len <= capacity or batch_size not in batches:
            raise ValueError("invalid KV cache range or batch size for the loaded kernel profile")
        self.driver, self.cfg, self.weights = driver, cfg, weights
        self.capacity, self.prompt_len, self.vocab = capacity, prompt_len, vocab
        self.graph = None
        self.closed = False
        self._closing = False
        self._device_wiped = False
        self._device_quarantined = False
        self._host_wiped = False
        self._host_busy = False
        self.batch_size = batch_size
        self.wave50_fusion = bool(wave50_fusion)
        self.wave50_plan = None
        if self.wave50_fusion:
            from . import pure_wave50
            self.wave50_plan = pure_wave50.build_episode_plan(driver, cfg, batch_size)
        self.blas_shapes = {}
        self.splits = min(capacity, max(16, min(128, _ceil(capacity, 64))))
        self.fast_splits = 1 if capacity <= 512 else min(128, _ceil(capacity, 128))
        t, d, f = max(prompt_len, batch_size), cfg.width, cfg.moe_ffn or cfg.ffn
        q, kv = cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim
        self.stride = 2 * capacity * kv
        self.q4 = "model.layers.0.self_attn.q_proj.weight.pairs" in weights
        group = cfg.group_size
        supported = _fast_layout(cfg, self.q4) and not cfg.sliding_window
        self.vocab_pad = _vocab_stride(vocab) if supported else vocab
        if awq_mode is not None and awq_mode not in pure_decode.AWQ_MODES:
            raise ValueError("unknown AWQ math mode")
        half_ok = group == 128 and not getattr(driver, "bf16", False)
        mma_ok = (half_ok and supported and d % 128 == f % 128 == q % 128 == 0
                  and getattr(driver, "compute_major", 0) >= 8 and getattr(driver, "pair_packed", True))
        self.fast_path = supported and ((wave48 or d >= 512 or (batch_size > 1 and mma_ok))
                                        if fast_path is None else fast_path)
        if awq_mode == "mma" and not mma_ok:
            raise ValueError("mma requires FP16 pair-packed G128 AWQ on SM80+ with compatible dimensions")
        if awq_mode is None:
            awq_mode = "mma" if mma_ok else ("h2_w" if half_ok else "fp32_hoist")
        if awq_mode == "mma" and batch_size == 1:
            awq_mode = "h2_w"
        if awq_mode.startswith("h2") and not half_ok:
            raise ValueError("half2 AWQ requires FP16 and group size 128")
        self.awq_mode = awq_mode if group else None
        self.use_tcgen05 = (
            self.fast_path and self.awq_mode == "mma" and self.kernel_profile != "p3"
            and batch_size in tcgen05_w4a16.SUPPORTED_BATCHES and tcgen05_w4a16.has_kernels(driver)
            and tcgen05_w4a16.supports_model(driver, cfg, bf16=driver.bf16, pair_packed=driver.pair_packed)
        )
        shapes = [("qkv", q, d), ("residual", d, q)]
        if not cfg.moe_experts:
            shapes.extend((("gate_up_swiglu", f, d), ("residual", d, f)))
        self.tcgen05_plans = {}
        if self.use_tcgen05:
            # Use the same plans for arena sizing and every layer in the graph.
            for kind, n, k in shapes:
                plan = tcgen05_w4a16.select_plan(
                    batch_size, kind, n, k, kv if kind == "qkv" else 0, sm_count=driver.sm_count)
                if plan is None:
                    self.use_tcgen05 = False
                    self.tcgen05_plans.clear()
                    break
                self.tcgen05_plans[kind, n, k] = plan
        self.kv_splits = kv_splits if group and kv <= 1024 and awq_mode != "mma" else 1
        self.dispatch = {}
        self.tmma_plans = {}
        self.gqa_db_ok = wave48 and pure_wave48.eligible_gqa_db(cfg)
        self.attn_splits_override = dict(attn_splits_override or {})
        self.attention_splits = self.fast_splits
        if wave48:
            self.dispatch = {op: pure_wave48.dispatch(self.kernel_profile, batch_size, op, attn_splits_override)
                             for op in pure_wave48.EPILOGUES}
            self.prompt_dispatch = pure_wave48.dispatch(self.kernel_profile, 1, "qkv", attn_splits_override)
            if not cfg.moe_experts:
                shapes.append(("gate_up", f, d))
            caps = pure_wave48.cuda_backend_caps(driver, tmma=True)
            for kind, n, k in shapes:
                self.tmma_plans[kind, n, k] = pure_wave48.solve_dispatch(
                    self.kernel_profile, batch_size, kind, n, k, kv if kind == "qkv" else 0,
                    attn_splits_override, caps=caps)
        elif attn_splits_override:
            raise ValueError("attention split override requires a compatible Wave 48 profile")
        if self.gqa_db_ok:
            self.fast_splits = (self.prompt_dispatch.attn_splits
                                if 1 in self.attn_splits_override
                                else min(self.fast_splits, self.prompt_dispatch.attn_splits))
            qkv = self.dispatch["qkv"]
            if not qkv.use_double_buf_gqa:
                self.attention_splits = self.fast_splits
            elif batch_size in self.attn_splits_override or capacity > 512:
                self.attention_splits = qkv.attn_splits
            else:
                self.attention_splits = 1
        self.tc_gqa_plan = None
        self.tc_gqa_prompt_plan = None
        if not cfg.moe_experts and self.fast_path:
            self.tc_gqa_plan = _tc_gqa_plan(
                driver, cfg, batch_size, capacity,
                kernel_profile=self.kernel_profile,
                splits_override=self.attn_splits_override.get(batch_size),
            )
            self.tc_gqa_prompt_plan = _tc_gqa_plan(
                driver, cfg, 1, capacity,
                kernel_profile=self.kernel_profile,
                splits_override=self.attn_splits_override.get(1),
            )
            if self.tc_gqa_plan is not None:
                self.attention_splits = self.tc_gqa_plan["splits"]
        expanded = 2 * d * max(q, f) if prompt_len > 1 and (group or self.q4) else 0
        parts = max(self.splits*(cfg.head_dim+2), self.fast_splits*132 if self.fast_path else 0)
        sizes = dict(slot=8*batch_size, ids=prompt_len*4, angles=t*cfg.head_dim*4,
                     cache=cfg.layers*2*self.stride*batch_size,
                     x=t*d*2, norm=t*d*2, q=t*q*2, k=t*kv*2, v=t*kv*2, context=t*q*2,
                     gate=t*f*2, up=t*f*2, parts=4*parts*cfg.heads*batch_size,
                     logits=self.vocab_pad*4*batch_size, token=4*batch_size, candidates=64*8*batch_size,
                     expanded=expanded)
        if (batch_size > 1 and self.fast_path and not group and not self.q4
                and not cfg.moe_experts and getattr(driver, "blas", None)):
            if any(k.endswith("qkv_proj.weight") for k in weights):
                sizes["qkv_tmp"] = batch_size * (q + 2 * kv) * 2
            if any(k.endswith("gate_up_proj.weight") for k in weights):
                sizes["gate_up"] = batch_size * 2 * f * 2
        if self.gqa_db_ok and self.fast_path:
            sizes["parts"] = max(self.prompt_dispatch.attention_bytes(cfg.heads),
                                 self.dispatch["qkv"].attention_bytes(cfg.heads))
        if self.use_tcgen05:
            scratch = max(plan.partial_bytes for plan in self.tcgen05_plans.values())
            if scratch:
                sizes["tcgen05_partial"] = scratch
        if self.tc_gqa_plan is not None:
            tc_bytes = 4 * pure_decode.TC_GQA_PART_FLOATS * cfg.heads * max(
                batch_size * self.tc_gqa_plan["splits"],
                (self.tc_gqa_prompt_plan["splits"] if self.tc_gqa_prompt_plan else 1),
            )
            sizes["parts"] = max(sizes["parts"], tc_bytes)
        if self.use_tcgen05 and not cfg.moe_experts:
            tc_need = sum(
                sum(tcgen05_w4a16.tensor_sizes(n, k).values())
                for _, n, k in self._dense_projections("w_tc")
            )
            free_mem = _free_memory(driver)
            if tc_need and free_mem is not None:
                arena_est = sum(_ceil(size, 256) * 256 for size in sizes.values())
                if tc_need + arena_est + (128 << 20) > free_mem:
                    self.use_tcgen05 = False
                    self.tcgen05_plans.clear()
                    sizes.pop("tcgen05_partial", None)
        if wave48 and self.fast_path and self.awq_mode == "mma" and not self.use_tcgen05:
            scratch = max(plan.partial_bytes(n, kv if kind == "qkv" else 0)
                          for (kind, n, _), plan in self.tmma_plans.items())
            if scratch:
                sizes["tmma_partial"] = scratch
        if cfg.moe_experts:
            pure_moe.workspace(self, sizes, moe_b4_mode)
        elif self.use_tcgen05:
            self._ensure_tcgen05()
        elif self.fast_path and self.awq_mode == "mma" and self.profile.direct_mma and batch_size > 1:
            free_mem = _free_memory(driver)
            mma_need = (
                sum((n // 8) * (k // cfg.group_size) * 32 * 16 for _, n, k in self._dense_projections("w_mma"))
                if free_mem is not None else 0
            )
            arena_est = sum(_ceil(size, 256) * 256 for size in sizes.values())
            if mma_need and free_mem is not None and mma_need + arena_est + (128 << 20) > free_mem:
                if half_ok and batch_size in (1, 2, 4, 16):
                    self.awq_mode = "h2_w"
                    sizes.pop("tmma_partial", None)
                else:
                    self._ensure_direct_mma()
            else:
                self._ensure_direct_mma()
        if prefix_workspace is not None:
            sizes.update(cache=0, parts=0)
            sizes.update(prefix_workspace)
        self.size = sum(_ceil(size, 256)*256 for size in sizes.values())
        self.host_size = max(8 + prompt_len*4, 8*batch_size, sizes["logits"])
        if prefix_workspace is not None:
            self.host_size = max(self.host_size, sizes["slot"] + sizes.get("prefix_ctrl", 0),
                                 sizes["token"], sizes.get("prefix_commit_idx", 0))
        self._allocate(sizes)
        if cfg.moe_experts:
            try:
                pure_moe.prepare_attention(self)
            except BaseException:
                try:
                    self.close()
                except BaseException:
                    # Setup failed before the engine could register this episode.
                    driver.stack.callback(self.close)
                    raise
                raise

    def _allocate(self, sizes):
        with ExitStack() as stack:
            self._device_stack = stack.enter_context(ExitStack())
            self._host_stack = stack.enter_context(ExitStack())
            self.owner = stack.enter_context(ExitStack())
            self.base = p = self.driver.alloc(self.size, self._device_stack)
            self.host = self.driver.pinned(self.host_size, self._host_stack)
            self.buf = {}
            for name, size in sizes.items():
                self.buf[name] = p
                p += _ceil(size, 256)*256
            stack.pop_all()

    def _zero_host_if_quiescent(self):
        if not self._host_busy and self.host:
            ct.memset(self.host, 0, self.host_size)
            self._host_wiped = True

    def _dense_projections(self, suffix):
        for i in range(self.cfg.layers):
            layer = f"model.layers.{i}."
            for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                         "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                key = layer + proj + "."
                if key + suffix in self.weights:
                    continue
                k, words = self.cfg.shapes[key + "qweight"]
                yield key, words * 8, k

    def _ensure_tcgen05(self):
        w, d = self.weights, self.driver
        # Publish the cache only after all three tensors per projection are
        # ready. A failed allocation or repack must leave later episodes usable.
        packed = w.copy()
        with ExitStack() as pending:
            for key, n, k in self._dense_projections("w_tc"):
                for suffix, size in tcgen05_w4a16.tensor_sizes(n, k).items():
                    packed[key + suffix] = d.alloc(size, pending)
                tcgen05_w4a16.repack(d, packed, key, n, k)
            if len(packed) != len(w):
                d.sync()
                d.stack.enter_context(pending.pop_all())
                w.update(packed)

    def _ensure_direct_mma(self):
        w, d = self.weights, self.driver
        # Publish w_mma transactionally so a failed allocation never leaks partial entries.
        packed = {}
        with ExitStack() as pending:
            for key, n, k in self._dense_projections("w_mma"):
                mkey = key + "w_mma"
                groups = k // self.cfg.group_size
                total = (n // 8) * groups * 32
                dst = d.alloc(total * 16, pending)
                d.launch("repack_pair_to_mma", _ceil(total, 256), 256,
                         (w[key + "qweight"], dst), (n, groups))
                packed[mkey] = dst
            if packed:
                d.sync()
                d.stack.enter_context(pending.pop_all())
                w.update(packed)

    def close(self):
        with self.driver.lock:
            if self.closed:
                return
            self._closing = True
            try:
                self.driver.bind()
                if not self._device_wiped:
                    try:
                        self.driver.wipe(self.base, self.size)
                        blas = getattr(self.driver, "blas", None)
                        ws_ptr = getattr(blas, "workspace_ptr", 0)
                        ws_bytes = getattr(blas, "workspace_bytes", 0)
                        if (type(ws_ptr) is int and type(ws_bytes) is int
                                and ws_ptr > 0 and ws_bytes > 0):
                            self.driver.wipe(ws_ptr, ws_bytes)
                    except BaseException:
                        self._device_quarantined = True
                        raise
                    self._device_wiped = True
                    self._device_quarantined = False
                    # A successful wipe synchronized all pending host transfers.
                    self._host_busy = False
                self.owner.close()
            except BaseException as error:
                try:
                    self._zero_host_if_quiescent()
                except BaseException as host_error:
                    raise error from host_error
                raise

            self._zero_host_if_quiescent()
            # ExitStack consumes its callbacks even when a free raises.
            try:
                self._host_stack.close()
            finally:
                try:
                    self._device_stack.close()
                finally:
                    self.closed = True

    def _gemm(self, matrix, x, y, t, n, k, fp32=False, beta_one=False):
        d = self.driver
        shape = (t, n, k, fp32, beta_one)
        if not d.blas or self.blas_shapes.get(shape) is False:
            return False
        if beta_one:
            try:
                ok = d.blas.gemm(d.stream, matrix, x, y, t, n, k, fp32=fp32, beta_one=True)
            except TypeError:
                return False
        else:
            args = (d.stream, matrix, x, y, t, n, k)
            ok = d.blas.gemm(*args, fp32=True) if fp32 else d.blas.gemm(*args)
        self.blas_shapes[shape] = ok
        return ok

    def _linear(self, name: str, x: int, y: int, t: int, n: int, k: int, *, residual=False):
        w, d, b = self.weights, self.driver, self.buf
        key = name + ".weight"
        bias = w.get(name + ".bias")
        if self.cfg.group_size:
            packed = (w[name+".qweight"], w[name+".qzeros"], w[name+".scales"])
            dims = (n, k, self.cfg.group_size)
            if _awq_panel(n, k):
                if t == 1:
                    warps = 2 if n <= 2048 else 4
                    d.launch("awq_panel_gemv", _ceil(n, 4*warps), 32*warps, (x, *packed, y), (n, k))
                else:
                    matrix = b["expanded"]
                    d.launch("expand_awq_panel", _ceil(n*k//32, 128), 128, (*packed, matrix), (n, k))
            elif t == 1:
                d.launch("awq_gemv", _ceil(n, 32), 128, (x, *packed, y), dims)
            else:
                matrix = b["expanded"]
                d.launch("expand_awq", _ceil(n, 32)*_ceil(k, 32), 256, (*packed, matrix), dims)
        elif self.q4:
            packed = (w[key], w[key+".pairs"])
            if t == 1:
                d.launch("panel_gemv", _ceil(n, 16), 128, (x, *packed, y), (n, k))
            else:
                matrix = b["expanded"]
                d.launch("expand_panel", _ceil(n*k, 256), 256, (*packed, matrix), (n, k))
        else:
            matrix = w[key]
            if t == 1:
                d.launch("gemv", _ceil(n, 4), 128, (x, matrix, y, None), (n, k))
        if t > 1 and not (min(n, k) >= 32 and self._gemm(matrix, x, y, t, n, k)):
            d.launch("gemm", _ceil(t, 16)*_ceil(n, 16), 256, (x, matrix, y), (t, n, k))
        if residual:
            d.launch("add_residual", _ceil(t*n, 256), 256, (b["x"], y, bias), (t*n, n))
        elif bias:
            d.launch("bias_add", _ceil(t*n, 256), 256, (y, bias), (t*n, n))

    def _run(self, t: int, cancel=None, seq=0) -> bool:
        if t == 1 and self.fast_path:
            return self._decode(1, cancel, seq)
        c, w, b = self.cfg, self.weights, self.buf
        if seq:
            b = dict(b, slot=b["slot"]+8*seq, token=b["token"]+4*seq,
                     logits=b["logits"]+4*self.vocab_pad*seq)
        op = self.driver.launch
        h, kv, dim, d, f = c.heads, c.kv_heads, c.head_dim, c.width, c.ffn
        x, y = b["x"], b["norm"]

        def norm(src, dst, name, rows=t, width=d):
            op("rmsnorm", rows, 256, (src, w[name+".weight"], dst), (width, c.eps))

        op("embed_lookup", _ceil(t*d, 256), 256,
           (w["model.embed_tokens.weight"], b["slot" if t == 1 else "ids"], x), (t*d, d))
        op("angles", _ceil(t*dim//2, 256), 256, (w["freq"], b["slot"], b["angles"]), (t*dim//2,))
        for i in range(c.layers):
            if cancel is not None and cancel.is_set():
                return False
            layer = f"model.layers.{i}."
            attn, mlp = layer+"self_attn.", layer+"mlp."
            norm(x, y, layer+"input_layernorm")
            for p, heads in (("q", h), ("k", kv), ("v", kv)):
                self._linear(attn+p+"_proj", y, b[p], t, heads*dim, d)
                if attn+p+"_norm.weight" in w:
                    norm(b[p], b[p], attn+p+"_norm", t*heads, dim)
            keys = b["cache"] + (2*i*self.batch_size + seq)*self.stride
            values = keys + self.batch_size*self.stride
            op("rope_kv_append", _ceil(t*(h+kv)*dim//2, 256), 256,
               (b["q"], b["k"], b["v"], keys, values, b["angles"], b["slot"]),
               (t, h, kv, self.capacity))
            _attention(self.driver, b["q"], keys, values, b["slot"], b["context"], b["parts"],
                       t, h, kv, self.capacity, self.splits if t == 1 else 0)
            self._linear(attn+"o_proj", b["context"], y, t, d, h*dim, residual=True)
            norm(x, y, layer+"post_attention_layernorm")
            if c.moe_experts:
                pure_moe.moe_reference_layer(self, mlp, t)
                continue
            for p in ("gate", "up"):
                self._linear(mlp+p+"_proj", y, b[p], t, f, d)
            op("swiglu", _ceil(t*f, 256), 256, (b["gate"], b["up"]), (t*f,))
            self._linear(mlp+"down_proj", b["gate"], y, t, d, f, residual=True)
        norm(x + (t-1)*d*2, y, "model.norm", 1)
        op("gemv", _ceil(self.vocab, 4), 128, (y, w["lm_head.weight"], None, b["logits"]), (self.vocab, d))
        op("argmax", 1, 256, (b["logits"], b["token"]), (self.vocab,))
        return True

    def forward(self, ids, start: int, cancel=None, *, eager=False, greedy=False) -> np.ndarray | int | None:
        return self._forward(ids, start, cancel, eager, greedy, 0)

    def _forward(self, ids, start, cancel, eager, greedy, seq):
        t = len(ids)
        if not 0 <= start < start + t <= self.capacity:
            raise ValueError("invalid KV cache range")
        if start and t != 1:
            raise ValueError("non-zero KV cache offset requires single-token decode")
        if t > self.prompt_len:
            raise ValueError("invalid KV cache range")
        if any(not isinstance(i, (int, np.integer)) or not 0 <= i < self.vocab for i in ids):
            raise ValueError("token outside the checkpoint vocabulary")
        d, b = self.driver, self.buf
        with d.lock:
            if self.closed or self._closing:
                raise RuntimeError("episode is closed")
            d.bind()
            if cancel is not None and cancel.is_set():
                return None
            if t == 1 and not eager and self.graph is None:
                self.graph = d.capture(lambda: self._run(1), self.owner)
            slot = (ct.c_int32 * 2).from_address(self.host)
            slot[0], slot[1] = int(ids[0]), start
            self._host_busy = True
            d.write(b["slot"]+8*seq, self.host, 8)
            if t > 1:
                dst = self.host + 8
                np.ctypeslib.as_array((ct.c_int32*t).from_address(dst))[:] = ids
                d.write(b["ids"], dst, t*4)
            if t == 1 and not eager:
                d.replay(self.graph)
            elif not self._run(t, cancel, seq):
                return None
            if greedy:
                d.read(self.host, b["token"]+4*seq, 4)
                self._host_busy = False
                return ct.c_int32.from_address(self.host).value
            d.read(self.host, b["logits"]+4*seq*self.vocab_pad, self.vocab*4)
            self._host_busy = False
            return np.ctypeslib.as_array((ct.c_float*self.vocab).from_address(self.host)).copy()

    def _decode(self, batch, cancel=None, seq=0):
        """Record one full decode. KV is [layer, K/V, batch, head, time, D]."""
        c, w, b = self.cfg, self.weights, self.buf
        op = self.driver.launch
        h, kv, d, f = c.heads, c.kv_heads, c.width, c.ffn
        qdim, kdim = h*c.head_dim, kv*c.head_dim
        x, y = b["x"], b["norm"]
        slot = b["slot"] + seq*8
        logits = b["logits"] + seq*self.vocab_pad*4
        # Single-token prompts in a batch also use the GEMV specialization.
        mode = "h2_w" if batch == 1 and self.awq_mode == "mma" else self.awq_mode
        use_tcgen05 = self.use_tcgen05 and batch == self.batch_size and mode == "mma"
        plan = self.dispatch.get("qkv")
        if plan and batch == 1:
            plan = self.prompt_dispatch
        tmma = plan is not None and plan.use_tmma and mode == "mma"
        tile = batch
        if mode != "mma":
            # Exact SIMT tiles for explicit arithmetic comparisons, including B2 h2_w.
            candidates = (16, 4, 1) if mode else (4, 1)
            if plan and mode == "h2_w":
                candidates = (16, 4, 2, 1)
            tile = next(size for size in candidates if batch % size == 0)
        tiles = batch // tile
        rows = 4 if c.group_size else 1

        def norm(name):
            op("rmsnorm_fast", batch, 256, (x, w[name+".weight"], y), (d, c.eps))

        def project(kind, prefix, names, src, dst, n, k):
            if self.wave50_plan and self.wave50_plan.try_project(
                    self.driver, w, kind, prefix, names, src, dst, batch, n, k):
                return False
            if batch > 1 and not c.group_size and self.driver.blas:
                fns = getattr(self.driver, "functions", {})
                if (kind == "qkv" and self.prefix_runtime is None
                        and "qkv_tmp" in b and prefix + "qkv_proj.weight" in w
                        and "qknorm_rope_kv_append_qkv" in fns
                        and not any(prefix + nm + "_proj.bias" in w for nm in names)
                        and self._gemm(w[prefix + "qkv_proj.weight"], src, b["qkv_tmp"], batch, n + 2 * kdim, k)):
                    return True
                if (kind == "gate_up_swiglu" and "gate_up" in b
                        and prefix + "gate_up_proj.weight" in w
                        and not any(prefix + nm + "_proj.bias" in w for nm in names)
                        and ("swiglu_concat_vec8" in fns if n % 8 == 0 else "swiglu_concat" in fns)
                        and self._gemm(w[prefix + "gate_up_proj.weight"], src, b["gate_up"], batch, 2 * n, k)):
                    if n % 8 == 0:
                        iv8 = n // 8
                        op("swiglu_concat_vec8", _ceil(batch * iv8, 256), 256,
                           (b["gate_up"], b["gate"]), (batch, iv8))
                    else:
                        op("swiglu_concat", _ceil(batch * n, 256), 256,
                           (b["gate_up"], b["gate"]), (batch, n))
                    return False
                if (kind == "residual" and prefix + names[0] + "_proj.bias" not in w
                        and self._gemm(w[prefix + names[0] + "_proj.weight"], src, b["x"], batch, n, k, beta_one=True)):
                    return False
                for name in names:
                    residual = kind == "residual"
                    self._linear(prefix+name+"_proj", src, y if residual else b[name],
                                 batch, kdim if name in ("k", "v") else n, k, residual=residual)
                if kind == "gate_up_swiglu":
                    op("swiglu", _ceil(batch*n, 256), 256, (b["gate"], b["up"]), (batch*n,))
                return False
            tc = self.tcgen05_plans[kind, n, k] if use_tcgen05 else None
            args = [src]
            for name in names:
                key = prefix + name + "_proj."
                if tc:
                    args.extend((w[key+"w_tc"], w[key+"z_tc"], w[key+"s_tc"]))
                elif c.group_size:
                    wptr = w[key+"w_mma"] if (mode == "mma" and self.profile.direct_mma) else w[key+"qweight"]
                    args.extend((wptr, w[key+"qzeros"], w[key+"scales"]))
                else:
                    args.extend((w[key+"weight"], None, None))
                args.append(w.get(key+"bias"))
            args.extend([None] * (4*(3-len(names))))
            qkv = kind == "qkv"
            if tc:
                pointers = (*args, dst, b["k"] if qkv else None, b["v"] if qkv else None,
                            b.get("tcgen05_partial"))
                dims = (batch, n, k, kdim, tc.sk)
                self.driver.launch_grid(tc.name, (tc.grid_x,), (tc.threads,), pointers, dims,
                                        dynamic_smem=tc.smem_bytes)
                if tc.sk > 1:
                    op(tc.reduce_name, tc.reduce_grid_x, 256, pointers, dims)
                return False
            separate = (kind == "gate_up_swiglu" and not (tmma and batch == 4)
                        and self.profile.separate_gate_up(mode, tile))
            splits = self.kv_splits if qkv else 1
            second, third, outputs = None, None, n
            if qkv:
                second, third = b["k"], b["v"]
                outputs += 2*kdim*splits
            if separate:
                kind = "gate_up"
                second = b["up"]
                outputs += n
            args.extend((dst, second, third))
            if tmma:
                projection = self.tmma_plans.get((kind, n, k), self.dispatch[kind])
                pointers = (*args, b.get("tmma_partial"))
                dims = (n, k, kdim)
                op(projection.name, *projection.grid(n, kdim), pointers, dims)
                if projection.reduction:
                    op(projection.reduction, *projection.reduce_grid(n, kdim), pointers, dims)
            elif mode == "mma":
                warps, nt, _, wm = pure_decode.mma_geometry_2d(tile, kind, self.kernel_profile)
                # Round each matrix independently so a warp never straddles two.
                count = _ceil(n, 8*nt)
                if qkv:
                    count += 2*_ceil(kdim, 8*nt)
                elif separate:
                    count *= 2
                count *= wm
            else:
                warps, count = 4, outputs // rows
            if not tmma:
                op(pure_decode.linear_name(mode, kind, tile), _ceil(count, warps)*tiles,
                   32*warps, tuple(args), (n, k, kdim, tiles, splits))
            if separate:
                op("swiglu", _ceil(batch*n, 256), 256, (b["gate"], b["up"]), (batch*n,))
            return False

        op("embed_lookup_batch", _ceil(batch*d//8, 128), 128,
           (w["model.embed_tokens.weight"], slot, x), (batch*d//8, d//8))
        op("angles_batch", _ceil(batch*64, 128), 128, (w["freq"], slot, b["angles"]), (batch*64,))
        tc_plan = self.tc_gqa_prompt_plan if batch == 1 else self.tc_gqa_plan
        for i in range(c.layers):
            if cancel is not None and cancel.is_set():
                return False
            layer = f"model.layers.{i}."
            attn, mlp = layer+"self_attn.", layer+"mlp."
            if c.moe_experts and use_tcgen05:
                pure_moe.stage_attention_tc(self, i)
            elif c.moe_experts and mode == "mma" and self.profile.direct_mma:
                pure_moe.stage_attention(self, i)
            norm(layer+"input_layernorm")
            qkv_packed = project("qkv", attn, ("q", "k", "v"), y, b["q"], qdim, d)
            if self.prefix_runtime is not None:
                self.prefix_runtime.record_layer(self, i, batch)
            else:
                keys = b["cache"] + (2*i*self.batch_size+seq)*self.stride
                values = keys + self.batch_size*self.stride
                if qkv_packed:
                    op("qknorm_rope_kv_append_qkv", batch*(h+kv), 16,
                       (b["qkv_tmp"], b["q"], keys, values, b["angles"], slot,
                        w.get(attn+"q_norm.weight"), w.get(attn+"k_norm.weight")), (h, kv, self.capacity, c.eps))
                else:
                    op("qknorm_rope_kv_append", batch*(h+kv), 16,
                       (b["q"], b["k"], b["v"], keys, values, b["angles"], slot,
                        w.get(attn+"q_norm.weight"), w.get(attn+"k_norm.weight")), (h, kv, self.capacity, c.eps))
                if c.moe_experts:
                    pure_moe.attention(self, batch, keys, values, slot)
                elif tc_plan is not None:
                    splits = tc_plan["splits"]
                    grid = batch * kv * splits
                    ptrs = (b["q"], keys, values, slot, b["context"], b["parts"])
                    dims = (h, kv, self.capacity, splits)
                    if tc_plan["dynamic_smem"] > 0:
                        self.driver.launch_grid(tc_plan["kernel"], (grid,), (tc_plan["threads"],),
                                                ptrs, dims, dynamic_smem=tc_plan["dynamic_smem"])
                    else:
                        op(tc_plan["kernel"], grid, tc_plan["threads"], ptrs, dims)
                    if splits > 1:
                        op("merge_log2_fast", batch*h, 16, (b["parts"], slot, b["context"]), (h, splits))
                else:
                    if plan and self.gqa_db_ok:
                        splits = self.attention_splits if plan.use_double_buf_gqa else self.fast_splits
                        attn_name, _, attn_threads = plan.attention(h, kv)
                        attn_heads = kv if plan.use_double_buf_gqa else h
                        launch = (attn_name, batch*attn_heads*splits, attn_threads)
                    else:
                        splits = self.fast_splits
                        grouped = batch > 1 and self.profile.grouped_attn and h % kv == 0 and h > kv
                        heads = kv*_ceil(h//kv, 4) if grouped else h
                        launch = ("attention_decode_grouped" if grouped else "attention_decode_fast",
                                  batch*heads*splits, pure_decode.GROUPED_THREADS if grouped else 256)
                    op(*launch,
                       (b["q"], keys, values, slot, b["context"], b["parts"]), (h, kv, self.capacity, splits))
                    if splits > 1:
                        op("merge_fast", batch*h, 16, (b["parts"], slot, b["context"]), (h, splits))
            project("residual", attn, ("o",), b["context"], x, d, qdim)
            norm(layer+"post_attention_layernorm")
            if c.moe_experts:
                pure_moe.decode(self, mlp, batch)
                continue
            project("gate_up_swiglu", mlp, ("gate", "up"), y, b["gate"], f, d)
            project("residual", mlp, ("down",), b["gate"], x, d, f)
        norm("model.norm")
        if batch == 1:
            op("gemv", _ceil(self.vocab, 4), 128, (y, w["lm_head.weight"], None, logits), (self.vocab, d))
        elif not self._gemm(w["lm_head.weight"], y, logits, batch, self.vocab_pad, d, True):
            head, head_tiles, count = pure_decode.head_geometry(batch)
            op(head, _ceil(self.vocab_pad, 4)*head_tiles, 128,
               (y, w["lm_head.weight"], logits), (self.vocab_pad, d, count))
        op("argmax_fast", 64*batch, 256, (logits, b["candidates"]), (self.vocab, self.vocab_pad))
        op("argmax_finish", batch, 256, (b["candidates"], b["token"]+4*seq))
        return True


class BatchEpisode(Episode):
    """Lockstep generation with independent sequence positions and a shared prefill workspace."""
    def __init__(self, driver, cfg, weights, capacity, prompt_len, vocab, batch_size, **options):
        super().__init__(driver, cfg, weights, capacity, prompt_len, vocab,
                         batch_size=batch_size, **options)
        self.lengths = [0]*batch_size

    def forward(self, *args, **kwargs):
        raise TypeError("use BatchEpisode.prefill or BatchEpisode.step")

    def prefill(self, prompts, *, greedy=False):
        if len(prompts) != self.batch_size:
            raise ValueError("one prompt required per sequence")
        with self.driver.lock:
            self.lengths = [0]*self.batch_size
            result = [self._forward(ids, 0, None, True, greedy, seq)
                      for seq, ids in enumerate(prompts)]
            self.lengths = list(map(len, prompts))
            return np.asarray(result)

    def _record(self):
        if self.fast_path:
            self._decode(self.batch_size)
        else:
            # Deliberately serial reference for --no-fast and unsupported layouts.
            for seq in range(self.batch_size):
                self._run(1, seq=seq)

    def step(self, tokens, positions, eager=False, greedy=True):
        d, b, batch = self.driver, self.buf, self.batch_size
        if len(tokens) != batch or len(positions) != batch:
            raise ValueError("one token and position required per sequence")
        with d.lock:
            if self.closed or self._closing:
                raise RuntimeError("episode is closed")
            if any(not isinstance(t, (int, np.integer)) or not 0 <= t < self.vocab for t in tokens):
                raise ValueError("token outside the checkpoint vocabulary")
            if any(not isinstance(p, (int, np.integer)) or not 0 <= p < self.capacity or p > length
                   for p, length in zip(positions, self.lengths)):
                raise ValueError("invalid KV cache range")
            d.bind()
            slots = (ct.c_int32*(2*batch)).from_address(self.host)
            slots[::2], slots[1::2] = tokens, positions
            self._host_busy = True
            d.write(b["slot"], self.host, 8*batch)
            if not eager and self.graph is None:
                if self.fast_path and batch > 1 and d.blas:
                    # Initialize Lt and cache layouts/unsupported shapes outside
                    # capture. The graph overwrites these same valid KV slots.
                    self._record()
                    d.sync()
                self.graph = d.capture(self._record, self.owner)
            if eager:
                self._record()
            else:
                d.replay(self.graph)
            if greedy:
                d.read(self.host, b["token"], 4*batch)
                result = np.ctypeslib.as_array((ct.c_int32*batch).from_address(self.host)).copy()
            else:
                result = self._read_logits()
            self._host_busy = False
            self.lengths = [int(p)+1 for p in positions]
            return result

    def _read_logits(self):
        count = self.batch_size*self.vocab_pad
        self.driver.read(self.host, self.buf["logits"], 4*count)
        data = np.ctypeslib.as_array((ct.c_float*count).from_address(self.host))
        return data.reshape(self.batch_size, self.vocab_pad)[:, :self.vocab].copy()
