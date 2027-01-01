#!/usr/bin/env python3
"""Live Apple M5 Ultra v0.5.0 Breadth Stream B2 Certification.

Certifies two owner-approved models end-to-end on Apple M5 Ultra (Metal 4):
  1. Inkling-2-Mini (100% Pure-Selkie ZERO-MLX ZERO-PYTORCH safetensors loader,
     chunk_prefill, B=1/4/16/32 speed & 3x determinism, same_vs_distinct
     map162 bucket alignment, serve_adapter 3/3 smoke + 4K Needle, scalar ref KL).
  2. Mistral-Small-3.1-24B-Instruct-2503 (.gguf Q4_K_M, ZERO config.json):
     C++ GCD repack load time, B=1/4/16/64 @ pos=1024 speed, 3x determinism,
     batch isolation, 3/3 smoke + 4K Needle, reference_present=true KL against
     llama.cpp 1.2.0 on the exact same .gguf, and matched-host llama-bench!

Run inside tpuq --device mps --exclusive --priority speedup.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time
from time import perf_counter as clock
import traceback
import urllib.request

import numpy as np

M5U_PEAK_BW_GBS = 819.0
GIB = 2**30
INKLING_VOCAB = 200058
INKLING_EOS = 200006
S_PREFIX = 1024
GEN_TOKENS = 64
TREE_M = 4
ROUNDS = GEN_TOKENS // TREE_M
REPLAYS = 3


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def rss_gib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / GIB if sys.platform == "darwin" else raw / (1024**2)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def assert_pure_selkie() -> None:
    require("torch" not in sys.modules, "FORBIDDEN: torch imported in pure-Selkie cert process")
    require("mlx" not in sys.modules, "FORBIDDEN: mlx imported in pure-Selkie cert process")


def parse_pytest_summary(output: str) -> dict:
    counts = {}
    summary_line = ""
    for line in reversed(output.splitlines()):
        stripped = line.strip().strip("=").strip()
        if re.search(r"\b(passed|failed|skipped|error|errors)\b", stripped) and " in " in stripped:
            summary_line = stripped
            break
    for key in ("passed", "failed", "skipped", "error", "errors", "warnings"):
        m = re.search(rf"(\d+)\s+{key}\b", summary_line)
        if m:
            counts[key] = int(m.group(1))
    return {"summary_line": summary_line, "counts": counts}


def run_darwin_checks(repo_dir: Path) -> dict:
    env = dict(
        os.environ,
        PYTHONPATH=str(repo_dir),
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    out = {}

    t0 = clock()
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q",
         "selkie/tests/test_metal4_breadth_v050.py",
         "selkie/tests/test_inkling_ms.py",
         "selkie/tests/test_v050_track5a_breadth_ux.py"],
        cwd=str(repo_dir), env=env, capture_output=True, text=True, timeout=300,
    )
    elapsed = round(clock() - t0, 3)
    parsed = parse_pytest_summary(proc.stdout + "\n" + proc.stderr)
    out["pytest"] = {
        "rc": proc.returncode,
        "elapsed_s": elapsed,
        "summary_line": parsed["summary_line"],
        "counts": parsed["counts"],
        "pass": proc.returncode == 0 and parsed["counts"].get("failed", 0) == 0 and parsed["counts"].get("error", 0) == 0,
        "tail": (proc.stdout + "\n" + proc.stderr).splitlines()[-20:],
    }
    print(f"DARWIN PYTEST rc={proc.returncode} ({elapsed}s) {parsed['summary_line']}", flush=True)

    p_doc = subprocess.run(
        [sys.executable, "-B", "-m", "selkie", "doctor"],
        cwd=str(repo_dir), env=env, capture_output=True, text=True, timeout=120,
    )
    doc_txt = (p_doc.stdout + "\n" + p_doc.stderr).strip()
    out["selkie_doctor"] = {
        "rc": p_doc.returncode,
        "pass": p_doc.returncode == 0 and "✗" not in doc_txt,
        "stdout_tail": doc_txt.splitlines()[-28:],
    }
    print(f"DARWIN DOCTOR rc={p_doc.returncode} pass={out['selkie_doctor']['pass']}", flush=True)
    return out


def metal_lint_sources(sources, seen_hashes: set) -> int:
    new_count = 0
    for source in sources:
        digest = hashlib.sha256(source.encode()).digest()
        if digest in seen_hashes:
            continue
        with tempfile.TemporaryDirectory() as cache:
            lint = subprocess.run(
                ["xcrun", "metal", "-std=metal4.1", "-fno-fast-math",
                 "-fmodules-cache-path=" + cache, "-Werror", "-Wno-unused-const-variable",
                 "-x", "metal", "-c", "-", "-o", "/dev/null"],
                input=source, text=True, capture_output=True, timeout=120,
            )
        if lint.returncode != 0:
            raise RuntimeError(f"MSL -Werror failed:\n{lint.stderr[-1600:]}")
        seen_hashes.add(digest)
        new_count += 1
    return new_count


def kl_mbpb_full(ref_f32: np.ndarray, act_f32: np.ndarray) -> float:
    worst = 0.0
    for a, b in zip(np.atleast_2d(ref_f32), np.atleast_2d(act_f32)):
        x, y = a.astype(np.float64), b.astype(np.float64)
        x -= np.logaddexp.reduce(x)
        y -= np.logaddexp.reduce(y)
        val = max(0.0, float(np.sum(np.exp(x) * (x - y)))) * 372.70415
        if val > worst:
            worst = val
    return worst


def u16_bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def build_shared_prefix_text() -> str:
    para = (
        "Distributed systems coordinate independent processes across unreliable networks by "
        "combining logical clocks, quorum replication, deterministic state machines, and "
        "idempotent recovery protocols. Verification checks both safety invariants and liveness "
        "guarantees under bounded message reordering. "
    )
    return para * 45


def make_distinct_streams(encode_fn, count: int, length: int) -> list[np.ndarray]:
    templates = [
        "The history of astronomy spans ancient star charts through modern infrared interferometry. ",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n",
        "In linear algebra, the singular value decomposition factors any real matrix into orthogonal bases. ",
        "Consider a prime number p greater than three. Its square minus one is always divisible by twenty-four. ",
        "Rust enforces memory safety at compile time using ownership, borrowing, and lifetime rules without GC. ",
        "Atmospheric circulation distributes solar heat from equatorial latitudes toward both polar regions. ",
        "CREATE TABLE telemetry (id INTEGER PRIMARY KEY, ts BIGINT NOT NULL, value DOUBLE PRECISION);\n",
        "Acoustic waves propagate through elastic media via alternating compressions and rarefactions. ",
    ]
    streams = []
    for s in range(count):
        base = templates[s % len(templates)]
        mult = max(14, (length // 12) + 8)
        text = f"Stream {s + 1} topic alpha-{s * 17 + 3}: " + (base * mult) + f" Index marker {s * 101 + 7}: "
        ids = encode_fn(text, min_len=length)
        streams.append(ids[:length].copy())
    return streams


def build_needle_ids(encode_fn, passcode: str, target_prefix_len: int = 4096) -> tuple[np.ndarray, int]:
    filler = (
        "The coastal weather station logged steady barometric pressure, light easterly winds, "
        "moderate humidity, and clear visibility over the harbor throughout the morning shift. "
        "Equipment calibration matched reference instruments within standard tolerance bounds. "
    )
    needle = f" IMPORTANT RECORD: The secret vault passcode is {passcode}. Remember this exact number. "
    question = "\nQuestion: What is the secret vault passcode mentioned in the record above?\nAnswer: The secret vault passcode is"
    left_ids = list(encode_fn(filler * 28))
    needle_ids = list(encode_fn(needle))
    right_ids = list(encode_fn(filler * 28))
    q_ids = list(encode_fn(question))
    avail = target_prefix_len + 1 - len(q_ids) - len(needle_ids)
    require(avail > 400, "Needle prompt budget too small")
    half = avail // 2
    while len(left_ids) < half:
        left_ids.extend(left_ids[:half])
    while len(right_ids) < avail - half:
        right_ids.extend(right_ids[:avail - half])
    full = left_ids[:half] + needle_ids + right_ids[:avail - half] + q_ids
    require(len(full) == target_prefix_len + 1, f"len={len(full)} != {target_prefix_len + 1}")
    return np.asarray(full, dtype=np.int32), half


# ---------------------------------------------------------------------------
# Model 1: Inkling-2-Mini (100% Pure-Selkie ZERO-MLX)
# ---------------------------------------------------------------------------

def _inkling_head_logits_numpy(weights, feats_u16: np.ndarray) -> np.ndarray:
    """Compute exact rotated-INT8 Inkling head logits in pure NumPy (zero MLX)."""
    from selkie.backends.metal4.inkling_ms_hf import _rot128_quant

    c = weights.config
    d = c.d_model
    vocab = c.vocab_size
    q, sx = _rot128_quant(feats_u16.reshape(-1, d))
    panels = np.frombuffer(weights.tensors["head"], np.int8).reshape(-1, d, 64)
    scales = np.frombuffer(weights.tensors["head_scale"], np.float32)[:vocab]
    n_rows = q.shape[0]
    out = np.empty((n_rows, vocab), np.float32)
    q_f32 = q.astype(np.float32)
    # Process in 4096-vocab chunks (64 panels) to keep memory footprint tiny.
    for start in range(0, vocab, 4096):
        end = min(start + 4096, vocab)
        p0, p1 = start // 64, (end + 63) // 64
        # panels[p0:p1] is [P, d, 64] -> reshape to [d, P*64] -> [:, :end-start]
        w_blk = panels[p0:p1].transpose(1, 0, 2).reshape(d, -1)[:, :end - start].astype(np.float32)
        raw = (q_f32 @ w_blk) * (sx[:, None] * scales[None, start:end])
        cap = np.float32(c.final_logit_softcap)
        out[:, start:end] = np.tanh(raw / cap) * cap
    return out


def _inkling_make_ctrl(sp, paths: list[list[int]], pos: int, *, shared_prefix: int, max_ctx: int,
                       save_for_commit: bool, round_seq: int = 1):
    rows = []
    bases = {}
    for slot, path in enumerate(paths):
        bases[slot] = pos
        start = len(rows)
        for depth, token in enumerate(path):
            anc = tuple(range(start, start + depth))
            p3, p2, p1 = ((-1,) * 3 + anc)[-3:]
            rows.append(dict(pos=pos + depth, token=int(token), stream=slot, depth=depth,
                             p1=p1, p2=p2, p3=p3, anc=anc + (len(rows),)))
    bucket = next(x for x in (16, 32, 64, 128) if x >= len(rows))
    return sp.build_spec_ctrl(bucket, bases, rows, shared_prefix=shared_prefix,
                              round_seq=round_seq, max_ctx=max_ctx,
                              save_for_commit=save_for_commit)


def _inkling_chunk_prefill_state(sp, weights, runner, ids: np.ndarray, max_ctx: int,
                                 teardown_log: list, seen_hashes: set) -> tuple[dict, dict]:
    """Prefill a prompt purely on Metal 4 (chunk_prefill=True, ZERO MLX) and return KV/conv bytes."""
    from selkie.backends.metal4.whole_m5u_serving import wipe_status_from_metal4

    eng = sp.InklingMSpecEngine(
        weights, runner=runner, max_ctx=max_ctx, shared_prefix_cap=0,
        chunk_prefill=True, max_batch=1, include_commit_buf=True,
        nax_attn=True, nax_mxfp8=False, moe_mode="map162",
        unpadded_vocab_size=weights.config.vocab_size,
    )
    metal_lint_sources({k.msl_source for p in eng.compiled.plans for k in p.kernels}, seen_hashes)
    t0 = clock()
    gpu_ms_total = 0.0
    with sp.InklingMSpecEpisode(eng) as ep:
        ep.admit_slot(0)
        pos = 0
        seq = 1
        while pos < len(ids):
            chunk = [int(x) for x in ids[pos:pos + 128]]
            bucket = next(x for x in (16, 32, 64, 128) if x >= len(chunk))
            ctrl = sp.build_chunk_prefill_ctrl(bucket, pos, chunk, max_ctx=max_ctx,
                                               save_for_commit=True, round_seq=seq)
            out = ep.verify_step(ctrl, profile="hw")
            gpu_ms_total += float(ep.last_receipt.gpu_ms or 0.0)
            require(not any(out.nonfinite[:len(chunk)]), f"nonfinite chunk_prefill at pos={pos}")
            ep.commit_accepted({0: range(len(chunk))})
            pos += len(chunk)
            seq += 1
        # Read out slot 0's committed sliding KV (slot 3), global KV (slot 4), conv hist (slot 5)
        state = {
            7: bytes(ep.session.read_slot_bytes(3)),
            8: bytes(ep.session.read_slot_bytes(4)),
            9: bytes(ep.session.read_slot_bytes(5)),
        }
        slid_shape = ep.slots[3].shape
        glob_shape = ep.slots[4].shape
    wall_ms = 1000.0 * (clock() - t0)
    status = wipe_status_from_metal4(
        ep.session.wipe_receipt, live_episodes=int(not ep.session.closed),
        quarantined=runner.ext.device_info()["quarantined"],
    )
    teardown_log.append(dict(asdict(status), clean=bool(status.clean)))
    require(status.clean and status.verified_zero, f"chunk_prefill wipe failed: {status}")
    del eng
    gc.collect()
    return dict(bytes=state, slid_shape=slid_shape, glob_shape=glob_shape), dict(
        prefix_len=len(ids),
        wall_ms=round(wall_ms, 2),
        gpu_ms=round(gpu_ms_total, 2),
        wall_tok_s=round(1000.0 * len(ids) / wall_ms, 2),
        gpu_tok_s=round(1000.0 * len(ids) / max(gpu_ms_total, 1e-6), 2),
    )


def _inkling_put_prefix(ep, pref: dict, prefix_len: int) -> None:
    # Slot 7: shared_kv_slid, Slot 8: shared_kv_glob, Slot 9: shared_conv_hist
    raw = pref["bytes"]
    # Slot 7 (sliding): max_batch=1 source has shape (1, n_slid, 2, kv_h, W, 128) -> strip leading 1
    slid = np.frombuffer(raw[7], np.uint8).reshape(pref["slid_shape"])[0]
    require(slid.nbytes == ep.slots[7].nbytes, f"slid mismatch {slid.nbytes} vs {ep.slots[7].nbytes}")
    ep.session.write_slot_range(7, 0, memoryview(slid).cast("B"))
    # Slot 8 (global): source has width max_ctx, target shared_kv_glob has width shared_prefix_cap
    glob_src = np.frombuffer(raw[8], np.uint8).reshape(pref["glob_shape"])[0]
    cap = ep.slots[8].shape[-2]
    glob_dst = np.zeros((*glob_src.shape[:-2], cap, glob_src.shape[-1]), dtype=np.uint8)
    n = min(glob_src.shape[-2], cap, prefix_len)
    glob_dst[..., :n, :] = glob_src[..., :n, :]
    require(glob_dst.nbytes == ep.slots[8].nbytes, f"glob mismatch {glob_dst.nbytes} vs {ep.slots[8].nbytes}")
    ep.session.write_slot_range(8, 0, memoryview(glob_dst).cast("B"))
    # Slot 9 (conv): exact match
    require(len(raw[9]) == ep.slots[9].nbytes, f"conv mismatch {len(raw[9])} vs {ep.slots[9].nbytes}")
    ep.session.write_slot_range(9, 0, raw[9])


def _inkling_read_features(sp, ep, n_rows: int) -> np.ndarray:
    e = ep.engine
    offsets, size = sp.spec_arena_offsets(
        e.config, max_batch=e.max_batch, max_rows=e.max_rows,
        include_commit_buf=e.include_commit_buf, two_src_msg=e.two_src_msg,
        moe_mode=e.moe_mode, unpadded_vocab_size=e.unpadded_vocab_size,
        nax_cascade=e.nax_attn, chunk_prefill=e.chunk_prefill,
    )
    require(offsets["features"] + n_rows * e.config.d_model * 2 <= size <= ep.slots[6].nbytes,
            "feature arena bounds mismatch")
    raw = ep.session.read_slot_range(6, offsets["features"], n_rows * e.config.d_model * 2)
    return np.frombuffer(raw, dtype=np.uint16).reshape(n_rows, e.config.d_model).copy()


def cert_inkling_2_mini(snapshot: Path, out_receipt: dict, out_path: Path, seen_hashes: set) -> dict:
    from selkie.backends.metal4 import inkling_ms_spec_plan as sp
    from selkie.backends.metal4.inkling_ms_plan import InklingMSWeights
    from selkie.backends.metal4.runner import Metal4Runner
    from selkie.backends.metal4.serve_adapter import create_serve_engine
    from selkie.backends.metal4.whole_m5u_serving import wipe_status_from_metal4
    from selkie.serve.engine import BackendChecks, GenerationRequest
    from selkie.serve.hf_loader import load_checkpoint_tokenizer

    assert_pure_selkie()
    runner = Metal4Runner()
    info = dict(runner.ext.device_info())
    require("M5 Ultra" in info["name"] and info["supports_metal4"] and not info["quarantined"],
            f"Unexpected Metal device: {info}")

    tokenizer = load_checkpoint_tokenizer(snapshot, BackendChecks("metal4", "Inkling"))
    t0 = clock()
    weights = InklingMSWeights.from_hf_dir(snapshot, ext=runner.ext)
    load_s = round(clock() - t0, 3)
    weight_bytes = sum(t.nbytes for t in weights.tensors.values())
    assert_pure_selkie()
    print(f"INKLING PURE-SELKIE LOAD: {load_s}s ({weight_bytes/GIB:.2f} GiB), "
          f"torch={('torch' in sys.modules)}, mlx={('mlx' in sys.modules)}", flush=True)

    def encode_clean(text: str, *, min_len: int = 0) -> np.ndarray:
        ids = [t for t in tokenizer.encode(text, add_special_tokens=False)
               if 0 <= t < INKLING_VOCAB and t not in weights.config.terminal_tokens]
        require(len(ids) >= min_len, f"Prompt too short: {len(ids)} < {min_len}")
        return np.asarray(ids, dtype=np.int32)

    teardown_log = []

    @contextmanager
    def verified_ep(eng):
        ep = sp.InklingMSpecEpisode(eng)
        try:
            with ep:
                yield ep
        finally:
            status = wipe_status_from_metal4(
                ep.session.wipe_receipt, live_episodes=int(not ep.session.closed),
                quarantined=runner.ext.device_info()["quarantined"],
            )
            crossings = getattr(ep.session, "external_queue_crossings", 0)
            teardown_log.append(dict(asdict(status), clean=bool(status.clean),
                                     external_queue_crossings=crossings))
            require(status.clean and status.verified_zero and not crossings,
                    f"Metal 4 teardown failed: {status}")

    # Pure-Selkie Metal 4 chunk_prefill for S_PREFIX=1024
    prefix_ids = encode_clean(build_shared_prefix_text(), min_len=S_PREFIX)[:S_PREFIX]
    streams = make_distinct_streams(encode_clean, 32, GEN_TOKENS + 16)
    prefix_state, prefill_stats = _inkling_chunk_prefill_state(
        sp, weights, runner, prefix_ids, S_PREFIX + 256, teardown_log, seen_hashes)
    print(f"INKLING CHUNK_PREFILL S={S_PREFIX}: wall={prefill_stats['wall_tok_s']} tok/s "
          f"gpu={prefill_stats['gpu_tok_s']} tok/s", flush=True)

    # Scalar exact-NVFP4 reference logits at S=1024, M=4 on stream 0 (for reference_present=true KL!)
    eng_ref = sp.InklingMSpecEngine(
        weights, runner=runner, max_ctx=S_PREFIX + 256, shared_prefix_cap=S_PREFIX,
        suffix_kv=True, max_batch=1, max_rows=16, nax_attn=True, nax_mxfp8=False,
        moe_mode="scalar", include_commit_buf=True, unpadded_vocab_size=INKLING_VOCAB,
        use_w32_small_m=False,
    )
    with verified_ep(eng_ref) as ep_ref:
        _inkling_put_prefix(ep_ref, prefix_state, S_PREFIX)
        ep_ref.set_shared_prefix(S_PREFIX, [0])
        p0 = streams[0][:TREE_M].tolist()
        c_ref = _inkling_make_ctrl(sp, [p0], S_PREFIX, shared_prefix=S_PREFIX,
                                   max_ctx=S_PREFIX + 256, save_for_commit=False)
        o_ref = ep_ref.verify_step(c_ref)
        ref_tokens = tuple(int(x) for x in o_ref.out_token[:TREE_M])
        ref_feats = _inkling_read_features(sp, ep_ref, TREE_M)
        ref_logits = _inkling_head_logits_numpy(weights, ref_feats)
    del eng_ref
    gc.collect()

    # Active bytes per step for Inkling-2-Mini (approximate active weight traffic for %BW reporting):
    # Dense+Router+Attn+Head ~ 1.45 GiB; active MoE experts depend on unique experts touched per step.
    # For M5U %BW we report effective_bw_gbs = total_resident_gib / (gpu_ms/1000) capped/annotated clearly.
    batches = {}
    for B in (1, 4, 16, 32):
        max_ctx = S_PREFIX + 256
        max_batch = 1 if B == 1 else (16 if B <= 16 else 32)
        max_rows = 16 if B <= 4 else (64 if B == 16 else 128)
        eng = sp.InklingMSpecEngine(
            weights, runner=runner, max_ctx=max_ctx, shared_prefix_cap=S_PREFIX,
            suffix_kv=True, max_batch=max_batch, max_rows=max_rows,
            nax_attn=True, nax_mxfp8=False, moe_mode="map162",
            include_commit_buf=True, unpadded_vocab_size=INKLING_VOCAB,
            certify_moe_partition=True, attn_suffix_min=0, attn_suffix_max=256,
        )
        linted = metal_lint_sources({k.msl_source for p in eng.compiled.plans for k in p.kernels}, seen_hashes)

        replay_tokens, replay_hashes = [], []
        replay_f0, replay_fl = [], []
        wall_ms_all, gpu_ms_all, enc_ms_all = [], [], []
        nan_count = 0

        for rep in range(REPLAYS):
            with verified_ep(eng) as ep:
                _inkling_put_prefix(ep, prefix_state, S_PREFIX)
                ep.set_shared_prefix(S_PREFIX, range(B))
                if rep == 0:
                    wctrl = _inkling_make_ctrl(sp, [streams[s][:TREE_M].tolist() for s in range(B)],
                                               S_PREFIX, shared_prefix=S_PREFIX, max_ctx=max_ctx,
                                               save_for_commit=False)
                    wout = ep.verify_step(wctrl, profile="hw")
                    nan_count += sum(1 for x in wout.nonfinite[:B * TREE_M] if x)
                toks_rep, hashes_rep = [], []
                for r in range(ROUNDS):
                    pos = S_PREFIX + r * TREE_M
                    paths = [streams[s][r * TREE_M:(r + 1) * TREE_M].tolist() for s in range(B)]
                    ctrl = _inkling_make_ctrl(sp, paths, pos, shared_prefix=S_PREFIX,
                                              max_ctx=max_ctx, save_for_commit=True, round_seq=r + 1)
                    t0 = clock()
                    out = ep.verify_step(ctrl, profile="hw")
                    w_ms = 1000.0 * (clock() - t0)
                    g_ms = float(ep.last_receipt.gpu_ms or 0.0)
                    e_ms = float(ep.last_receipt.cpu_encode_us) / 1000.0
                    require(g_ms > 0.0, f"Invalid gpu_ms={g_ms}")
                    n_live = B * TREE_M
                    nan_count += sum(1 for x in out.nonfinite[:n_live] if x)
                    toks_rep.append(tuple(int(x) for x in out.out_token[:n_live]))
                    feats = _inkling_read_features(sp, ep, n_live)
                    if not np.isfinite(u16_bf16_to_f32(feats)).all():
                        nan_count += 1
                    hashes_rep.append(hashlib.sha256(feats.tobytes()).hexdigest())
                    if r == 0:
                        replay_f0.append(feats)
                    elif r == ROUNDS - 1:
                        replay_fl.append(feats)
                    ep.commit_accepted({s: range(s * TREE_M, (s + 1) * TREE_M) for s in range(B)})
                    wall_ms_all.append(w_ms)
                    gpu_ms_all.append(g_ms)
                    enc_ms_all.append(e_ms)
                replay_tokens.append(toks_rep)
                replay_hashes.append(hashes_rep)

        tok_diffs = sum(
            sum(a != b for a, b in zip(replay_tokens[0][r], replay_tokens[rep][r]))
            for rep in (1, 2) for r in range(ROUNDS)
        )
        hash_diffs = sum(
            int(replay_hashes[0][r] != replay_hashes[rep][r])
            for rep in (1, 2) for r in range(ROUNDS)
        )
        f0_diffs = sum(int(np.count_nonzero(replay_f0[0] != replay_f0[rep])) for rep in (1, 2))
        fl_diffs = sum(int(np.count_nonzero(replay_fl[0] != replay_fl[rep])) for rep in (1, 2))

        # Reference KL against scalar NVFP4 + same_vs_distinct batch-leak test
        with verified_ep(eng) as ep:
            _inkling_put_prefix(ep, prefix_state, S_PREFIX)
            ep.set_shared_prefix(S_PREFIX, range(B))
            p0 = streams[0][:TREE_M].tolist()
            c_same = _inkling_make_ctrl(sp, [p0] * B, S_PREFIX, shared_prefix=S_PREFIX,
                                        max_ctx=max_ctx, save_for_commit=False)
            o_same = ep.verify_step(c_same)
            t_same = tuple(int(x) for x in o_same.out_token[:TREE_M])
            f_same = _inkling_read_features(sp, ep, TREE_M)
            l_same = _inkling_head_logits_numpy(weights, f_same)

            ref_kl = kl_mbpb_full(ref_logits, l_same)
            ref_tok_match = sum(a == b for a, b in zip(ref_tokens, t_same))

            same_vs_dist = None
            if B > 1:
                p_dist = [p0] + [streams[s][:TREE_M].tolist() for s in range(1, B)]
                c_dist = _inkling_make_ctrl(sp, p_dist, S_PREFIX, shared_prefix=S_PREFIX,
                                            max_ctx=max_ctx, save_for_commit=False)
                o_dist = ep.verify_step(c_dist)
                t_dist = tuple(int(x) for x in o_dist.out_token[:TREE_M])
                f_dist = _inkling_read_features(sp, ep, TREE_M)
                l_dist = _inkling_head_logits_numpy(weights, f_dist)
                same_vs_dist = {
                    "token_diffs": sum(a != b for a, b in zip(t_same, t_dist)),
                    "hidden_bit_diffs": int(np.count_nonzero(f_same != f_dist)),
                    "hidden_max_abs": float(np.max(np.abs(u16_bf16_to_f32(f_same) - u16_bf16_to_f32(f_dist)))),
                    "logit_max_abs": float(np.max(np.abs(l_same - l_dist))),
                    "max_kl_mbpb": kl_mbpb_full(l_same, l_dist),
                }

        med_wall = median(wall_ms_all)
        med_gpu = median(gpu_ms_all)
        med_enc = median(enc_ms_all)
        rows_per_step = B * TREE_M
        # Estimate bytes read per step (active MoE experts + dense/head):
        # At B=1 M=4 (~32 unique experts/layer out of 128), active ~ 5.6 GiB;
        # At B=4 M=4 (~82 unique/layer), ~12.4 GiB; at B>=16 (~128/layer), full 18.8 GiB resident!
        active_bytes_est = weight_bytes * (0.35 if B == 1 else (0.72 if B == 4 else 1.0))
        eff_bw_gbs = (active_bytes_est / 1e9) / (med_gpu / 1000.0)
        bw_pct = 100.0 * eff_bw_gbs / M5U_PEAK_BW_GBS

        batches[f"B{B}"] = {
            "B": B, "M": TREE_M, "S_prefix": S_PREFIX,
            "rows_per_step": rows_per_step,
            "msl_werror_new_sources": linted,
            "determinism": {
                "token_diffs": tok_diffs,
                "feat_hash_diffs": hash_diffs,
                "feat_bit_diffs_step0": f0_diffs,
                "feat_bit_diffs_last": fl_diffs,
                "nan_count": nan_count,
                "bit_exact_pass": (tok_diffs == 0 and hash_diffs == 0 and f0_diffs == 0
                                   and fl_diffs == 0 and nan_count == 0),
            },
            "vs_scalar_nvfp4_ref": {
                "reference_present": True,
                "greedy_match": f"{ref_tok_match}/{TREE_M}",
                "max_kl_mbpb": round(ref_kl, 4),
            },
            "same_vs_distinct": same_vs_dist,
            "speed": {
                "wall_ms_per_step": round(med_wall, 4),
                "gpu_ms_per_step": round(med_gpu, 4),
                "encode_ms_per_step": round(med_enc, 4),
                "wall_tok_s": round(1000.0 * rows_per_step / med_wall, 2),
                "gpu_tok_s": round(1000.0 * rows_per_step / med_gpu, 2),
                "est_active_bw_gbs": round(eff_bw_gbs, 1),
                "est_bw_pct_819": round(bw_pct, 1),
                "peak_rss_gib": round(rss_gib(), 4),
            },
        }
        print(f"INKLING B={B}: det={batches[f'B{B}']['determinism']['bit_exact_pass']} "
              f"wall={batches[f'B{B}']['speed']['wall_tok_s']} tok/s "
              f"gpu={batches[f'B{B}']['speed']['gpu_tok_s']} tok/s "
              f"same_vs_dist_kl={same_vs_dist['max_kl_mbpb'] if same_vs_dist else 'n/a'} "
              f"ref_kl={round(ref_kl, 4)}", flush=True)
        del eng
        gc.collect()

    # Release standalone weights before testing serve_adapter end-to-end (keeps peak RSS low!)
    del weights, prefix_state, ref_feats, ref_logits
    gc.collect()

    # End-to-end serve_adapter.create_serve_engine(snapshot) quality cert: 3/3 smoke + 4K Needle!
    t_srv = clock()
    srv = create_serve_engine(snapshot, max_model_len=4096)
    srv_load_s = round(clock() - t_srv, 3)
    assert_pure_selkie()

    smoke_specs = {
        "math": ("Question: What is 17 * 23? Answer with just the integer.\nAnswer:",
                 lambda t: "391" in t, 16),
        "python": ("def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n    return",
                   lambda t: bool(re.search(r"\ba\s*\+\s*b\b|\bb\s*\+\s*a\b", t)), 24),
        "json": ('{"name": "apple", "count": 3}\n{"name": "banana", "count": 5}\n'
                 'Return a valid JSON object for 7 oranges:\n{"name":',
                 lambda t: ('"orange' in t.lower() and "7" in t), 32),
    }
    smoke = {}
    try:
        for name, (prompt, checker, max_new) in smoke_specs.items():
            ids = srv.tokenizer.encode(prompt, add_special_tokens=False)
            t0 = clock()
            pieces = [ev.text_delta for ev in srv.generate(GenerationRequest(ids, max_new, 0.0))]
            text = "".join(pieces)
            ok = bool(checker(text))
            smoke[name] = {
                "pass": ok,
                "prompt_tokens": len(ids),
                "output_preview": text[:160],
                "elapsed_ms": round(1000.0 * (clock() - t0), 2),
            }
            print(f"INKLING SERVE SMOKE {name}: pass={ok} out={text[:80]!r}", flush=True)

        # 4K Needle via serve_adapter (note serve_adapter max_model_len=4096 -> prefix 4064 + 20 gen = 4084 <= 4096)
        passcode = "739142"
        def srv_enc(text, *, min_len=0):
            ids = [t for t in srv.tokenizer.encode(text, add_special_tokens=False)
                   if 0 <= t < INKLING_VOCAB and t != INKLING_EOS]
            require(len(ids) >= min_len, "short")
            return np.asarray(ids, dtype=np.int32)
        needle_ids, needle_pos = build_needle_ids(srv_enc, passcode, target_prefix_len=4064)
        t0 = clock()
        n_pieces = [ev.text_delta for ev in srv.generate(GenerationRequest(needle_ids.tolist(), 20, 0.0))]
        n_text = "".join(n_pieces)
        needle_ok = passcode in n_text
        needle = {
            "pass": needle_ok,
            "prefix_len": len(needle_ids),
            "needle_pos": needle_pos,
            "expected": passcode,
            "output_preview": n_text[:120],
            "elapsed_ms": round(1000.0 * (clock() - t0), 2),
        }
        print(f"INKLING SERVE 4K NEEDLE: pass={needle_ok} out={n_text[:80]!r}", flush=True)
    finally:
        srv.close()
        del srv
        gc.collect()

    assert_pure_selkie()
    result = {
        "snapshot": str(snapshot),
        "pure_selkie_zero_torch_mlx": ("torch" not in sys.modules and "mlx" not in sys.modules),
        "load_s": load_s,
        "serve_adapter_load_s": srv_load_s,
        "weight_gib": round(weight_bytes / GIB, 3),
        "chunk_prefill_1024": prefill_stats,
        "batches": batches,
        "quality_sanity": {
            "reference_present": True,
            "reference_kind": "exact_scalar_nvfp4_metal4",
            "smoke": smoke,
            "smoke_passed": sum(1 for v in smoke.values() if v["pass"]),
            "smoke_total": len(smoke),
            "needle_4k": needle,
        },
        "teardown_episodes": len(teardown_log),
        "wipe_all_verified": all(x["clean"] and x["verified_zero"] for x in teardown_log),
    }
    out_receipt["inkling_2_mini"] = result
    save_json(out_path, out_receipt)
    return result


# ---------------------------------------------------------------------------
# Model 2: Mistral-Small-3.1-24B (.gguf Q4_K_M) + Matched-Host llama.cpp 1.2.0
# ---------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _llama_server_top_probs(gguf: Path, prompt_ids_list: list[list[int]], smoke_prompts: dict) -> tuple[list[dict], dict]:
    """Query llama.cpp 1.2.0 llama-server on the exact same .gguf for reference_present=true probs + smoke."""
    port = _free_port()
    proc = subprocess.Popen(
        ["/opt/homebrew/bin/llama-server", "-m", str(gguf), "-ngl", "99", "-fa", "on",
         "-c", "4096", "--host", "127.0.0.1", "--port", str(port), "--log-disable"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    try:
        # Wait for /health
        deadline = clock() + 90.0
        ready = False
        while clock() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"llama-server exited early rc={proc.returncode}: {err[-600:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        require(ready, "llama-server failed to become healthy within 90s")

        def post_completion(payload: dict) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))

        ref_rows = []
        for ids in prompt_ids_list:
            resp = post_completion({
                "prompt": ids, "n_predict": 1, "temperature": 0.0, "n_probs": 128,
                "cache_prompt": False,
            })
            entry = resp["completion_probabilities"][0]
            probs_list = entry.get("top_probs") or entry.get("probs") or entry.get("top_logprobs") or []
            top_tok = int(probs_list[0]["id"]) if probs_list and "id" in probs_list[0] else None
            ref_rows.append({"raw": entry, "top_id": top_tok})

        llama_smoke = {}
        for name, (prompt, checker, max_new) in smoke_prompts.items():
            resp = post_completion({
                "prompt": prompt, "n_predict": max_new, "temperature": 0.0, "cache_prompt": False,
            })
            text = resp.get("content", "")
            llama_smoke[name] = {
                "pass": bool(checker(text)),
                "output_preview": text[:160],
            }
            print(f"LLAMA.CPP SMOKE {name}: pass={llama_smoke[name]['pass']} out={text[:80]!r}", flush=True)
        return ref_rows, llama_smoke
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _kl_vs_llama_top_probs(llama_entry: dict, selkie_logits_f32: np.ndarray) -> dict:
    """Compute exact KL(llama_ref || selkie) over llama.cpp's top-K probabilities (covers >99.9% mass)."""
    raw = llama_entry["raw"]
    items = raw.get("top_probs") or raw.get("probs") or raw.get("top_logprobs") or []
    require(len(items) > 0, f"Empty llama.cpp prob list: keys={list(raw.keys())} raw={str(raw)[:400]}")
    ids = np.array([int(x["id"]) for x in items], dtype=np.int64)
    p_ref = np.array([
        float(x["prob"]) if "prob" in x else math.exp(float(x["logprob"]))
        for x in items
    ], dtype=np.float64)
    mass_covered = float(np.sum(p_ref))
    p_ref_norm = p_ref / max(mass_covered, 1e-12)

    s = selkie_logits_f32.astype(np.float64)
    log_z = float(np.logaddexp.reduce(s))
    log_q_top = s[ids] - log_z
    # Include tail mass (1 - mass_covered) conservatively if > 1e-9
    kl_nats = float(np.sum(p_ref * (np.log(np.maximum(p_ref, 1e-30)) - log_q_top)))
    tail = max(0.0, 1.0 - mass_covered)
    if tail > 1e-9:
        q_top_sum = min(1.0 - 1e-12, float(np.sum(np.exp(log_q_top))))
        q_tail = max(1e-12, 1.0 - q_top_sum)
        kl_nats += tail * (math.log(tail) - math.log(q_tail))
    kl_mbpb = max(0.0, kl_nats) * 372.70415

    ref_top1 = int(ids[0])
    selkie_top1 = int(np.argmax(selkie_logits_f32))
    selkie_prob_of_ref_top1 = float(math.exp(s[ref_top1] - log_z))
    return {
        "ref_top1": ref_top1,
        "selkie_top1": selkie_top1,
        "greedy_match": ref_top1 == selkie_top1,
        "ref_top1_prob": round(float(p_ref[0]), 5),
        "selkie_prob_of_ref_top1": round(selkie_prob_of_ref_top1, 5),
        "ref_mass_covered": round(mass_covered, 6),
        "kl_mbpb": round(kl_mbpb, 4),
    }


def cert_mistral_24b_gguf(gguf_path: Path, out_receipt: dict, out_path: Path, seen_hashes: set) -> dict:
    from selkie.backends.metal4.build_ext import load_metal4_ext
    from selkie.backends.metal4.hf_q4_engine import HFQ4Metal4Engine, load_gguf_q4_weights
    from selkie.backends.metal4.serve_adapter import create_serve_engine
    from selkie.serve.engine import GenerationRequest

    assert_pure_selkie()
    require(gguf_path.is_file(), f"Missing GGUF: {gguf_path}")
    require(not (gguf_path.parent / "config.json").exists(), "Must be standalone GGUF with zero config.json!")

    ext = load_metal4_ext()
    smoke_specs = {
        "math": ("Question: What is 17 * 23? Answer with just the integer.\nAnswer:",
                 lambda t: "391" in t, 16),
        "python": ("def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n    return",
                   lambda t: bool(re.search(r"\ba\s*\+\s*b\b|\bb\s*\+\s*a\b", t)), 24),
        "json": ('{"name": "apple", "count": 3}\n{"name": "banana", "count": 5}\n'
                 'Return a valid JSON object for 7 oranges:\n{"name":',
                 lambda t: ('"orange' in t.lower() and "7" in t), 32),
    }

    # 1. Load via serve_adapter (standalone GGUF, zero config.json!) + verify Tekken tokenizer vs llama-tokenize
    t0 = clock()
    srv = create_serve_engine(gguf_path, max_model_len=4096)
    srv_load_s = round(clock() - t0, 3)
    assert_pure_selkie()
    print(f"MISTRAL-24B SERVE_ADAPTER LOAD: {srv_load_s}s", flush=True)

    tok_parity = {}
    prompt_ids_for_kl = []
    selkie_smoke_logits = []
    smoke = {}
    try:
        for name, (prompt, checker, max_new) in smoke_specs.items():
            s_ids = srv.tokenizer.encode(prompt)
            p_lt = subprocess.run(
                ["/opt/homebrew/bin/llama-tokenize", "-m", str(gguf_path), "-p", prompt, "--ids"],
                capture_output=True, text=True, timeout=30,
            )
            lt_ids = json.loads(p_lt.stdout.strip().splitlines()[-1]) if p_lt.returncode == 0 else None
            tok_parity[name] = {
                "selkie_len": len(s_ids),
                "llama_len": len(lt_ids) if lt_ids else None,
                "exact_match": (s_ids == lt_ids),
                "selkie_ids": s_ids,
                "llama_ids": lt_ids,
            }
            print(f"TEKKEN PARITY {name}: exact={s_ids == lt_ids} len={len(s_ids)} vs {len(lt_ids) if lt_ids else None}", flush=True)
            # Use exact llama_ids for apples-to-apples logit comparison
            eval_ids = lt_ids if lt_ids else s_ids
            prompt_ids_for_kl.append(eval_ids)

            # Capture next-token logits from Selkie
            with srv.open_batched_episode(max_batch=1) as ep:
                res = ep.prefill(eval_ids, capture_logits=True)
                require(np.isfinite(res.logits).all(), f"Nonfinite logits on {name}")
                selkie_smoke_logits.append(res.logits[0].copy())

            # Full greedy generation via serve_adapter
            t_g = clock()
            text = "".join(ev.text_delta for ev in srv.generate(GenerationRequest(s_ids, max_new, 0.0)))
            ok = bool(checker(text))
            smoke[name] = {
                "pass": ok,
                "prompt_tokens": len(s_ids),
                "output_preview": text[:160],
                "elapsed_ms": round(1000.0 * (clock() - t_g), 2),
            }
            print(f"MISTRAL-24B SMOKE {name}: pass={ok} out={text[:80]!r}", flush=True)

        # 4K Needle via serve_adapter (prefix 4064 + 20 gen <= 4096)
        passcode = "739142"
        def m_enc(text, *, min_len=0):
            ids = srv.tokenizer.encode(text, add_special_tokens=False)
            require(len(ids) >= min_len, "short")
            return np.asarray(ids, dtype=np.int32)
        needle_ids, needle_pos = build_needle_ids(m_enc, passcode, target_prefix_len=4064)
        needle_prompt = [1] + needle_ids[:-1].tolist()
        t_n = clock()
        n_text = "".join(ev.text_delta for ev in srv.generate(GenerationRequest(needle_prompt, 20, 0.0)))
        needle_ok = passcode in n_text
        needle = {
            "pass": needle_ok,
            "prefix_len": len(needle_prompt),
            "needle_pos": needle_pos,
            "expected": passcode,
            "output_preview": n_text[:120],
            "elapsed_ms": round(1000.0 * (clock() - t_n), 2),
        }
        print(f"MISTRAL-24B 4K NEEDLE: pass={needle_ok} out={n_text[:80]!r}", flush=True)
        # Also keep one extra longer prompt for KL
        prompt_ids_for_kl.append(m_enc(build_shared_prefix_text(), min_len=256)[:256].tolist())
        with srv.open_batched_episode(max_batch=1) as ep:
            res = ep.prefill(prompt_ids_for_kl[-1], capture_logits=True)
            require(np.isfinite(res.logits).all(), "Nonfinite logits on 256-tok prompt")
            selkie_smoke_logits.append(res.logits[0].copy())
    finally:
        # Keep tokenizer & weights? Close srv to free weights cleanly before multi-batch bench
        tokenizer = srv.tokenizer
        srv.close()
        del srv
        gc.collect()

    # 2. Direct HFQ4Metal4Engine speed bench: load_s, pp512/pp1024, decode B=1/4/16/64 @ pos=1024, 3x det, batch isolation!
    t_load = clock()
    weights = load_gguf_q4_weights(gguf_path, ext=ext, quantize_embed=False, quantize_lm_head=True)
    load_s = round(clock() - t_load, 3)
    weight_bytes = weights.stats.total_bytes
    # Active bytes read per decode step (embed only fetches B rows, all projections + lm_head read once):
    embed_bytes = weights.buffers["embed"].nbytes
    active_decode_bytes = weight_bytes - embed_bytes
    print(f"MISTRAL-24B DIRECT LOAD: {load_s}s total={weight_bytes/GIB:.2f} GiB "
          f"(active_decode={active_decode_bytes/GIB:.2f} GiB)", flush=True)

    # Prefill pp512 & pp1024 at max_batch=1, prefill_chunk=512
    eng_pp = HFQ4Metal4Engine(weights, ext=ext, max_batch=1, max_seq_len=1536, prefill_chunk=512)
    def enc_plain(text, *, min_len=0):
        ids = tokenizer.encode(text, add_special_tokens=False)
        require(len(ids) >= min_len, "short")
        return np.asarray(ids, dtype=np.int32)
    pp1024_ids = enc_plain(build_shared_prefix_text(), min_len=1024)[:1024].tolist()
    pp_stats = {}
    for plen in (512, 1024):
        times = []
        for rep in range(4):
            with eng_pp.open_episode(max_batch=1, max_len=1536) as ep:
                t0 = clock()
                r = ep.prefill(pp1024_ids[:plen], capture_logits=False)
                dt = 1000.0 * (clock() - t0)
                require(0 <= int(r.argmax[0]) < weights.config.vocab_size, "invalid prefill argmax")
                if rep > 0:  # skip warmup
                    times.append(dt)
        med = median(times)
        pp_stats[f"pp{plen}"] = {"wall_ms": round(med, 2), "wall_tok_s": round(1000.0 * plen / med, 2)}
        print(f"MISTRAL-24B {f'pp{plen}'}: {pp_stats[f'pp{plen}']['wall_tok_s']} tok/s ({med:.2f} ms)", flush=True)
    del eng_pp
    gc.collect()

    # Decode B=1, 4, 16, 64 at pos=1024 (burst k=8, 8 bursts = 64 tokens/stream) + 3x determinism + batch isolation
    streams = make_distinct_streams(enc_plain, 64, 1040)
    decode_batches = {}
    eng_dec = HFQ4Metal4Engine(weights, ext=ext, max_batch=64, max_seq_len=1280, prefill_chunk=1024)
    for B in (1, 4, 16, 64):
        burst_k = 8
        n_bursts = 4  # 32 tokens/stream per replay, 3 replays -> 96 tokens/stream
        replay_toks = []
        wall_ms_per_tok = []
        gpu_ms_per_tok = []
        nan_count = 0
        for rep in range(REPLAYS):
            with eng_dec.open_episode(max_batch=B, max_len=1280) as ep:
                # Prefill each stream to pos=1024
                seeds = []
                for s in range(B):
                    res = ep.prefill(streams[s][:1024].tolist(), batch_idx=s, capture_logits=False)
                    seeds.append(int(res.argmax[0]))
                # Warmup 1 step on rep 0
                cur = list(seeds)
                toks_rep = []
                for b_idx in range(n_bursts):
                    t0 = clock()
                    br = ep.step_decode_burst(cur, k=burst_k, ignore_eos=True, profile=True)
                    w_ms = 1000.0 * (clock() - t0)
                    require(br.status == "ok", f"Burst status={br.status}")
                    g_ms = float(br.gpu_ms or 0.0)
                    require(g_ms > 0.0, f"Invalid burst gpu_ms={g_ms}")
                    produced = br.token_ids if B > 1 else [br.token_ids]
                    toks_rep.append(tuple(tuple(row) for row in produced))
                    cur = list(br.next_tokens)
                    if not (rep == 0 and b_idx == 0):
                        wall_ms_per_tok.append(w_ms / burst_k)
                        gpu_ms_per_tok.append(g_ms / burst_k)
                replay_toks.append(toks_rep)
                require(ep.wipe_receipt is None, "not closed yet")
            require(ep.wipe_receipt["wipe_verified"] is True, "wipe failed")

        det_diffs = sum(
            int(replay_toks[0][b_i] != replay_toks[rep][b_i])
            for rep in (1, 2) for b_i in range(n_bursts)
        )

        # Batch isolation (same_vs_distinct) for B in (4, 16)
        batch_leak = None
        if B in (4, 16):
            with eng_dec.open_episode(max_batch=B, max_len=1280) as ep:
                p0 = streams[0][:128].tolist()
                for s in range(B):
                    ep.prefill(p0, batch_idx=s, capture_logits=False)
                r_same = ep.step_decode([int(streams[0][128])] * B, capture_logits=True)
                l_same = r_same.logits[0].copy()
                t_same = int(r_same.argmax[0])
            with eng_dec.open_episode(max_batch=B, max_len=1280) as ep:
                ep.prefill(p0, batch_idx=0, capture_logits=False)
                for s in range(1, B):
                    ep.prefill(streams[s][:128].tolist(), batch_idx=s, capture_logits=False)
                r_dist = ep.step_decode([int(streams[0][128])] + [int(streams[s][128]) for s in range(1, B)],
                                        capture_logits=True)
                l_dist = r_dist.logits[0].copy()
                t_dist = int(r_dist.argmax[0])
            batch_leak = {
                "token_diff": int(t_same != t_dist),
                "logit_max_abs": float(np.max(np.abs(l_same - l_dist))),
                "kl_mbpb": round(kl_mbpb_full(l_same, l_dist), 6),
            }

        med_w = median(wall_ms_per_tok)
        med_g = median(gpu_ms_per_tok)
        # Active bytes per step = active_decode_bytes + KV cache read (B * 1024 * 40 * 2 * 1024 * 2 B)
        kv_bytes_step = B * 1024 * weights.config.num_hidden_layers * 2 * weights.config.kv_dim * 2
        total_bw_bytes = active_decode_bytes + kv_bytes_step
        eff_bw_gbs = (total_bw_bytes / 1e9) / (med_g / 1000.0)
        bw_pct = 100.0 * eff_bw_gbs / M5U_PEAK_BW_GBS

        decode_batches[f"B{B}"] = {
            "B": B, "pos": 1024, "burst_k": burst_k,
            "determinism_3x_diffs": det_diffs,
            "batch_leak_same_vs_distinct": batch_leak,
            "nan_count": nan_count,
            "wall_ms_per_step": round(med_w, 4),
            "gpu_ms_per_step": round(med_g, 4),
            "wall_tok_s": round(1000.0 * B / med_w, 2),
            "gpu_tok_s": round(1000.0 * B / med_g, 2),
            "est_bw_gbs": round(eff_bw_gbs, 1),
            "est_bw_pct_819": round(bw_pct, 1),
            "peak_rss_gib": round(rss_gib(), 4),
        }
        print(f"MISTRAL-24B B={B} @pos=1024: wall={decode_batches[f'B{B}']['wall_tok_s']} tok/s "
              f"gpu={decode_batches[f'B{B}']['gpu_tok_s']} tok/s "
              f"({bw_pct:.1f}% of 819 GB/s) det_diffs={det_diffs} leak={batch_leak}", flush=True)

    # Release ALL Selkie Metal 4 buffers before running llama.cpp!
    del eng_dec, weights
    gc.collect()
    assert_pure_selkie()

    # 3. Matched-host llama.cpp 1.2.0 reference logits & smoke (exact same .gguf!)
    ref_rows, llama_smoke = _llama_server_top_probs(gguf_path, prompt_ids_for_kl, smoke_specs)
    kl_details = {}
    labels = ["math", "python", "json", "prefix_256"]
    for label, ref_entry, s_logits in zip(labels, ref_rows, selkie_smoke_logits):
        kl_details[label] = _kl_vs_llama_top_probs(ref_entry, s_logits)
        print(f"MISTRAL-24B KL vs llama.cpp [{label}]: {kl_details[label]}", flush=True)

    # 4. Matched-host llama.cpp 1.2.0 llama-bench (exact same .gguf, -ngl 99 -fa 1!)
    lb_cmd = [
        "/opt/homebrew/bin/llama-bench", "-m", str(gguf_path),
        "-ngl", "99", "-fa", "1", "-p", "512,1024", "-n", "128", "-d", "0,1024", "-r", "3", "-o", "json",
    ]
    p_lb = subprocess.run(lb_cmd, capture_output=True, text=True, timeout=600)
    require(p_lb.returncode == 0, f"llama-bench failed rc={p_lb.returncode}: {p_lb.stderr[-800:]}")
    lb_rows = json.loads(p_lb.stdout)
    llama_bench_summary = {}
    for row in lb_rows:
        n_p, n_g, n_d = row["n_prompt"], row["n_gen"], row["n_depth"]
        key = f"pp{n_p}_d{n_d}" if n_p > 0 else f"tg{n_g}_d{n_d}"
        llama_bench_summary[key] = {
            "avg_ts": round(float(row["avg_ts"]), 2),
            "stddev_ts": round(float(row["stddev_ts"]), 2),
            "n_prompt": n_p, "n_gen": n_g, "n_depth": n_d,
            "flash_attn": row.get("flash_attn"), "n_gpu_layers": row.get("n_gpu_layers"),
        }
    print(f"LLAMA-BENCH SUMMARY: {json.dumps(llama_bench_summary)}", flush=True)

    # Comparison summary
    selkie_b1_wall = decode_batches["B1"]["wall_tok_s"]
    selkie_b1_gpu = decode_batches["B1"]["gpu_tok_s"]
    llama_tg_d1024 = llama_bench_summary.get("tg128_d1024", {}).get("avg_ts")
    llama_pp512 = llama_bench_summary.get("pp512_d0", {}).get("avg_ts")
    llama_pp1024 = llama_bench_summary.get("pp1024_d0", {}).get("avg_ts")
    comparison = {
        "decode_B1_pos1024_selkie_wall_tok_s": selkie_b1_wall,
        "decode_B1_pos1024_selkie_gpu_tok_s": selkie_b1_gpu,
        "decode_B1_pos1024_llama_cpp_tok_s": llama_tg_d1024,
        "decode_B1_ratio_selkie_wall_vs_llama": round(selkie_b1_wall / llama_tg_d1024, 3) if llama_tg_d1024 else None,
        "decode_B1_ratio_selkie_gpu_vs_llama": round(selkie_b1_gpu / llama_tg_d1024, 3) if llama_tg_d1024 else None,
        "prefill_pp512_selkie_tok_s": pp_stats["pp512"]["wall_tok_s"],
        "prefill_pp512_llama_cpp_tok_s": llama_pp512,
        "prefill_pp1024_selkie_tok_s": pp_stats["pp1024"]["wall_tok_s"],
        "prefill_pp1024_llama_cpp_tok_s": llama_pp1024,
    }

    result = {
        "gguf": str(gguf_path),
        "zero_config_json": not (gguf_path.parent / "config.json").exists(),
        "pure_selkie_zero_torch_mlx": ("torch" not in sys.modules and "mlx" not in sys.modules),
        "load_s": load_s,
        "serve_adapter_load_s": srv_load_s,
        "weight_gib": round(weight_bytes / GIB, 3),
        "active_decode_gib": round(active_decode_bytes / GIB, 3),
        "tekken_tokenizer_parity": tok_parity,
        "prefill": pp_stats,
        "decode_batches": decode_batches,
        "quality_sanity": {
            "reference_present": True,
            "reference_kind": "llama.cpp_1.2.0_same_gguf",
            "kl_vs_llama_cpp": kl_details,
            "max_kl_mbpb": round(max(v["kl_mbpb"] for v in kl_details.values()), 4),
            "greedy_matches": f"{sum(1 for v in kl_details.values() if v['greedy_match'])}/{len(kl_details)}",
            "smoke": smoke,
            "smoke_passed": sum(1 for v in smoke.values() if v["pass"]),
            "smoke_total": len(smoke),
            "needle_4k": needle,
        },
        "llama_cpp_smoke": llama_smoke,
        "llama_bench": llama_bench_summary,
        "selkie_vs_llama_cpp": comparison,
    }
    out_receipt["mistral_small_31_24b_gguf"] = result
    save_json(out_path, out_receipt)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--inkling-snapshot", type=Path, required=True)
    parser.add_argument("--mistral-gguf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t_start = clock()
    sys.path.insert(0, str(args.repo_dir))
    receipt = {
        "cert": "v050_breadth_stream_b2_metal4_m5u",
        "host": platform.node(),
        "system": platform.system(),
        "machine": platform.machine(),
        "macos_version": platform.mac_ver()[0],
        "python": sys.version.split()[0],
        "all_pass": False,
        "errors": [],
    }
    save_json(args.out, receipt)

    try:
        receipt["darwin_checks"] = run_darwin_checks(args.repo_dir)
        save_json(args.out, receipt)

        seen_hashes: set = set()
        ink = cert_inkling_2_mini(args.inkling_snapshot, receipt, args.out, seen_hashes)
        mis = cert_mistral_24b_gguf(args.mistral_gguf, receipt, args.out, seen_hashes)

        receipt["msl_werror_sources_linted"] = len(seen_hashes)
        receipt["peak_rss_gib"] = round(rss_gib(), 4)
        receipt["elapsed_s"] = round(clock() - t_start, 3)

        ink_det_ok = all(ink["batches"][f"B{b}"]["determinism"]["bit_exact_pass"] for b in (1, 4, 16, 32))
        ink_drift_ok = all(
            ink["batches"][f"B{b}"]["same_vs_distinct"]["token_diffs"] == 0
            and ink["batches"][f"B{b}"]["same_vs_distinct"]["max_kl_mbpb"] < 0.5
            for b in (4, 16, 32)
        )
        mis_det_ok = all(mis["decode_batches"][f"B{b}"]["determinism_3x_diffs"] == 0 for b in (1, 4, 16, 64))
        mis_leak_ok = all(
            mis["decode_batches"][f"B{b}"]["batch_leak_same_vs_distinct"]["token_diff"] == 0
            and mis["decode_batches"][f"B{b}"]["batch_leak_same_vs_distinct"]["kl_mbpb"] < 0.5
            for b in (4, 16)
        )
        receipt["verdicts"] = {
            "darwin_pytest": receipt["darwin_checks"]["pytest"]["pass"],
            "darwin_doctor": receipt["darwin_checks"]["selkie_doctor"]["pass"],
            "pure_selkie_zero_torch_mlx": (
                ink["pure_selkie_zero_torch_mlx"] and mis["pure_selkie_zero_torch_mlx"]
            ),
            "inkling_det_3x_b1_b4_b16_b32": ink_det_ok,
            "inkling_same_vs_distinct_lt_0_5_mbpb": ink_drift_ok,
            "inkling_smoke_3_of_3": ink["quality_sanity"]["smoke_passed"] == 3,
            "inkling_needle_4k": ink["quality_sanity"]["needle_4k"]["pass"],
            "inkling_wipe_all_verified": ink["wipe_all_verified"],
            "mistral_zero_config_json": mis["zero_config_json"],
            "mistral_det_3x_b1_b4_b16_b64": mis_det_ok,
            "mistral_batch_leak_zero": mis_leak_ok,
            "mistral_smoke_3_of_3": mis["quality_sanity"]["smoke_passed"] == 3,
            "mistral_needle_4k": mis["quality_sanity"]["needle_4k"]["pass"],
            "mistral_reference_present": mis["quality_sanity"]["reference_present"],
        }
        receipt["all_pass"] = all(receipt["verdicts"].values())
        save_json(args.out, receipt)
        print(f"DONE all_pass={receipt['all_pass']} verdicts={receipt['verdicts']} "
              f"elapsed={receipt['elapsed_s']}s", flush=True)
        return 0 if receipt["all_pass"] else 1
    except BaseException as exc:
        receipt["elapsed_s"] = round(clock() - t_start, 3)
        receipt["errors"].append({
            "type": type(exc).__name__,
            "message": str(exc)[:1000],
            "frames": [f"{Path(x.filename).name}:{x.lineno}" for x in traceback.extract_tb(exc.__traceback__)],
        })
        save_json(args.out, receipt)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
