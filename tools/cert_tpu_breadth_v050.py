"""Stage and certify B1 on colab-tpuv6-1.

python3 tools/cert_tpu_breadth_v050.py --stage-and-run --run-jax-tests
python3 tools/cert_tpu_breadth_v050.py --stage-and-run --output /tmp/b1.json

The tests flag selects a tests-only run. The worker uses the remote Python
environment and its HF Hub access. No credentials are staged. The receipt
contains the exact reference traces as base64-encoded, compressed NumPy arrays.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HOST = "colab-tpuv6-1"
ROOT = Path("/dev/shm/selkie_b1")
DRIVER = "tools/cert_tpu_breadth_v050.py"
TESTS = ("selkie/tests/test_tpu_v6e_pass19.py", "selkie/tests/test_tpu_breadth_v050.py")
MODELS = {
    "deepseek_v2_lite": ("deepseek-ai/DeepSeek-V2-Lite-Chat", "q4_g64", "bf16", None),
    "gemma3_12b_it": ("unsloth/gemma-3-12b-it", "bf16", "bf16", None),
    "gemma3_12b_it_q4": ("unsloth/gemma-3-12b-it", "q4_g64", "e5m2", None),
    "codestral_mamba_7b": ("mistralai/Mamba-Codestral-7B-v0.1", "bf16", "bf16", "bf16"),
}


def _archive(tests=False):
    base = Path(__file__).resolve().parents[1]
    paths = [base / DRIVER]
    for path in (base / "selkie").rglob("*"):
        parts = path.relative_to(base).parts
        if any(part.startswith(".") or part in ("tests", "__pycache__", "torch", "mlx") for part in parts):
            continue
        if parts[1] == "backends" and len(parts) > 3 and parts[2] != "tpu_pallas":
            continue
        if path.suffix == ".py" or (parts[1] == "tables" and path.suffix == ".json"):
            paths.append(path)
    if tests:
        paths.extend(base / name for name in TESTS)
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as tar:
        for path in sorted(paths):
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(base):
                raise ValueError(f"Unsafe archive entry {path}")
            if path.suffix == ".py" and path != base / DRIVER:
                for node in ast.walk(ast.parse(path.read_bytes())):
                    imports = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                               else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                    if any(name.split(".")[0] in ("torch", "mlx") for name in imports):
                        raise ValueError(f"Framework dependency in {path}")
            tar.add(path, arcname=path.relative_to(base), recursive=False)
    return payload.getvalue()


def _vfio_free():
    """A VFIO group allows a single open. Missing devices and access errors fail closed."""
    for _ in range(30):
        try:
            os.close(os.open("/dev/vfio/0", os.O_RDWR))
            return True
        except OSError:
            time.sleep(1)
    return False


def _colab_exec(script, *, timeout=60, capture=False, retries=3):
    code = (
        "import subprocess, sys\n"
        f"r = subprocess.run(['bash', '-c', {script!r}], text=True, capture_output={bool(capture)})\n"
        "if r.stdout:\n"
        "    print(r.stdout, end='')\n"
        "if r.stderr:\n"
        "    print(r.stderr, end='', file=sys.stderr)\n"
        "if r.returncode != 0:\n"
        "    raise SystemExit(r.returncode)\n"
    )
    last = None
    for attempt in range(retries):
        try:
            return subprocess.run(
                ["colab", "exec", "-s", HOST, "--timeout", str(timeout)],
                input=code,
                text=True,
                check=True,
                capture_output=capture,
                timeout=timeout + 20,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last = exc
            if attempt + 1 < retries:
                time.sleep(2)
    raise last


def _stage(args):
    payload = _archive(args.run_jax_tests)
    digest = hashlib.sha256(payload).hexdigest()
    token = secrets.token_hex(12)
    upload = Path(f"/dev/shm/.selkie_b1_upload_{token}")
    archive = upload / "selkie_b1.tgz"
    owner = ROOT / f".owner-{token}"
    pidfile = ROOT / "worker.pid"
    rcfile = ROOT / "worker.rc"
    logfile = ROOT / "worker.log"
    worker = [args.python, "-B", DRIVER, "--remote-worker", "--models", *args.models]
    if args.run_jax_tests:
        worker.append("--run-jax-tests")
    local_dir = Path(tempfile.mkdtemp(prefix="selkie_b1_pack_"))
    local_tgz = local_dir / "selkie_b1.tgz"
    local_receipt = local_dir / "receipt.json"
    local_tgz.write_bytes(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepare = f"set -euo pipefail; umask 077; test ! -e {ROOT}; mkdir -m 700 {upload}"
    spawn_script = f"""set -euo pipefail
umask 077
test ! -L {upload} && test -O {upload}
echo '{digest}  {archive}' | sha256sum --check --status
mkdir -m 700 {ROOT}
touch {owner}
cd {ROOT}
tar --no-same-owner --no-same-permissions -xzf {archive}
rm -rf -- {upload}
cat > {ROOT}/run_detached.sh <<'INNER'
#!/usr/bin/env bash
set -uo pipefail
cd {ROOT}
export PYTHONPATH={ROOT} PYTHONDONTWRITEBYTECODE=1 TPU_LOG_DIR=disabled
{shlex.join(worker)}
rc=$?
echo "$rc" > {rcfile}
exit "$rc"
INNER
chmod 700 {ROOT}/run_detached.sh
nohup bash {ROOT}/run_detached.sh > {logfile} 2>&1 < /dev/null &
echo $! > {pidfile}
echo "SPAWNED_PID=$(cat {pidfile})"
"""
    cleanup_script = f"""set -euo pipefail
if test -f {pidfile}; then
    pid=$(cat {pidfile} || true)
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        sleep 2
        kill -KILL "$pid" 2>/dev/null || true
    fi
fi
if test -f {owner}; then rm -rf -- {ROOT}; fi
rm -rf -- {upload}
test ! -e {ROOT}
echo REMOTE_CLEAN=True
{shlex.quote(args.python)} - <<'PYTHON'
import os, time
for _ in range(30):
    try:
        os.close(os.open('/dev/vfio/0', os.O_RDWR))
        print('VFIO_FINAL=FREE')
        break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit('VFIO_FINAL=BUSY_OR_UNVERIFIED')
PYTHON
"""
    receipt = None
    worker_rc = None
    try:
        _colab_exec(prepare, timeout=45)
        subprocess.run(["colab", "upload", "-s", HOST, str(local_tgz), str(archive)], check=True)
        _colab_exec(spawn_script, timeout=45)
        deadline = time.monotonic() + args.timeout
        seen_lines = 0
        try:
            while True:
                stat_script = f"""set -u
lines=$(wc -l < {logfile} 2>/dev/null || echo 0)
if [[ "$lines" -gt {seen_lines} ]]; then
    sed -n '{seen_lines + 1},'"$lines"'p' {logfile}
fi
echo "__LINES__=$lines"
if test -f {rcfile}; then
    echo "__DONE__=$(cat {rcfile})"
else
    pid=$(cat {pidfile} 2>/dev/null || true)
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        echo "__RUNNING__=$pid"
    else
        echo "__DONE__=137"
    fi
fi
"""
                out = _colab_exec(stat_script, timeout=45, capture=True).stdout
                for line in out.splitlines():
                    if line.startswith("__LINES__="):
                        seen_lines = int(line.split("=", 1)[1])
                    elif line.startswith("__DONE__="):
                        worker_rc = int(line.split("=", 1)[1])
                    elif line.startswith("__RUNNING__="):
                        pass
                    else:
                        print(line, flush=True)
                if worker_rc is not None:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Remote worker timed out after {args.timeout}s")
                time.sleep(15)
        finally:
            try:
                subprocess.run(["colab", "download", "-s", HOST, str(ROOT / "receipt.json"), str(local_receipt)],
                               check=True)
                receipt = json.loads(local_receipt.read_text())
            except Exception as exc:
                print(f"Warning: could not download remote receipt: {exc}", file=sys.stderr)
    finally:
        clean_ok = False
        try:
            for attempt in range(3):
                try:
                    out = _colab_exec(cleanup_script, timeout=90, capture=True).stdout
                    clean_ok = "REMOTE_CLEAN=True" in out and "VFIO_FINAL=FREE" in out
                    if clean_ok:
                        break
                except subprocess.CalledProcessError:
                    if attempt == 2:
                        raise
                    time.sleep(1)
        finally:
            shutil.rmtree(local_dir, ignore_errors=True)
        if not clean_ok:
            raise RuntimeError("Failed to confirm REMOTE_CLEAN=True and VFIO_FINAL=FREE")
    if receipt is None:
        raise RuntimeError(f"Remote certification did not produce receipt.json (rc={worker_rc})")
    receipt.update(REMOTE_CLEAN=True, VFIO_FINAL="FREE", worker_rc=worker_rc)
    tmp_out = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp_out.write_text(json.dumps(receipt, allow_nan=False, indent=2))
    os.replace(tmp_out, args.output)
    print(f"Receipt saved to {args.output}")
    return bool(receipt["passed"]) and worker_rc == 0


def _download(model, directory, record):
    from huggingface_hub import HfApi, hf_hub_download

    repo = MODELS[model][0]
    info = HfApi().model_info(repo)
    sha = info.sha
    if not re.fullmatch(r"[0-9a-f]{40}", sha or ""):
        raise ValueError("Hub did not return a full commit SHA")
    record.update(repo_id=repo, revision=sha)
    files = {file.rfilename for file in info.siblings}

    def fetch(name):
        print(f"Downloading {repo}@{sha} {name}", flush=True)
        return Path(hf_hub_download(repo, name, revision=sha, local_dir=directory))

    sidecars = {"config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
                "tokenizer.model", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
                "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json"}
    if model == "deepseek_v2_lite":
        sidecars.update(("configuration_deepseek.py", "modeling_deepseek.py"))
    for name in sorted(files & sidecars):
        fetch(name)
    index = "model.safetensors.index.json"
    if index in files:
        shards = set(json.loads(fetch(index).read_text())["weight_map"].values())
        if not shards or any(not re.fullmatch(r"model-\d+-of-\d+\.safetensors", s) for s in shards):
            raise ValueError("Unexpected HF model shard index")
    elif model != "codestral_mamba_7b" and "model.safetensors" in files:
        shards = {"model.safetensors"}
    else:
        raise ValueError("Missing indexed HF model shards")
    for shard in sorted(shards):
        fetch(shard)
    record["shards"] = sorted(shards)


def _config():
    from selkie.serve.quality_sanity import QualitySanityConfig

    return QualitySanityConfig(parity_batches=(1, 4), parity_max_new_tokens=16,
                               batch_isolation_batches=(4, 16), needle_lengths=(4096,), max_wall_s=1200.)


def _target(engine):
    from selkie.serve.quality_sanity import EngineTarget

    return EngineTarget(engine, batch_logits_fn=engine.batch_logits, reset_fn=engine.reset)


def _load(directory, quant, kv, state_dtype=None):
    from selkie.serve.hf_loader import load_hf_model

    return load_hf_model(directory, backend="tpu_pallas", quant=quant, kv_dtype=kv,
                         state_dtype=state_dtype, max_model_len=4096, instantiate_engine=True)


def _save_reference(target, work):
    import numpy as np
    from dataclasses import replace
    from selkie.serve.quality_sanity import build_reference_receipt

    # All 4 parity prompts in B=4 are identical to B=1; build once at B=1 and mirror to every configured batch.
    cfg = _config()
    ref_b1 = build_reference_receipt(target, config=replace(cfg, parity_batches=(1,)))
    batches = {}
    arrays = {}
    for prompt, trace in ref_b1["batches"]["1"].items():
        logits = np.asarray(trace["logits"], np.float32)
        if logits.ndim != 2 or not np.isfinite(logits).all():
            raise ValueError("Expected complete finite reference logits")
        for size in cfg.parity_batches:
            s = str(size)
            batches.setdefault(s, {})[prompt] = dict(token_ids=list(trace["token_ids"]), labels=trace.get("labels"))
            arrays[f"{s}/{prompt}"] = logits
    ref = dict(quant=ref_b1["quant"], batches=batches)
    np.savez_compressed(work / "logits.npz", **arrays)
    (work / "reference.json").write_text(json.dumps(ref))


def _transformers_reference(model, work):
    """This function runs only in the isolated CPU subprocess."""
    import torch
    import transformers
    from selkie.serve.engine import BackendChecks
    from selkie.serve.hf_loader import load_checkpoint_tokenizer
    from selkie.serve.quality_sanity import CallableLogitsTarget

    directory = work / "checkpoint"
    tokenizer = load_checkpoint_tokenizer(directory, BackendChecks("tpu_pallas", "HF"))
    cls = {"gemma3_12b_it": "Gemma3ForConditionalGeneration",
           "gemma3_12b_it_q4": "Gemma3ForConditionalGeneration",
           "codestral_mamba_7b": "Mamba2ForCausalLM",
           "deepseek_v2_lite": "DeepseekV2ForCausalLM"}.get(model, "AutoModelForCausalLM")
    loader = getattr(transformers, cls, transformers.AutoModelForCausalLM)
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16, use_safetensors=True)
    try:
        net = loader.from_pretrained(directory, trust_remote_code=False, **kwargs)
    except TypeError:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        try:
            net = loader.from_pretrained(directory, trust_remote_code=False, **kwargs)
        except ValueError:
            if model != "deepseek_v2_lite":
                raise
            net = loader.from_pretrained(directory, trust_remote_code=True, **kwargs)
    except ValueError:
        if model != "deepseek_v2_lite":
            raise
        net = loader.from_pretrained(directory, trust_remote_code=True, **kwargs)
    net.cpu().eval()
    cache = {"prefix": None, "past": None}
    use_kv_cache = model != "codestral_mamba_7b"
    try:
        @torch.inference_mode()
        def forward(ids):
            nonlocal use_kv_cache
            if use_kv_cache:
                try:
                    if cache["prefix"] is not None and len(ids) == len(cache["prefix"]) + 1 and ids[:-1] == cache["prefix"]:
                        inp = torch.tensor([[ids[-1]]], dtype=torch.long)
                        out = net(input_ids=inp, past_key_values=cache["past"], use_cache=True)
                    else:
                        inp = torch.tensor([ids], dtype=torch.long)
                        out = net(input_ids=inp, use_cache=True)
                    cache["prefix"] = list(ids)
                    cache["past"] = out.past_key_values
                    return out.logits[0, -1, :tokenizer.vocab_size].float().numpy().copy()
                except Exception:
                    use_kv_cache = False
                    cache["prefix"] = cache["past"] = None
            inputs = torch.tensor([ids], dtype=torch.long)
            logits = net(input_ids=inputs, use_cache=False).logits
            return logits[0, -1, :tokenizer.vocab_size].float().numpy().copy()

        target = CallableLogitsTarget(forward, vocab_size=tokenizer.vocab_size, tokenizer=tokenizer,
                                      eos_token_ids=tokenizer.eos_token_ids, quant="bf16", max_model_len=4096)
        _save_reference(target, work)
    finally:
        cache.clear()
        del net
        gc.collect()


def _fallback_reference(work):
    engine = _load(work / "checkpoint", "bf16", "bf16")
    try:
        _save_reference(_target(engine), work)
    finally:
        engine.close()


def _certify(model, work):
    import jax
    import numpy as np
    from selkie.serve import quality_sanity as qs
    from selkie.backends.tpu_pallas.probe_driver import _device_arch

    if "torch" in sys.modules or "mlx" in sys.modules:
        raise RuntimeError("Prohibited framework loaded in TPU cert process before engine load")
    device = jax.devices("tpu")[0]
    if _device_arch(device.device_kind) != "v6e":
        raise RuntimeError(f"Expected TPU v6e, found {device.device_kind}")
    _, quant, kv, state_dtype = MODELS[model]
    config = _config()
    reference = json.loads((work / "reference.json").read_text())
    ref_quant_orig = reference.get("quant")
    with np.load(work / "logits.npz", allow_pickle=False) as logits:
        for size, batch in reference["batches"].items():
            for prompt, trace in batch.items():
                trace["logits"] = logits[f"{size}/{prompt}"]
    receipt = dict(device=device.device_kind, jax=jax.__version__, quant=quant, kv_dtype=kv,
                   state_dtype=state_dtype, reference_quant_orig=ref_quant_orig,
                   hbm_bytes_before_load=(device.memory_stats() or {}).get("bytes_in_use"),
                   smoke_samples={}, benchmarks=[])
    engine = _load(work / "checkpoint", quant, kv, state_dtype=state_dtype)
    try:
        target = _target(engine)
        ref_for_qs = dict(reference, quant=engine.info.quant)
        print(f"Running quality_sanity for {model} (quant={quant}, kv={kv}, state={state_dtype})...", flush=True)
        receipt["quality_sanity"] = qs.run_quality_sanity(target, reference=ref_for_qs, config=config)
        print(f"quality_sanity summary for {model}: {qs.format_footer(receipt['quality_sanity'])}", flush=True)
        print(f"quality_sanity gate={receipt['quality_sanity']['release_gate_passed']} checks="
              + json.dumps({k: v.get("passed") for k, v in receipt["quality_sanity"]["checks"].items()}), flush=True)
        instruct = qs._is_instruct(target.tokenizer, config)
        for name, (prompt, _) in qs._SMOKE.items():
            ids = qs._prompt_ids(target.tokenizer, prompt, is_instruct=instruct, base_mode=name)
            reply, = target.run([ids], config.smoke_max_new_tokens, scores=False)
            receipt["smoke_samples"][name] = reply.text
        engine.reset()
        for pos, batches in ((1024, (1, 4, 16, 64)), (4096, (1, 16))):
            for batch in batches:
                print(f"{model} B={batch} S={pos}", flush=True)
                try:
                    row = engine.benchmark_decode(batch_size=batch, pos=pos)
                except Exception as exc:
                    message = str(exc)
                    low = message.lower()
                    oom = ((pos == 4096 and batch > 1 or batch >= 64) and (
                        isinstance(exc, MemoryError) or (
                            any(s in low for s in ("resource_exhausted", "out of memory", "ran out of memory", "hbm"))
                            and "vmem" not in low and "mosaic" not in low
                        )))
                    row = dict(batch_size=batch, pos=pos, error=message[:1000], insufficient_hbm=oom)
                receipt["benchmarks"].append(row)
    finally:
        engine.close()
        del engine
        jax.clear_caches()
        gc.collect()
        receipt["hbm_bytes_after_close"] = (device.memory_stats() or {}).get("bytes_in_use")
    loaded_mods = {name.partition(".")[0] for name in sys.modules}
    receipt["ZERO_IMPORT_TORCH"] = int("torch" in loaded_mods)
    receipt["ZERO_IMPORT_MLX"] = int("mlx" in loaded_mods)
    if receipt["ZERO_IMPORT_TORCH"] or receipt["ZERO_IMPORT_MLX"]:
        raise RuntimeError(f"Prohibited framework imported during TPU cert: {sorted({'torch', 'mlx'} & loaded_mods)}")
    (work / "result.json").write_text(json.dumps(receipt, allow_nan=False))


def _phase(phase, model, work):
    env = dict(os.environ, JAX_PLATFORMS="cpu" if phase == "reference" else "tpu",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.pop("HF_TOKEN", None)
    subprocess.run([sys.executable, "-B", DRIVER, "--phase", phase, "--models", model,
                    "--work", str(work)], check=True, env=env)


def _one_model(model, work, record):
    directory = work / "checkpoint"
    directory.mkdir()
    _download(model, directory, record)
    record.update(reference_source="transformers_cpu", reference_dtype="bf16",
                  independent_reference=True, diagnostic_only=False)
    try:
        _phase("reference", model, work)
    except subprocess.CalledProcessError as exc:
        record.update(reference_source="selkie_bf16_tpu", independent_reference=False,
                      diagnostic_only=True, reference_failure=f"CPU process exit {exc.returncode}")
        _phase("fallback", model, work)
        if not _vfio_free():
            raise RuntimeError("TPU still held after reference phase")
    gc.collect()
    _phase("certify", model, work)
    record.update(json.loads((work / "result.json").read_text()))
    ref = json.loads((work / "reference.json").read_text())
    npz_bytes = (work / "logits.npz").read_bytes()
    ref["logits_npz_sha256"] = hashlib.sha256(npz_bytes).hexdigest()
    ref["logits_npz_bytes"] = len(npz_bytes)
    record["reference"] = ref
    record["reference_present"] = record["quality_sanity"]["checks"]["parity"].get("reference_present", False)
    record["passed"] = (record["independent_reference"] and not record["diagnostic_only"]
                        and record["quality_sanity"]["release_gate_passed"] and record["reference_present"]
                        and record.get("ZERO_IMPORT_TORCH") == 0 and record.get("ZERO_IMPORT_MLX") == 0
                        and all(row.get("nonfinite_count") == 0 or (row["pos"] == 4096 and row["batch_size"] > 1 and row.get("insufficient_hbm"))
                                for row in record["benchmarks"]))


def _worker(args):
    if Path.cwd() != ROOT or ROOT.stat().st_mode & 0o077:
        raise RuntimeError(f"Worker requires a private working directory at {ROOT}")
    receipt = {"host": HOST, "models": {}, "tests": {}}
    os.environ.update(TMPDIR=str(ROOT), XDG_CACHE_HOME=str(ROOT / "cache"), PYTHONDONTWRITEBYTECODE="1")
    if not _vfio_free():
        raise RuntimeError("Cannot verify exclusive access to /dev/vfio/0")
    if args.run_jax_tests:
        for platform in ("cpu", "tpu"):
            env = dict(os.environ, JAX_PLATFORMS=platform)
            # Missing JAX would silently skip the kernel tests.
            subprocess.run([sys.executable, "-c", "import jax, os; "
                            "assert jax.devices()[0].platform == os.environ['JAX_PLATFORMS']"],
                           env=env, check=True)
            proc = subprocess.run([sys.executable, "-m", "pytest", "-q", *TESTS],
                                  env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(proc.stdout, flush=True)
            receipt["tests"][platform] = dict(exit_code=proc.returncode, output=proc.stdout[-4000:])
        receipt["passed"] = all(row["exit_code"] == 0 for row in receipt["tests"].values())
    else:
        for name in args.models:
            record = receipt["models"][name] = {"passed": False}
            work = Path(tempfile.mkdtemp(dir=ROOT, prefix=name+"-"))
            os.environ.update(HF_HOME=str(work / "hf"), HF_HUB_CACHE=str(work / "hf/hub"),
                              HF_XET_CACHE=str(work / "hf/xet"), HF_HUB_DISABLE_XET="1",
                              HF_MODULES_CACHE=str(work / "hf/modules"), TRANSFORMERS_CACHE=str(work / "hf/cache"))
            try:
                _one_model(name, work, record)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                shutil.rmtree(work)
                record["checkpoint_removed"] = not work.exists()
                record["vfio_free"] = _vfio_free()
            if not record["vfio_free"]:
                record["passed"] = False
                break
        receipt["passed"] = all(row["passed"] for row in receipt["models"].values())
    (ROOT / "receipt.json").write_text(json.dumps(receipt, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage-and-run", action="store_true")
    mode.add_argument("--remote-worker", action="store_true")
    mode.add_argument("--phase", choices=("reference", "fallback", "certify"), help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--run-jax-tests", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/tmp/selkie_b1_receipt.json"))
    parser.add_argument("--python", default="python3", help="Python executable on the TPU host")
    parser.add_argument("--timeout", type=int, default=3600, help="Remote colab exec timeout in seconds")
    args = parser.parse_args()
    if args.stage_and_run or (args.run_jax_tests and not args.remote_worker and not args.phase):
        return 0 if _stage(args) else 1
    if args.remote_worker:
        _worker(args)
    elif args.phase == "reference":
        _transformers_reference(args.models[0], args.work)
    elif args.phase == "fallback":
        _fallback_reference(args.work)
    elif args.phase == "certify":
        _certify(args.models[0], args.work)
    else:
        parser.error("choose --stage-and-run, --run-jax-tests or --remote-worker")
    return 0


if __name__ == "__main__":
    sys.exit(main())
