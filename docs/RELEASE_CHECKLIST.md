# Release Checklist

Use this 8-step runbook to assemble, verify, benchmark, publish, and confirm every Selkie release (`vX.Y.Z`).

## 1. Freeze Candidate & Merge Certified Workstreams

- Cut a clean release branch (for example `release/vX.Y.Z-rc1`) from `origin/main` in a dedicated worktree.
- Merge all certified feature, safety, and backend workstreams in clean dependency order without dropping features or weakening tests.
- Confirm immutable reference tables have zero unapproved edits:
  ```bash
  git diff <base-ref> -- selkie/tables/
  ```
- Confirm `pyproject.toml` package-data globs cover all subpackages and native source/header assets (`.h`, `.hpp`, `.c`, `.cpp`, `.mm`, `.metal`, `.cu`, `.cuh`, `.hip`).

## 2. Host Verification, Diagnostics & Invariant Checks

- Run the full unit test suite across the merged tree:
  ```bash
  python3 -m pytest -q --tb=short
  ```
- Verify host environment diagnostics and CPU numerical checks:
  ```bash
  selkie doctor
  selkie numcheck --backend cpu
  ```
- Confirm zero PyTorch and zero MLX imports across core package import, CLI, and serving modules (`"torch" not in sys.modules` and `"mlx" not in sys.modules`).
- Confirm opt-in self-optimizing compiler tuning remains disabled by default (`--learn` / `--tune` off unless explicitly requested).

## 3. Fast Release Quality-Sanity Gate (`< 10 s` per Model)

Run a quick quality-sanity check on every benchmarked model before refreshing published numbers:

1. **Logit & greedy parity:** 3–5 prompts compared against the reference implementation, reporting KL divergence (mBPB) and verifying `0` `NaN`/`Inf` outputs.
2. **Long-context recall:** 1K and 4K Needle-in-a-Haystack smoke checks with `100%` recall.
3. **Fragile structured tasks:** short arithmetic/math, code snippet, and strict-JSON generation smoke checks.
4. **Output hygiene:** verify valid UTF-8, clean EOS stopping, and absence of degenerate repetition loops.
5. **Batch & prefix isolation:** verify `B=1` vs heterogeneous `B=4/16` parity and `0`-leak shared-prefix isolation canary.

## 4. Matched-Quant Benchmark Refresh (`1k/128`)

Refresh matched-quantization `1k/128` decode benchmarks on available target platforms (for example NVIDIA B300 MIG, NVIDIA L4, Apple M5 Ultra, Google Cloud TPU v6e, AMD MI300X, and Intel Xeon 6 Granite Rapids) across the canonical shortlist:

- `Inkling-2-Mini`
- `Qwen4-35B-A3B`
- `Qwen3-8B` / `Llama-3.1-8B`
- `Gemma-3-12B`
- `gpt-oss-120b`

Record exact versions, quantization settings, context/output lengths, and hardware notes alongside each measurement.

## 5. Refresh Public Docs, Changelog & Site Hygiene

- Update versioned benchmark pages in `site/benchmarks.html` (and any companion chart data).
- Update `docs/HARDWARE_NOTES.md` with newly verified silicon findings in plain public prose.
- Finalize the `[X.Y.Z]` section in `CHANGELOG.md` with the release date.
- Keep `01 · Install` (`uv`/`pip`) first in quickstarts (`README.md` and `site/`).
- Run a public-hygiene audit across `docs/`, `CHANGELOG.md`, `README.md`, and `site/` to verify zero internal codenames, host nicknames, or milestone labels leak into public files.

## 6. Clean Wheel / Sdist Build & Isolated Install Smoke

Build source distribution and wheel artifacts into a temporary `0700` directory and remove it after verification:

```bash
TMPBUILD="$(mktemp -d)" && chmod 700 "$TMPBUILD"
uv build --out-dir "$TMPBUILD"
uv venv "$TMPBUILD/venv"
uv pip install --python "$TMPBUILD/venv/bin/python" "$TMPBUILD"/selkie_ml-*.whl
"$TMPBUILD/venv/bin/selkie" --version
"$TMPBUILD/venv/bin/selkie" doctor
"$TMPBUILD/venv/bin/selkie" numcheck --backend cpu
rm -rf "$TMPBUILD"
```

Inspect the wheel zip listing before cleaning up to confirm all native C/C++/CUDA/Metal/HIP/JIT stencil headers and sources are packaged properly.

## 7. Bump Version, Push `main` & Tag Release

- Bump `__version__` in `selkie/__init__.py` and `version` in `pyproject.toml` to `X.Y.Z`.
- Merge/push the release commit to `main`.
- Create and push the annotated tag `vX.Y.Z` to trigger the automated PyPI publish and GitHub Release `Latest` workflow:
  ```bash
  git tag -a vX.Y.Z -m "Selkie vX.Y.Z"
  git push origin main vX.Y.Z
  ```

## 8. Post-Release Verification & Cleanup

- Confirm the release GitHub Actions workflow completes green.
- Confirm the GitHub Release displays the **`Latest`** badge with accurate release notes.
- Smoke-test a clean published install in a fresh virtual environment:
  ```bash
  uv pip install "selkie-ml==X.Y.Z"
  selkie --version
  selkie doctor
  selkie numcheck --backend cpu
  ```
- Verify zero leaked ephemeral cloud VMs or background compute reservations remain running.
