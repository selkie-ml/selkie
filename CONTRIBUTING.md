# Contributing to Selkie

We welcome changes to the graph language, verifier, simulator, hardware
profiles and backend kernels. A small graph that reproduces a verifier
error or a mismatch between a prediction and a measurement is useful too.

## Set up a checkout

Use Python 3.11 or later in a virtual environment. From the repository root,
install the development dependencies and run the checks.

```sh
python3 -m pip install -e '.[dev]'
selkie doctor
pytest -q selkie/tests
```

The CLI also runs as `python3 -m selkie`. Doctor checks source boundaries,
imports and model contracts.

## Start offline

Build a graph and inspect a schedule without downloading weights or
connecting to an accelerator.

```sh
selkie models
selkie sim llama3_8b --target h100_sm90 --m 1 --ctx 2048
```

Keep graph construction, verification and cost estimates testable offline.
For a new lowering, include a small fixture and check the emitted plan.
For a verifier change, show a valid input and a failing case that isolates
the invariant. For numerical changes, state the input shapes, dtypes,
accumulation precision, reference result and error tolerance.

## Test on hardware when available

Selkie includes `metal4` for Apple GPUs, `cuda_cute` for NVIDIA GPUs,
`rocm_hip` for AMD GPUs, `tpu_pallas` for TPUs, `cpu_sme` for Arm SME
and `apple_ane` for Apple Neural Engine planning. Metal, CUDA, and ROCm
use native system libraries; optional Python extras are available through
`selkie-ml[tpu]` (for example `python3 -m pip install -e '.[dev,tpu]'`)
and `selkie-ml[dev]`. Live tests also need a supported device, SDK and
kernel. Keep device-specific imports in the backend.

Report the device, software versions, exact command and workload for live
results. Label simulated estimates and measured timings separately. If you
lack the target hardware, say which checks you ran and which remain untested.

## Open a pull request

- Keep the change focused. Explain the problem, your approach and how
  reviewers can reproduce the result. Include regression tests.
- Call out changes to numerical contracts, verifier guarantees, storage
  lifetimes or execution order. Include before and after data for speedups.
- Submit only material you can share publicly. Exclude private code, data and
  credentials. Review generated or AI-assisted work. Identify any third-party
  material, its source and all known licenses, notices and restrictions.
  Include patent and trademark restrictions. Preserve existing copyright,
  license, and attribution notices. Do not include third-party material you
  cannot license under the CLA without the Maintainer’s prior written approval.
- Use a GitHub-linked commit email. Credit each co-author with a separate
  `Co-authored-by: Name <email>` trailer at the end of the commit message.
  A GitHub-provided no-reply address works if linked to the account.
  Each trailer must identify a real GitHub account. Omit unlinked AI-tool trailers.

## Sign the Contributor License Agreement

Read the [CLA](CLA.md) on the target branch. You keep your copyright and
grant Solomon Matthews and the Maintainer’s successors and assigns rights
that include commercial relicensing. Selkie is published under
[Apache-2.0](LICENSE).
Individuals, employees and contractors sign the same CLA without changes.
Obtain permission for commercial relicensing from any employer or client
with rights in your work.
If an employer, client, or other party holds copyright in your contribution or
patent claims necessarily infringed by it, sign on behalf of and bind that entity
or obtain its authorization to grant both the copyright and patent licenses
under all terms of the CLA.
If your employer, client, or authority changes, make sure future contributions
remain authorized. If the party granting rights changes, sign again in that
capacity before submitting further contributions.

The pull request opener, commit authors and co-authors each sign from their
own GitHub account (the maintainer and allowlisted bots are exempt). To sign
as an individual, post this exact line in a new pull request comment:

```text
I have read the CLA Document and I hereby sign the CLA
```

Only an individual with authority to bind an entity may sign for it. Append a
space and `on behalf of <Entity Legal Name>` on the same line, replacing
`<Entity Legal Name>` with the entity’s full legal name in plain text, without
`@` mentions, quotes, markup, or placeholder text. Accepted CLA signatures and
provenance metadata are recorded publicly on the `cla-signatures` branch. One
signature covers future pull requests in that capacity for the same [CLA](CLA.md)
text; post a new comment containing only `recheck` to refresh the check after
linking an email or signing elsewhere.

Formal CLA notices, third-party material approval requests, and Selkie commercial or alternative licensing inquiries go to [hello@selkie-ml.org](mailto:hello@selkie-ml.org).
