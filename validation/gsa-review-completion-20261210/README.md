# GSA review completion: A2 and the pinned 950 software stack

This supplements [the first review evidence](https://github.com/Miiikuuu/flash-linear-attention/blob/bb524d14cbc2e6248470e46d57c80380cf875a83/validation/gsa-review-20261210/README.md) for FLA PR #1986. It closes the locally executable A2/current-head and pinned-software-stack validation gaps without changing production source. The PR remains Draft for the upstream precision decision in RFC #1984.

## Frozen source

- PR head: `b6ed1da8b070817bcae3841a46a6513218116465`.
- #1985 prerequisite head: `8354b1f24f78b19d44116d2a1cd8a67398fbf7ae`.
- Clean integration: `5fad5592cfc9034c9b53a285c96cbe6a988daf67`.

All loaded source paths and SHA-256 hashes are recorded. The official assertions, tolerances and `tests/conftest.py` NaN poisoning are unchanged. Test runs use `FLA_CI_ENV=0`, IEEE FP32, enabled Ascend dispatch, no interpreter and no varlen skip override. The five original GSA hardware skips remain intact.

## Real NPU results

| Actual NPU / stack | GSA | GLA | Shared state | Two-PR integration |
| --- | --- | --- | --- | --- |
| A2 / Ascend910B4, legacy stack | 67 passed, 5 original skips | 44 passed | 8 passed | 19 passed |
| 950PR / Ascend950PR_9579, complete pinned stack | 67 passed, 5 original skips | 44 passed | 8 passed | 19 passed |

The 72 GSA cases comprise 57 original passes, five original hardware skips, five stage cases and five additive-gate cases. Integration checks cover 14 common-dv cases and five GSA stage-gradient cases. Overlapping groups are reported separately.

A2 uses an idle existing Ascend910B4 container in a new isolated task directory. Its verified A3 Python dependencies were copied into a separate Python 3.12.13 virtual environment; the original A3 environment and existing A2 projects were preserved. The A2 system toolkit is CANN 9.1.0, build `V100R001C11SPC001B243`, with driver 25.5.2. The legacy stack uses Torch 2.9.0+cpu, torch-npu 2.9.0 and Triton-Ascend 3.2.2. Vendor tooling dependency/platform warnings from the exposed CANN packages are retained in `pip-check.log`; no vendor metadata was edited to hide them. Those optional management/profiling requirements are not represented as a clean whole-toolkit pip check.

The 950 run uses a separate environment with the exact workflow pins: Torch 2.10.0+cpu, torch-npu 2.10.0.post7, torchvision 0.25.0+cpu, upstream Triton 3.6.0 and Triton-Ascend 3.6.0, with CANN 9.1.0. The genuine packages and required Pillow/pyelftools dependencies are installed; `pip check` must succeed before final tests. Imports of torchvision and the actual loaded Torch/torch-npu/Triton paths are verified. Older task dependencies are reused through an isolated dependency path, with the pinned packages taking precedence. The preserved Torch 2.9 environment is not upgraded or overwritten.

Runtime-loaded library paths confirm CANN 9.1 libraries and the intended Torch/torch-npu binaries on both devices. All compiler work/cache/output directories are on disk. Cgroup memory limits, disk checks, NPU/driver reports and commands are included. Compilation uses at most two jobs and one OMP/MKL/OpenBLAS thread.

## Environment setup history

The initial A2 GSA cold-cache run reached the additive-gate group at 94% without a numerical failure, then hit the runner's 3,600-second budget (exit 124). Its raw log, command and exit code are retained under `a2/cold-budget-records/`. After the integration group, the exact same GSA source, assertions, environment and cache are rerun with a 10,800-second budget. The final JUnit matrix refers to the complete retry, not the interrupted cold-cache run. The conditional retry script is included.

Remote access to the upstream PyTorch wheel host/dependency metadata failed. Genuine CPU wheels were downloaded locally and transferred through the existing SSH master; checksums and install logs are retained. An initial 950 bootstrap had missing Pillow/pyelftools and an old upstream Triton distribution visible through the dependency path. It was stopped and preserved under `bootstrap-records/`; final validation starts after the genuine dependencies are installed and pip check succeeds. Bootstrap partial results are not counted as final acceptance.

The known allocator-query fallback and vendor deprecation warnings remain visible. A passing functional matrix is not a vendor certification of the host driver stack.

## GitHub Actions and the RFC boundary

An actual request to dispatch the upstream A5 workflow was rejected with HTTP 403: `Must have admin rights to Repository.` The request and response are retained. No job was started, and no passing GitHub Actions status is claimed.

The local 950 run reproduces the newly required GSA/GLA/shared-state test targets on the complete pinned software stack, with strict `FLA_CI_ENV=0`. It uses the available single NPU rather than the upstream eight-card xdist runner. An upstream maintainer must run the reviewed workflow against the PR revision to obtain that official CI result. The trusted agent-selected workflow also defaults to `FLA_CI_ENV=1`; it cannot substitute for the strict local acceptance run. No review request or RFC reminder was sent.

RFC #1984 remains an upstream design decision concerning the NPU FP32 BF16 intermediate. Numerical test success does not decide that precision policy. The original three-platform evidence and archive seals remain unchanged; this supplement adds actual current-head A2 and pinned-stack results rather than relabeling historical runs.

## Verification

Run `python validation/gsa-review-completion-20261210/verify_evidence.py` from this evidence checkout. It verifies artifact checksums, source hashes against the frozen Git revisions, strict backend flags, expected real-NPU JUnit counts and pinned software versions. Exact runner scripts are included. The parent evidence retains the before/after benchmark data, A3 FP32 timing variation and ABBA repeat; no new performance improvement is claimed here.
