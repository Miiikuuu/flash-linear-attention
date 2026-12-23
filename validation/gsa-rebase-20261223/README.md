# Ascend GSA rebase validation, 23 December 2026

[PR #1986](https://github.com/fla-org/flash-linear-attention/pull/1986) was rebased from 15cde9b4 onto d8affab0f3571037bc85784dcb50948d09f0e89c. The tested commit is e57ff017f17a9f746ec42b7bd889af8f68670376. The GLA parameter list keeps both the new upstream D=7 case and the PR's FP32 D=32 case. The two upstream packed K=7 and V=7 cases are also included. The added and removed lines in the PR are unchanged.

| Device | GSA passed / skipped | GLA passed | Shared state passed | Separate GSA supplement |
| --- | --- | --- | --- | --- |
| A2 910B4 | 71 / 5 | 48 | 8 | 5 passed |
| 950PR 9579 | 71 / 5 | 48 | 8 | 5 passed |

Both ran CANN 9.1.0, torch 2.10.0 (950PR wheel tagged +cpu), torch-npu 2.10.0.post7 and Triton-Ascend 3.6.0. Each also passed 12 host checks and two overlapping selections of 2 P1 and 15 targeted cases. The isolated supplement changes only the test module's Hopper admission check for the five skipped cases. The verifier checks their names against the ordinary suite. Original assertions, tolerances and NaN poisoning are retained. FLA_CI_ENV=0 and IEEE FP32 were used with normal backend dispatch and autotuning.

To audit offline, use a clone containing the tested commit and this directory. Fetch the PR head if needed. Run the following from this directory with Python 3.11 or newer and Git.

```sh
sha256sum -c SHA256SUMS
python3 -B verify.py a2 a5
```

The verifier uses git archive to compare the 895 tracked files under fla, tests and .github/workflows with the manifest and recorded device hashes. The raw tarballs contain JUnit XML, logs, environment metadata, watchdog results and exit codes. The launch scripts use the original lab paths. A2 suppressed Python bytecode writes to save disk space. The 950PR device memory query emitted warning 507899 during initialization and continued.

The earlier [three-platform records](../gsa-review-scope-20261218/README.md) remain separate. This run covers the standalone PR. It does not requalify A3, CUDA, multi-card execution, performance or the extra BF16 random-state stress cases. The broader precision experiment remains outside this PR.
