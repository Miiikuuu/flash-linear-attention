# GSA current-main review validation — December 18, 2026

This evidence binds the approved RFC #1984 implementation to PR #1986 head **d96c44805446726d16763b62c6446b0b12f301de**, PR #1985 candidate **5a2455cbb7ee38b940fb97e878fb52eb028d8a97**, and combined tree **9f968733d2cc9005460f215952b18f76f3b60461**. Their frozen main base is **f78cbeb89d98d84ebcb63ef9dce50d12da2e3456**. Source manifests contain actual executed file hashes, not inferred version labels.

[Maintainer decision](https://github.com/fla-org/flash-linear-attention/issues/1984#issuecomment-7828619891): adopt the minimal Ascend BF16-only FP32 inter temporary as a precision improvement. Public APIs/dtypes, the original 0.005 tolerance and NaN poisoning are unchanged. The BF16-storage prototype is not adopted. [Identical-input CUDA/A2 comparison, localization and allocator measurements](https://github.com/Miiikuuu/flash-linear-attention/blob/4c2f543db4922abee85ab91a342c03a60d772f74/validation/rfc-1984-20261216/README.md) remain at their original revision.

## Strict native correctness

Both containers use isolated source and Python environments, CANN 9.1.0, Torch 2.10.0, torch-npu 2.10.0.post7, torchvision 0.25.0 and actual Triton-Ascend 3.6.0. A2 is Ascend910B4 with driver 25.5.2; A5 is Ascend950PR with driver 25.7.rc1.10. Environment records retain imported module paths, distribution versions, loaded CANN libraries, resource limits, complete package freezes and clean isolated-environment `pip check` results. Optional SDK profiler dependency diagnostics and A5 driver memory-query fallback warnings are preserved separately; they are not numerical passes or failures.

The initial A5 environment map filter matched only paths containing `Ascend` or `torch_npu`, omitting its workspace-local SDK libraries. The original record is retained unchanged. `a5/records/loaded-libraries-postrun.json` is an explicitly post-run probe using the same source, Python and SDK setup: it records real loaded libascendcl/runtime/HCCL paths and hashes under that SDK and matches the original CANN version.info byte-for-byte. Its exact method is frozen separately; it is not relabeled as an original pytest-process map.

All qualification uses **FLA_CI_ENV=0**, **TRITON_F32_DEFAULT=ieee**, native backend dispatch and the production autotuner. No interpreter, dispatch bypass, varlen override or weakened assertion is used. Original official test bodies are byte-equal to the previously characterized candidate; the global NaN allocation fixture equals the frozen main version.

| Platform | GSA, D96 | Shared states, D96 | GLA, D96 | Integration, 9f | Shared public callers, 9f |
| --- | --- | --- | --- | --- | --- |
| A2 | 67 passed + 5 original skips | 8 passed | 44 passed | 19 passed | 24 passed |
| A5 | 67 passed + 5 original skips | 8 passed | 44 passed | 19 passed | 24 passed |

The five GSA skips are the unchanged CUDA/Hopper shared-memory guards for large D/M configurations. They are not a new skip added by this change. Earlier separately executed large-configuration results remain at their original sealed revisions, not reclassified as current-head passes.

The 19-case integration includes all 14 common-dv reference cases and five GSA stage cases. The 24 caller cases run the complete selected `test_chunk`/`test_chunk_varlen` functions for Retention and Simple GLA, and `test_chunk` for Linear Attention; they do not represent complete layer/model/CP suites. Exact node IDs, numerical comparison logs, exit codes, JUnit and budget reports are retained.

Canonical records:

- Both platforms' GSA/states, plus A5 GLA: `<platform>/records/`.
- Fresh A2 GLA and both platforms' final integration/callers: `<platform>/workspace-fixed-records/`.
- `source-manifest.json` binds D96; `integration-workspace-fixed-manifest.json` binds 9f; `common-dv-workspace-fixed-manifest.json` binds 5a. The older C5/a06 manifests and passing A5 records retain their original identities.

Commands are frozen in `methods/run_current.sh.txt` and `methods/run_workspace_validation.sh.txt`. The main core command is:

```bash
FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee pytest -v -ra \
  tests/ops/test_gsa.py tests/ops/test_gla.py tests/ops/common/test_chunk_h.py
```

## Common-dv workspace correction and bounded legacy workaround

On the current A2 stack, `gateless-odd-features` (FP32, B2/T65/H2/HV4/K33/V35/BT16) aborts in the old C5/a06 launch. A fresh process reproduces this without competing NPU work. Controlled compiler-option diagnostics retain the exact official reference and autotuner: standard helper defaults pass; `set_workspace_multibuffer=1` alone passes; `multibuffer=False` alone and `enable_auto_bind_sub_block=False` alone abort. The isolated probes use `ASCEND_LAUNCH_BLOCKING=1` and are **diagnostics, not qualification**.

5a composes `ascend_compile_kwargs(...)` for every common-dv specialization, retaining the existing shared workspace resource policy. Previously the no-gate and non-FP32-scalar branches replaced all helper defaults with `{}`. The helper already documents BiShengIR 2.0's four default CV workspace slots overflowing 192KB UB. The FP32-scalar AutoBlockify blacklist remains restricted to its existing condition. There is no new precision policy or broadening of the legacy automatic-binding opt-out.

A fresh counterfactual on the final 5a source retains all standard launch options (including the FP32-scalar blacklist) and removes only `enable_auto_bind_sub_block=False`. On real 950/3.2.2, **all nine scalar-gate cases fail and all five time/no-gate controls pass**, including the FP32 scalar case among the failures. This includes normal and split launches and reproduces the need for the independent guard after the main rebase. `a5/binding-pruning-control/` retains source/package hashes, all unchanged assertions, the exact diagnostic option wrapper and raw JUnit/log/budget records. These failing controls are not counted as qualification passes.

The independent compiler-bug guard remains **950PR + scalar gamma + 3.2.2 <= triton-ascend < 3.2.2.post2**, anchored in [triton-ascend#3692](https://github.com/triton-lang/triton-ascend/issues/3692). Post2 is an observed passing distribution, not an asserted first fixed release. Intermediate builds are conservatively covered; post1 has host policy coverage, not native qualification. The upstream attribution to bundled BiShengIR 1.2.0 versus 2.0.0 and [a930f8209](https://github.com/Ascend/AscendNPU-IR/commit/a930f820919495b57e5a563097044829c262bfe3) does not prove every custom build contains that fix. Earlier shape controls reproduced the defect at K32/K48/K96, so a single shape-tuple restriction is unsupported. Host boundary tests cover 3.2.1, 3.2.2, post1, post2, 3.6.0 and absent distribution metadata; they are policy tests, not simulated hardware qualification.

| A5 actual compiler | Before C5 | After 5a | Legacy binding opt-out |
| --- | --- | --- | --- |
| 3.6.0, current Torch 2.10 stack | 14 passed | 14 passed | inactive |
| 3.2.2, Torch 2.9/vendor torch-npu 2.9.0.post6 | historical C5 14 passed | 14 passed | active |
| 3.2.2.post2 wheel overlay, same legacy runtime | historical C5 14 passed | 14 passed | inactive |

Final 5a records are `a5/workspace-dv-records/{after,legacy,post2}.*`; `before.*` binds C5. The legacy and post2 overlays preserve their actual package identity even though those wheels both expose module version 3.2.0. This is focused common-dv qualification, not a claim to have rerun full GSA on every old stack. Methods are `run_workspace_dv.sh.txt` and `benchmark_workspace_dv.py.txt`.

The separate GLA intra-dqk DynamicCV workaround in #1986 remains 950PR-only, `3.2.2 <= TA <= 3.2.2.post2`, and conditional on the init-enabled compiler option; [triton-ascend#3809](https://github.com/triton-lang/triton-ascend/issues/3809) tracks the affected builds. 3.6.0 retains its default. No unverified fixed release is invented.

## Same-NPU performance

All fresh measurements are synchronized eager wall time on the same A5 and current stack, compilation excluded, original reference comparisons first. ABBA order, five warmups and thirty retained-return samples per round yield sixty samples per side. Raw samples and every regression remain in the JSON records. These measurements establish neither a general speedup nor a performance floor; NCU is inapplicable to Ascend.

Current main f78 fails 13 of the new 52 shared GLA/state regressions (39 pass), including poisoned tails and NaN final state. This pre-fix negative control is retained in `a5/records/baseline-shared.*`; it is **not timed**. The valid timing reference is the old published GSA candidate **b6ed1da8b070817bcae3841a46a6513218116465**, which passes all 52 identical shared tests on the same current stack before ABBA. `baseline-b6-source.json` records actual production hashes and the declared D96 test harness overlay. No speedup over incorrect main is claimed.

Shared-path pooled medians, b6 → D96, milliseconds:

| Workload | Entry | b6 | D96 | Change |
| --- | --- | --- | --- | --- |
| State K8/V8 dense FP16, key gate | forward H | 0.078818 | 0.072408 | −8.13% |
| Same | backward dH | 0.080366 | 0.075834 | −5.64% |
| State K32/V8 packed FP32, value gate | forward H | 0.328027 | 0.314001 | −4.28% |
| Same | backward dH | 0.357010 | 0.341577 | −4.32% |
| GLA FP16 K32/V48 | forward | 0.313665 | 0.314466 | +0.26% |
| Same | forward/backward | 1.059138 | 1.031216 | −2.64% |
| GLA FP32 K48/V32 | forward | 0.317771 | 0.308307 | −2.98% |
| Same | forward/backward | 0.956208 | 1.005316 | **+5.14%** |
| GLA FP16 packed | forward | 0.821812 | 0.770650 | −6.23% |
| Same | forward/backward | 2.515952 | 2.512482 | −0.14% |

Shapes/offsets and reference arguments are frozen in `methods/benchmark_current.py.txt`; all rounds are in `a5/benchmark-records/`. Differences include the upstream changes brought by the main rebase and must not be attributed solely to one PR line. This is a shared-path comparison, not a new GSA BF16-temporary cost comparison.

Common-dv workspace policy, C5 → 5a, same A5/3.6.0; both full fourteen-case gates pass before timing:

| Workload | C5 (ms) | 5a (ms) | Change |
| --- | --- | --- | --- |
| Dense gamma FP16 | 0.067712 | 0.069094 | +2.04% |
| Packed gamma FP16 | 0.071993 | 0.073130 | +1.58% |
| Dense gamma FP32 | 0.067961 | 0.066910 | −1.55% |
| Dense gamma BF16/value-first | 0.067586 | 0.069389 | +2.67% |
| Gateless odd-feature FP32 | 0.068238 | 0.069474 | +1.81% |
| Packed time-gate FP32 | 0.071427 | 0.073054 | +2.28% |
| Dense time-gate FP16 | 0.072298 | 0.074632 | +3.23% |

The affected A2 pre-fix path aborts and is excluded from latency ratios. Small A5 regressions are disclosed; no zero-overhead claim is made. Complete shape/dtype/gate metadata and samples are in `a5/workspace-dv-records/{before,after}-{a,b}.json`.

## Retained failures and monitor provenance

An A2 V1 disk watchdog hit ESRCH while reading a disappearing `/proc` entry and left its GLA child alive. Later groups overlapped it. The original incomplete GLA/caller logs and failed a06 integration remain in `a2/records/`; **they are not acceptance evidence**. Only the completed pre-incident GSA and state groups are retained as valid, and the later fresh canonical records above supply the remaining results.

The task-owned orphan processes were terminated before isolated diagnosis and recovery. V2 handles disappearing processes and always reaps its own process group on monitor error/timeout; the normal-exit and timeout-cleanup checks are retained. V2 reports include the monitor's hash captured at startup and child PID; limits do not alter test assertions. A5 completed original candidate groups use V1; later runs use V2. `watchdog-version-map.json`, both exact monitor sources and all budget reports preserve this distinction. The A2 isolated default abort, controlled-option failures and `watchdog-race-incident.json` remain readable.

## Scope and reproduction

Run the standard-library verifier from an evidence checkout with its Git history:

```bash
python validation/gsa-main-sync-20261218/verify_results.py \
  --repo . --sealed-dir /path/to/original/submission
```

Omit `--sealed-dir` when the earlier ZIPs are unavailable. The verifier checks every payload checksum, source hashes against actual Git snapshots, unmodified official tests/poisoning, native strict flags/current packages, canonical JUnit/exit/budget results, legacy endpoints and benchmark gates/samples. The five earlier archive hashes are preserved in `prior-seals.sha256`; those original three-platform/prototype/RFC archives are not overwritten or relabeled as current-head tests.

The 17 combined host version/compiler-option checks, changed-file lint and header checks passed. Host checks do not substitute for NPU acceptance. Later main d4a5e985 changes are audited separately in `later-main-audit.json`; current claims remain bound to the frozen f78 base.

These are author-recorded single-card A2/A5 runs. Official upstream eight-card Actions dispatch remains unavailable: the access probe returns 403; no successful upstream dispatch is claimed. Historical A3 evidence remains at its original sealed revisions; no refreshed current-head A3, CUDA/H100, full layer/model/CP or production performance qualification is claimed. Development/correctness results and measured performance are distinct from PR review, upstream merge and final task acceptance.
