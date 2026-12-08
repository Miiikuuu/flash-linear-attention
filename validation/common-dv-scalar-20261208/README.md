# Scalar-gated common-dv validation on the current PR head

These author-recorded NPU results compare FLA base `de9f182aaa2cfcb6af854f76d9f831cd662d747a` with PR #1985 head `abed609ed178fa72e5e7c0afd50ccf2e4582e737`. They supplement the immutable [original three-platform evidence](https://github.com/Miiikuuu/flash-linear-attention/releases/tag/gsa-ascend-validation-20261204) and [December 4 compiler-boundary evidence](https://github.com/Miiikuuu/flash-linear-attention/releases/tag/gsa-common-dv-p1-20261204); those records and their source labels have not been replaced.

## Correctness

| Platform / compiler | Base | PR head |
| --- | --- | --- |
| A3 / Ascend910_9382 / Triton-Ascend 3.2.2 | [14 passed](A3/records/base-direct.xml) | [14 passed](A3/records/candidate-direct.xml) |
| 950PR / Ascend950PR_9579 / Triton-Ascend 3.2.2 | [5 passed, 9 scalar-gate failures](950/records/base-direct.xml) | [14 passed](950/records/candidate-direct.xml) |

All four runs use the byte-identical PR regression harness and unchanged `tests/conftest.py`, including autouse NaN poisoning. No assertions or tolerances were changed, no cases skipped, and `FLA_CI_ENV=0`, IEEE FP32, and backend dispatch remain enabled. The isolated base snapshot receives only the new regression test file, never the production fix. The environment manifests identify the actual imported source and file hashes. These are common-dv results, not a new full GSA/model qualification.

## Scalar-gate latency

Synchronized eager calls to the public common-dv entry point, ten retained-return warmups and 100 samples per round, three rounds. The table reports the median of 300 samples per cell in milliseconds. Compilation is excluded. Each workload first executes the unchanged official reference test and retains its poisoned-tail inputs. The full pytest correctness gate retains its NaN-allocation instrumentation; benchmark timing does not add fixture instrumentation overhead.

| Scalar-gate workload | A3 base | A3 PR | 950PR PR |
| --- | --- | --- | --- |
| Dense FP16, B2/T64/H2/HV4/K64/V64/BT32 | 0.18742 | 0.19569 | 0.07563 |
| Packed FP16, T65/H2/HV4/K48/V60/BT64 | 0.20547 | 0.21421 | 0.08199 |
| Dense FP32, B2/T63/H2/HV4/K64/V64/BT64 | 0.19109 | 0.19111 | 0.07441 |
| Dense BF16, B2/T65/H2/HV4/K64/V48/BT64, value-first state | 0.20520 | 0.20545 | 0.07633 |

Packed offsets are `[0,0,1,17,65]`. All twelve A3 base/PR output pairs across the three rounds are [bitwise equal](A3/records/output-parity-all-rounds.json). Both FLA snapshots run against the same compiler/runtime on each NPU. The first round runs the candidate before the base; subsequent rounds use base/candidate and candidate/base order. Full samples and per-round medians are in [summary.json](summary.json) and each platform's `records/round1`, `round2`, and `round3` directories.

The A3 pooled medians include approximately 4.4% and 4.3% increases for the two FP16 workloads. These measurements are retained. Round-to-round variation is substantial: the A3 dense-FP16 candidate medians are 0.19430/0.19331/0.22865 ms, while the base medians are 0.20165/0.18206/0.18665 ms. This is neither a general speedup claim nor proof of zero overhead, and these observations alone do not establish their cause.

The 950PR base fails the complete correctness gate and is deliberately **not timed**. Its nine scalar-gate failures cannot provide a valid before/after performance denominator. The 950PR PR values above are absolute repaired-path latency, not speedups over incorrect output. Whether this remaining inapplicable comparison needs a policy exception remains a maintainer decision.

## Runtime and upstream diagnosis

A3 uses torch 2.9.0+cpu and torch-npu 2.9.0; 950PR uses torch 2.9.0+cpu and vendor torch-npu 2.9.0.post6. Both reuse the existing isolated CANN 9.1.0 task environment and Triton-Ascend 3.2.2. The actual bundled backend reports **BiShengIR 1.2.0, `042c923d02a2`**; see [A3 compiler record](A3/records/compiler-and-clock.txt) and [950 compiler record](950/records/compiler-and-clock.txt).

[The upstream maintainer reproduced the defect on A5](https://github.com/triton-lang/triton-ascend/issues/3692#issuecomment-7517020112) and attributes it to bundled BiShengIR 1.2.0, rather than a Triton-Ascend frontend change. The reply identifies [a930f820919495b57e5a563097044829c262bfe3](https://github.com/Ascend/AscendNPU-IR/commit/a930f820919495b57e5a563097044829c262bfe3), which preserves common Fixpipe tiling axes, as decisive, and [3ab708a50008cb54360825f5ea58c05f942c783e](https://github.com/Ascend/AscendNPU-IR/commit/3ab708a50008cb54360825f5ea58c05f942c783e) as related hardening. It also reports a bundled-backend change from 1.2.0 to 2.0.0 between the tested distributions. This is attributed upstream diagnosis, not an independently rebuilt backend test or proof that every 2.0.0/custom build contains the fix. The empirically bounded `3.2.2 <= triton-ascend < 3.2.2.post2` guard remains unchanged; no first-fixed release is inferred.

A3's wall clock is approximately 8h08m ahead of the local/950 UTC clock. Original JUnit and file timestamps are preserved. Latency uses `time.perf_counter` within each machine, without cross-machine clock subtraction.

## Reproduction and verification

[run_scalar.sh](run_scalar.sh) and [repeat_scalar.sh](repeat_scalar.sh) run the existing task environment. [The exact executed benchmark source](benchmark_scalar_dv.py.txt) captures the official test's public call arguments, runs its unchanged assertions, and refuses timing unless all fourteen common-dv cases passed without skips. The top-level latency JSON/tensors contain the final round; top-level benchmark logs are the original run. Use the canonical `round1`/`round2`/`round3` directories when matching timing logs and samples.

Run `python validation/common-dv-scalar-20261208/verify.py` from a checkout of this evidence branch. It verifies raw checksums, source identity against both Git revisions, strict flags, JUnit outcomes, gate exits and recomputed latency medians. This is an audit of captured results, not an independent execution of the NPU tests. The optional CPU parity audit loads the saved tensors with `torch.load(..., weights_only=True)`.

[The integration check](integration-check.json) combines the current DV and GSA heads without conflicts and confirms the GSA production files remain byte-identical to #1986. #1986 stays Draft for RFC #1984. No new A2, full GSA, CUDA, model or context-parallel run is claimed.
