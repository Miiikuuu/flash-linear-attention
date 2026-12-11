# GSA original-precision alternatives and performance experiments

No experimental change in this supplement is promoted to FLA PR #1986. Its accepted candidate remains `b6ed1da8b070817bcae3841a46a6513218116465`, Draft for RFC #1984. The [previous complete A2/A3/950 and pinned-stack evidence](https://github.com/Miiikuuu/flash-linear-attention/blob/25c320a6a239da70f9365c8fdd49906524ad201b/validation/gsa-review-completion-20261210/README.md) remains unchanged. These new experiments establish which characterized alternatives failed or lacked a repeatable overall performance benefit.

## Original BF16 storage

The same three existing BF16 GSA/additive-gate cases run on Ascend910B4 with Torch 2.9.0+cpu, torch-npu 2.9.0, Triton-Ascend distribution 3.2.2 and CANN 9.1.0. All runs use native Ascend dispatch, `FLA_CI_ENV=0`, IEEE FP32 and the unchanged autouse NaN allocation guard. Official tests, distributions, seeds, assertions and tolerances are frozen.

| Snapshot | Change | Result |
| --- | --- | --- |
| `b6ed1da8` | Current BF16-only FP32 intermediate | 3 passed |
| `a2f0d881` | Restore original BF16 intermediate storage | 2 passed, 1 failed |
| `7fe3ec92` | BF16 storage, forward intra subchunk 16 → 64 | 2 passed, 1 failed |
| `11b21c6a` | BF16 storage, forward inter reduction tile 32 → 16 | 2 passed, 1 failed |

Every failed run hits the same existing dense implicit-gate case, B2/T65/H2/HQ2/D32/V48/M32: `dq` maximum absolute difference 0.009277, relative RMS 0.005810 against the official 0.005 bound. The packed BF16 case and additive-gate case pass. Both tiling alternatives preserve storage dtypes and existing casts; neither repairs this discrepancy. The older subchunk-32 failure remains in the prior archive and is not relabeled as a new run.

The failure is reproducible on the required legacy stack after the earlier compiler, masking and lifetime fixes. These experiments do not identify a same-precision replacement for the FP32 temporary. They do not prove that every possible implementation must fail. No tolerance or reference correction is proposed, and the precision RFC remains an upstream decision.

## Native profiling

The exact previously measured FP32 GLA workload uses B2/T65/H2/K48/V32, value-first state, forward plus all input/state gradients. The repository `fla-ascend-performance` collector records PipeUtilization on Ascend910_9382, Torch/torch-npu 2.9.0 and isolated CANN 9.1.0. The reference assertions run before profiling with NaN allocation poisoning enabled.

The first parser returned process exit zero but failed to find `msprof` and produced no kernel CSV. That partial result is retained. Adding the existing isolated toolkit's `tools/profiler/bin` to this analysis process's PATH enabled offline reanalysis of the same raw capture. No global configuration or vendor package was changed. The verifier checks the exported kernel CSV and positive Cube utilization instead of trusting the first exit code. Existing vendor parser warnings remain visible.

The resulting 28 device tasks total 1,381.08 us. Shared state forward/backward accounts for 715.38 us (51.8%), GLA `dv` 405.36 us (29.4%), and intra-dq/k 54.84 us (4.0%). This is one diagnostic capture; it is not an end-to-end timing or a performance floor. It motivated testing state parallelism and allocation costs instead of broadly disabling compiler pipelines.

## Performance experiments

All timings compare the same A3 and software environment. Every workload executes its numerical references before timing, retaining returned tensors and synchronizing the NPU. Each measurement uses 10 warmups and 100 raw samples per round. Failed or incomplete numerical runs are never timed. The full samples and round medians are in the JSON records; pooled medians are descriptive, not independent statistical trials.

1. `3466d90a`: state K tile 32 → 16, retaining the minimum dot tile 16. Four ABBA rounds, five workloads, 200 samples per variant/measurement. Poisoning remains enabled during timing. Packed K32/V8 state forward/backward pooled medians regress 10.7%/12.6%; FP32 GLA backward improves about 2%, with substantial round variation. This global tile change is rejected. These are exploratory reference-checked measurements, not complete candidate qualification.
2. `0c513d8f`: avoid preclearing dense forward/backward states that the kernels overwrite. Four ABBA rounds and five workloads. References run with poisoning; timing runs outside the fixture to measure actual allocation/launch costs. Results are mixed, including a packed state backward regression. This broad allocation candidate is rejected.
3. `ee50febd`: narrow the second candidate to forward outputs, restoring the original backward allocations. Two consecutive ABBA cycles, seven workloads, 400 samples per variant/measurement. Dense/packed GSA are added. References remain poisoned; timing uses the same normal production setup on both sides.

The final forward-only candidate has these pooled forward/backward medians:

| Workload | Baseline ms | Candidate ms | Change |
| --- | --- | --- | --- |
| GLA FP16 K32/V48 | 2.3564 | 2.3863 | +1.27% |
| GLA FP32 K48/V32 | 2.3690 | 2.3520 | -0.72% |
| GSA dense FP16 B2/T1024/H4/D60/V60/M64 | 49.4141 | 48.9361 | -0.97% |
| GSA packed FP16 T65/H2/D32/V48/M32 | 9.0098 | 9.1140 | +1.16% |
| GLA packed FP16 T257/H4/K32/V64 | 7.5340 | 7.4214 | -1.49% |

GSA dense uses checkpoint 2/value-first state. GSA packed uses checkpoint 1/key-first state and offsets `[0,0,1,17,65]`. GLA packed uses offsets `[0,1,63,128,257]`. State diagnostic workloads and all forward-only timings are retained in `benchmark-summary.json`. Timing variation and regressions do not support a repeatable overall win; the narrowed allocation candidate is also not promoted. No speedup or neutrality claim is added to the PR.

## Allocation correctness and stopped qualification

`allocation-store-audit.md` explains the dense write coverage. Three additive zero-length state tests cover optional initial/final-state gradients and both layouts. They pass on original production source and remain frozen for the candidates; the original eight state test bodies and the official NaN fixture remain byte/AST-equivalent. Packed outer zero initialization is preserved.

| Experimental source / platform | Completed strict results |
| --- | --- |
| Original production plus empty-state tests, A2 and A3 | 3 passed each |
| Four-allocation candidate, A3 | State 11 + GLA 44 = 55 passed |
| Four-allocation candidate, A2 | State 11 passed; GSA 67 passed + 5 original skips |
| Forward-only candidate, A3 | State 11 + GLA 44 = 55 passed |
| Forward-only candidate, A2 | State 11 passed; GLA intentionally cancelled, exit 143 |
| Forward-only candidate, 950 legacy stack | State 11 and GLA 44 passed; GSA intentionally cancelled, exit 143 |

After the eight-round performance decision, remaining candidate-only qualification was stopped to avoid spending card time on an unpromoted optimization. Cancellation markers and raw logs are retained; cancelled groups are not counted as passes or numerical failures. The new candidate's 950 pinned-stack run and remaining caller/integration groups were not executed. The accepted PR candidate's earlier complete pinned-stack results remain valid at their original revision.

The narrowed source merges cleanly with #1985 head `8354b1f2` into experimental integration `417a1c81`. No new integration test result is claimed for that discarded tree. The published heads and their earlier clean integration/evidence are unchanged. These experiments also leave the separately disclosed historical private BF16 explicit-gate limitation unchanged.

## Reproduction and integrity

Run `python validation/gsa-investigation-20261211/verify_evidence.py` from this checkout. It checks SHA-256 seals, source overrides against frozen Git baselines, unchanged official assertions/poisoning, actual JUnit failures and cancellations, every raw benchmark median and native CSV output. `SOURCE_MAP.json` includes complete changed source files for the local experimental revisions, so their inspection does not depend on fetching unpublished branches. Exact runners and analysis helpers are under `methods/`.

Original release archive seals are rechecked and unchanged. No experimental code or extra tests from this supplement were added to the implementation PR. #1986 remains Draft, with RFC #1984 unresolved; official Actions authorization and upstream merge remain external steps. No review request or reminder was sent.
