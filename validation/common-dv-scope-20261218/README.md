# Scoped common-DV review follow-up, December18

Source7e8e7d3ad95dac77e550fa3bc0cf155bc524b349, exact main basef78cbeb89d98d84ebcb63ef9dce50d12da2e3456. The legacy950PR scalar-gamma binding opt-out remains restricted to3.2.2 <= Triton-Ascend <3.2.2.post2, anchored in [triton-ascend#3692](https://github.com/triton-lang/triton-ascend/issues/3692). Post2 is a measured passing distribution, not a first-fixed claim; post1 is host-policy coverage only.

The unconditional workspace/multibuffer change from5a is removed. The initial compile-kwargs expression and the Triton DV kernel body are identical to f78; only the scoped binding opt-out is added afterward. The unrelated A2 gateless odd-feature reproduction remains preserved in the earlier immutable evidence and a separate worktree; it is not hidden by a global compiler-default change. The direct matrix has9scalar-gamma regressions and4controls; the removed odd-feature gateless case was one of the previous14matrix members, not an existing main test. No tolerance/reference/NaN-fixture changes.

## Strict native results

All runs use the isolated CANN 9.1.0 SDK, FLA_CI_ENV=0, IEEE, production backend dispatch, no interpreter or varlen override, and the unchanged pytest NaN fixture.

| Stack | Standalone direct / public gamma / host | Final integration / callers / gamma / host |
| --- | --- | --- |
| A2, TA3.6.0, torch2.10.0/torch-npu2.10.0.post7 | 13 / 8 / 8 passed | 18 / 24 / 8 / 10 passed |
| 950PR, TA3.6.0, torch2.10.0/torch-npu2.10.0.post7 | 13 / 8 / 8 passed | 18 / 24 / 8 / 10 passed |
| A3, TA3.2.2, torch2.9.0/torch-npu2.9.0 | 13 / 8 / 8 passed | 18 / 24 / 8 / 10 passed |
| 950PR, TA3.2.2, torch2.9.0/torch-npu2.9.0.post6 | 13 / 8 / 8 passed | separately frozen integration above |
| 950PR, TA3.2.2.post2, same torch2.9 stack | 13 / 8 / 8 passed | separately frozen integration above |

On950PR/3.2.2, removing only enable_auto_bind_sub_block=False produces exactly9scalar-gamma assertion failures and4passing non-gamma controls, watchdog reasonNone/child1. This includes the two launches exceeding the4096-block budget. Both native boundary records bind the entire standalone source tree to7e, and actual compiler module paths are captured. No skipped direct cases.

Final integration994ef88aabac9d26b538bf65b692755bc2cb1698 combines this change with GSA candidate15cde9b4. It is an integration/evidence ref; this does not assert that original PR1986 already publishes that candidate or that its separate performance qualification is complete.

A2 disk-protection interruptions are retained under attempt-base-disk-1. The final successful baseline/ABBA/final-integration continuation uses process-local PYTHONDONTWRITEBYTECODE=1, preserving all computation flags and references and reusing byte-verified source snapshots. Resource stops are not numerical failures and are not counted as passes.

## Exact-base paired latency

Pure f78 production plus declared13-case test overlay versus standalone7e, same NPU and current TA3.6/Torch2.10 stack per platform. Synchronized eager public chunk_bwd_dv; unchanged numerical reference first; ABBA,5warmups and30retained-return samples/round,60pooled samples/side. Input byte hashes match across all four runs. This is public-entry wall time, not device-only latency or model throughput. The guard is inactive on this stack; device kernel body and compile defaults are unchanged. These measurements do not establish a speedup. All rows, including the950PR increases, are retained; their small wall-time increase is not attributed to a measured device-kernel change.

| Workload | A2 base/head (us) | Change | 950PR base/head (us) | Change |
| --- | ---: | ---: | ---: | ---: |
| dense-gamma-fp16 | 441.74 / 408.42 | -7.54% | 71.97 / 74.78 | +3.91% |
| packed-gamma-fp16 | 464.58 / 452.14 | -2.68% | 77.43 / 81.54 | +5.30% |
| dense-gamma-fp32 | 459.32 / 434.46 | -5.41% | 74.19 / 76.33 | +2.89% |
| dense-gamma-bf16-vfirst | 446.79 / 420.84 | -5.81% | 72.39 / 76.36 | +5.49% |
| packed-time-fp32 | 471.57 / 444.82 | -5.67% | 78.30 / 81.31 | +3.85% |
| dense-time-fp16 | 438.84 / 438.40 | -0.10% | 76.17 / 80.12 | +5.19% |
| dense-gateless-fp16 | 440.75 / 414.59 | -5.94% | 71.80 / 74.03 | +3.10% |

The named workloads retain B2 (packed B1), H2/HV4, T64/63/65, K33/48/64 and V35/48/60/64 as specified in methods/benchmark_common_review.py.txt and each row. Actual per-row shapes, dtype, state layout, dense/packed offsets and hashes are retained in JSON. Legacy scalar-gate latency against incorrect base results is not presented as a speedup.

## Reproduce and verify

After fetching this evidence ref and source refs:

```sh
python validation/common-dv-scope-20261218/verify_results.py --repo .
```

The stdlib-only verifier checks every payload seal, complete source file hashes against Git, unchanged kernel/default AST, unmodified references/poisoning, XML counts/exits and resource-watchdog receipts, compiler bounds/guards, and all timing inputs/samples. Optionally pass --sealed-dir pointing to the local submission directory to recheck the six older ZIP seals. Those ZIPs and public15627dbc evidence remain unchanged.

Required upstream reviews/merge and CI remain separate. Earlier controller H100 success was on5a; it is not claimed as fresh7e H100 coverage. No queued H100 ticket has been polled/retried and no reviewer nudge is requested here. The previous common-DV table (6/7rows slower, up to3.23%) remains in15627dbc, not overwritten by this follow-up.

The runtime-context folders retain the preceding same-SDK core environment/library receipts. Their GSA source revision is15c, while standalone DV qualification is independently source-bound to7e in common-dv-review-records/environment.json.

Raw logs, the negative-control XML, command receipts and the source patch are losslessly compressed as .gz. RAW_LOG_SHA256.json records their original byte hashes; decompressing them reproduces the collected bytes exactly.


## Separate pre-existing A2 workspace reproduction

The workspace-probe-records folder is an independent diagnostic on pure f78 production, after all accepted qualification and timing completed. It is not an adopted fix or part of the13-case scalar-gate matrix. The preserved odd-feature gateless case uses FP32,B2,T65,H2/HV4,K33,V35,BT16 and the unchanged0.005 reference, poisoned tail and input-immutability checks. Native options abort (child-6), workspace-only set_workspace_multibuffer=1 passes, and multibuffer=False alone aborts (child-6); all watchdog reasons areNone. ASCEND_LAUNCH_BLOCKING=1 is explicitly diagnostic here. This establishes neither the first affected/fixed compiler release nor an underlying allocator root cause. It justifies tracking the separate A2 failure instead of carrying a global default-option change in#1985. Source/test-overlay hashes and exact methods are retained.
