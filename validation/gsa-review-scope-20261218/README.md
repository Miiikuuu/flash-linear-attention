# GSA review follow-up, December 18

**Scoped review-fix evidence, not completed task acceptance. Normal three-platform gates pass; the separately frozen BF16 random-initial-state stress has numerical failures on both base and candidate. Additional A2 configuration/large and A3 large-case supplements remain unverified in this snapshot.**

Candidate `15cde9b40dcb28b63b0f80427c9b038db9f9607f`, exact main base `f78cbeb89d98d84ebcb63ef9dce50d12da2e3456`. Final integration `994ef88aabac9d26b538bf65b692755bc2cb1698` combines it with narrowed common-DV head `7e8e7d3ad95dac77e550fa3bc0cf155bc524b349` from #1985. The original PR/source history and earlier evidence remain intact.

## Reviewed behavior

The previous Ascend K64 backward cap split a cancelling FP16 attention score into two 32-key partials, stored as +inf/-inf before reduction. The new public regression reproduces nonfinite ds on unchanged D96 production for dense and packed/empty-segment calls. Restoring stock 64-key backward tiles cancels in FP32 before the existing FP16 store, without introducing another precision buffer. The regression compares outputs, states and all supported input gradients at the original 0.005 tolerance.

Forward retains all four Ascend BK/BV32/64 configurations without unsupported warp/stage parameters. The four additional dot-operand copies are removed. Non-NPU configuration lists and numerical branches retain their prior behavior. The approved [RFC1984 decision](https://github.com/fla-org/flash-linear-attention/issues/1984#issuecomment-7828619891) remains the only new precision policy: an Ascend BF16-only FP32 inter temporary, adding B*T*H_work*M*4 transient bytes, with H_work=HQ for expanded query heads. Public dtypes and APIs remain unchanged; the BF16-storage prototype is not adopted.

GLA intra dq/k passes None outside the characterized 950PR DynamicCV range. Only 950PR with 3.2.2 through post2 inclusive requests enable_dynamic_cv_pipeline=False through the existing capability helper, anchored to [triton-ascend#3809](https://github.com/triton-lang/triton-ascend/issues/3809). No workspace/multibuffer defaults leak into this kernel. Post2 is the last characterized affected build; no first-fixed release is inferred. Current 3.6.0 and A3 legacy actual kwargs are None. The separate scalar-gamma binding fix remains in #1985; the independent A2 workspace abort is [triton-ascend#3972](https://github.com/triton-lang/triton-ascend/issues/3972), outside either adopted fix.

CI changes are pure target-list additions relative to f78: two A2 and three A5 lines. Existing schedule/cache conditions and job-wide CI policy remain unchanged, and GLA executes once. Author native validation is strict0.

## Native qualification

All accepted NPU runs use CANN9.1.0, FLA_CI_ENV=0, IEEE FP32, normal backend dispatch/production autotuning and the original pytest NaN allocation fixture. No interpreter, varlen skip or dispatch override. CPU/host checks are reported separately.

| NPU and compiler | Full GSA | Full GLA | Shared states | Final integration / callers / gamma / host |
| --- | --- | --- | --- | --- |
| A2 / TA3.6.0 | 71 pass, 5 original skips | 45 pass | 8 pass | 18 / 24 / 8 / 10 pass |
| 950PR / TA3.6.0 | 71 pass, 5 original skips | 45 pass | 8 pass | 18 / 24 / 8 / 10 pass |
| A3 / TA3.2.2 | 71 pass, 5 original skips | 45 pass | 8 pass | 18 / 24 / 8 / 10 pass |
| A2 / TA3.2.2 | 71 pass, 5 original skips | 45 pass | 8 pass | 18 / 24 / 8 / 10 pass |

Each platform also passes P1 two, targeted15 and host12. Current stacks use Torch2.10/torch-npu2.10.0.post7; A3 uses Torch2.9/torch-npu2.9.0. Runtime library paths, complete source-file hashes, exact commands, XML and watchdog receipts are retained per group. Each accepted group has child0/watchdog reasonNone. The five skips are the original unsupported CI configurations, not newly excluded failures.

The five original Hopper-memory-guarded large cases pass on 950PR/3.2.2 at15c (five pass, zero skips/failures/errors, child0/watchdog reasonNone). This isolated supplement changes only test admission, retaining original bodies/inputs/oracles/tolerances, production autotuning and NaN poisoning. A2 is queued after its configuration diagnostics. A3 migration to a user-provided dedicated NPU was interrupted after1,358,954,496compressed bytes when all SSH control services ended and Chrome became unavailable; its partial SDK was never used to launch a test. Existing normal A3 qualification stays bound to the completed old resource. Their five original skips remain in each ordinary suite. Earlier supplemental evidence remains bound to its older source.

Standalone #1985 has host8/direct13/publicgamma8 passing on all three platforms. The independent same-950PR boundaries additionally pass those 29 cases at 3.2.2 and post2 with Torch2.9/torch-npu2.9.0.post6. Removing only the 3.2.2 binding flag yields nine scalar-gamma assertion failures and four passing controls, including both >4096-block launches. [Previously published full bindings and records](../common-dv-scope-20261218/README.md) remain unchanged.

Full integrated994 legacy950 suites pass on both3.2.2 andpost2 with Torch2.9/NPU2.9post6: GSA71+5originalskips, GLA45, states8, direct13 and publicgamma8 on each. All four forward tile configurations pass eight unchanged references on A2/current3.6, A3/legacy3.2.2 and950PR/current3.6/legacy3.2.2/post2 (160 diagnostics). Additional A2/3.2.2 full core and final integration are complete:124core+5originalskips, P1two/targeted15/host12 and18integration/24callers/8gamma/10host all pass. Their59 exported files were byte-hashed and checked against XML, child exits, watchdogs and source bindings. Configuration/large-case results remain unverified after connection loss. Configuration pins are separate diagnostics after normal production qualification/timing, not substitutes for production autotuning.

## Exact-base paired performance

Six frozen public-entry workloads use B1/T128/H2/K=V=M64 and gate normalizer8, dense or packed offsets [0,64,128], explicit initial/final states. They are operator microbenchmarks, not full-layer/model measurements. Public default scale is used here; the separate layer-parameter stress uses actual projection modules, scale1 and s=1-exp(g), but explicitly enables random FP32 initial states. It is not default fresh training or a full-layer measurement.

On the same950PR/current software stack, pure f78 and candidate each pass all six unchanged reference gates before timing. ABBA, five warmups and thirty synchronized retained-return samples per round, sixty pooled samples per side; all input/upstream-gradient hashes match. Forward and forward+backward medians in microseconds:

| Workload | Forward base / head | Change | Training base / head | Change |
| --- | ---: | ---: | ---: | ---: |
| GSA dense FP16 | 526.67 / 537.38 | +2.03% | 1855.91 / 1874.66 | +1.01% |
| GSA packed FP16 | 1112.02 / 1127.77 | +1.42% | 3545.14 / 3503.73 | -1.17% |
| GSA dense FP32 | 512.51 / 521.43 | +1.74% | 1784.43 / 1769.47 | -0.84% |
| GSA packed FP32 | 1093.40 / 1114.96 | +1.97% | 3493.65 / 3443.25 | -1.44% |
| GLA dense FP32 | 311.43 / 311.59 | +0.05% | 978.64 / 972.43 | -0.63% |
| GLA packed FP32 | 621.32 / 622.84 | +0.25% | 1838.48 / 1830.88 | -0.41% |

There is no overall speedup claim. Forward GSA regresses 1.42–2.03% in this set. These six rows do not measure the BF16 temporary. Earlier B6-to-D96 GLA K48/V32 training regressed5.14%; that different workload/revision remains in the earlier evidence and is not claimed fixed by this table. Full shared-boundary main tests previously failed13/52; those incorrect baseline rows are not presented as valid speed comparisons.

Both current before/after runs use the same UB-manager 64KiB fallback because the isolated SDK lacks the queried op-base Python module. The measurements characterize that environment, not maximum device-tuned performance. Actual library/driver receipts and compiler warnings are preserved.

## Unresolved BF16 state stress

The separately frozen four-case extension uses actual default GatedSlotAttention projection modules on fixed CPU-generated inputs, SiLU q/k/v, logsigmoid(f)/8, s=1-exp(g), scale1, value-first states, B1/T128/H2/K=V=M64 and dense/packed[0,64,128]. It also enables standard-normal FP32 initial states. That last choice is state/cache stress, not the fresh-training default initial_state=None. These failures are retained and do not establish an Ascend-only defect.

Both exact f78 and15c pass the two FP16 cases and fail both BF16 cases at the unchanged0.005 bound. Base dense/packed output relative RMS is0.007530/0.007628 (max abs0.023438). Candidate dense output passes at0.004478, but dq fails at0.006557 (max abs0.0625); candidate packed output fails at0.005246 (max abs0.015625). Both children exit1 with watchdog reasonNone; no OOM/timeout classification. Full XML/log/source and method hashes are preserved.

Separate same-input state diagnostics now retain every output/state/gradient comparison, rather than stopping at the first failure. On the same950PR/current3.6 stack, both exact f78 and15c pass all eight comparisons for dense and packed calls with initial_state=None. Both also pass all ten comparisons for dense and packed calls whose FP32 initial states come from a normal recurrent-reference prefill of64 frozen projected tokens. Target token/upstream-gradient hashes match between revisions; all comparisons retain0.005 and NaN poisoning. These are separate production-parameter operator contracts, not replacements for the frozen failing random-state stress and not a full-layer benchmark. They do not justify rejecting arbitrary states or declaring the pre-existing stress resolved.

No layer-parameter ABBA timing, memory or profiling phase ran because the candidate correctness gate failed. The earlier six FP16/FP32 rows remain separate passing contracts; they do not qualify this BF16 state stress. Further diagnosis must retain the failed input contract and distinguish no-state/coherent-cache calls from arbitrary initial-state stress. The approved RFC covers only the minimal FP32 inter temporary; no broader FP32 state/storage policy is adopted here. #1986 stays Draft.

## Profiling

Four PipeUtilization training traces collect dense FP32 GSA/GLA before/after, with 44 GSA and25 GLA device-kernel rows on each side. Original collection exited0 but initially failed CSV export because msprof was absent from PATH. Existing matching CANN9.1msprof was added to PATH for offline export of copied raw data only; original traces and failed logs remain untouched. Receipt hashes bind every exported CSV. Collection and export are not conflated.

The single traces show extra device work in safe-addressed shared kernels: GLA inter roughly7.77→32.44us, and summed GSA shared-state forward22.23→79.71us/backward10.58→46.27us. The GLA intra kernel retaining compiler defaults is13.44→13.94us. These are single diagnostic traces, not the ABBA latency medians, and cannot establish throughput or a causal explanation for all host wall-time changes. `profile-metrics-summary.json` retains Cube/Vector/scalar ratios and every selected kernel. No whole-HBM or zero-overhead claim.

## Preserved attempts and limits

D96-production P1 negative control has two expected assertion failures, child1/watchdog reasonNone. First candidate44 passes P1 but has a pytest parametrized-default collection error, corrected by15c without another production change. A3's first harness imports a private symbol from the wrong namespace and fails before tests. A2's disk-floor124 interruptions and existing-directory harness failure are retained; none count as native numerical failures or passes. Recovery uses byte-identical source and process-local PYTHONDONTWRITEBYTECODE=1 only. Cache/bytecode evictions were restricted to verified backed-up inactive generated files; binary backups remain local, not in this source evidence.

The additional A2/3.2.2 harness has a metadata redirection typo: a missing newline joins the intended npu-smi command, so the fully source-validated environment JSON goes to npu-before.txt and environment.json stays empty. Both originals and the running script are unchanged. environment-corrected.json is a verbatim copy with identical SHA256, recorded in metadata-recovery.json and checked by the verifier. This corrects the record filename without changing or repeating numerical tests. Actual cgroup limits were32GiB/32cores, not the resource helper's host-level memory/affinity suggestion; compilation uses MAX_JOBS=1 and the original watchdog floor.

Additional RTX4060 checks are optional, not H100/Ascend acceptance. First strict attempt has three passes in the raw log before hitting an isolated3GiB compiler limit; no final JUnit. Second launch also reaches three passes, but official varlen tests force IEEE internally even if the initial runner leaves the precision environment unset. It was stopped to avoid repeating that resource-limited compilation; remaining two cases are unverified. No CUDA full-pass or changed precision policy is claimed.

H100 validation of this revised source and official multi-card A2/A5 workflow execution remain unverified. Earlier controller results qualify earlier heads only. No queued H100 ticket was polled/retried, no reviewer nudge requested. Full layer/model/CP suites and formal task acceptance are separate from these public-operator results. Maintainer large-change sign-off and PR merge remain outstanding.

The earlier identical-input private BF16 explicit-gate stage-gradient experiment remains about0.013 on both A2 and the untouched CUDA baseline. It is a retained numerical limitation, outside the passing regression matrix; this follow-up does not claim to resolve it.

## Verify

After fetching this evidence ref, run:

```sh
python validation/gsa-review-scope-20261218/verify_results.py --repo .
```

The stdlib verifier checks payload seals, complete source hashes against Git, unchanged references/assertions/NaN fixture, pure CI additions, source-bound completed native counts/exits/watchdog receipts, guards/compiler versions, completed tile diagnostics, paired input/sample equality, both expected BF16 numerical failures and profiler CSV hashes. qualification-scope.json explicitly lists pending groups; they are never counted as passes. A successful record-verification run is not a full acceptance claim. Adding --require-acceptance exits nonzero while the declared numerical/coverage/signoff gaps remain. Optional --sealed-dir rechecks the six older immutable ZIPs. Raw logs/XML/source patch are losslessly gzip-compressed; RAW_LOG_SHA256.json records original byte hashes. CSV files retain their original CRLF bytes and are marked binary in this evidence directory to prevent Git line-ending conversion. Failed attempts are retained rather than rewritten. Earlier public15627dbc and local sealed archives are preserved.
