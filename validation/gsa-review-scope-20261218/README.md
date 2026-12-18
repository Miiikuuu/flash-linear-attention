# Ascend GSA validation for PR #1986

**The standalone PR head passed 124 tests on each of A2, A3 and 950PR with Triton-Ascend 3.2.2.** Each ordinary run retained the same five upstream skips. All five cases passed separately on each device. A separate BF16 stress test with random initial states failed on the base and the PR head. [PR #1986](https://github.com/fla-org/flash-linear-attention/pull/1986) remains in draft. [Task #1808](https://github.com/triton-lang/triton-ascend/issues/1808) is awaiting acceptance.

| Source | Revision |
| --- | --- |
| Main used for comparison | `f78cbeb89d98d84ebcb63ef9dce50d12da2e3456` |
| Standalone GSA head | `15cde9b40dcb28b63b0f80427c9b038db9f9607f` |
| Independent [#1985](https://github.com/fla-org/flash-linear-attention/pull/1985) | `7e8e7d3ad95dac77e550fa3bc0cf155bc524b349` |
| Tested integration snapshot | `994ef88aabac9d26b538bf65b692755bc2cb1698` |

A fresh Git merge of the two PR heads gives tree `db3876be8d890565e453cbf40ae5cb320eab81df`. Its `fla/` and `tests/` subtrees match the tested integration exactly. [The sole difference](integration-tree-comparison.json) is an additional 13-line A2 workflow step in the older integration snapshot. The clean merge retains the standalone GSA workflow. Native integration results apply to the identical runtime and test code. They provide no evidence of an official multi-card workflow run.

## Native results

These are single-device author runs with CANN 9.1.0, `FLA_CI_ENV=0`, IEEE FP32, production dispatch and autotuning. The pytest NaN fixture, reference implementations, test bodies and tolerances are unchanged. The verifier compares the decorated GSA and GLA functions against main after removing only the two new GSA and one new GLA parameter rows.

| Device | Triton-Ascend | torch-npu | GSA passed / skipped | GLA passed | Shared states passed | Failures / errors |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [A2](a2/legacy-review-records) | 3.2.2 | 2.9.0 | 71 / 5 | 45 | 8 | 0 / 0 |
| [A3](a3/candidate-records) | 3.2.2 | 2.9.0 | 71 / 5 | 45 | 8 | 0 / 0 |
| [950PR](a5/gsa-head-legacy-records) | 3.2.2 | 2.9.0.post6 | 71 / 5 | 45 | 8 | 0 / 0 |
| [A2](a2/candidate-records) | 3.6.0 | 2.10.0.post7 | 71 / 5 | 45 | 8 | 0 / 0 |
| [950PR](a5/candidate-records) | 3.6.0 | 2.10.0.post7 | 71 / 5 | 45 | 8 | 0 / 0 |

The 3.2.2 runs use PyTorch 2.9.0. The 3.6.0 runs use PyTorch 2.10.0. All 129 test identities and skip outcomes match across the three 3.2.2 runs. Of the 76 GSA cases, 57 upstream tests and 14 additional regression cases passed. The 57 include eight recurrent inference cases that check token-by-token state handoff. All successful groups have a zero child exit and no watchdog stop.

**950PR compatibility.** Plain torch-npu 2.9.0 failed during initialization with `Unsupported soc version: Ascend950PR 9579` before FLA executed. The 950PR workaround uses the actual vendor 2.9.0.post6 wheel. Its acceptance by the task owner is unconfirmed. The [earlier release](https://github.com/Miiikuuu/flash-linear-attention/releases/tag/gsa-ascend-validation-20261204) preserves the failure log and `SOFTWARE_STACK_EXCEPTION.txt`. The compiler column records the installed distribution. The legacy stack also reports a Triton module version warning for 3.2.0.

**Large cases.** On Triton-Ascend 3.2.2, [A2](a2/original-large-records), [A3](a3/original-large-records) and [950PR](a5/original-large-records) each passed the five cases excluded by the upstream Hopper memory guard. [The isolated process](methods/check_original_large.py.txt) changes only the test module's Hopper admission check and restores it on exit. It runs the original bodies, inputs, assertions and production kernels. The verifier compares the five selected node IDs with the ordinary skips and checks that every parameter agrees across devices. The results stay separate from the 71 ordinary passes.

The A3 supplement ran on a separate idle Ascend910_9382 after the shared device was occupied. [The runtime receipt](a3/migration-integrity.json) binds 19 runtime and compiler files to the original pinned environment. The [loaded libraries](a3/migrated-environment.json) used the isolated CANN 9.1.0 SDK. All five cases passed in 583.58 seconds. The three warnings concerned pytest assertion rewriting, tensor format and the 64 KiB UB fallback. The historical [shared-device wait summary](a3/shared-device-wait-summary.json) retains the original digest and omits unrelated process details.

**Integration.** A2 on both versions, A3 on 3.2.2 and 950PR on 3.6.0 each passed two cancellation regressions, 15 targeted checks and 12 host checks. With #1985, each passed 18 integration tests, 24 caller tests, eight scalar-gamma tests and ten host checks. Some groups rerun selected cases. Their counts should not be added to the ordinary suite total.

The integrated 950PR on 3.2.2 and 3.2.2.post2 passed the same 124 tests with five original skips, plus 13 direct and eight scalar-gamma tests on each version. Standalone #1985 passed 13 direct, eight public gamma and eight host checks on all three platforms. Removing the binding guard on 950PR with 3.2.2 reproduced nine scalar-gamma failures and four passing controls. [Separate common-DV evidence](../common-dv-scope-20261218/README.md) includes both launches above 4096 blocks.

**Tile diagnostics.** Each of the four BK/BV pairs from 32 and 64 passed eight unchanged references on six device and compiler combinations, for 192 checks. A2 ran 3.2.2 and 3.6.0, A3 ran 3.2.2, and 950PR ran 3.2.2, 3.2.2.post2 and 3.6.0. The two older 950PR tile runs used the integrated head. These tests deliberately pin each tile in isolation. Ordinary qualification uses normal autotuning.

## Review changes

- In K64 FP16 backward, splitting the key dimension into two tiles stored cancelling partials as positive and negative infinity. The previous production code reproduced nonfinite `ds` in dense and packed calls with an empty segment. The restored 64-key tile allows cancellation in FP32 before the existing FP16 store. Both regressions now pass at 0.005.
- Forward preserves all four Ascend tile choices. Unsupported warp and stage options and four unnecessary dot-operand copies were removed. Non-NPU configuration lists retain their previous behavior.
- [RFC #1984](https://github.com/fla-org/flash-linear-attention/issues/1984#issuecomment-7828619891) approves the Ascend BF16-only FP32 inter temporary. It requires `4 * B * T * H_work * M` transient bytes, with `H_work = HQ` for expanded query heads. The combined logits are rounded to BF16 before softmax on this head. Public types and signatures stay unchanged.
- GLA intra dq/k uses compiler defaults outside 950PR with Triton-Ascend 3.2.2 through 3.2.2.post2. Within the measured range, a capability check disables only DynamicCV. [Issue #3809](https://github.com/triton-lang/triton-ascend/issues/3809) tracks the compiler behavior. The first fixed release is unknown. [The separate A2 workspace abort](https://github.com/triton-lang/triton-ascend/issues/3972) remains outside this fix.
- The A2 and A5 workflows add two and three test paths respectively. Scheduling, caching and job-wide CI policy are unchanged. GLA runs once.

## BF16 initial-state sensitivity

The stress test uses SiLU q/k/v projections from a CPU-initialized `GatedSlotAttention` layer, `g = logsigmoid(f) / 8`, `s = 1 - exp(g)`, scale 1, value-first states and standard-normal FP32 initial states. Shapes are B=1, T=128, H=2 and K=V=M=64. The packed offsets are [0, 64, 128]. This measures an operator with layer-generated inputs. Fresh training ordinarily starts with no initial state.

On 950PR with Triton-Ascend 3.6.0, both FP16 cases passed on both revisions. Both BF16 cases failed on both revisions at the original 0.005 threshold. The dense and packed base output relative RMS errors were 0.007530 and 0.007628. Both failing runs exited 1 with no watchdog stop. No performance numbers were collected for these failing cases.

| PR head, random FP32 states | Output | dq | dg | dhk0 | dhv0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.004478 | 0.006557 | 0.005646 | 0.005962 | 0.006407 |
| Packed | 0.005246 | 0.005983 | 0.006045 | 0.005249 | 0.006213 |

[The full comparisons](a5/layer-state-diagnostic-records) retain all ten metrics per case. For the same tokens and upstream gradients, both revisions passed all eight comparisons per call with no initial state and all ten with [FP32 states from a 64-token recurrent prefill](a5/layer-coherent-cache-records). Each of these contracts is independent.

[An additional diagnostic](a5/bf16-value-state-records) reran the unmodified head and reproduced all 20 dense and packed measurements, including the failures. Reconstructing `dhv0` from the saved probabilities rounded to BF16 matched the NPU to within 2.2e-7 relative RMS. In a CPU recurrence, rounding just the combined logits to BF16 yielded 0.005997 and 0.005262 against the reference. Rounding the initial key state and probabilities while leaving the logits in FP32 yielded 0.002848 and 0.002864. This identifies a rounding contribution to `dhv0` for these two inputs. The CPU calculation grants no device pass and does not establish the cause of every gradient error.

[A separate experiment](https://github.com/Miiikuuu/flash-linear-attention/blob/b93a59a081a5a033dcde8d19b1569a8fd3cc0a95/validation/gsa-bf16-softmax-20261218/README.md) delayed rounding until after softmax. That control passed the two fixed cases, but eight of 32 additional initial-state cases still failed. [The design discussion](https://github.com/fla-org/flash-linear-attention/issues/1984#issuecomment-7844780433) is open. All results below use the published code at 15cde9b4.

## Paired operator performance

Pure main and the standalone head passed the same six correctness gates on one 950PR with Triton-Ascend 3.6.0. Each side uses identical inputs and upstream gradients, public default scale, explicit states, B=1, T=128, H=2, K=V=M=64, gate normalizer 8 and packed offsets [0, 64, 128]. Each ABBA round used five warmups and 30 synchronized calls with retained returns. Values below are pooled medians over 60 samples per side in microseconds. Positive changes indicate longer latency.

| Workload | Forward base / head | Change | Training base / head | Change |
| --- | ---: | ---: | ---: | ---: |
| GSA dense FP16 | 526.67 / 537.38 | +2.03% | 1855.91 / 1874.66 | +1.01% |
| GSA packed FP16 | 1112.02 / 1127.77 | +1.42% | 3545.14 / 3503.73 | -1.17% |
| GSA dense FP32 | 512.51 / 521.43 | +1.74% | 1784.43 / 1769.47 | -0.84% |
| GSA packed FP32 | 1093.40 / 1114.96 | +1.97% | 3493.65 / 3443.25 | -1.44% |
| GLA dense FP32 | 311.43 / 311.59 | +0.05% | 978.64 / 972.43 | -0.63% |
| GLA packed FP32 | 621.32 / 622.84 | +0.25% | 1838.48 / 1830.88 | -0.41% |

GSA forward latency increased 1.42–2.03% on these workloads. Training latency moved in both directions. The previous shared-boundary run on main failed 13 of 52 cases. Failing cases are excluded from speed comparisons.

Both sides used the same 64 KiB UB fallback because the isolated SDK lacked the queried op-base Python module. These latencies describe this environment and provide no model-throughput or overall speedup claim.

### BF16 with no state or a prefill cache

These [four additional cases](a5/bf16-cache-perf-records) use the same fixed layer projections, scale 1 and upstream gradients as the BF16 diagnostic, with the state origins shown. All eight correctness gates passed before the ABBA timing rounds. The [timing report](native-followup-timings.json) includes individual round medians, allocator increments and profile durations. Units are microseconds.

| Layout and state | Forward main / head | Change | Training main / head | Change |
| --- | ---: | ---: | ---: | ---: |
| Dense, no state | 526.90 / 540.45 | +2.57% | 1857.12 / 1865.38 | +0.44% |
| Packed, no state | 1136.22 / 1155.19 | +1.67% | 3485.36 / 3451.58 | −0.97% |
| Dense, prefill | 524.09 / 545.79 | +4.14% | 1852.06 / 1862.40 | +0.56% |
| Packed, prefill | 1164.98 / 1135.60 | −2.52% | 3740.60 / 3603.85 | −3.66% |

Incremental allocation peaks matched across all six observations per side and direction with the results still live. An allocator peak can be dominated by other allocations even when the FP32 temporary has a nonzero cost. The dense prefill traces contain 48 kernels on each side. GSA inter, intra and backward dA took 2.674 / 3.233, 6.883 / 8.666 and 14.142 / 21.362 µs respectively in these traces.

### Asymmetric FP32 GLA

The [K48 V32 rerun](a5/gla-k48-records) covers B=2, T=65, H=2 and value-first state. Each revision passed the historical test and a second comparison with the exact timing gradients. The input, stride and gradient hashes match. The order below was reversed in the second round. Each median pools 60 calls.

| Revision | Forward µs | Training µs |
| --- | ---: | ---: |
| Main f78cbeb8 | 313.91 | 1042.63 |
| b6ed1da8 | 318.19 | 1055.85 |
| d96c4480 | 313.80 | 1044.66 |
| PR 15cde9b4 | 317.55 | 1052.84 |

The PR took 1.16% longer in forward and 0.98% longer in training than main. The [earlier b6ed1da8 to d96c4480 comparison](https://github.com/Miiikuuu/flash-linear-attention/blob/15627dbccb706b948f37ed6097d3ec0b77ade21e/validation/gsa-main-sync-20261218/shared-performance-summary.json) showed a 5.14% training increase. The new run measured a 1.06% decrease for the same pair. That difference varied between runs, so both records are retained. For d96c4480 and 15cde9b4 the 27-row training traces measured GLA backward intra at 24.334 / 24.493 µs and inter at 24.311 / 24.188 µs respectively.

## Profiles and limitations

Four PipeUtilization traces cover dense FP32 GSA and GLA training on each revision, with 44 and 25 device-kernel rows respectively. The first CSV export could not find msprof. The original logs remain archived. Offline export of copies with matching CANN 9.1 msprof succeeded. [The receipt](a5/profile-export-9.1-receipt.json) binds all exported CSV hashes.

Single-trace durations rose from 7.77 to 32.44 µs for GLA inter and from 13.44 to 13.94 µs for GLA intra. The summed GSA shared-state forward time rose from 22.23 to 79.71 µs and backward from 10.58 to 46.27 µs. [Kernel metrics](profile-metrics-summary.json) include Cube, Vector and scalar ratios. A single trace cannot attribute all changes in synchronized end-to-end latency.

The archive keeps failed attempts. These include the earlier two nonfinite cancellation failures, a collection error corrected by the current head, an A3 harness import error, A2 disk-floor interruptions and a pre-existing output directory. The A2 3.2.2 launcher sent valid metadata to `npu-before.txt` and left `environment.json` empty. The verifier checks that the [recovered metadata](a2/legacy-review-records/metadata-recovery.json) is byte-identical to the original stdout.

The earlier private explicit-gate BF16 stage-gradient experiment measured roughly 0.013 relative error on both A2 and the untouched CUDA baseline. This remains outside the passing matrix. Optional RTX 4060 checks reached three raw-log passes before resource limits. The optional logs and launch scripts replace local home paths and journal hostnames with placeholders. [Original and published digests](optional-cuda/local-path-redactions.json) allow comparison with the earlier archive. Full CUDA and revised-head H100 results, official multi-card Actions, full layer, model and context-parallel coverage remain unverified. Large-change approval, merge and task acceptance are outstanding.

## Reproduction and verification

From the PR head in the appropriate CANN and torch-npu environment, run the ordinary suites in separate processes.

```sh
export FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee MAX_JOBS=1
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
python -m pytest tests/ops/test_gsa.py -v -ra
python -m pytest tests/ops/test_gla.py -v -ra
python -m pytest tests/ops/common/test_chunk_h.py -v -ra
```

To check the records, use a full Git checkout containing the listed source revisions, the evidence ref and the historical commits `b6ed1da8` and `d96c4480`. Run from the repository root with Python 3.10 or newer.

```sh
python3 -B validation/gsa-review-scope-20261218/verify_results.py --repo .
```

The standard-library verifier checks the payload manifest, decompressed logs and XML, Git source hashes, unchanged upstream tests, CI additions, hardware and compiler records, child exits and watchdog reports. It checks the reported negative controls and recomputes paired medians from raw samples. [The scope file](qualification-scope.json) lists open items. `--require-acceptance` exits nonzero while acceptance is incomplete. With Git 2.38 or newer, `--verify-merge` writes the merge tree object and checks the workflow-only difference without changing the worktree or branches. Optional `--sealed-dir` checks nine prior ZIPs and the original 950PR initialization failure. The earlier evidence archives remain intact.
