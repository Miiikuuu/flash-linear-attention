# GSA Ascend review validation, 2026-12-10

This evidence addresses the December 10 review of [FLA #1986](https://github.com/fla-org/flash-linear-attention/pull/1986). The PR remains Draft, awaiting the BF16 intermediate-precision decision in [RFC #1984](https://github.com/fla-org/flash-linear-attention/issues/1984). No approval, merge, RFC decision, or fresh A2 qualification is claimed.

## Revisions

- Original PR head: `8dfe0742d4fc314ab96f571190eae8796b740d08`.
- First review candidate: `309ada063490b35800073f01058f70ebb293cbb6`.
- Updated PR baseline, including the maintainer's main merge: `5fa7392bc38f6436f56e3c4a51b76a42c7a2fbb6`.
- Final review candidate: `b6ed1da8b070817bcae3841a46a6513218116465`.
- Current #1985 prerequisite: `8354b1f24f78b19d44116d2a1cd8a67398fbf7ae`.
- Clean, unmodified Git integration of the two current feature heads: `5fad5592cfc9034c9b53a285c96cbe6a988daf67`.

The independent integration commit contains #1985's common-dv fix; #1986 does not duplicate it. An earlier trial against #1985 `abed609e` required resolving an adjacent helper-signature conflict (`a0728b82`); the current heads above merge without conflicts after preserving the intervening main update. Only the current clean integration is the final integration target.

GSA forward/backward production files are byte-identical to the original head. Review changes clamp shared state dot tiles to 16, scope GLA intra-dq/k compiler options, strengthen state-gradient tests, consolidate regressions into existing operator files, and require GSA/GLA/shared-state tests in A5 CI. `assertion-preservation.json` checks the 16 original/moved function bodies by AST and preserves all original shared-state assertions. All existing numerical assertions and tolerances remain; `tests/conftest.py` and its NaN allocation guard are unchanged.

## Compiler workaround characterization

Upstream report: [triton-ascend #3809](https://github.com/triton-lang/triton-ascend/issues/3809). This is independent of common-dv scalar AutoBindSubBlock issue #3692 and the earlier DT issue #3171.

On Ascend950PR, default DynamicCV did not complete in 360 seconds on distribution 3.2.2 or 150 seconds on 3.2.2.post2. Repeated faulthandler traces on 3.2.2 show the worker in `ttir_to_linalg -> pm.run(mod)` with a GLA intra-dq/k caller. This identifies the compilation phase, not the faulty pass or a fixed release. The seven focused GLA cases with DynamicCV explicitly disabled **and standard shared options retained** pass in 36.90 s and 155.32 s respectively. These are controls, not performance benchmarks.

With the final source, the post2 guard passes the same seven cases in 109.54 s. A separately installed 3.6.0 compiler, with **no FLA DynamicCV override**, passes them in 160.69 s (an initial single-case cold-cache probe also passes in 40.13 s). The same 3.6.0 prefix also passes all eight shared-state cases, including both sub-16 cases, in 68.86 s. The controlled runs retain Torch 2.9/CANN 9.1; the 3.6.0 allocator-query fallback and deprecation warnings are retained. This establishes a tested newer default configuration, not the earliest fixed version or a full Torch 2.10 CI-stack pass.

The final override requires all of: GLA intra-dq/k, `Ascend950PR`, `3.2.2 <= distribution version <= 3.2.2.post2`, and an init-enabled `enable_dynamic_cv_pipeline` field in `NPUOptions`. Other launches retain the shared compile options. The intra-dq/k kernel has no autotune configuration list to prune; no safe shape boundary has been established, so the guard is not narrowed to an unproven shape subset. The inclusive upper bound is the last characterized affected build, **not an assertion that post3 is fixed**. 3.2.2 is the oldest deployed task build characterized here, not a claim that it is the first bad release. Post1 is covered conservatively within that interval but was not hardware-qualified. The out-of-range unit cases check guard policy, not hardware qualification of those versions. Unit boundary tests cover 3.2.1, 3.2.2, post1, post2, post3 and a missing distribution; capability tests cover a missing field, a non-init field, an opt-out, and the unchanged default. Both actual x86 distributions report `triton.__version__ == 3.2.0`, so distribution metadata is used.

A3's recorded effective kwargs contain no DynamicCV override. 950PR's contain `multibuffer=False`, `set_workspace_multibuffer=1`, and `enable_dynamic_cv_pipeline=False`. The controlled post2 and 3.6.0 runs use separate vendor wheel prefixes, without replacing the preserved 3.2.2 environment. Torch/CANN are held constant for this controlled compiler comparison; it is not full vendor-stack qualification.

## Numerical verification

| Final source, real NPU | GSA | GLA | Shared state | Two-PR integration |
| --- | --- | --- | --- | --- |
| A3 / Ascend910_9382 | 67 passed, 5 original skips | 44 passed | 8 passed | 19 passed |
| 950PR / Ascend950PR_9579 | 67 passed, 5 original skips | 44 passed | 8 passed | 19 passed |

Each current NPU run records source hashes, loaded FLA path, package versions, effective launch options, commands, exit codes and JUnit. Both use real Ascend dispatch, `FLA_CI_ENV=0`, IEEE FP32, enabled NaN poisoning, no interpreter and no varlen skip override. A3 uses visible device 1; 950 uses device 0. Their cgroup memory ceilings are 128 GiB and 32 GiB, respectively. Compilation is limited to two jobs, with one OMP/MKL/OpenBLAS thread; cgroup-v1 memory limits and disk-backed work directories are recorded separately from the generic host-resource probe. CANN 9.1.0 and PyTorch 2.9.0 are retained; torch-npu is 2.9.0 on A3 and vendor 2.9.0.post6 on 950PR. The known A3 vendor wheel-tag warning remains visible in logs.

The 72 current GSA cases comprise 62 original cases (57 passes + 5 unchanged hardware skips), 5 moved stage cases and 5 moved gate cases. Folding files does not create extra official tests. The new state tests compare `h`, `ht`, `dh0` and `dh` numerically, including K8/V8 dense FP16 and K32/V8 packed FP32. The old sub-16 tile implementation also passes the two 950 controls; this evidence does not claim a reproduced old sub-16 compilation failure. The clamp follows the shared Ascend minimum-dot-tile convention.

Host checks: 119 passes for env/hardware, dependency discovery, public API and dispatch; 50 passes on the current two-PR integration. Pre-commit, complete header checking and diff checks pass. Host checks do not count as Ascend acceptance. The new unconditional A5 workflow step requires the three operator files and `FLA_CI_ENV=0`; a local workflow inspection is not an actual GitHub A5 CI execution.

## Same-NPU timing

| NPU | Workload / measured entry | Before (ms) | After (ms) | Change |
| --- | --- | --- | --- | --- |
| A3 | state-k8-v8-dense / chunk_fwd_h | 0.2578 | 0.2542 | -1.4% |
| A3 | state-k8-v8-dense / chunk_bwd_dh | 0.2701 | 0.2669 | -1.2% |
| A3 | state-k32-v8-packed / chunk_fwd_h | 0.8875 | 0.9577 | +7.9% |
| A3 | state-k32-v8-packed / chunk_bwd_dh | 0.9295 | 1.0006 | +7.7% |
| A3 | gla-fp16-k32-v48 / fwd+bwd | 2.4420 | 2.2662 | -7.2% |
| A3 | gla-fp32-k48-v32 / fwd+bwd | 2.2619 | 2.9224 | +29.2% |
| A3 | gla-fp16-packed / fwd+bwd | 6.7862 | 6.8143 | +0.4% |
| 950PR | state-k8-v8-dense / chunk_fwd_h | 0.0676 | 0.0701 | +3.7% |
| 950PR | state-k8-v8-dense / chunk_bwd_dh | 0.0688 | 0.0712 | +3.5% |
| 950PR | state-k32-v8-packed / chunk_fwd_h | 0.2821 | 0.2933 | +4.0% |
| 950PR | state-k32-v8-packed / chunk_bwd_dh | 0.3040 | 0.3178 | +4.5% |
| 950PR | gla-fp16-k32-v48 / fwd+bwd | 1.0155 | 1.0314 | +1.6% |
| 950PR | gla-fp32-k48-v32 / fwd+bwd | 1.0118 | 1.0139 | +0.2% |
| 950PR | gla-fp16-packed / fwd+bwd | 2.5742 | 2.6714 | +3.8% |

Observed median latency increases reach 29.2% in these eager measurements; all raw samples and forward-only results are preserved.

The comparison is current pre-review `5fa7392b` → final `b6ed1da8`, on the same device/software. Both sides first pass the complete affected GLA/shared-state pytest gate (52 cases); the candidate additionally passes the current full GSA file. The baseline uses the final eight-case state test harness with unchanged baseline production code. The benchmark then executes the unchanged numerical assertions before timing, preserves explicit poisoned state-buffer backing storage, uses retained returns and synchronizes every eager call. Five warmups and 30 raw samples are recorded for each operation. These are eager wall times, not kernel-only times, and no speedup claim is made.

State workloads: B1/T17/H2, dense K8/V8 FP16/key gate/key-first states and packed K32/V8 FP32/value gate/value-first states with offsets `[0,1,17]`. GLA dense cases use B2/T65/H2 with K32/V48 FP16/key-first and K48/V32 FP32/value-first. Packed GLA uses H4/K32/V64 FP16/value-first with offsets `[0,1,63,128,257]`. The benchmark runs existing reference tests before measuring forward and, for GLA, forward plus all input/state gradients. Full raw samples are in each platform's `current/benchmark-records/`.



The initial A3 FP32 GLA forward/backward median increased 29.2% (2.2619 → 2.9224 ms). A warm-cache ABBA repeat, keeping the same source, inputs, reference assertions and 5/30 synchronized protocol, produced baseline medians 2.2317 / 2.5555 ms and candidate medians 2.4076 / 2.2471 ms. Pooling the two 30-sample runs on each side gives 2.3940 → 2.3265 ms (-2.8%). The initial increase was not consistently reproduced; timing variation remains visible, and neither a speedup nor performance neutrality is claimed. All initial and repeat samples are retained.

## Retained sealed three-platform evidence

The original [three-platform v7 release](https://github.com/Miiikuuu/flash-linear-attention/releases/tag/gsa-ascend-validation-20261204) and [P1 release](https://github.com/Miiikuuu/flash-linear-attention/releases/tag/gsa-common-dv-p1-20261204) remain unchanged. The local seals were rechecked:

- `gsa-ascend-complete-review-v7.zip`: `393ac2c9df5d3dec8174d7b55bf05e35ac84fafab3db1beab30cf743d4ea3436`.
- `gsa-common-dv-p1-evidence-20261204.zip`: `71ebe611258998f8796020977e1ad716875993d24b94e5edef13055dc340e49c`.

They retain the original A2/A3/950 official, supplemental, caller, benchmark and profiling evidence at their own pinned revisions. They are not relabeled as runs of this final review head. No new A2, full CUDA/H100, or GitHub A5 CI pass is claimed here. The newer main pins the Torch 2.10 / torch-npu 2.10.post7 / Triton-Ascend 3.6.0 stack; legacy Torch 2.9 results do not qualify that full stack. The existing BF16 private-gradient caveat and old A2 interrupted-run history remain in the sealed release.

## Reproduce and verify

Run `python validation/gsa-review-20261210/verify_evidence.py` from a checkout of this evidence commit. It checks `SHA256SUMS`, source blobs against Git revisions, numerical JUnit counts, actual kwargs and benchmark source binding. Git history contains the current baseline, candidate and integration revisions.

Archive the corresponding Git revisions under `before/`, `final/`, `integration/` within a task directory. The `run_current*.sh` scripts record the exact isolated CANN paths and commands used here; adapt the task environment paths on another host. The compiler probe's `review.patch` and `source-manifest.json` reproduce the earlier default-DynamicCV candidate from `8dfe0742`; the explicit-off control changes only that intra launch option. `DYNAMIC_CV_ISSUE.md` contains the standalone public-head reproducer.

Raw logs are preserved, including bounded timeouts and the initial candidate's distinct run. Partial/timeout runs are not substituted for final current-head passes. No credentials or connection secrets are included.
