# BF16-storage GSA alternative: post-dot scaling

This independently developed alternative passes the unchanged official GSA test matrix on A2, A3 and 950 while retaining BF16 inter-stage storage. It replaces the explicit FP32 `inter_o` temporary in PR [#1986](https://github.com/fla-org/flash-linear-attention/pull/1986) with post-dot scaling. It is an experimental proposal under the existing precision discussion [#1984](https://github.com/fla-org/flash-linear-attention/issues/1984); the PR remains Draft at its existing head. No RFC exemption, bitwise identity, full BF16-domain acceptance or general speedup is claimed.

## Source and numerical change

| Source | Revision |
| --- | --- |
| Existing PR, FP32 temporary | `b6ed1da8b070817bcae3841a46a6513218116465` |
| Original BF16-storage control | `a2f0d881be1b4d4323a19e25ebbcceaef82d4856` |
| Post-dot scaling, BF16 storage | `c78a16cf1872a450e6e37c6f82ed19e40bdb9b50` |
| Integration with current #1985 | `be09d8f234a93acb94da4ece12abe03650c6873e` |
| #1985 parent | `8354b1f24f78b19d44116d2a1cd8a67398fbf7ae` |

The original first stage multiplies the query by `scale`, rounds it to BF16, performs BF16 matrix products with FP32 accumulation, then rounds the inter contribution to BF16 before adding the intra contribution. The new NPU BF16 branch performs the matrix products on the original BF16 query and applies `scale` to the existing FP32 accumulators. Backward's A recomputation uses the matching order. BF16 dot operands, FP32 accumulators, BF16 A/inter/final stores, public signatures and state dtypes remain unchanged. The host restores `inter_o = o`; no extra global FP32 inter tensor is allocated.

This removes the query prescale/recast rounding, not every original rounding site. It changes numerical behavior and unscaled accumulator headroom; it is not proof of equivalence over all extreme finite inputs. Other dtypes and non-NPU branches retain their original scale order. There is no shape/seed-specific predicate, new compiler flag, guessed fixed compiler version or relaxed numerical budget.

The previous inference that BF16 inter storage itself had to change was too narrow. The new A2 ablation keeps the original official dense BF16 case, seed, assertions and poisoning:

| Variant | Dense dq relative RMS | Official bound | Outcome |
| --- | ---: | ---: | --- |
| Original BF16 storage and prescale | 0.005810 | 0.005 | Failed |
| Forward post-dot scaling only | 0.004299 | 0.005 | Passed, all original assertions |
| Backward A post-dot scaling only | 0.005810 | 0.005 | Failed |
| Forward and matching backward A order | 0.004299 | 0.005 | Passed, all original assertions |

Thus the observed dq improvement follows the forward scale change, rather than the backward change alone. The backward adjustment keeps its recomputed A consistent with the new forward. The paired packed BF16 case also passes, dq RMS 0.004082. `gsa-bf16-scale-order.patch` is the complete two-file patch against the existing PR; the original tests and NaN guard are byte-identical.

## Real NPU correctness and integration

All runs use native Ascend dispatch, `FLA_CI_ENV=0`, IEEE FP32 and original NaN allocation poisoning. No interpreter, dispatch disable or hardware-skip override is enabled. References retain their existing Torch `_logcumsumexp` CPU fallback warning; the production GSA kernels are separately visible in the native trace.

| Environment | Original-storage iteration control | New iteration gate | New official GSA file | New #1985 integration |
| --- | --- | --- | --- | --- |
| A2 / Ascend910B4, Torch 2.9.0+cpu, torch-npu 2.9.0, Triton-Ascend 3.2.2, CANN 9.1 | 2 passed, 1 dq failure | 3 passed | 67 passed, 5 original skips | 21 passed |
| A3 / Ascend910_9382, Torch 2.9.0+cpu, torch-npu 2.9.0, Triton-Ascend 3.2.2, CANN 9.1 | 2 passed, 1 dq failure | 3 passed | 67 passed, 5 original skips | 21 passed |
| 950 / Ascend950PR_9579, Torch 2.9.0+cpu, vendor torch-npu 2.9.0.post6, Triton-Ascend 3.2.2, CANN 9.1 | 3 passed | 3 passed | 67 passed, 5 original skips | 21 passed |
| Same 950, Torch 2.10.0+cpu, torch-npu 2.10.0.post7, Triton-Ascend 3.6.0, CANN 9.1 | 3 passed | 3 passed | 67 passed, 5 original skips | 21 passed |

The three-case iteration gate is the existing dense/packed implicit-gate BF16 chunk pair plus the BF16 additive-gate regression. The complete file exercises the retained FP16/FP32 routes too. The five existing hardware-guarded skips remain skips. Different software/device RNG inputs can differ despite a common seed; the passing 950 control is not proof that all 950 BF16 inputs are unaffected, and no hardware-specific precision exemption is inferred from it.

The two feature heads merge without conflict. The exact merged source runs 14 common-dv cases, five GSA stage-gradient cases and both public BF16 chunk cases, totaling 21 on each listed environment. Host compiler-guard/dispatch checks pass 50 tests on the integration. These checks do not represent official multi-card GitHub Actions, distributed context parallelism or final task acceptance.

The paired A3 extensions invoke the unchanged official test functions on six additional BF16 configurations. Both the FP32-temporary baseline and this candidate produce **2 passed, 3 failed, 1 inherited hardware skip**. The passing cases cover chunk16/small slots and chunk32/odd dimensions. The failures remain explicit-gate `dg` limitations:

| Extension | FP32-temporary baseline RMS | Candidate RMS | Original bound |
| --- | ---: | ---: | ---: |
| Dense D60/V60/M64 | 0.013862 | 0.013462 | 0.008 |
| Dense GQA | 0.011349 | 0.010526 | 0.008 |
| Packed with empty sequences | 0.010442 | 0.010365 | 0.005 |

These failures are retained and are not counted as accepted BF16 coverage or fixed by this proposal. M65 retains its original hardware skip. No extra skip, assertion or reference change was introduced.

## A3 memory and timing

After the full official gate passed, four fresh processes ran in ABBA order against the existing FP32-temporary PR head. Every process first ran the original reference and gradient assertions under poisoning. Timing then restored production allocation factories, used 10 warmups and 100 synchronized eager samples per mode. Public forward builds its training graph; backward includes final-state and initial-state gradients. These are two small existing regression workloads, not production throughput benchmarks.

Dense: B2/T65/H2/HQ2/D32/V48/M32, implicit gate, checkpoint2, chunk64, value-first state. Packed: H2/HQ2/D32/V48/M32, offsets `[0,1,17,65]`, otherwise the same contract.

| Workload | Measurement | Existing PR pooled median (ms) | Candidate pooled median (ms) | Change |
| --- | --- | ---: | ---: | ---: |
| Dense | First-stage forward | 0.471555 | 0.476115 | +0.97% |
| Dense | Public forward | 1.680275 | 1.748675 | +4.07% |
| Dense | Public forward and backward | 6.271780 | 6.530155 | +4.12% |
| Packed | First-stage forward | 1.570410 | 1.545035 | -1.62% |
| Packed | Public forward | 4.051115 | 3.909770 | -3.49% |
| Packed | Public forward and backward | 12.339145 | 11.972185 | -2.97% |

Results are mixed and individual process medians vary; no stable general speedup or performance-target acceptance is claimed. The dense regressions are included, not hidden by an aggregate.

Actual first-stage incremental allocator peaks, including runtime/compiler allocations, repeat identically in both rounds: **380,928 → 281,600 bytes (dense, -97 KiB)** and **277,504 → 211,456 bytes (packed, -64.5 KiB)**. Dense before/absolute peak is 210,432/591,360 bytes on the old head and 210,432/492,032 bytes on the candidate. Packed is 350,208/627,712 and 350,208/561,664 respectively. These are first-stage measurements, not complete training peaks.

The native dense launch records show inter workspace falling from **32,768 to 24,576 bytes per program**, over eight programs: 262,144 → 196,608 bytes. The explicit dense FP32 inter tensor of 33,280 bytes also disappears. The 65,536-byte workspace difference plus the allocator-rounded 33,792-byte tensor allocation explains the measured 99,328-byte peak reduction. Intra workspace and grid remain unchanged. This is measured compiler behavior on this case, not a guarantee for every shape or compiler.

The native dense trace contains state, inter and intra NPU kernels on both revisions. Inter duration is 5.60 us on the old head and 4.48 us on the candidate in these single captures. Unchanged intra durations also vary (17.28/15.84 us); these trace samples do not override the mixed eager measurements.

## Review and reproducibility

The accepted PR head remains `b6ed1da8`, Draft, pending the existing RFC decision. This independently produced candidate supplies a concrete BF16-storage option for that discussion. It has not been selected as the PR implementation or claimed to settle the wider precision contract. The public API, official tolerances and all prior sealed validation evidence remain intact. No review request or reminder is sent by this work.

Use `python validation/gsa-bf16-scale-order-20261211/verify_evidence.py` in the repository to verify frozen sources, flags, native JUnit counts, ablations, explicit extension failures, integration, raw timing samples, allocator peaks and trace CSVs. `SHA256SUMS` seals all evidence files except itself. Methods retain the actual runners, source hashes and commands; source overrides plus the existing PR baseline reconstruct the tested files. The independent integration revision and its parents are recorded in every native integration environment record.

All compilation/cache/temp directories are on disk with memory-aware concurrency 2. Existing SSH sessions and containers were reused without package installation. A2 also hosts a separate compiling task; that work was left intact and no A2 performance claim is made. A3 timing and profiling ran sequentially after its correctness jobs. Missing extreme-input, distributed, production-throughput and official CI evidence remains a limitation, not an implicit pass.
