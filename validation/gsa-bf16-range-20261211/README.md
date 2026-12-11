# GSA BF16 storage investigation, December 11, 2026

The independent prototype `311fbb22f63f7afefc8a8ce8a9a71178ea887a18` passes the unchanged GSA, GLA and shared-state reference gates on A2, A3 and both characterized 950 stacks. Integration `d1875230585b04d0101b334d3b4b721a0d6bb893` includes current common-dv PR #1985 (`8354b1f2`). These are author-recorded native NPU results. They do not replace official upstream CI or the precision decision in [RFC #1984](https://github.com/fla-org/flash-linear-attention/issues/1984).

[PR #1986](https://github.com/fla-org/flash-linear-attention/pull/1986) remains Draft at `b6ed1da8b070817bcae3841a46a6513218116465`. No experimental source has been adopted into that PR. Original three-platform and P1 archives retain their original hashes in [original-seals.json](original-seals.json).

## Design and impact

Only the two GSA production files differ from the Draft head. Public signatures and final output/gradient dtypes are preserved; GLA signatures, reference functions, official tests and NaN poisoning are byte-identical to that head. [Baseline invariants](baseline-invariants.json), [source hashes](source-manifest-shared-scan.json) and [integration hashes](source-manifest-shared-integration.json) identify the executed bytes.

For native Ascend BF16, forward query scaling uses an exact signed power-of-two factor only when every component of a query row remains zero or an exactly representable normal finite BF16 value. The predicate checks the unrounded FP32 magnitude. Unsafe rows and special scales retain the original prescale; the residual scale is applied to the FP32 accumulation. Backward uses the same predicate. Inter-stage O and DV storage stays BF16. O-times-do is recomputed into existing FP32 DG storage, and DV rounding compensation reuses FP32 DGV product buffers.

The compensation reduction is separated from its scan and reuses the existing native Vector cumsum in place. This avoids the characterized small-slot compiler resource explosion without another full FP32 scan buffer or a wider Cube tile. The raw query is reloaded before the final DK use after earlier dot consumption. Reloading addresses the observed input-lifetime failure; an exact compiler-pass cause and affected/fixed release boundary have not been established. Triton-Ascend 3.6.0 warns that this volatile load disables AutoBlockify for the affected kernel; the warning is retained.

When an initial value state exists, a separate state-gradient pass uses the saved FP32 query probabilities. That pass also allocates an unused FP32 per-chunk DH result which remains live until return. It adds computation and scratch memory. The measured initial-state-free workloads below do not quantify this cost. Removing explicit FP32 O/DV storage is therefore **not** a claim of lower whole-operator peak memory or unchanged effective precision. Recalculation, accumulation order and the FP32 state-query path remain subject to RFC design review.

## Native matrix

| Execution environment | GSA + GLA + shared state | Integration with #1985 | Additional two-head/sub-16 layouts |
| --- | --- | --- | --- |
| A2 / Ascend910B4, legacy | 119 passed, 5 original skips | 21 passed | 2 passed |
| A3 / Ascend910_9382, legacy | 119 passed, 5 original skips | 21 passed | 2 passed |
| 950PR / Ascend950PR_9579, legacy | 119 passed, 5 original skips | 21 passed | 2 passed |
| 950PR / Ascend950PR_9579, complete pinned stack | 119 passed, 5 original skips | 21 passed | 2 passed |

Legacy environments use Torch 2.9.0+cpu, Triton-Ascend 3.2.2 and CANN 9.1.0. Torch-npu is 2.9.0 on A2/A3 and vendor 2.9.0.post6 on 950. The complete pinned stack uses Torch 2.10.0+cpu, torch-npu 2.10.0.post7 and Triton-Ascend 3.6.0 with CANN 9.1.0. Runtime module paths, loaded libraries, devices, flags and source hashes are recorded under [records](records).

Each environment additionally passes seven finite-range cases, four mixed-row forward cases, six extreme backward cases, two registry-distribution reference cases, five expanded public reference cases plus one unchanged M65 skip, and two retained-graph/input-immutability cases. The two-head supplement exercises M8/K16/V16/T17/BT16 with both state layouts through the existing public reference test. Synthetic registry cases are not trained-model qualification.

All native groups use `FLA_CI_ENV=0`, `TRITON_F32_DEFAULT=ieee`, enabled NaN poisoning and native dispatch. Interpreter, backend-disable and varlen-skip overrides are absent. Assertions, tolerances and skip conditions are unchanged. Main JUnit files contain 124 cases: 119 pass and five original skips. The separate expanded probe's one original skip is not an additional failure or pass.

## A3 performance and profile

Same A3, same runtime, source `2bcedbe8` to `311fbb22`, synchronized eager ABBA order, 10 warmups and 100 samples per round (200 samples per side). Both compared sources pass each workload's reference gate before timing. Baseline `2bcedbe8` passes these A3 workloads but is not qualified on the pinned 950 compiler. Initial states are absent; layouts match the benchmark registry/layer convention.

| Workload, B2/H8/D64/M64 | Forward median, before → after | Forward + backward median, before → after |
| --- | --- | --- |
| T65 | 3.075235 → 3.090540 ms (+0.50%) | 7.919420 → 7.890655 ms (-0.36%) |
| T1024 | 36.045860 → 36.084300 ms (+0.11%) | 102.438365 → 102.206005 ms (-0.23%) |

Round variation is visible in [raw samples](measure/A3) and the [summary](shared-performance-summary.json); no reliable speedup is claimed. Incremental live peaks reported by the Torch NPU allocator are identical on both sides: T65 forward/training 5,787,648 / 8,194,048 bytes; T1024 54,530,048 / 94,382,080 bytes. These exclude non-allocator device memory and the unmeasured initial-state branch. Compiler launch-workspace estimates are not whole-operator live-peak measurements.

The final native profile has 51 kernel rows, including eight GSA rows, and positive Cube and Vector activity. Shared state forward/backward account for 56.543% / 28.550% of the captured operator time. This identifies the dominant work in this capture; it is not an optimization result. Exported CSV, metadata, launch information and profiler logs are readable here. Full trace/database files remain in the complete local sealed archive, rather than large Git blobs. NCU is inapplicable to Ascend.

## Rejected candidates and resource failures

[Historical records](history) preserve failures separately from final-source passes. The complete local archive also contains all collected raw bundles and frozen source snapshots.

| Candidate | Characterized outcome |
| --- | --- |
| `c78a16cf`, post-dot scaling | Original limited matrix passed; later zero/default/power-of-two/negative-scale finite-range failures reject general adoption. |
| `baf7b5cb`, bounded scale | Four-environment GSA and integration pass; registry DG exceeds its original tolerance. Initial pinned full-run timeout remains separate from its successful retry. |
| `9177172f`, recomputation | A2/A3 full gates pass; extreme backward exposes NaNs. |
| `e2e1315e` / `cf484bc8`, Cube constants | A2/A3 gates pass; 950 produces new DGC NaN payloads and DG failures. |
| `2bcedbe8`, Vector products | Legacy full gates pass; pinned DK becomes nonfinite and small-slot compilation exceeds container memory. |
| `c7284f52`, query reload | Four fresh pinned production processes pass; small-slot compiler exceeds the 12 GiB budget. |
| `59e1b477`, fixed Vector width | A2/A3 full gates pass; pinned small-slot compiler still exceeds the budget. Not adopted. |
| `311fbb22`, existing native scan | Same small-slot gate passes; recorded compiler peak is 468,455,424 bytes. Full matrix and supplements above pass. |

The initial unbounded compiler reached 34,084,892,672 bytes RSS and was stopped. Later guard exits 137 are resource aborts, not numerical passes or skips. One-second RSS sampling is an estimate, not a proof of absolute peak. Optional local public-import collection failed on missing/incompatible host dependencies; optional CUDA smoke was cancelled for insufficient memory. Neither is reported as a pass or as a native-code regression. Focused version-boundary host checks pass four tests plus ten subtests; these are policy checks, not accelerator qualification. Existing official upstream A5 dispatch requires repository administration (HTTP 403); no upstream run is claimed.

## Verify and reproduce

From this repository checkout, using only Python's standard library:

```bash
python validation/gsa-bf16-range-20261211/verify_evidence.py
```

The verifier checks every published payload hash, source and integration identities, invariant reference/test files, strict runtime flags, complete JUnit counts, probe results, frozen method identities and ABBA/profile records. It verifies recorded evidence rather than rerunning NPU tests. Runtime preparation and exact commands are retained as [frozen methods](methods); `.txt` preserves their original executed bytes. Run them only in an isolated directory with the corresponding Ascend stack and disk-backed caches. They contain task-specific absolute remote paths, not a portable installer.

The [local archive seal](local-archive.json) identifies `submission/gsa-bf16-range-native-20261211.zip` (50,821,913 bytes, SHA256 `98b06e5d1a5257063de18f521215307081c635ef2ae3c3cbf077a954c77a0727`). It contains 2,230 files with an internal checksum manifest, collected raw bundles, full profiler data and four Git source archives. Its working-record directories preserve historical names; use this public README and verifier for the organized claim-to-record map. The archive is retained locally, rather than published as a release asset.

The source snapshot and manifest identify exact revisions; successful execution on these four environments does not establish arbitrary shapes, all compiler builds, end-to-end model training or a performance floor. Development and local native qualification are complete for this prototype's recorded scope. PR adoption, merge and final task acceptance remain pending design and official validation decisions.
