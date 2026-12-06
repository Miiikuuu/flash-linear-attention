# Recorded Triton-Ascend 3.2.2 evidence for FLA #1985

This directory exposes the original 2026-12-04 NPU records as directly readable Git blobs. It adds no new measurements and does not replace the sealed release ZIPs. The production PR does not contain these records.

## Claim-to-record map

| Claim | Direct record | Result |
| --- | --- | --- |
| The unpatched FLA kernel fails on 950PR / 3.2.2 | [Original base environment](records/baseline-main-control-environment.json), [JUnit](records/baseline-main-control.xml), [log](records/baseline-main-control.log), [command](records/baseline-main-control-command.txt) | Base `e8eeff08`: scalar-gate case fails; identical time/no-gate controls pass. Exit 1 is expected negative evidence. |
| Disabling binding fixes the standalone scalar-gate case | [Default-binding output](records/3.2.2-gamma-default.log), [binding-off output](records/3.2.2-gamma-off.log), [reproducer](repro_common_dv_scalar_gate.py) | Default is non-finite; binding-off is finite, relative RMS 0.0000037602. |
| The revised production bytes pass on 3.2.2 | [Runtime/compiler/source manifest](records/candidate-source.json), [strict environment](records/3.2.2-environment.json), [direct JUnit](records/3.2.2-direct.xml), [Retention JUnit](records/3.2.2-retention.xml) | 14 direct + 5 Retention pass, exit 0, original 0.005 comparisons and NaN poisoning retained. |
| Post2 is a verified passing boundary | [Standalone output](records/3.2.2.post2-gamma-default.log), [unpatched-base JUnit](records/post2-baseline-common-dv.xml), [revised runtime/flags](records/post2-candidate-source.json), [direct JUnit](records/3.2.2.post2-direct.xml), [Retention JUnit](records/3.2.2.post2-retention.xml) | Unpatched base 14 pass; revised bytes 14 + 5 pass with the workaround inactive. |
| The runtime used the final PR source | [Six source SHA256 values](source-sha256.json), [runtime hashes](records/candidate-source.json), [`verify.py`](verify.py) | Every captured changed file matches `git show 171d364b:<file>` byte-for-byte. |

The original runtime manifests report Git HEAD `2546a4be`: the follow-up patch was applied in an isolated working tree before the final commit. We do not claim that HEAD `171d364b` was checked out during that run. The six final file hashes bind the executed source to `171d364b`; `verify.py` checks that equivalence rather than silently relabeling the recorded Git HEAD.

## Environment and scope

Physical device: Ascend950PR_9579, Python 3.12.16, torch 2.9.0+cpu, torch-npu 2.9.0.post6, isolated CANN 9.1.0. The version comparison prepended the official post2 wheel in a new `--target` directory; it did not replace the runtime. Both tested compiler distributions report `triton.__version__ == '3.2.0'`; the separate `triton-ascend` distribution version is captured. [Official post2 wheel URL and digest](OFFICIAL_WHEEL.json).

The formal numerical runs use `FLA_CI_ENV=0`, `TRITON_F32_DEFAULT=ieee`, no interpreter or varlen skip override. Original assertions, tolerances, and poisoning remain enabled. The negative unpatched-base failure is retained, not counted as a pass. These are author-recorded hardware results, not a substitute for independent CI attestation.

Confirmed bad release: 3.2.2. Verified passing point: 3.2.2.post2. No first-fixed commit/release or complete qualification of intermediate, older, or newer compiler builds is asserted. The bounded guard conservatively covers intermediate builds in `[3.2.2, 3.2.2.post2)` and applies only to 950PR scalar-gate common dv. The tracking report is [triton-ascend #3692](https://github.com/triton-lang/triton-ascend/issues/3692).

## Verify or reproduce

From this full Git checkout:

```bash
python validation/common-dv-3.2.2/verify.py
```

This standard-library-only command checks the original file checksums, negative baseline, exact source identity, strict flags, JUnit/exit pairs, and positive boundary results. It does not run NPU code or turn mocked metadata into hardware evidence.

For a new hardware run, activate the stated Ascend runtime/compiler first, then run the standalone file with `--gate gamma --binding default`, followed by `--binding off`. The original [compiler-probe harness](commands/run-compiler-probe.sh), [formal regression harness](commands/run-p1-regression.sh), [post2 harness](commands/run-p1-post2.sh), and per-run `*-command.txt` files retain the exact invocations and isolated paths. Install SDK/runtime prerequisites separately; this evidence tree contains no SDK, virtual environment, credential or SSH config.

## Relation to supported-stack CI and the main sync

The default NPU extra and repository CI pin Triton-Ascend 3.6.0. The opt-out is inactive on 3.6.0; those runs are supported-stack regression evidence, not a reproduction of a 3.2.2 compiler bug. Retaining the bounded compatibility path for the manually installed 3.2.2 task environment does not disable optimization on the default stack or change any tensor arithmetic.

The 2026-12-06 main sync preserves upstream #1965's general 950/DynamicCV handling. The common-dv JIT kernel, Python wrapper, version detector/flags, PR-specific architecture predicate, and numerical test source remain unchanged from the characterized source. Older logs remain older logs; no fresh merged-head NPU run is claimed. Fresh host checks and subsequent CI are recorded separately. GSA #1986 remains Draft for RFC #1984.
