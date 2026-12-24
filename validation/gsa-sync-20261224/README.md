# Ascend GSA after the upstream test refactor

[FLA #1986](https://github.com/fla-org/flash-linear-attention/pull/1986) at ba6460b412277262ea2140e7124874c7e2829538 merges main 96548f1a466fe598b69cbee737a2e3481e6e759e into 4b0c6f72. The upstream GLA tests use ChunkOpTestBase. This merge keeps the upstream test bodies, assertions and tolerances, including the FP16 suite reductions from #2307. The PR-specific regression cases still exercise cancellation, odd dimensions, empty sequences and NaN-padded tails. The added and removed lines relative to main are unchanged from the previous PR diff.

The [previous validation](../gsa-rebase-20261223/README.md) used the older test matrix. Upstream removed 23 cases in each of GSA and GLA. Only one GSA case now has a Hopper admission guard. The isolated supplemental run overrides just the test module's Hopper check. The verifier compares the case name with the ordinary skip. Overlapping P1 and targeted selections are counted separately.

Both runs use CANN 9.1.0, PyTorch 2.10.0 (950PR tagged +cpu), torch-npu 2.10.0.post7 and Triton-Ascend 3.6.0. The lab scripts use FLA_CI_ENV=0, IEEE FP32, normal dispatch and autotuning, the existing NaN fixture and the same per-device Triton cache as the prior run. The 950PR memory query emitted warning 507899 during initialization. These are correctness tests of the standalone PR. No new performance, A3, CUDA, multi-card or BF16 random-state qualification is claimed.

Run these commands from this directory in a clone containing the tested PR commit. Python 3.11 or later and Git are sufficient.

```sh
sha256sum -c SHA256SUMS
python3 -B verify.py a2 a5
```

The verifier checks 899 source and workflow file hashes, device and runtime metadata, JUnit results, exit codes and watchdog reports. The tarballs preserve the raw records. The launch scripts refer to the original lab directories.

| Device | GSA passed / skipped | Separate GSA supplement | GLA passed | Shared state passed | Host passed |
| --- | --- | --- | --- | --- | --- |
| A2 910B4 | 52 / 1 | 1 passed | 25 | 8 | 12 |
| 950PR 9579 | 52 / 1 | 1 passed | 25 | 8 | 12 |

On each device both P1 cancellation cases and the 15 targeted cases also passed. They overlap the ordinary suites and do not increase the 86 distinct operator cases. No failures or errors occurred.
