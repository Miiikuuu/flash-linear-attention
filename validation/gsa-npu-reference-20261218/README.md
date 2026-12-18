# GSA on 950PR compared with the PyTorch recurrence

These measurements compare native `chunk_gsa` with FLA's `naive_recurrent_gsa` on **the same NPU**. They quantify the cost of eager recurrence built from small PyTorch operations. For comparisons with an optimized Triton baseline, see [the three-device report](https://github.com/Miiikuuu/flash-linear-attention/blob/d652a46ee6c92921c18c7271828c983e371e6871/validation/gsa-review-scope-20261218/README.md).

The hardware was one Ascend950PR_9579 with CANN 9.1.0, PyTorch 2.9.0, torch-npu 2.9.0.post6 and Triton-Ascend 3.2.2. The task owner has yet to confirm the 950PR wheel exception.

| Source | Case | Forward reference → native, ms | Ratio | Training reference → native, ms | Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| GSA 15cde9b4 | FP32 short | 7.770 → 0.578 | 13.43× | 31.525 → 1.757 | 17.94× |
| GSA 15cde9b4 | FP16 packed | 8.447 → 1.422 | 5.94× | 33.982 → 4.062 | 8.37× |
| GSA 15cde9b4 | FP16 long | 136.800 → 1.069 | 128.00× | 582.496 → 3.672 | 158.62× |
| Integration 994ef88a | FP32 short | 7.007 → 0.586 | 11.95× | 31.177 → 1.740 | 17.91× |
| Integration 994ef88a | FP16 packed | 8.496 → 1.439 | 5.90× | 33.899 → 4.071 | 8.33× |
| Integration 994ef88a | FP16 long | 126.757 → 1.074 | 118.07× | 541.221 → 3.670 | 147.49× |

All values are synchronized end-to-end medians. Each round uses three warmups and ten measured calls per implementation and direction, with reversed order for the second round. Results stay live through synchronization. Ratios use the unrounded pooled medians. Training includes forward and gradients of all seven inputs. Each source has its own repeat of the PyTorch baseline. Compare entries within a row.

| Case | B, T, H, K, V, M | State layout | Offsets |
| --- | --- | --- | --- |
| FP32 short | 1, 64, 2, 32, 32, 32 | Key first | Dense |
| FP16 packed | 1, 65, 2, 32, 48, 32 | Key first | [0, 0, 1, 17, 65] |
| FP16 long | 2, 1024, 4, 60, 60, 64 | Value first | Dense |

Both sources use seed 42, default scale, explicit gates and states, checkpoint level 2 and chunk size 64. The packed reference runs each sequence separately, including the empty segment. The two source revisions have identical hashes for all seven inputs and all three upstream gradients.

The [accuracy test](methods/test_accuracy_gsa_npu.py.txt) ran in the FLA tests/ops tree with the upstream NaN fixture, `FLA_CI_ENV=0`, IEEE FP32 and normal dispatch. Both runs passed all three tests. The [timing process](methods/benchmark_gsa_npu.py.txt) checked the same ten comparisons per workload again before measurement. Relative RMS, absolute error and input digests matched each first run. The largest relative RMS was 0.001527 or less against a limit of 0.005. The stress results for BF16 with unrelated random states remain separate.

[Raw exit codes, watchdog reports, logs, methods and per-call times](checkout-perf-v1.tar.gz) are bound by per-file digests. [The summary](summary.json) includes full-precision medians. The verifier checks each runtime source hash against Git, six ordinary-suite XML digests and all 480 samples. Use a checkout containing both measured commits and this evidence.

```sh
python3 -B validation/gsa-npu-reference-20261218/verify_results.py --repo .
```

These timings apply to this one 950PR and these shapes. No cross-device performance result, model throughput or official task acceptance is implied.
