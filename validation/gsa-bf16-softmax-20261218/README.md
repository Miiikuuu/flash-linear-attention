# Ascend BF16 GSA input precision at softmax

In a 950PR stress test, delaying one rounding step brought **24 of 32 additional cases** inside the existing tolerance. Eight still failed on the query gradient. The [proposed control](control.diff.txt) is a diagnostic for [RFC #1984](https://github.com/fla-org/flash-linear-attention/issues/1984). [PR #1986](https://github.com/fla-org/flash-linear-attention/pull/1986) remains at [15cde9b4](https://github.com/fla-org/flash-linear-attention/commit/15cde9b40dcb28b63b0f80427c9b038db9f9607f).

## What changed in the experiment

The PR keeps the inter contribution in FP32, then stores the combined logits in BF16 before softmax. The control reuses that FP32 buffer for the combined logits, feeds them to softmax, then converts the saved logits to BF16. Both paths retain FP32 probabilities for backward, BF16 inputs and output, and FP32 final states. The diff changes only the forward wrapper in `fla/ops/gsa/chunk_fwd.py`. The kernels, reference, NaN fixture and 0.005 tolerance are unchanged.

## Accuracy

Each case calls the public chunk operator on fixed BF16 inputs from the default `GatedSlotAttention` projections, using seed 42, scale 1, gate normalizer 8, value-first states, B=1, T=128, H=2 and K=V=M=64. The packed offsets are [0, 64, 128]. The oracle runs the recurrent reference per sequence on CPU. Each random-state case checks output, both final states and all seven input gradients on the native NPU path.

| Random FP32 initial states | PR head | Delayed rounding |
| --- | ---: | ---: |
| Fixed dense, largest relative RMS | 0.006557 (dq) | 0.004452 (dq) |
| Fixed packed, largest relative RMS | 0.006213 (dhv0) | 0.004353 (dq) |
| 16 fresh dense state pairs, cases passing | 0/16 | 11/16 |
| 16 fresh packed state pairs, cases passing | 0/16 | 13/16 |

The fixed rows agree on both tested Triton-Ascend stacks. For the additional pairs on 3.6.0 only the FP32 initial states changed, with seeds 4300 through 4315. Token and upstream-gradient hashes match the fixed cases. All 32 PR-head cases exceeded the threshold on dq. With delayed rounding, five dense and three packed dq checks still failed, with worst relative RMS 0.005677 and 0.006920. One of those dense cases also failed on dg. The [metric report](state-results.json) includes every failed seed.

On both stacks, each ordinary control run of `tests/ops/test_gsa.py` had 71 passes and the same five upstream skips as the PR head. Both revisions passed the dense and packed BF16 checks without an initial state and with a coherent FP32 prefill cache. The ten-item control group includes repeated checks of both fixed random-state inputs. Those repeated checks count once per layout in the table.

## Cost on the passing inputs

All four contracts passed before timing on 950PR with Triton-Ascend 3.6.0. Each cell shows the PR head followed by the control. These are pooled medians in microseconds over two rounds of 30 synchronized calls per side, with five warmups per round and reversed order in round two. The training column includes forward and backward. No failed stress cases were timed.

| State origin | Layout | Forward | Training |
| --- | --- | ---: | ---: |
| None | Dense | 540.68 → 550.62 (+1.84%) | 1889.00 → 1874.36 (−0.77%) |
| None | Packed | 1138.93 → 1154.51 (+1.37%) | 3507.74 → 3493.32 (−0.41%) |
| Prefill cache | Dense | 540.37 → 548.84 (+1.57%) | 1889.93 → 1888.84 (−0.06%) |
| Prefill cache | Packed | 1130.48 → 1192.21 (+5.46%) | 3624.65 → 3788.90 (+4.53%) |

The control added 32 KiB to the measured incremental forward allocation peak in all four cases. Training peaks were unchanged. Each peak is the maximum allocated bytes during a call minus the live allocation before that call, with results retained through measurement. All six readings per workload and direction agreed on each side. The dense prefill training trace shows one additional cast. [Timing and profile details](timings.json) include individual round medians. These small single-device measurements do not establish the cost for other shapes or hardware.

## Recheck the records

Both environments used CANN 9.1.0, production dispatch, `FLA_CI_ENV=0` and IEEE FP32. Triton-Ascend 3.2.2 used torch-npu 2.9.0.post6 on 950PR. Triton-Ascend 3.6.0 used torch-npu 2.10.0.post7.

Run this from a writable directory with Python 3.10+ and a local Git checkout containing the PR commit. The verifier uses the standard library, checks the source and the displayed diff against both manifests and replays the recorded gates. It reads the receipts in a temporary directory and never runs code from the data archives.

```sh
python3 -B validation/gsa-bf16-softmax-20261218/verify_results.py --repo .
```

| Raw export | Contents |
| --- | --- |
| [Fixed 3.6.0 control](score-control-950-36.tar.gz) | Source manifest, tested wrapper, launch script, tests and diagnostics |
| [3.2.2 comparison and both ordinary suites](score-matrix-950.tar.gz) | Separate processes for the fixed comparison and full GSA runs |
| [Additional state seeds](score-seeds-950.tar.gz) | Both negative exits, 64 case reports, XML and the exact test method |
| [Timing, fixtures and traces](score-perf-950.tar.gz) | PR and control inputs, per-call samples, allocator readings and PipeUtilization CSVs |

The [standalone methods](methods/) supply the three projection test modules used by the launch scripts. [Ordinary PR test IDs](ordinary-gsa.xml.gz) bind the control suite comparison to the recorded 3.2.2 run. A successful replay confirms the reported failures as well as the passes.
