# GSA BF16 precision comparison, December 16, 2026

This addresses the [numerical comparison requested in RFC #1984](https://github.com/fla-org/flash-linear-attention/issues/1984#issuecomment-7761994378). The same exported A2 inputs also fail the original BF16-storage CUDA path. The evidence therefore does **not** establish an Ascend-specific inability to use BF16 inter-stage storage, or that an FP32 temporary is necessary only on Ascend.

The source base is PR #1986 head `b6ed1da8b070817bcae3841a46a6513218116465`. Only validation artifacts are added on this branch. Source variants below are independent diagnostic copies. The PR remains Draft, and none of these controls or prototype `311fbb22` is adopted into it.

## Public case and identical inputs

Every row uses the unchanged public `test_chunk` at B2/T65/H2/HQ2/D32/V48/M32, implicit gates, BF16, checkpoint 2, chunk size 64 and value-first initial/final states. The same nine output/state/gradient comparisons, tolerances, NaN allocation poisoning, `FLA_CI_ENV=0`, IEEE FP32 and normal backend dispatch remain active. The diagnostic records all assertions after the first failure and exits nonzero if any fail. A failure is not counted as a pass.

| Source and input dataset | `dq` relative RMS, official helper | `dq` max abs | Nine comparisons |
| --- | --- | --- | --- |
| CUDA original BF16 storage, CUDA-native seed 42 | 0.003873561052 | 0.003906250000 | all pass |
| A2 original BF16 storage, A2-native seed 42 | 0.005810300312 | 0.009277343750 | `dq`, `dhk0` fail |
| CUDA original BF16 storage, **exported A2 inputs** | 0.006242146956 | 0.008544921875 | `dq`, `dhk0` fail |
| A2 FP32-inter control, exported A2 inputs | 0.004102543125 | 0.003906250000 | all pass |
| CUDA FP32-inter diagnostic, exported A2 inputs | 0.004632536735 | 0.003906250000 | all pass |
| A2 BF16-storage prototype `311fbb22`, exported A2 inputs | 0.004298837055 | 0.003906250000 | all pass |

The `dq` threshold is the unchanged 0.005. The CUDA FP32 control changes only the host inter-buffer condition; it is a diagnostic, not a proposed CUDA change. Equal seeds on different accelerators generate different tensors. The original CUDA seed-42 pass cannot be substituted for a same-input comparison.

The [A2 input bundle](data/inputs-A2.pt), including `q/k/v/s`, initial states and all upstream gradients, is SHA256 `344b8d3f68fecfd3d2b7b3c1bba9bb5f376ac780e695718a10152b723b51bd51`. All replay reports identify this exact supplied file. The independent [CUDA-native input bundle](data/inputs-CUDA-native-seed42.pt) is also retained. [Case reports and complete public/reference tensors](cases) expose every comparison, including the previously unvisited `dhk0` failure after the first `dq` assertion.

A2 uses Torch 2.9.0+cpu, torch-npu 2.9.0 and Triton-Ascend 3.2.2 on Ascend910B4, with the task's isolated CANN 9.1 SDK. CUDA uses Torch 2.11.0+cu130, Triton 3.6.0, IEEE Triton FP32 and disabled Torch TF32 on the RTX 4060 Laptop GPU, driver 620.73.04. These are local author measurements, not H100 or upstream CI results.

## Where the backends diverge

The instrumented runs match all 18 original public/reference tensors bitwise for each of the five original/captured pairs. Their FP32-output inter-kernel diagnostic relaunches round back to the actual BF16 outputs bitwise. Relaunching changes store dtypes, so these are controlled observations rather than claims about an unmodified compiler's internal register values.

The full pipeline has identical raw q/k and BF16 normalized slots. Its cumulative gates differ by at most `4.291534423828125e-6`. The first chunk's initial state is identical. The carry into the second chunk already differs before the GSA inter launch: 1,661 BF16 state entries differ, with max abs 0.00390625. The original BF16 GSA A matrices are bitwise equal.

The [fixed-stage replays](replays) separate these effects:

| Controlled comparison | Result |
| --- | --- |
| Same exported q/k/h/g, A2 versus CUDA inter kernel | BF16 inter output and A are bitwise equal, with real or zero gates |
| Same q/k/h/g, FP32-output inter diagnostic | max abs `2.3841858e-7` for gated O; `4.7683716e-7` for A |
| Same q/k/h and zero gates, FP32 dot result | max abs `4.7683716e-7`; BF16 O/A still equal |
| CUDA inter, change only h from A2 to CUDA's original carry | 69 BF16 output entries differ, max abs 0.001953125 |
| CUDA inter, change only cumulative g to CUDA's original gates | 1 BF16 output entry differs, max abs `1.5258789e-5` |
| Same exported k/normalized-s/g/h0, original state kernels | FP32 carry max abs 0.002578794956; BF16 carry differs in 1,661 entries |
| Same state inputs, quantize A2's gated dot operands before its FP32 dot | FP32 carry max abs `1.7881393e-7`; 1 BF16 entry differs by `5.9604645e-8` |

The shared state implementations explain the last control. CUDA loads BF16 operands and rounds its gate-scaled value operand back to BF16 before the dot; the Ascend backend widens operands to FP32 and retains gate multiplication in FP32. **Both accumulate in FP32.** The diagnostic rounds the Ascend operands to their input dtype, then widens them again for the existing FP32 dot. It isolates operand rounding without requiring an Ascend BF16 dot. This source control is not adopted or qualified as a complete GSA fix.

The BF16 cast itself agrees between CPU, CUDA and A2 for the common FP32 values tested. Zero-gate state controls still retain small reduction differences and one rounding-boundary mismatch, so state equality is not claimed generally. The inter FP32 dot differences are consistent with backend reduction differences; no compiler defect, first affected build or fix release is inferred from them.

The exported native references differ slightly too: only nine `reference/dq` entries differ, max abs 0.0001220703125. Holding the saved A2 reference fixed for both outputs still yields FP64 diagnostic RMS 0.005802354617 for A2 and 0.006236920266 for CUDA. Thus the common-input failure is not explained away by using different native references. These auxiliary FP64 ratios do not replace the official helper or its tolerance.

This localizes backend differences before the inter BF16 store. It does not establish that one instruction explains the entire final `dq` error; backward state operand precision and subsequent rounding also differ. The unused poisoned entries of GLA's internal Av buffer are retained in raw tensors but excluded from numerical comparison. All reported public outputs, states and gradients are finite.

## Cost and design decision

The FP32-inter proposal allocates 33,280 additional logical bytes for this first-stage shape. The BF16-storage prototype changes two GSA files relative to `b6ed1da8` (183 insertions, 14 deletions). It includes query-scale splitting, recomputation, rounding compensation and an extra initial-value-state gradient pass using FP32 probabilities. That extra pass returns a per-chunk FP32 DH tensor with 49,152 logical bytes for this case. Retaining BF16 O/DV storage does not preserve all effective operand precision or remove the RFC requirement.

We also measured the **same initial-state-enabled case**, after three warmups, with three repeated allocator-peak samples per mode:

| A2 source | Forward incremental live peak | Forward + backward incremental live peak |
| --- | --- | --- |
| FP32-inter `b6ed1da8` | 1,312,768 bytes, all three samples | 1,346,560 bytes, all three samples |
| BF16-storage `311fbb22` | 1,312,768 bytes, all three samples | 1,346,560 bytes, all three samples |

These are Torch NPU allocator counts for retained returns, not total device/process HBM. The sources pass the unchanged poisoned reference gate before measurement. Equal whole-call peaks can coexist with different temporary lifetimes. Python factory traces are partial and are not used as a complete allocation inventory. No memory advantage is established here. The NPU was shared, so no comparative latency is claimed. Earlier A3 registry timings concern different, initial-state-free workloads and cannot price this extra state branch.

We therefore do not reject BF16 storage on grounds of impossibility or an unmeasured speed disadvantage. The pending decision is which numerical contract and implementation trade-off to adopt. The operand-rounding control explains the state difference; it has not been promoted as an alternative fix. The [December 11 four-environment prototype qualification](https://github.com/Miiikuuu/flash-linear-attention/blob/6d71e9bc47e100f6e8dd522935a5d3a60f3b6a4d/validation/gsa-bf16-range-20261211/README.md) retains its original scope. Its 119 passes and five original skips per environment do not imply a CUDA pass on these exported inputs.

## Verify and replay

```bash
# Standard-library integrity, source-variant and recorded-outcome checks
python validation/rfc-1984-20261216/verify.py
# CPU PyTorch: verify all exported tensor values and recompute summaries
python validation/rfc-1984-20261216/analyze.py --check
```

[summary.json](summary.json) maps claims to numbers. [source-variants.json](source-variants.json) binds the exact sources. [patches](patches) reproduce the controls from `b6ed1da8`; the prototype patch is the frozen `311fbb22` diff. Apply each in an isolated checkout, activate the appropriate accelerator runtime, set `PYTHONPATH` to that checkout, and run the [frozen methods](methods). Their `.txt` suffix preserves the executed bytes; Python accepts it. For example:

```bash
FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee python /path/to/proof/methods/probe_identical_case.py.txt \
  --label cuda-replay --inputs /path/to/proof/data/inputs-A2.pt --output /disk/cuda-replay
```

Use a new output directory and disk-backed TMPDIR/cache, keeping normal dispatch and NaN poisoning. Stage replays accept `data/stage-inputs.pt` and the same public input bundle. The stage bundle is a bitwise-verified subset of the original full A2 capture, so its container-file SHA differs while every consumed tensor is identical.

Public tensors are grouped by their semantic stage, with per-tensor dtype/shape/value hashes in each case's index. Original full capture file hashes remain in those indexes. The complete original captures, source snapshot, scripts, setup failures and resource-wait cancellation are retained in the [local archive seal](local-archive.json). No numerical failure or cancelled resource wait is retagged as a pass. [Original archive seals](original-seals.json), including the December 11 complete bundle, were rechecked unchanged. This supplement changes neither official assertions nor the original evidence.

A continuation mistakenly pointed three launches at existing result directories. The output-directory guard refused the launches and preserved tensors/reports, but launch sidecars were overwritten. [Those refused starts](history/protected-output-rejections) are retained as setup failures. Canonical records use fresh isolated confirmations: their reports and entire tensor files are byte-identical to the previous captures, with newly paired logs/resources/exits. The first provisional ZIP is an audit checkpoint; the final archive seal identifies the corrected bundle.
