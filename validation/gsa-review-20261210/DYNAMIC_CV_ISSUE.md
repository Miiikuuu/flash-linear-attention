### Describe the bug

On Ascend950PR_9579, compiling FLA's `chunk_gla_bwd_kernel_intra_npu` with DynamicCV enabled does not complete within the measured limits. Disabling only `enable_dynamic_cv_pipeline`, while retaining the normal shared compile options, permits the unchanged reference comparisons to pass.

This was isolated while addressing [FLA #1986](https://github.com/fla-org/flash-linear-attention/pull/1986#discussion_r4870606628). The observed phase is `ttir_to_linalg` / `pm.run(mod)`; the exact faulty pass and a fix/backport have not been identified. This report does not establish identity with other DynamicCV defects.

### Reproducer

Use an isolated checkout of [FLA 8dfe0742](https://github.com/Miiikuuu/flash-linear-attention/commit/8dfe0742d4fc314ab96f571190eae8796b740d08), activate the stated NPU runtime, and change the intra-dq/k launch only:

```python
from pathlib import Path

p = Path('fla/ops/gla/backends/triton_ascend.py')
text = p.read_text()
old = "compile_kwargs={'enable_dynamic_cv_pipeline': False},"
assert text.count(old) == 1
p.write_text(text.replace(old, "compile_kwargs=GLA_COMPILE_KWARGS,"))
```

```bash
FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee \
timeout --signal=TERM --kill-after=20s 360 python -m pytest -s -q \
 'tests/ops/test_gla.py::test_chunk_asymmetric_tail[dtype0-False-32-48]'
```

The workload is dense FP32, B=2, T=65, H=2, K=32, V=48, chunk size 64, key-first state, with all output/state/gradient comparisons at the existing tolerances and normal NaN poisoning. Backend dispatch and autotuning remain enabled.

For the control, replace that one launch option with:

```python
compile_kwargs={**GLA_COMPILE_KWARGS, 'enable_dynamic_cv_pipeline': False},
```

No tensor arithmetic or reference assertion changes are needed.

### Observed compiler comparison

Same physical 950PR and retained torch/CANN runtime, using separately installed official compiler distributions:

| Distribution | DynamicCV default | Explicit opt-out |
| --- | --- | --- |
| 3.2.2 | timed out after 360 seconds, exit 124 | 7 focused dense/packed reference cases passed in 36.90 seconds |
| 3.2.2.post2 | the first reference case timed out after 150 seconds, exit 124 | the same 7 reference cases passed in 155.32 seconds |

The seven-case control adds the remaining asymmetric/state-layout/dtype cases and three packed poisoned-tail dv controls. Both wheels expose a launchable `NPUOptions.enable_dynamic_cv_pipeline` field with default `True` on this target. Shared options are `multibuffer=False` and `set_workspace_multibuffer=1`.

Repeated faulthandler snapshots of the 3.2.2 run locate the compilation worker at:

```text
triton/backends/ascend/compiler.py:247 in ttir_to_linalg  # pm.run(mod)
triton/compiler/compiler.py in compile
fla/utils/ascend_ub_manager.py in _launch_grid_chunked_recursive
fla/ops/gla/backends/triton_ascend.py in chunk_gla_bwd_dqk_intra_npu
```

The limit exits establish non-completion within those budgets, not proof of an infinite loop. No first-fixed compiler release is known. These are controlled compiler comparisons, not complete qualification of the vendor-recommended software stacks for every distribution.

### Environment

- Ascend950PR_9579, x86_64; driver 25.7.rc1.10.
- Isolated CANN 9.1.0; Python 3.12.16.
- torch 2.9.0+cpu; genuine vendor torch-npu 2.9.0.post6.
- Triton-Ascend distributions 3.2.2 and 3.2.2.post2, selected in separate processes; no replacement of the existing runtime.
- `FLA_CI_ENV=0`, IEEE FP32, no interpreter or disabled-dispatch/varlen override.



### Newer compiler control (2026-12-10)

A separately installed vendor `triton-ascend==3.6.0` wheel, with the same Torch 2.9/CANN 9.1 runtime and no FLA DynamicCV override, passes all seven focused GLA cases in 160.69 s. An initial single-case cold-cache probe passes in 40.13 s. The final scoped guard also passes all seven on 3.2.2.post2 in 109.54 s. This is a controlled compiler comparison, not qualification of the repository's complete Torch 2.10/torch-npu 2.10.post7 CI stack. The 3.6.0 allocator-query fallback/deprecation warnings are preserved in the evidence.

The earliest fixed release remains unknown. The FLA guard is bounded by the last characterized affected build (inclusive post2); no claim is made that post3 or any intermediate untested release is fixed. The intra-dq/k kernel has no autotune configuration list to prune; no safe shape boundary is established.

3.2.2 is the oldest deployed build characterized in this task, not a claim about the first affected release; earlier builds are uncharacterized.
