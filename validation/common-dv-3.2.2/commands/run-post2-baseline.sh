#!/usr/bin/env bash
set -uo pipefail
r=/workspace/gsa-1808-20261203-r2
probe=$r/review-p1-1985
source "$r/task-cann-env-v5.sh" "$r"
export ASCEND_RT_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$probe/compiler-3.2.2.post2:$r/baseline-main"
export TRITON_CACHE_DIR="$probe/cache-post2-full"
cd "$r/baseline-main"
"$r/env-task/bin/python" -c 'import importlib.metadata,triton,torch;print(importlib.metadata.version("triton-ascend"),triton.__file__,torch.npu.get_device_name(0))' > "$probe/post2-baseline-environment.log" 2>&1
timeout --signal=TERM --kill-after=15s 600 "$r/env-task/bin/python" -m pytest tests/ops/common/test_chunk_o.py -q -ra --junitxml="$probe/post2-baseline-common-dv.xml" > "$probe/post2-baseline-common-dv.log" 2>&1
printf '%s\n' "$?" > "$probe/post2-baseline-common-dv.exit"
