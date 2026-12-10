#!/usr/bin/env bash
set -euo pipefail
r=$1
p="$r/review-1986-20261210/current"
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
export PYTHONPATH="$r/review-p1-1985/compiler-3.2.2.post2:$p/final:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
export TRITON_CACHE_DIR="$r/triton-cache" TMPDIR="$p/tmp"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
while [ ! -f "$p/integration-records/check.exit" ]; do sleep 5; done
[ "$(cat "$p/integration-records/check.exit")" = 0 ]
mkdir -p "$p/post2-records"
cd "$p/final"
"$r/env-task/bin/python" - <<'PY' > "$p/post2-records/environment.json"
import dataclasses,importlib.metadata,json,triton,torch
from fla.ops.gla.backends.triton_ascend import GLA_DQK_INTRA_COMPILE_KWARGS
from fla.utils.env import TRITON_ASCEND_LEGACY_DYNAMIC_CV
from triton.backends.ascend.compiler import NPUOptions
version=importlib.metadata.version('triton-ascend')
assert version=='3.2.2.post2' and TRITON_ASCEND_LEGACY_DYNAMIC_CV
assert GLA_DQK_INTRA_COMPILE_KWARGS['enable_dynamic_cv_pipeline'] is False
print(json.dumps({'device':torch.npu.get_device_name(0),'distribution':version,'triton_module':triton.__file__,'module_version':triton.__version__,'default':NPUOptions.__dataclass_fields__['enable_dynamic_cv_pipeline'].default,'legacy_guard':TRITON_ASCEND_LEGACY_DYNAMIC_CV,'effective_kwargs':GLA_DQK_INTRA_COMPILE_KWARGS},indent=2))
PY
set +e
timeout --signal=TERM --kill-after=20s 600 "$r/env-task/bin/python" -m pytest tests/ops/test_gla.py -k 'test_chunk_asymmetric_tail or test_gla_dv_packed_poisoned_tail' -q -ra --junitxml="$p/post2-records/check.xml" > "$p/post2-records/check.log" 2>&1
result=$?
printf '%s\n' "$result" > "$p/post2-records/check.exit"
exit "$result"
