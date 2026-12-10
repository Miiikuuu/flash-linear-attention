#!/usr/bin/env bash
set -euo pipefail
r=$1
p="$r/review-1986-20261210/current"
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
export PYTHONPATH="$p/compiler-3.6.0:$p/final:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
export TRITON_CACHE_DIR="$p/modern-triton-cache" TMPDIR="$p/tmp"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN

mkdir -p "$p/modern-early-records"
cd "$p/final"
"$r/env-task/bin/python" - <<'PY' > "$p/modern-early-records/environment.json"
import dataclasses,importlib.metadata,json,triton,torch
from fla.ops.gla.backends.triton_ascend import GLA_DQK_INTRA_COMPILE_KWARGS
from fla.utils.env import TRITON_ASCEND_LEGACY_DYNAMIC_CV
from triton.backends.ascend.compiler import NPUOptions
version=importlib.metadata.version('triton-ascend')
assert version=='3.6.0' and not TRITON_ASCEND_LEGACY_DYNAMIC_CV
assert 'enable_dynamic_cv_pipeline' not in GLA_DQK_INTRA_COMPILE_KWARGS
print(json.dumps({'device':torch.npu.get_device_name(0),'distribution':version,'triton_module':triton.__file__,'module_version':triton.__version__,'default':str(NPUOptions.__dataclass_fields__.get('enable_dynamic_cv_pipeline')),'legacy_guard':TRITON_ASCEND_LEGACY_DYNAMIC_CV,'effective_kwargs':GLA_DQK_INTRA_COMPILE_KWARGS},indent=2))
PY
set +e
timeout --signal=TERM --kill-after=20s 240 "$r/env-task/bin/python" -m pytest 'tests/ops/test_gla.py::test_chunk_asymmetric_tail[dtype0-False-32-48]' -q -ra --junitxml="$p/modern-early-records/check.xml" > "$p/modern-early-records/check.log" 2>&1
result=$?
printf '%s\n' "$result" > "$p/modern-early-records/check.exit"
exit "$result"
