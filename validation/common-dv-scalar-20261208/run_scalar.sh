#!/usr/bin/env bash
set -uo pipefail
task_root=$1
platform=$2
review_root="$task_root/review-1985-20261208"
source "$task_root/task-cann-env-v5.sh" "$task_root"
export LC_ALL=C.UTF-8
export ASCEND_RT_VISIBLE_DEVICES=${3:-0}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
mkdir -p "$review_root/records" "$review_root/tmp"
export TMPDIR="$review_root/tmp"
export TRITON_CACHE_DIR="$task_root/triton-cache"
unset FLA_DISABLE_BACKEND_DISPATCH FLA_USE_FAST_OPS
# The base receives only the byte-identical new regression harness, not production changes.
mkdir -p "$review_root/base/tests/ops/common"
cp "$review_root/candidate/tests/ops/common/test_chunk_o.py" "$review_root/base/tests/ops/common/test_chunk_o.py"
for snapshot in candidate base; do
  export PYTHONPATH="$review_root/$snapshot:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
  cd "$review_root/$snapshot" || exit 1
  "$task_root/env-task/bin/python" - <<'PY' > "$review_root/records/$snapshot-environment.json" 2> "$review_root/records/$snapshot-environment.err"
import hashlib, importlib.metadata, json, os
from pathlib import Path
import torch, triton, fla, fla.utils as u
paths=['fla/ops/common/backends/triton_ascend/chunk_o.py','fla/utils/env.py','fla/utils/hardware.py','tests/conftest.py','tests/ops/common/test_chunk_o.py']
print(json.dumps({'cwd':str(Path.cwd()),'fla_module':fla.__file__,
 'packages':{n:importlib.metadata.version(n) for n in ['torch','torch-npu','triton-ascend']},
 'device':torch.npu.get_device_name(0),'triton_path':triton.__file__,
 'source_sha256':{n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in paths},
 'guard_flags':{n:getattr(u,n,None) for n in ['IS_ASCEND_950PR','TRITON_ASCEND_ABOVE_3_2_2','TRITON_ASCEND_ABOVE_3_2_2_POST2']},
 'runtime_flags':{n:os.environ.get(n) for n in ['FLA_CI_ENV','TRITON_F32_DEFAULT','TRITON_INTERPRET','FLA_DISABLE_BACKEND_DISPATCH','ASCEND_RT_VISIBLE_DEVICES']}},indent=2))
PY
  timeout --signal=TERM --kill-after=20s 900 "$task_root/env-task/bin/python" -m pytest tests/ops/common/test_chunk_o.py -q -ra --junitxml="$review_root/records/$snapshot-direct.xml" > "$review_root/records/$snapshot-direct.log" 2>&1
  gate_exit=$?
  printf '%s\n' "$gate_exit" > "$review_root/records/$snapshot-direct.exit"
  if [[ $gate_exit == 0 ]]; then
    timeout --signal=TERM --kill-after=20s 300 "$task_root/env-task/bin/python" "$review_root/benchmark_scalar_dv.py" --root "$review_root" --snapshot "$snapshot" > "$review_root/records/$snapshot-benchmark.log" 2>&1
    printf '%s\n' "$?" > "$review_root/records/$snapshot-benchmark.exit"
  else
    printf '%s\n' 'Not timed: complete common-dv correctness gate failed.' > "$review_root/records/$snapshot-benchmark-not-run.txt"
  fi
done
printf '%s\n' "$platform finished" > "$review_root/records/finished"
