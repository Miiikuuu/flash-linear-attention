#!/usr/bin/env bash
set -uo pipefail
r=$1
device=${2:-0}
p="$r/review-1986-20261210/current"
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES="$device"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
export PYTHONPATH="$p/final:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
export TRITON_CACHE_DIR="$r/triton-cache" TMPDIR="$p/tmp"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
mkdir -p "$p/final-records" "$TMPDIR"
while [ ! -f "$r/review-1986-20261210/final-records/finished" ] && [ ! -f "$r/review-1986-20261210/final-records/stopped" ]; do sleep 5; done
cd "$p/final" || exit 1
"$r/env-task/bin/python" - <<'PY' > "$p/final-records/environment.json" 2> "$p/final-records/environment.err"
import dataclasses, hashlib, importlib.metadata, json, os
from pathlib import Path
import torch, triton, fla
from triton.backends.ascend.compiler import NPUOptions
from fla.ops.gla.backends.triton_ascend import GLA_COMPILE_KWARGS, GLA_DQK_INTRA_COMPILE_KWARGS
from fla.utils.env import TRITON_ASCEND_LEGACY_DYNAMIC_CV
paths=['fla/ops/common/backends/triton_ascend/chunk_h.py','fla/ops/gla/backends/triton_ascend.py','fla/ops/gsa/chunk_fwd.py','fla/ops/gsa/chunk_bwd.py','tests/conftest.py','tests/ops/common/test_chunk_h.py','tests/ops/test_gsa.py','tests/ops/test_gla.py','fla/utils/env.py','fla/utils/hardware.py','fla/utils/__init__.py']
field=NPUOptions.__dataclass_fields__.get('enable_dynamic_cv_pipeline')
print(json.dumps({'device':torch.npu.get_device_name(0),'fla':fla.__file__,
 'packages':{n:importlib.metadata.version(n) for n in ['torch','torch-npu','triton-ascend']},
 'source_sha256':{n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in paths},
 'dynamic_cv_option':None if field is None else {'init':field.init,'default':str(field.default)},
 'gla_compile_kwargs':GLA_COMPILE_KWARGS,'intra_dqk_compile_kwargs':GLA_DQK_INTRA_COMPILE_KWARGS,'legacy_version_guard':TRITON_ASCEND_LEGACY_DYNAMIC_CV,'source_revision':'b6ed1da8b070817bcae3841a46a6513218116465',
 'flags':{n:os.environ.get(n) for n in ['FLA_CI_ENV','TRITON_F32_DEFAULT','TRITON_INTERPRET','FLA_DISABLE_BACKEND_DISPATCH','ASCEND_RT_VISIBLE_DEVICES']}},indent=2))
PY
run() {
  label=$1
  limit=$2
  shift 2
  printf '%q ' "$r/env-task/bin/python" -m pytest "$@" > "$p/final-records/$label-command.txt"
  printf '\n' >> "$p/final-records/$label-command.txt"
  timeout --signal=TERM --kill-after=20s "$limit" "$r/env-task/bin/python" -m pytest "$@" -q -ra --junitxml="$p/final-records/$label.xml" > "$p/final-records/$label.log" 2>&1
  result=$?
  printf '%s\n' "$result" > "$p/final-records/$label.exit"
  return "$result"
}
run states 600 tests/ops/common/test_chunk_h.py || true
if ! run gla-probe 360 tests/ops/test_gla.py -k 'test_chunk_asymmetric_tail or test_gla_dv_packed_poisoned_tail'; then
  printf 'GLA probe failed; broader run stopped.\n' > "$p/final-records/stopped"
  exit 1
fi
run gla-full 1200 tests/ops/test_gla.py || true
run gsa-full 1800 tests/ops/test_gsa.py || true
printf 'finished\n' > "$p/final-records/finished"
