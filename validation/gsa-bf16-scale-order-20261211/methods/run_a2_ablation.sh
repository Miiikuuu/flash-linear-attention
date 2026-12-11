#!/usr/bin/env bash
set -euo pipefail
r=$1
p=$2
py=${3:-"$r/env-task/bin/python"}
compiler=${4:-}
cache=${5:-"$r/triton-cache"}
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export MAX_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$p/tmp" TRITON_CACHE_DIR="$cache"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
mkdir -p "$TMPDIR" "$p/records"
while [ ! -f "$p/integration-records/check.exit" ]; do sleep 5; done
[ "$(cat "$p/integration-records/check.exit")" = 0 ]
for snapshot in ablation-fwd-only ablation-bwd-only; do
    cd "$p/$snapshot"
    export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
    "$py" - "$snapshot" <<'SOURCE' > "$p/records/$snapshot-environment.json"
import hashlib,json,os,sys
from pathlib import Path
import torch
from fla.utils import IS_NPU
assert IS_NPU and torch.npu.is_available() and os.environ['FLA_CI_ENV']=='0'
paths=['fla/ops/gsa/chunk_fwd.py','fla/ops/gsa/chunk_bwd.py','tests/ops/test_gsa.py','tests/conftest.py']
print(json.dumps({'snapshot':sys.argv[1],'device':torch.npu.get_device_name(0),'source_sha256':{f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in paths}},indent=2))
SOURCE
    set +e
    timeout --signal=TERM --kill-after=20s 240 "$py" -m pytest tests/ops/test_gsa.py -k 'test_chunk and not varlen and bfloat16' -q -ra -o faulthandler_timeout=120 --junitxml="$p/records/$snapshot.xml" > "$p/records/$snapshot.log" 2>&1
    result=$?
    set -e
    printf '%s\n' "$result" > "$p/records/$snapshot.exit"
done
printf 'finished\n' > "$p/records/ablation-finished"
