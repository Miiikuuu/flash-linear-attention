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
for snapshot in bf16-control scale-order; do
    cd "$p/$snapshot"
    export PYTHONPATH="$PWD${compiler:+:$compiler}:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
    "$py" - "$snapshot" <<'PY' > "$p/records/$snapshot-environment.json" 2> "$p/records/$snapshot-environment.err"
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
import fla
import torch
from fla.utils import IS_NPU
assert IS_NPU and torch.npu.is_available()
assert Path(fla.__file__).resolve().parents[1] == Path.cwd()
paths = ['fla/ops/gsa/chunk_fwd.py', 'fla/ops/gsa/chunk_bwd.py', 'tests/ops/test_gsa.py', 'tests/conftest.py']
print(json.dumps({'snapshot': sys.argv[1], 'device': torch.npu.get_device_name(0), 'fla': fla.__file__,
                  'versions': {n: importlib.metadata.version(n) for n in ['torch', 'torch-npu', 'triton-ascend']},
                  'flags': {n: os.environ.get(n) for n in ['FLA_CI_ENV', 'TRITON_F32_DEFAULT', 'TRITON_INTERPRET',
                            'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN']},
                  'source_sha256': {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in paths}}, indent=2))
PY
    args=(tests/ops/test_gsa.py -k '(bfloat16 or bf16) and (test_chunk or test_additive_gate)' -q -ra -o faulthandler_timeout=120 --junitxml="$p/records/$snapshot.xml")
    printf '%q ' "$py" -m pytest "${args[@]}" > "$p/records/$snapshot-command.txt"
    printf '\n' >> "$p/records/$snapshot-command.txt"
    set +e
    timeout --signal=TERM --kill-after=20s 480 "$py" -m pytest "${args[@]}" > "$p/records/$snapshot.log" 2>&1
    result=$?
    set -e
    printf '%s\n' "$result" > "$p/records/$snapshot.exit"
done
if [ "$(cat "$p/records/scale-order.exit")" = 0 ]; then
    cd "$p/scale-order"
    set +e
    timeout --signal=TERM --kill-after=20s 900 "$py" -m pytest tests/ops/test_gsa.py -q -ra -o faulthandler_timeout=120 --junitxml="$p/records/scale-order-full.xml" > "$p/records/scale-order-full.log" 2>&1
    result=$?
    set -e
    printf '%s\n' "$result" > "$p/records/scale-order-full.exit"
fi
printf 'finished\n' > "$p/records/finished"
