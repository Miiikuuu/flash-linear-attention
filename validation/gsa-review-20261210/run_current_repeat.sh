#!/usr/bin/env bash
set -euo pipefail
r=$1
device=${2:-0}
p="$r/review-1986-20261210/current"
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES="$device"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
export TRITON_CACHE_DIR="$r/triton-cache" TMPDIR="$p/tmp"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
mkdir -p "$p/repeat-records"
index=0
for snapshot in before final final before; do
 index=$((index+1))
 label="round-$index-$snapshot"
 export PYTHONPATH="$p/$snapshot:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
 cd "$p/$snapshot"
 set +e
 timeout --signal=TERM --kill-after=20s 600 "$r/env-task/bin/python" "$p/benchmark_repeat.py" "$p" "$snapshot" "$label" > "$p/repeat-records/$label.log" 2>&1
 result=$?
 set -e
 printf '%s\n' "$result" > "$p/repeat-records/$label.exit"
 [ "$result" = 0 ] || exit "$result"
done
