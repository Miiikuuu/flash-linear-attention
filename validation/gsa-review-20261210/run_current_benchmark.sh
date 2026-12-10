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
while [ ! -f "$p/final-records/finished" ] && [ ! -f "$p/final-records/stopped" ]; do sleep 5; done
for group in states gla-probe gla-full gsa-full; do [ "$(cat "$p/final-records/$group.exit")" = 0 ]; done
mkdir -p "$p/benchmark-records"
cp "$p/final/tests/ops/common/test_chunk_h.py" "$p/before/tests/ops/common/test_chunk_h.py"
export PYTHONPATH="$p/before:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
cd "$p/before"
set +e
timeout --signal=TERM --kill-after=20s 1200 "$r/env-task/bin/python" -m pytest tests/ops/test_gla.py tests/ops/common/test_gla_dv.py tests/ops/common/test_chunk_h.py -q -ra --junitxml="$p/benchmark-records/baseline-gate.xml" > "$p/benchmark-records/baseline-gate.log" 2>&1
result=$?
set -e
printf '%s\n' "$result" > "$p/benchmark-records/baseline-gate.exit"
[ "$result" = 0 ] || exit "$result"
for snapshot in before final; do
 export PYTHONPATH="$p/$snapshot:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
 cd "$p/$snapshot"
 set +e
 timeout --signal=TERM --kill-after=20s 600 "$r/env-task/bin/python" "$p/benchmark_review.py" "$p" "$snapshot" > "$p/benchmark-records/$snapshot.log" 2>&1
 result=$?
 set -e
 printf '%s\n' "$result" > "$p/benchmark-records/$snapshot.exit"
 [ "$result" = 0 ] || exit "$result"
done
