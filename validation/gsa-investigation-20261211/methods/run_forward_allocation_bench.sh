#!/usr/bin/env bash
set -euo pipefail
r=/workspace/gsa-1808-a3-20261204-v6
p="$r/optimization-20261211/alloc"
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export MAX_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$p/tmp" TRITON_CACHE_DIR="$r/triton-cache"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
mkdir -p "$TMPDIR" "$p/benchmark-records"
[ "$(cat "$p/gate-records/forward-allocation-states-gla.exit")" = 0 ]
for spec in baseline:forward-baseline-r1 forward-allocation:forward-candidate-r1 forward-allocation:forward-candidate-r2 baseline:forward-baseline-r2 baseline:forward-baseline-r3 forward-allocation:forward-candidate-r3 forward-allocation:forward-candidate-r4 baseline:forward-baseline-r4; do
    snapshot=${spec%%:*}
    label=${spec#*:}
    cd "$p/$snapshot"
    export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
    set +e
    timeout --signal=TERM --kill-after=20s 2400 "$r/env-task/bin/python" "$p/benchmark_forward_allocation.py" "$p" "$snapshot" "$label" > "$p/benchmark-records/$label.log" 2>&1
    result=$?
    set -e
    printf '%s\n' "$result" > "$p/benchmark-records/$label.exit"
    [ "$result" = 0 ] || exit "$result"
done
printf 'finished\n' > "$p/benchmark-records/forward-finished"
