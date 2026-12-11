#!/usr/bin/env bash
set -euo pipefail
r=/workspace/gsa-1808-a3-20261204-v6
p="$r/optimization-20261211/alloc"
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export MAX_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$p/tmp" TRITON_CACHE_DIR="$r/triton-cache"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
mkdir -p "$TMPDIR" "$p/gate-records"
run() {
    label=$1
    shift
    set +e
    timeout --signal=TERM --kill-after=20s 3600 "$r/env-task/bin/python" -m pytest "$@" -q -ra --junitxml="$p/gate-records/$label.xml" > "$p/gate-records/$label.log" 2>&1
    result=$?
    set -e
    printf '%s\n' "$result" > "$p/gate-records/$label.exit"
    return "$result"
}
for snapshot in forward-allocation; do
    cd "$p/$snapshot"
    export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
    if [ "$snapshot" = baseline ]; then
        run baseline-empty tests/ops/common/test_chunk_h.py -k test_chunk_state_empty
    else
        run forward-allocation-states-gla tests/ops/common/test_chunk_h.py tests/ops/test_gla.py
    fi
done
printf 'finished\n' > "$p/gate-records/forward-finished"
