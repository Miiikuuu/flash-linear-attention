#!/usr/bin/env bash
set -euo pipefail
r=/workspace/gsa-1986-review-20261210
p="$r/rounding-20261211/alloc"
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
    timeout --signal=TERM --kill-after=20s 7200 "$r/env-task/bin/python" -m pytest "$@" -q -ra --junitxml="$p/gate-records/$label.xml" > "$p/gate-records/$label.log" 2>&1
    result=$?
    set -e
    printf '%s\n' "$result" > "$p/gate-records/$label.exit"
    return "$result"
}
cd "$p/baseline"
export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
run baseline-empty tests/ops/common/test_chunk_h.py -k test_chunk_state_empty
cd "$p/allocation"
export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
run allocation-states tests/ops/common/test_chunk_h.py
run allocation-gsa tests/ops/test_gsa.py
printf 'finished\n' > "$p/gate-records/finished"
