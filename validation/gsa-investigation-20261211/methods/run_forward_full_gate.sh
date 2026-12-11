#!/usr/bin/env bash
set -euo pipefail
r=$1
p=$2
py=$3
compiler=$4
cache=$5
mode=$6
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export MAX_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$p/tmp" TRITON_CACHE_DIR="$cache"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
mkdir -p "$TMPDIR" "$p/final-records"
cd "$p/forward-allocation"
export PYTHONPATH="$PWD:$compiler:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
"$py" "$p/capture_environment.py" ee50febd1d4d11bbb7bea7557c77a2437be47be7 > "$p/final-records/environment.json" 2> "$p/final-records/environment.err"
if [ "$mode" = pinned ]; then
    "$py" -m pip check > "$p/final-records/pip-check.log" 2>&1
fi
run() {
    label=$1
    shift
    printf '%q ' "$py" -m pytest "$@" > "$p/final-records/$label-command.txt"
    printf '\n' >> "$p/final-records/$label-command.txt"
    set +e
    timeout --signal=TERM --kill-after=20s 7200 "$py" -m pytest "$@" -q -ra --junitxml="$p/final-records/$label.xml" > "$p/final-records/$label.log" 2>&1
    result=$?
    set -e
    printf '%s\n' "$result" > "$p/final-records/$label.exit"
    return "$result"
}
run states tests/ops/common/test_chunk_h.py
run gla tests/ops/test_gla.py
run gsa tests/ops/test_gsa.py
cd "$p/integration"
export PYTHONPATH="$PWD:$compiler:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
"$py" "$p/capture_environment.py" 417a1c81c7bd1bc15179c8a538cd1cfdbcded27d > "$p/final-records/integration-environment.json" 2> "$p/final-records/integration-environment.err"
run integration tests/ops/common/test_chunk_o.py tests/ops/test_gsa.py -k 'chunk_bwd_dv or chunk_stages'
run callers tests/ops/test_simple_gla.py tests/ops/test_retention.py tests/ops/test_linear_attn.py -k test_chunk
printf 'finished\n' > "$p/final-records/finished"
