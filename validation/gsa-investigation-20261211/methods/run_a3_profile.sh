#!/usr/bin/env bash
set -euo pipefail
r=/workspace/gsa-1808-a3-20261204-v6
p="$r/optimization-20261211"
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export MAX_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$p/tmp" TRITON_CACHE_DIR="$r/triton-cache"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
mkdir -p "$TMPDIR"
cd "$r/review-1986-20261210/current/final"
export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
set +e
timeout --signal=TERM --kill-after=20s 1800 "$r/env-task/bin/python" \
    .agents/skills/fla-ascend-performance/scripts/profile_npu.py \
    --name gla-fp32-baseline --out-dir "$p/profile" --metrics PipeUtilization \
    --analyze --exec-file "$p/profile_gla_workload.py" > "$p/profile.log" 2>&1
result=$?
set -e
printf '%s\n' "$result" > "$p/profile.exit"
exit "$result"
