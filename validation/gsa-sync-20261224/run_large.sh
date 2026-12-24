#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
r=$1
sdk=$2
sentinel=$3
while [[ ! -f "$r/$sentinel" ]]; do sleep 10; done
[[ $(cat "$r/$sentinel") == 0 ]]
source "$sdk/task-cann-env-v5.sh" "$sdk"
py="/workspace/gsa-1986-main-sync-20261218/env-ci/bin/python"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export MAX_JOBS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$r/tmp" TRITON_CACHE_DIR="/workspace/gsa-pr1986-20261223-v1/triton-cache"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN ASCEND_LAUNCH_BLOCKING
records="$r/original-large-records"
mkdir "$records"
cd "$r/candidate"
export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
"$py" "$r/run_with_disk_budget_v2.py" --report "$records/tests-budget.json" --timeout 10800 --compiler-rss-gib 20 -- "$py" "$r/check_original_large.py" --manifest "$r/candidate-manifest.json" --report "$records/environment.json" tests/ops/test_gsa.py -v -ra --junitxml="$records/tests.xml" > "$records/tests.log" 2>&1
printf '0\n' > "$records/tests.exit"
