#!/usr/bin/env bash
set -euo pipefail
r=$1
while [ ! -f "$r/records/finished" ]; do sleep 10; done
if [ "$(cat "$r/records/gsa-full.exit")" != 124 ]; then
    printf 'No timeout retry required.\n'
    exit 0
fi
mkdir -p "$r/cold-budget-records"
for f in "$r"/records/gsa-full*; do mv "$f" "$r/cold-budget-records/"; done
source "$r/task-cann-env-v5.sh" "$r"
py="$r/env-task/bin/python"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export MAX_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$r/final:$r/env-task/lib/python3.12/site-packages:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
export TRITON_CACHE_DIR="$r/triton-cache" TMPDIR="$r/tmp" COMPLETION_MODE=legacy-a2
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
cd "$r/final"
printf '%q ' timeout --signal=TERM --kill-after=20s 10800 "$py" -m pytest tests/ops/test_gsa.py -q -ra --junitxml="$r/records/gsa-full.xml" > "$r/records/gsa-full-command.txt"
printf '\n' >> "$r/records/gsa-full-command.txt"
set +e
timeout --signal=TERM --kill-after=20s 10800 "$py" -m pytest tests/ops/test_gsa.py -q -ra --junitxml="$r/records/gsa-full.xml" > "$r/records/gsa-full.log" 2>&1
result=$?
set -e
printf '%s\n' "$result" > "$r/records/gsa-full.exit"
printf 'GSA timeout retry completed, exit=%s\n' "$result"
exit "$result"
