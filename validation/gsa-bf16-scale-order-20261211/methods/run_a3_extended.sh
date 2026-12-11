#!/usr/bin/env bash
set -euo pipefail
r=/workspace/gsa-1808-a3-20261204-v6
p="$r/bf16-scale-order-20261211"
while [ ! -f "$p/records/finished" ]; do sleep 5; done
[ "$(cat "$p/records/scale-order-full.exit")" = 0 ]
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export MAX_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$p/tmp" TRITON_CACHE_DIR="$r/triton-cache"
export PATH="$task_sdk/tools/profiler/bin:$PATH"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
for snapshot in baseline scale-order; do
    cd "$p/$snapshot"
    export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
    set +e
    timeout --signal=TERM --kill-after=20s 600 "$r/env-task/bin/python" "$p/extra_bf16_cases_v2.py" "$p/records" "$snapshot" > "$p/records/$snapshot-extra-v2.log" 2>&1
    result=$?
    set -e
    printf '%s\n' "$result" > "$p/records/$snapshot-extra-v2.exit"
done
for spec in baseline:baseline-r1 scale-order:scale-order-r1 scale-order:scale-order-r2 baseline:baseline-r2; do
    snapshot=${spec%%:*}
    label=${spec#*:}
    cd "$p/$snapshot"
    export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
    set +e
    timeout --signal=TERM --kill-after=20s 180 "$r/env-task/bin/python" "$p/measure_fusion_trace.py" "$p" "$snapshot" "$label" > "$p/records/$label-measure.log" 2>&1
    result=$?
    set -e
    printf '%s\n' "$result" > "$p/records/$label-measure.exit"
    [ "$result" = 0 ] || exit "$result"
done
export FUSION_ROOT="$p"
for snapshot in baseline scale-order; do
    cd "$p/$snapshot"
    export FUSION_SNAPSHOT="$snapshot"
    export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
    set +e
    timeout --signal=TERM --kill-after=20s 600 "$r/env-task/bin/python" .agents/skills/fla-ascend-performance/scripts/profile_npu.py --name "$snapshot-scale-order" --out-dir "$p/profile" --metrics PipeUtilization --analyze --exec-file "$p/profile_fusion_workload_v2.py" > "$p/records/$snapshot-profile.log" 2>&1
    result=$?
    set -e
    printf '%s\n' "$result" > "$p/records/$snapshot-profile.exit"
done
printf 'finished\n' > "$p/records/extended-finished"
