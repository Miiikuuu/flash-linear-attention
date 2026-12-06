#!/usr/bin/env bash
set -uo pipefail
r=$1
p=$r/review-p1-1985
compiler=${2:-3.2.2}
source "$r/task-cann-env-v5.sh" "$r"
export ASCEND_RT_VISIBLE_DEVICES=${GSA_TEST_DEVICE:-0}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$p/compiler-$compiler:$p/candidate"
export TRITON_CACHE_DIR="$p/cache-regression-$compiler"
export GSA_VALIDATION_PATCH="$p/p1-update.patch"
cd "$p/candidate" || exit 1
run() {
 local label=$1
 shift
 printf '%q ' "$r/env-task/bin/python" -m pytest "$@" > "$p/$compiler-$label-command.txt"
 printf '\n' >> "$p/$compiler-$label-command.txt"
 timeout --signal=TERM --kill-after=15s 1200 "$r/env-task/bin/python" -m pytest "$@" -q -ra --junitxml="$p/$compiler-$label.xml" > "$p/$compiler-$label.log" 2>&1
 printf '%s\n' "$?" > "$p/$compiler-$label.exit"
}
"$r/env-task/bin/python" "$r/npu_environment_v7.py" > "$p/$compiler-environment.json" 2> "$p/$compiler-environment.err"
"$r/env-task/bin/python" -c 'from fla.utils import IS_ASCEND_950PR,TRITON_ASCEND_ABOVE_3_2_2,TRITON_ASCEND_ABOVE_3_2_2_POST2;print(IS_ASCEND_950PR,TRITON_ASCEND_ABOVE_3_2_2,TRITON_ASCEND_ABOVE_3_2_2_POST2)' > "$p/$compiler-flags.txt" 2>&1
run utils tests/utils/test_env.py tests/utils/test_hardware.py
run direct tests/ops/common/test_chunk_o.py
run retention tests/ops/test_retention.py -k 'test_chunk and (B1-T63 or B2-T500 or with_chunk_size)'
run simple-gla tests/ops/test_simple_gla.py -k 'test_chunk and (B1-T63 or B2-T500 or with_chunk_size)'
run layers tests/layers/test_simple_gla_padding.py tests/layers/test_multiscale_retention_cache.py
printf 'finished\n' > "$p/$compiler-regression.finished"
