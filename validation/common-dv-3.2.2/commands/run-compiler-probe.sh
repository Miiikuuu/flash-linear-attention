#!/usr/bin/env bash
set -uo pipefail
r=/workspace/gsa-1808-20261203-r2
probe=$r/review-p1-1985
source "$r/task-cann-env-v5.sh" "$r"
export ASCEND_RT_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee
unset TRITON_INTERPRET
compiler=$1
export TRITON_CACHE_DIR="$probe/cache-$compiler"
export PYTHONPATH="$probe/compiler-$compiler"
for gate in gamma time none; do
 for binding in default off; do
  label="$compiler-$gate-$binding"
  timeout --signal=TERM --kill-after=15s 180 "$r/env-task/bin/python" "$probe/repro_common_dv_scalar_gate.py" --gate "$gate" --binding "$binding" > "$probe/$label.log" 2>&1
  echo $? > "$probe/$label.exit"
 done
done
for k in 32 48 96; do
 label="$compiler-gamma-K$k"
 timeout --signal=TERM --kill-after=15s 180 "$r/env-task/bin/python" "$probe/repro_common_dv_scalar_gate.py" --K "$k" > "$probe/$label.log" 2>&1
 echo $? > "$probe/$label.exit"
done
printf 'finished\n' > "$probe/$compiler.finished"
