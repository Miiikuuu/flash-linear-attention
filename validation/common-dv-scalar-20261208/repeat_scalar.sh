#!/usr/bin/env bash
set -euo pipefail
task_root=$1
platform=$2
device=$3
review_root="$task_root/review-1985-20261208"
source "$task_root/task-cann-env-v5.sh" "$task_root"
export LC_ALL=C.UTF-8 ASCEND_RT_VISIBLE_DEVICES="$device"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
export TMPDIR="$review_root/tmp" TRITON_CACHE_DIR="$task_root/triton-cache"
unset FLA_DISABLE_BACKEND_DISPATCH FLA_USE_FAST_OPS
mkdir -p "$review_root/records/round1"
cp -p "$review_root/records/"*scalar-latency.json "$review_root/records/"*.pt "$review_root/records/round1/"
for round in 2 3; do
  mkdir -p "$review_root/records/round$round"
  order='base candidate'
  if [[ $round == 3 ]]; then order='candidate base'; fi
  for snapshot in $order; do
    if [[ $platform == 950 && $snapshot == base ]]; then continue; fi
    export PYTHONPATH="$review_root/$snapshot:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
    cd "$review_root/$snapshot"
    timeout --signal=TERM --kill-after=20s 300 "$task_root/env-task/bin/python" "$review_root/benchmark_scalar_dv.py" --root "$review_root" --snapshot "$snapshot" > "$review_root/records/round$round/$snapshot-benchmark.log" 2>&1
    printf '0\n' > "$review_root/records/round$round/$snapshot-benchmark.exit"
    cp -p "$review_root/records/$snapshot-scalar-latency.json" "$review_root/records/$snapshot-"*.pt "$review_root/records/round$round/"
  done
done
printf 'finished\n' > "$review_root/records/repeats.finished"
