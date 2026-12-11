#!/usr/bin/env bash
set -euo pipefail
r=/workspace/gsa-1808-a3-20261204-v6
p="$r/optimization-20261211"
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH="$task_sdk/tools/profiler/bin:$PATH"
"$r/env-task/bin/python" - "$p/profile" <<'PY' > "$p/reanalysis.log" 2>&1
import sys
from pathlib import Path
from torch_npu.profiler.profiler import analyse
root = Path(sys.argv[1])
traces = list(root.glob('*/*_ascend_pt'))
assert len(traces) == 1, traces
analyse(str(traces[0]), max_process_number=2, export_type='text')
assert list(traces[0].rglob('kernel_details.csv')), 'No kernel details exported'
assert list(traces[0].rglob('op_statistic.csv')), 'No operation statistics exported'
print('Verified native kernel and operation CSV export.')
PY
printf '0\n' > "$p/reanalysis.exit"
