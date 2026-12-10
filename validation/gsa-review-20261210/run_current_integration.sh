#!/usr/bin/env bash
set -euo pipefail
r=$1
device=${2:-0}
p="$r/review-1986-20261210/current"
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES="$device"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
export PYTHONPATH="$p/integration:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
export TRITON_CACHE_DIR="$r/triton-cache" TMPDIR="$p/tmp"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
while [ ! -f "$p/benchmark-records/final.exit" ] && [ ! -f "$p/final-records/stopped" ]; do sleep 5; done
[ "$(cat "$p/benchmark-records/final.exit")" = 0 ]
mkdir -p "$p/integration-records"
cd "$p/integration"
"$r/env-task/bin/python" - <<'PY' > "$p/integration-records/source.json"
import hashlib,importlib.metadata,json,torch
from pathlib import Path
from fla.ops.gla.backends.triton_ascend import GLA_DQK_INTRA_COMPILE_KWARGS
paths=['fla/utils/hardware.py','fla/utils/env.py','fla/ops/common/backends/triton_ascend/chunk_o.py','fla/ops/common/backends/triton_ascend/chunk_h.py','fla/ops/gla/backends/triton_ascend.py','fla/ops/gsa/chunk_fwd.py','fla/ops/gsa/chunk_bwd.py']
print(json.dumps({'revision':'5fad5592cfc9034c9b53a285c96cbe6a988daf67','parents':['b6ed1da8b070817bcae3841a46a6513218116465','8354b1f24f78b19d44116d2a1cd8a67398fbf7ae'],'device':torch.npu.get_device_name(0),'packages':{n:importlib.metadata.version(n) for n in ['torch','torch-npu','triton-ascend']},'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},'intra_dqk_compile_kwargs':GLA_DQK_INTRA_COMPILE_KWARGS},indent=2))
PY
printf '%s\n' 'FLA_CI_ENV=0 python -m pytest tests/ops/common/test_chunk_o.py tests/ops/test_gsa.py -k "chunk_bwd_dv or chunk_stages" -q -ra' > "$p/integration-records/command.txt"
set +e
timeout --signal=TERM --kill-after=20s 900 "$r/env-task/bin/python" -m pytest tests/ops/common/test_chunk_o.py tests/ops/test_gsa.py -k 'chunk_bwd_dv or chunk_stages' -q -ra --junitxml="$p/integration-records/check.xml" > "$p/integration-records/check.log" 2>&1
result=$?
printf '%s\n' "$result" > "$p/integration-records/check.exit"
exit "$result"
