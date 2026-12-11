#!/usr/bin/env bash
set -euo pipefail
r=$1
p=$2
py=${3:-"$r/env-task/bin/python"}
compiler=${4:-}
cache=${5:-"$r/triton-cache"}
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export MAX_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$p/tmp" TRITON_CACHE_DIR="$cache"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
mkdir -p "$TMPDIR" "$p/records"
marker=${6:-"$p/records/finished"}
while [ ! -f "$marker" ]; do sleep 5; done
[ "$(cat "$p/records/scale-order-full.exit")" = 0 ]
mkdir -p "$p/integration-records"
cd "$p/integration"
export PYTHONPATH="$PWD${compiler:+:$compiler}:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
"$py" - <<'SOURCE' > "$p/integration-records/source.json" 2> "$p/integration-records/environment.err"
import hashlib,importlib.metadata,json,os
from pathlib import Path
import fla,torch
from fla.utils import IS_NPU
from fla.ops.gla.backends.triton_ascend import GLA_DQK_INTRA_COMPILE_KWARGS
assert IS_NPU and torch.npu.is_available()
assert Path(fla.__file__).resolve().parents[1]==Path.cwd()
paths=['fla/utils/hardware.py','fla/utils/env.py','fla/ops/common/backends/triton_ascend/chunk_o.py','fla/ops/gsa/chunk_fwd.py','fla/ops/gsa/chunk_bwd.py','tests/ops/test_gsa.py','tests/ops/common/test_chunk_o.py','tests/conftest.py']
print(json.dumps({'revision':'be09d8f234a93acb94da4ece12abe03650c6873e','parents':['c78a16cf1872a450e6e37c6f82ed19e40bdb9b50','8354b1f24f78b19d44116d2a1cd8a67398fbf7ae'],'device':torch.npu.get_device_name(0),'packages':{n:importlib.metadata.version(n) for n in ['torch','torch-npu','triton-ascend']},'source_sha256':{f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in paths},'flags':{n:os.environ.get(n) for n in ['FLA_CI_ENV','TRITON_F32_DEFAULT','TRITON_INTERPRET','FLA_DISABLE_BACKEND_DISPATCH','SKIP_TEST_CHUNK_VARLEN']},'intra_dqk_compile_kwargs':GLA_DQK_INTRA_COMPILE_KWARGS},indent=2))
SOURCE
args=(tests/ops/common/test_chunk_o.py tests/ops/test_gsa.py -k 'chunk_bwd_dv or chunk_stages or (test_chunk and bfloat16)' -q -ra -o faulthandler_timeout=120 --junitxml="$p/integration-records/check.xml")
printf '%q ' "$py" -m pytest "${args[@]}" > "$p/integration-records/command.txt"
printf '\n' >> "$p/integration-records/command.txt"
set +e
timeout --signal=TERM --kill-after=20s 900 "$py" -m pytest "${args[@]}" > "$p/integration-records/check.log" 2>&1
result=$?
set -e
printf '%s\n' "$result" > "$p/integration-records/check.exit"
exit "$result"
