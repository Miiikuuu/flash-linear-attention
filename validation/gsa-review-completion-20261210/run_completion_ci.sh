#!/usr/bin/env bash
set -euo pipefail
r=$1
p=$2
py=$3
compiler=$4
device=$5
mode=$6
source "$r/task-cann-env-v5.sh" "$r"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES="$device"
export MAX_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$p/final:$compiler:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
export TRITON_CACHE_DIR="$p/triton-cache" TMPDIR="$p/tmp" COMPLETION_MODE="$mode"
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN
mkdir -p "$p/records" "$TMPDIR" "$TRITON_CACHE_DIR"
cd "$p/final"
set +e
"$py" - <<'PY' > "$p/records/environment.json" 2> "$p/records/environment.err"
import hashlib, importlib.metadata, json, os, sys
from pathlib import Path
import torch, torch_npu, triton, fla
from fla.utils import IS_NPU
from fla.ops.gla.backends.triton_ascend import GLA_DQK_INTRA_COMPILE_KWARGS
from fla.utils.env import TRITON_ASCEND_LEGACY_DYNAMIC_CV
assert IS_NPU and torch.npu.is_available()
versions={}
for n in ['torch','torch-npu','torchvision','triton','triton-ascend','pytest','numpy','sympy','pillow','pyelftools']:
    try: versions[n]=importlib.metadata.version(n)
    except importlib.metadata.PackageNotFoundError: versions[n]=None
if os.environ['COMPLETION_MODE']=='pinned-ci':
    import torchvision
    assert torchvision.__version__=='0.25.0+cpu'
    assert versions['triton']=='3.6.0'
    assert versions['torch']=='2.10.0+cpu' and versions['torch-npu']=='2.10.0.post7'
    assert versions['torchvision']=='0.25.0+cpu' and versions['triton-ascend']=='3.6.0', versions
paths=['fla/ops/common/backends/triton_ascend/chunk_h.py','fla/ops/gla/backends/triton_ascend.py','fla/ops/gsa/chunk_fwd.py','fla/ops/gsa/chunk_bwd.py','tests/conftest.py','tests/ops/common/test_chunk_h.py','tests/ops/test_gsa.py','tests/ops/test_gla.py','fla/utils/env.py','fla/utils/hardware.py','fla/utils/__init__.py']
print(json.dumps({'revision':'b6ed1da8b070817bcae3841a46a6513218116465','mode':os.environ['COMPLETION_MODE'],'python':sys.version,'device':torch.npu.get_device_name(0),'versions':versions,'modules':{'fla':fla.__file__,'torch':torch.__file__,'torch_npu':torch_npu.__file__,'triton':triton.__file__},'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},'flags':{n:os.environ.get(n) for n in ['FLA_CI_ENV','TRITON_F32_DEFAULT','TRITON_INTERPRET','FLA_DISABLE_BACKEND_DISPATCH','SKIP_TEST_CHUNK_VARLEN','ASCEND_RT_VISIBLE_DEVICES']},'legacy_guard':TRITON_ASCEND_LEGACY_DYNAMIC_CV,'intra_kwargs':GLA_DQK_INTRA_COMPILE_KWARGS},indent=2))
PY
status=$?
printf '%s\n' "$status" > "$p/records/environment.exit"
[ "$status" = 0 ] || exit "$status"
"$py" -m pip check > "$p/records/pip-check.log" 2>&1
pip_status=$?
printf '%s\n' "$pip_status" > "$p/records/pip-check.exit"
if [ "$mode" = pinned-ci ] && [ "$pip_status" != 0 ]; then exit "$pip_status"; fi
set -e
for f in /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/memory/memory.usage_in_bytes /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us; do printf '%s: ' "$f"; cat "$f"; done > "$p/records/container-limits.txt"
run() {
 label=$1
 shift
 printf '%q ' "$py" -m pytest "$@" > "$p/records/$label-command.txt"
 printf '\n' >> "$p/records/$label-command.txt"
 set +e
 timeout --signal=TERM --kill-after=20s 3600 "$py" -m pytest "$@" -q -ra --junitxml="$p/records/$label.xml" > "$p/records/$label.log" 2>&1
 result=$?
 set -e
 printf '%s\n' "$result" > "$p/records/$label.exit"
 return "$result"
}
run states tests/ops/common/test_chunk_h.py || true
run gla-full tests/ops/test_gla.py || true
run gsa-full tests/ops/test_gsa.py || true
export PYTHONPATH="$p/integration:$compiler:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
cd "$p/integration"
"$py" - <<'PY' > "$p/records/integration-source.json"
import hashlib,json
from pathlib import Path
paths=['fla/utils/hardware.py','fla/utils/env.py','fla/ops/common/backends/triton_ascend/chunk_o.py','fla/ops/common/backends/triton_ascend/chunk_h.py','fla/ops/gla/backends/triton_ascend.py']
print(json.dumps({'revision':'5fad5592cfc9034c9b53a285c96cbe6a988daf67','source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}},indent=2))
PY
run integration tests/ops/common/test_chunk_o.py tests/ops/test_gsa.py -k 'chunk_bwd_dv or chunk_stages' || true
printf 'finished\n' > "$p/records/finished"
