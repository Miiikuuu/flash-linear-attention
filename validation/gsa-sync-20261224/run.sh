#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
r=$1
sdk=$2
old=/workspace/gsa-1986-main-sync-20261218
source "$sdk/task-cann-env-v5.sh" "$sdk"
export LC_ALL=C.UTF-8 FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee ASCEND_RT_VISIBLE_DEVICES=0
export MAX_JOBS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TRITON_INTERPRET FLA_DISABLE_BACKEND_DISPATCH SKIP_TEST_CHUNK_VARLEN ASCEND_LAUNCH_BLOCKING
export TMPDIR="$r/tmp" TRITON_CACHE_DIR="/workspace/gsa-pr1986-20261223-v1/triton-cache"
mkdir "$TMPDIR"
test -d "$TRITON_CACHE_DIR"
mkdir "$r/candidate-records"
manifest="$r/candidate-manifest.json"
python3 - "$manifest" "$r/candidate.tar.gz" <<'PY'
import hashlib,json,sys
from pathlib import Path
m=json.loads(Path(sys.argv[1]).read_text())
assert hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()==m['archive_sha256']
PY
"$old/env-ci/bin/python" "$r/unpack_snapshot.py" "$r/candidate.tar.gz" "$r/candidate" "$r/unused"
cd "$r/candidate"
export PYTHONPATH="$PWD:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
py="$old/env-ci/bin/python"
"$py" - "$manifest" "$task_sdk" <<'PY' > "$r/candidate-records/environment.json" 2> "$r/candidate-records/environment.err"
import hashlib,json,os,sys
import importlib.metadata as m
from pathlib import Path
import torch,torch_npu,triton,fla
from fla.ops.gla.backends.triton_ascend import GLA_DQK_INTRA_COMPILE_KWARGS
from fla.utils import IS_NPU
manifest=json.loads(Path(sys.argv[1]).read_text())
assert Path(fla.__file__).resolve()==Path.cwd()/'fla/__init__.py'
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in manifest['files'].items())
assert IS_NPU and torch.npu.is_available() and m.version('triton-ascend')=='3.6.0'
assert GLA_DQK_INTRA_COMPILE_KWARGS is None
assert torch.ones(2,device='npu').sum().item()==2
torch.npu.synchronize()
print(json.dumps({'revision':manifest['revision'],'source_sha256':manifest['files'],'device':torch.npu.get_device_name(0),'versions':{p:m.version(p) for p in ['torch','torch-npu','triton','torchvision','transformers','triton-ascend']},'intra_kwargs':GLA_DQK_INTRA_COMPILE_KWARGS,'flags':{k:os.environ.get(k) for k in ['FLA_CI_ENV','TRITON_F32_DEFAULT','TRITON_INTERPRET','FLA_DISABLE_BACKEND_DISPATCH','SKIP_TEST_CHUNK_VARLEN','MAX_JOBS']},'cann_version_info':(Path(sys.argv[2])/'opp/version.info').read_text(),'loaded_libraries':sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(k in line for k in ['libascendcl.so','libhccl.so','libruntime.so','libtorch_npu.so'])})},indent=2))
PY
npu-smi info > "$r/candidate-records/npu-before.txt"
run() {
 local label=$1
 shift
 printf '%q ' "$py" -m pytest "$@" > "$r/candidate-records/$label-command.txt"
 printf '\n' >> "$r/candidate-records/$label-command.txt"
 set +e
 "$py" "$r/run_with_disk_budget_v2.py" --report "$r/candidate-records/$label-budget.json" --timeout 7200 --compiler-rss-gib 20 -- "$py" -m pytest "$@" -v -ra --junitxml="$r/candidate-records/$label.xml" > "$r/candidate-records/$label.log" 2>&1
 status=$?
 set -e
 printf '%s\n' "$status" > "$r/candidate-records/$label.exit"
 return "$status"
}
run p1 tests/ops/test_gsa.py::test_chunk_fp16_cancellation
run targeted tests/ops/test_gsa.py tests/ops/test_gla.py -k 'chunk_stages or (chunk_varlen and D33) or chunk_asymmetric_tail or gla_dv_packed_poisoned_tail'
run host tests/utils/test_env.py tests/utils/test_hardware.py::test_ascend_dynamic_cv_option
run gsa tests/ops/test_gsa.py
run gla tests/ops/test_gla.py
run states tests/ops/common/test_chunk_h.py
printf 'finished\n' > "$r/candidate-records/finished"
