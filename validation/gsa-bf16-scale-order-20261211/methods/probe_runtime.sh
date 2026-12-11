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
cd "$p/scale-order"
export PYTHONPATH="$PWD${compiler:+:$compiler}:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
"$py" - "$task_sdk" "$r/task-cann-env-v5.sh" <<'PROBE' > "$p/runtime.json" 2> "$p/runtime.err"
import hashlib,importlib.metadata,json,sys
from pathlib import Path
import torch,triton,torch_npu
sdk=Path(sys.argv[1]); configs={}
for base in [sdk,sdk/'x86_64-linux',sdk/'aarch64-linux']:
 for name in ['version.cfg','version.info']:
  f=base/name
  if f.is_file():configs[str(f)]=f.read_text()
x=torch.empty(1,device='npu');torch.npu.synchronize()
libraries=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(n in line for n in ['libascendcl.so','libruntime.so','libopapi.so','libnnopbase.so','libtorch_npu.so']) and '/' in line})
print(json.dumps({'device':torch.npu.get_device_name(0),'versions':{n:importlib.metadata.version(n) for n in ['torch','torch-npu','triton-ascend']},'triton_module':triton.__file__,'torch_npu_module':torch_npu.__file__,'sdk':str(sdk),'version_files':configs,'loaded_libraries':libraries,'environment_script_sha256':hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()},indent=2))
PROBE
