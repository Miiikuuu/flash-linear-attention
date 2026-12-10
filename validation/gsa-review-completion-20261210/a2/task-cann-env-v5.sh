#!/usr/bin/env bash
# Source with the isolated task root as its argument.
task_root=$1
task_sdk="$task_root/cann-sdk-9.1.0"
task_arch=$(uname -m)
export ASCEND_HOME_PATH="$task_sdk"
export ASCEND_TOOLKIT_HOME="$task_sdk"
export ASCEND_AICPU_PATH="$task_sdk"
export ASCEND_OPP_PATH="$task_sdk/opp"
export TBE_IMPL_PATH="$task_sdk/opp/built-in/op_impl/ai_core/tbe"
export PATH="$task_sdk/$task_arch-linux/bin:$task_sdk/bin:$task_sdk/tools/bisheng_compiler/bin:$task_sdk/tools/ccec_compiler/bin:/usr/local/python3.12.16/bin:/usr/local/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$task_sdk/$task_arch-linux/lib64:$task_sdk/lib64:$task_sdk/lib64/plugin/opskernel:$task_sdk/lib64/plugin/nnengine:$TBE_IMPL_PATH/op_tiling/lib/linux/$task_arch:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver"
export PYTHONPATH="$task_root/candidate:$task_sdk/python/site-packages:$task_sdk/$task_arch-linux/python/site-packages:$TBE_IMPL_PATH"
export CPLUS_INCLUDE_PATH
CPLUS_INCLUDE_PATH=$("$task_root/env-task/bin/python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
export FLA_CI_ENV=0 TRITON_F32_DEFAULT=ieee PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR="$task_root/triton-cache"
unset TRITON_INTERPRET SKIP_TEST_CHUNK_VARLEN ASCEND_CUSTOM_OPP_PATH
