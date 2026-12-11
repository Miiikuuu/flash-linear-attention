# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import torch
import triton

import fla
from fla.utils import IS_NPU

assert IS_NPU and torch.npu.is_available()
assert Path(fla.__file__).resolve().parents[1] == Path.cwd()
assert os.environ['FLA_CI_ENV'] == '0' and os.environ['TRITON_F32_DEFAULT'] == 'ieee'
flags = ['TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN']
assert not any(os.environ.get(name) for name in flags)
paths = [
    'fla/ops/common/backends/triton_ascend/chunk_h.py', 'fla/ops/gla/backends/triton_ascend.py',
    'fla/ops/gsa/chunk_fwd.py', 'fla/ops/gsa/chunk_bwd.py', 'fla/ops/gsa/chunk.py',
    'tests/ops/common/test_chunk_h.py', 'tests/ops/test_gla.py', 'tests/ops/test_gsa.py', 'tests/conftest.py',
    'tests/ops/test_simple_gla.py', 'tests/ops/test_retention.py', 'tests/ops/test_linear_attn.py',
    'fla/ops/common/backends/triton_ascend/chunk_o.py', 'fla/utils/env.py', 'fla/utils/hardware.py',
    'tests/ops/common/test_chunk_o.py',
]
versions = {}
for name in ['torch', 'torch-npu', 'torchvision', 'triton', 'triton-ascend']:
    try:
        versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        versions[name] = None
print(json.dumps({
    'revision': sys.argv[1], 'device': torch.npu.get_device_name(0), 'python': sys.version,
    'versions': versions, 'modules': {'fla': fla.__file__, 'triton': triton.__file__, 'torch': torch.__file__},
    'flags': {name: os.environ.get(name) for name in ['FLA_CI_ENV', 'TRITON_F32_DEFAULT', *flags]},
    'source_sha256': {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths if Path(path).is_file()},
    'loaded_libraries': sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                                if any(name in line for name in ['libascendcl.so', 'libtorch_npu.so', 'libtorch_cpu.so'])}),
}, indent=2))
