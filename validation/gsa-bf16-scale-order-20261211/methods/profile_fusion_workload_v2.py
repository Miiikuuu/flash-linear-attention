# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path

import pytest
import torch
from triton.compiler.compiler import CompiledKernel

from fla.utils import IS_NPU

root = Path(os.environ['FUSION_ROOT'])
snapshot = os.environ['FUSION_SNAPSHOT']
label = snapshot + "-v2"
assert Path.cwd() == root / snapshot and IS_NPU and os.environ['FLA_CI_ENV'] == '0'
assert not os.environ.get('TRITON_INTERPRET')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


test = load('fusion_reference_tests', Path.cwd() / 'tests/ops/test_gsa.py')
guard = load('fusion_nan_guard', Path.cwd() / 'tests/conftest.py')
fwd = importlib.import_module('fla.ops.gsa.chunk_fwd')
calls = []
stage = fwd.chunk_gsa_fwd_k


def capture(*args, **kwargs):
    calls.append((args, kwargs))
    return stage(*args, **kwargs)


with pytest.MonkeyPatch.context() as patch:
    patch.setattr(torch, 'empty', guard._guarded_empty)
    patch.setattr(torch, 'empty_like', guard._guarded_empty_like)
    patch.setattr(torch.Tensor, 'new_empty', guard._guarded_new_empty)
    patch.setattr(fwd, 'chunk_gsa_fwd_k', capture)
    test.test_chunk(2, 65, 2, 2, 32, 48, 32, None, torch.bfloat16, 2, 64, True)
assert len(calls) == 1
args, kwargs = calls[0]


def workload():
    with torch.no_grad():
        result = stage(*args, **kwargs)
    torch.npu.synchronize()
    return result


for _ in range(10):
    result = workload()
    del result


launches = []
original_metadata = CompiledKernel.launch_metadata


def record_metadata(kernel, grid, stream, *values):
    launches.append({'name': kernel.name, 'grid': list(grid),
                     'workspace_bytes_per_program': getattr(kernel.metadata, 'workspace_size', 0),
                     'workspace_bytes_total': getattr(kernel.metadata, 'workspace_size', 0) * math.prod(grid),
                     'shared_mem_dynamic_size': getattr(kernel.metadata, 'shared_mem_dynamic_size', None)})
    return original_metadata(kernel, grid, stream, *values)


with pytest.MonkeyPatch.context() as patch:
    patch.setattr(CompiledKernel, 'launch_metadata', record_metadata)
    result = workload()
    del result
(root / 'records' / f'{label}-launches.json').write_text(json.dumps(launches, indent=2) + '\n')
