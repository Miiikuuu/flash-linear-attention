# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import importlib.util
import os
from pathlib import Path

import pytest
import torch

from fla.utils import IS_NPU

assert IS_NPU and os.environ['FLA_CI_ENV'] == '0'
assert not os.environ.get('TRITON_INTERPRET')
root = Path.cwd()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = load('profile_poison_guard', root / 'tests/conftest.py')
poison = pytest.MonkeyPatch()
poison.setattr(torch, 'empty', guard._guarded_empty)
poison.setattr(torch, 'empty_like', guard._guarded_empty_like)
poison.setattr(torch.Tensor, 'new_empty', guard._guarded_new_empty)
test = load('profile_gla_tests', root / 'tests/ops/test_gla.py')
calls = []
original = test.chunk_gla


def capture(*args, **kwargs):
    calls.append((args, kwargs))
    return original(*args, **kwargs)


with pytest.MonkeyPatch.context() as patch:
    patch.setattr(test, 'chunk_gla', capture)
    test.test_chunk_asymmetric_tail(torch.float32, True, 48, 32)
assert len(calls) == 1
args, kwargs = calls[0]
inputs = tuple(x for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor) and x.requires_grad)


def workload():
    out, ht = original(*args, **kwargs)
    return torch.autograd.grad((out, ht), inputs, (torch.ones_like(out), torch.ones_like(ht)))


for _ in range(10):
    result = workload()
    torch.npu.synchronize()
    del result
