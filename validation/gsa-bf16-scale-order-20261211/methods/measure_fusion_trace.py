# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import faulthandler
import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import pytest
import torch

from fla.utils import IS_NPU

faulthandler.enable()
faulthandler.dump_traceback_later(45, repeat=True)

root, snapshot, label = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
assert Path.cwd() == root / snapshot and IS_NPU and os.environ['FLA_CI_ENV'] == '0'
assert not os.environ.get('TRITON_INTERPRET')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for element in value:
            yield from tensors(element)


def measure(function):
    for _ in range(10):
        result = function()
        torch.npu.synchronize()
        del result
    samples = []
    for _ in range(100):
        torch.npu.synchronize()
        start = time.perf_counter()
        result = function()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
        del result
    return {'median_ms': statistics.median(samples), 'samples_ms': samples}


test = load('fusion_reference_tests', Path.cwd() / 'tests/ops/test_gsa.py')
guard = load('fusion_nan_guard', Path.cwd() / 'tests/conftest.py')
fwd = importlib.import_module('fla.ops.gsa.chunk_fwd')
rows = []
for name, reference in [
    ('dense', lambda: test.test_chunk(2, 65, 2, 2, 32, 48, 32, None, torch.bfloat16, 2, 64, True)),
    ('packed', lambda: test.test_chunk_varlen(2, 2, 32, 48, 32, [0, 1, 17, 65], None, torch.bfloat16, 2, True)),
]:
    print('REFERENCE_START', label, name, flush=True)
    stage_calls, public_calls = [], []
    stage, public = fwd.chunk_gsa_fwd_k, test.chunk_gsa

    def stage_capture(*args, **kwargs):
        stage_calls.append((args, kwargs))
        return stage(*args, **kwargs)

    def public_capture(*args, **kwargs):
        public_calls.append((args, kwargs))
        return public(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch, 'empty', guard._guarded_empty)
        patch.setattr(torch, 'empty_like', guard._guarded_empty_like)
        patch.setattr(torch.Tensor, 'new_empty', guard._guarded_new_empty)
        patch.setattr(fwd, 'chunk_gsa_fwd_k', stage_capture)
        patch.setattr(test, 'chunk_gsa', public_capture)
        reference()
    print('REFERENCE_DONE', label, name, flush=True)
    assert len(stage_calls) == len(public_calls) == 1
    args, kwargs = stage_calls[0]

    def stage_forward():
        with torch.no_grad():
            return stage(*args, **kwargs)

    for _ in range(5):
        result = stage_forward()
        torch.npu.synchronize()
        del result
    allocations = []

    def trace_factory(original, factory):
        def allocate(*values, **options):
            result = original(*values, **options)
            allocations.append({'factory': factory, 'shape': list(result.shape), 'dtype': str(result.dtype),
                                'device': result.device.type, 'bytes': result.numel() * result.element_size()})
            return result
        return allocate

    with pytest.MonkeyPatch.context() as patch:
        for target, factory in [(torch, 'empty'), (torch, 'empty_like'), (torch, 'zeros_like'),
                                (torch.Tensor, 'new_empty'), (torch.Tensor, 'new_zeros')]:
            patch.setattr(target, factory, trace_factory(getattr(target, factory), factory))
        result = stage_forward()
        torch.npu.synchronize()
        del result
    peak = {}
    try:
        gc.collect()
        torch.npu.synchronize()
        before = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        result = stage_forward()
        torch.npu.synchronize()
        peak = {'before_bytes': before, 'peak_bytes': torch.npu.max_memory_allocated(),
                'peak_delta_bytes': torch.npu.max_memory_allocated() - before}
        del result
    except (AttributeError, RuntimeError) as exc:
        peak = {'unavailable': str(exc)}
    print('STAGE_TIMING_START', label, name, flush=True)
    timings = {'stage_forward': measure(stage_forward)}
    print('STAGE_TIMING_DONE', label, name, flush=True)
    public_args, public_kwargs = public_calls[0]
    inputs = tuple(x for x in tensors((*public_args, *public_kwargs.values())) if x.requires_grad)

    def full_forward():
        return public(*public_args, **public_kwargs)

    def full_backward():
        outputs = tuple(x for x in tensors(full_forward()) if x.requires_grad)
        return torch.autograd.grad(outputs, inputs, tuple(torch.ones_like(x) for x in outputs))

    print('PUBLIC_TIMING_START', label, name, flush=True)
    timings['public_forward'] = measure(full_forward)
    print('BACKWARD_TIMING_START', label, name, flush=True)
    timings['public_forward_backward'] = measure(full_backward)
    rows.append({'case': name, 'reference_passed_with_poisoning': True, 'allocations': allocations,
                 'stage_peak': peak, 'timings': timings})
    print('MEASURED', label, name, flush=True)
report = {'snapshot': snapshot, 'label': label, 'device': torch.npu.get_device_name(0),
          'versions': {n: importlib.metadata.version(n) for n in ['torch', 'torch-npu', 'triton-ascend']},
          'method': 'Poisoned official reference gate; normal production timing; 10 warmups/100 synchronized eager samples.',
          'rows': rows, 'source_sha256': {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [
              'fla/ops/gsa/chunk_fwd.py', 'fla/ops/gsa/chunk_bwd.py', 'tests/ops/test_gsa.py', 'tests/conftest.py',
          ]}}
(root / 'records' / f'{label}-measure.json').write_text(json.dumps(report, indent=2) + '\n')
