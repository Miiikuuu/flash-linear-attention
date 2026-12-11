# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import hashlib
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

root = Path(sys.argv[1]).resolve()
snapshot = sys.argv[2]
label = sys.argv[3]
assert Path.cwd().resolve() == root / snapshot
assert IS_NPU and os.environ['FLA_CI_ENV'] == '0' and not os.environ.get('TRITON_INTERPRET')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def detach(x):
    if isinstance(x, torch.Tensor):
        return x.detach().requires_grad_(x.requires_grad)
    if isinstance(x, tuple):
        return tuple(detach(v) for v in x)
    return x


def tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (tuple, list)):
        for value in x:
            yield from tensors(value)


def measure(fn):
    for _ in range(10):
        result = fn()
        torch.npu.synchronize()
        del result
    samples = []
    for _ in range(100):
        torch.npu.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
        del result
    return {'median_ms': statistics.median(samples), 'samples_ms': samples}


guard = load('benchmark_nan_guard', root / 'final/tests/conftest.py')

state = load('review_state_tests', root / 'final/tests/ops/common/test_chunk_h.py')
gla = load('review_gla_tests', root / 'final/tests/ops/test_gla.py')
gsa = load('review_gsa_tests', root / 'final/tests/ops/test_gsa.py')
records = []
for name, module, symbols, reference in [
    ('state-k8-v8-dense', state, ['chunk_fwd_h', 'chunk_bwd_dh'],
     lambda: state.test_chunk_state_poisoned_tail(1, 17, 2, 8, 8, 'gk', False, torch.float16, None, True, mp)),
    ('state-k32-v8-packed', state, ['chunk_fwd_h', 'chunk_bwd_dh'],
     lambda: state.test_chunk_state_poisoned_tail(1, 17, 2, 32, 8, 'gv', True, torch.float32, [0, 1, 17], True, mp)),
    ('gla-fp16-k32-v48', gla, ['chunk_gla'], lambda: gla.test_chunk_asymmetric_tail(torch.float16, False, 32, 48)),
    ('gla-fp32-k48-v32', gla, ['chunk_gla'], lambda: gla.test_chunk_asymmetric_tail(torch.float32, True, 48, 32)),
    ('gsa-fp16-dense', gsa, ['chunk_gsa'], lambda: gsa.test_chunk(2, 1024, 4, 4, 60, 60, 64, 1, torch.float16, 2, 64, True)),
    ('gsa-fp16-packed', gsa, ['chunk_gsa'], lambda: gsa.test_chunk_varlen(2,
     2, 32, 48, 32, [0, 0, 1, 17, 65], 1, torch.float16, 1, False)),
    ('gla-fp16-packed', gla, ['chunk_gla'], lambda: gla.test_chunk_varlen(4,
     32, 64, [0, 1, 63, 128, 257], torch.float16, True)),
]:
    calls = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch, 'empty', guard._guarded_empty)
        mp.setattr(torch, 'empty_like', guard._guarded_empty_like)
        mp.setattr(torch.Tensor, 'new_empty', guard._guarded_new_empty)
        for symbol in symbols:
            original = getattr(module, symbol)

            def capture(*args, _original=original, **kwargs):
                calls.append((_original, args, kwargs))
                return _original(*args, **kwargs)
            mp.setattr(module, symbol, capture)
        reference()  # executes the unchanged numerical assertions before timing
    measurements = []
    for fn, args, kwargs in calls:
        args = tuple(detach(x) for x in args)
        kwargs = {k: detach(v) for k, v in kwargs.items()}

        def forward():
            return fn(*args, **kwargs)
        timings = {'forward': measure(forward)}
        if fn.__name__ in ('chunk_gla', 'chunk_gsa'):
            inputs = tuple(x for x in tensors((*args, *kwargs.values())) if x.requires_grad)

            def backward():
                outputs = tuple(x for x in tensors(forward()) if x.requires_grad)
                return torch.autograd.grad(outputs, inputs, tuple(torch.ones_like(x) for x in outputs))
            timings['forward_backward'] = measure(backward)
        measurements.append({'entry': fn.__name__, **timings})
    records.append({'case': name, 'reference_passed': True, 'measurements': measurements})
    print('BENCHMARKED', snapshot, name, flush=True)
report = {'label': label, 'qualification': 'exploratory; complete frozen gate required before promotion', 'snapshot': snapshot, 'device': torch.npu.get_device_name(0), 'method': 'Synchronized eager wall time; 10 warmups, 100 production samples. References run with NaN allocation poisoning; timing runs outside the test fixture. Reference assertions run before timing; state buffers retain poisoned backing storage.', 'packages': {
    n: importlib.metadata.version(n) for n in ['torch', 'torch-npu', 'triton-ascend']}, 'records': records, 'source_sha256': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['fla/ops/common/backends/triton_ascend/chunk_h.py', 'fla/ops/gla/backends/triton_ascend.py', 'fla/utils/hardware.py']}}
(root/'benchmark-records').mkdir(exist_ok=True)
(root/'benchmark-records'/f'{label}.json').write_text(json.dumps(report, indent=2)+'\n')
