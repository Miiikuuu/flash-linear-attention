# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import hashlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import pytest
import torch

from fla.utils import IS_NPU

root = Path.cwd()
out = Path(sys.argv[1])
snapshot = sys.argv[2]
assert IS_NPU and torch.npu.is_available() and os.environ['FLA_CI_ENV'] == '0'
assert not os.environ.get('TRITON_INTERPRET')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = load('extra_nan_guard', root / 'tests/conftest.py')
gsa = load('extra_gsa_tests', root / 'tests/ops/test_gsa.py')
cases = [
    ('dense-bt16-small-slots', gsa.test_chunk, (1, 17, 1, 1, 16, 16, 8, 1, torch.bfloat16, 0, 16, False)),
    ('dense-bt32-odd-implicit', gsa.test_chunk, (1, 33, 1, 1, 31, 35, 17, None, torch.bfloat16, 1, 32, True)),
    ('dense-bt64-multi-value-tiles', gsa.test_chunk, (1, 65, 2, 2, 60, 60, 65, 1, torch.bfloat16, 2, 64, False)),
    ('dense-bt64-supported-multi-value-tiles', gsa.test_chunk, (1, 65, 2, 2, 60, 60, 64, 1, torch.bfloat16, 2, 64, False)),
    ('dense-gqa-explicit', gsa.test_chunk, (1, 65, 2, 4, 32, 48, 32, 1, torch.bfloat16, 2, 64, True)),
    ('packed-empty-explicit', gsa.test_chunk_varlen, (2, 2, 32, 48, 32, [0, 0, 1, 17, 65], 1, torch.bfloat16, 1, True)),
]
results = []
with pytest.MonkeyPatch.context() as patch:
    patch.setattr(torch, 'empty', guard._guarded_empty)
    patch.setattr(torch, 'empty_like', guard._guarded_empty_like)
    patch.setattr(torch.Tensor, 'new_empty', guard._guarded_new_empty)
    for name, function, args in cases:
        print('CASE', snapshot, name, flush=True)
        try:
            function(*args)
            results.append({'name': name, 'passed': True})
        except pytest.skip.Exception as exc:
            results.append({'name': name, 'passed': False, 'skipped': True, 'reason': str(exc)})
        except Exception as exc:
            traceback.print_exc()
            results.append({'name': name, 'passed': False, 'error': str(exc)})
        torch.npu.synchronize()
report = {'snapshot': snapshot, 'device': torch.npu.get_device_name(0), 'cases': results,
          'source_sha256': {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in [
              'fla/ops/gsa/chunk_fwd.py', 'fla/ops/gsa/chunk_bwd.py', 'tests/ops/test_gsa.py', 'tests/conftest.py',
          ]}}
(out / f'{snapshot}-extra-v2.json').write_text(json.dumps(report, indent=2) + '\n')
sys.exit(0 if all(row['passed'] or row.get('skipped', False) for row in results) else 1)
