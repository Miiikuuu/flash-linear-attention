"""Supplement original Hopper-guarded cases without changing production or assertions."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path

import pytest
import torch
from fla.utils import IS_NPU

parser = argparse.ArgumentParser()
parser.add_argument('--manifest', type=Path, required=True)
parser.add_argument('--report', type=Path, required=True)
args, pytest_args = parser.parse_known_args()
manifest = json.loads(args.manifest.read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in manifest['files'].items())
assert IS_NPU and os.environ['FLA_CI_ENV'] == '0' and os.environ['TRITON_F32_DEFAULT'] == 'ieee'
assert all(not os.environ.get(k) for k in ['TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN'])
selected, originals = [], {}


class OriginalLargeCases:
    def pytest_collection_modifyitems(self, config, items):
        chosen, deselected = [], []
        for item in items:
            values = item.callspec.params if hasattr(item, 'callspec') else {}
            if item.originalname in {'test_chunk', 'test_chunk_varlen'} and (values.get('D', 0) > 64 or values.get('M', 0) > 64):
                chosen.append(item)
            else:
                deselected.append(item)
        assert len(chosen) == 5
        for item in chosen:
            module = item.module
            if module not in originals:
                assert Path(module.__file__).resolve() == Path.cwd() / 'tests/ops/test_gsa.py'
                original = module.check_shared_mem
                assert original('hopper') is False
                originals[module] = original
                module.check_shared_mem = lambda architecture, original=original: True if architecture == 'hopper' else original(architecture)
            selected.append({'nodeid': item.nodeid, 'params': {k: str(v) for k, v in item.callspec.params.items()}})
        items[:] = chosen
        config.hook.pytest_deselected(items=deselected)


try:
    status = pytest.main(pytest_args, plugins=[OriginalLargeCases()])
finally:
    for module, original in originals.items():
        module.check_shared_mem = original
report = {'revision': manifest['revision'], 'source_sha256': manifest['files'],
          'device': torch.npu.get_device_name(0),
          'versions': {p: metadata.version(p) for p in ['torch', 'torch-npu', 'triton-ascend']},
          'flags': {p: os.environ.get(p) for p in ['FLA_CI_ENV', 'TRITON_F32_DEFAULT', 'TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN']},
          'selected': selected, 'pytest_exit': int(status),
          'method': 'Five original test bodies selected by their existing D/M Hopper guard. Only test_gsa.check_shared_mem("hopper") admission is overridden in this isolated supplemental process. No production capability, source, autotune configuration, input, oracle, assertion, tolerance or NaN fixture changes. The ordinary official suite retains its five original skips.'}
args.report.write_text(json.dumps(report, indent=2) + '\n')
raise SystemExit(status)
