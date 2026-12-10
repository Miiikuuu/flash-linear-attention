# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parents[1]
head = 'b6ed1da8b070817bcae3841a46a6513218116465'
integration = '5fad5592cfc9034c9b53a285c96cbe6a988daf67'


def blob(revision, path):
    return subprocess.check_output(['git', '-C', str(repo), 'show', f'{revision}:{path}'])


for line in (root / 'SHA256SUMS').read_text().splitlines():
    expected, name = line.split('  ', 1)
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
for platform in ['a2', '950-pinned']:
    records = root / platform / 'records'
    env = json.loads((records / 'environment.json').read_text())
    assert (records / 'environment.exit').read_text().strip() == '0'
    assert env['revision'] == head and env['flags']['FLA_CI_ENV'] == '0'
    assert env['flags']['TRITON_F32_DEFAULT'] == 'ieee'
    for flag in ['TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN']:
        assert env['flags'][flag] is None, (platform, flag)
    for path, expected in env['source_sha256'].items():
        assert hashlib.sha256(blob(head, path)).hexdigest() == expected, (platform, path)
    assert blob(head, 'tests/conftest.py') == blob('8dfe0742d4fc314ab96f571190eae8796b740d08', 'tests/conftest.py')
    for group, passed, skipped in [('states', 8, 0), ('gla-full', 44, 0), ('gsa-full', 67, 5), ('integration', 19, 0)]:
        assert (records / f'{group}.exit').read_text().strip() == '0', (platform, group)
        cases = ET.parse(records / f'{group}.xml').findall('.//testcase')
        assert len(cases) == passed + skipped, (platform, group, len(cases))
        assert sum(c.find('skipped') is not None for c in cases) == skipped
        assert not any(c.find('failure') is not None or c.find('error') is not None for c in cases)
    shared = json.loads((records / 'integration-source.json').read_text())
    assert shared['revision'] == integration
    for path, expected in shared['source_sha256'].items():
        assert hashlib.sha256(blob(integration, path)).hexdigest() == expected, (platform, path)
    libraries = (records / 'runtime-loaded-libraries.txt').read_text()
    assert 'libascendcl.so' in libraries and '9.1.0' in libraries
    assert 'libtorch_npu.so' in libraries
    assert 'version=9.1.0' in (records / 'cann-install-info.txt').read_text()
    if platform == '950-pinned':
        assert (records / 'pip-check.exit').read_text().strip() == '0'
        expected_versions = {'torch': '2.10.0+cpu', 'torch-npu': '2.10.0.post7', 'torchvision': '0.25.0+cpu',
                             'triton': '3.6.0', 'triton-ascend': '3.6.0'}
        assert all(env['versions'][name] == value for name, value in expected_versions.items())
        assert not env['legacy_guard'] and 'enable_dynamic_cv_pipeline' not in env['intra_kwargs']
    else:
        assert env['versions']['torch'] == '2.9.0+cpu'
        assert env['versions']['torch-npu'] == '2.9.0' and env['versions']['triton-ascend'] == '3.2.2'
        assert 'Ascend910B4' in env['device']
        assert 'enable_dynamic_cv_pipeline' not in env['intra_kwargs']
assert '403' in (root / 'ci-dispatch-result.txt').read_text()
print('Artifact integrity, frozen source, strict real-NPU results and pinned software stack verified.')
