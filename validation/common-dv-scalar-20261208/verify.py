# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Audit captured NPU records without claiming independent hardware execution."""
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
manifest = json.loads((HERE / 'source-manifest.json').read_text())

for line in (HERE / 'SHA256SUMS').read_text().splitlines():
    expected, name = line.split('  ', 1)
    assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected, name

for platform in ('A3', '950'):
    records = HERE / platform / 'records'
    for snapshot in ('base', 'candidate'):
        env = json.loads((records / f'{snapshot}-environment.json').read_text())
        assert env['packages']['triton-ascend'] == '3.2.2'
        assert env['runtime_flags']['FLA_CI_ENV'] == '0'
        assert env['runtime_flags']['TRITON_F32_DEFAULT'] == 'ieee'
        assert not env['runtime_flags']['TRITON_INTERPRET']
        assert not env['runtime_flags']['FLA_DISABLE_BACKEND_DISPATCH']
        assert f'/{snapshot}/fla/' in env['fla_module']
        assert env['device'] == ('Ascend910_9382' if platform == 'A3' else 'Ascend950PR_9579')
        if snapshot == 'candidate':
            assert env['guard_flags'] == {
                'IS_ASCEND_950PR': platform == '950',
                'TRITON_ASCEND_ABOVE_3_2_2': True,
                'TRITON_ASCEND_ABOVE_3_2_2_POST2': False,
            }
        for path, actual in env['source_sha256'].items():
            ref = manifest['revisions'][snapshot]
            if snapshot == 'base' and path == 'tests/ops/common/test_chunk_o.py':
                ref = manifest['revisions']['candidate']
            blob = subprocess.check_output(['git', '-C', str(REPO), 'show', f'{ref}:{path}'])
            assert actual == hashlib.sha256(blob).hexdigest(), (platform, snapshot, path)
        rows = list(ET.parse(records / f'{snapshot}-direct.xml').getroot().iter('testcase'))
        assert len(rows) == 14
        assert not any(c.find('error') is not None or c.find('skipped') is not None for c in rows)
        failed = [c for c in rows if c.find('failure') is not None]
        expected_failures = 9 if platform == '950' and snapshot == 'base' else 0
        assert len(failed) == expected_failures
        assert all('gamma' in c.attrib['name'] or 'launch-chunks' in c.attrib['name'] for c in failed)
        assert (records / f'{snapshot}-direct.exit').read_text().strip() == str(bool(failed) * 1)
        if failed:
            assert not list(records.glob(f'round*/{snapshot}-scalar-latency.json'))
            continue
        for number in (1, 2, 3):
            report = json.loads((records / f'round{number}' / f'{snapshot}-scalar-latency.json').read_text())
            assert report['commit'] == manifest['revisions'][snapshot]
            assert report['source_sha256'] == env['source_sha256']['fla/ops/common/backends/triton_ascend/chunk_o.py']
            assert report['reference_sha256'] == env['source_sha256']['tests/ops/common/test_chunk_o.py']
            assert len(report['records']) == 4
            for case in report['records']:
                assert case['reference_passed']
                assert len(case['samples_ms']) == 100
                assert case['median_ms'] == statistics.median(case['samples_ms'])
                assert all(t > 0 for t in case['samples_ms'])
    if platform == 'A3':
        parity = json.loads((records / 'output-parity-all-rounds.json').read_text())
        assert len(parity) == 12 and all(parity.values())

print('Verified checksums, exact base/PR source, strict flags, A3 14/14 and 950 5/14 vs 14/14 gates, and three-round scalar latency records.')
print('Captured author-run NPU evidence; no independent hardware run or first-fixed-release claim.')
