# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_cases(path, count, method=None):
    report = read(path)
    cases = report['cases']
    assert len(cases) == count, path
    for case in cases:
        if case.get('skipped'):
            assert case['reason'] == 'Current CI do not support this config', path
        else:
            assert case.get('passed', case.get('reference_passed')), (path, case)
        for key in ['repeat_gradients_bitwise_equal', 'inputs_unchanged']:
            if key in case:
                assert case[key], (path, key)
    if method:
        assert report['method_sha256'] == digest(ROOT / 'methods' / (method + '.txt')), path
    for name, sha in report.get('source_sha256', {}).items():
        assert digest(REPO / name) == sha, (path, name)
    return report


def check_xml(path, tests, skipped):
    suite = ET.parse(path).getroot().find('testsuite')
    assert suite is not None, path
    actual = tuple(int(suite.attrib[key]) for key in ['tests', 'skipped', 'failures', 'errors'])
    assert actual == (tests, skipped, 0, 0), (path, actual)
    assert len(suite.findall('testcase')) == tests, path


def main():
    payload = read(ROOT / 'payload-sha256.json')
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and p.name != 'payload-sha256.json'}
    assert actual == set(payload), 'Unexpected or missing payload files'
    for name, sha in payload.items():
        assert digest(ROOT / name) == sha, name
    source = read(ROOT / 'source-manifest-shared-scan.json')
    integration = read(ROOT / 'source-manifest-shared-integration.json')
    for manifest in [source, read(ROOT / 'baseline-invariants.json')]:
        for name, sha in manifest['files'].items():
            assert digest(REPO / name) == sha, name
    for name, sha in integration['files'].items():
        copy = ROOT / 'integration-source' / (name + '.txt')
        assert digest(copy if copy.exists() else REPO / name) == sha, name
    for platform in ['A2', 'A3', '950-pinned', '950-legacy']:
        tag = 'shared-' + platform
        base = ROOT / 'records' / platform
        assert read(base / 'shared-scan-source-verified.json') == source, platform
        assert read(base / 'shared-integration-verified.json') == integration, platform
        records = base / (tag + '-records')
        env = read(records / 'environment.json')
        runtime_files = {name: sha for name, sha in source['files'].items() if not name.endswith('/cumsum.py')}
        assert env['source_sha256'] == runtime_files, platform
        flags = env['flags']
        assert flags['FLA_CI_ENV'] == '0' and flags['TRITON_F32_DEFAULT'] == 'ieee', platform
        for key in ['TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN']:
            assert flags[key] is None, (platform, key)
        assert env['versions']['triton-ascend'] == ('3.6.0' if platform == '950-pinned' else '3.2.2'), platform
        if platform == '950-pinned':
            assert env['versions']['torch'] == '2.10.0+cpu', platform
            assert env['versions']['torch-npu'] == '2.10.0.post7', platform
        check_xml(records / 'full.xml', 124, 5)
        for group in ['range', 'mixed', 'backward', 'production', 'extra', 'repeat', 'full']:
            assert (records / (group + '.exit')).read_text().strip() == '0', (platform, group)
            resource = read(records / (group + '.resource.json'))
            assert resource['child_returncode'] == 0 and resource['reason'] is None, (platform, group)
        check_cases(records / (tag + '.json'), 7)
        check_cases(records / (tag + '-mixed-rows.json'), 4, 'probe_mixed_rows.py')
        check_cases(records / (tag + '-range-backward.json'), 6, 'probe_range_backward_diagnose.py')
        check_cases(records / (tag + '-production.json'), 2, 'probe_production.py')
        extra = check_cases(records / (tag + '-extra-v2.json'), 6)
        assert sum(bool(case.get('skipped')) for case in extra['cases']) == 1, platform
        check_cases(records / 'repeat-backward.json', 2, 'probe_repeat_backward.py')
        joined = base / (tag + '-integration-records')
        assert (joined / 'integration.exit').read_text().strip() == '0', platform
        check_xml(joined / 'integration.xml', 21, 0)
        heads = base / (tag + '-heads-records')
        assert (heads / 'heads.exit').read_text().strip() == '0', platform
        check_cases(heads / (tag + '-sub16-heads.json'), 2, 'probe_sub16_heads.py')
    measure = ROOT / 'measure' / 'A3'
    for index, label in [(1, 'vector-products'), (2, 'shared-scan'), (3, 'shared-scan'), (4, 'vector-products')]:
        assert (measure / f'{index}.exit').read_text().strip() == '0', index
        report = read(measure / f'{label}-{index}-production.json')
        for case in report['cases']:
            assert case['passed'], (index, case['name'])
            for mode in ['forward', 'training']:
                assert len(case['timings'][mode]['samples_ms']) == 100, (index, mode)
    assert (measure / 'profile.exit').read_text().strip() == '0'
    rows = list(csv.DictReader(next(measure.rglob('kernel_details.csv')).open()))
    assert len(rows) == 51
    assert any(float(row['aic_mac_time(us)'] or 0) > 0 for row in rows)
    assert any(float(row['aiv_vec_time(us)'] or 0) > 0 for row in rows)
    assert all(item['unchanged'] for item in read(ROOT / 'original-seals.json'))
    print(f'PASS: {len(payload)} payload hashes; source/invariants; four native rows; integration; ABBA/profile.')


if __name__ == '__main__':
    main()
