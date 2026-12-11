# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import ast
import csv
import hashlib
import json
import math
import statistics
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parents[1]
sources = json.loads((root / 'SOURCE_MAP.json').read_text())


def blob(revision, path):
    return subprocess.check_output(['git', '-C', str(repo), 'show', f'{revision}:{path}'])


def source(snapshot, path):
    info = sources[snapshot]
    override = info['overrides'].get(path)
    return (root / override).read_bytes() if override else blob(info['base_revision'], path)


def environment(path, snapshot):
    data = json.loads((root / path).read_text())
    if 'revision' in data:
        assert data['revision'] == sources[snapshot]['revision']
    else:
        assert data['snapshot'] == snapshot
    assert data['flags']['FLA_CI_ENV'] == '0' and data['flags']['TRITON_F32_DEFAULT'] == 'ieee'
    assert all(data['flags'][name] is None for name in [
        'TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN',
    ])
    assert data['versions']['triton-ascend'] == '3.2.2'
    for name, expected in data['source_sha256'].items():
        assert hashlib.sha256(source(snapshot, name)).hexdigest() == expected, (path, name)


def junit(path, passed, failed=0, skipped=0, exit_code=0):
    prefix = root / path
    assert prefix.with_suffix('.exit').read_text().strip() == str(exit_code), path
    cases = ET.parse(prefix.with_suffix('.xml')).findall('.//testcase')
    assert len(cases) == passed + failed + skipped, path
    assert sum(c.find('failure') is not None or c.find('error') is not None for c in cases) == failed, path
    assert sum(c.find('skipped') is not None for c in cases) == skipped, path


for line in (root / 'SHA256SUMS').read_text().splitlines():
    expected, name = line.split('  ', 1)
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name

for name in ['baseline', 'bf16-control', 'full-chunk', 'smaller-reduction']:
    environment(f'a2/records/{name}-environment.json', name)
    junit(f'a2/records/{name}', 3 if name == 'baseline' else 2,
          failed=0 if name == 'baseline' else 1, exit_code=0 if name == 'baseline' else 1)
    if name != 'baseline':
        assert 'dq diff: 0.009277 ratio: 0.005810' in (root / f'a2/records/{name}.log').read_text()

for name in sources:
    assert source(name, 'tests/conftest.py') == source('baseline', 'tests/conftest.py')
    assert source(name, 'tests/ops/test_gsa.py') == source('baseline', 'tests/ops/test_gsa.py')
    baseline = ast.parse(source('baseline', 'tests/ops/common/test_chunk_h.py'))
    actual = ast.parse(source(name, 'tests/ops/common/test_chunk_h.py'))
    old_fn = next(n for n in baseline.body if isinstance(n, ast.FunctionDef) and n.name == 'test_chunk_state_poisoned_tail')
    new_fn = next(n for n in actual.body if isinstance(n, ast.FunctionDef) and n.name == old_fn.name)
    assert ast.dump(old_fn, include_attributes=False) == ast.dump(new_fn, include_attributes=False), name

for name in ['allocation', 'forward-allocation']:
    environment(f'a3-allocation/gate-records/{name}-post-environment.json', name)
    junit(f'a3-allocation/gate-records/{name}-states-gla', 55)
junit('a3-allocation/gate-records/baseline-empty', 3)
junit('a2-allocation/gate-records/baseline-empty', 3)
junit('a2-allocation/gate-records/allocation-states', 11)
junit('a2-allocation/gate-records/allocation-gsa', 67, skipped=5)
for platform, cancelled in [('a2-allocation', 'gla'), ('950-legacy-allocation', 'gsa')]:
    environment(f'{platform}/final-records/environment.json', 'forward-allocation')
    junit(f'{platform}/final-records/states', 11)
    assert (root / f'{platform}/final-records/{cancelled}.exit').read_text().strip() == '143'
    assert json.loads((root / platform / 'validation-stopped.json').read_text())['cancelled_groups_are_not_counted_as_passes']
junit('950-legacy-allocation/final-records/gla', 44)
assert not (root / '950-pinned-unrun/final-records').exists()

summary = {}
for label, folder, prefix, rounds, baseline, candidate, count in [
    ('tile16', 'a3-tiling/benchmark-records', '', 2, 'baseline', 'state-bk16', 5),
    ('all-allocations', 'a3-allocation/benchmark-records', '', 2, 'boundary-baseline', 'allocation', 5),
    ('forward-only', 'a3-allocation/benchmark-records', 'forward-', 4, 'boundary-baseline', 'forward-allocation', 7),
]:
    reports = {}
    for side, snapshot in [('baseline', baseline), ('candidate', candidate)]:
        for number in range(1, rounds + 1):
            path = root / folder / f'{prefix}{side}-r{number}'
            assert path.with_suffix('.exit').read_text().strip() == '0'
            data = json.loads(path.with_suffix('.json').read_text())
            assert len(data['records']) == count and all(r['reference_passed'] for r in data['records'])
            for name, expected in data['source_sha256'].items():
                assert hashlib.sha256(source(snapshot, name)).hexdigest() == expected
            for row in data['records']:
                for measurement in row['measurements']:
                    for mode in ['forward', 'forward_backward']:
                        if mode in measurement:
                            values = measurement[mode]['samples_ms']
                            assert len(values) == 100 and all(math.isfinite(v) and v > 0 for v in values)
                            assert statistics.median(values) == measurement[mode]['median_ms']
            reports[f'{side}{number}'] = data
    rows = []
    for i, case in enumerate(reports['baseline1']['records']):
        for j, measurement in enumerate(case['measurements']):
            for mode in ['forward', 'forward_backward']:
                if mode not in measurement:
                    continue
                samples = {side: [v for n in range(1, rounds + 1)
                                  for v in reports[f'{side}{n}']['records'][i]['measurements'][j][mode]['samples_ms']]
                           for side in ['baseline', 'candidate']}
                before, after = (statistics.median(samples[side]) for side in ['baseline', 'candidate'])
                rows.append({'case': case['case'], 'entry': measurement['entry'], 'mode': mode,
                             'baseline_pooled_ms': before, 'candidate_pooled_ms': after,
                             'change_percent': 100 * (after / before - 1),
                             'baseline_round_medians_ms': [reports[f'baseline{n}']['records'][i]['measurements'][j][mode]['median_ms']
                                                           for n in range(1, rounds + 1)],
                             'candidate_round_medians_ms': [reports[f'candidate{n}']['records'][i]['measurements'][j][mode]['median_ms']
                                                            for n in range(1, rounds + 1)]})
    summary[label] = rows
assert summary == json.loads((root / 'benchmark-summary.json').read_text())
csv_path = next((root / 'native-profile').rglob('kernel_details.csv'))
rows = list(csv.DictReader(csv_path.open()))
assert len(rows) == 28 and abs(sum(float(r['Duration(us)']) for r in rows) - 1381.08) < 0.0001
assert any(float(r.get('cube_utilization(%)') or 0) > 0 for r in rows)
assert (root / 'native-profile/reanalysis.exit').read_text().strip() == '0'
assert json.loads((root / 'original-archive-seals.json').read_text()) == json.loads(
    (root.parent / 'gsa-review-completion-20261210/original-archive-seals.json').read_text())
print('Verified frozen source, original assertions/poisoning, explicit failures/cancellations, benchmark samples and native trace.')
