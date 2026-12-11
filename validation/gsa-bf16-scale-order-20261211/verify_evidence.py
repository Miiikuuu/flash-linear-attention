# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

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
sources = json.loads((root / 'SOURCES.json').read_text())
integration = json.loads((root / 'integration-overrides.json').read_text())


def source(snapshot, path):
    if snapshot == 'integration' and path in integration:
        return (root / integration[path]).read_bytes()
    if path == 'fla/ops/gsa/chunk_fwd.py':
        if snapshot in ['scale-order', 'integration', 'ablation-fwd-only']:
            return (root / 'source/chunk_fwd.py').read_bytes()
        if snapshot in ['bf16-control', 'ablation-bwd-only']:
            return (root / 'source/chunk_fwd_control.py').read_bytes()
    if path == 'fla/ops/gsa/chunk_bwd.py' and snapshot in ['scale-order', 'integration', 'ablation-bwd-only']:
        return (root / 'source/chunk_bwd.py').read_bytes()
    return subprocess.check_output(['git', '-C', str(repo), 'show', f'{sources["baseline"]}:{path}'])


def hashes(data, snapshot):
    for path, expected in data['source_sha256'].items():
        assert hashlib.sha256(source(snapshot, path)).hexdigest() == expected, (snapshot, path)


def junit(prefix, passed, failed=0, skipped=0):
    assert prefix.with_suffix('.exit').read_text().strip() == ('1' if failed else '0'), prefix
    cases = ET.parse(prefix.with_suffix('.xml')).findall('.//testcase')
    assert len(cases) == passed + failed + skipped, prefix
    assert sum(c.find('skipped') is not None for c in cases) == skipped, prefix
    assert sum(c.find('failure') is not None or c.find('error') is not None for c in cases) == failed, prefix


def flags(data):
    values = data['flags']
    assert values['FLA_CI_ENV'] == '0' and values['TRITON_F32_DEFAULT'] == 'ieee'
    assert all(values[n] is None for n in ['TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN'])


for line in (root / 'SHA256SUMS').read_text().splitlines():
    expected, path = line.split('  ', 1)
    assert hashlib.sha256((root / path).read_bytes()).hexdigest() == expected, path

for platform in ['a2', 'a3', '950-legacy', '950-pinned']:
    records = root / platform / 'records'
    version = '3.6.0' if platform == '950-pinned' else '3.2.2'
    runtime = json.loads((root / platform / 'runtime.json').read_text())
    assert runtime['versions']['triton-ascend'] == version
    assert runtime['sdk'].endswith('cann-sdk-9.1.0')
    assert any('libascendcl.so' in path for path in runtime['loaded_libraries'])
    for snapshot in ['bf16-control', 'scale-order']:
        data = json.loads((records / f'{snapshot}-environment.json').read_text())
        assert data['snapshot'] == snapshot
        assert data['versions']['triton-ascend'] == version
        hashes(data, snapshot)
        flags(data)
    failed = 1 if platform in ['a2', 'a3'] else 0
    junit(records / 'bf16-control', 3 - failed, failed=failed)
    if failed:
        assert 'dq diff: 0.009277 ratio: 0.005810' in (records / 'bf16-control.log').read_text()
    junit(records / 'scale-order', 3)
    junit(records / 'scale-order-full', 67, skipped=5)
    data = json.loads((root / platform / 'integration-records/source.json').read_text())
    assert data['revision'] == sources['integration']
    assert data['parents'] == [sources['scale-order'], '8354b1f24f78b19d44116d2a1cd8a67398fbf7ae']
    assert data['packages']['triton-ascend'] == version
    hashes(data, 'integration')
    flags(data)
    junit(root / platform / 'integration-records/check', 21)
junit(root / 'integration-host', 50)

for snapshot, passed, failed in [('ablation-fwd-only', 1, 0), ('ablation-bwd-only', 0, 1)]:
    path = root / 'a2/records'
    hashes(json.loads((path / f'{snapshot}-environment.json').read_text()), snapshot)
    junit(path / snapshot, passed, failed=failed)
assert 'dq diff: 0.009277 ratio: 0.005810' in (root / 'a2/records/ablation-bwd-only.log').read_text()
assert 'dq diff: 0.003906 ratio: 0.004299' in (root / 'a2/records/ablation-fwd-only.log').read_text()

records = root / 'a3/records'
for snapshot in ['baseline', 'scale-order']:
    extra = json.loads((records / f'{snapshot}-extra-v2.json').read_text())
    hashes(extra, snapshot)
    assert len(extra['cases']) == 6
    assert sum(row['passed'] for row in extra['cases']) == 2
    assert sum(row.get('skipped', False) for row in extra['cases']) == 1
    assert sum('error' in row for row in extra['cases']) == 3
    assert all('dg diff:' in row['error'] for row in extra['cases'] if 'error' in row)
    assert (records / f'{snapshot}-extra-v2.exit').read_text().strip() == '1'

reports = []
for label in ['baseline-r1', 'scale-order-r1', 'scale-order-r2', 'baseline-r2']:
    assert (records / f'{label}-measure.exit').read_text().strip() == '0'
    assert 'Timeout (' not in (records / f'{label}-measure.log').read_text()
    report = json.loads((records / f'{label}-measure.json').read_text())
    hashes(report, report['snapshot'])
    assert report['versions']['triton-ascend'] == '3.2.2' and report['device'] == 'Ascend910_9382'
    assert len(report['rows']) == 2
    for row in report['rows']:
        assert row['reference_passed_with_poisoning']
        for measurement in row['timings'].values():
            values = measurement['samples_ms']
            assert len(values) == 100 and all(math.isfinite(v) and v > 0 for v in values)
            assert statistics.median(values) == measurement['median_ms']
    reports.append(report)
summary = []
for case in ['dense', 'packed']:
    for mode in ['stage_forward', 'public_forward', 'public_forward_backward']:
        samples = {side: [v for report in reports if report['snapshot'] == side
                          for row in report['rows'] if row['case'] == case
                          for v in row['timings'][mode]['samples_ms']] for side in ['baseline', 'scale-order']}
        before, after = (statistics.median(samples[side]) for side in ['baseline', 'scale-order'])
        summary.append({'case': case, 'mode': mode, 'baseline_pooled_ms': before,
                        'candidate_pooled_ms': after, 'change_percent': 100 * (after / before - 1)})
assert summary == json.loads((root / 'benchmark-summary.json').read_text())
for case, expected_delta, shape in [('dense', -99328, [2, 65, 2, 32]), ('packed', -66048, [1, 65, 2, 32])]:
    rows = {side: [row for report in reports if report['snapshot'] == side
                   for row in report['rows'] if row['case'] == case] for side in ['baseline', 'scale-order']}
    peaks = {side: [r['stage_peak']['peak_delta_bytes'] for r in rows[side]] for side in rows}
    assert len(set(peaks['baseline'])) == len(set(peaks['scale-order'])) == 1
    assert peaks['scale-order'][0] - peaks['baseline'][0] == expected_delta
    assert rows['baseline'][0]['stage_peak']['before_bytes'] == rows['scale-order'][0]['stage_peak']['before_bytes']
    for side in rows:
        for row in rows[side]:
            inter = [a for a in row['allocations'] if a['shape'] == shape and a['dtype'] == 'torch.float32']
            assert bool(inter) == (side == 'baseline')

for snapshot, workspace in [('baseline', 32768), ('scale-order', 24576)]:
    assert (records / f'{snapshot}-profile.exit').read_text().strip() == '0'
    launches = json.loads((records / f'{snapshot}-v2-launches.json').read_text())
    inter = next(row for row in launches if row['name'] == 'chunk_gsa_fwd_kernel_inter')
    assert inter['workspace_bytes_per_program'] == workspace and math.prod(inter['grid']) == 8
    assert inter['workspace_bytes_total'] == workspace * 8
    profile = next((root / 'a3/profile').glob(f'{snapshot}-scale-order_*'))
    rows = list(csv.DictReader(next(profile.rglob('kernel_details.csv')).open()))
    assert rows and all(float(row['Duration(us)']) > 0 for row in rows)
    assert any(row['Name'] == 'chunk_gsa_fwd_kernel_inter' for row in rows)
    assert any(row['Name'] == 'chunk_gsa_fwd_kernel_intra' for row in rows)

print('Verified BF16-storage candidate: source/flags, four full native gates, four integrations, ablations, limits and measurements.')
