# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Verify the softmax control and observed failures. Run with Python 3.10+ and a local FLA checkout."""
import argparse
import gzip
import hashlib
import io
import json
import math
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from verify_performance import FLAGS, verify_cache

if not __debug__:
    raise SystemExit('Run with Python assertions enabled.')
parser = argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, required=True, help='Git checkout containing the exact PR head')
args = parser.parse_args()
proof = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(archive, destination):
    destination.mkdir()
    with tarfile.open(archive, mode='r:gz') as package:
        entries = package.getmembers()
        assert sum(m.size for m in entries) < 64 * 1024**2
        assert len(entries) == len({m.name for m in entries}) < 100
        for m in entries:
            path = destination / m.name
            assert not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
            assert path.resolve().is_relative_to(destination) and m.isfile() and not path.exists()
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(package.extractfile(m).read())
    assert {m.name for m in entries} == set(load(destination / 'export-file-sha256.json')) | {'export-file-sha256.json'}


def verify_source(candidate, control):
    cmd = ['git', '-C', str(args.repo), 'archive', candidate['revision']]
    archive_bytes = subprocess.check_output(cmd)
    assert len(candidate['files']) == 867
    with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as archive:
        for path, expected in candidate['files'].items():
            assert hashlib.sha256(archive.extractfile(path).read()).hexdigest() == expected, path
        path = 'fla/ops/gsa/chunk_fwd.py'
        original = archive.extractfile(path).read()
        assert hashlib.sha256(original).hexdigest() != control['files'][path]
    # Apply the displayed diff only in memory. All hunks must match the PR file.
    before = original.splitlines(keepends=True)
    after = []
    i = 0
    patch = (proof / 'control.diff.txt').read_bytes().splitlines(keepends=True)
    assert patch[0].strip() == b'diff --git a/fla/ops/gsa/chunk_fwd.py b/fla/ops/gsa/chunk_fwd.py'
    for line in patch[4:]:
        if line.startswith(b'@@ '):
            start = int(line.split()[1][1:].split(b',')[0]) - 1
            assert start >= i
            after.extend(before[i:start])
            i = start
        else:
            assert line[:1] in (b' ', b'-', b'+')
            if line[:1] != b'+':
                assert line[1:] == before[i]
                i += 1
            if line[:1] != b'-':
                after.append(line[1:])
    assert hashlib.sha256(b''.join(after + before[i:])).hexdigest() == control['files'][path]


sealed = {}
for item in (proof / 'SHA256SUMS').read_text().splitlines():
    value, name = item.split('  ', 1)
    assert name not in sealed and (proof / name).resolve().is_relative_to(proof)
    assert not (proof / name).is_symlink() and sha(proof / name) == value, name
    sealed[name] = value
assert set(sealed) == {str(p.relative_to(proof)) for p in proof.rglob('*')
                       if p.is_file() and p.name != 'SHA256SUMS' and '__pycache__' not in p.parts}
scratch = tempfile.TemporaryDirectory(prefix='score-verify-', dir=Path.cwd())
folder = Path(scratch.name).resolve()
current = folder / 'score-control-950-36'
matrix = folder / 'score-matrix-950'
seeds = folder / 'score-seeds-950'
perf = folder / 'score-perf-950'
for destination in [current, matrix, seeds, perf]:
    extract(proof / (destination.name + '.tar.gz'), destination)


def check_receipt(path):
    report = load(path / 'export-file-sha256.json')
    for name, expected in report.items():
        assert (path / name).resolve().is_relative_to(path)
        assert sha(path / name) == expected
    return len(report)


def run_result(records, prefix, rc, size):
    budget = load(records / (prefix + '-budget.json'))
    assert budget['reason'] is None and budget['child_returncode'] == rc
    assert budget['watchdog_sha256'] == '465d320d0d5118ec395935239da732263685f5b5a619df8e9c30b9df9fd682a8'
    assert int((records / (prefix + '.exit')).read_text()) == rc
    cases = ET.parse(records / (prefix + '.xml')).findall('.//testcase')
    assert len(cases) == size and len({t.attrib['name'] for t in cases}) == size
    assert not any(t.find('error') is not None for t in cases)
    assert ('No running processes' in (records / ('npu-before.txt' if prefix == 'tests' else prefix + '-npu-before.txt')).read_text())
    return {t.attrib['name']: ('skipped' if t.find('skipped') is not None else
                              'failed' if t.find('failure') is not None else 'passed') for t in cases}


def check_metrics(row, count):
    assert len(row['metrics']) == len({m['name'] for m in row['metrics']}) == count
    failed = []
    for metric in row['metrics']:
        assert metric['finite'] and metric['tolerance'] == 0.005
        assert all(math.isfinite(metric[k]) and metric[k] >= 0 for k in ('relative_rms', 'max_abs'))
        assert metric['passed'] == (metric['max_abs'] <= 1e-6 or metric['relative_rms'] < 0.005)
        if not metric['passed']:
            failed.append(metric['name'])
    assert row['failed_metrics'] == failed
    assert row['device'] == 'Ascend950PR_9579'
    assert row['flags'] == {'FLA_CI_ENV': '0', 'TRITON_F32_DEFAULT': 'ieee',
                            'TRITON_INTERPRET': None, 'FLA_DISABLE_BACKEND_DISPATCH': None}
    return {m['name']: m['relative_rms'] for m in row['metrics']}


result = {'research_only': True, 'production_changed': False, 'files_checked': {}, 'state': {}, 'gsa': {}}
for root in [current, matrix, seeds]:
    result['files_checked'][root.name] = check_receipt(root)
    for file in ['control-manifest.json', 'score_fwd.py']:
        assert sha(root / file) == sha(perf / file)
candidate = load(perf / 'candidate-manifest.json')
control = load(perf / 'control-manifest.json')
assert control['base'] == candidate['revision'] == '15cde9b40dcb28b63b0f80427c9b038db9f9607f'
assert control['files'] == {**candidate['files'], 'fla/ops/gsa/chunk_fwd.py': sha(current / 'score_fwd.py')}
assert candidate['files'] != control['files']
result['local_variant'] = control['revision']
result['candidate'] = candidate['revision']
cases = ['layer-gsa-dense-bf16', 'layer-gsa-packed-bf16']
frozen = 'frozen-random-state'
reference_cases = run_result(current / 'control-records', 'tests', 0, 10)
assert set(reference_cases.values()) == {'passed'}
assert sha(matrix / 'candidate-manifest.json') == sha(perf / 'candidate-manifest.json')
verify_source(candidate, control)
assert (current / 'control.exit').read_text().strip() == '0'
assert sha(current / 'inputs.txt') == sha(matrix / 'inputs.txt')
for line in (current / 'inputs.txt').read_text().splitlines():
    expected, name = line.split('  ', 1)
    if name == 'candidate.tar.gz':
        assert expected == candidate['archive_sha256']
    elif name.startswith('test_review_layer_'):
        assert sha(proof / 'methods' / (name + '.txt')) == expected
    else:
        assert sha(perf / Path(name).name) == expected
for base in [current, matrix, seeds]:
    for name in ['benchmark_contract.py', 'layer_benchmark_contract.py']:
        assert sha(base / name) == sha(perf / name)
assert sha(seeds / 'candidate-manifest.json') == sha(perf / 'candidate-manifest.json')
for stack in ['legacy-candidate-state', 'legacy-control-state', 'legacy-control-gsa', 'current-control-gsa']:
    env = load(matrix / stack / 'test-records/env.json')
    assert env['flags'] == FLAGS
    assert env['versions']['torch-npu'] == ('2.9.0.post6' if stack.startswith('legacy') else '2.10.0.post7')
    assert env['versions']['triton-ascend'] == ('3.2.2' if stack.startswith('legacy') else '3.6.0')
for platform, version in [('legacy', '3.2.2'), ('current', '3.6.0')]:
    for label, manifest in [('candidate', candidate), ('control', control)]:
        if platform == 'current':
            state_dir = perf if label == 'candidate' else current
        else:
            state_dir = matrix / (platform + '-' + label + '-state')
            env = load(state_dir / 'test-records/env.json')
            assert env['manifest_sha256'] == sha(matrix / (label + '-manifest.json'))
            assert env['cann'] == 'Version=9.1.0' and env['device'] == 'Ascend950PR_9579'
            assert env['versions']['torch-npu'] == '2.9.0.post6'
            runs = run_result(state_dir / 'test-records', 'tests', int(label == 'candidate'), 10)
            assert runs.keys() == reference_cases.keys()
            for test_name, status in runs.items():
                bad = 'frozen-random-state' in test_name or ('benchmark_contract' in test_name and 'bf16' in test_name)
                assert status == ('failed' if label == 'candidate' and bad else 'passed')
        for case in cases:
            cache = load(state_dir / 'layer-coherent-cache-records' / f'{label}-{case}.json')
            assert cache['passed'] and cache['source_sha256'] == manifest['files']
            assert cache['versions']['triton-ascend'] == version and cache['revision'] == manifest['revision']
            for mode in (frozen, 'no-initial-state'):
                row = load(state_dir / 'layer-state-diagnostic-records' / f'{label}-{case}-{mode}.json')
                baseline = load(perf / 'layer-state-diagnostic-records' / f'candidate-{case}-{mode}.json')
                assert row['case'] == case and row['mode'] == mode
                assert row['versions']['triton-ascend'] == version
                assert row['source_sha256'] == manifest['files'] and row['revision'] == manifest['revision']
                assert all(row[k] == baseline[k] for k in ['input_sha256', 'upstream_gradient_sha256'])
                scores = check_metrics(row, 10 if mode == frozen else 8)
                assert bool(row['failed_metrics']) == (mode == frozen and label == 'candidate')
                result['state'][f'{version} {label} {case} {mode}'] = {
                    'failed': row['failed_metrics'], 'maximum': max(scores.values()), 'ratios': scores,
                }
    records = matrix / (platform + '-control-gsa') / 'test-records'
    env = load(records / 'env.json')
    assert env['manifest_sha256'] == sha(matrix / 'control-manifest.json')
    assert env['device'] == 'Ascend950PR_9579' and env['cann'] == 'Version=9.1.0'
    assert env['versions']['triton-ascend'] == version
    tests = run_result(records, 'tests', 0, 76)
    ordinary_file = gzip.decompress((proof / 'ordinary-gsa.xml.gz').read_bytes())
    assert hashlib.sha256(ordinary_file).hexdigest() == 'ca98b82b55d34cc83c068134233cdaf80a4814ec462bd7911a99e7eeb59ab9a4'
    ordinary = ET.fromstring(ordinary_file).findall('.//testcase')
    assert len(ordinary) == 76 and all(c.find('error') is None and c.find('failure') is None for c in ordinary)
    assert tests == {c.attrib['name']: ('skipped' if c.find('skipped') is not None else 'passed') for c in ordinary}
    result['gsa'][version] = dict(Counter(tests.values()))
result['fresh_state_seeds'] = {}
for label, manifest in [('candidate', candidate), ('control', control)]:
    states = seeds / 'seed-records'
    tests = run_result(states, label, int((states / (label + '.exit')).read_text()), 32)
    assert int((states / (label + '.exit')).read_text()) == int('failed' in tests.values())
    for case in cases:
        worst = {}
        failures = Counter()
        failed_cases = []
        original = load(perf / 'layer-state-diagnostic-records' / f'candidate-{case}-{frozen}.json')
        digests = set()
        for seed in range(4300, 4316):
            row = load(states / f'{label}-{case}-{seed}.json')
            baseline = load(states / f'candidate-{case}-{seed}.json')
            assert row['state_seed'] == seed and row['case'] == case
            assert row['revision'] == manifest['revision'] and row['manifest_sha256'] == sha(seeds / (label + '-manifest.json'))
            assert row['versions'] == original['versions']
            assert row['upstream_gradient_sha256'] == original['upstream_gradient_sha256']
            assert row['input_sha256'] == baseline['input_sha256']
            for name in ('q', 'k', 'v', 's', 'g'):
                assert row['input_sha256'][name] == original['input_sha256'][name]
            digests.add((row['input_sha256']['hk0'], row['input_sha256']['hv0']))
            for name, value in check_metrics(row, 10).items():
                worst[name] = max(value, worst.get(name, 0))
            failures.update(row['failed_metrics'])
            if row['failed_metrics']:
                failed_cases.append(seed)
            assert tests[f'test_bf16_state_seed[{case}-{seed}]'] == ('failed' if row['failed_metrics'] else 'passed')
        assert len(digests) == 16
        result['fresh_state_seeds'][f'{label} {case}'] = {
            'failed_seeds': failed_cases, 'failure_counts': dict(failures), 'worst_relative_rms': worst,
            'passed': 16 - len(failed_cases),
        }
assert result == load(proof / 'state-results.json')
assert [item['passed'] for item in result['fresh_state_seeds'].values()] == [0, 0, 11, 13]
assert int((perf / 'score-perf.exit').read_text()) == 0
result['files_checked'][perf.name] = check_receipt(perf)
receipts = proof / 'ordinary-head'
hashes = load(receipts / 'fixture-hashes.json')
assert len(hashes) == 12
for name in ('layer-state-diagnostic-records', 'layer-coherent-cache-records'):
    for item in (perf / name).glob('control-*.json'):
        assert sha(item) == sha(current / name / item.name)
    for item in (perf / name).glob('candidate-*.json'):
        assert sha(item) == hashes[name + '/' + item.name]
    original_xml = gzip.decompress((receipts / name / 'candidate.xml.gz').read_bytes())
    assert hashlib.sha256(original_xml).hexdigest() == hashes[name + '/candidate.xml']
    for filename in ['candidate.exit', 'candidate-budget.json']:
        assert sha(receipts / name / filename) == hashes[name + '/' + filename]
    code = int(name == 'layer-state-diagnostic-records')
    assert int((receipts / name / 'candidate.exit').read_text()) == code
    budget = load(receipts / name / 'candidate-budget.json')
    assert budget['reason'] is None and budget['child_returncode'] == code
    original_tests = ET.fromstring(original_xml).findall('.//testcase')
    assert len(original_tests) == (4 if code else 2)
    assert all(t.find('error') is None and t.find('skipped') is None for t in original_tests)
    assert {t.attrib['name'] for t in original_tests if t.find('failure') is not None} == (
        {f'test_layer_state_diagnostic[{case}-{frozen}]' for case in cases} if code else set())
performance = verify_cache(perf, {k: perf / (k + '-manifest.json') for k in ['candidate', 'control']},
                           lambda name: perf / name, {'candidate': 48, 'control': 49})
assert json.loads(json.dumps(performance)) == load(proof / 'timings.json')
for row in performance['timings'].values():
    for name, delta in [('forward', 32768), ('forward_backward', 0)]:
        assert row['control'][name]['peak_increment_bytes'] - row['candidate'][name]['peak_increment_bytes'] == delta
scratch.cleanup()
print(json.dumps({k: v for k, v in result.items() if k != 'state'}, indent=2))
print('Checks agree with the raw exits, including the 8 residual control failures. Four timed contracts verified.')
