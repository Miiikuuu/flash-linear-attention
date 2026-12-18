# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Replay the 950PR cache and asymmetric GLA benchmark checks with the standard library."""
import csv
import gzip
import hashlib
import json
import math
import statistics
import xml.etree.ElementTree as ET

if not __debug__:
    raise SystemExit('Assertions required.')

FLAGS = {'FLA_CI_ENV': '0', 'TRITON_F32_DEFAULT': 'ieee', 'TRITON_INTERPRET': None,
         'FLA_DISABLE_BACKEND_DISPATCH': None, 'SKIP_TEST_CHUNK_VARLEN': None, 'MAX_JOBS': '1'}
VERSIONS = {'torch': '2.10.0+cpu', 'torch-npu': '2.10.0.post7', 'triton-ascend': '3.6.0'}
COLLECTOR = '12da3090b71e71c5b815b61082f0a174d50b9c5575c9f96ca7f3bd0e7650745a'
WATCHDOG = '465d320d0d5118ec395935239da732263685f5b5a619df8e9c30b9df9fd682a8'
MODES = ('forward', 'forward_backward')
CASES = [(f'layer-gsa-{shape}-bf16', mode) for mode in ('no-initial-state', 'coherent-cache')
         for shape in ('dense', 'packed')]


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_environment(row, revision):
    assert row['revision'] == revision and row['device'] == 'Ascend950PR_9579'
    assert row['flags'] == FLAGS and row['versions'] == VERSIONS


def stage(path, name, tests=None):
    assert (path / 'finished').read_text().strip() == 'finished'
    assert (path / f'{name}.exit').read_text().strip() == '0'
    budget = load(path / f'{name}-budget.json')
    assert budget['child_returncode'] == 0 and budget['reason'] is None and budget['watchdog_sha256'] == WATCHDOG
    assert 'No running processes' in (path / f'{name}-npu-before.txt').read_text()
    if tests:
        xml = path / f'{name}.xml'
        cases = ET.fromstring(xml.read_bytes() if xml.exists() else gzip.decompress(
            (path / f'{name}.xml.gz').read_bytes())).findall('.//testcase')
        assert len(cases) == len(tests) and {case.attrib['name'] for case in cases} == tests
        assert not any(c.find(k) is not None for c in cases for k in ('failure', 'error', 'skipped'))


def profiles(path, expected, prefix):
    result = {}
    for label, count in expected.items():
        stage(path, label + '-profile')
        info = load(path / f'{label}-trace.json')
        assert info['file'] == f'{label}-kernel_details.csv' and info['collector_sha256'] == COLLECTOR
        trace = path / info['file']
        assert digest(trace) == info['sha256']
        with trace.open(newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == info['kernel_rows'] == count
        assert all(0 < float(row['Duration(us)']) < math.inf for row in rows)
        kernels = [row for row in rows if prefix in row['Name']]
        for key in ('aic_mac_ratio', 'aiv_vec_ratio'):
            assert kernels and all(0 <= float(row[key]) <= 1 for row in kernels)
            assert any(float(row[key]) > 0 for row in kernels)
        result[label] = {'rows': count, 'cast_rows': sum('Cast' in row['Name'] for row in rows),
                         'kernel_us': [(row['Name'], float(row['Duration(us)'])) for row in kernels]}
    return result


def timed_rounds(path, labels):
    last_end = 0
    result = {label: [] for label in labels}
    for phase, order in [('a', labels), ('b', labels[::-1])]:
        for label in order:
            stage(path, f'{label}-{phase}')
            run = load(path / f'{label}-{phase}.json')
            assert last_end < run['start_ns'] < run['end_ns']
            last_end = run['end_ns']
            result[label].append(run)
    return result


def aggregate(runs, memory=False):
    medians = {}
    assert len(runs) == 2
    for name in MODES:
        samples, increments, separate = [], [], []
        for run in runs:
            row = run[name]
            times = row['samples_ms']
            assert len(times) == 30 and all(0 < t < math.inf for t in times)
            assert row['median_ms'] == statistics.median(times)
            samples.extend(times)
            separate.append(row['median_ms'] * 1000)
            if memory:
                peaks = row['allocator_bytes']
                assert len(peaks) == 3
                for peak in peaks:
                    assert peak['peak'] - peak['before'] == peak['increment'] > 0
                    increments.append(peak['increment'])
        entry = {'median_us': statistics.median(samples) * 1000, 'round_medians_us': separate}
        if memory:
            assert len(set(increments)) == 1
            entry['peak_increment_bytes'] = increments[0]
        medians[name] = entry
    return medians


def verify_cache(root, manifests, method, profile_counts):
    path = root / 'bf16-cache-perf-records'
    labels = list(manifests)
    assert len(labels) == 2
    runs = timed_rounds(path, labels)
    tests = {f'test_bf16_state_origin[{case}-{mode}]' for case, mode in CASES}
    result = {'timings': {}, 'profiles': profiles(path, profile_counts, 'chunk_gsa_')}
    names = ['benchmark_contract.py', 'layer_benchmark_contract.py', 'test_review_bf16_cache_performance.py',
             'run_with_disk_budget_v2.py', 'profile_bf16_cache.py', 'run_bf16_cache_perf.sh']
    methods = {name: digest(method(name)) for name in names}
    paired = {}
    for label, manifest in manifests.items():
        source = load(manifest)
        stage(path, label + '-gate', tests)
        reports = [load(path / f'{label}-{case}-{mode}.json') for case, mode in CASES]
        for row in [*reports, *runs[label]]:
            check_environment(row, source['revision'])
            assert row['manifest_sha256'] == digest(manifest) and row['cann'] == 'Version=9.1.0'
            assert row['methods'] == methods
        assert [r['phase'] for r in runs[label]] == ['a', 'b']
        assert all(len(r['records']) == len(CASES) for r in runs[label])
        for index, (case, mode) in enumerate(CASES):
            meta = reports[index]['metadata']
            assert meta['case'] == case and meta['state_origin'] == mode
            assert meta['scale'] == 1 and meta['state_v_first'] and meta['dtype'] == 'torch.bfloat16'
            assert (meta['B'], meta['T'], meta['H'], meta['HQ'], meta['K'], meta['V'], meta['M']) == (1, 128, 2, 2, 64, 64, 64)
            assert meta['offsets'] == ([0, 64, 128] if 'packed' in case else None)
            if mode == 'coherent-cache':
                fixture = root / 'layer-coherent-cache-records' / f'{label}-{case}.json'
                original = load(fixture)
                assert original['passed']
                inputs = original['metadata']
            else:
                fixture = root / 'layer-state-diagnostic-records' / f'{label}-{case}-{mode}.json'
                original = inputs = load(fixture)
                assert len(inputs['metrics']) == 8 and not inputs['failed_metrics']
            assert original['source_sha256'] == source['files'] and original['revision'] == source['revision']
            assert meta['fixture_sha256'] == digest(fixture)
            assert all(meta[k] == inputs[k] for k in ('input_sha256', 'upstream_gradient_sha256'))
            key = f'{case} {mode}'
            frozen = {k: v for k, v in meta.items() if k != 'fixture_sha256'}
            assert frozen == paired.setdefault(key, frozen)
            rounds = [r['records'][index] for r in runs[label]]
            assert all({k: v for k, v in row.items() if k not in MODES} == meta for row in rounds)
            result['timings'].setdefault(key, {})[label] = aggregate(rounds, memory=True)
    return result


def verify_gla(path, snapshot, method):
    revisions = {'base': 'f78cbeb89d98d84ebcb63ef9dce50d12da2e3456',
                 'b6': 'b6ed1da8b070817bcae3841a46a6513218116465',
                 'd96': 'd96c44805446726d16763b62c6446b0b12f301de',
                 'candidate': '15cde9b40dcb28b63b0f80427c9b038db9f9607f'}
    assert (path / 'cann.txt').read_text().strip() == 'Version=9.1.0'
    methods = dict(line.split('  ')[::-1] for line in (path / 'methods.sha256').read_text().splitlines())
    assert set(methods) == {'run_gla_k48.sh', 'profile_gla_k48.py', 'test_review_gla_k48.py'}
    assert all(digest(method(name)) == value for name, value in methods.items())
    test = hashlib.sha256(snapshot(revisions['d96'])['tests/ops/test_gla.py']).hexdigest()
    paired = {}
    rounds = timed_rounds(path, list(revisions))
    result = {'timings': {}, 'profiles': profiles(path, {'d96': 27, 'candidate': 27}, 'chunk_gla_')}
    for label, revision in revisions.items():
        stage(path, label + '-gate', {'test_historical_gla_k48'})
        report = path / f'{label}-gate.json'
        row = load(report)
        check_environment(row, revision)
        files = snapshot(revision)
        assert row['source_sha256'] == {k: hashlib.sha256(v).hexdigest() for k, v in files.items()
                                        if k.startswith('fla/') and k.endswith('.py')}
        assert row['poison_fixture_sha256'] == hashlib.sha256(files['tests/conftest.py']).hexdigest()
        assert row['test_sha256'] == test and row['method_sha256'] == methods['test_review_gla_k48.py']
        assert row['case'] == 'gla-fp32-k48-v32' and row['shapes'] == [
            [2, 65, 2, 48], [2, 65, 2, 48], [2, 65, 2, 32], [2, 65, 2, 48], [2, 2, 32, 48],
        ]
        for key in ['input_sha256', 'upstream_gradient_sha256', 'strides']:
            assert row[key] == paired.setdefault(key, row[key])
        assert all(run['revision'] == revision and run['gate_sha256'] == digest(report) for run in rounds[label])
        result['timings'][label] = aggregate(rounds[label])
    return result
