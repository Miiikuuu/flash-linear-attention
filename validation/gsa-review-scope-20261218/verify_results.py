# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Verify immutable source bindings, native strict gates and timing input equality."""
import argparse
import ast
import csv
import difflib
import gzip
import hashlib
import io
import json
import statistics
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--sealed-dir', type=Path)
parser.add_argument('--require-acceptance', action='store_true')
args = parser.parse_args()
root = args.root
snapshots = {}
scope = json.loads((root / 'qualification-scope.json').read_text())
assert scope['acceptance_complete'] is False
assert scope['unresolved']
pending = scope['pending_groups']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original(path):
    return path.read_bytes() if path.exists() else gzip.decompress(path.with_name(path.name + '.gz').read_bytes())


def xml(path):
    return ET.fromstring(original(path))


def snapshot(revision):
    if revision not in snapshots:
        data = subprocess.check_output(['git', '-C', str(args.repo), 'archive', revision])
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            snapshots[revision] = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    return snapshots[revision]


def check_source(manifest):
    files = snapshot(manifest['revision'])
    assert all(hashlib.sha256(files[p]).hexdigest() == h for p, h in manifest['files'].items())


def gate(records, group, total, skipped=0):
    assert (records / f'{group}.exit').read_text().strip() == '0', (records, group)
    tests = xml(records / f'{group}.xml').findall('.//testcase')
    assert len(tests) == total, (records, group, len(tests))
    assert not any(t.find(tag) is not None for t in tests for tag in ['failure', 'error'])
    assert sum(t.find('skipped') is not None for t in tests) == skipped
    if skipped:
        assert group == 'gsa'
        assert all('Current CI do not support this config' in t.find('skipped').attrib['message']
                   for t in tests if t.find('skipped') is not None)
    budget = json.loads((records / f'{group}-budget.json').read_text())
    assert budget['reason'] is None and budget['child_returncode'] == 0, (records, group, budget)
    assert budget['watchdog_sha256'] == sha(root / 'methods/run_with_disk_budget_v2.py.txt')
    return {'passed': total - skipped, 'skipped': skipped}


def strict_flags(flags):
    assert flags['FLA_CI_ENV'] == '0' and flags['TRITON_F32_DEFAULT'] == 'ieee'
    assert all(flags.get(k) is None for k in ['TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN'])


for line in (root / 'SHA256SUMS').read_text().splitlines():
    expected, name = line.split('  ', 1)
    path = root / name
    assert path.resolve().is_relative_to(root.resolve())
    assert sha(path) == expected, name

raw = json.loads((root / 'RAW_LOG_SHA256.json').read_text())
assert all(hashlib.sha256(original(root / name)).hexdigest() == expected for name, expected in raw.items())
for platform in ['a2', 'a3', 'a5']:
    transported = json.loads((root / 'transport' / (platform + '-export-file-sha256.json')).read_text())
    checked = 0
    for name, expected in transported.items():
        path = root / platform / name
        assert path.resolve().is_relative_to((root / platform).resolve())
        if path.is_file() or path.with_name(path.name + '.gz').is_file():
            assert hashlib.sha256(original(path)).hexdigest() == expected, (platform, name)
            checked += 1
    assert checked > 50
    for name in ['check_tile_config.py', 'check_original_large.py', 'run_with_disk_budget_v2.py',
                 'test_review_layer_state_diagnostic.py', 'test_review_layer_coherent_cache.py']:
        if name in transported:
            assert sha(root / 'methods' / (name + '.txt')) == transported[name], ('method transport changed', platform, name)

source = json.loads((root / 'source-manifest.json').read_text())
dv = json.loads((root / 'common-dv-manifest.json').read_text())
integration = json.loads((root / 'integration-manifest.json').read_text())
assert source['revision'] == '15cde9b40dcb28b63b0f80427c9b038db9f9607f'
assert source['base'] == 'f78cbeb89d98d84ebcb63ef9dce50d12da2e3456'
assert dv['revision'] == '7e8e7d3ad95dac77e550fa3bc0cf155bc524b349'
assert integration['revision'] == '994ef88aabac9d26b538bf65b692755bc2cb1698'
assert integration['gsa_head'] == source['revision'] and integration['common_dv_head'] == dv['revision']
for manifest in [source, dv, integration]:
    check_source(manifest)
candidate, base = snapshot(source['revision']), snapshot(source['base'])
prior = snapshot('d96c44805446726d16763b62c6446b0b12f301de')
for path in ['tests/conftest.py', 'fla/utils/testing.py', 'fla/ops/gsa/naive.py', 'fla/ops/gla/naive.py']:
    assert candidate[path] == base[path], ('reference/poisoning changed', path)
for workflow, additions in [('ascend-a2-ci.yml', 2), ('ascend-a5-ci.yml', 3)]:
    path = '.github/workflows/' + workflow
    delta = list(difflib.ndiff(base[path].decode().splitlines(), candidate[path].decode().splitlines()))
    assert not any(line.startswith('- ') for line in delta)
    inserted = [line[2:].strip() for line in delta if line.startswith('+ ')]
    assert len(inserted) == additions
    assert all(line.startswith('tests/ops/') and line.endswith('\\') for line in inserted)

path = 'fla/ops/common/backends/triton_ascend/chunk_o.py'
assignments = []
for data in [base[path], snapshot(dv['revision'])[path]]:
    fn = next(n for n in ast.parse(data).body if isinstance(n, ast.FunctionDef) and n.name == 'chunk_bwd_dv_npu')
    assignment = next(n for n in fn.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'compile_kwargs' for t in n.targets))
    assignments.append(ast.dump(assignment.value))
assert assignments[0] == assignments[1], 'non-legacy compile defaults changed'


def test_functions(data):
    return {node.name: node for node in ast.parse(data).body if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')}


for path in ['tests/ops/test_gsa.py', 'tests/ops/test_gla.py', 'tests/ops/common/test_chunk_h.py']:
    old_functions, new_functions = test_functions(prior[path]), test_functions(candidate[path])
    assert old_functions.keys() <= new_functions.keys()
    for name, function in old_functions.items():
        before = [ast.dump(node) for node in ast.walk(function)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'assert_close']
        after = [ast.dump(node) for node in ast.walk(new_functions[name])
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'assert_close']
        assert before == after, ('original reference assertions changed', path, name)

summary = {'source': source['revision'], 'common_dv': dv['revision'], 'integration': integration['revision'], 'native': {}}
for platform, version in [('a2', '3.6.0'), ('a5', '3.6.0'), ('a3', '3.2.2')]:
    directory = root / platform
    records = directory / 'candidate-records'
    env = json.loads((records / 'environment.json').read_text())
    assert env['revision'] == source['revision'] and env['source_sha256'] == source['files']
    assert env['versions']['triton-ascend'] == version and env['intra_kwargs'] is None
    assert 'Ascend' in env['device']
    strict_flags(env['flags'])
    groups = {name: gate(records, name, total, skips) for name, total, skips in [
        ('p1', 2, 0), ('targeted', 15, 0), ('host', 12, 0), ('gsa', 76, 5), ('gla', 45, 0), ('states', 8, 0),
    ]}
    final = directory / 'final-integration-records'
    env = json.loads((final / 'environment.json').read_text())
    assert env['revision'] == integration['revision'] and env['source_sha256'] == integration['files']
    assert env['FLA_CI_ENV'] == '0'
    groups['final_integration'] = {name: gate(final, name, total) for name, total in [
        ('host', 10), ('integration', 18), ('callers', 24), ('scalar_gamma', 8),
    ]}
    direct = directory / 'common-dv-review-records'
    env = json.loads((direct / 'environment.json').read_text())
    assert env['revision'] == dv['revision'] and env['source_sha256'] == dv['files']
    assert env['versions']['triton-ascend'] == version and not env['binding_guard']
    strict_flags(env['flags'])
    groups['standalone_dv'] = {name: gate(direct, name, total)
                               for name, total in [('host', 8), ('head', 13), ('scalar_gamma', 8)]}
    summary['native'][platform] = groups

reproducer = json.loads((root / 'reproducer-manifest.json').read_text())
check_source(reproducer)
assert all(snapshot(reproducer['revision'])[p] == prior[p] for p in prior if p.startswith('fla/'))
negative = root / 'a2/reproducer-records'
cases = xml(negative / 'tests.xml').findall('.//testcase')
assert len(cases) == 2 and all(c.find('failure') is not None for c in cases)
assert all('nonfinite ds' in c.find('failure').attrib.get('message', '') for c in cases)
budget = json.loads((negative / 'tests-budget.json').read_text())
assert budget['reason'] is None and budget['child_returncode'] == 1

if 'a2-legacy-full' not in pending:
    records = root / 'a2/legacy-review-records'
    recovery = json.loads((records / 'metadata-recovery.json').read_text())
    assert (records / 'environment.json').read_bytes() == b''
    assert recovery['original_sha256'] == sha(records / recovery['original_stdout'])
    assert recovery['derived_sha256'] == recovery['original_sha256'] == sha(records / recovery['derived_metadata'])
    env = json.loads((records / recovery['derived_metadata']).read_text())
    assert env['revision'] == source['revision'] and env['source_sha256'] == source['files']
    assert env['versions']['triton-ascend'] == '3.2.2' and env['versions']['torch-npu'] == '2.9.0'
    assert env['intra_kwargs'] is None and not env['dynamic_cv_guard']
    strict_flags(env['flags'])
    summary['native']['a2-legacy'] = {name: gate(records, name, total, skips) for name, total, skips in [
        ('p1', 2, 0), ('targeted', 15, 0), ('host', 12, 0), ('gsa', 76, 5), ('gla', 45, 0), ('states', 8, 0),
    ]}
    records = root / 'a2/legacy-integration-records'
    env = json.loads((records / 'environment.json').read_text())
    assert env['revision'] == integration['revision'] and env['source_sha256'] == integration['files']
    assert env['versions']['triton-ascend'] == '3.2.2' and env['intra_kwargs'] is None
    strict_flags(env['flags'])
    summary['native']['a2-legacy']['final_integration'] = {name: gate(records, name, total) for name, total in [
        ('host', 10), ('integration', 18), ('callers', 24), ('scalar_gamma', 8),
    ]}

else:
    summary['native']['a2-legacy'] = {'status': 'pending', 'reason': pending['a2-legacy-full']}

summary['original_large_supplement'] = {}
for platform in ['a2', 'a3', 'a5']:
    if platform + '-original-large' in pending:
        summary['original_large_supplement'][platform] = {'status': 'pending', 'reason': pending[platform + '-original-large']}
        continue
    records = root / platform / 'original-large-records'
    gate(records, 'tests', 5)
    env = json.loads((records / 'environment.json').read_text())
    assert env['revision'] == source['revision'] and env['source_sha256'] == source['files']
    assert env['versions']['triton-ascend'] == '3.2.2' and env['pytest_exit'] == 0
    strict_flags(env['flags'])
    assert 'Ascend' in env['device']
    official = root / platform / 'candidate-records/gsa.xml'
    skipped = {c.attrib['name'] for c in xml(official).findall('.//testcase') if c.find('skipped') is not None}
    cases = xml(records / 'tests.xml').findall('.//testcase')
    actual = {c.attrib['name'] for c in cases}
    assert len(skipped) == 5 and skipped == actual
    assert {item['nodeid'] for item in env['selected']} == {'tests/ops/test_gsa.py::' + name for name in actual}
    summary['original_large_supplement'][platform] = 'All five original Hopper-guarded cases pass on3.2.2, unchanged test bodies/production autotuning; supplemental test admission only.'

for label, version in [('legacy', '3.2.2'), ('post2', '3.2.2.post2')]:
    records = root / 'a5' / f'{label}-review-records'
    env = json.loads((records / 'environment.json').read_text())
    assert env['revision'] == integration['revision'] and env['source_sha256'] == integration['files']
    assert env['versions']['triton-ascend'] == version
    assert env['binding_guard'] == (label == 'legacy')
    assert env['gla_intra_kwargs'] == {'enable_dynamic_cv_pipeline': False}
    strict_flags(env['flags'])
    summary['native'][f'a5-{label}'] = {name: gate(records, name, total, skips) for name, total, skips in [
        ('gsa', 76, 5), ('gla', 45, 0), ('states', 8, 0), ('direct', 13, 0), ('scalar_gamma', 8, 0),
    ]}
    standalone = json.loads((records / 'standalone-source.json').read_text())
    assert standalone == dv

negative = root / 'a5/legacy-review-records'
cases = xml(negative / 'binding_removed.xml').findall('.//testcase')
assert len(cases) == 13 and sum(c.find('failure') is not None for c in cases) == 9
assert not any(c.find(t) is not None for c in cases for t in ['error', 'skipped'])
budget = json.loads((negative / 'binding_removed-budget.json').read_text())
assert budget['reason'] is None and budget['child_returncode'] == 1

records = root / 'a5/benchmark-records'
method_hashes = json.loads((records / 'gate-receipt.json').read_text())['benchmark_harness_sha256']
assert all(sha(root / 'methods' / (name + '.txt')) == expected for name, expected in method_hashes.items())
cases = xml(records / 'base-gate.xml').findall('.//testcase')
assert len(cases) == 6
budget = json.loads((records / 'base-gate-budget.json').read_text())
assert budget['reason'] is None and budget['child_returncode'] in (0, 1)
base_passed = {c.attrib['name'].split('[', 1)[1][:-1] for c in cases
               if not any(c.find(t) is not None for t in ['failure', 'error', 'skipped'])}
gate(records, 'candidate-gate', 6)
assert base_passed, 'no valid before/after comparison'
benchmark_rows = {}
for label in ['base', 'candidate']:
    for round_name in ['a', 'b']:
        data = json.loads((records / f'{label}-{round_name}.json').read_text())
        assert data['revision'] == (source['base'] if label == 'base' else source['revision'])
        strict_flags(data['flags'])
        expected_manifest = json.loads(
            (root / ('base-manifest.json' if label == 'base' else 'source-manifest.json')).read_text())
        assert data['source_sha256'] == expected_manifest['files']
        for row in data['records']:
            if not row['timed']:
                assert label == 'base' and row['case'] not in base_passed
                continue
            assert row['reference_passed']
            key = row['case']
            benchmark_rows.setdefault(key, {})[(label, round_name)] = row
            for kind in ['forward', 'forward_backward']:
                values = row[kind]['samples_ms']
                assert len(values) == 30 and all(x > 0 for x in values)
                assert row[kind]['median_ms'] == statistics.median(values)
for name, rows in benchmark_rows.items():
    inputs = [r['input_sha256'] for r in rows.values()]
    gradients = [r['upstream_gradient_sha256'] for r in rows.values()]
    assert all(i == inputs[0] for i in inputs) and all(g == gradients[0] for g in gradients)
    assert len(rows) == (4 if name in base_passed else 2)

layer = root / 'a5/layer-benchmark-records'
method_hashes = json.loads((layer / 'gate-receipt.json').read_text())['benchmark_harness_sha256']
assert all(sha(root / 'methods' / (name + '.txt')) == expected for name, expected in method_hashes.items())
summary['layer_parameter_stress'] = {}
for label in ['base', 'candidate']:
    manifest = json.loads((root / ('base-manifest.json' if label == 'base' else 'source-manifest.json')).read_text())
    env = json.loads((layer / f'{label}-environment.json').read_text())
    assert env['revision'] == manifest['revision'] and env['source_sha256'] == manifest['files']
    strict_flags(env['flags'])
    assert env['versions']['triton-ascend'] == '3.6.0'
    assert (layer / f'{label}-gate.exit').read_text().strip() == '1'
    tests = xml(layer / f'{label}-gate.xml').findall('.//testcase')
    assert len(tests) == 4
    failed = {c.attrib['name'].split('[', 1)[1][:-1] for c in tests if c.find('failure') is not None}
    assert failed == {'layer-gsa-dense-bf16', 'layer-gsa-packed-bf16'}
    assert not any(c.find(t) is not None for c in tests for t in ['error', 'skipped'])
    budget = json.loads((layer / f'{label}-gate-budget.json').read_text())
    assert budget['reason'] is None and budget['child_returncode'] == 1
    assert budget['watchdog_sha256'] == sha(root / 'methods/run_with_disk_budget_v2.py.txt')
    summary['layer_parameter_stress'][label] = {'passed': 2,
                                                'failed': sorted(failed), 'status': 'UNRESOLVED_NUMERICAL_FAILURE'}
assert not list(layer.glob('*-a.json')) and not list(layer.glob('*-b.json'))
assert not list(layer.glob('*-memory.json'))
assert not list((root / 'a5/layer-profiles').glob('*'))
summary['layer_parameter_stress']['interpretation'] = 'Frozen scale1/layer-projection inputs with random FP32 initial states fail original0.005 on both exact base and candidate. No layer timing/memory/profile result is claimed. This is not a default fresh-training/full-layer benchmark.'

summary['layer_state_diagnostics'] = {}
state_rows = {}
for label in ['base', 'candidate']:
    manifest = json.loads((root / ('base-manifest.json' if label == 'base' else 'source-manifest.json')).read_text())
    records = root / 'a5/layer-state-diagnostic-records'
    tests = xml(records / f'{label}.xml').findall('.//testcase')
    assert len(tests) == 4 and sum(t.find('failure') is not None for t in tests) == 2
    assert all((t.find('failure') is not None) == ('frozen-random-state' in t.attrib['name']) for t in tests)
    assert not any(t.find(tag) is not None for t in tests for tag in ['error', 'skipped'])
    budget = json.loads((records / f'{label}-budget.json').read_text())
    assert budget['reason'] is None and budget['child_returncode'] == 1
    assert (records / f'{label}.exit').read_text().strip() == '1'
    for case in ['layer-gsa-dense-bf16', 'layer-gsa-packed-bf16']:
        for mode in ['frozen-random-state', 'no-initial-state']:
            row = json.loads((records / f'{label}-{case}-{mode}.json').read_text())
            assert row['revision'] == manifest['revision'] and row['source_sha256'] == manifest['files']
            strict_flags(row['flags'])
            assert row['versions']['triton-ascend'] == '3.6.0'
            assert len(row['metrics']) == (10 if mode == 'frozen-random-state' else 8)
            assert all(m['finite'] and m['tolerance'] == 0.005 for m in row['metrics'])
            failed = [m['name'] for m in row['metrics'] if not m['passed']]
            assert failed == row['failed_metrics']
            assert bool(failed) == (mode == 'frozen-random-state')
            for m in row['metrics']:
                assert m['passed'] == (m['max_abs'] <= 1e-6 or m['relative_rms'] < 0.005)
            state_rows[label, case, mode] = row
    records = root / 'a5/layer-coherent-cache-records'
    gate(records, label, 2)
    for case in ['layer-gsa-dense-bf16', 'layer-gsa-packed-bf16']:
        row = json.loads((records / f'{label}-{case}.json').read_text())
        assert row['revision'] == manifest['revision'] and row['source_sha256'] == manifest['files']
        strict_flags(row['flags'])
        assert row['passed'] and row['versions']['triton-ascend'] == '3.6.0'
        assert row['metadata']['scale'] == 1 and row['metadata']['state_v_first']
        random_row = state_rows[label, case, 'frozen-random-state']
        assert row['metadata']['upstream_gradient_sha256'] == random_row['upstream_gradient_sha256']
        assert all(row['metadata']['input_sha256'][n] == random_row['input_sha256'][n] for n in ['q', 'k', 'v', 's', 'g'])
    summary['layer_state_diagnostics'][label] = 'No-state dense/packed:8comparisons each pass; coherent-cache dense/packed:10comparisons each pass; frozen-random-state dense/packed:failures retained. Not full-layer qualification.'
for case in ['layer-gsa-dense-bf16', 'layer-gsa-packed-bf16']:
    for mode in ['frozen-random-state', 'no-initial-state']:
        a, b = state_rows['base', case, mode], state_rows['candidate', case, mode]
        assert a['input_sha256'] == b['input_sha256']
        assert a['upstream_gradient_sha256'] == b['upstream_gradient_sha256']

summary['tile_diagnostics'] = {}
if 'a2-legacy-tiles' not in pending:
    for bk in [32, 64]:
        for bv in [32, 64]:
            records = root / 'a2/legacy-tile-records'
            group = f'legacy-bk{bk}-bv{bv}'
            gate(records, group, 8)
            report = json.loads((records / f'{group}.json').read_text())
            assert report['revision'] == source['revision'] and report['source_sha256'] == source['files']
            assert report['tile'] == {'BK': bk, 'BV': bv} and report['pytest_exit'] == 0
            assert report['checked_kernel_calls'] >= 8 and report['versions']['triton-ascend'] == '3.2.2'
            strict_flags(report['flags'])
    summary['tile_diagnostics']['a2-legacy'] = '4 configurations x 8 unchanged references passed; separate diagnostic only'
else:
    summary['tile_diagnostics']['a2-legacy'] = {'status': 'pending', 'reason': pending['a2-legacy-tiles']}
for platform, labels in [('a2', {'current': '3.6.0'}), ('a3', {'legacy': '3.2.2'}),
                         ('a5', {'current': '3.6.0', 'legacy': '3.2.2', 'post2': '3.2.2.post2'})]:
    records = root / platform / 'tile-matrix-records'
    for label, version in labels.items():
        for bk in [32, 64]:
            for bv in [32, 64]:
                group = f'{label}-bk{bk}-bv{bv}'
                gate(records, group, 8)
                report = json.loads((records / f'{group}.json').read_text())
                expected = integration if platform == 'a5' and label != 'current' else source
                assert report['revision'] == expected['revision'] and report['source_sha256'] == expected['files']
                assert report['tile'] == {'BK': bk, 'BV': bv}
                assert report['pytest_exit'] == 0 and report['checked_kernel_calls'] >= 8
                assert report['versions']['triton-ascend'] == version
                strict_flags(report['flags'])
        summary['tile_diagnostics'][f'{platform}-{label}'] = '4 configurations x 8 unchanged references passed; separate diagnostic only'

receipt = json.loads((root / 'a5/profile-export-9.1-receipt.json').read_text())
assert len(receipt['results']) == 4
profiles = root / 'a5/profiles-export-9.1'
for result in receipt['results']:
    for name, expected in result['csv_sha256'].items():
        assert sha(profiles / name) == expected
    name = next(n for n in result['csv_sha256'] if n.endswith('/kernel_details.csv'))
    rows = list(csv.DictReader((profiles / name).open()))
    assert len(rows) == result['device_kernel_rows'] and rows
    assert all(float(row['Duration(us)']) > 0 for row in rows)
    measured = [row for row in rows if 'chunk_gsa_' in row['Name'] or 'chunk_gla_' in row['Name']]
    assert measured
    assert all(row['aic_mac_ratio'] and row['aiv_vec_ratio'] and row['cube_utilization(%)'] for row in measured)
    assert any(0 < float(row['aic_mac_ratio']) <= 1 for row in measured)
    assert any(0 < float(row['aiv_vec_ratio']) <= 1 for row in measured)
    assert any(0 < float(row['cube_utilization(%)']) <= 100 for row in measured)
    label = name.split('_profiling_', 1)[0]
    budget = json.loads((root / 'a5/benchmark-records' / f'profile-{label}-budget.json').read_text())
    assert budget['reason'] is None and budget['child_returncode'] == 0
summary['profiling'] = 'Four raw training traces exported offline with matching9.1msprof; nonempty hashed CSV/metrics verified. Original failed export retained.'

for platform in ['a2', 'a5']:
    records = root / platform / 'common-dv-review-records'
    gate(records, 'base', 13)
    before_after = {}
    for label in ['base', 'head']:
        for round_name in ['a', 'b']:
            report = json.loads((records / f'{label}-{round_name}.json').read_text())
            strict_flags(report['flags'])
            assert report['revision'] == (source['base'] if label == 'base' else dv['revision'])
            assert len(report['records']) == 7
            for row in report['records']:
                before_after.setdefault(row['case'], []).append(row['input_sha256'])
                assert len(row['samples_ms']) == 30 and row['median_ms'] == statistics.median(row['samples_ms'])
    assert all(len(rows) == 4 and all(r == rows[0] for r in rows) for rows in before_after.values())

if args.sealed_dir:
    seals = json.loads((root / 'prior-seals-verified.json').read_text())
    assert all(sha(args.sealed_dir / name) == expected for name, expected in seals.items())
summary['acceptance_complete'] = scope['acceptance_complete']
summary['pending_groups'] = pending
summary['unresolved'] = scope['unresolved']
summary['verification_meaning'] = 'Record integrity and explicitly scoped positive/negative outcomes verified; this does not assert all workloads or task acceptance passed.'
print(json.dumps(summary, indent=2))
if args.require_acceptance:
    raise SystemExit('Acceptance incomplete: ' + '; '.join(scope['unresolved']))
