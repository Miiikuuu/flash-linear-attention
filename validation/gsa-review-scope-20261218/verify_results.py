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
import math
import statistics
import subprocess
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from verify_performance import verify_cache, verify_gla

if not __debug__:
    raise SystemExit('Verification requires assertions. Run without -O or PYTHONOPTIMIZE.')

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--sealed-dir', type=Path)
parser.add_argument('--require-acceptance', action='store_true')
parser.add_argument('--verify-merge', action='store_true', help='Recompute the merge tree with Git 2.38 or newer.')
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
    assert len({(t.attrib['classname'], t.attrib['name']) for t in tests}) == total, (records, group, 'duplicates')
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


def verify_export(label, groups, exits):
    platform = label[:2]
    transported = json.loads((root / 'transport' / (label + '-sha256.json')).read_text())
    assert transported['candidate-manifest.json'] == sha(root / 'source-manifest.json')
    assert 'run_with_disk_budget_v2.py' in transported
    for name, expected in transported.items():
        if '/' not in name and name.endswith(('.sh', '.py')):
            assert sha(root / 'methods' / (name + '.txt')) == expected, (label, name)
    for group in groups:
        keys = {name for name in transported if name.startswith(group + '/')}
        assert keys, (label, group)
        for name in keys:
            path = root / platform / name
            assert path.resolve().is_relative_to((root / platform).resolve())
            assert hashlib.sha256(original(path)).hexdigest() == transported[name], (label, name)
    for name, status in exits.items():
        path = root / platform / (name + '.exit')
        assert sha(path) == transported[path.name] and int(path.read_text()) == status
        launch = path.with_name(name + '-launch.log')
        if launch.name in transported and platform == 'a5':
            assert hashlib.sha256(original(launch)).hexdigest() == transported[launch.name]
    if platform == 'a3' and 'migration-integrity.json' in transported:
        for item in ['a3-pinned-environment-critical-sha256.json', 'migrated-environment.json',
                     'migration-integrity.json', 'npu-before-migrated-tests.txt',
                     'migrated-environment.err', 'migrated-large-launch.log']:
            assert hashlib.sha256(original(root / 'a3' / item)).hexdigest() == transported[item]
        pinned = json.loads((root / 'a3/a3-pinned-environment-critical-sha256.json').read_text())
        receipt = json.loads((root / 'a3/migration-integrity.json').read_text())
        assert receipt['critical_runtime_compiler_file_hashes'] == pinned['sha256']
        assert receipt['all19_match_source'] and len(pinned['sha256']) == 19
        manifest = json.loads((root / 'source-manifest.json').read_text())
        assert receipt['archive_sha256'] == manifest['archive_sha256'] and receipt['source'] == manifest['revision']
        assert 'No running processes' in (root / 'a3/npu-before-migrated-tests.txt').read_text()
        env = json.loads((root / 'a3/migrated-environment.json').read_text())
        assert env['revision'] == manifest['revision'] and env['source_sha256'] == manifest['files']
        strict_flags(env['flags'])
        assert env['flags']['MAX_JOBS'] == '1' and env['device'] == 'Ascend910_9382'
        assert env['versions']['torch'].split('+')[0] == env['versions']['torch-npu'] == '2.9.0'
        assert env['versions']['triton-ascend'] == '3.2.2' and 'Version=9.1.0' in env['cann_version']
        libs = env['loaded_libraries']
        assert libs and not any('cann-9.2' in lib for lib in libs)
        for name in ('libascendcl.so', 'libruntime.so', 'libhccl.so'):
            assert any('cann-sdk-9.1.0/' in lib and name in lib for lib in libs)
    elif platform == 'a3':
        receipt = root / 'a3/recovered-idle-check.json'
        assert sha(receipt) == transported['original-large-resource-wait.json']
        ready = json.loads(receipt.read_text())
        assert ready['npu_idle'] and ready['quiet_checks'] >= 2 and not ready['other_task_processes']


sealed = set()
for line in (root / 'SHA256SUMS').read_text().splitlines():
    expected, name = line.split('  ', 1)
    path = root / name
    assert path.resolve().is_relative_to(root.resolve())
    assert name not in sealed and not path.is_symlink()
    sealed.add(name)
    assert sha(path) == expected, name

assert sealed == {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()
                  and p != root / 'SHA256SUMS' and '__pycache__' not in p.parts}
raw = json.loads((root / 'RAW_LOG_SHA256.json').read_text())
assert all(name + '.gz' in sealed for name in raw)
assert all(hashlib.sha256(original(root / name)).hexdigest() == expected for name, expected in raw.items())
redactions = json.loads((root / 'optional-cuda/local-path-redactions.json').read_text())
assert len(redactions) == 8
for name, hashes in redactions.items():
    assert name.startswith(('optional-cuda/', 'methods/run_cuda_public'))
    payload = original(root / name)
    assert b'/home/' not in payload and hashlib.sha256(payload).hexdigest() == hashes['public_sha256']
    assert hashes['original_sha256'] != hashes['public_sha256']
for attempt in ['cuda-public-records', 'cuda-public-default-records']:
    directory = root / 'optional-cuda' / attempt
    assert original(directory / 'tests.log').count(b'PASSED') == 3
    assert not (directory / 'tests.xml').exists()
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
    if platform == 'a3':
        wait = json.loads((root / 'a3/shared-device-wait-summary.json').read_text())
        assert wait['original_sha256'] == transported['original-large-resource-wait.json']
        assert not wait['npu_idle'] and wait['quiet_checks'] == 0 and wait['other_process_count'] > 0
    for name in ['check_tile_config.py', 'check_original_large.py', 'run_with_disk_budget_v2.py',
                 'test_review_layer_state_diagnostic.py', 'test_review_layer_coherent_cache.py']:
        if name in transported:
            assert sha(root / 'methods' / (name + '.txt')) == transported[name], ('method transport changed', platform, name)

verify_export('a2-supplement', ['legacy-review-records', 'legacy-integration-records',
                                'legacy-tile-records', 'original-large-records'],
              {'legacy-a2': 0, 'legacy-a2-tiles': 0, 'original-large': 0})
verify_export('a5-gsa-head-legacy', ['gsa-head-legacy-records'], {'gsa-head-legacy': 0})
verify_export('a5-bf16-value-state', ['bf16-value-state-records'], {'bf16-value-state': 1})
verify_export('a5-bf16-cache-perf', ['bf16-cache-perf-records'], {'bf16-cache-perf': 0})
verify_export('a5-gla-k48', ['gla-k48-records'], {'gla-k48': 0})
if 'a3-original-large' not in pending:
    admission = 'migrated' if (root / 'a3/migration-integrity.json').exists() else 'idle'
    verify_export('a3-supplement', ['original-large-records'], {'original-large': 0, f'original-large-{admission}-ready': 0})

source = json.loads((root / 'source-manifest.json').read_text())
dv = json.loads((root / 'common-dv-manifest.json').read_text())
integration = json.loads((root / 'integration-manifest.json').read_text())
assert source['revision'] == '15cde9b40dcb28b63b0f80427c9b038db9f9607f'
assert source['base'] == 'f78cbeb89d98d84ebcb63ef9dce50d12da2e3456'
assert scope['source'] == source['revision'] and len(source['files']) == 867
assert dv['revision'] == '7e8e7d3ad95dac77e550fa3bc0cf155bc524b349'
assert integration['revision'] == '994ef88aabac9d26b538bf65b692755bc2cb1698'
assert integration['gsa_head'] == source['revision'] and integration['common_dv_head'] == dv['revision']
for manifest in [source, dv, integration]:
    check_source(manifest)
comparison = json.loads((root / 'integration-tree-comparison.json').read_text())
assert comparison['gsa_head'] == source['revision'] and comparison['common_head'] == dv['revision']
assert comparison['tested_integration'] == integration['revision'] and comparison['base'] == source['base']
git = ['git', '-C', str(args.repo)]
workflow_change = comparison['workflow_only_difference']
ci = workflow_change['path']
assert ci == '.github/workflows/ascend-a2-ci.yml' and workflow_change['extra_lines_in_tested_integration'] == 13
for subdir in ('fla', 'tests'):
    subtree = subprocess.check_output([*git, 'rev-parse', integration['revision'] + ':' + subdir]).decode().strip()
    assert subtree == comparison['same_subtrees'][subdir]
for field, revision in [('clean_workflow_blob', source['revision']), ('tested_workflow_blob', integration['revision'])]:
    assert subprocess.check_output([*git, 'rev-parse', revision + ':' + ci]).decode().strip() == workflow_change[field]
if args.verify_merge:
    merged = subprocess.check_output([*git, 'merge-tree', '--write-tree', source['revision'], dv['revision']]).decode().strip()
    assert merged == comparison['clean_merge_tree']
    delta = subprocess.check_output([*git, 'diff', '--numstat', merged, integration['revision']]).decode().split()
    assert delta == ['13', '0', ci]
    assert not subprocess.check_output([*git, 'diff', merged, source['revision'], '--', '.github/workflows'])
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
    expected_targets = {'tests/ops/test_gsa.py', 'tests/ops/common/test_chunk_h.py'}
    if workflow == 'ascend-a5-ci.yml':
        expected_targets.add('tests/ops/test_gla.py')
    assert {line.split()[0] for line in inserted} == expected_targets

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


for path, expanded, extra in [('tests/ops/test_gsa.py', 'test_chunk_varlen', 2), ('tests/ops/test_gla.py', 'test_chunk', 1)]:
    original_tests = test_functions(base[path])
    revised_tests = test_functions(candidate[path])
    old = original_tests[expanded].decorator_list[0].args[1].generators[0].iter.elts
    new = revised_tests[expanded].decorator_list[0].args[1].generators[0].iter.elts
    assert len(new) == len(old) + extra
    # Removing only the appended cases should leave each original decorated function identical.
    del new[-extra:]
    for name, function in original_tests.items():
        assert ast.dump(function) == ast.dump(revised_tests[name]), (path, name, 'upstream test changed')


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
summary['clean_merge_tree_recomputed'] = args.verify_merge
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
final_groups = [('host', 10), ('integration', 18)]
if 'a2-legacy-full' not in pending:
    final_groups += [('callers', 24), ('scalar_gamma', 8)]
else:
    summary['native']['a2-legacy']['pending_callers'] = pending['a2-legacy-full']
summary['native']['a2-legacy']['final_integration'] = {name: gate(records, name, total) for name, total in final_groups}

task_stacks = {
    'a2': ('legacy-review-records', 'Ascend910B4', '2.9.0'),
    'a3': ('candidate-records', 'Ascend910_9382', '2.9.0'),
    'a5': ('gsa-head-legacy-records', 'Ascend950PR_9579', '2.9.0.post6'),
}
test_files = {'gsa': 'tests/ops/test_gsa.py', 'gla': 'tests/ops/test_gla.py', 'states': 'tests/ops/common/test_chunk_h.py'}
identities = {}
summary['standalone_gsa_head_3.2.2'] = {}
for platform, (directory, device, torch_npu) in task_stacks.items():
    records = root / platform / directory
    env = json.loads((records / (recovery['derived_metadata'] if platform == 'a2' else 'environment.json')).read_text())
    assert env['revision'] == source['revision'] and env['source_sha256'] == source['files']
    assert env['versions']['torch'].split('+')[0] == '2.9.0' and env['versions']['torch-npu'] == torch_npu
    assert env['device'] == device and env['versions']['triton-ascend'] == '3.2.2'
    assert env['cann_version_info'].splitlines()[0] == 'Version=9.1.0'
    assert any('9.1.0/' in p and p.endswith('/libascendcl.so') for p in env['loaded_libraries'])
    assert env['intra_kwargs'] == ({'enable_dynamic_cv_pipeline': False} if platform == 'a5' else None)
    strict_flags(env['flags'])
    assert env['flags']['MAX_JOBS'] == '1'
    results = {}
    for group, total, skipped in [('gsa', 76, 5), ('gla', 45, 0), ('states', 8, 0)]:
        results[group] = gate(records, group, total, skipped)
        command = json.loads((records / f'{group}-budget.json').read_text())['command']
        assert command[1:-1] == ['-m', 'pytest', test_files[group], '-v', '-ra'] and command[-1].startswith('--junitxml=')
        tests = xml(records / f'{group}.xml').findall('.//testcase')
        cases = {(t.attrib['classname'], t.attrib['name'], t.find('skipped') is not None) for t in tests}
        assert len(cases) == total and cases == identities.setdefault(group, cases), (platform, group)
    if platform == 'a5':
        assert (records / 'finished').read_text().strip() == 'finished'
        for name in ['npu-before.txt', *(g + '-npu-before.txt' for g in test_files)]:
            assert 'No running processes' in (records / name).read_text()
    summary['standalone_gsa_head_3.2.2'][platform] = {'device': device, 'torch-npu': torch_npu, **results}

original_gsa = test_functions(base['tests/ops/test_gsa.py'])
ordinary = {(name, skip) for _, name, skip in identities['gsa'] if name.split('[', 1)[0] in original_gsa
            and not name.startswith('test_chunk_varlen[H2-HQ2-D33-V48-M32-')}
assert len(ordinary) == 62 and sum(skip for _, skip in ordinary) == 5
assert sum(name.startswith('test_fused_recurrent_inference[') for name, _ in ordinary) == 8
summary['upstream_gsa_per_platform'] = {'passed': 57, 'original_skips': 5, 'additional_regressions_passed': 14}

summary['original_large_supplement'] = {}
selected_cases = {}
for platform in ['a2', 'a3', 'a5']:
    if platform + '-original-large' in pending:
        summary['original_large_supplement'][platform] = {'status': 'pending', 'reason': pending[platform + '-original-large']}
        continue
    records = root / platform / 'original-large-records'
    gate(records, 'tests', 5)
    command = json.loads((records / 'tests-budget.json').read_text())['command']
    assert len(command) == 10 and command[1].endswith('/check_original_large.py')
    assert command[2] == '--manifest' and command[3].endswith('/candidate-manifest.json')
    assert command[4] == '--report' and command[5].endswith('/original-large-records/environment.json')
    assert command[6:9] == ['tests/ops/test_gsa.py', '-v', '-ra'] and command[9].startswith('--junitxml=')
    env = json.loads((records / 'environment.json').read_text())
    assert env['revision'] == source['revision'] and env['source_sha256'] == source['files']
    assert env['versions']['triton-ascend'] == '3.2.2' and env['pytest_exit'] == 0
    strict_flags(env['flags'])
    assert env['device'] == task_stacks[platform][1] and env['versions']['torch-npu'] == task_stacks[platform][2]
    assert env['versions']['torch'].split('+')[0] == '2.9.0'
    skipped = {name for _, name, skip in identities['gsa'] if skip}
    cases = xml(records / 'tests.xml').findall('.//testcase')
    actual = {c.attrib['name'] for c in cases}
    assert len(skipped) == 5 and skipped == actual
    assert {item['nodeid'] for item in env['selected']} == {'tests/ops/test_gsa.py::' + name for name in actual}
    assert len(env['selected']) == 5
    for item in env['selected']:
        assert item['params'] == selected_cases.setdefault(item['nodeid'], item['params'])
    summary['original_large_supplement'][platform] = 'All five original guarded cases passed separately on 3.2.2.'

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

performance = json.loads((root / 'performance-summary.json').read_text())
assert len(performance) == 6 and {row['case'] for row in performance} == base_passed == benchmark_rows.keys()
for result in performance:
    rows = benchmark_rows[result['case']]
    for kind in ['forward', 'forward_backward']:
        report = result[kind]
        for label, field in [('base', 'base_ms'), ('candidate', 'head_ms')]:
            samples = rows[label, 'a'][kind]['samples_ms'] + rows[label, 'b'][kind]['samples_ms']
            assert len(samples) == 60 and all(math.isfinite(x) and x > 0 for x in samples)
            assert statistics.median(samples) == report[field], (result['case'], kind, label)
        assert math.isclose(report['percent'], 100 * (report['head_ms'] / report['base_ms'] - 1), abs_tol=1e-10)
summary['paired_operator_medians_recomputed'] = len(performance)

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
summary['layer_parameter_stress']['interpretation'] = (
    'At scale 1, the fixed BF16 projection inputs with random FP32 initial states fail the original 0.005 threshold '
    'on both revisions. No timing, allocation or profile results are claimed for the failing inputs.'
)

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
    summary['layer_state_diagnostics'][label] = {
        'no_state_checks_per_case': 8, 'coherent_cache_checks_per_case': 10, 'random_state_failures': 2,
    }
for case in ['layer-gsa-dense-bf16', 'layer-gsa-packed-bf16']:
    for mode in ['frozen-random-state', 'no-initial-state']:
        a, b = state_rows['base', case, mode], state_rows['candidate', case, mode]
        assert a['input_sha256'] == b['input_sha256']
        assert a['upstream_gradient_sha256'] == b['upstream_gradient_sha256']

records = root / 'a5/bf16-value-state-records'
tests = xml(records / 'tests.xml').findall('.//testcase')
assert len(tests) == 2 and all(t.find('failure') is not None for t in tests)
assert not any(t.find(tag) is not None for t in tests for tag in ['error', 'skipped'])
budget = json.loads((records / 'tests-budget.json').read_text())
assert budget['reason'] is None and budget['child_returncode'] == 1
assert budget['watchdog_sha256'] == sha(root / 'methods/run_with_disk_budget_v2.py.txt')
assert (records / 'tests.exit').read_text().strip() == '1'
assert 'No running processes' in (records / 'npu-before.txt').read_text()
summary['bf16_value_state_diagnostic'] = {}
for case in ['layer-gsa-dense-bf16', 'layer-gsa-packed-bf16']:
    row = json.loads((records / f'{case}.json').read_text())
    frozen = state_rows['candidate', case, 'frozen-random-state']
    fixture = root / 'a5/layer-state-diagnostic-records' / f'candidate-{case}-frozen-random-state.json'
    assert row['fixture_sha256'] == sha(fixture) and row['revision'] == source['revision']
    assert row['device'] == frozen['device'] == task_stacks['a5'][1] and row['versions'] == frozen['versions']
    assert row['case'] == case and row['metadata'] == frozen['original_frozen_metadata']
    assert row['flags'] == frozen['flags'] and row['failed_metrics'] == frozen['failed_metrics']
    test, = [t for t in tests if t.attrib['name'] == f'test_bf16_value_state[{case}]']
    assert str(row['failed_metrics']) in test.find('failure').attrib['message']
    assert 'dhv0' in row['failed_metrics'] and len(row['metrics']) == 10
    for metric in frozen['metrics']:
        actual = row['metrics'][metric['name']]
        assert all(actual[k] == metric[k] for k in ['relative_rms', 'max_abs', 'tolerance'])
        assert ('failure' in actual) == (not metric['passed'])
    stages = row['dhv0_predictions']
    assert set(stages) == {'saved_softmax', 'saved_softmax_bf16'} | {f'cpu_{i:03b}' for i in range(8)}
    assert all(math.isfinite(v) and v >= 0 for stage in stages.values() for v in stage.values())
    assert 0 <= row['softmax_vs_stored_logits'] < 1e-6
    assert stages['cpu_000']['relative_rms_vs_reference'] < 1e-6
    assert stages['saved_softmax_bf16']['relative_rms_vs_device'] < 4e-7
    assert stages['cpu_010']['relative_rms_vs_reference'] > 0.005
    assert stages['cpu_101']['relative_rms_vs_reference'] < 0.005
    summary['bf16_value_state_diagnostic'][case] = {
        'native_failed_metrics': row['failed_metrics'], 'dhv0_relative_rms': row['metrics']['dhv0']['relative_rms'],
        'reconstruction_vs_device': stages['saved_softmax_bf16']['relative_rms_vs_device'],
        'cpu_round_logits_only': stages['cpu_010']['relative_rms_vs_reference'],
        'cpu_round_key_state_and_probabilities': stages['cpu_101']['relative_rms_vs_reference'],
    }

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
summary['profiling'] = 'Four raw training traces exported with CANN 9.1 msprof. Original failed export retained.'


def method_path(name):
    return root / 'methods' / (name + '.txt')


summary['bf16_cache_performance'] = verify_cache(
    root / 'a5', {'base': root / 'base-manifest.json', 'candidate': root / 'source-manifest.json'},
    method_path, {'base': 48, 'candidate': 48},
)
summary['gla_asymmetric_performance'] = verify_gla(root / 'a5/gla-k48-records', snapshot, method_path)
timings = json.loads((root / 'native-followup-timings.json').read_text())
assert set(timings) == {'bf16_cache_performance', 'gla_asymmetric_performance'}
for key, recorded in timings.items():
    assert recorded == json.loads(json.dumps(summary[key]))
for row in timings['bf16_cache_performance']['timings'].values():
    for stage in ['forward', 'forward_backward']:
        assert row['base'][stage]['peak_increment_bytes'] == row['candidate'][stage]['peak_increment_bytes']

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
    assert len(seals) == 9
    assert all(sha(args.sealed_dir / name) == expected for name, expected in seals.items())
    with zipfile.ZipFile(args.sealed_dir / 'gsa-review-scope-20261218-v3.zip') as previous:
        prefix = 'validation/gsa-review-scope-20261218/'
        for name, hashes in redactions.items():
            data = previous.read(prefix + name) if prefix + name in previous.namelist() else gzip.decompress(
                previous.read(prefix + name + '.gz'))
            assert hashlib.sha256(data).hexdigest() == hashes['original_sha256']
        assert hashlib.sha256(previous.read(prefix + 'a3/original-large-resource-wait.json')).hexdigest() == wait['original_sha256']
    with zipfile.ZipFile(args.sealed_dir / 'gsa-ascend-complete-review-v7.zip') as archive:
        init_log = archive.read('history/950-ordinary-2.9-init-failure.log')
        assert hashlib.sha256(init_log).hexdigest() == 'fb294b6721f44ed6417da0fba43b35ccb0f6f8453c052ccaeb7d8e0f695093b1'
        assert b'Unsupported soc version: Ascend950PR 9579' in init_log
        assert b'torch-npu 2.9.0.post6' in archive.read('SOFTWARE_STACK_EXCEPTION.txt')
    summary['verified_prior_archives'] = len(seals)
summary['acceptance_complete'] = scope['acceptance_complete']
summary['pending_groups'] = pending
summary['unresolved'] = scope['unresolved']
summary['verification_meaning'] = 'The archive matches the recorded passes, skips and failures. Task acceptance remains open.'
print(json.dumps(summary, indent=2))
if args.require_acceptance:
    raise SystemExit('Acceptance incomplete: ' + '; '.join(scope['unresolved']))
