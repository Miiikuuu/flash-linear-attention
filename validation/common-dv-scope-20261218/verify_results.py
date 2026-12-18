# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Verify scoped common-DV source, native boundaries and immutable paired measurements."""
import argparse
import ast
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
args = parser.parse_args()
root = args.root


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


for line in (root / 'SHA256SUMS').read_text().splitlines():
    expected, name = line.split('  ', 1)
    path = root / name
    assert path.resolve().is_relative_to(root.resolve()) and sha(path) == expected, name
for name, expected in json.loads((root / 'RAW_LOG_SHA256.json').read_text()).items():
    assert hashlib.sha256(gzip.decompress((root / (name + '.gz')).read_bytes())).hexdigest() == expected

manifests = {name: json.loads((root / f'{name}-manifest.json').read_text()) for name in ['source', 'base', 'integration']}
assert manifests['source']['revision'] == '7e8e7d3ad95dac77e550fa3bc0cf155bc524b349'
assert manifests['base']['revision'] == 'f78cbeb89d98d84ebcb63ef9dce50d12da2e3456'
assert manifests['integration']['revision'] == '994ef88aabac9d26b538bf65b692755bc2cb1698'
snapshots = {}
for name, manifest in manifests.items():
    data = subprocess.check_output(['git', '-C', str(args.repo), 'archive', manifest['revision']])
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        files = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    assert all(hashlib.sha256(files[p]).hexdigest() == h for p, h in manifest['files'].items())
    snapshots[name] = files
assert snapshots['source']['tests/conftest.py'] == snapshots['base']['tests/conftest.py']
assert snapshots['source']['fla/utils/testing.py'] == snapshots['base']['fla/utils/testing.py']
assert b'    check_triton_ascend_version,' not in snapshots['source']['fla/utils/__init__.py']
path = 'fla/ops/common/backends/triton_ascend/chunk_o.py'
defaults, kernels = [], []
for name in ['base', 'source']:
    tree = ast.parse(snapshots[name][path])
    host = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'chunk_bwd_dv_npu')
    assignment = next(n for n in host.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'compile_kwargs' for t in n.targets))
    defaults.append(ast.dump(assignment.value))
    kernels.append(ast.dump(next(n for n in tree.body if isinstance(
        n, ast.FunctionDef) and n.name == 'chunk_bwd_kernel_dv_npu')))
assert defaults[0] == defaults[1] and kernels[0] == kernels[1], 'unaffected kernel or defaults changed'


def gate(directory, group, total):
    tests = ET.parse(directory / f'{group}.xml').findall('.//testcase')
    assert len(tests) == total and not any(t.find(k) is not None for t in tests for k in ['failure', 'error', 'skipped'])
    assert (directory / f'{group}.exit').read_text().strip() == '0'
    budget = json.loads((directory / f'{group}-budget.json').read_text())
    assert budget['reason'] is None and budget['child_returncode'] == 0
    assert budget['watchdog_sha256'] == sha(root / 'methods/run_with_disk_budget_v2.py.txt')


def environment(directory, version, guard):
    data = json.loads((directory / 'environment.json').read_text())
    assert data['revision'] == manifests['source']['revision'] and data['source_sha256'] == manifests['source']['files']
    assert data['versions']['triton-ascend'] == version and data['binding_guard'] == guard
    assert 'Ascend' in data['device']
    flags = data['flags']
    assert flags['FLA_CI_ENV'] == '0' and flags['TRITON_F32_DEFAULT'] == 'ieee'
    assert all(flags.get(k) is None for k in ['TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN'])


for platform, version in [('a2', '3.6.0'), ('a5', '3.6.0'), ('a3', '3.2.2')]:
    directory = root / platform / 'common-dv-review-records'
    environment(directory, version, False)
    for group, total in [('host', 8), ('head', 13), ('scalar_gamma', 8)]:
        gate(directory, group, total)
    integration = root / platform / 'final-integration-records'
    data = json.loads((integration / 'environment.json').read_text())
    assert data['revision'] == manifests['integration']['revision'] and data['source_sha256'] == manifests['integration']['files']
    assert data['FLA_CI_ENV'] == '0'
    for group, total in [('host', 10), ('integration', 18), ('callers', 24), ('scalar_gamma', 8)]:
        gate(integration, group, total)

for label, version, guard in [('legacy', '3.2.2', True), ('post2', '3.2.2.post2', False)]:
    directory = root / 'a5/dv-boundary-records' / label
    environment(directory, version, guard)
    for group, total in [('host', 8), ('direct', 13), ('scalar_gamma', 8)]:
        gate(directory, group, total)
negative = root / 'a5/dv-boundary-records/legacy'
tests = ET.fromstring(gzip.decompress((negative / 'binding_removed.xml.gz').read_bytes())).findall('.//testcase')
failed = [t for t in tests if t.find('failure') is not None]
assert len(tests) == 13 and len(failed) == 9
assert not any(t.find(k) is not None for t in tests for k in ['error', 'skipped'])
assert all(any(k in t.attrib['name'] for k in ['gamma', 'dense-launch-chunks', 'packed-launch-chunks']) for t in failed)
budget = json.loads((negative / 'binding_removed-budget.json').read_text())
assert budget['reason'] is None and budget['child_returncode'] == 1

probe = root / 'a2/workspace-probe-records'
data = json.loads((probe / 'environment.json').read_text())
assert data['revision'] == manifests['base']['revision'] and data['source_sha256'] == manifests['base']['files']
assert data['overlay_sha256'] == sha(root / 'methods/workspace-regression.py.txt')
assert data['flags']['FLA_CI_ENV'] == '0' and data['flags']['ASCEND_LAUNCH_BLOCKING'] == '1'
for option, expected in [('native', -6), ('multibuffer', -6)]:
    budget = json.loads((probe / f'{option}-budget.json').read_text())
    assert budget['reason'] is None and budget['child_returncode'] == expected
gate(probe, 'workspace', 1)

timing = {}
for platform in ['a2', 'a5']:
    directory = root / platform / 'common-dv-review-records'
    gate(directory, 'base', 13)
    records = {(label, rd): json.loads((directory / f'{label}-{rd}.json').read_text())
               for label in ['base', 'head'] for rd in ['a', 'b']}
    for (label, _), record in records.items():
        manifest = manifests['base' if label == 'base' else 'source']
        assert record['revision'] == manifest['revision'] and record['files'] == manifest['files']
        assert record['flags']['FLA_CI_ENV'] == '0' and record['flags']['TRITON_F32_DEFAULT'] == 'ieee'
        assert len(record['records']) == 7
    rows = []
    for index, first in enumerate(records['base', 'a']['records']):
        items = [r['records'][index] for r in records.values()]
        assert all(x['case'] == first['case'] and x['input_sha256'] == first['input_sha256'] for x in items)
        assert all(x['reference_passed'] and len(x['samples_ms']) == 30 for x in items)
        assert all(x['median_ms'] == statistics.median(x['samples_ms']) and min(x['samples_ms']) > 0 for x in items)
        median = {label: statistics.median([v for rd in ['a', 'b'] for v in records[label, rd]['records'][index]['samples_ms']])
                  for label in ['base', 'head']}
        rows.append({'case': first['case'], **median, 'percent': 100 * (median['head'] / median['base'] - 1)})
    timing[platform] = rows
if args.sealed_dir:
    seals = json.loads((root / 'prior-seals-verified.json').read_text())
    assert all(sha(args.sealed_dir / p) == expected for p, expected in seals.items())
print(json.dumps({'source': manifests['source']['revision'], 'integration': manifests['integration']['revision'],
                  'strict_native': 'Standalone, callers, integration, both950PR boundaries and9-failure negative control verified.',
                  'timing': timing}, indent=2))
