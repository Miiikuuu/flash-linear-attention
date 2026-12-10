# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import ast
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parents[1]
manifest = json.loads((root / 'current-source-manifest.json').read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(revision, path):
    return subprocess.check_output(['git', '-C', str(repo), 'show', f'{revision}:{path}'])


def check_xml(path, passed, skipped=0):
    cases = ET.parse(path).findall('.//testcase')
    assert not any(c.find('failure') is not None or c.find('error') is not None for c in cases), path
    assert sum(c.find('skipped') is not None for c in cases) == skipped, path
    assert len(cases) == passed + skipped, (path, len(cases))


for line in (root / 'SHA256SUMS').read_text().splitlines():
    expected, path = line.split('  ', 1)
    assert sha((root / path).read_bytes()) == expected, path
for path, expected in manifest['files'].items():
    assert sha(blob(manifest['candidate'], path)) == expected, path
preserved = json.loads((root / 'assertion-preservation.json').read_text())
for entry in preserved['unchanged_function_bodies']:
    functions = {n.name: n for n in ast.parse(blob(manifest['candidate'], entry['destination'])).body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    body = ast.dump(ast.Module(body=functions[entry['function']].body, type_ignores=[]))
    assert sha(body.encode()) == entry['body_ast_sha256']
for path in preserved['byte_identical']:
    assert blob(preserved['original'], path) == blob(manifest['candidate'], path)
for platform in ['npu-950', 'npu-a3']:
    current = root / platform / 'current'
    records = current / 'final-records'
    env = json.loads((records / 'environment.json').read_text())
    assert env['source_revision'] == manifest['candidate']
    assert env['flags']['FLA_CI_ENV'] == '0' and env['flags']['TRITON_INTERPRET'] is None
    for path, expected in env['source_sha256'].items():
        assert sha(blob(manifest['candidate'], path)) == expected, (platform, path)
    for name, passed, skipped in [('states', 8, 0), ('gla-probe', 7, 0), ('gla-full', 44, 0), ('gsa-full', 67, 5)]:
        assert (records / f'{name}.exit').read_text().strip() == '0', (platform, name)
        check_xml(records / f'{name}.xml', passed, skipped)
    assert ('enable_dynamic_cv_pipeline' in env['intra_dqk_compile_kwargs']) == (platform == 'npu-950')
    check_xml(current / 'benchmark-records/baseline-gate.xml', 52)
    for name in ['baseline-gate', 'before', 'final']:
        assert (current / 'benchmark-records' / f'{name}.exit').read_text().strip() == '0'
    for snapshot, revision in [('before', manifest['baseline']), ('final', manifest['candidate'])]:
        bench = json.loads((current / 'benchmark-records' / f'{snapshot}.json').read_text())
        assert len(bench['records']) == 5 and all(r['reference_passed'] for r in bench['records'])
        for path, expected in bench['source_sha256'].items():
            assert sha(blob(revision, path)) == expected, (platform, snapshot, path)
    integration = json.loads((current / 'integration-records/source.json').read_text())
    assert integration['revision'] == manifest['integration']
    for path, expected in integration['source_sha256'].items():
        assert sha(blob(manifest['integration'], path)) == expected, (platform, path)
    check_xml(current / 'integration-records/check.xml', 19)
    assert (current / 'integration-records/check.exit').read_text().strip() == '0'
probe = root / 'npu-950/records'
for name in ['gla-probe', 'post2-default-probe', 'default-planner-trace']:
    assert (probe / f'{name}.exit').read_text().strip() == '124'
for name in ['explicit-off-control', 'post2-off-control']:
    check_xml(probe / f'{name}.xml', 7)
check_xml(root / 'npu-950/current/post2-records/check.xml', 7)
check_xml(root / 'npu-950/current/modern-records/check.xml', 7)
check_xml(root / 'npu-950/current/modern-state-records/check.xml', 8)
for name in ['post2-records', 'modern-records']:
    assert (root / 'npu-950/current' / name / 'check.exit').read_text().strip() == '0'
modern = json.loads((root / 'npu-950/current/modern-records/environment.json').read_text())
assert modern['distribution'] == '3.6.0' and not modern['legacy_guard']
assert 'enable_dynamic_cv_pipeline' not in modern['effective_kwargs']
check_xml(root / 'host/current-host.xml', 119)
check_xml(root / 'host/current-integration-host.xml', 50)
print('Checksums, source revisions, numerical test counts and benchmark references verified.')
