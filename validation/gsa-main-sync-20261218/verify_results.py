# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Verify frozen source, strict real-NPU records and earlier archive seals."""

import argparse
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
snapshots = {}

for line in (root / 'SHA256SUMS').read_text().splitlines():
    expected, name = line.split('  ', 1)
    path = root / name
    assert path.resolve().is_relative_to(root.resolve()), name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name


def snapshot(revision):
    if revision not in snapshots:
        data = subprocess.check_output(['git', '-C', str(args.repo), 'archive', revision])
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            snapshots[revision] = {m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
    return snapshots[revision]


def check_source(revision, hashes):
    source = snapshot(revision)
    for name, expected in hashes.items():
        assert hashlib.sha256(source[name]).hexdigest() == expected, (revision, name)


def cases(records, group, total=None, min_passed=1, max_skipped=0, budget_group=None, v2=False):
    assert (records / f'{group}.exit').read_text().strip() == '0', (records, group)
    tests = ET.parse(records / f'{group}.xml').findall('.//testcase')
    assert tests, (records, group, 'empty collection')
    if total is not None:
        assert len(tests) == total, (records, group, len(tests))
    assert not any(t.find('failure') is not None or t.find('error') is not None for t in tests), (records, group)
    skipped = sum(t.find('skipped') is not None for t in tests)
    assert skipped == max_skipped and len(tests) - skipped >= min_passed, (records, group, skipped)
    if group == 'gsa':
        for test in tests:
            if test.find('skipped') is not None:
                assert 'Current CI do not support this config' in test.find('skipped').attrib['message']
    budget = json.loads((records / f'{budget_group or group}-budget.json').read_text())
    assert budget['reason'] is None and budget['child_returncode'] == 0, (records, group, budget)
    if v2:
        assert budget['watchdog_sha256'] == hashlib.sha256(
            (root / 'methods/run_with_disk_budget_v2.py.txt').read_bytes()).hexdigest()
        assert budget['child_pid'] > 0
    return tests, {'passed': len(tests) - skipped, 'skipped': skipped}


source = json.loads((root / 'source-manifest.json').read_text())
integration = json.loads((root / 'integration-workspace-fixed-manifest.json').read_text())
common_dv = json.loads((root / 'common-dv-workspace-fixed-manifest.json').read_text())
assert source['revision'] == 'd96c44805446726d16763b62c6446b0b12f301de'
assert source['base'] == 'f78cbeb89d98d84ebcb63ef9dce50d12da2e3456'
assert integration['revision'] == '9f968733d2cc9005460f215952b18f76f3b60461'
assert common_dv['revision'] == '5a2455cbb7ee38b940fb97e878fb52eb028d8a97'
for manifest in [source, integration, common_dv]:
    check_source(manifest['revision'], manifest['files'])
candidate = snapshot(source['revision'])
prior = snapshot('b6ed1da8b070817bcae3841a46a6513218116465')
base = snapshot(source['base'])
for path in ['tests/ops/test_gsa.py', 'tests/ops/test_gla.py', 'tests/ops/common/test_chunk_h.py']:
    assert candidate[path] == prior[path], ('official assertions/tolerances changed', path)
assert candidate['tests/conftest.py'] == base['tests/conftest.py'], 'allocation guard changed'

summary = {}
for platform, device in [('a2', 'Ascend910B4'), ('a5', 'Ascend950PR')]:
    records = root / platform / 'records'
    env = json.loads((records / 'environment.json').read_text())
    assert env['revision'] == source['revision'] and env['base'] == source['base']
    assert device in env['device']
    assert env['source_sha256'] == source['files']
    versions = env['versions']
    assert versions['torch'].split('+')[0] == '2.10.0'
    assert versions['torch-npu'] == '2.10.0.post7'
    assert versions['torchvision'].split('+')[0] == '0.25.0'
    assert versions['triton'] == versions['triton-ascend'] == '3.6.0'
    flags = env['flags']
    assert flags['FLA_CI_ENV'] == '0' and flags['TRITON_F32_DEFAULT'] == 'ieee'
    assert flags['MAX_JOBS'] == '1'
    for flag in ['TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN']:
        assert flags[flag] is None, (platform, flag)
    assert 'enable_dynamic_cv_pipeline' not in env['intra_kwargs']
    if not any('libascendcl.so' in p and '9.1.0' in p for p in env['loaded_libraries']):
        assert platform == 'a5'
        loader = json.loads((records / 'loaded-libraries-postrun.json').read_text())
        assert loader['revision'] == source['revision'] and loader['source_sha256'] == source['files']
        assert loader['cann_version_info'] == (records / 'cann-version.txt').read_text()
        assert 'Version=9.1.0' in loader['cann_version_info']
        assert loader['versions'] == {p: versions[p] for p in ['torch', 'torch-npu', 'triton-ascend']}
        paths = loader['loaded_libraries']
        assert {Path(p).name for p in paths} == {'libascendcl.so', 'libruntime.so', 'libhccl.so', 'libtorch_npu.so'}
        assert all(Path(p).is_relative_to(loader['sdk_realpath']) for p in paths if Path(p).name != 'libtorch_npu.so')
        assert set(loader['library_sha256']) == set(paths)
        assert all(len(h) == 64 for h in loader['library_sha256'].values())
        assert loader['flags']['FLA_CI_ENV'] == '0' and loader['flags']['TRITON_F32_DEFAULT'] == 'ieee'
    assert any('libtorch_npu.so' in p for p in env['loaded_libraries'])
    assert '9.1.0' in (records / 'cann-version.txt').read_text()
    assert 'No broken requirements found.' in (records / 'pip-check.log').read_text()
    fixed_records = root / platform / 'workspace-fixed-records'
    actual_integration = json.loads((fixed_records / 'integration-source.json').read_text())
    assert actual_integration['revision'] == integration['revision']
    assert actual_integration['files'] == integration['files']
    summary[platform] = {}
    for group, total, passed, skipped in [('gsa', 72, 67, 5), ('states', 8, 8, 0),
                                          ('gla', 44, 44, 0), ('integration', 19, 19, 0),
                                          ('callers', 24, 24, 0)]:
        recovered = group in ['integration', 'callers'] or (platform == 'a2' and group == 'gla')
        tests, result = cases(fixed_records if recovered else records, group, total, passed, skipped, v2=recovered)
        summary[platform][group] = result
        if group == 'callers':
            for module in ['test_retention', 'test_simple_gla', 'test_linear_attn']:
                assert any(module in t.attrib.get('classname', '') for t in tests), (platform, module)
    if platform == 'a2':
        actual_gla = json.loads((fixed_records / 'gla-source.json').read_text())
        assert actual_gla['revision'] == source['revision'] and actual_gla['files'] == source['files']
    for actual in [actual_integration, *([actual_gla] if platform == 'a2' else [])]:
        assert device in actual['device']
        assert actual['versions']['triton-ascend'] == '3.6.0'
        assert actual['flags']['FLA_CI_ENV'] == '0' and actual['flags']['TRITON_F32_DEFAULT'] == 'ieee'
        for flag in ['TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'SKIP_TEST_CHUNK_VARLEN', 'ASCEND_LAUNCH_BLOCKING']:
            assert actual['flags'][flag] is None, (platform, flag)

# A correct old candidate is the timing reference; current main fails the new regressions.
a5 = root / 'a5'
cases(a5 / 'records', 'baseline-b6-shared', 52, 52, budget_group='baseline-b6', v2=True)
baseline = json.loads((a5 / 'records/baseline-b6-source.json').read_text())
assert baseline['revision'] == 'b6ed1da8b070817bcae3841a46a6513218116465'
assert baseline['test_harness_revision'] == source['revision']
check_source(baseline['revision'], baseline['files'])
negative = ET.parse(a5 / 'records/baseline-shared.xml').findall('.//testcase')
assert len(negative) == 52 and sum(c.find('failure') is not None for c in negative) == 13
assert not any(c.find('error') is not None or c.find('skipped') is not None for c in negative)
assert (a5 / 'records/baseline-shared.exit').read_text().strip() == '1'
negative_source = json.loads((a5 / 'records/baseline-source.json').read_text())
assert negative_source['revision'] == source['base'] and negative_source['test_harness_revision'] == source['revision']
check_source(source['base'], negative_source['files'])
negative_budget = json.loads((a5 / 'records/baseline-budget.json').read_text())
assert negative_budget['reason'] is None and negative_budget['child_returncode'] == 1

timings = {}
for label, revision in [('baseline-b6', baseline['revision']), ('source', source['revision'])]:
    timings[label] = []
    for round_name in ['a', 'b']:
        report = json.loads((a5 / f'benchmark-records/{label}-{round_name}.json').read_text())
        check_source(revision, report['source_sha256'])
        assert report['snapshot'] == label and 'Ascend950PR' in report['device']
        assert report['packages']['triton-ascend'] == '3.6.0'
        assert len(report['records']) == 5
        for record in report['records']:
            assert record['reference_passed']
            for measure in record['measurements']:
                for kind in ['forward', 'forward_backward']:
                    if kind in measure:
                        samples = measure[kind]['samples_ms']
                        assert len(samples) == 30 and min(samples) > 0
                        assert statistics.median(samples) == measure[kind]['median_ms']
        timings[label].append(report)

dv_records = a5 / 'workspace-dv-records'
before = json.loads((root / 'common-dv-manifest.json').read_text())
for group, manifest, version, guard in [('before', before, '3.6.0', False), ('after', common_dv, '3.6.0', False),
                                        ('legacy', common_dv, '3.2.2', True), ('post2', common_dv, '3.2.2.post2', False)]:
    cases(dv_records, group, 14, 14, v2=True)
    actual = json.loads((dv_records / f'{group}-source.json').read_text())
    assert actual['revision'] == manifest['revision'] and actual['files'] == manifest['files']
    check_source(manifest['revision'], actual['files'])
    assert actual['versions']['triton-ascend'] == version and actual['guard'] == guard
    assert actual['flags']['FLA_CI_ENV'] == '0' and actual['flags']['TRITON_F32_DEFAULT'] == 'ieee'
    for flag in ['TRITON_INTERPRET', 'FLA_DISABLE_BACKEND_DISPATCH', 'ASCEND_LAUNCH_BLOCKING']:
        assert actual['flags'][flag] is None
for label, manifest in [('before', before), ('after', common_dv)]:
    for round_name in ['a', 'b']:
        report = json.loads((dv_records / f'{label}-{round_name}.json').read_text())
        assert report['revision'] == manifest['revision'] and report['files'] == manifest['files']
        assert report['packages']['triton-ascend'] == '3.6.0' and len(report['records']) == 7
        for record in report['records']:
            assert record['reference_passed'] and len(record['samples_ms']) == 30 and min(record['samples_ms']) > 0
            assert statistics.median(record['samples_ms']) == record['median_ms']

pruning = a5 / 'binding-pruning-control'
pruning_source = json.loads((pruning / 'source.json').read_text())
assert pruning_source['manifest'] == common_dv and pruning_source['versions']['triton-ascend'] == '3.2.2'
assert pruning_source['flags']['FLA_CI_ENV'] == '0' and pruning_source['flags']['TRITON_F32_DEFAULT'] == 'ieee'
assert (pruning / 'tests.exit').read_text().strip() == '1'
pruning_cases = ET.parse(pruning / 'tests.xml').findall('.//testcase')
assert len(pruning_cases) == 14
assert not any(c.find('error') is not None or c.find('skipped') is not None for c in pruning_cases)
assert sum(c.find('failure') is not None for c in pruning_cases) == 9
failed_ids = {c.attrib['name'].split('[', 1)[1][:-1] for c in pruning_cases if c.find('failure') is not None}
assert failed_ids == {
    'gamma-exact-fp16', 'gamma-tail-fp32', 'gamma-long-partial-features', 'gamma-bf16-vfirst',
    'packed-gamma-tail', 'gamma-one-key-tile', 'gamma-partial-key', 'dense-launch-chunks', 'packed-launch-chunks',
}
pruning_budget = json.loads((pruning / 'tests-budget.json').read_text())
assert pruning_budget['reason'] is None and pruning_budget['child_returncode'] == 1
assert pruning_budget['watchdog_sha256'] == hashlib.sha256(
    (root / 'methods/run_with_disk_budget_v2.py.txt').read_bytes()).hexdigest()

expected_seals = {
    'gsa-ascend-complete-review-v7.zip': '393ac2c9df5d3dec8174d7b55bf05e35ac84fafab3db1beab30cf743d4ea3436',
    'review-p1-1985/gsa-common-dv-p1-evidence-20261204.zip': '71ebe611258998f8796020977e1ad716875993d24b94e5edef13055dc340e49c',
    'gsa-bf16-scale-order-20261211.zip': 'e561e96f800b2174d30155dff108bcb71b3474baa02a12bf99ec2df5409aa86d',
    'gsa-bf16-range-native-20261211.zip': '98b06e5d1a5257063de18f521215307081c635ef2ae3c3cbf077a954c77a0727',
    'gsa-rfc-1984-comparison-20261216-v2.zip': '402f6e72998d347722e6129066669a80a2c5c3016c72643586e606ea8ee57393',
}
if args.sealed_dir:
    for name, expected in expected_seals.items():
        assert hashlib.sha256((args.sealed_dir / name).read_bytes()).hexdigest() == expected, name
print(json.dumps(summary, indent=2))
print('Frozen revisions, strict NPU results and official assertions verified.')
print('All five original archive seals verified.' if args.sealed_dir else 'Original archive bytes not checked: no --sealed-dir.')
