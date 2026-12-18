# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Check same-device reference contracts, tensor hashes, raw exits and all 480 times."""
import argparse
import gzip
import hashlib
import io
import json
import math
import statistics
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

if not __debug__:
    raise SystemExit('Assertions required.')
parser = argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parent
labels = {'candidate': '15cde9b40dcb28b63b0f80427c9b038db9f9607f',
          'integration-final': '994ef88aabac9d26b538bf65b692755bc2cb1698'}
cases = {'fp32-short': ([1, 64, 2, 32, 32, 32], 'torch.float32', False, None),
         'fp16-packed': ([1, 65, 2, 32, 48, 32], 'torch.float16', False, [0, 0, 1, 17, 65]),
         'fp16-long': ([2, 1024, 4, 60, 60, 64], 'torch.float16', True, None)}
metrics = {'o', 'hkt', 'hvt', 'dq', 'dk', 'dv', 'ds', 'dg', 'dhk0', 'dhv0'}
prefix = 'comparison-records/'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    return json.loads(data[prefix + name])


def check_xml(raw, n, skips=0):
    tests = ET.fromstring(raw).findall('.//testcase')
    assert len(tests) == n and len({t.attrib['name'] for t in tests}) == n
    assert sum(t.find('skipped') is not None for t in tests) == skips
    assert not any(t.find(tag) is not None for t in tests for tag in ['failure', 'error'])
    return {t.attrib['name'] for t in tests}


def summary():
    assert int(data['checkout-perf-v1.exit']) == 0 and data[prefix + 'finished'].strip() == b'finished'
    for line in data[prefix + 'methods.sha256'].decode().splitlines():
        value, name = line.split('  ', 1)
        assert digest(data[name]) == value
    for name in ['test_accuracy_gsa_npu.py', 'benchmark_gsa_npu.py', 'run_comparison.sh']:
        assert data[name] == (root / 'methods' / (name + '.txt')).read_bytes()
    ordinary = set()
    for line in data[prefix + 'ordinary-sha256.txt'].decode().splitlines():
        value, filename = line.split('  ', 1)
        directory, xml = Path(filename).parts[-2:]
        assert directory in {'gsa-head-legacy-records', 'legacy-review-records'}
        size, skipped = {'gsa.xml': (76, 5), 'gla.xml': (45, 0), 'states.xml': (8, 0)}[xml]
        raw = gzip.decompress((root / 'ordinary-xml' / directory / (xml + '.gz')).read_bytes())
        assert digest(raw) == value
        check_xml(raw, size, skipped)
        ordinary.add((directory, xml))
    assert len(ordinary) == 6
    paired, output = {}, {}
    samples = 0
    for label, rev in labels.items():
        manifest = data[label + '-manifest.json']
        source = json.loads(manifest)
        assert source['revision'] == rev and len(source['files']) == (867 if label == 'candidate' else 868)
        snapshot = subprocess.check_output(['git', '-C', str(args.repo), 'archive', rev])
        with tarfile.open(fileobj=io.BytesIO(snapshot)) as archive:
            assert all(digest(archive.extractfile(k).read()) == v for k, v in source['files'].items())
        for stage in ['gate', 'timing']:
            key = label + '-' + stage
            assert int(data[prefix + key + '.exit']) == 0
            assert b'No running processes' in data[prefix + key + '-npu-before.txt']
            budget = read(key + '-budget.json')
            assert budget['child_returncode'] == 0 and budget['reason'] is None
            assert budget['watchdog_sha256'] == digest(data['run_with_disk_budget_v2.py'])
        names = check_xml(data[prefix + label + '-gate.xml'], 3)
        assert names == {f'test_accuracy_gsa_npu[{item}]' for item in cases}
        output[label] = {}
        for name, signature in cases.items():
            key = label + '-' + name
            gate = read(key + '-gate.json')
            timed = read(key + '.json')
            assert gate['poison'] is True and all(gate[k] == timed[k] for k in ['env', 'inputs', 'metrics'])
            assert timed['gate_sha256'] == digest(data[prefix + key + '-gate.json'])
            env = gate['env']
            assert env['manifest_sha256'] == digest(manifest) and env['manifest_revision'] == rev
            assert env['device'] == 'Ascend950PR_9579' and env['cann'] == 'Version=9.1.0'
            assert env['versions'] == {'torch': '2.9.0+cpu', 'torch-npu': '2.9.0.post6', 'triton-ascend': '3.2.2'}
            assert env['flags'] == {'FLA_CI_ENV': '0', 'TRITON_F32_DEFAULT': 'ieee', 'MAX_JOBS': '1',
                                    'TRITON_INTERPRET': None, 'FLA_DISABLE_BACKEND_DISPATCH': None, 'SKIP_TEST_CHUNK_VARLEN': None}
            assert env['method_sha256'] == digest(data['benchmark_gsa_npu.py'])
            assert env['fixture_sha256'] == source['files']['tests/conftest.py']
            assert env['reference_sha256'] == source['files']['fla/ops/gsa/naive.py']
            assert any('cann-sdk-9.1.0/' in lib and lib.endswith('/libascendcl.so') for lib in env['libraries'])
            inputs = gate['inputs']
            assert inputs == paired.setdefault(name, inputs) and inputs['case'] == name
            assert (inputs['shape'], inputs['dtype'], inputs['state_v_first'], inputs['offsets']) == signature
            assert (inputs['seed'], inputs['chunk_size'], inputs['checkpoint_level']) == (42, 64, 2)
            assert len(inputs['input_sha256']) == 7 and len(inputs['upstream_gradient_sha256']) == 3
            assert set(gate['metrics']) == metrics
            for m in gate['metrics'].values():
                assert all(0 <= m[k] < math.inf for k in ['rms', 'max_abs'])
                assert m['rms'] < 0.005 or m['max_abs'] <= 1e-6
            report = {'max_relative_rms': max(m['rms'] for m in gate['metrics'].values())}
            assert [list(r) for r in timed['rounds']] == [['reference', 'native'], ['native', 'reference']]
            for kind in ['forward', 'training']:
                mode = {}
                for implementation in ['reference', 'native']:
                    timings = []
                    for block in timed['rounds']:
                        row = block[implementation][kind]
                        values = row['samples_ms']
                        assert len(values) == 10 and all(0 < t < math.inf for t in values)
                        assert statistics.median(values) == row['median_ms']
                        timings.extend(values)
                        samples += len(values)
                    mode[implementation + '_ms'] = statistics.median(timings)
                mode['speedup'] = mode['reference_ms'] / mode['native_ms']
                assert mode['speedup'] > 1
                report[kind] = mode
            output[label][name] = report
    assert samples == 480
    return {'revisions': labels, 'verified_files': len(data), 'timing_samples': samples, 'results': output}


with tarfile.open(root / 'checkout-perf-v1.tar.gz', 'r:gz') as bundle:
    members = bundle.getmembers()
    assert len(members) == len({m.name for m in members}) == 43
    assert sum(m.size for m in members) < 32 * 1024**2
    assert all(m.isfile() and '..' not in Path(m.name).parts and not Path(m.name).is_absolute() for m in members)
    data = {m.name: bundle.extractfile(m).read() for m in members}
assert json.loads(data.pop('export-file-sha256.json')) == {name: digest(raw) for name, raw in data.items()}
measured = summary()
assert json.loads((root / 'summary.json').read_text()) == measured
payloads = {}
for line in (root / 'SHA256SUMS').read_text().splitlines():
    checksum, name = line.split('  ', 1)
    path = root / name
    assert not path.is_symlink() and path.resolve().is_relative_to(root)
    assert name not in payloads and digest(path.read_bytes()) == checksum
    payloads[name] = checksum
assert set(payloads) == {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()
                         and '__pycache__' not in p.parts and p.name != 'SHA256SUMS'}
print('Verified six native gates, ten metrics each, zero watchdog stops and 480 individual timing samples.')
