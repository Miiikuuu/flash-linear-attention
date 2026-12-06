"""Verify the recorded legacy evidence; this does not execute an NPU test."""
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HEAD = '171d364bae632d10f85ff6f8bf3714c7bb4c2caa'
BASE = 'e8eeff08f7d890a7cc1cb666bddd6b965e58f681'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def blob(ref, name):
    return subprocess.check_output(['git', '-C', str(REPO), 'show', f'{ref}:{name}'])

def read(name):
    return json.loads((HERE / name).read_text())

def junit(label, passed, failed=0):
    rows = ET.parse(HERE / 'records' / f'{label}.xml').findall('.//testcase')
    counts = {
        'passed': sum(all(c.find(t) is None for t in ['failure', 'error', 'skipped']) for c in rows),
        'failed': sum(c.find('failure') is not None for c in rows),
        'errors': sum(c.find('error') is not None for c in rows),
        'skipped': sum(c.find('skipped') is not None for c in rows),
    }
    assert counts == dict(passed=passed, failed=failed, errors=0, skipped=0), (label, counts)
    assert (HERE / 'records' / f'{label}.exit').read_text().strip() == ('1' if failed else '0')
    return counts

for line in (HERE / 'SHA256SUMS').read_text().splitlines():
    expected, name = line.split('  ', 1)
    assert sha((HERE / name).read_bytes()) == expected, name

baseline = read('records/baseline-main-control-environment.json')
assert baseline['git_head'] == BASE
assert baseline['packages']['triton-ascend'] == '3.2.2'
assert baseline['flags']['FLA_CI_ENV'] == '0'
assert baseline['source_sha256']['fla/ops/common/backends/triton_ascend/chunk_o.py'] == sha(
    blob(BASE, 'fla/ops/common/backends/triton_ascend/chunk_o.py'))
junit('baseline-main-control', 2, 1)

expected_sources = read('source-sha256.json')
for name, expected in expected_sources.items():
    assert sha(blob(HEAD, name)) == expected, name
for manifest, compiler, upper in [
    ('candidate-source.json', '3.2.2', False),
    ('post2-candidate-source.json', '3.2.2.post2', True),
]:
    obj = read('records/' + manifest)
    assert obj['source_sha256'] == expected_sources
    assert obj['packages']['triton-ascend'] == compiler
    assert obj['triton_module'] == '3.2.0'
    assert obj['device'] == 'Ascend950PR_9579'
    assert obj['runtime_flags']['FLA_CI_ENV'] == '0'
    assert obj['runtime_flags']['TRITON_F32_DEFAULT'] == 'ieee'
    assert not obj['runtime_flags']['TRITON_INTERPRET']
    assert obj['flags'] == dict(IS_ASCEND_950PR=True, TRITON_ASCEND_ABOVE_3_2_2=True,
                                TRITON_ASCEND_ABOVE_3_2_2_POST2=upper)
for version in ['3.2.2', '3.2.2.post2']:
    obj = read(f'records/{version}-environment.json')
    assert obj['flags']['FLA_CI_ENV'] == '0' and not obj['flags']['SKIP_TEST_CHUNK_VARLEN']
    assert obj['packages']['triton-ascend'] == version
    junit(version + '-direct', 14)
    junit(version + '-retention', 5)
junit('post2-baseline-common-dv', 14)

for label, passed in [('3.2.2-gamma-default', False), ('3.2.2-gamma-off', True),
                      ('3.2.2.post2-gamma-default', True)]:
    lines = (HERE / 'records' / (label + '.log')).read_text().splitlines()
    obj = json.loads(next(s for s in reversed(lines) if s.startswith('{"device"')))
    assert obj['passed'] is passed
    assert obj['source_sha256'] == sha((HERE / 'repro_common_dv_scalar_gate.py').read_bytes())
    assert (HERE / 'records' / (label + '.exit')).read_text().strip() == ('0' if passed else '1')
print('Verified original raw checksums, unpatched 3.2.2 failure, 171d364 source identity, strict 14+5 results, and post2 boundary.')
print('Historical author-recorded NPU execution; not a fresh run, independent attestation, or first-fixed-release claim.')
