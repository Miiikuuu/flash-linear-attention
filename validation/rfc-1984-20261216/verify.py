# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sealed-dir', type=Path)
    args = parser.parse_args()
    payload = read(ROOT / 'payload-sha256.json')
    files = {str(path.relative_to(ROOT)) for path in ROOT.rglob('*')
             if path.is_file() and path.name != 'payload-sha256.json'}
    assert files == set(payload), 'Missing or extra payload files'
    for name, sha in payload.items():
        assert digest(ROOT / name) == sha, name
    manifest = read(ROOT / 'source-variants.json')
    for name, sha in manifest['base_files'].items():
        assert digest(REPO / name) == sha, name
    fwd_name = 'fla/ops/gsa/chunk_fwd.py'
    bwd_name = 'fla/ops/gsa/chunk_bwd.py'
    fwd = (REPO / fwd_name).read_text()
    original = 'inter_o = torch.empty_like(o, dtype=torch.float32) if IS_NPU and v.dtype == torch.bfloat16 else o'
    assert fwd.count(original) == 1
    variants = {
        'bf16': hashlib.sha256(fwd.replace(original, 'inter_o = o').encode()).hexdigest(),
        'cuda-fp32': hashlib.sha256(fwd.replace('if IS_NPU and v.dtype == torch.bfloat16 else o',
                                                'if v.dtype == torch.bfloat16 else o').encode()).hexdigest(),
    }
    base_keys = set(next(iter(manifest['cases'].values())))
    for name in read(ROOT / 'cases.json'):
        folder = ROOT / 'cases' / name
        report = read(folder / 'report.json')
        assert report['method_sha256'] == digest(ROOT / 'methods/probe_identical_case.py.txt'), name
        expected = {key: manifest['base_files'][key] for key in base_keys}
        if name.startswith('A2-bf16-'):
            expected[fwd_name] = variants['bf16']
        elif name.startswith('CUDA-fp32-'):
            expected[fwd_name] = variants['cuda-fp32']
        elif name.startswith('A2-prototype-'):
            for key in [fwd_name, bwd_name]:
                expected[key] = digest(ROOT / 'prototype-source' / (key + '.txt'))
        assert report['source_sha256'] == expected == manifest['cases'][name], name
        failures_expected = name in {'A2-bf16-original', 'A2-bf16-capture',
                                     'CUDA-bf16-original', 'CUDA-bf16-capture'}
        assert report['acceptance'] == (not failures_expected), name
        assert (folder / 'exit.txt').read_text().strip() == ('1' if failures_expected else '0'), name
        resource = folder / 'run.resource.json'
        if resource.exists():
            status = read(resource)
            assert status['reason'] is None, name
            assert status['child_returncode'] == int((folder / 'exit.txt').read_text()), name
        log = folder / 'run.log'
        if log.exists():
            assert 'FileExistsError' not in log.read_text(), name
        assert len(report['comparisons']) == 9, name
        assert all(row['passed'] == (row['max_abs_official'] <= 1e-6
                                     or row['relative_rms_official'] < row['tolerance'])
                   for row in report['comparisons']), name
        flags = report['flags']
        assert flags['FLA_CI_ENV'] == '0' and flags['TRITON_F32_DEFAULT'] == 'ieee', name
        assert flags['TRITON_INTERPRET'] is None and flags['FLA_DISABLE_BACKEND_DISPATCH'] is None, name
        if name not in {'A2-bf16-original', 'CUDA-native-seed42'}:
            assert report['provided_inputs_sha256'] == digest(ROOT / 'data/inputs-A2.pt'), name
        if name.startswith('A2-'):
            assert report['versions']['triton-ascend'] == '3.2.2' and report['device'] == 'Ascend910B4', name
        else:
            assert report['versions']['torch'] == '2.11.0+cu130' and report['versions']['triton'] == '3.6.0', name
        for check in report['fp32_relaunch_roundtrip_checks']:
            assert check['bitwise_equal_after_roundtrip'], name
    state_name = 'fla/ops/common/backends/triton_ascend/chunk_h.py'
    state = (REPO / state_name).read_text()
    old = '        b_h = tl.dot(b_k, b_v, b_h)'
    changed = '        b_k = b_k.to(k.dtype.element_ty).to(tl.float32)\n'
    changed += '        b_v = b_v.to(v.dtype.element_ty).to(tl.float32)\n' + old
    assert state.count(old) == 1
    quantized_sha = hashlib.sha256(state.replace(old, changed).encode()).hexdigest()
    for folder in (ROOT / 'replays').iterdir():
        report = read(folder / 'report.json')
        method = 'probe_state_replay.py.txt' if 'state' in folder.name.lower() else 'probe_inter_replay.py.txt'
        assert report['method_sha256'] == digest(ROOT / 'methods' / method), folder
        if method == 'probe_state_replay.py.txt':
            assert report['input_file_sha256'] == digest(ROOT / 'data/inputs-A2.pt'), folder
            input_sha = report['tensors_file_sha256']
        else:
            expected = variants['bf16'] if folder.name == 'A2-inter' else manifest['base_files'][fwd_name]
            assert report['source_sha256'] == expected, folder
            input_sha = report['input_file_sha256']
        if folder.name.startswith('A2-') and folder.name not in {'A2-h-CUDA-g'}:
            expected_input = read(ROOT / 'cases/A2-bf16-capture/tensor-index.json')['raw_capture_sha256']
        elif folder.name in {'CUDA-h-A2-g', 'A2-h-CUDA-g'}:
            expected_input = digest(ROOT / 'data' / (folder.name + '-stage-inputs.pt'))
        else:
            expected_input = digest(ROOT / 'data/stage-inputs.pt')
        assert input_sha == expected_input, folder
        if 'source_sha256' in report and isinstance(report['source_sha256'], dict):
            for name, sha in report['source_sha256'].items():
                expected = quantized_sha if folder.name == 'A2-state-quantized' and name == state_name else digest(REPO / name)
                assert sha == expected, (folder, name)
    for name in ['fp32', 'prototype']:
        report = read(ROOT / 'replay-runs/A2' / f'A2-{name}-peak.json')
        assert report['method_sha256'] == digest(ROOT / 'methods/measure_state_peak.py.txt'), name
        gate = ROOT / 'cases' / f'A2-{name}-original' / 'report.json'
        assert report['gate_report_sha256'] == digest(gate), name
        assert all(len(samples) == 3 for samples in report['peaks'].values()), name
    if args.sealed_dir:
        for seal in read(ROOT / 'original-seals.json'):
            assert digest(args.sealed_dir / seal['path']) == seal['sha256'], seal['path']
    print(f'PASS: {len(payload)} payload hashes, exact source variants, strict case outcomes and frozen methods.')


if __name__ == '__main__':
    main()
