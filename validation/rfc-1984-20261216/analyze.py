# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def metric(ref, actual):
    x, y = ref.double(), actual.double()
    assert x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
    difference = x - y
    return {'mismatches': torch.count_nonzero(difference).item(), 'max_abs': difference.abs().max().item(),
            'relative_rms_float64': (difference.square().mean().sqrt() / (x.square().mean().sqrt() + 1e-8)).item()}


def load_case(name):
    folder = ROOT / 'cases' / name
    index = read(folder / 'tensor-index.json')
    tensors = {}
    for filename, entries in index['groups'].items():
        group = torch.load(folder / filename, map_location='cpu', weights_only=True)
        assert set(group) == set(entries), filename
        for key, tensor in group.items():
            actual = {'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
                      'sha256': hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
            assert actual == entries[key], (name, key)
        tensors.update(group)
    assert set(tensors) == set(index['key_order']), name
    for key, value in tensors.items():
        if key.startswith(('actual/', 'reference/')):
            assert torch.isfinite(value).all(), (name, key)
    return tensors


def same_summary(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_summary(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(same_summary(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-14)
    return left == right


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = {name: load_case(name) for name in read(ROOT / 'cases.json')}
    reports = {name: read(ROOT / 'cases' / name / 'report.json') for name in cases}
    pairs = [('A2-bf16-original', 'A2-bf16-capture'), ('A2-fp32-original', 'A2-fp32-capture'),
             ('A2-prototype-original', 'A2-prototype-capture'), ('CUDA-bf16-original', 'CUDA-bf16-capture'),
             ('CUDA-fp32-original', 'CUDA-fp32-capture')]
    parity = {}
    for original, captured in pairs:
        for key in cases[original]:
            assert torch.equal(cases[original][key], cases[captured][key]), (original, key)
        parity[original] = True
    a2, cuda = cases['A2-bf16-capture'], cases['CUDA-bf16-capture']
    stage = torch.load(ROOT / 'data/stage-inputs.pt', weights_only=True)
    for key, tensor in stage.items():
        assert torch.equal(a2[key], tensor), key
    for key in ['inter/q', 'inter/k', 'gate/normalized_s']:
        assert torch.equal(a2[key], cuda[key]), key
    names = ['gate/normalized_s', 'gate/cumulative_g', 'inter/h', 'inter/o', 'inter/A',
             'inter/fp32_relaunch_o', 'inter/fp32_relaunch_A', 'forward/p', 'actual/dq', 'reference/dq']
    full_pipeline = {name: metric(a2[name], cuda[name]) for name in names}
    replays = {folder.name: torch.load(folder / 'tensors.pt', weights_only=True)
               for folder in (ROOT / 'replays').iterdir() if folder.is_dir()}
    inter_a2, inter_cuda = replays['A2-inter'], replays['CUDA-inter-common']
    inter = {name: metric(inter_a2[name], inter_cuda[name]) for name in inter_a2}
    assert torch.equal(inter_a2['original/bfloat16/o'], a2['inter/o'])
    assert torch.equal(inter_a2['original/bfloat16/A'], a2['inter/A'])
    state, state_quantized = {}, {}
    for key in replays['A2-state']:
        state[key] = metric(replays['A2-state'][key], replays['CUDA-state-common'][key])
        state_quantized[key] = metric(replays['A2-state-quantized'][key], replays['CUDA-state-common'][key])
    counterfactual = {name: metric(inter_cuda['original/bfloat16/o'], replays[name]['original/bfloat16/o'])
                      for name in ['CUDA-h-A2-g', 'A2-h-CUDA-g']}
    for folder in (ROOT / 'replays').iterdir():
        report = read(folder / 'report.json')
        for check in report['roundtrip_checks']:
            assert check['device_cast_equals_cpu'], folder
            for key in ['fp32_relaunch_rounds_to_original', 'float32_relaunch_rounds_to_original',
                        'final_state_unchanged_by_output_dtype']:
                if key in check:
                    assert check[key], (folder, key)
    rng_a2 = torch.load(ROOT / 'data/inputs-A2.pt', weights_only=True)
    rng_cuda = torch.load(ROOT / 'data/inputs-CUDA-native-seed42.pt', weights_only=True)
    peaks = {}
    for name in ['fp32', 'prototype']:
        report = read(ROOT / 'replay-runs/A2' / f'A2-{name}-peak.json')
        peaks[name] = {mode: [item['incremental_peak_bytes'] for item in values]
                       for mode, values in report['peaks'].items()}
    summary = {
        'recorded_public_case': {name: {'acceptance': report['acceptance'],
                                        'dq': next(row for row in report['comparisons'] if row['name'] == 'dq')}
                                 for name, report in reports.items() if not report['capture']},
        'capture_bitwise_parity': parity,
        'native_seed42_q_equal_across_devices': torch.equal(rng_a2['q'], rng_cuda['q']),
        'pipeline_A2_vs_CUDA': full_pipeline,
        'common_q_k_h_g_inter_replay': inter,
        'common_k_s_g_h0_state_replay': state,
        'quantized_state_operands_A2_vs_original_CUDA': state_quantized,
        'first_chunk_initial_fp32_state': metric(replays['A2-state']['original/float32'][:, 0],
                                                 replays['CUDA-state-common']['original/float32'][:, 0]),
        'counterfactual_CUDA_inter': counterfactual,
        'fixed_A2_reference_dq_float64': {name: metric(a2['reference/dq'], data['actual/dq'])
                                          for name, data in [('A2', a2), ('CUDA', cuda)]},
        'allocator_incremental_peaks_bytes': peaks,
    }
    target = ROOT / 'summary.json'
    if args.check:
        assert same_summary(summary, read(target)), 'Numerical summary mismatch'
        print('PASS: tensor value hashes, identical inputs, capture parity, stage replays and numerical summary.')
    else:
        target.write_text(json.dumps(summary, indent=2) + '\n')
        print('Recorded numerical summary for eleven case records and seven controlled replays.')


if __name__ == '__main__':
    main()
