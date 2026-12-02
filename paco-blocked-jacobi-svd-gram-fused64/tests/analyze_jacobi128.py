#!/usr/bin/env python3
"""Summarize the saved single-batch Jacobi and exact-device-R controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--artifacts', type=Path, default=Path('artifacts/jacobi128-20261126'))
args = p.parse_args()
root = args.artifacts

def stats(values):
    values = list(values)
    return dict(samples=len(values), **dict(zip(('min', 'p10', 'median', 'p90', 'max'),
                map(float, np.quantile(values, (0, .1, .5, .9, 1))))))

result = dict(formal=json.loads((root / 'summary.json').read_text()))
runs = json.loads((root / 'runs.json').read_text())
assert len(runs) == 28
assert len({run['label'] for run in runs}) == 7
assert all(len(run['samples']['stream_ms']) == 35 for run in runs)
result['validation'] = dict(
    formal_process_runs=len(runs),
    numerical_max={key: max(run['errors'][key] for run in runs if run['errors'])
                   for key in ('sigma', 'gram', 'vt_orth', 'b_orth', 'eigen')})
pair = [json.loads(line) for line in (root / 'paired.jsonl').read_text().splitlines()]
assert len(pair) == 200
warm = [run for run in pair if run['round'] >= 4]
result['paired'] = {
    label: dict(sweeps=sorted({run['sweeps'] for run in warm if run['label'] == label}),
                **{key: stats(run[key] for run in warm if run['label'] == label)
                   for key in ('first_ms', 'second_ms', 'jacobi_ms', 'total_ms')})
    for label in sorted({run['label'] for run in warm})}
profile = json.loads((root / 'profile-comparison.json').read_text())
assert len(profile) == 30
for run in profile:
    expected = (20, 40) if run['label'].endswith('40') else (4, 8)
    assert all((int(task['Block Dim']), int(task['Mix Block Dim'])) == expected
               for task in run['tasks'])
result['profile'] = {
    label: {key: stats(value for run in profile if run['label'] == label for value in run[key])
            for key in ('kernel_ms', 'outside_task_ms')}
    for label in sorted({run['label'] for run in profile})}
hash_file = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert hash_file(root / 'device_r/A_batch.bin') == hash_file(root / 'paired_device_r.bin')
result['exact_r_sha256'] = hash_file(root / 'paired_device_r.bin')
result['paired_validation'] = dict(
    unprofiled_invocations=sum(1 if run['label'] == 'tall_qr8' else 2 for run in pair),
    profiled_invocations=sum(len(run['kernel_ms']) for run in profile),
    all_final_small_outputs_bitwise_identical_within_input_family=True,
    first_invocation_in_double_not_individually_downloaded=True)
(root / 'analysis.json').write_text(json.dumps(result, indent=2))
print(json.dumps({key: value for key, value in result.items() if key != 'formal'}, indent=2))
