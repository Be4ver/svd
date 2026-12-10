"""Audit the combined Task3/Order8 experiment before selecting production."""
from pathlib import Path
import json
import math
import statistics

OUT = Path(__file__).resolve().parent
ROOT = OUT / 'order8-task3-gate'
EXPECTED_SHA = '3d0f7f024b3d1cd076272a6e61010e9617adf822c299ba503d07de5e987b109a'
assert (ROOT / 'bgesvdj_order8_task3_gate.PASS').exists()
maxima = {}


def accuracy(errors):
    for metric, value in errors.items():
        assert math.isfinite(value) and 0 <= value < (5e-5 if metric == 'sigma' else 2e-4)
        maxima[metric] = max(maxima.get(metric, 0), value)


edges = json.loads((ROOT / 'bgesvdj_order8_task3_edges/results.json').read_text())
assert len(edges) == 134
assert json.loads((ROOT / 'bgesvdj_order8_task3_edges/metadata.json').read_text())['exe_sha256'] == EXPECTED_SHA
for case in edges:
    assert case['converged']
    accuracy(case['errors'])
correct = []
for path in (ROOT / 'bgesvdj_order8_task3_correct').glob('o*/*.json'):
    case = json.loads(path.read_text())
    assert case['exe_sha256'] == EXPECTED_SHA
    for row in case['results'].values():
        assert row['converged'] and row['accuracy_pass']
        assert row['completed_matrices'] == case['batch']
        assert row['matrix_sweeps_available']
        accuracy(row['errors'])
    correct.append(case)
assert len(correct) == 80
summary = json.loads((ROOT / 'bgesvdj_order8_task3_time_summary.json').read_text())
rows = [r for r in summary['cases'] if r['policy'] == 3]
assert len(rows) == 80
for path in (ROOT / 'bgesvdj_order8_task3_time').glob('o*/*.json'):
    timed = json.loads(path.read_text())
    reference = next(r for r in correct if all(r[k] == timed[k] for k in ('order', 'batch', 'exponent', 'mode')))
    assert timed['exe_sha256'] == reference['exe_sha256']
    assert timed['input_sha256'] == reference['input_sha256']
    for policy, rounds in timed['results'].items():
        assert len(rounds) == 3
        for cycle in rounds:
            assert cycle['outputs'] == reference['results'][policy]['outputs']
            assert cycle['total_sweeps'] == reference['results'][policy]['total_sweeps']
            assert cycle['converged'] and cycle['completed_matrices'] == timed['batch']
            assert len(cycle['samples_ms']) == 10
            assert all(math.isfinite(x) and x > 0 for x in cycle['samples_ms'])
groups = []
for batch in sorted(set(r['batch'] for r in rows)):
    g = [r for r in rows if r['batch'] == batch]
    assert len(g) == 8
    if batch <= 128:
        assert all(r['all_rounds_faster'] for r in g)
    groups.append(dict(batch=batch, cases=len(g),
        geomean_paired_ratio=statistics.geometric_mean(r['median_paired_ratio'] for r in g),
        geomean_sample_median_ratio=statistics.geometric_mean(r['median_sample_ratio'] for r in g),
        all_rounds_faster=sum(r['all_rounds_faster'] for r in g)))
result = dict(experiment_sha256=EXPECTED_SHA, edge_cases=len(edges),
    accuracy_configs=len(correct), accuracy_policy_runs=2 * len(correct), max_errors=maxima,
    identical_matrix_sweeps=sum(r['results']['3']['matrix_sweeps_identical_to_base'] for r in correct),
    identical_outputs=sum(r['results']['3']['output_identical_to_base'] for r in correct),
    timing_configs=len(rows), timing_rounds=3, samples_per_policy_round=10,
    by_batch=groups, selected_policy=3, rejected_tail32_policy=7)
(OUT / 'order8-task3-audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
