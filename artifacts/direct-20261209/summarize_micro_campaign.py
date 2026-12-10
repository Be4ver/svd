"""Summarize independent ablations using within-cycle paired time ratios."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

p = argparse.ArgumentParser()
p.add_argument('root', type=Path)
p.add_argument('--output', type=Path)
a = p.parse_args()
groups = defaultdict(list)
accuracy = defaultdict(list)
cases = []
for path in sorted(a.root.glob('o*-b*-k*/*.json')):
    case = json.loads(path.read_text())
    if 'results' not in case:
        continue
    base = case['results']['0']
    for policy, result in case['results'].items():
        key = (case['order'], int(policy))
        if isinstance(result, list):
            assert len(base) == len(result)
            assert all(x['cycle'] == y['cycle'] for x, y in zip(base, result))
            ratios = [x['min_ms'] / y['min_ms'] for x, y in zip(base, result)]
            med_ratios = [x['median_ms'] / y['median_ms'] for x, y in zip(base, result)]
            item = {k: case[k] for k in ('order', 'batch', 'exponent', 'mode')}
            item.update(policy=int(policy), paired_ratios=ratios,
                        median_paired_ratio=statistics.median(ratios),
                        median_sample_ratio=statistics.median(med_ratios),
                        all_rounds_faster=all(r > 1 for r in ratios))
            groups[key].append(item)
            cases.append(item)
        else:
            accuracy[key].append(result)
summary = []
for (order, policy), rows in sorted(groups.items()):
    summary.append(dict(order=order, policy=policy, cases=len(rows),
        geomean_paired_ratio=statistics.geometric_mean(r['median_paired_ratio'] for r in rows),
        geomean_median_sample_ratio=statistics.geometric_mean(r['median_sample_ratio'] for r in rows),
        all_rounds_faster_cases=sum(r['all_rounds_faster'] for r in rows),
        faster_cases=sum(r['median_paired_ratio'] > 1 for r in rows),
        min_paired_ratio=min(r['median_paired_ratio'] for r in rows)))
checks = []
for (order, policy), rows in sorted(accuracy.items()):
    maxima = {}
    for row in rows:
        for name, value in row.get('errors', {}).items():
            maxima[name] = max(maxima.get(name, 0), value)
    checks.append(dict(order=order, policy=policy, cases=len(rows),
        accuracy_pass=sum(bool(r.get('accuracy_pass')) for r in rows),
        converged=sum(bool(r.get('converged')) for r in rows),
        outputs_identical=sum(bool(r.get('output_identical_to_base', policy == 0)) for r in rows),
        matrix_sweeps_identical=sum(bool(r.get('matrix_sweeps_identical_to_base', policy == 0)) for r in rows),
        max_errors=maxima))
report = dict(root=str(a.root), correctness=checks, timing=summary, cases=cases)
if a.output:
    a.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: v for k, v in report.items() if k != 'cases'}, indent=2))
