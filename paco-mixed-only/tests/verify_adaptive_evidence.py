"""Check the bundled 910B3 evidence and reproduce paired timing summaries.

No device, driver, or third-party Python packages are required. Timings are in ms.
Run from any directory with 'python tests/verify_adaptive_evidence.py'.
"""
import csv
from collections import defaultdict
from math import exp, isclose, isfinite, log
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1] / 'evidence' / 'adaptive'


def load(name, size):
    with (ROOT / (name + '.csv')).open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != size:
        raise ValueError(f'{name}: expected {size} rows, got {len(rows)}')
    for line, row in enumerate(rows, 2):
        for key in ('finite', 'sorted', 'converged'):
            if key in row and float(row[key]) != 1:
                raise ValueError(f'{name}:{line}: {key}')
        if row.get('rc', '0') != '0' or row.get('result', 'PASS') != 'PASS':
            raise ValueError(f'{name}:{line}: failed run')
        for key in ('res', 'ou', 'ov', 'srel', 'max_srel', 'min_srel'):
            if key in row and not isfinite(float(row[key])):
                raise ValueError(f'{name}:{line}: nonfinite {key}')
        if 'stage2' not in row or name == 'release':
            continue  # Component medians need not sum to the median total.
        for target, fields in [('stage2', ('w', 'basis_qr', 'update', 'refresh')),
                               ('total', ('qr1', 'fp16', 'stage2', 'fp32', 'finish'))]:
            value = sum(float(row[k]) for k in fields)
            if not isclose(value, float(row[target]), abs_tol=.01):
                raise ValueError(f'{name}:{line}: inconsistent {target}')
    return rows


def group(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def compare(name, before, after):
    ratio = [y / x for x, y in zip(before, after)]
    geom = 1 - exp(mean(map(log, ratio)))
    pooled = 1 - sum(after) / sum(before)
    wins = sum(r < 1 for r in ratio)
    print(f'{name:<28} {mean(before):8.2f} {mean(after):8.2f} '
          f'{geom:8.2%} {pooled:8.2%} {wins:3d}/{len(after)}')


def series(rows, tag, field, samples):
    by_key = group(rows, 'case', 'tag')
    result = []
    for i in range(39):
        values = by_key[str(i), tag]
        if len(values) != samples:
            raise ValueError(f'Case {i} {tag}: expected {samples} samples')
        result.append(median(float(r[field]) for r in values))
    return result


def main():
    shape = load('shape_policy', 1)[0]
    if int(shape['shapes']) != 8192 ** 2 or int(shape['aligned_orders']) != 61:
        raise ValueError('Incomplete shape-policy coverage')
    for name, count in [('pilot', 376), ('wider', 57), ('gemm', 96), ('kernel', 28)]:
        load(name, count)
    if load('edge', 48) != load('final_edge', 48):
        raise ValueError('Regression results differ')
    summary = load('release', 86)
    raw = group(load('release_samples', 344), 'case', 'tag')
    digests = {}
    for r in summary:
        key = (r['case'], r['tag'])
        digests[key] = r['digest']
        records = raw[key]
        if len(records) != 4 or {x['digest'] for x in records} != {r['digest']}:
            raise ValueError(f'{key}: inconsistent repeated solve')
        for k in ('total', 'policy', 'wall', 'complete', 'high', 'sw', 'qr1', 'fp16',
                  'w', 'basis_qr', 'update', 'refresh', 'fp32', 'finish'):
            if not isclose(median(float(x[k]) for x in records), float(r[k])):
                raise ValueError(f'{key}: median mismatch for {k}')
        for k, field in [('estimate', 'total'), ('wall_estimate', 'wall')]:
            expected = sum(float(r[x]) for x in (field, 'policy', 'complete'))
            if not isclose(expected, float(r[k])):
                raise ValueError(f'{key}: inconsistent {k}')
    for key, runs in group(load('reuse', 108), 'case').items():
        hybrid = [r for r in runs if r['tag'] != 'adaptive']
        if len(hybrid) != 8 or len({r['digest'] for r in hybrid}) != 1:
            raise ValueError(f'{key}: different spectra with packing buffer reuse')
    first = load('request', 156)
    second = load('request2', 156)
    for row in first + second + load('cli', 20):
        tag = 'ah--' if row['tag'] == 'hybrid' else row['tag']
        if digests[row['case'], tag] != row['digest']:
            raise ValueError(f'CLI/request spectrum mismatch at {row["case"]}, {tag}')
    print('Comparison                    Before    After     Geom   Pooled    Wins')
    for metric in ('total', 'estimate', 'wall_estimate'):
        compare(metric, series(summary, 'legacy', metric, 1),
                series(summary, 'adaptive', metric, 1))
    for name, rows, samples in [('request 1', first, 2), ('request 2', second, 2),
                                ('combined requests', first + second, 4)]:
        compare(name, series(rows, 'legacy', 'ms', samples),
                series(rows, 'adaptive', 'ms', samples))
    quality = load('matched_accuracy', 195)
    by_count = {(r['case'], r['q']): r['digest'] for r in quality}
    if len(by_count) != 195:
        raise ValueError('Missing matched quality record')
    for r in load('cli_matched', 12):
        key = r['case'], r['sw']
        if r['digest'] != by_count[key]:
            raise ValueError(f'CLI matched spectrum mismatch at {key}')
    load('profile_control', 14)
    load('profile_reruns', 4)
    # The first mixed profile has inconsistent timestamps. Use its full rerun.
    counters = [r for r in load('profile_pipe', 80) if r['product'] == 'structured-fp32']
    counters += load('profile_repeat', 40)
    for key, records in group(counters, 'product', 'step').items():
        if {int(r['block']) for r in records} != set(range(20)):
            raise ValueError(f'Missing AIC at {key}')
        if any(float(r['aic_time(us)']) > 1.05 * float(r['task_us']) for r in records):
            raise ValueError(f'Implausible AIC duration at {key}')
    for study, count in [('ablation', 2), ('matched', 5)]:
        rows = load(study, 78 * (count + 1))
        for (case,), runs in group(rows, 'case').items():
            if len({(x['steps'], x['product']) for x in runs}) != 1:
                raise ValueError(f'Basis settings changed in {study}, case {case}')
            for x in runs:
                if x['tag'] == 'auto':
                    if x['digest'] != digests[case, 'adaptive']:
                        raise ValueError(f'Adaptive spectrum mismatch at {case}')
                elif x['q'] != x['tag']:
                    raise ValueError(f'Sweep override mismatch at {case}')
                if x['digest'] != by_count[case, x['q']]:
                    raise ValueError(f'Spectrum mismatch in {study}, case {case}')
        for q in range(count):
            compare(f'{study}: {q} to adaptive', series(rows, str(q), 'total', 2),
                    series(rows, 'auto', 'total', 2))
    best = [r for r in summary if r['tag'] == 'adaptive']
    print('Adaptive maxima', {k: max(float(r[k]) for r in best)
                              for k in ('res', 'ou', 'ov', 'srel', 'max_srel')})
    print('PASS')


if __name__ == '__main__':
    main()
