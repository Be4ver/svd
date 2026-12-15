"""Validate compressed, paired Jacobi trials and recreate the batch-one GPU table."""
import csv
import gzip
import hashlib
import json
import math
from statistics import median

from benchmark_balance import gpu_row, summarize


def orders(case_id):
    # Avoid aliasing run order with the four condition exponents in the CSV.
    ab = ('static', 'auto')
    if hashlib.sha256(str(case_id).encode()).digest()[0] & 1:
        ab = ab[::-1]
    return {'withU': ab, 'noU': ab[::-1]}


def repeats(m, n):
    return 4 if m*n >= 4194304 else 6


def read_records(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def validate(record, binary):
    row = record['source_row']
    idx, m, n, e, seed = (int(row[k]) for k in ('case_id', 'm', 'n', 'cond_exp', 'seed'))
    case = record['case']
    if (case != f'gen{e}_{m}_{n}_{seed}' or int(row['batch']) != 1
            or not 0 < n <= m <= 8192 or row['dtype'] != 'float32' or float(row['cond']) != 10**e
            or len(record['input_sha256']) != 64 or not math.isfinite(record['probe_residual'])
            or record['probe_residual'] < 0):
        raise ValueError('inconsistent input '+case)
    schedules = []
    for key, limit in (('seed_block', 20), ('finish_block', 32)):
        block = record[key]
        if block not in (16, 32, 64):
            raise ValueError('invalid block')
        jobs = (n + 2*block - 1)//(2*block)
        schedules.append('balanced' if jobs > limit else 'sweep')
    summary = []
    sigma = set()
    for mode, pair in orders(idx).items():
        trials = record[mode]
        if len(trials) != 2:
            raise ValueError('incomplete pair '+case)
        for schedule, trial in zip(pair, trials):
            active = schedule == 'auto'
            expected = schedules if active else ['static', 'static']
            outputs = {'sigma.bin'}
            if mode == 'withU':
                outputs.update(('Q.bin', 'Q_order.bin', 'Vt.bin'))
            if (trial['binary_sha256'] != binary or len(trial['ms']) != repeats(m, n)
                    or trial['variant'] != ('candidate' if active else 'baseline')
                    or [trial['stage1'], trial['stage3']] != expected
                    or not all(0 < count <= 100 for count in trial['sweeps'])
                    or set(trial['output_sha256']) != outputs
                    or any(len(h) != 64 for h in trial['output_sha256'].values())):
                raise ValueError(f'inconsistent schedule, outputs or repetitions in {case} {mode}')
            sigma.add(trial['output_sha256']['sigma.bin'])
        summary.append(summarize(dict(case=case, m=m, n=n, mode=mode, trials=trials)))
    if len(sigma) != 1 or summary[0]['finish_sweeps'] != summary[1]['finish_sweeps']:
        raise ValueError('different singular values or convergence across output modes '+case)
    return summary


def compare_previous(record, previous, summary):
    row = record['source_row']
    job = [int(row[k]) for k in ('case_id', 'm', 'n', 'cond_exp', 'seed')]
    if (previous['job'] != job or previous['input_sha256'] != record['input_sha256']
            or not previous['sigma_equal']):
        raise ValueError('historical input differs '+record['case'])
    for item in summary:
        mode = item['mode']
        prev = previous[mode]
        if (not prev['converged'] or len(prev['stream_ms']) != repeats(*job[1:3])
                or not all(math.isfinite(t) and t > 0 for t in prev['stream_ms'])
                or prev['ms'] != median(prev['stream_ms'][1:])
                or prev['tol'] != record['tolerance']
                or prev['sigma_hash'] != record[mode][0]['output_sha256']['sigma.bin']
                or prev['sweeps'] != [item['finish_sweeps']]*len(prev['stream_ms'])):
            raise ValueError('historical solve differs '+record['case']+' '+mode)


def table(records, binary, previous=None):
    seen = set()
    before = {r['job'][0]: r for r in read_records(previous)} if previous else {}
    for record in records:
        row = record['source_row']
        idx = int(row['case_id'])
        if idx in seen:
            raise ValueError(f'duplicate ID {idx}')
        seen.add(idx)
        summary = validate(record, binary)
        result = gpu_row(row, summary)
        if previous:
            compare_previous(record, before[idx], summary)
            for item in summary:
                mode = item['mode']
                old = before[idx][mode]['ms']
                result[f'npu_previous_{mode}_ms'] = old
                result[f'speedup_mixed_vs_previous_{mode}'] = old/item['candidate_ms']
        result.update(npu_seed_schedule=summary[0]['candidate_stage1'],
                      npu_finish_schedule=summary[0]['candidate_stage3'],
                      npu_finish_sweeps=summary[0]['finish_sweeps'],
                      npu_hot_samples=summary[0]['candidate_hot_samples'],
                      npu_probe_residual=record['probe_residual'])
        yield result


def export(folder, inputs, previous=None):
    """Only publish the CSV when all requested cases pass integrity checks."""
    binary = json.loads((folder/'manifest.json').read_text())['worker']
    archive = folder/'trials.jsonl.gz'
    with gzip.GzipFile(filename=str(archive), mode='wb', mtime=0) as raw:
        for _, row in inputs:
            path = folder/'cases'/(row['case_id']+'.json')
            raw.write(path.read_bytes().strip()+b'\n')
    rows = list(table(read_records(archive), binary, previous))
    temp = folder/'table.tmp'
    with temp.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(folder/'gpu_vs_npu.csv')
    print('Verified', len(rows), 'paired batch-one rows', flush=True)
