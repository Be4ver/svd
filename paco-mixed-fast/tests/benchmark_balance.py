#!/usr/bin/env python3
"""Matched device timings for the static and balanced block-pair queues."""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import re
from statistics import median
import tempfile

import numpy as np

from benchmark_fast import sha
from balance_guard import matched_group, run_cli
from replay_inputs import generate
from validate_mixed import preflight


def cases_from_csv(path, ids=None):
    selected = set(ids) if ids else None
    seen = set()
    cases = []
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if int(row['batch']) != 1:
                continue
            case_id = int(row['case_id'])
            if selected is not None and case_id not in selected:
                continue
            m, n, exp, seed = (int(row[k]) for k in ('m', 'n', 'cond_exp', 'seed'))
            if (case_id in seen or row['dtype']!='float32' or not 0 < n <= m <= 8192 or
                    not 0 <= exp <= 12 or float(row['cond']) != 10**exp or seed < 0):
                raise ValueError('unsupported or duplicate case '+str(case_id))
            seen.add(case_id)
            cases.append((f'gen{exp}_{m}_{n}_{seed}', row))
    if not cases or (selected is not None and seen != selected):
        raise ValueError('missing batch=1 CSV case')
    return cases


def gpu_row(source, results):
    row = source.copy()
    for r in results:
        mode = r['mode']
        gpu = float(source[f'time_{mode}_ms'])
        if not math.isfinite(gpu) or gpu<=0:
            raise ValueError('bad GPU duration')
        row[f'npu_static_{mode}_ms'] = r['baseline_ms']
        row[f'npu_mixed_{mode}_ms'] = r['candidate_ms']
        row[f'speedup_mixed_{mode}'] = gpu/r['candidate_ms']
        row[f'speedup_mixed_vs_static_{mode}'] = r['speedup_total']
    return row


def make_input(case, work, generator, root):
    if not re.fullmatch(r'[a-zA-Z0-9_]+', case):
        raise ValueError('invalid case name')
    # gen<exponent>_<rows>_<columns>_<seed> uses the supplied GPU generator.
    if case.startswith('gen'):
        name, m, n, seed = case.split('_')
        m, n, seed = int(m), int(n), int(seed)
        if not (1 <= n <= m <= 8192 and 0 <= int(name[3:]) <= 12):
            raise ValueError('invalid shape or condition exponent')
        if generator is None:
            raise ValueError('gen cases require --generator gen_matrix_batch.py')
        spec = importlib.util.spec_from_file_location('gen_matrix_batch', generator)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        a = module.generate_batch(m, n, 1, 10**int(name[3:]), seed=seed,
                                  dtype=np.float32, verbose=False)[0]
        if a.shape!=(1,m,n) or a.dtype!=np.float32:
            raise ValueError('generator must return one FP32 matrix')
        a.tofile(work / 'A_batch.bin')
        return work, m, n
    n = int(case.rsplit('_', 1)[1])
    if not 1 <= n <= 8192:
        raise ValueError('invalid size')
    if root and (root / case / 'input' / 'A_batch.bin').is_file():
        return root / case / 'input', n, n
    generate(case, n).tofile(work / 'A_batch.bin')
    return work, n, n


def measure(binary, schedule, m, n, data, case, mode, repeat, log,
            worker=None, inspect_output=None):
    compute_u = mode != 'noU'
    mixed = mode in ('withU', 'noU')
    args = [str(binary), '1', str(m), str(n), '1', '40', '100', '--precision',
            'mixed' if mixed else mode, '--repeat', str(repeat), '--input-dir', str(data)]
    if schedule:
        args += ['--pair-schedule', schedule]
    if compute_u:
        args.append('--compute-u')
    if mixed:
        args += ['--no-b-rot'] if compute_u else ['--compute-vt', 'off']
    with tempfile.TemporaryDirectory() as folder:
        print(args, file=log, flush=True)
        command = args + ['--output-dir', folder]
        if worker is None:
            preflight(log)
            run_cli(command, log)
        else:
            worker.solve(command, log)
        d = Path(folder)
        result = json.loads((d / 'metrics.json').read_text())
        if mixed and (result['compute_u'] != compute_u or result.get('compute_vt', True) != compute_u
                      or result['b_rows'] != 0):
            raise ValueError(f'{case} inconsistent output flags')
        if not result['converged'] or len(result['runs']) != repeat:
            raise RuntimeError(f'{case} incomplete solve')
        if schedule and schedule != 'auto' and (result['stage3_pair_schedule'] != schedule or
                (mixed and result['stage1_pair_schedule'] != schedule)):
            raise RuntimeError(f'{case} unexpected schedule')
        sweeps = {(r.get('stage1_sweeps', 0), r['stage3_sweeps']) for r in result['runs']}
        if len(sweeps) != 1 or not all(r['stage3_converged'] for r in result['runs']):
            raise RuntimeError(f'{case} inconsistent convergence')
        files = {p.name: sha(p) for p in d.glob('*.bin')}
        required = {'sigma.bin'}
        if compute_u:
            required.update(('Q.bin', 'Q_order.bin', 'Vt.bin'))
            if not mixed:
                required.add('B_rot.bin')
        if set(files) != required:
            raise RuntimeError(f'{case} missing or unexpected outputs {set(files) ^ required}')
        if compute_u:
            sizes = {'Vt.bin': n*n, 'Q.bin': m*(n if mixed else m), 'Q_order.bin': n}
            if any((d/name).stat().st_size != size*4 for name, size in sizes.items()):
                raise RuntimeError(f'{case} output shape mismatch')
        s = np.fromfile(d / 'sigma.bin', np.float32)
        if len(s) != min(m,n) or not np.all(np.isfinite(s)) or s[-1] < 0 or np.any(np.diff(s)>0):
            raise RuntimeError(f'{case} invalid singular values')
        for r in result['runs']:
            if not math.isfinite(r['total_stream_ms']) or r['total_stream_ms'] <= 0:
                raise RuntimeError('invalid device duration')
        if inspect_output is not None:
            inspect_output(d, result)
        return dict(binary_sha256=sha(binary) if worker is None else worker.digest,
                    args=args, output_sha256=files,
                    stage1=result.get('stage1_pair_schedule', 'none' if not mixed else 'static'),
                    stage3=result.get('stage3_pair_schedule', 'static'), sweeps=list(sweeps.pop()),
                    ms=[r['total_stream_ms'] for r in result['runs']],
                    seed_ms=[r['stage1_seed_ms'] for r in result['runs']] if mixed else [],
                    finish_ms=[r['stage3_fp32_ms'] for r in result['runs']] if mixed else [])


def summarize(record):
    trials = record['trials']
    if not trials or any(t['sweeps'] != trials[0]['sweeps'] or
                         t['output_sha256'] != trials[0]['output_sha256'] for t in trials):
        raise ValueError('inconsistent sweeps or different output bits')
    row = {k: record[k] for k in ('case', 'mode', 'm', 'n')}
    row.update(seed_sweeps=trials[0]['sweeps'][0], finish_sweeps=trials[0]['sweeps'][1])
    if len({len(t['ms']) for t in trials}) != 1 or len(trials)%2:
        raise ValueError('unequal trial sizes')
    for name in ('baseline', 'candidate'):
        runs = [t for t in trials if t['variant'] == name]
        if len(runs)*2!=len(trials) or len({(r['stage1'], r['stage3'], r['binary_sha256']) for r in runs}) != 1:
            raise ValueError('missing or inconsistent schedule')
        row[name+'_stage1'] = runs[0]['stage1']
        row[name+'_stage3'] = runs[0]['stage3']
        for metric in ('seed_ms', 'finish_ms', 'ms'):
            values = [v for t in runs for v in t[metric][1:]]
            if metric=='ms' or record['mode'] in ('withU','noU'):
                if len(values)!=len(runs)*(len(trials[0]['ms'])-1) or not values:
                    raise ValueError('missing hot device times')
                if any(not math.isfinite(v) or v<=0 for v in values):
                    raise ValueError('invalid hot device times')
            row[name+'_'+metric] = median(values) if values else None
            if metric=='ms':
                row[name+'_hot_samples'] = len(values)
                row[name+'_min_ms'], row[name+'_max_ms'] = min(values), max(values)
                row[name+'_mad_ms'] = median(abs(v-row[name+'_ms']) for v in values)
    for stage, metric in [('seed', 'seed_ms'), ('finish', 'finish_ms'), ('total', 'ms')]:
        value = row['candidate_'+metric]
        row['speedup_'+stage] = row['baseline_'+metric] / value if value else None
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--baseline', type=Path, help='default is --binary with static scheduling')
    p.add_argument('--legacy-baseline', action='store_true', help='omit flag for an older executable')
    p.add_argument('--schedule', choices=('static', 'sweep', 'balanced', 'auto'), default='auto')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--cases', nargs='+', help='e.g. kappa1e4_4096 or gen8_3136_3136_363')
    source.add_argument('--csv', type=Path, help='svd_cases_filled.csv, only batch=1 rows')
    p.add_argument('--case-ids', nargs='+', type=int, help='optional subset for --csv')
    p.add_argument('--modes', nargs='+', choices=('withU', 'noU', 'fp16', 'fp32'), default=['withU', 'noU'])
    p.add_argument('--repeat', type=int, default=4, help='includes one warm-up per process')
    p.add_argument('--order', choices=('AB', 'ABBA', 'ABBAABBA'), default='ABBA')
    p.add_argument('--generator', type=Path)
    p.add_argument('--input-root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.repeat < 2 or (a.legacy_baseline and not a.baseline):
        p.error('use --repeat >=2 and pass --baseline when using --legacy-baseline')
    if a.csv and (not a.generator or set(a.modes)-{'withU','noU'}):
        p.error('--csv requires --generator and mixed modes withU and/or noU')
    if not a.csv and a.case_ids:
        p.error('--case-ids requires --csv')
    cases = (cases_from_csv(a.csv, a.case_ids) if a.csv else
             [(name, None) for name in (a.cases or ['kappa1e4_4096', 'kappa1e8_8192'])])
    variants = {'A': ('baseline', (a.baseline or a.binary).resolve(), None if a.legacy_baseline else 'static'),
                'B': ('candidate', a.binary.resolve(), a.schedule)}
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out/'trials.jsonl').open('w') as raw, (a.out/'summary.csv').open('w', newline='') as summary, \
            (a.out/'run.log').open('w') as log:
        writer = None
        first_gpu = True
        for case, original in cases:
            with tempfile.TemporaryDirectory() as d:
                data, m, n = make_input(case, Path(d), a.generator, a.input_root)
                if (data/'A_batch.bin').stat().st_size != m*n*4:
                    raise ValueError('input shape mismatch')
                fingerprint = sha(data/'A_batch.bin')
                comparison = []
                sigma = None
                for mode in a.modes:
                    def block():
                        trials = []
                        for key in a.order:
                            variant, binary, schedule = variants[key]
                            trial = measure(binary, schedule, m, n, data, case, mode, a.repeat, log)
                            trials.append(dict(variant=variant, **trial))
                        return trials
                    trials = matched_group(block, log)
                    record = dict(case=case, m=m, n=n, mode=mode, input_sha256=fingerprint, trials=trials)
                    if case.startswith('gen'):
                        record['generator_sha256'] = sha(a.generator)
                    if original is not None:
                        record['source_row'] = original
                    print(json.dumps(record, allow_nan=False), file=raw, flush=True)
                    row = summarize(record)
                    if mode in ('withU', 'noU'):
                        current = trials[0]['output_sha256']['sigma.bin']
                        if sigma is not None and current != sigma:
                            raise ValueError('singular values differ between output modes')
                        sigma = current
                    comparison.append(row)
                    if writer is None:
                        writer = csv.DictWriter(summary, fieldnames=list(row), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    summary.flush()
                    print(case, mode, round(row['baseline_ms'], 4), round(row['candidate_ms'], 4),
                          round(row['speedup_total'], 4), flush=True)
                if original is not None:
                    merged = gpu_row(original, comparison)
                    with (a.out/'gpu_vs_npu.csv').open('a', newline='', encoding='utf-8') as f:
                        gpu = csv.DictWriter(f, fieldnames=list(merged), lineterminator='\n')
                        if first_gpu:
                            gpu.writeheader()
                            first_gpu = False
                        gpu.writerow(merged)


if __name__ == '__main__':
    main()
