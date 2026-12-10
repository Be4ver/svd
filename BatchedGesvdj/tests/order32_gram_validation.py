#!/usr/bin/env python3
"""Device 0 correctness and CSV-aligned measurements for the Order32 Gram work."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from benchmark_comparison import validate


def phase_shares(metrics):
    # Counters overlap across AIC and AIV endpoints. Normalize each engine
    # separately, using sums over endpoints rather than sums of medians.
    result = {}
    for key, phases in (
        ('aic_endpoint_cycles', ('aic_gram', 'aic_apply')),
        ('aiv_endpoint_cycles', ('aiv_gram', 'aiv_resident', 'aiv_empty_queue',
                                 'aiv_preparation', 'aiv_finalization')),
    ):
        totals = np.asarray(metrics[key], dtype=np.float64).sum(axis=0)
        denominator = float(totals.sum())
        result.update({name: float(value)/denominator if denominator else 0.0
                       for name, value in zip(phases, totals)})
    return result


def run(exe, root, name, data, q, repeat=3, extra=()):
    case = root / name
    inp, out = case / 'input', case / 'output'
    inp.mkdir(parents=True, exist_ok=True)
    data.astype(np.float32).tofile(inp / 'A_batch.bin')
    b, m, n = data.shape
    cmd = [str(exe), str(m), str(n), str(b), '--device', '0', '--repeat', str(repeat),
           '--input-dir', str(inp), '--output-dir', str(out), *extra]
    if q:
        cmd.append('--compute-q')
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    (case / 'run.log').write_text(p.stdout + p.stderr)
    if p.returncode:
        raise RuntimeError(f'{name}: exit {p.returncode}: {p.stdout}{p.stderr}')
    metrics = json.loads((out / 'metrics.json').read_text())
    assert metrics['completed_matrices'] == b, name
    assert metrics['converged'], name
    errors = validate(data, out, q, sorted_output='--no-sort' not in extra)
    result = dict(case=name, compute_q=q, shape=[b, m, n], errors=errors,
                  ms=min(metrics['stream_ms'][1:] or metrics['stream_ms']),
                  average_sweeps=metrics['average_sweeps'], sweeps=metrics['sweeps'],
                  phase_cycles=metrics['phase_cycles'], phase_shares=phase_shares(metrics),
                  input_sha256=hashlib.sha256((inp/'A_batch.bin').read_bytes()).hexdigest())
    (case / 'validation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


def smoke(args):
    results = []
    for b in (32, 128, 320):
        data = np.random.default_rng(20261209+b).standard_normal((b, 32, 32)).astype(np.float32)
        results.append(run(args.exe, args.root, f'smoke_b{b}', data, True))
    return results


def extra_edges(args):
    results = []
    for tail in (1, 2, 3, 4, 5, 7, 8):
        b = 40 * tail
        data = np.random.default_rng(202612090+tail).standard_normal((b, 32, 32)).astype(np.float32)
        for q in (False, True):
            results.append(run(args.exe, args.root, f'tail{tail}_q{int(q)}', data, q))
    # All compatibility controls, extreme scales, zero and deficient rows on
    # the modified path, including the one-sided rectangular Q path.
    for n in (1, 8, 17, 32):
        data = np.random.default_rng(202612090+n).standard_normal((41, 32, n)).astype(np.float32)
        data[0] = 0
        data[1] *= 1e-25
        data[2] *= 1e25
        data[3, -1] = data[3, 0]
        results.append(run(args.exe, args.root, f'scale_n{n}', data, True, extra=('--no-sort',)))
    data = np.random.default_rng(202612099).standard_normal((128, 32, 32)).astype(np.float32)
    for reorder in (1, 2):
        results.append(run(args.exe, args.root, f'reorder{reorder}', data, True,
                           extra=('--resident-row-reorder', str(reorder))))
    results.append(run(args.exe, args.root, 'fixed_tol', data, True,
                       extra=('--max-sweeps', '20', '--fixed-sweeps', '--tol', '1e-6')))
    return results


def high(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gen_matrix_batch import generate_batch
    results = []
    for order in (8, 16, 24, 32):
        for exponent in (2, 4, 6, 8):
            data, *_ = generate_batch(order, order, 128, 10.0**exponent,
                                      seed=20261209+order+exponent, dtype=np.float32,
                                      verbose=False)
            for q in (False, True):
                results.append(run(args.exe, args.root, f'n{order}_k{exponent}_q{int(q)}', data, q))
    return results


def table(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gen_matrix_batch import generate_batch
    with args.csv.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    batches = {1,16,32,64,128,256,512,1024,2048,4096,16384}
    rows = [r for r in rows if int(r['m']) == int(r['n']) and
            int(r['m']) in (16,24,32) and int(r['batch']) in batches and
            float(r['cond']) in (1e2,1e8)]
    assert len(rows) == 66, len(rows)
    previous = {}
    if args.previous_report:
        previous = {r['case_id']: r for r in json.loads(args.previous_report.read_text())['results']}
    result = []
    for row in rows:
        m, b, k = int(row['m']), int(row['batch']), float(row['cond'])
        data, *_ = generate_batch(m, m, b, k, seed=int(row['seed']),
                                  dtype=np.float32, verbose=False)
        input_hash = hashlib.sha256(data.tobytes()).hexdigest()
        if previous:
            assert input_hash == previous[row['case_id']]['input_sha256'], row['case_id']
        for q, mode in ((False,'noU'), (True,'withU')):
            name = f"case{row['case_id']}_{mode}"
            case = args.root / name
            done = case / 'row.json'
            if done.exists():
                r = json.loads(done.read_text())
            else:
                r = run(args.exe, args.root, name, data, q, repeat=13)
                metrics = json.loads((case/'output/metrics.json').read_text())
                r['ms'] = min(metrics['stream_ms'][3:])
                r['median_ms'] = float(np.median(metrics['stream_ms'][3:]))
                r['max_ms'] = max(metrics['stream_ms'][3:])
                r.update(case_id=row['case_id'], order=m, batch=b, kappa=k, mode=mode,
                         seed=int(row['seed']), gpu_ms=float(row[f'time_{mode}_ms']),
                         previous_ms=float(row[f'npu_batchedgesvdj_{mode}_ms']),
                         input_sha256=hashlib.sha256((case/'input/A_batch.bin').read_bytes()).hexdigest())
                r['gpu_speedup'] = r['gpu_ms']/r['ms']
                r['previous_speedup'] = r['previous_ms']/r['ms']
                if args.baseline:
                    baseline = run(args.baseline, args.root, name+'_baseline', data, q, repeat=13)
                    bm = json.loads((args.root/(name+'_baseline')/'output/metrics.json').read_text())
                    r['baseline_ms'] = min(bm['stream_ms'][3:])
                    r['baseline_median_ms'] = float(np.median(bm['stream_ms'][3:]))
                    r['baseline_speedup'] = r['baseline_ms']/r['ms']
                    r['baseline_phase_cycles'] = baseline['phase_cycles']
                    r['baseline_phase_shares'] = baseline['phase_shares']
                    r['baseline_errors'] = baseline['errors']
                done.write_text(json.dumps(r, indent=2))
            result.append(r)
            (args.root/'results.json').write_text(json.dumps(result, indent=2))
    fields = ['case_id','order','batch','kappa','mode','seed','gpu_ms','previous_ms',
              'ms','gpu_speedup','previous_speedup','average_sweeps','sweeps',
              'input_sha256','max_fp64_error','sigma_error']
    fields.extend(['median_ms', 'max_ms', 'baseline_ms', 'baseline_median_ms', 'baseline_speedup'])
    for p in ('aic_gram','aic_apply','aiv_gram','aiv_resident','aiv_empty_queue'):
        fields.extend([p+'_median', p+'_max'])
        fields.extend(['baseline_'+p+'_median', 'baseline_'+p+'_max'])
        fields.extend([p+'_share', 'baseline_'+p+'_share'])
    with (args.root/'table.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for r in result:
            flat={key:r[key] for key in fields if key in r}
            flat.update(max_fp64_error=max(r['errors'].values()),sigma_error=r['errors']['sigma'])
            for phase in r['phase_cycles']:
                for stat in ('median','max'):
                    key=phase+'_'+stat
                    if key in fields: flat[key]=r['phase_cycles'][phase][stat]
                    baseline_key='baseline_'+key
                    if baseline_key in fields and 'baseline_phase_cycles' in r:
                        flat[baseline_key]=r['baseline_phase_cycles'][phase][stat]
                if phase+'_share' in fields:
                    flat[phase+'_share']=r['phase_shares'][phase]
                    if 'baseline_phase_shares' in r:
                        flat['baseline_'+phase+'_share']=r['baseline_phase_shares'][phase]
            writer.writerow(flat)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('smoke','edges','high','table'))
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--csv', type=Path)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--previous-report', type=Path)
    args=p.parse_args(); args.exe=args.exe.resolve(); args.root.mkdir(parents=True,exist_ok=True)
    if args.mode=='table' and not args.csv: p.error('table mode requires --csv')
    if args.baseline: args.baseline=args.baseline.resolve()
    metadata=dict(mode=args.mode, executable=str(args.exe),
                  executable_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),
                  device=0, numpy_version=np.__version__,
                  timing_rule='table: minimum of 10 samples after 3 warmups; other modes: minimum after first sample')
    if args.csv:
        metadata.update(csv=str(args.csv),csv_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest())
    if args.baseline:
        metadata.update(baseline=str(args.baseline),baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest())
    if args.previous_report:
        metadata['previous_report_sha256']=hashlib.sha256(args.previous_report.read_bytes()).hexdigest()
    meta_path=args.root/'metadata.json'
    if meta_path.exists():
        assert json.loads(meta_path.read_text())==metadata, 'Refusing to mix evidence from different binaries or inputs'
    meta_path.write_text(json.dumps(metadata,indent=2))
    functions=dict(smoke=smoke,edges=extra_edges,high=high,table=table)
    results=functions[args.mode](args)
    (args.root/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(dict(mode=args.mode, cases=len(results), all_passed=True)),flush=True)

if __name__=='__main__':
    main()
