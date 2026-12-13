#!/usr/bin/env python3
"""Run a matched, resumable single-device experiment. Accuracy reads actual FP32 inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np
import scipy.linalg as la
from validate_mixed import preflight, verify
from benchmark_vlow_pipeline import save_input

TOL = '2.98023223876953125e-7'
FLAGS = {
    'original': ('base', '--precision fp32 --qr auto --preserve-small-vt'),
    'original16': ('base', '--precision fp16 --qr auto --fp16-tol 0.001'),
    'qns_single': ('qns', '--precision mixed-toms25 --mp-qr-mode single --mp-ns-iters 3'),
    'qns': ('qns', '--precision mixed-toms25 --mp-qr-mode dual --mp-ns-iters 3'),
    'vlow': ('base', '--precision mixed-toms25 --mp-qr1-precision fp32'),
    'vlow16': ('base', '--precision mixed-toms25 --mp-qr1-precision fp16'),
    'fp32': ('binary', '--precision fp32 --qr auto --preserve-small-vt'),
    'fp16': ('binary', '--precision fp16 --qr auto --fp16-tol 0.001'),
    'fp32_iter': ('binary', '--precision fp32-iter'),
    'seedless': ('binary', '--precision fp32-iter --omit-seed'),
    'mixed': ('binary', '--precision mixed'),
    'mixed_fast': ('binary', '--precision mixed --no-refresh'),
    'original_fixed': ('base', '--precision fp32 --fixed-sweeps --preserve-small-vt'),
    'fp32_fixed': ('binary', '--precision fp32 --fixed-sweeps --preserve-small-vt'),
    'original16_fixed': ('base', '--precision fp16 --fixed-sweeps'),
    'plain16_fixed': ('binary', '--precision fp16 --fp16-plain --fixed-sweeps'),
    'fp16_fixed': ('binary', '--precision fp16 --fixed-sweeps'),
}
GATES = ('rel_s', 'recon', 'orth_u', 'orth_v')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(args, case):
    spectrum, size = case.rsplit('_', 1)
    n = int(size)
    if n<=0 or spectrum not in ('gaussian','clustered','dct_k100','kappa1e4','kappa1e6','kappa1e8','haar1e4','haar1e6','haar1e8'):
        raise ValueError('invalid case '+case)
    d = args.input_root / case / 'input'
    if not (d/'A_batch.bin').is_file() or not (d/'sigma_ref.npy').is_file():
        d = args.generated / case / 'input'
        d.mkdir(parents=True, exist_ok=True)
        if spectrum.startswith('haar'):
            if not (d/'A_batch.bin').is_file() or not (d/'sigma_ref.npy').is_file():
                rng = np.random.default_rng(51213+n)
                left = la.qr(rng.standard_normal((n, n)), mode='economic')[0]
                right = la.qr(rng.standard_normal((n, n)), mode='economic')[0]
                a = ((left*np.geomspace(1, 1/float(spectrum[4:]), n))@right.T).astype(np.float32)
                a.tofile(d/'A_batch.bin')
                np.save(d/'sigma_ref.npy', la.svdvals(a.astype(np.float64)))
        else:
            save_input(d, n, n, spectrum, 0x51A7+n)
    if (d/'A_batch.bin').stat().st_size != n*n*4:
        raise ValueError('wrong input size for '+case)
    ref = np.load(d/'sigma_ref.npy')
    if ref.shape != (n,) or ref.dtype != np.float64 or not np.all(np.isfinite(ref)) or ref[-1] <= 0:
        raise ValueError('expected a full-rank FP64 reference for '+case)
    return d, dict(case=case, n=n, kappa=float(ref[0]/ref[-1]),
                   input_sha256=sha(d/'A_batch.bin'), ref_sha256=sha(d/'sigma_ref.npy'))


def finish(args, mode, directory, d, row):
    j = json.loads((directory/'metrics.json').read_text())
    runs = j.get('runs', [])
    last = runs[-1] if runs else {}
    times = j['stream_ms']
    warm = times[1:]
    fixed = mode.endswith('_fixed')
    if not np.all(np.isfinite(times)) or min(times) <= 0:
        raise ValueError('invalid device times')
    ok = (j.get('converged') is True and len(times) == args.repeat and
          all(r['stage3_converged'] for r in runs) and row['returncode'] == 0)
    row.update(sweeps=last.get('stage3_sweeps', j.get('sweeps')),
               low_sweeps=last.get('stage1_sweeps', 0), converged=ok,
               stream_ms=times, warm_ms=statistics.mean(warm) if warm else None,
               median_ms=statistics.median(warm) if warm else None)
    n = row['n']
    a = np.fromfile(d/'A_batch.bin', np.float32).reshape(n,n)
    ref = np.load(d/'sigma_ref.npy')
    sv = np.fromfile(directory/'sigma.bin', np.float32).astype(np.float64)
    if not np.all(np.isfinite(sv)) or sv.shape != (n,) or (sv < 0).any() or np.any(np.diff(sv) > 0):
        raise ValueError('invalid singular values for '+str(directory))
    values = verify(a, directory, ref, limit=None)
    values['sigma_min'] = float(sv[-1])
    values['sigma_min_ref'] = float(ref[-1])
    values['sigma_min_relative'] = float(abs(sv[-1]-ref[-1])/ref[-1])
    row.update(values)
    # Keep tail quality visible even for modes that meet all normwise gates.
    row['tail_1pct_max_relative'] = float(np.max(np.abs(sv-ref)[-max(1,n//100):]/
                                                ref[-max(1,n//100):]))
    if mode=='mixed' and not j.get('accurate_tail'):
        raise ValueError('expected refreshed mixed decomposition')
    if mode=='mixed_fast' and j.get('accurate_tail'):
        raise ValueError('refresh unexpectedly enabled')
    if mode in ('fp32_iter','seedless','mixed','mixed_fast'):
        row['refresh_ms'] = statistics.mean(r['refresh_ms'] for r in runs[1:]) if len(runs)>1 else None
    if fixed:
        row['status'] = 'fixed' if len(times)==args.repeat and not row['returncode'] else 'failed'
    elif not ok:
        row['status'] = 'not_converged'
    elif mode in ('fp16','original16'):
        row['status'] = 'fp16_converged'
    elif mode=='mixed' and values['max_relative_s']>=1e-5:
        row['status'] = 'tail_accuracy_failed'
    elif not all(values[key]<1e-5 for key in GATES) or values['qa_b_rot']>=1e-5:
        row['status'] = 'accuracy_failed'
    else:
        row['status'] = 'passed'
    if not args.keep_factors:
        for filename in ('Q.bin','Vt.bin','sigma.bin','B_rot.bin','Q_order.bin'):
            (directory/filename).unlink(missing_ok=True)
    (directory/'record.json').write_text(json.dumps(row, indent=2, allow_nan=False))
    print(row['case'], mode, row['status'], row['sweeps'],
          round(row['warm_ms'] or 0,3), '%.3g'%max(values[k] for k in GATES), flush=True)


def recognized_exit(mode, code, directory):
    if code in (0, 2):
        return True
    # Historical mixed drivers save the last factors and return 1 at the
    # sweep cap. Keep these measurements, excluding them from speedups.
    if code != 1 or mode not in ('vlow', 'vlow16', 'qns', 'qns_single'):
        return False
    log = (directory/'run.log').read_text()
    expected = 'FP32 ' + ('V_low ' if mode.startswith('vlow') else '') + 'refinement did not converge'
    j = json.loads((directory/'metrics.json').read_text())
    return (expected in log and j.get('converged') is False and bool(j.get('runs'))
            and j['runs'][-1].get('stage3_converged') is False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    if not __debug__:
        p.error('run validation with assertions enabled')
    for key in ('binary','base','qns'):
        p.add_argument('--'+key, type=Path)
    p.add_argument('--input-root', type=Path, required=True)
    p.add_argument('--generated', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cases', nargs='+', required=True)
    p.add_argument('--modes', nargs='+', choices=list(FLAGS), default=['fp32','fp16','mixed'])
    p.add_argument('--repeat', type=int, default=4)
    p.add_argument('--sweeps', type=int, default=100)
    p.add_argument('--tol', default=TOL, help='common FP32 pivot tolerance')
    p.add_argument('--keep-factors', action='store_true')
    args = p.parse_args()
    if not 1e-8<=float(args.tol)<=1e-2:
        p.error('tol must be between 1e-8 and 1e-2')
    if not 2<=args.repeat<=100 or not 1<=args.sweeps<=200:
        p.error('repeat must be 2..100, sweeps 1..200')
    if any(not getattr(args, FLAGS[m][0]) for m in args.modes):
        p.error('provide a binary for every selected mode')
    pending = []
    # Only CPU verification can overlap the next solver. The NPU queue is serial.
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        for case in args.cases:
            d, info = prepare(args, case)
            n = str(info['n'])
            for mode in args.modes:
                which, flags = FLAGS[mode]
                binary = getattr(args, which).resolve()
                directory = args.out / case / mode
                directory.mkdir(parents=True, exist_ok=True)
                fixed = mode.endswith('_fixed')
                cap = 8 if fixed else args.sweeps
                cmd = [str(binary),'1',n,n,'1','40',str(cap),'--compute-u',
                       '--repeat',str(args.repeat),'--input-dir',str(d),
                       '--output-dir',str(directory)] + flags.split()
                if '--precision fp16' not in flags:
                    cmd += ['--tol',args.tol]
                identity = dict(info, mode=mode, binary_sha256=sha(binary), cmd=cmd,
                                driver_sha256=sha(Path(__file__)),
                                validator_sha256=sha(Path(__file__).with_name('validate_mixed.py')))
                record = directory/'record.json'
                if record.exists():
                    old = json.loads(record.read_text())
                    if not all(old.get(k)==v for k,v in identity.items()):
                        raise RuntimeError('use a fresh output directory: '+str(directory))
                    continue
                if any(directory.glob('*.bin')) or (directory/'metrics.json').exists():
                    raise RuntimeError('unexpected output exists: '+str(directory))
                if len(pending) >= 3:
                    pending.pop(0).result()
                with (directory/'run.log').open('w') as log:
                    print(cmd, file=log)
                    preflight(log)
                    print('running',case,mode,flush=True)
                    proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=900)
                if not (directory/'metrics.json').is_file() or not recognized_exit(mode, proc.returncode, directory):
                    raise RuntimeError('see '+str(directory/'run.log'))
                pending.append(pool.submit(finish,args,mode,directory,d,
                                           dict(identity,returncode=proc.returncode)))
        for future in pending:
            future.result()
    records = [json.loads(f.read_text()) for f in sorted(args.out.glob('*/*/record.json'))]
    (args.out/'results.json').write_text(json.dumps(records,indent=2,allow_nan=False))
    with (args.out/'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f,fieldnames=['case','n','kappa','mode','status','low_sweeps',
            'sweeps','warm_ms','median_ms','refresh_ms',*GATES,'qa_b_rot','max_relative_s','sigma_min_relative'],
            extrasaction='ignore')
        w.writeheader()
        w.writerows(records)
    return int(any(r['mode'] in ('fp32','mixed','fp16','fp32_iter','seedless','mixed_fast') and
                   r['status'] not in ('passed','fp16_converged') for r in records))


if __name__ == '__main__':
    raise SystemExit(main())
