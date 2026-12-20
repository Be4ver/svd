#!/usr/bin/env python3
"""Exercise mixed and standalone Jacobi layouts and completion paths on logical NPU 1."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import scipy.linalg as la
from benchmark_vlow_pipeline import make_matrix
from validate_mixed import preflight, verify

# name, m, n, precision, AIV count, block, input, extra flags.
CASES = [
    ('single_pair', 15, 15, 'fp32', 2, 16, 'gaussian', '--qr off'),
    ('single_core_half', 129, 129, 'fp16', 2, 16, 'gaussian', '--qr off'),
    ('five_jobs', 129, 129, 'fp32', 6, 16, 'gaussian', '--qr off'),
    ('idle_lanes', 65, 65, 'fp16', 40, 32, 'gaussian', '--qr off'),
    ('ring_large', 257, 257, 'fp32', 14, 64, 'gaussian', '--qr off'),
    ('ring_half', 257, 257, 'fp16', 40, 64, 'gaussian', '--qr off'),
    ('local_sweeps', 193, 193, 'fp32', 40, 32, 'kappa1e4', '--qr on --diag-local-sweeps 3'),
    ('half_local', 193, 193, 'fp16', 6, 16, 'kappa1e4', '--qr on --diag-local-sweeps 2'),
    ('ring_skip', 129, 129, 'fp32', 40, 16, 'gaussian', '--qr off --skip-unchanged-pairs'),
    ('tall_half', 273, 111, 'fp16', 40, 32, 'kappa1e4', '--qr on'),
    ('wide_half', 63, 129, 'fp16', 40, 16, 'gaussian', '--qr on'),
    ('tall_fp32', 273, 111, 'fp32', 40, 32, 'kappa1e4', '--qr on'),
    ('tall_mixed', 129, 63, 'mixed', 40, 0, 'kappa1e6', ''),
    ('tall_larger', 1024, 768, 'mixed', 40, 0, 'kappa1e8', ''),
    ('tiny_mixed', 7, 3, 'mixed', 40, 0, 'gaussian', ''),
    ('mixed_one', 1, 1, 'mixed', 40, 0, 'gaussian', ''),
    ('mixed_eight_qr', 193, 129, 'mixed', 40, 0, 'kappa1e4', '--projection-steps 8 --mp-skip-unchanged-pairs off'),
    ('zero', 135, 63, 'mixed', 40, 0, 'zero', ''),
    ('zero_no_u', 135, 63, 'mixed', 40, 0, 'zero', ''),
    ('iter_no_u', 257, 193, 'fp32-iter', 40, 0, 'kappa1e6', ''),
    ('square_no_u', 257, 257, 'mixed', 40, 0, 'kappa1e8', ''),
    ('thin_no_u', 129, 63, 'mixed', 40, 0, 'kappa1e6', ''),
    ('half_no_u', 257, 257, 'fp16', 40, 32, 'kappa1e4', '--qr on'),
    ('extreme_small', 65, 65, 'mixed', 40, 0, 'tiny', ''),
    ('extreme_large', 65, 65, 'mixed', 40, 0, 'large', ''),
    ('diagonal_half', 129, 129, 'fp16', 40, 16, 'diag', '--qr off'),
    ('iterative_fp32', 257, 193, 'fp32-iter', 40, 0, 'kappa1e8', '--projection-steps 2'),
    ('fp32_no_seed', 257, 193, 'fp32-iter', 40, 0, 'kappa1e8', '--omit-seed'),
    ('wide_fp32', 63, 129, 'fp32', 40, 16, 'gaussian', '--qr on'),
    ('pure_half_plain', 65, 65, 'fp16', 40, 16, 'gaussian', '--fp16-plain --fp16-tol 0.005 --qr off'),
    ('seeded_block', 257, 193, 'mixed', 40, 64, 'kappa1e6', '--projection-steps 2'),
    ('fast_no_refresh', 257, 193, 'mixed', 40, 0, 'kappa1e8', '--no-refresh'),
    ('refresh_after_2', 193, 129, 'mixed', 40, 0, 'kappa1e8', '--projection-steps 3 --refresh-after 2'),
    ('cap_mixed', 129, 129, 'mixed', 40, 0, 'kappa1e4', ''),
    ('cap_pure', 129, 129, 'fp32', 2, 16, 'gaussian', '--qr off'),
    ('fixed', 129, 129, 'fp16', 6, 16, 'gaussian', '--qr off --fixed-sweeps'),
]


def check(case, binary, out, repeat, keep, digits=7):
    name, m, n, mode, lanes, block, kind, options = case
    k = min(m,n)
    compute_u = not name.endswith('no_u')
    cap = name.startswith('cap')
    fixed = '--fixed-sweeps' in options
    sweeps = 1 if cap or fixed else 100
    directory = out / name
    directory.mkdir(exist_ok=True, parents=True)
    if kind == 'zero':
        a = np.zeros((m,n),np.float32)
    elif kind == 'diag':
        a = np.diag(np.geomspace(1,1e-8,n).astype(np.float32))
    elif kind in ('tiny','large'):
        a = make_matrix(m,n,'kappa1e4',3654)*np.float32(1e-25 if kind=='tiny' else 1e25)
    else:
        a = make_matrix(m,n,kind,5017+m+n)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        files = Path(temp)
        a.tofile(files/'A_batch.bin')
        cmd = [str(binary),'1',str(m),str(n),'1',str(lanes),str(sweeps),
               '--repeat',str(repeat),'--input-dir',temp,'--output-dir',temp,
               '--precision',mode]+options.split()
        if block:
            cmd += ['--block', str(block)]
        if compute_u:
            cmd += ['--compute-u']
        with (directory/'run.log').open('w') as log:
            print(cmd,file=log,flush=True)
            preflight(log)
            process = subprocess.run(cmd, stdout=log,stderr=subprocess.STDOUT,timeout=240)
        if process.returncode != (2 if cap else 0):
            raise RuntimeError('unexpected status '+str(process.returncode))
        j = json.loads((files/'metrics.json').read_text())
        (directory/'metrics.json').write_text(json.dumps(j,indent=2))
        assert j['precision']==mode and j['compute_u']==compute_u
        if kind!='zero':
            count = 1 if cap and mode=='mixed' else repeat
            assert len(j['stream_ms'])==len(j['runs'])==count
            assert all(r['stage3_sweeps']<=sweeps for r in j['runs'])
            assert all(r['stage3_converged']==(not cap and not fixed) for r in j['runs'])
        assert j['converged']==(not cap and not fixed)
        s = np.fromfile(files/'sigma.bin', np.float32)
        assert s.shape==(k,) and (s>=0).all() and (np.diff(s)<=0).all()
        assert (files/'Q.bin').is_file()==compute_u
        rows = n if mode in ('mixed','fp32-iter') and not compute_u else m
        b = np.fromfile(files/'B_rot.bin', np.float32).reshape(rows,n)
        assert np.isfinite(b).all()
        if mode in ('mixed','fp32-iter'):
            assert j['q_layout']=='thin_u' and j['b_rows']==rows
            assert np.array_equal(np.fromfile(files/'Q_order.bin',np.int32), np.arange(k))
            if kind!='zero':
                precision = 'none' if '--omit-seed' in options else ('fp16' if mode=='mixed' else 'fp32')
                assert j['seed_precision']==precision
                refresh = mode=='mixed' and '--no-refresh' not in options
                assert j['accurate_tail']==refresh
                assert j['refresh_digits']==(digits if refresh else 0)
                assert j['refresh_after']==(2 if '--refresh-after 2' in options else int(refresh))
                assert all((r['refresh_ms']>0)==refresh for r in j['runs'])
                assert all(r['stage1_sweeps']==int(precision!='none') for r in j['runs'])
                if block: assert j['stage1_block']==j['stage3_block']==block
        ref = la.svdvals(a.astype(np.float64))
        errors = verify(a,files,ref,limit=None)
        if not cap and not fixed:
            limit = 0.04 if mode=='fp16' else 1e-5
            for metric in ('rel_s','recon','orth_u','orth_v','qa_b_rot'):
                if metric in errors and not errors[metric]<limit:
                    raise AssertionError(f'{metric}={errors[metric]} exceeds {limit}')
        if (mode=='mixed' and kind!='zero' and not cap and not fixed
                and '--no-refresh' not in options):
            assert errors['max_relative_s'] < 1e-5, errors
            assert j['refresh_side']==('right' if m>n else 'left')
        if kind=='zero':
            assert not np.any(b) and not np.any(s)
            assert np.array_equal(np.fromfile(files/'Vt.bin',np.float32).reshape(n,n),np.eye(n))
            if compute_u:
                assert np.array_equal(np.fromfile(files/'Q.bin',np.float32).reshape(m,n),np.eye(m,n))
        if keep:
            for f in files.glob('*.bin'):
                f.rename(directory/f.name)
        return dict(case=name,mode=mode,m=m,n=n,aiv=lanes,block=block,flags=options,
                    compute_u=compute_u,returncode=process.returncode,converged=j['converged'],
                    sweeps=[r['stage3_sweeps'] for r in j['runs']],errors=errors,status='passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repeat',type=int,default=3)
    p.add_argument('--cases',nargs='+',choices=[c[0] for c in CASES])
    p.add_argument('--projection-digits',type=int,choices=[6,7,10],default=7)
    p.add_argument('--keep-factors',action='store_true')
    args = p.parse_args()
    if not __debug__:
        p.error('run validation with assertions enabled')
    args.out.mkdir(exist_ok=True,parents=True)
    runs = []
    manifest = dict(binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                    repeat=args.repeat,projection_digits=args.projection_digits,runs=runs)
    for c in CASES:
        if args.cases and c[0] not in args.cases:
            continue
        try:
            row = check(c,args.binary.resolve(),args.out,args.repeat,args.keep_factors,args.projection_digits)
        except (AssertionError,ValueError,RuntimeError,FileNotFoundError) as exc:
            row = dict(case=c[0],status='failed',error=repr(exc))
        runs.append(row)
        print(c[0],row['status'],row.get('error',''),flush=True)
        (args.out/'device_checks.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    return int(any(row['status']!='passed' for row in runs))


if __name__=='__main__':
    raise SystemExit(main())
