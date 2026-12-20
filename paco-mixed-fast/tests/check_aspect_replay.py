#!/usr/bin/env python3
"""Check mixed SVD results across fresh ACL processes and optional msprof replays."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from balance_guard import run_cli
from benchmark_aspect import inspect, parse_variant, reference, verify_variant
from benchmark_balance import cases_from_csv, make_input, sha
from validate_mixed import preflight


def run(a):
    (case, row), = cases_from_csv(a.csv, [a.case_id])
    m, n = int(row['m']), int(row['n'])
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='replay-input-') as folder:
        data = Path(folder)
        make_input(case, data, a.generator, None)
        ref = reference(data, m, n)
        info = dict(case=case, sha256=sha(data/'A_batch.bin'), source=row,
                    generator=sha(a.generator), binary=sha(a.binary), samples=[])
        hashes, sweeps = set(), set()
        for i in range(a.count + len(a.profile)):
            kernel = a.profile[i-a.count] if i >= a.count else None
            label, flags = a.variant
            args = [str(a.binary.resolve()), '1', str(m), str(n), '1', '40', '100',
                    '--precision', 'mixed', '--input-dir', folder, '--no-b-rot',
                    '--compute-vt', 'on', '--compute-u'] + flags
            log = a.out / f'{i}.log'
            with tempfile.TemporaryDirectory(prefix='replay-outputs-') as tmp, log.open('w') as f:
                dest = Path(tmp)
                cmd = args + ['--output-dir', tmp]
                preflight(f)
                if kernel:
                    op = a.out.resolve()/f'op-{i}'
                    cmd = ['msprof','op','--replay-mode='+a.replay_mode,'--aic-metrics=PipeUtilization',
                           '--warm-up=0','--launch-count=1','--kernel-name='+kernel,'--output='+str(op)] + cmd
                    subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT,timeout=600)
                    if not list(op.rglob('OpBasicInfo*.csv')):
                        raise ValueError(f'no data for {kernel}')
                else:
                    run_cli(cmd+['--repeat',str(a.repeat)],f)
                f.flush()
                high = list(map(int,re.findall(r'run=\d+ .*?high=(\d+)', log.read_text())))
                # The profile or cold process has one solve, with no timing claim.
                one = kernel or a.repeat == 1
                result, _ = inspect(data,dest,m,n,'withU',a.case_id,1 if one else a.repeat,ref)
                verify_variant(result['metrics'],flags)
                stamp = result['output_sha256']
                hashes.add(tuple(sorted(stamp.items())))
                sweeps.update(high)
                rec = dict(index=i,label=label,flags=flags,profile=kernel,high=high,**result)
                if kernel:
                    rec['replay_mode'] = a.replay_mode
                info['samples'].append(rec)
                (a.out/'replays.json').write_text(json.dumps(info,allow_nan=False,indent=2))
                err = result['accuracy']
                print(i,kernel,high,stamp['sigma.bin'][:12],stamp['Q.bin'][:12],
                      'smax=%.3g umax=%.3g'%(err['s_max'],err['u_max']),flush=True)
        if len(hashes)!=1 or len(sweeps)!=1:
            raise ValueError(f'{len(hashes)} unique outputs and sweeps {sweeps}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ('binary', 'csv', 'generator', 'out'):
        p.add_argument('--'+option, type=Path, required=True)
    p.add_argument('--case-id', type=int, required=True)
    p.add_argument('--count', type=int, default=5)
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--variant', type=parse_variant, default='aspect=--preset aspect')
    p.add_argument('--profile', action='append', default=[])
    p.add_argument('--replay-mode', choices=('application','kernel'), default='application')
    a = p.parse_args()
    if min(a.count,a.repeat) < 1:
        p.error('at least one ordinary solve is required')
    os.umask(0o077)
    run(a)


if __name__ == '__main__':
    main()
