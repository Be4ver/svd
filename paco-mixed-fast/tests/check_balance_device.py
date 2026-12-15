#!/usr/bin/env python3
"""Stress the block queues and check the exact bytes at the CLI boundary."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from benchmark_fast import sha
from benchmark_vlow_pipeline import make_matrix
from validate_mixed import preflight


# label, m, n, batch, physical AIV workers for Jacobi, precision, extra flags
CASES = [
    ('single', 65, 65, 1, 2, 'fp32', '--block 16 --qr off --compute-u'),
    ('odd', 193, 193, 1, 6, 'fp16', '--block 16 --qr off --compute-u'),
    ('idle', 65, 65, 1, 40, 'fp32', '--qr off --skip-unchanged-pairs'),
    ('one_pair', 17, 17, 1, 40, 'mixed', '--compute-u'),
    ('short', 481, 481, 1, 40, 'mixed', '--block 16 --compute-u --compute-vt off'),
    ('three_sweeps', 513, 513, 1, 40, 'mixed',
     '--mp-fp16-max-sweeps 3 --mp-skip-unchanged-pairs off --compute-u'),
    ('batch_q', 193, 193, 4, 14, 'fp32', '--block 16 --compute-u --qr on'),
    ('batch_wide', 129, 193, 5, 6, 'fp32', '--block 32 --qr on'),
    ('batch_half', 451, 451, 3, 40, 'fp16', '--block 16 --compute-u --qr off'),
    ('batch_refine', 451, 451, 3, 40, 'fp32', '--block 16 --compute-u --qr off'),
    ('nonpower', 1337, 1337, 1, 40, 'mixed', '--compute-vt off'),
    ('vt_only', 1539, 1313, 1, 40, 'mixed', '--mp-skip-unchanged-pairs off'),
    ('right_refresh', 2819, 2593, 1, 40, 'mixed', '--compute-u --refresh-after 2'),
    ('no_vectors', 2593, 2593, 1, 40, 'mixed', '--compute-vt off'),
    ('u_only', 2593, 2593, 1, 40, 'mixed', '--compute-u --compute-vt off'),
    ('u_vt', 2593, 2593, 1, 40, 'mixed', '--compute-u'),
    ('fp32_seed', 1280, 1280, 1, 40, 'fp32-iter', '--block 16 --compute-u --no-b-rot'),
    ('diagonal_tail', 2609, 2609, 1, 40, 'mixed', '--compute-u --fixed-sweeps'),
    ('serial', 129, 129, 1, 6, 'fp32', '--block 16 --qr off --no-overlap --compute-u'),
    ('split', 193, 193, 1, 6, 'fp32', '--block 16 --qr off --pipeline-jobs 3 --compute-u'),
    ('accumulated', 193, 193, 1, 6, 'fp32', '--block 16 --qr off --r-accumulate --compute-u'),
]


def prepare(label, m, n, batch, path):
    if label == 'diagonal_tail':
        a = np.diag(np.geomspace(1, 1e-6, n).astype(np.float32))
    else:
        kinds = ['gaussian', 'kappa1e4', 'dct_k100', 'kappa1e4', 'gaussian']
        matrix = [make_matrix(m, n, kinds[i] if batch > 1 else 'kappa1e4', 9123+i+n)
                  * np.float32(10.**(3*i-6 if batch>1 else 0)) for i in range(batch)]
        a = np.stack(matrix)
    a.tofile(path/'A_batch.bin')
    return sha(path/'A_batch.bin')


def run(binary, cmd, d, schedule, log, repeat):
    flags = [] if schedule is None else ['--pair-schedule', schedule]
    with tempfile.TemporaryDirectory(dir=d) as folder:
        args = [str(binary), *cmd, '--input-dir', str(d), '--output-dir', folder, *flags]
        print(args, file=log, flush=True)
        preflight(log)
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        result = json.loads((Path(folder)/'metrics.json').read_text())
        times = result['runs']
        sweeps = [(r.get('stage1_sweeps', 0), r['stage3_sweeps']) for r in times]
        fixed = '--fixed-sweeps' in args
        if (len(times) != repeat or len(set(sweeps)) != 1 or
                (not fixed and not result['converged']) or (fixed and sweeps[0][1] != int(cmd[5]))):
            raise ValueError('unstable convergence '+str(sweeps))
        files = {f.name: sha(f) for f in Path(folder).glob('*.bin')}
        if 'sigma.bin' not in files or ('Q.bin' in files) != ('--compute-u' in args):
            raise ValueError('missing or unexpected U/sigma')
        vt = '--compute-vt' not in args  # test matrix only passes the flag for off
        if ('Vt.bin' in files) != vt or ('B_rot.bin' in files) != (vt and '--no-b-rot' not in args):
            raise ValueError('Vt or B_rot presence mismatch')
        return dict(sweeps=sweeps[0], converged=result['converged'], sha256=files,
                    seed=result.get('stage1_pair_schedule'), finish=result.get('stage3_pair_schedule'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', required=True, type=Path)
    p.add_argument('--baseline', type=Path, help='unmodified executable without the scheduling flag')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--cases', nargs='+', choices=[r[0] for r in CASES])
    a = p.parse_args()
    if a.repeat < 2:
        p.error('use at least two repeats')
    a.out.mkdir(parents=True, exist_ok=False)
    before = (a.baseline or a.binary).resolve()
    after = a.binary.resolve()
    report = dict(baseline_sha256=sha(before), binary_sha256=sha(after), repeat=a.repeat, cases=[])
    for label, m, n, batch, aiv, mode, flags in CASES:
        if a.cases and label not in a.cases:
            continue
        cap = '7' if '--fixed-sweeps' in flags else '100'
        cmd = ['1', str(m), str(n), str(batch), str(aiv), cap, '--precision', mode,
               '--repeat', str(a.repeat), *flags.split()]
        with tempfile.TemporaryDirectory() as tmp, (a.out/(label+'.log')).open('w') as log:
            data = Path(tmp)
            fingerprint = prepare(label, m, n, batch, data)
            ref = run(before, cmd, data, None if a.baseline else 'static', log, a.repeat)
            fallback = any(k in cmd for k in ('--no-overlap', '--pipeline-jobs', '--r-accumulate'))
            choice = 'static' if fallback else 'balanced'
            forced = run(after, cmd, data, choice, log, a.repeat)
            auto = run(after, cmd, data, 'auto', log, a.repeat)
            if forced['finish'] != choice or (fallback and auto['finish']!='static'):
                raise ValueError('unexpected schedule for '+label)
            if fallback:
                # These options must be rejected while parsing the CLI, before any allocation.
                invalid = subprocess.run([str(after), *cmd, '--pair-schedule', 'balanced'],
                                         capture_output=True, text=True, timeout=10)
                if invalid.returncode == 0 or 'balanced scheduling requires' not in invalid.stderr:
                    raise ValueError('unsupported mode was not rejected')
            for k in ('sha256', 'sweeps', 'converged'):
                if not ref[k] == forced[k] == auto[k]:
                    raise ValueError(f'{label} {k} mismatch')
            report['cases'].append(dict(label=label, args=cmd, input_sha256=fingerprint,
                                        baseline=ref, forced=forced, auto=auto))
            print(label, 'passed', flush=True)
            (a.out/'checks.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
