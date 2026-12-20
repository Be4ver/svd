#!/usr/bin/env python3
"""Exercise guarded QR, including misleading pivots, on physical 7 / logical 1."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from balance_guard import matched_group
from benchmark_aspect import OUTPUTS
from benchmark_balance import sha
from benchmark_balance_full import Resident
from benchmark_micro_batch import require, solve


def fixtures(n, batch=241):
    """One 4-member wave per AIV followed by 2 or 3 members.

    The upper bidiagonal has well-scaled pivots but a very small singular
    value. It must trigger a second solve. Putting it in a single member
    also checks that the other members never publish an unverified trial.
    """
    require(n in (24, 32) and batch == 241, 'unexpected stress geometry')
    diagonal = np.diag(np.linspace(1, .25, n, dtype='f4'))
    hidden = np.eye(n, dtype='f4') * np.float32(.5)
    hidden += np.diag(np.full(n-1, .6875, dtype='f4'), 1)
    small = np.diag(np.geomspace(1, 1e-7, n, dtype='f4'))
    out = np.empty((batch, n, n), dtype='f4')
    for i in range(batch):
        lane, slot = i % 40, i // 40
        if lane % 4 == 2:
            a = small
        elif lane % 4 == 1 or (lane % 4 == 3 and slot == 2):
            a = hidden
        else:
            a = diagonal
        out[i] = np.ldexp(a, (-70, -15, 0, 34, 60)[(slot + lane) % 5])
    out[0].fill(0)
    return out


def validate_runs(meta):
    require(meta['adaptive_projection'] and meta['grouped_matrices'] == 241,
            'use the AspectBatch build')
    require(meta['refresh_backend'] == 'guarded_two_product_two_sum', 'wrong backend')
    for row in meta['runs']:
        # Lanes 0,4,... accept 61 direct matrices. Lanes 3,7,... retry
        # their first group of four and accept the final pair. All 60
        # in lanes 1,5,... retry. Lanes 2,6,... are compensated upfront.
        require(row['qr_direct_matrices'] == 81, 'incorrect direct count')
        require(row['qr_retried_matrices'] == 100, 'missing guarded retry')
        require(100 <= row['discarded_sweeps'] <= 10000, 'invalid discarded work')
    return tuple((r['stage3_total_sweeps'], r['discarded_sweeps']) for r in meta['runs'])


def probe(worker, log, n):
    x = fixtures(n)
    options = SimpleNamespace(warmups=1, hot=2, sort_rows=False)
    with tempfile.TemporaryDirectory(prefix='guarded-qr-') as path:
        data = Path(path)
        x.tofile(data/'A_batch.bin')
        digest = sha(data/'A_batch.bin')

        def check():
            modes = {k: solve(worker, log, 'guard'+str(n), data, x, k, options)
                     for k in OUTPUTS}
            counts = {validate_runs(v['metrics']) for v in modes.values()}
            require(len(counts) == 1 and len(set(next(iter(counts)))) == 1,
                    'iteration depends on output selection or run')
            for name in ('sigma.bin', 'Q.bin', 'Vt.bin'):
                shared = {v['output_sha256'][name] for v in modes.values()
                          if name in v['output_sha256']}
                require(len(shared) == 1, 'non-reproducible '+name)
            err = modes['withU']['accuracy']
            require(err['zero_inputs'] == 1 and err['s_max'] < 1e-3 and
                    err['u_max'] < 1e-3 and err['vt_joint_max'] < 1e-3,
                    'failed guarded factor check '+str(err))
            return modes

        results = matched_group(check, log, worker.close)
        require(sha(data/'A_batch.bin') == digest, 'input modified')
        return dict(worker=worker.digest, source=sha(Path(__file__)), input_sha256=digest,
                    n=n, batch=len(x), modes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(exist_ok=True, parents=True)
    worker = Resident(args.worker)
    with (args.out/'checks.log').open('a') as log:
        try:
            for n in (24, 32):
                record = probe(worker, log, n)
                (args.out/f'guard{n}.json').write_text(
                    json.dumps(record, sort_keys=True, allow_nan=False)+'\n')
                print(n, 'verified', record['modes']['withU']['accuracy']['s_max'], flush=True)
        finally:
            worker.close()


if __name__ == '__main__':
    main()
