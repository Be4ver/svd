#!/usr/bin/env python3
"""Check native device QR against independent FP64 residuals, including tails."""
import argparse
from pathlib import Path
import subprocess
import json
import numpy as np
import scipy.linalg as la
from validate_mixed import preflight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, default=Path('build-vlow/native_qr_probe'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--precision', choices=('fp16','fp32'), default='fp32')
    args = parser.parse_args()
    records = []
    for m, n in ((64, 64), (129, 63), (129, 129), (1024, 768)):
        directory = args.output / f'{m}x{n}'
        directory.mkdir(parents=True, exist_ok=True)
        a = np.random.default_rng(m+n).standard_normal((m, n), dtype=np.float32)
        a.tofile(directory / 'A_batch.bin')
        cmd = [str(args.binary.resolve()), '1', str(m), str(n), '1', '40', '100',
               '--precision',args.precision,
               '--input-dir', str(directory.resolve()), '--output-dir', str(directory.resolve())]
        with (directory / 'run.log').open('w') as log:
            preflight(log)
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        if args.precision == 'fp16':
            r = np.fromfile(directory / 'R.bin',np.float16).reshape(n,n).astype(np.float64)
            ah = a.astype(np.float16).astype(np.float64)
            reference = la.qr(ah,mode='economic')[1]
            # QR is unique up to row signs. Compare complete R, not just sigma.
            signs = np.where(np.diag(r)*np.diag(reference)<0,-1.0,1.0)
            residual = float(np.linalg.norm(r*signs[:,None]-reference)/np.linalg.norm(reference))
            gram = float(np.linalg.norm(r.T@r-ah.T@ah)/np.linalg.norm(ah.T@ah))
            record = dict(rows=m,cols=n,relative_r=residual,gram_residual=gram)
            records.append(record)
            (args.output / 'results.json').write_text(json.dumps(records,indent=2))
            print(record,flush=True)
            assert residual < 0.01 and gram < 0.01 and np.all(np.tril(r,-1)==0),record
            continue
        q = np.fromfile(directory / 'Q.bin', np.float32).reshape(m,n).astype(np.float64)
        r = np.fromfile(directory / 'R.bin', np.float32).reshape(n,n).astype(np.float64)
        residual = float(np.linalg.norm(a-q@r) / np.linalg.norm(a))
        orth = float(np.linalg.norm(q.T@q-np.eye(n)) / np.sqrt(n))
        below = float(np.linalg.norm(np.tril(r,-1)))
        record = dict(rows=m, cols=n, residual=residual, orth=orth, below=below)
        records.append(record)
        (args.output / 'results.json').write_text(json.dumps(records, indent=2))
        print(record, flush=True)
        assert residual < 1e-5 and orth < 1e-5 and below == 0, record


if __name__ == '__main__':
    main()
