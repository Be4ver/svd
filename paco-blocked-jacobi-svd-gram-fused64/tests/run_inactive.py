"""Exercise identity panels, threshold boundaries and sparse active rounds."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from run_npu import log_path, validate_execution
from run_sweep import one_sweep


def cases(eps, block=64):
    for name, factor, rows, cols, batch, aiv in (
        ('zero_cross', 0., 4*block, 4*block, 1, 0),
        ('below', .5, 4*block, 4*block, 1, 0),
        ('threshold', 1., 4*block, 4*block, 1, 0),
        ('above', 2., 4*block, 4*block, 1, 0),
        ('padded_reuse', 2., 4*block-1, 4*block+17, 5, 2),
    ):
        a = np.zeros((batch, rows, cols), np.float32)
        diagonal = np.geomspace(.25, 4., rows).astype(np.float32)
        a[:, np.arange(rows), np.arange(rows)] = diagonal
        # Blocks 0 and 1 meet after the initial full-pair outer round.
        for m in range(batch):
            a[m, m, block+m] = factor * eps * diagonal[m]
        yield name, a, aiv
    for rows, cols, batch, aiv in ((4*block, 4*block+17, 1, 0),
                                   (4*block-1, 4*block+17, 5, 2),
                                   (6*block-1, 6*block+17, 3, 6)):
        a = np.zeros((batch, rows, cols), np.float32)
        diagonal = np.geomspace(.25, 4., rows).astype(np.float32)
        a[:, np.arange(rows), np.arange(rows)] = diagonal
        # Disjoint pairs become active in separated local rounds. Most rounds
        # are identities, so omitting their permutations loses later pivots.
        # Include a below-threshold pair alongside the three active pairs.
        for m in range(batch):
            for p, q, factor in ((0, 1, .015), (3, 13, -.007),
                                 (17, 28, 2*eps), (47, 57, .25*eps)):
                p, q = p*block//64, q*block//64
                a[m, p+m, block+(q+m) % block] = factor * diagonal[p+m]
        yield f'sparse_rounds_r{rows}_b{batch}_aiv{aiv}', a, aiv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path, default=Path('build-core-local/jacobi_svd_main'))
    p.add_argument('--baseline', type=Path,
                   default=Path('artifacts/scalar-pipeline-start/jacobi_svd_baseline'))
    p.add_argument('--artifacts', type=Path, default=Path('artifacts/scalar-pipeline/inactive'))
    p.add_argument('--block', type=int, choices=(16, 32, 64), default=64)
    p.add_argument('--no-overlap', action='store_true',
                   help='exercise the global phase path that requires a materialized identity R')
    args = p.parse_args()
    eps = float(np.finfo(np.float32).eps)
    results = []
    for name, a, aiv in cases(eps, args.block):
        batch, rows, cols = a.shape
        root = args.artifacts / name
        inp = root / 'input'
        inp.mkdir(parents=True, exist_ok=True)
        a.tofile(inp/'A_batch.bin')
        hashes, metrics = {}, {}
        for mode, exe in (('baseline', args.baseline), ('candidate', args.exe)):
            out = root / mode
            cmd = [str(exe.resolve()), '0', str(rows), str(cols), str(batch), str(aiv), '1',
                   '--block', str(args.block), '--fixed-sweeps', '--repeat', '3',
                   '--input-dir', str(inp.resolve()), '--output-dir', str(out.resolve())]
            if args.no_overlap:
                cmd.append('--no-overlap')
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            log_path(root, mode+'.log').write_text(run.stdout+run.stderr)
            assert run.returncode == 0, run.stdout+run.stderr
            metrics[mode] = validate_execution(out)
            assert metrics[mode]['sweeps'] == 1 and len(metrics[mode]['stream_ms']) == 3
            hashes[mode] = {f: hashlib.sha256((out/f).read_bytes()).hexdigest()
                            for f in ('B_rot.bin', 'sigma.bin', 'Vt.bin')}
        expected = one_sweep(a, args.block, eps)
        actual = np.fromfile(root/'candidate/B_rot.bin', np.float32).reshape(a.shape)
        error = float(np.linalg.norm(actual-expected) / np.linalg.norm(expected))
        assert error < 2e-5, (name, error)
        assert hashes['baseline'] == hashes['candidate'], (name, 'baseline mismatch')
        assert metrics['baseline']['converged'] == metrics['candidate']['converged']
        record = {'case': name, 'block': args.block, 'pass': True, 'relative_B_error': error,
                  'bitwise_equal': True, 'execution': metrics, 'hashes': hashes}
        results.append(record)
        (args.artifacts/'results.json').write_text(json.dumps(results, indent=2))
        print(name, 'PASS', error, flush=True)
    print(f'{len(results)}/{len(results)} passed', flush=True)


if __name__ == '__main__':
    main()
