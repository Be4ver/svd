#!/usr/bin/env python3
"""Compare QR pipeline latency on identical inputs, including a square R control."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np
from run_rectangular_qr import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--compute-u', action='store_true')
    parser.add_argument('--artifacts', type=Path, required=True)
    args = parser.parse_args()
    assert 3 <= args.repeat <= 100
    root = args.artifacts.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.input_dir:
        a = np.fromfile(args.input_dir / 'A_batch.bin', np.float32).reshape(1, 4096, 128)
    else:
        a = np.random.default_rng(20261125).normal(size=(1, 4096, 128)).astype(np.float32)
    a.tofile(root / 'A_batch.bin')
    square = root / 'square_r'
    square.mkdir(exist_ok=True)
    # Same spectrum as A, computed independently in FP64. This control is
    # explicitly not the bit-identical R produced by the device Householder QR.
    r = np.linalg.qr(a[0].astype(float), mode='r').astype(np.float32)[None]
    r.tofile(square / 'A_batch.bin')
    results = []

    def run(label, exe, block, cores, matrix=a, inp=root, qr='on', gram='partials'):
        out = root / label
        cmd = [str(exe.resolve()), str(args.device), str(matrix.shape[1]),
               str(matrix.shape[2]), '1', str(cores), '100', '--qr', qr,
               '--block', str(block), '--gram-' + gram, '--repeat', str(args.repeat),
               '--input-dir', str(inp), '--output-dir', str(out)]
        if args.compute_u:
            cmd.append('--compute-u')
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=300)
        out.mkdir(exist_ok=True)
        (out / 'run.log').write_text(proc.stdout + proc.stderr)
        assert proc.returncode == 0 and '[ERROR]' not in proc.stdout, proc.stdout + proc.stderr
        error = check(matrix, out, args.compute_u, qr == 'on')
        metrics = json.loads((out / 'metrics.json').read_text())
        summary = {}
        for key in ('stream_ms', 'qr_prepare_ms', 'jacobi_ms', 'recovery_ms'):
            samples = metrics[key][2:]
            if samples:
                summary[key] = dict(median=statistics.median(samples), minimum=min(samples), maximum=max(samples))
        result = dict(label=label, command=cmd, aiv=metrics['aiv'], block=block,
                      sweeps=metrics['sweeps'], errors=error, latency=summary)
        results.append(result)
        (root / 'results.json').write_text(json.dumps(results, indent=2))
        print(json.dumps({k: v for k, v in result.items() if k not in ('command', 'errors')}), flush=True)

    # Alternate old/new so slow device or thermal drift is visible in samples.
    for rep in range(2):
        if args.baseline:
            run(f'old_b16_c8_{rep}', args.baseline, 16, 8)
        run(f'new_b16_c8_{rep}', args.exe, 16, 8)
    run('new_b16_auto', args.exe, 16, 0)
    run('new_b16_c4', args.exe, 16, 4)
    run('new_b16_l0c', args.exe, 16, 8, gram='l0c')
    run('new_b32_auto', args.exe, 32, 0)
    run('square_r_b16_c8', args.exe, 16, 8, r, square, 'off')


if __name__ == '__main__':
    main()
