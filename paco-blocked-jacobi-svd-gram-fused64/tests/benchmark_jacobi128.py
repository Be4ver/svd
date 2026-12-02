#!/usr/bin/env python3
"""Compare batch-one 128x128 Jacobi input, core count, and QR controls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from run_rectangular_qr import check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--tall-input', type=Path, required=True)
    p.add_argument('--device-r', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--repeat', type=int, default=40)
    p.add_argument('--rounds', type=int, default=4)
    args = p.parse_args()
    assert 6 <= args.repeat <= 100
    root = args.artifacts.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261126)
    matrices = {
        'gaussian128': rng.normal(size=(1, 128, 128)).astype(np.float32),
        'device_r': np.fromfile(args.device_r, np.float32).reshape(1, 128, 128),
        'tall4096': np.fromfile(args.tall_input, np.float32).reshape(1, 4096, 128),
    }
    inputs = {}
    for name, a in matrices.items():
        inputs[name] = root / name
        inputs[name].mkdir(exist_ok=True)
        a.tofile(inputs[name] / 'A_batch.bin')
    variants = [
        ('random_auto', 'gaussian128', 0, 'off', 'partials'),
        ('random_c8', 'gaussian128', 8, 'off', 'partials'),
        ('random_c8_l0c', 'gaussian128', 8, 'off', 'l0c'),
        ('r_auto', 'device_r', 0, 'off', 'partials'),
        ('r_c8', 'device_r', 8, 'off', 'partials'),
        ('tall_qr_auto', 'tall4096', 0, 'on', 'partials'),
        ('random_qr_auto', 'gaussian128', 0, 'on', 'partials'),
    ]
    runs = []
    refs = {}
    for rd in range(args.rounds):
        # Reverse each alternating sweep of configurations to balance drift.
        order = variants if rd % 2 == 0 else list(reversed(variants))
        for label, name, cores, qr, gram in order:
            a = matrices[name]
            out = root / f'r{rd}_{label}'
            cmd = [str(args.exe.resolve()), str(args.device), str(a.shape[1]), str(a.shape[2]),
                   '1', str(cores), '100', '--qr', qr, '--block', '16', '--gram-' + gram,
                   '--repeat', str(args.repeat), '--input-dir', str(inputs[name]), '--output-dir', str(out)]
            run = subprocess.run(cmd, text=True, capture_output=True, timeout=300)
            out.mkdir(exist_ok=True)
            (out / 'run.log').write_text(run.stdout + run.stderr)
            assert run.returncode == 0 and '[ERROR]' not in run.stdout, run.stdout + run.stderr
            metrics = json.loads((out / 'metrics.json').read_text())
            assert metrics['converged']
            errors = check(a, out, False, qr == 'on') if rd == 0 else None
            hashes = {file: hashlib.sha256((out / file).read_bytes()).hexdigest()
                      for file in ('B_rot.bin', 'sigma.bin', 'Vt.bin')}
            # Changing resident core counts must not change numerical output.
            family = ('random_direct' if name == 'gaussian128' and qr == 'off' else label)
            if rd == 0 and family not in refs:
                refs[family] = hashes
            assert hashes == refs[family], (label, hashes, refs[family])
            item = dict(label=label, round=rd, command=cmd, aic=metrics['aic'], aiv=metrics['aiv'],
                        sweeps=metrics['sweeps'], errors=errors, hashes=hashes,
                        samples={key: metrics[key][5:] for key in
                                 ('stream_ms', 'qr_prepare_ms', 'jacobi_ms', 'recovery_ms')})
            runs.append(item)
            (root / 'runs.json').write_text(json.dumps(runs, indent=2))
            print(json.dumps(dict(label=label, round=rd, aiv=metrics['aiv'], sweeps=metrics['sweeps'],
                                  median_ms=float(np.median(item['samples']['stream_ms'])))), flush=True)
            for file in hashes:
                (out / file).unlink()
    summary = {}
    for label, *_ in variants:
        subset = [r for r in runs if r['label'] == label]
        result = {key: subset[0][key] for key in ('aic', 'aiv', 'sweeps')}
        for key in subset[0]['samples']:
            values = [v for r in subset for v in r['samples'][key]]
            if values:
                result[key] = dict(zip(('min', 'p10', 'median', 'p90', 'max'),
                                      map(float, np.quantile(values, [0, .1, .5, .9, 1]))))
                result[key]['samples'] = len(values)
        summary[label] = result
    summary['inputs'] = {}
    for name, a in matrices.items():
        s = np.linalg.svd(a[0].astype(float), compute_uv=False)
        g = a[0].astype(float) @ a[0].astype(float).T
        summary['inputs'][name] = dict(sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                                       condition=float(s[0] / s[-1]),
                                       gram_offdiag_ratio=float(np.linalg.norm(g - np.diag(np.diag(g))) /
                                                                np.linalg.norm(np.diag(np.diag(g)))))
    summary['executable_sha256'] = hashlib.sha256(args.exe.read_bytes()).hexdigest()
    (root / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
