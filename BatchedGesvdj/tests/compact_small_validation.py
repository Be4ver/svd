#!/usr/bin/env python3
"""Device validation and same-input ablation for Order16/24 compact tails."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from order32_gram_validation import run


def edges(args):
    results = []
    for order in (16, 24):
        for tail in (1, 2, 3, 4, 5, 7, 8):
            # Direct scheduling distributes this batch equally over 40 AIVs.
            batch = 40 * tail
            data = np.random.default_rng(20261212 + order + tail).standard_normal(
                (batch, order, order)).astype(np.float32)
            for q in (False, True):
                results.append(run(args.exe, args.root,
                    f'n{order}_tail{tail}_q{int(q)}', data, q))
        for batch in (1, 64, 128):
            for n in (1, 8, order - 1, 32):
                data = np.random.default_rng(20261212 + order + n + batch).standard_normal(
                    (batch, order, n)).astype(np.float32)
                if batch > 1:
                    data[0] = 0
                    data[1] *= 1e-25
                    data[2] *= 1e25
                    data[3, -1] = data[3, 0]
                for q in (False, True):
                    results.append(run(args.exe, args.root,
                        f'n{order}_b{batch}_cols{n}_scales_q{int(q)}', data, q,
                        extra=('--no-sort',)))
        single = np.random.default_rng(20261230 + order).standard_normal(
            (1, order, order)).astype(np.float32)
        for label, scale in (('zero', 0.0), ('tiny', 1e-25), ('huge', 1e25)):
            results.append(run(args.exe, args.root, f'n{order}_single_{label}',
                single * np.float32(scale), True))
        single[0, -1] = single[0, 0]
        results.append(run(args.exe, args.root, f'n{order}_single_rankdef', single, True))
        data = np.random.default_rng(20261220 + order).standard_normal(
            (128, order, order)).astype(np.float32)
        for batch in (1, 128):
            result = run(args.exe, args.root, f'n{order}_b{batch}_fixed_tol',
                data[:batch], True,
                extra=('--max-sweeps', '20', '--fixed-sweeps', '--tol', '1e-6'))
            assert result['sweeps'] == 20 and result['average_sweeps'] == 20, result
            results.append(result)
        if order == 24:
            for reorder in (1, 2):
                results.append(run(args.exe, args.root, f'n24_reorder{reorder}',
                    data, True, extra=('--resident-row-reorder', str(reorder))))
    return results


def tuning(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gen_matrix_batch import generate_batch
    results = []
    for order in (16, 24):
        for batch in (1, 64, 128, 4096):
            for exponent in (2, 8):
                data, *_ = generate_batch(order, order, batch, 10.0 ** exponent,
                    seed=20261213 + order + batch + exponent,
                    dtype=np.float32, verbose=False)
                for q in (False, True):
                    configs = [('candidate_whole', args.exe, ())]
                    if order == 24:
                        configs.append(('candidate_block', args.exe,
                            ('--order24-reduce', 'block')))
                    configs.append(('task2', args.baseline, ()))
                    for label, exe, extra in configs:
                        name = f'n{order}_b{batch}_k{exponent}_q{int(q)}_{label}'
                        saved = args.root / name / 'result.json'
                        if saved.exists():
                            result = json.loads(saved.read_text())
                        else:
                            result = run(exe, args.root, name, data, q,
                                repeat=13, extra=extra)
                            metrics = json.loads((args.root / name / 'output/metrics.json').read_text())
                            samples = metrics['stream_ms'][3:]
                            result.update(ms=min(samples), median_ms=float(np.median(samples)),
                                max_ms=max(samples), order=order, batch=batch,
                                kappa=10.0 ** exponent, variant=label)
                            saved.write_text(json.dumps(result, indent=2))
                        results.append(result)
                        (args.root / 'results.json').write_text(json.dumps(results, indent=2))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('smoke', 'edges', 'tuning'))
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--baseline', type=Path)
    args = p.parse_args()
    args.exe = args.exe.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    meta = dict(device=0, executable_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),
        baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest()
        if args.baseline else None, mode=args.mode)
    path = args.root / 'metadata.json'
    if path.exists():
        assert json.loads(path.read_text()) == meta, 'Refusing to mix binaries'
    path.write_text(json.dumps(meta, indent=2))
    if args.mode == 'smoke':
        results = []
        for order in (16, 24):
            for batch in (1, 128, 320):
                data = np.random.default_rng(20261212 + order + batch).standard_normal(
                    (batch, order, order)).astype(np.float32)
                results.append(run(args.exe, args.root, f'n{order}_b{batch}', data, True))
    else:
        if args.mode == 'tuning' and not args.baseline:
            p.error('tuning requires --baseline')
        results = edges(args) if args.mode == 'edges' else tuning(args)
    (args.root / 'results.json').write_text(json.dumps(results, indent=2))
    print(f'PASS: {len(results)} configurations', flush=True)


if __name__ == '__main__':
    main()
