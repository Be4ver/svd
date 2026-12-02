#!/usr/bin/env python3
"""Alternate QR versions in ABBA order; retain every warm sample and output hash."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from run_rectangular_qr import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=50)
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    assert 6 <= args.repeat <= 100 and args.rounds >= 2
    root = args.artifacts.resolve()
    root.mkdir(parents=True, exist_ok=True)
    tall = np.fromfile(args.input_dir / 'A_batch.bin', np.float32).reshape(1, 4096, 128)
    results = []
    all_summary = {}
    keys = ('stream_ms', 'qr_prepare_ms', 'jacobi_ms', 'recovery_ms')
    variants = {'before': args.before.resolve(), 'after': args.after.resolve()}
    for name, matrix, compute_u, rounds in (
            ('tall_sv', tall, False, args.rounds),
            ('wide_sv', tall.transpose(0, 2, 1).copy(), False, 2),
            ('tall_q', tall, True, 2),
            ('wide_q', tall.transpose(0, 2, 1).copy(), True, 2)):
        inp = root / name
        inp.mkdir(exist_ok=True)
        matrix.tofile(inp / 'A_batch.bin')
        ref_hashes = None
        for round_id in range(rounds):
            # Reverse the sequence every round to balance both time positions.
            order = ('before', 'after', 'after', 'before') if round_id % 2 == 0 else (
                'after', 'before', 'before', 'after')
            for position, label in enumerate(order):
                out = inp / f'r{round_id}_{position}_{label}'
                cmd = [str(variants[label]), str(args.device), str(matrix.shape[1]),
                       str(matrix.shape[2]), '1', '8', '100', '--qr', 'on', '--block', '16',
                       '--gram-partials', '--repeat', str(args.repeat), '--input-dir', str(inp),
                       '--output-dir', str(out)]
                if compute_u:
                    cmd.append('--compute-u')
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=300)
                out.mkdir(exist_ok=True)
                (out / 'run.log').write_text(proc.stdout + proc.stderr)
                assert proc.returncode == 0 and '[ERROR]' not in proc.stdout, proc.stdout + proc.stderr
                files = ['B_rot.bin', 'sigma.bin', 'Vt.bin']
                if compute_u:
                    files += ['Q.bin', 'Q_order.bin']
                hashes = {file: hashlib.sha256((out / file).read_bytes()).hexdigest() for file in files}
                if ref_hashes is None:
                    ref_hashes = hashes
                assert hashes == ref_hashes, (name, round_id, label, hashes, ref_hashes)
                errors = check(matrix, out, compute_u) if round_id == 0 and position < 2 else None
                metrics = json.loads((out / 'metrics.json').read_text())
                assert metrics['converged'] and len(metrics['stream_ms']) == args.repeat
                item = dict(case=name, variant=label, round=round_id, position=position,
                            command=cmd, sweeps=metrics['sweeps'], aiv=metrics['aiv'],
                            hashes=hashes, errors=errors,
                            samples={key: metrics[key][5:] for key in keys})
                results.append(item)
                (root / 'runs.json').write_text(json.dumps(results, indent=2))
                print(json.dumps(dict(case=name, variant=label, round=round_id,
                                      median_ms=float(np.median(item['samples']['stream_ms'])),
                                      qr_ms=float(np.median(item['samples']['qr_prepare_ms'])))), flush=True)
                # Preserve logs/metrics/hashes; matrix outputs are identical to
                # the reference already validated, and are large for full Q.
                for file in files:
                    (out / file).unlink()
        subset = [item for item in results if item['case'] == name]
        summary = {}
        for label in variants:
            summary[label] = {}
            for key in keys:
                values = [x for item in subset if item['variant'] == label for x in item['samples'][key]]
                summary[label][key] = dict(zip(('minimum', 'p10', 'median', 'p90', 'maximum'),
                                               map(float, np.quantile(values, [0, .1, .5, .9, 1]))))
                summary[label][key]['samples'] = len(values)
        paired = []
        for round_id in range(rounds):
            pair = {}
            for label in variants:
                pair[label] = float(np.median([x for item in subset if item['variant'] == label
                                                and item['round'] == round_id
                                                for x in item['samples']['stream_ms']]))
            paired.append(dict(**pair, speedup=pair['before'] / pair['after']))
        summary['round_pairs'] = paired
        summary['after_wins'] = sum(pair['speedup'] > 1 for pair in paired)
        all_summary[name] = summary
        (root / 'summary.json').write_text(json.dumps(all_summary, indent=2))
    manifest = dict(executable_sha256={label: hashlib.sha256(path.read_bytes()).hexdigest()
                                      for label, path in variants.items()},
                    input_sha256=hashlib.sha256((args.input_dir / 'A_batch.bin').read_bytes()).hexdigest(),
                    discard_first=5, repeat=args.repeat, primary_rounds=args.rounds,
                    output_bitwise_equal=True)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(all_summary, indent=2))


if __name__ == '__main__':
    main()
