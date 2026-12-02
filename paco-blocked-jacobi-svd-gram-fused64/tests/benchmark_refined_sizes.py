#!/usr/bin/env python3
"""Same-input ABBA event timing and numerical checks at requested sizes."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

from verify_shape_support import sha256, validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--source-input', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--sizes', type=int, nargs='+', default=[512, 1024, 4096])
    p.add_argument('--device', type=int, default=1)
    p.add_argument('--abba-groups', type=int, default=2)
    p.add_argument('--block', type=int, choices=[16, 32, 64], default=64)
    p.add_argument('--reference-root', type=Path,
                   help='reuse same-input size/reference_sigma.npy with checked input hashes')
    args = p.parse_args()
    assert args.abba_groups > 0 and all(1 <= n <= 8192 for n in args.sizes)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    source = np.memmap(args.source_input, dtype=np.float32, mode='r', shape=(8192, 8192))
    executables = dict(baseline=args.baseline.resolve(), candidate=args.candidate.resolve())
    report = dict(source_input=str(args.source_input.resolve()), source_sha256=sha256(args.source_input),
                  input_rule='Contiguous FP32 copies of the top-left NxN of the same saved 8192-square input',
                  device=args.device, block=args.block, batch=1, tolerance=float(np.finfo(np.float32).eps),
                  timing='ACL kernel event; one full SVD launch per process; no profiler; same method as 8192 ABBA',
                  executable_sha256={k: sha256(v) for k, v in executables.items()},
                  abba_groups_per_q_mode=args.abba_groups, cases=[])
    for n in args.sizes:
        root = args.artifacts / str(n)
        inp = root / 'input'
        inp.mkdir(parents=True, exist_ok=True)
        a = np.array(source[:n, :n], dtype=np.float32, order='C')
        a.tofile(inp / 'A_batch.bin')
        started = time.perf_counter()
        if args.reference_root:
            refroot=args.reference_root / str(n)
            assert sha256(refroot / 'input/A_batch.bin') == sha256(inp / 'A_batch.bin')
            reference=np.load(refroot / 'reference_sigma.npy')
        else:
            reference = np.linalg.svd(a.astype(np.float64), compute_uv=False)
        np.save(root / 'reference_sigma.npy', reference)
        case = dict(size=n, shape=[n, n], input_sha256=sha256(inp / 'A_batch.bin'),
                    reference_compute_seconds=time.perf_counter() - started, runs=[], summary={})
        report['cases'].append(case)
        first = {}
        for q_on in (False, True):
            mode = 'q_on' if q_on else 'q_off'
            for group in range(args.abba_groups):
                for position, name in enumerate(('baseline', 'candidate', 'candidate', 'baseline')):
                    # Output is overwritten only after checking it against the
                    # first run. The final stable matrix remains on the server.
                    output = root / f'{name}-{mode}'
                    cmd = [str(executables[name]), str(args.device), str(n), str(n), '1', '0', '200',
                           '--block', str(args.block), '--tol', '1.1920928955078125e-7', '--repeat', '1',
                           '--gram-partials', '--qr', 'off', '--input-dir', str(inp.resolve()),
                           '--output-dir', str(output.resolve())]
                    if q_on:
                        cmd.append('--compute-u')
                    run = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
                    log = root / f'{mode}_{group}_{position}_{name}.log'
                    log.write_text(run.stdout + run.stderr)
                    assert run.returncode == 0, run.stdout + run.stderr
                    metrics = json.loads((output / 'metrics.json').read_text())
                    assert metrics['converged'], metrics
                    files = ['B_rot.bin', 'sigma.bin', 'Vt.bin'] + (['Q.bin', 'Q_order.bin'] if q_on else [])
                    hashes = {f: sha256(output / f) for f in files}
                    key = (name, q_on)
                    numerical = None
                    if key not in first:
                        numerical = validate(a, output, q_on, reference)
                        first[key] = hashes
                    else:
                        assert hashes == first[key], (n, name, q_on, 'unstable repeated outputs')
                    if q_on:
                        assert all(hashes[f] == first[(name, False)][f]
                                   for f in ('B_rot.bin', 'sigma.bin', 'Vt.bin')), 'Q toggle changed outputs'
                    record = dict(binary=name, compute_q=q_on, abba_group=group, position=position,
                                  command=cmd, kernel_event_ms=metrics['stream_ms'][0],
                                  sweeps=metrics['sweeps'], converged=metrics['converged'],
                                  numerical=numerical, output_sha256=hashes,
                                  schedule=metrics.get('sweep_schedule'),
                                  gram_refinement=metrics.get('gram_threshold_refinement'),
                                  aiv=metrics['aiv'], aic=metrics['aic'], log=str(log))
                    case['runs'].append(record)
                    (args.artifacts / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
                    print(json.dumps(dict(size=n, binary=name, q_on=q_on, event_ms=record['kernel_event_ms'],
                                          sweeps=record['sweeps'])), flush=True)
            timing = {}
            for name in executables:
                runs = [r for r in case['runs'] if r['binary'] == name and r['compute_q'] == q_on]
                values = [r['kernel_event_ms'] for r in runs]
                timing[name] = dict(median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values),
                                    samples=len(values), sweeps=sorted({r['sweeps'] for r in runs}),
                                    numerical=next(r['numerical'] for r in runs if r['numerical'] is not None))
            timing['candidate_time_reduction_percent'] = 100 * (1 - timing['candidate']['median_ms'] /
                                                               timing['baseline']['median_ms'])
            timing['repeat_outputs_identical'] = True
            timing['q_toggle_b_sigma_vt_identical'] = True
            case['summary'][mode] = timing
            (args.artifacts / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(dict(size=n, summary=case['summary'])), flush=True)
    print(json.dumps(dict(passed=True, sizes=args.sizes, runs=sum(len(c['runs']) for c in report['cases']))), flush=True)


if __name__ == '__main__':
    main()
