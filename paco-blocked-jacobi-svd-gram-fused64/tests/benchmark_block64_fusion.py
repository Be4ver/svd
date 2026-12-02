#!/usr/bin/env python3
"""Same-input ABBA and random-probe validation for block64 Gram fusion."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np

from verify_shape_support import sha256, validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--source-input', type=Path, required=True)
    p.add_argument('--reference-4096', type=Path, required=True)
    p.add_argument('--reference-8192', type=Path, required=True)
    p.add_argument('--reference-manifest-8192', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--device', type=int, default=1)
    p.add_argument('--abba-groups', type=int, default=2)
    args = p.parse_args()
    assert args.abba_groups > 0
    args.artifacts.mkdir(parents=True, exist_ok=True)
    src = np.memmap(args.source_input, dtype=np.float32, mode='r', shape=(8192, 8192))
    assert sha256(args.source_input) == '467932a94cd8b443610b4f428de2ba83b981890615769eb76c789cfaadaf7f32'
    source_manifest = json.loads(args.reference_manifest_8192.read_text())
    assert source_manifest['input_sha256'] == sha256(args.source_input)
    refs = {4096: args.reference_4096, 8192: args.reference_8192}
    binaries = {'baseline': args.baseline.resolve(), 'candidate': args.candidate.resolve()}
    report = dict(input_sha256=sha256(args.source_input),
                  executable_sha256={k: sha256(v) for k, v in binaries.items()},
                  device=args.device, block=64, q_modes=[False, True],
                  abba_groups=args.abba_groups, cases=[])
    for n in (4096, 8192):
        root = args.artifacts / str(n)
        inp = root / 'input'
        inp.mkdir(parents=True, exist_ok=True)
        a = np.array(src[:n, :n], dtype=np.float32, order='C')
        a.tofile(inp / 'A_batch.bin')
        expected_input = {4096: '61fc4f4a981876ba9d1171d34490d803d8f359e182a3e7e7658668c43f24be07',
                          8192: '467932a94cd8b443610b4f428de2ba83b981890615769eb76c789cfaadaf7f32'}[n]
        assert sha256(inp / 'A_batch.bin') == expected_input
        reference = np.load(refs[n])
        expected_shape = (n,)
        assert reference.shape == expected_shape
        case = dict(size=n, input_sha256=sha256(inp / 'A_batch.bin'), runs=[], summary={})
        report['cases'].append(case)
        first = {}
        for q_on in (False, True):
            mode = 'q_on' if q_on else 'q_off'
            for group in range(args.abba_groups):
                order = ('baseline', 'candidate', 'candidate', 'baseline')
                for position, name in enumerate(order):
                    out = root / f'{name}-{mode}'
                    cmd = [str(binaries[name]), str(args.device), str(n), str(n), '1', '0', '200',
                           '--block', 'auto' if name == 'candidate' else '64',
                           '--tol', '1.1920928955078125e-7',
                           '--gram-partials', '--qr', 'off', '--input-dir', str(inp.resolve()),
                           '--output-dir', str(out.resolve())]
                    if q_on:
                        cmd.append('--compute-u')
                    run = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
                    log = root / f'{mode}_{group}_{position}_{name}.log'
                    log.write_text(run.stdout + run.stderr)
                    assert run.returncode == 0, run.stdout + run.stderr
                    metrics = json.loads((out / 'metrics.json').read_text())
                    assert metrics['converged'] and metrics['block'] == 64, metrics
                    if name == 'candidate':
                        assert metrics['gram_refinement_placement'] == 'before_single_r_solve', metrics
                        assert metrics['block_selection'] == 'auto_input_m', metrics
                    files = ['B_rot.bin', 'sigma.bin', 'Vt.bin'] + (['Q.bin', 'Q_order.bin'] if q_on else [])
                    hashes = {f: sha256(out / f) for f in files}
                    key = (name, q_on)
                    validation = validate(a, out, q_on, reference) if key not in first else None
                    if key in first:
                        assert hashes == first[key]['hashes'], (n, key, 'repeat output changed')
                        assert metrics['sweeps'] == first[key]['sweeps'], (n, key, 'repeat sweeps changed')
                    else:
                        first[key] = dict(hashes=hashes, sweeps=metrics['sweeps'])
                    candidate_key = ('candidate', False)
                    if q_on and candidate_key in first:
                        assert all(hashes[f] == first[candidate_key]['hashes'][f]
                                   for f in ('B_rot.bin', 'sigma.bin', 'Vt.bin'))
                    record = dict(binary=name, q_on=q_on, group=group, position=position,
                                  kernel_event_ms=metrics['stream_ms'][0], sweeps=metrics['sweeps'],
                                  output_sha256=hashes, validation=validation, command=cmd, log=str(log))
                    case['runs'].append(record)
                    (args.artifacts / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
                    print(json.dumps(dict(size=n, binary=name, q_on=q_on,
                                          ms=record['kernel_event_ms'], sweeps=record['sweeps'])), flush=True)
            before, after = [first[(k, q_on)] for k in ('baseline', 'candidate')]
            assert before['hashes'] == after['hashes'], (n, mode, 'baseline/candidate output changed')
            assert before['sweeps'] == after['sweeps'], (n, mode, 'baseline/candidate sweep changed')
            values = {}
            for name in binaries:
                samples = [r['kernel_event_ms'] for r in case['runs']
                           if r['binary'] == name and r['q_on'] == q_on]
                values[name] = dict(median_ms=statistics.median(samples), min_ms=min(samples),
                                    max_ms=max(samples), samples=len(samples),
                                    sweeps=first[(name, q_on)]['sweeps'])
            values['reduction_percent'] = 100 * (1 - values['candidate']['median_ms'] /
                                                  values['baseline']['median_ms'])
            case['summary'][mode] = values
            (args.artifacts / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
        (args.artifacts / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(passed=True, sizes=[4096, 8192], runs=len(report['cases'][0]['runs']) +
                          len(report['cases'][1]['runs'])), indent=2), flush=True)


if __name__ == '__main__':
    main()
