#!/usr/bin/env python3
"""Same-input ABBA comparison of block32 and block64 on 4096/8192 squares."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np

from verify_shape_support import sha256, validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--block32-exe', type=Path, required=True)
    p.add_argument('--block64-exe', type=Path, required=True)
    p.add_argument('--reference-4096', type=Path, required=True)
    p.add_argument('--reference-8192', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--device', type=int, default=1)
    p.add_argument('--abba-groups', type=int, default=2)
    a = p.parse_args()
    a.artifacts.mkdir(parents=True, exist_ok=True)
    bins = {32: a.block32_exe.resolve(), 64: a.block64_exe.resolve()}
    refs = {4096: a.reference_4096, 8192: a.reference_8192}
    expected_inputs = {4096: '61fc4f4a981876ba9d1171d34490d803d8f359e182a3e7e7658668c43f24be07',
                       8192: '467932a94cd8b443610b4f428de2ba83b981890615769eb76c789cfaadaf7f32'}
    report = dict(device=a.device, q_modes=[False, True], abba_groups=a.abba_groups,
                  executable_sha256={str(k): sha256(v) for k, v in bins.items()}, cases=[])
    for n in (4096, 8192):
        source = Path(__file__).resolve().parents[1] / 'artifacts/block64-fusion-20261129/benchmark' / str(n)
        inp = source / 'input'
        input_hash = sha256(inp / 'A_batch.bin')
        assert input_hash == expected_inputs[n]
        matrix = np.fromfile(inp / 'A_batch.bin', np.float32).reshape(n, n)
        reference = np.load(refs[n])
        assert reference.shape == (n,)
        case = dict(size=n, input_sha256=input_hash, runs=[], summary={})
        report['cases'].append(case)
        first = {}
        for q_on in (False, True):
            mode = 'q_on' if q_on else 'q_off'
            for group in range(a.abba_groups):
                for position, block in enumerate((32, 64, 64, 32)):
                    name = f'b{block}'
                    out = a.artifacts / str(n) / f'{name}-{mode}'
                    out.parent.mkdir(parents=True, exist_ok=True)
                    cmd = [str(bins[block]), str(a.device), str(n), str(n), '1', '0', '200',
                           '--block', str(block), '--tol', '1.1920928955078125e-7',
                           '--gram-partials', '--qr', 'off', '--input-dir', str(inp.resolve()),
                           '--output-dir', str(out.resolve())]
                    if q_on:
                        cmd.append('--compute-u')
                    run = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
                    log = out.parent / f'{mode}_{group}_{position}_{name}.log'
                    log.write_text(run.stdout + run.stderr)
                    assert run.returncode == 0, run.stdout + run.stderr
                    metrics = json.loads((out / 'metrics.json').read_text())
                    assert metrics['converged'] and metrics['block'] == block, metrics
                    files = ['B_rot.bin', 'sigma.bin', 'Vt.bin'] + (['Q.bin', 'Q_order.bin'] if q_on else [])
                    hashes = {f: sha256(out / f) for f in files}
                    key = (block, q_on)
                    numerical = validate(matrix, out, q_on, reference) if key not in first else None
                    if key in first:
                        assert hashes == first[key]['hashes'] and metrics['sweeps'] == first[key]['sweeps'], \
                            (n, block, q_on, 'repeat run was unstable')
                    else:
                        first[key] = dict(hashes=hashes, sweeps=metrics['sweeps'])
                    if q_on:
                        off = first[(block, False)]['hashes']
                        assert all(hashes[f] == off[f] for f in ('B_rot.bin', 'sigma.bin', 'Vt.bin'))
                    case['runs'].append(dict(block=block, q_on=q_on, group=group, position=position,
                        kernel_event_ms=metrics['stream_ms'][0], sweeps=metrics['sweeps'],
                        aiv=metrics['aiv'], aic=metrics['aic'],
                        useful_core_upper_bound=metrics.get('useful_core_upper_bound'),
                        numerical=numerical, output_sha256=hashes, command=cmd, log=str(log)))
                    (a.artifacts / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
                    print(json.dumps(dict(size=n, block=block, q_on=q_on,
                        ms=metrics['stream_ms'][0], sweeps=metrics['sweeps'])), flush=True)
            mode_summary = {}
            for block in (32, 64):
                samples = [r for r in case['runs'] if r['block'] == block and r['q_on'] == q_on]
                values = [r['kernel_event_ms'] for r in samples]
                mode_summary[str(block)] = dict(median_ms=statistics.median(values), min_ms=min(values),
                    max_ms=max(values), samples=len(values), sweeps=first[(block, q_on)]['sweeps'],
                    aiv=samples[0]['aiv'], useful_core_upper_bound=samples[0]['useful_core_upper_bound'])
            mode_summary['block64_over_block32_percent'] = 100 * (mode_summary['64']['median_ms'] /
                                                                  mode_summary['32']['median_ms'] - 1)
            case['summary'][mode] = mode_summary
            (a.artifacts / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(passed=True, sizes=[4096, 8192], runs=sum(len(c['runs']) for c in report['cases'])),
                     indent=2))


if __name__ == '__main__':
    main()
