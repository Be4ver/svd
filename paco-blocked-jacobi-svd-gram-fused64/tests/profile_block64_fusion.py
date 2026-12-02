#!/usr/bin/env python3
"""Collect diagnostic per-AIV block64 refinement and solver work counters."""
import argparse
import json
from pathlib import Path
import subprocess

from verify_shape_support import sha256


FIELDS = ['screen_calls', 'accurate_dots', 'refinement_ticks_including_dots',
          'dot_ticks', 'solver_calls', 'solver_ticks_excluding_refinement']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy-profile', type=Path, required=True)
    p.add_argument('--fused-profile', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--device', type=int, default=1)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    a.artifacts.mkdir(parents=True, exist_ok=True)
    records = []
    for n in (4096, 8192):
        case = root / 'artifacts/block64-fusion-20261129/benchmark' / str(n)
        inp = case / 'input'
        for name, exe in [('legacy', a.legacy_profile.resolve()), ('fused', a.fused_profile.resolve())]:
            out = a.artifacts / f'{n}-{name}'
            cmd = [str(exe), str(a.device), str(n), str(n), '1', '0', '200', '--block',
                   'auto' if name == 'fused' else '64', '--gram-partials', '--qr', 'off',
                   '--tol', '1.1920928955078125e-7', '--input-dir', str(inp.resolve()),
                   '--output-dir', str(out.resolve())]
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            (out.parent / f'{n}-{name}.log').write_text(run.stdout + run.stderr)
            assert run.returncode == 0, run.stdout + run.stderr
            metrics = json.loads((out / 'metrics.json').read_text())
            profile = metrics['gram_refinement_profile']
            assert profile['fields'] == FIELDS and len(profile['aiv']) == 40
            stable = case / f'{"baseline" if name == "legacy" else "candidate"}-q_off'
            hashes = {f: sha256(out / f) for f in ('B_rot.bin', 'sigma.bin', 'Vt.bin')}
            expected = {f: sha256(stable / f) for f in hashes}
            assert hashes == expected, (n, name, 'profile build changed output')
            totals = {field: sum(row[i] for row in profile['aiv']) for i, field in enumerate(FIELDS)}
            record = dict(size=n, variant=name, sweeps=metrics['sweeps'], aiv=profile['aiv'],
                          fields=FIELDS, totals=totals, output_sha256=hashes,
                          executable=str(exe), executable_sha256=sha256(exe), command=cmd)
            records.append(record)
            (a.artifacts / 'profile-results.json').write_text(json.dumps(records, indent=2) + '\n')
    for n in (4096, 8192):
        old, new = [next(r for r in records if r['size'] == n and r['variant'] == v)
                    for v in ('legacy', 'fused')]
        pair_tasks = old['sweeps'] * (n // 64) * (n // 64 - 1) // 2
        assert new['totals']['solver_calls'] == pair_tasks
        assert old['totals']['solver_calls'] > new['totals']['solver_calls']
        assert old['totals']['screen_calls'] == new['totals']['screen_calls']
        assert old['totals']['accurate_dots'] == new['totals']['accurate_dots']
        assert [row[:2] for row in old['aiv']] == [row[:2] for row in new['aiv']]
    print(json.dumps(dict(passed=True, sizes=[4096, 8192], diagnostics=len(records)), indent=2))


if __name__ == '__main__':
    main()
