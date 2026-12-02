#!/usr/bin/env python3
"""Exercise automatic M-threshold selection through the production CLI."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--device', type=int, default=1)
    a = p.parse_args()
    cases = [(1023, 16), (1024, 32), (4095, 32), (4096, 64), (8192, 64)]
    results = []
    for m, expected in cases:
        root = a.artifacts / f'auto-m{m}'
        inp = root / 'input'
        inp.mkdir(parents=True, exist_ok=True)
        data = np.zeros((m, 1), dtype=np.float32)
        data[0, 0] = 1
        data.tofile(inp / 'A_batch.bin')
        cmd = [str(a.exe.resolve()), str(a.device), str(m), '1', '1', '0', '1',
               '--fixed-sweeps', '--block', 'auto', '--qr', 'off', '--input-dir', str(inp.resolve()),
               '--output-dir', str((root / 'output').resolve())]
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        (root / 'run.log').write_text(run.stdout + run.stderr)
        assert run.returncode == 0, run.stdout + run.stderr
        metrics = json.loads((root / 'output/metrics.json').read_text())
        assert metrics['block'] == expected, (m, expected, metrics)
        assert metrics['block_selection'] == 'auto_input_m', metrics
        results.append(dict(rows=m, expected_block=expected, actual_block=metrics['block'], command=cmd))

    root = a.artifacts / 'explicit-override'
    inp = root / 'input'
    inp.mkdir(parents=True, exist_ok=True)
    data = np.zeros((512, 1), dtype=np.float32)
    data[0, 0] = 1
    data.tofile(inp / 'A_batch.bin')
    cmd = [str(a.exe.resolve()), str(a.device), '512', '1', '1', '0', '1', '--fixed-sweeps',
           '--block', '64', '--qr', 'off', '--input-dir', str(inp.resolve()),
           '--output-dir', str((root / 'output').resolve())]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    (root / 'run.log').write_text(run.stdout + run.stderr)
    assert run.returncode == 0, run.stdout + run.stderr
    metrics = json.loads((root / 'output/metrics.json').read_text())
    assert metrics['block'] == 64 and metrics['block_selection'] == 'explicit', metrics
    results.append(dict(rows=512, expected_block=64, actual_block=metrics['block'], explicit_override=True))
    report = dict(passed=True, cases=results)
    (a.artifacts / 'auto-block-selection.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
