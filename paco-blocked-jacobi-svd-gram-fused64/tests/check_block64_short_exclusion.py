#!/usr/bin/env python3
"""Verify block64 keeps the existing no-refinement short-row path."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--input-dir', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--device', type=int, default=1)
    a = p.parse_args()
    a.artifacts.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, exe in [('baseline', a.baseline), ('candidate', a.candidate)]:
        out = a.artifacts / name
        cmd = [str(exe.resolve()), str(a.device), '256', '512', '1', '0', '1',
               '--fixed-sweeps', '--block', '64', '--gram-partials', '--qr', 'off',
               '--input-dir', str(a.input_dir.resolve()), '--output-dir', str(out.resolve())]
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        (a.artifacts / f'{name}.log').write_text(run.stdout + run.stderr)
        assert run.returncode == 0, run.stdout + run.stderr
        metrics = json.loads((out / 'metrics.json').read_text())
        assert metrics['gram_threshold_refinement'] == 'disabled', metrics
        outputs[name] = {f: sha(out / f) for f in ('raw_B.bin', 'raw_gram.bin', 'B_rot.bin', 'sigma.bin', 'Vt.bin')}
    assert outputs['baseline'] == outputs['candidate'], outputs
    result = dict(passed=True, outputs_bitwise_equal=True, hashes=outputs)
    (a.artifacts / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
