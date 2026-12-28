"""Verify kernel counts using CANN msprof op_summary, independently of metrics.json."""
import argparse
import csv
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np


# The last column selects the CLI options in addition to --repeat.
CASES = [
    (7, 3, 'random', 3, '--compute-u on'),
    (14, 16, 'zero', 1, '--compute-vt off'),
    (19, 24, 'rank', 2, '--compute-u on --compute-vt off'),
    (28, 32, 'random', 1, ''),
    (33, 32, 'random', 1, '--compute-u on'),
    (64, 64, 'rank', 3, '--compute-u on'),
    (128, 64, 'random', 2, '--compute-u on'),
    (47, 2051, 'rank', 2, '--compute-u on'),
    (321, 149, 'zero', 1, '--compute-u on'),
    (1, 8192, 'random', 1, '--compute-u on --compute-vt off'),
    (4096, 320, 'random', 1, '--compute-vt off'),
    (690, 818, 'random', 1, '--compute-u on'),
    (1024, 1024, 'random', 2, '--compute-u on'),
    (640, 640, 'random', 1, '--plan legacy --basis-product hybrid --basis-steps 2 --fp16-sweeps 0'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--csv', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(9103)
    with args.csv.open('w', newline='') as log:
        writer = csv.writer(log, lineterminator='\n')
        writer.writerow(['m', 'n', 'input', 'repeat', 'options', 'completed_vectors', 'tasks',
                         'op_name', 'task_type', 'block_dim', 'mix_block_dim'])
        for m, n, kind, repeat, options in CASES:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                x = rng.standard_normal((m, n), dtype='f')
                if kind == 'zero':
                    x.fill(0)
                elif kind == 'rank':
                    x[m//2:, :] = 0
                    x[:, n//2:] = 0
                x.tofile(root / 'A_batch.bin')
                cmd = [str(args.binary.resolve()), str(args.device), str(m), str(n),
                       tmp, tmp, '--repeat', str(repeat), *options.split()]
                subprocess.run(['msprof', '--output=' + str(root / 'profile'),
                                '--application=' + ' '.join(map(shlex.quote, cmd))],
                               check=True, stdout=subprocess.DEVNULL)
                rows = []
                for path in root.rglob('op_summary*.csv'):
                    with path.open(encoding='utf-8-sig') as f:
                        rows.extend(csv.DictReader(f))
                data = json.loads((root / 'metrics.json').read_text())
                expected = {'aiv_ring': 'mp_ring', 'aiv_narrow': 'mp_micro',
                            'aiv_vector_norm': 'mp_micro', 'aiv_givens_compensated': 'mp_micro'
                            }.get(data['algorithm'], 'blocked_jacobi_fused')
                if len(rows) != 1 or rows[0]['Op Name'] != expected:
                    raise RuntimeError((m, n, [r['Op Name'] for r in rows]))
                if not data['converged'] or (kind != 'zero' and len(data['runs']) != repeat):
                    raise RuntimeError((m, n, data))
                if kind == 'rank' and data['basis_completion_vectors'] <= 0:
                    raise RuntimeError('Rank test did not exercise basis completion')
                r = rows[0]
                writer.writerow([m, n, kind, repeat, options, data['basis_completion_vectors'],
                                 len(rows), r['Op Name'], r['Task Type'], r['Block Dim'], r['Mix Block Dim']])
                log.flush()
                print('PASS', m, n, kind, repeat, expected, flush=True)


if __name__ == '__main__':
    main()
