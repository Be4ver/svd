#!/usr/bin/env python3
"""Same-input Order32 routing and compact-lane ablation on device 0."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from order32_gram_validation import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    args.exe = args.exe.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    meta = dict(executable_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),
        device=0, timing_rule='13 samples; discard first 3; min of remaining 10')
    meta_path = args.root / 'metadata.json'
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == meta, 'Refusing to mix binaries'
    meta_path.write_text(json.dumps(meta, indent=2))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gen_matrix_batch import generate_batch
    results = []
    for batch in (64, 128, 512, 1024, 2048, 4096):
        for exponent in (2, 8):
            data, *_ = generate_batch(32, 32, batch, 10.0 ** exponent,
                seed=20261210 + batch + exponent, dtype=np.float32, verbose=False)
            for q in (False, True):
                configs = [('direct', 'pad4'), ('queue', 'pad4')]
                if batch in (64, 1024):
                    configs.extend([('direct', 'pad2'), ('direct', 'single')])
                for route, tail in configs:
                    name = f'b{batch}_k{exponent}_q{int(q)}_{route}_{tail}'
                    saved = args.root / name / 'result.json'
                    if saved.exists():
                        result = json.loads(saved.read_text())
                    else:
                        result = run(args.exe, args.root, name, data, q, repeat=13,
                            extra=('--order32-route', route, '--order32-tail', tail))
                        metrics = json.loads((args.root / name / 'output/metrics.json').read_text())
                        result.update(ms=min(metrics['stream_ms'][3:]),
                            median_ms=float(np.median(metrics['stream_ms'][3:])),
                            max_ms=max(metrics['stream_ms'][3:]), batch=batch,
                            kappa=10.0 ** exponent, route=route, tail=tail)
                        saved.write_text(json.dumps(result, indent=2))
                    results.append(result)
                    (args.root / 'results.json').write_text(json.dumps(results, indent=2))
    print(f'PASS: {len(results)} configurations', flush=True)


if __name__ == '__main__':
    main()
