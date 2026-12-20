#!/usr/bin/env python3
"""Check compensated row dots before thresholding hides their low bits."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np

from benchmark_balance import sha
from check_camodel import simulate


def vectors(d, width):
    if d not in (32, 64, 128) or not 32 <= width <= 8192 or width % 32 or (d == 128 and width < 1024):
        raise ValueError('unsupported probe width')
    rng = np.random.default_rng(49019 + d + width)
    b = d // 2
    rows = np.zeros((4, d, width), dtype='f4')
    grams = np.tile(np.eye(d, dtype='f4'), (len(rows), 1, 1))
    indices = []
    for task, count in enumerate((1, 3, 8, 8)):
        for k in range(count):
            i, j = (5*k+3) % b, b + (7*k+6) % b
            x, y = rows[task, i], rows[task, j]
            x[:] = rng.standard_normal(width) / np.sqrt(width)
            y[:] = rng.standard_normal(width) / np.sqrt(width)
            if task == 1:
                # Nearly cancelling products, including opposite signs.
                x[1::2] = x[::2]
                y[1::2] = np.nextafter(-y[::2], np.float32((-1)**k))
            if task == 2:
                # Exercise both ends of each MTE2 block and the last tail.
                pos = np.arange(width)
                clear = (pos % 1024 != 0) & (pos % 1024 != 1023) & (pos != width-1)
                x[clear] = y[clear] = 0.
            if task == 3:
                x *= np.float32(2.**(-3*k))
                y *= np.float32(2.**(-k))
            # A spurious Gram close to the threshold requests a correction
            # irrespective of the true value. Exactly eight is still eligible.
            grams[task, i, j] = grams[task, j, i] = np.float32(1.75 * 2.5 * 2**-23)
            indices.append((task, i, j))
    return rows, grams, indices


def inspect(rows, grams, indices, actual):
    untouched = np.ones_like(grams, dtype=bool)
    errors = []
    if actual.shape != grams.shape or not np.isfinite(actual).all():
        raise ValueError('invalid dot output')
    for task, i, j in indices:
        untouched[task, i, j] = untouched[task, j, i] = False
        x, y = rows[task, [i, j]].astype('f8')
        value = actual[task, i, j]
        if value != actual[task, j, i]:
            raise ValueError('one triangular half missed the correction')
        expected = x @ y
        # Quantization of the returned FP32 value plus the error floor of
        # the product-error tree. Use a local scale for cancellation cases.
        norm = np.linalg.norm(x)*np.linalg.norm(y)
        error = abs(float(value) - expected)
        if error > abs(expected)*2**-23 + norm*2**-41:
            raise ValueError(f'inaccurate compensated dot {task,i,j}: {value} vs {expected}')
        errors.append(error / norm)
    if not np.array_equal(grams[untouched], actual[untouched]):
        raise ValueError('an unselected Gram entry changed')
    return max(errors), max(errors[1:4])


def run(a):
    x, g, indices = vectors(a.dimension, a.width)
    params = ['dots', a.dimension, a.width, len(x), 0, 0]
    previous = None
    for binary in a.binaries:
        tag = f'{binary.parent.name}_d{a.dimension}_k{a.width}'
        print('checking', tag, flush=True)
        with tempfile.TemporaryDirectory(prefix='svd-refined-dots-') as td:
            work = Path(td)
            x.tofile(work/'A_batch.bin')
            g.tofile(work/'G.bin')
            req = SimpleNamespace(binary=binary, timeout=a.timeout, msprof=a.msprof)
            r = simulate(req, work, a.out, tag, params)
            actual = np.fromfile(work/'corrected.bin', 'f4').reshape(g.shape)
            largest, cancel = inspect(x, g, indices, actual)
            r.update(scope='camodel_only', binary_sha256=sha(binary), rows=sha(work/'A_batch.bin'),
                     gram=sha(work/'G.bin'), corrected=sha(work/'corrected.bin'), dots=len(indices),
                     max_scaled_error=largest, cancellation_error=cancel)
            if previous and r['corrected'] != previous:
                raise ValueError('dot values differ between builds')
            previous = r['corrected']
            print(tag, r['model_ticks'], largest, cancel, previous[:12], flush=True)
            (a.out/(tag+'.json')).write_text(json.dumps(r, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binaries', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--dimension', type=int, choices=[32, 64, 128], default=32)
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--timeout', type=int, default=5400)
    p.add_argument('--msprof', action='store_true', help='export simulator instruction counts for a single AIV')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args)
