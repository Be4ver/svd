"""Compare exact FP16 sweep counts and verify the full thin SVD on Ascend.

Run with the Release binary. All device times are in milliseconds.
A condition argument of 0 selects a dense i.i.d. standard normal input.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import numpy as np

SHAPES = [(1024, 1024), (8192, 1024), (2048, 2048), (4096, 2048),
          (2048, 4096), (4096, 4096), (3072, 3072), (6144, 4096)]
VALIDATION_SHAPES = SHAPES + [(1536, 1536), (3072, 1536), (5120, 3072)]


def matrices(m, n, seed, conditions):
    """Use the same two bases for all geometric spectra at this shape."""
    rng = np.random.default_rng(seed)
    k = min(m, n)
    u, v = [np.linalg.qr(rng.standard_normal((d, k)), mode='reduced')[0] for d in (m, n)]
    for c in conditions:
        if c == 0:
            yield c, rng.standard_normal((m, n), dtype='f')
        else:
            yield c, ((u * np.geomspace(1., 1. / c, k)) @ v.T).astype('f')


def stages(run):
    parts = run['projections']
    stage = dict(qr1=run['stage1_qr1_ms'], fp16=run['stage1_fp16_ms'],
                 w=sum(p['w_ms'] for p in parts), basis_qr=sum(p['qr_ms'] for p in parts),
                 update=sum(p['update_ms'] for p in parts), refresh=run['refresh_ms'],
                 stage2=run['stage2_ms'], fp32=run['stage3_fp32_ms'],
                 finish=run['stage3_finalize_ms'], total=run['total_stream_ms'])
    part_sum = sum(stage[x] for x in ('w', 'basis_qr', 'update', 'refresh'))
    total = sum(stage[x] for x in ('qr1', 'fp16', 'stage2', 'fp32', 'finish'))
    total += run.get('prepare_ms', 0.)
    if abs(part_sum - stage['stage2']) > .01 or abs(total - run.get('device_body_ms', stage['total'])) > .01:
        raise RuntimeError(f'Inconsistent device markers {stage}')
    return stage


def accuracy(a, ref, output):
    k = len(ref)
    m, n = a.shape
    s = np.fromfile(output / 'sigma.bin', 'f').astype('d')
    u = np.fromfile(output / 'Q.bin', 'f').reshape(m, k).astype('d')
    vt = np.fromfile(output / 'Vt.bin', 'f').reshape(k, n).astype('d')
    norm = np.linalg.norm

    def orth(x):
        gram = x.T @ x
        gram.flat[::k + 1] -= 1
        return norm(gram) / np.sqrt(k)

    residual = norm((u * s) @ vt - a) / norm(ref)
    err = np.abs(s / ref - 1)
    return dict(res=residual, ou=orth(u), ov=orth(vt), srel=norm(s - ref) / norm(ref),
                max_srel=err.max(), min_srel=err[-1], smin=s[-1], actual_cond=ref[0] / ref[-1],
                sorted=int((np.diff(s) <= 0).all() and s[-1] >= 0),
                finite=int(all(np.isfinite(x).all() for x in (s, u, vt))))


def measure(args, tmp, a, c, index):
    m, n = a.shape
    out = tmp / 'out'
    a.tofile(tmp / 'A_batch.bin')
    ref = np.linalg.svd(a.astype('d'), compute_uv=False)
    base = dict(m=m, n=n, target_cond=c, seed=args.seed)
    raw, rows, checks, hashes = [], [], {}, {}
    order = np.random.default_rng(733 + args.order_offset + index).permutation(args.settings).tolist()
    for pos, setting in enumerate(order + order[::-1]):
        cmd = [str(args.binary.resolve()), str(args.device), str(m), str(n), str(tmp), str(out),
               '--plan', 'legacy', '--compute-u', 'on', '--compute-vt', 'on', '--basis-product', 'fp32',
               '--repeat', str(args.samples + 1)]
        if setting != 'default':
            cmd += ['--fp16-sweeps', setting]
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode
        if rc not in (0, 2):
            raise RuntimeError(f'Failed solve {cmd}')
        d = json.loads((out / 'metrics.json').read_text())
        if len(d['runs']) != args.samples + 1 or d['basis_product'] != 'fp32':
            raise RuntimeError('Unexpected measurement configuration')
        q = d['fp16_sweeps']
        if setting.isdigit() and int(setting) != q:
            raise RuntimeError(f'Expected {setting} sweeps, got {q}')
        digest = hashlib.sha256((out / 'sigma.bin').read_bytes()).hexdigest()[:16]
        if setting not in checks:
            checks[setting] = accuracy(a, ref, out)
            hashes[setting] = digest
        elif digest != hashes[setting]:
            raise RuntimeError(f'Spectrum changed during replay at {base} setting={setting}')
        for rep, r in enumerate(d['runs'][1:], 1):
            values = stages(r)
            if r['stage1_sweeps'] != q or bool(q) != (values['fp16'] > 0):
                raise RuntimeError('Inconsistent FP16 count or device interval')
            raw.append(dict(**base, setting=setting, order=pos, rep=rep, fp16_sweeps=q,
                            fp32_sweeps=r['stage3_sweeps'], ok=int(rc == 0 and r['stage3_converged']),
                            fp16_converged=int(r['stage1_converged']), active_end=r['stage1_active_pairs'],
                            steps=len(r['projections']), **values, score=d['fp16_score'],
                            policy_ms=d['fp16_policy_ms'], digest=digest))
    for tag in args.settings:
        group = [r for r in raw if r['setting'] == tag]
        keys = set(base) | {'order', 'rep', 'setting', 'digest'}
        mid = {k: median(r[k] for r in group) for k in group[0] if k not in keys}
        mid['ok'] = min(r['ok'] for r in group)
        rows.append(dict(**base, setting=tag, **mid, digest=hashes[tag], **checks[tag]))
    for row in rows:
        match = str(int(row['fp16_sweeps']))
        if match in hashes and hashes[match] != row['digest']:
            raise RuntimeError(f'Spectrum disagrees with the chosen fixed count at {base}')
    return raw, rows


def write(path, data):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--order-offset', type=int, default=0, help='Change only the configuration order')
    parser.add_argument('--samples', type=int, default=2, help='Hot samples per invocation, two passes')
    parser.add_argument('--shapes', nargs='+', default=[f'{m}x{n}' for m, n in SHAPES])
    parser.add_argument('--conditions', nargs='+', type=int, default=[1, 100, 10000, 1000000, 10000000, 0])
    parser.add_argument('--settings', nargs='+', choices=['default', '0', '1', '2', '3', '4', 'auto'],
                        default=['0', '1', '2', '3', '4'])
    parser.add_argument('--output', type=Path, default=Path('fp16_sweep.csv'))
    args = parser.parse_args()
    if args.samples < 1 or min(args.conditions) < 0 or len(set(args.settings)) != len(args.settings):
        parser.error('Use positive sample counts, nonnegative conditions and distinct settings')
    samples = args.output.with_name(args.output.stem + '_samples.csv')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    raw, rows = [], []
    with tempfile.TemporaryDirectory() as temp:
        for i, label in enumerate(args.shapes):
            m, n = map(int, label.lower().split('x'))
            if min(m, n) <= 512 or max(m, n) > 8192:
                parser.error('Use generic shapes with 512 < K <= H <= 8192')
            shape_id = (VALIDATION_SHAPES.index((m, n)) if (m, n) in VALIDATION_SHAPES
                        else len(VALIDATION_SHAPES) + i)
            for j, (c, a) in enumerate(matrices(m, n, args.seed, args.conditions)):
                runs, block = measure(args, Path(temp), a, c, 100 * shape_id + j)
                raw.extend(runs)
                rows.extend(block)
                print(label, c or 'normal', [(r['setting'], round(r['total'], 2),
                      r['fp32_sweeps']) for r in block], flush=True)
                write(args.output, rows)
                write(samples, raw)
    if not all(r['ok'] and r['finite'] and r['sorted'] for r in rows):
        raise SystemExit('Nonconverged, nonfinite or unordered result in the output')


if __name__ == '__main__':
    main()
