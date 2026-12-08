#!/usr/bin/env python3
"""Benchmark NPU batch Jacobi against matching results.csv gesvdjBatched cases.

The source CSV contains GPU timings but not the original GPU input tensors.
This runner therefore synthesizes dense FP32 inputs with the same recorded
shape, batch, geometric condition number, tolerance, sweep cap, mode and sort
setting. Power-of-two dimensions use the same randomized-Hadamard matrix
recipe as the scalar comparison runner; 24x24 uses seeded QR bases. Additional
members in each batch use signed row/column permutations of seeded dense bases
and keep the same geometric singular spectrum.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np


DEFAULT_TOL = float(np.finfo(np.float32).eps)
REPEATS = 10
WARMUPS = 3
BASE_COUNT = 16
CHUNK = 512
OUTPUT_FIELDS = [
    'case_id', 'api', 'tol', 'kappa', 'batch', 'shape', 'dtype', 'mode', 'sort',
    'row_prepermutation',
    'max_sweeps', 'gpu_min_ms', 'npu_min_ms', 'speedup_gpu_over_npu',
    'gpu_status', 'npu_converged', 'comparison_valid', 'npu_sweeps',
    'npu_average_sweeps', 'input_sha256', 'npu_device',
]


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def seed_from_case(case_id):
    match = re.search(r'(?:^|-)s(\d+)(?:-|$)', str(case_id))
    return int(match.group(1)) if match else 20261127


def select_cases(rows, include_non_ok=False):
    # Compare every accuracy-qualified GPU row with the default tolerance.
    # Both sort modes are implemented by the NPU host postprocessor.
    cases = [r for r in rows
             if r.get('api', '').strip() == 'gesvdjBatched'
             and (include_non_ok or r.get('status', '').strip() == 'OK')
             and r.get('tol', '').strip().lower() == 'default']
    return sorted(cases, key=lambda r: (float(r['kappa_eff'] or r['kappa_target']),
                                        int(r['batch']), int(r['m']), int(r['n']),
                                        int(r['sort'])))


def fwht_axis_inplace(matrix, axis):
    length = matrix.shape[axis]
    if length & (length - 1):
        raise ValueError('FWHT axis must have power-of-two length')
    half = 1
    if axis == 0:
        while half < length:
            view = matrix.reshape(length // (2 * half), 2, half, matrix.shape[1])
            left, right = view[:, 0].copy(), view[:, 1].copy()
            view[:, 0] = left + right
            view[:, 1] = left - right
            half *= 2
    else:
        while half < length:
            view = matrix.reshape(matrix.shape[0], length // (2 * half), 2, half)
            left, right = view[:, :, 0].copy(), view[:, :, 1].copy()
            view[:, :, 0] = left + right
            view[:, :, 1] = left - right
            half *= 2
    matrix *= np.float32(1.0 / math.sqrt(length))


def build_base(m, n, kappa, seed):
    """Build one dense FP32 matrix with the requested geometric spectrum."""
    rng = np.random.default_rng(int(seed))
    rank = min(m, n)
    singular = np.geomspace(1.0, 1.0 / float(kappa), rank).astype(np.float32)
    if (m & (m - 1)) == 0 and (n & (n - 1)) == 0:
        row_index = rng.permutation(m)[:rank]
        col_index = rng.permutation(n)[:rank]
        matrix = np.zeros((m, n), dtype=np.float32)
        matrix[row_index, col_index] = singular
        signs = np.array([-1.0, 1.0], dtype=np.float32)
        for _ in range(2):
            row_index = rng.permutation(m)
            matrix[:] = matrix[row_index, :]
            matrix *= rng.choice(signs, size=m)[:, None]
            fwht_axis_inplace(matrix, 0)
            col_index = rng.permutation(n)
            matrix[:] = matrix[:, col_index]
            matrix *= rng.choice(signs, size=n)[None, :]
            fwht_axis_inplace(matrix, 1)
    else:
        # 24x24 is not a Hadamard size. Seeded QR supplies dense orthogonal
        # left/right bases with the same requested geometric spectrum.
        left, _ = np.linalg.qr(rng.standard_normal((m, m)))
        right, _ = np.linalg.qr(rng.standard_normal((n, n)))
        matrix = (left[:, :rank] * singular[None, :]) @ right[:, :rank].T
        matrix = matrix.astype(np.float32)
    noise = rng.standard_normal(matrix.shape, dtype=np.float32)
    noise *= np.float32(0.25 * np.finfo(np.float32).eps)
    matrix += noise
    return matrix


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_batch(path, m, n, batch, bases, seed):
    """Write distinct dense matrices via orthogonal row/column permutations."""
    rng = np.random.default_rng(int(seed))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as stream:
        start = 0
        while start < batch:
            count = min(CHUNK, batch - start)
            base_id = rng.integers(0, len(bases), size=count)
            matrices = bases[base_id].copy()
            row_perm = rng.random((count, m)).argsort(axis=1)
            col_perm = rng.random((count, n)).argsort(axis=1)
            matrices = np.take_along_axis(matrices, row_perm[:, :, None], axis=1)
            matrices = np.take_along_axis(matrices, col_perm[:, None, :], axis=2)
            row_sign = (rng.integers(0, 2, size=(count, m), dtype=np.int8) * 2 - 1)
            col_sign = (rng.integers(0, 2, size=(count, n), dtype=np.int8) * 2 - 1)
            matrices *= row_sign[:, :, None].astype(np.float32)
            matrices *= col_sign[:, None, :].astype(np.float32)
            stream.write(matrices.tobytes(order='C'))
            start += count


def run_case(case, args, base_cache, root):
    m, n, batch = int(case['m']), int(case['n']), int(case['batch'])
    kappa = float(case.get('kappa_eff') or case['kappa_target'])
    seed = seed_from_case(case.get('case_id', ''))
    base_key = (m, n, kappa, seed)
    if base_key not in base_cache:
        bases = [build_base(m, n, kappa, seed + 997 * i) for i in range(BASE_COUNT)]
        base_cache[base_key] = np.stack(bases)
    bases = base_cache[base_key]
    input_seed = seed + m * 1009 + n * 101 + int(round(math.log10(kappa) * 1000))
    safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', case['case_id'])[:100]
    input_dir, output_dir = root / 'inputs' / safe, root / 'runs' / safe
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = input_dir / 'A_batch.bin'
    write_batch(input_path, m, n, batch, bases, input_seed)
    input_hash = sha256(input_path)
    tol = DEFAULT_TOL if case.get('tol', 'default').strip().lower() in ('', 'default') else float(case['tol'])
    warmup, repeat = int(case.get('warmup') or WARMUPS), int(case.get('repeat') or REPEATS)
    # Align with the source CSV's recorded 3 warmups / 10 timed repeats.
    warmup, repeat = WARMUPS, REPEATS
    command = [str(args.exe), str(m), str(n), str(batch), '--device', str(args.device),
               '--block', '16', '--max-sweeps', str(int(case.get('max_sweeps') or 100)),
               '--tol', format(tol, '.17g'), '--repeat', str(warmup + repeat),
               '--compute-q', '--input-dir', str(input_dir), '--output-dir', str(output_dir)]
    if args.no_row_permutation:
        command.append('--no-row-permutation')
    if case.get('sort', '1').strip() == '0':
        command.append('--no-sort')
    started = time.time()
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        elapsed = time.time() - started
        log_path = root / 'logs' / f'{safe}.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(proc.stdout + proc.stderr, encoding='utf-8')
        result = dict(command=command, returncode=proc.returncode, elapsed_wall_seconds=elapsed,
                      input_sha256=input_hash, input_bytes=input_path.stat().st_size,
                      generator='seeded randomized-Hadamard geometric FP32; 24x24 uses seeded QR; '
                                '16 dense bases with signed row/column permutations',
                      warmup=warmup, repeat=repeat, tolerance=tol,
                      max_sweeps=int(case.get('max_sweeps') or 100), error='')
        if proc.returncode:
            result['status'] = 'failed'
            result['error'] = proc.stderr[-4000:]
        else:
            metrics_path = output_dir / 'metrics.json'
            metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
            samples = [float(x) for x in metrics.get('stream_ms', [])]
            timed = samples[warmup:]
            if len(timed) != repeat or not all(math.isfinite(x) and x > 0 for x in timed):
                result.update(status='invalid_timing', error='wrong number of finite post-warmup samples')
            else:
                result.update(status='measured', npu_min_ms=min(timed), post_warmup_ms=timed,
                              converged=metrics.get('converged'), sweeps=metrics.get('sweeps'),
                              average_sweeps=metrics.get('average_sweeps'),
                              phase_cycles=metrics.get('phase_cycles'),
                              row_permutation_enabled=metrics.get('row_permutation_enabled'),
                              l2_plan=metrics.get('l2_plan'), compute_q=metrics.get('compute_q'),
                              schedule=metrics.get('schedule'))
            (root / 'metrics').mkdir(parents=True, exist_ok=True)
            shutil.copy2(metrics_path, root / 'metrics' / f'{safe}.metrics.json')
    except subprocess.TimeoutExpired as exc:
        elapsed = time.time() - started
        result = dict(status='timeout', returncode=None, elapsed_wall_seconds=elapsed,
                      input_sha256=input_hash, command=command, error=str(exc))
    finally:
        shutil.rmtree(input_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-csv', type=Path, required=True)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--timeout', type=int, default=3600)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--case-id', action='append', default=[])
    parser.add_argument('--include-non-ok', action='store_true',
                        help='allow explicitly selected GPU cases whose source status is not OK')
    parser.add_argument('--no-row-permutation', action='store_true',
                        help='disable the algorithmic row-norm pre-permutation')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    source = args.source_csv.resolve()
    args.exe = args.exe.resolve()
    root = args.artifacts.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(source)
    cases = select_cases(read_csv(source), args.include_non_ok)
    if args.case_id:
        wanted = set(args.case_id)
        cases = [case for case in cases if case.get('case_id') in wanted]
        missing = wanted - {case.get('case_id') for case in cases}
        if missing:
            raise ValueError(f'unknown or unsupported case ids: {sorted(missing)}')
    if args.limit is not None:
        cases = cases[:args.limit]
    print(json.dumps({'source_sha256': source_hash, 'selected_cases': len(cases),
                      'case_ids': [r['case_id'] for r in cases]}, indent=2), flush=True)
    if args.dry_run:
        return
    base_cache, measurement_rows, details = {}, [], []
    for index, case in enumerate(cases, 1):
        print(f'[{index}/{len(cases)}] start {case["case_id"]}', flush=True)
        detail = run_case(case, args, base_cache, root)
        m, n, batch = int(case['m']), int(case['n']), int(case['batch'])
        gpu_ms = float(case['min_ms']) if case.get('min_ms') else None
        npu_ms = detail.get('npu_min_ms')
        ratio = gpu_ms / npu_ms if gpu_ms and npu_ms and npu_ms > 0 else None
        npu_ok = detail.get('converged') is True
        gpu_status = case.get('status', '')
        comparison_valid = bool(gpu_status == 'OK' and npu_ok and ratio is not None)
        row = {
            'case_id': case['case_id'], 'api': case['api'], 'tol': case.get('tol', 'default'),
            'kappa': case.get('kappa_eff') or case.get('kappa_target'),
            'batch': batch, 'shape': f'{m}x{n}', 'dtype': case.get('dtype', ''),
            'mode': case.get('mode', ''), 'sort': case.get('sort', ''),
            'row_prepermutation': bool(detail.get('row_permutation_enabled')),
            'max_sweeps': case.get('max_sweeps', ''), 'gpu_min_ms': gpu_ms,
            'npu_min_ms': npu_ms, 'speedup_gpu_over_npu': ratio,
            'gpu_status': gpu_status, 'npu_converged': npu_ok,
            'comparison_valid': comparison_valid, 'npu_sweeps': detail.get('sweeps'),
            'npu_average_sweeps': detail.get('average_sweeps'),
            'input_sha256': detail.get('input_sha256', ''), 'npu_device': args.device,
        }
        measurement_rows.append(row)
        details.append(dict(case=dict(case), result=detail, comparison=row))
        with (root / 'comparison_raw.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            writer.writerows(measurement_rows)
        manifest = {
            'source_csv': str(source), 'source_csv_sha256': source_hash,
            'source_api': 'gesvdjBatched', 'selected_status': 'OK',
            'selected_tolerance': 'default', 'selected_sort': '0 and 1',
            'npu_executable': str(args.exe), 'npu_device': args.device,
            'npu_executable_sha256': sha256(args.exe),
            'input_provenance': 'results.csv does not contain original GPU tensors; '
                'NPU inputs match recorded FP32 shape/batch/geometric kappa/tol/sweep/mode/sort '
                'conditions but are deterministic synthetic matrices, not bitwise GPU inputs',
            'input_generator': 'randomized-Hadamard geometric FP32 with 0.25eps perturbation for '
                'power-of-two dimensions; seeded QR bases for 24x24; 16 dense bases plus '
                'signed row/column permutations per batch member',
            'timing': 'minimum of 10 ACL stream-event samples after 3 warmups; '
                'GPU time is source results.csv min_ms',
            'speedup_definition': 'GPU min_ms / NPU min_ms; raw ratio retained when a '
                'numerical status fails, comparison_valid identifies both-OK cases',
            'cases': details,
        }
        (root / 'run-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'case_id': case['case_id'], 'gpu_min_ms': gpu_ms,
                          'npu_min_ms': npu_ms, 'speedup': ratio,
                          'gpu_status': gpu_status, 'npu_converged': npu_ok,
                          'run_status': detail.get('status')}, separators=(',', ':')), flush=True)
    print(json.dumps({'completed': len(measurement_rows), 'csv': str(root / 'comparison_raw.csv'),
                      'manifest': str(root / 'run-manifest.json')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
