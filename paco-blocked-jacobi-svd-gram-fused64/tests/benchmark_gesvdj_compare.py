#!/usr/bin/env python3
"""Run the current Ascend blocked Jacobi SVD for results.csv gesvdj cases.

GPU times are read from the existing CSV's min_ms column. NPU times are the
minimum ACL kernel event after the same number of warmup/repeat runs. The source
GPU input matrices are not included with results.csv, so this runner creates
deterministic dense randomized-Hadamard matrices with the recorded geometric
singular spectrum and case seed.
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

from verify_shape_support import sha256


OUTPUT_FIELDS = [
    'case_id', 'matrix_shape', 'condition_number', 'device',
    'decomposition_time_ms', 'speedup',
]
DEFAULT_TOL = float(np.finfo(np.float32).eps)
CLI_MIN_TOL = 1e-8
HADAMARD_BASIS_LAYERS = 2
ROUNDING_NOISE_EPS = 0.25
GENERATOR_ID = (f'randomized-hadamard-geometric-f32-v3-layers{HADAMARD_BASIS_LAYERS}'
                f'-noise{ROUNDING_NOISE_EPS:g}eps')


def number(row, name, default=None):
    value = row.get(name, '')
    if value is None or str(value).strip() == '':
        return default
    return float(value)


def case_seed(case_id):
    match = re.search(r'(?:^|-)s(\d+)(?:-|$)', str(case_id))
    return int(match.group(1)) if match else 20261127


def select_cases(rows):
    """Keep scalar dense gesvdj rows; batched gesvdj is a different API."""
    return [row for row in rows if row.get('api', '').strip() == 'gesvdj']


def support_reason(row):
    m, n = int(row['m']), int(row['n'])
    if row.get('dtype', '').lower() != 'f32':
        return 'current benchmark runner supports f32 only'
    if row.get('mode', '').lower() != 'econ' or int(row.get('batch', '1')) != 1:
        return 'current benchmark runner supports scalar batch=1 economy SVD only'
    if m < 1 or n < 1 or m > 8192 or n > 8192:
        return f'shape {m}x{n} exceeds current blocked CLI maximum 8192 per dimension'
    if (m & (m - 1)) or (n & (n - 1)):
        return 'current deterministic Hadamard input generator requires power-of-two dimensions'
    tolerance = row.get('tol', 'default').strip().lower()
    if tolerance not in ('', 'default'):
        tol = float(tolerance)
        if not math.isfinite(tol) or tol < CLI_MIN_TOL:
            return f'tolerance {tolerance} is below current CLI tolerance minimum {CLI_MIN_TOL:g}'
        if tol > 1e-2:
            return f'tolerance {tolerance} exceeds current CLI tolerance maximum 1e-2'
    if row.get('spectrum', 'geometric').strip().lower() != 'geometric':
        return f"unsupported spectrum {row.get('spectrum')}"
    return ''


def _fwht_axis_inplace(matrix, axis):
    length = matrix.shape[axis]
    if length & (length - 1):
        raise ValueError('randomized-Hadamard generator requires power-of-two dimensions')
    half = 1
    if axis == 0:
        while half < length:
            view = matrix.reshape(length // (2 * half), 2, half, matrix.shape[1])
            left, right = view[:, 0].copy(), view[:, 1].copy()
            view[:, 0] = left + right
            view[:, 1] = left - right
            half *= 2
    elif axis == 1:
        while half < length:
            view = matrix.reshape(matrix.shape[0], length // (2 * half), 2, half)
            left, right = view[:, :, 0].copy(), view[:, :, 1].copy()
            view[:, :, 0] = left + right
            view[:, :, 1] = left - right
            half *= 2
    else:
        raise ValueError(f'unsupported matrix axis {axis}')
    matrix *= np.float32(1.0 / math.sqrt(length))


def build_matrix(m, n, kappa, seed):
    """Dense f32 matrix with seeded, geometric singular spectrum.

    Repeated normalized randomized Walsh-Hadamard transforms provide dense,
    Haar-like orthogonal singular vectors without an O(n^3) host SVD/QR. A
    small seeded f32 perturbation models rounding in generated GPU test
    matrices; without it, the kappa=1 Hadamard case is atypically exact.
    """
    m, n = int(m), int(n)
    if m & (m - 1) or n & (n - 1):
        raise ValueError('the current results.csv gesvdj shapes must be powers of two')
    if not math.isfinite(float(kappa)) or float(kappa) < 1:
        raise ValueError(f'invalid condition number: {kappa}')
    rng = np.random.default_rng(int(seed))
    rank = min(m, n)
    row_index = rng.permutation(m)[:rank]
    col_index = rng.permutation(n)[:rank]
    singular = np.geomspace(1.0, 1.0 / float(kappa), rank).astype(np.float32)
    matrix = np.zeros((m, n), dtype=np.float32)
    matrix[row_index, col_index] = singular
    signs = np.array([-1.0, 1.0], dtype=np.float32)
    for _ in range(HADAMARD_BASIS_LAYERS):
        row_index = rng.permutation(m)
        matrix[:] = matrix[row_index, :]
        matrix *= rng.choice(signs, size=m)[:, None]
        _fwht_axis_inplace(matrix, 0)
        col_index = rng.permutation(n)
        matrix[:] = matrix[:, col_index]
        matrix *= rng.choice(signs, size=n)[None, :]
        _fwht_axis_inplace(matrix, 1)
    noise = rng.standard_normal(matrix.shape, dtype=np.float32)
    noise *= np.float32(ROUNDING_NOISE_EPS * np.finfo(np.float32).eps)
    matrix += noise
    return matrix


def speedup(gpu_min_ms, npu_min_ms):
    if gpu_min_ms is None or npu_min_ms is None or npu_min_ms <= 0:
        return None
    return float(gpu_min_ms) / float(npu_min_ms)


def measurement_key(row):
    tol = row.get('tol', 'default').strip().lower()
    return (
        int(row['m']), int(row['n']), float(row.get('kappa_eff') or row['kappa_target']),
        case_seed(row.get('case_id', '')), row.get('spectrum', 'geometric').strip().lower(),
        DEFAULT_TOL if tol in ('', 'default') else float(tol),
        int(row.get('max_sweeps') or 100), int(row.get('warmup') or 3),
        int(row.get('repeat') or 10), row.get('mode', 'econ'), GENERATOR_ID,
    )


def load_measurements(path, executable_sha, source_sha):
    if not path.exists():
        return {}
    try:
        record = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}
    if record.get('executable_sha256') != executable_sha or record.get('source_csv_sha256') != source_sha:
        return {}
    return record.get('measurements', {})


def save_outputs(csv_path, detail_path, rows, manifest):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temp_csv = csv_path.with_suffix(csv_path.suffix + '.tmp')
    with temp_csv.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp_csv.replace(csv_path)
    temp_json = detail_path.with_suffix(detail_path.suffix + '.tmp')
    temp_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp_json.replace(detail_path)


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def make_output_rows(case, gpu_ms, npu_ms, npu_converged=True):
    # Keep the observed run time on the NPU row, but do not call an incomplete
    # sweep-cap run a speedup over a completed GPU decomposition.
    ratio = speedup(gpu_ms, npu_ms) if npu_converged else None
    condition = case.get('kappa_eff') or case.get('kappa_target', '')
    common = dict(case_id=case.get('case_id', ''), matrix_shape=f"{case['m']}x{case['n']}",
                  condition_number=condition)
    return [
        dict(**common, device='GPU', decomposition_time_ms=gpu_ms if gpu_ms is not None else '',
             speedup=ratio if ratio is not None else ''),
        dict(**common, device='NPU', decomposition_time_ms=npu_ms if npu_ms is not None else '',
             speedup=ratio if ratio is not None else ''),
    ]


def run_one(case, input_dir, output_dir, exe, device, log_path):
    m, n = int(case['m']), int(case['n'])
    warmup, repeat = int(case.get('warmup') or 3), int(case.get('repeat') or 10)
    tol_raw = case.get('tol', 'default').strip().lower()
    tol = DEFAULT_TOL if tol_raw in ('', 'default') else float(tol_raw)
    max_sweeps = int(case.get('max_sweeps') or 100)
    total_runs = warmup + repeat
    if total_runs > 100:
        raise ValueError(f'warmup+repeat={total_runs} exceeds current CLI maximum 100')
    command = [str(exe.resolve()), str(device), str(m), str(n), '1', '0', str(max_sweeps),
               '--block', 'auto', '--repeat', str(total_runs), '--tol', format(tol, '.17g'),
               '--gram-partials', '--qr', 'auto', '--input-dir', str(input_dir.resolve()),
               '--output-dir', str(output_dir.resolve()), '--compute-u']
    start = time.time()
    process = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    elapsed = time.time() - start
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(process.stdout + process.stderr, encoding='utf-8')
    if process.returncode:
        return dict(command=command, returncode=process.returncode, error=process.stderr[-4000:],
                    elapsed_wall_seconds=elapsed, npu_min_ms=None)
    metrics_path = output_dir / 'metrics.json'
    if not metrics_path.exists():
        return dict(command=command, returncode=0, error='metrics.json missing',
                    elapsed_wall_seconds=elapsed, npu_min_ms=None)
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    samples = [float(value) for value in metrics.get('stream_ms', [])[warmup:]]
    if len(samples) != repeat or not all(math.isfinite(x) and x > 0 for x in samples):
        return dict(command=command, returncode=0, error='invalid post-warmup ACL event samples',
                    elapsed_wall_seconds=elapsed, metrics=metrics, npu_min_ms=None)
    return dict(command=command, returncode=0, error='', elapsed_wall_seconds=elapsed,
                warmup=warmup, repeat=repeat, post_warmup_ms=samples, npu_min_ms=min(samples),
                tolerance=tol, max_sweeps=max_sweeps,
                converged=metrics.get('converged'), sweeps=metrics.get('sweeps'),
                block=metrics.get('block'), qr_preprocess=metrics.get('qr_preprocess'),
                gram_refinement=metrics.get('gram_threshold_refinement'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-csv', type=Path, required=True)
    parser.add_argument('--exe', type=Path, default=Path('build-fused64/jacobi_svd_main'))
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts/gesvdj-compare-20261130'))
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--limit', type=int, help='run only the first N gesvdj rows (validation use)')
    parser.add_argument('--keep-inputs', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    exe = args.exe if args.exe.is_absolute() else root / args.exe
    source = args.results_csv.resolve()
    if not exe.is_file():
        raise FileNotFoundError(exe)
    if not source.is_file():
        raise FileNotFoundError(source)
    source_sha, exe_sha = sha256(source), sha256(exe)
    all_cases = select_cases(read_csv(source))
    cases = all_cases[:args.limit] if args.limit is not None else all_cases
    out_root = args.artifacts if args.artifacts.is_absolute() else root / args.artifacts
    input_root = out_root / 'inputs'
    run_root = out_root / 'runs'
    input_root.mkdir(parents=True, exist_ok=True)
    run_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / 'blocked_vs_gesvdj_min.csv'
    details_path = out_root / 'run-manifest.json'
    prior = load_measurements(details_path, exe_sha, source_sha)
    measurement_records = dict(prior)
    output_rows = []
    case_details = []
    generator = GENERATOR_ID + '; geometric singular values; f32'
    manifest = dict(source_csv=str(source), source_csv_sha256=source_sha,
                    source_rows=len(read_csv(source)), gesvdj_rows=len(all_cases),
                    selected_gesvdj_rows=len(cases), executable=str(exe), executable_sha256=exe_sha,
                    device='Ascend 910B3 logical device 1 / physical device 7',
                    gpu_reference='existing results.csv api=gesvdj min_ms; server has no NVIDIA GPU',
                    input_provenance='Original GPU matrices were not included with results.csv. '
                        'NPU uses deterministic dense randomized-Hadamard matrices matching shape, '
                        'kappa_eff, geometric spectrum, and case seed, plus seeded f32 rounding-scale '
                        'perturbation; this is not a bitwise recreation of the GPU input.',
                    input_generator=generator, npu_timing='minimum ACL kernel event after warmup runs',
                    speedup_definition='GPU min_ms / NPU post-warmup min_ms; >1 means NPU faster',
                    unsupported_cases=[], measurements=measurement_records, cases=case_details)

    for index, case in enumerate(cases, 1):
        case_id = case.get('case_id', f'gesvdj-row-{index}')
        reason = support_reason(case)
        gpu_ms = number(case, 'min_ms')
        npu_ms, result_detail, input_sha = None, None, ''
        if reason:
            manifest['unsupported_cases'].append(dict(case_id=case_id, reason=reason))
            result_detail = dict(status='unsupported', reason=reason)
        elif gpu_ms is None or gpu_ms <= 0:
            reason = 'GPU min_ms missing or nonpositive in source CSV'
            manifest['unsupported_cases'].append(dict(case_id=case_id, reason=reason))
            result_detail = dict(status='missing_gpu_time', reason=reason)
        else:
            key = measurement_key(case)
            cache_key = hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest()
            cached = measurement_records.get(cache_key)
            m, n = int(case['m']), int(case['n'])
            kappa = float(case.get('kappa_eff') or case['kappa_target'])
            seed = case_seed(case_id)
            matrix_key = dict(m=m, n=n, kappa=kappa, seed=seed, spectrum=case.get('spectrum', 'geometric'))
            matrix_hash = hashlib.sha256(json.dumps(matrix_key, sort_keys=True).encode()).hexdigest()[:20]
            input_dir = input_root / matrix_hash
            input_dir.mkdir(parents=True, exist_ok=True)
            input_path = input_dir / 'A_batch.bin'
            if not input_path.exists():
                matrix = build_matrix(m, n, kappa, seed)
                matrix.tofile(input_path)
                del matrix
            input_sha = sha256(input_path)
            if cached is not None and cached.get('input_sha256') == input_sha:
                result_detail = cached['result']
                print(f'[{index}/{len(cases)}] reused {case_id}: NPU min={result_detail.get("npu_min_ms")}', flush=True)
            else:
                safe_id = re.sub(r'[^A-Za-z0-9_.-]+', '_', case_id)[:100]
                output_dir = run_root / safe_id
                if output_dir.exists():
                    shutil.rmtree(output_dir)
                log_path = run_root / f'{safe_id}.log'
                result_detail = run_one(case, input_dir, output_dir, exe, args.device, log_path)
                result_detail.update(status='measured' if result_detail.get('npu_min_ms') is not None else 'failed',
                                     input_sha256=input_sha, matrix_generator=generator)
                measurement_records[cache_key] = dict(input_sha256=input_sha, result=result_detail)
                manifest['measurements'] = measurement_records
                save_outputs(csv_path, details_path, output_rows, manifest)
                print(f'[{index}/{len(cases)}] {case_id}: GPU min={gpu_ms} ms, '
                      f'NPU min={result_detail.get("npu_min_ms")} ms, status={result_detail["status"]}', flush=True)
                if output_dir.exists():
                    shutil.rmtree(output_dir)
            npu_ms = result_detail.get('npu_min_ms')
        case_key = hashlib.sha256(json.dumps(measurement_key(case), separators=(',', ':')).encode()).hexdigest()
        recorded = measurement_records.get(case_key, {}).get('result', {})
        npu_converged = recorded.get('converged') is True
        max_sweeps = int(case.get('max_sweeps') or 100)
        output_rows.extend(make_output_rows(case, gpu_ms, npu_ms, npu_converged))
        case_details.append(dict(case_id=case_id, matrix_shape=f"{case['m']}x{case['n']}",
            condition_number=case.get('kappa_eff') or case.get('kappa_target'), gpu_min_ms=gpu_ms,
            npu_min_ms=npu_ms, status=result_detail.get('status'),
            reason=result_detail.get('reason', ''), input_sha256=input_sha,
            converged=recorded.get('converged'), actual_sweeps=recorded.get('sweeps'),
            tolerance=recorded.get('tolerance'), max_sweeps=recorded.get('max_sweeps', max_sweeps),
            complete_decomposition=npu_converged,
            speedup_valid=bool(npu_converged and npu_ms is not None and gpu_ms is not None),
            speedup=speedup(gpu_ms, npu_ms) if npu_converged else None,
            measurement_key=case_key if not reason else ''))
        manifest['measurements'] = measurement_records
        save_outputs(csv_path, details_path, output_rows, manifest)

    manifest['completed'] = len(cases) == len(all_cases)
    manifest['completed_rows'] = len(case_details)
    manifest['measurement_count'] = len(measurement_records)
    save_outputs(csv_path, details_path, output_rows, manifest)
    if not args.keep_inputs and input_root.exists():
        shutil.rmtree(input_root)
    print(json.dumps(dict(csv=str(csv_path), gesvdj_rows=len(all_cases),
                          selected_rows=len(cases), csv_rows=len(output_rows),
                          unsupported=len(manifest['unsupported_cases']),
                          unique_npu_measurements=len(measurement_records)), indent=2), flush=True)


if __name__ == '__main__':
    main()
