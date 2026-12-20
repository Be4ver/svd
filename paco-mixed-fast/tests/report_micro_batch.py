#!/usr/bin/env python3
"""Join same-build batch and single-matrix device runs to the supplied GPU CSV."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timed_mode(record, mode):
    meta = record['identity']
    measured = record['modes'][mode]
    run = measured['metrics']
    row = record['source']
    n, b = int(row['n']), int(row['batch'])
    vectors = mode == 'withU'
    require(run['precision'] == 'mixed' and run['converged'] and
            run['rows'] == run['cols'] == n and run['batch'] == b and
            run['compute_u'] == run['compute_vt'] == vectors and
            run['b_rows'] == 0 and run['device_resident'], 'different output path')
    times = run['stream_ms']
    warmups, hot = meta['warmups'], meta['hot']
    samples = run['runs']
    require(warmups >= 1 and hot > 0 and len(times) == len(samples) == warmups + hot and
            all(math.isfinite(t) and t > 0 and sample['total_stream_ms'] == t and
                sample['converged_matrices'] == b and sample['stage3_converged']
                for t, sample in zip(times, samples)), 'missing or failed device sample')
    ms = median(times[warmups:])
    gpu = float(row['time_'+mode+'_ms'])
    require(ms == measured['median_ms'] and math.isfinite(gpu) and gpu > 0,
            'inconsistent timing')
    return ms, gpu / ms


def result(record):
    modes = record['modes']
    require(modes['withU']['output_sha256']['sigma.bin'] ==
            modes['noU']['output_sha256']['sigma.bin'], 'sigma differs by mode')
    fields = {}
    for mode in ('withU', 'noU'):
        ms, ratio = timed_mode(record, mode)
        fields[mode+'_ms'] = ms
        fields[mode+'_speedup'] = ratio
    err = modes['withU']['accuracy']
    for k in ('s_mean', 's_max', 'smin_rel_max', 'u_mean', 'u_max',
              'reconstruction_max', 'u_orth_max', 'vt_orth_max'):
        require(math.isfinite(err[k]) and err[k] >= 0, 'bad error '+k)
        fields[k] = err[k]
    fields['input_sha256'] = record['input_sha256']
    fields['worker_sha256'] = record['identity']['worker']
    return {'mixed_'+k: v for k, v in fields.items()}


def aspect_result(record, cfg):
    """Validate one original batch=1 --preset aspect run before displaying its times."""
    row = record['source_row']
    m, n = int(row['m']), int(row['n'])
    require(row['batch'] == '1' and 'diagnostic_seed' not in row and
            set(record['variants']) == {'aspect'}, 'expected one original batch=1 run')
    modes = record['variants']['aspect']
    require(set(modes) == {'withU', 'noU'}, 'expected both output modes')
    fields = {}
    for mode in ('withU', 'noU'):
        t = modes[mode]
        meta = t['metrics']
        vectors = mode == 'withU'
        files = {'sigma.bin'}
        if vectors:
            files.update({'Q.bin', 'Vt.bin', 'Q_order.bin'})
        require(set(t['output_sha256']) == files and meta['precision'] == 'mixed' and
                meta['preset'] == 'aspect' and meta['device_resident'] and
                (meta['rows'], meta['cols'], meta['batch']) == (m, n, 1) and
                meta['compute_u'] == meta['compute_vt'] == vectors and meta['b_rows'] == 0 and
                meta['qr_preprocess'] and not meta['qr_row_norm_order'] and
                meta['converged'] and meta['accurate_tail'] and not meta.get('fixed_sweeps', False)
                and math.isclose(meta['tolerance'], 2.5 * 2**-23, rel_tol=1e-7),
                'unexpected aspect settings')
        runs = meta['runs']
        times = [r['total_stream_ms'] for r in runs]
        require(len(times) == cfg['hot'] + 1 and all(
                r['stage3_converged'] and math.isfinite(x) and x > 0 and
                r['stage3_sweeps'] > meta.get('band_sweeps', 0) for r, x in zip(runs, times)),
                'missing or failed aspect event')
        require(len({(r['stage1_sweeps'], r['stage3_sweeps'], r.get('guarded_qr_status', 0),
                      r.get('refined_tail_rows', 0)) for r in runs}) == 1, 'inconsistent repeats')
        ms = median(times[1:])
        gpu = float(row['time_'+mode+'_ms'])
        require(ms == t['device_ms'] and math.isfinite(gpu) and gpu > 0, 'inconsistent timing')
        fields[mode+'_ms'] = ms
        fields[mode+'_speedup'] = gpu / ms
    delta = modes['noU']['sigma_mode_rel']
    exact = modes['withU']['output_sha256']['sigma.bin'] == modes['noU']['output_sha256']['sigma.bin']
    require(0 <= delta <= 1e-5 and (not exact or delta == 0), 'sigma mismatch')
    err = modes['withU']['accuracy']
    require(0 <= err['probe_residual'] <= 5e-5, 'invalid probe')
    fields['probe_residual'] = err['probe_residual']
    fields['fp64_reference'] = int('s_max' in err)
    if (cfg['reference'] == 'all' or (cfg['reference'] == 'small' and n <= 64) or
            int(row['case_id']) in cfg.get('reference_ids', [])):
        require(fields['fp64_reference'], 'missing FP64 reference')
    if fields['fp64_reference']:
        require(err['s_max'] <= 1e-3 and not err.get('uv_sign_mismatches') and all(
                err[k] <= 5e-5 for k in ('reconstruction', 'u_orth', 'v_orth')), 'failed FP64 checks')
        for key, name in [('s_mean','s_mean'), ('s_max','s_max'), ('u_mean','u_mean'),
                          ('u_max','u_max'), ('s_tail_error','smin_rel_max'),
                          ('reconstruction','reconstruction_max'), ('u_orth','u_orth_max'),
                          ('v_orth','vt_orth_max')]:
            require(math.isfinite(err[key]) and err[key] >= 0, 'invalid error '+key)
            fields[name] = err[key]
    fields['input_sha256'] = record['input_sha256']
    fields['worker_sha256'] = cfg['worker']
    return {'mixed_'+k: v for k, v in fields.items()}


def merge(rows, records, aspect_runs=(), *, batch_one=False, require_complete=False):
    source = {r['case_id']: r for r in rows}
    require(len(source) == len(rows), 'duplicate CSV case_id')
    identity = None
    added = {}

    def match(item):
        i = item['case_id']
        require(i not in added and i in source, 'duplicate or unknown case '+i)
        # Original GPU fields must agree even when the new CSV also contains legacy NPU fields.
        for key in ('m', 'n', 'batch', 'seed', 'cond', 'dtype', 'suite',
                    'time_withU_ms', 'time_noU_ms'):
            require(item[key] == source[i][key], 'source changed: '+i+' '+key)
        return i

    for record in records:
        cfg = record['identity']
        if identity is None:
            identity = cfg
        require(cfg == identity and not cfg['edges'] and not cfg['mid'],
                'expected one build and original-grid inputs')
        item = record['source']
        require(item['suite'] == 'batch', 'expected batch suite')
        i = match(item)
        added[i] = result(record)
        added[i]['mixed_fp64_reference'] = 1
    for cfg, trials in aspect_runs:
        if identity is None:
            identity = cfg
        require(not identity.get('sort_rows') and
                all(cfg[key] == identity[key] for key in ('worker', 'generator', 'hot')) and
                cfg['common_seed'] is None and cfg['variants'] == {'aspect': ['--preset', 'aspect']}
                and cfg['modes'] == ['withU', 'noU'] and cfg['hot'] > 0,
                'expected the same worker, input generator and timing settings')
        before = len(added)
        for record in trials:
            i = match(record['source_row'])
            added[i] = aspect_result(record, cfg)
        require(len(added) > before, 'empty aspect run')
    # A batch=1 input can belong to either suite. Validate all supplied
    # records before selecting rows so mismatched builds never pass silently.
    if batch_one:
        rows = [r for r in rows if int(r['batch']) == 1]
        added = {i: item for i, item in added.items() if int(source[i]['batch']) == 1}
    require(added, 'no matching measurements in the selected rows')
    if require_complete:
        missing = [r['case_id'] for r in rows if r['case_id'] not in added]
        require(not missing, f'{len(missing)} unmeasured rows, first case IDs {missing[:5]}')
    keys = list(dict.fromkeys(k for item in added.values() for k in item))
    require(not set(keys).intersection(rows[0]), 'mixed fields already exist')
    return [dict(r, **added.get(r['case_id'], {})) for r in rows], keys, len(added)


def read_records(path):
    with gzip.open(path, 'rt', encoding='utf-8') as records:
        for line in records:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('csv', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--samples', type=Path, help='benchmark_micro_batch samples.jsonl.gz')
    parser.add_argument('--aspect-runs', nargs='+', type=Path,
                        help='non-overlapping benchmark_aspect output directories')
    parser.add_argument('--batch-one', action='store_true',
                        help='emit batch=1 rows from both source suites in original order')
    parser.add_argument('--require-complete', action='store_true',
                        help='fail before writing if any selected row lacks a measurement')
    args = parser.parse_args()
    if not args.samples and not args.aspect_runs:
        parser.error('supply --samples or --aspect-runs')
    with args.csv.open(encoding='utf-8-sig', newline='') as f:
        original = list(csv.DictReader(f))
    batch = read_records(args.samples) if args.samples else ()
    runs = ((json.loads((p/'manifest.json').read_text(encoding='utf-8')),
             read_records(p/'trials.jsonl.gz')) for p in args.aspect_runs or ())
    joined, fields, count = merge(original, batch, runs, batch_one=args.batch_one,
                                   require_complete=args.require_complete)
    with args.out.open('x', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=[*original[0], *fields])
        writer.writeheader()
        writer.writerows(joined)
    print(f'Matched {count} of {len(joined)} rows')


if __name__ == '__main__':
    main()
