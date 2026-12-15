#!/usr/bin/env python3
"""Capture msprof op and separate stage counters for Jacobi SVD."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
from validate_mixed import preflight
from benchmark_fast import sha, TOL

# Only blocked_jacobi_fused kernels match, in ACL launch order.
# The production mixed configuration at 4096 uses four orthogonal iterations.
FLAGS = {
    'base': ('base', 'fp32', 100, ['--preserve-small-vt']),
    'base_fixed': ('base','fp32',8,['--preserve-small-vt','--fixed-sweeps']),
    'fp32_fixed': ('binary','fp32',8,['--preserve-small-vt','--fixed-sweeps']),
    'base16_fixed': ('base', 'fp16', 8, ['--fixed-sweeps']),
    'fp32': ('binary', 'fp32', 100, ['--preserve-small-vt']),
    'plain16_fixed': ('binary','fp16', 8, ['--fp16-plain','--fixed-sweeps']),
    'fp16_fixed': ('binary', 'fp16', 8, ['--fixed-sweeps']),
    'fp16': ('binary','fp16', 100, []),
    'mixed': ('binary','mixed', 100, []),
}


def pipes(info):
    with info.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows)!=1:
        raise ValueError('expected one kernel per OpBasicInfo.csv')
    entry = rows[0]
    pipe = info.with_name(info.name.replace('OpBasicInfo', 'PipeUtilization'))
    with pipe.open(newline='') as f:
        raw = list(csv.DictReader(f))
    if (entry['Block Dim'],entry['Mix Block Dim'],entry['Device Id'])!=('20','40','1'):
        raise ValueError('unexpected topology in '+str(info))
    # Some long traces show an abrupt fall in individual pipe times on the
    # busiest endpoints. Conservatively leave utilization blank above 2^32
    # actor cycles. Retain all raw counters and the task duration unchanged.
    cycles = max(int(r[key]) for r in raw for key in ('aic_total_cycles','aiv_total_cycles')
                 if r[key] not in ('NA','','N/A'))
    reliable = cycles < 2**32
    result = dict(duration_us=float(entry['Task Duration(us)']),max_actor_cycles=cycles,
                  use_pipe_ratios=reliable)
    for key in raw[0]:
        if not key or not key.endswith(('_ratio','_time(us)')):
            continue
        values = [float(r[key]) for r in raw if r[key] not in ('NA','','N/A')]
        if len(values)!=(20 if key.startswith('aic_') else 40):
            raise ValueError('missing '+key+' on one or more endpoints')
        result[key] = (statistics.mean(values) if reliable or key in
                       ('aic_time(us)','aiv_time(us)') else None)
    return result


def counters(profile):
    with profile.open(newline='') as f:
        rows = list(csv.DictReader(f))
    result = {}
    for actor,n in [('aic',20),('aiv',40)]:
        active=[r for r in rows if r['actor']==actor]
        if not active or len(active)%n or len(set((r['rep'],r['sweep'],r['index']) for r in active))!=len(active):
            raise ValueError('incomplete stage counters in '+str(profile))
        total = sum(int(r[actor+'_total_cycles']) for r in active)
        for key in active[0]:
            if key.startswith(actor+'_') and key.endswith('_cycles') and '_total_' not in key:
                result[key.removesuffix('_cycles')+'_fraction'] = sum(int(r[key]) for r in active)/total
        result[actor+'_actors'] = n
        result[actor+'_sweeps'] = len(active)//n
        result[actor+'_total_cycles'] = total
    return result


def gather(root):
    values = {}
    for f in sorted(root.rglob('OpBasicInfo*.csv')):
        values[f.parent.relative_to(root).as_posix()] = pipes(f)
    for f in sorted(root.rglob('stage?_profile.csv')):
        values[f.relative_to(root).as_posix()] = counters(f)
    if not values:
        raise ValueError('no profiling data under '+str(root))
    (root/'profile_summary.json').write_text(json.dumps(values,indent=2,allow_nan=False))
    return values


def mixed_kernel_count(steps, right_refresh):
    # Initial QR, seed, one QR per step, final Jacobi. A tall right refresh
    # additionally runs QR on the right basis and QR on A times that basis.
    return steps+3+2*int(right_refresh)


def capture(args, mode, diag):
    which,precision,cap,extra = FLAGS[mode]
    binary = getattr(args, ('diag_' if diag else '')+which)
    if diag and mode=='base16_fixed' and args.diag_base16:
        binary=args.diag_base16
    if not binary:
        raise ValueError('missing executable for '+mode)
    data = args.input_dir.resolve()
    rows = getattr(args,'rows',args.size)
    if not (args.size<=rows<=8192) or (rows!=args.size and mode!='mixed'):
        raise ValueError('only the mixed profile accepts a tall matrix')
    if (data/'A_batch.bin').stat().st_size != rows*args.size*4:
        raise ValueError('expected a single FP32 matrix matching the requested shape')
    folder = args.out.resolve() / ('internal' if diag else 'msprof') / mode
    folder.mkdir(mode=0o700, exist_ok=False, parents=True)
    steps = 1 if args.size < 512 else 3 if args.size < 2048 or args.size >= 8192 else 4
    count = mixed_kernel_count(steps,rows>args.size) if mode=='mixed' else 1
    if mode=='mixed':
        extra = extra+['--projection-steps',str(steps)]
    if getattr(args, 'pair_schedule', None):
        extra = extra+['--pair-schedule',args.pair_schedule]
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        cmd = [str(binary.resolve()),'1',str(rows),str(args.size),'1','40',str(cap),'--compute-u',
               '--precision',precision,'--input-dir',str(data),'--output-dir',temp]+extra
        if precision!='fp16':
            cmd+=['--tol',TOL]
        else:
            cmd+=['--fp16-tol','0.001']
        if diag:
            cmd+=['--profile-stage3']
        else:
            cmd = ['msprof','op','--aic-metrics=PipeUtilization','--warm-up=0',
                   '--launch-count='+str(count),'--kernel-name=blocked_jacobi_fused',
                   '--output='+str(folder/'op')]+cmd
            if mode=='mixed':
                # Native QR uses pointers inside a descriptor and per-call
                # completion records. Replay the whole ordered ACL pipeline.
                cmd.insert(2,'--replay-mode=application')
        (folder/'command.json').write_text(json.dumps(dict(cmd=cmd,
            binary_sha256=sha(binary),input_sha256=sha(data/'A_batch.bin')),indent=2))
        with (folder/'run.log').open('w') as log:
            preflight(log)
            proc = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=600)
        for f in Path(temp).glob('stage?_profile.csv'):
            shutil.copy2(f,folder/f.name)
        if proc.returncode or not (Path(temp)/'metrics.json').exists():
            raise RuntimeError('inspect '+str(folder/'run.log'))
        shutil.copy2(Path(temp)/'metrics.json',folder/'metrics.json')
        metrics = json.loads((folder/'metrics.json').read_text())
        if getattr(args,'pair_schedule',None):
            path=folder/'command.json'
            record=json.loads(path.read_text())
            record['output_sha256']={f.name:sha(f) for f in Path(temp).glob('*.bin')}
            path.write_text(json.dumps(record,indent=2))
        if not mode.endswith('_fixed') and not metrics['converged']:
            raise RuntimeError('profiling did not converge')
        if diag:
            if not (folder/'stage3_profile.csv').is_file():
                raise RuntimeError('missing stage3 counters')
        else:
            actual = list(folder.rglob('OpBasicInfo*.csv'))
            if len(actual)!=count:
                raise RuntimeError(f'expected {count} kernels, got {len(actual)} under {folder}')
    print('captured',mode,folder,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path)
    p.add_argument('--size',type=int,choices=(4096,8192),default=4096)
    p.add_argument('--pair-schedule',choices=('auto','static','sweep','balanced'))
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--modes',nargs='+',choices=list(FLAGS),default=['fp32','fp16','mixed'])
    p.add_argument('--collect',choices=('op','internal','both','summary'),default='both')
    for key in ('binary','diag-binary','base','diag-base','diag-base16'):
        p.add_argument('--'+key, type=Path)
    args=p.parse_args()
    if args.collect!='summary' and not args.input_dir:
        p.error('--input-dir is required for capture')
    for mode in args.modes:
        if args.collect in ('op','both'):
            capture(args,mode,False)
        if args.collect in ('internal','both'):
            capture(args,mode,True)
    print(len(gather(args.out)), 'profiles checked')


if __name__=='__main__':
    main()
