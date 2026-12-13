#!/usr/bin/env python3
"""Merge verified comparison campaigns without copying matrix payloads or telemetry."""
import argparse
import csv
import json
from pathlib import Path
import statistics
from collections import defaultdict

GATES = ['rel_s','recon','orth_u','orth_v']
FIELDS = ['case','n','kappa','mode','status','low_sweeps','sweeps','cold_ms','warm_ms',
          'median_ms','min_ms','max_ms','refresh_ms',*GATES,'qa_b_rot','max_relative_s',
          'sigma_min_relative','tail_1pct_max_relative','sigma_min_ref','sigma_min']
MODES = ['original','fp32','fp32_iter','original16','fp16','qns_single','qns',
         'vlow16','vlow','seedless','mixed_fast','mixed','original_fixed','fp32_fixed',
         'original16_fixed','plain16_fixed','fp16_fixed']
STAGES = ['stage1_sort_ms','stage1_sort_qr_ms','stage1_qr1_ms','stage1_seed_ms',
          'stage1_fp16_ms','stage2_ms','refresh_ms','stage2_ns_ms','stage2_b0_ms',
          'stage2_w_ms','stage2_qr2_ms','stage2_b_ms','stage3_fp32_ms','stage3_finalize_ms',
          'qr_prepare_ms','jacobi_ms','recovery_ms','operator_wall_ms']


def dump_csv(out, fields, rows):
    with out.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def merge(roots, out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    times=[]
    inputs={}
    binaries={}
    grouped=defaultdict(dict)
    for root in roots:
        results=json.loads((root/'results.json').read_text())
        if not results:
            raise ValueError('empty campaign '+str(root))
        for r in results:
            case,mode=r['case'],r['mode']
            if mode in grouped[case]:
                raise ValueError('duplicate result '+case+' '+mode)
            identity={k:r[k] for k in ['n','kappa','input_sha256','ref_sha256']}
            if inputs.setdefault(case,identity)!=identity:
                raise ValueError('input or reference changed for '+case)
            which='qns' if mode.startswith('qns') else (
                'vlow' if mode.startswith(('original','vlow')) else 'binary')
            if binaries.setdefault(which,r['binary_sha256'])!=r['binary_sha256']:
                raise ValueError('different executables for '+which)
            files=root/case/mode
            j=json.loads((files/'metrics.json').read_text())
            if j['stream_ms']!=r['stream_ms']:
                raise ValueError('timing mismatch '+case+' '+mode)
            if r['status']=='passed':
                if (not r['converged'] or any(not 0<=r[k]<1e-5 for k in GATES+['qa_b_rot'])
                    or (mode=='mixed' and not 0<=r['max_relative_s']<1e-5)):
                    raise ValueError('invalid pass '+case+' '+mode)
            warm=j['stream_ms'][1:]
            if warm and statistics.mean(warm)!=r['warm_ms']:
                raise ValueError('inconsistent mean')
            r.update(cold_ms=j['stream_ms'][0],min_ms=min(warm,default=None),
                     max_ms=max(warm,default=None))
            stage=dict(case=case,mode=mode,warm_ms=r['warm_ms'])
            for key in STAGES:
                if key in j and isinstance(j[key],list):
                    samples=j[key][1:]
                else:
                    samples=[run[key] for run in j.get('runs',[])[1:] if key in run]
                if samples:
                    stage[key]=statistics.mean(samples)
            times.append(stage)
            if 'refresh_ms' in stage:
                r['refresh_ms']=stage['refresh_ms']
            grouped[case][mode]=r
            raw=out/'raw'/case
            raw.mkdir(parents=True,exist_ok=True)
            (raw/(mode+'.json')).write_text(json.dumps(
                dict(record=r,metrics=j),indent=2,allow_nan=False)+'\n')
            rows.append(r)
    def key(row):
        return inputs[row['case']]['n'],row['case'],MODES.index(row['mode'])
    dump_csv(out/'summary.csv',FIELDS,sorted(rows,key=key))
    dump_csv(out/'stages.csv',['case','mode','warm_ms',*STAGES],sorted(times,key=key))
    results=[]
    for case in sorted(grouped,key=lambda x:(inputs[x]['n'],x)):
        group=grouped[case]
        for new,old in [('fp32','original'),('fp32_iter','original'),
                        ('fp32_fixed','original_fixed'),('plain16_fixed','original16_fixed'),
                        ('fp16_fixed','original16_fixed'),('fp16','original16'),
                        ('mixed','mixed_fast')]+[
                (new,old) for new in ('mixed','mixed_fast') for old in
                ('original','fp32','fp32_iter','qns','qns_single','vlow','vlow16','seedless')]:
            if old not in group or new not in group:
                continue
            a,b=group[old],group[new]
            kind='fixed' if old.endswith('_fixed') else 'fp16_converged' if old=='original16' else 'passed'
            speed=None
            if a['status']==b['status']==kind and a['warm_ms'] and b['warm_ms']:
                if len(a['stream_ms'])!=len(b['stream_ms']) or a['cmd'][6]!=b['cmd'][6]:
                    raise ValueError('repeat or sweep caps differ: '+case+' '+old+' '+new)
                def threshold(cmd):
                    for option in ('--tol','--fp16-tol'):
                        if option in cmd:
                            return float(cmd[cmd.index(option)+1])
                    return None
                if threshold(a['cmd'])!=threshold(b['cmd']):
                    raise ValueError('different tolerances: '+case+' '+old+' '+new)
                speed=a['warm_ms']/b['warm_ms']
            results.append(dict(case=case,baseline=old,mode=new,baseline_status=a['status'],
                status=b['status'],baseline_ms=a['warm_ms'],warm_ms=b['warm_ms'],speedup=speed))
    dump_csv(out/'speedups.csv',['case','baseline','mode','baseline_status','status','baseline_ms',
                                  'warm_ms','speedup'],results)
    (out/'manifest.json').write_text(json.dumps(dict(binaries=binaries,inputs=inputs),
                                              indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(len(rows),'measurements,',len(inputs),'unique inputs')
    for mode in MODES:
        measurements=[r for r in rows if r['mode']==mode]
        if measurements:
            print(mode,len(measurements),sorted(set(r['status'] for r in measurements)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('roots',type=Path,nargs='+')
    args=parser.parse_args()
    merge(args.roots,args.out)
