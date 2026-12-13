#!/usr/bin/env python3
"""Make a compact one-row-per-input table across independent solver builds."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def load(directory):
    with (directory/'summary.csv').open(newline='',encoding='utf-8') as f:
        table=list(csv.DictReader(f))
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    data={}
    for r in table:
        key=(r['case'],r['mode'])
        if key in data:
            raise ValueError('duplicate '+str(key))
        data[key]=r
    return manifest,data


def build(primary,alternate):
    mf,a=load(primary)
    other,b=load(alternate)
    for case,data in other['inputs'].items():
        if mf['inputs'][case]!=data:
            raise ValueError('different matrix or FP64 reference for '+case)
    modes=['original','fp32','original16','fp16','mixed','float','mixed_fast',
           'qns_single','qns','vlow16','vlow','fp32_iter','seedless']
    keys=['case','n','kappa']
    for name in modes:
        keys.extend(name+'_'+field for field in ('status','ms','sweeps','max_relative_s'))
    keys.extend(['original_over_mixed','fp32_over_mixed','original_over_float',
                 'original_over_fp32','original16_over_fp16'])
    output=[]
    for case in sorted(mf['inputs'],key=lambda c:(mf['inputs'][c]['n'],c)):
        info=mf['inputs'][case]
        row=dict(case=case,n=info['n'],kappa=info['kappa'])
        for name in modes:
            r=b.get((case,'mixed')) if name=='float' else a.get((case,name))
            if not r:
                continue
            for k in ('status','sweeps','max_relative_s'):
                row[name+'_'+k]=r[k]
            if r['status'] in ('passed','fp16_converged'):
                row[name+'_ms']=r['warm_ms']
        for x,y in [('original','mixed'),('fp32','mixed'),('original','float'),
                    ('original','fp32'),('original16','fp16')]:
            if row.get(x+'_ms') and row.get(y+'_ms'):
                row[x+'_over_'+y]=float(row[x+'_ms'])/float(row[y+'_ms'])
        output.append(row)
    return keys,output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('primary',type=Path)
    p.add_argument('alternate',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    fields,table=build(args.primary,args.alternate)
    with args.out.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(table)
    for prefix in [('kappa','clustered'),('haar',),('gaussian','dct_k100')]:
        print(' + '.join(prefix))
        for metric in fields:
            if '_over_' in metric:
                ratios=[r[metric] for r in table if r['case'].startswith(prefix) and metric in r]
                if ratios:
                    print(' ',metric,'pairs',len(ratios),'min/median/max',
                          '%.3f %.3f %.3f'%(min(ratios),statistics.median(ratios),max(ratios)))


if __name__=='__main__':
    main()
