#!/usr/bin/env python3
"""Collect all kernel launches of one mixed solve by replaying the whole program."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from benchmark_fast import sha, TOL
from validate_mixed import preflight


def extract(raw,out):
    facts=[]
    for info in sorted(raw.rglob('OpBasicInfo*.csv')):
        with info.open() as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=1:
            raise ValueError('expected one operation per record')
        r=rows[0]
        code=info.stem.removeprefix('OpBasicInfo_')
        dest=out/'raw'/code
        dest.mkdir(parents=True,exist_ok=False)
        shutil.copyfile(info,dest/'OpBasicInfo.csv')
        pipe=info.with_name(info.name.replace('OpBasicInfo','PipeUtilization'))
        if pipe.exists():
            shutil.copyfile(pipe,dest/'PipeUtilization.csv')
        facts.append(dict(record=code,op=r['Op Name'],kind=r['Op Type'],
                          duration_us=float(r['Task Duration(us)']),
                          block_dim=r['Block Dim'],mix_dim=r['Mix Block Dim']))
    if not facts:
        raise ValueError('no profiler results')
    facts.sort(key=lambda r:r['record'])
    with (out/'ops.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(facts[0]))
        w.writeheader()
        w.writerows(facts)
    return facts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','out','input-dir'):
        p.add_argument('--'+name,required=True,type=Path)
    args=p.parse_args()
    data=args.input_dir.resolve()
    if (data/'A_batch.bin').stat().st_size!=4096**2*4:
        p.error('expected one FP32 4096 square matrix')
    out=args.out.resolve()
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    keep=out/'evidence'
    keep.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as temp:
        cmd=['msprof','op','--replay-mode=application','--aic-metrics=PipeUtilization',
             '--launch-count=100','--warm-up=0','--kill=off','--output='+str(out/'op'),
             str(args.binary.resolve()),'1','4096','4096','1','40','100','--compute-u',
             '--precision','mixed','--tol',TOL,'--input-dir',str(data),'--output-dir',temp]
        record=dict(cmd=cmd,binary_sha256=sha(args.binary),input_sha256=sha(data/'A_batch.bin'))
        (keep/'command.json').write_text(json.dumps(record,indent=2))
        with (out/'run.log').open('w') as f:
            preflight(f)
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=900)
        if not (Path(temp)/'metrics.json').is_file():
            raise RuntimeError('msprof op produced no metrics, inspect '+str(out/'run.log'))
        j=json.loads((Path(temp)/'metrics.json').read_text())
        if not j['converged'] or not j['accurate_tail']:
            raise ValueError('mixed run incomplete')
        (keep/'metrics.json').write_text(json.dumps(j,indent=2))
    rows=extract(out/'op',keep)
    print('kernels',len(rows),'sum of profiled kernel durations (us)',
          sum(r['duration_us'] for r in rows))


if __name__=='__main__':
    main()
