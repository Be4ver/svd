#!/usr/bin/env python3
"""Bounded staging of fixed-seed experiments and selected historical cases.

prepare is CPU only. measure checks the exact input and removes it after
the whole paired measurement and FP64 validation have been checkpointed.
Only explicitly selected input sets of up to 3 GiB are accepted.
"""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from balance_guard import matched_group
from benchmark_aspect import OUTPUTS, evaluate, export, get_previous, parse_variant, reference
from benchmark_balance import cases_from_csv, sha
from benchmark_balance_full import Resident


def require(test,message):
    if not test:
        raise ValueError(message)


def records(a):
    if getattr(a,'previous',None):
        require(a.case_ids,'select specific batch-one inputs to stage')
        rows=cases_from_csv(a.csv,a.case_ids)
        require(all(str(int(r['case_id']))==r['case_id'] and int(r['case_id'])>=0
                    and r['suite']=='matrixsize' and int(r['total_bytes'])==4*int(r['m'])*int(r['n'])
                    and int(r['cond_exp']) in (2,4,6,8) for _,r in rows),'invalid known input')
        require(sum(int(r['total_bytes']) for _,r in rows)<=3*1024**3,'staging limit exceeded')
        return rows
    with a.csv.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    chosen=[]
    for r in rows:
        i,m,n,b,e,seed=(int(r[k]) for k in ('case_id','m','n','batch','cond_exp','seed'))
        require(str(i)==r['case_id'] and i>=0 and r['suite']=='supplement' and
                r['dtype']=='float32' and b==1 and 0<=e<=8 and int(r['cond'])==10**e and
                seed>=0 and int(r['total_bytes'])==m*n*4,'invalid diagnostic row')
        tiled=(r.get('status')=='tiled' and m==n and n in (12288,16384))
        require(0<n<=m and (m<=8192 or tiled or
                (m<=32768 and m%64==0 and n%64==0 and 128<=n<=512)),
                'unsupported diagnostic shape')
        if a.case_ids and i not in a.case_ids:
            continue
        chosen.append((f'gen{e}_{m}_{n}_{seed}',dict(r,diagnostic_seed='fixed')))
    ids={r['case_id'] for _,r in chosen}
    require(chosen and len(ids)==len(chosen) and
            (not a.case_ids or len(ids)==len(set(a.case_ids))),'duplicate or missing diagnostic')
    require(sum(int(r['total_bytes']) for _,r in chosen)<=3*1024**3,'staging limit exceeded')
    require(len({r['seed'] for _,r in chosen})==1,'expected one fixed seed')
    return chosen


def staged(a,r):
    folder=a.spool/r['case_id']
    require(not folder.is_symlink() and folder.resolve().parent==a.spool.resolve(),'unsafe stage folder')
    return folder,folder/'A_batch.bin',folder/'input.json'


def verify(a,r,digest):
    folder,path,identity=staged(a,r)
    require(not path.is_symlink() and path.is_file() and path.stat().st_size==int(r['total_bytes']),
            'invalid input extent')
    info=json.loads(identity.read_text())
    require(info['row']==r and info['generator']==digest and info['sha256']==sha(path),
            'pre-generated input changed')
    return folder,info['sha256']


def prepare(a,rows,digest,previous):
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    priority=(4,8,2,6,0,3,5,7,1)
    for name,r in sorted(rows,key=lambda p:(priority.index(int(p[1]['cond_exp'])),int(p[1]['m']))):
        folder,path,identity=staged(a,r)
        expected=previous[int(r['case_id'])]['input_sha256'] if previous else None
        if identity.exists():
            _,actual=verify(a,r,digest)
            require(not expected or expected==actual,'stale historical input')
            continue
        require(not folder.exists(),'unrecognized staging path')
        m,n=int(r['m']),int(r['n'])
        print(time.strftime('%T'),'prepare',name,flush=True)
        x=g.generate_batch(m,n,1,int(r['cond']),seed=int(r['seed']),dtype=np.float32,verbose=False)[0]
        require(x.dtype==np.float32 and x.shape==(1,m,n) and np.isfinite(x).all(),'invalid generated matrix')
        with tempfile.TemporaryDirectory(dir=a.spool,prefix='supplement-') as tmp:
            tmp=Path(tmp)
            target=tmp/path.name
            x.tofile(target)
            stamp=dict(row=r,generator=digest,sha256=sha(target))
            require(not expected or expected==stamp['sha256'],'generator did not reproduce historical input')
            (tmp/identity.name).write_text(json.dumps(stamp,indent=2))
            tmp.rename(folder)
        del x
        print(time.strftime('%T'),'ready',r['case_id'],stamp['sha256'],flush=True)


def remove_input(a,r,digest,expected):
    folder,path,identity=staged(a,r)
    if folder.exists():
        _,observed=verify(a,r,digest)
        require(observed==expected,'wrong staged matrix')
        path.unlink()
        identity.unlink()
        folder.rmdir()


def measure(a,rows,digest,previous):
    require(a.worker and a.out,'measure requires --worker and --out')
    worker=Resident(a.worker)
    variants=dict(a.variant or [('aspect',['--preset','aspect'])])
    require(len(variants)==len(a.variant or [None]),'duplicate variant')
    if any(r.get('status')=='tiled' for _,r in rows):
        require(all(r.get('status')=='tiled' for _,r in rows) and
                all('--square-tiles' in flags for flags in variants.values()),
                'large squares require an explicit tiled dispatch')
    case_dir=a.out/'cases'
    case_dir.mkdir(parents=True,exist_ok=True)
    identity=dict(worker=worker.digest,original=None,generator=digest,csv=sha(a.csv),variants=variants,
                  modes=a.modes,hot=10,reference='all',common_seed=None if previous else int(rows[0][1]['seed']),
                  trials=sha(a.previous) if previous else None,
                  scripts={n:sha(Path(__file__).with_name(n+'.py')) for n in
                           ('benchmark_supplement','benchmark_aspect','benchmark_balance_full','balance_guard')})
    manifest=a.out/'manifest.json'
    if manifest.exists():
        require(json.loads(manifest.read_text())==identity,'measurement options changed')
    manifest.write_text(json.dumps(identity,indent=2))
    with (a.out/'device.log').open('a') as log:
        try:
            for name,r in rows:
                saved=case_dir/(r['case_id']+'.json')
                expected=previous[int(r['case_id'])]['input_sha256'] if previous else None
                if saved.exists():
                    checkpoint=json.loads(saved.read_text())
                    require(checkpoint['source_row']==r and checkpoint['case']==name and
                            set(checkpoint['variants'])==set(variants) and
                            all(set(v)==set(a.modes) for v in checkpoint['variants'].values()),
                            'mismatched checkpoint')
                    require(not expected or checkpoint['input_sha256']==expected,
                            'checkpoint historical input mismatch')
                    remove_input(a,r,digest,checkpoint['input_sha256'])
                    continue
                folder,input_hash=verify(a,r,digest)
                require(not expected or expected==input_hash,'stale historical input')
                if int(r['n'])>=1024:
                    worker.close()
                ref=reference(folder,int(r['m']),int(r['n']))
                item=(name,r,folder,input_hash)
                result=matched_group(lambda:evaluate(item,worker,log,variants,a.modes,10,ref,previous),
                                     log,worker.close)
                del ref
                for timing in result['variants'].values():
                    for t in timing.values():
                        meta=t['metrics']
                        if r.get('status')=='tiled':
                            require(meta['square_tiles'] in (3,4) and
                                    meta['local_qr_per_factor']==(3 if meta['square_tiles']==3 else 6)
                                    and not meta['tsqr_leaf_rows'],'tiled QR was not used')
                        elif int(r['m'])>8192:
                            require(meta['tsqr_leaves']==(int(r['m'])+8191)//8192 and
                                    meta['tsqr_leaf_rows']==8192 and meta['tall_product']=='packed',
                                    'TSQR was not used')
                tmp=saved.with_suffix('.tmp')
                tmp.write_text(json.dumps(result,allow_nan=False))
                tmp.replace(saved)
                remove_input(a,r,digest,input_hash)
                print(time.strftime('%T'),'verified',name,flush=True)
        finally:
            worker.close()
    export(a.out,rows,previous)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','measure'))
    for k in ('csv','generator','spool'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case-ids',type=int,nargs='+')
    p.add_argument('--worker',type=Path)
    p.add_argument('--previous',type=Path,help='reproduce a bounded selection from the original timing grid')
    p.add_argument('--out',type=Path)
    p.add_argument('--variant',action='append',type=parse_variant)
    p.add_argument('--modes',choices=OUTPUTS,nargs='+',default=['withU','noU'])
    a=p.parse_args()
    os.umask(0o077)
    a.spool.mkdir(parents=True,exist_ok=True)
    (prepare if a.action=='prepare' else measure)(a,records(a),sha(a.generator),get_previous(a.previous))


if __name__=='__main__':
    main()
