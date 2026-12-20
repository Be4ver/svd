#!/usr/bin/env python3
"""Exercise true row widths and rank counts in CAModel, without a full SVD."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmark_balance import sha
from check_camodel import simulate


def run(a,n,stage):
    if n%128 or not 128<=n<=16384:
        raise ValueError('the rank probe expects multiples of 128 through 16384')
    k=n//40
    rng=np.random.default_rng(5150+n)
    # Distinct, exactly representable scores. All leading k singular vectors
    # are permutations of the stored prefix. Test the last vector lanes too.
    head=(1024+rng.permutation(k)).astype('f4')/np.float32(1024)
    tail=(1+rng.permutation(n-k)).astype('f4')/np.float32(32768)
    scores=np.r_[head,tail]
    perm=np.argsort(-scores).astype('i4')
    if stage.startswith('sort'):
        scores=scores[rng.permutation(n)]
        perm=np.argsort(-scores).astype('i4')
    with tempfile.TemporaryDirectory(prefix='svd-rank-') as folder:
        data=Path(folder)
        raw=scores.copy()
        half=stage=='half'
        keep=stage not in ('half','sort_inplace')
        setting=1 if stage.startswith('sort') else 2 if stage=='reorder' else 0
        if setting!=1:
            cols=(n-1-(np.arange(k)*257)%n).astype(int)
            matrix=np.zeros((k,n),dtype='f2' if half else 'f4')
            signs=np.where(np.arange(k)%2,1,-1)
            matrix[np.arange(k),cols]=head*signs
            matrix.tofile(data/'matrix.bin')
            raw[:k]=0
            perm.tofile(data/'given.bin')
        raw.tofile(data/'norms.bin')
        name=f'{stage}_{n}'
        params=['rank',n,1,setting,int(keep),int(half)]
        record=simulate(a,data,a.out,name,params)
        record.update(scope='camodel_rank_probe',stage=stage,n=n,rows=k,
                      source=sha(Path(__file__)),binary=sha(a.binary),
                      checksums={f.name:sha(f) for f in sorted(data.glob('*.bin'))})
        def exact(file,reference):
            x=np.fromfile(data/file,dtype=reference.dtype)
            if not np.array_equal(x,reference):
                raise ValueError(f'{name} incorrect {file}: {x.shape} vs {reference.shape}')
        if setting!=2:
            exact('order.bin',perm)
            exact('norm_result.bin',scores)
            exact('sigma.bin',scores[perm]*np.float32(.5))
            scales=np.fromfile(data/'scales.bin',dtype='f4')
            if scales.shape!=(328,) or scales[320]!=.5 or (
                    setting==1 and scales[321]!=head.max()) or (stage=='float' and scales[0]!=head.max()):
                raise ValueError('scale publication failed')
        if setting!=1:
            file='Q.bin' if setting==2 else 'Vt.bin'
            vectors=np.fromfile(data/file,dtype='f4').reshape(k,n)
            order=perm[:k]
            vectors[np.arange(k),cols[order]]-=signs[order]
            worst=float(np.abs(vectors).max())
            if not worst<=2.4e-7:
                raise ValueError('rank vector error '+str(worst))
            record['factor_max_abs']=worst
        (a.out/(name+'.json')).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        print(name,record['model_ticks'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--timeout',type=int,default=18000)
    p.add_argument('--orders',type=int,nargs='+',default=[12288,16384])
    stages=['half','float','reorder','sort','sort_inplace']
    p.add_argument('--stages',choices=stages,nargs='+',default=stages)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for n in a.orders:
        for stage in a.stages:
            run(a,n,stage)


if __name__=='__main__':
    main()
