#!/usr/bin/env python3
"""Force a late pivot in an otherwise diagonal four-block Gram matrix."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import tempfile


def late_pivot(b,width,identity):
    import numpy as np
    # Round 0 = 01/23, 1 = 02/13, 2 = 03/12. A band of one
    # must defer 03. Every pair actually visited initially is orthogonal.
    x=np.eye(4*b,width,dtype='f4')
    if not identity:
        x[3*b+1,0]=np.float32(.375)
    return x*np.geomspace(1,.03125,4*b).astype('f4')[:,None]


def verify(result):
    passes=result['passes']
    n=result['sweeps']
    skips=result['skips']
    quiet=result['identity']
    compact=result.get('compact',False)
    first,later=(1,4) if compact else (3,6)
    if not (0<=passes<=8 and len(skips)==n and 1<=n<=100 and
            all(0<=v<=6 for v in skips) and
            skips[:passes]==([first]+[later]*(passes-1) if passes else [])):
        raise ValueError('incorrect initial coverage')
    if n!=passes+(1 if quiet else 2):
        raise ValueError('stopped before the full check or unexpected extra sweep')
    if skips[passes]!=(1 if passes else 0):
        raise ValueError('missed unvisited pair or failed to reset round zero')
    if any(e and i<passes for i,e in enumerate(result.get('cross_counts',[]))):
        raise ValueError('diagonal cache enabled before full coverage')
    if 'publish_counts' in result:
        slots=[4 if compact and i<passes else 6 for i in range(n)]
        expected=[2*x-(skip if result['fused_skip'] else 0) for x,skip in zip(slots,skips)]
        if result['publish_counts']!=expected or result['compute_counts']!=[x-y for x,y in zip(slots,skips)]:
            raise ValueError('incorrect AIV publication or parameter count')
    stats=result['metrics']
    if (not all(map(math.isfinite,stats.values())) or stats['uv_sign_mismatches'] or
            max(stats[k] for k in ('s_max','u_max','v_max','u_orth','v_orth','reconstruction'))>5e-5):
        raise ValueError(f'inaccurate output {stats}')


def run(a,passes):
    import numpy as np
    from benchmark_aspect import accuracy, raw, reference, sha
    from check_camodel import simulate

    b=a.block
    n=b*4
    d=a.width or n
    label='quiet' if a.identity else 'late'
    name=f'{label}_b{b}_k{d}_p{passes}'
    print('checking',name,flush=True)
    with tempfile.TemporaryDirectory(prefix='svd-band-') as td:
        data=Path(td)
        x=late_pivot(b,d,a.identity)
        x.tofile(data/'A_batch.bin')
        np.eye(n,dtype='f4').tofile(data/'init.bin')
        ref=reference(data,n,d)
        params=['stage',n,d,b,1,1,passes,int(passes>0)]
        if a.compact:
            params.append(int(passes>0))
        result=simulate(a,data,a.out,name,params)
        text=(a.out/(name+'.log')).read_text()
        k=int(re.search(r'^sweeps=(\d+)$',text,re.M)[1])
        skips=list(map(int,re.search(r'^skips=([\d,]+)$',text,re.M)[1].split(',')))
        profile=data/'stage_probe.csv'
        if profile.is_file():
            with profile.open() as f:
                rows=list(csv.DictReader(f))
            if (len(rows)!=60*k or {(int(r['sweep']),r['actor'],int(r['index'])) for r in rows}!=
                    {(i,t,j) for i in range(k) for t,num in [('aic',20),('aiv',40)] for j in range(num)}):
                raise ValueError('incomplete actor profile')
            def counts(field):
                return [sum(int(r[field]) for r in rows if r['actor']==field[:3] and int(r['sweep'])==s)
                        for s in range(k)]
            result.update(cross_counts=counts('aic_cross_gram_calls'),
                          publish_counts=counts('aiv_mailbox_publish_calls'),
                          compute_counts=counts('aiv_parameters_calls'))
        result.update(compact_pair_cache='compact_pair_cache=1' in text,fused_skip='fused_skip=1' in text,
                      row_generations='row_generations=1' in text)
        s=raw(data/'sigma.bin',(n,))
        u=raw(data/'Q.bin',(n,n)).T
        vt=raw(data/'Vt.bin',(n,d))
        if not np.all(s>0) or not np.all(np.diff(s)<=0):
            raise ValueError('unordered or invalid spectrum')
        stats=accuracy(ref,s,u,vt)
        del s,u,vt
        result.update(scope='simulator_only',passes=passes,identity=a.identity,compact=a.compact,
                      rows=sha(data/'A_batch.bin'),binary=sha(a.binary),
                      metrics=stats,sweeps=k,skips=skips,cache='diagonal_cache=1' in text,
                      outputs={p:sha(data/p) for p in ('sigma.bin','Q.bin','Vt.bin')})
        verify(result)
    print(name,k,skips,stats['s_max'],flush=True)
    (a.out/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--block',type=int,choices=[16,32,64],default=16)
    p.add_argument('--width',type=int)
    p.add_argument('--passes',type=int,choices=range(9),nargs='+',default=[0,4])
    p.add_argument('--identity',action='store_true',help='no off-diagonal entries, distinct singular values')
    p.add_argument('--compact',action='store_true',help='two matchings per initial sweep at width one')
    p.add_argument('--timeout',type=int,default=18000)
    a=p.parse_args()
    if a.width is not None and (a.width%32 or not 4*a.block<=a.width<=8192):
        p.error('width must be a multiple of 32 between 4*block and 8192')
    a.out.mkdir(exist_ok=True,parents=True)
    trials=[run(a,count) for count in a.passes]
    if any(r['outputs']!=trials[0]['outputs'] for r in trials):
        raise ValueError('delayed independent pivot changed the result')
