#!/usr/bin/env python3
"""Check rectangular mixed solves and optional outputs. No imported GPU times."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np

from balance_guard import run_cli
from benchmark_aspect import OUTPUTS, accuracy, panel_decisions, parse_variant, raw, reference, sha, verify_variant
from check_camodel import simulate
from validate_mixed import preflight


def generate(case, generator, target):
    match=re.fullmatch(r'(gen([0-9]{1,2})|zero)_(\d+)_(\d+)_(\d+)',case)
    if not match:
        raise ValueError('case must be gen<log10 condition>_M_N_seed or zero_M_N_seed')
    kind,exponent,m,n,seed=match.groups()
    m,n,seed=int(m),int(n),int(seed)
    if not (0<min(m,n)<=max(m,n)<=8192):
        raise ValueError('shape out of range')
    if kind=='zero':
        x=np.zeros((m,n),np.float32)
    else:
        spec=importlib.util.spec_from_file_location('gen_matrix_batch',generator)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        x=module.generate_batch(m,n,1,10**int(exponent),seed=seed,
                                dtype=np.float32,verbose=False)[0][0]
    if x.shape!=(m,n) or x.dtype!=np.float32:
        raise ValueError('incorrect generator output')
    x.tofile(target/'A_batch.bin')
    return x


def verify(target,x,ref,mode,rot,software,repeat):
    m,n=x.shape
    k=min(m,n)
    want_u,want_v=OUTPUTS[mode]
    want_b=want_v and rot
    rows=(m if want_u else k) if want_b else 0
    meta=json.loads((target/'metrics.json').read_text())
    if (meta['rows'],meta['cols'],meta['batch'],meta['precision'],meta['compute_u'],
        meta['compute_vt'],meta['b_rows'],meta['converged'])!=(m,n,1,'mixed',want_u,want_v,rows,True):
        raise ValueError('invalid shape, output flags or convergence')
    if 'compensated_right64' in meta:
        expected_right=(meta.get('tall_final')=='polish' and (want_u if m<n else want_v))
        if meta['compensated_right64']!=expected_right or (meta.get('parallel_tail64') and not expected_right):
            raise ValueError('wrong short-side product')
    if 'persistent_right_basis' in meta:
        keep=(meta['tall_final']=='factor' and (want_u if m<n else want_v)
              and meta['refresh_after']<meta['projection_steps'])
        if meta['persistent_right_basis']!=keep:
            raise ValueError('invalid right basis lifetime')
    decisions=panel_decisions(meta)
    expected={'sigma.bin','A_batch.bin'}
    if want_u or want_v:
        expected.add('Q_order.bin')
        if not np.array_equal(np.fromfile(target/'Q_order.bin',np.int32),np.arange(k)):
            raise ValueError('invalid output order')
    if want_u:
        expected.add('Q.bin')
    if want_v:
        expected.add('Vt.bin')
    if want_b:
        expected.add('B_rot.bin')
    if {p.name for p in target.glob('*.bin')}!=expected:
        raise ValueError('wrong output set')
    s=raw(target/'sigma.bin',(k,)).astype(float)
    u=raw(target/'Q.bin',(m,k)).astype(float) if want_u else None
    vt=raw(target/'Vt.bin',(k,n)).astype(float) if want_v else None
    b=raw(target/'B_rot.bin',(rows,n)).astype(float) if want_b else None
    if not all(np.isfinite(y).all() for y in (s,u,vt,b) if y is not None):
        raise ValueError('non-finite output')
    if ref is None:
        if (meta['qr_preprocess'] or not meta['zero_input'] or s.any() or
                (want_u and not np.array_equal(u,np.eye(m,k))) or
                (want_v and not np.array_equal(vt,np.eye(k,n))) or
                (want_b and b.any())):
            raise ValueError('incorrect zero SVD')
        return dict(zero=True,qr_preprocess=False)
    if (not meta['qr_preprocess'] or meta.get('transpose_input',False)!=(m<n)
            or not np.all(np.diff(s)<=0) or s[-1]<=0 or not meta['accurate_tail']):
        raise ValueError('preprocessing or spectrum error')
    times=meta['stream_ms']
    if (len(times)!=repeat or len(meta['runs'])!=repeat or
            not all(r['stage3_converged'] and r['stage3_sweeps']>meta.get('band_sweeps',0) and r['total_stream_ms']==t
                    for r,t in zip(meta['runs'],times))):
        raise ValueError('invalid repeat')
    if not all(t==0 if software else math.isfinite(t) and t>0 for t in times):
        raise ValueError('invalid timing source')
    stats=accuracy(ref,s,u,vt)
    if want_b:
        if want_u or m<n:
            y=ref[0] if want_u else s[:,None]*vt
            stats['b_residual']=float(np.linalg.norm(b-y)/np.linalg.norm(y))
        else:
            # Tall no-U B_rot stores the unsorted final row products.
            stats['b_residual']=float(np.linalg.norm(b.T@b-ref[0].T@ref[0])/np.linalg.norm(s*s))
    for key in ('u_orth','v_orth','reconstruction','b_residual'):
        if stats.get(key,0)>5e-5:
            raise ValueError(f'large {key}: {stats[key]}')
    if (not all(math.isfinite(v) for v in stats.values()) or stats['s_max']>1e-3
            or stats.get('uv_sign_mismatches',0)):
        raise ValueError(f'large error {stats}')
    out={k:meta[k] for k in ['qr_preprocess','qr_row_norm_order','qr_q_form','seed_precision',
                             'compact_left_basis','projection_steps','algorithm']}
    out.update(transpose_input=m<n,preset=meta.get('preset'),tall_final=meta.get('tall_final'),tall_product=meta.get('tall_product'),
               refresh_digits=meta.get('refresh_digits'),refresh_radix=meta.get('refresh_radix'),
               refresh_digit_scale=meta.get('refresh_digit_scale'),
               compensated_right64=meta.get('compensated_right64'),
               persistent_right_basis=meta.get('persistent_right_basis'),
               tsqr_leaf_rows=meta.get('tsqr_leaf_rows'),tsqr_leaves=meta.get('tsqr_leaves'),
               parallel_tail64=meta.get('parallel_tail64'),
               refresh_after=meta.get('refresh_after'),
               tall_qr=meta.get('tall_qr'),guarded_qr_status=decisions,
               basis_input_transposed=meta.get('basis_input_transposed'),
               square_tiles=meta.get('square_tiles',0),
               square_stripes=meta.get('square_stripes',0),
               square_tile_storage=meta.get('square_tile_storage',False),
               local_qr_per_factor=meta.get('local_qr_per_factor',0),
               fused_output_scale=meta.get('fused_output_scale'),
               seed_reuse_output_norms=meta.get('seed_reuse_output_norms'),
               shared_stage_storage=meta.get('shared_stage_storage'),
               shared_projection_bytes=meta.get('shared_projection_bytes'),
               stage3_reuse_output_norms=meta.get('stage3_reuse_output_norms'),
               input_qr_single_panel=meta.get('input_qr_single_panel'),
               stream_wy_enabled=meta.get('stream_wy_enabled'),
               input_qr_aligned_io=meta.get('input_qr_aligned_io'),
               left_qr_aligned_io=meta.get('left_qr_aligned_io'),
               basis_qr_aligned_io=meta.get('basis_qr_aligned_io'),
               left_qr_single_panel=meta.get('left_qr_single_panel'),
               basis_in_place=meta.get('basis_in_place'),basis_q_form=meta.get('basis_q_form'),
               non_dyadic_pair_order=meta.get('non_dyadic_pair_order'),
               stage1_pair_order=meta.get('stage1_pair_order'),stage3_pair_order=meta.get('stage3_pair_order'),
               stage3_pair_schedule=meta['stage3_pair_schedule'],
               band_sweeps=meta.get('band_sweeps',0),band_width=meta.get('band_width',0),
               band_layout=meta.get('band_layout','scan'),
               compact_pair_cache=meta.get('compact_pair_cache'),fused_skip=meta.get('fused_skip'),
               row_generations=meta.get('row_generations'),
               trim_refinement=meta.get('trim_refinement'),
               refined_tail_rows=[r.get('refined_tail_rows',0) for r in meta['runs']],
               sweeps=[r['stage3_sweeps'] for r in meta['runs']],accuracy=stats)
    if not software:
        out['device_ms']=times
    return out


def check(a,case,mode,variant,flags):
    name=f"{case}_{variant}_{mode}_b{int(a.rot)}"
    record=dict(case=case,mode=mode,variant=variant,flags=flags,
                binary_sha256=sha(a.binary),generator_sha256=sha(a.generator),
                scope='camodel_with_cpu_reference_ops' if a.simulator else 'ascend910b3')
    with tempfile.TemporaryDirectory(prefix='svd-graph-') as td:
        target=Path(td)
        x=generate(case,a.generator,target)
        m,n=x.shape
        record['input_sha256']=sha(target/'A_batch.bin')
        ref=reference(target,m,n) if x.any() else None
        want_u,want_v=OUTPUTS[mode]
        path='.' if a.simulator else td
        cmd=[str(m),str(n),'1','40','100','--precision','mixed','--repeat',str(a.repeat),
             '--input-dir',path,'--output-dir',path,'--compute-vt','on' if want_v else 'off']
        if want_u:
            cmd.append('--compute-u')
        if not a.rot:
            cmd.append('--no-b-rot')
        cmd+=flags
        print('checking',name,flush=True)
        if a.simulator:
            record.update(simulate(a,target,a.out,name,['graph',*cmd]))
        else:
            with (a.out/(name+'.log')).open('w') as log:
                preflight(log)
                run_cli([str(a.binary.resolve()),'1',*cmd],log)
        record.update(verify(target,x,ref,mode,a.rot,a.simulator,a.repeat))
        if ref is not None:
            verify_variant(json.loads((target/'metrics.json').read_text()),flags)
        if sha(target/'A_batch.bin')!=record['input_sha256']:
            raise ValueError('input changed')
        record['outputs']={p.name:sha(p) for p in sorted(target.glob('*.bin')) if p.name!='A_batch.bin'}
    (a.out/(name+'.json')).write_text(json.dumps(record,allow_nan=False,indent=2)+'\n')
    stats=record.get('accuracy',{})
    print(name,{k:stats[k] for k in ['s_max','u_max','v_max','reconstruction','b_residual'] if k in stats},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('binary','out','generator'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--cases',nargs='+',default=['gen6_16_65_408','gen8_63_129_412','gen4_64_320_413',
                                                'gen4_64_8000_415','zero_17_65_0'])
    p.add_argument('--modes',nargs='+',choices=OUTPUTS,default=list(OUTPUTS))
    p.add_argument('--variant',action='append',type=parse_variant)
    p.add_argument('--rot',action='store_true',help='also request B_rot where Vt is enabled')
    p.add_argument('--repeat',type=int,choices=range(1,4),default=1)
    p.add_argument('--simulator',action='store_true')
    p.add_argument('--timeout',type=int,default=7200)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for case in a.cases:
        for variant,flags in a.variant or [('auto',[])]:
            for mode in a.modes:
                check(a,case,mode,variant,flags)
