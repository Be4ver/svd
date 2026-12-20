#!/usr/bin/env python3
"""Validate CAModel archives. Never use simulator counters as device timings."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
from pathlib import Path

from profile_model import count_instructions
from check_band import verify as verify_band

ROOT=Path(__file__).resolve().parents[1]


def table(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def check_dispatch_failure(d):
    """Keep this discarded CAModel trace separate from successful measurements."""
    if d['scope']!='diagnostic_camodel_only' or any(
            not re.fullmatch('[0-9a-f]{64}',d[k]) for k in ('binary_sha256','device_object_sha256')):
        raise ValueError('invalid simulator diagnostic')
    prefix=bytes.fromhex(d['projection_text_prefix'])
    rows=[]
    for s in d['model_instructions']:
        match=re.search(r'PC: (0x[0-9a-f]+).*Binary: (0x[0-9a-f]+)',s)
        if not match:
            raise ValueError('malformed simulator instruction')
        rows.append(tuple(int(v,16) for v in match.groups()))
    base=rows[0][0]
    if (rows[:32]!=[(base+4*i,0) for i in range(32)] or not any(prefix[:128]) or
            len(rows)<=32 or rows[32][0]!=base+128):
        raise ValueError('missing first-line mismatch')
    for addr,word in rows[32:]:
        offset=addr-base
        if offset<128 or word.to_bytes(4,'little')!=prefix[offset:offset+4]:
            raise ValueError('unexpected mismatch beyond first line')
    cache=[s for s in d['model_icache'] if hex(base) in s]
    if not any('prefetch' in s for s in cache) or 'status is HIT' not in '\n'.join(cache):
        raise ValueError('incomplete instruction cache trace')


def panel_result(name,r,data,generated):
    group=name.split('/')[0]
    _,m,n,setting,want,thin=r['params']
    choice=r['decision']
    label=r['label']
    if (r['params'][0]!='qr' or not 128<=m<=8192 or m%64 or n!=64 or thin!=1 or
        setting not in (0,2) or want not in (0,1) or r['scope']!='simulator_only' or
        name!=f'{group}/{label}_{m}_q{want}_g{setting}' or r['rows']!=m or r['cols']!=n or
        choice not in ((1,2,3) if setting else (0,)) or bool(r['q_sha256'])!=bool(want)):
        raise ValueError('invalid guarded QR configuration '+name)
    expected={'random':1,'graded':1,'spread':3,'near':2,'duplicate':2,'zero':2,'tiny':2}
    if label not in expected:
        if not label.startswith('case') or r['raw_sha256']!=generated[r['case']]:
            raise ValueError('wrong projected QR input '+name)
    elif setting and expected[label]!=choice:
        raise ValueError('unexpected guard decision '+name)
    if (any(not re.fullmatch('[0-9a-f]{64}',r[k]) for k in ('binary','sha256','r_sha256','log_hash')) or
        (want and not re.fullmatch('[0-9a-f]{64}',r['q_sha256']))):
        raise ValueError('missing QR digest '+name)
    keys=['gram_residual','scaled_gram']+(['reconstruction','max_col_residual','u_orth'] if want else [])
    if any(not 0<=r[k]<2e-5 for k in keys):
        raise ValueError('QR residual too large '+name)
    if not setting:
        return None
    if want:
        other=data.get(name.replace('_q1_g','_q0_g'))
        if other and any(r[k]!=other[k] for k in ('binary','sha256','r_sha256','decision')):
            raise ValueError('R or decision changed when omitting Q '+name)
    row=dict(probe=name,rows=m,form_q=bool(want),decision=choice,guarded_ticks=r['model_ticks'][0],
             reference_ticks='',tick_reduction_pct='',fallback_equal='',scaled_gram=r['scaled_gram'],
             max_col_residual=r.get('max_col_residual',''),u_orth=r.get('u_orth',''))
    if choice!=1 or 'control' in r:
        original=data[group+'/'+r['control']]
        if (r['control']!=f'{label}_{m}_q{want}_g0' or
            any(original[k]!=r[k] for k in ('sha256','binary','rows','cols'))):
            raise ValueError('different Householder input '+name)
        equal=all(original[k]==r[k] for k in ('q_sha256','r_sha256'))
        if equal!=r['householder_equal'] or (choice!=1 and not equal):
            raise ValueError('changed Householder fallback '+name)
        baseline=original['model_ticks'][0]
        row.update(reference_ticks=baseline,tick_reduction_pct=round(100*(1-row['guarded_ticks']/baseline),3),
                   fallback_equal=equal if choice!=1 else '')
    return row


def check_preset(name,r):
    """Check the integrated INT8 build independently of the C++ parser."""
    m,n=map(int,r['case'].split('_')[1:3])
    k=min(m,n)
    want_u=r['mode'] in ('withU','U')
    want_v=r['mode'] in ('withU','Vt')
    expected={'sigma.bin'}
    if want_u or want_v:
        expected.add('Q_order.bin')
    if want_u:
        expected.add('Q.bin')
    if want_v:
        expected.add('Vt.bin')
    ordered=r['variant']=='ordered'
    if (r['scope']!='camodel_with_cpu_reference_ops' or r['preset']!='aspect'
            or r['flags']!=['--preset','aspect']+(['--qr-row-order','norm'] if ordered else [])
            or r['qr_row_norm_order']!=ordered or r['transpose_input']!=(m<n)
            or set(r['outputs'])!=expected or len(set(r['sweeps']))!=1
            or min(r['sweeps'])<=r['band_sweeps']):
        raise ValueError('invalid preset, output contract or convergence '+name)
    if k==64 and m!=n:
        panel=max(m,n)%64==0
        if (r['input_qr_single_panel']!=(panel and not ordered)
                or r['left_qr_single_panel']!=panel or r['tall_product']!='packed'
                or r['seed_precision']!='qr' or r['projection_steps']!=1
                or r['stage3_pair_schedule']!='aiv_ring' or r['tall_final']!='polish'
                or r['compensated_right64']!=(want_u if m<n else want_v)
                or r['tall_qr']!=('guarded' if panel else 'householder')):
            raise ValueError('incorrect order-64 dispatch '+name)
        actual=r['guarded_qr_status']
        if (len(actual)!=len(r['sweeps']) or len(set(actual))!=1
                or actual[0] not in ((1,2,3) if panel else (0,))):
            raise ValueError('guard decision inconsistent across invocations '+name)
    if k in (8,16,24,32) and m==n:
        if (r['stage3_pair_schedule']!='aiv_ring' or r['projection_steps']!=0
                or r['algorithm']!='aiv_givens_compensated' or r['seed_precision']!='none'):
            raise ValueError('incorrect small dispatch '+name)
    if k>=320 and (r['band_layout']!='compact' or r['band_sweeps']!=4
                   or r['non_dyadic_pair_order']!='antidiagonal'):
        raise ValueError('missing initial band '+name)
    if k==320:
        if (r['band_width']!=(1 if m==n else 2) or r['projection_steps']!=(1 if m==n else 2)
                or r['tall_product']!=('none' if m==n else 'packed')):
            raise ValueError('incorrect order-320 dispatch '+name)


def verify(directory,history):
    check_dispatch_failure(json.loads((directory/'dispatch_failure.json').read_text()))
    with gzip.open(history,'rt') as f:
        cases={}
        generated={}
        for p in map(json.loads,f):
            cases[int(p['source_row']['case_id'])]=p['input_sha256']
            generated[p['case']]=p['input_sha256']
    with gzip.open(directory/'probes.jsonl.gz','rt') as f:
        data={}
        for record in map(json.loads,f):
            name=record['probe']
            if name in data:
                raise ValueError(f'duplicate model probe {name}')
            data[name]=record['data']
    probes=[]
    pairs=[]
    actors=[]
    gram_timing=[]
    tail_comparison=[]
    products=[]
    panels=[]
    files=set()
    for name,r in sorted(data.items()):
        group,case=name.split('/')
        profile=r.get('profile',{})
        if profile:
            target=directory/profile['file']
            if target.parent!=directory or not target.name.endswith('.csv.gz'):
                raise ValueError('incorrect instruction file')
            source=gzip.decompress(target.read_bytes())
            readback=count_instructions(source)
            if profile['scope']!='simulator_only' or not 0<profile['model_duration_us']<math.inf:
                raise ValueError(f'invalid profile type or duration {name}')
            for k in ('instruction_pcs','counts','csv_sha256'):
                if readback[k]!=profile[k]:
                    raise ValueError(f'inconsistent profile {name} {k}')
            files.add(target.name)
        if 'device_ms' in r or 'stream_ms' in r:
            raise ValueError(f'invalid timing in {name}')
        t=r.get('model_ticks',[r.get('ticks',r.get('tick'))])
        if len(t)!=1 or not isinstance(t[0],int) or t[0]<=0:
            raise ValueError(f'invalid counter in {name}')
        warnings=r.get('ldp_diagnostics',r.get('stb_warnings',r.get('ldp',0)))
        if r.get('errors',r.get('error',0))!=warnings:
            raise ValueError(f'unclassified CAModel error {name}')
        if 'input_sha' in r and r['input_sha']!=cases[r['id']]:
            raise ValueError(f'wrong matrix input {name}')
        if group=='qr_long' and r['input_sha256']!=cases[r['case']]:
            raise ValueError(f'wrong tall input {name}')
        if group.startswith(('vec','right_product','twin','early','merged','ranks_','panel_','aio_','jacobi','trial64','cube64','finish64','tail_stage',
                             'micro_cosine','release_micro','qr_reference','qr_prefetch','qr_team')):
            if r['sha256']!=generated[r['case']]:
                raise ValueError(f'wrong stage input {name}')
        if group in ('gram_cache','gram_time') and not (r['bitwise'] and r['params'][0]=='gram'
                                        and r['gram_error']<2e-5):
            raise ValueError(f'invalid assembled Gram {name}')
        if group.startswith('micro_') and 'state' in r:
            magic,n,done,ok=r['state']
            if not (magic==0x4d535644 and n==r['n'] and done>0 and ok==1 and r['sorted']):
                raise ValueError(f'incomplete micro solve {name}')
        if group=='projection' and not (r['bitwise'] and r['relative_frobenius']<2e-4):
            raise ValueError('inconsistent projection')
        if group in ('stacked_merge','float_merge','radix_merge'):
            mode,m,n,cancel,q,v=r['params']
            packed=mode=='projection' and group=='radix_merge' and n%32==0 and 0<n<=512
            if (r['scope']!='camodel_with_cpu_reference_ops' or (mode!='stacked' and not packed) or
                not 0<min(m,n)<=max(m,n)<=8192 or q or v or cancel not in (0,1) or
                not r['bitwise'] or not 0<=r['relative_frobenius']<=(2e-4 if cancel else 3e-7)):
                raise ValueError('inconsistent layer merge '+name)
        if group=='packed_columns':
            mode,m,n,cancel,q,v=r['params']
            if (r['scope']!='camodel_with_cpu_reference_ops' or mode!='packed-columns' or
                    not 64<=n<=512 or not n<m<=8192 or m%64 or n%64 or q or v or
                    cancel not in (0,1) or not r['bitwise'] or
                    not 0<=r['relative_frobenius']<=(2e-4 if cancel else 3e-7)):
                raise ValueError('invalid transposed integer product '+name)
        if group.startswith('graph') and r.get('zero') and r['qr_preprocess']:
            raise ValueError('unexpected preprocessing of zero input')
        if group.startswith('graph') and not r.get('zero') and 'input_sha256' in r:
            if r['case'] in generated and generated[r['case']]!=r['input_sha256']:
                raise ValueError(f'graph does not use the archived input {name}')
            if not r['qr_preprocess']:
                raise ValueError(f'unexpected QR bypass {name}')
        stats=r.get('accuracy',r.get('metrics',r))
        fmt=lambda x: format(x,'.9g') if x is not None else ''
        orth=stats.get('orth')
        if isinstance(orth,list):
            orth=max(orth)
        if stats.get('uv_sign_mismatches',0):
            raise ValueError(f'inconsistent triplet signs {name}')
        errors=dict(sigma_mean=stats.get('s_mean',stats.get('smean')),sigma_max=stats.get('s_max',stats.get('smax')),
                    u_mean=stats.get('u_mean',stats.get('umean')),u_max=stats.get('u_max',stats.get('umax')),
                    v_mean=stats.get('v_mean'),v_max=stats.get('v_max'),
                    u_orth=stats.get('u_orth',stats.get('orth_u')),
                    v_orth=stats.get('v_orth',stats.get('orth_v')),orth=orth,
                    reconstruction=stats.get('reconstruction',stats.get('residual')),
                    gram=stats.get('gram_error',stats.get('gram_residual')),product=stats.get('relative_frobenius'))
        if any(x is not None and (not math.isfinite(x) or x<0 or
               x>(.05 if k=='orth' and '_half' in name else 1e-3)) for k,x in errors.items()):
            raise ValueError(f'invalid numerical result {name} {errors}')
        if any(errors[k] is not None and errors[k]>5e-5 for k in ('u_orth','v_orth','reconstruction')):
            raise ValueError(f'large orthogonality or reconstruction error {name}')
        quantities=('actual_cond','s_min','s_min_ref','s_tail_error','uv_matched','uv_sign_mismatches',
                    'av_tail_max','atu_tail_max','av_tail_norm_a','atu_tail_norm_a',
                    'rounded_ref_av_tail_max','rounded_ref_atu_tail_max')
        if any(k in stats and (not math.isfinite(stats[k]) or stats[k]<0) for k in quantities):
            raise ValueError(f'invalid tail observation {name}')
        rec=dict(probe=name,model_ticks=t[0],ldp_diagnostics=warnings,
                 **{k:fmt(x) for k,x in errors.items()},**{k:fmt(stats.get(k)) for k in quantities})
        rec['msprof_model_us']=profile.get('model_duration_us','')
        rec['barriers']=sum(z.get('BAR',0) for z in profile['counts'].values()) if profile else ''
        if 'team' in r:
            team=r['team']
            size=1 if r['params'][0]=='gram' else 20
            expected={f'core{g}.{actor}' for g in range(size)
                      for actor in ('cubecore0','veccore0','veccore1')}
            if (team['groups']!=size or team['scope']!='simulator_only' or
                    len(team['actors'])!=3*size or {a['actor'] for a in team['actors']}!=expected):
                raise ValueError(f'wrong CAModel topology {name}')
            for a in team['actors']:
                if (not 0<=a['running_us']<=a['duration_us']<math.inf or a['duration_us']==0 or
                    a['instruction_pcs']<=0 or not a['pipes'] or len(a['csv_sha256'])!=64):
                    raise ValueError(f'inconsistent actor counters {name}')
                actors.append(dict(probe=name,actor=a['actor'],duration_us=a['duration_us'],
                                   running_us=a['running_us'],barriers=a['barriers'],
                                   instructions=sum(a['pipes'].values()),csv_sha256=a['csv_sha256']))
            rec['msprof_model_us']=max(a['duration_us'] for a in team['actors'])
            rec['barriers']=sum(a['barriers'] for a in team['actors'])
        if group=='gram_time':
            pattern=r['pattern']
            method=('compare','full','store','reuse').index(pattern)
            key=case.removesuffix('_'+pattern)
            baseline=data['gram_cache/'+key]
            if r['merged']!=baseline['merged'] or r['rows']!=baseline['rows']:
                raise ValueError(f'Gram instrumentation changed values {case}')
            if r['params']!=baseline['params'][:4]+[method&1,method>>1]:
                raise ValueError(f'inconsistent Gram pattern {name}')
            if not method:
                patterns=[data.get(name+'_'+suffix) for suffix in ('full','store','reuse')]
                if all(patterns):
                    if any(x['binary']!=r['binary'] for x in patterns):
                        raise ValueError('inconsistent Gram binary')
                    ticks=[x['model_ticks'][0] for x in patterns]
                    full,store,hit=[x-t[0] for x in ticks]
                    if min(full,store,hit)<=0:
                        raise ValueError('non-positive incremental work')
                    gram_timing.append(dict(probe=name,control_ticks=t[0],full_ticks=ticks[0],
                        store_ticks=ticks[1],reuse_ticks=ticks[2],
                        extra_full=full,extra_store=store,extra_reuse=hit,
                        store_over_full=fmt(store/full),reuse_over_full=fmt(hit/full)))
        probes.append(rec)
        peer=None
        if group in ('sort_stability','sort_register'):
            from check_tie import make_tie
            method,kind,d=case.split('_')
            n=int(d)
            matrix,_=make_tie(n,kind)
            expected=['finish64' if n==64 else 'micro',n,n,int(n<64),1,1]
            if (method not in ('scalar','vector') or n not in (24,32,64) or
                r['params']!=expected or r['scope']!='simulator_only' or
                r['sha256']!=hashlib.sha256(matrix.tobytes()).hexdigest() or
                not 1<=r['sweeps']<=100 or
                set(r['outputs'])!={'sigma.bin','Q.bin','Vt.bin','status.bin'} or
                any(not 0<=stats[k]<5e-6 for k in ('s_max','u_orth','v_orth','reconstruction'))):
                raise ValueError(f'invalid tie or permutation test {name}')
            if method=='scalar':
                peer=group+'/vector_'+kind+'_'+d
                fields=('sha256','params','sweeps','metrics','outputs')
            elif group+'/scalar_'+kind+'_'+d not in data:
                raise ValueError(f'missing reference ordering {name}')
        if group in ('wy_base','wy_stream','window_base','window_stream','window_release','window_replay'):
            from check_aspect_qr import QR_EDGES
            mode,m,n,sort,want,thin=r['params']
            extra=r['case'] in QR_EDGES
            if ((extra and (not case.startswith(r['case']+'_') or r['aligned_io'])) or
                (not extra and r['sha256']!=generated.get(r['case'])) or
                (m,n)!=tuple(map(int,r['case'].split('_')[1:3])) or not r['input_preserved'] or
                r['scope']!='simulator_only' or mode!='qr' or not 1<=n<=m<=8192 or
                (sort,want,thin)!=tuple(int(x) for x in
                    (stats.get('permutation',False),'Q.bin' in r['outputs'],'thin' in r['mode'])) or
                not 0<=stats['gram_residual']<2e-5 or stats['r_sha256']!=r['outputs']['R.bin']):
                raise ValueError(f'invalid Householder panel {name}')
            if group.endswith('_base'):
                peer=group.replace('_base','_stream')+'/'+case
                fields=('case','sha256','params','outputs','metrics','aligned_io')
            if group in ('wy_base','window_base','window_release'):
                target='window_replay' if group=='window_release' else 'window_release'
                other_key=target+'/'+case
                if other_key in data:
                    other=data[other_key]
                    keys=('case','sha256','params','outputs','metrics','aligned_io')
                    if any(other[k]!=r[k] for k in keys):
                        raise ValueError(f'changed QR result {name} vs {other_key}')
                    ticks=other['model_ticks'][0]
                    pairs.append(dict(reference=name,candidate=other_key,
                                      reference_ticks=t[0],candidate_ticks=ticks,
                                      tick_reduction_pct=round(100*(1-ticks/t[0]),3),exact=True))
            if extra and group=='window_stream' and 'window_base/'+case not in data:
                raise ValueError(f'missing reference for padded QR {name}')
        if group in ('qr_panel_base','qr_panel_fast','qr_panel_stream'):
            if (r['sha256']!=generated[r['case']] or not r['input_preserved'] or
                r['mode']!='qr_thin_r' or r['params'][2:]!=[64,0,0,1] or
                not 0<=r['metrics']['gram_residual']<2e-5):
                raise ValueError('invalid R-only panel '+name)
            if group=='qr_panel_base':
                for variant in ('qr_panel_fast','qr_panel_stream','window_release'):
                    dest=variant+'/'+case
                    if dest not in data:
                        continue
                    candidate=data[dest]
                    if any(candidate[k]!=r[k] for k in ('case','sha256','params','metrics','outputs')):
                        raise ValueError(f'changed R-only panel {dest}')
                    other=candidate['model_ticks'][0]
                    pairs.append(dict(reference=name,candidate=dest,reference_ticks=t[0],candidate_ticks=other,
                                      tick_reduction_pct=round(100*(1-other/t[0]),3),exact=True))
        if group=='graph_grow':
            if (r['band_layout']!='grow' or r['band_sweeps']!=6 or not 2<=r['band_width']<=4 or
                not r['compact_pair_cache'] or not r['fused_skip'] or min(r['sweeps'])<=6):
                raise ValueError('missing full sweep after widening prefix '+name)
        if group in ('graph_aspect','graph_window','graph_register','graph_post','graph_owner'):
            check_preset(name,r)
            if group!='graph_aspect' and not r['stream_wy_enabled']:
                raise ValueError(f'expected WY-enabled build {name}')
            target={'graph_aspect':'graph_window','graph_window':'graph_register',
                    'graph_register':'graph_post','graph_post':'graph_owner'}.get(group)
            if target:
                peer=target+'/'+case
                fields=('case','mode','flags','input_sha256','outputs','sweeps',
                        'guarded_qr_status','refined_tail_rows')
            counts=r['refined_tail_rows']
            if (len(counts)!=len(r['sweeps']) or len(set(counts))!=1 or
                    not 0<=counts[0]<=(8 if r['compensated_right64'] else 0)):
                raise ValueError(f'invalid corrected tail count {name}')
        if group=='graph_kept':
            m,n=map(int,r['case'].split('_')[1:3])
            want_u=r['mode'] in ('withU','U')
            want_v=r['mode'] in ('withU','Vt')
            kind=r['variant']
            factor=kind!='restored'
            expected={'sigma.bin'}
            if want_u or want_v:
                expected.add('Q_order.bin')
            if want_u:
                expected.add('Q.bin')
            if want_v:
                expected.add('Vt.bin')
            if (r['scope']!='camodel_with_cpu_reference_ops' or m==n or set(r['outputs'])!=expected
                    or r['tall_final']!=('factor' if factor else 'qr')
                    or r['persistent_right_basis']!=(factor and (want_u if m<n else want_v))
                    or r['transpose_input']!=(m<n) or r['compensated_right64']
                    or r['projection_steps']!=(3 if kind=='delayed' else 2)
                    or r['refresh_after']!=(2 if kind=='delayed' else 1)
                    or r['seed_precision']!=('qr' if kind in ('retained','restored') else 'fp16')
                    or r['compact_left_basis']!=((want_v if m<n else want_u) and kind!='delayed')
                    or min(r['sweeps'])<=r['band_sweeps']):
                raise ValueError(f'invalid retained basis or output contract {name}')
        if group=='graph_columns':
            layout=r['variant']
            m,n=map(int,r['case'].split('_')[1:3])
            if (r['scope']!='camodel_with_cpu_reference_ops' or layout not in ('stacked','columns')
                    or r['tall_product']!=layout or m==n or m%64 or n%64
                    or r['flags']!=['--preset','aspect','--tall-qr','householder','--tall-product',layout]
                    or r['transpose_input']!=(m<n) or r['tall_qr']!='householder'
                    or any(r['guarded_qr_status']) or min(r['sweeps'])<=r['band_sweeps']):
                raise ValueError(f'wrong column-major projection {name}')
            if layout=='stacked':
                peer=name.replace('_stacked_','_columns_')
                fields=('case','mode','binary_sha256','input_sha256','outputs','sweeps',
                        'guarded_qr_status','refined_tail_rows')
        if group=='graph_packed_columns':
            variant=r['variant']
            m,n=map(int,r['case'].split('_')[1:3])
            direct=variant in ('layered','direct')
            layout={'packed':'packed','layered':'layered',
                    'transposed':'packed-columns','direct':'packed-columns'}[variant]
            base=(['--tall-final','direct','--tall-seed','qr'] if direct
                  else ['--preset','aspect','--tall-qr','householder'])
            if (r['scope']!='camodel_with_cpu_reference_ops' or m==n or m%64 or n%64
                    or min(m,n)>512 or r['tall_product']!=layout or r['transpose_input']!=(m<n)
                    or r['flags']!=base+['--tall-product',layout]
                    or (r['tall_final']=='direct')!=direct or any(r['guarded_qr_status'])
                    or min(r['sweeps'])<=r['band_sweeps']):
                raise ValueError(f'incorrect packed transpose path {name}')
            if layout!='packed-columns':
                peer=group+'/'+case.replace('_'+variant+'_','_direct_' if direct else '_transposed_')
                fields=('case','mode','binary_sha256','input_sha256','outputs','sweeps',
                        'guarded_qr_status','refined_tail_rows')
        if group=='graph_radix':
            check_preset(name,r)
            if (r['refresh_digits'],r['refresh_radix'],r['refresh_digit_scale'])!=(6,256,64):
                raise ValueError('wrong digit decomposition '+name)
        if group in ('encode_six','encode_seven'):
            from check_digits import vectors
            op,m,n,mode,large,_,d=r['params']
            if (op!='digits' or d!=(6 if group=='encode_six' else 7)
                    or r['scope']!='simulator_only' or not 0<m*n<=2**21 or large not in (0,1)
                    or mode not in (0,1,3,4) or case!=f'd{d}_{m}_{n}_mode{mode}_large{large}'):
                raise ValueError('invalid digit test '+name)
            x,y=vectors(m,n,mode,d,large)
            if (r['input_sha256']!=hashlib.sha256(x.tobytes()).hexdigest() or r['size']!=y.size
                    or r['output_sha256']!=hashlib.sha256(y.tobytes()).hexdigest()):
                raise ValueError('different digit bytes '+name)
        if group in ('qr_guard','qr_replay'):
            row=panel_result(name,r,data,generated)
            if row:
                panels.append(row)
        if group=='graph_guard':
            choices=r['guarded_qr_status']
            if (r['tall_qr']!='guarded' or len(set(choices))!=1 or choices[0] not in (1,2,3)
                    or r['tall_final'] not in ('factor','polish') or r['tall_product']!='packed'):
                raise ValueError('missing panel decision '+name)
        if group=='graph_right':
            short='Q.bin' if r['transpose_input'] else 'Vt.bin'
            if r['tall_final']!='polish' or r['compensated_right64']!=(short in r['outputs']):
                raise ValueError('wrong short-side multiplication '+name)
        if group=='right_product':
            p=r['right_product']
            if (r['scope']!='simulator_only' or r['mode']!='polish64' or
                    p['params']!=['right64',64,64,0,0,0] or p['wt']!=r['outputs']['Vt.bin'] or
                    not all(re.fullmatch('[0-9a-f]{64}',p[k]) for k in ('wt','basis','output','log_hash')) or
                    not 0<=p['match_rounded']<=4096 or len(p['model_ticks'])!=1 or p['model_ticks'][0]<=0 or
                    p['errors']!=p['ldp_diagnostics'] or not 0<=p['rounded_max_error']<=p['max_error']+1e-20 or
                    not 0<=p['max_error']<=p['rounded_max_error']+2e-9 or not 0<=p['cpu_max_error']<1e-3):
                raise ValueError('invalid right product '+name)
            entry=dict(probe=name,product_ticks=p['model_ticks'][0],match_rounded=p['match_rounded'],
                       cpu_error=fmt(p['cpu_max_error']),aiv_error=fmt(p['max_error']),
                       rounded_error=fmt(p['rounded_max_error']))
            for label,metrics in [('cpu',p['cpu']),('aiv',stats),('rounded',p['rounded']),('double',p['double'])]:
                if any(metrics[k]!=stats[k] for k in ('s_mean','s_max','u_mean','u_max')):
                    raise ValueError('short product comparison changed the SVD '+name)
                for k in ('av_tail_max','av_tail_norm_a','v_mean','v_max','reconstruction'):
                    if not 0<=metrics[k]<math.inf:
                        raise ValueError('invalid product residual '+name)
                    entry[label+'_'+k]=fmt(metrics[k])
            products.append(entry)
        if group in ('graph_stack','graph_stackfloat'):
            if r['tall_product']!=r['variant'] or r['variant'] not in ('layered','stacked'):
                raise ValueError(f'wrong rectangular projection {name}')
            if r['variant']=='layered':
                peer=name.replace('_layered_','_stacked_')
                fields=('binary_sha256','input_sha256','outputs','sweeps')
        if group=='vec_sprint':
            targets=('vec_sort32',)
        elif group=='vec_sort32':
            targets=('vec_register','vec_wave')
        elif group=='vec_auto':
            targets=('vec_wave',)
        elif group=='vec_register':
            targets=('vec_wave',)
        else:
            targets=()
        for other_group in targets:
            key=other_group+'/'+case
            if key not in data:
                continue
            p=data[key]
            for f in ('params','sha256','work_sha256','init_sha256','scaled_sha256','outputs','sweeps'):
                if r.get(f)!=p.get(f) or p['scope']!='simulator_only':
                    raise ValueError('vector optimization changed '+f+' for '+key)
            other=p['model_ticks'][0]
            pairs.append(dict(reference=name,candidate=key,reference_ticks=t[0],candidate_ticks=other,
                              tick_reduction_pct=round(100*(1-other/t[0]),3),exact=True))
        if group=='vec_control':
            for method in ('vec_dense','vec_split','vec_both','vec_sums','vec_panel','vec16',
                           'vec_small','vec_small_split','vec_current','vec_mask_angle','vec_mask_rows','vec_sprint'):
                key=method+'/'+case
                if key not in data:
                    continue
                p=data[key]
                keys=('params','sha256','work_sha256','init_sha256','scaled_sha256')
                if any(r.get(k)!=p.get(k) for k in keys) or p['scope']!='simulator_only':
                    raise ValueError('different AIV probe input '+key)
                equal=(p['outputs']==r['outputs'] and p['sweeps']==r['sweeps'])
                if method in ('vec_current','vec_sprint') and not equal:
                    raise ValueError('different AIV result '+key)
                other=p['model_ticks'][0]
                pairs.append(dict(reference=name,candidate=key,reference_ticks=t[0],candidate_ticks=other,
                                  tick_reduction_pct=round(100*(1-other/t[0]),3),exact=equal))
        if group in ('dot_reduction','dot_rotation'):
            mode,d,cp,count,_,_=r['params']
            if (r['scope']!='camodel_only' or d not in (32,64,128) or cp%32 or
                not 32<=cp<=8192 or (d==128 and cp<1024) or
                not case.startswith(('original_', 'packed_'))):
                raise ValueError(f'bad refinement probe {name}')
            if group=='dot_reduction':
                if (mode!='dots' or count!=4 or r['dots']!=20 or len(r['corrected'])!=64 or
                    not 0<=r['cancellation_error']<=2**-40 or not 0<=r['max_scaled_error']<=2**-22):
                    raise ValueError(f'invalid compensated dot result {name}')
                fields=('params','rows','gram','corrected','max_scaled_error','cancellation_error')
            else:
                if (mode!='pairs' or len(r['active'])!=count or count not in (6,14) or
                    r['active'][:6]!=[0,0,0,0,1,1]):
                    raise ValueError(f'invalid rotation probe {name}')
                fields=('params','rows','gram','rotation','flags','active')
            if case.startswith('original_'):
                peer=name.replace('/original_','/packed_')
                if peer in data and r['binary_sha256']==data[peer]['binary_sha256']:
                    raise ValueError('expected distinct compensated-dot builds')
        if group in ('tail_split','tail_owner'):
            mode,n,d,parallel,wide,reserved,exponent=r['params']
            case_id,side,which=map(int,case.split('_'))
            if (r['scope']!='simulator_only' or mode!='tail64' or n!=d or n!=64
                    or (wide,parallel)!=(side,which) or wide not in (0,1) or parallel not in (0,1)
                    or reserved or not -40<=exponent<=40 or r['sha256']!=cases[case_id]
                    or r['sha256']!=generated[r['case']] or not 1<=r['sweeps']<=100
                    or not 0<=r['refined']<=8 or not 0<=stats['s_max']<5e-5
                    or set(r['outputs'])!={'sigma.bin','Q.bin','Vt.bin','result.bin'}):
                raise ValueError(f'invalid parallel correction {name}')
            if not parallel:
                peer=name[:-1]+'1'
                fields=('binary','case','sha256','basis','triangle','outputs','sweeps','refined','metrics')
                if peer in data and r['params'][4:]!=data[peer]['params'][4:]:
                    raise ValueError(f'changed orientation or scaling {name}')
            elif name[:-1]+'0' not in data:
                raise ValueError(f'missing serial control {name}')
            elif group=='tail_split' and not wide:
                peer='tail_owner/'+case
                fields=('params','case','sha256','basis','triangle','outputs','sweeps','refined','metrics')
        if group in ('band_probe','near_probe','mail_probe','cache_control','cache_generations'):
            verify_band(r)
            mode,n,width,b,q,v,passes,distance,*layout=r['params']
            compact=group!='band_probe'
            if r.get('compact',False)!=compact or layout!=([int(passes>0)] if compact else []):
                raise ValueError(f'wrong band schedule {name}')
            if (r['scope']!='simulator_only' or mode!='stage' or n!=4*b or width<n or
                passes!=r['passes'] or distance!=int(passes>0) or not q or not v):
                raise ValueError(f'invalid band probe {name}')
            if passes==0:
                peer=name.removesuffix('_p0')+'_p4'
                fields=('rows','binary','outputs','identity')
            if group=='near_probe' and 'mail_probe/'+case in data:
                peer='mail_probe/'+case
                fields=('rows','params','identity','outputs','sweeps','skips','cross_counts')
        if group in ('cache_control','cache_generations','graph_gencontrol','graph_generations'):
            if (not r['compact_pair_cache'] or not r['fused_skip']
                    or r['row_generations']!=group.endswith('generations')):
                raise ValueError(f'incorrect row generation setting {name}')
            if group=='cache_control':
                peer='cache_generations/'+case
                fields=('rows','params','identity','outputs','sweeps','skips',
                        'cross_counts','publish_counts','compute_counts')
            if group.startswith('graph'):
                if (r['scope']!='camodel_with_cpu_reference_ops' or r['variant']!='near'
                        or r['band_layout'] not in ('compact','grow') or not r['band_sweeps']
                        or min(r['sweeps'])<=r['band_sweeps']):
                    raise ValueError(f'invalid generation comparison {name}')
                if group=='graph_gencontrol':
                    peer='graph_generations/'+case
                    fields=('case','mode','flags','input_sha256','outputs','sweeps','band_layout')
        if group=='graph_route':
            flags=r['flags']
            order=flags[flags.index('--pair-order')+1]
            if (r['variant']!=order or r['scope']!='camodel_with_cpu_reference_ops' or
                not all(r[k] for k in ('compact_pair_cache','fused_skip','trim_refinement')) or
                not r['sweeps'] or min(r['sweeps'])<=r['band_sweeps']):
                raise ValueError(f'invalid graph route {name}')
            n=min(map(int,r['case'].split('_')[1:3]))
            for stage,option in [('stage1','--mp-fp16-block'),('stage3','--mp-fp32-block')]:
                if stage=='stage1' and r['seed_precision'] in ('none','qr'):
                    wanted='none'
                else:
                    b=int(flags[flags.index(option)+1])
                    nb=2*((n+2*b-1)//(2*b))
                    anti=order in ('auto','anti') or (order=='finish' and stage=='stage3')
                    wanted='xor' if not nb&(nb-1) else 'antidiagonal' if anti else 'circle'
                if r[stage+'_pair_order']!=wanted:
                    raise ValueError(f'unexpected {stage} task order {name}')
            if order=='auto':
                peer=name.replace('_auto_','_anti_')
                fields=('input_sha256','outputs','sweeps','binary_sha256')
        if group in ('graph_band','graph_near','graph_mail'):
            passes=int(r['flags'][r['flags'].index('--band-sweeps')+1])
            if (not passes or r['band_sweeps']!=passes or not r['band_width'] or
                r.get('band_layout','scan')!=('scan' if group=='graph_band' else 'compact') or
                not r['sweeps'] or min(r['sweeps'])<=passes):
                raise ValueError(f'missing complete sweep {name}')
            if group=='graph_near':
                peer='graph_mail/'+case
                fields=('params','flags','input_sha256','outputs','sweeps')
        if group in ('mail_probe','graph_mail'):
            if not (r['compact_pair_cache'] and r['fused_skip']):
                raise ValueError(f'compact cache or skip handshake disabled {name}')
            if group=='mail_probe' and not r['publish_counts']:
                raise ValueError(f'missing tagged Apply profile {name}')
        if group in ('aio_base','aio_fast'):
            mode,m,n,order,q,thin=r['params']
            single=m>n and n==64 and thin
            direct=group=='aio_fast' and m%64==n%64==0 and not order and not single
            if (not r.get('input_preserved') or r.get('aligned_io')!=direct or mode!='qr'
                or ('Q.bin' in r['outputs'])!=bool(q) or r['metrics']['gram_residual']>=2e-5
                or r['outputs']['R.bin']!=r['metrics']['r_sha256']):
                raise ValueError(f'wrong QR path or invalid result {name}')
            if group=='aio_base':
                peer='aio_fast/'+case
                fields=('params','sha256','outputs')
        if group=='graph_aligned':
            m,n=sorted(map(int,r['case'].split('_')[1:3]),reverse=True)
            aligned=m%64==n%64==0
            want_input=aligned and not r['qr_row_norm_order'] and not r['input_qr_single_panel']
            want_basis=n%64==0 and not r['basis_input_transposed']
            if (r['input_qr_aligned_io']!=want_input or r['basis_qr_aligned_io']!=want_basis):
                raise ValueError(f'wrong graph QR dispatch {name}')
        if group=='graph_tuned' or (group=='graph_panel' and r['variant']!='seed'):
            # The 64x64 seed comparison uses the same sparse-tail threshold.
            peer='graph_norms/'+case
            fields=('params','input_sha256','outputs','sweeps')
        if group=='micro_compiler':
            peer='micro_manual/'+case
            fields=('input_sha','outputs','state')
        if group=='twin_base':
            peer='twin/'+case
            fields=('params','sha256','outputs','sweeps')
        if group in ('twin','early_base','finish64_normalized'):
            peer='early/'+case
            fields=('params','sha256','outputs','sweeps')
            if group=='finish64_normalized':
                fields+=('scaled_sha256',)
        if group=='early':
            peer='merged/'+case
            fields=('params','sha256','outputs','sweeps')
        if group in ('graph_polish','tail_stage'):
            stage=group=='tail_stage'
            refine=r['mode']=='polish64' if stage else r['variant']=='polish'
            kind='polish64' if stage else 'polish'
            transpose=not stage and r['transpose_input']
            short='Q.bin' if transpose else 'Vt.bin'
            long='Vt.bin' if transpose else 'Q.bin'
            edited=r['refined_tail_rows'] if stage else r['refined_tail_rows'][0]
            if (not 0<=edited<=8 or (edited and (not refine or short not in r['outputs'])) or
                    (stage and r['params']!=['finish64',64,64,2 if refine else 0,1,1]) or
                    (not stage and r['tall_final']!=r['variant'])):
                raise ValueError(f'invalid refinement dispatch {name}')
            control=name.replace('_'+kind+'_','_'+kind.replace('polish','factor')+'_')
            if refine and control in data:
                base=data[control]
                keys=('sha256','work_sha256','init_sha256','scaled_sha256','sweeps','binary') if stage else (
                    'input_sha256','binary_sha256','sweeps','mode','qr_row_norm_order')
                if (any(r[k]!=base[k] for k in keys) or
                        set(r['outputs'])!=set(base['outputs']) or
                        any(r['outputs'][q]!=base['outputs'][q] for q in ('sigma.bin',long)) or
                        (not edited and r['outputs'][short]!=base['outputs'][short])):
                    raise ValueError(f'inconsistent factor comparison {name}')
                a=base['metrics' if stage else 'accuracy']
                residual='atu_tail_max' if transpose else 'av_tail_max'
                ortho='u_orth' if transpose else 'v_orth'
                tail_comparison.append(dict(reference=control,candidate=name,refined=edited,
                    fixed_outputs='sigma+'+long,side='AtU' if transpose else 'AV',
                    residual_before=fmt(a[residual]),residual_after=fmt(stats[residual]),
                    orth_before=fmt(a[ortho]),orth_after=fmt(stats[ortho]),
                    ticks_before=base['model_ticks'][0],ticks_after=t[0]))
        if group.startswith('ranks_'):
            if (r['reuse_output_norms']!=(group=='ranks_reuse') or r['params'][0]!='stage'
                    or not 1<=r['sweeps']<=100):
                raise ValueError(f'wrong stage dispatch {name}')
            if group=='ranks_legacy':
                peer='ranks_reuse/'+case
                fields=('params','sha256','work_sha256','init_sha256','outputs','sweeps')
        if group=='graph_norms':
            ring=r['stage3_pair_schedule']=='aiv_ring'
            if (r['fused_output_scale']!=ring or
                    r['seed_reuse_output_norms']!=(r['seed_precision']=='fp16') or
                    r['stage3_reuse_output_norms']!=(not ring and 'B_rot.bin' not in r['outputs'])):
                raise ValueError(f'wrong output handling {name}')
        if group=='panel_reference':
            peer='panel_single/'+case
            fields=('params','sha256','outputs')
        if group=='panel_cols':
            ref='panel_reference/'+case
            p=data[ref]
            if any(p[k]!=r[k] for k in ('params','sha256','outputs')):
                raise ValueError(f'column partition changed Q or R {name}')
            rt=p['model_ticks'][0]
            pairs.append(dict(reference=ref,candidate=name,reference_ticks=rt,candidate_ticks=t[0],
                              tick_reduction_pct=round(100*(1-t[0]/rt),3),exact=True))
        if group=='graph_column':
            peer='graph_panel/'+case
            fields=('params','input_sha256','outputs','sweeps')
        if group in ('graph_panel','graph_norms'):
            m,n=sorted(map(int,r['case'].split('_')[1:3]),reverse=True)
            eligible=m>n and m%64==0 and n==64 and 'full' not in r['flags']
            if (r['input_qr_single_panel']!=(eligible and not r['qr_row_norm_order']) or
                    r['left_qr_single_panel']!=(eligible and 'direct' not in r['flags'])):
                raise ValueError(f'incorrect panel QR dispatch {name}')
        if group in ('graph_column','graph_copy'):
            m,n=map(int,r['case'].split('_')[1:3])
            transposed=group=='graph_column' and r['basis_q_form']!='thin'
            # The pre-change copy binary predates both layout metrics.
            layout=(r['basis_input_transposed'],r['basis_in_place'])
            legacy=group=='graph_copy' and layout==(None,None)
            if not legacy and layout!=(transposed,transposed and min(m,n)%64==0):
                raise ValueError(f'incorrect QR descriptor {name}')
            if group=='graph_copy':
                peer='graph_column/'+case
                fields=('params','input_sha256','outputs','sweeps')
        if group=='gram_stage':
            c=r['counters']
            if case.startswith('baseline_'):
                peer='gram_stage/'+case.replace('baseline_','cache_',1)
                fields=('params','rows','sweeps','outputs')
            elif not (0<c['cross_gram_calls']<c['gram_job_calls'] and
                      0<c['diagonal_store_pairs']<=c['gram_job_calls']-c['cross_gram_calls']):
                raise ValueError(f'expected a mixture of cache hits and full Gram jobs {name}')
        if group=='skip_off':
            peer='skip_on/'+case
            fields=('gram','r_sha','flags_sha','jobs')
        if group.startswith('rotation') and not case.startswith('pair-base'):
            ref=group+'/pair-base_'+case.split('_',1)[1]
            fields=('params','rows','gram','flags','rotation')
            if ref in data:
                first=data[ref]
                if any(first[k]!=r[k] for k in fields):
                    raise ValueError(f'inconsistent rotations {name} vs {ref}')
                rt=first['model_ticks'][0]
                pairs.append(dict(reference=ref,candidate=name,reference_ticks=rt,candidate_ticks=t[0],
                                  tick_reduction_pct=round(100*(1-t[0]/rt),3),exact=True))
        if group=='qr_long' and not r['compute_q']:
            peer='qr_long/545-sort_thin'
            fields=('input_sha256','r_sha256')
        if group=='qr_reference':
            peer='qr_prefetch/'+case
            fields=('sha256','params')
        if group=='qr_long':
            pkey='qr_prefetch/545_qr_'+('thin' if r['compute_q'] else 'r')+'_1_1_1_16'
            if pkey in data:
                q=data[pkey]
                if (q['sha256']!=r['input_sha256'] or q['metrics']['r_sha256']!=r['r_sha256']
                        or not q['metrics'].get('permutation')):
                    raise ValueError('changed sorted R after prefetch')
                new=q['model_ticks'][0]
                pairs.append(dict(reference=name,candidate=pkey,reference_ticks=t[0],candidate_ticks=new,
                                  tick_reduction_pct=round(100*(1-new/t[0]),3),exact=True))
        if peer and peer in data:
            p=data[peer]
            if any(r[k]!=p[k] for k in fields):
                raise ValueError(f'bitwise check failed for {name} vs {peer}')
            if group=='qr_reference' and r['metrics']['r_sha256']!=p['metrics']['r_sha256']:
                raise ValueError('changed R after prefetch')
            other=p.get('model_ticks',[p.get('ticks',p.get('tick'))])[0]
            pairs.append(dict(reference=name,candidate=peer,reference_ticks=t[0],candidate_ticks=other,
                              tick_reduction_pct=round(100*(1-other/t[0]),3),exact=True))
    if set(p.name for p in directory.glob('*.csv.gz'))!=files:
        raise ValueError('unreferenced instruction export')
    if not all('micro_manual/'+str(i) in data for i in range(2112,2338,15)):
        raise ValueError('incomplete small spectrum coverage')
    if sum(r.get('zero',False) for r in data.values())!=8:
        raise ValueError('incomplete zero input coverage')
    tables={'summary.csv':table(probes),'comparisons.csv':table(pairs)}
    if actors:
        tables['actors.csv']=table(actors)
    if gram_timing:
        tables['gram_timing.csv']=table(gram_timing)
    if tail_comparison:
        tables['tail.csv']=table(tail_comparison)
    if products:
        tables['right_product.csv']=table(products)
    if panels:
        tables['guarded_qr.csv']=table(panels)
    return tables


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=ROOT/'evidence/aspect/model')
    parser.add_argument('--history',type=Path,default=ROOT/'evidence/balance/full/trials.jsonl.gz')
    parser.add_argument('--write',action='store_true',help='recreate the summary tables')
    a=parser.parse_args()
    for name,expected in verify(a.directory,a.history).items():
        path=a.directory/name
        if a.write:
            path.write_bytes(expected)
        if path.read_bytes()!=expected:
            raise ValueError(f'out of date {name}')
        print(name,expected.count(b'\n')-1,'verified')
