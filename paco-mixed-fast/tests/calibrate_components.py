#!/usr/bin/env python3
"""Capture 910B3 platform metadata and independent device component baselines.

--describe reads static settings only (no device context). Other modes must
pass the same physical-device preflight as the SVD measurements. No sensor
reading is interpreted as the energy of an individual kernel.
"""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess

from balance_guard import run_cli
from benchmark_balance import sha
from validate_mixed import preflight

KEYS=('ai_core_cnt','cube_core_cnt','vector_core_cnt','memory_size','l2_size','cube_freq',
      'cube_m_size','cube_n_size','cube_k_size','l0_a_size','l0_b_size','l0_c_size','l1_size','ub_size')
OPERATIONS=('copy_mib','fp32','fp16','int8')


def platform_settings(path):
    values={}
    for line in path.read_text().splitlines():
        key,_,value=line.partition('=')
        if key.strip() in KEYS:
            if key.strip() in values:
                raise ValueError('ambiguous platform attribute')
            values[key.strip()]=int(value.strip())
    if set(values)!=set(KEYS) or any(v<=0 for v in values.values()) or (
            values['ai_core_cnt'],values['cube_core_cnt'],values['vector_core_cnt'])!=(20,20,40):
        raise ValueError('wrong platform')
    return dict(source=path.name,sha256=sha(path),properties=values)


def sample():
    def smi(name):
        out=subprocess.check_output(['npu-smi','info','-t',name,'-i','7'],text=True,timeout=15)
        entries={}
        for line in out.splitlines():
            key,sep,value=line.partition(':')
            if sep:
                entries.setdefault(key.strip(),value.strip())
        if entries.get('NPU ID')!='7' or entries.get('Chip Count')!='1':
            raise ValueError('unrecognized device')
        return entries
    common=smi('common')
    usage=smi('usages')
    item={k:float(common[k]) for k in (
        'Aicore Count','Aicore Freq(MHZ)','Aicore curFreq(MHZ)','NPU Real-time Power(W)','Temperature(C)')}
    item.update({k:float(usage[k]) for k in (
        'Aicore Usage Rate(%)','Aivector Usage Rate(%)','Aicube Usage Rate(%)',
        'HBM Bandwidth Usage Rate(%)','HBM Capacity(MB)','HBM Usage Rate(%)')})
    if item['Aicore Count']!=20 or not all(math.isfinite(v) and v>=0 for v in item.values()):
        raise ValueError('invalid sensor data')
    item['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    return item


def interpret(row,kind,n):
    if (row['kind'],row['size'],row['warmups'],row['all_elements_checked'])!=(kind,n,1,True):
        raise ValueError('unmatched probe')
    t=row['stream_ms']
    if len(t)!=11 or not all(math.isfinite(i) and i>0 for i in t):
        raise ValueError('bad event samples')
    ms=median(t[1:])
    ans=dict(median_ms=ms,minimum_ms=min(t[1:]),maximum_ms=max(t[1:]))
    if kind=='copy_mib':
        ans.update(payload_GB_per_s=(n<<20)/ms/1e6,read_plus_write_GB_per_s=(n<<21)/ms/1e6)
    elif kind in OPERATIONS:
        ans['TOPS' if kind=='int8' else 'TFLOPS']=2*n**3/ms/1e9
    else:
        raise ValueError('unknown product')
    return ans


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--describe',action='store_true')
    p.add_argument('--binary',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--kinds',nargs='+',choices=OPERATIONS,default=list(OPERATIONS))
    p.add_argument('--orders',nargs='+',type=int,default=[4096,4672,4928,5184,5440,8000])
    a=p.parse_args()
    if not a.describe and not a.binary:
        p.error('supply --binary to run device measurements')
    if any(not 1024<=i<=8192 or i%64 for i in a.orders):
        p.error('product sizes must be multiples of 64 in 1024..8192')
    a.out.mkdir(exist_ok=True,parents=True)
    settings=platform_settings(Path(os.environ['ASCEND_HOME_PATH'])/
                               'aarch64-linux/data/platform_config/Ascend910B3.ini')
    settings['reader_sha256']=sha(Path(__file__))
    settings_path=a.out/'platform.json'
    if settings_path.exists() and json.loads(settings_path.read_bytes())!=settings:
        raise ValueError('changed platform or reader')
    settings_path.write_text(json.dumps(settings,indent=2)+'\n')
    if a.describe:
        print(settings_path)
        return
    binary=sha(a.binary)
    for kind in a.kinds:
        for n in ([256,512] if kind=='copy_mib' else a.orders):
            path=a.out/f'{kind}_{n}.json'
            if path.exists():
                r=json.loads(path.read_bytes())
                expected=interpret(r,kind,n)
                if r.get('binary')==binary and all(r[k]==v for k,v in expected.items()):
                    continue
                raise ValueError('unmatched checkpoint')
            log=path.with_suffix('.log')
            with log.open('w') as fp:
                preflight(fp)
                before=sample()
                if any(before[k] for k in ('Aicore Usage Rate(%)','Aicube Usage Rate(%)',
                                           'Aivector Usage Rate(%)','HBM Bandwidth Usage Rate(%)')):
                    raise RuntimeError('device in use')
                run_cli([str(a.binary.resolve()),'1',kind,str(n)],fp)
                fp.flush()
                after=sample()
            rec,=[json.loads(s) for s in log.read_text().splitlines() if s.startswith('{"kind":')]
            summary=interpret(rec,kind,n)
            rec.update(summary,binary=binary,log_sha256=sha(log),physical=7,logical=1,
                       before_launch=before,after_exit=after)
            path.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
            print(kind,n,summary,flush=True)


if __name__=='__main__':
    main()
