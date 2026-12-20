"""Export CAModel dumps with msprof op without opening an ACL context."""
import csv
import gzip
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile


def summarize(text, data):
    # Keep the profiler's duration. Summing per-PC execution times would double
    # count overlap, vector barriers and scalar instructions waiting for flags.
    times=re.findall(r'^\s*core0\.veccore0\s+([\d.]+)\s+([\d.]+)\s*$',text,re.M)
    if len(times)!=1 or 'Profiling data parse finished' not in text:
        raise ValueError('missing single-AIV simulator duration')
    return dict(source='msprof op simulator --export',scope='simulator_only',
                model_duration_us=float(times[0][0]),model_running_us=float(times[0][1]),
                warnings=text.count('[WARN]'),source_line_mapping='Lack of code info' not in text,
                **count_instructions(data))


def count_instructions(data):
    counts={}
    pcs=0
    for row in csv.DictReader(data.decode('utf-8-sig').splitlines()):
        pcs+=1
        item=counts.setdefault(row['pipe'],{})
        item[row['instr']]=item.get(row['instr'],0)+int(row['call_count'])
    if not pcs or not sum(sum(ins.values()) for ins in counts.values()):
        raise ValueError('empty instruction export')
    return dict(instruction_pcs=pcs,counts=counts,csv_sha256=hashlib.sha256(data).hexdigest())


def export_single_aiv(dump, dest, name):
    # The input, raw trace and per-address logs all remain temporary.
    # This only exports an existing software dump, never executes an operator.
    with tempfile.TemporaryDirectory(prefix='svd-msprof-') as work:
        target=Path(work)
        args=['msprof','op','simulator','--export='+str(Path(dump).resolve()),
              '--output='+str(target)]
        proc=subprocess.run(args,cwd=target,capture_output=True,text=True,timeout=1200)
        text=proc.stdout+'\n'+proc.stderr
        if proc.returncode:
            raise RuntimeError('simulator export failed\n'+text[-1024:])
        csv_path,=target.glob('OPPROF_*/simulator/core0.veccore0/*_instr_exe_*.csv')
        data=csv_path.read_bytes()
        report=summarize(text,data)
        (dest/(name+'.instr.csv.gz')).write_bytes(gzip.compress(data,mtime=0))
        return report


def collect_team(text, files, groups):
    """One CUBE and two Vector endpoints per group. Keep the profiler's
    running time separately from the duration including synchronization."""
    times=re.findall(r'^\s*(core\d+\.(?:cube|vec)core\d+)\s+([\d.]+)\s+([\d.]+)\s*$',text,re.M)
    expected={f'core{g}.{actor}' for g in range(groups)
              for actor in ('cubecore0','veccore0','veccore1')}
    if (len(times)!=3*groups or {name for name,_,_ in times}!=expected or
            set(files)!=expected or 'Profiling data parse finished' not in text):
        raise ValueError('incomplete simulator team')
    actors=[]
    for name,duration,running in sorted(times):
        details=count_instructions(files[name].read_bytes())
        counts=details.pop('counts')
        if not 0<=float(running)<=float(duration) or float(duration)<=0:
            raise ValueError('invalid simulator duration')
        actors.append(dict(actor=name,duration_us=float(duration),running_us=float(running),
                           pipes={k:sum(v.values()) for k,v in counts.items()},
                           barriers=sum(v.get('BAR',0) for v in counts.values()),**details))
    return dict(source='msprof op simulator --export',scope='simulator_only',groups=groups,
                actors=actors,warnings=text.count('[WARN]'),source_line_mapping='Lack of code info' not in text)


def export_team(dump, groups):
    with tempfile.TemporaryDirectory(prefix='svd-msprof-team-') as work:
        args=['msprof','op','simulator','--export='+str(Path(dump).resolve()),'--output='+work]
        proc=subprocess.run(args,cwd=work,capture_output=True,text=True,timeout=3600)
        text=proc.stdout+'\n'+proc.stderr
        if proc.returncode:
            raise RuntimeError('mixed simulator export failed\n'+text[-1024:])
        files=list(Path(work).glob('OPPROF_*/simulator/*/*_instr_exe_*.csv'))
        if len(files)!=groups*3:
            raise ValueError('expected one instruction table per endpoint')
        return collect_team(text,{p.parent.name:p for p in files},groups)
