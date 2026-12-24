import json, subprocess, time
from pathlib import Path
root=Path('/home/zhushengrui/cgesvdj-opt-20261224')
run=root/('parameter-tune-'+time.strftime('%H%M%S'))
run.mkdir()
configs=[(2,4,'1e-6'),(2,8,'1e-6'),(3,4,'1e-5'),(2,4,'1e-5'),(2,8,'1e-5'),(1,8,'1e-5'),(3,8,'1e-5'),(2,6,'2e-5'),(3,4,'2e-5'),(0,8,'1e-5')]
rows=[]
for i,(qr,band,tol) in enumerate(configs):
 out=run/f'qr{qr}-band{band}-tol{tol}'
 command=[str(root/'cgesvdj-cycle'),'0','8192','8192',str(root/'inputs-8192/complex-8192-cond10000'),str(out),'--block','32','--initial-sweeps','0','--basis-steps',str(qr),'--band-passes',str(band),'--tolerance',tol,'--pipeline','on','--band-cycle','on','--repeat','1','--compute-u','off','--compute-vh','off']
 print('START',i,qr,band,tol,flush=True)
 try:
  result=subprocess.run(command,text=True,capture_output=True,timeout=150)
  row=dict(qr=qr,band=band,tolerance=tol,returncode=result.returncode,command=command)
  if (out/'metrics.json').exists(): row['metrics']=json.loads((out/'metrics.json').read_text())
  (run/f'{i}.log').write_text(result.stdout+result.stderr)
 except subprocess.TimeoutExpired:
  row=dict(qr=qr,band=band,tolerance=tol,timeout=True)
 rows.append(row)
 (run/'records.json').write_text(json.dumps(rows,indent=2))
 print(json.dumps(row),flush=True)
print('FINISHED',run,flush=True)
