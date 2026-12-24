import json, subprocess, time
from pathlib import Path
from check_device import check, matrix
root=Path('/home/zhushengrui/cgesvdj-opt-20261224')
binary=root/'current-tournament/build-local/cgesvdj_main'
run=root/('local-tune-'+time.strftime('%H%M%S')); run.mkdir()
rows=[]
for local in [2,4]:
 for m,n,kind,cores,basis in [(64,64,'random',1,0),(128,128,'condition10000',20,3),(512,512,'random',20,0),(131,195,'random',20,3),(195,131,'random',20,3),(33,31,'zero',2,0)]:
  options=['--block','32','--pipeline','on','--local-sweeps',str(local),'--basis-steps',str(basis),'--initial-sweeps','0','--band-passes','4','--band-cycle','on']
  print('SMOKE',local,m,n,kind,flush=True)
  result=check(binary,0,matrix(m,n,kind,1349),cores=cores,repeat=2,options=options)
  rows.append(dict(local=local,m=m,n=n,kind=kind,**result)); (run/'smoke.json').write_text(json.dumps(rows,indent=2))
print('SMOKE_PASSED',len(rows),flush=True)
configs=[(3,4,'1e-6',2),(2,8,'1e-6',2),(3,4,'1e-6',4),(3,4,'1e-5',2),(2,8,'1e-5',2),(3,4,'1e-5',4)]
rows=[]
for qr,band,tol,local in configs:
 out=run/f'qr{qr}-band{band}-tol{tol}-local{local}'
 command=[str(binary),'0','8192','8192',str(root/'inputs-8192/complex-8192-cond10000'),str(out),'--block','32','--initial-sweeps','0','--basis-steps',str(qr),'--band-passes',str(band),'--tolerance',tol,'--pipeline','on','--band-cycle','on','--local-sweeps',str(local),'--repeat','1','--compute-u','off','--compute-vh','off']
 print('START',qr,band,tol,local,flush=True)
 try:
  result=subprocess.run(command,text=True,capture_output=True,timeout=180)
  row=dict(qr=qr,band=band,tolerance=tol,local=local,returncode=result.returncode,command=command)
  if (out/'metrics.json').exists(): row['metrics']=json.loads((out/'metrics.json').read_text())
  (out.parent/(out.name+'.log')).write_text(result.stdout+result.stderr)
 except subprocess.TimeoutExpired:
  row=dict(qr=qr,band=band,tolerance=tol,local=local,timeout=True)
 rows.append(row); (run/'records.json').write_text(json.dumps(rows,indent=2)); print(json.dumps(row),flush=True)
print('FINISHED',run,flush=True)
