import json, subprocess, time
from pathlib import Path
from check_device import check, matrix
root=Path('/home/zhushengrui/cgesvdj-opt-20261224')
binary=root/'current-tournament/build-basisopt/cgesvdj_main'
run=root/('basisopt-tune-'+time.strftime('%H%M%S')); run.mkdir()
rows=[]
for coarse in [2,4]:
 for m,n,kind,cores,basis in [(64,64,'random',1,0),(128,128,'condition10000',20,3),(131,195,'random',20,3),(195,131,'random',20,3),(33,31,'zero',2,0)]:
  options=['--block','32','--pipeline','on','--coarse-sweeps',str(coarse),'--coarse-hf32','on','--basis-steps',str(basis),'--initial-sweeps','0','--band-passes','4','--band-cycle','on']
  print('SMOKE',coarse,m,n,kind,flush=True)
  result=check(binary,0,matrix(m,n,kind,1251),cores=cores,repeat=2,options=options)
  rows.append(dict(coarse=coarse,m=m,n=n,kind=kind,**result)); (run/'smoke.json').write_text(json.dumps(rows,indent=2))
print('SMOKE_PASSED',len(rows),flush=True)
configs=[(2,4,1,2,1e-6),(2,4,1,2,2e-6),(3,4,1,2,2e-6),(2,4,1,2,3e-6),(2,4,1,2,4e-6)]
rows=[]
for qr,band,local,coarse,tolerance in configs:
 out=run/f'qr{qr}-band{band}-local{local}-coarse{coarse}-tol{tolerance}'
 command=[str(binary),'0','8192','8192',str(root/'inputs-8192/complex-8192-cond10000'),str(out),'--block','32','--initial-sweeps','0','--basis-steps',str(qr),'--band-passes',str(band),'--tolerance',str(tolerance),'--pipeline','on','--band-cycle','on','--local-sweeps',str(local),'--coarse-sweeps',str(coarse),'--coarse-hf32','on','--repeat','1','--compute-u','off','--compute-vh','off']
 print('START',qr,band,local,coarse,tolerance,flush=True)
 try:
  result=subprocess.run(command,text=True,capture_output=True,timeout=180)
  row=dict(qr=qr,band=band,coarse=coarse,local=local,tolerance=tolerance,returncode=result.returncode,command=command)
  if (out/'metrics.json').exists(): row['metrics']=json.loads((out/'metrics.json').read_text())
  (out.parent/(out.name+'.log')).write_text(result.stdout+result.stderr)
 except subprocess.TimeoutExpired:
  row=dict(qr=qr,band=band,coarse=coarse,local=local,timeout=True)
 rows.append(row); (run/'records.json').write_text(json.dumps(rows,indent=2)); print(json.dumps(row),flush=True)
print('FINISHED',run,flush=True)
