import json, subprocess, time
from pathlib import Path
from check_device import check, matrix
root=Path('/home/zhushengrui/cgesvdj-opt-20261224')
binary=root/'current-tournament/build-threshold/cgesvdj_main'
run=root/('threshold-tune-'+time.strftime('%H%M%S')); run.mkdir()
configs=[(2,4,1,2,1e-4),(3,4,1,2,1e-4),(2,4,1,2,1e-2),(2,4,1,1,1e-4),(2,1,1,2,1e-4),(1,4,1,2,1e-4)]
rows=[]
for qr,band,local,coarse,threshold in configs:
 out=run/f'qr{qr}-band{band}-local{local}-coarse{coarse}-threshold{threshold}'
 command=[str(binary),'0','8192','8192',str(root/'inputs-8192/complex-8192-cond10000'),str(out),'--block','32','--initial-sweeps','0','--basis-steps',str(qr),'--band-passes',str(band),'--tolerance','1e-6','--pipeline','on','--band-cycle','on','--local-sweeps',str(local),'--coarse-sweeps',str(coarse),'--coarse-tolerance',str(threshold),'--repeat','1','--compute-u','off','--compute-vh','off']
 print('START',qr,band,local,coarse,flush=True)
 try:
  result=subprocess.run(command,text=True,capture_output=True,timeout=180)
  row=dict(qr=qr,band=band,coarse=coarse,threshold=threshold,local=local,returncode=result.returncode,command=command)
  if (out/'metrics.json').exists(): row['metrics']=json.loads((out/'metrics.json').read_text())
  (out.parent/(out.name+'.log')).write_text(result.stdout+result.stderr)
 except subprocess.TimeoutExpired:
  row=dict(qr=qr,band=band,coarse=coarse,threshold=threshold,local=local,timeout=True)
 rows.append(row); (run/'records.json').write_text(json.dumps(rows,indent=2)); print(json.dumps(row),flush=True)
print('FINISHED',run,flush=True)
