from pathlib import Path
import time,os,sys,subprocess,zipfile
candidates=[('mix60','policies/free_sac_56_mix/policy_final.zip')]+[(k+str(s),f'runs/{k}/policy_{s}000.zip') for s in (80,100,120) for k in ('long','lagged')]
if len(sys.argv)>1:
 candidates=[(k+str(s),f'runs/{k}/policy_{s}000.zip') for s in (140,160,180) for k in sys.argv[1:]]
start=time.monotonic()
while candidates:
 if time.monotonic()-start>1100:raise TimeoutError(str(candidates))
 for name,p in candidates[:]:
    if not (Path(p).exists() and zipfile.is_zipfile(p)):continue
    print('Evaluating',name,flush=True)
    with open('runs/'+name+'.eval','w') as log:
        subprocess.run([sys.executable,'-u','bench.py','runs/'+name+'.jsonl'],env=dict(os.environ,SIM_MODEL=p),stdout=log,check=True)
    candidates.remove((name,p))
 if candidates:time.sleep(2)
