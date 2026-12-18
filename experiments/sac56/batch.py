from proxy import run
from multiprocessing import Pool
import numpy as np,json
def job(a):
    try: return run(**a)
    except Exception as exc: return dict(error=repr(exc),args=a)
if __name__=='__main__':
 jobs=[dict(scale=sc,turn=tr,lag=l,gain=g,sag=s,mode='long',limit=12) for sc,tr in [(1,1),(1,.25),(.5,1),(.5,.25),(.375,.2)] for l in [0,1,2] for g in [.4,.65] for s in [.013,.023]]
 jobs += [dict(scale=sc,turn=tr,lag=l,mode=m,limit=12) for sc,tr in [(1,1),(.5,.25)] for l in [1,2] for m in ['clear','short','long','shift','bias','reveal']]
 with Pool(8) as pool,open('run.jsonl','w') as f:
    for r in pool.imap(job,jobs):
        print(json.dumps(r),file=f,flush=True)

