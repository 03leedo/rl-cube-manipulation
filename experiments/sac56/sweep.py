from proxy import run
import numpy as np, json,sys
from multiprocessing import Pool
def jobs(n,offset,opts,mode='long',limit=14):
    for i in range(n):
        seed=i+offset
        rng=np.random.default_rng(seed)
        xy=[rng.uniform(.275,.325),rng.uniform(-.05,.05)]
        yaw=rng.uniform(-.78,.78)
        kw=dict(xy=xy,yaw=yaw,contact=rng.uniform(.252,.31),noise=.00045,lag=i%3,gain=rng.uniform(.38,.75),sag=rng.uniform(.013,.025),mode=mode,limit=limit,seed=seed)
        for sc,tr in opts:yield dict(kw,scale=sc,turn=tr)
def task(x):return run(**x)
def launch(file,j):
    with Pool(12) as pool,open(file,'w') as f:
        for r in pool.imap(task,j):print(json.dumps(r),file=f,flush=True)
if __name__=='__main__': launch('proxy_dev.jsonl',jobs(18,7610,[(1,1),(.375,.2),(.3,.15),(.25,.12),(.4,.12),(.35,.1)]))
