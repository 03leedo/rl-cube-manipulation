import numpy as np, json,sys
from multiprocessing import Pool
from proxy import run
def task(x):return run(**x)
def launch(file,j):
    with Pool(10) as pool,open(file,'w') as f:
        for r in pool.imap(task,j):print(json.dumps(r),file=f,flush=True)
def jobs(n,offset):
    for i in range(n):
        seed=i+offset
        rng=np.random.default_rng(seed)
        xy=[rng.uniform(.275,.325),rng.uniform(-.05,.05)]
        yaw=rng.uniform(-.78,.78)
        yield dict(xy=xy,yaw=yaw,contact=rng.uniform(.252,.31),noise=.00035,lag=[1,2,3,4][i%4],gain=rng.uniform(.38,.75),sag=rng.uniform(.013,.025),mode='long',limit=30,seed=seed)
if __name__=='__main__':
 launch('p_dev.jsonl',[dict(a,scale=sc,turn=tr,limit=18) for a in jobs(16,15200) for sc,tr in [(1,1),(.28,.085),(.23,.07),(.20,.06)]])
