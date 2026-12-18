from pathlib import Path
import os
import numpy as np,json
from multiprocessing import Pool
from calibrated_proxy import run
from collections import defaultdict
import sys
def one(args):
 i,case,x,y=args
 rng=np.random.default_rng(161040+i)
 dx,dy=(0,0) if case=='zero' else np.array([.014,.011])+rng.normal(0,.002,2)
 r=run(xy=(.2986,-.01932) if i%2==0 else (rng.uniform(.275,.325),rng.uniform(-.05,.05)),yaw=-.46548 if i%2==0 else rng.uniform(-.78,.78),lag=[2,3,4][i%3],gain=rng.uniform(.45,.72),sag=rng.uniform(.013,.024),noise=.00032,mode='short',limit=26.6,seed=i,slip=(dx,dy) if case=='slip' else (0,0),vision=(dx,dy) if case=='vision' else (0,0),aim=(x,y))
 return dict(r,case=case,aim=[x,y],err_mm=[round(dx*1000,1),round(dy*1000,1)])
if __name__=='__main__':
 n=int(sys.argv[2]); jobs=[(i,case,x,y) for x,y in [(-4,3),(-10,-3),(-14,-7),(-17,-10)] for case in ['slip','vision','zero'] for i in range(n)]
 with Pool(10) as pool,open(sys.argv[1],'w') as f:
  block=[]
  for r in pool.imap(one,jobs):
   print(json.dumps(r),file=f,flush=True)
   block.append(r)
   if len(block)==n:
    print(r['case'],r['aim'],'controller success, true placement at end w/success, placed1, reclosed',sum(t['reason']=='success' for t in block),sum(t['reason']=='success' and t['inside'] for t in block),sum(t['placed'] for t in block),sum(t['again']>0 for t in block),flush=True)
    block=[]

