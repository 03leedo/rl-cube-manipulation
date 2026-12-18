from sim_mj import REFS,run,base,MODEL
from multiprocessing import Pool
import json,sys
import numpy as np
def sim(a):
 i,y=a; seed=96100+i
 REFS[seed]=(.2989,-.0125,-.043) if i%2==0 else (.2986,-.01932,-.46548)
 base['control']['place_offset_xy_m']=[-.014,y/1000]
 r=run((seed,[12,13,15,17,14][i%5],(2,3,4)[i%3],1,1,21.76,26.6))
 return dict(r,y=y)
if __name__=='__main__':
 n=24
 jobs=[(i,y) for y in [-7,-4,-10,-2,-12] for i in range(n)]
 with Pool(12) as pool,open('lateral.jsonl','w') as f:
  b=[]
  for r in pool.imap(sim,jobs):
   print(json.dumps(r),file=f,flush=True)
   b.append(r)
   if len(b)==n:
    print(r['y'],sum(i['reason']=='success' for i in b),sum(bool(i['again']) for i in b),np.median([i['rel'][3:5] for i in b if i['rel']],axis=0),sum(i['push']>5 for i in b),flush=True)
    b=[]
