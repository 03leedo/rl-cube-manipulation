from sim_mj import REFS,run,base,MODEL
from multiprocessing import Pool
import json,sys
import numpy as np
def sim(a):
 i,x,y=a; seed=92310+i
 if i%2==0: REFS[seed]=(.2986,-.01932,-.46548)
 base['control']['place_offset_xy_m']=[x/1000,y/1000]
 r=run((seed,[12,13,15,17,14][i%5],(2,3,4)[i%3],1,1,21.76,26.6))
 return dict(r,aim=[x,y])
if __name__=='__main__':
 n=24
 jobs=[(i,x,y) for x,y in [(-4,3),(-14,-7),(-17,-10)] for i in range(n)]
 with Pool(10) as pool,open(sys.argv[1],'w') as f:
  b=[]
  for r in pool.imap(sim,jobs):
   print(json.dumps(r),file=f,flush=True)
   b.append(r)
   if len(b)==n:
    print(MODEL,r['aim'],sum(i['reason']=='success' for i in b),sum(i['again'] for i in b),np.median([i['rel'][3:5] for i in b if i['rel']],axis=0),sum(i['push']>5 for i in b),flush=True)
    b=[]

