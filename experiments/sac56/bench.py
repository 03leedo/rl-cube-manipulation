"""Evaluate checkpoint trajectories without loading a driver or opening a ROS connection."""
import os,sys,json,time,copy,math
from multiprocessing import Pool
from pathlib import Path
from sim_mj import MODEL,run,policy,REFS
from wrist import jobs,task
from report import stats
import numpy as np
def evalcase(a):
    if isinstance(a,dict):return task(a)
    return run(a)
def spec():
    return ([(56100+i,[12,13,15,17][i%4],(2,3,4)[i%3],1,1,21.76,30) for i in range(48)]
      +[(i,14,3,1,1,21.76,30) for i in REFS]
      +[(58300+i,kp,0,1,1,0,30) for i in range(16) for kp in [0,16]]
      +list(jobs(24,57200)))
def evaluate(out):
    print(MODEL,'steps',policy.num_timesteps,'updates',policy._n_updates,flush=True)
    with Pool(int(os.getenv('POOL','8'))) as pool,open(out,'w') as f:
        group=[]
        for i,r in enumerate(pool.imap(evalcase,spec()),1):
            print(json.dumps(r),file=f,flush=True)
            group.append(r)
            if i in [48,54,86,110]:stats(group);group=[];sys.stdout.flush()
if __name__=='__main__':evaluate(sys.argv[1])
