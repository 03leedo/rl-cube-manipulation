"""Vary only simulated environment, keeping the placement from the failed run."""
from sim_mj import REFS, MODEL,run
from multiprocessing import Pool
from tables import stats
import json
def test(a):
    seed,kp,lag=a
    REFS[seed]=REFS[0]
    return run((seed,kp,lag,1,1,21.76,30))
if __name__=='__main__':
    with Pool(7) as pool:
        rows=pool.map(test,[(64900+i,[12,13,15,17][i%4],(2,3,4)[i%3]) for i in range(24)])
    with open(MODEL.parent.name+'_repeat.jsonl','w') as f:
        for r in rows:print(json.dumps(r),file=f)
    print(MODEL,stats(rows))
