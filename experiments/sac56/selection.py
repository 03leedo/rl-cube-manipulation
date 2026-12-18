from train import set_actor
from sim_mj import run,policy
import proxy
from wrist import jobs
import numpy as np, json
from multiprocessing import Pool
import torch
from robot.free_control import build_free_observation
def predict(c,s):
    x=np.array(build_free_observation(c,s,proxy.base),dtype=np.float32)
    return policy.predict(x,deterministic=True)[0].tolist()
proxy.predict=predict
def candidates():
 rows=list(map(json.loads,open('search.jsonl')))
 p={'raw':[0.]*6}
 for i in range(5):
    gen=sorted([r for r in rows if r['gen']==i],key=lambda r:-r['reward'])
    p['best'+str(i)]=gen[0]['params']
    p['mean'+str(i)]=np.mean([r['params'] for r in gen[:4]],0).tolist()
 return p
P=candidates()
def evaluate(arg):
    name,scale,turn,index,source=arg
    set_actor(P[name])
    if source=='mj':r=run((20410+index,[12,13,15,17][index%4],[2,3,4,1,3][index%5],scale,turn,21.76,20))
    else:r=proxy.run(**dict(list(jobs(12,20410))[index],scale=scale,turn=turn,limit=20))
    r.update(name=name,source=source)
    return r
def launch(path,names,n):
    with Pool(14) as pool,open(path,'w') as f:
        for r in pool.imap(evaluate,[(name,sc,tr,i,src) for i in range(n) for name,sc,tr in names for src in ['mj','proxy']]):
            print(json.dumps(r),file=f,flush=True)
if __name__=='__main__':
 launch('selection.jsonl',[(name,sc,tr) for name in ['raw','best1','best2','best3','mean1','mean4'] for sc,tr in [(.28,.085),(.2,.06)]],10)
