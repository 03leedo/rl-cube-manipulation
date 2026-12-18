from selection import *
import sim_mj
from sim_mj import REFS
def study(a):
    name,scale,turn,index,src=a
    set_actor(P[name])
    sim_mj.base['control']['full']['min_height_m']=.0189
    proxy.base['control']['full']['min_height_m']=.0189
    if src=='mj':
        seed=index if index<6 else 29000+index
        r=run((seed,[12,13,15,17][index%4],(2,3,4)[index%3] if index>=6 else 3,scale,turn,21.76,18))
    else:
        if index<6:
            xy=REFS[index]
            kw=dict(seed=index,xy=xy[:2],yaw=xy[2],lag=3,gain=.50,sag=.020,mode='long')
        else:kw=list(jobs(20,37500))[index]
        r=proxy.run(**dict(kw,scale=scale,turn=turn,limit=17))
    r.update(name=name,source=src)
    return r
if __name__=='__main__':
 with Pool(15) as pool,open('screen.jsonl','w') as f:
    for r in pool.imap(study,[(name,sc,.075,i,src) for i in range(18) for name in ['best1','best3','mean4'] for sc in [.28,.32,.36] for src in ['mj','proxy']]):
        print(json.dumps(r),file=f,flush=True)
