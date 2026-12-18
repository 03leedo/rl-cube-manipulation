from sim_mj import run,base
from multiprocessing import Pool
import json
def one(x):
    i,k,s,t,m=x
    base['control']['full']['min_height_m']=m
    r=run((56100+i,[12,13,15,17][i%4],(2,3,4)[i%3],s,t,21.76,30))
    return dict(r,condition=k)
if __name__=='__main__':
    settings=[('XYZ',.32,1,.015),('yaw',1,.075,.015),('both',.32,.075,.015),('settings',.32,.075,.0189)]
    with Pool(5) as pool,open('ablation.jsonl','w') as f:
        for r in pool.imap(one,[(i,*k) for i in range(24) for k in settings]): print(json.dumps(r),file=f,flush=True)
