from selection import *
import sim_mj
def opt(a):
    kind,seed,kp,lag,blackout=a
    p=P['best1'].copy()
    p[1]+=kind[0];p[2]+=kind[1]
    set_actor(p)
    sim_mj.base['control']['full']['min_height_m']=kind[2]
    r=run((seed,kp,lag,.32,.075,blackout,18 if blackout else 25))
    r.update(name=str(kind),source='mj' if blackout else 'normal')
    return r
if __name__=='__main__':
 x=[(y,z,.0189) for y in [1.5,3.,4.5] for z in [0.,-2.5]]+[(0,0,.015),(0,-2.5,.015),(0,-3,.0189),(-1.5,-2.5,.0189)]
 tasks=[(58300+i,0,0,0) for i in [0,4,8,9,15,17,20,21,22,2,3,5]]+[(29000+i,[12,13,15,17][i%4],(2,3,4)[i%3],21.76) for i in range(14)]
 with Pool(15) as pool,open('check3.jsonl','w') as f:
    for r in pool.imap(opt,[(k,*t) for t in tasks for k in x]):print(json.dumps(r),file=f,flush=True)
