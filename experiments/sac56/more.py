from selection import *
P.update(z1=[0,0,4,0,0,2],z2=[0,0,5,6,-1,4],z3=[0,0,4,8,0,6],z4=[0,-1,3,8,0,4],z5=[0,0,3,10,0,1],z6=[0,0,1,6,-1,2])
def assess(arg):
    name,scale,turn,index=arg
    set_actor(P[name])
    r=run((29000+index,[12,13,15,17][index%4],(2,3,4)[index%3],scale,turn,21.76,17))
    r.update(name=name,source='mj');return r
if __name__=='__main__':
 pairs=[(k,.28,.085) for k in ['z1','z2','z3','z4','z5','z6','best1','best3','raw']]+[(k,.36,.075) for k in ['best1','raw','mean4']]+[(k,.48,.1) for k in ['mean4','raw']]
 with Pool(15) as pool,open('check2.jsonl','w') as f:
    for r in pool.imap(assess,[(name,sc,tr,i) for i in range(18) for name,sc,tr in pairs]):
        print(json.dumps(r),file=f,flush=True)
