from train import *
import sim_mj
from selection import P
old=actor.mu.bias.detach().clone()
def change(p):
    set_actor(p[:6])
    with torch.no_grad():
        actor.mu.bias.copy_(old)
        actor.mu.bias[3]+=float(p[6])
    sim_mj.base['control']['full']['min_height_m']=.0189
def job(a):
    p,seed,kp,lag,b=a
    change(p)
    r=run((seed,kp,lag,.32,.075,b,18 if b else 23))
    tv=sum(r[k][1] or 0 for k in ('approach','carry'))
    score=1*(r['lift']>=10)+.7*(r['release']!=None)+4*r['placed']+1.5*r['clear']+1.5*r['stay']-1*r['again'] if b else 5*(r['reason']=='success')+3*r['placed']-2*(r['reason']=='cube_out_of_workspace')
    score-=.001*tv+.02*r['push']+.04*(r['release'] or 18)
    if r['rel']:score-=.05*min(25,math.dist(r['rel'][3:5],[390,0]))
    return score,r['placed'],r['stay'],r['reason']=='success'
def learn():
    rng=np.random.default_rng(44162)
    mean=np.array([-.4,2.8,-.4,7.,-1.,2.,-.10])
    dev=np.array([2.,2.,1.6,2.,1.5,1.5,.23])
    with Pool(11) as pool,open('balanced.jsonl','w') as log:
        for gen in range(6):
            X=np.vstack([P['best1']+[0.],mean,rng.normal(mean,dev,size=(10,7))]).clip([-5,-2,-4,0,-5,-2,-.65],[4,7,4,10,3,6,.65])
            trials=[(0,14,3,21.76),(1,13,3,21.76),(2,16,4,21.76)]+[(23800+gen*4+j,[12,16,14,17][j],[3,4,2,3][j],21.76) for j in range(4)]
            trials+=[(58300+int(i),k,0,0) for i,k in zip(rng.choice([0,4,8,9,15,17,20,21,22],3,replace=False),[0,16,0])]
            v=np.array(pool.map(job,[(p,*t) for p in X for t in trials],chunksize=1)).reshape(len(X),len(trials),4)
            reward=v[:,:,0].mean(1)-.009*np.linalg.norm(X,axis=1)
            best=np.argsort(-reward)[:4]
            for i,p in enumerate(X): print(json.dumps(dict(gen=gen,params=p.tolist(),reward=reward[i],scores=v[i].tolist())),file=log,flush=True)
            mean=X[best].mean(0)
            dev=.45*dev+.55*np.maximum([.35]*6+[.06],X[best].std(0))
            print(gen,round(reward[0],2),round(reward[best[0]],2),X[best[0]].round(2),mean.round(2),flush=True)
            change(mean);policy.save('runs/mixmean%d'%gen)
            change(X[best[0]]);policy.save('runs/mixbest%d'%gen)
if __name__=='__main__':learn()
