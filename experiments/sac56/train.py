"""Reward-based cross-entropy search in the pretrained SAC actor bias subspace.
Only weights change. Input, architecture, controller, task, thresholds and limits remain intact.
"""
import numpy as np, json, torch, sys, os, math
from multiprocessing import Pool
from sim_mj import run,policy
actor=policy.actor
layer=actor.latent_pi[0]
B=layer.bias.detach().clone()
# Directions spanned by pairs of coarse and fine position feature weights.
D=torch.stack([layer.weight[:,k]/150+layer.weight[:,k+3]/10 for k in (0,1,2,6,7,8)]).detach()
def set_actor(params):
    with torch.no_grad():layer.bias.copy_(B+torch.tensor(params,dtype=B.dtype)@D)
def episode(a):
    p,seed,kp,lag=a
    set_actor(p)
    r=run((seed,kp,lag,.28,.085,21.76,17.5))
    tv=sum(r[k][1] or 0 for k in ('approach','carry'))
    cost=.003*tv+.025*r['push']+.05*(r['release'] or 18)
    score=1.5*(r['lift']>=10)+1*(r['release']!=None)+4*r['placed']+2*r['clear']+1*r['stay']-2*r['again']-cost
    if r['rel']:
        score-=.08*min(28,math.dist(r['rel'][3:5],[390,0]))+.04*abs(r['rel'][2]-18)
    return score,r['placed'],r['clear'],r['stay']
def train():
    rng=np.random.default_rng(2601216)
    mean=np.array([0.,0.,1.,3.5,-1.,2.])
    dev=np.array([1.7,1.3,1.5,2.5,1.2,2.])
    with Pool(13) as pool,open('search.jsonl','w') as log:
        for gen in range(5):
            X=np.vstack([np.zeros(6),mean,rng.normal(mean,dev,size=(10,6))]).clip([-4,-4,-2,-2,-5,-2],[4,4,5,8,3,7])
            trials=[(1,13,3),(2,16,4),(0,14,2)]+[(11800+gen*4+j,[13,16,15,12][j],[1,3,2,4][j]) for j in range(4)]
            v=np.array(pool.map(episode,[(p,*t) for p in X for t in trials],chunksize=1)).reshape(len(X),len(trials),4)
            reward=v[:,:,0].mean(1)-.009*np.linalg.norm(X,axis=1)
            best=np.argsort(-reward)[:4]
            for i,p in enumerate(X): print(json.dumps(dict(gen=gen,params=p.tolist(),reward=reward[i],scores=v[i].tolist())),file=log,flush=True)
            mean=X[best].mean(0)
            dev=.5*dev+.5*np.maximum(.35,X[best].std(0))
            print(gen,'base/top',round(reward[0],2),round(reward[best[0]],2),'best',X[best[0]].round(2),'mean',mean.round(2),flush=True)
            set_actor(mean);policy.save('runs/mean%d'%gen)
            set_actor(X[best[0]]);policy.save('runs/best%d'%gen)
if __name__=='__main__':train()
