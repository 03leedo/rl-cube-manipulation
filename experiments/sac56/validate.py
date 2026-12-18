"""Paired comparison. SIM_MODEL selects one checkpoint directory, see README."""
from sim_mj import launch, MODEL, REFS
import wrist,sys
name=MODEL.parent.name
if __name__=='__main__':
 if sys.argv[1]=='mj':
    jobs=[(56100+i,[12,13,15,17][i%4],(2,3,4)[i%3],1,1,21.76,30) for i in range(48)]
    jobs += [(i,14,lag,1,1,21.76,30) for i in REFS for lag in [3]]
    jobs += [(58300+i,kp,0,1,1,0,30) for i in range(32) for kp in [0,16]]
    launch(name+'_mu.jsonl',jobs)
 else:
    j=list(wrist.jobs(48,57200))
    j += [dict(seed=i,xy=xy[:2],yaw=xy[2],lag=3,gain=.50,sag=.020,mode='long',limit=30,tracefile='runs/'+name+'_arm.csv' if i==0 else None) for i,xy in REFS.items()]
    j += [dict(seed=41000+lag,lag=lag,mode=mode,limit=30) for lag in [1,2,3,4] for mode in ['blind','glitch','shift','bias','clear','reveal']]
    wrist.launch(name+'_arm.jsonl',j)
