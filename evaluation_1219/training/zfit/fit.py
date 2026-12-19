import os,sys,json,numpy as np,torch,twin,free_live
from multiprocessing import Pool
from stable_baselines3 import SAC
from pathlib import Path
import robot.free_control as fc
torch.set_num_threads(1)
fc.FreeController=free_live.FreeController
fc.build_free_observation=free_live.build_free_observation
W=Path(os.environ['W'])/'zfit'
from head import fit_head,replace_z
def task(arg):
 name,seeds=arg
 pol=SAC.load(W.parent/'servo_c.zip' if name in ('train','xy5') else W/(name+'.zip'),device='cpu')
 e=twin.make(off=(-.010,.004))
 e.config.setdefault('real',{})['free_z_gain']=.85
 e.config['training']['servo_response']=dict(delay_s=[.05,.10],tau_s=[.07,.13])
 results=[]
 for s in seeds:
  r=np.random.default_rng(s)
  x,y,yaw=r.uniform(.27,.33),r.uniform(-.06,.06),r.uniform(-3.14,3.14)
  if name!='train':
   v=twin.run(e,pol,s,(x,y,yaw));v.update(seed=s,y0=y)
   results.append(v)
   continue
  o,_=e.reset(seed=s,options=dict(placement=dict(x_m=x,y_m=y,yaw_rad=yaw)))
  assert e.controller.z_gain==.85
  obs=[];act=[];closed=[];pos=[]
  while True:
   a=pol.predict(o,deterministic=True)[0];obs.append(o);act.append(a);pos.append(e._measured['eef'].copy())
   o,_,d,t,i=e.step(a);closed.append(not e.controller.open_command)
   if d or t:break
  if not i['success']:continue
  z=np.asarray(pos)[:,2];closed=np.asarray(closed);idx=np.where(closed)[0]
  if len(idx)<15 or not closed[idx[0]:idx[-1]+1].all():continue
  top=(z>.044)
  carry=closed & top
  approach=(np.arange(len(z))<idx[0]) & top
  results.append((np.array(obs),np.array(act),carry,approach))
 if name=='train':return results
 return (name,results)
def train():
 with Pool(18) as pool:
  samples=sum(pool.map(task,[('train',list(range(73100+j,73244,18))) for j in range(18)]),[])
 print('training',len(samples),flush=True)
 pol=SAC.load(W.parent/'servo_c.zip',device='cpu')
 pol.actor.eval()
 for both in [False,True]:
  rows=[]
  for o,a,c,p in samples:
   b=a.copy();u=np.arange(-6,7);k=np.exp(-.5*(u/3)**2)
   b[:,2]=np.convolve(np.pad(a[:,2],6,mode='edge'),k/k.sum(),mode='valid')
   rows.append((o,b,c|p if both else c))
  o,b,c=[torch.tensor(np.concatenate(i),dtype=torch.float32) for i in zip(*rows)]
  base,delta=fit_head(pol.actor,o,b,c,.08)
  for alpha in [.65,1.0]:
   name=('both' if both else 'carry')+str(round(alpha*100))
   replace_z(pol.actor,base+alpha*delta)
   pol.save(W/(name+'.zip'),exclude=['demos'])
  replace_z(pol.actor,base)
def evaluate(names,st,n):
 jobs=[(name,list(range(st+j,st+n,6))) for name in names for j in range(6)]
 out={k:[] for k in names}
 with Pool(18) as p:
  for k,r in p.imap_unordered(task,jobs):
   out[k]+=r
   if len(out[k])==n:
    done=sorted(out[k],key=lambda v:v['seed'])
    (W/f'{k}_{st}.json').write_text(json.dumps(done,default=float))
    g=[i for i in done if i['ok']]
    print(k,len(g),sum(i['nb']==1 for i in g),*[np.round(np.percentile([i[t] for i in g],[50,90]),2) for t in ['wa','wc','T']],flush=True)
if __name__=='__main__':
 if sys.argv[1]=='train':
  train()
  evaluate(['xy5','both65','both100','carry65','carry100'],74100,72)
 else:evaluate(sys.argv[3:],int(sys.argv[1]),int(sys.argv[2]))
