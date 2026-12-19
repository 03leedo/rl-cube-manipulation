from r3 import *
D=W/'clean'
D.mkdir(exist_ok=True)
def test(job):
 name,kind,seeds,angle=job
 model,xoff,yoff,rot=name.split('_')
 pol=load(model);e=setup(kind,seeds[0])
 free_live.DX=float(xoff)/1000
 free_live.DY=float(yoff)/1000
 assert float(rot)==0
 scale=e.config['observation']
 results=[]
 for s in seeds:
  e.scenario_seed=s
  r=np.random.default_rng(s)
  x,y,yaw=r.uniform(.27,.33),r.uniform(-.06,.06),r.uniform(-3.14,3.14)
  if angle=='diag':yaw=np.deg2rad(r.uniform(40,45))*(-1 if s%2 else 1)
  if angle=='near':x,y,yaw=r.uniform(.281,.291),r.uniform(-.005,.005),np.deg2rad(r.uniform(-45,-40))
  o,_=e.reset(seed=s,options=dict(placement=dict(x_m=x,y_m=y,yaw_rad=yaw)))
  origin=e._cube_pose().center.copy()
  early=False;n=0;op=True;peak=0;tc=30;p0=0;gr=False;lift=False;zmax=0
  originals=[];teachers=[]
  for k in range(605):
   free_live.DX=free_live.DY=0.
   originals.append(e._observation())
   free_live.DX=float(xoff)/1000;free_live.DY=float(yoff)/1000
   teachers.append(o)
   a=pol.predict(o,deterministic=True)[0]
   o,_,done,trunc,i=e.step(a)
   new=e.controller.open_command
   p=e._cube_pose().center
   if op and not new:
    n+=1
    if n==1:tc=k*.05;p0=peak
   if n==0:early|=bool(e._measured["contacts"].any_jaw)
   if n==0:peak=max(peak,np.linalg.norm(p[:2]-origin[:2])*1000)
   if n==1 and not new:gr|=bool(e._measured['grasped']);zmax=max(zmax,p[2]*1000)
   op=new
   if done or trunc:break
  if i['success'] and n==1 and peak<1.0:
   np.savez(D/f'{s}.npz',obs=originals,teacher=teachers,close=round(tc/.05),early=early)
  results.append(dict(early=early,seed=s,ok=bool(i['success']),n=n,push=peak,tc=tc,first=gr,zmax=zmax,T=(k+1)*.05,dx=p[0]*1000-390,dy=p[1]*1000,yaw=math.remainder(np.degrees(yaw),90)))
 return name,results
def report(name,v):
 print(name,len(v),sum(t["early"] for t in v),sum(t['ok'] for t in v),sum(t['ok'] and t['n']==1 for t in v),sum(t['push']>2 for t in v),sum(t['push']>5 for t in v),np.round(np.percentile([t['push'] for t in v],[50,90,100]),2),round(np.median([t['tc'] for t in v]),2),flush=True)

@torch.no_grad()
def train():
 base=load('rb3');actor=base.actor;actor.eval()
 rows=[]
 for p in sorted(D.glob('*.npz')):
  with np.load(p) as d:
   w=(np.arange(len(d['obs']))<int(d['close'])).astype(float)*(0.35 if d['early'] else 1.)
   rows.append((d['obs'],d['teacher'],w))
 o,t,w=[np.concatenate(k) for k in zip(*rows)]
 print("clean",len(rows),"frames",len(o),flush=True)
 x=actor.latent_pi(torch.tensor(o,dtype=torch.float32))
 y=actor.latent_pi(torch.tensor(t,dtype=torch.float32))
 delta=(actor.mu(y)-actor.mu(x)).double()
 x=torch.cat((x.double(),torch.ones(len(x),1)),dim=1)
 w=torch.tensor(w)
 change=torch.linalg.solve(x.T@x+4*torch.eye(x.shape[1]),x.T@(delta*w[:,None]))
 prior=actor.mu.weight.clone();bias=actor.mu.bias.clone()
 for key,factors in [('ga1',[.65,.85,0,0,0]),('ga2',[1.,1.2,0,0,0]),('ga3',[.8,1,.4,.6,.6])]:
  mod=change*torch.tensor(factors)
  actor.mu.weight.copy_(prior+mod[:-1].T.float());actor.mu.bias.copy_(bias+mod[-1].float())
  base.save(W/(key+'.zip'),exclude=['demos'])
  print(key,mod.norm().item(),flush=True)
if __name__=='__main__':
 jobs=[('rb3_'+off+'_0',kind,list(range(88500+32*j,88532+32*j)),angle) for j,(off,kind,angle) in enumerate([('-2_2','low','diag'),('-1_2','low','diag'),('-2_3','low','diag'),('-1_1.5','low','any'),('-2_2','stress','diag'),('0_1.5','stress','any'),('-1_2','low','diag'),('-2_2','low','any')])]
 with Pool(8) as pool:
  for name,v in pool.imap_unordered(test,jobs):report(name,v)
 train()
