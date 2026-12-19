from fit import *
import math
D=W/'refine'
D.mkdir(exist_ok=True)
def load(name):
 p=W.parent/'servo_c.zip' if name=='xy5' else W/(name+'.zip')
 return SAC.load(p,device='cpu')
def setup(kind,s):
 e=twin.make(off=(-.010,.004))
 e.config.setdefault('real',{})['free_z_gain']=.85
 e.config['training']['servo_response']=dict(delay_s=[.05,.10],tau_s=[.07,.13])
 if kind in ('low','difficult','stress'):
  # Initial joint posture from successful ready transitions. Keep simulated open calibration.
  def actual():
   r=np.random.default_rng(s+101010)
   q=np.r_[r.uniform(.105,.174),r.uniform(-1.620,-1.598),r.uniform(1.493,1.526),r.uniform(.668,.714),r.uniform(1.49,1.54),e.initial_qpos[5]]
   e.robot.set_pose(q)
   e._mj.mj_forward(e.model,e.data)
   e._check_initial_penetration(*e.initial_placement)
  e._randomize_start=actual
 if kind in ('hard','difficult'):
  e.config['training']['servo_response']=dict(delay_s=[.095,.155],tau_s=[.085,.14])
  e.config['model']['real_servo']['kp_range']=[35.,85.]
 if kind=='stress':
  e.config['training']['servo_response']=dict(delay_s=[.065,.14],tau_s=[.07,.13])
  e.config['model']['real_servo']['kp_range']=[30.,85.]
  e.config['training']['mismatch']=dict(xy_m=.006,z_m=.003,yaw_rad=.13)
  e._start_mismatch=type(e)._start_mismatch.__get__(e)
 return e
def runjob(job):
 name,kind,seeds,save=job
 pol=load(name)
 results=[]
 e=setup(kind,seeds[0])
 for s in seeds:
  if kind in ('low','difficult','stress'):e=setup(kind,s)
  r=np.random.default_rng(s)
  x,y,yaw=r.uniform(.27,.33),r.uniform(-.06,.06),r.uniform(-3.14,3.14)
  o,_=e.reset(seed=s,options=dict(placement=dict(x_m=x,y_m=y,yaw_rad=yaw)))
  assert e.controller.z_gain==.85
  obs=[];act=[];closed=[];pos=[];lift=[];wrist=[];goal=[];cpos=[]
  while True:
   a=pol.predict(o,deterministic=True)[0]
   if save:obs.append(o);act.append(a)
   o,_,done,trunc,i=e.step(a)
   closed.append(not e.controller.open_command);pos.append(e._measured['eef'].copy());lift.append(e.controller._lifted);wrist.append(e.robot.qpos()[4]);goal.append(e.controller.target);cpos.append(e._measured['pose'].center.copy())
   if done or trunc:break
  closed=np.asarray(closed);lift=np.asarray(lift); z=np.asarray(pos)[:,2]*1000
  cs=np.flatnonzero(np.diff(np.r_[False,closed].astype(int))>0)
  opens=np.flatnonzero(np.diff(np.r_[False,closed].astype(int))<0)
  first=cs[0] if len(cs) else len(z)-1
  last=opens[-1] if len(opens) else len(z)-1
  def extra(h):
   return float(np.sum(np.abs(np.diff(h)))-abs(h[-1]-h[0])) if len(h)>1 else 0.
  def carry(h):
   return float(max(0,np.sum(np.abs(np.diff(h)))-2*(h.max()-h[0]))) if len(h)>1 else 0.
  final=e._cube_pose().center
  retreat=z[last:]
  above=np.flatnonzero(retreat>=40.)
  wr2=extra(retreat[above[0]:]) if len(above) else None
  gpos=np.array(pos)
  clear=np.linalg.norm(gpos[-1,:2]-np.array(final[:2]))*1000
  isone=(len(cs)==1 and len(opens)==1)
  gap=float(np.linalg.norm(gpos[first,:2]-np.array([x,y]))*1000) if len(cs) else None
  v=dict(wr2=wr2,clear=clear,last_z=z[-1],one=isone,reachable=gap,seed=s,profile=kind,ok=bool(i['success']),nb=len(cs),T=len(z)*.05,wa=extra(z[~closed&~lift]),wc=carry(z[closed]),wr=extra(z[last:]),dx=final[0]*1000-390,dy=final[1]*1000,start_y=y*1000,close_err=float(np.linalg.norm(np.array(pos[first])[:2]-np.array(cpos[first])[:2])*1000),min_z=float(min(z)),max_roll=float(max(np.abs(wrist))),reason=i.get('termination_reason',''),lifted=bool(lift.any()))
  results.append(v)
  if save and i['success'] and len(cs)==1 and len(opens)==1:
   np.savez(D/f'train_{name}_{kind}_{s}.npz',obs=obs,act=act,z=z,close=first,release=last)
 return name,results
def batch(names,kind,start,n,save=False,workers=18):
 jobs=[(name,kind,list(range(start+j,start+n,6)),save) for name in names for j in range(6)]
 out={k:[] for k in names}
 with Pool(min(workers,len(jobs))) as pool:
  for k,r in pool.imap_unordered(runjob,jobs):
   out[k]+=r
   if len(out[k])==n:
    done=sorted(out[k],key=lambda v:v['seed'])
    (D/f'{k}_{kind}_{start}.json').write_text(json.dumps(done,default=float))
    g=[i for i in done if i['ok']]
    print(k,kind,len(g),sum(i['nb']==1 for i in g),*[np.round(np.percentile([i[t] for i in g],[50,90]),2) for t in ['wa','wc','wr','T']] if g else [],flush=True)
if __name__=='__main__':
 if sys.argv[1]=='data':
  jobs=[('xy5',kind,list(range(st+j,st+n,18)),True) for kind,st,n in [('base',75100,216),('low',75500,108),('difficult',75700,72)] for j in range(18)]
  with Pool(18) as pool:
   for k,r in pool.imap_unordered(runjob,jobs):print(r[0]['profile'],r[0]['seed'],len(r),sum(i['ok'] for i in r),flush=True)
 else:batch(sys.argv[4:],sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
