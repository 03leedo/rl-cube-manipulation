from r3 import *
D=W/'cam'
D.mkdir(exist_ok=True)
def test(job):
 name,kind,seeds,angle=job
 model,xoff,yoff,rot=name.split('_')
 pol=load(model);e=setup('low',seeds[0])
 if kind in ['delay','both']:e.config['training']['servo_response']['delay_s']=[.065,.140]
 from dataclasses import replace
 actual=e._controller_state
 def sensor(m):
  st=actual(m)
  if m['grasped']:return st
  x0,y0,z0=st.cube_position_m
  return replace(st,cube_position_m=(x0+bx,y0+by,z0),cube_yaw_rad=st.cube_yaw_rad+turn)
 e._controller_state=sensor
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
  rng=np.random.default_rng(s+1000000)
  rad,theta,turn=rng.uniform(0,.006),rng.uniform(0,6.283185307),rng.uniform(-.13,.13)
  bx,by=rad*np.cos(theta),rad*np.sin(theta)
  if kind not in ['cam','both']:bx=by=turn=0.
  o,_=e.reset(seed=s,options=dict(placement=dict(x_m=x,y_m=y,yaw_rad=yaw)))
  origin=e._cube_pose().center.copy()
  early=False;n=0;op=True;peak=0;tc=30;p0=0;gr=False;lift=False;zmax=0
  for k in range(605):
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
  results.append(dict(bx=bx,by=by,turn=turn,reason=i.get('termination_reason'),lift=bool(e.controller._lifted),early=early,seed=s,ok=bool(i['success']),n=n,push=peak,tc=tc,first=gr,zmax=zmax,T=(k+1)*.05,dx=p[0]*1000-390,dy=p[1]*1000,yaw=math.remainder(np.degrees(yaw),90)))
 return name,results
def report(name,v):
 print(name,len(v),sum(t["early"] for t in v),sum(t['ok'] for t in v),sum(t['ok'] and t['n']==1 for t in v),sum(t['push']>2 for t in v),sum(t['push']>5 for t in v),np.round(np.percentile([t['push'] for t in v],[50,90,100]),2),round(np.median([t['tc'] for t in v]),2),flush=True)


def job(v):
 name,kind,seeds,angle=v
 return name.split('_')[0],test(v)[1]
if __name__=='__main__':
 names=['rb3','ga1','ga2','ga3']
 jobs=[(name+'_0_0_0','both',list(range(90300+j,90360,3)),'diag') for name in names for j in range(3)]
 out={k:[] for k in names}
 with Pool(8,maxtasksperchild=2) as pool:
  for k,r in pool.imap_unordered(job,jobs):
   out[k]+=r
   if len(out[k])==60:
    v=sorted(out[k],key=lambda t:t['seed'])
    (D/f'{k}_both_new.json').write_text(json.dumps(v,default=float))
    report(k,v)

