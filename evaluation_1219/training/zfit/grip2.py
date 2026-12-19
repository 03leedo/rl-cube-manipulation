from r3 import *
D=W/'grip'
D.mkdir(exist_ok=True)
def test(job):
 name,kind,seeds,angle=job
 model,xoff,yoff,rot=name.split('_')
 pol=load(model);e=setup(kind,seeds[0])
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
  for k in range(605):
   u=o.copy()
   u[:2]+=np.array([float(xoff),float(yoff)])*.001/scale['error_scale_m']
   u[3:5]=np.clip(u[:2]*scale['error_scale_m']/scale['fine_scale_m'],-1,1)
   u[:2]=np.clip(u[:2],-1,1)
   u[21]=np.clip(u[21]+np.deg2rad(float(rot))/np.pi,-1,1)
   u[22]=np.clip(u[21]*np.pi/.2,-1,1)
   if k==0 and not any(map(float,(xoff,yoff,rot))): assert np.allclose(u,o,atol=2e-6),(u,o)
   a=pol.predict(u,deterministic=True)[0]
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
  results.append(dict(early=early,seed=s,ok=bool(i['success']),n=n,push=peak,tc=tc,first=gr,zmax=zmax,T=(k+1)*.05,dx=p[0]*1000-390,dy=p[1]*1000,yaw=math.remainder(np.degrees(yaw),90)))
 return name,results
def report(name,v):
 print(name,len(v),sum(t["early"] for t in v),sum(t['ok'] for t in v),sum(t['ok'] and t['n']==1 for t in v),sum(t['push']>2 for t in v),sum(t['push']>5 for t in v),np.round(np.percentile([t['push'] for t in v],[50,90,100]),2),round(np.median([t['tc'] for t in v]),2),flush=True)
if __name__=='__main__':
 kind,angle=sys.argv[1:3];st,n=map(int,sys.argv[3:5]);names=sys.argv[5:]
 jobs=[(name,kind,list(range(st+j,st+n,4)),angle) for name in names for j in range(4)]
 out={k:[] for k in names}
 with Pool(min(12,len(jobs)),maxtasksperchild=2) as pool:
  for k,r in pool.imap_unordered(test,jobs):
   out[k]+=r
   if len(out[k])==n:
    v=sorted(out[k],key=lambda t:t['seed'])
    (D/f'{kind}_{angle}_{st}_{k}.json').write_text(json.dumps(v,default=float))
    report(k,v)
