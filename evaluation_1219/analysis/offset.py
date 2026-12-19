from simulate import *
from multiprocessing import Pool
def job(job):
 off,kind,j=job
 e=make()
 e.config['control']['place_offset_xy_m']=[off/1000,.004]
 policy=SAC.load(V/'GA3.zip',device='cpu')
 a=[]
 for s in range(91200+j,91248,2):
  rng=np.random.default_rng(s)
  options=None if kind=='random' else {'placement':dict(x_m=.30958+rng.uniform(-.004,.004),y_m=-.03016+rng.uniform(-.004,.004),yaw_rad=-.582+rng.uniform(-.07,.07))}
  o,i=e.reset(seed=s,options=options)
  assert abs(e.controller.place_xy[0]-.390-off/1000)<1e-6
  op=True;n=0;first=None;opening=None
  while True:
   o,_,done,tr,i=e.step(policy.predict(o,deterministic=True)[0])
   new=e.controller.open_command
   if op and not new:n+=1
   if new and not op and opening==None:opening=i['elapsed_s']
   if first is None and opening is not None and i['released'] and i['supported']:
    first=(i['cube_position_m'][0]*1000-390,i['cube_position_m'][1]*1000)
   op=new
   if done or tr:break
  a.append(dict(kind=kind,offset=off,seed=s,success=int(i['success']),closes=n,first_x=None if first is None else first[0],first_y=None if first is None else first[1],time=i['elapsed_s']))
 return a
if __name__=='__main__':
 with Pool(6,maxtasksperchild=2) as pool:rows=sum(pool.map(job,[(off,kind,j) for kind in ['near','random'] for off in [-10,-12,-14] for j in range(2)],chunksize=1),[])
 with open(os.environ['OUT']+'/GA3_offset.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 for kind in ['near','random']:
  for off in [-10,-12,-14]:
   q=[i for i in rows if i['kind']==kind and i['offset']==off]
   print(kind,off,sum(i['success'] for i in q),sum(i['success'] and i['closes']==1 for i in q),sum(i['closes']>1 for i in q),np.median([i['first_x'] for i in q if i['first_x'] is not None]))
