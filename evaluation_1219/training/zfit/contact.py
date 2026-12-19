from r3 import *
for name,s in [('rb3',77061),('rb3',77119),('xy5',77078),('xy5',77158)]:
 e=setup('low',s);pol=load(name);e.scenario_seed=s
 r=np.random.default_rng(s)
 x,y,yaw=r.uniform(.27,.33),r.uniform(-.06,.06),r.uniform(-3.14,3.14)
 o,_=e.reset(seed=s,options=dict(placement=dict(x_m=x,y_m=y,yaw_rad=yaw)))
 print(name,s,np.round([x*1000,y*1000,math.remainder(math.degrees(yaw),90)],2))
 last=(True,False,False);count=0
 for k in range(610):
  o,_,done,trunc,i=e.step(pol.predict(o,deterministic=True)[0])
  m=e._measured;p=e._cube_pose().center
  key=e.controller.open_command,m['contacts'].fixed_jaw,m['contacts'].moving_jaw
  if last!=key or done or trunc or k%100==99:
   if count<10 or done or trunc:print(round(.05*(k+1),2),int(key[0]),int(key[1]),int(key[2]),np.round(p*1000,1),np.round((p-m['eef'])*1000,1))
   count+=1
  last=key
  if done or trunc:break
