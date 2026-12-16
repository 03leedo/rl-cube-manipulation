from learning.env import load_config,PickPlaceEnv
from robot.ready import plan
from robot.adapter import Arm,read_yaml
import numpy as np,mujoco
cfg=load_config('policies/descend_ftpc_n_s12/config_resolved.yaml')
env=PickPlaceEnv(config=cfg,variant='smooth')
env.reset(seed=0,options={'placement':dict(x_m=.2643,y_m=-.0013,yaw_rad=.045)})
arm=Arm(read_yaml('config.yaml'))
q=(np.array([2120,973,3079,2611,3133,2457])-2048)*np.pi/2048
path=plan(arm,q,None,.05)
m,d=env.model,env.data
seen={}
for j,(q,t) in enumerate(path):
 pose=q.copy();pose[5]-=.28
 env.robot.set_pose(pose);mujoco.mj_forward(m,d)
 for c in d.contact:
  names=tuple(m.body(m.geom_bodyid[i]).name for i in c.geom)
  if names not in seen: seen[names]=(j,c.dist)
 if not j:
  print('grav',d.qfrc_bias[:6]); print('joint', [m.joint(i).name for i in range(m.njnt)])
print(len(path),seen)
env.close()
