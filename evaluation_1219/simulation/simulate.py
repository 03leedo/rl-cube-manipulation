from pathlib import Path
import numpy as np,torch,os,json,csv,math,hashlib
from stable_baselines3 import SAC
import robot.free_control as fc,free_live
from learning.full_env import FullEnv
fc.FreeController=free_live.FreeController
fc.build_free_observation=free_live.build_free_observation
torch.set_num_threads(1)
V=Path(__file__).resolve().parent
def make():
 cfg=json.loads((V/'settings.json').read_text())
 q=np.array(cfg.pop('start_joints'))
 e=FullEnv(config=cfg)
 def start():
  e.robot.set_pose(np.r_[q,e.initial_qpos[5]])
  e._mj.mj_forward(e.model,e.data)
  e._check_initial_penetration(*e.initial_placement)
 e._randomize_start=start
 for j in e.robot.actuators[:5]:
  e.model.dof_frictionloss[e.model.jnt_dofadr[e.model.actuator_trnid[j,0]]]=0.
 return e
def run(name):
 policy=SAC.load(V/(name+'.zip'),device='cpu')
 e=make();rows=[]
 for s in range(10):
  o,i=e.reset(seed=s)
  assert not e._measured['contacts'].any_jaw and e._measured['gripper_open']
  frames=[];q=[];end=False
  while True:
   m=e._measured
   t=round(float(e.data.time),5)
   h=1000*e._tracker.bottom_height(m['pose'])
   row=[t,h,int(m['grasped']),int(i['lifted']),int(i['released']),int(i['bottom_inside']),int(i['supported']),float(i['hold_elapsed_s']),*m['pose'].center[:2]]
   if frames and frames[-1][0]==t:frames[-1]=row
   else:frames.append(row);q.append(e.data.qpos.copy())
   if end or t>=30:break
   o,_,done,trunc,i=e.step(policy.predict(o,deterministic=True)[0]);end=done or trunc
  assert np.allclose(np.diff(np.array(frames)[:,0]),.05)
  ok=bool(i['success'] and i['lifted'] and i['released'] and i['bottom_inside'] and i['supported'] and i['hold_elapsed_s']>=1.99999 and t<=30)
  x,y,yaw=e.initial_placement
  r=dict(trial=s+1,seed=s,x_m=x,y_m=y,yaw_rad=yaw,yaw_deg=math.degrees(yaw),success=int(ok),reason=i['termination_reason'] or 'time_limit',time_s=t,hold_s=round(i['hold_elapsed_s'],4),final_x_m=row[-2],final_y_m=row[-1],peak_bottom_mm=round(max(u[1] for u in frames),2))
  print(name,s,ok,t,r['reason'],r['hold_s'],frames[-1][2:7],flush=True);rows.append(r)
  np.savez(V/f'{name}_{s}.npz',q=q,f=frames)
 with open(V/f'{name}.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 e.close()
if __name__=='__main__':
 for n in ('GA3B',):run(n)
