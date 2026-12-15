import json, math, sys
from pathlib import Path
import numpy as np
from robot.adapter import read_yaml,Arm,forward_matrix,load_policy
from learning.evaluate import run_trial,trial_row
from learning.env import PickPlaceEnv
from stable_baselines3 import SAC
r=Path(__file__).parent
cfg=Path('config_real_draft.yaml')
c=read_yaml(cfg)
model='policies/policy_final.zip'
predict=load_policy(model,cfg,c)
s=json.loads((r/'pregrasp_summary.json').read_text())[0]
placement=dict(x_m=s['mean_xy_m'][0],y_m=s['mean_xy_m'][1],yaw_rad=math.radians(s['mean_yaw_deg']))
arm=Arm(c)
arm.configure_policy()
q=(np.asarray([2060,997,3092,2493,2954,2451])-2048)*np.pi/2048
result=dict(physical_execution=False,placement=placement)
try:arm.ready(q)
except ValueError as e:result['ready_error']=str(e)
q=np.array(arm.real['ready_joint_positions_rad'])
state=arm.state(forward_matrix(q[:5])[:3,3],q,placement)
result['policy_xy_from_ready']=predict(arm.controller,state).tolist()
print(result,flush=True)
env=PickPlaceEnv(cfg,variant="smooth")
policy=SAC.load(model,device='cpu')
try:
 info,reward=run_trial(env,policy,0,placement)
 result['simulation']=trial_row(1,0,info,reward)
 result['phase_times']=info['stage_entry_times_s']
 print(result['simulation'],flush=True)
 (r/'policy_check.json').write_text(json.dumps(result,indent=2,default=float))
finally:env.close()
