from pathlib import Path
from learning.env import load_config,PickPlaceEnv
from learning.evaluate import load_sac,run_trial,trial_row
import numpy as np,yaml,json
run=Path('policies/descend_ftpc_n_s12')
cfg=load_config(run/'config_resolved.yaml')
policy=load_sac(run/'policy.zip')
env=PickPlaceEnv(config=cfg,variant='smooth')
q=yaml.safe_load(open('config.yaml'))['real']['ready_joint_positions_rad']
env.initial_qpos=np.array(q[:5]+[.35])
qs=[]
orig=env.robot.command
def command(q):
 qs.append(q.copy());return orig(q)
env.robot.command=command
for i,yaw in enumerate([-.0476632692,-.0088,0.,-.04]):
 pos=dict(x_m=.281917001,y_m=-.0022868244,yaw_rad=yaw)
 info,r=run_trial(env,policy,i,pos)
 print(json.dumps(trial_row(i,i,info,r),default=str),flush=True)
ticks=np.round(2048+np.array(qs)*4096/(2*np.pi));print(ticks.min(0),ticks.max(0))
env.close()
