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
for i,yaw in enumerate([-.06786766715949,-.0088,0.,-.04]):
 pos=dict(x_m=.26458998364,y_m=-.00289575489,yaw_rad=yaw)
 info,r=run_trial(env,policy,i,pos)
 print(json.dumps(trial_row(i,i,info,r),default=str),flush=True)
env.close()
