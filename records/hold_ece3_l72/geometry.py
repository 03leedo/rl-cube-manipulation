import json,numpy as np,math
from pathlib import Path
from robot.adapter import Arm,read_yaml,forward_matrix,solve
from robot.ready import check_pose
p=Path(__file__).parent
m=json.loads((p/'pregrasp_summary.json').read_text())[0]
a=Arm(read_yaml('config_real_draft.yaml'))
a.configure_policy()
q=np.array(a.real['ready_joint_positions_rad'])
cube=dict(x_m=m['mean_xy_m'][0],y_m=m['mean_xy_m'][1],yaw_rad=math.radians(m['mean_yaw_deg']))
path=[]
for i in range(80):
 xyz=check_pose(a,q)[0]
 state=a.state(xyz,q,cube)
 action=np.clip((np.array(m['mean_xy_m'])-state.eef_position_m[:2])/a.control['action_scale_xy_m'],-1,1) if a.controller.policy_active else (0,0)
 cmd,phase=a.controller.update(state,action,.05)
 if cmd.done: raise ValueError(cmd.reason)
 t=a.target(cmd,q)
 v=solve(q[:5],cmd.target_position_m,t.pitch, offset=a.offset,axis=a.axis,yaw=cmd.grasp_yaw_rad,yaw_period=cmd.grasp_yaw_period_rad)
 q=a.feedback(np.r_[v,t.gripper_rad])
 path.append(dict(phase=phase.name,frame_m=t.frame_xyz,center_m=cmd.target_position_m,angles_rad=q.tolist()))
 print(i,phase.name,np.round(np.array(t.frame_xyz)*1000,1),np.round(q,3))
 if phase.name=='CLOSE':break
(p/'geometry.json').write_text(json.dumps(dict(executed=False,model='ideal geometric tracking, no SAC or collision simulation',steps=path),indent=2))
