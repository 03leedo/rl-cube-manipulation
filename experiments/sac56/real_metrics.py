import json, os, math,csv
from pathlib import Path
import numpy as np
from robot.adapter import read_yaml,forward_matrix,bottom_inside
cfg=read_yaml('config.yaml')
out=Path('records/final')
paths=dict(initial='free56_real_20261218_080648',mix='codex_mix_01a28953_rotated',aim10='codex_mix_01a28953_aim10',left5='codex_mix_01a28953_left5_side',left7='codex_mix_01a28953_left7',fine9='codex_mix_01a28953_fine9')
with open(out/'trial-comparison.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f); w.writerow('trial,t_s,roll_deg,gripper_rad,grasp_x_mm,grasp_y_mm,grasp_z_mm,occluded,last_cam_x_mm,last_cam_y_mm,last_cam_yaw_deg,inside_if_resting'.split(','))
 for trial in paths:
  a=[json.loads(l) for l in open(out/paths[trial]/'control.jsonl')]
  t=next(r['monotonic_s'] for r in a if r['event']=='started')
  t0=next(r['monotonic_s'] for r in a if r['event']=='policy_started')
  p=[r for r in a if r['event']=='published' and r['monotonic_s']>=t0]
  swaps=[r for r,s in zip(p[1:],p) if r['opened']!=s['opened']]
  print(trial,[(round(r['monotonic_s']-t,2),r['opened']) for r in swaps])
  for left,right in [(t0,swaps[0]['monotonic_s']),(swaps[0]['monotonic_s'],swaps[1]['monotonic_s']),(swaps[1]['monotonic_s'],t+30)]:
   x=np.degrees([r['roll'] for r in p if left<=r['monotonic_s']<right])
   print(round(np.ptp(x),2),round(np.sum(abs(np.diff(x))),2))
  for r in a:
   if r['event']!='monitor' or r['monotonic_s']<t:continue
   s=r['samples'];c=s['cube']['value'];q=s['joints']['value']; m=forward_matrix(q[:5]); tip=m[:3,3]+m[:3,:3]@np.array(cfg['real']['gripper_frame_to_grasp_center'])
   xy=(c['x_m'],c['y_m'])
   row=[trial,round(r['monotonic_s']-t,2),round(math.degrees(q[4]),1),round(q[5],3),*np.round(1000*tip,1),int(r['cube_occluded']),*np.round(np.array(xy)*1000,1),round(math.degrees(c['yaw_rad']),1),int(bottom_inside(xy,c['yaw_rad'],cfg['task']))]
   w.writerow(row)
   if trial=='left5':print(*row)

