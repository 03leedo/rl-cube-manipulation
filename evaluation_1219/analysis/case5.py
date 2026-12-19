import json,glob,math,numpy as np,csv,os
from robot.adapter import forward_matrix,heading
rows=[]
for f in sorted(glob.glob("jetson/records/session_63pRSJrl/*.jsonl")):
 a=[json.loads(s) for s in open(f) if s.endswith('\n')]
 p=[i for i in a if i['event']=='published']
 ops=[i for j,i in zip(p,p[1:]) if j['opened']!=i['opened']]
 if len(ops)<3:continue
 t=next(i['input_s'] for i in a if i['event']=='go')
 print(f,a[-1].get('reason'))
 for i in a:
  d=round(i['monotonic_s']-t,2)
  if i['event']=='monitor':
   s=i['samples'];q=s['joints']['value'];m=forward_matrix(q[:5]);c=s['cube']['value'];ee=1000*(m[:3,3]+m[:3,:3]@[-.0424,-.0045,-.015])
   age=s['cube']['age_s'];ok=age<.25 and c['valid'] and not i.get('cube_occluded')
   yaw=np.degrees(c['yaw_rad']);w=np.degrees(heading(m[:3,:3],np.array([-1.,0.,0.])))
   v=[round(x,2) for x in (q[5],*ee,w,age)];v+=([round(x,2) for x in (1000*c['x_m'],1000*c['y_m'],yaw,math.remainder(yaw-w,90))] if ok else [None]*4)
   rows.append([f,d,'sample',*v]);print(d,*v)
  elif i in ops:
   name='open' if i['opened'] else 'close';print(d,name);rows.append([f,d,name]+[None]*10)
with open(os.environ['OUT']+'/GA3B_regrasp.csv','w',newline='') as h:
 w=csv.writer(h);w.writerow('file,go_s,event,gripper_rad,grasp_x_mm,grasp_y_mm,grasp_z_mm,tool_deg,cam_age_s,cube_x_mm,cube_y_mm,cube_deg,relative_mod90_deg'.split(','));w.writerows(rows)
