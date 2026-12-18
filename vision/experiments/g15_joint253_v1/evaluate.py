"""Run from free-sac56/vision with week7 virtualenv. Files only; no ROS topics."""
from pathlib import Path
import csv, sys, yaml, gc
import numpy as np
import cv2
import torch
root=Path.cwd()
dest=Path(__file__).resolve().parent
sys.path[:0]=[str(root.parent),str(root/'week07_vision_control')]
from perception.observation import build_cube_packet
from perception.calibration import load_calibration
from week07_vision_control.vision_common import load_config,load_model,predict
conf=yaml.safe_load((root.parent/'config.yaml').read_text())
settings=conf["vision"]
H=load_calibration(root.parent/'calibration.yaml')
cfg=load_config(root/'week07_vision_control/config/vision.yaml',root)
data=root/'datasets/g15_253'
def compare(tag,path):
 model=load_model(path,cfg)
 rows=[]
 for idx,img in enumerate(sorted((data/'images/val').glob('*.jpg'))):
  f=cv2.imread(str(img))
  anns={int(s[0]):np.array(s[1:],float) for s in (i.split() for i in (data/'labels/val'/(img.stem+'.txt')).read_text().splitlines() if i.strip())}
  det=predict(model,f,cfg)
  obs=build_cube_packet(f,det.get('purple_cube'),H,idx,idx*.1,confidence_threshold=.35,side_m=conf['task']['cube_size_m'],side_tolerance=settings['side_tolerance_ratio'],target_class='purple_cube')
  r=dict(model=tag,group=img.name.split('_')[0],name=img.name,status=obs['reason'],red_fp=int('red_cube' in det))
  for num,key in [(1,'purple_cube'),(2,'tip')]:
   hit=det.get(key)
   r[key+'_labeled']=int(num in anns)
   r[key+'_found']=int(hit is not None)
   r[key+'_iou']=0.
   r[key+'_point_px']=''
   if num in anns and hit is not None:
    a=anns[num]
    b=np.array(hit['bbox'])
    center=a[:2]*[640,480]; wh=a[2:4]*[640,480]
    overlap=np.prod(np.maximum(0,np.minimum(b[2:],center+wh/2)-np.maximum(b[:2],center-wh/2)))
    r[key+'_iou']=round(overlap/(np.prod(wh)+np.prod(b[2:]-b[:2])-overlap),5)
    if a[6]>0:r[key+'_point_px']=round(float(np.linalg.norm(np.array(hit['point'])-a[4:6]*[640,480])),3)
  rows.append(r)
 assert len(rows)==50
 for group in ['team','new']:
  v=[i for i in rows if i['group']==group]
  print(tag,group,len(v),'valid',sum(i['status']=='ok' for i in v),'unreliable',sum(i['status']=='unreliable_face' for i in v),'red_fp',sum(i['red_fp'] for i in v))
  for k in ['purple_cube','tip']:
   print(k,'found',sum(i[k+'_found'] for i in v),'iou>=.5',sum(i[k+'_iou']>=.5 for i in v),'median px',np.median([i[k+'_point_px'] for i in v if i[k+'_point_px']!='']))
 return rows
rows=compare('original',root/'week07_vision_control/models/vision_pose_best.pt')
gc.collect(); torch.cuda.empty_cache()
rows+=compare('joint253',dest/'candidate/vision_pose_best.pt')
with open(dest/'compare.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

