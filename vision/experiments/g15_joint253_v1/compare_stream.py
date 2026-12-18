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

import rclpy,time,collections
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
rclpy.init()
node=rclpy.create_node('compare_yolo_readonly')
frames=[]
node.create_subscription(Image,'/top_cam',lambda m:frames.append(np.frombuffer(m.data,np.uint8).reshape(m.height,m.step)[:,:m.width*3].reshape(m.height,m.width,3).copy()),qos_profile_sensor_data)
t=time.monotonic()
while len(frames)<40 and time.monotonic()-t<8:rclpy.spin_once(node,timeout_sec=.1)
node.destroy_node()
rclpy.shutdown()
for path in (root/'week07_vision_control/models/vision_pose_best.pt',dest/'candidate/vision_pose_best.pt'):
 model=load_model(path,cfg)
 counts=collections.Counter()
 xy=[]
 for idx,f in enumerate(frames):
  det=predict(model,f,cfg)
  obs=build_cube_packet(f,det.get('purple_cube'),H,idx,idx*.05,confidence_threshold=.35,side_m=conf['task']['cube_size_m'],side_tolerance=settings['side_tolerance_ratio'],target_class='purple_cube')
  counts[obs['reason']]+=1
  if obs['valid']:xy.append([obs['x_m'],obs['y_m'],obs['yaw_rad']])
 print(path,counts)
 if xy:print(np.mean(xy,axis=0),np.std(xy,axis=0))
 del model
 gc.collect();torch.cuda.empty_cache()
