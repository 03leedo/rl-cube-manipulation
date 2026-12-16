import cv2, numpy as np, rclpy
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
import time
rclpy.init()
n=rclpy.create_node('g15_live_preview')
title='G15 Top Camera - Q to close'
cv2.namedWindow(title,cv2.WINDOW_NORMAL)
cv2.resizeWindow(title,960,720)
cv2.moveWindow(title,60,60)
last=0
def show(m):
    global last
    a=np.frombuffer(m.data,np.uint8).reshape(m.height,m.step)[:,:m.width*3].reshape(m.height,m.width,3)
    if m.encoding=='rgb8': a=cv2.cvtColor(a,cv2.COLOR_RGB2BGR)
    cv2.imshow(title,a)
    if not last: print('Live',m.width,m.height,flush=True)
    last=time.monotonic()
n.create_subscription(Image,'/top_cam',show,qos_profile_sensor_data)
while rclpy.ok():
    rclpy.spin_once(n,timeout_sec=.04)
    if last and time.monotonic()-last>1: cv2.imshow(title,np.zeros((480,640,3),np.uint8))
    if cv2.waitKey(1)&255 in (27,81,113) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)==0:break
cv2.destroyAllWindows()
n.destroy_node()
rclpy.shutdown()
