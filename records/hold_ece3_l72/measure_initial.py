import time, rclpy, json, pathlib
from sensor_msgs.msg import JointState
from week06_ee_control.hardware_interface import load_joint_config,FeetechBus
cfg=load_joint_config('ros2_ws/install/week06_ee_control/share/week06_ee_control/config/joints.yaml')
b=object.__new__(FeetechBus); b.config=cfg
rclpy.init(); n=rclpy.create_node("g15_sample_initial")
samples=[]
def cb(m):
 stamp=m.header.stamp.sec*10**9+m.header.stamp.nanosec
 if not 0<=time.time_ns()-stamp<200000000 or (samples and stamp<=samples[-1][0]):return
 vals=dict(zip(m.name,m.position))
 if len(vals)!=6 or set(vals)!=set(cfg.joint_names):return
 q=[vals[k] for k in cfg.joint_names]
 ticks=[b.rad_to_tick(k,vals[k]) for k in cfg.joint_names]
 if all(cfg.limit_rad[k][0]<=vals[k]<=cfg.limit_rad[k][1] for k in cfg.joint_names):samples.append((stamp,q,ticks))
n.create_subscription(JointState,'/joint_states',cb,10)
t=time.monotonic()+5
while time.monotonic()<t and len(samples)<60:rclpy.spin_once(n,timeout_sec=.1)
print(len(samples),samples[-1:])
assert len(samples)>=30 and n.count_publishers('/joint_states')==1
spread=[max(t)-min(t) for t in zip(*(s[2] for s in samples))]
print(spread)
assert max(spread)<=1
stamp,q,ticks=samples[-1]
path=pathlib.Path(__file__).parent/f'initial_{stamp}.json'
with path.open('x') as f:json.dump(dict(stamp_ns=stamp,names=cfg.joint_names,initial_target_rad=q,initial_target_ticks=ticks,span_ticks=spread,samples=len(samples),motor_write=False),f,indent=2)
print(path)
n.destroy_node();rclpy.shutdown()
