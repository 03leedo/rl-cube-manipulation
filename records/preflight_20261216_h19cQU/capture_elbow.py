"""Read-only capture, no ROS command publishers."""
import json, math, time, statistics
from pathlib import Path
import rclpy
from std_msgs.msg import String
from sensor_msgs.msg import JointState

rclpy.init()
node=rclpy.create_node('g15_elbow_capture')
rows=[]
joints=[]
node.create_subscription(String,'/g15/elbow_feedback',lambda m:rows.append(json.loads(m.data)),10)
node.create_subscription(JointState,'/joint_states',lambda m:joints.append([m.header.stamp.sec+m.header.stamp.nanosec*1e-9,*m.position]),10)
start=time.monotonic()
while time.monotonic()-start<16:
    rclpy.spin_once(node,timeout_sec=.1)
    if rows and rows[-1]['monotonic_s']-rows[0]['monotonic_s']>=6:break
node.destroy_node()
rclpy.shutdown()
path=Path(__file__).with_name('elbow_'+time.strftime('%Y%m%d_%H%M%S')+'.json')
with path.open('x') as f:json.dump(dict(feedback=rows,joints=joints),f)
print(path, len(rows), 'samples',len(joints),'joint_states')
print('errors',sum('read_error' in r for r in rows))
if rows:print(rows[0])
for k in ['torque','device_error','position_tick','goal_tick','current_raw','load_raw','speed_raw','voltage_v','temperature_c','moving','read_ms']:
    v=[r[k] for r in rows if k in r]
    if v: print(k, min(v),statistics.median(v),max(v))
if joints:
    print('angles_deg', [round(math.degrees(x),3) for x in joints[-1][1:]])
    print('peak to peak deg', [round(math.degrees(max(x)-min(x)),3) for x in list(zip(*joints))[1:]])
