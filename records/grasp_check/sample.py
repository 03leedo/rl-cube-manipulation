import json, time, tempfile
from pathlib import Path
import numpy as np

def summary(pairs):
    rows=np.array(pairs)
    median=np.median(rows,axis=0)
    spread=np.ptp(rows,axis=0)
    print('손목 XYZ (mm), 큐브 XY (mm), 그리퍼 (rad):',median.round(4).tolist())
    d=np.linalg.norm(median[:2]-median[3:5])
    print('손목-큐브 수평 거리: %.1f mm'%d)
    if max(spread[:5])>5 or spread[5]>.01:
        print('위치 또는 그리퍼 변동이 큽니다. 보정에 사용하지 마세요.')
    elif d>30:
        print('임시 오프셋 19.3 mm와 차이가 큽니다. 파지 중심 보정에 사용하지 마세요.')
    else:
        print('근접 여부만 확인했습니다. 실제 파지 정렬과 작업면 Z는 별도 확인이 필요합니다.')

def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from robot.adapter import JOINTS,forward_matrix
    rclpy.init()
    node=rclpy.create_node('g15_grasp_read_only')
    joints=[]
    pairs=[]
    seen=set()
    def joint(m):
        values=dict(zip(m.name,m.position))
        if all(k in values for k in JOINTS):
            q=[values[k] for k in JOINTS]
            if np.isfinite(q).all():
                joints.append((time.monotonic(),q))
    def cube(m):
        now=time.monotonic()
        try:
            p=json.loads(m.data)
            if not p['valid'] or p['frame_id']!='base_link' or p['seq'] in seen:return
            if not joints or now-joints[-1][0]>.1 or abs(time.time()-p['capture_stamp_sec'])>.3:return
            q=joints[-1][1]
            row=[*(1000*forward_matrix(q[:5])[:3,3]),1000*p['x_m'],1000*p['y_m'],q[5]]
            if not np.isfinite(row).all():return
            seen.add(p['seq'])
            pairs.append(dict(q=q,cube=p,row=row))
        except (ValueError,KeyError,TypeError):return
    node.create_subscription(JointState,'/joint_states',joint,qos_profile_sensor_data)
    node.create_subscription(String,'/g15/cube_observation',cube,qos_profile_sensor_data)
    try:
        end=time.monotonic()+8
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.1)
        print('관절 메시지',len(joints),'유효 관측 쌍',len(pairs))
        if len(pairs)<20:
            print('자료 부족. 관절 토픽과 큐브 가림, 촬영 시각을 확인하세요.')
            return
        with tempfile.NamedTemporaryFile(mode='w',dir=Path(__file__).parent,suffix='.json',delete=False) as f:
            json.dump(pairs,f)
            print(f.name)
        summary([item['row'] for item in pairs])
    finally:
        node.destroy_node()
        rclpy.shutdown()
if __name__=='__main__':main()
