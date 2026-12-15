"""Record joint feedback and matching FK only. No controller or actuator commands."""
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np

from .adapter import Arm, JOINTS, forward_matrix, read_yaml


def summarize(arm, joints, poses):
    keys = sorted(joints.keys() & poses.keys())
    result = dict(joints=len(joints), poses=len(poses), pairs=len(keys))
    if not keys:
        return result
    q = np.array([joints[key] for key in keys])
    xyz = np.array([poses[key] for key in keys])
    pitch = q[:, 1:4].sum(axis=1)
    calc = np.array([forward_matrix(row[:5])[:3, 3] for row in q])
    violations = {}
    def check(name, data, limits):
        lo, hi = limits
        bad = (data < lo) | (data > hi)
        if bad.any():
            violations[name] = dict(count=int(bad.sum()), limits=limits,
                                    measured=[float(data.min()), float(data.max())])

    for name, col in zip(JOINTS, q.T):
        check(name, col, arm.hardware["limit_rad"][name])
    for name, col in zip(("X_LIMIT", "Y_LIMIT", "Z_LIMIT", "PITCH_LIMIT", "RADIUS_LIMIT"),
                         (*xyz.T, pitch, np.hypot(xyz[:, 0], xyz[:, 1]))):
        check(name, col, arm.hardware["pose_range_limit"][name])
    result.update(joint_order=JOINTS, median_rad=np.median(q, axis=0).tolist(),
                  span_rad=np.ptp(q, axis=0).tolist(), median_mm=np.median(1000*xyz, axis=0).tolist(),
                  pitch_rad=float(np.median(pitch)), limits_exceeded=violations,
                  max_fk_difference_mm=float(1000*np.linalg.norm(xyz-calc, axis=1).max()))
    return result


def main():
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import JointState
    from rclpy.qos import qos_profile_sensor_data
    arm = Arm(read_yaml("config.yaml"))
    joints, poses = {}, {}

    def store(dst, msg, values):
        stamp = msg.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec
        if ns > 0 and all(map(math.isfinite, values)):
            dst[ns] = values

    def joint(msg):
        data = dict(zip(msg.name, msg.position))
        if len(data) == len(msg.name) == len(msg.position) and all(k in data for k in JOINTS):
            store(joints, msg, [data[k] for k in JOINTS])

    def pose(msg):
        p = msg.pose.position
        if msg.header.frame_id == 'base_link':
            store(poses, msg, [p.x, p.y, p.z])

    rclpy.init()
    node = rclpy.create_node('g15_read_pose')
    try:
        node.create_subscription(JointState, '/joint_states', joint, qos_profile_sensor_data)
        node.create_subscription(PoseStamped, '/ee_pose', pose, qos_profile_sensor_data)
        print('현재 자세를 6초간 기록합니다.', flush=True)
        end = time.monotonic() + 6
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    report = summarize(arm, joints, poses)
    print('관절', len(joints), '손목', len(poses), '동일 시각 쌍', report['pairs'])
    if not report['pairs']:
        raise SystemExit('동일한 타임스탬프의 관절과 손목 데이터가 없습니다. J1·J2 및 ROS 설정을 확인하세요.')
    folder = Path(tempfile.mkdtemp(prefix='pose_', dir='records'))
    (folder/'summary.json').write_text(json.dumps(report, indent=2))
    (folder/'feedback.json').write_text(json.dumps(dict(joints=joints, poses=poses)))
    print('손목 XYZ (mm)', np.round(report['median_mm'], 2))
    print('범위 초과', report['limits_exceeded'])
    print('기록 완료', folder)


if __name__ == '__main__':
    main()
