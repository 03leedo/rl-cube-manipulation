"""준비 자세 기록·시작 점검 (#59). 팔에 명령을 보내지 않는다(읽기 전용).

사용 (실습 PC의 WSL, 저장소 루트):
  python3 -m robot.ready_pose --config config.yaml            # 1초 평균 후 점검 결과 출력
  python3 -m robot.ready_pose --config config.yaml --seconds 2

순서: 토크를 끄고 팔을 손으로 준비 자세에 둔다 → 이 스크립트를 돌린다 →
출력된 `ready_joint_positions_rad: [...]` 줄을 config.yaml의 real 절에 붙인다 → 다시 돌려 모두 OK인지 본다.
"""
import argparse
import math

import numpy as np

from robot.adapter import JOINTS, Arm, read_yaml

# 모드별로 null이면 시작하지 못하는 real 설정 키
MANUAL_KEYS = ('observation_timeout_s', 'manual_step_limit_m', 'manual_roll_limit_rad')
POLICY_KEYS = MANUAL_KEYS + ('ready_joint_positions_rad', 'gripper_frame_to_grasp_center',
                             'wrist_yaw_mapping', 'tool_pitch_rad', 'surface_z_m')


def average_joints(samples):
    """같은 순서(JOINTS)의 관절값 표본들의 평균. 표본이 없으면 오류."""
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != len(JOINTS) or len(array) == 0:
        raise ValueError('no joint samples')
    if not np.isfinite(array).all():
        raise ValueError('non-finite joint sample')
    return array.mean(axis=0)


def missing_keys(config, keys):
    real = config.get('real') or {}
    missing = [key for key in keys if real.get(key) is None]
    # 준비 자세 허용 오차는 ready_tolerance_rad 또는 joint_tolerance_rad 중 하나만 있으면 된다.
    if real.get('ready_tolerance_rad') is None and real.get('joint_tolerance_rad') is None:
        missing.append('ready_tolerance_rad (또는 joint_tolerance_rad)')
    return missing


def report(config, joints):
    """점검 결과 줄 목록. 마지막 줄은 정책 시작 가능 여부."""
    joints = np.asarray(joints, dtype=np.float64)
    arm = Arm(config)
    lines = ['ready_joint_positions_rad: [' + ', '.join(f'{v:.4f}' for v in joints) + ']', '']
    # 그리퍼 기울기 = shoulder_lift + elbow_flex + wrist_flex (6주차 pitch). 하강은 tool_pitch_rad로 고정이라
    # 시작 기울기가 가까울수록 첫 이동에서 손목이 덜 돈다.
    pitch = float(sum(joints[1:4]))
    tool = (config.get('real') or {}).get('tool_pitch_rad')
    lines.append(f'그리퍼 기울기(관절 합) {pitch:.3f} rad ({math.degrees(pitch):.1f}°)'
                 + (f', 하강 기울기 {float(tool):.3f} rad와 차이 {pitch - float(tool):+.3f}' if tool is not None else ''))
    ok = True
    for name, angle in zip(JOINTS, joints):
        try:
            arm.limit(name, angle)
        except ValueError as exc:
            lines.append(f'  관절 한계 밖: {exc}')
            ok = False
    real = config['real']
    if real.get('ready_joint_positions_rad') is None:
        lines.append('준비 자세: 설정 없음 → 위 줄을 config.yaml real 절에 붙인다')
        ok = False
    else:
        try:
            target = np.asarray(real['ready_joint_positions_rad'], dtype=np.float64)
            tol = arm.ready_tolerance()
            lines.append(f'준비 자세 비교 (팔 관절 허용 ±{tol:.3f} rad, 그리퍼는 상태 무관)')
            for name, now, want in zip(JOINTS[:5], joints[:5], target[:5]):
                diff = now - want
                lines.append(f'  {name:14s} 현재 {now:+.4f}  설정 {want:+.4f}  차이 {diff:+.4f} '
                             f'({math.degrees(diff):+.1f}°)  {"OK" if abs(diff) <= tol else "벗어남"}')
            lines.append(f'  {"gripper":14s} 현재 {joints[5]:+.4f}  (참고. 열림·닫힘 모두 시작 가능)')
            problems = arm.ready_problems(joints)
            ok = ok and not problems
        except (ValueError, KeyError, TypeError) as exc:
            lines.append(f'준비 자세 비교 불가: {exc}')
            ok = False
    for mode, keys in (('수동', MANUAL_KEYS), ('정책', POLICY_KEYS)):
        missing = missing_keys(config, keys)
        lines.append(f'{mode} 모드에 필요한 null 설정: {", ".join(missing) if missing else "없음"}')
        if mode == '정책' and missing:
            ok = False
    lines.append('정책 시작 가능' if ok else '정책 시작 불가 (위 항목 확인)')
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--seconds', type=float, default=1.0)
    args = parser.parse_args()
    config = read_yaml(args.config)

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = Node('g15_ready_pose')
    samples = []

    def on_joints(msg):
        values = dict(zip(msg.name, msg.position))
        if all(name in values for name in JOINTS):
            samples.append([values[name] for name in JOINTS])

    node.create_subscription(JointState, config['real']['joint_states_topic'], on_joints, 10)
    try:
        end = node.get_clock().now().nanoseconds + int(args.seconds * 1e9)
        while rclpy.ok() and node.get_clock().now().nanoseconds < end:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if not samples:
        raise SystemExit(f'{config["real"]["joint_states_topic"]}에서 관절값을 받지 못했다. 드라이버가 켜져 있는지 확인한다.')
    print(f'표본 {len(samples)}개 평균')
    for line in report(config, average_joints(samples)):
        print(line)


if __name__ == '__main__':
    main()
