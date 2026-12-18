"""Plan bounded steps to an empty-gripper ready pose without enabling torque."""
import math

import numpy as np

from robot.adapter import (Arm, JOINTS, Target, check_workspace, forward_matrix,
                           positive, read_yaml, solve, vector)


def check_pose(arm, joints, measured_xyz=None):
    q = arm.feedback(joints)
    xyz = forward_matrix(q[:5])[:3, 3]
    if measured_xyz is not None and np.linalg.norm(xyz - measured_xyz) > .001:
        raise ValueError('ready: inconsistent joint and FK observations')
    pitch = float(sum(q[1:4]))
    check_workspace(xyz, pitch, arm.hardware['pose_range_limit'])
    return xyz, pitch


def with_recorded_pose(config, path):
    """Load only the ordered angles. Never import limits or policy settings from a pose."""
    record = read_yaml(path)
    if not isinstance(record, dict) or record.get('joint_names') != JOINTS:
        raise ValueError('invalid ready pose joint_names')
    arm = Arm(config)
    q = arm.feedback(record.get('ready_joint_positions_rad'))
    check_pose(arm, q)
    arm.require_open(q[5])
    return {**config, 'real': {**config['real'], 'ready_joint_positions_rad': q.tolist()}}


# 시작 자세는 손으로 임의로 놓는다(조교 배치). 집게 각도가 잡힘 범위여도, 카메라가 작업면 위 큐브를
# 잡는 중심에서 이만큼 떨어져 보고 있으면 집게는 비어 있다.
EMPTY_GRIPPER_CUBE_CLEARANCE_M = 0.03


def cube_clear_of_gripper(arm, start, cube):
    """True when a valid top-camera cube is far from the grasp centre: the jaws hold nothing."""
    if not cube or not cube.get('valid') or cube.get('x_m') is None or cube.get('y_m') is None:
        return False
    frame = forward_matrix(np.asarray(start[:5], float))
    centre = frame[:3, 3] + frame[:3, :3] @ np.asarray(arm.offset, float)
    return math.dist(centre[:2], (float(cube['x_m']), float(cube['y_m']))) > EMPTY_GRIPPER_CUBE_CLEARANCE_M


def plan(arm, start, fk, period, *, open_empty_gripper=False, cube=None):
    """Preflight the entire path, including an IK round trip at encoder resolution."""
    start = arm.feedback(start)
    check_pose(arm, start, fk)
    goal = arm.ready_goal()
    tol = positive(arm.real['joint_tolerance_rad'], 'joint_tolerance_rad')
    opening = []
    if open_empty_gripper and start[5] < arm.open_threshold():
        low, high = vector(arm.real.get('grasp_gripper_range_rad'), 2, 'grasp_gripper_range_rad')
        if low >= high or (low <= start[5] <= high and not cube_clear_of_gripper(arm, start, cube)):
            raise ValueError('ready: cannot confirm empty gripper from grasp range')
        angle = arm.grip_angle(True)
        increment = min(tol, .1 * period * positive(arm.hardware['max_vel_rad_s']['gripper'], 'gripper'))
        count = math.ceil((angle - start[5]) / increment)
        if count * period >= arm.cfg['task']['time_limit_s']:
            raise ValueError('gripper opening exceeds trial time limit')
        opened = start.copy()
        opened[5] = angle
        # The normal path begins at the fully open waypoint, with the arm still stationary.
        opening = np.linspace(start, opened, count, endpoint=False)
        start = opened
    arm.require_open(start[5])
    # Do not reposition an already open jaw to match a recorded sixth angle.
    goal[5] = start[5]
    check_pose(arm, goal)
    # Use ready_speed_fraction (default 10%) of the per-joint driver speed.
    speed = np.array([positive(arm.hardware['max_vel_rad_s'][name], name) for name in JOINTS])
    fraction = float(arm.real.get('ready_speed_fraction') or .1)
    if not 0 < fraction <= .5:
        raise ValueError('ready_speed_fraction must be in (0, 0.5]')
    steps = max(1, math.ceil(float(np.max(np.abs(goal - start) / (fraction * speed * period)))))
    if (steps + len(opening)) * period >= arm.cfg['task']['time_limit_s']:
        raise ValueError('ready path exceeds trial time limit')
    path = []
    seed = start
    for q in np.linspace(start, goal, steps + 1):
        xyz, pitch = check_pose(arm, q)
        roll = float(np.float32(q[4]))
        angles = solve(seed[:5], xyz, pitch, roll=roll)
        seed = np.r_[np.rint(angles / arm.encoder_tick) * arm.encoder_tick, q[5]]
        check_pose(arm, seed)
        if np.max(np.abs(seed - q)) > tol:
            raise ValueError('ready: IK deviates from planned joint path')
        if not path:
            path.extend((point, Target(tuple(xyz), pitch, roll, True, float(point[5])))
                        for point in opening)
        path.append((q, Target(tuple(xyz), pitch, roll, True, float(q[5]))))
    arm.ready(seed)
    return path
