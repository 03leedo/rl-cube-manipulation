"""Plan bounded steps to an empty-gripper ready pose without enabling torque."""
import math

import numpy as np

from robot.adapter import (Arm, JOINTS, Target, check_workspace, forward_matrix,
                           positive, read_yaml, solve)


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


def plan(arm, start, fk, period):
    """Preflight the entire path, including an IK round trip at encoder resolution."""
    start = arm.feedback(start)
    check_pose(arm, start, fk)
    goal = arm.ready_goal()
    tol = positive(arm.real['joint_tolerance_rad'], 'joint_tolerance_rad')
    arm.require_open(start[5])
    # Do not reposition an already open jaw to match a recorded sixth angle.
    goal[5] = start[5]
    check_pose(arm, goal)
    # Use at most 10% of the per-joint driver speed for the reference trajectory.
    speed = np.array([positive(arm.hardware['max_vel_rad_s'][name], name) for name in JOINTS])
    steps = max(1, math.ceil(float(np.max(np.abs(goal - start) / (.1 * speed * period)))))
    if steps * period >= arm.cfg['task']['time_limit_s']:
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
        path.append((q, Target(tuple(xyz), pitch, roll, True, float(q[5]))))
    arm.ready(seed)
    return path
