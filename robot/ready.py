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


def plan(arm, start, fk, period, *, open_empty_gripper=False):
    """Preflight the entire path, including an IK round trip at encoder resolution."""
    start = arm.feedback(start)
    check_pose(arm, start, fk)
    goal = arm.ready_goal()
    tol = positive(arm.real['joint_tolerance_rad'], 'joint_tolerance_rad')
    opening = []
    if open_empty_gripper and start[5] < arm.open_threshold():
        low, high = vector(arm.real.get('grasp_gripper_range_rad'), 2, 'grasp_gripper_range_rad')
        if low >= high:
            raise ValueError('ready: invalid grasp_gripper_range_rad')
        # At startup even a jaw in the grasp band opens. The operator checks for a load.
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


def policy_start_solvable(arm, goal):
    """The policy's first target is the grasp centre above the ready wrist at approach
    height. It must be solvable at the policy's fixed tool pitch with the real calibration."""
    frame = forward_matrix(goal[:5])
    centre = frame[:3, 3] + frame[:3, :3] @ arm.offset
    centre[2] = float(arm.cfg['control']['approach_height_m'])
    yaw = arm.real.get('self_align_heading_rad')
    if yaw is None:
        yaw = arm.cfg['control'].get('grasp_axis_yaw_rad')
    solve(goal[:5], centre, arm.pitch, offset=arm.offset, axis=arm.axis,
          yaw=float(math.pi / 2 if yaw is None else yaw), yaw_period=math.pi)


def policy_goal(arm, current, base=None):
    """Ready goal for a policy run whose first SAC target the IK accepts.

    base: joint angles whose wrist position is kept (default: the current pose). The
    wrist is re-solved at the policy pitch, lifted to approach height and, when the
    folded pose cannot reach that pitch, pushed outward in small radial steps.
    Returns (goal, wrist_xyz). Raises ValueError when no candidate passes.
    """
    q = arm.feedback(current)
    base = q if base is None else arm.feedback(base)
    xyz = forward_matrix(base[:5])[:3, 3].copy()
    xyz[2] = max(xyz[2], float(arm.cfg['control']['approach_height_m']))
    last = None
    for shrink in (1.0, 1.1, 1.2, 1.3, 1.45, 1.6, 1.75, 1.9, .94, .88):
        goal = xyz.copy()
        goal[:2] *= shrink
        try:
            angles = solve(base[:5], goal, arm.pitch, roll=float(base[4]))
            target = np.r_[np.rint(angles / arm.encoder_tick) * arm.encoder_tick, q[5]]
            check_pose(arm, target)
            # The driver refuses outward shoulder motion below -100 deg.
            if target[1] < min(q[1], -1.74533):
                raise ValueError('shoulder would move outward in recovery range')
            policy_start_solvable(arm, target)
            return target, goal
        except ValueError as error:
            last = error
    raise ValueError(f'no policy posture near the ready wrist ({last})')


def check_start_here(arm, current):
    """--start-here: start the policy from the measured pose without any ready motion.

    The first policy target is at approach height and the fixed tool pitch and goes to the
    servos without a speed ramp, so the pose must already be close to it: tool pitch within
    real.start_here_pitch_tol_rad (0.1) of tool_pitch_rad, wrist height within
    real.start_here_z_tol_m (0.02) of approach_height_m, an empty open gripper, and a first
    target the IK solves. On success the pose becomes this trial's ready goal.
    Returns (wrist_xyz, pitch). Raises ValueError naming every deviation.
    """
    q = arm.feedback(current)
    xyz, pitch = check_pose(arm, q)
    pitch_tol = positive(arm.real.get('start_here_pitch_tol_rad', .1), 'start_here_pitch_tol_rad')
    z_tol = positive(arm.real.get('start_here_z_tol_m', .02), 'start_here_z_tol_m')
    height = float(arm.cfg['control']['approach_height_m'])
    errors = []
    if abs(pitch - arm.pitch) > pitch_tol:
        errors.append(f'tool pitch {pitch:.3f} rad, needs {arm.pitch:.3f}±{pitch_tol:.2f}')
    if abs(xyz[2] - height) > z_tol:
        errors.append(f'wrist z {xyz[2]:.3f} m, needs {height:.3f}±{z_tol:.3f}')
    if errors:
        raise ValueError('start-here: pose is not the policy posture: ' + ', '.join(errors))
    arm.require_open(q[5])
    try:
        policy_start_solvable(arm, q)
    except ValueError as exc:
        raise ValueError(f'start-here: first policy target unsolvable ({exc})') from exc
    arm.real['ready_joint_positions_rad'] = q.tolist()
    return xyz, pitch


def align_for_policy(arm, current, from_current=False):
    """Set arm.real['ready_joint_positions_rad'] to a goal the policy can start from.

    from_current: always start from the measured wrist (the 12/16 --from-current run).
    Otherwise the configured ready pose is kept when its first target is solvable and is
    only re-solved at the policy pitch when it is not (the folded 12/16 rest pose).
    Returns the new goal, or None when the configured pose was kept.
    """
    if not from_current:
        configured = arm.ready_goal()
        try:
            policy_start_solvable(arm, configured)
            return None
        except ValueError:
            pass
    target, _ = policy_goal(arm, current, None if from_current else arm.ready_goal())
    arm.real['ready_joint_positions_rad'] = target.tolist()
    return target
