import numpy as np
def apply_target(env, target, m):
    """Apply an absolute grasp-centre target via fixed-pitch IK and joint limits."""
    robot = env.robot
    previous = env.data.ctrl[robot.actuators[:4]].copy()
    grip = robot.grip_position()
    # First solve using the measured rotation. Then account for the requested
    # wrist rotation: the off-axis grasp centre must stay on its XYZ target.
    delta = np.asarray(target.xyz) - m["eef"]
    length = np.linalg.norm(delta)
    if length > env.max_eef_step:
        delta *= env.max_eef_step / length
    roll = float(np.clip(target.roll, *robot.ranges[4]))
    joints = previous
    env._last_ik_rejected = True
    for scale in (1.0, 0.5, 0.25, 0.125):
        result = robot.solve_ik(grip + scale * delta, roll, seed=previous)
        if result.ok:
            offset = robot._grip_axes_base(robot._ik_data) @ env.grasp_center_offset
            correction = m["eef"] - grip - offset
            if np.linalg.norm(correction) > 1e-4:
                result = robot.solve_ik(grip + scale * delta + correction, roll, seed=result.joints)
        if result.ok:
            joints = previous + np.clip(result.joints - previous, -env.max_joint_delta, env.max_joint_delta)
            env._last_ik_rejected = False
            break
    if env._last_ik_rejected:
        env._ik_reject_streak += 1
        env._ik_reject_count += 1
    else:
        env._ik_reject_streak = 0
    angle = target.gripper_angle(env.gripper_closed_rad, env.gripper_open_rad)
    robot.command(np.concatenate((joints, [roll, angle])))


