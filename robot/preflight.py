"""Check the G15 ROS graph and solve the first policy goal without commanding hardware."""
from collections import deque
import time

import numpy as np

from robot import ready


WINDOW_S = 2.0
MIN_VALID_RATIO = 0.80


def check_graph(node, config):
    real = config['real']
    inputs = (real['joint_states_topic'], real['ee_pose_topic'], config['vision']['observation_topic'],
              '/joint_targets', '/g15/ik_status')
    outputs = (real['target_pose_topic'], real['wrist_roll_topic'], real['gripper_open_topic'],
               '/g15/command_cycle', '/safety/torque_enable')
    problems = []
    for topic in inputs + outputs:
        count = node.count_publishers(topic)
        expected = int(topic in inputs)
        if count != expected:
            problems.append(f'{topic} publishers={count} (expected {expected})')
    for topic in (*outputs, '/joint_targets'):
        if node.count_subscribers(topic) < 1:
            problems.append(f'{topic} no subscriber')
    if problems:
        raise ValueError(', '.join(problems))


def check_start(node, trial, ros):
    """Require live inputs throughout the window and a fresh detection at its end."""
    deadline = time.monotonic() + 10.
    since = None
    frames = deque()
    last_seq = None
    session = None
    valid_until = 0.
    last_error = 'no input'
    while ros.ok() and time.monotonic() < deadline:
        ros.spin_once(node, timeout_sec=.02)
        now = time.monotonic()
        try:
            if since is None or now - since >= WINDOW_S:
                check_graph(node, trial.cfg)
            if trial.input_errors:
                raise ValueError(str(trial.input_errors))
            q, fk, cube = trial.snapshot(now)
        except ValueError as exc:
            last_error = str(exc)
            since = None
            continue
        # A new detection may arrive on the very spin that would have timed out.
        if since is None or session != trial.cube_session or now > valid_until:
            if trial.preflight_miss:
                last_error = trial.preflight_miss
                continue
            since = now
            session = trial.cube_session
            frames.clear()
            last_seq = None
            max_rx = max_age = 0.
        valid_until = min(trial.samples['cube'][1] + trial.timeout,
                          trial.last_cube_rx + trial.stream_timeout)
        # ROS also spins on joints and FK. Count each received camera frame once.
        if trial.frame_seq != last_seq:
            frames.append((trial.last_cube_rx, trial.preflight_miss is None))
            last_seq = trial.frame_seq
        while frames and now - frames[0][0] >= WINDOW_S:
            frames.popleft()
        max_rx = max(max_rx, now - trial.last_cube_rx)
        max_age = max(max_age, now - trial.samples['cube'][1], trial.capture_age(cube))
        if trial.preflight_miss:
            last_error = f'waiting for a valid cube after {trial.preflight_miss}'
            continue
        if now - since < WINDOW_S:
            continue
        valid = sum(ok for _, ok in frames)
        if frames and valid >= MIN_VALID_RATIO * len(frames):
            break
        last_error = f'valid cube frames {valid}/{len(frames)} (need {MIN_VALID_RATIO:.0%})'
    else:
        raise ValueError(f'preflight: no stable {WINDOW_S:g} s input window ({last_error})')

    # This is a calculation at the planned end pose. Never mark the robot as arrived.
    # Same ready goal as the real start: re-solved at the policy pitch if needed.
    if getattr(trial.args, 'start_here', False):
        # --start-here moves nothing before the policy: check the measured pose itself.
        trial.start_here(q)
        path, goal, frame = [], trial.arm.feedback(q), np.asarray(fk)
    else:
        trial.align_ready(q, from_current=getattr(trial.args, 'from_current', False))
        path = ready.plan(trial.arm, q, fk, trial.period,
                          open_empty_gripper=getattr(trial.args, 'open_empty_gripper', False))
        if time.monotonic() - now > min(trial.timeout, trial.feedback_timeout):
            raise ValueError('preflight: feedback expired while planning ready path')
        goal, target = path[-1]
        frame = np.asarray(target.frame_xyz)
    trial.arm.ready(goal)
    state = trial.check_policy_start(frame, goal, cube)
    controller = trial.arm.controller
    command, _ = controller.update(state, trial.predict(controller, state), 0.)
    if command.done:
        raise ValueError(f'preflight: {command.reason}')
    # Strict: the first target must be reachable, not a held or shortened fallback.
    first = trial.arm.target(command, goal, strict=True)
    return dict(model=str(trial.args.model), ready_points=len(path), gripper_rad=float(q[5]),
                cube_valid_frames=valid, cube_total_frames=len(frames),
                ready_gripper_rad=float(goal[5]),
                cube_xy_m=[cube['x_m'], cube['y_m']], max_cube_rx_ms=round(max_rx * 1000, 1),
                max_cube_age_ms=round(max_age * 1000, 1), first_wrist_xyz_m=first.frame_xyz,
                policy_phases=[p.name for p in controller.config.policy_phases])
