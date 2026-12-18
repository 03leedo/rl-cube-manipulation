"""Map raw G15 measurements and one five-action SAC policy to checked IK commands."""
from pathlib import Path

import numpy as np

from robot import ready
from robot.adapter import Arm, Target, bottom_inside, check_workspace, forward_matrix, positive, solve, vector
from robot.single import (ACTION_SIZE, OBS_SIZE, SingleObserver, SingleSpec, decode_action,
                          validate_manifest)


def load_single_model(path, config, metadata=None):
    # Fail closed before SB3 deserializes any checkpoint. Use only trusted local runs.
    manifest = validate_manifest(path, config)
    from stable_baselines3 import SAC

    model = SAC.load(path, device='cpu')
    space = model.action_space
    if model.observation_space.shape != (OBS_SIZE,) or space.shape != (ACTION_SIZE,):
        raise ValueError(f'single policy requires observation[{OBS_SIZE}] and action[{ACTION_SIZE}]')
    if not (np.all(space.low == -1) and np.all(space.high == 1)):
        raise ValueError('unexpected single-policy action bounds')
    if metadata is not None:
        metadata.update(model=str(path), model_sha256=manifest['sha256'])
    return model


class SinglePolicy:
    """One inference per tick. No inferred attachment, phase, scripted offsets or hold."""

    def __init__(self, arm: Arm, model_path: Path):
        self.arm = arm
        arm.configure_calibration()
        self.spec = SingleSpec.from_config(arm.cfg, real=True)
        self.max_joint_step = positive(arm.cfg['model']['max_joint_delta_rad'], 'max_joint_delta_rad')
        self.observer = SingleObserver(self.spec)
        self.hold_s = positive(arm.cfg['task']['hold_time_s'], 'hold_time_s')
        self.interrupt_placement()
        self.metadata = {}
        self.model = load_single_model(model_path, arm.cfg, self.metadata)
        self.previous_action = None

    def check_pitch(self, q):
        tolerance = positive(self.arm.real.get('ready_tolerance_rad', self.arm.real['joint_tolerance_rad']),
                             'ready_tolerance_rad')
        measured = float(sum(q[1:4]))
        if abs(measured - self.arm.pitch) > tolerance:
            raise ValueError(f'single policy requires an aligned --ready-pose: pitch {measured:.4f} '
                             f'vs real.tool_pitch_rad {self.arm.pitch:.4f}')

    def reset(self, q, fk, cube):
        ready.check_pose(self.arm, q, fk)
        self.arm.require_open(q[5])
        self.check_pitch(q)
        # As in the camera calibration, an unoccluded starting cube is assumed
        # to rest on the table only if there is no calibrated depth channel.
        bottom = self.arm.bottom_z(cube)
        if ((bottom is None and self.arm.area_reference is not None)
                or (bottom is not None and abs(bottom - self.arm.surface) > self.arm.resting_tolerance)):
            raise ValueError('initial cube support unconfirmed: check height evidence')
        self.observer.reset()
        self.previous_action = None
        self.interrupt_placement()

    def interrupt_placement(self):
        self._placement = None

    def placement_observed(self, cube, now, max_gap):
        """Only a stop signal for review. A top view cannot certify a physical lift."""
        if not bottom_inside((cube['x_m'], cube['y_m']), cube['yaw_rad'], self.arm.cfg['task']):
            self.interrupt_placement()
            return False
        capture = cube['capture_stamp_sec']
        session = cube.get('session_id')
        if self._placement is not None:
            old_session, first_frame, first_rx, last_frame, last_rx = self._placement
            if (session == old_session and 0 < capture - last_frame <= max_gap
                    and 0 <= now - last_rx <= max_gap):
                self._placement = (session, first_frame, first_rx, capture, now)
                return min(capture - first_frame, now - first_rx) + 1e-9 >= self.hold_s
        self._placement = (session, capture, now, capture, now)
        return False

    def command(self, q, fk, cube, visible, age_s, sample=None):
        arm = self.arm
        ready.check_pose(arm, q, fk)
        if visible and not arm.height_known(cube):
            raise ValueError('missing cube height evidence')
        centre = np.asarray(fk) + forward_matrix(q[:5])[:3, :3] @ arm.offset
        obs = self.observer.observe(q, centre, (cube['x_m'], cube['y_m']), cube['yaw_rad'],
                                    visible, age_s, self.previous_action)
        if obs.shape != (OBS_SIZE,) or not np.isfinite(obs).all():
            raise ValueError('invalid single-policy observation')
        output, _ = self.model.predict(obs, deterministic=True)
        action = vector(output, ACTION_SIZE, 'single-policy action')
        if np.any(np.abs(action) > 1):
            raise ValueError('single-policy action outside [-1, 1]')
        command = decode_action(action, centre, q[4], self.spec)
        if command.xyz[2] < arm.surface:
            raise ValueError('grasp centre below work surface')
        roll = arm.limit('wrist_roll', command.roll)
        solution = solve(q[:5], command.xyz, arm.pitch, offset=arm.offset, roll=roll)
        if np.max(np.abs(solution - q[:5])) > self.max_joint_step:
            raise ValueError('single-policy IK exceeds maximum joint step')
        frame_xyz = tuple(forward_matrix(solution)[:3, 3])
        check_workspace(frame_xyz, arm.pitch, arm.hardware['pose_range_limit'])
        grip = arm.limit('gripper', command.gripper_angle(arm.grip_angle(False), arm.grip_angle(True)))
        # The ROS cycle carries both an open flag and the continuous servo goal.
        target = Target(frame_xyz, arm.pitch, roll, bool(grip >= arm.open_min), grip)
        if sample is not None:
            # Capture the original network input. A second observe() would alter
            # the velocity estimate and the last visible cube history.
            sample.update(observation=obs.tolist(), centre=centre.tolist(),
                          desired_centre=command.xyz.tolist(), ik_solution=solution.tolist())
        self.previous_action = action.copy()
        return target, action
