"""PC adapter for the week 6 FK frame, calibrated grasp centre and cube packets."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import yaml

from robot.control import ControllerState, Phase, PhaseController, _number
from ros2_ws.src.week06_ee_control.week06_ee_control.cartesian import (
    check_workspace, heading, solve, unit_axis, vector,
)
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import NAMES, forward_matrix

PACKAGE = Path(__file__).resolve().parents[1] / 'ros2_ws/src/week06_ee_control'
JOINTS = NAMES + ['gripper']


def read_yaml(path):
    with open(path, encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def positive(value, name):
    value = _number(value, name)
    if value <= 0:
        raise ValueError(f'{name} must be positive')
    return value


def cube_packet(data, last_seq, last_stamp, last_session=None, retired_sessions=None,
                *, allow_occlusion=False):
    packet = json.loads(data)
    if not isinstance(packet, dict):
        raise ValueError('invalid cube observation')
    occluded = (allow_occlusion and packet.get('valid') is False
                and packet.get('reason') in ('no_target', 'unreliable_face'))
    if packet.get('valid') is not True and not occluded:
        raise ValueError(f"invalid cube observation ({packet.get('reason', 'unknown')})")
    if packet.get('frame_id') != 'base_link':
        raise ValueError('invalid cube frame')
    seq = packet['seq']
    stamp = _number(packet['capture_stamp_sec'], 'capture_stamp_sec')
    packet['capture_stamp_sec'] = stamp
    session = packet.get('session_id')
    if 'session_id' in packet and (not isinstance(session, str) or not session):
        raise ValueError('invalid cube publisher session')
    if ((retired_sessions is not None and session in retired_sessions)
            or (session is None and last_session is not None)):
        raise ValueError('inactive cube publisher session')
    if type(seq) is not int or seq < 0 or stamp <= last_stamp or stamp < 0:
        raise ValueError('repeated or out-of-order cube observation')
    # Without a session history the caller can only verify the original increasing sequence.
    restart = retired_sessions is not None and session is not None and session != last_session
    if not restart and seq <= last_seq:
        raise ValueError('repeated or out-of-order cube observation')
    if occluded:
        if session != last_session:
            raise ValueError('occlusion cannot resume from another camera session')
        return packet
    for name in ('x_m', 'y_m', 'yaw_rad', 'confidence'):
        packet[name] = _number(packet[name], name)
    if not 0 <= packet['confidence'] <= 1:
        raise ValueError('invalid confidence')
    if packet.get('bottom_z_m') is not None:
        packet['bottom_z_m'] = _number(packet['bottom_z_m'], 'bottom_z_m')
    if packet.get('top_face_area_px2') is not None:
        packet['top_face_area_px2'] = positive(packet['top_face_area_px2'], 'top_face_area_px2')
    return packet


def bottom_inside(xy, yaw, task):
    half = task['cube_size_m'] / 2
    projected_half = half * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
    return all(abs(a - b) + projected_half <= task['goal_side_m'] / 2 + 1e-12
               for a, b in zip(xy, task['goal_center_xy_m']))


@dataclass(frozen=True)
class Target:
    frame_xyz: tuple
    pitch: float
    roll: float
    opened: bool
    gripper_rad: float
    # '' = full command. 'partial:<fraction>' or 'hold' when the commanded point was
    # outside the fixed-pitch reach or the IK workspace box (same rule as the MuJoCo env).
    fallback: str = ''


class Arm:
    def __init__(self, config):
        self.cfg = config
        self.real = config['real']
        self.control = config['control']
        self.hardware = read_yaml(PACKAGE / 'config/joints.yaml')
        self.encoder_tick = 2 * math.pi / self.hardware['feetech']['ticks_per_rev']

    def feedback(self, positions):
        q = vector(positions, 6, 'measured joints')
        for angle, name in zip(q, JOINTS):
            self.limit(name, angle)
        return q

    def limit(self, name, angle):
        low, high = self.hardware['limit_rad'][name]
        if not low <= angle <= high:
            raise ValueError(f'{name} outside limits: {angle}')
        return float(angle)

    def ready(self, joints):
        q = self.feedback(joints)
        target = self.ready_goal()
        tol = positive(self.real.get('ready_tolerance_rad', self.real['joint_tolerance_rad']),
                       'ready_tolerance_rad')
        errors = [f'{name} {err:+.4f} rad'
                  for name, err in zip(JOINTS[:5], q[:5] - target[:5]) if abs(err) > tol]
        if errors:
            raise ValueError(f'robot is outside ready pose (±{tol:.3f} rad): ' + ', '.join(errors))
        self.require_open(q[5])

    def ready_goal(self):
        target = vector(self.real['ready_joint_positions_rad'], 6, 'ready_joint_positions_rad')
        return self.feedback(target).copy()

    def open_threshold(self):
        tol = positive(self.real.get('gripper_open_tolerance_rad', self.real['joint_tolerance_rad']),
                       'gripper_open_tolerance_rad')
        threshold = self.grip_angle(True) - tol
        band = self.real.get('grasp_gripper_range_rad')
        if band is not None and threshold <= vector(band, 2, 'grasp_gripper_range_rad')[1]:
            raise ValueError('gripper open threshold overlaps grasp range')
        return threshold

    def require_open(self, angle):
        threshold = self.open_threshold()
        if angle < threshold:
            raise ValueError(f'empty open gripper required: {angle:.4f} < {threshold:.4f} rad')

    def grip_angle(self, opened):
        # 실물 그리퍼 각도는 시뮬보다 약 0.28 rad 닫힌 쪽이다 (#52). real 값이 있으면 그것을 쓴다.
        key = 'gripper_open_rad' if opened else 'gripper_closed_rad'
        value = self.real.get(key)
        return self.limit('gripper', _number(self.control[key] if value is None else value, key))

    def manual(self, frame_xyz, q, args, initial):
        delta = vector(args.delta, 3, '--delta')
        dr = _number(args.roll_delta, '--roll-delta')
        if np.any(delta) and np.linalg.norm(delta) > positive(self.real['manual_step_limit_m'], 'manual_step_limit_m'):
            raise ValueError('manual translation exceeds measured step limit')
        if dr and abs(dr) > positive(self.real['manual_roll_limit_rad'], 'manual_roll_limit_rad'):
            raise ValueError('manual rotation exceeds measured step limit')
        pitch = float(sum(q[1:4]))
        xyz = tuple(frame_xyz if initial else frame_xyz + delta)
        roll = self.limit('wrist_roll', q[4] if initial else q[4] + dr)
        check_workspace(xyz, pitch, self.hardware['pose_range_limit'])
        if not initial and (np.any(delta) or dr):
            solve(q[:5], xyz, pitch, roll=roll)
        grip = float(q[5])
        opened = grip >= self.open_threshold()
        if not initial and args.grip != 'hold':
            opened = args.grip == 'open'
            grip = self.grip_angle(opened)
        return Target(xyz, pitch, roll, opened, grip)

    def configure_policy(self):
        missing = [key for key in ('gripper_frame_to_grasp_center', 'wrist_yaw_mapping',
                                   'surface_z_m', 'tool_pitch_rad') if self.real.get(key) is None]
        if missing:
            raise ValueError('missing real policy calibration: ' + ', '.join(missing))
        # Real-arm-only tolerances for phase transitions (never the policy's observation).
        overrides = self.real.get('controller_tolerance_overrides') or {}
        if set(overrides) - {'z_tolerance_m', 'xy_tolerance_m'}:
            raise ValueError('unsupported controller_tolerance_overrides')
        merged = {**self.cfg, 'control': {**self.cfg['control'], **overrides}}
        if merged['control'].get('policy_mode') == 'full':
            from robot.full_control import make_controller
            self.controller = make_controller(merged)
        else:
            self.controller = PhaseController(merged)
        self.held = None
        self.last_target = None
        self.reject_streak = 0
        self.offset = vector(self.real['gripper_frame_to_grasp_center'], 3, 'gripper_frame_to_grasp_center')
        self.axis = unit_axis(self.real['wrist_yaw_mapping'])
        self.pitch = _number(self.real['tool_pitch_rad'], 'tool_pitch_rad')
        self.surface = _number(self.real['surface_z_m'], 'surface_z_m')
        task = self.cfg['task']
        self.lift_min_height = positive(task['lift_min_height_m'], 'lift_min_height_m')
        self.resting_tolerance = positive(task['resting_tolerance_m'], 'resting_tolerance_m')
        # Older real configs used their approach tolerance for this distance.
        self.grasp_xy_tolerance = positive(
            self.real.get('grasp_xy_tolerance_m', self.control['xy_tolerance_m']),
            'grasp_xy_tolerance_m')
        self.area_reference = self.real.get('top_face_height_calibration')
        if self.area_reference is not None:
            ref = self.area_reference
            self.table_area = positive(ref['table_area_px2'], 'table_area_px2')
            self.raised_area = positive(ref['raised_area_px2'], 'raised_area_px2')
            self.raised_height = positive(ref['raise_m'], 'raise_m')
            if self.raised_area <= self.table_area:
                raise ValueError('top face must appear larger at the raised reference')
        self.grasp_range = vector(self.real['grasp_gripper_range_rad'], 2, 'grasp_gripper_range_rad')
        lo, hi = self.grasp_range
        self.limit('gripper', lo)
        self.limit('gripper', hi)
        self.open_min, closed = self.open_threshold(), self.grip_angle(False)
        if lo > hi or lo <= closed <= hi or closed >= self.open_min:
            raise ValueError('measured cube grasp range overlaps open or empty closed position')

    def bottom_z(self, cube):
        if cube.get('bottom_z_m') is not None:
            return cube['bottom_z_m']
        area = cube.get('top_face_area_px2')
        if area is None or self.area_reference is None:
            return None
        # For a level face and overhead pinhole camera, depth is proportional
        # to 1/sqrt(area). Only interpolate within the calibrated height span.
        fraction = ((1 / math.sqrt(area) - 1 / math.sqrt(self.table_area))
                    / (1 / math.sqrt(self.raised_area) - 1 / math.sqrt(self.table_area)))
        height = self.raised_height * fraction
        tol = self.resting_tolerance
        if not -tol <= height <= self.raised_height + tol:
            raise ValueError('top face area outside calibrated height range')
        return self.surface + height

    def reset_held(self):
        self.held = None
        self.last_target = None
        self.reject_streak = 0

    def height_known(self, cube):
        # 면적 보정이 없으면 잡지 않은 큐브는 작업면에 놓였다고 본다 (#53).
        return self.area_reference is None or self.bottom_z(cube) is not None

    def state(self, frame_xyz, q, cube):
        rotation = forward_matrix(q[:5])[:3, :3]
        centre = frame_xyz + rotation @ self.offset
        correction = self.real.get('place_correction_xy_m')
        if correction and self.controller.phase in (Phase.TRANSPORT, Phase.LOWER_RELEASE):
            # Real arm only: report the carried point shifted so that the controller
            # sets the cube down where it was measured to land short (12/16 trials).
            centre = centre + np.array([float(correction[0]), float(correction[1]), 0.0])
        xy, yaw = (cube['x_m'], cube['y_m']), cube['yaw_rad']
        capture = cube.get('capture_stamp_sec')
        in_band = self.grasp_range[0] <= q[5] <= self.grasp_range[1]
        # #53: 잡은 뒤에는 탑뷰가 큐브 윗면을 가리고 면적 높이 추정도 잡음보다 작다.
        # 들기·운반·내리기에서 잡힘 각도면 큐브가 잡는 중심과 같이 움직인다고 본다.
        attached = in_band and self.controller.phase in (Phase.LIFT, Phase.TRANSPORT, Phase.LOWER_RELEASE)
        if getattr(self.controller, 'free', False):
            # 단계 없는 정책: 집게 각도와 위치 측정만으로 판단한다. 이미 물고 있었거나 큐브 자리에서 물었을 때.
            attached = in_band and (self.held is not None or math.dist(centre[:2], xy) <= self.grasp_xy_tolerance)
        if attached:
            xy = (float(centre[0]), float(centre[1]))
            if getattr(self.controller, 'free', False):
                # 닫히는 집게가 큐브를 나란히 돌린다. 가려진 동안 잡기 전 각도를 계속 주면 바르게 놓고도 다시 잡는다 (12/18).
                yaw = math.remainder(heading(rotation, self.axis), math.pi / 2)
            bottom = self.surface + float(centre[2]) - self.control['grasp_height_m']
            self.held = (xy, yaw, bottom, capture)
        elif self.held is not None and (capture is None or capture <= self.held[3]):
            # 놓은 뒤 새 촬영이 오기 전까지는 마지막으로 잡고 있던 위치를 쓴다(잡기 전 관측은 옛 위치).
            xy, yaw, bottom = self.held[0], self.held[1], max(self.surface, min(self.held[2], self.surface))
        else:
            self.held = None
            bottom = self.bottom_z(cube)
            if bottom is None and self.area_reference is None:
                bottom = self.surface
        # 손목까지 정책이 정하면(행동 5개) 측정한 큐브 XY·yaw를 그대로 준다. 아래 보정은 큐브 각도를 항상
        # self_align_heading_rad로 바꿔 알려 정책이 손목을 돌릴 수 없게 한다 (12/18: 12~16도 돌아간 큐브 잡기 실패).
        if (self.real.get('self_align_grasp') and not getattr(self.controller, 'yaw_policy', False)
                and self.held is None
                and self.controller.phase <= Phase.CLOSE):
            # Real arm only: keep the calibrated jaw orientation for every cube.
            # The jaws open wide enough for a turned cube, which squares up against
            # the fixed jaw as they close. Tell the controller the cube is square to
            # the jaw axis, and move the target off the fixed jaw by the extra
            # half-width a turned cube has along that axis.
            # The jaw heading is the one measured in the hand-posed calibration grasp,
            # so the arm reproduces that posture and its offset holds exactly.
            axis = float(self.real.get('self_align_heading_rad', self.control['grasp_axis_yaw_rad']))
            turn = math.remainder(yaw - axis, math.pi / 2)
            half = self.cfg['task']['cube_size_m'] / 2
            extra = half * (abs(math.cos(turn)) + abs(math.sin(turn))) - half
            xy = (xy[0] + extra * math.cos(axis), xy[1] + extra * math.sin(axis))
            yaw = math.remainder(axis, math.pi / 2)
        opened = q[5] >= self.open_min
        grasped = in_band and math.dist(centre[:2], xy) <= self.grasp_xy_tolerance
        supported = (bottom is not None
                     and self.surface - self.resting_tolerance <= bottom <= self.surface + self.resting_tolerance)
        lifted = grasped and bottom is not None and bottom >= self.surface + self.lift_min_height
        # Nominal table-height Z is used only for the mandatory position tuple.
        # The controller consumes cube XY; missing depth supplies no physical evidence.
        z = (self.surface if bottom is None else bottom) + self.cfg['task']['cube_size_m'] / 2
        return ControllerState(tuple(centre), (*xy, z), yaw, heading(rotation, self.axis),
                               bool(opened), bool(grasped), bool(lifted), bool(opened and supported),
                               bool(supported), bottom_inside(xy, yaw, self.cfg['task']))

    def solve_target(self, joints, position, command):
        """One strict IK + workspace check for a grasp-centre point. Raises ValueError."""
        solution = solve(joints[:5], position, self.pitch,
                         offset=self.offset, axis=self.axis, yaw=command.grasp_yaw_rad,
                         yaw_period=command.grasp_yaw_period_rad)
        xyz = tuple(float(v) for v in forward_matrix(solution)[:3, 3])
        check_workspace(xyz, self.pitch, self.hardware['pose_range_limit'])
        return xyz, float(solution[4])

    def max_reject_steps(self):
        """Consecutive unreachable steps tolerated before stopping (sim: 20 ticks = 1 s)."""
        seconds = float(self.real.get('max_ik_reject_s', 1.0))
        period = positive(self.control['policy_period_s'], 'policy_period_s')
        return max(1, int(round(seconds / period)))

    def target(self, command, joints, strict=False):
        """Grasp-centre command -> wrist target the Jetson IK accepts.

        An unreachable point (fixed tool pitch near full extension, workspace box) no
        longer ends the trial at once. As in learning/env.py the step from the current
        grasp centre is shortened (1, 1/2, 1/4, 1/8); if none is reachable the last
        accepted wrist pose is held with the new gripper command. Only a streak longer
        than real.max_ik_reject_s (default 1 s, the sim's ik_valid limit) stops the trial.
        """
        position = np.asarray(command.target_position_m, float)
        correction = self.real.get('place_correction_xy_m')
        if correction and command.phase in (Phase.TRANSPORT, Phase.LOWER_RELEASE):
            # state() reported the carried point shifted by the correction, so the
            # command is in that shifted frame: undo it for the real grasp centre.
            # Without this the arm drifts backwards by the correction every step.
            position = position - np.array([float(correction[0]), float(correction[1]), 0.0])
        grip = self.grip_angle(command.gripper_open)
        if strict or float(self.real.get('max_ik_reject_s', 1.0)) <= 0:
            # max_ik_reject_s: 0 keeps the 12/16 behaviour (stop on the first refusal).
            xyz, roll = self.solve_target(joints, position, command)
            return Target(xyz, self.pitch, roll, command.gripper_open, grip)
        q = np.asarray(joints[:5], float)
        frame = forward_matrix(q)
        here = frame[:3, 3] + frame[:3, :3] @ self.offset
        error = None
        for fraction in (1.0, 0.5, 0.25, 0.125):
            try:
                xyz, roll = self.solve_target(joints, here + fraction * (position - here), command)
            except ValueError as exc:
                error = error or exc
                continue
            self.reject_streak = 0
            tag = '' if fraction == 1.0 else f'partial:{fraction:g}'
            self.last_target = Target(xyz, self.pitch, roll, command.gripper_open, grip, tag)
            return self.last_target
        self.reject_streak = getattr(self, 'reject_streak', 0) + 1
        if self.reject_streak > self.max_reject_steps():
            raise ValueError(f'IK rejected {self.reject_streak} steps in a row: {error}')
        last = getattr(self, 'last_target', None)
        if last is None:
            # Nothing accepted yet this trial: hold the measured wrist pose.
            xyz = tuple(float(v) for v in frame[:3, 3])
            pitch = float(np.sum(q[1:4]))
            check_workspace(xyz, pitch, self.hardware['pose_range_limit'])
            last = Target(xyz, pitch, float(q[4]), command.gripper_open, grip)
        return Target(last.frame_xyz, last.pitch, last.roll, command.gripper_open, grip, 'hold')


def policy_config(config, config_path, model_path):
    """Apply only declared phase settings for the explicitly selected checkpoint."""
    overrides = config['real'].get('policy_control_overrides', {})
    for path, values in overrides.items():
        if (Path(config_path).parent / path).resolve() == Path(model_path).resolve():
            if set(values) - {'policy_phases', 'descend_residual_scale_m', 'place_residual_scale_m'}:
                raise ValueError('unsupported policy control override')
            config = {**config, 'control': {**config['control'], **values}}
            break
    snapshot_path = Path(model_path).with_name('config_resolved.yaml')
    if snapshot_path.is_file():
        from robot.full_control import OBSERVATION_SIZES
        snapshot = read_yaml(snapshot_path)
        if snapshot.get('observation', {}).get('version') in OBSERVATION_SIZES:
            # full 모드(#73): 관측 계약과 행동 크기·높이 한계는 학습 스냅샷을 따른다.
            # 나머지 control(높이·허용값·시간)은 load_policy가 스냅샷과 같은지 확인한다.
            control = {k: v for k, v in config['control'].items() if k not in (
                'policy_phases', 'descend_residual_scale_m', 'place_residual_scale_m')}
            control.update({k: snapshot['control'][k] for k in ('policy_mode', 'action_size', 'full')})
            config = {**config, 'observation': snapshot['observation'], 'control': control}
    return config


def load_policy(model_path, config_path, config):
    from learning.env import build_observation
    from stable_baselines3 import SAC

    model_path = Path(model_path)
    snapshot_path = model_path.with_name('config_resolved.yaml')
    if not snapshot_path.is_file():
        default_model = config_path.parent / config['real']['model_path']
        if model_path.resolve() != default_model.resolve():
            raise ValueError(f'missing matching policy config: {snapshot_path}')
        snapshot_path = config_path.parent / config['real']['policy_config_path']
    snapshot = read_yaml(snapshot_path)
    for section in ('task', 'observation', 'control'):
        if snapshot[section] != config[section]:
            raise ValueError(f'policy config mismatch: {section}')
    if config['control'].get('policy_mode') == 'full':
        return _load_full(model_path, config)
    build_observation(0, (0, 0), (0, 0), config)
    model = SAC.load(model_path, device='cpu')
    if model.observation_space.shape != (12,) or model.action_space.shape != (2,):
        raise ValueError('policy requires observation[12] and action[2]')
    if not (np.all(model.action_space.low == -1) and np.all(model.action_space.high == 1)):
        raise ValueError('unexpected SAC action bounds')

    def predict(controller, state):
        goal = controller.goal_xy(state)
        error = np.subtract(goal, state.eef_position_m[:2])
        obs = build_observation(controller.phase, error, controller.previous_action_xy, config)
        action, _ = model.predict(obs, deterministic=True)
        return vector(action, 2, 'policy action')

    return predict


def _load_full(model_path, config):
    """full 모드 SAC: 관측 25개 -> 행동 4개(dx·dy·dz·집게)."""
    from stable_baselines3 import SAC

    from robot.full_control import build_full_observation

    obs_size, act_size = int(config['observation']['size']), int(config['control']['action_size'])
    model = SAC.load(model_path, device='cpu')
    if model.observation_space.shape != (obs_size,) or model.action_space.shape != (act_size,):
        raise ValueError(f'full policy requires observation[{obs_size}] and action[{act_size}]')
    if not (np.all(model.action_space.low == -1) and np.all(model.action_space.high == 1)):
        raise ValueError('unexpected SAC action bounds')

    def predict(controller, state):
        obs = np.asarray(build_full_observation(controller, state, config), dtype=np.float32)
        action, _ = model.predict(obs, deterministic=True)
        return vector(action, act_size, 'policy action')

    return predict
