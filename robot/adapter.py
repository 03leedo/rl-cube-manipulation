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
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import LOWER, NAMES, UPPER, forward_matrix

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
        self.controller = PhaseController({**self.cfg, 'control': {**self.cfg['control'], **overrides}})
        self.held = None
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
        # 회차 첫 스텝은 지금 손목 기울기(실제로 닿아 있는 값)를 대체 기울기 힌트로 쓴다.
        self.fallback_pitch = 'current'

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
        if attached:
            xy = (float(centre[0]), float(centre[1]))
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
        if (self.real.get('self_align_grasp') and self.held is None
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
                               bool(supported), bottom_inside(xy, yaw, self.cfg['task']),
                               gripper_angle_rad=float(q[5]), tool_pitch_rad=float(sum(q[1:4])),
                               tip_position_m=tuple(float(v) for v in frame_xyz))

    def roll_to_align(self, joints, desired, period):
        """learning.env.Robot.roll_to_align과 같은 계산: jaw 축을 desired(mod period)로 돌리는 손목 각."""
        q = np.asarray(joints[:5], float).copy()
        roll0, wrap = float(q[4]), math.remainder

        def jaw(roll):
            q[4] = roll
            return heading(forward_matrix(q)[:3, :3], self.axis)
        best, best_error = roll0, math.inf
        for k in (0, -1, 1, -2, 2):
            roll, goal = roll0, None
            for _ in range(8):
                yaw = jaw(roll)
                if goal is None:
                    goal = yaw + wrap(desired - yaw, period) + k * period
                error = wrap(goal - yaw, 2 * math.pi)
                if abs(error) < 1e-4:
                    break
                slope = wrap(jaw(roll + 1e-3) - yaw, 2 * math.pi) / 1e-3
                if abs(slope) < 0.2:
                    break
                roll += min(max(error / slope, -0.5), 0.5)
            error = abs(wrap(desired - jaw(roll), period))
            if LOWER[4] <= roll <= UPPER[4] and error < best_error - 1e-6:
                best, best_error = roll, error
            if best_error < 1e-3:
                break
        return best

    def sim_step(self, position, command, joints):
        """한 주기 손끝 목표(최대 max_eef_step_m)와 손목 각(최대 max_joint_delta_rad). 시뮬과 같은 순서."""
        model = self.cfg['model']
        frame = forward_matrix(np.asarray(joints[:5], float))
        step = position - (frame[:3, 3] + frame[:3, :3] @ self.offset)
        length, limit = float(np.linalg.norm(step)), float(model['max_eef_step_m'])
        if length > limit:
            step = step * (limit / length)
        turn = self.roll_to_align(joints, command.grasp_yaw_rad, command.grasp_yaw_period_rad) - float(joints[4])
        limit = float(model['max_joint_delta_rad'])
        return frame[:3, 3] + step, float(joints[4]) + min(max(turn, -limit), limit)

    def target(self, command, joints):
        position = np.asarray(command.target_position_m, float)
        correction = self.real.get('place_correction_xy_m')
        if correction and command.phase in (Phase.TRANSPORT, Phase.LOWER_RELEASE):
            # state() reported the carried point shifted by the correction, so the
            # command is in that shifted frame: undo it for the real grasp centre.
            # Without this the arm drifts backwards by the correction every step.
            position = position - np.array([float(correction[0]), float(correction[1]), 0.0])
        # full 정책(#73)은 기울기도 고른다. 아니면 보정한 고정 기울기.
        pitch = self.pitch if command.pitch_rad is None else float(command.pitch_rad)
        from learning.env import pitch_fallbacks
        # full 정책(#73): 그 기울기로 안 닿으면 가장 가까운 닿는 기울기로 (시뮬 ik.pitch_fallback_rad와 같은 순서).
        limit = float(self.real.get('ik_pitch_fallback_rad') or 0.0) if command.pitch_rad is not None else 0.0
        candidates = [pitch] + pitch_fallbacks(pitch, limit)
        last = getattr(self, 'fallback_pitch', None)
        if last == 'current':
            last = float(np.sum(np.asarray(joints, float)[1:4]))
        if limit and last is not None and abs(last - pitch) <= limit + 0.05:
            # 실물 속도: 닿지 않는 기울기 하나에 IK 수십 ms라 12~24개를 다 시도하면 제어 주기를 놓친다.
            # 직전에 닿은 기울기를 이번 요청의 0.05 칸에 맞춰, 그 칸과 양옆 칸을 요청값 쪽부터 먼저 본다.
            # 경계는 스텝마다 조금씩만 움직여, 시뮬과 같은 대체값을 대개 2~4번 안에 찾는다.
            k = int(round((last - pitch) / 0.05))
            sign = 1 if k > 0 else -1
            front = [candidates[2 * (abs(j) - 1) + (1 if sign > 0 else 2)]
                     for j in (k - sign, k, k + sign) if 1 <= abs(j) and abs(j) * 0.05 <= limit + 1e-9
                     and j * sign > 0]
            candidates = [pitch] + front + [c for c in candidates[1:] if c not in front]
        goal = dict(offset=self.offset, axis=self.axis, yaw=command.grasp_yaw_rad,
                    yaw_period=command.grasp_yaw_period_rad)
        if command.pitch_rad is not None:
            # full 정책(#73): 시뮬 env._command와 같은 한 주기 제한. 없으면 손목 목표가 한 번에 90도 돌고
            # 손끝 목표가 5 cm 뛰어 Z_LIMIT으로 멈췄다(12/18 실물 010206, 020532).
            position, roll = self.sim_step(position, command, joints)
            goal = dict(roll=roll)
        for candidate in candidates:
            try:
                solution = solve(joints[:5], position, candidate, **goal)
                self.fallback_pitch = None if candidate == pitch else candidate
                pitch = candidate
                break
            except ValueError:
                if candidate == pitch and limit == 0.0:
                    raise
        else:
            raise ValueError('IK target unreachable at requested pitch and fallbacks')
        xyz = tuple(forward_matrix(solution)[:3, 3])
        check_workspace(xyz, pitch, self.hardware['pose_range_limit'])
        return Target(xyz, pitch, float(solution[4]), command.gripper_open,
                      self.grip_angle(command.gripper_open))


def policy_config(config, config_path, model_path):
    """Apply only declared phase settings for the explicitly selected checkpoint."""
    overrides = config['real'].get('policy_control_overrides', {})
    for path, values in overrides.items():
        if (Path(config_path).parent / path).resolve() == Path(model_path).resolve():
            # 손목 정책(#71)은 행동·관측 크기가 달라 observation과 control을 함께 바꾸고,
            # 실물 손목 고정(real.self_align_grasp)도 정책별로 끌 수 있다.
            control = {k: v for k, v in values.items() if k not in ('observation', 'real')}
            if set(control) - {'policy_phases', 'descend_residual_scale_m', 'action_size', 'policy_yaw_scale_rad',
                               'policy_mode', 'action_scale_z_m', 'grip_threshold', 'min_height_m', 'max_height_m',
                               'workspace_x_m', 'workspace_y_m', 'pitch_range_rad',
                               'full_goal_above_cube', 'place_offset_xy_m'}:
                raise ValueError('unsupported policy control override')
            # full 정책(#73)은 실물 보정 규칙(처짐 적분 xy_lag_gain, 놓는 위치 보정)도 끈다.
            if set(values.get('real', {})) - {'self_align_grasp', 'xy_lag_gain', 'place_correction_xy_m',
                                              'ik_pitch_fallback_rad'}:
                raise ValueError('unsupported policy real override')
            if set(values.get('observation', {})) - {'version', 'size'}:
                raise ValueError('unsupported policy observation override')
            return {**config, 'control': {**config['control'], **control},
                    'observation': {**config['observation'], **values.get('observation', {})},
                    'real': {**config['real'], **values.get('real', {})}}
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
    full = config['control'].get('policy_mode', 'phases') == 'full'
    if full:
        # 규칙 단계 없는 정책 (#73): 관측은 PhaseController.full_observation (시뮬 env와 같은 함수)
        sizes = {'g15_full_v2': 24, 'g15_full_v3': 29, 'g15_full_v4': 31, 'g15_full_v5': 32}
        if sizes.get(config['observation'].get('version')) != int(config['observation']['size']):
            raise ValueError('policy_mode full needs observation g15_full_v2 (24) or g15_full_v3 (29)')
    else:
        build_observation(0, (0, 0), (0, 0), config)
    size = int(config['observation']['size'])
    actions = int(config['control'].get('action_size', 2))
    model = SAC.load(model_path, device='cpu')
    if model.observation_space.shape != (size,) or model.action_space.shape != (actions,):
        raise ValueError(f'policy requires observation[{size}] and action[{actions}]')
    if not (np.all(model.action_space.low == -1) and np.all(model.action_space.high == 1)):
        raise ValueError('unexpected SAC action bounds')

    def predict(controller, state):
        if full:
            obs = np.asarray(controller.full_observation(state, config['observation']['error_scale_m'],
                                                         config['observation']['version']), dtype=np.float32)
            action, _ = model.predict(obs, deterministic=True)
            return vector(action, actions, 'policy action')
        goal = controller.goal_xy(state)
        error = np.subtract(goal, state.eef_position_m[:2])
        obs = build_observation(controller.phase, error, controller.previous_action_xy, config,
                                controller.yaw_features(state))
        action, _ = model.predict(obs, deterministic=True)
        return vector(action, actions, 'policy action')

    return predict
