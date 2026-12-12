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


def cube_packet(data, last_seq, last_stamp, last_session=None, retired_sessions=None):
    packet = json.loads(data)
    if not isinstance(packet, dict) or packet.get('valid') is not True or packet.get('frame_id') != 'base_link':
        raise ValueError('invalid cube observation')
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

    def ready_tolerance(self):
        tol = self.real.get('ready_tolerance_rad')
        if tol is None:
            tol = self.real['joint_tolerance_rad']
        return positive(tol, 'ready_tolerance_rad')

    def ready_problems(self, joints):
        """정책 시작 전 준비 자세 점검 (#59). 어긋난 항목 목록을 돌려준다(비면 통과).

        팔 관절 5개만 준비 자세 ± ready_tolerance_rad로 본다. 그리퍼는 열림·닫힘 어느 쪽이든 된다
        (접근 단계에서 제어기가 연다. 시뮬도 0.2 rad로 닫힌 채 시작한다). 큐브를 문 채 시작하는 것은
        Trial.start가 잡힘 판정으로 막는다. ready_joint_positions_rad의 6번째(그리퍼) 값은 기록용이다.
        """
        target = vector(self.real['ready_joint_positions_rad'], 6, 'ready_joint_positions_rad')
        tol = self.ready_tolerance()
        return [f'{name} {d:+.3f} rad' for name, d in zip(JOINTS[:5], np.asarray(joints[:5]) - target[:5])
                if abs(d) > tol]

    def ready_warning(self, joints):
        """준비 자세에서 벗어났으면 설명 문자열, 아니면 None. 시작을 막지 않는다(#59): 드라이버가 관절
        속도를 제한하므로 어디서 시작해도 천천히 움직이고, 시작 검사 때문에 팔이 못 움직이는 일을 없앤다."""
        if self.real.get('ready_joint_positions_rad') is None:
            return 'ready_joint_positions_rad not set: start pose unchecked'
        problems = self.ready_problems(joints)
        if problems:
            return f'outside ready pose: {", ".join(problems)} (tolerance {self.ready_tolerance():.3f})'
        return None

    def grip_angle(self, opened):
        # 실물 그리퍼 각도는 시뮬보다 약 0.28 rad 닫힌 쪽이다 (#52). real 값이 있으면 그것을 쓴다.
        key = 'gripper_open_rad' if opened else 'gripper_closed_rad'
        value = self.real.get(key)
        return self.limit('gripper', _number(self.control[key] if value is None else value, key))

    def open_threshold(self):
        # #57: 실물 그리퍼는 열림 목표 0.63까지 못 가고 0.618에서 멈춘다. 열림은 한쪽만 본다
        # (목표 − 여유 이상이면 열림, 더 벌린 쪽도 열림). 시뮬 env도 같은 한쪽 판정이다.
        tol = self.real.get('gripper_open_tolerance_rad')
        if tol is None:
            tol = self.real['joint_tolerance_rad']
        return self.grip_angle(True) - positive(tol, 'gripper_open_tolerance_rad')

    def is_open(self, angle):
        return float(angle) >= self.open_threshold()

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
        opened = self.is_open(grip)
        if not initial and args.grip != 'hold':
            opened = args.grip == 'open'
            grip = self.grip_angle(opened)
        return Target(xyz, pitch, roll, opened, grip)

    def configure_policy(self):
        self.controller = PhaseController(self.cfg)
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
        self.joint_tol = positive(self.real['joint_tolerance_rad'], 'joint_tolerance_rad')
        self.open_min = self.open_threshold()
        closed = self.grip_angle(False)
        if lo > hi or self.open_min <= hi or lo <= closed <= hi:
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

    def height_known(self, cube):
        # 면적 보정이 없으면 잡지 않은 큐브는 작업면에 놓였다고 본다 (#53).
        return self.area_reference is None or self.bottom_z(cube) is not None

    def state(self, frame_xyz, q, cube):
        rotation = forward_matrix(q[:5])[:3, :3]
        centre = frame_xyz + rotation @ self.offset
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

    def target(self, command, joints):
        solution = solve(joints[:5], command.target_position_m, self.pitch,
                         offset=self.offset, axis=self.axis, yaw=command.grasp_yaw_rad,
                         yaw_period=command.grasp_yaw_period_rad)
        xyz = tuple(forward_matrix(solution)[:3, 3])
        check_workspace(xyz, self.pitch, self.hardware['pose_range_limit'])
        return Target(xyz, self.pitch, float(solution[4]), command.gripper_open,
                      self.grip_angle(command.gripper_open))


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
