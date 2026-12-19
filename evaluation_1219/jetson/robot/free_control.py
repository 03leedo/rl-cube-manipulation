"""단계가 없는 정책 제어 (#73). 시작부터 끝까지 정책이 이동·집게·손목을 정한다.

단계(접근·닫기·들기…)를 나누지 않고, 관측에도 명령에도 보정에도 쓰지 않는다. 모든 순간에 같은 식 하나만 쓴다:
    새 목표 = 직전 목표 + 정책 행동 x 한 걸음 (측정 위치에서 lead 이상 앞서지 않게)
여기 남은 코드는 작업 범위 제한, 전체 제한 시간, 성공 판정뿐이고 정책의 행동을 바꾸지 않는다.
"""
import math

from robot.control import ControlCommand, ControllerState, Phase, _EPS, _number, _vector
from robot.full_control import OPEN_THRESHOLD, STALL_TICKS, YAW_ACTION_SIZE, FullController

FREE_VERSION = 'g15_free_v2'
FREE_SIZE = 34
COMMAND_INDEX = 19           # 관측에서 직전 집게 명령(+1 열기, -1 닫기)의 자리
COMMAND_AGE_S = 1.5


class FreeController(FullController):
    free = True

    def __init__(self, config):
        super().__init__({**config, 'observation': {**config['observation'], 'version': None}})
        if self.ACTION_SIZE != YAW_ACTION_SIZE:
            raise ValueError('free policy requires 5 actions')
        full = config['control']['full']
        self.lead = tuple(_number(full[k], k) for k in ('lead_xy_m', 'lead_z_m', 'lead_yaw_rad'))
        if min(self.lead) <= 0:
            raise ValueError('lead limits must be positive')
        self.axis_yaw = float(config['control']['grasp_axis_yaw_rad'])
        self.z_gain = _number(config.get('real', {}).get('free_z_gain', 1.0), 'free_z_gain')
        if not 0 < self.z_gain <= 1:
            raise ValueError('free_z_gain must be in (0, 1]')

    def reset(self):
        super().reset()
        self.target = None
        self.target_yaw = None
        self.command_age_s = 0.0
        self.grasp_history = []

    def held(self, state):
        """잡힘 측정의 잡음 제거: 최근 0.3초 안에 한 번이라도 잡힘으로 측정됐는지. 모든 순간에 같다."""
        return bool(state.grasped or any(self.grasp_history))

    @property
    def policy_active(self):
        return not self.done

    def yaw_error(self, state):
        """한 방향(닫힘축 기준)까지의 손목 오차. 잡을 때와 놓을 때가 같다."""
        return math.remainder(self.axis_yaw - state.gripper_yaw_rad, 2 * math.pi)

    def update(self, state, action, dt):
        if self.done:
            return self._last_command, self.phase
        if not isinstance(state, ControllerState):
            raise TypeError('state must be ControllerState')
        dt = _number(dt, 'dt')
        if dt < 0:
            raise ValueError('dt must be nonnegative')
        action = tuple(max(-1.0, min(1.0, v)) for v in _vector(action, self.ACTION_SIZE, 'action'))
        cfg = self.config
        self.elapsed_s += dt
        self.command_age_s += dt
        if not state.valid:
            return self._finish(state, 'invalid_observation')
        if not state.ik_valid:
            return self._finish(state, 'ik_failure')
        # 성공 판정. 명령에는 쓰지 않는다.
        if state.grasped and state.lifted:
            self._lifted = True
        stable = (self._lifted and state.released and state.gripper_open and not state.grasped
                  and state.supported and state.bottom_inside)
        self.hold_elapsed_s = self.hold_elapsed_s + dt if stable and self._stable_before else 0.0
        self._stable_before = stable
        if stable and self.hold_elapsed_s + _EPS >= cfg.hold_time_s:
            return self._finish(state, 'success', success=True)
        if self.elapsed_s + _EPS >= cfg.time_limit_s:
            return self._finish(state, 'time_limit')

        measured = state.eef_position_m
        self.grasp_history = (self.grasp_history + [bool(state.grasped)])[-6:]
        self.z_history = (self.z_history + [measured[2]])[-(STALL_TICKS + 1):]
        opened = self.open_command
        if abs(action[3]) > OPEN_THRESHOLD:
            opened = action[3] > 0
        if opened != self.open_command:
            self.open_command, self.command_age_s = opened, 0.0
        base = self.target or measured
        ahead = [base[i] + action[i] * self.scale - measured[i] for i in range(3)]
        # Uniform vertical gain, independent of gripper and task state.
        ahead[2] = base[2] + action[2] * self.scale * self.z_gain - measured[2]
        lead_xy, lead_z, lead_yaw = self.lead
        size = math.hypot(*ahead[:2])
        if size > lead_xy:
            ahead[:2] = [v * lead_xy / size for v in ahead[:2]]
        z = measured[2] + max(-lead_z, min(lead_z, ahead[2]))
        self.target = (measured[0] + ahead[0], measured[1] + ahead[1], min(self.max_height, max(self.min_height, z)))
        base_yaw = state.gripper_yaw_rad if self.target_yaw is None else self.target_yaw
        turn = math.remainder(base_yaw + action[4] * self.yaw_scale - state.gripper_yaw_rad, 2 * math.pi)
        self.target_yaw = state.gripper_yaw_rad + max(-lead_yaw, min(lead_yaw, turn))
        self.previous_action = action
        self.previous_action_xy = action[:2]
        self._last_command = ControlCommand(
            self.target, self.target_yaw, self.open_command, self.phase, grasp_yaw_period_rad=2 * math.pi,
            applied_action_xy=action, policy_used=True)
        return self._last_command, self.phase


def build_free_observation(controller, state, config):
    """시뮬과 실물이 같이 쓰는 관측 34개. 단계 정보는 없다.

    0~5 큐브-잡는 중심(15 cm·1 cm 단위), 6~11 놓을 곳-잡는 중심, 12~15 목표-큐브 XY, 16 높이,
    17 집게 열림(측정), 18 잡힘(측정), 19 직전 집게 명령, 20 그 명령을 유지한 시간,
    21~22 손목 오차, 23~24 큐브 각도(90도 주기), 25~27 직전 목표-측정 위치, 28~31 직전 행동(XYZ·손목), 32 최근 높이 변화,
    33 큐브 바닥이 목표 칸 안에 있는지(측정)
    """
    obs_cfg, control = config['observation'], config['control']
    if obs_cfg.get('version') != FREE_VERSION or obs_cfg.get('size') != FREE_SIZE:
        raise ValueError('unsupported free observation contract')
    coarse, fine = float(obs_cfg['error_scale_m']), float(obs_cfg['fine_scale_m'])
    clip = lambda v: max(-1.0, min(1.0, float(v)))
    eef, cube, place, out = state.eef_position_m, state.cube_position_m, controller.place_xy, []
    # Constant shift of the two grasp-X features only. Keep sensed cube and scoring intact.
    dx = _number((config.get('real') or {}).get('grasp_input_x_offset_m', 0.0), 'grasp_input_x_offset_m')
    grasp = (cube[0] + dx, cube[1], control['grasp_height_m'])
    for point in (grasp, (*place, control['place_height_m'])):
        d = [point[i] - eef[i] for i in range(3)]
        out += [clip(v / coarse) for v in d] + [clip(v / fine) for v in d]
    goal = config['task']['goal_center_xy_m']
    d = [goal[i] - cube[i] for i in range(2)]
    out += [clip(v / coarse) for v in d] + [clip(v / fine) for v in d]
    out.append(clip((eef[2] - control['grasp_height_m']) / 0.05))
    out += [float(state.gripper_open), float(controller.held(state)), 1.0 if controller.open_command else -1.0,
            clip(controller.command_age_s / COMMAND_AGE_S)]
    yaw = controller.yaw_error(state)
    out += [clip(yaw / math.pi), clip(yaw / 0.2)]
    out += [math.sin(4 * state.cube_yaw_rad), math.cos(4 * state.cube_yaw_rad)]
    target = controller.target or eef
    out += [clip((target[i] - eef[i]) / 0.025) for i in range(3)]
    previous = controller.previous_action
    out += [clip(v) for v in (*previous[:3], previous[4])]
    history = controller.z_history or [eef[2]]
    out.append(clip((eef[2] - history[0]) / 0.01))
    out.append(float(state.bottom_inside))
    return out
