"""단계가 없는 정책 제어 (#73). 시작부터 끝까지 정책이 이동·집게·손목을 정한다.

매 주기 직전 목표에 정책이 요청한 이동량을 더한다. 실제 측정값보다 앞서는
거리가 허용 범위를 넘으면 제한한다. 성공 판정은 제어를 종료할 때만 쓴다.
"""
import math

from robot.control import ControlCommand, ControllerState, Phase, _EPS, _number, _vector
from robot.full_control import OPEN_THRESHOLD, STALL_TICKS, YAW_ACTION_SIZE, FullController

FREE_VERSION = 'g15_free_v2'
FREE_SIZE = 34
COMMAND_INDEX = 19           # 관측에서 직전 집게 명령(+1 열기, -1 닫기)의 자리
COMMAND_AGE_S = 1.5
GRASP_HISTORY_TICKS = 6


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

    def reset(self):
        super().reset()
        self.target = None
        self.target_yaw = None
        self.command_age_s = 0.0
        self.grasp_history = []

    def held(self, state):
        """현재 측정이나 직전 6주기 중 한 번이라도 잡힘이 측정됐는지 확인한다."""
        return bool(state.grasped or any(self.grasp_history))

    @property
    def policy_active(self):
        return not self.done

    def yaw_error(self, state):
        """한 방향(닫힘축 기준)까지의 손목 오차. 잡을 때와 놓을 때가 같다."""
        return math.remainder(self.axis_yaw - state.gripper_yaw_rad, 2 * math.pi)

    def update(self, state: ControllerState, action, dt: float):
        if self.done:
            return self._last_command, self.phase
        if not isinstance(state, ControllerState):
            raise TypeError('state must be ControllerState')
        dt = _number(dt, 'dt')
        if dt < 0:
            raise ValueError('dt must be nonnegative')
        action = tuple(max(-1.0, min(1.0, v)) for v in _vector(action, self.ACTION_SIZE, 'action'))
        self.elapsed_s += dt
        self.command_age_s += dt
        if not state.valid:
            return self._finish(state, 'invalid_observation')
        if not state.ik_valid:
            return self._finish(state, 'ik_failure')
        if self._update_hold(state, dt):
            return self._finish(state, 'success', success=True)
        if self.elapsed_s + _EPS >= self.config.time_limit_s:
            return self._finish(state, 'time_limit')

        measured = state.eef_position_m
        self.grasp_history = (self.grasp_history + [bool(state.grasped)])[-GRASP_HISTORY_TICKS:]
        self.z_history = (self.z_history + [measured[2]])[-(STALL_TICKS + 1):]
        self._update_gripper(action[3])
        self.target = self._next_position(measured, action)
        self.target_yaw = self._next_yaw(state.gripper_yaw_rad, action[4])
        self.previous_action = action
        self.previous_action_xy = action[:2]
        self._last_command = ControlCommand(
            self.target, self.target_yaw, self.open_command, self.phase, grasp_yaw_period_rad=2 * math.pi,
            applied_action_xy=action, policy_used=True)
        return self._last_command, self.phase

    def _update_hold(self, state, dt):
        """들어 올린 이력이 있고 연속된 두 측정이 모두 안정적일 때만 시간을 누적한다."""
        if state.grasped and state.lifted:
            self._lifted = True
        stable = (self._lifted and state.released and state.gripper_open and not state.grasped
                  and state.supported and state.bottom_inside)
        self.hold_elapsed_s = self.hold_elapsed_s + dt if stable and self._stable_before else 0.0
        self._stable_before = stable
        return stable and self.hold_elapsed_s + _EPS >= self.config.hold_time_s

    def _update_gripper(self, signal):
        if abs(signal) <= OPEN_THRESHOLD:
            return
        opened = signal > 0
        if opened != self.open_command:
            self.open_command, self.command_age_s = opened, 0.0

    def _next_position(self, measured, action):
        """XY는 거리로 제한하고 Z는 측정값과의 차이와 작업 높이를 차례로 검사한다."""
        base = self.target or measured
        ahead = [base[i] + action[i] * self.scale - measured[i] for i in range(3)]
        lead_xy, lead_z, _ = self.lead
        size = math.hypot(*ahead[:2])
        if size > lead_xy:
            ahead[:2] = [v * lead_xy / size for v in ahead[:2]]
        z = measured[2] + max(-lead_z, min(lead_z, ahead[2]))
        return measured[0] + ahead[0], measured[1] + ahead[1], min(self.max_height, max(self.min_height, z))

    def _next_yaw(self, measured_yaw, signal):
        lead_yaw = self.lead[2]
        base_yaw = measured_yaw if self.target_yaw is None else self.target_yaw
        turn = math.remainder(base_yaw + signal * self.yaw_scale - measured_yaw, 2 * math.pi)
        return measured_yaw + max(-lead_yaw, min(lead_yaw, turn))


def _clip(value):
    return max(-1.0, min(1.0, float(value)))


def _scaled_error(point, origin, coarse, fine):
    """정책이 학습한 순서대로 위치 오차 전체를 큰 단위와 작은 단위로 한 번씩 표현한다."""
    delta = [value - origin[i] for i, value in enumerate(point)]
    return [_clip(value / scale) for scale in (coarse, fine) for value in delta]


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
    eef, cube = state.eef_position_m, state.cube_position_m
    grasp = (*cube[:2], control['grasp_height_m'])
    place = (*controller.place_xy, control['place_height_m'])
    goal = config['task']['goal_center_xy_m'][:2]
    yaw = controller.yaw_error(state)
    target = controller.target or eef
    previous = controller.previous_action
    history = controller.z_history or [eef[2]]
    return [
        *_scaled_error(grasp, eef, coarse, fine),
        *_scaled_error(place, eef, coarse, fine),
        *_scaled_error(goal, cube, coarse, fine),
        _clip((eef[2] - control['grasp_height_m']) / 0.05),
        float(state.gripper_open), float(controller.held(state)),
        1.0 if controller.open_command else -1.0, _clip(controller.command_age_s / COMMAND_AGE_S),
        _clip(yaw / math.pi), _clip(yaw / 0.2),
        math.sin(4 * state.cube_yaw_rad), math.cos(4 * state.cube_yaw_rad),
        *(_clip((target[i] - eef[i]) / 0.025) for i in range(3)),
        *(_clip(value) for value in (*previous[:3], previous[4])),
        _clip((eef[2] - history[0]) / 0.01),
        float(state.bottom_inside),
    ]
