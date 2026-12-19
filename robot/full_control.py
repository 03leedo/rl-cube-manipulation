"""full 모드 (#73): 잡는 점 XYZ 이동과 집게 개폐 시점을 매 틱 정책(SAC)이 정한다.

행동 4개, 모두 [-1, 1]
  0~2  dx, dy, dz: 측정한 잡는 중심 + 행동 × 스케일 (한 틱 최대 이동)
  3    집게: +0.5 넘으면 열기, -0.5 밑이면 닫기, 그 사이면 직전 명령 유지

단계는 정책 명령과 측정 사건으로만 바뀐다. 실물 runner와 기록 호환을 위해 기존 Phase 이름을 쓴다.
  APPROACH --(닫기 명령)--> CLOSE --(잡힘 측정)--> LIFT --(들림 측정)--> TRANSPORT
  CLOSE --(열기 명령)--> APPROACH                  (다시 잡기)
  LIFT·TRANSPORT --(열기 명령)--> LOWER_RELEASE --(놓임 측정)--> RETREAT --> HOLD

행동 3개(control.action_size: 3)이면 집게는 규칙이다 (강의 Week 11~12처럼 SAC는 XYZ만, 매 step).
  닫기: 잡는 중심이 큐브 XY 허용 안 + 손목 정렬 + 잡는 높이에 닿거나 그 근처에서 더 못 내려감
  열기: 들림 뒤 목표 XY 허용 안 + 놓는 높이에 닿거나 그 근처에서 더 못 내려감
  단계는 정책이 팔을 어디로 움직였는지에 따라 이 조건이 맞을 때 바뀐다.

행동 5개(control.action_size: 5)이면 손목 회전도 정책이 정한다. 실행 중 집게·손목에 규칙이 끼어들지 않는다.
  4     손목: 측정한 집게 yaw + 행동 × full.yaw_scale_rad (한 틱 최대 회전)
  규칙은 시연(learning.full_expert)과 보상에만 쓴다. 닫는 동안 자리 고정과 놓은 뒤 물러나기는 아직 규칙이다.

규칙으로 남는 것: 정책이 맡을 수 없거나 안전·판정에 해당하는 것만
  - 높이 하한·상한(작업면 충돌 방지), 관절·작업공간·IK 확인(실행기), 시간 제한
  - 잡힘·들림·놓임·성공 판정, 운반 중 놓침 실패
  - 손목 방향(행동 3·4개일 때만. 접근: 큐브 변에 맞춤, 운반: 목표 사각형에 맞춤, #71에서 별도로 학습 예정)
  - 놓은 뒤 물러나기·유지: 카메라가 큐브를 보도록 집게를 치운다(#50)
"""
import math
from dataclasses import replace

from robot.control import (_EPS, ControlCommand, ControllerConfig, ControllerState, Phase,
                           PhaseController, _number, _vector)

FULL_ACTION_SIZE = 4
XYZ_ACTION_SIZE = 3           # 집게 규칙
YAW_ACTION_SIZE = 5           # 집게와 손목 회전까지 정책
OPEN_THRESHOLD = 0.5
STALL_M = 0.0008              # 0.25 s 동안 이만큼도 못 내려갔으면 멈춘 것으로 본다
STALL_BAND_M = 0.010          # 목표 높이 위 이 범위 안에서 멈추면 닿은 것으로 본다
# 정책이 행동하는 단계. 여는 동안(LOWER_RELEASE)과 물러나기·유지는 규칙이 움직인다.
FULL_POLICY_PHASES = (Phase.APPROACH, Phase.CLOSE, Phase.LIFT, Phase.TRANSPORT)


def full_settings(control):
    full = control.get('full') or {}
    scale = _number(full.get('action_scale_m', control['action_scale_xy_m']), 'full.action_scale_m')
    low = _number(full.get('min_height_m', control['grasp_height_m'] - control['z_tolerance_m']),
                  'full.min_height_m')
    high = _number(full.get('max_height_m', control['transport_height_m'] + 0.04), 'full.max_height_m')
    if not 0 < scale <= 0.02:
        raise ValueError('full.action_scale_m must be in (0, 0.02]')
    if not low < control['grasp_height_m'] <= control['transport_height_m'] < high:
        raise ValueError('full height limits must bracket grasp and transport heights')
    return scale, low, high


class FullController(PhaseController):
    """PhaseController와 같은 update(state, action, dt) -> (ControlCommand, Phase)."""

    POLICY_PHASES = FULL_POLICY_PHASES

    def __init__(self, config):
        control = dict(config['control'])
        if control.get('policy_mode') != 'full' or control.get('action_size') not in (
                XYZ_ACTION_SIZE, FULL_ACTION_SIZE, YAW_ACTION_SIZE):
            raise ValueError('FullController needs control.policy_mode: full and action_size: 3, 4 or 5')
        self.ACTION_SIZE = int(control['action_size'])
        self.gripper_rule = self.ACTION_SIZE == XYZ_ACTION_SIZE
        self.yaw_policy = self.ACTION_SIZE == YAW_ACTION_SIZE
        # New snapshots opt in explicitly. Legacy checkpoints retain their phase logic.
        self.all_phases = config.get('observation', {}).get('version') == ALL_PHASES_VERSION
        if self.all_phases:
            if not self.yaw_policy or config['observation']['size'] != ALL_PHASES_SIZE:
                raise ValueError('all-phase policy requires 31 observations and 5 actions')
            self.POLICY_PHASES = FULL_POLICY_PHASES + (Phase.LOWER_RELEASE, Phase.RETREAT, Phase.HOLD)
        self.scale, self.min_height, self.max_height = full_settings(control)
        self.yaw_scale = 0.0
        if self.yaw_policy:
            self.yaw_scale = _number((control.get('full') or {}).get('yaw_scale_rad'), 'full.yaw_scale_rad')
            if not 0 < self.yaw_scale <= 0.22:          # 시뮬 max_joint_delta_rad
                raise ValueError('full.yaw_scale_rad must be in (0, 0.22]')
        # 닫히는 jaw가 큐브를 돌려 무는 방식(self-align). 관측·보상·시연의 손목 기준만 바꾸고 정책 명령은 바꾸지 않는다.
        self.self_square = bool((control.get('full') or {}).get('self_square', False))
        control['action_size'] = 2           # ControllerConfig는 높이·허용값·시간만 읽는다
        control['policy_phases'] = ['APPROACH', 'TRANSPORT']
        control.pop('descend_residual_scale_m', None)
        control.pop('place_residual_scale_m', None)
        super().__init__({**config, 'control': control})

    def reset(self):
        super().reset()
        self.previous_action = (0.0,) * self.ACTION_SIZE
        self.open_command = True
        self._release_xy = None
        self._release_yaw = None
        self._hold_target = None
        self.z_history = []

    @property
    def policy_active(self):
        return not self.done and self.phase in self.POLICY_PHASES

    def _reached(self, state, z_goal):
        """잡는 중심이 목표 높이에 닿았거나, 그 근처에서 내려가라는데 더 못 내려가고 멈췄는지."""
        z = state.eef_position_m[2]
        if z - z_goal <= self.config.z_tolerance_m:
            return True
        h = self.z_history
        return (z - z_goal <= STALL_BAND_M and len(h) > STALL_TICKS
                and h[0] - z < STALL_M and self.previous_action[2] < -0.1)

    def _rule_gripper(self, state):
        """집게 규칙(행동 3개). 단계 제어기 ALIGN_DESCEND·LOWER_RELEASE의 닫기·열기 조건과 같은 허용값."""
        cfg = self.config
        eef = state.eef_position_m
        if self.phase == Phase.APPROACH:
            cube = state.cube_position_m[:2]
            if (math.dist(eef[:2], cube) <= cfg.xy_tolerance_m and self._aligned(state)
                    and self._reached(state, cfg.grasp_height_m)):
                self.open_command = False
        elif self.phase in (Phase.LIFT, Phase.TRANSPORT) and self._lifted:
            if (math.dist(eef[:2], self.place_xy) <= cfg.xy_tolerance_m
                    and self._reached(state, cfg.place_height_m)):
                self.open_command = True

    def _approach_target_yaw(self, state):
        if self.self_square:
            return self.config.grasp_axis_yaw_rad      # 큐브 각도와 무관하게 한 방향으로 잡는다
        return super()._approach_target_yaw(state)

    def yaw_error(self, state):
        """잡을 방향(접근) 또는 놓을 방향(들기·운반)까지 남은 손목 회전. 관측·보상·시연용이고 명령에는 쓰지 않는다."""
        if self.phase == Phase.APPROACH:
            target = self._approach_target_yaw(state)
        elif self.phase in (Phase.LIFT, Phase.TRANSPORT) and self._place_yaw is not None:
            target = self._place_yaw
        else:
            return 0.0
        return math.remainder(target - state.gripper_yaw_rad, 2 * math.pi)

    def goal_xy(self, state):
        if self.phase in (Phase.APPROACH, Phase.CLOSE):
            return state.cube_position_m[:2]
        if self.phase <= Phase.TRANSPORT:
            return self.place_xy
        return self._release_xy or self.place_xy

    def update(self, state: ControllerState, action, dt: float):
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
        self.phase_elapsed_s += dt
        if not state.valid:
            return self._finish(state, 'invalid_observation')
        if not state.ik_valid:
            return self._finish(state, 'ik_failure')
        if self.elapsed_s > cfg.time_limit_s + _EPS:
            return self._finish(state, 'time_limit')
        if self.phase_elapsed_s > cfg.phase_timeout_s + _EPS:
            return self._finish(state, 'phase_timeout:' + self.phase.name)

        phase = self.phase
        active = self.policy_active
        self.z_history = (self.z_history + [state.eef_position_m[2]])[-(STALL_TICKS + 1):]
        if active and self.gripper_rule:
            self._rule_gripper(state)
        elif active:
            if action[3] > OPEN_THRESHOLD:
                self.open_command = True
            elif action[3] < -OPEN_THRESHOLD:
                self.open_command = False
        if phase == Phase.APPROACH and state.grasped:
            return self._finish(state, 'invalid_initial_grasp')
        if phase in (Phase.LIFT, Phase.TRANSPORT) and not state.grasped:
            return self._finish(state, 'grasp_lost')
        if phase in (Phase.LIFT, Phase.TRANSPORT) and state.grasped and state.lifted:
            self._lifted = True

        stable = (phase in (Phase.RETREAT, Phase.HOLD) and self._lifted
                  and state.released and state.gripper_open and not state.grasped
                  and state.supported and state.bottom_inside)
        if stable and self._stable_before:
            self.hold_elapsed_s += dt
        elif not stable:
            self.hold_elapsed_s = 0.0
        self._stable_before = stable

        if phase == Phase.APPROACH and not self.open_command and state.gripper_open:
            # 닫기를 정한 순간의 위치·손목각으로 잡는다. 운반 중 손목은 목표 사각형에 맞춘다.
            self._grasp_xy = state.eef_position_m[:2]
            self._grasp_yaw = state.gripper_yaw_rad
            # self_square면 닫히며 큐브가 jaw에 맞게 돌아가므로 잡기 전 큐브 각도가 아니라 jaw 방향을 기준으로 한다.
            turned = self._grasp_yaw if self.self_square else state.cube_yaw_rad
            self._place_yaw = self._grasp_yaw - math.remainder(turned, math.pi / 2)
            self._enter(Phase.CLOSE)
        elif phase == Phase.CLOSE:
            if self.open_command:
                self._grasp_yaw = self._place_yaw = None
                self._enter(Phase.APPROACH)
            elif state.grasped and not state.gripper_open:
                self._enter(Phase.LIFT)
        elif phase in (Phase.LIFT, Phase.TRANSPORT):
            if self.open_command:
                self._release_xy = state.eef_position_m[:2]
                self._release_yaw = state.gripper_yaw_rad
                self._hold_target = state.eef_position_m
                self._releasing = True
                self._enter(Phase.LOWER_RELEASE)
            elif phase == Phase.LIFT and self._lifted:
                self._enter(Phase.TRANSPORT)
        elif phase == Phase.LOWER_RELEASE:
            if state.gripper_open and state.released and not state.grasped:
                self._enter(Phase.RETREAT)
        elif phase == Phase.RETREAT:
            # Check clearance only. No target is issued by this phase transition.
            cleared = (state.eef_position_m[2] >= cfg.transport_height_m - cfg.z_tolerance_m
                       if self.all_phases else self._at(state, self._release_xy, cfg.transport_height_m))
            if cleared:
                self._enter(Phase.HOLD)

        if self.phase == Phase.HOLD and stable and self.hold_elapsed_s + _EPS >= cfg.hold_time_s:
            return self._finish(state, 'success', success=True)
        if self.elapsed_s + _EPS >= cfg.time_limit_s:
            return self._finish(state, 'time_limit')
        if self.phase == phase and self.phase_elapsed_s + _EPS >= cfg.phase_timeout_s:
            return self._finish(state, 'phase_timeout:' + self.phase.name)

        use_policy = active and self.phase in self.POLICY_PHASES
        applied = action if use_policy else (0.0,) * self.ACTION_SIZE
        if use_policy and self.phase == Phase.CLOSE and not self.all_phases:
            # 닫는 동안 XYZ는 정책이 움직이지 않고 집게만 정한다(열면 다시 접근). 실물은 닫힘 확인이
            # 시뮬보다 오래 걸려(runner의 정착 확인) 그사이 정책 XYZ가 학습 분포 밖으로 흘러갔다(가상 ROS 7 cm).
            # 자리는 단계 제어기 CLOSE와 같이 닫기로 정한 XY와 잡는 높이로 누른다. 측정 위치를 목표로 하면
            # 처짐만큼 떠서 큐브 윗부분을 잡아 빠졌다(스크립트 성공 74 → 94/100, seed 7000~7099).
            applied = (0.0, 0.0, 0.0, *applied[3:4], *(0.0 for _ in applied[4:]))
            target = (*self._grasp_xy, cfg.grasp_height_m)
        elif use_policy:
            x, y, z = (state.eef_position_m[i] + applied[i] * self.scale for i in range(3))
            target = (x, y, min(self.max_height, max(self.min_height, z)))
        elif self.phase == Phase.LOWER_RELEASE:
            target = self._hold_target                 # 여는 동안 제자리
        else:
            xy = self._release_xy
            if self.phase == Phase.HOLD and cfg.hold_clear_back_m > 0.0:
                norm = math.hypot(*xy)
                xy = (xy[0] - cfg.hold_clear_back_m * xy[0] / norm, xy[1] - cfg.hold_clear_back_m * xy[1] / norm)
            target = (*xy, cfg.transport_height_m)
        if self.yaw_policy and use_policy and (self.all_phases or self.phase != Phase.CLOSE):
            yaw = state.gripper_yaw_rad + applied[4] * self.yaw_scale
        elif self.yaw_policy and self.phase != Phase.CLOSE:
            yaw = self._release_yaw                    # 놓은 뒤에는 놓은 순간의 손목각 유지
        elif self.phase == Phase.APPROACH:
            yaw = self._approach_target_yaw(state)
        elif self.phase == Phase.CLOSE:
            yaw = self._grasp_yaw
        else:
            yaw = self._place_yaw if self._place_yaw is not None else state.gripper_yaw_rad
        period = math.pi / 2
        if self.yaw_policy:
            period = 2 * math.pi       # 정책이 정한 방향 그대로. 같은 모양의 다른 방향으로 바꾸지 않는다
        elif cfg.grasp_axis_yaw_rad is not None and self.phase <= Phase.CLOSE:
            period = 2 * math.pi if cfg.grasp_axis_fixed_side else math.pi
        opened = (self.open_command if self.all_phases else
                  self.phase in (Phase.APPROACH, Phase.LOWER_RELEASE, Phase.RETREAT, Phase.HOLD))
        self.previous_action = applied
        self.previous_action_xy = applied[:2]
        self._last_command = ControlCommand(
            tuple(target), yaw, opened, self.phase, grasp_yaw_period_rad=period,
            applied_action_xy=applied, policy_used=use_policy)
        return self._last_command, self.phase


def make_controller(config):
    """관측 계약에 맞는 제어기. 단계 없는 계약이면 FreeController."""
    from robot.free_control import FREE_VERSION, FreeController
    if (config.get('real') or {}).get('free_refactor_74ee8a3'):
        from robot.free_refactor import FreeController
    free = config.get('observation', {}).get('version') == FREE_VERSION
    return (FreeController if free else FullController)(config)


def closing_target(anchor, measured, target, lead):
    """닫는 동안의 목표: 직전 목표에 정책 한 걸음을 더한 값과 새 기준점. 시뮬과 실물 실행기가 같이 쓴다.

    모든 단계를 정책이 움직이면 목표가 매 주기 '측정 위치 + 한 걸음'이라, 행동이 0이어도 처짐 보정이 더해질 때마다
    손이 떠밀린다(빈 집게 시뮬 11~13 cm, 12/18 실물도 닫는 중 x 1 cm 이동). 기준을 닫기 시작한 위치에 두면
    행동 0은 제자리다. 정책 행동은 그대로 더하고 측정 위치보다 lead 이상 앞서지 않게 한다.
    """
    base = measured if anchor is None else anchor
    ahead = [b + t - m - m for b, t, m in zip(base, target, measured)]
    size = math.sqrt(sum(v * v for v in ahead))
    if size > lead:
        ahead = [v * lead / size for v in ahead]
    return tuple(float(m + v) for m, v in zip(measured, ahead))


FULL_OBSERVATION_VERSION = 'g15_full_xyzg_v2'
FULL_OBSERVATION_SIZE = 26
XYZ_OBSERVATION_VERSION = 'g15_xyz_rulegrip_v1'   # 행동 3개(집게 규칙): 직전 행동이 3개라 25
XYZ_OBSERVATION_SIZE = 25
YAW_OBSERVATION_VERSION = 'g15_xyz_grip_yaw_v1'   # 행동 5개: 직전 행동 5 + 손목 오차 두 단위(π, 0.2 rad)
YAW_OBSERVATION_SIZE = 28
ALL_PHASES_VERSION = 'g15_xyz_grip_yaw_all_v2'
ALL_PHASES_SIZE = 31
OBSERVATION_SIZES = {'g15_free_v2': 34, ALL_PHASES_VERSION: ALL_PHASES_SIZE, FULL_OBSERVATION_VERSION: FULL_OBSERVATION_SIZE, XYZ_OBSERVATION_VERSION: XYZ_OBSERVATION_SIZE,
                     YAW_OBSERVATION_VERSION: YAW_OBSERVATION_SIZE}
ACTION_OBSERVATION = {XYZ_ACTION_SIZE: XYZ_OBSERVATION_VERSION, FULL_ACTION_SIZE: FULL_OBSERVATION_VERSION,
                      YAW_ACTION_SIZE: YAW_OBSERVATION_VERSION}
# 높이 변화 관측의 시간 창(틱). 실물 팔은 처짐·지연으로 명령 높이까지 못 내려가고 멈춘다(#70, 12/16 z 허용 8 mm).
STALL_TICKS = 5


def build_full_observation(controller: FullController, state: ControllerState, config) -> list:
    """시뮬과 실물이 같이 쓰는 관측 25개 (모두 대략 [-1, 1]).

    0~2   단계: 접근, 닫는 중, 잡고 있음(들기·운반)
    3~8   잡을 점(큐브 XY, 잡는 높이) − 잡는 중심: 15 cm 단위 3개, 1 cm 단위 3개
    9~14  놓을 점(목표 XY + 보정, 놓는 높이) − 잡는 중심: 같은 두 단위
    15    잡는 중심 높이 − 잡는 높이 (5 cm 단위)
    16~19 집게 열림(측정), 열기 명령(±1), 잡힘, 들림 이력
    20    접근 중 손목 정렬 오차 (45도 단위, 그 밖에는 0)
    21~24 직전 행동 (집게 규칙이면 21~23)
    행동 5개(28칸)이면 20~21이 접근·들기·운반의 손목 오차(π, 0.2 rad 단위), 22~26이 직전 행동이다.
    마지막 최근 5틱(0.25 s) 높이 변화 (1 cm 단위): 내려가라는데 멈췄으면 더 못 내려가는 것
    """
    if getattr(controller, 'free', False):
        if (config.get('real') or {}).get('free_refactor_74ee8a3'):
            from robot.free_refactor import build_free_observation
        else:
            from robot.free_control import build_free_observation
        return build_free_observation(controller, state, config)
    obs_cfg, control = config['observation'], config['control']
    if obs_cfg.get('version') not in OBSERVATION_SIZES or obs_cfg.get('size') != OBSERVATION_SIZES[obs_cfg['version']]:
        raise ValueError('unsupported full observation contract')
    expected = ALL_PHASES_VERSION if controller.all_phases else ACTION_OBSERVATION[controller.ACTION_SIZE]
    if expected != obs_cfg['version']:
        raise ValueError('observation size does not match action size')
    coarse, fine = float(obs_cfg['error_scale_m']), float(obs_cfg.get('fine_scale_m', 0.01))
    clip = lambda v: max(-1.0, min(1.0, v))
    phase = controller.phase
    out = [float(phase == Phase.APPROACH), float(phase == Phase.CLOSE),
           float(phase in (Phase.LIFT, Phase.TRANSPORT))]
    eef = state.eef_position_m
    grasp = (state.cube_position_m[0], state.cube_position_m[1], control['grasp_height_m'])
    place = (*controller.place_xy, control['place_height_m'])
    for point in (grasp, place):
        delta = [point[i] - eef[i] for i in range(3)]
        out += [clip(d / coarse) for d in delta] + [clip(d / fine) for d in delta]
    out.append(clip((eef[2] - control['grasp_height_m']) / 0.05))
    out += [float(state.gripper_open), 1.0 if controller.open_command else -1.0,
            float(state.grasped), float(controller._lifted)]
    yaw = 0.0
    if controller.yaw_policy:
        error = controller.yaw_error(state)
        out.append(clip(error / math.pi))
        yaw = clip(error / 0.2)
    elif phase == Phase.APPROACH:
        period = math.pi / 2
        if controller.config.grasp_axis_yaw_rad is not None:
            period = 2 * math.pi if controller.config.grasp_axis_fixed_side else math.pi
        target = controller._approach_target_yaw(state)
        yaw = clip(math.remainder(target - state.gripper_yaw_rad, period) / (math.pi / 4))
    out.append(yaw)
    out += [clip(v) for v in controller.previous_action]
    history = controller.z_history or [eef[2]]
    out.append(clip((eef[2] - history[0]) / 0.01))
    if controller.all_phases:
        out.extend(float(phase == p) for p in (Phase.LOWER_RELEASE, Phase.RETREAT, Phase.HOLD))
    return out
