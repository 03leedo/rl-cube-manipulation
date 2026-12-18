"""공통 8단계 제어기 및 수동 점검·정책 실행 CLI.

담당: 곽동헌. 참고: 내부 3~6주차 통신·FK·IK·관절 제어.
좌표는 base_link의 실제 잡는 중심(m), yaw는 그리퍼 잡는 방향(rad)이다.
grasp_yaw_rad는 손목 관절각이 아니다. 어댑터에서 검증한 IK 변환을 사용한다.
상세 입력 계약과 환경 연결 예제: docs/practice.md 9.4절.
"""

import argparse
from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Mapping, Optional, Sequence


class Phase(IntEnum):
    """정책 one-hot 순서. 종료 상태를 여기에 추가하지 않는다."""

    APPROACH = 0
    ALIGN_DESCEND = 1
    CLOSE = 2
    LIFT = 3
    TRANSPORT = 4
    LOWER_RELEASE = 5
    RETREAT = 6
    HOLD = 7


PHASE_NAMES = tuple(phase.name for phase in Phase)
_EPS = 1e-9
# 정책(SAC)이 XY를 정할 수 있는 단계 (#56). 접근·운반은 항상 정책이고, 하강 정렬(잡기)과
# 내려놓기(LOWER_RELEASE, 집게를 열기 전까지)는 선택이다. 닫기·들기·후퇴·유지는 규칙 구간이다.
_POLICY_CAPABLE = (Phase.APPROACH, Phase.ALIGN_DESCEND, Phase.TRANSPORT, Phase.LOWER_RELEASE)


def _policy_phases(value):
    if isinstance(value, (str, bytes)):
        raise ValueError('policy_phases must be a list of phase names')
    try:
        phases = {Phase[v] if isinstance(v, str) else Phase(v) for v in value}
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f'policy_phases must contain phase names: {value!r}') from exc
    if not phases <= set(_POLICY_CAPABLE) or not {Phase.APPROACH, Phase.TRANSPORT} <= phases:
        raise ValueError('policy_phases must include APPROACH and TRANSPORT and may add ALIGN_DESCEND, LOWER_RELEASE only')
    return tuple(sorted(phases))


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a finite number')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite number (not null)') from exc
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _vector(value, size, name):
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f'{name} must contain {size} numbers') from exc
    if len(values) != size:
        raise ValueError(f'{name} must contain {size} numbers')
    return tuple(_number(x, name) for x in values)


@dataclass(frozen=True)
class ControllerConfig:
    """실측 값은 필수. 기본값은 시간·목표의 개발 기준에만 사용한다."""

    action_scale_xy_m: float
    approach_height_m: float
    grasp_height_m: float
    transport_height_m: float
    place_height_m: float
    xy_tolerance_m: float
    z_tolerance_m: float
    goal_center_xy_m: tuple = (0.390, 0.000)
    # 내려놓는 지점 = 목표 중심 + 이 값. 큐브가 기울어진 채 내려가 바닥에서 평평해지며
    # 밀리는 거리를 보정한다 (시뮬 측정값, 실물은 점검 후 확정. 기본 0 = 보정 없음).
    place_offset_xy_m: tuple = (0.0, 0.0)
    yaw_tolerance_rad: float = 0.10
    # 운반(TRANSPORT) 단계 행동의 1차 저역통과 계수 a. 적용 행동 = a*직전 + (1-a)*정책.
    # 큐브를 잡은 채 가속·급제동이 반복되는 떨림을 줄인다 (#37). 0이면 필터 없음.
    transport_action_smoothing: float = 0.0
    # 잡을 때 jaw 닫힘축이 향할 base 기준 yaw(rad). None이면 정사각형 큐브의 90도 대칭 방향 중
    # 현재 손목과 가장 가까운 쪽(기존 동작). pi/2면 닫힘축을 base Y(탑뷰 화면 가로)에 가깝게 잡아
    # 그리퍼가 큐브를 덜 가린다 (#41). 한 번 고른 방향은 회차 동안 유지해 90도씩 뒤집히지 않게 한다.
    grasp_axis_yaw_rad: Optional[float] = None
    # True면 닫힘축의 부호까지 고정한다: 닫힘축 +방향(고정 jaw → 움직이는 jaw로 측정한 축)이 항상
    # grasp_axis_yaw_rad 쪽을 향한다. 고정 jaw가 매 회차 같은 쪽에 와서 잡힌 큐브의 치우침이
    # 일정해지므로 놓는 위치 보정(place_offset_xy_m)을 한 번에 맞출 수 있다. grasp_axis_yaw_rad 필요.
    grasp_axis_fixed_side: bool = False
    # 하강 중에만 잡는 중심 목표를 닫힘축 반대(고정 jaw에서 멀어지는 쪽)로 이만큼 비켜 둔다(m).
    # 기울여 내려가면(#48) 고정 jaw 끝이 큐브 윗모서리에 먼저 닿아 큐브를 밀고 다녔다.
    # 잡는 높이에 닿으면 원래 위치로 돌아온 뒤 닫는다. 0이면 기존 동작.
    descend_side_offset_m: float = 0.0
    hold_clear_back_m: float = 0.0
    # 0보다 크면 물러나기(RETREAT)를 운반 높이 도달 대신, 놓은 XY 위에서 RETREAT 시작 높이보다 이만큼
    # 올라왔을 때도 끝난 것으로 본다(m). 12/18 실물: x 0.40에서 팔이 처져 명령 6 cm에 손목이 2.8~3.6 cm에
    # 머물러 놓은 뒤 10 s 시간 초과. 실물 전용(real.controller_tolerance_overrides), 시뮬 기본 0.
    retreat_min_rise_m: float = 0.0
    # 정책이 XY를 정하는 단계 (#56). 기본은 접근·운반. ALIGN_DESCEND를 넣으면 하강 중 XY도 정책이
    # 정하고(높이·손목 방향·전환 판정은 그대로 규칙), descend_side_offset_m은 정책 목표점에 들어간다.
    policy_phases: tuple = (Phase.APPROACH, Phase.TRANSPORT)
    # 0보다 크면 하강 중 정책 행동을 잔차(residual)로 쓴다: XY = 규칙 목표점(goal_xy) + 행동 × 이 값(m).
    # 0이면 접근·운반과 같이 현재 위치 + 행동 × action_scale_xy_m. ALIGN_DESCEND가 정책 단계일 때만 쓴다.
    descend_residual_scale_m: float = 0.0
    # 내려놓기를 정책이 맡을 때의 잔차 크기(m): XY = place_xy + 행동 × 이 값. 높이, 집게를 여는
    # 조건(놓는 높이 도달)과 이후 후퇴·유지는 규칙 그대로다. LOWER_RELEASE가 정책 단계일 때만 쓴다.
    place_residual_scale_m: float = 0.0
    phase_timeout_s: float = 10.0
    time_limit_s: float = 30.0
    hold_time_s: float = 2.0

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            if name == 'grasp_axis_yaw_rad' and getattr(self, name) is None:
                continue
            if name == 'grasp_axis_fixed_side':
                if not isinstance(self.grasp_axis_fixed_side, bool):
                    raise ValueError('grasp_axis_fixed_side must be true or false')
                continue
            if name == 'policy_phases':
                object.__setattr__(self, name, _policy_phases(self.policy_phases))
                continue
            if name in ('goal_center_xy_m', 'place_offset_xy_m'):
                object.__setattr__(self, name, _vector(getattr(self, name), 2, name))
            else:
                object.__setattr__(self, name, _number(getattr(self, name), name))
        for name in ('action_scale_xy_m', 'xy_tolerance_m', 'z_tolerance_m',
                     'yaw_tolerance_rad', 'phase_timeout_s', 'time_limit_s', 'hold_time_s'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if not 0.0 <= self.descend_side_offset_m < 0.02:
            raise ValueError('descend_side_offset_m must be in [0, 0.02)')
        if not 0.0 <= self.descend_residual_scale_m < 0.01:
            raise ValueError('descend_residual_scale_m must be in [0, 0.01)')
        if self.descend_residual_scale_m > 0.0 and Phase.ALIGN_DESCEND not in self.policy_phases:
            raise ValueError('descend_residual_scale_m needs ALIGN_DESCEND in policy_phases')
        if not 0.0 <= self.place_residual_scale_m < 0.01:
            raise ValueError('place_residual_scale_m must be in [0, 0.01)')
        if (self.place_residual_scale_m > 0.0) != (Phase.LOWER_RELEASE in self.policy_phases):
            raise ValueError('LOWER_RELEASE policy needs place_residual_scale_m > 0 and vice versa')
        if not 0.0 <= self.retreat_min_rise_m < 0.05:
            raise ValueError('retreat_min_rise_m must be in [0, 0.05)')
        if not 0.0 <= self.hold_clear_back_m < 0.15:
            raise ValueError('hold_clear_back_m must be in [0, 0.15)')
        if not 0.0 <= self.transport_action_smoothing < 1.0:
            raise ValueError('transport_action_smoothing must be in [0, 1)')
        if self.yaw_tolerance_rad >= math.pi / 4:
            raise ValueError('yaw_tolerance_rad must be smaller than pi/4')
        if self.approach_height_m <= self.grasp_height_m + self.z_tolerance_m:
            raise ValueError('approach height must be above grasp height')
        if self.transport_height_m < self.approach_height_m:
            raise ValueError('transport height must be at least approach height')
        if self.transport_height_m <= self.place_height_m + self.z_tolerance_m:
            raise ValueError('transport height must be above place height')
        if self.grasp_axis_fixed_side and self.grasp_axis_yaw_rad is None:
            raise ValueError('grasp_axis_fixed_side needs grasp_axis_yaw_rad')
        if self.hold_time_s > min(self.time_limit_s, self.phase_timeout_s):
            raise ValueError('hold time must fit within both timeout limits')

    @classmethod
    def from_mapping(cls, config: Mapping):
        """YAML를 읽은 전체 dict를 받는다. YAML/ROS/MuJoCo import는 하지 않는다."""
        control, task = config['control'], config['task']
        required = ('action_scale_xy_m', 'approach_height_m', 'grasp_height_m',
                    'transport_height_m', 'place_height_m', 'xy_tolerance_m', 'z_tolerance_m')
        values = {key: control[key] for key in required}
        for key in ('yaw_tolerance_rad', 'phase_timeout_s', 'place_offset_xy_m', 'transport_action_smoothing',
                    'grasp_axis_yaw_rad', 'grasp_axis_fixed_side', 'descend_side_offset_m',
                    'hold_clear_back_m', 'policy_phases', 'descend_residual_scale_m',
                    'place_residual_scale_m', 'retreat_min_rise_m'):
            if key in control:
                values[key] = control[key]
        for key in ('goal_center_xy_m', 'time_limit_s', 'hold_time_s'):
            if key in task:
                values[key] = task[key]
        configured_order = config.get('observation', {}).get('stage_order', PHASE_NAMES)
        if tuple(configured_order) != PHASE_NAMES:
            raise ValueError('observation.stage_order does not match Phase order')
        if control.get('action_size', 2) != 2:
            raise ValueError('PhaseController requires two XY actions')
        return cls(**values)


@dataclass(frozen=True)
class ControllerState:
    """어댑터가 관측으로 만든 상태. 명령을 보냈다는 이유로 True로 만들지 않는다.

    lifted: 현재 잡힌 큐브 밑면이 실제 작업면에서 분리되었는지.
    bottom_inside: 회전된 밑면 네 꼭짓점 전체가 목표 영역 안에 있는지.
    supported/released: 작업면 안착/그리퍼와 완전히 분리되었는지.
    valid/ik_valid: 최신 유효 관측/직전 목표 IK의 성공 여부.
    """

    eef_position_m: tuple
    cube_position_m: tuple
    cube_yaw_rad: float
    gripper_yaw_rad: float
    gripper_open: bool
    grasped: bool = False
    lifted: bool = False
    released: bool = False
    supported: bool = False
    bottom_inside: bool = False
    valid: bool = True
    ik_valid: bool = True

    def __post_init__(self):
        for name in ('eef_position_m', 'cube_position_m'):
            object.__setattr__(self, name, _vector(getattr(self, name), 3, name))
        for name in ('cube_yaw_rad', 'gripper_yaw_rad'):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        for name in ('gripper_open', 'grasped', 'lifted', 'released', 'supported',
                     'bottom_inside', 'valid', 'ik_valid'):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'{name} must be bool (convert numpy.bool_ explicitly)')


@dataclass(frozen=True)
class ControlCommand:
    target_position_m: tuple
    grasp_yaw_rad: float
    gripper_open: bool
    phase: Phase
    # grasp_yaw_rad와 같은 잡기로 볼 수 있는 회전 주기. 정사각형 큐브는 pi/2(기존).
    # 잡기 전에 선호 닫힘축(grasp_axis_yaw_rad)을 쓰면 pi로 좁혀, IK가 90도 돌린 다른 대칭 해를
    # 고르지 않게 한다 (#41). 시뮬 env와 실물 IK가 모두 이 값을 따른다.
    grasp_yaw_period_rad: float = math.pi / 2
    applied_action_xy: tuple = (0.0, 0.0)
    policy_used: bool = False
    enabled: bool = True
    done: bool = False
    success: bool = False
    reason: str = ''


class PhaseController:
    """reset() 후 update(state, action_xy, dt) -> (ControlCommand, Phase).

    dt는 직전 상태에서 현재 상태까지 실제 진행한 물리/monotonic 시간이다.
    첫 명령은 dt=0으로 얻는다. 입력 행동은 update 전 단계의 관측에서 나온다.
    단계가 바뀌는 호출에서는 그 행동을 버리고 새 단계의 진입 명령을 만든다.
    """

    def __init__(self, config):
        self.config = (config if isinstance(config, ControllerConfig)
                       else ControllerConfig.from_mapping(config))
        self.reset()

    def reset(self):
        self.phase = Phase.APPROACH
        self.elapsed_s = 0.0
        self.phase_elapsed_s = 0.0
        self.hold_elapsed_s = 0.0
        self.previous_action_xy = (0.0, 0.0)
        self.done = False
        self.success = False
        self.reason = ''
        self._lifted = False
        self._stable_before = False
        self._releasing = False
        self._grasp_xy = None
        self._grasp_yaw = None
        self._place_yaw = None
        self._approach_yaw = None
        self._place_target = None
        self._retreat_z = None
        self._last_command = None

    @property
    def stage(self):
        return self.phase

    def pause_hold(self):
        """Keep observed time but never credit the gap before the next good sample."""
        self._stable_before = False

    def interrupt_hold(self):
        """Reset continuous-hold evidence even between policy ticks."""
        self.pause_hold()
        self.hold_elapsed_s = 0.0

    @property
    def policy_active(self):
        # 놓기 정책은 집게를 열기 시작하면 끝난다. 여는 동안 XY는 마지막 목표에 고정한다.
        return (not self.done and self.phase in self.config.policy_phases
                and not (self.phase == Phase.LOWER_RELEASE and self._releasing))

    def goal_xy(self, state: ControllerState):
        """현재 단계의 관측/보상용 목표. 전이 전후의 목표를 섞어 보상하지 않는다."""
        if self.phase == Phase.ALIGN_DESCEND and Phase.ALIGN_DESCEND in self.config.policy_phases:
            # 정책이 하강을 맡으면 비켜 내려가기도 정책이 따라갈 목표점에 넣는다 (#56).
            return self._descend_xy(state, state.cube_position_m[:2])
        if self.phase <= Phase.ALIGN_DESCEND:
            return state.cube_position_m[:2]
        if self.phase <= Phase.LIFT:
            return self._grasp_xy
        return self.place_xy

    @property
    def place_xy(self):
        """큐브를 내려놓을 때 잡는 중심이 갈 XY (목표 중심 + place_offset)."""
        goal, offset = self.config.goal_center_xy_m, self.config.place_offset_xy_m
        return (goal[0] + offset[0], goal[1] + offset[1])

    def _descend_xy(self, state, xy):
        """하강 중 잡는 높이 위에서만 닫힘축 반대(고정 jaw에서 멀어지는 쪽)로 비킨 XY (#48)."""
        cfg = self.config
        if cfg.descend_side_offset_m > 0.0 and state.eef_position_m[2] > cfg.grasp_height_m + cfg.z_tolerance_m:
            # gripper_yaw_rad = 닫힘축(고정 jaw → 움직이는 jaw) 방향. 반대로 비키면 고정 jaw가 큐브에서 멀어진다.
            d = cfg.descend_side_offset_m
            return (xy[0] - d * math.cos(state.gripper_yaw_rad), xy[1] - d * math.sin(state.gripper_yaw_rad))
        return tuple(xy)

    def _at(self, state, xy, z):
        return (math.dist(state.eef_position_m[:2], xy) <= self.config.xy_tolerance_m
                and abs(state.eef_position_m[2] - z) <= self.config.z_tolerance_m)

    def _approach_target_yaw(self, state):
        """잡기 전 손목 닫힘축 목표. 정사각형 큐브는 90도마다 같은 잡기 방향이다."""
        preferred = self.config.grasp_axis_yaw_rad
        if preferred is None:
            reference = state.gripper_yaw_rad
        elif self._approach_yaw is not None:
            reference = self._approach_yaw
        elif self.config.grasp_axis_fixed_side:
            reference = preferred                       # 부호까지 고정: 고정 jaw가 항상 같은 쪽
        else:
            # 닫힘축은 +/-가 같은 방향이므로 선호 축의 두 방향 중 현재 손목에 가까운 쪽에서 시작한다.
            reference = preferred
            if abs(math.remainder(state.gripper_yaw_rad - preferred, 2 * math.pi)) > math.pi / 2:
                reference = preferred + math.pi
        target = reference + math.remainder(state.cube_yaw_rad - reference, math.pi / 2)
        if preferred is not None:
            self._approach_yaw = target
        return target

    def _aligned(self, state):
        if self.config.grasp_axis_yaw_rad is None:
            # A square cube has equivalent grasp directions every pi/2.
            error = math.remainder(state.cube_yaw_rad - state.gripper_yaw_rad, math.pi / 2)
        else:
            # 닫힘축은 180도 돌려도 같은 선이다(고정·움직이는 jaw 위치만 바뀜). 명령 주기와 같게 pi로 본다.
            error = math.remainder(self._approach_target_yaw(state) - state.gripper_yaw_rad,
                                   2 * math.pi if self.config.grasp_axis_fixed_side else math.pi)
        return abs(error) <= self.config.yaw_tolerance_rad

    def _enter(self, phase):
        self.phase = phase
        self.phase_elapsed_s = 0.0
        self.previous_action_xy = (0.0, 0.0)

    def _finish(self, state, reason, success=False):
        self.done, self.success, self.reason = True, success, reason
        self.previous_action_xy = (0.0, 0.0)
        self._last_command = ControlCommand(
            state.eef_position_m, state.gripper_yaw_rad, state.gripper_open,
            self.phase, enabled=False, done=True, success=success, reason=reason)
        return self._last_command, self.phase

    def update(self, state: ControllerState, action_xy: Sequence[float], dt: float, *,
               hold_observed: bool = True):
        if self.done:
            return self._last_command, self.phase
        if not isinstance(state, ControllerState):
            raise TypeError('state must be ControllerState')
        dt = _number(dt, 'dt')
        if dt < 0:
            raise ValueError('dt must be nonnegative')
        action = _vector(action_xy, 2, 'action_xy')
        action = tuple(max(-1.0, min(1.0, value)) for value in action)
        self.elapsed_s += dt
        self.phase_elapsed_s += dt
        if not state.valid:
            return self._finish(state, 'invalid_observation')
        if not state.ik_valid:
            return self._finish(state, 'ik_failure')
        if self.elapsed_s > self.config.time_limit_s + _EPS:
            return self._finish(state, 'time_limit')
        if self.phase_elapsed_s > self.config.phase_timeout_s + _EPS:
            return self._finish(state, 'phase_timeout:' + self.phase.name)

        cfg, phase = self.config, self.phase
        cube_xy = state.cube_position_m[:2]
        if phase == Phase.APPROACH and state.grasped:
            return self._finish(state, 'invalid_initial_grasp')
        if phase in (Phase.LIFT, Phase.TRANSPORT) and not state.grasped:
            return self._finish(state, 'grasp_lost')
        if phase == Phase.LOWER_RELEASE and not self._releasing and not state.grasped:
            return self._finish(state, 'grasp_lost')
        if phase in (Phase.LIFT, Phase.TRANSPORT) and state.grasped and state.lifted:
            self._lifted = True

        stable = (phase in (Phase.RETREAT, Phase.HOLD) and self._lifted
                  and state.released and state.gripper_open and not state.grasped
                  and state.supported and state.bottom_inside)
        if not stable:
            self.interrupt_hold()
        elif not hold_observed:
            # RETREAT must keep moving during occlusion, without counting cached XY.
            self.pause_hold()
        else:
            # Never credit the interval before the first qualifying observation.
            if self._stable_before:
                self.hold_elapsed_s += dt
            self._stable_before = True

        if phase == Phase.APPROACH:
            if self._at(state, cube_xy, cfg.approach_height_m) and self._aligned(state) and state.gripper_open:
                self._enter(Phase.ALIGN_DESCEND)
        elif phase == Phase.ALIGN_DESCEND:
            if self._at(state, cube_xy, cfg.grasp_height_m) and self._aligned(state) and state.gripper_open:
                self._grasp_xy = cube_xy
                self._grasp_yaw = state.gripper_yaw_rad
                # 잡은 뒤 큐브는 그리퍼와 같이 돈다. 운반 중 손목을 돌려 큐브 변을 목표
                # 사각형 축(yaw 0)에 맞추면 밑면 위치 여유가 ±7.3 mm(45도)에서 ±12.5 mm로 커진다.
                self._place_yaw = self._grasp_yaw - math.remainder(state.cube_yaw_rad, math.pi / 2)
                self._enter(Phase.CLOSE)
        elif phase == Phase.CLOSE:
            if state.grasped and not state.gripper_open:
                self._enter(Phase.LIFT)
        elif phase == Phase.LIFT:
            if self._lifted and self._at(state, self._grasp_xy, cfg.transport_height_m):
                self._enter(Phase.TRANSPORT)
        elif phase == Phase.TRANSPORT:
            turned = abs(math.remainder(state.gripper_yaw_rad - self._place_yaw, math.pi / 2)) <= cfg.yaw_tolerance_rad
            if self._at(state, self.place_xy, cfg.transport_height_m) and turned:
                self._enter(Phase.LOWER_RELEASE)
        elif phase == Phase.LOWER_RELEASE:
            place = self.place_xy if self._place_target is None else self._place_target
            if not self._releasing and self._at(state, place, cfg.place_height_m):
                self._releasing = True
            elif self._releasing and state.gripper_open and state.released and not state.grasped:
                self._retreat_z = state.eef_position_m[2]     # 놓은 높이에서부터 올라온 만큼을 잰다
                self._enter(Phase.RETREAT)
        elif phase == Phase.RETREAT:
            z = state.eef_position_m[2]
            self._retreat_z = z if self._retreat_z is None else min(self._retreat_z, z)
            risen = (cfg.retreat_min_rise_m > 0.0
                     and math.dist(state.eef_position_m[:2], self.place_xy) <= cfg.xy_tolerance_m
                     and z - self._retreat_z >= cfg.retreat_min_rise_m)
            if self._at(state, self.place_xy, cfg.transport_height_m) or risen:
                self._enter(Phase.HOLD)

        if self.phase == Phase.HOLD and stable and hold_observed and self.hold_elapsed_s + _EPS >= cfg.hold_time_s:
            return self._finish(state, 'success', success=True)
        if self.elapsed_s + _EPS >= cfg.time_limit_s:
            return self._finish(state, 'time_limit')
        if self.phase == phase and self.phase_elapsed_s + _EPS >= cfg.phase_timeout_s:
            return self._finish(state, 'phase_timeout:' + self.phase.name)

        use_policy = self.policy_active and self.phase == phase
        applied = action if use_policy else (0.0, 0.0)
        smoothing = cfg.transport_action_smoothing
        if use_policy and self.phase == Phase.TRANSPORT and smoothing > 0.0:
            # 운반 시작 틱의 직전 행동은 0이므로 출발도 완만해진다.
            applied = tuple(smoothing * p + (1.0 - smoothing) * a
                            for p, a in zip(self.previous_action_xy, applied))
        xy = self.goal_xy(state)
        if self.phase == Phase.HOLD and cfg.hold_clear_back_m > 0.0:
            # 놓은 뒤 그리퍼가 큐브 바로 위에 있으면 탑뷰에서 큐브를 가린다. 베이스 쪽으로 물러나 보이게 한다 (#50).
            norm = math.hypot(xy[0], xy[1])
            if norm > _EPS:
                xy = (xy[0] - cfg.hold_clear_back_m * xy[0] / norm, xy[1] - cfg.hold_clear_back_m * xy[1] / norm)
        if self.phase == Phase.ALIGN_DESCEND and not self.policy_active:
            xy = self._descend_xy(state, xy)        # 정책 하강이면 goal_xy에 이미 들어 있다
        if self.phase == Phase.LOWER_RELEASE and Phase.LOWER_RELEASE in cfg.policy_phases:
            if use_policy:
                xy = tuple(xy[i] + applied[i] * cfg.place_residual_scale_m for i in range(2))
                self._place_target = xy
            elif self._place_target is not None:
                xy = self._place_target             # 여는 동안 마지막 정책 목표 유지
        elif self.policy_active and self.phase == Phase.ALIGN_DESCEND and cfg.descend_residual_scale_m > 0.0:
            xy = tuple(xy[i] + applied[i] * cfg.descend_residual_scale_m for i in range(2))
        elif self.policy_active:
            xy = tuple(state.eef_position_m[i] + applied[i] * cfg.action_scale_xy_m for i in range(2))
        height = {
            Phase.APPROACH: cfg.approach_height_m,
            Phase.ALIGN_DESCEND: cfg.grasp_height_m,
            Phase.CLOSE: cfg.grasp_height_m,
            Phase.LIFT: cfg.transport_height_m,
            Phase.TRANSPORT: cfg.transport_height_m,
            Phase.LOWER_RELEASE: cfg.place_height_m,
            Phase.RETREAT: cfg.transport_height_m,
            Phase.HOLD: cfg.transport_height_m,
        }[self.phase]
        yaw = self._place_yaw if self.phase >= Phase.LIFT else self._grasp_yaw
        if yaw is None:
            yaw = self._approach_target_yaw(state)
        period = math.pi / 2
        if cfg.grasp_axis_yaw_rad is not None and self.phase <= Phase.CLOSE:
            period = 2 * math.pi if cfg.grasp_axis_fixed_side else math.pi
        open_gripper = (self.phase in (Phase.APPROACH, Phase.ALIGN_DESCEND, Phase.RETREAT, Phase.HOLD)
                        or (self.phase == Phase.LOWER_RELEASE and self._releasing))
        self.previous_action_xy = applied
        self._last_command = ControlCommand(
            (*xy, height), yaw, open_gripper, self.phase, grasp_yaw_period_rad=period,
            applied_action_xy=applied, policy_used=use_policy)
        return self._last_command, self.phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['manual', 'policy', 'ready'], required=True)
    parser.add_argument('--open-empty-gripper', action=argparse.BooleanOptionalAction,
                        help='준비 이동 전에 파지 각도에서도 집게를 엽니다 (기본 켜짐). 시작 전에 빈 상태를 확인하세요. '
                             '--no-open-empty-gripper는 이미 열린 집게만 허용')
    parser.add_argument('--prepare-first', action='store_true',
                        help='정책 시작 요청 시 준비 자세로 먼저 이동하고 실측 도착 후 정책 실행')
    parser.add_argument('--from-current', action='store_true',
                        help='정책 기본값: 준비 자세를 거치지 않고 현재 손목 위치에서 집게 기울기(고정 pitch)와 '
                             '접근 높이만 맞춘 뒤 정책 실행')
    parser.add_argument('--start-here', action='store_true',
                        help='맞추는 이동 없이 현재 자세에서 바로 정책 실행. 집게 기울기·손목 높이가 정책 자세와 '
                             '다르거나 첫 목표를 IK로 못 풀면 거부')
    parser.add_argument('--configured-ready', action='store_true',
                        help='설정된 준비 자세 기준(이전 기본값): --prepare-first면 그 자세로 이동, '
                             '아니면 그 자세에 있어야 시작')
    parser.add_argument('--hover', action='store_true',
                        help='보정용: 정책 접근 후 큐브 위 접근 높이에서 멈춤 (내려가지 않음)')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--ready-pose', help='robot.ready_pose로 저장한 준비 자세 YAML (ready, policy 전용)')
    parser.add_argument('--model')
    parser.add_argument('--record')
    parser.add_argument('--delta', type=float, nargs=3, default=(0, 0, 0),
                        metavar=('DX', 'DY', 'DZ'), help='수동 목표 상대 이동량(m)')
    parser.add_argument('--roll-delta', type=float, default=0, help='수동 손목 상대각(rad)')
    parser.add_argument('--grip', choices=['hold', 'open', 'close'], default='hold')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--real', action='store_true')
    mode.add_argument('--check-start', action='store_true',
                      help='정책 실행 전 ROS 연결·수신·준비 경로·첫 SAC 목표만 확인하고 종료')
    args = parser.parse_args()
    if args.hover and args.mode != 'policy':
        parser.error('--hover requires --mode policy')
    if args.start_here and (args.mode != 'policy' or args.ready_pose or args.prepare_first
                            or args.from_current or args.configured_ready):
        parser.error('--start-here requires --mode policy without --ready-pose, --prepare-first, '
                     '--from-current or --configured-ready')
    if args.configured_ready and (args.mode != 'policy' or args.from_current):
        parser.error('--configured-ready requires --mode policy without --from-current')
    # 12/18: 정책은 기본으로 현재 자세에서 맞추고 시작한다. 준비 자세를 쓰는 옵션을 주면 예전 방식.
    if (args.mode == 'policy' and not args.from_current and not args.ready_pose
            and not args.prepare_first and not args.start_here and not args.configured_ready):
        args.from_current = True
    if args.from_current:
        if args.mode != 'policy' or args.ready_pose:
            parser.error('--from-current requires --mode policy without --ready-pose')
        # --check-start only computes the same from-current goal; it never moves.
        args.prepare_first = not args.check_start
    if args.check_start and (args.mode != 'policy' or args.prepare_first):
        parser.error('--check-start requires --mode policy without --prepare-first')
    if args.prepare_first and args.mode != 'policy':
        parser.error('--prepare-first requires --mode policy')
    # Preflight plans the same opening as a ready move, but never sends commands.
    plans_ready = args.mode == 'ready' or args.prepare_first or (args.check_start and not args.start_here)
    if args.open_empty_gripper is None:
        args.open_empty_gripper = plans_ready
    elif args.open_empty_gripper and not plans_ready:
        parser.error('--open-empty-gripper requires a ready path')
    if args.ready_pose and args.mode == 'manual':
        parser.error('--ready-pose requires --mode ready or policy')
    if args.mode == 'ready' and (args.model or any(args.delta) or args.roll_delta or args.grip != 'hold'):
        parser.error('ready uses only the configured ready pose')
    if args.mode == 'policy':
        if not args.model:
            parser.error('--mode policy requires --model')
        if any(args.delta) or args.roll_delta or args.grip != 'hold':
            parser.error('--delta, --roll-delta and --grip are manual options')
    try:
        from robot.runner import run
        run(args)
    except (ImportError, ValueError, OSError, KeyError) as exc:
        parser.exit(1, f'제어 실행 준비 실패: {exc}\n')


if __name__ == '__main__':
    main()
