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
# 정책(SAC)이 XY를 정할 수 있는 단계 (#56). 접근·운반은 항상 정책이고, 하강 정렬은 선택이다.
# 그 밖의 단계(닫기·들기·내리기·후퇴·유지)는 정책 관측·행동이 의미 없는 규칙 구간이다.
_POLICY_CAPABLE = (Phase.APPROACH, Phase.ALIGN_DESCEND, Phase.TRANSPORT)


def _policy_phases(value):
    if isinstance(value, (str, bytes)):
        raise ValueError('policy_phases must be a list of phase names')
    try:
        phases = {Phase[v] if isinstance(v, str) else Phase(v) for v in value}
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f'policy_phases must contain phase names: {value!r}') from exc
    if not phases <= set(_POLICY_CAPABLE) or not {Phase.APPROACH, Phase.TRANSPORT} <= phases:
        raise ValueError('policy_phases must include APPROACH and TRANSPORT and may add ALIGN_DESCEND only')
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
    # 정책이 XY를 정하는 단계 (#56). 기본은 접근·운반. ALIGN_DESCEND를 넣으면 하강 중 XY도 정책이
    # 정하고(높이·손목 방향·전환 판정은 그대로 규칙), descend_side_offset_m은 정책 목표점에 들어간다.
    policy_phases: tuple = (Phase.APPROACH, Phase.TRANSPORT)
    # 0보다 크면 하강 중 정책 행동을 잔차(residual)로 쓴다: XY = 규칙 목표점(goal_xy) + 행동 × 이 값(m).
    # 0이면 접근·운반과 같이 현재 위치 + 행동 × action_scale_xy_m. ALIGN_DESCEND가 정책 단계일 때만 쓴다.
    descend_residual_scale_m: float = 0.0
    # 0보다 크면 정책 행동이 3개가 된다 (#71). 손목 닫힘축 목표 = 팔 방향에 수직인 수평 방향
    # (손목을 돌리지 않은 방향) + 세 번째 값 × 이 값(rad). 기울여 내려가는 집게는 손목을 돌릴수록
    # 닫힘축이 수평에서 기울어 큐브 면과 평행하지 않으므로, 돌리지 않는 것을 기준(행동 0)으로 둔다.
    # 손목 방향은 접근 단계에서만 정하고 하강부터는 고정한다. 정렬 판정도 이 목표 기준이다.
    # 0이면 기존과 같이 행동 2개, 손목은 큐브 변에 평행한 규칙 방향.
    policy_yaw_scale_rad: float = 0.0
    # 'full'이면 규칙 단계를 없애고 정책이 모든 단계를 정한다 (#73). 행동 6개:
    #   dx, dy (× action_scale_xy_m), dz (× action_scale_z_m) — 측정한 잡는 중심 기준 다음 목표
    #   손목 기울기(관절 합 lift+elbow+wrist_flex): pitch_range_rad 안의 절대값 (-1 → 하한, +1 → 상한)
    #   손목: 잡기 전에는 팔 방향 수직 닫힘축, 잡은 뒤에는 잡을 때 손목각 기준 오프셋 × policy_yaw_scale_rad
    #   그리퍼: > +grip_threshold 열기, < -grip_threshold 닫기, 그 사이 유지
    # 단계는 측정한 사건(닫기 명령, 잡힘, 들림, 열기 명령, 놓임)으로만 바뀐다. 남는 규칙은 안전 한계
    # (높이·작업 공간), 측정 판정(잡힘·놓침·성공), 시간 제한뿐이다.
    policy_mode: str = 'phases'
    action_scale_z_m: float = 0.006
    grip_threshold: float = 0.5
    min_height_m: Optional[float] = None     # None이면 grasp_height_m - 0.012
    max_height_m: Optional[float] = None     # None이면 transport_height_m + 0.03
    pitch_range_rad: tuple = (0.5, 1.1)       # 안전 한계: 실물에서 0.5 아래는 자세가 어렵다 (12/17)
    # 보상 목표점만 바꾼다(제어 아님): 큐브에서 멀면 접근 높이, 가까우면 잡는 높이를 목표로 진행 보상.
    # 끄면 처음부터 잡는 높이로 끌려 내려가 옆으로 다가가며 큐브를 밀었다(10만 Step, 최소 거리 3~6 cm).
    full_goal_above_cube: bool = False
    workspace_x_m: tuple = (0.12, 0.46)
    workspace_y_m: tuple = (-0.22, 0.22)
    gripper_open_rad: Optional[float] = None
    gripper_closed_rad: Optional[float] = None
    phase_timeout_s: float = 10.0
    time_limit_s: float = 30.0
    hold_time_s: float = 2.0

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            if name in ('grasp_axis_yaw_rad', 'min_height_m', 'max_height_m',
                        'gripper_open_rad', 'gripper_closed_rad') and getattr(self, name) is None:
                continue
            if name == 'policy_mode':
                if self.policy_mode not in ('phases', 'full'):
                    raise ValueError("policy_mode must be 'phases' or 'full'")
                continue
            if name == 'full_goal_above_cube':
                if not isinstance(self.full_goal_above_cube, bool):
                    raise ValueError('full_goal_above_cube must be true or false')
                continue
            if name == 'grasp_axis_fixed_side':
                if not isinstance(self.grasp_axis_fixed_side, bool):
                    raise ValueError('grasp_axis_fixed_side must be true or false')
                continue
            if name == 'policy_phases':
                object.__setattr__(self, name, _policy_phases(self.policy_phases))
                continue
            if name in ('goal_center_xy_m', 'place_offset_xy_m', 'workspace_x_m', 'workspace_y_m', 'pitch_range_rad'):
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
        if not 0.0 <= self.policy_yaw_scale_rad <= math.pi / 2:
            raise ValueError('policy_yaw_scale_rad must be in [0, pi/2]')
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
        if self.policy_mode == 'full':
            if self.policy_yaw_scale_rad <= 0.0:
                raise ValueError('policy_mode full needs policy_yaw_scale_rad > 0')
            if not 0.0 < self.action_scale_z_m < 0.02 or not 0.0 < self.grip_threshold < 1.0:
                raise ValueError('action_scale_z_m must be in (0, 0.02) and grip_threshold in (0, 1)')
            if self.min_z >= self.max_z:
                raise ValueError('min_height_m must be below max_height_m')
            if not 0.0 <= self.pitch_range_rad[0] < self.pitch_range_rad[1] <= math.pi / 2:
                raise ValueError('pitch_range_rad must be increasing within [0, pi/2]')

    @property
    def full(self):
        return self.policy_mode == 'full'

    @property
    def min_z(self):
        return self.grasp_height_m - 0.012 if self.min_height_m is None else self.min_height_m

    @property
    def max_z(self):
        return self.transport_height_m + 0.03 if self.max_height_m is None else self.max_height_m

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
                    'policy_yaw_scale_rad', 'policy_mode', 'action_scale_z_m', 'grip_threshold',
                    'min_height_m', 'max_height_m', 'workspace_x_m', 'workspace_y_m', 'pitch_range_rad',
                    'full_goal_above_cube',
                    'gripper_open_rad', 'gripper_closed_rad'):
            if key in control:
                values[key] = control[key]
        for key in ('goal_center_xy_m', 'time_limit_s', 'hold_time_s'):
            if key in task:
                values[key] = task[key]
        configured_order = config.get('observation', {}).get('stage_order', PHASE_NAMES)
        if tuple(configured_order) != PHASE_NAMES:
            raise ValueError('observation.stage_order does not match Phase order')
        expected = 3 if float(control.get('policy_yaw_scale_rad', 0.0) or 0.0) > 0.0 else 2
        if control.get('policy_mode', 'phases') == 'full':
            expected = 6
        if control.get('action_size', 2) != expected:
            raise ValueError(f'PhaseController requires action_size {expected}')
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
    gripper_angle_rad: Optional[float] = None   # full 모드 관측용 측정 그리퍼 각 (#73)
    tool_pitch_rad: Optional[float] = None      # full 모드 관측용 측정 기울기 (관절 합, #73)
    # full 모드 g15_full_v3: 고정 jaw 끝(gripperframe) 위치. 시뮬·실물 모두 관절각(FK)에서 (#73).
    # 탑뷰 카메라는 높이를 못 재므로 비전이 아니라 FK 값이다. 나중에 YOLO tip(xy)으로 바꿀 수 있다.
    tip_position_m: Optional[tuple] = None

    def __post_init__(self):
        if self.tip_position_m is not None:
            object.__setattr__(self, 'tip_position_m', _vector(self.tip_position_m, 3, 'tip_position_m'))
        for name in ('gripper_angle_rad', 'tool_pitch_rad'):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _number(getattr(self, name), name))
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
    pitch_rad: Optional[float] = None   # full 모드: 정책이 고른 손목 기울기. None이면 실행기 고정값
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
        self.previous_action_xy = (0.0,) * (6 if self.config.full else 2)
        self.yaw_offset_rad = 0.0          # 정책이 고른 손목 목표 오프셋 (#71)
        self.done = False
        self.success = False
        self.reason = ''
        self._lifted = False
        self._stable_before = False
        self._releasing = False
        self._grasp_xy = None
        self._grasp_yaw = None
        self._grasp_cube_yaw = None
        self._grasp_offset_jaw = None
        self._release_xy = None             # full 모드: 놓은(HOLD 진입) 순간의 큐브 추정 xy, 월드 고정
        self._place_yaw = None
        self._approach_yaw = None
        self._last_command = None
        self._open_command = True           # full 모드: 정책이 마지막으로 정한 그리퍼 명령 (#73)
        self._entered = {Phase.APPROACH}    # full 모드: 한 번이라도 들어간 단계

    @property
    def stage(self):
        return self.phase

    def interrupt_hold(self):
        """Reset continuous-hold evidence even between policy ticks."""
        self._stable_before = False
        self.hold_elapsed_s = 0.0

    @property
    def action_size(self):
        if self.config.full:
            return 6
        return 3 if self.config.policy_yaw_scale_rad > 0.0 else 2

    # ------------------------------------------------------------------ full 모드 (#73)
    FULL_OBSERVATION_SIZE = 24
    FULL_OBSERVATION_SIZES = {'g15_full_v2': 24, 'g15_full_v3': 29, 'g15_full_v4': 31, 'g15_full_v5': 32}

    def goal_xyz(self, state):
        """full 모드 진행 보상·관측의 단계 목표점 (잡는 중심이 갈 곳)."""
        cfg = self.config
        if self.phase <= Phase.CLOSE:
            cube = state.cube_position_m[:2]
            far = cfg.full_goal_above_cube and math.dist(state.eef_position_m[:2], cube) > 3 * cfg.xy_tolerance_m
            return (*cube, cfg.approach_height_m if far else cfg.grasp_height_m)
        if self.phase <= Phase.TRANSPORT:
            px, py = self.place_xy
            far = math.dist(state.eef_position_m[:2], (px, py)) > 3 * cfg.xy_tolerance_m
            return (px, py, cfg.transport_height_m if far else cfg.place_height_m)
        return (*self.place_xy, cfg.transport_height_m)

    def _cube_yaw_estimate(self, state):
        # 잡은 뒤 큐브는 손목과 같이 돈다. 위에서 가려도 손목각으로 큐브 방향을 안다.
        if self.phase >= Phase.LIFT and self._grasp_yaw is not None and self._grasp_cube_yaw is not None:
            return self._grasp_cube_yaw + (state.gripper_yaw_rad - self._grasp_yaw)
        return state.cube_yaw_rad

    def full_observation(self, state, error_scale_m, version='g15_full_v2'):
        """full 모드 관측, 모두 [-1, 1]. g15_full_v2 24개, g15_full_v3은 뒤에 집게 기준 5개를 더한 29개."""
        obs = self._full_observation_v2(state, error_scale_m)
        if version in ('g15_full_v3', 'g15_full_v4', 'g15_full_v5'):
            obs += self._jaw_frame_features(state, error_scale_m)
        if version in ('g15_full_v4', 'g15_full_v5'):
            # 놓을 곳 - 추정 큐브 위치(잡는 중심이 아니라 큐브 기준). 잡기 전에는 측정 큐브와 같다.
            clip = lambda v: max(-1.0, min(1.0, float(v)))
            cube = self.cube_xy_estimate(state)
            obs += [clip((p - q) / float(error_scale_m)) for p, q in zip(self.place_xy, cube)]
        if version == 'g15_full_v5':
            # 12/19: 손목 특징 [1](큐브 회전 / 45도)은 45도에서 +1 ↔ -1로 끊긴다. 비전 yaw 잡음에 부호가 뒤집혀
            # 45도 근처 큐브 위에서 손목 방향을 못 정하고 멈췄다(정렬 학습 정책 APPROACH 시간 초과의 대부분).
            # cos(4 × 회전)은 끊김 없이 '45도 근처(-1)인지'를 알려 준다. 잡기 전에만, 이후 0.
            obs.append(self._turn_cos4(state))
        elif version not in ('g15_full_v2', 'g15_full_v3', 'g15_full_v4'):
            raise ValueError(f'unknown full observation version {version!r}')
        return tuple(obs)

    def cube_xy_estimate(self, state):
        """잡은 뒤에는 잡힌 순간의 어긋남을 손목과 함께 돌려 잡는 중심에 더한다. 아니면 측정 큐브 xy."""
        if self.phase == Phase.HOLD and self._release_xy is not None:
            # 12/19: 놓은 뒤에도 손안 추정을 손목과 함께 움직였더니, 정책이 벌린 집게로 큐브를 밀어 목표 밖으로
            # 내보내는 동안 관측의 큐브도 같이 움직여 알아채지 못했다(n2 HOLD 실패 18건 중 약 5건).
            return self._release_xy
        if self.phase >= Phase.LIFT and self._grasp_offset_jaw is not None:
            u, v = self._grasp_offset_jaw
            c, s = math.cos(state.gripper_yaw_rad), math.sin(state.gripper_yaw_rad)
            return (state.eef_position_m[0] + c * u - s * v, state.eef_position_m[1] + s * u + c * v)
        return tuple(state.cube_position_m[:2])

    def _jaw_frame_features(self, state, error_scale_m):
        """집게 방향 기준 큐브 위치 5개 (#73, 12/17 영상: 내려오다 고정 jaw가 큐브 윗면에 부딪힘).

        u는 jaw가 닫히는 축 방향, v는 그에 수직(수평). 큐브 xy(탑뷰 비전)와 FK만 쓴다.
          [0, 1] 잡는 중심 → 큐브 (u, v)
          [2, 3] 고정 jaw 끝 → 큐브 (u, v)
          [4]    고정 jaw 끝 높이 - 큐브 중심 높이
        """
        scale = float(error_scale_m)
        clip = lambda v: max(-1.0, min(1.0, float(v)))
        c, s = math.cos(state.gripper_yaw_rad), math.sin(state.gripper_yaw_rad)
        cube = state.cube_position_m
        def jaw(point):
            dx, dy = cube[0] - point[0], cube[1] - point[1]
            return [clip((c * dx + s * dy) / scale), clip((-s * dx + c * dy) / scale)]
        out = jaw(state.eef_position_m)
        if state.tip_position_m is None:
            return out + [0.0, 0.0, 0.0]
        tip = state.tip_position_m
        return out + jaw(tip) + [clip((tip[2] - cube[2]) / scale)]

    def _full_observation_v2(self, state, error_scale_m):
        cfg = self.config
        scale = float(error_scale_m)
        eef = state.eef_position_m
        cube = (*state.cube_position_m[:2], cfg.grasp_height_m)
        place = (*self.place_xy, cfg.place_height_m)
        clip = lambda v: max(-1.0, min(1.0, float(v)))
        # 그리퍼 각 자체는 시뮬(0~0.35)과 실물(0.2~0.63) 범위가 달라 쓰지 않는다. 둘 다 재는 열림 여부만.
        grip = 1.0 if state.gripper_open else -1.0
        stage = 0 if self.phase <= Phase.CLOSE else (1 if self.phase <= Phase.TRANSPORT else 2)
        cube_yaw = self._cube_yaw_estimate(state)
        reference = self._grasp_yaw if self.phase >= Phase.LIFT and self._grasp_yaw is not None else self._arm_normal_yaw(state)
        offset = math.remainder(state.gripper_yaw_rad - reference, math.pi)
        obs = [clip((c - e) / scale) for c, e in zip(cube, eef)]
        obs += [clip((p - e) / scale) for p, e in zip(place, eef)]
        lo, hi = cfg.pitch_range_rad
        pitch = 0.0 if state.tool_pitch_rad is None else clip((state.tool_pitch_rad - lo) / (hi - lo) * 2 - 1)
        obs += [clip((eef[2] - cfg.min_z) / (cfg.max_z - cfg.min_z) * 2 - 1), pitch, grip,
                1.0 if self._open_command else -1.0, 1.0 if state.grasped else -1.0, 1.0 if self._lifted else -1.0]
        obs += [1.0 if stage == i else 0.0 for i in range(3)]
        obs += [clip(offset / (math.pi / 2)),
                clip(math.remainder(cube_yaw - state.gripper_yaw_rad, math.pi / 2) / (math.pi / 4)),
                clip(math.remainder(cube_yaw, math.pi / 2) / (math.pi / 4))]
        obs += [clip(v) for v in self.previous_action_xy]
        return obs

    def _enter_full(self, phase):
        self._entered.add(phase)
        self.phase = phase
        self.phase_elapsed_s = 0.0

    def _update_full(self, state, action):
        cfg = self.config
        phase = self.phase
        grip = action[5]
        if grip > cfg.grip_threshold:
            self._open_command = True
        elif grip < -cfg.grip_threshold:
            self._open_command = False
        if phase == Phase.APPROACH:
            if not self._open_command:
                self._enter_full(Phase.CLOSE)
        elif phase == Phase.CLOSE:
            if self._open_command:
                self._enter_full(Phase.APPROACH)
            elif state.grasped and not state.gripper_open:
                self._grasp_yaw = state.gripper_yaw_rad
                # 잡은 큐브 방향은 마지막 비전 관측. 기울인 집게는 큐브를 비스듬히(모서리로) 잡기도 해서
                # "닫히며 집게 면에 맞춰진다"고 가정하면 운반 중 큐브 각 추정이 40도씩 틀렸다.
                self._grasp_cube_yaw = state.cube_yaw_rad
                self._grasp_xy = state.eef_position_m[:2]
                # 잡힌 순간 큐브가 잡는 중심에서 어긋난 양(jaw 기준). 운반 중에는 탑뷰가 큐브를 가려서
                # 이 값과 손목 회전으로 큐브 위치를 추정한다 (#73, 놓은 큐브가 목표에서 12~25 mm 어긋남).
                c, s = math.cos(state.gripper_yaw_rad), math.sin(state.gripper_yaw_rad)
                dx = state.cube_position_m[0] - state.eef_position_m[0]
                dy = state.cube_position_m[1] - state.eef_position_m[1]
                self._grasp_offset_jaw = (c * dx + s * dy, -s * dx + c * dy)
                self._enter_full(Phase.TRANSPORT if state.lifted else Phase.LIFT)
        elif phase in (Phase.LIFT, Phase.TRANSPORT):
            if self._open_command:
                self._releasing = True
                self._enter_full(Phase.LOWER_RELEASE)
            elif phase == Phase.LIFT and state.lifted:
                self._enter_full(Phase.TRANSPORT)
        elif phase == Phase.LOWER_RELEASE:
            if not self._open_command:
                self._releasing = False
                self._enter_full(Phase.CLOSE)
            elif state.gripper_open and state.released and not state.grasped:
                # 놓은 큐브는 더 이상 손목을 따라 움직이지 않는다. 놓은 순간 추정을 월드에 고정한다.
                self._release_xy = self.cube_xy_estimate(state)
                self._enter_full(Phase.HOLD)
        elif phase == Phase.HOLD:
            if not self._open_command:
                self._enter_full(Phase.CLOSE)

        stable_now = (self.phase == Phase.HOLD and self._lifted and state.released and state.gripper_open
                      and not state.grasped and state.supported and state.bottom_inside)
        if self.phase == Phase.HOLD and stable_now and self.hold_elapsed_s + _EPS >= cfg.hold_time_s:
            return self._finish(state, 'success', success=True)
        if self.elapsed_s + _EPS >= cfg.time_limit_s:
            return self._finish(state, 'time_limit')
        if self.phase_elapsed_s + _EPS >= cfg.phase_timeout_s:
            return self._finish(state, 'phase_timeout:' + self.phase.name)

        eef = state.eef_position_m
        x = min(max(eef[0] + action[0] * cfg.action_scale_xy_m, cfg.workspace_x_m[0]), cfg.workspace_x_m[1])
        y = min(max(eef[1] + action[1] * cfg.action_scale_xy_m, cfg.workspace_y_m[0]), cfg.workspace_y_m[1])
        z = min(max(eef[2] + action[2] * cfg.action_scale_z_m, cfg.min_z), cfg.max_z)
        lo, hi = cfg.pitch_range_rad
        pitch = lo + (action[3] + 1.0) * 0.5 * (hi - lo)
        offset = action[4] * cfg.policy_yaw_scale_rad
        if self.phase >= Phase.LIFT and self._grasp_yaw is not None:
            yaw, period = self._grasp_yaw + offset, math.pi / 2
        else:
            yaw, period = self._arm_normal_yaw(state) + offset, math.pi
        self.yaw_offset_rad = offset
        self.previous_action_xy = tuple(action)
        self._last_command = ControlCommand(
            (x, y, z), yaw, self._open_command, self.phase, grasp_yaw_period_rad=period,
            applied_action_xy=tuple(action), policy_used=True, pitch_rad=pitch)
        return self._last_command, self.phase

    def yaw_features(self, state):
        """정책 관측용 손목 특징 2개 (#71), 둘 다 [-1, 1].

        [0] 현재 손목 오프셋 / policy_yaw_scale_rad
        [1] 손목을 돌리지 않은 닫힘축(팔 방향에 수직) 기준 큐브 회전, 90도 주기 / (pi/4)
        잡기 전(접근·하강)에만 의미가 있고 그 뒤 단계는 0.
        """
        if self.phase > Phase.ALIGN_DESCEND or self.config.policy_yaw_scale_rad <= 0.0:
            return (0.0, 0.0)
        turn = math.remainder(state.cube_yaw_rad - self._arm_normal_yaw(state), math.pi / 2)
        return (max(-1.0, min(1.0, self.yaw_offset_rad / self.config.policy_yaw_scale_rad)),
                max(-1.0, min(1.0, turn / (math.pi / 4))))

    def _turn_cos4(self, state):
        if self.phase > Phase.ALIGN_DESCEND or self.config.policy_yaw_scale_rad <= 0.0:
            return 0.0
        return math.cos(4.0 * (state.cube_yaw_rad - self._arm_normal_yaw(state)))

    def _arm_normal_yaw(self, state):
        """손목을 돌리지 않은 닫힘축: 베이스에서 큐브로 향하는 방향에 수직인 수평 방향."""
        x, y = state.cube_position_m[:2]
        normal = math.atan2(y, x) + math.pi / 2
        reference = self.config.grasp_axis_yaw_rad
        if reference is None:
            reference = state.gripper_yaw_rad
        if abs(math.remainder(normal - reference, 2 * math.pi)) > math.pi / 2:
            normal += math.pi                      # 닫힘축 부호를 선호 축(또는 현재 손목) 쪽으로
        return normal

    def _wrist_target_yaw(self, state):
        if self.config.policy_yaw_scale_rad > 0.0:
            return self._arm_normal_yaw(state) + self.yaw_offset_rad
        return self._approach_target_yaw(state)

    @property
    def policy_active(self):
        return not self.done and (self.config.full or self.phase in self.config.policy_phases)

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
        if self.config.policy_yaw_scale_rad > 0.0:
            period = 2 * math.pi if self.config.grasp_axis_fixed_side else math.pi
            error = math.remainder(self._wrist_target_yaw(state) - state.gripper_yaw_rad, period)
        elif self.config.grasp_axis_yaw_rad is None:
            # A square cube has equivalent grasp directions every pi/2.
            error = math.remainder(state.cube_yaw_rad - state.gripper_yaw_rad, math.pi / 2)
        else:
            # 닫힘축은 180도 돌려도 같은 선이다(고정·움직이는 jaw 위치만 바뀜). 명령 주기와 같게 pi로 본다.
            error = math.remainder(self._wrist_target_yaw(state) - state.gripper_yaw_rad,
                                   2 * math.pi if self.config.grasp_axis_fixed_side else math.pi)
        return abs(error) <= self.config.yaw_tolerance_rad

    def _enter(self, phase):
        self.phase = phase
        self.phase_elapsed_s = 0.0
        self.previous_action_xy = (0.0, 0.0)

    def _finish(self, state, reason, success=False):
        self.done, self.success, self.reason = True, success, reason
        self.previous_action_xy = (0.0,) * (6 if self.config.full else 2)
        self._last_command = ControlCommand(
            state.eef_position_m, state.gripper_yaw_rad, state.gripper_open,
            self.phase, enabled=False, done=True, success=success, reason=reason)
        return self._last_command, self.phase

    def update(self, state: ControllerState, action_xy: Sequence[float], dt: float):
        if self.done:
            return self._last_command, self.phase
        if not isinstance(state, ControllerState):
            raise TypeError('state must be ControllerState')
        dt = _number(dt, 'dt')
        if dt < 0:
            raise ValueError('dt must be nonnegative')
        action = _vector(action_xy, self.action_size, 'action')
        action = tuple(max(-1.0, min(1.0, value)) for value in action)
        full_action = action
        yaw_action = action[2] if len(action) == 3 else 0.0
        action = action[:2]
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
        if phase == Phase.APPROACH and state.grasped and not (cfg.full and Phase.CLOSE in self._entered):
            return self._finish(state, 'invalid_initial_grasp')
        if phase in (Phase.LIFT, Phase.TRANSPORT) and not state.grasped:
            return self._finish(state, 'grasp_lost')
        if phase == Phase.LOWER_RELEASE and not self._releasing and not state.grasped:
            return self._finish(state, 'grasp_lost')
        if phase in (Phase.LIFT, Phase.TRANSPORT) and state.grasped and state.lifted:
            self._lifted = True

        if self.config.full:
            if phase in (Phase.LIFT, Phase.TRANSPORT) and state.grasped and state.lifted:
                self._lifted = True
            stable = (phase == Phase.HOLD and self._lifted and state.released and state.gripper_open
                      and not state.grasped and state.supported and state.bottom_inside)
            if stable and self._stable_before:
                self.hold_elapsed_s += dt
            elif not stable:
                self.hold_elapsed_s = 0.0
            self._stable_before = stable
            return self._update_full(state, full_action)

        stable = (phase in (Phase.RETREAT, Phase.HOLD) and self._lifted
                  and state.released and state.gripper_open and not state.grasped
                  and state.supported and state.bottom_inside)
        if stable:
            # Never credit the interval before the first qualifying observation.
            if self._stable_before:
                self.hold_elapsed_s += dt
        else:
            self.hold_elapsed_s = 0.0
        self._stable_before = stable

        if phase == Phase.APPROACH:
            if self._at(state, cube_xy, cfg.approach_height_m) and self._aligned(state) and state.gripper_open:
                self._enter(Phase.ALIGN_DESCEND)
        elif phase == Phase.ALIGN_DESCEND:
            if self._at(state, cube_xy, cfg.grasp_height_m) and self._aligned(state) and state.gripper_open:
                self._grasp_xy = cube_xy
                self._grasp_yaw = state.gripper_yaw_rad
                # 잡은 뒤 큐브는 그리퍼와 같이 돈다. 운반 중 손목을 돌려 큐브 변을 목표
                # 사각형 축(yaw 0)에 맞추면 밑면 위치 여유가 ±7.3 mm(45도)에서 ±12.5 mm로 커진다.
                if cfg.policy_yaw_scale_rad > 0.0:
                    # 손목 정책(#71)은 돌아간 큐브를 닫으면서 집게 면에 맞춰 잡는다. 닫은 뒤 큐브 변은
                    # 닫힘축과 평행하다고 보고 손목 방향으로 맞춘다(닫기 전 큐브 각을 쓰면 반듯해진 큐브를 다시 돌린다).
                    self._place_yaw = self._grasp_yaw - math.remainder(self._grasp_yaw, math.pi / 2)
                else:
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
            if not self._releasing and self._at(state, self.place_xy, cfg.place_height_m):
                self._releasing = True
            elif self._releasing and state.gripper_open and state.released and not state.grasped:
                self._enter(Phase.RETREAT)
        elif phase == Phase.RETREAT:
            if self._at(state, self.place_xy, cfg.transport_height_m):
                self._enter(Phase.HOLD)

        if self.phase == Phase.HOLD and stable and self.hold_elapsed_s + _EPS >= cfg.hold_time_s:
            return self._finish(state, 'success', success=True)
        if self.elapsed_s + _EPS >= cfg.time_limit_s:
            return self._finish(state, 'time_limit')
        if self.phase == phase and self.phase_elapsed_s + _EPS >= cfg.phase_timeout_s:
            return self._finish(state, 'phase_timeout:' + self.phase.name)

        use_policy = self.policy_active and self.phase == phase
        applied = action if use_policy else (0.0, 0.0)
        if use_policy and self.phase == Phase.APPROACH and self.config.policy_yaw_scale_rad > 0.0:
            # 정렬 판정은 위에서 직전 틱의 목표로 했다. 새 목표는 이번 명령부터 쓴다.
            # 하강부터는 접근 마지막에 고른 방향을 유지한다.
            self.yaw_offset_rad = yaw_action * self.config.policy_yaw_scale_rad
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
        if self.policy_active and self.phase == Phase.ALIGN_DESCEND and cfg.descend_residual_scale_m > 0.0:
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
            yaw = self._wrist_target_yaw(state)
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
    parser.add_argument('--open-empty-gripper', action='store_true',
                        help='빈 집게임을 확인한 경우 준비 이동 전에 집게를 자동 개방')
    parser.add_argument('--prepare-first', action='store_true',
                        help='정책 시작 요청 시 준비 자세로 먼저 이동하고 실측 도착 후 정책 실행')
    parser.add_argument('--from-current', action='store_true',
                        help='준비 자세를 거치지 않고 현재 위치에서 손목만 정책 자세(고정 pitch)로 맞춘 뒤 정책 실행')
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
    parser.add_argument('--async-ik', action='store_true',
                        help='정책 관절 목표 IK를 작업 스레드에서 풀어 제어 주기 동안 센서 수신을 막지 않음(실물 full 정책)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--real', action='store_true')
    mode.add_argument('--check-start', action='store_true',
                      help='정책 실행 전 ROS 연결·수신·준비 경로·첫 SAC 목표만 확인하고 종료')
    args = parser.parse_args()
    if args.hover and args.mode != 'policy':
        parser.error('--hover requires --mode policy')
    if args.from_current:
        if args.mode != 'policy' or args.ready_pose:
            parser.error('--from-current requires --mode policy without --ready-pose')
        # 사전 점검은 실제로 움직이지 않고 같은 정렬 목표로 첫 정책 목표만 푼다 (12/16 접힌 준비 자세).
        args.prepare_first = not args.check_start
    if args.check_start and (args.mode != 'policy' or args.prepare_first):
        parser.error('--check-start requires --mode policy without --prepare-first')
    if args.prepare_first and args.mode != 'policy':
        parser.error('--prepare-first requires --mode policy')
    if args.open_empty_gripper and not (args.mode == 'ready' or args.prepare_first or args.check_start):
        parser.error('--open-empty-gripper requires ready, --prepare-first or --check-start')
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
