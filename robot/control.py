"""GA3B state, command, configuration and ROS entry point."""

import argparse
from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Mapping, Optional, Sequence


class Phase(IntEnum):
    """Single log label for the GA3B policy."""
    POLICY = 0


_EPS = 1e-9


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
    grasp_axis_yaw_rad: Optional[float] = None
    grasp_axis_fixed_side: bool = False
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
            if name in ('goal_center_xy_m', 'place_offset_xy_m'):
                object.__setattr__(self, name, _vector(getattr(self, name), 2, name))
            else:
                object.__setattr__(self, name, _number(getattr(self, name), name))
        for name in ('action_scale_xy_m', 'xy_tolerance_m', 'z_tolerance_m',
                     'yaw_tolerance_rad', 'phase_timeout_s', 'time_limit_s', 'hold_time_s'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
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
        for key in ('yaw_tolerance_rad', 'phase_timeout_s', 'place_offset_xy_m',
                    'grasp_axis_yaw_rad', 'grasp_axis_fixed_side'):
            if key in control:
                values[key] = control[key]
        for key in ('goal_center_xy_m', 'time_limit_s', 'hold_time_s'):
            if key in task:
                values[key] = task[key]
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


class ControllerBase:
    """Shared state and termination bookkeeping for FreeController."""
    def __init__(self, config):
        self.config = (config if isinstance(config, ControllerConfig)
                       else ControllerConfig.from_mapping(config))
        self.reset()

    def reset(self):
        self.phase = Phase.POLICY
        self.elapsed_s = 0.0
        self.hold_elapsed_s = 0.0
        self.previous_action_xy = (0.0, 0.0)
        self.done = False
        self.success = False
        self.reason = ''
        self._lifted = False
        self._stable_before = False
        self._last_command = None

    @property
    def place_xy(self):
        """큐브를 내려놓을 때 잡는 중심이 갈 XY (목표 중심 + place_offset)."""
        goal, offset = self.config.goal_center_xy_m, self.config.place_offset_xy_m
        return (goal[0] + offset[0], goal[1] + offset[1])

    def _finish(self, state, reason, success=False):
        self.done, self.success, self.reason = True, success, reason
        self.previous_action_xy = (0.0, 0.0)
        self._last_command = ControlCommand(
            state.eef_position_m, state.gripper_yaw_rad, state.gripper_open,
            self.phase, enabled=False, done=True, success=success, reason=reason)
        return self._last_command, self.phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['manual', 'policy', 'ready'], required=True)
    parser.add_argument('--open-empty-gripper', action=argparse.BooleanOptionalAction, default=None,
                        help='준비 이동 전에 닫혀 있는 빈 집게를 자동 개방 (ready, --prepare-first, '
                             '--check-start에서 기본으로 켜짐. 끄려면 --no-open-empty-gripper). '
                             '집게 각도가 파지 범위 안이면 큐브를 쥔 것으로 보고 거부한다')
    parser.add_argument('--prepare-first', action='store_true',
                        help='정책 시작 요청 시 준비 자세로 먼저 이동하고 실측 도착 후 정책 실행')
    parser.add_argument('--configured-ready', action='store_true',
                        help='설정된 준비 자세 기준(이전 기본값): --prepare-first면 그 자세로 이동, '
                             '아니면 그 자세에 있어야 시작')
    parser.add_argument('--config', default='policies/ga3b/config.yaml')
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
    parser.add_argument('--standby', action='store_true')
    parser.add_argument('--split-start', action='store_true',
                        help='In standby, use on for torque hold, then go for one trial')
    args = parser.parse_args()
    if args.split_start and not args.standby:
        parser.error('--split-start requires --standby')
    if args.standby and not (args.real and args.prepare_first and args.configured_ready and args.record):
        parser.error('standby requires real configured preparation and recording')
    if args.mode == 'policy' and not (args.configured_ready and args.ready_pose):
        parser.error('GA3B requires --configured-ready and --ready-pose')
    if args.check_start and (args.mode != 'policy' or args.prepare_first):
        parser.error('--check-start requires --mode policy without --prepare-first')
    if args.prepare_first and args.mode != 'policy':
        parser.error('--prepare-first requires --mode policy')
    prepares = args.mode == 'ready' or args.prepare_first or args.check_start
    if args.open_empty_gripper is None:
        # 12/18: 실물 실행마다 닫힌 빈 집게 때문에 사전 점검이 거부돼 기본으로 켠다.
        # 큐브를 쥔 각도(real.grasp_gripper_range_rad)이면 ready.plan이 개방을 거부한다.
        args.open_empty_gripper = bool(prepares)
    if args.open_empty_gripper and not prepares:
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
