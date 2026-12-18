"""환경·관측·보상·성공 판정 (learning/env.py).

담당: 이도헌
참고: 11주차 week11_sac/env.py·reward.py·config.yaml (12주차 수업 ZIP 내부 자료).

파일 구성 (위에서 아래 순서로 읽으면 된다)
  1. 설정 로딩      load_config / resolve_path / save_resolved          (practice.md 9.2)
  2. 보상           RewardConfig / RewardStep / compute_reward          (practice.md 12.1~12.2)
  3. 성공 판정      SuccessTracker.update(cube_pose, contacts, gripper_open, sim_time)  (10.4)
  4. 시뮬 로봇      SimRobot: XYZ+pitch IK, 손목 정렬, jaw 접촉         (10.3)
  5. 환경           build_observation, PickPlaceEnv (매크로 스텝, PhaseController 연결)

단계 제어(PhaseController)는 곽동헌 담당 robot/control.py에 있고 환경이 import해서 쓴다.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import yaml

from robot.control import PHASE_NAMES, ControllerState, Phase, PhaseController

# 실물 STS 엔코더 한 칸(4096 tick/rev). 실물 robot.runner처럼 CLOSE에서 그리퍼 각이 이만큼 안에서
# 멈춘 뒤에야 잡힘으로 본다 (#68).
_ENCODER_TICK_RAD = 2 * np.pi / 4096

REPO_ROOT = Path(__file__).resolve().parents[1]

# =====================================================================================
# 1. 설정 로딩
# =====================================================================================
# 저장소 루트 기준 상대 경로, `~`는 명시적으로 확장한다.
# 필수 값이 null이면 0으로 바꾸지 않고 오류를 낸다 (practice.md 9.2).

REQUIRED_KEYS = (
    "task.cube_size_m", "task.spawn_x_m", "task.spawn_y_m", "task.spawn_yaw_rad",
    "task.goal_center_xy_m", "task.goal_side_m", "task.time_limit_s", "task.hold_time_s",
    "task.lift_min_height_m", "task.resting_tolerance_m", "task.max_resting_tilt_rad",
    "model.scene", "model.surface_z_m", "model.initial_qpos", "model.max_joint_delta_rad",
    "model.max_eef_step_m",
    "observation.version", "observation.size", "observation.error_scale_m",
    "control.policy_period_s", "control.action_scale_xy_m", "control.approach_height_m",
    "control.grasp_height_m", "control.transport_height_m", "control.place_height_m",
    "control.xy_tolerance_m", "control.z_tolerance_m", "control.gripper_open_rad",
    "control.gripper_closed_rad",
    "reward.progress_weight", "reward.success_bonus", "reward.failure_penalty",
    "reward.baseline_action_change_weight", "reward.smooth_action_change_weight",
)


class ConfigError(ValueError):
    pass


def resolve_path(path: str | Path, root: Path = REPO_ROOT) -> Path:
    path = Path(str(path)).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def get(config: dict, dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"missing config key: {dotted}")
        node = node[part]
    return node


def _get_or_none(config: dict, dotted: str) -> Any:
    try:
        return get(config, dotted)
    except ConfigError:
        return None


def load_config(path: str | Path = "config.yaml", required: tuple[str, ...] = REQUIRED_KEYS) -> dict:
    config_path = resolve_path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    missing = [key for key in required if _get_or_none(config, key) is None]
    if missing:
        raise ConfigError(
            f"{config_path}: null 또는 누락된 필수 값: {', '.join(missing)} "
            "(practice.md 8절 점검 결과로 채운다)"
        )
    config["_source"] = str(config_path)
    return config


def save_resolved(config: dict, run_directory: str | Path, extra: dict | None = None) -> Path:
    """실제 적용한 설정을 runs/<name>/config_resolved.yaml로 저장한다."""
    resolved = copy.deepcopy(config)
    if extra:
        resolved["effective"] = extra
    output = Path(run_directory) / "config_resolved.yaml"
    output.write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return output


# =====================================================================================
# 2. 보상
# =====================================================================================
# r = progress_weight * (d_before - d_after) + phase_bonus * I_phase_done
#     + success_bonus * I_success - failure_penalty * I_failure - w_change * ||a_t - a_prev||^2
# 기본형은 w_change = baseline_action_change_weight (0.0), 개선형은
# smooth_action_change_weight. 두 모델의 차이는 이 계수 하나뿐이다.
#
# d는 같은 목적지까지의 수평 거리다. 단계가 바뀌어 목적지가 달라진 틱은 progress = 0.
# 성공 보너스는 2초 유지까지 끝난 전체 성공에만 한 번 준다. 시간 초과(truncated)에는
# 실패 페널티를 주지 않는다. 급변 패널티는 선택한 정책 단계에서만 계산하고,
# 각 정책 구간이 시작될 때 직전 행동은 0이다.
#
# phase_bonus는 정책 단계(기본 APPROACH, TRANSPORT. control.policy_phases에 ALIGN_DESCEND를
# 넣으면 하강도 포함, #56)를 끝내고 다음 단계로 넘어간 틱에 한 번 준다.
# 목표 근처에서는 거리 진행 보상이 수 mm × 10 = 0.0x로 작아서, 허용 오차 안으로 들어가는
# 마지막 몇 mm를 줄일 동기가 약했다. 단계 완료 보너스가 그 동기를 준다. 두 변형에 같다.

VARIANTS = ("baseline", "smooth")


@dataclass(frozen=True)
class RewardConfig:
    variant: str = "baseline"
    progress_weight: float = 10.0
    success_bonus: float = 10.0
    failure_penalty: float = 5.0
    action_change_weight: float = 0.0
    phase_bonus: float = 0.0
    # 하강을 끝내고 닫기로 넘어간 틱에 w * max(0, 1 - 잡는 중심과 큐브 중심의 XY 거리 / scale) (#56).
    # 정책이 하강을 맡으면 4 mm 허용 범위 안에 들어가자마자 닫혀 중심에서 어긋나게 잡았다. 기본 0(끔).
    grasp_center_weight: float = 0.0
    grasp_center_scale_m: float = 0.004
    # 놓기를 마친 틱(LOWER_RELEASE→RETREAT)에 w * max(0, 1 - 큐브 중심과 목표 중심의 XY 거리 / scale) (#56 4차).
    # 놓은 큐브가 목표 영역 가장자리에 걸려 HOLD 유지에 실패하는 경우를 줄인다. 기본 0(끔).
    place_center_weight: float = 0.0
    place_center_scale_m: float = 0.01
    # 잡기 전(APPROACH·ALIGN_DESCEND)에 큐브가 수평으로 밀린 거리(m)마다 -w (#68). 서보가 늦게 따라와
    # 하강 중 jaw가 큐브를 쳐서 밀면 시간 초과에만 걸리고 벌점이 없어 정책이 피할 이유가 없었다. 기본 0(끔).
    cube_push_weight: float = 0.0
    # full 모드(#73): 목표 밖에서 놓은 순간 바로 -w. 실패 벌점은 10초 뒤 HOLD 시간 초과에야 와서(할인 후 거의 0)
    # 들자마자 놓는 쪽으로 배웠다(운반 5~8틱 만에 열기). 기본 0(끔).
    release_outside_penalty: float = 0.0
    # full 모드(#73) 12/17 영상: 놓을 때 큐브를 1~2 cm 높이에서 열어 한 틱 만에 떨어뜨렸다(순간이동처럼 보임).
    # 들고 있다가 열기 시작한 틱의 큐브 밑면 높이 1 cm당 -w. 기본 0(끔).
    release_drop_weight: float = 0.0
    # 12/18 사용자 제안: 큐브 밑면이 틱 앞뒤 모두 목표 사각형 안이면 바닥에 닿은 채 움직여도 끌기 벌점 없음.
    # 쥔 채 내려놓은 뒤 목표 안에서 미세 조정하는 것까지 벌하던 것(놓는 높이 벌점과 충돌)을 푼다.
    drag_free_inside_goal: bool = False
    # drag_in_hold: 놓은 뒤(HOLD) 벌린 집게가 큐브를 0.5 mm 넘게 밀어도 drag로 본다 (12/19, 놓고 나서 밀어 목표 밖으로).
    drag_in_hold: bool = False
    # 12/18 실패 영상 1~2번: 큐브 위 5.7 cm에서 10초간 멈춰 있었다(멈춰도 벌점이 거의 없고 실패 벌점은 10초 뒤).
    # 정책이 움직이는 매 틱 -w. 기본 0(끔).
    time_weight: float = 0.0
    # 12/19 진단: 닫기 명령 순간 jaw와 큐브 변이 20도 넘게 어긋나면 성공률 33~44%(10도 미만 91%).
    # 정책이 잡기 전 손목을 거의 안 돌렸다(오프셋 ±10도, 필요 회전 최대 45도). 닫기 명령 틱에
    # 어긋난 각(90도 주기) / 45도 × -w. 보상만이고 제어 규칙은 아니다. 기본 0(끔).
    grasp_align_weight: float = 0.0
    # pitch_reach_weight: 정책이 고른 손목 기울기로 IK가 안 닿아 대체 기울기를 쓴 틱마다 -w × 차이/0.6 rad.
    # 12/18 실물: 몸통 가까운 곳에서 닿지 않는 기울기(0.5)를 계속 요청해 대체 기울기 탐색이 제어 주기를 넘겨 멈췄다.
    pitch_reach_weight: float = 0.0
    # full 모드(#73) 12/17 영상 확인:
    # grasp_valid_radius_m: 잡힘·들림 보너스와 기울기 보너스는 잡는 중심과 큐브 중심 거리가 이 안일 때만.
    #   집게가 큐브 모서리에 걸친 가짜 잡힘(중심에서 2~6 cm, 쥐는 힘 0)에도 보너스를 주고 있었다. 0이면 검사 안 함.
    # drag_weight: 운반 중 큐브가 바닥에 닿은 채 수평으로 0.5 mm 넘게 움직이면(끌면) 틱마다 -w.
    #   목표 근처에서 바닥에 내려놓고 끌어 넣어 성공하는 회차가 있었다. 내려놓기만 하는 건 벌점 없음. 기본 0(끔).
    # jaw_hit_weight: 닫기 전(APPROACH) 열린 집게가 큐브에 닿으면 틱마다 -w.
    #   내려오다 고정 jaw가 큐브 윗면에 부딪히는 회차가 있었다. 기본 0(끔).
    grasp_valid_radius_m: float = 0.0
    drag_weight: float = 0.0
    jaw_hit_weight: float = 0.0
    # 잡기 품질 (#71). 손목 방향·잡는 위치를 규칙으로 정하지 않고, 잡은 결과가 얼마나 흔들렸는지로 알려 준다.
    # 들어 올리면 대부분 집게 면에 평행해지므로 들기 직후 각도는 품질을 못 가른다. 규칙 스크립트 200회
    # (기울기 0.56)에서 결과를 가른 것은 아래 두 가지였다 (중앙값).
    #   닫는 동안 큐브가 밀리고 돈 양: 성공 5.0 mm·3.1도, 놓기 시간 초과 11.1 mm·17.3도
    #   들기·운반 중 집게 안 큐브 이동: 성공 1.2 mm, 놓침 5.1 mm
    # close_push_weight: CLOSE 틱마다 큐브 수평 이동(m)당 -w, close_turn_weight: 큐브 회전(rad)당 -w
    # grasp_slip_weight: LIFT·TRANSPORT 틱마다 잡는 중심 대비 큐브 위치 변화(m)당 -w. 기본 0(끔).
    close_push_weight: float = 0.0
    close_turn_weight: float = 0.0
    grasp_slip_weight: float = 0.0
    # 잡기 자세 유도 (#73, full 모드): 잡아 든 순간(첫 LIFT) 손목 기울기가 낮을수록(옆에서 감싸듯) 보너스.
    # w * max(0, 1 - max(0, pitch - target) / scale). target 이하면 w 전부, target + scale 이상이면 0. 기본 0(끔).
    # 규칙이 아니라 보상이라 정책은 높은 기울기로도 잡을 수 있다. 잡기에 성공했을 때만 준다.
    grasp_pitch_weight: float = 0.0
    grasp_pitch_target_rad: float = 0.56
    grasp_pitch_scale_rad: float = 0.5

    @classmethod
    def from_config(cls, config: dict, variant: str) -> "RewardConfig":
        if variant not in VARIANTS:
            raise ConfigError(f"variant는 {VARIANTS} 중 하나여야 한다: {variant!r}")
        reward = config["reward"]
        return cls(
            variant=variant,
            progress_weight=float(reward["progress_weight"]),
            success_bonus=float(reward["success_bonus"]),
            failure_penalty=float(reward["failure_penalty"]),
            action_change_weight=float(reward[f"{variant}_action_change_weight"]),
            phase_bonus=float(reward.get("phase_bonus") or 0.0),
            grasp_center_weight=float(reward.get("grasp_center_weight") or 0.0),
            grasp_center_scale_m=float(reward.get("grasp_center_scale_m") or 0.004),
            place_center_weight=float(reward.get("place_center_weight") or 0.0),
            place_center_scale_m=float(reward.get("place_center_scale_m") or 0.01),
            cube_push_weight=float(reward.get("cube_push_weight") or 0.0),
            close_push_weight=float(reward.get("close_push_weight") or 0.0),
            close_turn_weight=float(reward.get("close_turn_weight") or 0.0),
            grasp_slip_weight=float(reward.get("grasp_slip_weight") or 0.0),
            grasp_pitch_weight=float(reward.get("grasp_pitch_weight") or 0.0),
            release_outside_penalty=float(reward.get("release_outside_penalty") or 0.0),
            release_drop_weight=float(reward.get("release_drop_weight") or 0.0),
            drag_free_inside_goal=bool(reward.get("drag_free_inside_goal", False)),
            drag_in_hold=bool(reward.get("drag_in_hold", False)),
            time_weight=float(reward.get("time_weight") or 0.0),
            grasp_align_weight=float(reward.get("grasp_align_weight") or 0.0),
            pitch_reach_weight=float(reward.get("pitch_reach_weight") or 0.0),
            grasp_valid_radius_m=float(reward.get("grasp_valid_radius_m") or 0.0),
            drag_weight=float(reward.get("drag_weight") or 0.0),
            jaw_hit_weight=float(reward.get("jaw_hit_weight") or 0.0),
            grasp_pitch_target_rad=float(reward.get("grasp_pitch_target_rad", 0.56)),
            grasp_pitch_scale_rad=float(reward.get("grasp_pitch_scale_rad", 0.5)),
        )


@dataclass
class RewardStep:
    d_before: float              # m, 틱 시작 시 목적지까지 거리
    d_after: float               # m, 같은 목적지까지 틱 종료 후 거리
    same_destination: bool       # 틱 동안 목적지가 바뀌었으면 False
    action: np.ndarray           # 이번 틱에 실제로 사용한 정규화 XY 행동 (정책 단계가 아니면 0)
    previous_action: np.ndarray  # 직전 행동 (정책 구간 시작 시 0)
    policy_active: bool          # 정책 단계(control.policy_phases) 틱인지
    success: bool
    failure: bool
    phase_done: bool = False     # 이 틱에서 정책 단계를 끝내고 다음 단계로 넘어갔는지
    grasp_offset_m: float | None = None  # 하강→닫기 전환 틱의 잡는 중심과 실제 큐브 중심 XY 거리 (아니면 None)
    place_offset_m: float | None = None  # 놓기→물러나기 전환 틱의 큐브 중심과 목표 중심 XY 거리 (아니면 None)
    released_outside: bool = False       # full 모드: 이 틱에 목표 밖에서 놓았다 (#73)
    release_drop_m: float = 0.0          # full 모드: 들고 있다 열기 시작한 틱의 큐브 밑면 높이 (#73)
    pitch_fallback_rad: float = 0.0      # full 모드: 정책이 고른 기울기로 IK가 안 닿아 대체 기울기로 푼 차이
    close_misalign_rad: float = 0.0      # full 모드: 닫기 명령 틱의 jaw-큐브 변 어긋난 각 (90도 주기, 절댓값)
    dragging: bool = False               # full 모드: 운반 중 큐브를 바닥에 끌고 있다 (#73)
    jaw_hit: bool = False                # full 모드: 닫기 전 열린 집게가 큐브에 닿았다 (#73)
    cube_push_m: float = 0.0             # 잡기 전 단계에서 이번 틱 동안 큐브가 수평으로 움직인 거리 (#68)
    close_push_m: float = 0.0            # CLOSE 틱 동안 큐브 수평 이동 (#71)
    close_turn_rad: float = 0.0          # CLOSE 틱 동안 큐브 yaw 변화 (90도 주기) (#71)
    grasp_slip_m: float = 0.0            # LIFT·TRANSPORT 틱 동안 잡는 중심 대비 큐브 위치 변화 (#71)
    grasp_pitch_rad: float | None = None # 처음 잡아 든 틱의 손목 기울기 (관절 합, #73). 아니면 None


def action_change(action: np.ndarray, previous_action: np.ndarray) -> float:
    delta = np.asarray(action, dtype=np.float64) - np.asarray(previous_action, dtype=np.float64)
    return float(np.dot(delta, delta))


def compute_reward(step: RewardStep, config: RewardConfig) -> tuple[float, dict[str, float]]:
    """(total_reward, reward_terms)를 반환한다. total은 항상 terms의 합이다."""
    progress = (step.d_before - step.d_after) if step.same_destination else 0.0
    change = action_change(step.action, step.previous_action) if step.policy_active else 0.0
    center = 0.0
    if step.grasp_offset_m is not None and config.grasp_center_weight > 0.0:
        center = config.grasp_center_weight * max(0.0, 1.0 - step.grasp_offset_m / config.grasp_center_scale_m)
    place = 0.0
    if step.place_offset_m is not None and config.place_center_weight > 0.0:
        place = config.place_center_weight * max(0.0, 1.0 - step.place_offset_m / config.place_center_scale_m)
    pitch = 0.0
    if step.grasp_pitch_rad is not None and config.grasp_pitch_weight > 0.0:
        excess = max(0.0, step.grasp_pitch_rad - config.grasp_pitch_target_rad)
        pitch = config.grasp_pitch_weight * max(0.0, 1.0 - excess / config.grasp_pitch_scale_rad)
    terms = {
        "progress": config.progress_weight * float(progress),
        "phase": config.phase_bonus * float(step.phase_done),
        "success": config.success_bonus * float(step.success),
        "failure": -config.failure_penalty * float(step.failure),
        "action_change": -config.action_change_weight * change,
        "grasp_center": float(center),
        "place_center": float(place),
        "cube_push": -config.cube_push_weight * float(step.cube_push_m),
        "release": -(config.release_outside_penalty * float(step.released_outside)
                     + config.release_drop_weight * float(step.release_drop_m) / 0.01),
        "drag": -config.drag_weight * float(step.dragging),
        "jaw_hit": -config.jaw_hit_weight * float(step.jaw_hit),
        "grasp_quality": -(config.close_push_weight * float(step.close_push_m)
                           + config.close_turn_weight * float(step.close_turn_rad)
                           + config.grasp_slip_weight * float(step.grasp_slip_m)),
        "grasp_pitch": float(pitch),
        "time": -config.time_weight * float(step.policy_active),
        "grasp_align": -config.grasp_align_weight * float(step.close_misalign_rad) / (np.pi / 4),
        "pitch_reach": -config.pitch_reach_weight * float(step.pitch_fallback_rad) / 0.6,
    }
    return float(sum(terms.values())), terms


# =====================================================================================
# 3. 성공 판정
# =====================================================================================
# 아래 조건이 모두 연속 hold_time_s 동안 유지되고, 유지 완료 시각이 time_limit_s 이내면 성공.
#   * lifted: 이전에 큐브 밑면이 작업면 위 lift_min_height_m 이상 올라간 이력
#   * bottom_inside: 회전된 밑면 4꼭짓점이 모두 목표 사각형 안
#   * supported: 밑면이 작업면 높이 ± resting_tolerance, 바닥 접촉, 기울기 < max_resting_tilt
#   * released: 그리퍼 완전 개방, 어느 jaw도 큐브에 닿지 않음
# 하나라도 깨지면 유지 시간은 0으로 돌아간다. 중심점 거리만으로 판정하지 않는다.


def cube_bottom_corners(center_xy: np.ndarray, yaw: float, half_size: float) -> np.ndarray:
    """yaw만큼 회전한 큐브 밑면 꼭짓점 4개의 XY. shape (4, 2)."""
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    local = half_size * np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=np.float64)
    return np.asarray(center_xy, dtype=np.float64)[:2] + local @ rotation.T


def corners_inside_square(corners: np.ndarray, x_range, y_range) -> bool:
    corners = np.asarray(corners, dtype=np.float64)
    return bool(
        np.all(corners[:, 0] >= x_range[0]) and np.all(corners[:, 0] <= x_range[1])
        and np.all(corners[:, 1] >= y_range[0]) and np.all(corners[:, 1] <= y_range[1])
    )


def yaw_from_quaternion(quat_wxyz: np.ndarray) -> float:
    """MuJoCo wxyz quaternion의 +Z축 회전(yaw)."""
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def tilt_from_quaternion(quat_wxyz: np.ndarray) -> float:
    """작업면 법선과 가장 가까운 큐브 면 법선 사이 각도 (큐브는 어느 면이 위여도 된다)."""
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64)
    # 회전 행렬 3행 = 큐브 로컬 x, y, z축의 세계 z 성분
    zs = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
    return float(np.arccos(np.clip(np.max(np.abs(zs)), -1.0, 1.0)))


@dataclass(frozen=True)
class SuccessConfig:
    goal_x: tuple[float, float] = (0.365, 0.415)
    goal_y: tuple[float, float] = (-0.025, 0.025)
    cube_half_size: float = 0.0125
    surface_z: float = -0.0048495945
    lift_min_height: float = 0.010
    resting_tolerance: float = 0.003
    max_resting_tilt: float = 0.1745
    hold_seconds: float = 2.0
    time_limit: float = 30.0

    @classmethod
    def from_config(cls, config: dict) -> "SuccessConfig":
        task = config["task"]
        cx, cy = task["goal_center_xy_m"]
        half_side = 0.5 * float(task["goal_side_m"])
        return cls(
            goal_x=(cx - half_side, cx + half_side),
            goal_y=(cy - half_side, cy + half_side),
            cube_half_size=0.5 * float(task["cube_size_m"]),
            surface_z=float(config["model"]["surface_z_m"]),
            lift_min_height=float(task["lift_min_height_m"]),
            resting_tolerance=float(task["resting_tolerance_m"]),
            max_resting_tilt=float(task["max_resting_tilt_rad"]),
            hold_seconds=float(task["hold_time_s"]),
            time_limit=float(task["time_limit_s"]),
        )


@dataclass
class CubePose:
    center: np.ndarray       # base_link 기준 큐브 중심 XYZ (m)
    yaw: float               # rad
    tilt: float = 0.0        # rad, 작업면 법선 대비 기울기


@dataclass
class Contacts:
    fixed_jaw: bool = False   # 고정 jaw가 큐브에 닿음
    moving_jaw: bool = False  # 움직이는 jaw가 큐브에 닿음
    surface: bool = True      # 큐브가 작업면에 닿음

    @property
    def any_jaw(self) -> bool:
        return self.fixed_jaw or self.moving_jaw


@dataclass
class SuccessStatus:
    lifted: bool
    bottom_inside: bool
    supported: bool
    released: bool
    hold_elapsed_s: float
    success: bool
    success_time_s: float | None
    hold_after_time_limit: bool   # 유지 조건은 채웠지만 30초를 넘김 → 실패·시간 초과


@dataclass
class SuccessTracker:
    config: SuccessConfig = field(default_factory=SuccessConfig)
    lifted: bool = False
    hold_elapsed_s: float = 0.0
    succeeded: bool = False
    success_time_s: float | None = None
    _last_time: float = 0.0
    _stable_before: bool = False

    def reset(self) -> None:
        self.lifted = False
        self.hold_elapsed_s = 0.0
        self.succeeded = False
        self.success_time_s = None
        self._last_time = 0.0
        self._stable_before = False

    def bottom_height(self, pose: CubePose) -> float:
        """큐브 밑면의 작업면 위 높이 (m)."""
        return float(pose.center[2] - self.config.cube_half_size - self.config.surface_z)

    def update(self, cube_pose: CubePose, contacts: Contacts, gripper_open: bool,
               sim_time: float) -> SuccessStatus:
        """sim_time(물리 시간, 초)까지 진행한 상태로 판정을 갱신한다.

        gripper_open은 명령과 실측이 모두 개방일 때만 True로 넘긴다.
        """
        cfg = self.config
        dt = max(0.0, float(sim_time) - self._last_time)
        self._last_time = float(sim_time)

        if self.bottom_height(cube_pose) >= cfg.lift_min_height:
            self.lifted = True
        corners = cube_bottom_corners(cube_pose.center[:2], cube_pose.yaw, cfg.cube_half_size)
        bottom_inside = corners_inside_square(corners, cfg.goal_x, cfg.goal_y)
        supported = (abs(self.bottom_height(cube_pose)) <= cfg.resting_tolerance
                     and contacts.surface and cube_pose.tilt < cfg.max_resting_tilt)
        released = bool(gripper_open) and not contacts.any_jaw

        # PhaseController와 같은 규칙: 조건을 처음 관찰한 샘플 이전 구간은 소급해 세지 않는다.
        stable = self.lifted and bottom_inside and supported and released
        if not self.succeeded:
            if stable and self._stable_before:
                self.hold_elapsed_s += dt
            elif not stable:
                self.hold_elapsed_s = 0.0
        self._stable_before = stable
        hold_done = self.hold_elapsed_s >= cfg.hold_seconds - 1e-9
        within_limit = sim_time <= cfg.time_limit + 1e-9
        if hold_done and within_limit and not self.succeeded:
            self.succeeded = True
            self.success_time_s = float(sim_time)
        return SuccessStatus(
            lifted=self.lifted, bottom_inside=bottom_inside, supported=supported, released=released,
            hold_elapsed_s=self.hold_elapsed_s, success=self.succeeded,
            success_time_s=self.success_time_s,
            hold_after_time_limit=hold_done and not self.succeeded,
        )


# =====================================================================================
# 4. 시뮬 로봇 (MuJoCo)
# =====================================================================================
# 제어점은 `gripperframe` site. +X = 접근 방향, +Z = jaw가 닫히는 방향이므로 "jaw yaw"는
# gripperframe +Z를 base XY 평면에 투영한 각도다.
# SO-101은 작업 영역 끝(목표 X=0.39)에서 수직으로 내려볼 수 없어서 IK는 위치 XYZ와
# 접근축 pitch를 함께 풀고, 가능한 가장 작은 pitch를 찾는다 (시작 영역 대부분 0도,
# 먼 모서리 10도, 목표 30도).

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ROLL, GRIPPER = 4, 5
DOWN = np.array([0.0, 0.0, -1.0])


def wrap_angle(angle: float, period: float = 2.0 * np.pi) -> float:
    """[-period/2, period/2)로 감싼다."""
    return float((angle + 0.5 * period) % period - 0.5 * period)


def pitch_fallbacks(pitch: float, limit: float, step: float = 0.05) -> list[float]:
    """요청 기울기에서 가까운 순서(+, - 번갈아)의 대체 기울기. 시뮬·실물 IK가 같은 순서를 쓴다 (#73)."""
    out, k = [], 1
    while k * step <= limit + 1e-9:
        out += [pitch + k * step, pitch - k * step]
        k += 1
    return out


@dataclass(frozen=True)
class IKConfig:
    iterations: int = 40              # 1단계(위치 + 수직) 반복
    position_iterations: int = 15     # 2단계(위치만) 반복
    damping: float = 0.01
    orientation_weight: float = 0.05  # 수직에서 1 rad 기울기를 위치 몇 m로 볼지
    max_pitch_rad: float = 0.70       # 이보다 기울면 실패 (40도)
    max_position_error_m: float = 0.002
    # 실물처럼 pitch 하나로 모든 목표를 푸는 모드 (#16). 값은 실물 `real.tool_pitch_rad`와
    # 같은 정의: shoulder_lift + elbow_flex + wrist_flex (rad). 접근축이 수직 아래면 π/2,
    # 바깥으로 θ만큼 기울면 π/2 - θ. None이면 위치마다 가장 작은 기울기를 찾는다(기존 방식).
    fixed_joint_pitch_rad: float | None = None
    # 반경(base_link 원점에서 목표까지 XY 거리)에 따라 pitch를 선형 보간하는 모드.
    # {radius_m: [r0, r1, ...], joint_pitch_rad: [p0, p1, ...], height_slope_rad_per_m, reference_height_m}.
    # 범위 밖은 끝값. 실물 IK도
    # `solve(q, xyz, pitch, roll)`에 목표마다 다른 pitch를 줄 수 있어 같은 규칙을 쓸 수 있다.
    joint_pitch_schedule: dict | None = None
    joint_pitch_tolerance_rad: float = 0.01
    # full 모드(#73): 정책이 고른 기울기로 못 풀면 가장 가까운 풀리는 기울기로 푼다(±0.05 rad씩, 이 값까지).
    # 몸통 가까이에서 낮은 기울기는 기구학적으로 닿지 않아 첫 틱부터 IK 실패로 끝났다(12/18 영상 7~8번).
    # 실물 real.ik_pitch_fallback_rad와 같은 순서로 찾는다. 0이면 끔.
    pitch_fallback_rad: float = 0.0

    def joint_pitch_for(self, target_base_xyz) -> float | None:
        """이 목표에서 쓸 관절 합 pitch. 둘 다 없으면 None (가변 방식)."""
        if self.fixed_joint_pitch_rad is not None:
            return float(self.fixed_joint_pitch_rad)
        if self.joint_pitch_schedule:
            schedule = self.joint_pitch_schedule
            radius = float(np.hypot(target_base_xyz[0], target_base_xyz[1]))
            pitch = float(np.interp(radius, schedule["radius_m"], schedule["joint_pitch_rad"]))
            # 높을수록 더 기울여야 닿는다: reference_height_m보다 1 m 높으면 slope rad만큼 관절 합을 줄인다.
            slope = float(schedule.get("height_slope_rad_per_m", 0.0))
            return pitch - slope * (float(target_base_xyz[2]) - float(schedule.get("reference_height_m", 0.0)))
        return None

    @classmethod
    def from_dict(cls, data: dict | None) -> "IKConfig":
        return cls(**(data or {}))


@dataclass
class IKResult:
    joints: np.ndarray       # pan, lift, elbow, wrist_flex
    position_error: float    # m
    pitch: float             # rad, 접근축이 수직 아래에서 기운 각도
    ok: bool
    joint_pitch: float | None = None   # 기울기 고정 IK가 실제로 푼 관절 기울기 (대체 기울기면 요청과 다름)


class SimRobot:
    def __init__(self, model, data, ik: IKConfig | None = None) -> None:
        import mujoco

        self._mj = mujoco
        self.model, self.data = model, data
        self.ik_config = ik or IKConfig()
        self._ik_data = mujoco.MjData(model)

        def obj(kind, name):
            index = int(mujoco.mj_name2id(model, kind, name))
            if index < 0:
                raise ValueError(f"model has no {name!r}")
            return index

        joints = [obj(mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in joints])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in joints])
        self.ranges = model.jnt_range[joints].copy()
        self.actuators = np.array([obj(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINT_NAMES])
        self.pan_joint = joints[0]
        self.grip_site = obj(mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.base_site = obj(mujoco.mjtObj.mjOBJ_SITE, "baseframe")
        prefixes = ("fixed_jaw_collision", "moving_jaw_collision")
        self.jaw_geoms = {
            prefix: {i for i in range(model.ngeom)
                     if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(prefix)}
            for prefix in prefixes
        }

    # --- 좌표계 --------------------------------------------------------------------------
    def _base_rotation(self) -> np.ndarray:
        return self.data.site_xmat[self.base_site].reshape(3, 3)

    def base_to_world(self, point: np.ndarray) -> np.ndarray:
        return self.data.site_xpos[self.base_site] + self._base_rotation() @ np.asarray(point, dtype=np.float64)

    def world_to_base(self, point: np.ndarray) -> np.ndarray:
        return self._base_rotation().T @ (np.asarray(point, dtype=np.float64) - self.data.site_xpos[self.base_site])

    # --- 상태 ----------------------------------------------------------------------------
    def qpos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_adr].copy()

    def grip_position(self) -> np.ndarray:
        """gripperframe 위치 (base_link)."""
        return self.world_to_base(self.data.site_xpos[self.grip_site])

    def _grip_axes_base(self, data=None) -> np.ndarray:
        data = data or self.data
        return self._base_rotation().T @ data.site_xmat[self.grip_site].reshape(3, 3)

    def jaw_yaw(self) -> float:
        """jaw가 닫히는 축(gripperframe +Z)의 base 기준 yaw."""
        axis = self._grip_axes_base()[:, 2]
        return float(np.arctan2(axis[1], axis[0]))

    def gripper_angle(self) -> float:
        return float(self.data.qpos[self.qpos_adr[GRIPPER]])

    def set_pose(self, qpos: np.ndarray) -> None:
        """관절과 actuator 목표를 한 번에 맞춘다 (reset 전용)."""
        self.data.qpos[self.qpos_adr] = qpos
        self.data.qvel[self.dof_adr] = 0.0
        self.data.ctrl[self.actuators] = qpos

    def command(self, joints: np.ndarray) -> None:
        """6개 actuator의 위치 목표."""
        self.data.ctrl[self.actuators] = joints

    # --- IK ------------------------------------------------------------------------------
    def solve_ik(self, target_base_xyz: np.ndarray, roll: float,
                 seed: np.ndarray | None = None, joint_pitch: float | None = None) -> IKResult:
        """pan/lift/elbow/wrist_flex 4관절로 gripperframe 위치 XYZ를 푼다.

        관절 4개에 위치 식 3개라 자유도가 하나 남는다. 남는 자유도로 접근축을 가능하면
        수직 아래로 둔다. 1단계는 위치 + 수직(약한 가중치)을 함께 풀고, 2단계는 위치만 다시
        맞춘다. 관절 한계에 걸리는 곳(목표 X=0.39 등)에서는 접근축이 그만큼 기울어지는데,
        직전 해에서 이어서 풀기 때문에 기울기가 연속으로 변한다 (5도 단위로 끊어 고르면
        틱마다 관절이 0.15 rad씩 튀어 팔이 흔들렸다, #5).
        wrist_roll은 `roll`로 고정한다 (접근축을 중심으로 jaw를 돌린다).
        """
        cfg = self.ik_config
        target = self.base_to_world(target_base_xyz)
        down = self._base_rotation() @ DOWN
        start = self.data.qpos[self.qpos_adr[:4]].copy() if seed is None else np.asarray(seed)
        if joint_pitch is None:                  # full 모드는 정책이 고른 기울기를 준다 (#73)
            joint_pitch = cfg.joint_pitch_for(target_base_xyz)
        if joint_pitch is not None:
            result = self._solve_fixed_pitch(target, down, roll, start, joint_pitch)
            for candidate in pitch_fallbacks(joint_pitch, cfg.pitch_fallback_rad):
                if result.ok:
                    break
                result = self._solve_fixed_pitch(target, down, roll, start, candidate)
            return result
        joints = self._solve_pose(target, down, roll, start, cfg.orientation_weight, cfg.iterations)
        joints = self._solve_pose(target, down, roll, joints, 0.0, cfg.position_iterations)
        pos_err, pitch = self._pose_error(target, down)
        ok = pos_err <= cfg.max_position_error_m and pitch <= cfg.max_pitch_rad
        return IKResult(joints, pos_err, pitch, ok)

    def _solve_fixed_pitch(self, target_world: np.ndarray, down_world: np.ndarray, roll: float,
                           start: np.ndarray, joint_pitch: float) -> IKResult:
        """위치 XYZ + (lift + elbow + wrist_flex = joint_pitch) 4식을 관절 4개로 푼다 (실물 IK와 같은 조건)."""
        cfg = self.ik_config
        joints = self._solve_pose(target_world, down_world, roll, start, 0.0,
                                  cfg.iterations + cfg.position_iterations, joint_pitch=joint_pitch)
        pos_err, pitch = self._pose_error(target_world, down_world)
        pitch_err = abs(float(joints[1:4].sum()) - joint_pitch)
        ok = pos_err <= cfg.max_position_error_m and pitch_err <= cfg.joint_pitch_tolerance_rad
        return IKResult(joints, pos_err, pitch, ok, joint_pitch)

    def _solve_pose(self, target_world: np.ndarray, down_world: np.ndarray, roll: float,
                    start: np.ndarray, weight: float, iterations: int,
                    joint_pitch: float | None = None) -> np.ndarray:
        """gripperframe 위치(+ weight만큼 접근축 수직)에 대한 감쇠 최소제곱 IK.

        기구학만 필요하므로 mj_kinematics + mj_comPos를 쓴다 (충돌 계산 생략).
        결과 자세는 self._ik_data에 남는다.
        """
        mj, cfg = self._mj, self.ik_config
        m, d = self.model, self._ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.qpos_adr[:4]] = start
        d.qpos[self.qpos_adr[ROLL]] = roll
        dofs = self.dof_adr[:4]
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        for _ in range(iterations):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            e_pos = target_world - d.site_xpos[self.grip_site]
            if joint_pitch is not None:
                e_sum = joint_pitch - float(d.qpos[self.qpos_adr[1:4]].sum())
                if np.linalg.norm(e_pos) < 1e-4 and abs(e_sum) < 1e-4:
                    break
            elif weight == 0.0 and np.linalg.norm(e_pos) < 1e-4:
                break
            mj.mj_jacSite(m, d, jacp, jacr, self.grip_site)
            if joint_pitch is not None:
                # 관절 합 제약: d(sum)/dq = [0, 1, 1, 1]. 위치 1 m ~ 관절 합 1 rad 비중
                jac = np.vstack((jacp[:, dofs], np.array([[0.0, 1.0, 1.0, 1.0]])))
                err = np.concatenate((e_pos, [e_sum]))
            elif weight > 0.0:
                a = d.site_xmat[self.grip_site].reshape(3, 3)[:, 0]
                b = down_world                                   # np.cross보다 빠른 직접 계산
                e_rot = np.array((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))
                jac = np.vstack((jacp[:, dofs], weight * jacr[:, dofs]))
                err = np.concatenate((e_pos, weight * e_rot))
            else:
                jac, err = jacp[:, dofs], e_pos
            dq = jac.T @ np.linalg.solve(jac @ jac.T + cfg.damping ** 2 * np.eye(len(err)), err)
            before = d.qpos[self.qpos_adr[:4]].copy()
            q = np.clip(before + np.clip(dq, -0.12, 0.12), self.ranges[:4, 0], self.ranges[:4, 1])
            d.qpos[self.qpos_adr[:4]] = q
            if np.max(np.abs(q - before)) < 1e-5:          # 더 움직이지 않으면 수렴
                break
        return d.qpos[self.qpos_adr[:4]].copy()

    def _pose_error(self, target_world: np.ndarray, down_world: np.ndarray) -> tuple[float, float]:
        """_solve_pose 결과의 위치 오차(m)와 접근축 기울기(rad, 수직 아래 기준)."""
        d = self._ik_data
        self._mj.mj_kinematics(self.model, d)
        pos_err = float(np.linalg.norm(target_world - d.site_xpos[self.grip_site]))
        approach = d.site_xmat[self.grip_site].reshape(3, 3)[:, 0]
        return pos_err, float(np.arccos(np.clip(approach @ down_world, -1.0, 1.0)))

    # --- 손목 정렬 ------------------------------------------------------------------------
    def roll_to_align(self, desired_jaw_yaw: float, period: float = 0.5 * np.pi) -> float:
        """jaw 축을 `desired_jaw_yaw` (mod period)로 돌리는 wrist_roll 목표.

        큐브는 90도마다 대칭이라 가장 작은 보정은 ±45도 안에 있다. 접근축이 기울어 있으면
        roll과 jaw yaw가 1:1이 아니므로, 수치 미분으로 Newton 반복을 몇 번 한다(팔 관절은
        현재 값 고정). 관절 범위를 벗어나면 다른 대칭 해를 쓴다.
        """
        roll0 = float(self.data.qpos[self.qpos_adr[ROLL]])
        low, high = self.ranges[ROLL]
        best_roll, best_err = roll0, float("inf")
        for k in (0, -1, 1, -2, 2):
            roll = roll0
            target = None
            for _ in range(8):
                yaw = self._jaw_yaw_at(roll)
                if target is None:
                    target = yaw + wrap_angle(desired_jaw_yaw - yaw, period) + k * period
                err = wrap_angle(target - yaw)
                if abs(err) < 1e-4:
                    break
                slope = (self._jaw_yaw_at(roll + 1e-3) - yaw) / 1e-3
                if abs(slope) < 0.2:             # 이 자세에서는 roll이 jaw를 거의 못 돌림
                    break
                roll += float(np.clip(wrap_angle(err) / slope, -0.5, 0.5))
            err = abs(wrap_angle(desired_jaw_yaw - self._jaw_yaw_at(roll), period))
            if low <= roll <= high and err < best_err - 1e-6:
                best_roll, best_err = roll, err
            if best_err < 1e-3:
                break
        return best_roll

    def _jaw_yaw_at(self, roll: float) -> float:
        d = self._ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.qpos_adr[ROLL]] = roll
        self._mj.mj_kinematics(self.model, d)
        axis = self._grip_axes_base(d)[:, 2]
        return float(np.arctan2(axis[1], axis[0]))

    # --- 접촉 ----------------------------------------------------------------------------
    def jaw_contacts(self, geom_id: int) -> tuple[bool, bool]:
        """(고정 jaw 접촉, 움직이는 jaw 접촉) 여부."""
        fixed = moving = False
        for contact in self.data.contact[: self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if geom_id not in pair:
                continue
            other = (pair - {geom_id}).pop() if len(pair) == 2 else geom_id
            fixed |= other in self.jaw_geoms["fixed_jaw_collision"]
            moving |= other in self.jaw_geoms["moving_jaw_collision"]
        return fixed, moving


# =====================================================================================
# 5. 환경
# =====================================================================================


# 5-1. 관측 (실물 정책 실행에서도 같은 함수를 쓴다)
#   [0:8]  단계 one-hot (robot.control.Phase 순서)
#   [8:10] (현재 단계 목적지 XY − 잡는 중심 XY) / error_scale_m, [-1, 1]로 자름
#   [10:12] 직전에 실제로 채택된 XY 행동 (새 단계 진입 시 0)
#   손목 정책(g15_xy_phase8_prev2_yaw_v1, size 14, #71)은 PhaseController.yaw_features 2개를 더한다:
#   [12] 현재 손목 오프셋 / policy_yaw_scale_rad, [13] 규칙 닫힘축이 팔 수직 방향에서 벗어난 각 / (pi/2)

ENVIRONMENT_VERSION = "g15_pickplace_macro_v1"


OBSERVATION_CONTRACTS = {"g15_xy_phase8_prev2_v1": 12, "g15_xy_phase8_prev2_yaw_v1": 14,
                         "g15_full_v2": 24, "g15_full_v3": 29, "g15_full_v4": 31, "g15_full_v5": 32}   # full: 규칙 단계 없이 정책이 전부 (#73), PhaseController.full_observation


def build_observation(stage, goal_error_xy, previous_action_xy, config: dict, yaw_features=None) -> np.ndarray:
    obs_cfg = config["observation"]
    if (OBSERVATION_CONTRACTS.get(obs_cfg["version"]) != obs_cfg["size"]
            or tuple(obs_cfg["stage_order"]) != PHASE_NAMES):
        raise ValueError("unsupported observation contract")
    size = int(obs_cfg["size"])
    if (size == 14) != (float(config["control"].get("policy_yaw_scale_rad", 0.0) or 0.0) > 0.0):
        raise ValueError("observation size 14 needs control.policy_yaw_scale_rad > 0 (and 12 needs 0)")
    scale = np.asarray(obs_cfg["error_scale_m"], dtype=np.float64)
    if scale.shape not in ((), (2,)) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("error_scale_m must be a positive scalar or XY pair")
    error = np.asarray(goal_error_xy, dtype=np.float64)
    previous = np.asarray(previous_action_xy, dtype=np.float64)
    if error.shape != (2,) or previous.shape != (2,) or not np.isfinite([error, previous]).all():
        raise ValueError("expected finite XY error and previous action")
    observation = np.zeros(size, dtype=np.float32)
    observation[Phase(stage)] = 1.0
    observation[8:10] = np.clip(error / scale, -1.0, 1.0)
    observation[10:12] = np.clip(previous, -1.0, 1.0)
    if size == 14:
        extra = np.asarray((0.0, 0.0) if yaw_features is None else yaw_features, dtype=np.float64)
        if extra.shape != (2,) or not np.isfinite(extra).all():
            raise ValueError("expected two finite yaw features")
        observation[12:14] = np.clip(extra, -1.0, 1.0)
    return observation


# 5-2. PickPlaceEnv
#
# step(action) = "매크로 스텝":
#   1) 정책 행동으로 제어 1틱(policy_period_s = 0.05 s, 물리 25 step)을 진행한다.
#   2) 규칙 제어 구간에서는 행동 0으로 다음 틱을 진행한다.
#      기본 정책은 접근·운반, #62는 하강 정렬도 정책이 제어한다.
#   3) 정책 단계로 돌아오거나 회차가 끝나면 관측을 돌려준다. 그 사이 보상은 모두 더한다.
# 이렇게 하면 SAC가 받는 모든 전이가 "정책이 실제로 영향을 준 순간"이 되고, 성공 보너스가
# 마지막 운반 행동에 바로 연결된다. 물리 시간은 모든 틱에서 그대로 진행되므로 30초 규칙과
# 영상(틱마다 콜백으로 프레임 기록, 20 fps 실시간)에는 영향이 없다.
#
# 매 틱의 순서 (practice.md 9.4):
#   측정한 상태 → controller.update(state, action, dt) → 명령을 IK·관절 목표로 변환 →
#   물리 25 step → 다시 측정. dt는 직전 update 이후 실제로 진행한 data.time 차이다.


@dataclass(frozen=True)
class ObservationNoise:
    """비전 관측 오차 모사 (#7). 제어기·정책이 보는 큐브 위치·yaw에만 더하고 성공 판정은 참값.

    - cube_xy_bias_std_m: 회차마다 한 번 뽑는 XY 치우침 (보정 오차)
    - cube_xy_std_m:      틱마다 뽑는 XY 흔들림 (검출 지터)
    - cube_yaw_std_rad:   틱마다 뽑는 yaw 흔들림
    `training.observation_noise`에 두므로 실물 정책 설정 일치 검사(task·observation·control)와
    무관하고, 기본형·개선형은 같은 training 설정을 쓴다.
    """
    cube_xy_bias_std_m: float = 0.0
    cube_xy_std_m: float = 0.0
    cube_yaw_std_rad: float = 0.0

    @classmethod
    def from_config(cls, config: dict) -> "ObservationNoise":
        return cls(**{k: float(v) for k, v in ((config.get("training") or {}).get("observation_noise") or {}).items()})

    @property
    def enabled(self) -> bool:
        return any(v > 0.0 for v in (self.cube_xy_bias_std_m, self.cube_xy_std_m, self.cube_yaw_std_rad))


@dataclass(frozen=True)
class VisionTiming:
    """실물 탑뷰 비전의 시간 특성 (12/16 실물 로그, records/real_env_stats.py).

    - frame_period_s: 촬영 주기 (실측 17 Hz)
    - latency_s:      촬영→제어 수신 지연 [하한, 상한], 회차마다 뽑음 (실측 처리 55 ms, 수신 나이 중앙 91 ms)
    - dropout_prob:   프레임마다 검출이 끊기기 시작할 확률 [하한, 상한], 회차마다 뽑음
                      (실측 unreliable_face 짧은 끊김, 단계 시간의 5~16 %)
    - dropout_mean_s: 끊김 길이 평균 (지수분포, 실측 중앙 0.06 s)
    - occlusion:      그리퍼가 위에서 큐브를 가림 {probability, radius_m, height_m: [하한, 상한]}.
                      회차마다 probability로 켜고 높이를 뽑는다. 잡는 중심이 큐브에서 수평 radius_m 안,
                      큐브 윗면 + height_m 아래면 그 프레임은 안 들어온다 (실측 하강~운반 내내 가림 8 s 초과)
    끊기거나 가린 동안은 실물 runner(occlusion_hold_s)처럼 마지막으로 받은 관측을 계속 쓴다.
    """
    frame_period_s: float = 0.0
    latency_s: tuple = (0.0, 0.0)
    dropout_prob: tuple = (0.0, 0.0)
    dropout_mean_s: float = 0.0
    occlusion: dict | None = None

    @classmethod
    def from_config(cls, config: dict) -> "VisionTiming | None":
        raw = (config.get("training") or {}).get("vision")
        if not raw:
            return None
        known = {"frame_period_s", "latency_s", "dropout_prob", "dropout_mean_s", "occlusion"}
        if set(raw) - known:
            raise ConfigError(f"training.vision에 모르는 키: {sorted(set(raw) - known)}")
        pair = lambda v: (float(v[0]), float(v[1])) if isinstance(v, (list, tuple)) else (float(v), float(v))
        vision = cls(frame_period_s=float(raw.get("frame_period_s", 0.0)), latency_s=pair(raw.get("latency_s", 0.0)),
                     dropout_prob=pair(raw.get("dropout_prob", 0.0)), dropout_mean_s=float(raw.get("dropout_mean_s", 0.0)),
                     occlusion=dict(raw["occlusion"]) if raw.get("occlusion") else None)
        if vision.frame_period_s <= 0.0:
            raise ConfigError("training.vision.frame_period_s는 0보다 커야 한다")
        if not (0.0 <= vision.latency_s[0] <= vision.latency_s[1]) or not (0.0 <= vision.dropout_prob[0] <= vision.dropout_prob[1] < 1.0):
            raise ConfigError(f"training.vision 범위가 잘못됐다: {raw}")
        if vision.occlusion is not None and set(vision.occlusion) - {"probability", "radius_m", "height_m"}:
            raise ConfigError(f"training.vision.occlusion에 모르는 키: {vision.occlusion}")
        return vision


class PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config_path: str | Path = "config.yaml", render_mode: str | None = None, *,
                 variant: str = "baseline", config: dict | None = None) -> None:
        import mujoco                     # 환경을 만들 때만 시뮬레이터를 불러온다

        self._mj = mujoco
        self.config = config if config is not None else load_config(config_path)
        cfg = self.config
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"지원하지 않는 render_mode: {render_mode!r}")
        self.render_mode = render_mode
        self.variant = variant
        self.reward_config = RewardConfig.from_config(cfg, variant)
        self.success_config = SuccessConfig.from_config(cfg)
        self.observation_noise = ObservationNoise.from_config(cfg)
        self._noise_rng = None
        self._noise_bias = np.zeros(2)
        self.vision = VisionTiming.from_config(cfg)
        self._vision_rng = None
        self._frames: deque = deque()
        self._seen = None
        self.environment_version = ENVIRONMENT_VERSION
        self.observation_version = cfg["observation"]["version"]

        self.model = mujoco.MjModel.from_xml_path(str(resolve_path(cfg["model"]["scene"])))
        self.data = mujoco.MjData(self.model)
        # 마찰 도메인 랜덤화 (#56 6차). [하한, 상한]이면 reset마다 모든 geom 미끄럼 마찰에 같은 배율을 곱한다.
        # 기준값에서 곱하므로 누적되지 않는다. 기본 null(끔).
        self._base_friction = self.model.geom_friction[:, 0].copy()
        scale_range = (cfg.get("training") or {}).get("friction_scale_range")
        self.friction_scale_range = None
        if scale_range is not None:
            lo, hi = (float(v) for v in scale_range)
            if not 0.0 < lo <= hi:
                raise ConfigError(f"training.friction_scale_range는 0 < 하한 <= 상한이어야 한다: {scale_range}")
            self.friction_scale_range = (lo, hi)
        self.friction_scale = 1.0
        self.robot = SimRobot(self.model, self.data, IKConfig.from_dict(cfg["model"].get("ik")))
        self.frame_skip = int(round(float(cfg["control"]["policy_period_s"]) / self.model.opt.timestep))
        self.dt = self.frame_skip * self.model.opt.timestep

        name2id = lambda kind, name: int(mujoco.mj_name2id(self.model, kind, name))
        self.cube_body = name2id(mujoco.mjtObj.mjOBJ_BODY, "object_cube")
        self.cube_geom = name2id(mujoco.mjtObj.mjOBJ_GEOM, "object_cube_geom")
        joint = name2id(mujoco.mjtObj.mjOBJ_JOINT, "object_cube_free")
        self.cube_qpos = int(self.model.jnt_qposadr[joint])
        self.cube_dof = int(self.model.jnt_dofadr[joint])
        self.surface_geoms = {i for i in (name2id(mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("floor", "checker_surface"))
                              if i >= 0}

        self.full_policy = cfg["control"].get("policy_mode", "phases") == "full"
        self.action_size = 3 if float(cfg["control"].get("policy_yaw_scale_rad", 0.0) or 0.0) > 0.0 else 2
        if self.full_policy:
            self.action_size = 6
            obs_cfg = cfg["observation"]
            sizes = {"g15_full_v2": 24, "g15_full_v3": 29, "g15_full_v4": 31, "g15_full_v5": 32}
            if sizes.get(obs_cfg.get("version")) != int(obs_cfg.get("size", 0)):
                raise ConfigError("control.policy_mode full은 observation g15_full_v2(24) 또는 g15_full_v3(29)와 함께 쓴다")
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.action_size,), dtype=np.float32)
        size = int(cfg["observation"]["size"])
        low = np.concatenate([np.zeros(8), -np.ones(size - 8)]).astype(np.float32)
        if self.full_policy:
            low = -np.ones(size, dtype=np.float32)
        self.observation_space = gym.spaces.Box(low, np.ones(size, dtype=np.float32), dtype=np.float32)

        ctrl = cfg["control"]
        self.initial_qpos = np.asarray(cfg["model"]["initial_qpos"], dtype=np.float64)
        self.max_joint_delta = float(cfg["model"]["max_joint_delta_rad"])
        self.max_eef_step = float(cfg["model"]["max_eef_step_m"])
        self.grasp_center_offset = np.asarray(cfg["model"].get("grasp_center_offset_m", (0.0, 0.0, 0.0)))
        # 12/18: 실물 잡는 중심 실측이 12/16과 12/18에 12 mm 달랐다. 회차마다 제어기·정책이 보는 잡는 중심만
        # 집게 좌표계 축별 ±jitter 안에서 어긋나게 해, 보정값이 몇 mm 틀려도 버티게 학습한다.
        # 물리·보상·판정은 원래 잡는 중심을 쓴다. 없으면 끔.
        jitter = cfg.get("training", {}).get("grasp_center_jitter_m")
        self.grasp_center_jitter = None if jitter is None else np.asarray(jitter, dtype=np.float64)
        self._grasp_center_error = np.zeros(3)
        # 12/18 실물과 맞추기: 실물 Arm.target은 IK 해의 gripperframe 위치가 joints.yaml pose_range_limit
        # (X/Y/Z/RADIUS)를 벗어나면 예외로 회차를 끝낸다(예: Y_LIMIT 0.2). 시뮬 작업영역(y ±0.22)은 더 넓어
        # 정책이 실물에서 멈출 목표를 낼 수 있었다. 주면 같은 검사로 실패 종료한다. 없으면 끔.
        self.real_pose_limits = cfg.get("training", {}).get("real_pose_limits")
        self._pose_violation = ""
        # 실물 경로의 관절 움직임 (#68). 없으면(기존 정책 설정) 이전처럼 한 주기 동안 목표를 직선으로 옮긴다.
        #   joint_speed_limit_rad_s: week06 arm_driver max_vel_rad_s. 드라이버가 매 주기 목표를 이 속도로만 옮긴다.
        #   servo_accel_rad_s2 / servo_speed_rad_s: STS 서보가 받은 목표를 따라가는 가속도·속도 한도
        #   (드라이버 WRITE_ACCELERATION 50 ≈ 7.7 rad/s²). ROS 리허설에서 이것 없이는 운반이 실물보다 2~3배 빨랐다.
        speed = cfg["model"].get("joint_speed_limit_rad_s")
        self.joint_speed_limit = None if speed is None else np.asarray(speed, dtype=np.float64)
        if self.joint_speed_limit is not None and (self.joint_speed_limit.shape != (6,) or np.any(self.joint_speed_limit <= 0)):
            raise ConfigError(f"model.joint_speed_limit_rad_s는 양수 6개여야 한다: {speed}")
        accel = cfg["model"].get("servo_accel_rad_s2")
        self.servo_accel = None if accel is None else float(accel)
        self.servo_speed = float(cfg["model"].get("servo_speed_rad_s") or np.inf)
        if self.servo_accel is not None and self.servo_accel <= 0:
            raise ConfigError(f"model.servo_accel_rad_s2는 양수여야 한다: {accel}")
        # per_joint: 현재 week06 드라이버처럼 관절마다 따로 자른다(느린 관절이 뒤처져 경로가 휜다).
        # synchronized: 가장 많이 넘는 관절 비율로 6축을 같이 줄여 경로 방향을 유지한다.
        self.joint_speed_mode = str(cfg["model"].get("joint_speed_limit_mode") or "per_joint")
        if self.joint_speed_mode not in ("per_joint", "synchronized"):
            raise ConfigError(f"model.joint_speed_limit_mode는 per_joint 또는 synchronized: {self.joint_speed_mode}")
        self._driver_command = None
        self._servo_velocity = np.zeros(6)
        self.gripper_open_rad = float(ctrl["gripper_open_rad"])
        # 실물 서보 처짐·정체 (12/16 실물). STS P 게인이 낮아 중력 부하에서 손목이 5~9 mm 처지고
        # 작은 목표 이동에서 멈췄다(접근·운반 시간 초과 9/20). 시뮬 kp 998은 거의 처지지 않는다.
        #   kp_range: 회차마다 팔 5축 위치 게인을 이 범위에서 뽑는다 (kp 30~60이 실물 증상을 재현).
        #   lag_compensation: 실물 runner.compensate_lag와 같은 XYZ 적분 보정 {gain, limit_m, stall_m, decay}
        #   controller_tolerance_overrides: 실물 real.controller_tolerance_overrides와 같은 단계 전환 허용값
        servo = dict(cfg["model"].get("real_servo") or {})
        self.servo_kp_range = None if servo.get("kp_range") is None else tuple(float(v) for v in servo["kp_range"])
        self._base_kp = self.model.actuator_gainprm[self.robot.actuators[:5], 0].copy()
        lag = servo.get("lag_compensation") or {}
        self.lag_gain = float(lag.get("gain", 0.0))
        self.lag_limit = float(lag.get("limit_m", 0.012))
        self.lag_stall = float(lag.get("stall_m", 0.0005))
        self.lag_decay = float(lag.get("decay", 0.8))
        self.tolerance_overrides = dict(servo.get("controller_tolerance_overrides") or {})
        # 명령 전달 지연 (12/16 실물). 발행한 손목 목표를 실측 FK가 0.1~0.3 s(중앙 0.25 s) 늦게 따라갔다.
        # 서보 모델만으로는 시뮬 지연이 0.05 s라, 관절 목표를 회차마다 뽑은 틱 수만큼 늦게 보낸다 [하한, 상한].
        delay = servo.get("command_delay_ticks")
        self.command_delay_range = None if delay is None else (int(delay[0]), int(delay[1]))
        if self.command_delay_range is not None and not (0 <= self.command_delay_range[0] <= self.command_delay_range[1]):
            raise ConfigError(f"model.real_servo.command_delay_ticks: {delay}")
        self.command_delay = 0
        # 서보 1차 지연: 관절 목표를 시간상수 τ(회차마다 [하한, 상한]에서 뽑음)로 따라간다. 실물 STS는 P 게인이
        # 낮아 목표를 천천히 따라간다. 명령이 통째로 늦게 가는 command_delay_ticks보다 실물 발행 목표처럼 매끄럽다.
        lowpass = servo.get("command_lowpass_s")
        self.command_lowpass_range = None if lowpass is None else (float(lowpass[0]), float(lowpass[1]))
        if self.command_lowpass_range is not None and not (0.0 <= self.command_lowpass_range[0] <= self.command_lowpass_range[1]):
            raise ConfigError(f"model.real_servo.command_lowpass_s: {lowpass}")
        self.command_lowpass = 0.0
        self._planned = None
        self._command_queue: deque = deque()
        if set(self.tolerance_overrides) - {"z_tolerance_m", "xy_tolerance_m"}:
            raise ConfigError(f"model.real_servo.controller_tolerance_overrides: {self.tolerance_overrides}")
        self.servo_kp = None
        # 실물 시작 위치 랜덤화 (12/16 --from-current). 실물은 손으로 접어 둔 자세에서 손목만 정책 pitch로
        # 맞춰 시작해 잡는 중심이 x 0.16~0.26, y -0.12~0.01, z 0.07~0.08로 회차마다 달랐다. 시뮬은 늘
        # (0.229, 0, 0.034)에서 시작해 이런 큰 접근 오차를 본 적이 없다. {x_m, y_m, z_m: [하한, 상한]}
        start = cfg["model"].get("initial_grasp_center_range")
        self.initial_center_range = None if start is None else {k: tuple(float(v) for v in start[k]) for k in ("x_m", "y_m", "z_m")}
        # 실물 시작 자세는 손목 기울기도 회차마다 다르다(12/17). pitch_rad가 있으면 시작 기울기도 뽑는다 (#73).
        self.initial_pitch_range = None if start is None or "pitch_rad" not in start else tuple(float(v) for v in start["pitch_rad"])
        self._lag = np.zeros(3)
        self._lag_eef = None
        # 실물 self_align_grasp (12/16)를 시뮬에도 (없으면 끔). 방향은 control.grasp_axis_yaw_rad.
        self.self_align_grasp = bool(cfg["model"].get("self_align_grasp", False))
        self.self_align_heading = float(ctrl.get("grasp_axis_yaw_rad", 0.5 * np.pi))
        self.gripper_closed_rad = float(ctrl["gripper_closed_rad"])
        self.open_margin = 0.05                     # 이 범위 안이면 "실제로 열림"으로 측정
        self.max_ik_rejects = 20                    # 연속 IK 실패 20틱(1초)이면 ik_valid=False

        self._renderer = None
        self._tick_callbacks: list = []

    # ----------------------------------------------------------------------------- 측정
    def _grasp_center(self) -> np.ndarray:
        """잡는 중심(base_link). gripperframe에서 그리퍼 좌표계로 offset만큼 떨어진 점."""
        axes = self.robot._grip_axes_base()
        return self.robot.grip_position() + axes @ self.grasp_center_offset

    def _cube_pose(self) -> CubePose:
        center = self.robot.world_to_base(self.data.xpos[self.cube_body])
        quat = self.data.qpos[self.cube_qpos + 3:self.cube_qpos + 7]
        base_yaw = yaw_from_quaternion(quat) - float(np.arctan2(*self.robot._base_rotation()[1::-1, 0]))
        return CubePose(center=center, yaw=wrap_angle(base_yaw), tilt=tilt_from_quaternion(quat))

    def _contacts(self) -> Contacts:
        fixed, moving = self.robot.jaw_contacts(self.cube_geom)
        surface = False
        for contact in self.data.contact[: self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.cube_geom in pair and pair & self.surface_geoms:
                surface = True
                break
        return Contacts(fixed_jaw=bool(fixed), moving_jaw=bool(moving), surface=surface)

    def _measure(self) -> dict:
        """물리 상태에서 제어기·판정·info에 쓸 값을 한 번에 계산한다."""
        pose = self._cube_pose()
        contacts = self._contacts()
        angle = self.robot.gripper_angle()
        gripper_open = angle >= self.gripper_open_rad - self.open_margin
        # 잡힘: 양쪽 jaw가 모두 큐브에 닿고 그리퍼가 열린 상태가 아님 (명령만으로 판정하지 않음)
        grasped = contacts.fixed_jaw and contacts.moving_jaw and not gripper_open
        bottom = self._tracker.bottom_height(pose)
        status = self._tracker.update(pose, contacts, gripper_open, float(self.data.time))
        eef = self._grasp_center()
        eef_seen = eef + self.robot._grip_axes_base() @ self._grasp_center_error
        if not grasped and getattr(self, "_holding", False) and not gripper_open:
            # 잡은 뒤에는 실물(그리퍼 각이 잡힘 범위)처럼 본다: 큐브가 막아 그리퍼가 다 닫히지 않았고
            # 큐브가 잡는 중심 근처에 있으면 계속 잡힘. 접촉이 한 틱 끊길 때마다 놓침으로 끝나던 것을
            # 고친다(12/17: 놓침 판정 순간 큐브는 2~4 cm 공중, 잡는 중심에서 6~14 mm. 실물은 운반 중 놓친 적 없음).
            grasped = (angle > self.gripper_closed_rad + 0.05
                       and float(np.linalg.norm(pose.center - eef)) < 0.02)
        self._holding = bool(grasped)
        seen_xyz, seen_yaw = self._seen_cube(pose, eef)
        return {
            "seen_cube": (seen_xyz, seen_yaw),
            "pose": pose, "contacts": contacts, "gripper_angle": angle,
            "gripper_open": bool(gripper_open), "grasped": bool(grasped),
            "lifted_now": bool(grasped and bottom >= self.success_config.lift_min_height),
            "eef": eef, "jaw_yaw": self.robot.jaw_yaw(), "status": status,
            **({"eef_seen": eef_seen} if self.grasp_center_jitter is not None else {}),
        }

    def _noisy_cube(self, pose: CubePose) -> tuple[np.ndarray, float]:
        seen_xyz, seen_yaw = pose.center.copy(), float(pose.yaw)
        noise = self.observation_noise
        if noise.enabled:
            seen_xyz[:2] += self._noise_bias + self._noise_rng.normal(0.0, noise.cube_xy_std_m, 2)
            seen_yaw = wrap_angle(seen_yaw + float(self._noise_rng.normal(0.0, noise.cube_yaw_std_rad)))
        return seen_xyz, seen_yaw

    def _covered(self, pose: CubePose, eef: np.ndarray) -> bool:
        if self._occlusion_height is None:
            return False
        occ = self.vision.occlusion
        top = float(pose.center[2]) + 0.5 * float(self.config["task"]["cube_size_m"])
        near = float(np.linalg.norm(np.asarray(eef[:2]) - pose.center[:2])) < float(occ.get("radius_m", 0.03))
        return near and float(eef[2]) < top + self._occlusion_height

    def _seen_cube(self, pose: CubePose, eef: np.ndarray) -> tuple[np.ndarray, float]:
        """제어기·정책이 받는 큐브 관측. training.vision이 있으면 촬영 주기·지연·끊김·가림을 거친다."""
        if self.vision is None:
            return self._noisy_cube(pose)
        v, rng, now = self.vision, self._vision_rng, float(self.data.time)
        if self._seen is None:                       # 준비 완료 뒤 첫 관측을 받고 시작한다 (실물 runner와 같다)
            self._seen = self._noisy_cube(pose)
        while self._next_capture <= now + 1e-9:
            capture = self._next_capture
            self._next_capture += v.frame_period_s
            if capture < self._drop_until:
                continue
            if self._dropout_p > 0.0 and rng.random() < self._dropout_p:
                self._drop_until = capture + float(rng.exponential(max(v.dropout_mean_s, 1e-6)))
                continue
            if self._covered(pose, eef):
                continue
            self._frames.append((capture + self._latency, self._noisy_cube(pose)))
        while self._frames and self._frames[0][0] <= now + 1e-9:
            self._seen = self._frames.popleft()[1]
        return self._seen[0].copy(), self._seen[1]

    def _controller_state(self, m: dict) -> ControllerState:
        status = m["status"]
        cube_xyz, cube_yaw = np.asarray(m["seen_cube"][0], dtype=np.float64).copy(), float(m["seen_cube"][1])
        if self.self_align_grasp and self.controller.phase <= Phase.CLOSE:
            # 실물 robot.adapter.Arm.state의 self_align_grasp와 같다 (12/16 실물).
            # 손목은 늘 같은 가로 방향, 넓게 벌린 jaw가 닫히며 돌아간 큐브를 돌려 맞춘다.
            # 제어기에는 큐브가 jaw 축과 나란하다고 알리고, 돌아간 큐브가 축 방향으로 더 차지하는
            # 반폭만큼 고정 jaw에서 목표를 비킨다.
            axis = self.self_align_heading
            turn = float(np.remainder(cube_yaw - axis + np.pi / 4, np.pi / 2) - np.pi / 4)
            half = 0.5 * float(self.config["task"]["cube_size_m"])
            extra = half * (abs(np.cos(turn)) + abs(np.sin(turn))) - half
            cube_xyz[:2] += extra * np.array([np.cos(axis), np.sin(axis)])
            cube_yaw = float(np.remainder(axis + np.pi / 4, np.pi / 2) - np.pi / 4)
        return ControllerState(
            eef_position_m=tuple(float(v) for v in m.get("eef_seen", m["eef"])),
            cube_position_m=tuple(float(v) for v in cube_xyz),
            cube_yaw_rad=cube_yaw,
            gripper_yaw_rad=float(m["jaw_yaw"]),
            gripper_open=m["gripper_open"],
            grasped=m["grasped"],
            lifted=m["lifted_now"],
            # 제어기 단계 전환은 실물 robot.adapter.Arm.state와 같은 정의(열림 + 작업면 지지)를 쓴다 (#68).
            # jaw 접촉까지 보면 놓은 큐브에 고정 jaw가 기대 있는 동안 팔이 물러나지 못해 LOWER_RELEASE가
            # 시간 초과됐다(100만 Step 학습 실패 1위). 성공 판정(SuccessTracker)은 여전히 jaw 비접촉을 요구한다.
            released=bool(m["gripper_open"] and status.supported),
            supported=bool(status.supported),
            bottom_inside=bool(status.bottom_inside),
            valid=True,
            gripper_angle_rad=float(m["gripper_angle"]),
            tool_pitch_rad=float(self.robot.qpos()[1:4].sum()),
            tip_position_m=tuple(float(v) for v in self.robot.grip_position()),
            ik_valid=self._ik_reject_streak < self.max_ik_rejects,
        )

    # ----------------------------------------------------------------------------- reset
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)          # seed가 있으면 self.np_random을 다시 만든다
        options = options or {}
        self._holding = False
        task = self.config["task"]
        # 시작 배치는 이 3번의 추출로만 정한다 → 같은 seed면 기본형·개선형 배치가 같다.
        x = float(self.np_random.uniform(*task["spawn_x_m"]))
        y = float(self.np_random.uniform(*task["spawn_y_m"]))
        yaw = float(self.np_random.uniform(*task["spawn_yaw_rad"]))
        if "placement" in options:
            placement = options["placement"]
            x, y, yaw = float(placement["x_m"]), float(placement["y_m"]), float(placement["yaw_rad"])
        noise = self.observation_noise
        if noise.enabled:
            # 노이즈는 배치 3번 추출 뒤 별도 RNG로 → 같은 seed면 배치는 노이즈 유무와 무관하게 같다.
            self._noise_rng = np.random.default_rng(int(self.np_random.integers(2 ** 63 - 1)))
            self._noise_bias = self._noise_rng.normal(0.0, noise.cube_xy_bias_std_m, 2)
        if self.friction_scale_range is not None:
            # 배치·노이즈 추출 뒤에 뽑는다 → 같은 seed면 배치와 노이즈는 랜덤화 유무와 무관하게 같다.
            self.friction_scale = float(self.np_random.uniform(*self.friction_scale_range))
            self.model.geom_friction[:, 0] = self._base_friction * self.friction_scale
        if self.servo_kp_range is not None:
            # 배치·노이즈·마찰 추출 뒤에 뽑는다 → 같은 seed면 배치는 랜덤화 유무와 무관하게 같다.
            self.servo_kp = float(self.np_random.uniform(*self.servo_kp_range))
            for a in self.robot.actuators[:5]:
                self.model.actuator_gainprm[a, 0] = self.servo_kp
                self.model.actuator_biasprm[a, 1] = -self.servo_kp
        self._lag = np.zeros(3)
        self._lag_eef = None

        mj = self._mj
        mj.mj_resetData(self.model, self.data)
        self.robot.set_pose(self.initial_qpos)
        if self.initial_center_range is not None:
            # 배치·노이즈·마찰·kp 추출 뒤에 뽑는다 → 같은 seed면 배치는 랜덤화 유무와 무관하게 같다.
            r = self.initial_center_range
            goal = np.array([self.np_random.uniform(*r["x_m"]), self.np_random.uniform(*r["y_m"]),
                             self.np_random.uniform(*r["z_m"])])
            pitch = None if self.initial_pitch_range is None else float(self.np_random.uniform(*self.initial_pitch_range))
            # 12/18 실물: 조교가 몸통 가까이 낮게(z 0.01~0.05) 시작시키기도 한다. 낮은 시작은 큐브 위만 피한다
            # (집게가 큐브를 뚫고 시작할 수는 없다). 추출 횟수는 그대로라 같은 seed의 배치는 바뀌지 않는다.
            if goal[2] < 0.06 and float(np.hypot(goal[0] - x, goal[1] - y)) < 0.08:
                goal[2] = 0.06
            self._start_from(goal, pitch)
        if self.vision is not None or self.command_delay_range is not None or self.command_lowpass_range is not None:
            # 시작 자세 추출 뒤 별도 RNG → 같은 seed면 배치·노이즈·마찰·시작 자세는 이 설정과 무관하게 같다.
            self._vision_rng = np.random.default_rng(int(self.np_random.integers(2 ** 63 - 1)))
        if self.grasp_center_jitter is not None:
            # 시작 자세 추출 뒤 → 같은 seed면 배치·시작 자세는 이 설정과 무관하게 같다.
            self._grasp_center_error = self.np_random.uniform(-self.grasp_center_jitter, self.grasp_center_jitter)
        if self.command_delay_range is not None:
            self.command_delay = int(self._vision_rng.integers(self.command_delay_range[0], self.command_delay_range[1] + 1))
        if self.command_lowpass_range is not None:
            self.command_lowpass = float(self._vision_rng.uniform(*self.command_lowpass_range))
        self._planned = None
        self._command_queue = deque()
        self._seen = None
        self._frames = deque()
        if self.vision is not None:
            v, rng = self.vision, self._vision_rng
            self._latency = float(rng.uniform(*v.latency_s))
            self._dropout_p = float(rng.uniform(*v.dropout_prob))
            self._drop_until = -1.0
            self._next_capture = float(rng.uniform(0.0, v.frame_period_s))
            occ = v.occlusion
            self._occlusion_height = None
            if occ and rng.random() < float(occ.get("probability", 1.0)):
                h = occ.get("height_m", 0.04)
                self._occlusion_height = float(rng.uniform(*h)) if isinstance(h, (list, tuple)) else float(h)
        self._driver_command = self.data.ctrl[self.robot.actuators].copy()
        self._servo_velocity = np.zeros(6)
        self._grasp_sample: float | None = None
        mj.mj_forward(self.model, self.data)
        center_base = np.array([x, y, self.success_config.surface_z + self.success_config.cube_half_size + 2e-4])
        center_world = self.robot.base_to_world(center_base)
        base_yaw = float(np.arctan2(*self.robot._base_rotation()[1::-1, 0]))
        world_yaw = yaw + base_yaw
        self.data.qpos[self.cube_qpos:self.cube_qpos + 3] = center_world
        self.data.qpos[self.cube_qpos + 3:self.cube_qpos + 7] = [np.cos(world_yaw / 2), 0, 0, np.sin(world_yaw / 2)]
        self.data.qvel[self.cube_dof:self.cube_dof + 6] = 0.0
        mj.mj_forward(self.model, self.data)
        self._check_initial_penetration(x, y, yaw)
        self.data.time = 0.0

        self.initial_placement = (x, y, yaw)
        self._tracker = SuccessTracker(self.success_config)
        if self.tolerance_overrides:
            self.controller = PhaseController({**self.config, "control": {**self.config["control"], **self.tolerance_overrides}})
        else:
            self.controller = PhaseController(self.config)
        self._ik_reject_streak = 0
        self._ik_reject_count = 0
        self._pose_violation = ""
        self._last_update_time = 0.0
        self._action_changes: list[float] = []
        self._stage_entry = {"APPROACH": 0.0}
        self._bonus_phases: set = set()      # full 모드: 단계 첫 진입에만 보너스 (열고 닫기 반복으로 못 모으게)
        self._ticks = 0
        self._done = False
        self._termination_reason = ""
        self._success = False
        self._last_action = np.zeros(2)
        self._last_previous_action = np.zeros(2)
        self._last_terms = {k: 0.0 for k in ("progress", "phase", "success", "failure", "action_change",
                                             "grasp_center", "place_center", "cube_push", "grasp_quality", "grasp_pitch", "release", "drag", "jaw_hit", "time", "grasp_align", "pitch_reach")}
        self._last_ik_rejected = False
        self._measured = self._measure()
        self._emit_tick()
        return self._observation(), self._info()

    def _start_from(self, centre: np.ndarray, pitch: float | None = None) -> bool:
        """잡는 중심이 centre에 오도록 팔 4축을 IK로 맞춘다(roll·그리퍼는 초기값). 못 풀면 초기 자세 유지."""
        mj = self._mj
        pose = self.initial_qpos.copy()
        for _ in range(3):                     # 잡는 중심 offset은 손목 방향에 따라 조금 달라 두 번 더 맞춘다
            self.robot.set_pose(pose)
            mj.mj_forward(self.model, self.data)
            offset = self._grasp_center() - self.robot.grip_position()
            result = self.robot.solve_ik(centre - offset, float(pose[ROLL]), seed=pose[:4], joint_pitch=pitch)
            if not result.ok:
                self.robot.set_pose(self.initial_qpos)
                mj.mj_forward(self.model, self.data)
                return False
            pose[:4] = result.joints
        self.robot.set_pose(pose)
        mj.mj_forward(self.model, self.data)
        return True

    def _check_initial_penetration(self, x: float, y: float, yaw: float) -> None:
        """불가능한 초기 침투 상태면 오류. 어려운 공식 배치를 다시 뽑는 일은 하지 않는다."""
        for contact in self.data.contact[: self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.cube_geom not in pair:
                continue
            other = (pair - {self.cube_geom}).pop() if len(pair) == 2 else self.cube_geom
            if other not in self.surface_geoms or contact.dist < -5e-4:
                name = self._mj.mj_id2name(self.model, self._mj.mjtObj.mjOBJ_GEOM, other)
                raise RuntimeError(f"초기 배치 침투: cube vs {name} (x={x:.4f}, y={y:.4f}, yaw={yaw:.3f}, "
                                   f"dist={contact.dist:.5f})")

    # ----------------------------------------------------------------------------- step
    def step(self, action):
        if self._done:
            raise RuntimeError("회차가 끝났다. reset()을 먼저 호출한다.")
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(self.action_size), -1.0, 1.0)
        total = 0.0
        terms_sum = {k: 0.0 for k in self._last_terms}
        while True:
            reward, terms = self._tick(action)
            total += reward
            for key, value in terms.items():
                terms_sum[key] += value
            if self._done or self.controller.policy_active:
                break
            action = np.zeros(self.action_size)  # 규칙 단계: 정책 행동을 쓰지 않는다
        self._last_terms = terms_sum
        terminated = self._done and self._termination_reason != "time_limit"
        truncated = self._done and self._termination_reason == "time_limit"
        return self._observation(), float(total), bool(terminated), bool(truncated), self._info()

    def _tick(self, action: np.ndarray) -> tuple[float, dict]:
        m = self._measured
        state = self._controller_state(m)
        if self.controller.phase == Phase.CLOSE:
            # 실물 runner와 같다: 닫히는 중에 양쪽 jaw가 닿는 순간 들어 올리면 큐브가 기울어 빠진다.
            # 다음 제어 주기에서 그리퍼 각이 엔코더 한 칸 안으로 멈춘 것을 확인한 뒤에 잡힘으로 본다.
            angle = float(m["gripper_angle"])
            previous = self._grasp_sample
            settled = state.grasped and previous is not None and abs(angle - previous) <= _ENCODER_TICK_RAD
            self._grasp_sample = angle if state.grasped else None
            state = replace(state, grasped=bool(settled))
        previous_action = np.asarray(self.controller.previous_action_xy, dtype=np.float64)
        phase_before = self.controller.phase
        dt = float(self.data.time) - self._last_update_time
        self._last_update_time = float(self.data.time)
        command, phase = self.controller.update(state, tuple(action), dt)
        if phase != phase_before:
            self._stage_entry.setdefault(phase.name, float(self.data.time))

        if command.done:
            # 종료 관측도 update로 처리한다. 종료 명령이면 물리를 더 진행하지 않는다.
            return self._finish(command.reason, command.success, m, m, previous_action, command)

        if self.full_policy:
            destination = np.asarray(self.controller.goal_xyz(state), dtype=np.float64)
        else:
            destination = np.asarray(self.controller.goal_xy(state), dtype=np.float64)
        d_before = float(np.linalg.norm(destination - m["eef"][:destination.size]))
        before = self.data.ctrl[self.robot.actuators].copy()
        self._apply_command(command, m)
        target = self.data.ctrl[self.robot.actuators].copy()
        if self.command_delay > 0:
            # 계획한 목표는 그대로 이어 가고(IK 시작값), 서보에는 command_delay 틱 전 목표를 보낸다.
            self._planned = target.copy()
            self._command_queue.append(target)
            target = self._command_queue.popleft() if len(self._command_queue) > self.command_delay else before.copy()
        if self.command_lowpass > 0.0:
            if self._planned is None or self.command_delay == 0:
                self._planned = target.copy()
            # 팔 5축만 늦춘다. 그리퍼까지 늦추면 천천히 닫히는 각을 "멈춤"으로 보고 덜 쥔 채 들어 올린다.
            alpha = min(1.0, self.dt / self.command_lowpass)
            target = target.copy()
            target[:5] = before[:5] + (target[:5] - before[:5]) * alpha
        # 관절 목표를 한 주기(0.05 s) 동안 직선으로 옮긴다. 한 번에 바꾸면 서보 토크(±3.35 Nm)가
        # 포화돼 팔이 출렁인다. 실물 서보도 목표를 받은 뒤 속도 제한으로 따라간다.
        if self.joint_speed_limit is None and self.servo_accel is None:
            for i in range(1, self.frame_skip + 1):
                self.data.ctrl[self.robot.actuators] = before + (target - before) * (i / self.frame_skip)
                self._mj.mj_step(self.model, self.data)
        else:
            self.data.ctrl[self.robot.actuators] = before
            for _ in range(self.frame_skip):
                self.data.ctrl[self.robot.actuators] = self._joint_motion(target)
                self._mj.mj_step(self.model, self.data)
        # mj_step 뒤의 site 위치·접촉은 마지막 스텝 시작 때 값이다(2 ms 늦음, 최대 0.8 mm).
        # 실물은 현재 관절값의 FK를 쓰므로 측정 전에 현재 상태로 다시 계산한다 (#18).
        self._mj.mj_forward(self.model, self.data)
        self._ticks += 1
        after = self._measure()
        self._measured = after

        reason = self._physical_failure(after)
        if reason:
            return self._finish(reason, False, m, after, previous_action, command, destination, d_before)
        applied = np.asarray(command.applied_action_xy, dtype=np.float64)
        if command.policy_used:
            self._action_changes.append(action_change(applied, previous_action))
        step = RewardStep(d_before, float(np.linalg.norm(destination - after["eef"][:destination.size])), True,
                          applied, previous_action, bool(command.policy_used), False, False)
        if not command.policy_used:
            step.d_after = step.d_before     # 진행 보상은 정책 틱에서만 준다
        if self.full_policy and phase_before == Phase.CLOSE and phase == Phase.CLOSE:
            # 닫은 채로 큐브에 다가가도 잡을 수 없다. 닫힌 동안 접근 진행 보상을 주면 일찍 닫고
            # 다가가는 쪽으로 배웠다(7만 5천 Step, 대부분 CLOSE 시간 초과). 열고 다가가야 점수 (#73).
            step.d_after = step.d_before
        # 정책 단계 하나를 끝내고 다음 단계로 넘어간 틱. 기본(접근·운반)에서는 기존과 같고,
        # 하강도 정책이면 접근→하강, 하강→닫기에서 각각 준다 (#56).
        first = phase != phase_before and phase not in self._bonus_phases
        if self.full_policy:
            # 정책이 모든 단계를 정하므로 단계마다 처음 들어갈 때만 보너스. 다시 잡기는 허용하되 보상은 한 번.
            # 닫기·놓기 "명령"만으로 들어가는 단계(CLOSE, LOWER_RELEASE)에는 주지 않는다. 주면 시작하자마자
            # 닫고 버티는 쪽으로 배웠다(10만 Step 3개 run 모두 CLOSE 시간 초과). 잡힘·들림·놓임에만 준다.
            step.phase_done = first and phase in (Phase.LIFT, Phase.TRANSPORT)
            radius = self.reward_config.grasp_valid_radius_m
            centred = radius <= 0.0 or float(np.linalg.norm(after["pose"].center - after["eef"])) <= radius
            if phase in (Phase.LIFT, Phase.TRANSPORT) and not centred:
                step.phase_done = False          # 가짜 잡힘: 보너스 없고, 첫 진입 기회도 남겨 둔다
                first = False
            if (phase_before == Phase.TRANSPORT and phase == Phase.TRANSPORT and after["contacts"].surface
                    and float(np.linalg.norm(after["pose"].center[:2] - m["pose"].center[:2])) > 5e-4
                    and not (self.reward_config.drag_free_inside_goal
                             and self._controller_state(m).bottom_inside
                             and self._controller_state(after).bottom_inside)):
                step.dragging = True
            if (self.reward_config.drag_in_hold and phase_before == Phase.HOLD and phase == Phase.HOLD
                    and after["contacts"].any_jaw
                    and float(np.linalg.norm(after["pose"].center[:2] - m["pose"].center[:2])) > 5e-4):
                step.dragging = True
            if phase_before == Phase.APPROACH and phase == Phase.APPROACH and after["contacts"].any_jaw:
                step.jaw_hit = True
            step.pitch_fallback_rad = float(getattr(self, "_last_pitch_fallback", 0.0))
            if phase == Phase.CLOSE and phase_before == Phase.APPROACH:
                step.close_misalign_rad = abs(float(wrap_angle(m["pose"].yaw - m["jaw_yaw"], 0.5 * np.pi)))
            if phase == Phase.LOWER_RELEASE and phase_before in (Phase.LIFT, Phase.TRANSPORT):
                step.release_drop_m = max(0.0, float(self._tracker.bottom_height(m["pose"])))
            if phase == Phase.HOLD and phase_before != Phase.HOLD:
                step.released_outside = not bool(self._controller_state(after).bottom_inside)
            if first and phase == Phase.HOLD:
                # 놓기 보너스는 큐브 바닥이 목표 안에 놓였을 때만. 어디서든 놓으면 주니 목표 3~5 cm 앞에서
                # 일찍 놓는 쪽으로 배웠다(15만 Step, 실패 대부분 HOLD 시간 초과, #73).
                step.phase_done = bool(self._controller_state(after).bottom_inside)
            if first:
                self._bonus_phases.add(phase)
            if first and phase == Phase.CLOSE:
                # full 모드는 높이도 정책이 정하므로 3D 거리: 잡는 중심과 (큐브 xy, 잡는 높이).
                # xy만 보니 큐브 위 1~2 cm 높이에서 닫아 집게 끝으로 잡고 놓쳤다(7만 5천 Step, #73).
                aim = np.array([*m["pose"].center[:2], self.controller.config.grasp_height_m])
                step.grasp_offset_m = float(np.linalg.norm(aim - m["eef"]))
            if first and phase == Phase.LIFT:
                step.grasp_pitch_rad = float(self.robot.qpos()[1:4].sum())
            if first and phase == Phase.HOLD:
                goal = np.asarray(self.config["task"]["goal_center_xy_m"], dtype=np.float64)
                step.place_offset_m = float(np.linalg.norm(after["pose"].center[:2] - goal))
        else:
            step.phase_done = phase != phase_before and phase_before in self.controller.config.policy_phases
        if not self.full_policy and phase_before == Phase.ALIGN_DESCEND and phase == Phase.CLOSE:
            # 닫기를 결정한 측정(m)에서 잡는 중심과 실제 큐브 중심(참값)의 수평 거리
            step.grasp_offset_m = float(np.linalg.norm(m["pose"].center[:2] - m["eef"][:2]))
        if phase_before in (Phase.APPROACH, Phase.ALIGN_DESCEND):
            step.cube_push_m = float(np.linalg.norm(after["pose"].center[:2] - m["pose"].center[:2]))
        if phase_before == Phase.CLOSE:
            step.close_push_m = float(np.linalg.norm(after["pose"].center[:2] - m["pose"].center[:2]))
            step.close_turn_rad = abs(float(
                np.remainder(after["pose"].yaw - m["pose"].yaw + np.pi / 4, np.pi / 2) - np.pi / 4))
        if phase_before in (Phase.LIFT, Phase.TRANSPORT) and phase in (Phase.LIFT, Phase.TRANSPORT):
            step.grasp_slip_m = float(np.linalg.norm((after["pose"].center - after["eef"]) - (m["pose"].center - m["eef"])))
        if not self.full_policy and phase_before == Phase.LOWER_RELEASE and phase == Phase.RETREAT:
            goal = np.asarray(self.config["task"]["goal_center_xy_m"], dtype=np.float64)
            step.place_offset_m = float(np.linalg.norm(after["pose"].center[:2] - goal))
        reward, terms = compute_reward(step, self.reward_config)
        self._record(applied, previous_action, terms)
        return reward, terms

    def _finish(self, reason, success, m_before, m_after, previous_action, command,
                destination=None, d_before=0.0):
        self._done = True
        self._success = bool(success)
        self._termination_reason = reason
        failure = (not success) and reason != "time_limit"
        d_after = d_before if destination is None else float(np.linalg.norm(destination - m_after["eef"][:destination.size]))
        step = RewardStep(d_before, d_after, destination is not None,
                          np.asarray(command.applied_action_xy, dtype=np.float64), previous_action,
                          bool(command.policy_used), bool(success), failure)
        reward, terms = compute_reward(step, self.reward_config)
        self._record(np.asarray(command.applied_action_xy, dtype=np.float64), previous_action, terms)
        return reward, terms

    def _record(self, applied, previous_action, terms) -> None:
        self._last_action = applied
        self._last_previous_action = previous_action
        self._last_terms = terms
        self._emit_tick()

    def _check_real_pose(self, joints: np.ndarray, roll: float) -> str:
        """실물 cartesian.check_workspace와 같은 검사(gripperframe 위치·반경). 벗어나면 이유 문자열."""
        from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix
        x, y, z = forward_matrix(np.concatenate([np.asarray(joints[:4], dtype=np.float64), [roll]]))[:3, 3]
        for key, val in (("X_LIMIT", x), ("Y_LIMIT", y), ("Z_LIMIT", z), ("RADIUS_LIMIT", float(np.hypot(x, y)))):
            lim = self.real_pose_limits.get(key)
            if lim is not None and not (float(lim[0]) <= float(val) <= float(lim[1])):
                return "pose_limit:" + key
        return ""

    def _physical_failure(self, m: dict) -> str:
        """물체가 작업영역을 벗어나거나 떨어지면 복구 불가능한 실패로 종료한다."""
        if self._pose_violation:
            return self._pose_violation
        x, y, z = m["pose"].center
        if not (0.10 <= x <= 0.55 and -0.25 <= y <= 0.25):
            return "cube_out_of_workspace"
        if z < self.success_config.surface_z - 0.02:
            return "cube_fell"
        return ""

    def _joint_motion(self, target: np.ndarray) -> np.ndarray:
        """물리 한 스텝 동안 실물 드라이버·서보처럼 관절 명령을 옮긴다 (#68)."""
        dt = float(self.model.opt.timestep)
        if self.joint_speed_limit is None:
            self._driver_command = target.copy()
        else:
            # arm_driver._control_step: 관절마다 max_vel × dt 이하로 목표 쪽으로 옮긴다.
            limit = self.joint_speed_limit * dt
            error = target - self._driver_command
            if self.joint_speed_mode == "synchronized":
                ratio = float(np.max(np.abs(error) / limit))
                self._driver_command = self._driver_command + (error / ratio if ratio > 1.0 else error)
            else:
                self._driver_command = self._driver_command + np.clip(error, -limit, limit)
        ctrl = self.data.ctrl[self.robot.actuators].copy()
        if self.servo_accel is None:
            return self._driver_command.copy()
        error = self._driver_command - ctrl
        # 남은 거리에서 멈출 수 있는 속도 이하로, 가속도 제한 안에서 속도를 바꾼다 (ROS 리허설 서보 모델과 같다).
        stop_v = np.sign(error) * np.minimum(self.servo_speed, np.sqrt(2.0 * self.servo_accel * np.abs(error)))
        self._servo_velocity += np.clip(stop_v - self._servo_velocity, -self.servo_accel * dt, self.servo_accel * dt)
        step = self._servo_velocity * dt
        step = np.where(np.abs(step) > np.abs(error), error, step)
        return ctrl + step

    def _apply_command(self, command, m: dict) -> None:
        """ControlCommand(잡는 중심 목표·잡는 방향·개방 여부) → 6관절 위치 목표."""
        q = self.robot.qpos()
        # 관절 목표는 직전 목표에서 이어서 만든다. 측정 관절은 중력·관성으로 목표보다 늦게
        # 따라오므로, 측정값에서 IK를 풀면 목표가 틱마다 흔들린다 (#5 운반 중 진동).
        previous = (self.data.ctrl[self.robot.actuators[:4]] if self._planned is None else self._planned[:4]).copy()
        offset = m.get("eef_seen", m["eef"]) - self.robot.grip_position()   # 제어기가 아는 잡는 중심 - gripperframe
        grip = self.robot.grip_position()
        target = np.asarray(command.target_position_m, dtype=np.float64) - offset
        if self.lag_gain > 0.0:
            # 실물 runner.compensate_lag: 손목이 멈춘 동안만 목표-실측 차이를 누적, 움직이면 감쇠
            here = np.asarray(m.get("eef_seen", m["eef"]), dtype=np.float64)
            moved = None if self._lag_eef is None else float(np.linalg.norm(here - self._lag_eef))
            self._lag_eef = here.copy()
            if moved is not None and moved < self.lag_stall:
                gap = np.asarray(command.target_position_m, dtype=np.float64) - here
                self._lag = np.clip(self._lag + self.lag_gain * gap, -self.lag_limit, self.lag_limit)
            else:
                self._lag *= self.lag_decay
            target = target + self._lag
        # 한 주기에 잡는 중심이 움직이는 거리를 제한한다. 제한이 없으면 LIFT·내려놓기에서
        # 50 mm를 0.05 s에 내려가 큐브를 작업면에 박는다 (#5).
        step = target - grip
        length = float(np.linalg.norm(step))
        if length > self.max_eef_step:
            target = grip + step * (self.max_eef_step / length)
        roll = self.robot.roll_to_align(float(command.grasp_yaw_rad), float(command.grasp_yaw_period_rad))
        roll = q[ROLL] + np.clip(roll - q[ROLL], -self.max_joint_delta, self.max_joint_delta)

        joints = None
        self._last_pitch_fallback = 0.0
        for scale in (1.0, 0.5, 0.25, 0.125):                    # 11주차 IK 재시도 방식
            result = self.robot.solve_ik(grip + scale * (target - grip), roll, seed=previous,
                                         joint_pitch=getattr(command, "pitch_rad", None))
            if result.ok:
                joints = previous + np.clip(result.joints - previous, -self.max_joint_delta, self.max_joint_delta)
                if self.real_pose_limits and not self._pose_violation:
                    self._pose_violation = self._check_real_pose(result.joints, roll)
                requested = getattr(command, "pitch_rad", None)
                if requested is not None and result.joint_pitch is not None:
                    self._last_pitch_fallback = abs(float(result.joint_pitch) - float(requested))
                break
        self._last_ik_rejected = joints is None
        if joints is None:
            self._ik_reject_streak += 1
            self._ik_reject_count += 1
            joints = previous                                          # 직전 목표 유지
        else:
            self._ik_reject_streak = 0
        gripper = self.gripper_open_rad if command.gripper_open else self.gripper_closed_rad
        self.robot.command(np.concatenate([joints, [roll, gripper]]))

    # ----------------------------------------------------------------------------- 출력
    def _observation(self) -> np.ndarray:
        state = self._controller_state(self._measured)
        if self.full_policy:
            return np.asarray(self.controller.full_observation(state, self.config["observation"]["error_scale_m"],
                                                               self.config["observation"]["version"]),
                              dtype=np.float32)
        goal = self.controller.goal_xy(state)
        if goal is None:
            goal = state.eef_position_m[:2]
        error = np.asarray(goal, dtype=np.float64) - self._measured["eef"][:2]
        return build_observation(self.controller.phase, error, self.controller.previous_action_xy, self.config,
                                 self.controller.yaw_features(state))

    def _info(self) -> dict:
        m = self._measured
        status = m["status"]
        x, y, yaw = self.initial_placement
        return {
            "stage": self.controller.phase.name,
            "elapsed_s": float(self.data.time),
            "success": self._success,
            "is_success": self._success,
            "termination_reason": self._termination_reason,
            "initial_x_m": x, "initial_y_m": y, "initial_yaw_rad": yaw,
            "cube_position_m": m["pose"].center.tolist(),
            "cube_yaw_rad": float(m["pose"].yaw),
            "eef_position_m": m["eef"].tolist(),
            "lifted": bool(status.lifted),
            "released": bool(status.released),
            "bottom_inside": bool(status.bottom_inside),
            "supported": bool(status.supported),
            "hold_elapsed_s": float(self.controller.hold_elapsed_s),
            "action_xy": self._last_action.tolist(),
            "previous_action_xy": self._last_previous_action.tolist(),
            "reward_terms": dict(self._last_terms),
            "ik_rejected": bool(self._last_ik_rejected),
            "ik_reject_count": int(self._ik_reject_count),
            "mean_action_change": float(np.mean(self._action_changes)) if self._action_changes else 0.0,
            "stage_entry_times_s": dict(self._stage_entry),
            "grasped": m["grasped"],
            "gripper_angle_rad": float(m["gripper_angle"]),
            "environment_version": self.environment_version,
            "observation_version": self.observation_version,
            "ticks": self._ticks,
        }

    def add_tick_callback(self, callback) -> None:
        """틱(0.05 s)마다 호출할 함수. 영상·Step 로그용. reset 직후에도 한 번 호출된다."""
        self._tick_callbacks.append(callback)

    def remove_tick_callback(self, callback) -> None:
        self._tick_callbacks.remove(callback)

    def _emit_tick(self) -> None:
        if not self._tick_callbacks:
            return
        record = self._info()
        record["tick"] = self._ticks
        for callback in list(self._tick_callbacks):
            callback(record)

    def render(self, camera: str = "top_view", width: int = 640, height: int = 480):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = self._mj.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
