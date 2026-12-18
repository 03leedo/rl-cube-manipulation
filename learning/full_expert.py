"""full 모드와 같은 행동 4개(dx·dy·dz·집게)로 쓴 규칙 스크립트.

두 가지 용도: (1) 비교실험의 규칙 기준선, (2) SAC actor 초기화용 시연(행동 복제).
기존 PhaseController의 순서(접근 → 정렬 하강 → 닫기 → 들기 → 운반 → 내리기 → 열기)를 따른다.
"""

from __future__ import annotations

import math

import numpy as np

from robot.control import Phase


def _toward(eef, target, scale):
    return np.clip((np.asarray(target, dtype=np.float64) - np.asarray(eef, dtype=np.float64)) / scale, -1.0, 1.0)


STALL_M = 0.0008      # 0.25 s 동안 이만큼도 못 내려갔으면 멈춘 것으로 본다
STALL_BAND_M = 0.010  # 목표 높이 위 이 범위 안에서 멈추면 그 자리에서 닫거나 연다


def _arrived(controller, eef_z, goal_z):
    """목표 높이에 닿았거나, 그 근처에서 더 내려가지 못하고 멈췄는지."""
    if eef_z - goal_z <= 0.002:
        return True
    history = controller.z_history
    return (eef_z - goal_z <= STALL_BAND_M and len(history) > 5
            and history[0] - eef_z < STALL_M and np.all(np.asarray(controller.previous_action)[2] < -0.1))


def expert_action(controller, state, config) -> np.ndarray:
    """행동 4개, 손목까지 정책이면 5개(마지막이 손목 회전)."""
    if getattr(controller, "free", False):
        from learning.free_expert import free_action
        return free_action(controller, state, config)
    if controller.all_phases:
        # Only the demonstration generator uses these targets.
        phase = controller.phase
        if phase == Phase.LOWER_RELEASE:
            return np.array([0., 0., 0., 1., 0.])
        if phase in (Phase.RETREAT, Phase.HOLD):
            ee = state.eef_position_m
            target = (*ee[:2], config["control"]["transport_height_m"])
            if phase == Phase.HOLD:
                x, y = controller.place_xy
                target = (x - 0.06, y, target[2])
            return np.r_[_toward(ee, target, controller.scale), 1., 0.]
    action = _move_and_grip(controller, state, config)
    if not controller.yaw_policy:
        return action
    turn = 0.0 if controller.phase == Phase.CLOSE else controller.yaw_error(state) / controller.yaw_scale
    return np.r_[action, np.clip(turn, -1.0, 1.0)]


def _move_and_grip(controller, state, config) -> np.ndarray:
    ctrl = config["control"]
    scale = controller.scale
    eef = np.asarray(state.eef_position_m)
    xy_tol = ctrl["xy_tolerance_m"] * 0.75
    z_tol = 0.002
    if controller.phase == Phase.APPROACH:
        cube = np.asarray(state.cube_position_m[:2])
        dxy = float(np.linalg.norm(eef[:2] - cube))
        aligned = controller._aligned(state)
        wide = float(ctrl.get("demo_side_m") or 0.0)
        if wide:
            return _side_approach(controller, state, ctrl, wide, aligned)
        if (dxy > xy_tol and eef[2] > ctrl["approach_height_m"] - 0.006) or not aligned or dxy > 0.006:
            # 접근 높이에서 큐브 위로 간다. 멀리 있으면 높이부터 맞춘다.
            z = ctrl["approach_height_m"] if dxy > 0.006 or eef[2] > ctrl["approach_height_m"] - 0.004 else eef[2]
            move = _toward(eef, (*cube, z), scale)
            return np.r_[move, 1.0]
        if not _arrived(controller, eef[2], ctrl["grasp_height_m"]):
            # 내려가는 동안 고정 jaw 반대쪽으로 비켜 큐브 윗모서리를 밀지 않는다 (#48).
            side = cube
            if eef[2] > ctrl["grasp_height_m"] + ctrl["z_tolerance_m"]:
                d = float(ctrl.get("descend_side_offset_m") or 0.0)
                side = cube - d * np.array([math.cos(state.gripper_yaw_rad), math.sin(state.gripper_yaw_rad)])
            return np.r_[_toward(eef, (*side, ctrl["grasp_height_m"]), scale), 1.0]
        return np.r_[_toward(eef, (*cube, ctrl["grasp_height_m"]), scale), -1.0]
    if controller.phase == Phase.CLOSE:
        return np.array([0.0, 0.0, 0.0, -1.0])
    if controller.phase in (Phase.LIFT, Phase.TRANSPORT):
        place = np.asarray(controller.place_xy)
        dxy = float(np.linalg.norm(eef[:2] - place))
        lifted = controller._lifted
        if not lifted or (dxy > xy_tol and eef[2] < ctrl["transport_height_m"] - 0.004 and dxy > 0.006):
            target = (*eef[:2], ctrl["transport_height_m"]) if not lifted or dxy > 0.006 else (*place, eef[2])
            return np.r_[_toward(eef, target, scale), -1.0]
        turning = controller.yaw_policy and abs(controller.yaw_error(state)) > ctrl["yaw_tolerance_rad"]
        if dxy > xy_tol or (turning and eef[2] > ctrl["transport_height_m"] - 0.01):
            return np.r_[_toward(eef, (*place, ctrl["transport_height_m"]), scale), -1.0]
        if not _arrived(controller, eef[2], ctrl["place_height_m"]):
            return np.r_[_toward(eef, (*place, ctrl["place_height_m"]), scale), -1.0]
        return np.r_[_toward(eef, (*place, ctrl["place_height_m"]), scale), 1.0]
    return np.zeros(4)


def _side_approach(controller, state, ctrl, wide, aligned):
    """고정 jaw를 큐브 옆으로 비킨 채 내려간 뒤, 바닥 높이에서 옆으로 붙여 닫는 시연.

    12/18 실물·시뮬: 큐브 중심 위로 내려오면 고정 jaw가 큐브 윗면에 얹혀 큐브를 민다(시뮬 첫 접촉 높이 18 mm).
    시연 생성에만 쓴다. 실행할 때 정책 출력에는 이 규칙을 적용하지 않는다.
    """
    scale, eef = controller.scale, np.asarray(state.eef_position_m)
    cube = np.asarray(state.cube_position_m[:2])
    axis = np.array([math.cos(state.gripper_yaw_rad), math.sin(state.gripper_yaw_rad)])
    along = float((eef[:2] - cube) @ axis)                          # 0이면 큐브 중심, -wide면 비킨 자리
    across = float(np.linalg.norm(eef[:2] - cube - along * axis))
    low = ctrl["grasp_height_m"] + 0.012
    side = cube - wide * axis
    if eef[2] <= low and across < 0.008 and -wide - 0.008 < along < 0.008:
        settled = _arrived(controller, eef[2], ctrl["grasp_height_m"])
        if settled and abs(along) < 0.003 and across < 0.003 and aligned:
            return np.r_[_toward(eef, (*cube, ctrl["grasp_height_m"]), scale), -1.0]
        target = cube if settled else side
        return np.r_[_toward(eef, (*target, ctrl["grasp_height_m"]), scale), 1.0]
    off = float(np.linalg.norm(eef[:2] - side))
    if off > 0.005 or not aligned:
        hover = ctrl["approach_height_m"]
        if eef[2] < hover - 0.012 and 0.005 < float(np.linalg.norm(eef[:2] - cube)) < 0.05:
            return np.r_[_toward(eef, (*eef[:2], hover + 0.01), scale), 1.0]      # 큐브 가까이 낮으면 먼저 올라간다
        return np.r_[_toward(eef, (*side, hover), scale), 1.0]
    return np.r_[_toward(eef, (*side, ctrl["grasp_height_m"]), scale), 1.0]


class ExpertPolicy:
    """FullEnv와 함께 쓰는 predict(obs) 형태의 래퍼 (관측 대신 환경 내부 상태를 읽는다)."""

    def __init__(self, env):
        self.env = env

    def predict(self, obs, deterministic=True):
        env = self.env
        state = env._controller_state(env._measured)
        action = expert_action(env.controller, state, env.config)[:env.action_size]
        return action.astype(np.float32), None
