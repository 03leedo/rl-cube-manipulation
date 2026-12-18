"""full 모드(#73) MuJoCo 환경: 매 틱 정책이 잡는 점 XYZ 이동과 집게 개폐 시점을 정한다.

물리·IK·관절 속도 제한·성공 판정·관측 오차·마찰 랜덤화는 PickPlaceEnv를 그대로 쓴다.
단계 제어는 robot.full_control.FullController, 관측은 실물과 같은 build_full_observation이다.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import gymnasium as gym
import numpy as np

from learning.env import PickPlaceEnv, action_change, load_config, resolve_path
from robot.control import Phase
from robot.full_control import (ALL_PHASES_SIZE, ALL_PHASES_VERSION, FULL_ACTION_SIZE, FULL_OBSERVATION_SIZE, FULL_OBSERVATION_VERSION,
                                XYZ_ACTION_SIZE, XYZ_OBSERVATION_SIZE, XYZ_OBSERVATION_VERSION,
                                YAW_ACTION_SIZE, YAW_OBSERVATION_SIZE, YAW_OBSERVATION_VERSION,
                                FullController, build_full_observation)

ENV_VERSION = "g15_full_xyzg_env_v1"
SOURCE_CONFIG = "policies/descend_xy_sac/config_resolved.yaml"


def full_config(source: dict | None = None, gripper: str = "policy") -> dict:
    """12/16 실물 정책과 같은 장면·높이·허용값에 full 모드 행동·관측을 붙인다.

    gripper="policy_yaw"이면 행동 5개: 집게와 손목 회전까지 SAC가 정한다.
    gripper="rule"이면 행동 3개(XYZ)만 SAC, 집게 개폐는 규칙(강의 Week 11~12 구성).
    """
    sizes = {"policy_all": (YAW_ACTION_SIZE, ALL_PHASES_VERSION, ALL_PHASES_SIZE),
             "rule": (XYZ_ACTION_SIZE, XYZ_OBSERVATION_VERSION, XYZ_OBSERVATION_SIZE),
             "policy": (FULL_ACTION_SIZE, FULL_OBSERVATION_VERSION, FULL_OBSERVATION_SIZE),
             "policy_yaw": (YAW_ACTION_SIZE, YAW_OBSERVATION_VERSION, YAW_OBSERVATION_SIZE)}
    if gripper not in sizes:
        raise ValueError("gripper must be rule, policy, policy_yaw or policy_all")
    action_size, obs_version, obs_size = sizes[gripper]
    source = load_config(resolve_path(SOURCE_CONFIG)) if source is None else source
    cfg = {k: copy.deepcopy(source[k]) for k in ("task", "model", "control")}
    control = cfg["control"]
    for key in ("policy_phases", "descend_residual_scale_m", "place_residual_scale_m"):
        control.pop(key, None)
    control.update(policy_mode="full", action_size=action_size,
                   full={"action_scale_m": 0.008,
                         "min_height_m": control["grasp_height_m"] - control["z_tolerance_m"],
                         "max_height_m": control["transport_height_m"] + 0.04})
    if action_size == YAW_ACTION_SIZE:
        control["full"]["yaw_scale_rad"] = 0.2
    cfg["observation"] = {"version": obs_version, "size": obs_size,
                          "stage_order": source["observation"]["stage_order"],
                          "error_scale_m": 0.15, "fine_scale_m": 0.01}
    cfg["reward"] = {"progress_weight": 1.0, "success_bonus": 10.0, "failure_penalty": 5.0,
                     "baseline_action_change_weight": 0.0, "smooth_action_change_weight": 0.02,
                     "time_penalty": 0.01, "drift_weight": 20.0}
    if action_size == YAW_ACTION_SIZE:
        cfg["reward"]["yaw_weight"] = 0.5     # 손목 오차(rad) 퍼텐셜
    training = source.get("training") or {}
    noise = load_config(resolve_path("policies/descend_ftpc_n_s12/config_resolved.yaml"))["training"]
    cfg["training"] = {"observation_noise": noise["observation_noise"],
                       "friction_scale_range": training.get("friction_scale_range") or [0.7, 1.3],
                       # 실물 팔은 명령 높이까지 못 내려가고 수 mm 위에서 멈춘다(#70, 가상 ROS 재생 4.4 mm).
                       # 회차마다 이 확률로 [0, 상한] mm만큼 잡는 중심의 최저 높이를 올린다.
                       "reach_floor_probability": 0.5, "reach_floor_max_m": 0.007}
    return cfg


class FullEnv(PickPlaceEnv):
    def __init__(self, config: dict | None = None, render_mode=None):
        super().__init__(config=full_config() if config is None else config,
                         render_mode=render_mode, variant="smooth")

    def _configure_policy(self, variant):
        self.variant = variant
        self.environment_version = ENV_VERSION
        self.observation_version = self.config["observation"]["version"]
        reward = self.config["reward"]
        self.change_weight = float(reward["smooth_action_change_weight"])
        self.time_penalty = float(reward.get("time_penalty", 0.0))
        self.drift_weight = float(reward.get("drift_weight", 0.0))
        self.yaw_weight = float(reward.get("yaw_weight", 0.0))
        self.success_bonus = float(reward["success_bonus"])
        self.failure_penalty = float(reward["failure_penalty"])
        self.action_size = int(self.config["control"]["action_size"])
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.action_size,), dtype=np.float32)
        size = int(self.config["observation"]["size"])
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (size,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self._reset_physics(seed, options)
        self.controller = FullController(self.config)
        training = self.config.get("training") or {}
        self.reach_floor = -np.inf
        if self.np_random.random() < float(training.get("reach_floor_probability", 0.0)):
            low = self.controller.min_height
            self.reach_floor = low + float(self.np_random.uniform(0.0, training.get("reach_floor_max_m", 0.0)))
        self._stage_entry = {"APPROACH": 0.0}
        self._last_terms = dict.fromkeys(("progress", "success", "failure", "action_change", "time"), 0.0)
        self._measured = self._measure()
        self._potential = self._score(self._measured)
        self._emit_tick()
        return self._observation(), self._info()

    def _observation(self):
        state = self._controller_state(self._measured)
        return np.asarray(build_full_observation(self.controller, state, self.config), dtype=np.float32)

    def _score(self, m) -> float:
        """상태 가치 근사(퍼텐셜). 보상은 이 값의 차이라 단계를 오가도 이득이 없다."""
        c, ctrl = self.controller, self.config["control"]
        status, cube, ee = m["status"], m["pose"], m["eef"]
        goal = np.asarray(self.config["task"]["goal_center_xy_m"])
        yaw = self.yaw_weight * abs(c.yaw_error(self._controller_state(m))) if self.yaw_weight else 0.0
        if c._lifted and status.released:
            score = 14.0 - 60.0 * float(np.linalg.norm(cube.center[:2] - goal))
            if c.all_phases:
                # Potential for clearing the released cube. This does not set commands.
                score -= 15.0 * abs(ee[2] - ctrl["transport_height_m"])
                score += min(1.0, float(np.linalg.norm(ee[:2] - goal)) / 0.06)
            return score + 2.0 * bool(status.bottom_inside) + 2.0 * min(1.0, c.hold_elapsed_s / 2.0)
        if m["grasped"]:
            if not c._lifted:
                return 6.0 - 15.0 * abs(ee[2] - ctrl["transport_height_m"]) - yaw
            place = np.asarray(c.place_xy)
            dxy = float(np.linalg.norm(ee[:2] - place))
            z_goal = ctrl["place_height_m"] + (ctrl["transport_height_m"] - ctrl["place_height_m"]) * min(1.0, dxy / 0.02)
            return 8.0 - 15.0 * dxy - 15.0 * abs(ee[2] - z_goal) - yaw
        seen = m["seen_cube"][0]
        dxy = float(np.linalg.norm(ee[:2] - seen[:2]))
        z_goal = ctrl["grasp_height_m"] + (ctrl["approach_height_m"] - ctrl["grasp_height_m"]) * min(1.0, dxy / 0.02)
        drift = float(np.linalg.norm(cube.center[:2] - np.asarray(self.initial_placement[:2])))
        return 2.0 - 15.0 * dxy - 15.0 * abs(ee[2] - z_goal) - self.drift_weight * drift - yaw

    def _apply_command(self, command, m):
        if command.target_position_m[2] < self.reach_floor:
            x, y, _ = command.target_position_m
            command = replace(command, target_position_m=(x, y, self.reach_floor))
        super()._apply_command(command, m)

    def _tick(self, action: np.ndarray):
        m = self._measured
        state = self._controller_state(m)
        previous = np.asarray(self.controller.previous_action, dtype=np.float64)
        phase_before = self.controller.phase
        dt = float(self.data.time) - self._last_update_time
        self._last_update_time = float(self.data.time)
        command, phase = self.controller.update(state, tuple(action), dt)
        if phase != phase_before:
            self._stage_entry.setdefault(phase.name, float(self.data.time))
        after = m
        reason = command.reason if command.done else ""
        if not command.done:
            before = self.data.ctrl[self.robot.actuators].copy()
            self._apply_command(command, m)
            after = self._advance_physics(before)
            reason = self._physical_failure(after)
        success = bool(command.success)
        if command.done or reason:
            self._done, self._success = True, success
            self._termination_reason = reason
        applied = np.asarray(command.applied_action_xy, dtype=np.float64)
        change = action_change(applied, previous) if command.policy_used else 0.0
        if command.policy_used:
            self._action_changes.append(change)
        potential = self._score(after)
        failure = self._done and not success and reason != "time_limit"
        terms = {"progress": potential - self._potential, "success": self.success_bonus * success,
                 "failure": -self.failure_penalty * failure,
                 "action_change": -self.change_weight * change, "time": -self.time_penalty}
        self._potential = potential
        self._record(applied, previous, terms)
        return float(sum(terms.values())), terms

    def step(self, action):
        if self._done:
            raise RuntimeError("reset() before stepping a finished episode")
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(self.action_size), -1.0, 1.0)
        total, summed = 0.0, dict.fromkeys(self._last_terms, 0.0)
        while True:
            reward, terms = self._tick(action)
            total += reward
            for key, value in terms.items():
                summed[key] += value
            if self._done or self.controller.policy_active:
                break
            action = np.zeros(self.action_size)       # 여는 동안·물러나기·유지는 규칙
        self._last_terms = summed
        terminated = self._done and self._termination_reason != "time_limit"
        truncated = self._done and self._termination_reason == "time_limit"
        return self._observation(), float(total), bool(terminated), bool(truncated), self._info()

    def _info(self):
        info = super()._info()
        info["open_command"] = bool(self.controller.open_command)
        return info
