"""full 모드(#73) MuJoCo 환경: 매 틱 정책이 잡는 점 XYZ 이동과 집게 개폐 시점을 정한다.

물리·IK·관절 속도 제한·성공 판정·관측 오차·마찰 랜덤화는 PickPlaceEnv를 그대로 쓴다.
단계 제어는 robot.full_control.FullController, 관측은 실물과 같은 build_full_observation이다.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import replace

import gymnasium as gym
import numpy as np

from learning.env import PickPlaceEnv, action_change, load_config, resolve_path
from robot.control import Phase
from robot.full_control import (ALL_PHASES_SIZE, ALL_PHASES_VERSION, FULL_ACTION_SIZE, FULL_OBSERVATION_SIZE, FULL_OBSERVATION_VERSION,
                                XYZ_ACTION_SIZE, XYZ_OBSERVATION_SIZE, XYZ_OBSERVATION_VERSION,
                                YAW_ACTION_SIZE, YAW_OBSERVATION_SIZE, YAW_OBSERVATION_VERSION,
                                FullController, build_full_observation, closing_target, make_controller)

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
        self._reset_physics(seed, self._edge_placement(seed, options))
        self._randomize_start()
        self._randomize_servo()
        self.controller = make_controller(self.config)
        self._start_miss()
        training = self.config.get("training") or {}
        self.reach_floor = -np.inf
        if self.np_random.random() < float(training.get("reach_floor_probability", 0.0)):
            low = self.controller.min_height
            self.reach_floor = low + float(self.np_random.uniform(0.0, training.get("reach_floor_max_m", 0.0)))
        self._start_delay()
        self._stage_entry = {"APPROACH": 0.0}
        self._last_terms = dict.fromkeys(("progress", "success", "failure", "action_change", "time"), 0.0)
        self._measured = self._measure()
        self._potential = self._score(self._measured)
        self._emit_tick()
        return self._observation(), self._info()

    def _randomize_start(self):
        """model.start_center_range가 있으면 시작할 때 잡는 중심과 손목 roll을 회차마다 뽑는다.

        실물은 --from-current로 회차마다 다른 자세에서 시작한다. 시뮬이 늘 initial_qpos에서만 시작하면
        그 밖의 자세에서 정책이 큐브에 닿기 전에 닫거나 낮게 나아가 큐브를 민다 (12/18).
        큐브 배치를 뽑은 뒤에 뽑으므로 같은 seed의 큐브 배치는 바뀌지 않는다.
        """
        ranges = self.config["model"].get("start_center_range")
        if not ranges:
            return
        qpos, qvel = self.data.qpos.copy(), self.data.qvel.copy()
        x, y, yaw = self.initial_placement
        clear = float(ranges.get("cube_clearance_m", 0.06))
        for _ in range(50):
            target = np.array([self.np_random.uniform(*ranges[k]) for k in ("x_m", "y_m", "z_m")])
            roll = float(self.np_random.uniform(*ranges["roll_rad"]))
            if target[2] < 0.05 and math.hypot(target[0] - x, target[1] - y) < clear:
                continue                              # 낮은 시작은 큐브 옆에서만 뺀다
            joints = self._start_joints(target, roll)
            if joints is None:
                continue
            self.data.qpos[:], self.data.qvel[:] = qpos, qvel
            self.robot.set_pose(np.r_[joints, self.initial_qpos[5]])
            self._mj.mj_forward(self.model, self.data)
            try:
                self._check_initial_penetration(x, y, yaw)
            except RuntimeError:
                continue
            return
        self.data.qpos[:], self.data.qvel[:] = qpos, qvel
        self.robot.set_pose(self.initial_qpos)
        self._mj.mj_forward(self.model, self.data)

    def _edge_placement(self, seed, options):
        """training.edge_probability: 목표 칸에 걸친 큐브에서 시작한다(학습 전용). 어긋나게 놓은 뒤 다시 잡기를 배운다."""
        chance = float((self.config.get("training") or {}).get("edge_probability", 0.0))
        if chance <= 0 or "placement" in (options or {}):
            return options
        rng = np.random.default_rng(int(self.np_random.integers(2 ** 31)) if seed is None else [seed, 77])
        if rng.random() >= chance:
            return options
        angle, size = rng.uniform(-math.pi, math.pi), rng.uniform(0.014, 0.026)
        x, y = self.config["task"]["goal_center_xy_m"]
        return {**(options or {}), "placement": dict(x_m=x + size * math.cos(angle), y_m=y + size * math.sin(angle),
                                                     yaw_rad=rng.uniform(-math.pi / 4, math.pi / 4))}

    def _start_delay(self):
        """training.command_delay_ticks: 명령이 회차마다 뽑은 틱(50 ms)만큼 늦게 팔에 닿는다.

        실물은 ROS·IK·서보를 거쳐 목표가 움직임으로 나타나기까지 약 150 ms 걸린다(12월 준비 동작 기록).
        지연 없이 배운 정책은 손목과 높이를 ±로 뒤집다가 칸 밖에 놓았다 (12/18 free56 080648).
        """
        ticks = (self.config.get("training") or {}).get("command_delay_ticks")
        self.command_delay = int(self.np_random.integers(ticks[0], ticks[1] + 1)) if ticks else 0
        self._pending = deque(maxlen=self.command_delay + 1)

    def _start_miss(self):
        """training.miss_probability: 첫 잡기를 헛잡게 큐브 위치를 틀리게 보여 준다(학습 전용).

        시뮬에서는 헛잡는 일이 드물어 빈손으로 닫힌 뒤 다시 여는 것을 배우지 못했다. 한 번 닫았다가
        다시 열거나 miss_time_limit_s가 지나면(큐브에 걸려 못 내려갈 때) 바른 위치로 돌아간다. 성공 판정은 늘 참값이다.
        """
        training = self.config.get("training") or {}
        self._true_bias = None
        chance = float(training.get("miss_probability", 0.0))
        if chance <= 0 or self.np_random.random() >= chance:
            return
        size, angle = self.np_random.uniform(*training["miss_offset_m"]), self.np_random.uniform(-math.pi, math.pi)
        self._true_bias = np.array(self._noise_bias, float)
        self._noise_bias = self._true_bias + size * np.array([math.cos(angle), math.sin(angle)])
        self._miss_closed = False

    def _end_miss(self):
        if self._true_bias is None:
            return
        if not self.controller.open_command:
            self._miss_closed = True
        elif self._miss_closed or self.controller.elapsed_s > self.config["training"].get("miss_time_limit_s", 5.0):
            self._noise_bias, self._true_bias = self._true_bias, None

    def _randomize_servo(self):
        """model.real_servo.kp_range가 있으면 팔 5축 위치 게인을 회차마다 뽑는다.

        실물 STS 서보는 게인이 낮아 앞으로 뻗으면 손목이 처진다. 12/18 xyz5_sac 실물은 정책이 계속 위로
        명령했는데도 손목이 42 mm에서 10 mm로 처져 큐브를 12 cm 밀었다. 시뮬 기본 게인은 거의 처지지 않는다.
        """
        servo = self.config["model"].get("real_servo") or {}
        self._z_sag, self._lead = 0.0, None
        if servo.get("max_target_step_m"):
            self.max_eef_step = float(servo["max_target_step_m"])   # 보정한 목표가 8 mm 제한에 다시 잘리지 않게 (실물에는 이 제한이 없다)
        if not servo.get("kp_range"):
            return
        self.servo_kp = float(self.np_random.uniform(*servo["kp_range"]))
        for a in self.robot.actuators[:5]:
            self.model.actuator_gainprm[a, 0] = self.servo_kp
            self.model.actuator_biasprm[a, 1] = -self.servo_kp

    def _start_joints(self, target, roll):
        """잡는 중심을 target에 두는 팔 관절 5개. 못 닿으면 None."""
        for _ in range(4):                            # 잡는 중심과 gripperframe 차이는 자세에 따라 달라 반복한다
            wrist = np.asarray(target) - (self._grasp_center() - self.robot.grip_position())
            result = self.robot.solve_ik(wrist, roll)
            if not result.ok:
                return None
            joints = np.r_[np.asarray(result.joints, dtype=np.float64)[:4], roll]
            self.robot.set_pose(np.r_[joints, self.initial_qpos[5]])
            self._mj.mj_forward(self.model, self.data)
        return joints if np.linalg.norm(self._grasp_center() - target) < 0.004 else None

    def _observation(self):
        state = self._controller_state(self._measured)
        return np.asarray(build_full_observation(self.controller, state, self.config), dtype=np.float32)

    def _score(self, m) -> float:
        """상태 가치 근사(퍼텐셜). 보상은 이 값의 차이라 단계를 오가도 이득이 없다."""
        if getattr(self.controller, "free", False):
            return self._free_score(m)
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

    def _free_score(self, m):
        """단계 없는 정책의 상태 가치(보상 전용). 큐브와 집게의 측정 상태만 본다."""
        c, ctrl, status, cube, ee = self.controller, self.config["control"], m["status"], m["pose"], m["eef"]
        yaw = self.yaw_weight * abs(c.yaw_error(self._controller_state(m)))
        place = np.asarray(c.place_xy)
        if m["grasped"]:
            off = float(np.linalg.norm(ee[:2] - place))
            z = ctrl["place_height_m"] + (ctrl["transport_height_m"] - ctrl["place_height_m"]) * min(1.0, off / 0.02)
            return 8.0 - 15.0 * off - 15.0 * abs(ee[2] - z) - yaw
        if c._lifted and status.bottom_inside and status.supported:
            away = min(1.0, float(np.linalg.norm(ee[:2] - cube.center[:2])) / 0.06)
            return 14.0 - 15.0 * abs(ee[2] - ctrl["transport_height_m"]) + away + 2.0 * min(1.0, c.hold_elapsed_s / 2.0)
        seen = m["seen_cube"][0]
        off = float(np.linalg.norm(ee[:2] - seen[:2]))
        z = ctrl["grasp_height_m"] + (ctrl["approach_height_m"] - ctrl["grasp_height_m"]) * min(1.0, off / 0.02)
        drift = 0.0 if c._lifted else float(np.linalg.norm(cube.center[:2] - np.asarray(self.initial_placement[:2])))
        return 2.0 - 15.0 * off - 15.0 * abs(ee[2] - z) - self.drift_weight * min(drift, 0.1) - yaw

    def _controller_state(self, m):
        """단계 없는 정책: 잡은 동안 탑뷰가 큐브를 못 보므로 실물 어댑터처럼 큐브가 잡는 중심에 있다고 본다."""
        state = super()._controller_state(m)
        if getattr(self.controller, "free", False) and m["grasped"]:
            x, y, _ = state.eef_position_m
            state = replace(state, cube_position_m=(x, y, state.cube_position_m[2]))
        return state

    def _apply_command(self, command, m):
        self._end_miss()
        if command.target_position_m[2] < self.reach_floor:
            x, y, _ = command.target_position_m
            command = replace(command, target_position_m=(x, y, self.reach_floor))
        super()._apply_command(self._runner_compensation(command, m), m)

    def _runner_compensation(self, command, m):
        """실물 runner.lead_target·compensate_sag와 같은 추종 보정 (real_servo에 값이 있을 때만).

        정책이 정한 방향은 바꾸지 않고, 약한 서보가 목표에 못 미치는 만큼만 메운다. 실행기에 있는 보정을
        시뮬에도 넣어 학습과 실행의 팔 움직임을 맞춘다.
        """
        servo = self.config["model"].get("real_servo") or {}
        lead, gain = float(servo.get("policy_target_lead_m") or 0.0), float(servo.get("z_sag_gain") or 0.0)
        here, target = np.asarray(m["eef"], float), np.asarray(command.target_position_m, float)
        phase = command.phase
        if lead > 0.0 and command.policy_used and phase in (Phase.APPROACH, Phase.LIFT, Phase.TRANSPORT):
            step = target[:2] - here[:2]
            base = self._lead[1] if self._lead is not None and self._lead[0] == phase else here[:2]
            ahead = base + step - here[:2]
            goal = np.asarray(self.controller.goal_xy(self._controller_state(m)), float)
            cap = max(min(lead, float(np.linalg.norm(goal - here[:2]))), float(np.linalg.norm(step)))
            size = float(np.linalg.norm(ahead))
            if size > cap:
                ahead *= cap / size
            target[:2] = here[:2] + ahead
            self._lead = (phase, target[:2].copy())
        elif lead > 0.0 and command.policy_used and phase == Phase.CLOSE and self.controller.all_phases:
            anchor = self._lead[1] if self._lead is not None and self._lead[0] == phase else None
            target = np.array(closing_target(anchor, here, target, lead))
            self._lead = (phase, target.copy())
        else:
            self._lead = None
        if gain > 0.0:
            if phase != Phase.CLOSE:
                self._z_sag = min(float(servo["z_sag_limit_m"]), max(0.0, self._z_sag + gain * (target[2] - here[2])))
            target[2] += self._z_sag
        return replace(command, target_position_m=tuple(float(v) for v in target))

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
            self._pending.append(command)
            self._apply_command(self._pending[0], m)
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
