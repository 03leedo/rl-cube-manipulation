"""MuJoCo에서 매 틱 XYZ·pitch·jaw yaw·개폐를 모두 정하는 정책과 환경."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import gymnasium as gym
import numpy as np

from learning.env import PickPlaceEnv, REQUIRED_KEYS, action_change, load_config, wrap_angle

VERSION = "g15_arm_6d_v1"
OBS_VERSION = "g15_arm_relative_v1"
CONTROL_KEYS = ("policy_period_s", "gripper_open_rad", "gripper_closed_rad")
ARM_KEYS = tuple(k for k in REQUIRED_KEYS if k.startswith(("task.", "model."))) + tuple(
    f"control.{k}" for k in CONTROL_KEYS)


def arm_config(source: dict) -> dict:
    """실물 보정값·단계별 목표·SAC 하이퍼파라미터를 실험 설정에서 제외한다."""
    model = copy.deepcopy(source["model"])
    ik = model.setdefault("ik", {})
    ik.pop("fixed_joint_pitch_rad", None)
    ik.pop("joint_pitch_schedule", None)
    ik.update(iterations=7, position_iterations=0)
    training = source.get("training", {})
    return {
        "task": source["task"], "model": model,
        "observation": {"version": OBS_VERSION, "size": 7},
        "control": {"action_size": 6, **{k: source["control"][k] for k in CONTROL_KEYS}},
        "training": {"algorithm": "CEM", **{k: training[k] for k in
                     ("observation_noise", "friction_scale_range") if k in training}},
    }


class ArmPolicy:
    """시간과 상대 위치, 각도의 다항 특성에 대한 선형 정책.

    XY는 두 상대 위치에 대한 가중치 합(가중치 총합 1)과 편향이다.
    손목 방향은 정사각형의 대칭을 반영한 관측에 대한 일차식이다.
    시간 기저는 균일한 간격의 구간 함수이며 마지막 구간은 끝까지 연장한다.
    """

    def __init__(self, weights, ticks_per_bin, yaw_center=None):
        self.weights = np.asarray(weights, dtype=np.float64)
        if (self.weights.ndim != 2 or self.weights.shape[1] not in (8, 12) or not len(self.weights)
                or not np.isfinite(self.weights).all() or ticks_per_bin < 1
                or not isinstance(ticks_per_bin, (int, np.integer))):
            raise ValueError("invalid arm policy")
        if self.weights.shape[1] == 8:
            self.weights = np.pad(self.weights, ((0, 0), (0, 4)))
        self.ticks_per_bin = int(ticks_per_bin)
        if yaw_center is not None and not math.isfinite(yaw_center):
            raise ValueError("invalid angular feature center")
        self.yaw_center = yaw_center

    def angle_feature(self, angle):
        """정사각형의 90도 주기 관측을 학습한 중심 주위에 표현한다."""
        if self.yaw_center is None:
            return angle
        period = math.pi / 2
        return float(angle) - period * round((float(angle) - self.yaw_center) / period)

    def predict(self, obs, deterministic=True):
        if np.shape(obs) != (7,) or not np.isfinite(obs).all() or obs[-1] < 0:
            raise ValueError("expected valid arm observation")
        x, y, gx, gy, z, angle, tick = obs
        angle = self.angle_feature(angle)
        index = min(int(tick) // self.ticks_per_bin, len(self.weights) - 1)
        mix, bx, by, height, pitch, bias, gain, grip, cx, cy, dx, dy = self.weights[index]
        u = angle / (np.pi / 4)
        bx += cx * u + dx * u**2
        by += cy * u + dy * u**2
        delta = np.array([x + mix * (gx - x) + bx, y + mix * (gy - y) + by, height - z])
        delta /= max(np.linalg.norm(delta), 1.)
        action = np.array([*delta, pitch, bias + gain * angle, grip], dtype=np.float32)
        return np.clip(action, -1., 1.), None

    def save(self, path: Path):
        extra = {} if self.yaw_center is None else dict(yaw_center=self.yaw_center)
        np.savez(path, version=VERSION, weights=self.weights, ticks_per_bin=self.ticks_per_bin, **extra)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["version"]) != VERSION:
                raise ValueError("incompatible arm policy")
            center = data["yaw_center"].item() if "yaw_center" in data else None
            return cls(data["weights"], data["ticks_per_bin"].item(), center)


class ArmEnv(PickPlaceEnv):
    """하나의 행동으로 물리 1틱만 진행한다. 단계 제어기와 매크로 스텝은 사용하지 않는다."""

    def __init__(self, *, config=None, render_mode=None):
        source = load_config(required=ARM_KEYS) if config is None else config
        cfg = arm_config(source)
        if source.get("observation", {}).get("version") == OBS_VERSION:
            cfg["training"]["algorithm"] = source["training"]["algorithm"]
        super().__init__(config=cfg, render_mode=render_mode, variant="arm")

    def _configure_policy(self, variant):
        self.variant = variant
        self.environment_version = VERSION
        self.observation_version = OBS_VERSION
        self.goal = np.asarray(self.config["task"]["goal_center_xy_m"])
        self.action_space = gym.spaces.Box(-1., 1., (6,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (7,), dtype=np.float32)

    def _update_success(self, pose, contacts, gripper_open, grasped):
        # 떨어지거나 튕겨 올라간 물체는 들림으로 세지 않는다.
        return self._tracker.update(pose, contacts, self._open_cmd and gripper_open,
                                    float(self.data.time), grasped=grasped)

    def reset(self, *, seed=None, options=None):
        self._reset_physics(seed, options)
        self._open_cmd = False
        self._measured = self._measure()
        xyz, yaw = self._measured["seen_cube"]
        self._start_xy = xyz[:2].copy()
        self._angle = wrap_angle(yaw, np.pi / 2)
        self._potential = self._score()
        self._last_terms = dict.fromkeys(("progress", "success", "failure", "ik", "contact", "alignment"), 0.)
        self._emit_tick()
        return self._observation(), self._info()

    def _observation(self):
        # 최초 큐브 관측과 목표 양쪽에 대한 현재 FK 오차. 단위는 한 틱 최대 이동량.
        x, y, z = self._measured["eef"]
        pos = np.array([x, y])
        return np.array([*((self._start_xy - pos) / self.max_eef_step),
                         *((self.goal - pos) / self.max_eef_step),
                         z / self.max_eef_step, self._angle, self._ticks], dtype=np.float32)

    def _score(self):
        """학습용 상태 가치의 근사치. 동일한 식을 전 시간에 걸쳐 사용한다."""
        m = self._measured
        cube, ee, status = m["pose"], m["eef"], m["status"]
        distance = math.dist(cube.center[:2], self.goal)
        height = self._tracker.bottom_height(cube)
        if status.lifted and status.released and status.supported and status.bottom_inside:
            return (16. - 120 * distance + min(1., math.dist(ee, cube.center) / .075)
                    + status.hold_elapsed_s)
        if status.lifted and status.released and status.supported:
            return 6. - 40 * distance
        if m["grasped"]:
            # 들림 이력이 있어야 운반 점수를 얻는다. 목표에 가까울수록
            # 작업면과의 거리도 줄여야 높은 점수를 받는다.
            if status.lifted:
                return (11. - 34 * distance - 20 * abs(height - min(.030, .005 + .45 * distance))
                        - .7 * abs(wrap_angle(cube.yaw, math.pi / 2)))
            return 3. + min(height / .010, 1.)
        # 열린 두 jaw 사이에 큐브가 들어가도록 위치와 방향 오차를 보상한다.
        xy = math.dist(ee[:2], cube.center[:2])
        dz = ee[2] - cube.center[2] - self.success_config.cube_half_size
        angle = abs(wrap_angle(cube.yaw - m["jaw_yaw"], math.pi / 2))
        drift = math.dist(cube.center[:2], self.initial_placement[:2])
        return (2. - 26 * math.hypot(xy, dz) - .65 * angle - 60 * drift
                - 1.5 * (not m["gripper_open"]) - 2. * status.lifted)

    def step(self, action):
        if self._done:
            raise RuntimeError("reset() before stepping a finished episode")
        a = np.asarray(action, dtype=np.float64)
        if a.shape != (6,) or not np.isfinite(a).all():
            raise ValueError("expected six finite arm actions")
        a = np.clip(a, -1., 1.)
        before = self.data.ctrl[self.robot.actuators].copy()
        prev = self._measured
        # 정렬이 덜 된 채 집게를 닫으면 접촉 직후 미끄러지기 쉽다.
        # 오차는 보상에만 사용한다. 명령을 바꾸거나 개폐를 지연시키지 않는다.
        alignment = 0.
        if self._open_cmd and a[5] < 0:
            center = prev["pose"].center
            gap = prev["eef"] - center
            gap[2] -= self.success_config.cube_half_size
            alignment = -120 * np.linalg.norm(gap)
        self._open_cmd = bool(a[5] >= 0)
        target = self._measured["eef"] + self.max_eef_step * a[:3]
        self._servo(self._measured, target, math.pi / 2 + a[4], 2 * math.pi,
                    self._open_cmd, pitch_rad=.95 + .25 * a[3])
        m = self._advance_physics(before)
        failure = self._physical_failure(m)
        if self._ik_reject_streak >= self.max_ik_rejects:
            failure = "ik_invalid"
        self._success = bool(m["status"].success and not failure)
        terminated = self._success or bool(failure)
        truncated = not terminated and self.data.time >= self.success_config.time_limit - 1e-9
        self._done = terminated or truncated
        self._termination_reason = failure or ("success" if self._success else "time_limit" if truncated else "")
        potential = self._score()
        collision = any(self.cube_geom not in (c.geom1, c.geom2)
                        and (c.geom1 in self.surface_geoms or c.geom2 in self.surface_geoms)
                        for c in self.data.contact)
        # 열린 jaw로 접근할 때 낮게 쓸고 지나가거나 큐브를 미는 동작에 감점.
        clearance = min(1., (math.dist(m["eef"][:2], m["pose"].center[:2]) / .022)**2)
        risk = clearance * max(0., .045 - m["eef"][2]) if self._open_cmd else 0.
        terms = {"progress": potential - self._potential, "success": 10. * self._success,
                 "alignment": float(alignment),
                 "failure": -10. * bool(failure), "ik": -.1 * self._last_ik_rejected,
                 "contact": -.35 * collision - 3. * risk - .15 * (self._open_cmd and m["contacts"].any_jaw)}
        self._potential = potential
        self._action_changes.append(action_change(a, self._last_action))
        self._record(a, self._last_action, terms)
        return self._observation(), float(sum(terms.values())), terminated, truncated, self._info()

    def _info(self):
        return {**self._sim_info(), "stage": "ARM_RL",
                "hold_elapsed_s": self._tracker.hold_elapsed_s,
                "action": self._last_action.tolist(), "gripper_open_cmd": self._open_cmd,
                "jaw_yaw_rad": self._measured["jaw_yaw"]}
