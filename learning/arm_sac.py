"""고정한 6차원 행동 정책과 집기 방향만 보정하는 SAC. MuJoCo 전용."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np

from learning.arm import ArmEnv, ArmPolicy
from learning.env import wrap_angle

VARIANT = "arm_sac"
VERSION = "g15_arm_grasp_sac_v1"
OBS_VERSION = "g15_arm_grasp_feedback_v1"
OBS_SIZE = 11
FEATURES = 7
YAW_LIMIT = .32


class FeedbackArmEnv(ArmEnv):
    """기존 관측 + 현재 큐브 상대 XY, 집게와의 회전 오차, 직전 방향 명령."""

    def _configure_policy(self, variant):
        super()._configure_policy(variant)
        self.variant = VARIANT
        self.environment_version = VERSION
        self.observation_version = OBS_VERSION
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), dtype=np.float32)
        self.config["observation"] = dict(version=OBS_VERSION, size=OBS_SIZE)
        self.config["training"]["algorithm"] = "SAC"

    def _observation(self):
        m = self._measured
        xyz, yaw = m["seen_cube"]
        xy = (xyz[:2] - m["eef"][:2]) / self.max_eef_step
        angle = wrap_angle(yaw - m["jaw_yaw"], math.pi / 2)
        return np.array([*super()._observation(), *xy, angle, self._last_action[4]], dtype=np.float32)


class GraspCorrection:
    """기본 모델이 닫기를 선택한 구간과 바로 앞 구간에만 SAC 출력을 더한다."""

    def __init__(self, base: ArmPolicy):
        self.base = base
        self.width = base.ticks_per_bin
        opened = base.weights[:, 7] >= 0
        closing = np.flatnonzero(opened[:-1] & ~opened[1:])
        releasing = np.flatnonzero(~opened[:-1] & opened[1:])
        if len(closing) != 1 or len(releasing) != 1 or closing[0] >= releasing[0]:
            raise ValueError("expected a single learned grasp and release")
        self.start = int(closing[0]) * self.width
        self.decision_ticks = (self.start, self.start + self.width)
        self.stop = self.start + 2 * self.width
        self.release = (int(releasing[0]) + 1) * self.width

    def features(self, obs):
        # 최초 큐브-목표 벡터는 12틱 이동 거리(96 mm), 현재 관측은 1틱 거리 단위다.
        angle = self.base.angle_feature(obs[5])
        return np.array([angle / (math.pi / 4), *((obs[:2] - obs[2:4]) / 12),
                         *obs[7:9], obs[9] / (math.pi / 4), self.base.predict(obs[:7])[0][5]],
                        dtype=np.float32)

    def apply(self, obs, correction):
        action, _ = self.base.predict(obs[:7])
        tick = int(obs[6])
        if tick in self.decision_ticks:
            value = np.asarray(correction, dtype=np.float32)
            if value.shape != (1,) or not np.isfinite(value).all():
                raise ValueError("expected one finite yaw correction")
            action[4] = np.clip(action[4] + YAW_LIMIT * np.clip(value[0], -1., 1.), -1., 1.)
        elif self.start < tick < self.stop:
            # 구간 안에서 기본 yaw는 일정하다. 직전 명령에도 같은 보정 한도를 적용한다.
            action[4] = np.clip(obs[10], max(-1., action[4] - YAW_LIMIT), min(1., action[4] + YAW_LIMIT))
        return action


class ArmSACPolicy:
    def __init__(self, base, actor):
        self.grasp = GraspCorrection(base)
        self.actor = actor

    def predict(self, obs, deterministic=True):
        if np.shape(obs) != (OBS_SIZE,) or not np.isfinite(obs).all():
            raise ValueError("expected valid arm feedback")
        tick = int(obs[6])
        g = self.grasp
        correction = None
        if tick in g.decision_ticks:
            correction, _ = self.actor.predict(g.features(obs), deterministic=deterministic)
        return g.apply(obs, correction), None

    @classmethod
    def from_sac(cls, actor):
        params = getattr(actor, "frozen_arm", {})
        if (params.get("version") != VERSION or params.get("yaw_limit_rad") != YAW_LIMIT
                or actor.observation_space.shape != (FEATURES,) or actor.action_space.shape != (1,)
                or not np.all(actor.action_space.low == -1) or not np.all(actor.action_space.high == 1)):
            raise ValueError("incompatible grasp SAC policy")
        base = ArmPolicy(params["weights"], params["ticks_per_bin"], params["yaw_center"])
        return cls(base, actor)
