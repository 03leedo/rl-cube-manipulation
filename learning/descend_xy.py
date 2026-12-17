"""G15용 SAC. 하강 XY만 새로 학습하고 다른 단계에는 기존 actor를 사용한다."""

import torch
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.sac.policies import SACPolicy

from robot.control import Phase


class FineXY(FlattenExtractor):
    """외부 관측 형식을 유지하면서 하강 신경망 안에서만 6 mm를 1로 본다."""

    def forward(self, observations):
        return torch.cat((observations[:, :8], observations[:, 8:10] * 25,
                          observations[:, 10:]), dim=1)


class DescendXYPolicy(SACPolicy):
    """두 actor를 함께 저장해 실물 어댑터의 SAC.load와 predict를 그대로 쓴다."""

    def __init__(self, *args, xy_weight=1., **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 < xy_weight <= 1:
            raise ValueError("xy_weight must be in (0, 1]")
        self.xy_weight = xy_weight
        self.original = self.make_actor(FlattenExtractor(self.observation_space))
        self.original.requires_grad_(False)
        self.original.eval()

    def _predict(self, observation, deterministic=False):
        descend = observation[:, Phase.ALIGN_DESCEND] > 0.5
        if not descend.any():
            return self.original(observation, deterministic)
        if self.xy_weight == 1 and descend.all():
            return self.actor(observation, deterministic)
        base = self.original(observation, deterministic)
        fine = self.actor(observation, deterministic)
        mixed = (1 - self.xy_weight) * base + self.xy_weight * fine
        return torch.where(descend[:, None], mixed, base)
