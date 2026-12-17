"""잡기(하강 XY)와 내려놓기(놓기 XY)를 SAC actor가 정하는 G15용 정책.

- APPROACH·TRANSPORT: 12/16 실물에서 쓴 원본 SAC actor (동결)
- ALIGN_DESCEND(잡기): 원본 75% + 하강 SAC 25% (policies/descend_xy_sac, 동결)
- LOWER_RELEASE(내려놓기): 이 모델에서 새로 학습하는 actor

외부 관측 12개와 행동 2개는 그대로라 실물 어댑터의 SAC.load와 predict를 바꾸지 않는다.
"""

import torch
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.sac.policies import SACPolicy

from learning.descend_xy import FineXY
from robot.control import Phase


class GraspPlacePolicy(SACPolicy):
    def __init__(self, *args, xy_weight=0.25, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 < xy_weight <= 1:
            raise ValueError("xy_weight must be in (0, 1]")
        self.xy_weight = xy_weight
        self.original = self.make_actor(FlattenExtractor(self.observation_space))
        self.descend = self.make_actor(FineXY(self.observation_space))
        for frozen in (self.original, self.descend):
            frozen.requires_grad_(False)
            frozen.eval()

    def load_frozen(self, descend_policy):
        """policies/descend_xy_sac의 DescendXYPolicy에서 두 actor를 복사한다."""
        self.original.load_state_dict(descend_policy.original.state_dict())
        self.descend.load_state_dict(descend_policy.actor.state_dict())
        self.xy_weight = float(descend_policy.xy_weight)

    def _predict(self, observation, deterministic=False):
        place = observation[:, Phase.LOWER_RELEASE] > 0.5
        descend = observation[:, Phase.ALIGN_DESCEND] > 0.5
        if place.all():
            return self.actor(observation, deterministic)
        action = self.original(observation, deterministic)
        if descend.any():
            fine = self.descend(observation, deterministic)
            mixed = (1 - self.xy_weight) * action + self.xy_weight * fine
            action = torch.where(descend[:, None], mixed, action)
        if place.any():
            action = torch.where(place[:, None], self.actor(observation, deterministic), action)
        return action
