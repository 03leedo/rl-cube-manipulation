"""관측·행동 칸이 늘어난 SAC 정책으로 기존 가중치를 옮긴다 (#71).

새 관측 칸은 기존 관측 뒤에, 새 행동 칸은 기존 행동 뒤에 붙는다고 가정한다.
- actor 첫 층(입력 = 관측): 기존 관측 열은 그대로, 새 관측 열은 0
- actor 출력(mu, log_std): 기존 행동 행은 그대로, 새 행동 행은 가중치 0
  (mu bias 0 = 새 행동 0, log_std bias는 기존 행동들의 평균으로 시작)
- critic 첫 층(입력 = 관측 + 행동): 관측 열·행동 열을 각자 새 위치로, 새 열은 0
옮긴 직후 정책은 새 입력을 무시하고 새 행동 평균 0을 내므로, 기존 정책과 같은 동작에서 학습을 이어 간다.
"""
import torch


def widen_state_dict(source: dict, target: dict, old_obs: int, old_act: int) -> dict:
    out = {}
    for name, new in target.items():
        old = source.get(name)
        if old is None:
            raise ValueError(f"missing parameter in source policy: {name}")
        if old.shape == new.shape:
            out[name] = old.clone()
            continue
        w = torch.zeros_like(new)
        if new.dim() == 2 and old.shape[0] == new.shape[0] and old.shape[1] == old_obs:
            w[:, :old_obs] = old                                    # actor 첫 층
        elif new.dim() == 2 and old.shape[0] == new.shape[0] and old.shape[1] == old_obs + old_act:
            grow = new.shape[1] - old.shape[1]
            # 관측과 행동이 각각 얼마나 늘었는지는 actor 첫 층에서 알 수 있다
            new_obs = _actor_obs(target, old_obs)
            new_act = new.shape[1] - new_obs
            if new_obs < old_obs or new_act < old_act or new_obs + new_act - old_obs - old_act != grow:
                raise ValueError(f"cannot widen {name}")
            w[:, :old_obs] = old[:, :old_obs]                        # critic 첫 층: 관측
            w[:, new_obs:new_obs + old_act] = old[:, old_obs:]       # critic 첫 층: 행동
        elif new.dim() == 2 and old.shape[1] == new.shape[1] and old.shape[0] == old_act:
            w[:old_act] = old                                       # actor 출력 가중치
        elif new.dim() == 1 and old.shape[0] == old_act:
            w[:old_act] = old                                       # actor 출력 bias
            if "log_std" in name:
                w[old_act:] = old.mean()
        else:
            raise ValueError(f"cannot widen {name}: {tuple(old.shape)} -> {tuple(new.shape)}")
        out[name] = w
    return out


def _actor_obs(target: dict, old_obs: int) -> int:
    for name, value in target.items():
        if name.startswith("actor.latent_pi.0.") and name.endswith("weight"):
            return int(value.shape[1])
    raise ValueError("actor first layer not found")
