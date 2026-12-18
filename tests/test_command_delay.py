"""명령 지연: 설정이 있을 때만, 정한 틱만큼 늦은 명령이 팔에 간다 (12/19)."""
import copy

import numpy as np

from learning.env import load_config, resolve_path
from learning.full_env import FullEnv


def applied(ticks, steps=8):
    cfg = copy.deepcopy(load_config(resolve_path('policies/free_sac_56/config_resolved.yaml')))
    cfg.setdefault('training', {})
    if ticks is not None:
        cfg['training']['command_delay_ticks'] = [ticks, ticks]
    env, sent, made = FullEnv(config=cfg), [], []
    try:
        env.reset(seed=3)
        original = env._apply_command
        env._apply_command = lambda command, m: (sent.append(command), original(command, m))
        for i in range(steps):
            env.step(np.array([.2, 0., .3 * (-1) ** i, 1., 0.]))
            made.append(env.controller._last_command)
    finally:
        env.close()
    return sent, made


def test_no_setting_means_no_delay():
    sent, made = applied(None)
    assert all(a is b for a, b in zip(sent, made))


def test_command_arrives_after_the_configured_ticks():
    sent, made = applied(3)
    assert all(v is made[0] for v in sent[:4])
    assert all(sent[i] is made[i - 3] for i in range(3, len(sent)))
