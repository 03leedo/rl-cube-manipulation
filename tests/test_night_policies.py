"""밤새 학습한 정책: 실물 실행 설정과 맞고, 측정 어긋남은 학습 설정을 켰을 때만 생긴다 (12/19)."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from learning.env import load_config
from learning.full_env import FullEnv
from robot.adapter import load_policy, policy_config, read_yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = sorted((ROOT / 'policies/night').glob('*/policy_final.zip'))


@pytest.mark.parametrize('model', MODELS, ids=lambda p: p.parent.name)
def test_runner_accepts_policy_with_the_successful_real_settings(model):
    path = model.with_name('config.yaml')
    load_policy(model, path, policy_config(read_yaml(path), path, model))
    proven = yaml.safe_load((ROOT / 'policies/final/left7/config.yaml').read_text(encoding='utf-8'))
    mine = yaml.safe_load(path.read_text(encoding='utf-8'))
    assert mine['real'] == proven['real']


def test_mismatch_is_training_only_and_measured_pose_follows_it():
    cfg = load_config(ROOT / 'policies/free_sac_56_mix/config_resolved.yaml')
    env = FullEnv(config=cfg)
    env.reset(seed=3)
    assert not env._shift.any() and env._twist == 0
    cfg['training']['mismatch'] = dict(xy_m=.008, z_m=.003, yaw_rad=.14)
    env = FullEnv(config=cfg)
    env.reset(seed=3)
    state = env._controller_state(env._measured)
    assert np.allclose(np.add(state.eef_position_m, env._shift), env._measured['eef'])
    assert 0 < np.hypot(*env._shift[:2]) <= .008 and abs(env._twist) <= .14


def test_servo_response_is_optional_and_slows_the_joints():
    cfg = load_config(ROOT / 'policies/free_sac_56_mix/config_resolved.yaml')
    cfg['training'].pop('servo_response', None)
    moved = []
    for response in (None, dict(delay_s=[.08, .08], tau_s=[.1, .1])):
        if response:
            cfg['training']['servo_response'] = response
        env = FullEnv(config=cfg)
        env.reset(seed=3)
        assert (env._response is None) == (response is None)
        start = np.array(env._measured['eef'])
        for _ in range(4):
            env.step(np.array([1, 0, 0, 0, 0], np.float32))
        moved.append(np.linalg.norm(env._measured['eef'] - start))
    assert moved[1] < moved[0]
