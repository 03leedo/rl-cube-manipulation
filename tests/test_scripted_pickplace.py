"""스크립트 정책(목표 방향 최대 이동)으로 실제 물리에서 잡기·운반·놓기가 되는지 (#5).

정책이 할 일을 사람이 대신 해 본다. 이게 안 되면 학습해도 성공할 수 없다.
전체 20 seed + 경계 8개 결과는 records/scripted_validation.json.
"""

import math

import numpy as np
import pytest

from learning.env import PickPlaceEnv, load_config
from robot.control import ControllerConfig, PhaseController


def run_scripted(env, **reset_kwargs):
    scale = env.config["observation"]["error_scale_m"] / env.config["control"]["action_scale_xy_m"]
    obs, info = env.reset(**reset_kwargs)
    while True:
        action = np.clip(obs[8:10] * scale, -1.0, 1.0).astype(np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return info


@pytest.fixture(scope="module")
def env():
    e = PickPlaceEnv(config_path="config.yaml")
    yield e
    e.close()


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scripted_policy_succeeds(env, seed):
    info = run_scripted(env, seed=seed)
    assert info["termination_reason"] == "success", info["termination_reason"]
    assert info["bottom_inside"] and info["ik_reject_count"] == 0
    # 운반 중 손목을 돌려 큐브 변을 목표 사각형 축에 맞춘다 (yaw 0도 mod 90도)
    assert abs(math.remainder(info["cube_yaw_rad"], math.pi / 2)) < math.radians(10)


@pytest.mark.slow
def test_scripted_policy_far_corner(env):
    """먼 모서리 + yaw 0: 기울어진 고정 jaw가 큐브 옆면을 건드리던 경우."""
    info = run_scripted(env, options={"placement": {"x_m": 0.330, "y_m": 0.060, "yaw_rad": 0.0}})
    assert info["termination_reason"] == "success", info["termination_reason"]


def test_place_point_uses_offset():
    config = load_config("config.yaml")
    controller = PhaseController(config)
    offset = config["control"]["place_offset_xy_m"]
    goal = config["task"]["goal_center_xy_m"]
    assert controller.place_xy == pytest.approx((goal[0] + offset[0], goal[1] + offset[1]))
    # 보정값이 없으면 목표 중심 그대로 (실물 기본값)
    plain = {**config, "control": {k: v for k, v in config["control"].items() if k != "place_offset_xy_m"}}
    assert ControllerConfig.from_mapping(plain).place_offset_xy_m == (0.0, 0.0)
