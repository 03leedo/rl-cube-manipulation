"""스크립트 정책(목표 방향 최대 이동)으로 실제 물리에서 잡기·운반·놓기가 되는지 (#5).

정책이 할 일을 사람이 대신 해 본다. 이게 안 되면 학습해도 성공할 수 없다.
전체 20 seed + 경계 8개 결과는 records/scripted_validation.json.
"""

import math

import numpy as np
import pytest

from learning.env import PickPlaceEnv, load_config
from robot.control import ControllerConfig, Phase, PhaseController


def run_scripted(env, **reset_kwargs):
    scale = env.config["observation"]["error_scale_m"] / env.config["control"]["action_scale_xy_m"]
    obs, info = env.reset(**reset_kwargs)
    while True:
        action = np.clip(obs[8:10] * scale, -1.0, 1.0).astype(np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return info


MOTION_KEYS = ("joint_speed_limit_rad_s", "servo_accel_rad_s2", "servo_speed_rad_s")


@pytest.fixture(scope="module")
def env():
    # 과제가 물리적으로 가능한지만 본다. 실물 관절 움직임(#68)은 아래 별도 테스트에서 본다.
    cfg = load_config("config.yaml")
    for key in MOTION_KEYS:
        cfg["model"].pop(key, None)
    e = PickPlaceEnv(config=cfg)
    yield e
    e.close()


@pytest.mark.slow
def test_scripted_policy_with_real_joint_motion():
    """실물 드라이버 속도 제한·서보 가속도에서도 스크립트 정책이 대부분 성공한다 (#68).

    관절마다 따로 속도를 자르면 하강 중 손목이 먼저 움직여 고정 jaw가 큐브 모서리에 얹히는 회차가
    있다(seed 0~59 중 56 성공). 남은 실패는 정책이 학습으로 줄인다.
    """
    e = PickPlaceEnv(config_path="config.yaml")
    try:
        assert e.joint_speed_limit is not None and e.servo_accel is not None
        results = [run_scripted(e, seed=seed) for seed in range(10)]
        assert sum(r["termination_reason"] == "success" for r in results) >= 8
        # 실물처럼 느려진다: 예전 4.65 s → 약 7.3 s
        assert min(r["elapsed_s"] for r in results if r["success"]) > 5.5
    finally:
        e.close()


def test_lift_waits_until_gripper_settles():
    """실물 robot.runner처럼 CLOSE에서 그리퍼 각이 엔코더 한 칸 안으로 멈춘 뒤에야 든다 (#68).

    닫히는 중에 양쪽 jaw가 닿는 순간 들면 큐브가 기울어 빠졌다.
    """
    from learning.env import _ENCODER_TICK_RAD

    e = PickPlaceEnv(config_path="config.yaml")
    angles, lifted_after = [], []
    original = e._tick

    def tick(action):
        before = e.controller.phase
        if before == Phase.CLOSE:
            angles.append(e.robot.gripper_angle())
        out = original(action)
        if before == Phase.CLOSE and e.controller.phase == Phase.LIFT:
            lifted_after.append(len(angles))
        return out

    e._tick = tick
    try:
        info = run_scripted(e, seed=0)
        assert info["success"]
        assert len(lifted_after) == 1
        last = angles[: lifted_after[0]]
        assert len(last) >= 2 and abs(last[-1] - last[-2]) <= _ENCODER_TICK_RAD
    finally:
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
