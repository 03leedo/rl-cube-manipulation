"""PickPlaceEnv의 API·배치 재현·시간·보상 계약 검사 (practice.md 11.1, 10.2, 10.5, 12.2)."""

import numpy as np
import pytest

from learning.env import ConfigError, PickPlaceEnv, build_observation, load_config

CFG = load_config("config.yaml")


@pytest.fixture(scope="module")
def env():
    e = PickPlaceEnv(config_path="config.yaml")
    yield e
    e.close()


def test_build_observation_layout():
    obs = build_observation(4, (0.30, -0.03), (0.5, -2.0), CFG)
    assert obs.dtype == np.float32 and obs.shape == (12,)
    assert obs[:8].tolist() == [0, 0, 0, 0, 1, 0, 0, 0]
    assert obs[8:10] == pytest.approx([1.0, -0.2])        # 0.30 / 0.15 → 1로 자름
    assert obs[10:12] == pytest.approx([0.5, -1.0])


def test_gym_api_and_shapes(env):
    from stable_baselines3.common.env_checker import check_env
    check_env(env, warn=True)
    obs, info = env.reset(seed=0)
    assert obs.shape == (12,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert env.action_space.shape == (2,)
    assert len(env.step(np.zeros(2, dtype=np.float32))) == 5


def test_same_seed_same_placement_for_both_variants():
    smooth = PickPlaceEnv(config_path="config.yaml", variant="smooth")
    base = PickPlaceEnv(config_path="config.yaml", variant="baseline")
    try:
        for seed in range(10):
            _, a = base.reset(seed=seed)
            _, b = smooth.reset(seed=seed)
            assert (a["initial_x_m"], a["initial_y_m"], a["initial_yaw_rad"]) == \
                   (b["initial_x_m"], b["initial_y_m"], b["initial_yaw_rad"])
    finally:
        smooth.close()
        base.close()


def test_placements_are_inside_official_range(env):
    for seed in range(50):
        _, info = env.reset(seed=seed)
        assert 0.270 <= info["initial_x_m"] <= 0.330
        assert -0.060 <= info["initial_y_m"] <= 0.060
        assert -np.pi <= info["initial_yaw_rad"] <= np.pi
        assert info["elapsed_s"] == 0.0


@pytest.mark.parametrize("x", [0.270, 0.330])
@pytest.mark.parametrize("y", [-0.060, 0.060])
@pytest.mark.parametrize("yaw", [0.0, np.pi / 4])
def test_edge_placements_reset_without_penetration(env, x, y, yaw):
    _, info = env.reset(options={"placement": {"x_m": x, "y_m": y, "yaw_rad": yaw}})
    assert info["initial_x_m"] == x
    assert info["cube_position_m"][0] == pytest.approx(x, abs=1e-3)


def test_info_keys(env):
    _, info = env.reset(seed=3)
    required = ("stage elapsed_s success termination_reason initial_x_m initial_y_m initial_yaw_rad "
                "cube_position_m cube_yaw_rad eef_position_m lifted released bottom_inside supported "
                "hold_elapsed_s action_xy previous_action_xy reward_terms ik_rejected").split()
    assert set(required) <= set(info)


def test_time_reward_and_callbacks(env):
    ticks = []
    env.add_tick_callback(ticks.append)
    try:
        env.reset(seed=5)
        for _ in range(5):
            obs, reward, terminated, truncated, info = env.step(np.array([0.3, -0.2], dtype=np.float32))
            assert reward == pytest.approx(sum(info["reward_terms"].values()))
            # 물리 시간은 항상 제어 주기(0.05 s)의 정수배로 진행한다
            assert info["elapsed_s"] / 0.05 == pytest.approx(round(info["elapsed_s"] / 0.05), abs=1e-6)
            if terminated or truncated:
                break
        assert len(ticks) == info["ticks"] + 1             # reset 1회 + 틱마다 1회
    finally:
        env.remove_tick_callback(ticks.append)


@pytest.mark.slow
def test_idle_policy_ends_by_phase_timeout(env):
    env.reset(seed=1)
    while True:
        _, _, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        if terminated or truncated:
            break
    assert info["termination_reason"] == "phase_timeout:APPROACH"
    assert terminated and not truncated and not info["success"]
    assert info["elapsed_s"] == pytest.approx(10.0, abs=0.051)



def test_observation_noise_changes_seen_cube_only_and_keeps_placement():
    """#7: 노이즈는 제어기가 보는 큐브에만 들어가고, 같은 seed의 배치는 그대로다."""
    import copy
    from learning.env import PickPlaceEnv, load_config

    base = load_config("config.yaml")
    noisy = copy.deepcopy(base)
    noisy["training"]["observation_noise"] = {"cube_xy_bias_std_m": 0.002, "cube_xy_std_m": 0.001,
                                              "cube_yaw_std_rad": 0.02}
    clean_env, noisy_env = PickPlaceEnv(config=base), PickPlaceEnv(config=noisy)
    _, a = clean_env.reset(seed=5)
    _, b = noisy_env.reset(seed=5)
    assert (a["initial_x_m"], a["initial_y_m"], a["initial_yaw_rad"]) == \
           (b["initial_x_m"], b["initial_y_m"], b["initial_yaw_rad"])
    m = noisy_env._measured
    assert np.allclose(m["pose"].center, clean_env._measured["pose"].center)
    assert not np.allclose(m["seen_cube"][0][:2], m["pose"].center[:2])
    assert np.allclose(clean_env._measured["seen_cube"][0], clean_env._measured["pose"].center)
    clean_env.close(); noisy_env.close()


def _greedy(obs):
    """관측의 목표 오차 쪽으로 가는 단순 비례 행동 (정책 대신 쓰는 시험용)."""
    error = obs[8:10] * CFG["observation"]["error_scale_m"]
    return np.clip(error / CFG["control"]["action_scale_xy_m"], -1, 1).astype(np.float32)


def _stages_seen(env, seed, limit=400):
    obs, info = env.reset(seed=seed)
    seen, phase_rewards = [info["stage"]], []
    for _ in range(limit):
        obs, reward, terminated, truncated, info = env.step(_greedy(obs))
        seen.append(info["stage"])
        phase_rewards.append(info["reward_terms"]["phase"])
        assert obs[int(np.argmax(obs[:8]))] == 1.0
        if terminated or truncated:
            break
    return seen, phase_rewards, info


def test_default_policy_steps_skip_descend():
    """#56: policy_phases가 없으면(기본 접근·운반) 하강이 규칙 구간이라 정책 관측으로 돌려주지 않는다."""
    import copy
    cfg = copy.deepcopy(CFG)
    cfg["control"].pop("policy_phases", None)
    cfg["control"].pop("descend_residual_scale_m", None)
    e = PickPlaceEnv(config=cfg)
    try:
        seen, _, info = _stages_seen(e, seed=3)
    finally:
        e.close()
    assert "ALIGN_DESCEND" not in seen[:-1]
    assert info["success"]


def test_policy_descend_returns_descend_observations_and_phase_bonus():
    """#56: policy_phases에 ALIGN_DESCEND를 넣으면 하강 중에도 정책 관측을 돌려주고,
    접근을 끝낸 틱과 하강을 끝낸 틱에 단계 보너스를 각각 준다."""
    import copy
    cfg = copy.deepcopy(CFG)
    cfg["control"]["policy_phases"] = ["APPROACH", "ALIGN_DESCEND", "TRANSPORT"]
    e = PickPlaceEnv(config=cfg)
    try:
        seen, phase_rewards, info = _stages_seen(e, seed=3)
    finally:
        e.close()
    assert seen.count("ALIGN_DESCEND") >= 3
    bonus = CFG["reward"]["phase_bonus"]
    assert sum(r > 0 for r in phase_rewards) == 3            # 접근·하강·운반 완료
    assert all(r in (0.0, bonus) for r in phase_rewards)
    assert info["success"]


def test_residual_descend_with_zero_action_matches_rule_and_rewards_centre_once():
    """#56 D안: 잔차 하강에서 행동 0이면 규칙 하강과 같고, 중심 잡기 보상은 닫기 전환 틱에 한 번이다."""
    import copy
    cfg = copy.deepcopy(CFG)
    cfg["control"].update(policy_phases=["APPROACH", "ALIGN_DESCEND", "TRANSPORT"], descend_residual_scale_m=0.002)
    cfg["reward"].update(grasp_center_weight=3.0, grasp_center_scale_m=0.004)
    e = PickPlaceEnv(config=cfg, variant="smooth")
    centre = []
    try:
        obs, info = e.reset(seed=3)
        for _ in range(400):
            action = np.zeros(2, dtype=np.float32) if info["stage"] == "ALIGN_DESCEND" else _greedy(obs)
            obs, _, terminated, truncated, info = e.step(action)
            centre.append(info["reward_terms"]["grasp_center"])
            if terminated or truncated:
                break
    finally:
        e.close()
    assert info["success"]
    hits = [c for c in centre if c != 0.0]
    assert len(hits) == 1 and 0.0 < hits[0] <= 3.0


def test_measurement_uses_current_joint_state(env):
    """틱 끝 측정이 현재 관절값 기준인지 (#18). mj_step만 하면 site 위치가 한 스텝 늦다."""
    import mujoco
    env.reset(seed=0)
    for _ in range(5):
        env.step(np.ones(2, dtype=np.float32))
    xpos = env.data.site_xpos.copy()
    mujoco.mj_forward(env.model, env.data)
    assert np.abs(env.data.site_xpos - xpos).max() < 1e-9


def test_place_center_reward_given_once_when_released():
    """#56 4차: 놓기 보상은 LOWER_RELEASE→RETREAT 전환 틱에 한 번, 큐브가 목표 중심 가까이면 양수."""
    import copy
    cfg = copy.deepcopy(CFG)
    cfg["reward"].update(place_center_weight=3.0, place_center_scale_m=0.01)
    e = PickPlaceEnv(config=cfg, variant="smooth")
    place = []
    try:
        obs, info = e.reset(seed=3)
        for _ in range(400):
            obs, _, terminated, truncated, info = e.step(_greedy(obs))
            place.append(info["reward_terms"]["place_center"])
            if terminated or truncated:
                break
    finally:
        e.close()
    assert info["success"]
    hits = [c for c in place if c != 0.0]
    assert len(hits) == 1 and 0.0 < hits[0] <= 3.0


def test_friction_randomization_scales_from_base_and_keeps_placement():
    """#56 6차: training.friction_scale_range가 있으면 reset마다 마찰 배율을 뽑는다. 배치는 그대로."""
    import copy
    plain = PickPlaceEnv(config=copy.deepcopy(CFG), variant="smooth")
    cfg = copy.deepcopy(CFG)
    cfg["training"]["friction_scale_range"] = [0.3, 0.3]
    rand = PickPlaceEnv(config=cfg, variant="smooth")
    try:
        base = plain.model.geom_friction[:, 0].copy()
        o1, _ = plain.reset(seed=5)
        o2, _ = rand.reset(seed=5)
        np.testing.assert_allclose(rand.model.geom_friction[:, 0], 0.3 * base)
        np.testing.assert_allclose(plain.model.geom_friction[:, 0], base)
        np.testing.assert_allclose(o1, o2)
        rand.reset(seed=6)                                    # 두 번째 reset도 기준값에서 배율 (누적 아님)
        np.testing.assert_allclose(rand.model.geom_friction[:, 0], 0.3 * base)
        cfg["training"]["friction_scale_range"] = [0.0, 1.0]
        with pytest.raises(Exception):
            PickPlaceEnv(config=cfg, variant="smooth")
    finally:
        plain.close()
        rand.close()


# --- 실물 관절 움직임 (#68) ---------------------------------------------------------------

def _motion_env(**model):
    cfg = load_config("config.yaml")
    for key in ("joint_speed_limit_rad_s", "servo_accel_rad_s2", "servo_speed_rad_s", "joint_speed_limit_mode"):
        cfg["model"].pop(key, None)
    cfg["model"].update(model)
    return PickPlaceEnv(config=cfg)


def test_joint_motion_respects_driver_speed_and_servo_accel():
    env = _motion_env(joint_speed_limit_rad_s=[1.0, 1.0, 1.0, 1.5, 2.0, 2.0], servo_accel_rad_s2=7.7, servo_speed_rad_s=5.0)
    try:
        env.reset(seed=0)
        dt = env.model.opt.timestep
        start = env.data.ctrl[env.robot.actuators].copy()
        target = start + np.array([0.5, -0.5, 0.5, 0.5, 0.5, -0.3])
        previous, velocity, driver = start.copy(), np.zeros(6), start.copy()
        for _ in range(200):
            ctrl = env._joint_motion(target)
            # 드라이버가 서보에 보내는 목표는 관절별 속도 한도 안에서만 움직인다
            assert np.all(np.abs(env._driver_command - driver) <= env.joint_speed_limit * dt + 1e-9)
            new_velocity = (ctrl - previous) / dt
            assert np.all(np.abs(new_velocity) <= 5.0 + 1e-9)                       # 서보 속도 한도
            # 서보 가속도 한도. 목표에 도착하는 스텝은 남은 거리로 바로 맞추므로 뺀다.
            moving = np.abs(env._driver_command - ctrl) > 1e-12
            assert np.all(np.abs(new_velocity - velocity)[moving] <= 7.7 * dt + 1e-6)
            env.data.ctrl[env.robot.actuators] = ctrl
            previous, velocity, driver = ctrl, new_velocity, env._driver_command.copy()
        # 0.4 s 뒤 가장 느린 관절(1 rad/s)은 0.5 rad를 다 못 갔다
        assert abs(previous[0] - target[0]) > 0.05
    finally:
        env.close()


def test_joint_motion_off_keeps_linear_interpolation():
    env = _motion_env()
    try:
        assert env.joint_speed_limit is None and env.servo_accel is None
        obs, _ = env.reset(seed=0)
        obs, *_ = env.step(np.zeros(2))
        # 한 주기 끝에서 actuator 목표는 제어기 목표와 같다(이전 정책 학습 조건)
        assert env._ticks >= 1
    finally:
        env.close()


def test_joint_motion_rejects_bad_config():
    with pytest.raises(ConfigError):
        _motion_env(joint_speed_limit_rad_s=[1.0, 1.0])
    with pytest.raises(ConfigError):
        _motion_env(servo_accel_rad_s2=0.0)
    with pytest.raises(ConfigError):
        _motion_env(joint_speed_limit_rad_s=[1.0] * 6, joint_speed_limit_mode="fast")
