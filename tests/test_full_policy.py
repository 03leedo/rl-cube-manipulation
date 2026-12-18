"""#73 규칙 최소화(full) 모드: 정책이 xyz·손목·그리퍼를 정하고 단계는 측정 사건으로만 바뀐다."""
import copy
import math

import numpy as np
import pytest

from learning.env import ConfigError, PickPlaceEnv, load_config
from robot.control import ControllerState, Phase, PhaseController


def _config():
    cfg = copy.deepcopy(load_config("config.yaml"))
    cfg["control"].update({"policy_mode": "full", "action_size": 6, "policy_yaw_scale_rad": math.pi / 4})
    cfg["observation"].update({"version": "g15_full_v2", "size": 24})
    return cfg


def _state(**kw):
    base = dict(eef_position_m=(0.30, 0.0, 0.06), cube_position_m=(0.30, 0.0, 0.0125), cube_yaw_rad=0.0,
                gripper_yaw_rad=math.pi / 2, gripper_open=True)
    base.update(kw)
    return ControllerState(**base)


def test_full_mode_needs_five_actions_and_moves_by_action():
    c = PhaseController(_config())
    assert c.action_size == 6 and c.policy_active
    with pytest.raises(ValueError):
        c.update(_state(), (0.0, 0.0, 0.0), 0.05)
    cmd, phase = c.update(_state(), (1.0, -1.0, -1.0, 0.0, 0.0, 0.0), 0.05)
    cfg = c.config
    assert phase == Phase.APPROACH and cmd.gripper_open and cmd.policy_used
    assert cmd.target_position_m[0] == pytest.approx(0.30 + cfg.action_scale_xy_m)
    assert cmd.target_position_m[1] == pytest.approx(-cfg.action_scale_xy_m)
    assert cmd.target_position_m[2] == pytest.approx(0.06 - cfg.action_scale_z_m)


def test_full_mode_height_is_clamped_to_safety_limits():
    c = PhaseController(_config())
    low = _state(eef_position_m=(0.30, 0.0, c.config.min_z))
    cmd, _ = c.update(low, (0.0, 0.0, -1.0, 0.0, 0.0, 0.0), 0.05)
    assert cmd.target_position_m[2] == pytest.approx(c.config.min_z)


def test_full_mode_phases_follow_gripper_command_and_measurement():
    c = PhaseController(_config())
    _, phase = c.update(_state(), (0, 0, 0, 0.0, 0, -1.0), 0.05)       # 닫기 명령
    assert phase == Phase.CLOSE
    _, phase = c.update(_state(), (0, 0, 0, 0.0, 0, 1.0), 0.05)        # 다시 열기 → 접근으로
    assert phase == Phase.APPROACH
    c.update(_state(), (0, 0, 0, 0.0, 0, -1.0), 0.05)
    _, phase = c.update(_state(), (0, 0, 0, 0.0, 0, 0.0), 0.05)        # 사이 값은 명령 유지
    assert phase == Phase.CLOSE
    held = _state(gripper_open=False, grasped=True)
    _, phase = c.update(held, (0, 0, 0, 0.0, 0, -1.0), 0.05)
    assert phase == Phase.LIFT
    _, phase = c.update(_state(gripper_open=False, grasped=True, lifted=True), (0, 0, 1, 0.0, 0, -1), 0.05)
    assert phase == Phase.TRANSPORT
    _, phase = c.update(_state(gripper_open=False, grasped=True, lifted=True), (0, 0, 0, 0.0, 0, 1.0), 0.05)
    assert phase == Phase.LOWER_RELEASE
    released = _state(gripper_open=True, released=True, supported=True)
    _, phase = c.update(released, (0, 0, 0, 0.0, 0, 1.0), 0.05)
    assert phase == Phase.HOLD


def test_full_mode_drop_while_carrying_fails():
    c = PhaseController(_config())
    c.update(_state(), (0, 0, 0, 0.0, 0, -1.0), 0.05)
    c.update(_state(gripper_open=False, grasped=True), (0, 0, 0, 0.0, 0, -1.0), 0.05)
    cmd, _ = c.update(_state(gripper_open=False, grasped=False), (0, 0, 0, 0.0, 0, -1.0), 0.05)
    assert cmd.done and cmd.reason == "grasp_lost"


def test_full_observation_size_and_range():
    c = PhaseController(_config())
    obs = c.full_observation(_state(), 0.15)
    assert len(obs) == PhaseController.FULL_OBSERVATION_SIZE == 24
    assert all(-1.0 <= v <= 1.0 for v in obs)


def test_full_env_runs_and_rejects_wrong_contract():
    env = PickPlaceEnv(config=_config())
    try:
        obs, _ = env.reset(seed=1)
        assert obs.shape == (24,) and env.action_space.shape == (6,)
        for _ in range(5):
            obs, r, term, trunc, info = env.step(np.array([0.2, 0.0, -0.5, 0.0, 0.0, 1.0], np.float32))
        assert np.isfinite(r) and info["stage"] == "APPROACH"
    finally:
        env.close()
    bad = _config(); bad["observation"].update({"version": "g15_xy_phase8_prev2_yaw_v1", "size": 14})
    with pytest.raises(ConfigError):
        PickPlaceEnv(config=bad)


def test_full_env_no_bonus_for_close_command_alone():
    cfg = _config(); cfg["reward"]["phase_bonus"] = 2.0
    env = PickPlaceEnv(config=cfg)
    try:
        env.reset(seed=1)
        bonus = []
        for g in (-1.0, 1.0, -1.0, 1.0):
            env.step(np.array([0, 0, 0, 0, 0, g], np.float32))
            bonus.append(env._last_terms["phase"])
        assert bonus == [0.0, 0.0, 0.0, 0.0]          # 닫기 명령만으로는 보너스 없음
    finally:
        env.close()


def test_full_mode_policy_chooses_pitch_within_range():
    c = PhaseController(_config())
    lo, hi = c.config.pitch_range_rad
    for a, want in ((-1.0, lo), (1.0, hi), (0.0, 0.5 * (lo + hi))):
        c.reset()
        cmd, _ = c.update(_state(), (0.0, 0.0, 0.0, a, 0.0, 0.0), 0.05)
        assert cmd.pitch_rad == pytest.approx(want)


def test_full_env_ik_uses_policy_pitch():
    env = PickPlaceEnv(config=_config())
    try:
        env.reset(seed=2)
        lo, hi = env.controller.config.pitch_range_rad
        for _ in range(30):
            env.step(np.array([0, 0, 0, 1.0, 0, 1.0], np.float32))
        assert float(env.robot.qpos()[1:4].sum()) == pytest.approx(hi, abs=0.05)
    finally:
        env.close()


def test_full_env_start_pitch_is_randomized():
    cfg = _config()
    cfg["model"]["initial_grasp_center_range"] = {"x_m": [0.22, 0.26], "y_m": [-0.05, 0.05], "z_m": [0.07, 0.08],
                                                  "pitch_rad": [0.4, 1.2]}
    env = PickPlaceEnv(config=cfg)
    try:
        pitches = []
        for seed in range(6):
            env.reset(seed=seed)
            pitches.append(float(env.robot.qpos()[1:4].sum()))
        assert max(pitches) - min(pitches) > 0.2
    finally:
        env.close()


def test_full_goal_above_cube_when_far():
    cfg = _config()
    cfg["control"]["full_goal_above_cube"] = True
    c = PhaseController(cfg)
    far = _state(eef_position_m=(0.22, 0.05, 0.06))
    near = _state(eef_position_m=(0.30, 0.0, 0.06))
    assert c.goal_xyz(far)[2] == pytest.approx(c.config.approach_height_m)
    assert c.goal_xyz(near)[2] == pytest.approx(c.config.grasp_height_m)
    assert PhaseController(_config()).goal_xyz(far)[2] == pytest.approx(c.config.grasp_height_m)


def test_full_env_no_grasp_bonus_for_off_centre_grasp():
    cfg = _config()
    cfg["reward"]["grasp_valid_radius_m"] = 0.012
    env = PickPlaceEnv(config=cfg)
    try:
        env.reset(seed=3)
        from robot.control import Phase
        env.controller.phase = Phase.CLOSE
        before = set(env._bonus_phases)
        assert env.reward_config.grasp_valid_radius_m == 0.012 and before == set()
    finally:
        env.close()



def test_full_v3_adds_jaw_frame_features():
    c = PhaseController(_config())
    st = _state(eef_position_m=(0.30, 0.0, 0.03), cube_position_m=(0.31, 0.0, 0.0125), gripper_yaw_rad=0.0,
                tip_position_m=(0.30, -0.02, 0.05))
    v2 = c.full_observation(st, 0.05)
    v3 = c.full_observation(st, 0.05, "g15_full_v3")
    assert len(v2) == 24 and len(v3) == 29 and v3[:24] == v2
    assert v3[24] == pytest.approx(0.2) and v3[25] == pytest.approx(0.0)        # jaw 축(u) 방향 10 mm
    assert v3[26] == pytest.approx(0.2) and v3[27] == pytest.approx(0.4)        # tip 기준 (10, 20) mm
    assert v3[28] == pytest.approx((0.05 - 0.0125) / 0.05)
    rotated = c.full_observation(_state(eef_position_m=(0.30, 0.0, 0.03), cube_position_m=(0.31, 0.0, 0.0125),
                                        gripper_yaw_rad=math.pi / 2), 0.05, "g15_full_v3")
    assert rotated[24] == pytest.approx(0.0, abs=1e-9) and rotated[25] == pytest.approx(-0.2)


def test_full_env_v3_observation_size():
    cfg = _config()
    cfg["observation"].update({"version": "g15_full_v3", "size": 29})
    env = PickPlaceEnv(config=cfg)
    try:
        obs, _ = env.reset(seed=1)
        assert obs.shape == (29,) and np.all(np.abs(obs) <= 1.0)
    finally:
        env.close()



def test_full_v4_estimates_cube_in_hand_from_grasp_offset():
    c = PhaseController(_config())
    st = _state(eef_position_m=(0.30, 0.0, 0.02), cube_position_m=(0.31, 0.0, 0.0125), gripper_yaw_rad=0.0)
    c.update(st, (0, 0, 0, 0.0, 0, -1.0), 0.05)                              # 닫기
    held = _state(eef_position_m=(0.30, 0.0, 0.02), cube_position_m=(0.31, 0.0, 0.0125), gripper_yaw_rad=0.0,
                  gripper_open=False, grasped=True)
    c.update(held, (0, 0, 0, 0.0, 0, -1.0), 0.05)
    assert c.phase >= Phase.LIFT
    moved = _state(eef_position_m=(0.20, 0.10, 0.06), cube_position_m=(0.31, 0.0, 0.0125),   # 가려진 옛 관측
                   gripper_yaw_rad=math.pi / 2, gripper_open=False, grasped=True)
    x, y = c.cube_xy_estimate(moved)
    assert x == pytest.approx(0.20) and y == pytest.approx(0.11)             # 손목 90도 → 어긋남도 90도
    obs = c.full_observation(moved, 0.05, "g15_full_v4")
    assert len(obs) == 31


def test_pitch_fallbacks_nearest_first_and_off_by_default():
    from learning.env import pitch_fallbacks, IKConfig
    assert pitch_fallbacks(0.6, 0.0) == []
    got = pitch_fallbacks(0.6, 0.1)
    assert [round(v, 3) for v in got] == [0.65, 0.55, 0.7, 0.5]
    assert IKConfig().pitch_fallback_rad == 0.0


def test_full_v5_turn_feature_is_continuous_at_45_degrees():
    c = PhaseController(_config())
    normal = c._arm_normal_yaw(_state(cube_position_m=(0.31, 0.0, 0.0125)))
    a = c.full_observation(_state(cube_position_m=(0.31, 0.0, 0.0125), cube_yaw_rad=normal + math.radians(44)), 0.05, "g15_full_v5")
    b = c.full_observation(_state(cube_position_m=(0.31, 0.0, 0.0125), cube_yaw_rad=normal + math.radians(46)), 0.05, "g15_full_v5")
    assert len(a) == 32 and a[:31] == c.full_observation(_state(cube_position_m=(0.31, 0.0, 0.0125),
                                                                 cube_yaw_rad=normal + math.radians(44)), 0.05, "g15_full_v4")
    assert a[-1] == pytest.approx(b[-1], abs=0.01) and a[-1] < -0.99


def test_released_cube_estimate_stays_where_it_was_released():
    c = PhaseController(_config())
    st = _state(eef_position_m=(0.30, 0.0, 0.02), cube_position_m=(0.31, 0.0, 0.0125), gripper_yaw_rad=0.0)
    c.update(st, (0, 0, 0, 0.0, 0, -1.0), 0.05)
    held = _state(eef_position_m=(0.30, 0.0, 0.02), cube_position_m=(0.31, 0.0, 0.0125), gripper_yaw_rad=0.0,
                  gripper_open=False, grasped=True, lifted=True)
    c.update(held, (0, 0, 0, 0.0, 0, -1.0), 0.05)
    c.update(held, (0, 0, 0, 0.0, 0, 1.0), 0.05)                              # 놓기 명령
    assert c.phase == Phase.LOWER_RELEASE
    released = _state(eef_position_m=(0.30, 0.0, 0.02), cube_position_m=(0.31, 0.0, 0.0125), gripper_yaw_rad=0.0,
                      gripper_open=True, released=True, supported=True)
    c.update(released, (0, 0, 0, 0.0, 0, 1.0), 0.05)
    assert c.phase == Phase.HOLD
    away = _state(eef_position_m=(0.25, 0.05, 0.03), cube_position_m=(0.31, 0.0, 0.0125), gripper_yaw_rad=1.0,
                  gripper_open=True, released=True, supported=True)
    x, y = c.cube_xy_estimate(away)                                           # 손이 움직여도 놓은 자리 그대로
    assert x == pytest.approx(0.31) and y == pytest.approx(0.0)


def test_grasp_center_jitter_shifts_only_what_controller_sees():
    cfg = copy.deepcopy(load_config("config.yaml"))
    cfg["control"].update({"policy_mode": "full", "action_size": 6, "policy_yaw_scale_rad": math.pi / 4})
    cfg["observation"].update({"version": "g15_full_v2", "size": 24})
    cfg.setdefault("training", {})["grasp_center_jitter_m"] = [0.004, 0.004, 0.004]
    env = PickPlaceEnv(config=cfg)
    env.reset(seed=3)
    m = env._measured
    err = np.linalg.norm(m["eef_seen"] - m["eef"])
    assert 0.0 < err <= 0.004 * math.sqrt(3) + 1e-9
    state = env._controller_state(m)
    assert np.allclose(state.eef_position_m, m["eef_seen"])
    cfg["training"]["grasp_center_jitter_m"] = None
    env2 = PickPlaceEnv(config=cfg)
    env2.reset(seed=3)
    assert "eef_seen" not in env2._measured


def test_real_pose_limit_ends_episode_like_real_arm():
    cfg = _config()
    cfg.setdefault("training", {})["real_pose_limits"] = {"Y_LIMIT": [-0.001, 0.001]}
    env = PickPlaceEnv(config=cfg)
    env.reset(seed=0)
    done, reason = False, ""
    for _ in range(40):
        _, _, term, trunc, info = env.step(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))
        if term or trunc:
            done, reason = True, info["termination_reason"]
            break
    assert done and reason == "pose_limit:Y_LIMIT"
