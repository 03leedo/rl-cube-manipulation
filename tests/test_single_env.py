"""Continuous action contract and contact-based success for SinglePolicyEnv."""

import numpy as np
import pytest

from learning import env as legacy
from learning.env import Contacts, CubePose, SuccessConfig, load_config
from learning.single_env import SinglePolicyEnv, _CarryTracker
from robot.single import ACTION_SIZE, OBS_SIZE


def _sample(tracker, time, x, *, elevated=False, grasped=False, opened=True, commanded=None):
    cfg = tracker.config
    z = cfg.surface_z + cfg.cube_half_size + (0.03 if elevated else 0.0)
    pose = CubePose(np.array([x, 0.0, z]), yaw=0.0)
    tracker.commanded_open = opened if commanded is None else commanded
    return tracker.update(pose, Contacts(grasped, grasped, not elevated), opened, time)


def _carry(tracker):
    _sample(tracker, 0.05, 0.30, grasped=True, opened=False)
    _sample(tracker, 0.10, 0.30, elevated=True, grasped=True, opened=False)
    _sample(tracker, 0.15, 0.39, elevated=True, grasped=True, opened=False)
    assert tracker.ever_grasped and tracker.ever_lifted and tracker.carried


@pytest.mark.parametrize("case", ["push", "bounce", "vertical", "drop_outside"])
def test_scorer_rejects_unearned_release(case):
    tracker = _CarryTracker(SuccessConfig())
    if case == "bounce":
        _sample(tracker, 0.05, 0.30, elevated=True)
        _sample(tracker, 0.10, 0.39, elevated=True)
    if case == "vertical":
        # Even a real grasp and lift after pushing the cube onto the mark
        # provide no evidence of transport.
        _sample(tracker, 0.05, 0.39, grasped=True, opened=False)
        _sample(tracker, 0.10, 0.39, elevated=True, grasped=True, opened=False)
        assert tracker.ever_lifted and not tracker.carried
    if case == "drop_outside":
        _carry(tracker)
        _sample(tracker, 0.20, 0.33)
    _sample(tracker, 0.25, 0.39)
    final = _sample(tracker, 2.25, 0.39)
    assert final.released and final.supported and final.bottom_inside
    assert not final.success and not tracker.placed
    assert final.hold_elapsed_s == 0.0


def test_scorer_requires_commanded_and_measured_open_then_unbroken_hold():
    tracker = _CarryTracker(SuccessConfig())
    _carry(tracker)
    _sample(tracker, 0.2, 0.39)
    assert _sample(tracker, 1.9, 0.39).hold_elapsed_s == pytest.approx(1.7)
    assert not _sample(tracker, 2.0, 0.39, commanded=False).released
    assert not _sample(tracker, 2.1, 0.39, opened=False, commanded=True).released
    _sample(tracker, 2.2, 0.39)
    assert not _sample(tracker, 4.15, 0.39).success
    assert _sample(tracker, 4.2, 0.39).success
    tracker.reset()
    assert not (tracker.ever_grasped or tracker.ever_lifted or tracker.carried or tracker.placed)


@pytest.fixture()
def env():
    instance = SinglePolicyEnv()
    try:
        yield instance
    finally:
        instance.close()


def test_no_phase_dependency_and_one_decision_per_tick(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected old controller")

    monkeypatch.setattr(legacy, "PhaseController", forbidden)
    monkeypatch.setattr(legacy.PickPlaceEnv, "_controller_state", forbidden)
    env = SinglePolicyEnv()
    try:
        ticks = []
        env.add_tick_callback(ticks.append)
        obs, info = env.reset(seed=19)
        assert env.action_space.shape == (ACTION_SIZE,) == (5,)
        assert obs.shape == (OBS_SIZE,) == (27,)
        assert obs.dtype == np.float32 and env.observation_space.contains(obs)
        assert info["stage"] == "single SAC" and not hasattr(env, "controller")
        np.testing.assert_array_equal(obs[-5:], np.zeros(5))
        for i, grip in enumerate([-1.0, -0.4, 0.0, 0.6, 1.0], start=1):
            action = np.array([0.2, -0.1, 0.4, 0.35, grip])
            roll = env.robot.qpos()[4]
            obs, reward, term, trunc, info = env.step(action)
            assert not (term or trunc)
            assert info["ticks"] == i and info["elapsed_s"] == pytest.approx(i * env.dt)
            assert env.observation_space.contains(obs)
            np.testing.assert_array_equal(obs, env._observation())
            np.testing.assert_allclose(obs[-5:], action)
            assert reward == pytest.approx(sum(info["reward_terms"].values()))
            angle = env.gripper_closed_rad + (env.gripper_open_rad - env.gripper_closed_rad) * (grip + 1) / 2
            ctrl = env.data.ctrl[env.robot.actuators]
            assert ctrl[5] == pytest.approx(angle)
            assert ctrl[4] == pytest.approx(roll + 0.35 * env.single_spec.roll_step_rad)
        assert [record["tick"] for record in ticks] == list(range(6))
    finally:
        env.close()


def test_full_reset_distribution_and_curriculum(env):
    task = env.config["task"]
    for seed in range(12):
        rng = np.random.default_rng(seed)
        expected = [rng.uniform(*task[k]) for k in ("spawn_x_m", "spawn_y_m", "spawn_yaw_rad")]
        _, info = env.reset(seed=seed)
        np.testing.assert_array_equal(env.initial_placement, expected)
        np.testing.assert_array_equal(env.robot.qpos(), env.initial_qpos)
        assert info["gripper_angle_rad"] == pytest.approx(env.gripper_open_rad)
        assert not info["near_start"] and info["elapsed_s"] == 0
    env.set_difficulty(0)
    for x in task["spawn_x_m"]:
        for y in task["spawn_y_m"]:
            for yaw in (0.0, np.pi / 4):
                placement = {"x_m": x, "y_m": y, "yaw_rad": yaw}
                _, info = env.reset(seed=0, options={"placement": placement})
                assert info["near_start"] and not info["grasped"]
                assert info["eef_position_m"][:2] == pytest.approx([x, y], abs=0.003)
                assert info["eef_position_m"][2] > info["cube_position_m"][2]
                assert info["initial_yaw_rad"] == yaw
    env.set_difficulty(1)
    assert not env.reset(seed=7)[1]["near_start"]
    with pytest.raises(ValueError):
        env.set_difficulty(-0.05)


def test_roll_only_keeps_the_commanded_grasp_centre_fixed(env):
    # Inspect the IK solution rather than the lagging physical servo response.
    env.set_difficulty(0.0)
    env.reset(seed=10)
    point = env._grasp_center()
    before = env.robot.qpos()
    env.step([0, 0, 0, 1, 1])
    ctrl = env.data.ctrl[env.robot.actuators]
    assert ctrl[4] == pytest.approx(before[4] + env.single_spec.roll_step_rad)
    env.robot.set_pose(ctrl)
    env._mj.mj_forward(env.model, env.data)
    np.testing.assert_allclose(env._grasp_center(), point, atol=0.00025)


def test_dropout_is_sensor_only_and_seeded():
    cfg = load_config()
    cfg["training"]["observation_noise"]["cube_xy_std_m"] = 0.001
    hidden = SinglePolicyEnv(config=cfg, dropout_probability=1.0)
    clean = SinglePolicyEnv(config=cfg)
    try:
        first, _ = hidden.reset(seed=24)
        np.testing.assert_array_equal(first, clean.reset(seed=24)[0])
        for i in range(1, 4):
            obs, reward, _, _, info = hidden.step(np.zeros(5))
            other_obs, other_reward, _, _, other = clean.step(np.zeros(5))
            assert info["cube_age_s"] == pytest.approx(i * hidden.dt)
            assert not obs[20] and other_obs[20]
            np.testing.assert_array_equal(info["cube_position_m"], other["cube_position_m"])
            assert reward == other_reward
        np.testing.assert_array_equal(first, hidden.reset(seed=24)[0])
    finally:
        hidden.close()
        clean.close()


def test_idle_cannot_succeed_and_timeouts_are_truncated():
    cfg = load_config()
    cfg["task"]["time_limit_s"] = 3 * cfg["control"]["policy_period_s"]
    instance = SinglePolicyEnv(config=cfg)
    try:
        instance.reset(seed=1)
        for i in range(3):
            _, _, terminated, truncated, info = instance.step(np.zeros(5))
            assert not terminated and truncated == (i == 2)
            assert not (info["success"] or info["lifted"] or info["ever_grasped"])
            assert info["reward_terms"]["grasp"] == 0.0
        assert info["termination_reason"] == "time_limit"
        with pytest.raises(RuntimeError):
            instance.step(np.zeros(5))
    finally:
        instance.close()


def test_rejected_ik_terminates_and_bad_actions_do_not_advance(env, monkeypatch):
    env.reset(seed=3)
    for action in (np.zeros(2), np.full(5, np.nan), np.full(5, np.inf)):
        with pytest.raises(ValueError):
            env.step(action)
    assert env.data.time == 0
    monkeypatch.setattr(env.robot, "solve_ik", lambda *a, **kw: legacy.IKResult(np.zeros(4), 1, 1, False))
    for _ in range(env.max_ik_rejects):
        _, _, terminated, truncated, info = env.step(np.zeros(5))
    assert terminated and not truncated
    assert info["termination_reason"] == "ik_failure"
    assert info["ik_reject_count"] == env.max_ik_rejects
