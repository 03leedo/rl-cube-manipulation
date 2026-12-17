"""단계 제어기가 없는 MuJoCo 실험의 행동·판정·학습 계약."""

import numpy as np
import pytest

from learning import env as sim
from learning import evaluate
from learning.arm import ArmEnv, ArmPolicy, arm_config
from learning.train_arm import _fork, _rollout


@pytest.fixture(scope="module")
def arm():
    env = ArmEnv()
    yield env
    env.close()


def test_config_drops_hybrid_controls():
    cfg = sim.load_config()
    original = arm_config(cfg)
    cfg["control"].update(place_offset_xy_m=[1, 2], transport_action_smoothing=.9,
                          grasp_height_m=.4, approach_height_m=.1, policy_phases=[])
    cfg["model"]["ik"]["fixed_joint_pitch_rad"] = 1.4
    assert original == arm_config(cfg)
    assert original["observation"]["size"] == 7
    assert set(original["control"]) == {"action_size", "gripper_open_rad", "gripper_closed_rad",
                                        "policy_period_s"}
    assert "real" not in original


def test_policy_alone_commands_all_axes_and_one_tick(arm, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a phase controller was called")

    monkeypatch.setattr(sim, "PhaseController", forbidden)
    obs, init = arm.reset(seed=1337)
    assert arm.observation_space.contains(obs)
    assert arm.action_space.shape == (6,)
    calls = []
    servo = ArmEnv._servo

    def record(self, m, target, yaw, period, opened, *, pitch_rad):
        calls.append((target - m["eef"], yaw, period, opened, pitch_rad))
        servo(self, m, target, yaw, period, opened, pitch_rad=pitch_rad)

    monkeypatch.setattr(ArmEnv, "_servo", record)
    for i, sign in enumerate((1., -1., 1., -1.), start=1):
        a = np.array([.3, -.4, .5, .2, -.3, 1.]) * sign
        obs, reward, done, timeout, info = arm.step(a)
        assert not done and not timeout
        assert info["ticks"] == i == len(calls)
        assert info["elapsed_s"] == pytest.approx(i * arm.dt)
        assert reward == pytest.approx(sum(info["reward_terms"].values()))
        delta, yaw, period, opened, pitch = calls[-1]
        assert delta == pytest.approx(arm.max_eef_step * a[:3])
        assert yaw == pytest.approx(np.pi / 2 + a[4])
        assert period == pytest.approx(2 * np.pi)
        assert pitch == pytest.approx(.95 + .25 * a[3])
        assert opened is (sign > 0)
        assert obs[-1] == i and info["stage"] == init["stage"] == "ARM_RL"


def test_invalid_actions_do_not_advance_physics(arm):
    arm.reset(seed=33)
    for action in ([0., 0.], np.full(6, np.nan), np.full(6, np.inf), np.zeros((2, 3))):
        with pytest.raises(ValueError):
            arm.step(action)
    assert arm.data.time == 0


def test_success_needs_real_grasp_then_open_command_and_feedback(arm):
    arm.reset(seed=11)
    pose = sim.CubePose(np.array([*arm.goal, .04]), 0.)
    assert not arm._update_success(pose, sim.Contacts(surface=False), True, False).lifted
    assert arm._update_success(pose, sim.Contacts(True, True, False), False, True).lifted
    pose.center[2] = arm.success_config.surface_z + arm.success_config.cube_half_size
    assert not arm._update_success(pose, sim.Contacts(), True, False).released
    arm._open_cmd = True
    assert not arm._update_success(pose, sim.Contacts(), False, False).released
    assert arm._update_success(pose, sim.Contacts(), True, False).released
    arm.data.time = arm.success_config.hold_seconds - arm.dt
    assert not arm._update_success(pose, sim.Contacts(), True, False).success
    arm.data.time += arm.dt
    assert arm._update_success(pose, sim.Contacts(), True, False).success


def test_saved_policy_and_training_forks_replay_identically(arm, tmp_path):
    weights = np.random.default_rng(55).normal(size=(3, 8))
    policy = ArmPolicy(weights, 4)
    path = tmp_path / "policy.npz"
    policy.save(path)
    loaded = ArmPolicy.load(path)
    arm.reset(seed=121)
    _rollout(arm, policy, 5)
    initial = arm.data.qpos.copy()
    child = _fork(arm)
    expected = _rollout(child, loaded, 10)
    np.testing.assert_array_equal(arm.data.qpos, initial)
    assert arm._ticks == 5 and len(arm._action_changes) == 5
    assert _rollout(arm, policy, 10) == pytest.approx(expected)
    np.testing.assert_allclose(arm.data.qpos, child.data.qpos, atol=1e-12)


def test_same_initial_placement_as_main_and_timeout():
    cfg = sim.load_config()
    cfg["task"]["time_limit_s"] = .1
    arm = ArmEnv(config=cfg)
    try:
        _, initial = arm.reset(seed=312)
        rng = np.random.default_rng(312)
        for name in ("x_m", "y_m", "yaw_rad"):
            assert initial[f"initial_{name}"] == rng.uniform(*cfg["task"][f"spawn_{name}"])
        arm.step(np.zeros(6))
        _, _, done, timeout, info = arm.step(np.zeros(6))
        assert not done and timeout and info["termination_reason"] == "time_limit"
        with pytest.raises(RuntimeError):
            arm.step(np.zeros(6))
    finally:
        arm.close()


def test_arm_policy_validation_and_time_basis():
    weights = np.zeros((2, 12))
    weights[:, 7] = [-1., 1.]
    weights[1, 8] = .5
    policy = ArmPolicy(weights, 8)
    obs = np.zeros(7)
    obs[5] = np.pi / 8
    assert policy.predict(obs)[0][5] == -1.
    for tick in (8, 100):
        obs[-1] = tick
        assert policy.predict(obs)[0] == pytest.approx([.25, 0., 0., 0., 0., 1.])
    obs[1] = np.nan
    with pytest.raises(ValueError):
        policy.predict(obs)
    for invalid in (np.zeros((2, 2)), np.full((3, 8), np.inf), np.empty((0, 12))):
        with pytest.raises(ValueError):
            ArmPolicy(invalid, 8)


def test_angle_feature_preserves_square_and_roundtrips(tmp_path):
    policy = ArmPolicy(np.ones((1, 12)), 8, yaw_center=-.12)
    path = tmp_path / "policy.npz"
    policy.save(path)
    restored = ArmPolicy.load(path)
    for angle in np.linspace(-np.pi, np.pi, 36):
        feature = restored.angle_feature(angle)
        assert abs(feature - policy.yaw_center) <= np.pi / 4
        assert np.exp(4j * feature) == pytest.approx(np.exp(4j * angle))


@pytest.mark.parametrize("run", ["arm_rl", "arm_rl_yaw", "arm_rl_augmented"])
def test_packaged_policy_inference_and_real_contract(arm, monkeypatch, run):
    from robot.adapter import load_policy

    path, cfg = evaluate.load_run(f"policies/{run}", "best")
    assert cfg["effective"]["variant"] == "arm"
    model = evaluate.load_model(path)
    assert model.ticks_per_bin == cfg["effective"]["ticks"]
    monkeypatch.setattr(sim, "PhaseController", lambda *args: pytest.fail("used hybrid controller"))
    info, _ = evaluate.run_trial(arm, model, 0)
    assert info["success"] and info["lifted"] and info["released"] and info["bottom_inside"]
    assert info["hold_elapsed_s"] >= arm.success_config.hold_seconds - 1e-9
    assert info["ticks"] * arm.dt == pytest.approx(info["elapsed_s"])
    with pytest.raises(ValueError, match="policy config mismatch"):
        load_policy(path, sim.REPO_ROOT / "config.yaml", sim.load_config())
