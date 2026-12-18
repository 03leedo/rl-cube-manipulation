"""Five action control must remain active while closing, releasing and withdrawing."""
import pytest
from learning.full_env import full_config
from robot.full_control import FullController, build_full_observation
from robot.control import Phase
from tests.test_phase_controller import state


@pytest.mark.parametrize("phase", [Phase.CLOSE, Phase.LOWER_RELEASE, Phase.RETREAT, Phase.HOLD])
@pytest.mark.parametrize("grip", [-1., 1.])
def test_five_outputs_reach_command(phase, grip):
    cfg = full_config(gripper="policy_all")
    ctrl = FullController(cfg)
    ctrl.phase = phase
    ctrl.open_command = phase != Phase.CLOSE
    ctrl._release_xy = (.35, .01)
    s = state(eef_position_m=(.35, .01, .04), gripper_yaw_rad=1.1, gripper_open=False)
    obs = build_full_observation(ctrl, s, cfg)
    assert len(obs) == 31
    assert obs[-3:] == [float(phase == p) for p in (Phase.LOWER_RELEASE, Phase.RETREAT, Phase.HOLD)]
    assert ctrl.policy_active
    a = (.25, -.5, .75, grip, -.5)
    cmd, _ = ctrl.update(s, a, .05)
    assert cmd.policy_used and cmd.applied_action_xy == a
    assert cmd.target_position_m == pytest.approx((.352, .006, .046))
    assert cmd.gripper_open == (grip > 0)
    assert cmd.grasp_yaw_rad == pytest.approx(1.0)


def test_all_phase_height_limits_and_legacy_modes():
    ctrl = FullController(full_config(gripper="policy_all"))
    s = state(eef_position_m=(.30, 0, ctrl.min_height))
    cmd, _ = ctrl.update(s, (0., 0., -1., -1., .5), .05)
    assert cmd.target_position_m[2] == ctrl.min_height
    assert cmd.grasp_yaw_rad == pytest.approx(.1)
    for mode in ("rule", "policy", "policy_yaw"):
        old = FullController(full_config(gripper=mode))
        old.phase = Phase.RETREAT
        assert not old.policy_active


def test_packaged_policy_loads_through_real_robot_loader():
    from pathlib import Path
    from robot.adapter import load_policy, policy_config, read_yaml
    root = Path(__file__).resolve().parents[1]
    path, model = root / "config.yaml", root / "policies/xyz5_sac/policy_final.zip"
    cfg = policy_config(read_yaml(path), path, model)
    predict = load_policy(model, path, cfg)
    ctrl = FullController(cfg)
    assert ctrl.all_phases and ctrl.ACTION_SIZE == 5
    action = predict(ctrl, state(eef_position_m=(.25, 0., .08)))
    assert len(action) == 5 and all(-1 <= v <= 1 for v in action)
