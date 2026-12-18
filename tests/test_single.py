"""Single SAC interface and non-destructive train/evaluate checks."""
import math

import numpy as np
import pytest

from learning.env import load_config
from robot.single import (ACTION_SIZE, OBS_SIZE, SingleObserver, SingleSpec, decode_action,
                          encode_action, validate_manifest, write_manifest)


def test_observation_has_no_phase_or_hidden_cube_truth():
    cfg = load_config()
    state = SingleObserver(SingleSpec.from_config(cfg))
    q = np.zeros(6)
    q[5] = cfg["control"]["gripper_open_rad"]
    hand = [0.3, 0.0, 0.06]
    with pytest.raises(ValueError, match="visible"):
        state.observe(q, hand, None, None, False, 0.2, None)
    first = state.observe(q, hand, [0.27, 0.02], 0.3, True, 0, None)
    assert first.shape == (OBS_SIZE,) and first.dtype == np.float32
    assert first[13] == 1 and first[20] == 1
    np.testing.assert_allclose(first[5:10], 0)
    q[0] += 0.01
    second = state.observe(q, hand, [0.36, 0.03], 1.1, False, .2, np.ones(5))
    assert second[5] > 0 and second[20] == 0 and second[21] > 0
    np.testing.assert_array_equal(first[14:18], second[14:18])
    np.testing.assert_allclose(second[-ACTION_SIZE:], 1)
    third = state.observe(q, hand, [0.27, 0.02], 0.3 + math.pi / 2, True, 0, None)
    np.testing.assert_allclose(first[14:18], third[14:18])
    state.reset()
    with pytest.raises(ValueError):
        state.observe(q, hand, None, None, False, 0.0, None)


def test_shared_action_units_are_bounded_and_grip_is_continuous():
    cfg = load_config()
    centre = np.array([0.3, 0.02, 0.04])
    for real in (False, True):
        s = SingleSpec.from_config(cfg, real=real)
        target = decode_action([1., 1., -1., 1., 0.], centre, -0.23, s)
        assert np.linalg.norm(target.xyz - centre) == pytest.approx(s.xyz_step_m)
        assert target.roll == pytest.approx(-0.23 + s.roll_step_rad)
        assert target.gripper_angle(s.closed_rad, s.open_rad) == pytest.approx(
            (s.open_rad + s.closed_rad) / 2)
        action = encode_action(centre, 0.1, centre + 0.002, 0.05, -0.6, s)
        target = decode_action(action, centre, 0.1, s)
        np.testing.assert_allclose(target.xyz, centre + 0.002)
        assert target.roll == pytest.approx(0.05)
        assert target.grip == pytest.approx(-0.6)
        for bad in ([0, 0], [0, 0, 0, math.nan, 0]):
            with pytest.raises(ValueError):
                decode_action(bad, centre, -0.23, s)


def test_manifest_binds_model_and_semantics(tmp_path):
    cfg = load_config()
    path = tmp_path / "test.zip"
    path.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="needs both"):
        validate_manifest(path, cfg)
    write_manifest(path, cfg, kind="test")
    assert validate_manifest(path, cfg)["training"]["kind"] == "test"
    cfg["task"]["goal_center_xy_m"][0] += 0.01
    with pytest.raises(ValueError, match="contract"):
        validate_manifest(path, cfg)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        validate_manifest(path, load_config())


def test_short_training_reload_and_run_directory_guard(tmp_path):
    from learning.single import main
    from robot.single_runtime import load_single_model

    run = tmp_path / "run"
    args = ["train", "--out", str(run), "--steps", "6", "--save-every", "3", "--warmup", "2"]
    main(args)
    cfg = load_config()
    for name in ("step_3.zip", "policy.zip"):
        assert validate_manifest(run / name, cfg)["training"]["gradient_updates"] > 0 or name == "step_3.zip"
        policy = load_single_model(run / name, cfg)
        action = policy.predict(np.zeros(OBS_SIZE), deterministic=True)[0]
        assert action.shape == (ACTION_SIZE,) and np.all(np.isfinite(action))
    with pytest.raises(FileExistsError):
        main(args)
