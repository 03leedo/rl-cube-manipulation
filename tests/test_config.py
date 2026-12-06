import pytest
import yaml

from learning.env import (REPO_ROOT, ConfigError, RewardConfig, SuccessConfig, load_config,
                          resolve_path, save_resolved)


def test_config_loads_and_goal_square_matches_official():
    cfg = load_config("config.yaml")
    success = SuccessConfig.from_config(cfg)
    assert success.goal_x == pytest.approx((0.365, 0.415))
    assert success.goal_y == pytest.approx((-0.025, 0.025))
    assert success.cube_half_size == pytest.approx(0.0125)
    assert resolve_path(cfg["model"]["scene"]).is_file()


def test_variants_differ_only_in_action_change_weight():
    cfg = load_config("config.yaml")
    base = RewardConfig.from_config(cfg, "baseline")
    smooth = RewardConfig.from_config(cfg, "smooth")
    assert base.action_change_weight == 0.0
    assert smooth.action_change_weight > 0.0
    assert (base.progress_weight, base.success_bonus, base.failure_penalty) == \
           (smooth.progress_weight, smooth.success_bonus, smooth.failure_penalty)


def test_unknown_variant_rejected():
    with pytest.raises(ConfigError):
        RewardConfig.from_config(load_config("config.yaml"), "curriculum")


def test_null_required_value_is_an_error(tmp_path):
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["control"]["grasp_height_m"] = None
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="control.grasp_height_m"):
        load_config(path)


def test_save_resolved(tmp_path):
    out = save_resolved(load_config("config.yaml"), tmp_path, extra={"variant": "smooth"})
    saved = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert saved["effective"]["variant"] == "smooth"
    assert saved["observation"]["version"] == "g15_xy_phase8_prev2_v1"
