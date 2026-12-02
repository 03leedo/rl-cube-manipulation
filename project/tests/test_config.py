import pytest
import yaml

from g15_pickplace.config import PROJECT_ROOT, ConfigError, load_config, resolve_path, save_resolved
from g15_pickplace.reward import RewardConfig
from g15_pickplace.success import SuccessConfig


def test_task_config_loads_and_goal_square_matches_official():
    cfg = load_config("config/task.yaml")
    success = SuccessConfig.from_task(cfg)
    assert success.goal_x == pytest.approx((0.365, 0.415))
    assert success.goal_y == pytest.approx((-0.025, 0.025))
    assert success.cube_half_size == pytest.approx(0.0125)
    assert resolve_path(cfg["model"]["scene"]).is_file()


def test_smooth_differs_from_baseline_only_in_reward():
    base = load_config("config/baseline.yaml")
    smooth = load_config("config/smooth.yaml")
    for key in ("task", "model", "control", "observation", "training"):
        assert base[key] == smooth[key], key
    assert RewardConfig.from_dict(base["reward"]).kind == "baseline"
    assert RewardConfig.from_dict(smooth["reward"]).kind == "smooth"
    assert {k: v for k, v in base["reward"].items() if k not in ("kind", "smooth_lambda")} == \
           {k: v for k, v in smooth["reward"].items() if k not in ("kind", "smooth_lambda")}


def test_null_required_value_is_an_error(tmp_path):
    cfg = yaml.safe_load((PROJECT_ROOT / "config" / "task.yaml").read_text(encoding="utf-8"))
    cfg["control"]["grasp_height_m"] = None
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="control.grasp_height_m"):
        load_config(path)


def test_save_resolved(tmp_path):
    out = save_resolved(load_config("config/smooth.yaml"), tmp_path)
    assert yaml.safe_load(out.read_text(encoding="utf-8"))["reward"]["kind"] == "smooth"
