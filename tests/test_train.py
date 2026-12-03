"""learning/train.py 검사 (가짜 환경으로 빠르게)."""

import csv
import json

import numpy as np
import pytest
import yaml
from stable_baselines3.common.env_checker import check_env

from learning import train
from tests.fake_env import FakePickPlaceEnv, make_fake_env, oracle_policy, write_small_config


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS_DIR", tmp_path / "runs")
    return tmp_path / "runs"


def train_args(config_path, run_name="t1", steps=200, variant="baseline"):
    return ["--config", config_path, "--variant", variant, "--run-name", run_name,
            "--steps", str(steps), "--seed", "3", "--device", "cpu", "--threads", "1"]


# --- 가짜 환경 자체가 계약을 지키는지 ----------------------------------------------

def test_fake_env_passes_sb3_check_and_contract(tmp_path):
    env = FakePickPlaceEnv(write_small_config(tmp_path, time_limit_s=30.0))
    check_env(env, warn=True)
    ticks = []
    env.add_tick_callback(ticks.append)
    obs, info = env.reset(seed=0)
    assert obs.shape == (12,) and obs.dtype == np.float32
    policy = oracle_policy(env)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy.predict(obs)[0])
        done = terminated or truncated
    assert info["success"] and terminated and info["termination_reason"] == "success"
    assert len(ticks) == info["ticks"] + 1        # reset 틱 0 포함
    assert set(info["stage_entry_times_s"]) == {
        "APPROACH", "ALIGN_DESCEND", "CLOSE", "LIFT", "TRANSPORT", "LOWER_RELEASE", "RETREAT", "HOLD"}


def test_fake_env_same_seed_same_placement_for_both_variants(tmp_path):
    path = write_small_config(tmp_path)
    a = FakePickPlaceEnv(path, variant="baseline").reset(seed=7)[1]
    b = FakePickPlaceEnv(path, variant="smooth").reset(seed=7)[1]
    assert (a["initial_x_m"], a["initial_y_m"], a["initial_yaw_rad"]) == \
           (b["initial_x_m"], b["initial_y_m"], b["initial_yaw_rad"])


# --- train.py --------------------------------------------------------------------

def test_train_writes_all_outputs(tmp_path, runs_dir):
    config_path = write_small_config(tmp_path)
    run_dir = train.main(train_args(config_path, steps=200), env_factory=make_fake_env)

    assert {p.name for p in run_dir.iterdir()} >= {
        "policy_final.zip", "config_resolved.yaml", "metrics.json", "training_log.csv"}

    effective = yaml.safe_load((run_dir / "config_resolved.yaml").read_text())["effective"]
    assert effective["variant"] == "baseline" and effective["steps"] == 200 and effective["seed"] == 3
    assert effective["threads"] == 1 and effective["device"] == "cpu"
    assert effective["environment_version"] == "fake_env_v1"
    assert effective["observation_version"] == "g15_xy_phase8_prev2_v1"
    assert effective["action_scale_xy_m"] == pytest.approx(0.008)
    assert "git_commit" in effective

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["steps_done"] == 200
    assert metrics["gradient_updates"] > 0            # learning_starts(50) 이후 실제 학습
    assert metrics["episodes"] >= 5

    with (run_dir / "training_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert list(rows[0])[:8] == ["episode", "timesteps", "elapsed_s", "return", "success",
                                 "termination_reason", "last_stage", "mean_action_change"]
    assert len(rows) == metrics["episodes"]
    # 학습 reset은 seed를 매번 다시 넣지 않으므로 배치가 회차마다 바뀐다.
    assert len({row["initial_x_m"] for row in rows}) == len(rows)


def test_train_refuses_existing_run(tmp_path, runs_dir):
    existing = runs_dir / "t1"
    existing.mkdir(parents=True)
    (existing / "keep.txt").write_text("이전 결과")
    with pytest.raises(SystemExit, match="이미 있다"):
        train.main(train_args(write_small_config(tmp_path)), env_factory=make_fake_env)
    assert (existing / "keep.txt").read_text() == "이전 결과"     # 지우거나 덮어쓰지 않음
    assert not (existing / "config_resolved.yaml").exists()


def test_variants_differ_only_in_action_change_weight(tmp_path, runs_dir):
    config_path = write_small_config(tmp_path)
    base = train.main(train_args(config_path, "b", 60), env_factory=make_fake_env)
    smooth = train.main(train_args(config_path, "s", 60, "smooth"), env_factory=make_fake_env)
    a = yaml.safe_load((base / "config_resolved.yaml").read_text())
    b = yaml.safe_load((smooth / "config_resolved.yaml").read_text())
    for section in ("task", "control", "observation", "training", "reward"):
        assert a[section] == b[section]
    assert a["effective"]["action_change_weight"] == 0.0
    assert b["effective"]["action_change_weight"] == pytest.approx(0.05)
