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


# --- 정책 선택 (#23) ---------------------------------------------------------------

SELECTION = {"every_steps": 50, "start_steps": 100, "seed_start": 200, "episodes": 3}


def test_policy_selection_writes_log_and_best(tmp_path, runs_dir):
    config_path = write_small_config(tmp_path, policy_selection=SELECTION)
    run_dir = train.main(train_args(config_path, steps=230), env_factory=make_fake_env)

    with (run_dir / "selection_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    # 100·150·200 Step + 학습 마지막 230 Step (학습이 끝난 뒤)
    assert [int(r["timesteps"]) for r in rows] == [100, 150, 200, 230]
    assert all(int(r["episodes"]) == 3 for r in rows)
    assert (run_dir / "policy_best.zip").is_file() and (run_dir / "policy_final.zip").is_file()

    best_rows = [r for r in rows if r["best"] == "1"]
    chosen = best_rows[-1]
    # 성공 수 최대, 같으면 나중 Step
    top = max(int(r["successes"]) for r in rows)
    assert int(chosen["successes"]) == top
    assert int(chosen["timesteps"]) == max(int(r["timesteps"]) for r in rows if int(r["successes"]) == top)

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["policy_selection"]["best_timesteps"] == int(chosen["timesteps"])
    effective = yaml.safe_load((run_dir / "config_resolved.yaml").read_text())["effective"]
    assert effective["policy_selection"] == {"every_steps": 50, "start_steps": 100, "seeds": [200, 202],
                                             "episodes": 3}


def test_policy_selection_does_not_change_final_policy(tmp_path, runs_dir):
    """선택 평가는 별도 환경·결정적 행동이라 학습 흐름(최종 가중치)을 바꾸지 않는다."""
    import torch
    from stable_baselines3 import SAC

    plain = train.main(train_args(write_small_config(tmp_path), "plain", 160), env_factory=make_fake_env)
    selected_dir = tmp_path / "sel"
    selected_dir.mkdir()
    selected = train.main(train_args(write_small_config(selected_dir, policy_selection=SELECTION), "sel", 160),
                          env_factory=make_fake_env)
    a = SAC.load(plain / "policy_final.zip", device="cpu").policy.state_dict()
    b = SAC.load(selected / "policy_final.zip", device="cpu").policy.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert (plain / "training_log.csv").read_text() == (selected / "training_log.csv").read_text()


@pytest.mark.parametrize("seed_start, name", [(5, "공식"), (120, "개발")])
def test_policy_selection_refuses_report_seeds(tmp_path, runs_dir, seed_start, name):
    config_path = write_small_config(tmp_path, policy_selection={**SELECTION, "seed_start": seed_start})
    with pytest.raises(ValueError, match=name):
        train.main(train_args(config_path), env_factory=make_fake_env)
    assert not (runs_dir / "t1").exists()       # 폴더를 만들기 전에 중단


def test_policy_selector_tie_prefers_later_step(tmp_path, monkeypatch):
    """성공 수가 같으면 나중 Step, 줄면 best를 바꾸지 않는다."""
    from learning import evaluate

    outcomes = iter([[True, False], [True, False], [False, False], [True, True]])
    current = {}

    def fake_trial(env, policy, seed, placement=None):
        info = {"success": current["results"].pop(0), "mean_action_change": 0.1, "elapsed_s": 3.0,
                "termination_reason": "success"}
        return info, 0.0

    monkeypatch.setattr(evaluate, "run_trial", fake_trial)

    class Model:
        saved = []

        def save(self, path):
            if path.name == "policy_best.zip":      # 평가마다 남기는 checkpoints/는 따로 센다 (#68)
                self.saved.append(self.step)

    selector = train.PolicySelector(train.SelectionConfig(10, 0, (200, 201)), None, tmp_path, 100)
    selector.model = Model()
    for step in (10, 20, 30, 40):
        current["results"] = list(next(outcomes))
        selector.model.step = step
        selector.num_timesteps = step
        selector.evaluate()
    selector.stream.close()
    assert Model.saved == [10, 20, 40]          # 1, 1(동률 → 나중), 0(유지), 2
    assert selector.summary()["best_timesteps"] == 40


def test_policy_selection_last_step_uses_final_weights(tmp_path, runs_dir, monkeypatch):
    """마지막 Step은 학습이 끝난 뒤 평가한다 → 거기서 고르면 policy_best와 policy_final이 같다."""
    import torch
    from stable_baselines3 import SAC

    from learning import evaluate

    monkeypatch.setattr(evaluate, "run_trial", lambda env, policy, seed, placement=None: (
        {"success": True, "mean_action_change": 0.0, "elapsed_s": 1.0, "termination_reason": "success"}, 0.0))
    config_path = write_small_config(tmp_path, policy_selection=SELECTION)
    run_dir = train.main(train_args(config_path, steps=200), env_factory=make_fake_env)

    with (run_dir / "selection_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["timesteps"]) for r in rows] == [100, 150, 200]     # 200은 한 번만
    assert json.loads((run_dir / "metrics.json").read_text())["policy_selection"]["best_timesteps"] == 200
    a = SAC.load(run_dir / "policy_best.zip", device="cpu").policy.state_dict()
    b = SAC.load(run_dir / "policy_final.zip", device="cpu").policy.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_init_policy_option_parsed():
    # #56 4차: --init-policy로 기존 정책에서 이어서 학습한다
    from learning.train import parse_args
    args = parse_args(["--variant", "smooth", "--run-name", "x", "--init-policy", "policies/policy_final.zip"])
    assert args.init_policy == "policies/policy_final.zip"
    assert parse_args(["--variant", "smooth", "--run-name", "x"]).init_policy is None
