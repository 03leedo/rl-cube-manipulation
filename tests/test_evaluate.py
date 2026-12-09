"""learning/evaluate.py 검사 (가짜 환경으로 빠르게)."""

import csv
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import pytest
import yaml

from learning import evaluate, train
from tests.fake_env import FakePickPlaceEnv, make_fake_env, write_small_config

LEADING = ["trial", "seed", "initial_x_m", "initial_y_m", "initial_yaw_rad", "success",
           "termination_reason", "elapsed_s", "last_stage", "mean_action_change", "ik_reject_count"]


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(train, "RUNS_DIR", runs)
    monkeypatch.setattr(evaluate, "RUNS_DIR", runs)
    return runs


def oracle_loader():
    """SAC.load 대신 쓰는 함수: 목표 방향으로 움직이는 규칙 정책 (가짜 환경에서 항상 성공)."""
    class Oracle:
        def predict(self, obs, deterministic=True):
            error_m = obs[8:10] * 0.15                      # observation.error_scale_m
            return np.clip(error_m / 0.008, -1, 1).astype(np.float32), None   # action_scale_xy_m
    return lambda path: Oracle()


def make_run(tmp_path, name, variant="baseline", time_limit_s=30.0):
    config_path = write_small_config(tmp_path, time_limit_s=time_limit_s)
    return train.main(["--config", config_path, "--variant", variant, "--run-name", name,
                       "--steps", "60", "--seed", "1"], env_factory=make_fake_env)


def read_rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


# --- check ----------------------------------------------------------------------

def test_check_success_prints_eight_pass(capsys):
    assert evaluate.main(["--mode", "check", "--config", "config.yaml", "--check-success"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(("PASS", "FAIL"))]
    assert len(lines) == 8 and all(line.startswith("PASS") for line in lines)


def test_check_environment_with_fake_env(tmp_path, capsys):
    config_path = write_small_config(tmp_path)
    assert evaluate.main(["--mode", "check", "--config", config_path], env_factory=make_fake_env) == 0
    assert "API and shape OK" in capsys.readouterr().out


def test_check_environment_reports_unfinished_env(capsys):
    def broken(config, variant, render_mode):
        raise NotImplementedError("PickPlaceEnv 미구현")
    assert evaluate.main(["--mode", "check", "--config", "config.yaml"], env_factory=broken) == 1
    assert "FAIL" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["--mode", "evaluate", "--seeds", "0", "--output", "x"],          # --run 없음
    ["--mode", "video", "--run", "r", "--output", "x.mp4"],           # --seeds 없음
    ["--mode", "compare", "--baseline", "a.csv", "--output", "x"],    # --improved 없음
    ["--mode", "evaluate", "--run", "r", "--seeds", "1", "1", "--output", "x"],  # seed 중복
])
def test_each_mode_checks_only_its_arguments(argv):
    with pytest.raises(SystemExit) as error:
        evaluate.parse_args(argv)
    assert error.value.code == 2


# --- evaluate -------------------------------------------------------------------

def test_evaluate_writes_trials_summary_and_step_logs(tmp_path, runs_dir):
    make_run(tmp_path, "base")
    out = tmp_path / "eval"
    code = evaluate.main(["--mode", "evaluate", "--run", "base", "--seeds", "0", "1", "2",
                          "--output", str(out)], env_factory=make_fake_env, load_policy=oracle_loader())
    assert code == 0

    rows = read_rows(out / "trials.csv")
    assert list(rows[0])[:11] == LEADING
    assert "success_time_s" in rows[0] and "t_enter_TRANSPORT" in rows[0] and "return" in rows[0]
    assert [row["seed"] for row in rows] == ["0", "1", "2"]
    assert all(row["success"] == "1" for row in rows)

    # 초기 배치는 같은 seed로 만든 환경과 같아야 한다
    fresh = FakePickPlaceEnv(str(tmp_path / "config_small.yaml")).reset(seed=1)[1]
    assert float(rows[1]["initial_x_m"]) == pytest.approx(fresh["initial_x_m"], abs=1e-12)

    summary = json.loads((out / "summary.json").read_text())
    assert summary["successes"] == 3 and summary["success_rate"] == 1.0
    assert summary["stage_reach_rate"]["HOLD"] == 1.0
    assert summary["termination_reasons"] == {"success": 3}
    assert (out / "config_resolved.yaml").exists()

    steps = read_rows(out / "steps" / "seed_2.csv")
    assert len(steps) == int(rows[2]["ticks"]) + 1          # reset 틱 0 포함 매 틱 한 줄
    assert steps[0]["tick"] == "0"


def test_evaluate_loads_real_sac_policy(tmp_path, runs_dir):
    make_run(tmp_path, "base", time_limit_s=1.0)
    out = tmp_path / "eval"
    assert evaluate.main(["--mode", "evaluate", "--run", "base", "--seeds", "0", "1",
                          "--output", str(out)], env_factory=make_fake_env) == 0
    assert len(read_rows(out / "trials.csv")) == 2


def test_evaluate_edge_cases_use_fixed_placements(tmp_path, runs_dir):
    make_run(tmp_path, "base")
    out = tmp_path / "edge"
    evaluate.main(["--mode", "evaluate", "--run", "base", "--edge-cases", "--output", str(out)],
                  env_factory=make_fake_env, load_policy=oracle_loader())
    rows = read_rows(out / "trials.csv")
    assert len(rows) == 8
    placed = {(float(r["initial_x_m"]), float(r["initial_y_m"]), round(float(r["initial_yaw_rad"]), 6)) for r in rows}
    assert (0.27, -0.06, 0.0) in placed and (0.33, 0.06, round(3.141592653589793 / 4, 6)) in placed


def test_evaluate_refuses_to_overwrite(tmp_path, runs_dir):
    make_run(tmp_path, "base")
    out = tmp_path / "eval"
    args = ["--mode", "evaluate", "--run", "base", "--seeds", "0", "--output", str(out)]
    evaluate.main(args, env_factory=make_fake_env, load_policy=oracle_loader())
    with pytest.raises(SystemExit, match="이미 있다"):
        evaluate.main(args, env_factory=make_fake_env, load_policy=oracle_loader())


# --- compare --------------------------------------------------------------------

@pytest.fixture
def two_evaluations(tmp_path, runs_dir):
    make_run(tmp_path, "base", "baseline")
    make_run(tmp_path, "smooth", "smooth")
    outputs = {}
    for run in ("base", "smooth"):
        out = tmp_path / f"eval_{run}"
        evaluate.main(["--mode", "evaluate", "--run", run, "--seeds", "0", "1", "2", "3",
                       "--output", str(out)], env_factory=make_fake_env, load_policy=oracle_loader())
        outputs[run] = out
    return outputs


def rewrite_trials(directory, change):
    """trials.csv 각 줄에 change(row)를 적용해 다시 쓴다 (비교 규칙 시험용 조작)."""
    path = directory / "trials.csv"
    rows = read_rows(path)
    for row in rows:
        change(row)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(outputs, out):
    return evaluate.main(["--mode", "compare", "--baseline", str(outputs["base"] / "trials.csv"),
                          "--improved", str(outputs["smooth"] / "trials.csv"), "--output", str(out)])


def test_compare_writes_outputs_and_full_tie_keeps_baseline(two_evaluations, tmp_path):
    out = tmp_path / "cmp"
    assert compare(two_evaluations, out) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["selected"] == "baseline" and "동률" in summary["reason"]
    assert len(read_rows(out / "comparison.csv")) == 4
    assert "기본형 vs 개선형" in (out / "comparison.md").read_text()


def test_compare_tie_on_successes_prefers_lower_action_change(two_evaluations, tmp_path):
    rewrite_trials(two_evaluations["smooth"], lambda row: row.update(mean_action_change="0.001"))
    rewrite_trials(two_evaluations["base"], lambda row: row.update(mean_action_change="0.5"))
    assert compare(two_evaluations, tmp_path / "cmp") == 0
    summary = json.loads((tmp_path / "cmp" / "summary.json").read_text())
    assert summary["selected"] == "improved" and summary["warnings"] == []


def test_compare_flags_lower_change_with_fewer_successes(two_evaluations, tmp_path):
    def early_stop(row):
        if row["seed"] == "0":
            row.update(success="0", termination_reason="time_limit", last_stage="APPROACH")
        row.update(mean_action_change="0.001")
    rewrite_trials(two_evaluations["smooth"], early_stop)
    assert compare(two_evaluations, tmp_path / "cmp") == 0
    summary = json.loads((tmp_path / "cmp" / "summary.json").read_text())
    assert summary["selected"] == "baseline"
    assert len(summary["warnings"]) == 2          # 성공이 적음 + 조기 실패가 많음


@pytest.mark.parametrize("tamper", ["initial_x", "seed_set", "config_task", "missing_config"])
def test_compare_mismatch_exits_2(two_evaluations, tmp_path, tamper):
    smooth = two_evaluations["smooth"]
    if tamper == "initial_x":
        rewrite_trials(smooth, lambda row: row.update(initial_x_m=str(float(row["initial_x_m"]) + 1e-6))
                       if row["seed"] == "2" else None)
    elif tamper == "seed_set":
        rewrite_trials(smooth, lambda row: row.update(seed="9") if row["seed"] == "3" else None)
    elif tamper == "config_task":
        path = smooth / "config_resolved.yaml"
        config = yaml.safe_load(path.read_text())
        config["task"]["goal_side_m"] = 0.06
        path.write_text(yaml.safe_dump(config))
    else:
        (smooth / "config_resolved.yaml").unlink()
    with pytest.raises(SystemExit) as error:
        raise SystemExit(compare(two_evaluations, tmp_path / "cmp"))
    assert error.value.code == 2
    assert not (tmp_path / "cmp" / "comparison.csv").exists()


# --- video ----------------------------------------------------------------------

def test_video_has_one_frame_per_tick_plus_cards(tmp_path, runs_dir, capsys):
    make_run(tmp_path, "base")
    out = tmp_path / "video.mp4"
    assert evaluate.main(["--mode", "video", "--run", "base", "--seeds", "0", "1", "--output", str(out)],
                         env_factory=make_fake_env, load_policy=oracle_loader()) == 0

    # 같은 seed를 다시 실행해 틱 수를 얻는다 (가짜 환경은 결정적)
    env = FakePickPlaceEnv(str(tmp_path / "config_small.yaml"))
    policy = oracle_loader()(None)
    ticks = [evaluate.run_trial(env, policy, seed)[0]["ticks"] for seed in (0, 1)]
    fps = 20
    expected = sum(t + 1 for t in ticks) + 2 * fps * 1 + fps * 3   # 회차 프레임 + 제목 카드 2장 + 결과 카드
    reader = imageio.get_reader(str(out))
    assert reader.count_frames() == expected
    assert reader.get_meta_data()["fps"] == fps
    reader.close()
    out_text = capsys.readouterr().out
    assert "2/2 성공" in out_text
    assert "시점 side_view + oblique_view" in out_text          # 기본 시점 두 개 (#29)


def test_video_replaces_duplicate_final_tick(tmp_path):
    """제어기가 물리 없이 끝내면 같은 틱 기록이 한 번 더 온다 → 프레임을 늘리지 않고 바꿔 쓴다."""
    class StubEnv:
        def render(self):
            return np.zeros((48, 64, 3), dtype=np.uint8)

    out = tmp_path / "dup.mp4"
    recorder = evaluate.VideoRecorder(StubEnv(), out, fps=20, trial_count=1)
    recorder.start_trial(1, 0, None)
    for tick, reason in ((0, ""), (1, ""), (2, ""), (2, "phase_timeout:APPROACH")):
        recorder({"tick": tick, "elapsed_s": tick * 0.05, "stage": "APPROACH",
                  "termination_reason": reason, "success": False})
    assert recorder.trial_frames == 3                       # 틱 0·1·2
    recorder.close()
    reader = imageio.get_reader(str(out))
    assert reader.count_frames() == 20 * 1 + 3              # 제목 카드 1초 + 틱 3장
    reader.close()


def test_video_multiple_cameras_side_by_side(tmp_path, runs_dir, capsys):
    make_run(tmp_path, "base")
    out = tmp_path / "two.mp4"
    assert evaluate.main(["--mode", "video", "--run", "base", "--seeds", "0", "--output", str(out),
                          "--camera", "top_view", "side_view"],
                         env_factory=make_fake_env, load_policy=oracle_loader()) == 0
    reader = imageio.get_reader(str(out))
    frames = [f for f in reader]
    reader.close()
    env = FakePickPlaceEnv(str(tmp_path / "config_small.yaml"))
    ticks = evaluate.run_trial(env, oracle_loader()(None), 0)[0]["ticks"]
    single = env.render().shape
    assert {f.shape[:2] for f in frames} == {(single[0], 2 * single[1])}   # 카드까지 두 시점 폭
    assert len(frames) == ticks + 1 + 20 * 1 + 20 * 3              # 시점 수와 상관없이 틱당 한 장
    assert "시점 top_view + side_view" in capsys.readouterr().out


def test_video_single_camera_option(tmp_path, runs_dir, capsys):
    make_run(tmp_path, "base")
    out = tmp_path / "top.mp4"
    assert evaluate.main(["--mode", "video", "--run", "base", "--seeds", "0", "--output", str(out),
                          "--camera", "top_view"], env_factory=make_fake_env, load_policy=oracle_loader()) == 0
    reader = imageio.get_reader(str(out))
    width = reader.get_data(0).shape[1]
    reader.close()
    env = FakePickPlaceEnv(str(tmp_path / "config_small.yaml"))
    env.reset(seed=0)
    assert width == env.render().shape[1]                       # 한 시점이면 원래 폭
    assert "시점 top_view " in capsys.readouterr().out


def test_video_cameras_exist_in_scene():
    from learning.env import PickPlaceEnv
    env = PickPlaceEnv(config_path="config.yaml")
    try:
        evaluate.check_cameras(env.model, ["top_view", "side_view", "oblique_view"])
        with pytest.raises(SystemExit, match="쓸 수 있는 카메라"):
            evaluate.check_cameras(env.model, ["nope"])
    finally:
        env.close()


def test_render_modes_default_to_osmesa():
    env = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"}
    assert evaluate.select_gl_backend("video", None, env) == "osmesa"
    assert env == {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}
    assert evaluate.select_gl_backend("view", "egl", env) == "egl"
    assert env["MUJOCO_GL"] == "egl"
    untouched = {"MUJOCO_GL": "egl"}
    assert evaluate.select_gl_backend("evaluate", None, untouched) is None
    assert untouched == {"MUJOCO_GL": "egl"}


# --- --policy final|best (#23) ---------------------------------------------------

def test_evaluate_policy_best_loads_best_file_and_compare_refuses_mixed(tmp_path, runs_dir):
    selection = {"every_steps": 30, "start_steps": 30, "seed_start": 200, "episodes": 2}
    for name, variant in (("base", "baseline"), ("smooth", "smooth")):
        config_path = write_small_config(tmp_path, time_limit_s=1.0, policy_selection=selection)
        train.main(["--config", config_path, "--variant", variant, "--run-name", name,
                    "--steps", "60", "--seed", "1"], env_factory=make_fake_env)
    loaded = []

    def loader(path):
        loaded.append(Path(path).name)
        return oracle_loader()(path)

    outputs = {}
    for run, kind in (("base", "best"), ("smooth", "final")):
        out = tmp_path / f"eval_{run}"
        assert evaluate.main(["--mode", "evaluate", "--run", run, "--policy", kind, "--seeds", "0", "1",
                              "--output", str(out)], env_factory=make_fake_env, load_policy=loader) == 0
        outputs[run] = out
    assert loaded == ["policy_best.zip", "policy_final.zip"]
    assert json.loads((outputs["base"] / "summary.json").read_text())["policy_kind"] == "best"

    assert compare(outputs, tmp_path / "cmp_mixed") == 2          # best 대 final은 비교하지 않는다
    out = tmp_path / "eval_smooth_best"
    evaluate.main(["--mode", "evaluate", "--run", "smooth", "--policy", "best", "--seeds", "0", "1",
                   "--output", str(out)], env_factory=make_fake_env, load_policy=loader)
    outputs["smooth"] = out
    assert compare(outputs, tmp_path / "cmp_best") == 0
    assert json.loads((tmp_path / "cmp_best" / "summary.json").read_text())["policy_kind"] == "best"


def test_evaluate_policy_best_missing_file_exits(tmp_path, runs_dir):
    make_run(tmp_path, "base")                       # 선택 없이 학습 → policy_best.zip 없음
    with pytest.raises(SystemExit, match="policy_best.zip"):
        evaluate.main(["--mode", "evaluate", "--run", "base", "--policy", "best", "--seeds", "0",
                       "--output", str(tmp_path / "e")], env_factory=make_fake_env, load_policy=oracle_loader())
