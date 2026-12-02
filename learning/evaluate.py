"""검사·평가·비교·영상 (learning/evaluate.py).

담당: 이도헌
참고: 11주차 week11_sac/evaluate.py, env.py의 렌더링 (주차는 ZIP 파일명이 아닌 내부 강의 기준)
설명: README.md 1.3절, docs/practice.md 11, 13, 16절.

모드 (각 모드는 필요한 인자만 검사한다)
  check     --config [--check-success]         환경 API 검사 / 성공 판정 합성 8사례
  view      --config --seed                    초기 장면 Viewer (수동 확인, Q·창 닫기로 종료)
  evaluate  --run --seeds ... --output [--edge-cases]
                                               저장 정책을 seed마다 한 회차씩 결정적으로 실행
  compare   --baseline CSV --improved CSV --output
                                               같은 조건인지 확인한 뒤 두 결과를 나란히 비교
  video     --run --seeds ... --output X.mp4   모든 회차를 물리 시간 1:1 영상 하나로 저장

파일 구성
  1. 공통: 경로, 결과 폴더, CSV 쓰기
  2. check: 성공 판정 합성 사례 / 환경 API 검사
  3. evaluate: 회차 실행, trials.csv / summary.json / steps/seed_<n>.csv
  4. compare: 조건 일치 검사, 선택 규칙
  5. video: 틱마다 한 프레임 + 글자 표시
  6. view: 초기 장면
  7. main

결과 파일은 코드가 만든 그대로 둔다. 수기로 성공을 바꾸지 않는다 (practice.md 13.2).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from learning.env import (REPO_ROOT, Contacts, CubePose, SuccessConfig, SuccessTracker, load_config,
                          resolve_path)
from robot.control import Phase

RUNS_DIR = REPO_ROOT / "runs"          # 테스트에서는 임시 폴더로 바꾼다
STAGES = [phase.name for phase in Phase]

TRIAL_COLUMNS = (
    "trial", "seed", "initial_x_m", "initial_y_m", "initial_yaw_rad",
    "success", "termination_reason", "elapsed_s", "last_stage",
    "mean_action_change", "ik_reject_count",
)
EXTRA_COLUMNS = ("success_time_s", "return", "ticks", *[f"t_enter_{stage}" for stage in STAGES])

# 시작 영역 경계 배치 8개: x 양 끝 × y 양 끝 × yaw {0, 45도}
EDGE_CASE_PLACEMENTS = [
    {"x_m": x, "y_m": y, "yaw_rad": yaw}
    for x in (0.270, 0.330) for y in (-0.060, 0.060) for yaw in (0.0, np.pi / 4)
]


# =====================================================================================
# 1. 공통
# =====================================================================================

def make_env(config: dict, variant: str, render_mode: str | None = None):
    """실제 MuJoCo 환경. 테스트에서는 env_factory로 가짜 환경을 넣는다."""
    from learning.env import PickPlaceEnv

    return PickPlaceEnv(config["_source"], render_mode, variant=variant, config=config)


def load_sac(path: Path):
    from stable_baselines3 import SAC

    return SAC.load(str(path), device="cpu")


def load_run(run: str) -> tuple[Path, dict]:
    """runs/<run>/의 정책 경로와 학습 때 확정한 설정."""
    run_dir = RUNS_DIR / run
    policy_path = run_dir / "policy_final.zip"
    config_path = run_dir / "config_resolved.yaml"
    for path in (policy_path, config_path):
        if not path.exists():
            raise SystemExit(f"[evaluate] {path} 이(가) 없다. 먼저 learning.train으로 {run}을 학습한다.")
    config = load_config(config_path)
    if "effective" not in config:
        raise SystemExit(f"[evaluate] {config_path}에 effective 항목이 없다 (train.py가 만든 파일이 아님).")
    return policy_path, config


def new_output_dir(path: str, marker: str) -> Path:
    """결과 폴더를 만든다. 이전 결과(marker 파일)가 있으면 덮어쓰지 않고 중단한다."""
    directory = resolve_path(path)
    if (directory / marker).exists():
        raise SystemExit(f"[evaluate] {directory / marker} 이(가) 이미 있다. 다른 --output을 쓴다.")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def flatten(record: dict, prefix: str = "") -> dict:
    """CSV 한 줄로 쓰기 위해 중첩 값을 펼친다: {'p': [1, 2]} → {'p_0': 1, 'p_1': 2}."""
    flat = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        elif isinstance(value, (list, tuple, np.ndarray)):
            for i, item in enumerate(np.asarray(value).tolist()):
                flat[f"{name}_{i}"] = item
        elif isinstance(value, np.generic):
            flat[name] = value.item()
        else:
            flat[name] = value
    return flat


def write_csv(path: Path, rows: list[dict], columns=()) -> None:
    """columns를 앞에 두고, 나머지 키는 처음 나온 순서대로 뒤에 붙인다."""
    fieldnames = list(columns)
    for row in rows:
        fieldnames += [key for key in row if key not in fieldnames]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def mean_or_none(values) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


# =====================================================================================
# 2. check
# =====================================================================================
# --check-success: practice.md 11.2 표의 8사례를 SuccessTracker에 합성 샘플로 넣는다.
# 샘플 간격 0.1 s. 유지 시간은 조건을 처음 관찰한 샘플부터 세므로 N개 연속 = (N-1)*0.1 s.

@dataclass
class SyntheticScene:
    config: SuccessConfig
    dt: float = 0.1

    def __post_init__(self):
        cfg = self.config
        self.goal = np.array([np.mean(cfg.goal_x), np.mean(cfg.goal_y)])
        self.half_goal = 0.5 * (cfg.goal_x[1] - cfg.goal_x[0])
        self.rest_z = cfg.surface_z + cfg.cube_half_size           # 안착 시 큐브 중심 높이
        self.lift_z = self.rest_z + 2.0 * cfg.lift_min_height       # 확실히 들린 높이
        self.start_xy = self.goal - [0.09, 0.0]                      # 시작 영역 근처

    def sample(self, xy=None, z=None, open_=True, jaw=False):
        xy = self.goal if xy is None else np.asarray(xy)
        z = self.rest_z if z is None else z
        on_surface = abs(z - self.rest_z) < 1e-6
        return (CubePose(np.array([xy[0], xy[1], z]), 0.0, 0.0),
                Contacts(fixed_jaw=jaw, moving_jaw=jaw, surface=on_surface), open_)

    def carried(self):
        """잡고 들어 올린 상태 (들림 이력을 만든다)."""
        return self.sample(self.start_xy, self.lift_z, open_=False, jaw=True)

    def samples_for(self, seconds: float) -> int:
        """seconds 동안 연속 유지가 되도록 하는 샘플 수."""
        return int(round(seconds / self.dt)) + 1

    def run(self, samples, tracker=None, start=0.0):
        tracker = tracker or SuccessTracker(self.config)
        t, status = start, None
        for pose, contacts, open_ in samples:
            t += self.dt
            status = tracker.update(pose, contacts, open_, t)
        return tracker, status, t


def success_cases(scene: SyntheticScene) -> list[tuple[str, callable]]:
    """(설명, 검사 함수) 8개. 검사 함수는 기대대로면 True."""
    cfg = scene.config
    hold_n = scene.samples_for(cfg.hold_seconds)
    stay = 30                                                  # 3 s: 유지 시간보다 충분히 김

    def after_lift(samples):
        tracker, _, t = scene.run([scene.carried()])
        return scene.run(samples, tracker, start=t)[1]

    def corner_outside():
        offset = scene.half_goal - 0.5 * cfg.cube_half_size  # 중심은 안, 꼭짓점은 밖
        s = after_lift([scene.sample(scene.goal + [offset, 0.0])] * stay)
        return offset < scene.half_goal and not s.bottom_inside and not s.success

    def still_holding():
        s = after_lift([scene.sample(open_=False, jaw=True)] * stay)
        return not s.released and not s.success

    def pushed_without_lift():
        s = scene.run([scene.sample()] * stay)[1]
        return not s.lifted and not s.success

    def released_in_air():
        s = after_lift([scene.sample(z=scene.lift_z)] * stay)
        return not s.supported and not s.success

    def hold_short():
        s = after_lift([scene.sample()] * (hold_n - 1))
        return abs(s.hold_elapsed_s - (cfg.hold_seconds - scene.dt)) < 1e-9 and not s.success

    def hold_broken():
        samples = ([scene.sample()] * scene.samples_for(1.0) + [scene.sample(scene.start_xy)]
                   + [scene.sample()] * scene.samples_for(1.5))
        s = after_lift(samples)
        return abs(s.hold_elapsed_s - 1.5) < 1e-9 and not s.success

    def normal_success():
        s = after_lift([scene.sample()] * hold_n)
        return s.success and s.success_time_s <= cfg.time_limit

    def hold_after_time_limit():
        start = cfg.time_limit - cfg.hold_seconds                 # 이 시각까지 들고 있다가 내려놓음
        tracker, _, t = scene.run([scene.carried()] * int(round(start / scene.dt)))
        s = scene.run([scene.sample()] * (hold_n + 4), tracker, start=t)[1]
        return not s.success and s.hold_after_time_limit

    return [
        ("중심은 영역 안, 한 꼭짓점은 밖 → 성공 아님", corner_outside),
        ("영역 안이지만 아직 잡고 있음 → 성공 아님", still_holding),
        ("밀어서 목표에 옴, 들어 올림 이력 없음 → 성공 아님", pushed_without_lift),
        ("해제 후 공중에 떠 있음 → 성공 아님", released_in_air),
        (f"올바른 상태 {cfg.hold_seconds - scene.dt:.1f}초 유지 → 아직 성공 아님", hold_short),
        ("1초 유지 후 이탈, 다시 1.5초 유지 → 아직 성공 아님", hold_broken),
        (f"정상 집기·해제·안착 후 연속 {cfg.hold_seconds:.0f}초, {cfg.time_limit:.0f}초 이내 → 성공",
         normal_success),
        (f"유지 완료 시각이 {cfg.time_limit:.0f}초 초과 → 실패·시간 초과", hold_after_time_limit),
    ]


def check_success(config: dict) -> int:
    scene = SyntheticScene(SuccessConfig.from_config(config))
    failures = 0
    cases = success_cases(scene)
    for number, (description, case) in enumerate(cases, start=1):
        passed = bool(case())
        failures += not passed
        print(f"{'PASS' if passed else 'FAIL'} {number}/{len(cases)} {description}")
    print(f"[check] 성공 판정 {len(cases) - failures}/{len(cases)} 통과")
    return 1 if failures else 0


def check_environment(config: dict, env_factory) -> int:
    """practice.md 11.1: Gymnasium API와 관측·행동 크기 검사."""
    from stable_baselines3.common.env_checker import check_env

    try:
        env = env_factory(config, "baseline", None)
    except (NotImplementedError, TypeError) as error:
        print(f"[check] FAIL: PickPlaceEnv를 계약대로 만들 수 없다 (#2 환경 구현 전일 수 있음): {error}")
        return 1
    try:
        check_env(env, warn=True)
        obs, info = env.reset(seed=0)
        assert obs.shape == (12,) and obs.dtype == np.float32, f"관측 {obs.shape} {obs.dtype}"
        assert env.observation_space.contains(obs), "관측이 observation_space 밖"
        assert env.action_space.shape == (2,), f"행동 크기 {env.action_space.shape}"
        result = env.step(np.zeros(2, dtype=np.float32))
        assert len(result) == 5, "step 반환값이 5개가 아님"
        print("API and shape OK", info)
        return 0
    except Exception as error:     # 검사 도구라서 어떤 실패든 이유를 보여 주고 1로 끝낸다
        print(f"[check] FAIL: {type(error).__name__}: {error}")
        return 1
    finally:
        env.close()


# =====================================================================================
# 3. evaluate
# =====================================================================================

class StepLog:
    """add_tick_callback에 넣는 기록기: 물리 틱(0.05 s)마다 한 줄."""

    def __init__(self):
        self.records = []

    def __call__(self, record: dict) -> None:
        self.records.append(flatten(record))


def run_trial(env, policy, seed: int, placement: dict | None = None):
    """한 회차: reset → 종료까지 predict(deterministic) → step. (마지막 info, 누적 보상)."""
    options = {"placement": placement} if placement else None
    obs, info = env.reset(seed=seed, options=options)
    total_reward = 0.0
    while True:
        action = policy.predict(obs, deterministic=True)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            return info, total_reward


def trial_row(trial: int, seed: int, info: dict, total_reward: float) -> dict:
    entries = info.get("stage_entry_times_s", {})
    row = {
        "trial": trial,
        "seed": seed,
        "initial_x_m": info["initial_x_m"],
        "initial_y_m": info["initial_y_m"],
        "initial_yaw_rad": info["initial_yaw_rad"],
        "success": int(bool(info["success"])),
        "termination_reason": info["termination_reason"],
        "elapsed_s": round(float(info["elapsed_s"]), 4),
        "last_stage": info["stage"],
        "mean_action_change": float(info["mean_action_change"]),
        "ik_reject_count": int(info["ik_reject_count"]),
        "success_time_s": round(float(info["elapsed_s"]), 4) if info["success"] else "",
        "return": round(total_reward, 6),
        "ticks": int(info["ticks"]),
    }
    for stage in STAGES:
        row[f"t_enter_{stage}"] = entries.get(stage, "")
    return row


def summarize(rows: list[dict]) -> dict:
    successes = [row for row in rows if row["success"]]
    n = len(rows)
    return {
        "trials": n,
        "successes": len(successes),
        "success_rate": len(successes) / n if n else None,
        "mean_elapsed_success_s": mean_or_none(row["elapsed_s"] for row in successes),
        "mean_action_change": mean_or_none(row["mean_action_change"] for row in rows),
        "stage_reach_rate": {
            stage: sum(row[f"t_enter_{stage}"] != "" for row in rows) / n if n else None
            for stage in STAGES
        },
        "termination_reasons": dict(Counter(row["termination_reason"] for row in rows)),
    }


def evaluate_policy(policy, env, seeds: list[int], output_dir: Path, placements=None) -> dict:
    """seed마다 한 회차. trials.csv, steps/seed_<n>.csv를 쓰고 요약을 돌려준다."""
    step_log = StepLog()
    env.add_tick_callback(step_log)
    (output_dir / "steps").mkdir(exist_ok=True)
    rows = []
    for trial, seed in enumerate(seeds, start=1):
        step_log.records = []
        placement = placements[trial - 1] if placements else None
        info, total_reward = run_trial(env, policy, seed, placement)
        row = trial_row(trial, seed, info, total_reward)
        rows.append(row)
        write_csv(output_dir / "steps" / f"seed_{seed}.csv", step_log.records)
        print(f"[evaluate] trial {trial} seed {seed}: {'SUCCESS' if row['success'] else 'FAIL'} "
              f"({row['termination_reason']}, {row['elapsed_s']:.2f} s, last {row['last_stage']})", flush=True)
    write_csv(output_dir / "trials.csv", rows, TRIAL_COLUMNS + EXTRA_COLUMNS)
    return summarize(rows)


def run_evaluate(args, env_factory, load_policy) -> int:
    policy_path, config = load_run(args.run)
    effective = config["effective"]
    if args.edge_cases:
        placements = EDGE_CASE_PLACEMENTS
        seeds = list(range(len(placements)))      # 배치는 options로 고정, seed는 회차 번호
    else:
        placements, seeds = None, list(args.seeds)
    output_dir = new_output_dir(args.output, "trials.csv")

    policy = load_policy(policy_path)             # 평가 중 가중치는 갱신하지 않는다
    env = env_factory(config, effective["variant"], None)
    try:
        summary = evaluate_policy(policy, env, seeds, output_dir, placements)
    finally:
        env.close()
    shutil.copyfile(RUNS_DIR / args.run / "config_resolved.yaml", output_dir / "config_resolved.yaml")
    summary = {
        "run": args.run,
        "variant": effective["variant"],
        "environment_version": effective.get("environment_version"),
        "observation_version": effective.get("observation_version"),
        "policy": str(policy_path),
        "deterministic": True,
        "edge_cases": bool(args.edge_cases),
        "seeds": seeds,
        **summary,
    }
    write_json(output_dir / "summary.json", summary)
    print(f"[evaluate] {summary['successes']}/{summary['trials']} 성공 → {output_dir}")
    return 0


# =====================================================================================
# 7. main
# =====================================================================================

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="검사·평가·비교·영상")
    parser.add_argument("--mode", choices=["check", "view", "evaluate", "compare", "video"], required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--check-success", action="store_true")
    parser.add_argument("--run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--baseline")
    parser.add_argument("--improved")
    parser.add_argument("--output")
    parser.add_argument("--edge-cases", action="store_true",
                        help="evaluate: 시작 영역 경계 배치 8개를 seed 대신 사용")
    args = parser.parse_args(argv)

    needed = {
        "evaluate": ["run", "output"] + ([] if args.edge_cases else ["seeds"]),
        "video": ["run", "seeds", "output"],
        "compare": ["baseline", "improved", "output"],
    }.get(args.mode, [])
    missing = [f"--{name}" for name in needed if getattr(args, name) is None]
    if missing:
        parser.error(f"--mode {args.mode}에는 {' '.join(missing)} 가 필요하다")
    if args.seeds and len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds에 같은 seed가 두 번 있다")
    return args


def main(argv=None, env_factory=None, load_policy=None) -> int:
    args = parse_args(argv)
    env_factory = env_factory or make_env
    load_policy = load_policy or load_sac

    import torch

    torch.set_num_threads(1)

    if args.mode == "check":
        config = load_config(args.config)
        return check_success(config) if args.check_success else check_environment(config, env_factory)
    if args.mode == "evaluate":
        return run_evaluate(args, env_factory, load_policy)
    raise SystemExit(f"미구현: --mode {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
