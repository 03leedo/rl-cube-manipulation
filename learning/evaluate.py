"""검사·평가·비교·영상 (learning/evaluate.py).

담당: 이도헌
참고: 11주차 week11_sac/evaluate.py, env.py의 렌더링 (주차는 ZIP 파일명이 아닌 내부 강의 기준)
설명: README.md 1.3절, docs/practice.md 11, 13, 16절.

모드 (각 모드는 필요한 인자만 검사한다)
  check     --config [--check-success]         환경 API 검사 / 성공 판정 합성 8사례
  view      --config --seed                    초기 장면 Viewer (수동 확인, Q·창 닫기로 종료)
  evaluate  --run --seeds ... --output [--edge-cases] [--policy final|best]
                                               저장 정책을 seed마다 한 회차씩 결정적으로 실행
  compare   --baseline CSV --improved CSV --output
                                               같은 조건인지 확인한 뒤 두 결과를 나란히 비교
  video     --run --seeds ... --output X.mp4 [--camera NAME ...]
                                               모든 회차를 물리 시간 1:1 영상 하나로 저장
                                               (기본 side_view + oblique_view 나란히, top_view = 실물 카메라 시점)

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
import os
import shutil
import sys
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

# 시작 영역 경계 배치 8개: x 양 끝 × y 양 끝 × yaw {0, 45도}
EDGE_CASE_PLACEMENTS = [
    {"x_m": x, "y_m": y, "yaw_rad": yaw}
    for x in (0.270, 0.330) for y in (-0.060, 0.060) for yaw in (0.0, np.pi / 4)
]

# compare에서 두 실행이 같아야 하는 설정. reward는 variant 차이라 제외한다.
SAME_SECTIONS = ("task", "control", "observation", "training")
SAME_EFFECTIVE_KEYS = ("steps", "seed", "environment_version", "observation_version",
                       "action_scale_xy_m", "policy_period_s")


# =====================================================================================
# 1. 공통
# =====================================================================================

# 렌더링 백엔드. WSL의 GPU 경로(EGL → D3D12)는 프레임을 이어 그리면 지나간 팔 위치가 검은
# 잔상으로 남는다. 그래서 video·view는 CPU 렌더러(OSMesa, libosmesa6)를 기본으로 쓴다.
# 느리지만(10회차 약 14분) 결과 그림이 정확하다. 학습·평가는 렌더링하지 않아 영향이 없다.
RENDER_MODES = ("video", "view")
DEFAULT_GL = "osmesa"


def select_gl_backend(mode: str, gl: str | None, environ=os.environ) -> str | None:
    """렌더링 모드면 MUJOCO_GL·PYOPENGL_PLATFORM을 정한다. mujoco import 전에 불러야 한다."""
    if mode not in RENDER_MODES:
        return None
    backend = gl or DEFAULT_GL
    if "mujoco" in sys.modules and environ.get("MUJOCO_GL") != backend:
        print(f"[{mode}] 경고: mujoco가 이미 import되어 렌더러 {backend}를 적용하지 못할 수 있다")
    environ["MUJOCO_GL"] = backend
    if backend in ("osmesa", "egl"):
        environ["PYOPENGL_PLATFORM"] = backend
    else:
        environ.pop("PYOPENGL_PLATFORM", None)
    return backend

def make_env(config: dict, variant: str, render_mode: str | None = None):
    """실제 MuJoCo 환경. 테스트에서는 env_factory로 가짜 환경을 넣는다."""
    from learning.env import PickPlaceEnv

    if variant == "arm_sac":
        from learning.arm_sac import FeedbackArmEnv

        return FeedbackArmEnv(config=config, render_mode=render_mode)
    if variant == "arm":
        from learning.arm import ArmEnv

        return ArmEnv(config=config, render_mode=render_mode)
    return PickPlaceEnv(config["_source"], render_mode, variant=variant, config=config)


def load_sac(path: Path):
    from stable_baselines3 import SAC

    return SAC.load(str(path), device="cpu")


def load_model(path: Path):
    if path.suffix == ".npz":
        from learning.arm import ArmPolicy

        return ArmPolicy.load(path)
    model = load_sac(path)
    if path.name.endswith(".arm.zip"):
        from learning.arm_sac import ArmSACPolicy

        return ArmSACPolicy.from_sac(model)
    return model


POLICY_FILES = {"final": "policy_final.zip",   # 학습 마지막 Step
                "best": "policy_best.zip"}     # 학습 중 결정적 선택 평가로 고른 정책 (#23)


def load_run(run: str, policy: str = "final") -> tuple[Path, dict]:
    """학습 실행 이름 또는 policies/ 아래에 보관한 실행 디렉터리를 읽는다."""
    run_dir = resolve_path(run) if Path(run).parts[:1] == ("policies",) else RUNS_DIR / run
    policy_path = run_dir / POLICY_FILES[policy]
    config_path = run_dir / "config_resolved.yaml"
    arm_files = [policy_path.with_suffix(ext) for ext in (".npz", ".arm.zip")
                 if any((run_dir / name).with_suffix(ext).exists() for name in POLICY_FILES.values())]
    if len(arm_files) > 1 or (arm_files and policy_path.exists()):
        raise ValueError("ambiguous policy files")
    if arm_files:
        policy_path = arm_files[0]
        if not policy_path.exists():
            raise SystemExit(f"{policy_path} 파일이 없다. --policy best 또는 final을 확인한다.")
    for path in (policy_path, config_path):
        if not path.exists():
            raise SystemExit(f"[evaluate] {path} 이(가) 없다. 먼저 learning.train으로 {run}을 학습한다.")
    if arm_files:
        from learning.arm import ARM_KEYS

        config = load_config(config_path, required=ARM_KEYS)
        meta = config.get("effective", {})
        if policy_path.suffix == ".npz":
            from learning.arm import OBS_VERSION, VERSION

            variant, size = "arm", 7
        else:
            from learning.arm_sac import FEATURES, OBS_SIZE, OBS_VERSION, VARIANT, VERSION, YAW_LIMIT

            variant, size = VARIANT, OBS_SIZE
            if (meta.get("sac_features") != FEATURES or meta.get("sac_action_size") != 1
                    or meta.get("yaw_limit_rad") != YAW_LIMIT or meta.get("algorithm") != "SAC"):
                raise ValueError("incompatible grasp SAC config")
        if (meta.get("variant") != variant or meta.get("environment_version") != VERSION
                or meta.get("observation_version") != OBS_VERSION
                or config.get("observation") != {"version": OBS_VERSION, "size": size}
                or config["control"].get("action_size") != 6
                or meta.get("observation_size") != size or meta.get("action_size") != 6):
            raise ValueError("incompatible arm run config")
    else:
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
    if info["stage"] == "ARM_RL":
        for name in ("lifted", "released", "supported", "bottom_inside", "hold_elapsed_s"):
            row[name] = info[name]
    else:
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
            for stage in STAGES if n and f"t_enter_{stage}" in rows[0]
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
    write_csv(output_dir / "trials.csv", rows, TRIAL_COLUMNS)
    return summarize(rows)


def run_evaluate(args, env_factory, load_policy) -> int:
    policy_path, config = load_run(args.run, args.policy)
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
    shutil.copyfile(policy_path.with_name("config_resolved.yaml"), output_dir / "config_resolved.yaml")
    summary = {
        "run": args.run,
        "variant": effective["variant"],
        "environment_version": effective.get("environment_version"),
        "observation_version": effective.get("observation_version"),
        "policy": str(policy_path),
        "policy_kind": args.policy,
        "deterministic": True,
        "edge_cases": bool(args.edge_cases),
        "seeds": seeds,
        **summary,
    }
    write_json(output_dir / "summary.json", summary)
    print(f"[evaluate] {summary['successes']}/{summary['trials']} 성공 → {output_dir}")
    return 0


# =====================================================================================
# 4. compare
# =====================================================================================

def read_trials(path: Path) -> dict[int, dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_seed = {}
    for row in rows:
        seed = int(row["seed"])
        if seed in by_seed:
            raise SystemExit(f"[compare] {path}에 seed {seed}가 두 번 있다.")
        by_seed[seed] = row
    return by_seed


def condition_problems(baseline: dict, improved: dict, baseline_config: dict | None,
                       improved_config: dict | None, policy_kinds: tuple[str, str] = ("final", "final")
                       ) -> list[str]:
    """두 결과가 같은 조건에서 나왔는지. 문제가 없으면 빈 목록."""
    problems = []
    if policy_kinds[0] != policy_kinds[1]:
        problems.append(f"정책 종류가 다르다: baseline {policy_kinds[0]} / improved {policy_kinds[1]} "
                        "(같은 선택 규칙의 정책끼리 비교한다)")
    if set(baseline) != set(improved):
        problems.append(f"seed 집합이 다르다: baseline {sorted(baseline)} / improved {sorted(improved)}")
    for seed in sorted(set(baseline) & set(improved)):
        for key in ("initial_x_m", "initial_y_m", "initial_yaw_rad"):
            a, b = float(baseline[seed][key]), float(improved[seed][key])
            if not np.isclose(a, b, rtol=0.0, atol=1e-9):
                problems.append(f"seed {seed}의 {key}가 다르다: {a} / {b}")
    if baseline_config is None or improved_config is None:
        problems.append("trials.csv 옆에 config_resolved.yaml이 없다 (evaluate 모드가 만든 폴더를 쓴다)")
        return problems
    for section in SAME_SECTIONS:
        if baseline_config.get(section) != improved_config.get(section):
            problems.append(f"config_resolved의 {section} 설정이 다르다")
    for key in SAME_EFFECTIVE_KEYS:
        a = baseline_config.get("effective", {}).get(key)
        b = improved_config.get("effective", {}).get(key)
        if a != b:
            problems.append(f"학습 조건 effective.{key}가 다르다: {a} / {b}")
    return problems


def variant_stats(rows: list[dict]) -> dict:
    successes = [row for row in rows if int(row["success"])]
    transport = STAGES.index("TRANSPORT")
    return {
        "trials": len(rows),
        "successes": len(successes),
        "success_rate": len(successes) / len(rows) if rows else None,
        "mean_action_change": mean_or_none(float(row["mean_action_change"]) for row in rows),
        "mean_elapsed_success_s": mean_or_none(float(row["elapsed_s"]) for row in successes),
        # 운반 단계에 가 보지도 못하고 끝난 회차: 행동 변화량이 작게 나오는 원인이 될 수 있다
        "early_failures": sum(not int(row["success"]) and STAGES.index(row["last_stage"]) < transport
                              for row in rows),
        "termination_reasons": dict(Counter(row["termination_reason"] for row in rows)),
    }


def select_model(stats: dict) -> tuple[str, str, list[str]]:
    """(선택, 이유, 경고). 성공 횟수 우선, 같으면 평균 행동 변화량이 작은 쪽 (README 1.3)."""
    b, i = stats["baseline"], stats["improved"]
    if b["successes"] != i["successes"]:
        chosen = "baseline" if b["successes"] > i["successes"] else "improved"
        reason = f"성공 횟수 {b['successes']} 대 {i['successes']}"
    elif b["mean_action_change"] != i["mean_action_change"]:
        chosen = "baseline" if b["mean_action_change"] < i["mean_action_change"] else "improved"
        reason = (f"성공 횟수 동률({b['successes']}), 평균 행동 변화량 "
                  f"{b['mean_action_change']:.6f} 대 {i['mean_action_change']:.6f}")
    else:
        chosen, reason = "baseline", "성공 횟수·평균 행동 변화량 모두 동률 → 기본형 유지"

    warnings = []
    if b["mean_action_change"] != i["mean_action_change"]:
        smoother = "baseline" if b["mean_action_change"] < i["mean_action_change"] else "improved"
        other = "improved" if smoother == "baseline" else "baseline"
        if stats[smoother]["successes"] < stats[other]["successes"]:
            warnings.append(f"{smoother}는 행동 변화량이 작지만 성공이 더 적다 → 개선으로 해석하지 않는다.")
        if stats[smoother]["early_failures"] > stats[other]["early_failures"]:
            warnings.append(f"{smoother}는 운반 전 조기 실패·정지가 더 많다 "
                            f"({stats[smoother]['early_failures']} 대 {stats[other]['early_failures']}) "
                            "→ 행동 변화량 감소가 조기 종료 때문일 수 있다.")
    return chosen, reason, warnings


def compare_results(baseline_csv: Path, improved_csv: Path, output_dir_arg: str) -> int:
    baseline, improved = read_trials(baseline_csv), read_trials(improved_csv)

    def config_next_to(csv_path: Path):
        path = csv_path.parent / "config_resolved.yaml"
        return load_config(path) if path.exists() else None

    def policy_kind_next_to(csv_path: Path) -> str:
        path = csv_path.parent / "summary.json"
        if not path.exists():
            return "final"
        return json.loads(path.read_text(encoding="utf-8")).get("policy_kind", "final")   # #23 이전 결과는 final

    kinds = (policy_kind_next_to(baseline_csv), policy_kind_next_to(improved_csv))
    problems = condition_problems(baseline, improved, config_next_to(baseline_csv), config_next_to(improved_csv),
                                  kinds)
    if problems:
        print("[compare] 같은 조건의 결과가 아니라서 비교하지 않는다:")
        for problem in problems:
            print(f"  - {problem}")
        return 2

    output_dir = new_output_dir(output_dir_arg, "comparison.csv")
    seeds = sorted(baseline)
    fields = ("success", "termination_reason", "elapsed_s", "last_stage", "mean_action_change", "ik_reject_count")
    rows = []
    for seed in seeds:
        row = {"seed": seed, **{k: baseline[seed][k] for k in ("initial_x_m", "initial_y_m", "initial_yaw_rad")}}
        for field in fields:
            row[f"baseline_{field}"] = baseline[seed][field]
            row[f"improved_{field}"] = improved[seed][field]
        rows.append(row)
    write_csv(output_dir / "comparison.csv", rows)

    stats = {"baseline": variant_stats([baseline[s] for s in seeds]),
             "improved": variant_stats([improved[s] for s in seeds])}
    chosen, reason, warnings = select_model(stats)
    summary = {"baseline_trials": str(baseline_csv), "improved_trials": str(improved_csv), "seeds": seeds,
               "policy_kind": kinds[0], **stats, "selected": chosen, "reason": reason, "warnings": warnings}
    write_json(output_dir / "summary.json", summary)
    (output_dir / "comparison.md").write_text(comparison_markdown(rows, stats, chosen, reason, warnings, seeds),
                                               encoding="utf-8")
    print(f"[compare] 선택: {chosen} ({reason})")
    for warning in warnings:
        print(f"[compare] 주의: {warning}")
    return 0


def comparison_markdown(rows, stats, chosen, reason, warnings, seeds) -> str:
    def ok(value):
        return "성공" if int(value) else "실패"

    def number(value, digits=4):
        return "-" if value is None else f"{value:.{digits}f}"

    lines = [
        "# 기본형 vs 개선형 비교",
        "",
        f"- Seed: {', '.join(map(str, seeds))} (seed별 초기 X·Y·yaw와 task/control/observation/training 설정 일치 확인)",
        "- 선택 규칙: 성공 횟수 우선, 같으면 평균 행동 변화량이 작은 모델 (README 1.3)",
        "",
        "| Seed | x (m) | y (m) | yaw (rad) | 기본형 | 개선형 | 기본형 시간 (s) | 개선형 시간 (s) "
        "| 기본형 행동 변화 | 개선형 행동 변화 |",
        "|---:|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['seed']} | {float(row['initial_x_m']):.4f} | {float(row['initial_y_m']):.4f} "
            f"| {float(row['initial_yaw_rad']):.3f} "
            f"| {ok(row['baseline_success'])} ({row['baseline_termination_reason']}) "
            f"| {ok(row['improved_success'])} ({row['improved_termination_reason']}) "
            f"| {float(row['baseline_elapsed_s']):.2f} | {float(row['improved_elapsed_s']):.2f} "
            f"| {float(row['baseline_mean_action_change']):.6f} | {float(row['improved_mean_action_change']):.6f} |")
    lines += ["", "| | 기본형 | 개선형 |", "|---|---:|---:|"]
    for label, key, digits in (("성공 횟수", "successes", None), ("평균 행동 변화량", "mean_action_change", 6),
                               ("성공 회차 평균 시간 (s)", "mean_elapsed_success_s", 2),
                               ("운반 전 조기 실패", "early_failures", None)):
        b, i = stats["baseline"][key], stats["improved"][key]
        if digits is not None:
            b, i = number(b, digits), number(i, digits)
        lines.append(f"| {label} | {b} | {i} |")
    lines += ["", f"**선택: {chosen}** — {reason}", ""]
    lines += [f"- 주의: {warning}" for warning in warnings]
    lines += ["- 이 seed로 모델을 선택했다면 보고서에 그 사실을 쓴다. 미관측 배치 일반화 성능으로 확대하지 않는다.", ""]
    return "\n".join(lines)


# =====================================================================================
# 5. video
# =====================================================================================
# 물리 틱(0.05 s)마다 프레임 한 장 → fps = 1 / policy_period_s (기본 20)이면 재생 시간 = 물리 시간.
# 회차 안에서는 자르거나 배속하지 않는다. 회차 사이에는 1초 제목 카드, 마지막에 결과 카드.

TITLE_SECONDS = 1.0
SUMMARY_SECONDS = 3.0


def draw_lines(image: np.ndarray, lines: list[str], top_left=(8, 8)) -> np.ndarray:
    """검은 테두리 흰 글자로 여러 줄을 쓴다 (OpenCV 글꼴은 영문만 지원)."""
    import cv2

    scale = max(0.3, image.shape[1] / 1000)
    thickness = max(1, int(round(scale * 2)))
    step = int(30 * scale) + 4
    x, y = top_left
    for k, text in enumerate(lines):
        position = (x, y + step * (k + 1))
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return image


def result_text(success: bool, reason) -> str:
    return "SUCCESS" if success else f"FAIL ({reason})"


class VideoRecorder:
    """add_tick_callback에 넣는다. 틱마다 env.render() 한 장에 글자를 얹어 바로 영상에 쓴다."""

    def __init__(self, env, output: Path, fps: int, trial_count: int, cameras: list[str] | None = None):
        self.env, self.output, self.fps, self.trial_count = env, output, fps, trial_count
        self.cameras = list(cameras) if cameras else None   # None이면 env 기본 시점(top_view) 한 장
        self.writer = None
        self.frame_shape = None
        self.trial = self.seed = None
        self.pending_title = None
        self.pending = self.pending_tick = None   # 같은 틱 기록이 또 오면 바꿔 쓰려고 한 장 보류
        self.trial_frames = 0
        self.total_frames = 0

    def start_trial(self, trial: int, seed: int, previous: str | None) -> None:
        self.trial, self.seed, self.trial_frames = trial, seed, 0
        self.pending_title = [f"Trial {trial}/{self.trial_count}", f"seed {seed}"]
        if previous:
            self.pending_title.append(f"(previous: {previous})")

    def render_views(self) -> list[np.ndarray]:
        if self.cameras is None:
            return [np.ascontiguousarray(self.env.render(), dtype=np.uint8)]
        views = [np.ascontiguousarray(self.env.render(camera=name), dtype=np.uint8) for name in self.cameras]
        if len(views) > 1:                        # 나란히 붙일 때는 시점 이름을 아래에 적는다
            for name, view in zip(self.cameras, views):
                draw_lines(view, [name], top_left=(8, view.shape[0] - int(30 * max(0.3, view.shape[1] / 1000)) - 16))
        return views

    def __call__(self, record: dict) -> None:
        views = self.render_views()
        frame = views[0]
        if self.writer is None:
            import imageio.v2 as imageio

            # 카드도 같은 크기여야 하므로 시점을 모두 붙인 크기로 잡는다
            self.frame_shape = (frame.shape[0], sum(v.shape[1] for v in views), frame.shape[2])
            self.writer = imageio.get_writer(self.output, fps=self.fps, codec="libx264", quality=8)
        if self.pending_title:                    # 회차 첫 프레임(reset 틱 0) 직전에 제목 카드
            self.card(self.pending_title, TITLE_SECONDS)
            self.pending_title = None
        reason = record.get("termination_reason")
        status = result_text(bool(record.get("success")), reason) if reason else "running"
        draw_lines(frame, [
            f"Trial {self.trial}/{self.trial_count}  seed {self.seed}",
            f"t = {float(record.get('elapsed_s', 0.0)):6.2f} s",
            f"stage: {record.get('stage', '?')}",
            f"result: {status}",
        ])
        if len(views) > 1:
            frame = np.ascontiguousarray(np.hstack(views))
        # 제어기가 물리 진행 없이 회차를 끝내면(단계 시간 초과 등) 같은 틱의 기록이 한 번 더 온다.
        # 그 경우 새 프레임을 붙이지 않고 마지막 프레임의 글자만 바꾼다 → 프레임 수 = 틱 + 1 유지.
        tick = record.get("tick")
        if self.pending is not None and tick is not None and tick == self.pending_tick:
            self.pending = frame
            return
        self.flush()
        self.pending, self.pending_tick = frame, tick
        self.trial_frames += 1

    def flush(self) -> None:
        """보류 중인 마지막 프레임을 영상에 쓴다."""
        if self.pending is not None:
            self.writer.append_data(self.pending)
            self.total_frames += 1
            self.pending = self.pending_tick = None

    def card(self, lines: list[str], seconds: float) -> None:
        self.flush()
        image = np.full(self.frame_shape, 30, dtype=np.uint8)
        draw_lines(image, lines, top_left=(16, 16))
        for _ in range(int(round(seconds * self.fps))):
            self.writer.append_data(image)
            self.total_frames += 1

    def close(self) -> None:
        if self.writer is not None:
            self.flush()
            self.writer.close()


DEFAULT_VIDEO_CAMERAS = ("side_view", "oblique_view")   # 들기·운반 높이가 보이는 두 시점 (#29)


def check_cameras(model, cameras: list[str]) -> None:
    """영상 카메라 이름이 장면에 있는지. 없으면 쓸 수 있는 이름을 알려 주고 중단한다."""
    import mujoco

    known = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
    missing = [name for name in cameras if name not in known]
    if missing:
        raise SystemExit(f"[video] 장면에 없는 카메라 {missing}. 쓸 수 있는 카메라: {known}")


def record_video(policy, env, seeds: list[int], output: Path, fps: int, cameras: list[str] | None = None) -> dict:
    recorder = VideoRecorder(env, output, fps, len(seeds), cameras)
    env.add_tick_callback(recorder)
    results, frames_per_trial, previous = [], [], None
    try:
        for trial, seed in enumerate(seeds, start=1):
            recorder.start_trial(trial, seed, previous)
            info, _ = run_trial(env, policy, seed)
            # 회차 안에서 빠진 프레임이 없는지: reset 틱 0 + 매 틱 한 장
            if recorder.trial_frames != info["ticks"] + 1:
                raise RuntimeError(f"trial {trial}: 프레임 {recorder.trial_frames}장, 틱 {info['ticks']}+1과 다름")
            frames_per_trial.append(recorder.trial_frames)
            previous = f"trial {trial} {result_text(info['success'], info['termination_reason'])}"
            results.append((trial, seed, bool(info["success"]), info["termination_reason"], float(info["elapsed_s"])))
            print(f"[video] trial {trial} seed {seed}: {previous} ({info['elapsed_s']:.2f} s)", flush=True)
        successes = sum(r[2] for r in results)
        lines = [f"T{t} seed {s}: {'SUCCESS' if ok else 'FAIL'} {elapsed:.2f}s"
                 for t, s, ok, _, elapsed in results]
        lines.append(f"success rate {successes}/{len(results)} = {100 * successes / len(results):.0f}%")
        recorder.card(lines, SUMMARY_SECONDS)
    finally:
        recorder.close()
    return {"fps": fps, "frames_per_trial": frames_per_trial, "total_frames": recorder.total_frames,
            "successes": sum(r[2] for r in results), "trials": len(results)}


def run_video(args, env_factory, load_policy) -> int:
    policy_path, config = load_run(args.run, args.policy)
    output = resolve_path(args.output)
    if output.suffix != ".mp4":
        raise SystemExit("[video] --output은 .mp4 파일이어야 한다")
    if output.exists():
        raise SystemExit(f"[video] {output} 이(가) 이미 있다. 다른 이름을 쓴다.")
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = int(round(1.0 / float(config["control"]["policy_period_s"])))

    policy = load_policy(policy_path)
    cameras = list(args.camera or DEFAULT_VIDEO_CAMERAS)
    env = env_factory(config, config["effective"]["variant"], "rgb_array")
    try:
        if getattr(env, "model", None) is not None:
            check_cameras(env.model, cameras)
        info = record_video(policy, env, list(args.seeds), output, fps, cameras)
    finally:
        env.close()
    views = " + ".join(cameras)
    print(f"[video] {info['successes']}/{info['trials']} 성공, {info['total_frames']} frames @ {fps} fps, "
          f"시점 {views} → {output}")
    return 0


# =====================================================================================
# 6. view (수동 확인)
# =====================================================================================

def show_viewer(config: dict, seed: int, env_factory) -> int:
    """초기 장면을 띄운다. MuJoCo model/data가 있으면 passive viewer, 없으면 OpenCV 창."""
    env = env_factory(config, "baseline", "rgb_array")
    try:
        _, info = env.reset(seed=seed)
        lines = [f"seed {seed}  x={info['initial_x_m']:.3f} y={info['initial_y_m']:.3f} "
                 f"yaw={info['initial_yaw_rad']:.2f}",
                 "cube   " + " ".join(f"{v:.3f}" for v in info["cube_position_m"]),
                 "grasp  " + " ".join(f"{v:.3f}" for v in info["eef_position_m"]),
                 "Q / close window: quit"]
        print("\n".join(lines))
        base = getattr(env, "unwrapped", env)
        if hasattr(base, "model") and hasattr(base, "data"):
            show_mujoco_viewer(base.model, base.data)
        else:
            show_opencv_window(env, lines)
    finally:
        env.close()
    return 0


def show_mujoco_viewer(model, data) -> None:
    import mujoco
    import mujoco.viewer

    quit_requested = []

    def on_key(keycode: int) -> None:
        if keycode in (ord("Q"), ord("q")):
            quit_requested.append(True)

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE      # gripperframe(제어점) 축 표시
        viewer.opt.label = mujoco.mjtLabel.mjLABEL_SITE      # site 이름 표시
        while viewer.is_running() and not quit_requested:
            viewer.sync()
            time.sleep(0.05)


def show_opencv_window(env, lines) -> None:
    import cv2

    window = "pickplace view"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    while True:
        frame = draw_lines(np.ascontiguousarray(env.render(), dtype=np.uint8), lines)
        cv2.imshow(window, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


# =====================================================================================
# 7. main
# =====================================================================================

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="검사·평가·비교·영상")
    parser.add_argument("--mode", choices=["check", "view", "evaluate", "compare", "video"], required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--check-success", action="store_true")
    parser.add_argument("--run", help="runs/의 학습 이름 또는 policies/ 아래에 보관한 정책 폴더")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--baseline")
    parser.add_argument("--improved")
    parser.add_argument("--output")
    parser.add_argument("--policy", choices=list(POLICY_FILES), default="final",
                        help="evaluate·video: final=학습 마지막 정책, best=학습 중 결정적 선택 정책 (#23)")
    parser.add_argument("--edge-cases", action="store_true",
                        help="evaluate: 시작 영역 경계 배치 8개를 seed 대신 사용")
    parser.add_argument("--camera", nargs="+",
                        help="video: 시점 (top_view=실물 카메라 위치, side_view, oblique_view, front_view=손목). "
                             "여러 개면 나란히 붙인다. 기본 side_view oblique_view")
    parser.add_argument("--gl", choices=["osmesa", "egl", "glfw"],
                        help=f"video·view 렌더러 (기본 {DEFAULT_GL}: WSL GPU 경로의 검은 잔상 회피)")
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
    select_gl_backend(args.mode, args.gl)
    env_factory = env_factory or make_env
    load_policy = load_policy or load_model

    import torch

    torch.set_num_threads(1)

    if args.mode == "check":
        config = load_config(args.config)
        return check_success(config) if args.check_success else check_environment(config, env_factory)
    if args.mode == "view":
        return show_viewer(load_config(args.config), args.seed, env_factory)
    if args.mode == "evaluate":
        return run_evaluate(args, env_factory, load_policy)
    if args.mode == "compare":
        return compare_results(resolve_path(args.baseline), resolve_path(args.improved), args.output)
    return run_video(args, env_factory, load_policy)


if __name__ == "__main__":
    raise SystemExit(main())
