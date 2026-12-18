"""SAC 학습 (learning/train.py).

담당: 이도헌
참고: 11주차 week11_sac/train.py, config.yaml (주차는 ZIP 파일명이 아닌 내부 강의 기준)
설명: README.md 1.3·3.5절, docs/practice.md 12.3~12.6절.

흐름 (위에서 아래 순서로 읽으면 된다)
  1. 인자 해석       --config --variant --run-name --steps --seed --device --threads
  2. 결과 폴더 확인   runs/<run-name>/이 이미 있으면 중단 (삭제·덮어쓰기 금지)
  3. 환경 생성        PickPlaceEnv(variant=...)  ← baseline/smooth는 보상 계수 하나만 다르다
  4. 확정 설정 저장   config_resolved.yaml (실제 적용한 Step·seed·버전·git commit 포함)
  5. SAC 생성·학습    config.training 값 그대로, 두 variant에 같은 예산
  6. 결과 저장        policy_final.zip, metrics.json, training_log.csv(회차마다 한 줄)
     (선택) 정책 선택    training.policy_selection이 있으면 일정 Step마다 선택용 seed로
                        결정적 회차를 돌려 selection_log.csv를 쓰고, 가장 좋은 정책을
                        policy_best.zip으로 남긴다 (#23)

실행 예:
  python3 -m learning.train --config config.yaml --variant baseline \\
      --run-name baseline_v1 --steps 60000 --seed 12 --device cpu --threads 1
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from learning.env import REPO_ROOT, VARIANTS, load_config, save_resolved

RUNS_DIR = REPO_ROOT / "runs"   # 테스트에서는 임시 폴더로 바꾼다
LAST_N_EPISODES = 20            # metrics.json의 "최근 성공률" 창 크기

TRAINING_LOG_COLUMNS = (
    "episode", "timesteps", "elapsed_s", "return", "success", "termination_reason",
    "last_stage", "mean_action_change",
    # 추가 열: 학습 배치가 매 회차 바뀌는지(seed 고정 반복이 아닌지) 확인용
    "initial_x_m", "initial_y_m", "initial_yaw_rad",
)


# =====================================================================================
# 환경 생성
# =====================================================================================

def make_env(config: dict, variant: str, render_mode: str | None = None):
    """실제 MuJoCo 환경. 테스트에서는 env_factory로 가짜 환경을 넣는다."""
    from learning.env import PickPlaceEnv

    return PickPlaceEnv(config["_source"], render_mode, variant=variant, config=config)


# =====================================================================================
# 회차 기록 콜백
# =====================================================================================

class EpisodeLogger(BaseCallback):
    """SB3 콜백: 회차가 끝날 때마다 training_log.csv에 한 줄을 쓴다.

    SAC는 환경 1개를 DummyVecEnv로 감싸 쓰므로 rewards/dones/infos는 길이 1의 배열이다.
    회차가 끝난 Step의 infos에는 자동 reset 전의 마지막 info가 들어 있다.
    """

    def __init__(self, log_path: Path):
        super().__init__()
        self.stream = log_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.stream, fieldnames=TRAINING_LOG_COLUMNS)
        self.writer.writeheader()
        self.episode_return = 0.0
        self.episodes = 0
        self.successes = 0
        self.recent = deque(maxlen=LAST_N_EPISODES)

    def _on_step(self) -> bool:
        reward = float(self.locals["rewards"][0])
        done = bool(self.locals["dones"][0])
        info = self.locals["infos"][0]
        self.episode_return += reward
        if done:
            self._write_episode(info)
        return True

    def _write_episode(self, info: dict) -> None:
        self.episodes += 1
        success = bool(info["success"])
        self.successes += success
        self.recent.append(success)
        self.writer.writerow({
            "episode": self.episodes,
            "timesteps": self.num_timesteps,
            "elapsed_s": round(float(info["elapsed_s"]), 4),
            "return": round(self.episode_return, 6),
            "success": int(success),
            "termination_reason": info["termination_reason"],
            "last_stage": info["stage"],
            "mean_action_change": round(float(info["mean_action_change"]), 6),
            "initial_x_m": info["initial_x_m"],
            "initial_y_m": info["initial_y_m"],
            "initial_yaw_rad": info["initial_yaw_rad"],
        })
        self.stream.flush()
        self.episode_return = 0.0
        if self.episodes % 10 == 0:
            print(f"[train] step {self.num_timesteps}  episodes {self.episodes}  "
                  f"recent success {sum(self.recent)}/{len(self.recent)}", flush=True)

    def _on_training_end(self) -> None:
        self.stream.close()


# =====================================================================================
# 정책 선택 (#23)
# =====================================================================================
# 학습 로그의 성공률은 확률적 행동으로 잰 값이다. 결정적 행동(평가·실물)은 목표 몇 mm 앞에서
# 맴돌 수 있어서, 학습 중간 정책을 결정적으로 평가해 가장 좋은 것을 따로 남긴다.

# 평가에 쓰는 seed와 겹치면 평가 숫자가 선택에 쓰인 배치로 부풀려진다.
REPORT_SEEDS = {"공식 평가 seed 0~9": range(0, 10), "개발 평가 seed 100~129": range(100, 130)}

SELECTION_LOG_COLUMNS = (
    "timesteps", "episodes", "successes", "success_rate", "mean_action_change",
    "mean_elapsed_success_s", "termination_reasons", "best", "eval_wall_s",
)


@dataclass(frozen=True)
class SelectionConfig:
    every_steps: int
    start_steps: int
    seeds: tuple[int, ...]

    @classmethod
    def from_config(cls, config: dict) -> "SelectionConfig | None":
        section = config["training"].get("policy_selection")
        if not section:
            return None
        every, start = int(section["every_steps"]), int(section.get("start_steps", 0))
        first, count = int(section["seed_start"]), int(section["episodes"])
        if every <= 0 or count <= 0 or start < 0:
            raise ValueError("policy_selection: every_steps·episodes는 양수, start_steps는 0 이상이어야 한다")
        seeds = tuple(range(first, first + count))
        for name, reserved in REPORT_SEEDS.items():
            overlap = sorted(set(seeds) & set(reserved))
            if overlap:
                raise ValueError(f"policy_selection seed가 {name}와 겹친다: {overlap[:5]}")
        return cls(every, start, seeds)

    def as_dict(self) -> dict:
        return {"every_steps": self.every_steps, "start_steps": self.start_steps,
                "seeds": [self.seeds[0], self.seeds[-1]], "episodes": len(self.seeds)}


class PolicySelector(BaseCallback):
    """일정 Step마다 별도 환경에서 결정적 회차를 돌려 가장 좋은 정책을 policy_best.zip으로 둔다.

    - 선택 기준: 성공 수. 같으면 나중 Step (더 오래 학습한 정책).
      행동 변화량은 비교 대상인 값이라 기준에 넣지 않는다 (넣으면 baseline도 부드러운 쪽이 골라진다).
    - 학습 환경과 RNG·상태를 공유하지 않고, 결정적 predict는 난수를 쓰지 않는다.
      그래서 policy_final.zip은 선택을 켜든 끄든 같다.
    - 학습 마지막 Step은 학습이 끝난 뒤(마지막 gradient 업데이트 뒤) policy_final과 같은 가중치로
      평가한다. SB3는 _on_step을 업데이트 전에 부르므로, 마지막 Step을 _on_step에서 평가하면
      policy_final보다 한 번 덜 학습한 가중치가 된다. 그래서 best는 선택 seed에서 final보다 나쁘지 않다.
    """

    def __init__(self, selection: SelectionConfig, eval_env, run_dir: Path, final_steps: int):
        super().__init__()
        self.selection = selection
        self.final_steps = final_steps
        self.eval_env = eval_env
        self.best_path = run_dir / "policy_best.zip"
        self.stream = (run_dir / "selection_log.csv").open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.stream, fieldnames=SELECTION_LOG_COLUMNS)
        self.writer.writeheader()
        self.best: dict | None = None
        self.last_evaluated = -1

    def _on_step(self) -> bool:
        steps = self.num_timesteps
        if steps >= self.final_steps:
            return True                   # 마지막 Step은 _on_training_end에서 업데이트 뒤 가중치로
        if steps >= self.selection.start_steps and steps % self.selection.every_steps == 0:
            self.evaluate()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps != self.last_evaluated:
            self.evaluate()
        self.stream.close()

    def evaluate(self) -> dict:
        from learning.evaluate import run_trial

        start = time.perf_counter()
        results = [run_trial(self.eval_env, self.model, seed)[0] for seed in self.selection.seeds]
        successes = [info for info in results if info["success"]]
        row = {
            "timesteps": self.num_timesteps,
            "episodes": len(results),
            "successes": len(successes),
            "success_rate": round(len(successes) / len(results), 4),
            "mean_action_change": round(float(np.mean([i["mean_action_change"] for i in results])), 6),
            "mean_elapsed_success_s": (round(float(np.mean([i["elapsed_s"] for i in successes])), 4)
                                       if successes else ""),
            "termination_reasons": ";".join(f"{k}={v}" for k, v in sorted(
                Counter(str(i["termination_reason"]) for i in results).items())),
        }
        # 긴 학습에서 실패 원인을 단계별로 보려고 평가 때마다 체크포인트를 남긴다 (#68).
        checkpoint_dir = self.best_path.parent / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        self.model.save(checkpoint_dir / f"policy_{self.num_timesteps}.zip")
        is_best = self.best is None or row["successes"] >= self.best["successes"]
        if is_best:
            self.model.save(self.best_path)
            self.best = row
        row["best"] = int(is_best)
        row["eval_wall_s"] = round(time.perf_counter() - start, 2)
        self.writer.writerow(row)
        self.stream.flush()
        self.last_evaluated = self.num_timesteps
        print(f"[select] step {row['timesteps']}  결정적 {row['successes']}/{row['episodes']}"
              f"{'  → policy_best' if is_best else ''}", flush=True)
        return row

    def summary(self) -> dict | None:
        if self.best is None:
            return None
        return {**self.selection.as_dict(), "best_timesteps": self.best["timesteps"],
                "best_successes": self.best["successes"], "best_success_rate": self.best["success_rate"]}


# =====================================================================================
# 버전·재현 정보
# =====================================================================================

def git_commit() -> dict:
    """현재 코드의 commit hash와 커밋 안 된 변경 여부. git이 없으면 'unknown'."""
    def run(*args):
        result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"git_commit": commit or "unknown", "git_dirty": bool(status) if status is not None else None}


def package_versions() -> dict:
    versions = {}
    for name in ("stable_baselines3", "torch", "gymnasium", "mujoco", "numpy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


# =====================================================================================
# main
# =====================================================================================

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAC 학습 (baseline / smooth)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--variant", choices=list(VARIANTS), required=True)
    parser.add_argument("--run-name", required=True)
    # 생략하면 config.training.total_timesteps / seed (두 variant에 같은 값을 쓰기 위해 한 곳에서 관리)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    # 기존 정책(zip)의 가중치에서 이어서 학습한다 (#56 4차). 관측·행동 크기가 같아야 한다.
    parser.add_argument("--init-policy", default=None)
    args = parser.parse_args(argv)
    if (args.steps is not None and args.steps <= 0) or args.threads <= 0:
        parser.error("--steps와 --threads는 양수여야 한다")
    if Path(args.run_name).name != args.run_name:
        parser.error("--run-name은 폴더 이름 하나여야 한다 (경로 구분자 금지)")
    return args


def main(argv=None, env_factory=None) -> Path:
    args = parse_args(argv)

    # 1) 결과 폴더: 이미 있으면 중단한다. 자동 삭제·덮어쓰기는 하지 않는다 (README 3.5).
    run_dir = RUNS_DIR / args.run_name
    if run_dir.exists():
        raise SystemExit(f"[train] {run_dir} 이(가) 이미 있다. 이전 결과를 지우지 말고 새 --run-name으로 실행한다.")

    config = load_config(args.config)
    training = config["training"]
    if args.steps is None:
        args.steps = int(training["total_timesteps"])
    if args.seed is None:
        args.seed = int(training["seed"])

    torch.set_num_threads(args.threads)
    selection = SelectionConfig.from_config(config)     # 잘못된 설정은 폴더를 만들기 전에 중단

    # 2) 환경. baseline과 smooth는 보상의 급변 패널티 계수만 다르다.
    env = (env_factory or make_env)(config, args.variant, None)
    _, first_info = env.reset(seed=args.seed)

    # 3) 확정 설정: 학습 전에 저장해 두면 학습이 도중에 멈춰도 어떤 조건이었는지 남는다.
    run_dir.mkdir(parents=True, exist_ok=False)
    effective = {
        "variant": args.variant,
        "steps": args.steps,
        "seed": args.seed,
        "device": args.device,
        "threads": args.threads,
        "environment_version": first_info["environment_version"],
        "observation_version": config["observation"]["version"],
        "observation_size": int(env.observation_space.shape[0]),
        "stage_order": config["observation"].get("stage_order"),
        "action_size": int(env.action_space.shape[0]),
        "action_scale_xy_m": float(config["control"]["action_scale_xy_m"]),
        "policy_period_s": float(config["control"]["policy_period_s"]),
        "action_change_weight": float(config["reward"][f"{args.variant}_action_change_weight"]),
        "policy_selection": selection.as_dict() if selection else None,
        "init_policy": args.init_policy,
        "demo_episodes": int(training.get("demo_episodes") or 0),
        **git_commit(),
        "packages": package_versions(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_resolved(config, run_dir, effective)

    # 4) SAC. 하이퍼파라미터는 모두 config.training에서 읽는다 (두 variant 공통).
    model = SAC(
        training.get("policy", "MlpPolicy"),
        env,
        learning_rate=float(training["learning_rate"]),
        buffer_size=int(training["buffer_size"]),
        learning_starts=int(training["learning_starts"]),
        batch_size=int(training["batch_size"]),
        tau=float(training["tau"]),
        gamma=float(training["gamma"]),
        ent_coef=training["ent_coef"],
        policy_kwargs={"net_arch": list(training["net_arch"])},
        seed=args.seed,
        device=args.device,
        verbose=0,
    )
    if args.init_policy:
        # 정책·critic 가중치만 가져온다. 하이퍼파라미터·리플레이 버퍼·엔트로피 계수는 이번 설정으로 새로 시작한다.
        source = SAC.load(args.init_policy, device=args.device)
        if (source.observation_space.shape != env.observation_space.shape
                or source.action_space.shape != env.action_space.shape):
            # 손목 정책(#71): 관측·행동 칸이 뒤에 늘어난 경우만 기존 가중치를 옮기고 새 칸은 0에서 시작한다.
            # 그 외 크기 차이는 widen_state_dict가 거부한다.
            from learning.widen import widen_state_dict
            state = widen_state_dict(source.policy.state_dict(), model.policy.state_dict(),
                                     source.observation_space.shape[0], source.action_space.shape[0])
            model.policy.load_state_dict(state)
            print("[train] init policy widened: obs "
                  f"{source.observation_space.shape[0]}→{model.observation_space.shape[0]}, action "
                  f"{source.action_space.shape[0]}→{model.action_space.shape[0]}", flush=True)
        else:
            model.policy.load_state_dict(source.policy.state_dict())
        print(f"[train] init policy ← {args.init_policy}", flush=True)
        if training.get("init_keep_ent_coef") and getattr(source, "log_ent_coef", None) is not None \
                and getattr(model, "log_ent_coef", None) is not None:
            # 12/19: 이어 학습이 엔트로피 계수를 auto 초기값(0.1)부터 다시 시작하면, 다 배운 정책(약 0.009)을
            # 10배 넘게 무작위 쪽으로 밀어 처음 2.5~5만 Step 성공률이 0~50%로 무너졌다(학습률을 낮추면 더 오래).
            with torch.no_grad():
                model.log_ent_coef.copy_(source.log_ent_coef.detach().to(model.log_ent_coef.device))
            print(f"[train] init ent_coef ← {float(torch.exp(model.log_ent_coef)):.4f}", flush=True)
    demo_episodes = int(training.get("demo_episodes") or 0)
    if demo_episodes > 0:
        # full 모드(#73): 스크립트 시연 전이를 리플레이 버퍼에 미리 넣는다. 정책 코드에는 들어가지 않는다.
        from learning.demo import fill_replay_buffer
        demo_env = (env_factory or make_env)(config, args.variant, None)
        summary = fill_replay_buffer(model, demo_env, demo_episodes, seed0=10_000_000 + args.seed,
                                     pitch_action=float(training.get("demo_pitch_action", -0.8)))
        self_path = training.get("self_imitation_policy")
        if self_path:
            # 자기 모방(12/18): 지금까지 가장 좋은 정책의 성공 회차를 버퍼에 더 넣는다(스크립트 시연보다 좋은 데이터).
            from stable_baselines3 import SAC as _SAC
            teacher = _SAC.load(str(self_path), device="cpu")
            summary["self_imitation"] = fill_replay_buffer(
                model, demo_env, int(training.get("self_imitation_episodes") or 200), seed0=20_000_000 + args.seed,
                teacher_policy=teacher, noise_std=float(training.get("self_imitation_noise", 0.1)), success_only=True,
                align_yaw=bool(training.get("self_imitation_align_yaw", False)))
        demo_env.close()
        print(f"[train] demo → replay buffer {summary}", flush=True)
        (run_dir / "demo_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # 학습 중 reset은 seed 없이 호출된다 → 환경 RNG가 이어져 매 회차 다른 배치가 나온다.
    # (평가 seed 0~9를 매 reset마다 강제로 넣지 않는다. practice.md 12.4)

    logger = EpisodeLogger(run_dir / "training_log.csv")
    callbacks, selector, eval_env = [logger], None, None
    if selection:
        eval_env = (env_factory or make_env)(config, args.variant, None)   # 학습 환경과 분리
        selector = PolicySelector(selection, eval_env, run_dir, args.steps)
        callbacks.append(selector)
    print(f"[train] {args.variant} → {run_dir}  steps={args.steps} seed={args.seed}", flush=True)
    start = time.perf_counter()
    model.learn(total_timesteps=args.steps, callback=CallbackList(callbacks), progress_bar=False)
    wall_time = time.perf_counter() - start

    # 5) 저장
    model.save(run_dir / "policy_final.zip")
    recent = list(logger.recent)
    metrics = {
        "variant": args.variant,
        "steps_requested": args.steps,
        "steps_done": int(model.num_timesteps),
        "gradient_updates": int(model._n_updates),
        "learning_starts": int(training["learning_starts"]),
        "wall_time_s": round(wall_time, 2),
        "episodes": logger.episodes,
        "successes": logger.successes,
        "last_n_episodes": len(recent),
        "success_rate_last_n": (sum(recent) / len(recent)) if recent else None,
        "policy_selection": selector.summary() if selector else None,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    env.close()
    if eval_env is not None:
        eval_env.close()
    print(f"[train] done: {json.dumps(metrics, ensure_ascii=False)}", flush=True)
    return run_dir


if __name__ == "__main__":
    main()
