"""같은 배치·마찰·관측 조건에서 full 모드 정책들과 기존 단계 제어 모델을 비교한다.

모델 종류
  script            : learning.full_expert (같은 행동 4개 규칙 스크립트)
  full:<path>       : full 모드 SAC (FullEnv)
  phase:<path>      : 기존 단계 제어 SAC (PickPlaceEnv, 모델 폴더의 config_resolved.yaml)
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from learning.env import ObservationNoise, PickPlaceEnv, load_config, resolve_path
from learning.evaluate import EDGE_CASE_PLACEMENTS, load_sac, write_csv
from learning.full_env import FullEnv, full_config
from learning.full_expert import ExpertPolicy

NOISE = {"clean": ObservationNoise(), "bias1": ObservationNoise(0.001, 0.00034, math.radians(1.95))}


def snapshot(path):
    """모델 옆, 없으면(checkpoints/) 한 단계 위의 config_resolved.yaml."""
    for folder in (path.parent, path.parent.parent):
        if (folder / "config_resolved.yaml").is_file():
            return load_config(folder / "config_resolved.yaml")
    raise FileNotFoundError(f"config_resolved.yaml for {path}")


def make(kind, friction, floor):
    if kind.startswith("script") or kind.startswith("full:"):
        cfg = (full_config(gripper=kind.split(":")[1] if ":" in kind else "policy") if kind.startswith("script")
               else snapshot(resolve_path(kind[5:])))
        cfg.setdefault("training", {})["friction_scale_range"] = [friction, friction]
        # 팔이 목표 높이 위에서 멈추는 모사는 floor 경우에만 켠다 (기존 모델 환경에는 없음).
        cfg["training"]["reach_floor_probability"] = 1.0 if floor else 0.0
        env = FullEnv(config=cfg)
        return env, ExpertPolicy(env) if kind.startswith("script") else load_sac(resolve_path(kind[5:]))
    path = resolve_path(kind[6:])
    cfg = load_config(path.with_name("config_resolved.yaml"))
    cfg.setdefault("training", {})["friction_scale_range"] = [friction, friction]
    return PickPlaceEnv(config=cfg, variant="smooth"), load_sac(path)


def batch(job):
    name, kind, case, noise, friction, seeds = job
    torch.set_num_threads(1)
    env, model = make(kind, friction, case == "floor")
    env.observation_noise = NOISE[noise]
    rows = []
    try:
        for seed, placement in seeds:
            obs, info = env.reset(seed=seed, options={"placement": placement} if placement else None)
            while True:
                obs, _, done, truncated, info = env.step(model.predict(obs, deterministic=True)[0])
                if done or truncated:
                    break
            goal = env.config["task"]["goal_center_xy_m"]
            rows.append(dict(model=name, case=case, seed=seed, success=int(info["success"]),
                             reason=info["termination_reason"], lifted=int(info["lifted"]),
                             final_mm=round(math.dist(info["cube_position_m"][:2], goal) * 1000, 3),
                             seconds=round(info["elapsed_s"], 3), ik_rejects=info["ik_reject_count"]))
    finally:
        env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, help="name=kind 형식")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=7000)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--quick", action="store_true", help="공식·새 배치(잡음 없음)만")
    args = parser.parse_args()
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    fresh = [(s, None) for s in range(args.seed_start, args.seed_start + args.count)]
    cases = [("official", "clean", 1.0, [(s, None) for s in range(10)]), ("clean", "clean", 1.0, fresh)]
    if not args.quick:
        cases += [("edge", "clean", 1.0, list(enumerate(EDGE_CASE_PLACEMENTS, 1000))),
                  ("bias1", "bias1", 1.0, fresh), ("friction0.7", "clean", 0.7, fresh),
                  ("friction1.3", "clean", 1.3, fresh), ("floor", "clean", 1.0, fresh)]
    models = [m.split("=", 1) for m in args.models]
    jobs = [(name, kind, case, noise, friction, seeds[i:i + 10])
            for case, noise, friction, seeds in cases for name, kind in models
            for i in range(0, len(seeds), 10) if not (case == "floor" and kind.startswith("phase:"))]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for group in pool.map(batch, jobs) for row in group]
    write_csv(out / "trials.csv", rows)
    summaries = []
    for case, *_ in cases:
        for name, _ in models:
            group = [r for r in rows if r["model"] == name and r["case"] == case]
            if not group:
                continue
            ok = [r for r in group if r["success"]]
            summary = dict(case=case, model=name, trials=len(group), successes=len(ok),
                           lifted=sum(r["lifted"] for r in group),
                           final_mm=round(float(np.mean([r["final_mm"] for r in group])), 3),
                           success_seconds=round(float(np.mean([r["seconds"] for r in ok])), 3) if ok else None)
            summaries.append(summary)
            print(summary, flush=True)
    write_csv(out / "summary.csv", summaries)


if __name__ == "__main__":
    main()
