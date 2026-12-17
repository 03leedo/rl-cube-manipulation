"""같은 MuJoCo 배치에서 규칙 내려놓기(기존)와 SAC 내려놓기(새 모델)를 비교한다.

각 모델은 자기 폴더의 config_resolved.yaml(제어 단계 포함)로 실행한다. 공식 Seed 0~9,
경계 배치, 새 배치(잡음 없음·관측 오차), 작업면 마찰 0.7배·1.3배를 같은 조건으로 돌린다.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from learning.env import ObservationNoise, PickPlaceEnv, load_config, resolve_path
from learning.evaluate import EDGE_CASE_PLACEMENTS, load_sac, write_csv
from learning.train_place_xy import SOURCE

NOISE = {"clean": ObservationNoise(), "bias1": ObservationNoise(0.001, 0.00034, math.radians(1.95))}


def margin_mm(xy, yaw, task):
    """밑면이 목표 사각형 안쪽으로 남긴 최소 여유(mm). 음수면 벗어남."""
    half = task["cube_size_m"] / 2 * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
    return min(task["goal_side_m"] / 2 - abs(a - b) - half
               for a, b in zip(xy, task["goal_center_xy_m"])) * 1000


def trial(env, model, seed, placement=None):
    obs, info = env.reset(seed=seed, options={"placement": placement} if placement else None)
    while True:
        obs, _, done, truncated, info = env.step(model.predict(obs, deterministic=True)[0])
        if done or truncated:
            break
    task = env.config["task"]
    xy = info["cube_position_m"][:2]
    return dict(seed=seed, success=int(info["success"]), reason=info["termination_reason"],
                final_mm=round(math.dist(xy, task["goal_center_xy_m"]) * 1000, 4),
                margin_mm=round(margin_mm(xy, info["cube_yaw_rad"], task), 4),
                ik_rejects=info["ik_reject_count"], seconds=round(info["elapsed_s"], 3))


def batch(job):
    name, path, case, noise, friction, seeds = job
    torch.set_num_threads(1)
    cfg = load_config(path.with_name("config_resolved.yaml"))
    cfg.pop("_source", None)
    # 학습 설정의 마찰 랜덤화를 끄고 두 모델에 같은 마찰을 고정한다.
    cfg.setdefault("training", {})["friction_scale_range"] = [friction, friction]
    env = PickPlaceEnv(config=cfg, variant="smooth")
    env.observation_noise = NOISE[noise]
    try:
        model = load_sac(path)
        return [dict(model=name, case=case, **trial(env, model, seed, placement))
                for seed, placement in seeds]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="policies/grasp_place_sac/policy_final.zip")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=5000)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    fresh = [(s, None) for s in range(args.seed_start, args.seed_start + args.count)]
    cases = [("official", "clean", 1.0, [(s, None) for s in range(10)]),
             ("edge", "clean", 1.0, list(enumerate(EDGE_CASE_PLACEMENTS, 1000))),
             ("clean", "clean", 1.0, fresh), ("bias1", "bias1", 1.0, fresh),
             ("friction0.7", "clean", 0.7, fresh), ("friction1.3", "clean", 1.3, fresh)]
    models = (("rule_place", resolve_path(SOURCE)), ("sac_place", resolve_path(args.model)))
    jobs = [(name, path, case, noise, friction, seeds[i:i + 10])
            for case, noise, friction, seeds in cases for name, path in models
            for i in range(0, len(seeds), 10)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for group in pool.map(batch, jobs) for row in group]
    write_csv(out / "trials.csv", rows)
    summaries = []
    for case, *_ in cases:
        for name, _ in models:
            group = [r for r in rows if r["model"] == name and r["case"] == case]
            summary = dict(case=case, model=name, trials=len(group),
                           successes=sum(r["success"] for r in group),
                           final_mm=round(float(np.mean([r["final_mm"] for r in group])), 3),
                           min_margin_mm=round(float(np.min([r["margin_mm"] for r in group])), 3),
                           mean_margin_mm=round(float(np.mean([r["margin_mm"] for r in group])), 3),
                           ik_rejects=sum(r["ik_rejects"] for r in group))
            summaries.append(summary)
            print(summary)
    write_csv(out / "summary.csv", summaries)


if __name__ == "__main__":
    main()
