"""#56 정책 비교: 비전 오차 조건 × 마찰에서 개발 30 · 경계 8 · 공식 10 성공 수.

사용 (저장소 루트에서):
  PYTHONPATH=. python3 records/descend_noise_eval.py <policy_zip> [<policy_zip> ...] [--jobs 12]
각 정책 zip 옆의 config_resolved.yaml(정책과 같은 control 설정)을 쓰고, 관측 노이즈만 조건별로 바꾼다.
결과는 한 줄에 한 조건씩 JSON으로 출력한다.
"""
import argparse, collections, copy, json, math, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# 조건 이름: (치우침 σ mm, 흔들림 σ mm, yaw σ deg). 흔들림·yaw는 12/12 Jetson 정지 큐브 실측값.
NOISE = {
    "clean": (0.0, 0.0, 0.0),
    "jitter": (0.0, 0.34, 1.95),
    "jitter+bias1": (1.0, 0.34, 1.95),
    "jitter+bias2": (2.0, 0.34, 1.95),
    # 가혹 조건(기본 평가에는 안 넣음, --noise로 지정): 흔들림 2배·yaw 2배 + 치우침 3 mm
    "harsh": (3.0, 0.68, 3.9),
}
FRICTION = (1.0, 0.5)


def run_one(job):
    from stable_baselines3 import SAC
    from learning.env import PickPlaceEnv, load_config
    from learning.evaluate import EDGE_CASE_PLACEMENTS

    policy, noise, k, holdout = job      # holdout: None 또는 시작 seed
    policy = Path(policy)
    cfg = load_config(policy.with_name("config_resolved.yaml"))
    b, j, y = NOISE[noise]
    cfg = copy.deepcopy(cfg)
    cfg["training"]["observation_noise"] = {"cube_xy_bias_std_m": b / 1000, "cube_xy_std_m": j / 1000,
                                            "cube_yaw_std_rad": math.radians(y)}
    cfg["training"]["friction_scale_range"] = None     # 평가는 마찰 조건을 아래에서 고정한다
    env = PickPlaceEnv(config=cfg, variant="smooth")
    env.model.geom_friction[:, 0] *= k
    model = SAC.load(policy, device="cpu")
    if holdout is not None:
        # 선택에 쓰지 않은 배치(seed holdout ~ holdout+99). 개발·경계·공식으로 고른 정책의 선택 편향을 확인한다.
        groups = {"holdout": [(holdout + s, None) for s in range(100)]}
    else:
        groups = {"dev": [(100 + s, None) for s in range(30)],
                  "edge": [(1000 + i, p) for i, p in enumerate(EDGE_CASE_PLACEMENTS)],
                  "official": [(s, None) for s in range(10)]}
    result = {"policy": str(policy), "noise": noise, "friction": k}
    fails, times, changes = collections.Counter(), [], []
    for name, jobs in groups.items():
        ok = 0
        for seed, placement in jobs:
            obs, info = env.reset(seed=seed, options={"placement": placement} if placement else None)
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            changes.append(info["mean_action_change"])
            if info["success"]:
                ok += 1
                times.append(info["elapsed_s"])
            else:
                fails[f"{info['termination_reason']}@{info['stage']}"] += 1
        result[name] = f"{ok}/{len(jobs)}"
    env.close()
    result["t_success_s"] = round(float(np.mean(times)), 2) if times else None
    result["action_change"] = round(float(np.mean(changes)), 4)
    result["fail"] = dict(fails)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policies", nargs="+")
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--noise", nargs="+", default=[n for n in NOISE if n != "harsh"])
    parser.add_argument("--friction", nargs="+", type=float, default=list(FRICTION))
    parser.add_argument("--holdout", action="store_true", help="seed 300~399 100개만 평가")
    parser.add_argument("--holdout-start", type=int, default=None, help="홀드아웃 시작 seed (예: 400)")
    args = parser.parse_args()
    start = args.holdout_start if args.holdout_start is not None else (300 if args.holdout else None)
    jobs = [(p, n, k, start) for p in args.policies for n in args.noise for k in args.friction]
    with Pool(args.jobs) as pool:
        for result in pool.imap(run_one, jobs):
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.exit(main())
