"""MuJoCo 직접 행동 정책 학습. CEM으로 초기화한 뒤 선택적으로 PGPE로 이어 학습한다."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from learning.arm import ARM_KEYS, ArmEnv, ArmPolicy, OBS_VERSION, VERSION, arm_config
from learning.env import REPO_ROOT, load_config, save_resolved


def _init_worker(config):
    global _env
    _env = ArmEnv(config=config)


def _fork(env):
    """같은 초기 조건과 물리 이력에서 후보 행동들을 비교한다."""
    child = copy.copy(env)
    child.data = copy.copy(env.data)
    child.robot = copy.copy(env.robot)
    child.robot.data = child.data
    child._tracker = copy.copy(env._tracker)
    child._action_changes = env._action_changes.copy()
    child._noise_rng = copy.deepcopy(env._noise_rng)
    return child


def _rollout(env, policy, steps):
    obs = env._observation()
    total = 0.
    for _ in range(steps):
        action, _ = policy.predict(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        if terminated or truncated:
            break
    return total


def _sample(args):
    seed, prefix, candidates, ticks = args
    _env.reset(seed=seed)
    if len(prefix):
        _rollout(_env, ArmPolicy(prefix, ticks), len(prefix) * ticks)
    rows = []
    for theta in candidates:
        env = _fork(_env)
        value = 0. if env._done else _rollout(env, ArmPolicy([theta], ticks), ticks)
        m = env._measured
        rows.append([value, m["grasped"], m["status"].lifted,
                     m["status"].hold_elapsed_s > 0, env._success, env._ticks - _env._ticks])
    return rows


def _episode(args):
    seed, policy, horizon, augment = args
    options = None
    if augment:
        # 정사각형의 대칭 구간 양 끝도 자주 추출한다. 같은 쌍은 같은 배치·관측 오차로 시작한다.
        rng = np.random.default_rng(seed)
        task = _env.config["task"]
        options = {"placement": {
            "x_m": rng.uniform(*task["spawn_x_m"]),
            "y_m": rng.uniform(*task["spawn_y_m"]),
            "yaw_rad": (rng.beta(.45, .45) - .5) * np.pi / 2,
        }}
    _env.reset(seed=seed, options=options)
    total = _rollout(_env, policy, horizon)
    return total, int(_env._success), _env._ticks


def _angle_returns(args):
    """한 배치에서 같은 각도 특성을 내는 후보들의 물리 궤적은 한 번만 계산한다."""
    seed, policies, horizon = args
    obs, _ = _env.reset(seed=seed)
    cache, values = {}, []
    for p in policies:
        angle = p.angle_feature(obs[5])
        if angle not in cache:
            trial = _fork(_env)
            total = _rollout(trial, p, horizon)
            cache[angle] = total, int(trial._success), trial._ticks
        values.append(cache[angle][:2])
    return values, sum(r[2] for r in cache.values())


def fit_angle(config, out, args, policy):
    """다른 가중치는 고정하고 주기적 각도 특성의 중심 한 개를 기대 보상으로 학습한다."""
    centers = np.linspace(-np.pi / 8, np.pi / 8, 65)
    candidates = [policy] + [ArmPolicy(policy.weights, policy.ticks_per_bin, float(c)) for c in centers]
    hold_ticks = int(np.ceil(config["task"]["hold_time_s"] / config["control"]["policy_period_s"]))
    horizon = args.bins * args.ticks + hold_ticks + 1
    seeds = np.random.default_rng(args.seed).integers(10000, 2**31, args.angle_episodes)
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(config,)) as pool:
        rows, steps = zip(*pool.map(_angle_returns, [(int(s), candidates, horizon) for s in seeds]))
    returns, success = np.mean(rows, axis=0).T
    best = int(np.argmax(returns))
    with (out / "angle_log.csv").open("w", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(["center_rad", "train_mean_return", "train_success_rate", "best"])
        for i, p in enumerate(candidates):
            log.writerow([p.yaw_center, returns[i], success[i], int(i == best)])
    candidates[best].save(out / "policy_best.npz")
    metrics = dict(training_ticks=sum(steps), training_horizon=horizon, episodes=len(seeds),
                   yaw_center_rad=candidates[best].yaw_center, wall_seconds=round(time.monotonic()-start, 2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics, flush=True)


def refine(config, out, args, policy):
    """PGPE (Policy Gradients with Parameter-based Exploration).

    같은 배치에서 반대 방향으로 파라미터를 흔들어 회차 누적 보상의 차이를 구한다.
    개폐의 이산 선택은 CEM에서 학습한 값을 유지하고 모든 연속 계수를 함께 갱신한다.
    """
    rng = np.random.default_rng(args.seed)
    theta = policy.weights.copy()
    ticks = policy.ticks_per_bin
    hold_ticks = int(np.ceil(config["task"]["hold_time_s"] / config["control"]["policy_period_s"]))
    horizon = len(theta) * ticks + hold_ticks + 1
    sigma = np.array([.009, .20, .20, .15, .03, .052, .058, 0., .27, .27, .22, .22])
    selection = range(232, 296) if args.augment else range(200, 232)
    worker_config = copy.deepcopy(config)
    if args.augment:
        worker_config["training"]["observation_noise"] = dict(
            cube_xy_bias_std_m=.001, cube_xy_std_m=.00034, cube_yaw_std_rad=np.deg2rad(1.95))
        sigma *= .65
    start = time.monotonic()
    steps = 0
    best = None
    with (out / "refine_log.csv").open("w", newline="", encoding="utf-8") as stream, \
            ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(worker_config,)) as pool:
        log = csv.writer(stream)
        log.writerow(["update", "training_ticks", "rollout_return", "selection_successes",
                      "selection_mean_return", "best"])
        for update in range(args.updates + 1):
            score = ""
            if update:
                eps = rng.standard_normal((args.batch, *theta.shape))
                # 일부 시간 기저만 한 번에 섭동해서 접촉 손실로 인한 분산을 줄인다.
                eps *= rng.random((args.batch, len(theta), 1)) < .4
                seeds = rng.integers(10000, 2**31, args.batch)
                scale = 1. - .65 * (update-1) / args.updates
                jobs = [(int(seed), ArmPolicy(theta + sign * scale * sigma * noise, ticks, policy.yaw_center),
                         horizon, args.augment)
                        for seed, noise in zip(seeds, eps) for sign in (1, -1)]
                results = np.array(list(pool.map(_episode, jobs)))
                steps += int(results[:, 2].sum())
                returns = results[:, 0].reshape(-1, 2)
                score = float(returns.mean())
                # 극단적인 낙하·성공 보상은 포화시켜 소수의 표본이 업데이트를 지배하지 않게 한다.
                advantage = np.tanh((returns[:, 0] - returns[:, 1]) / .7)
                gradient = (advantage[:, None, None] * eps).mean(0)
                theta += .55 * scale * sigma * gradient
            if update % 20 == 0 or update == args.updates:
                current = ArmPolicy(theta, ticks, policy.yaw_center)
                val = np.array(list(pool.map(_episode, [(s, current, horizon, False) for s in selection])))
                key = (int(val[:, 1].sum()), float(val[:, 0].mean()))
                improved = best is None or key > best
                if improved:
                    best = key
                    best_update = update
                    current.save(out / "policy_best.npz")
                print(f"update {update}  steps {steps}  validation {key[0]}/{len(selection)}  "
                      f"return {key[1]:.3f}  time {time.monotonic()-start:.1f}s", flush=True)
                log.writerow([update, steps, score, *key, int(improved)])
            else:
                log.writerow([update, steps, score, "", "", ""])
            stream.flush()
    ArmPolicy(theta, ticks, policy.yaw_center).save(out / "policy_final.npz")
    metrics = dict(training_ticks=steps, training_horizon=horizon, selection_seeds=list(selection),
                   best_update=best_update, best_successes=best[0], wall_seconds=round(time.monotonic()-start, 2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def train(config, out, args):
    rng = np.random.default_rng(args.seed)
    # 초기 분포는 모든 시각에서 동일하다. 학습된 앞 구간의 계수로 다음 탐색을 시작한다.
    initial = np.array([.25, 0., 0., 5., 0., 0., .5, 0.])
    spread = np.array([.42, .60, .60, 2.4, .18, .18, .35, 1.])
    weights = []
    steps = 0
    start = time.monotonic()
    with (out / "training_log.csv").open("w", newline="", encoding="utf-8") as stream, \
            ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(config,)) as pool:
        log = csv.writer(stream)
        log.writerow(["bin", "iteration", "candidate_ticks", "mean_return", "elite_return",
                      "grasped", "lifted", "holding", "success"])
        for index in range(args.bins):
            mean = weights[-1].copy() if weights else initial.copy()
            std = spread.copy()
            for iteration in range(args.iterations):
                candidates = rng.normal(mean, std, (args.population, len(initial)))
                # 전체 분포 및 직전 분포의 근방을 함께 탐색한다.
                candidates[0] = mean
                candidates[1] = mean
                candidates[1, -1] *= -1
                candidates[2:6] = rng.normal(mean, std * .12, (4, len(initial)))
                candidates[2:6:2, -1] *= -1
                # 단일 계수의 효과도 평가한다. 다른 축을 동시에 크게 움직이면
                # 이미 학습한 접촉을 잃어 보상 차이를 볼 수 없는 경우가 많다.
                n = min((args.population - 6) // 4, len(mean) - 1)
                axes = rng.choice(len(mean) - 1, size=n, replace=False)
                delta = np.diag(std)[axes]
                candidates[6:6 + 2*n] = mean + np.vstack((delta, -delta))
                candidates[:, -1] = np.where(candidates[:, -1] >= 0, 1., -1.)
                count = args.batch * (2 if iteration == args.iterations - 1 else 1)
                seeds = rng.integers(10000, 2**31, count)
                results = np.array(list(pool.map(_sample, [(int(s), weights, candidates, args.ticks)
                                                            for s in seeds])))
                steps += int(results[:, :, -1].sum())
                returns = results[:, :, 0]
                values = returns.mean(0) - .1 * returns.std(0)
                best = np.argsort(-values)[:max(2, args.population // 5)]
                elite = candidates[best]
                mean = elite.mean(0)
                std = np.maximum(.08 * spread, .5 * elite.std(0) + .5 * std)
                std[-1] = 1.
                stats = results[:, best[0], 1:-1].mean(0)
                log.writerow([index, iteration, steps, returns.mean(), values[best[0]], *stats])
                stream.flush()
            weights.append(candidates[best[0]])
            ArmPolicy(weights, args.ticks).save(out / "policy_final.npz")
            print(f"bin={index} steps={steps} stats={stats.round(2)} weights={weights[-1].round(3)} "
                  f"wall={time.monotonic()-start:.1f}", flush=True)
    metrics = dict(candidate_ticks=steps, wall_seconds=round(time.monotonic()-start, 2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=9)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--ticks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--refine-from", help="PGPE 초기화에 쓸 실행 이름")
    parser.add_argument("--init-kind", choices=("best", "final"), default="final")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--augment", action="store_true", help="PGPE의 비전 오차와 각도 분포 확대")
    mode.add_argument("--angle-episodes", type=int, help="주기적 각도 특성만 기대 보상으로 학습할 배치 수")
    parser.add_argument("--updates", type=int, default=120)
    args = parser.parse_args(argv)
    if not args.run_name or Path(args.run_name).name != args.run_name:
        parser.error("use a new run name")
    if (args.augment or args.angle_episodes is not None or args.init_kind == "best") and not args.refine_from:
        parser.error("refinement options require --refine-from")
    if args.angle_episodes is not None and args.angle_episodes < 1:
        parser.error("--angle-episodes must be positive")
    if min(args.workers, args.batch, args.iterations, args.ticks, args.bins, args.updates) < 1 or args.population < 6:
        parser.error("all counts must be positive and population >= 6")
    config = arm_config(load_config(args.config, required=ARM_KEYS))
    if args.refine_from:
        from learning.evaluate import load_run

        path, previous = load_run(args.refine_from, args.init_kind)
        if arm_config(previous) != config:
            parser.error("initial model and training environment differ")
        policy = ArmPolicy.load(path)
        config["training"]["algorithm"] = "angle_search" if args.angle_episodes else "PGPE"
        args.bins, args.ticks = len(policy.weights), policy.ticks_per_bin
    out = REPO_ROOT / "runs" / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    save_resolved(config, out, dict(variant="arm", algorithm=config["training"]["algorithm"], environment_version=VERSION,
                                   observation_version=OBS_VERSION, observation_size=7, action_size=6,
                                   **vars(args)))
    if args.angle_episodes:
        fit_angle(config, out, args, policy)
    elif args.refine_from:
        refine(config, out, args, policy)
    else:
        train(config, out, args)


if __name__ == "__main__":
    main()
