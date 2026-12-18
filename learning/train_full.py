"""full 모드(#73) SAC 학습: 규칙 스크립트 시연으로 actor를 초기화한 뒤 SAC로 이어 학습한다.

1. 시연 수집: learning.full_expert 스크립트를 FullEnv에서 실행한다. 절반의 회차는 실행 행동에
   잡음을 넣어(라벨은 잡음 없는 스크립트 행동) 정책이 경로에서 벗어난 상태도 배운다.
2. 행동 복제: SAC actor의 확률분포로 시연 행동의 음의 로그우도를 줄인다.
3. critic 예열: 시연 전이만으로 actor를 고정한 채 Q를 학습한다.
4. SAC: 시연 전이를 replay buffer에 둔 채 일반 SAC로 학습한다.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from learning.env import ObservationNoise, load_config, resolve_path, save_resolved
from learning.full_env import ENV_VERSION, FullEnv, full_config
from learning.full_expert import expert_action
from learning.train import package_versions
from robot.free_control import COMMAND_INDEX, FREE_SIZE


def collect(job):
    """한 작업자가 회차 목록을 시연한다. (obs, label, executed, reward, next_obs, done) 배열."""
    seeds, noise_std, cfg, model_path, beta = job
    torch.set_num_threads(1)
    env = FullEnv(config=cfg)
    learner = SAC.load(model_path, device="cpu") if model_path else None
    rng = np.random.default_rng(seeds[0] + 7)
    rows = {k: [] for k in ("obs", "label", "action", "reward", "next_obs", "done")}
    successes = 0
    try:
        for i, seed in enumerate(seeds):
            env.observation_noise = ObservationNoise() if rng.random() < 0.5 else ObservationNoise.from_config(cfg)
            obs, info = env.reset(seed=seed)
            noisy = i % 2 == 1
            while True:
                state = env._controller_state(env._measured)
                label = expert_action(env.controller, state, cfg)[:env.action_size]
                action = label.copy()
                if learner is not None and rng.random() >= beta:
                    # DAgger: 학습 중인 정책이 움직이고, 그 상태의 스크립트 행동을 라벨로 쓴다.
                    action = learner.predict(obs, deterministic=not noisy)[0].astype(np.float64)
                elif noisy:
                    action[:3] = np.clip(action[:3] + rng.normal(0, noise_std, 3), -1, 1)
                    if len(action) == 5:
                        action[4] = np.clip(action[4] + rng.normal(0, noise_std), -1, 1)
                next_obs, reward, done, truncated, info = env.step(action)
                for key, value in zip(rows, (obs, label, action, reward, next_obs, done)):
                    rows[key].append(value)
                obs = next_obs
                if done or truncated:
                    successes += bool(info["success"])
                    break
    finally:
        env.close()
    return {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}, successes


def sample_weights(obs, label):
    """집게를 닫는 순간(접근 중 닫기)과 여는 순간(운반 중 열기)은 회차마다 몇 틱뿐이라 가중치를 크게 둔다."""
    if label.shape[1] < 4:
        return np.ones(len(obs))             # 집게 규칙이면 드문 행동이 없다
    if obs.shape[1] == FREE_SIZE:
        return 1.0 + 19.0 * (np.sign(obs[:, COMMAND_INDEX]) != np.sign(label[:, 3]))   # 여닫기를 바꾸는 순간
    close = (obs[:, 0] > 0.5) & (label[:, 3] < -0.5)
    release = (obs[:, 2] > 0.5) & (label[:, 3] > 0.5)
    return 1.0 + 19.0 * (close | release)


def behaviour_clone(model, demos, epochs, batch_size=512):
    actor = model.policy.actor
    obs = torch.as_tensor(demos["obs"])
    label = torch.as_tensor(np.clip(demos["label"], -0.97, 0.97))
    weight = torch.as_tensor(sample_weights(demos["obs"], demos["label"]), dtype=torch.float32)
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
    for epoch in range(epochs):
        order = torch.randperm(len(obs))
        total = 0.0
        for start in range(0, len(obs), batch_size):
            idx = order[start:start + batch_size]
            mean, log_std, kwargs = actor.get_action_dist_params(obs[idx])
            dist = actor.action_dist.proba_distribution(mean, log_std, **kwargs)
            loss = -(weight[idx] * dist.log_prob(label[idx])).sum() / weight[idx].sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        print(f"[bc] epoch {epoch + 1}/{epochs} nll {total / len(obs):.4f}", flush=True)


class DemoRegularizedSAC(SAC):
    """SAC 갱신마다 시연(스크립트 라벨) 쪽으로 당기는 행동 복제 항을 한 번 더 준다.

    시연으로만 예열한 critic은 시연에 없는 행동의 Q를 과대평가해서, 그대로 SAC를 돌리면
    actor가 처음 몇 천 스텝 안에 무너졌다(성공률 0). 시연 행동과의 가중 제곱오차를 함께
    줄이면 Q가 실제로 더 좋은 쪽으로만 조금씩 벗어난다 (SAC + BC 정규화).
    """

    demos = None
    bc_weight = 1.0

    def train(self, gradient_steps, batch_size=64):
        super().train(gradient_steps, batch_size)
        if self.demos is None or self.bc_weight <= 0:
            return
        obs, label, weight = self.demos
        actor = self.policy.actor
        for _ in range(gradient_steps):
            idx = torch.randint(0, len(obs), (batch_size,))
            action = actor(obs[idx], deterministic=True)
            error = ((action - label[idx]) ** 2).sum(dim=1)
            loss = self.bc_weight * (weight[idx] * error).sum() / weight[idx].sum()
            actor.optimizer.zero_grad()
            loss.backward()
            actor.optimizer.step()
        self.logger.record("train/bc_loss", loss.item())


def fill_buffer(model, demos):
    buffer, n = model.replay_buffer, model.n_envs
    count = len(demos["obs"]) // n * n
    for start in range(0, count, n):
        sl = slice(start, start + n)
        buffer.add(demos["obs"][sl], demos["next_obs"][sl], demos["action"][sl],
                   demos["reward"][sl], demos["done"][sl], [{} for _ in range(n)])
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=150_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--demo-episodes", type=int, default=400)
    parser.add_argument("--bc-epochs", type=int, default=30)
    parser.add_argument("--critic-warmup", type=int, default=20_000)
    parser.add_argument("--dagger-rounds", type=int, default=3)
    parser.add_argument("--dagger-episodes", type=int, default=200)
    parser.add_argument("--bc-weight", type=float, default=2.0)
    parser.add_argument("--gripper", choices=("rule", "policy", "policy_yaw", "policy_all"), default="rule",
                        help="rule: SAC는 XYZ만(강의 구성), policy: 집게 개폐 시점까지 SAC, policy_yaw: 손목 회전까지 SAC, policy_all: 후퇴와 유지도 정책 제어")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--config", help="이 설정(config_resolved 형식)으로 학습한다. 주면 --gripper는 쓰지 않는다")
    args = parser.parse_args()
    cfg = load_config(resolve_path(args.config)) if args.config else full_config(gripper=args.gripper)
    hp = dict(algorithm="SAC", policy="MlpPolicy", net_arch=[256, 256], learning_rate=3e-4,
              buffer_size=1_000_000, batch_size=256, gamma=0.98, tau=0.005, ent_coef=0.005,
              demo_episodes=args.demo_episodes, demo_noise_std=0.3, bc_epochs=args.bc_epochs,
              critic_warmup=args.critic_warmup, bc_weight=args.bc_weight)
    cfg["training"].update(hp)
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)

    # 시연 seed는 공식 0~9·개발 100~129·평가 7000번대와 겹치지 않는다.
    def gather(first, count, model_path=None, beta=1.0):
        seeds = list(range(first, first + count))
        jobs = [(seeds[i::args.workers], hp["demo_noise_std"], cfg, model_path, beta)
                for i in range(args.workers)]
        with ProcessPoolExecutor(args.workers) as pool:
            parts = list(pool.map(collect, jobs))
        return ({k: np.concatenate([p[k] for p, _ in parts]) for k in parts[0][0]},
                sum(s for _, s in parts))

    demos, demo_success = gather(300_000, args.demo_episodes)
    print(f"[demo] {len(demos['obs'])} transitions, script success {demo_success}/{args.demo_episodes}", flush=True)

    save_resolved(cfg, out, dict(
        algorithm="SAC", init="behaviour_cloning", environment_version=ENV_VERSION,
        observation_version=cfg["observation"]["version"], seed=args.seed, steps=args.steps,
        workers=args.workers, demo_episodes=args.demo_episodes, demo_success=demo_success,
        dagger_rounds=args.dagger_rounds, dagger_episodes=args.dagger_episodes,
        packages=package_versions()))
    factories = [partial(FullEnv, cfg) for _ in range(args.workers)]
    env = SubprocVecEnv(factories, start_method="spawn") if args.workers > 1 else DummyVecEnv(factories)
    try:
        model = DemoRegularizedSAC("MlpPolicy", env, seed=args.seed, device="cpu", verbose=1,
                    policy_kwargs=dict(net_arch=hp["net_arch"]), learning_starts=0,
                    gradient_steps=args.workers, **{k: hp[k] for k in (
                        "learning_rate", "buffer_size", "batch_size", "gamma", "tau", "ent_coef")})
        model.set_logger(configure(str(out / "log"), ["stdout", "csv"]))
        behaviour_clone(model, demos, args.bc_epochs)
        model.save(out / "policy_bc0.zip")
        for round_ in range(1, args.dagger_rounds + 1):
            new, success = gather(300_000 + 10_000 * round_, args.dagger_episodes,
                                  str(out / f"policy_bc{round_ - 1}.zip"), beta=0.3 / round_)
            print(f"[dagger {round_}] {len(new['obs'])} transitions, success {success}/{args.dagger_episodes}",
                  flush=True)
            demos = {k: np.concatenate([demos[k], new[k]]) for k in demos}
            behaviour_clone(model, demos, max(5, args.bc_epochs // 3))
            model.save(out / f"policy_bc{round_}.zip", exclude=["demos", "bc_weight"])
        model.save(out / "policy_bc.zip")
        print(f"[buffer] {fill_buffer(model, demos)} demo transitions", flush=True)
        if args.critic_warmup:
            # SAC.train은 actor도 갱신하므로 예열 뒤 행동 복제 가중치로 되돌린다.
            import copy
            actor_state = copy.deepcopy(model.actor.state_dict())
            optimizer_state = copy.deepcopy(model.actor.optimizer.state_dict())
            model.train(gradient_steps=args.critic_warmup, batch_size=hp["batch_size"])
            model.actor.load_state_dict(actor_state)
            model.actor.optimizer.load_state_dict(optimizer_state)
            print("[warmup] critic trained on demonstrations", flush=True)
        model.demos = (torch.as_tensor(demos["obs"]), torch.as_tensor(demos["label"]),
                       torch.as_tensor(sample_weights(demos["obs"], demos["label"]), dtype=torch.float32))
        model.bc_weight = hp["bc_weight"]
        callback = CheckpointCallback(max(1, 10_000 // args.workers), str(out / "checkpoints"))
        model.learn(args.steps, callback=callback, log_interval=50, reset_num_timesteps=False)
        model.save(out / "policy_final.zip", exclude=["demos", "bc_weight"])
    finally:
        env.close()


if __name__ == "__main__":
    main()
