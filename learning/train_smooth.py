"""성공한 단계 없는 정책에서 이어서, 쓸데없는 움직임을 줄이도록 SAC로 더 학습한다 (12/19, #73).

규칙 시연은 쓰지 않는다. 재생 버퍼는 시작 정책이 직접 움직인 기록으로 채운다. actor 손실에 두 항을 더한다.
- 기준 유지: 시작 정책과 크게 달라지지 않게 한다.
- 부드러움: 이어진 두 순간의 행동 차이와, 관측이 조금 흔들릴 때의 행동 차이를 줄인다(집게 제외).
--along-arm을 주면 손목을 팔이 뻗은 방향으로 틀어 잡는 법도 배운다. 시작 정책에게 손목 오차만 그 방향 기준으로
바꿔 보여 준 행동을 정답으로 삼는다(학습 전용). 학습한 정책은 원래 관측만 보고 스스로 튼다.
실행할 때는 신경망 출력을 그대로 쓴다. 필터나 규칙을 덧붙이지 않는다.
"""
import argparse
import copy
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv

from learning.env import load_config, resolve_path, save_resolved
from learning.full_env import ENV_VERSION, PAN_AXIS_X_M, FullEnv
from learning.train import package_versions
from learning.train_full import fill_buffer, sample_weights
from learning.train_xyz5_direct import DirectSAC, SaveAfterUpdate

MOVES = [0, 1, 2, 4]          # XYZ와 손목. 3번 집게는 한 번에 바뀌어야 하므로 뺀다.


class Teacher(torch.nn.Module):
    """고정한 시작 정책. along_arm이면 손목 오차(관측 21·22)를 팔이 뻗은 방향 기준으로 바꿔 보여 준다."""

    def __init__(self, actor, along_arm, config, recover=False):
        super().__init__()
        self.recover = recover
        self.actor, self.along_arm = copy.deepcopy(actor).eval(), along_arm
        self.goal, self.scale = config["task"]["goal_center_xy_m"], config["observation"]["error_scale_m"]

    def forward(self, obs, deterministic=True):
        if self.along_arm:
            x, y = self.goal[0] - self.scale * obs[:, 12], self.goal[1] - self.scale * obs[:, 13]
            yaw = obs[:, 21] * math.pi + torch.atan2(y, x - PAN_AXIS_X_M)
            obs = obs.clone()
            obs[:, 21], obs[:, 22] = (yaw / math.pi).clamp(-1, 1), (yaw / 0.2).clamp(-1, 1)
        with torch.no_grad():
            action = self.actor(obs, deterministic=True)
        return self.correct(obs, action.clone()) if self.recover else action

    def correct(self, obs, action):
        """학습 때만 쓰는 정답: 빈손이면 다시 열고, 목표 근처에 낮게 들고 있으면 다가가서 놓는다."""
        held, closed, age = obs[:, 18] > 0.5, obs[:, 19] < 0, obs[:, 20] * 1.5
        height, gap = obs[:, 16] * 0.05 + 0.019, obs[:, 6:8] * self.scale
        distance = gap.norm(dim=1)
        action[closed & ~held & (age > 0.8), 3] = 1.0
        low = held & closed & (age > 0.9) & (height < 0.030)
        near = low & (distance < 0.025) & (distance >= 0.006)
        action[near, :2] = (gap[near] / 0.006).clamp(-1, 1)
        action[near, 2] = action[near, 2].clamp(min=0.0)
        there = low & (distance < 0.009) & (height < 0.028)
        action[there, :3], action[there, 3] = 0.0, 1.0
        return action


def imitate(actor, teacher, data, epochs):
    """정답 행동을 따라 하도록 actor를 맞춘다. 집게를 바꾸는 드문 순간은 크게 센다."""
    obs = torch.as_tensor(data["obs"])
    label = torch.cat([teacher(part) for part in obs.split(4096)])
    weight = torch.as_tensor(sample_weights(data["obs"], label.numpy()), dtype=torch.float32)
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    for _ in range(epochs):
        for idx in torch.randperm(len(obs)).split(512):
            error = ((actor(obs[idx], deterministic=True) - label[idx]) ** 2).sum(1)
            loss = (weight[idx] * error).sum() / weight[idx].sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    print(f"[모방] 기록 {len(obs)}개, 오차 {loss.item():.4f}", flush=True)


class SmoothSAC(DirectSAC):
    teacher, smooth_weight, anchor_weight, observation_std = None, 0.0, 0.0, 0.1

    def train(self, gradient_steps, batch_size=64):
        SAC.train(self, gradient_steps, batch_size)
        if self.actor_lr == 0.0:                      # critic 예열 중
            return
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size)
            obs = batch.observations
            with torch.no_grad():
                reference = self.teacher(obs, deterministic=True)
            action = self.actor(obs, deterministic=True)
            after = self.actor(batch.next_observations, deterministic=True)
            near = self.actor(obs + self.observation_std * torch.randn_like(obs), deterministic=True)
            anchor = ((action - reference) ** 2).sum(1).mean()
            time = ((1 - batch.dones) * (after - action)[:, MOVES] ** 2).sum(1).mean()
            space = ((near - action)[:, MOVES] ** 2).sum(1).mean()
            loss = self.anchor_weight * anchor + self.smooth_weight * (time + space)
            self.actor.optimizer.zero_grad()
            loss.backward()
            self.actor.optimizer.step()
        for name, value in (("anchor", anchor), ("smooth_time", time), ("smooth_space", space)):
            self.logger.record(f"train/{name}", value.item())

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["teacher"]


def rollouts(job):
    """정책이 움직인 기록. 절반은 행동에 잡음을 넣는다. guided면 정답을 내는 정책이 움직인다."""
    seeds, cfg, path, guided = job
    torch.set_num_threads(1)
    env, policy, rng = FullEnv(config=cfg), SAC.load(path, device="cpu"), np.random.default_rng(seeds[0])
    guide = Teacher(policy.actor, guided[0], cfg, guided[1]) if guided else None
    rows, success = {k: [] for k in ("obs", "action", "reward", "next_obs", "done")}, 0
    for i, seed in enumerate(seeds):
        obs, _ = env.reset(seed=seed)
        end = False
        while not end:
            action = guide(torch.as_tensor(obs[None]))[0].numpy() if guide else policy.predict(obs, deterministic=True)[0]
            if i % 2:
                action[MOVES] = np.clip(action[MOVES] + rng.normal(0, 0.3, len(MOVES)), -1, 1)
            after, reward, done, cut, info = env.step(action)
            for key, value in zip(rows, (obs, action, reward, after, done)):
                rows[key].append(value)
            obs, end = after, done or cut
        success += bool(info["success"])
    env.close()
    return {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}, success


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", default="policies/free_sac_56_mix/policy_final.zip")
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--interval", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--critic-warmup", type=int, default=6000)
    ap.add_argument("--actor-lr", type=float, default=3e-5)
    ap.add_argument("--smooth-weight", type=float, default=1.0)
    ap.add_argument("--anchor-weight", type=float, default=2.0)
    ap.add_argument("--action-change-weight", type=float, default=0.1)
    ap.add_argument("--delay-ticks", type=int, nargs=2, help="명령 지연 범위(50 ms 단위). 생략하면 시작 정책의 환경 그대로")
    ap.add_argument("--along-arm", action="store_true", help="손목을 팔이 뻗은 방향으로 틀어 잡도록 학습한다")
    ap.add_argument("--rounds", type=int, default=3, help="--along-arm: 스스로 움직인 상태에서 정답을 다시 배우는 횟수")
    ap.add_argument("--mismatch", action="store_true", help="측정 어긋남·약한 서보·미끄러움을 회차마다 섞는다")
    ap.add_argument("--recover", action="store_true", help="빈손으로 닫힌 상태와 목표 근처에서 못 놓는 상태를 벗어나도록 학습한다")
    ap.add_argument("--servo", action="store_true", help="12/18 실물 기록에서 잰 서보 지연·응답과 실물 시작 자세를 넣는다")
    ap.add_argument("--place-offset", type=float, nargs=2, help="학습 때 쓸 놓는 보정(m)")
    ap.add_argument("--seed", type=int, default=71)
    args = ap.parse_args()
    n = args.workers
    if args.steps % n or args.interval % n:
        ap.error("steps와 interval은 workers로 나누어떨어져야 한다")
    torch.set_num_threads(1)
    init = resolve_path(args.init)
    cfg = load_config(init.with_name("config_resolved.yaml"))
    cfg["reward"]["smooth_action_change_weight"] = args.action_change_weight
    if args.along_arm:
        cfg["reward"]["yaw_along_arm"] = True
    if args.mismatch:
        # 실물과 어긋나는 정도를 회차마다 바꾼다: 측정 위치·방향, 서보 힘, 마찰, 명령 지연
        cfg["training"]["mismatch"] = dict(xy_m=0.008, z_m=0.003, yaw_rad=0.14)
        cfg["training"]["friction_scale_range"] = [0.5, 1.3]
        cfg["model"]["real_servo"]["kp_range"] = [14, 200]
    if args.servo:
        # 실물: 지연 0.06~0.09초, 응답 0.08~0.12초, 준비 자세 손목 약 1.35 rad
        cfg["training"]["servo_response"] = dict(delay_s=[0.04, 0.11], tau_s=[0.06, 0.14])
        cfg["model"]["start_center_range"]["roll_rad"] = [-0.25, 1.5]
    if args.place_offset:
        cfg["control"]["place_offset_xy_m"] = list(args.place_offset)
    if args.delay_ticks:
        cfg["training"]["command_delay_ticks"] = list(args.delay_ticks)
    out = resolve_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    first = 2_000_000 + args.seed * 1000
    seeds = list(range(first, first + args.episodes))

    def gather(seeds, path, guided=None):
        with ProcessPoolExecutor(n) as pool:
            return list(pool.map(rollouts, [(seeds[i::n], cfg, str(path), guided) for i in range(n)]))

    teach = args.along_arm or args.recover
    parts = gather(seeds, init, (args.along_arm, args.recover) if teach else None)
    data = {k: np.concatenate([p[k] for p, _ in parts]) for k in parts[0][0]}
    hp = dict(learning_rate=3e-4, batch_size=256, gamma=0.98, tau=0.005, ent_coef=0.005, learning_starts=0,
              gradient_steps=1, buffer_size=args.steps + len(data["obs"]) * (4 * args.rounds if teach else 1) + n)
    cfg["training"].update(hp, actor_lr=args.actor_lr)
    save_resolved(cfg, out, dict(algorithm="SAC", init="actor", source=args.init, seed=args.seed, workers=n,
                                 steps=args.steps, critic_warmup=args.critic_warmup,
                                 smooth_weight=args.smooth_weight, anchor_weight=args.anchor_weight,
                                 start_episodes=args.episodes, start_success=sum(s for _, s in parts),
                                 environment_version=ENV_VERSION, packages=package_versions()))
    print(f"시작 정책 기록 {len(data['obs'])}개, 성공 {sum(s for _, s in parts)}/{args.episodes}", flush=True)
    env = SubprocVecEnv([partial(FullEnv, cfg) for _ in range(n)], start_method="spawn")
    try:
        model = SmoothSAC("MlpPolicy", env, seed=args.seed, device="cpu", policy_kwargs=dict(net_arch=[256, 256]), **hp)
        model.actor.load_state_dict(SAC.load(init, device="cpu").actor.state_dict())
        model.teacher = Teacher(model.actor, args.along_arm, cfg, args.recover)
        if teach:
            imitate(model.actor, model.teacher, data, 15)
            for k in range(1, args.rounds + 1):
                path = out / f"policy_imitate{k}.zip"
                model.save(path, exclude=["demos"])
                more = gather([s + 10_000 * k for s in seeds], path)
                print(f"[{k}회] 스스로 움직여 성공 {sum(s for _, s in more)}/{args.episodes}", flush=True)
                data = {key: np.concatenate([data[key], *(p[key] for p, _ in more)]) for key in data}
                imitate(model.actor, model.teacher, data, 10)
            model.save(out / "policy_imitate.zip", exclude=["demos"])
        model.actor_lr, model.interval = args.actor_lr, args.interval
        model.smooth_weight, model.anchor_weight = args.smooth_weight, args.anchor_weight
        model.set_logger(configure(str(out / "log"), ["csv"]))
        fill_buffer(model, data)
        if args.critic_warmup:
            model.warm_critic(args.critic_warmup, hp["batch_size"])
        model.learn(args.steps, callback=SaveAfterUpdate(), log_interval=10)
        model.save(out / "policy_final.zip", exclude=["demos"])
        print("끝", model._n_updates, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
