"""선택적 모방 학습. 기존 8단계 제어기는 시뮬레이션 시범을 만들 때만 쓴다.

새 환경에서 학생이 받는 관측과 실제로 보낸 5차원 행동을 매 제어 주기마다
짝지어 기록한다. 체크포인트에는 학생 SAC만 남으며 추론에 교사가 필요 없다.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from learning.env import ROLL, load_config, resolve_path
from learning.single_env import SinglePolicyEnv
from robot.control import Phase, PhaseController
from robot.single import ACTION_SIZE, OBS_SIZE, encode_action


def _scripted_xy(controller, state):
    cfg = controller.config
    if controller.phase == Phase.ALIGN_DESCEND and cfg.descend_residual_scale_m > 0:
        return (0.0, 0.0)  # 하강 잔차 모드에서 0은 제어기가 정한 중심선이다.
    error = np.asarray(controller.goal_xy(state)) - state.eef_position_m[:2]
    return np.clip(error / cfg.action_scale_xy_m, -1.0, 1.0)


def _teacher(config, teacher_path):
    if teacher_path is None:
        return PhaseController(config), _scripted_xy

    from robot.adapter import load_policy

    # 하강 잔차 사용 여부 등은 선택한 기존 정책의 설정에 따른다.
    path = resolve_path(teacher_path)
    snapshot_path = path.with_name("config_resolved.yaml")
    snapshot = load_config(snapshot_path)
    if snapshot["control"]["policy_period_s"] != config["control"]["policy_period_s"]:
        raise ValueError("teacher and student control periods differ")
    settings = {**config, "observation": snapshot["observation"], "control": snapshot["control"]}
    return PhaseController(settings), load_policy(path, snapshot_path, settings)


def _rollout(env, controller, predict, seed):
    obs, _ = env.reset(seed=seed)
    controller.reset()
    samples = []
    dt = 0.0
    while True:
        state = env._controller_state(env._measured)
        xy = predict(controller, state) if controller.policy_active else (0.0, 0.0)
        command, _ = controller.update(state, xy, dt)
        if command.done:
            # 교사 종료 판정만으로는 성공 시범으로 인정하지 않는다.
            return [], command.reason

        roll = env.robot.roll_to_align(command.grasp_yaw_rad, command.grasp_yaw_period_rad)
        action = encode_action(state.eef_position_m, env.robot.qpos()[ROLL], command.target_position_m,
                               roll, 1.0 if command.gripper_open else -1.0, env.single_spec)
        # 학생과 같은 이동 한도와 IK로 실행한다. 단계 전환, 닫기, 놓기, 유지 틱도 기록한다.
        samples.append((obs.copy(), action.copy()))
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return (samples if info["success"] else []), info["termination_reason"]
        dt = env.dt


def collect_demos(config: dict, episodes: int, seed: int, *,
                  teacher_path: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """seed부터 차례로 시도하고 성공한 회차만 반환한다. 기본 교사는 목표 추종 스크립트다."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    controller, predict = _teacher(config, teacher_path)
    env = SinglePolicyEnv(config=config)
    samples = []
    successes = 0
    failures = Counter()
    attempts = max(5, 3 * episodes)
    try:
        for index in range(attempts):
            episode, reason = _rollout(env, controller, predict, seed + index)
            if not episode:
                failures[reason] += 1
                continue
            samples.extend(episode)
            successes += 1
            if successes == episodes:
                observations, actions = zip(*samples)
                return np.stack(observations), np.stack(actions)
    finally:
        env.close()
    raise RuntimeError(f"Collected {successes}/{episodes} successful demos in {attempts} attempts. "
                       f"Failures: {dict(failures)}")


def pretrain_actor(model, observations, actions, *, epochs: int, seed: int) -> dict:
    """SAC의 결정적 행동을 시범에 맞춘다. Critic과 SAC optimizer 상태는 건드리지 않는다."""
    import torch

    if epochs < 1:
        raise ValueError("epochs must be positive")
    if model.observation_space.shape != (OBS_SIZE,) or model.action_space.shape != (ACTION_SIZE,):
        raise ValueError("expected a single-policy SAC model")
    if model.use_sde:
        raise ValueError("single-policy BC requires SAC with use_sde=False")
    x = torch.as_tensor(observations, device=model.device, dtype=torch.float32)
    y = torch.as_tensor(actions, device=model.device, dtype=torch.float32)
    if x.ndim != 2 or x.shape[1] != OBS_SIZE or len(x) == 0 or y.shape != (len(x), ACTION_SIZE):
        raise ValueError(f"expected nonempty paired observations [N,{OBS_SIZE}] and actions [N,{ACTION_SIZE}]")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all() or torch.any(y.abs() > 1):
        raise ValueError("demos must be finite and actions in [-1, 1]")

    actor = model.actor
    batch_size = 128
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def mse():
        total = 0.0
        for start in range(0, len(x), batch_size):
            batch = slice(start, start + batch_size)
            total += (actor(x[batch], deterministic=True) - y[batch]).square().sum().item()
        return total / y.numel()

    initial = mse()
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            loss = (actor(x[batch], deterministic=True) - y[batch]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    # 결정적 MSE로는 표준편차가 학습되지 않는다. 작은 탐색 폭으로 시작해 SAC가 이어서 조정한다.
    with torch.no_grad():
        actor.log_std.weight.zero_()
        actor.log_std.bias.fill_(-3.0)
    return {"samples": len(x), "epochs": epochs, "initial_mse": initial, "final_mse": mse(),
            "initial_log_std": -3.0}
