"""full 모드(#73) 리플레이 버퍼 시연 데이터.

학습 전에 스크립트 시연 회차의 전이(관측, 행동, 보상, 다음 관측)를 SAC 리플레이 버퍼에 넣는다.
처음부터 6차원 행동으로 잡기를 찾는 것은 탐색이 어렵다(10만 Step까지 10개 run 성공 0).
시연은 버퍼의 데이터일 뿐이고 정책·제어 코드에는 들어가지 않는다. 학습이 끝난 정책은
SAC 네트워크 하나로만 행동한다. 시연은 env 내부의 실제 위치를 보므로 실물에서는 쓸 수 없다.
"""
from __future__ import annotations

import numpy as np


def teacher_action(env, obs: np.ndarray, pitch_action: float = -0.8) -> np.ndarray:
    """단순 시연: 큐브 위로 → 내려가 닫기 → 들어 운반 → 내려 놓기 → 위로. 손목 회전은 기준 그대로."""
    c = env.controller
    cfg = c.config
    m = env._measured
    phase = c.phase.name
    e = m["eef"]
    a = np.zeros(6)
    a[3] = pitch_action

    def toward(t):
        d = np.asarray(t, dtype=np.float64) - e
        return np.clip([d[0] / cfg.action_scale_xy_m, d[1] / cfg.action_scale_xy_m, d[2] / cfg.action_scale_z_m], -1, 1)

    cube = np.array(env._controller_state(m).cube_position_m)
    if phase in ("APPROACH", "CLOSE"):
        a[5] = 1.0 if phase == "APPROACH" else -1.0
        if np.linalg.norm(cube[:2] - e[:2]) > 0.004:
            a[:3] = toward([cube[0], cube[1], cfg.approach_height_m])
        else:
            a[:3] = toward([cube[0], cube[1], cfg.grasp_height_m])
            if abs(e[2] - cfg.grasp_height_m) < 0.003:
                a[5] = -1.0
        if phase == "CLOSE":
            a[:3] = 0.0
            a[5] = -1.0
    elif phase in ("LIFT", "TRANSPORT"):
        a[5] = -1.0
        px, py = c.place_xy
        if e[2] < cfg.transport_height_m - 0.02 and np.linalg.norm(e[:2] - [px, py]) > 0.01:
            a[:3] = toward([e[0], e[1], cfg.transport_height_m]) * 0.5
        elif np.linalg.norm(e[:2] - [px, py]) > 0.003:
            a[:3] = toward([px, py, cfg.transport_height_m])
        else:
            a[:3] = toward([px, py, cfg.place_height_m])
            if abs(e[2] - cfg.place_height_m) < 0.003:
                a[5] = 1.0
    else:
        a[5] = 1.0
        px, py = c.place_xy
        a[:3] = toward([px, py, cfg.transport_height_m])
    return a.astype(np.float32)


def fill_replay_buffer(model, env, episodes: int, seed0: int, pitch_action: float = -0.8) -> dict:
    """시연 회차를 model.replay_buffer에 넣는다. 결과 요약을 돌려준다."""
    base = env.unwrapped
    rng = np.random.default_rng(seed0)
    outcomes: dict[str, int] = {}
    transitions = 0
    for k in range(episodes):
        obs, _ = env.reset(seed=seed0 + k)
        # 시연 기울기도 조금씩 다르게: 낮은 기울기 근처에서 고른다.
        pitch = float(np.clip(pitch_action + rng.normal(0.0, 0.15), -1.0, 1.0))
        done = False
        while not done:
            action = teacher_action(base, obs, pitch)
            next_obs, reward, terminated, truncated, info = env.step(action)
            model.replay_buffer.add(obs[None], next_obs[None], action[None], np.array([reward]),
                                    np.array([terminated]), [{"TimeLimit.truncated": bool(truncated and not terminated)}])
            obs = next_obs
            transitions += 1
            done = terminated or truncated
        reason = info.get("termination_reason", "unknown")
        outcomes[reason] = outcomes.get(reason, 0) + 1
    return {"episodes": episodes, "transitions": transitions, "outcomes": outcomes}
