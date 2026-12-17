"""full 모드(#73) 리플레이 버퍼 시연 데이터.

학습 전에 스크립트 시연 회차의 전이(관측, 행동, 보상, 다음 관측)를 SAC 리플레이 버퍼에 넣는다.
처음부터 6차원 행동으로 잡기를 찾는 것은 탐색이 어렵다(10만 Step까지 10개 run 성공 0).
시연은 버퍼의 데이터일 뿐이고 정책·제어 코드에는 들어가지 않는다. 학습이 끝난 정책은
SAC 네트워크 하나로만 행동한다. 시연은 env 내부의 실제 위치를 보므로 실물에서는 쓸 수 없다.
"""
from __future__ import annotations

import math

import numpy as np

from robot.control import Phase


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


def fill_replay_buffer(model, env, episodes: int, seed0: int, pitch_action: float = -0.8,
                       teacher_policy=None, noise_std: float = 0.0, success_only: bool = False,
                       align_yaw: bool = False) -> dict:
    """시연 회차를 model.replay_buffer에 넣는다. 결과 요약을 돌려준다.

    teacher_policy가 있으면 스크립트 대신 그 정책(SB3 모델)의 행동으로 회차를 만든다(자기 모방, 12/18).
    noise_std만큼 행동에 가우스 잡음을 더해 다양하게 하고, success_only면 성공 회차만 버퍼에 넣는다.
    align_yaw면 접근 단계 손목 행동을 측정한 큐브 변에 맞춘다(시연 데이터만, 12/19: 정책이 잡기 전
    손목을 안 돌려 비스듬히 잡았고, 맞춰 잡은 회차는 잡은 뒤 성공률 85%였다). 실행 시 규칙이 아니다.
    """
    base = env.unwrapped
    rng = np.random.default_rng(seed0)
    outcomes: dict[str, int] = {}
    transitions = 0
    for k in range(episodes):
        obs, _ = env.reset(seed=seed0 + k)
        # 시연 기울기도 조금씩 다르게: 낮은 기울기 근처에서 고른다.
        pitch = float(np.clip(pitch_action + rng.normal(0.0, 0.15), -1.0, 1.0))
        done = False
        episode = []
        while not done:
            if teacher_policy is None:
                action = teacher_action(base, obs, pitch)
            else:
                action, _ = teacher_policy.predict(obs, deterministic=True)
                action = np.clip(action + rng.normal(0.0, noise_std, np.shape(action)), -1.0, 1.0).astype(np.float32)
                if align_yaw and base.controller.phase == Phase.APPROACH:
                    ctl = base.controller
                    st = base._controller_state(base._measured)
                    need = math.remainder(st.cube_yaw_rad - ctl._arm_normal_yaw(st), math.pi / 2)
                    action[4] = float(np.clip(need / ctl.config.policy_yaw_scale_rad, -1.0, 1.0))
            next_obs, reward, terminated, truncated, info = env.step(action)
            episode.append((obs, next_obs, action, reward, terminated, truncated))
            obs = next_obs
            done = terminated or truncated
        reason = info.get("termination_reason", "unknown")
        outcomes[reason] = outcomes.get(reason, 0) + 1
        if success_only and not info.get("success", False):
            continue
        for o, n, a, r, term, trunc in episode:
            model.replay_buffer.add(o[None], n[None], a[None], np.array([r]),
                                    np.array([term]), [{"TimeLimit.truncated": bool(trunc and not term)}])
            transitions += 1
    return {"episodes": episodes, "transitions": transitions, "outcomes": outcomes}
