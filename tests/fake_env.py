"""PickPlaceEnv 계약만 흉내 내는 가짜 환경 (MuJoCo 없음).

진짜 환경(learning/env.py의 PickPlaceEnv)이 완성되기 전에 train.py / evaluate.py를
빠르게 시험하려고 만든 것이다. 물리는 없고, 그리퍼 제어점 XY가 행동만큼 움직이는
아주 단순한 규칙만 있다.

지키는 계약 (진짜 환경과 같아야 하는 부분)
  * 관측 float32[12] in [-1, 1]: 단계 one-hot 8 + 정규화 XY 오차 2 + 직전 행동 2
  * 행동 Box(-1, 1, (2,)) float32
  * step()은 매크로 Step: 정책 행동으로 0.05 s 한 틱 → 비정책(규칙) 단계는 환경 안에서
    다음 정책 단계나 회차 종료까지 계속 진행
  * 시간 초과 = truncated, 성공·실패 = terminated
  * info 키, add_tick_callback(fn) (reset 틱 0 포함 매 틱 호출), render() → RGB 배열
  * 같은 seed ⇒ variant와 무관하게 같은 초기 x/y/yaw
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from learning.env import RewardConfig, RewardStep, action_change, compute_reward, load_config
from robot.control import Phase

POLICY_STAGES = (Phase.APPROACH, Phase.TRANSPORT)
SCRIPTED_TICKS = 2          # 규칙 단계 하나가 걸리는 틱 수 (HOLD 제외)
START_EEF_XY = (0.22, 0.0)  # 그리퍼 제어점 시작 위치 (base_link, m)


class FakePickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config_path="config.yaml", render_mode=None, *, variant="baseline", config=None):
        self.config = config if config is not None else load_config(config_path)
        self.render_mode = render_mode
        self.reward_config = RewardConfig.from_config(self.config, variant)
        task, control = self.config["task"], self.config["control"]
        self.dt = float(control["policy_period_s"])
        self.time_limit = float(task["time_limit_s"])
        self.hold_ticks = int(round(float(task["hold_time_s"]) / self.dt))
        self.action_scale = float(control["action_scale_xy_m"])
        self.tolerance = float(control["xy_tolerance_m"])
        self.error_scale = float(self.config["observation"]["error_scale_m"])
        self.goal_xy = np.array(task["goal_center_xy_m"], dtype=np.float64)
        self.spawn = (task["spawn_x_m"], task["spawn_y_m"], task["spawn_yaw_rad"])

        self.observation_space = gym.spaces.Box(-1.0, 1.0, (12,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self._callbacks = []

    # --- 계약 API ---------------------------------------------------------------------
    def add_tick_callback(self, fn) -> None:
        self._callbacks.append(fn)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        placement = (options or {}).get("placement")
        if placement is None:
            # 배치는 RNG의 첫 3개 값만 쓴다 → 같은 seed면 variant와 무관하게 같다.
            x = self.np_random.uniform(*self.spawn[0])
            y = self.np_random.uniform(*self.spawn[1])
            yaw = self.np_random.uniform(*self.spawn[2])
        else:
            x, y, yaw = placement["x_m"], placement["y_m"], placement["yaw_rad"]
        self.initial = (float(x), float(y), float(yaw))
        self.cube_xy = np.array([x, y], dtype=np.float64)
        self.eef_xy = np.array(START_EEF_XY, dtype=np.float64)
        self.stage, self.stage_ticks, self.ticks = Phase.APPROACH, 0, 0
        self.stage_entry = {Phase.APPROACH.name: 0.0}
        self.previous_action = np.zeros(2)
        self.last_action = np.zeros(2)
        self.changes = []
        self.done, self.success, self.reason = False, False, None
        self.hold_ticks_done = 0
        self.last_terms = {}
        self._emit_tick()
        return self._observation(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
        target = self._target()
        d_before = float(np.linalg.norm(target - self.eef_xy))
        previous = self.previous_action

        # 1) 정책 행동으로 한 틱
        self.changes.append(action_change(action, previous))
        self.eef_xy = self.eef_xy + action * self.action_scale
        if self.stage == Phase.TRANSPORT:
            self.cube_xy = self.eef_xy.copy()           # 잡고 옮기는 중
        self.last_action = self.previous_action = action
        self.ticks += 1
        self.stage_ticks += 1
        d_after = float(np.linalg.norm(target - self.eef_xy))
        if d_after < self.tolerance:
            self._enter(Phase(self.stage + 1))
        self._check_time_limit()
        self._emit_tick()

        # 2) 규칙 단계는 다음 정책 단계나 종료까지 환경 안에서 진행
        while self.stage not in POLICY_STAGES and not self.done:
            self._scripted_tick()

        reward, self.last_terms = compute_reward(RewardStep(
            d_before=d_before, d_after=d_after, same_destination=True, action=action,
            previous_action=previous, policy_active=True, success=self.success, failure=False,
        ), self.reward_config)
        terminated = self.done and self.reason != "time_limit"
        truncated = self.done and self.reason == "time_limit"
        return self._observation(), reward, terminated, truncated, self._info()

    def render(self, camera: str = "top_view"):
        """64x96 회색 화면에 큐브(빨강)와 제어점(초록)을 점으로 찍는다. 시점마다 바탕 밝기만 다르다."""
        image = np.full((64, 96, 3), 200 if camera == "top_view" else 120, dtype=np.uint8)
        for xy, color in ((self.cube_xy, (255, 0, 0)), (self.eef_xy, (0, 255, 0))):
            col = int(np.clip((xy[0] - 0.15) / 0.30 * 95, 0, 93))
            row = int(np.clip((0.15 - xy[1]) / 0.30 * 63, 0, 61))
            image[row:row + 3, col:col + 3] = color
        return image

    def close(self):
        pass

    # --- 내부 ------------------------------------------------------------------------
    def _target(self) -> np.ndarray:
        return self.goal_xy if self.stage >= Phase.LIFT else self.cube_xy

    def _enter(self, stage: Phase) -> None:
        self.stage, self.stage_ticks = stage, 0
        self.stage_entry[stage.name] = self.ticks * self.dt
        self.previous_action = np.zeros(2)   # 정책 구간 시작 시 직전 행동 0

    def _check_time_limit(self) -> None:
        if not self.done and self.ticks * self.dt >= self.time_limit - 1e-9:
            self.done, self.reason = True, "time_limit"

    def _scripted_tick(self) -> None:
        self.ticks += 1
        self.stage_ticks += 1
        if self.stage == Phase.HOLD:
            self.hold_ticks_done += 1
            if self.hold_ticks_done >= self.hold_ticks:
                self.done, self.success, self.reason = True, True, "success"
        elif self.stage_ticks >= SCRIPTED_TICKS:
            self._enter(Phase(self.stage + 1))
        self._check_time_limit()
        self._emit_tick()

    def _emit_tick(self) -> None:
        record = {
            "tick": self.ticks, "elapsed_s": round(self.ticks * self.dt, 6), "stage": self.stage.name,
            "eef_position_m": [*self.eef_xy, 0.06], "cube_position_m": [*self.cube_xy, 0.0075],
            "action_xy": list(self.last_action), "success": self.success,
            "termination_reason": self.reason,
        }
        for fn in self._callbacks:
            fn(record)

    def _observation(self) -> np.ndarray:
        obs = np.zeros(12, dtype=np.float32)
        obs[int(self.stage)] = 1.0
        obs[8:10] = np.clip((self._target() - self.eef_xy) / self.error_scale, -1.0, 1.0)
        obs[10:12] = self.previous_action
        return obs

    def _info(self) -> dict:
        x, y, yaw = self.initial
        return {
            "stage": self.stage.name, "elapsed_s": self.ticks * self.dt, "success": self.success,
            "termination_reason": self.reason,
            "initial_x_m": x, "initial_y_m": y, "initial_yaw_rad": yaw,
            "cube_position_m": [*self.cube_xy, 0.0075], "cube_yaw_rad": yaw,
            "eef_position_m": [*self.eef_xy, 0.06],
            "lifted": self.stage > Phase.LIFT, "released": self.stage > Phase.LOWER_RELEASE,
            "bottom_inside": self.stage > Phase.TRANSPORT, "supported": self.stage > Phase.LOWER_RELEASE,
            "hold_elapsed_s": self.hold_ticks_done * self.dt,
            "action_xy": list(self.last_action), "previous_action_xy": list(self.previous_action),
            "reward_terms": dict(self.last_terms), "ik_rejected": False, "ik_reject_count": 0,
            "mean_action_change": float(np.mean(self.changes)) if self.changes else 0.0,
            "stage_entry_times_s": dict(self.stage_entry),
            "environment_version": "fake_env_v1",
            "observation_version": self.config["observation"]["version"],
            "ticks": self.ticks,
        }


def oracle_policy(env: FakePickPlaceEnv):
    """관측의 XY 오차 방향으로 최대한 움직이는 규칙 정책 (SAC.predict와 같은 형태)."""

    class Oracle:
        def predict(self, obs, deterministic=True):
            error_m = np.asarray(obs[8:10], dtype=np.float64) * env.error_scale
            return np.clip(error_m / env.action_scale, -1.0, 1.0).astype(np.float32), None

    return Oracle()


def make_fake_env(config: dict, variant: str, render_mode=None) -> FakePickPlaceEnv:
    """train.main / evaluate.main의 env_factory 자리에 넣는 함수."""
    return FakePickPlaceEnv(config["_source"], render_mode, variant=variant, config=config)


def write_small_config(directory, time_limit_s: float = 1.0, **training) -> str:
    """빠른 테스트용 설정: 짧은 시간 제한과 작은 SAC. 저장소 config.yaml을 복사해 고친다."""
    import yaml

    from learning.env import REPO_ROOT

    config = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    config["task"]["time_limit_s"] = time_limit_s
    # 정책 선택(#23)은 켜는 테스트에서만 넘긴다 (기본으로 켜면 모든 학습 테스트가 선택 회차를 돈다).
    config["training"].update({"learning_starts": 50, "buffer_size": 1000, "batch_size": 16,
                               "net_arch": [16, 16], "policy_selection": None, **training})
    path = directory / "config_small.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return str(path)
