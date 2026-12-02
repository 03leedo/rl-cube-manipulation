"""환경·관측·보상·성공 판정 (learning/env.py).

담당: 이도헌
참고: 11주차 week11_sac/env.py·reward.py·config.yaml (12주차 수업 ZIP 내부 자료).

파일 구성 (위에서 아래 순서로 읽으면 된다)
  1. 설정 로딩      load_config / resolve_path / save_resolved          (practice.md 9.2)
  2. 보상           RewardConfig / RewardStep / compute_reward          (practice.md 12.1~12.2)
  3. 성공 판정      SuccessTracker.update(cube_pose, contacts, gripper_open, sim_time)  (10.4)
  4. 시뮬 로봇      SimRobot: XYZ+pitch IK, 손목 정렬, jaw 접촉         (10.3)
  5. 환경           PickPlaceEnv (#2에서 구현)

단계 제어(PhaseController)는 곽동헌 담당 robot/control.py에 있고 환경이 import해서 쓴다.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robot.control import ControllerState, PhaseController  # 곽동헌: 공통 8단계 제어기

REPO_ROOT = Path(__file__).resolve().parents[1]

# =====================================================================================
# 1. 설정 로딩
# =====================================================================================
# 저장소 루트 기준 상대 경로, `~`는 명시적으로 확장한다.
# 필수 값이 null이면 0으로 바꾸지 않고 오류를 낸다 (practice.md 9.2).

REQUIRED_KEYS = (
    "task.cube_size_m", "task.spawn_x_m", "task.spawn_y_m", "task.spawn_yaw_rad",
    "task.goal_center_xy_m", "task.goal_side_m", "task.time_limit_s", "task.hold_time_s",
    "task.lift_min_height_m", "task.resting_tolerance_m", "task.max_resting_tilt_rad",
    "model.scene", "model.surface_z_m", "model.initial_qpos", "model.max_joint_delta_rad",
    "observation.version", "observation.size", "observation.error_scale_m",
    "control.policy_period_s", "control.action_scale_xy_m", "control.approach_height_m",
    "control.grasp_height_m", "control.transport_height_m", "control.place_height_m",
    "control.xy_tolerance_m", "control.z_tolerance_m", "control.gripper_open_rad",
    "control.gripper_closed_rad",
    "reward.progress_weight", "reward.success_bonus", "reward.failure_penalty",
    "reward.baseline_action_change_weight", "reward.smooth_action_change_weight",
)


class ConfigError(ValueError):
    pass


def resolve_path(path: str | Path, root: Path = REPO_ROOT) -> Path:
    path = Path(str(path)).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def get(config: dict, dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"missing config key: {dotted}")
        node = node[part]
    return node


def _get_or_none(config: dict, dotted: str) -> Any:
    try:
        return get(config, dotted)
    except ConfigError:
        return None


def load_config(path: str | Path = "config.yaml", required: tuple[str, ...] = REQUIRED_KEYS) -> dict:
    config_path = resolve_path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    missing = [key for key in required if _get_or_none(config, key) is None]
    if missing:
        raise ConfigError(
            f"{config_path}: null 또는 누락된 필수 값: {', '.join(missing)} "
            "(practice.md 8절 점검 결과로 채운다)"
        )
    config["_source"] = str(config_path)
    return config


def save_resolved(config: dict, run_directory: str | Path, extra: dict | None = None) -> Path:
    """실제 적용한 설정을 runs/<name>/config_resolved.yaml로 저장한다."""
    resolved = copy.deepcopy(config)
    if extra:
        resolved["effective"] = extra
    output = Path(run_directory) / "config_resolved.yaml"
    output.write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return output


# =====================================================================================
# 2. 보상
# =====================================================================================
# r = progress_weight * (d_before - d_after) + success_bonus * I_success
#     - failure_penalty * I_failure - w_change * ||a_t - a_prev||^2
# 기본형은 w_change = baseline_action_change_weight (0.0), 개선형은
# smooth_action_change_weight. 두 모델의 차이는 이 계수 하나뿐이다.
#
# d는 같은 목적지까지의 수평 거리다. 단계가 바뀌어 목적지가 달라진 틱은 progress = 0.
# 성공 보너스는 2초 유지까지 끝난 전체 성공에만 한 번 준다. 시간 초과(truncated)에는
# 실패 페널티를 주지 않는다. 급변 패널티는 정책 단계(APPROACH, TRANSPORT)에서만 계산하고,
# 각 정책 구간이 시작될 때 직전 행동은 0이다.

VARIANTS = ("baseline", "smooth")


@dataclass(frozen=True)
class RewardConfig:
    variant: str = "baseline"
    progress_weight: float = 10.0
    success_bonus: float = 10.0
    failure_penalty: float = 5.0
    action_change_weight: float = 0.0

    @classmethod
    def from_config(cls, config: dict, variant: str) -> "RewardConfig":
        if variant not in VARIANTS:
            raise ConfigError(f"variant는 {VARIANTS} 중 하나여야 한다: {variant!r}")
        reward = config["reward"]
        return cls(
            variant=variant,
            progress_weight=float(reward["progress_weight"]),
            success_bonus=float(reward["success_bonus"]),
            failure_penalty=float(reward["failure_penalty"]),
            action_change_weight=float(reward[f"{variant}_action_change_weight"]),
        )


@dataclass
class RewardStep:
    d_before: float              # m, 틱 시작 시 목적지까지 거리
    d_after: float               # m, 같은 목적지까지 틱 종료 후 거리
    same_destination: bool       # 틱 동안 목적지가 바뀌었으면 False
    action: np.ndarray           # 이번 틱에 실제로 사용한 정규화 XY 행동 (정책 단계가 아니면 0)
    previous_action: np.ndarray  # 직전 행동 (정책 구간 시작 시 0)
    policy_active: bool          # APPROACH/TRANSPORT 틱인지
    success: bool
    failure: bool


def action_change(action: np.ndarray, previous_action: np.ndarray) -> float:
    delta = np.asarray(action, dtype=np.float64) - np.asarray(previous_action, dtype=np.float64)
    return float(np.dot(delta, delta))


def compute_reward(step: RewardStep, config: RewardConfig) -> tuple[float, dict[str, float]]:
    """(total_reward, reward_terms)를 반환한다. total은 항상 terms의 합이다."""
    progress = (step.d_before - step.d_after) if step.same_destination else 0.0
    change = action_change(step.action, step.previous_action) if step.policy_active else 0.0
    terms = {
        "progress": config.progress_weight * float(progress),
        "success": config.success_bonus * float(step.success),
        "failure": -config.failure_penalty * float(step.failure),
        "action_change": -config.action_change_weight * change,
    }
    return float(sum(terms.values())), terms


# =====================================================================================
# 3. 성공 판정
# =====================================================================================
# 아래 조건이 모두 연속 hold_time_s 동안 유지되고, 유지 완료 시각이 time_limit_s 이내면 성공.
#   * lifted: 이전에 큐브 밑면이 작업면 위 lift_min_height_m 이상 올라간 이력
#   * bottom_inside: 회전된 밑면 4꼭짓점이 모두 목표 사각형 안
#   * supported: 밑면이 작업면 높이 ± resting_tolerance, 바닥 접촉, 기울기 < max_resting_tilt
#   * released: 그리퍼 완전 개방, 어느 jaw도 큐브에 닿지 않음
# 하나라도 깨지면 유지 시간은 0으로 돌아간다. 중심점 거리만으로 판정하지 않는다.


def cube_bottom_corners(center_xy: np.ndarray, yaw: float, half_size: float) -> np.ndarray:
    """yaw만큼 회전한 큐브 밑면 꼭짓점 4개의 XY. shape (4, 2)."""
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    local = half_size * np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=np.float64)
    return np.asarray(center_xy, dtype=np.float64)[:2] + local @ rotation.T


def corners_inside_square(corners: np.ndarray, x_range, y_range) -> bool:
    corners = np.asarray(corners, dtype=np.float64)
    return bool(
        np.all(corners[:, 0] >= x_range[0]) and np.all(corners[:, 0] <= x_range[1])
        and np.all(corners[:, 1] >= y_range[0]) and np.all(corners[:, 1] <= y_range[1])
    )


def yaw_from_quaternion(quat_wxyz: np.ndarray) -> float:
    """MuJoCo wxyz quaternion의 +Z축 회전(yaw)."""
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def tilt_from_quaternion(quat_wxyz: np.ndarray) -> float:
    """작업면 법선과 가장 가까운 큐브 면 법선 사이 각도 (큐브는 어느 면이 위여도 된다)."""
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64)
    # 회전 행렬 3행 = 큐브 로컬 x, y, z축의 세계 z 성분
    zs = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
    return float(np.arccos(np.clip(np.max(np.abs(zs)), -1.0, 1.0)))


@dataclass(frozen=True)
class SuccessConfig:
    goal_x: tuple[float, float] = (0.365, 0.415)
    goal_y: tuple[float, float] = (-0.025, 0.025)
    cube_half_size: float = 0.0125
    surface_z: float = -0.0048495945
    lift_min_height: float = 0.010
    resting_tolerance: float = 0.003
    max_resting_tilt: float = 0.1745
    hold_seconds: float = 2.0
    time_limit: float = 30.0

    @classmethod
    def from_config(cls, config: dict) -> "SuccessConfig":
        task = config["task"]
        cx, cy = task["goal_center_xy_m"]
        half_side = 0.5 * float(task["goal_side_m"])
        return cls(
            goal_x=(cx - half_side, cx + half_side),
            goal_y=(cy - half_side, cy + half_side),
            cube_half_size=0.5 * float(task["cube_size_m"]),
            surface_z=float(config["model"]["surface_z_m"]),
            lift_min_height=float(task["lift_min_height_m"]),
            resting_tolerance=float(task["resting_tolerance_m"]),
            max_resting_tilt=float(task["max_resting_tilt_rad"]),
            hold_seconds=float(task["hold_time_s"]),
            time_limit=float(task["time_limit_s"]),
        )


@dataclass
class CubePose:
    center: np.ndarray       # base_link 기준 큐브 중심 XYZ (m)
    yaw: float               # rad
    tilt: float = 0.0        # rad, 작업면 법선 대비 기울기


@dataclass
class Contacts:
    fixed_jaw: bool = False   # 고정 jaw가 큐브에 닿음
    moving_jaw: bool = False  # 움직이는 jaw가 큐브에 닿음
    surface: bool = True      # 큐브가 작업면에 닿음

    @property
    def any_jaw(self) -> bool:
        return self.fixed_jaw or self.moving_jaw


@dataclass
class SuccessStatus:
    lifted: bool
    bottom_inside: bool
    supported: bool
    released: bool
    hold_elapsed_s: float
    success: bool
    success_time_s: float | None
    hold_after_time_limit: bool   # 유지 조건은 채웠지만 30초를 넘김 → 실패·시간 초과


@dataclass
class SuccessTracker:
    config: SuccessConfig = field(default_factory=SuccessConfig)
    lifted: bool = False
    hold_elapsed_s: float = 0.0
    succeeded: bool = False
    success_time_s: float | None = None
    _last_time: float = 0.0
    _stable_before: bool = False

    def reset(self) -> None:
        self.lifted = False
        self.hold_elapsed_s = 0.0
        self.succeeded = False
        self.success_time_s = None
        self._last_time = 0.0
        self._stable_before = False

    def bottom_height(self, pose: CubePose) -> float:
        """큐브 밑면의 작업면 위 높이 (m)."""
        return float(pose.center[2] - self.config.cube_half_size - self.config.surface_z)

    def update(self, cube_pose: CubePose, contacts: Contacts, gripper_open: bool,
               sim_time: float) -> SuccessStatus:
        """sim_time(물리 시간, 초)까지 진행한 상태로 판정을 갱신한다.

        gripper_open은 명령과 실측이 모두 개방일 때만 True로 넘긴다.
        """
        cfg = self.config
        dt = max(0.0, float(sim_time) - self._last_time)
        self._last_time = float(sim_time)

        if self.bottom_height(cube_pose) >= cfg.lift_min_height:
            self.lifted = True
        corners = cube_bottom_corners(cube_pose.center[:2], cube_pose.yaw, cfg.cube_half_size)
        bottom_inside = corners_inside_square(corners, cfg.goal_x, cfg.goal_y)
        supported = (abs(self.bottom_height(cube_pose)) <= cfg.resting_tolerance
                     and contacts.surface and cube_pose.tilt < cfg.max_resting_tilt)
        released = bool(gripper_open) and not contacts.any_jaw

        # PhaseController와 같은 규칙: 조건을 처음 관찰한 샘플 이전 구간은 소급해 세지 않는다.
        stable = self.lifted and bottom_inside and supported and released
        if not self.succeeded:
            if stable and self._stable_before:
                self.hold_elapsed_s += dt
            elif not stable:
                self.hold_elapsed_s = 0.0
        self._stable_before = stable
        hold_done = self.hold_elapsed_s >= cfg.hold_seconds - 1e-9
        within_limit = sim_time <= cfg.time_limit + 1e-9
        if hold_done and within_limit and not self.succeeded:
            self.succeeded = True
            self.success_time_s = float(sim_time)
        return SuccessStatus(
            lifted=self.lifted, bottom_inside=bottom_inside, supported=supported, released=released,
            hold_elapsed_s=self.hold_elapsed_s, success=self.succeeded,
            success_time_s=self.success_time_s,
            hold_after_time_limit=hold_done and not self.succeeded,
        )


# =====================================================================================
# 4. 시뮬 로봇 (MuJoCo)
# =====================================================================================
# 제어점은 `gripperframe` site. +X = 접근 방향, +Z = jaw가 닫히는 방향이므로 "jaw yaw"는
# gripperframe +Z를 base XY 평면에 투영한 각도다.
# SO-101은 작업 영역 끝(목표 X=0.39)에서 수직으로 내려볼 수 없어서 IK는 위치 XYZ와
# 접근축 pitch를 함께 풀고, 가능한 가장 작은 pitch를 찾는다 (시작 영역 대부분 0도,
# 먼 모서리 10도, 목표 30도).

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ROLL, GRIPPER = 4, 5
DOWN = np.array([0.0, 0.0, -1.0])


def wrap_angle(angle: float, period: float = 2.0 * np.pi) -> float:
    """[-period/2, period/2)로 감싼다."""
    return float((angle + 0.5 * period) % period - 0.5 * period)


@dataclass(frozen=True)
class IKConfig:
    iterations: int = 40              # pitch 후보 하나당 반복
    damping: float = 0.01
    orientation_weight: float = 0.05  # pitch 1 rad 오차를 위치 몇 m로 볼지
    pitch_step_rad: float = 0.0873    # 5도 간격 탐색
    max_pitch_rad: float = 0.70       # 40도
    max_position_error_m: float = 0.002
    max_pitch_error_rad: float = 0.02

    @classmethod
    def from_dict(cls, data: dict | None) -> "IKConfig":
        return cls(**(data or {}))


@dataclass
class IKResult:
    joints: np.ndarray       # pan, lift, elbow, wrist_flex
    position_error: float    # m
    pitch: float             # rad, 수직 아래에서 팔 바깥쪽(radial)으로 기운 각도
    ok: bool


class SimRobot:
    def __init__(self, model, data, ik: IKConfig | None = None) -> None:
        import mujoco

        self._mj = mujoco
        self.model, self.data = model, data
        self.ik_config = ik or IKConfig()
        self._ik_data = mujoco.MjData(model)

        def obj(kind, name):
            index = int(mujoco.mj_name2id(model, kind, name))
            if index < 0:
                raise ValueError(f"model has no {name!r}")
            return index

        joints = [obj(mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in joints])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in joints])
        self.ranges = model.jnt_range[joints].copy()
        self.actuators = np.array([obj(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINT_NAMES])
        self.pan_joint = joints[0]
        self.grip_site = obj(mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.base_site = obj(mujoco.mjtObj.mjOBJ_SITE, "baseframe")
        prefixes = ("fixed_jaw_collision", "moving_jaw_collision")
        self.jaw_geoms = {
            prefix: {i for i in range(model.ngeom)
                     if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(prefix)}
            for prefix in prefixes
        }

    # --- 좌표계 --------------------------------------------------------------------------
    def _base_rotation(self) -> np.ndarray:
        return self.data.site_xmat[self.base_site].reshape(3, 3)

    def base_to_world(self, point: np.ndarray) -> np.ndarray:
        return self.data.site_xpos[self.base_site] + self._base_rotation() @ np.asarray(point, dtype=np.float64)

    def world_to_base(self, point: np.ndarray) -> np.ndarray:
        return self._base_rotation().T @ (np.asarray(point, dtype=np.float64) - self.data.site_xpos[self.base_site])

    # --- 상태 ----------------------------------------------------------------------------
    def qpos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_adr].copy()

    def grip_position(self) -> np.ndarray:
        """gripperframe 위치 (base_link)."""
        return self.world_to_base(self.data.site_xpos[self.grip_site])

    def _grip_axes_base(self, data=None) -> np.ndarray:
        data = data or self.data
        return self._base_rotation().T @ data.site_xmat[self.grip_site].reshape(3, 3)

    def jaw_yaw(self) -> float:
        """jaw가 닫히는 축(gripperframe +Z)의 base 기준 yaw."""
        axis = self._grip_axes_base()[:, 2]
        return float(np.arctan2(axis[1], axis[0]))

    def gripper_angle(self) -> float:
        return float(self.data.qpos[self.qpos_adr[GRIPPER]])

    def set_pose(self, qpos: np.ndarray) -> None:
        """관절과 actuator 목표를 한 번에 맞춘다 (reset 전용)."""
        self.data.qpos[self.qpos_adr] = qpos
        self.data.qvel[self.dof_adr] = 0.0
        self.data.ctrl[self.actuators] = qpos

    def command(self, joints: np.ndarray) -> None:
        """6개 actuator의 위치 목표."""
        self.data.ctrl[self.actuators] = joints

    # --- IK ------------------------------------------------------------------------------
    def solve_ik(self, target_base_xyz: np.ndarray, roll: float, seed: np.ndarray | None = None,
                 pitch_hint: float | None = None) -> IKResult:
        """pan/lift/elbow/wrist_flex 4관절로 위치 XYZ + 접근축 pitch를 푼다.

        접근축 = cos(p)*아래 + sin(p)*radial (radial은 shoulder_pan 축에서 목표로 향하는 수평
        방향). 위치 3개 + pitch 1개 = 식 4개, 관절 4개라 가능한 pitch면 정확히 풀린다.
        pitch_hint(직전 pitch) 근처에서 시작해 가능한 가장 작은 pitch를 찾는다.
        wrist_roll은 `roll`로 고정한다 (접근축을 중심으로 jaw를 돌린다).
        """
        cfg = self.ik_config
        target = self.base_to_world(target_base_xyz)
        rot = self._base_rotation()
        pan_axis_xy = self.world_to_base(self.data.xanchor[self.pan_joint])[:2]
        radial = np.zeros(3)
        radial[:2] = np.asarray(target_base_xyz, dtype=np.float64)[:2] - pan_axis_xy
        radial /= max(float(np.linalg.norm(radial)), 1e-9)

        def solve(pitch: float, start: np.ndarray) -> IKResult:
            approach = rot @ (np.cos(pitch) * DOWN + np.sin(pitch) * radial)
            joints, pos_err, ang_err = self._solve_pose(target, approach, roll, start)
            ok = pos_err <= cfg.max_position_error_m and ang_err <= cfg.max_pitch_error_rad
            return IKResult(joints, pos_err, pitch, ok)

        start = self.data.qpos[self.qpos_adr[:4]].copy() if seed is None else np.asarray(seed)
        pitches = np.arange(0.0, cfg.max_pitch_rad + 1e-9, cfg.pitch_step_rad)
        k = int(np.argmin(np.abs(pitches - (pitch_hint or 0.0))))
        result = solve(pitches[k], start)
        if result.ok:                                   # 가능한 동안 pitch를 줄인다
            while k > 0:
                lower = solve(pitches[k - 1], result.joints)
                if not lower.ok:
                    break
                result, k = lower, k - 1
            return result
        best = result
        for j in range(k + 1, len(pitches)):           # 가능해질 때까지 pitch를 키운다
            result = solve(pitches[j], best.joints)
            if result.ok:
                return result
            if result.position_error < best.position_error:
                best = result
        return best

    def _solve_pose(self, target_world: np.ndarray, approach_world: np.ndarray, roll: float,
                    start: np.ndarray) -> tuple[np.ndarray, float, float]:
        """gripperframe 위치 + 접근 방향에 대한 감쇠 최소제곱 IK.

        기구학만 필요하므로 mj_kinematics + mj_comPos를 쓴다 (충돌 계산 생략).
        """
        mj, cfg = self._mj, self.ik_config
        m, d = self.model, self._ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.qpos_adr[:4]] = start
        d.qpos[self.qpos_adr[ROLL]] = roll
        dofs = self.dof_adr[:4]
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        w = cfg.orientation_weight
        for _ in range(cfg.iterations):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            e_pos = target_world - d.site_xpos[self.grip_site]
            e_rot = np.cross(d.site_xmat[self.grip_site].reshape(3, 3)[:, 0], approach_world)
            if np.linalg.norm(e_pos) < 2e-4 and np.linalg.norm(e_rot) < 2e-3:
                break
            mj.mj_jacSite(m, d, jacp, jacr, self.grip_site)
            jac = np.vstack((jacp[:, dofs], w * jacr[:, dofs]))
            err = np.concatenate((e_pos, w * e_rot))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + cfg.damping ** 2 * np.eye(6), err)
            q = d.qpos[self.qpos_adr[:4]] + np.clip(dq, -0.12, 0.12)
            d.qpos[self.qpos_adr[:4]] = np.clip(q, self.ranges[:4, 0], self.ranges[:4, 1])
        mj.mj_kinematics(m, d)
        pos_err = float(np.linalg.norm(target_world - d.site_xpos[self.grip_site]))
        approach = d.site_xmat[self.grip_site].reshape(3, 3)[:, 0]
        ang_err = float(np.arccos(np.clip(approach @ approach_world, -1.0, 1.0)))
        return d.qpos[self.qpos_adr[:4]].copy(), pos_err, ang_err

    # --- 손목 정렬 ------------------------------------------------------------------------
    def roll_to_align(self, desired_jaw_yaw: float, period: float = 0.5 * np.pi) -> float:
        """jaw 축을 `desired_jaw_yaw` (mod period)로 돌리는 wrist_roll 목표.

        큐브는 90도마다 대칭이라 가장 작은 보정은 ±45도 안에 있다. 접근축이 기울어 있으면
        roll과 jaw yaw가 1:1이 아니므로, 수치 미분으로 Newton 반복을 몇 번 한다(팔 관절은
        현재 값 고정). 관절 범위를 벗어나면 다른 대칭 해를 쓴다.
        """
        roll0 = float(self.data.qpos[self.qpos_adr[ROLL]])
        low, high = self.ranges[ROLL]
        best_roll, best_err = roll0, float("inf")
        for k in (0, -1, 1, -2, 2):
            roll = roll0
            target = None
            for _ in range(8):
                yaw = self._jaw_yaw_at(roll)
                if target is None:
                    target = yaw + wrap_angle(desired_jaw_yaw - yaw, period) + k * period
                err = wrap_angle(target - yaw)
                if abs(err) < 1e-4:
                    break
                slope = (self._jaw_yaw_at(roll + 1e-3) - yaw) / 1e-3
                if abs(slope) < 0.2:             # 이 자세에서는 roll이 jaw를 거의 못 돌림
                    break
                roll += float(np.clip(wrap_angle(err) / slope, -0.5, 0.5))
            err = abs(wrap_angle(desired_jaw_yaw - self._jaw_yaw_at(roll), period))
            if low <= roll <= high and err < best_err - 1e-6:
                best_roll, best_err = roll, err
            if best_err < 1e-3:
                break
        return best_roll

    def _jaw_yaw_at(self, roll: float) -> float:
        d = self._ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.qpos_adr[ROLL]] = roll
        self._mj.mj_kinematics(self.model, d)
        axis = self._grip_axes_base(d)[:, 2]
        return float(np.arctan2(axis[1], axis[0]))

    # --- 접촉 ----------------------------------------------------------------------------
    def jaw_contacts(self, geom_id: int) -> tuple[bool, bool]:
        """(고정 jaw 접촉, 움직이는 jaw 접촉) 여부."""
        fixed = moving = False
        for contact in self.data.contact[: self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if geom_id not in pair:
                continue
            other = (pair - {geom_id}).pop() if len(pair) == 2 else geom_id
            fixed |= other in self.jaw_geoms["fixed_jaw_collision"]
            moving |= other in self.jaw_geoms["moving_jaw_collision"]
        return fixed, moving


# =====================================================================================
# 5. 환경
# =====================================================================================


class PickPlaceEnv:
    """Gymnasium 환경 구현 전 자리 표시자 (#2에서 구현). 생성 시 미구현을 알린다."""

    def __init__(self, config_path="config.yaml", render_mode=None):
        raise NotImplementedError("PickPlaceEnv 미구현: docs/practice.md 9~11절을 구현하세요.")
