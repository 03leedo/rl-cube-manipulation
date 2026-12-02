"""Official success judgement for the Advanced task (pure Python, no MuJoCo).

Success = every condition below holds continuously for `hold_seconds`,
and the hold completes within the episode time limit:
  * the cube was actually lifted earlier (bottom >= lift_min_height above surface)
  * all four corners of the rotated cube bottom are inside the goal square
  * the cube rests on the work surface
  * the gripper is fully open and no jaw touches the cube
Any break resets the hold timer to zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def cube_bottom_corners(center_xy: np.ndarray, yaw: float, half_size: float) -> np.ndarray:
    """XY of the four bottom corners of a cube rotated by `yaw` about +Z. Shape (4, 2)."""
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
    """Yaw (rotation about +Z) of a MuJoCo wxyz quaternion."""
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


@dataclass
class SuccessConfig:
    goal_x: tuple[float, float] = (0.365, 0.415)
    goal_y: tuple[float, float] = (-0.025, 0.025)
    cube_half_size: float = 0.0125
    surface_z: float = -0.0048495945
    lift_min_height: float = 0.010        # cube bottom above surface to count as lifted
    resting_tolerance: float = 0.003      # cube bottom within this of the surface = resting
    hold_seconds: float = 2.0
    time_limit: float = 30.0

    @classmethod
    def from_task(cls, config: dict) -> "SuccessConfig":
        """Build from a loaded config (the `task:` section of task.yaml)."""
        task = config["task"]
        cx, cy = task["goal_center_xy_m"]
        half_side = 0.5 * float(task["goal_side_m"])
        return cls(
            goal_x=(cx - half_side, cx + half_side),
            goal_y=(cy - half_side, cy + half_side),
            cube_half_size=0.5 * float(task["cube_size_m"]),
            surface_z=float(task["surface_z_m"]),
            lift_min_height=float(task["lift_min_height_m"]),
            resting_tolerance=float(task["resting_tolerance_m"]),
            hold_seconds=float(task["hold_time_s"]),
            time_limit=float(task["time_limit_s"]),
        )


@dataclass
class CubeState:
    center: np.ndarray        # base_link XYZ of the cube centre (m)
    yaw: float                # rad
    gripper_open: bool        # gripper commanded open AND measured open
    jaw_contact: bool         # any jaw geom touching the cube


@dataclass
class SuccessTracker:
    config: SuccessConfig = field(default_factory=SuccessConfig)
    lifted: bool = False
    hold_time: float = 0.0
    succeeded: bool = False
    success_time: float | None = None

    def reset(self) -> None:
        self.lifted = False
        self.hold_time = 0.0
        self.succeeded = False
        self.success_time = None

    def bottom_height(self, state: CubeState) -> float:
        return float(state.center[2] - self.config.cube_half_size - self.config.surface_z)

    def placed_in_goal(self, state: CubeState) -> bool:
        """Instantaneous final-state condition (everything except the hold time)."""
        cfg = self.config
        corners = cube_bottom_corners(state.center[:2], state.yaw, cfg.cube_half_size)
        return (
            self.lifted
            and corners_inside_square(corners, cfg.goal_x, cfg.goal_y)
            and abs(self.bottom_height(state)) <= cfg.resting_tolerance
            and state.gripper_open
            and not state.jaw_contact
        )

    def update(self, state: CubeState, dt: float, elapsed: float) -> bool:
        """Advance by `dt` seconds of physics; `elapsed` is total time after this update.

        Returns True once the task has succeeded (latched).
        """
        if self.succeeded:
            return True
        if self.bottom_height(state) >= self.config.lift_min_height:
            self.lifted = True
        if self.placed_in_goal(state):
            self.hold_time += dt
        else:
            self.hold_time = 0.0
        if self.hold_time >= self.config.hold_seconds - 1e-9 and elapsed <= self.config.time_limit + 1e-9:
            self.succeeded = True
            self.success_time = elapsed
        return self.succeeded
