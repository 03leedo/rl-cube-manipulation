"""Shared phase-free observation, action and checkpoint format for SAC and ROS.

All positions use the physical grasp centre in base_link (m). Roll is the wrist
joint angle, not camera yaw. Changing any encoding requires a new VERSION.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VERSION = "g15_single_27x5_v1"
OBS_SIZE = 27
ACTION_SIZE = 5


def _vec(value, size, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"invalid {name}, expected {size} finite values")
    return array


def _bounded(vector, limit):
    length = np.linalg.norm(vector)
    return vector if length <= limit else vector * (limit / length)


def _gripper_bounds(closed, opened):
    if not math.isfinite(closed) or not math.isfinite(opened) or closed >= opened:
        raise ValueError("invalid gripper calibration")


@dataclass(frozen=True)
class SingleSpec:
    goal_xy: tuple[float, float]
    period_s: float
    xyz_step_m: float
    roll_step_rad: float
    closed_rad: float
    open_rad: float

    @classmethod
    def from_config(cls, config, *, real=False):
        ctrl, model = config["control"], config["model"]
        options = config.get("single_policy", {})
        grip = config["real"] if real else ctrl
        period = float(ctrl["policy_period_s"])
        max_xyz, max_roll = float(model["max_eef_step_m"]), float(model["max_joint_delta_rad"])
        xyz = float(options.get("xyz_step_m", max_xyz))
        roll = float(options.get("roll_step_rad", 0.10))
        if not (0 < period < math.inf and 0 < xyz <= max_xyz < math.inf
                and 0 < roll <= max_roll < math.inf):
            raise ValueError("invalid single policy tick or motion limits")
        closed, opened = float(grip["gripper_closed_rad"]), float(grip["gripper_open_rad"])
        _gripper_bounds(closed, opened)
        goal = _vec(config["task"]["goal_center_xy_m"], 2, "goal")
        return cls(tuple(goal), period, xyz, roll, closed, opened)


class SingleObserver:
    """One call per policy tick. Both the camera and simulation use this code."""

    def __init__(self, spec):
        self.spec = spec
        self.reset()

    def reset(self):
        self._q = None
        self._cube = None

    def observe(self, q, eef_xyz, cube_xy, cube_yaw, visible, age_s, previous_action):
        q = _vec(q, 6, "joints")
        hand = _vec(eef_xyz, 3, "grasp centre")
        prev = np.zeros(ACTION_SIZE) if previous_action is None else _vec(
            previous_action, ACTION_SIZE, "previous action")
        if not math.isfinite(age_s) or age_s < 0:
            raise ValueError("invalid camera age")
        if visible:
            if cube_yaw is None or not math.isfinite(cube_yaw):
                raise ValueError("invalid cube yaw")
            self._cube = (_vec(cube_xy, 2, "cube").copy(), float(cube_yaw))
        if self._cube is None:
            raise ValueError("first single-policy observation requires a visible cube")
        xy, yaw = self._cube
        s = self.spec
        velocity = np.zeros(5) if self._q is None else (q[:5] - self._q) / s.period_s
        self._q = q[:5].copy()
        grip = 2 * (q[5] - s.closed_rad) / (s.open_rad - s.closed_rad) - 1
        # A square cube repeats after pi/2. No privileged grasp flag, true cube
        # height, task phase, waypoint, or success detector enters the network.
        obs = np.concatenate((
            q[:5] / np.pi, velocity / 4.0, hand / [0.5, 0.25, 0.25], [grip],
            (xy - hand[:2]) / 0.25, [math.sin(4 * yaw), math.cos(4 * yaw)],
            (np.asarray(s.goal_xy) - hand[:2]) / 0.25,
            [float(visible), age_s / 2.0], prev,
        ))
        return np.clip(obs, -1, 1).astype(np.float32)


@dataclass(frozen=True)
class SingleTarget:
    xyz: np.ndarray
    roll: float
    grip: float

    def gripper_angle(self, closed_rad, open_rad):
        _gripper_bounds(closed_rad, open_rad)
        return float(closed_rad + (open_rad - closed_rad) * ((self.grip + 1.0) / 2))


def decode_action(action, eef_xyz, roll, spec):
    """Bound total XYZ displacement, not just the three components."""
    a = np.clip(_vec(action, ACTION_SIZE, "single action"), -1.0, 1.0)
    hand = _vec(eef_xyz, 3, "grasp centre")
    if not math.isfinite(roll):
        raise ValueError("invalid wrist roll")
    return SingleTarget(hand + _bounded(a[:3], 1.0) * spec.xyz_step_m,
                        float(roll + a[3] * spec.roll_step_rad), float(a[4]))


def encode_action(eef_xyz, roll, target_xyz, target_roll, grip, spec):
    """Map a teacher's physical command into exactly the student's action domain."""
    diff = _vec(target_xyz, 3, "target") - _vec(eef_xyz, 3, "grasp centre")
    a = [*_bounded(diff / spec.xyz_step_m, 1.0),
         (target_roll - roll) / spec.roll_step_rad, grip]
    return np.clip(_vec(a, ACTION_SIZE, "encoded action"), -1, 1).astype(np.float32)


def _contract(config):
    s = SingleSpec.from_config(config)
    return dict(version=VERSION, observation_size=OBS_SIZE, action_size=ACTION_SIZE,
                period_s=s.period_s, xyz_step_m=s.xyz_step_m, roll_step_rad=s.roll_step_rad,
                task=config["task"], sim_pitch_rad=config["model"]["ik"]["fixed_joint_pitch_rad"],
                sim_gripper_rad=[s.closed_rad, s.open_rad])


def _manifest_path(model_path):
    return Path(model_path).with_suffix(".single.json")


def write_manifest(model_path, config, **metadata):
    path = Path(model_path)
    raw = dict(contract=_contract(config), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               training=metadata)
    _manifest_path(path).write_text(json.dumps(raw, indent=2, allow_nan=False), encoding="utf-8")


def validate_manifest(model_path, config):
    """Reject a swapped, old 2D or differently scaled model before loading it."""
    path = Path(model_path)
    try:
        raw = json.loads(_manifest_path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("contract") != _contract(config):
            raise ValueError("single policy contract mismatch")
        if raw.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("single policy SHA256 mismatch")
    except OSError as exc:
        raise ValueError(f"single policy needs both {path} and {_manifest_path(path)}") from exc
    return raw
