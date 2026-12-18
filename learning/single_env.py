"""MuJoCo pick-and-place with one continuous policy decision per control tick.

Only the observation and the five policy outputs participate in control. Contact
history and the noiseless cube pose are used for scoring and diagnostics only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from learning.env import PickPlaceEnv, SuccessTracker, action_change, wrap_angle
from robot.single import ACTION_SIZE, OBS_SIZE, VERSION, SingleObserver, SingleSpec, decode_action


def apply_target(env, target, m):
    """Apply an absolute grasp-centre target via fixed-pitch IK and joint limits."""
    robot = env.robot
    previous = env.data.ctrl[robot.actuators[:4]].copy()
    grip = robot.grip_position()
    # First solve using the measured rotation. Then account for the requested
    # wrist rotation: the off-axis grasp centre must stay on its XYZ target.
    delta = np.asarray(target.xyz) - m["eef"]
    length = np.linalg.norm(delta)
    if length > env.max_eef_step:
        delta *= env.max_eef_step / length
    roll = float(np.clip(target.roll, *robot.ranges[4]))
    joints = previous
    env._last_ik_rejected = True
    for scale in (1.0, 0.5, 0.25, 0.125):
        result = robot.solve_ik(grip + scale * delta, roll, seed=previous)
        if result.ok:
            offset = robot._grip_axes_base(robot._ik_data) @ env.grasp_center_offset
            correction = m["eef"] - grip - offset
            if np.linalg.norm(correction) > 1e-4:
                result = robot.solve_ik(grip + scale * delta + correction, roll, seed=result.joints)
        if result.ok:
            joints = previous + np.clip(result.joints - previous, -env.max_joint_delta, env.max_joint_delta)
            env._last_ik_rejected = False
            break
    if env._last_ik_rejected:
        env._ik_reject_streak += 1
        env._ik_reject_count += 1
    else:
        env._ik_reject_streak = 0
    angle = target.gripper_angle(env.gripper_closed_rad, env.gripper_open_rad)
    robot.command(np.concatenate((joints, [roll, angle])))


@dataclass
class _CarryTracker(SuccessTracker):
    """Count a stable release only after an observed grasp, lift and carry.

    A push, bounce or airborne cube by itself must never start the hold timer.
    All flags below are private to the scorer, including the one-off rewards.
    """

    commanded_open: bool = False
    ever_grasped: bool = False
    ever_lifted: bool = False
    carried: bool = False
    placed: bool = False
    _previous_grasp: bool = False
    _lift_distance: float | None = None
    _valid_carry: bool = False

    def reset(self):
        super().reset()
        self.commanded_open = self.ever_grasped = self.ever_lifted = False
        self.carried = self.placed = self._previous_grasp = self._valid_carry = False
        self._lift_distance = None

    def update(self, cube_pose, contacts, gripper_open, sim_time):
        cfg = self.config
        grasped = contacts.fixed_jaw and contacts.moving_jaw and not gripper_open
        self.ever_grasped |= bool(grasped)
        goal = (sum(cfg.goal_x) / 2, sum(cfg.goal_y) / 2)
        distance = math.dist(cube_pose.center[:2], goal)
        in_area = (cfg.goal_x[0] <= cube_pose.center[0] <= cfg.goal_x[1]
                   and cfg.goal_y[0] <= cube_pose.center[1] <= cfg.goal_y[1])
        if not in_area:
            self._valid_carry = False
        if not grasped or contacts.surface:
            self._lift_distance = None
        elif self._previous_grasp and self.bottom_height(cube_pose) >= cfg.lift_min_height:
            self.ever_lifted = True
            if self._lift_distance is None:
                self._lift_distance = distance
            # The same airborne grasp must visibly transport the cube toward
            # the destination. A vertical pickup after pushing it there fails.
            if self._lift_distance - distance >= cfg.cube_half_size and in_area:
                self.carried = self._valid_carry = True
        self._previous_grasp = bool(grasped)
        opened = gripper_open and self.commanded_open
        status = super().update(cube_pose, contacts, opened and self._valid_carry, sim_time)
        # Expose the measured release even before a valid carry has occurred.
        status.released = bool(opened and not contacts.any_jaw)
        self.lifted = status.lifted = self.ever_lifted
        self.placed |= bool(self._valid_carry and status.released and status.supported and status.bottom_inside)
        return status


class SinglePolicyEnv(PickPlaceEnv):
    """Use the shared simulator, geometry, contacts and renderer with a 5-D action."""

    def __init__(self, config_path: str | Path = "config.yaml", render_mode: str | None = None, *,
                 config: dict | None = None, variant: str = "smooth", difficulty: float = 1.0,
                 dropout_probability: float = 0.0):
        super().__init__(config_path, render_mode, config=config, variant=variant)
        self.single_spec = SingleSpec.from_config(self.config)
        self.observer = SingleObserver(self.single_spec)
        # Real runs require empty open jaws. Map that same physical state
        # through the simulator's own encoder calibration at reset.
        self.initial_qpos = self.initial_qpos.copy()
        self.initial_qpos[5] = self.gripper_open_rad
        if self.robot.ik_config.fixed_joint_pitch_rad is None:
            raise ValueError("single policy requires model.ik.fixed_joint_pitch_rad")
        if self.success_config.hold_seconds <= 0 or self.success_config.lift_min_height <= 0:
            raise ValueError("hold_time_s and lift_min_height_m must be positive")
        if self.frame_skip < 1 or not math.isclose(self.dt, self.single_spec.period_s):
            raise ValueError("policy period must be a whole number of physics steps")
        self.environment_version = "g15_single_v1"
        self.observation_version = VERSION
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACTION_SIZE,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (OBS_SIZE,), dtype=np.float32)
        self.set_difficulty(difficulty)
        if not 0.0 <= dropout_probability <= 1.0:
            raise ValueError("dropout_probability must be in [0, 1]")
        self.dropout_probability = float(dropout_probability)

    def set_difficulty(self, x: float) -> None:
        """Probability of the full initial arm pose on subsequent resets."""
        if not 0.0 <= x <= 1.0:
            raise ValueError("difficulty must be in [0, 1]")
        self.difficulty = float(x)

    def _near_start(self, x, y, yaw):
        """Optional training reset. Start above the cube with open jaws, no contact."""
        point = np.array([x, y, 0.050])
        heading = math.pi / 2 + wrap_angle(yaw, math.pi / 2)
        for _ in range(4):
            roll = self.robot.roll_to_align(heading, 2 * math.pi)
            offset = self.robot._grip_axes_base() @ self.grasp_center_offset
            result = self.robot.solve_ik(point - offset, roll)
            if not result.ok:
                raise RuntimeError("near-grasp reset outside fixed-pitch IK workspace")
            self.robot.set_pose(np.concatenate((result.joints, [roll, self.gripper_open_rad])))
            self._mj.mj_forward(self.model, self.data)

    def reset(self, *, seed=None, options=None):
        # Use Gym's RNG directly. The legacy environment reset also creates a
        # phase controller and a two-dimensional action history.
        gym.Env.reset(self, seed=seed)
        task = self.config["task"]
        x, y, yaw = (float(self.np_random.uniform(*task[key]))
                     for key in ("spawn_x_m", "spawn_y_m", "spawn_yaw_rad"))
        if options and "placement" in options:
            placement = options["placement"]
            x, y, yaw = (float(placement[key]) for key in ("x_m", "y_m", "yaw_rad"))
        if self.observation_noise.enabled:
            self._noise_rng = np.random.default_rng(int(self.np_random.integers(2**63 - 1)))
            self._noise_bias = self._noise_rng.normal(0.0, self.observation_noise.cube_xy_bias_std_m, 2)
        if self.friction_scale_range is not None:
            self.friction_scale = float(self.np_random.uniform(*self.friction_scale_range))
            self.model.geom_friction[:, 0] = self._base_friction * self.friction_scale
        self.near_start = self.difficulty < 1.0 and self.np_random.random() >= self.difficulty
        if self.dropout_probability:
            self._dropout_rng = np.random.default_rng(int(self.np_random.integers(2**63 - 1)))

        self._mj.mj_resetData(self.model, self.data)
        self.robot.set_pose(self.initial_qpos)
        self._mj.mj_forward(self.model, self.data)
        if self.near_start:
            self._near_start(x, y, yaw)
        cfg = self.success_config
        centre = self.robot.base_to_world(np.array([x, y, cfg.surface_z + cfg.cube_half_size + 2e-4]))
        half_yaw = (yaw + math.atan2(*self.robot._base_rotation()[1::-1, 0])) / 2
        self.data.qpos[self.cube_qpos:self.cube_qpos + 7] = [*centre, math.cos(half_yaw), 0, 0, math.sin(half_yaw)]
        self.data.qvel[self.cube_dof:self.cube_dof + 6] = 0.0
        self._mj.mj_forward(self.model, self.data)
        self._check_initial_penetration(x, y, yaw)

        self.initial_placement = (x, y, yaw)
        self._tracker = _CarryTracker(self.success_config)
        self._tracker.commanded_open = self.robot.gripper_angle() >= self.gripper_open_rad - self.open_margin
        self._ik_reject_streak = self._ik_reject_count = self._ticks = 0
        self._done = self._success = self._last_ik_rejected = False
        self._termination_reason = ""
        self._last_action = self._last_previous_action = np.zeros(ACTION_SIZE)
        self._change_sum = 0.0
        self._last_terms = {}
        self._measured = self._measure()
        self._best_reach = self._reach_distance()
        self._best_height = self._worst_push = self._best_hold = self._best_carry = 0.0
        self._age_s = 0.0
        self.observer.reset()
        self._observe()
        self._emit_tick()
        return self._observation(), self._info()

    def _observe(self):
        m = self._measured
        visible = (self._ticks == 0 or not self.dropout_probability
                   or self._dropout_rng.random() >= self.dropout_probability)
        self._age_s = 0.0 if visible else self._age_s + self.dt
        cube, yaw = m["seen_cube"]
        self._obs = self.observer.observe(self.robot.qpos(), m["eef"], cube[:2], yaw,
                                          visible, self._age_s, self._last_action if self._ticks else None)

    def _observation(self):
        # Re-reading a tick must not advance velocity history or sensor dropout.
        return self._obs.copy()

    def _reach_distance(self):
        # Distance to the physical grip point, never fed to the action decoder.
        point = self._measured["pose"].center.copy()
        point[2] += (self.config["control"]["grasp_height_m"] - self.success_config.surface_z
                     - self.success_config.cube_half_size)
        return math.dist(point, self._measured["eef"])

    def _reward(self, previous_milestones, change):
        """Reward new progress only. Repeated grasps and hovering earn nothing."""
        m, tracker = self._measured, self._tracker
        status, pose = m["status"], m["pose"]
        cfg = self.reward_config
        reach, height, push = self._best_reach, self._best_height, self._worst_push
        carry, hold = self._best_carry, self._best_hold
        if not tracker.ever_grasped:
            reach = min(reach, self._reach_distance())
            push = max(push, math.dist(self.initial_placement[:2], pose.center[:2]) - 0.005)
        if m["grasped"]:
            height = max(height, min(tracker.bottom_height(pose), self.success_config.lift_min_height))
        if m["lifted_now"] and tracker._lift_distance is not None:
            goal = self.single_spec.goal_xy
            start = min(tracker._lift_distance, math.dist(self.initial_placement[:2], goal))
            carry = max(carry, start - math.dist(pose.center[:2], goal))
        hold = max(hold, status.hold_elapsed_s)
        grasped, lifted, carried, placed = previous_milestones
        terms = {
            "reach": 2 * cfg.progress_weight * (self._best_reach - reach),
            "push": -4 * cfg.progress_weight * (push - self._worst_push),
            "height": (height - self._best_height) / self.success_config.lift_min_height,
            "transport": 3 * cfg.progress_weight * (carry - self._best_carry),
            "hold": (hold - self._best_hold) / self.success_config.hold_seconds,
            "grasp": 2.0 * (tracker.ever_grasped and not grasped),
            "lift": 3.0 * (tracker.ever_lifted and not lifted),
            "carry": 2.0 * (tracker.carried and not carried),
            "place": 3.0 * (tracker.placed and not placed),
            "success": cfg.success_bonus * self._success,
            "failure": -cfg.failure_penalty * (self._done and not self._success
                                                 and self._termination_reason != "time_limit"),
            "action_change": -cfg.action_change_weight * change,
            "time": -0.1 * self.dt,
        }
        self._best_reach, self._best_height, self._worst_push = reach, height, push
        self._best_carry, self._best_hold = carry, hold
        return terms

    def step(self, action):
        if self._done:
            raise RuntimeError("reset() required after episode end")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (ACTION_SIZE,) or not np.isfinite(action).all():
            raise ValueError(f"expected {ACTION_SIZE} finite actions")
        action = np.clip(action, -1, 1)
        tracker = self._tracker
        milestones = tracker.ever_grasped, tracker.ever_lifted, tracker.carried, tracker.placed
        target = decode_action(action, self._measured["eef"], self.robot.qpos()[4], self.single_spec)
        before = self.data.ctrl[self.robot.actuators].copy()
        apply_target(self, target, self._measured)
        goal = self.data.ctrl[self.robot.actuators].copy()
        tracker.commanded_open = bool(goal[5] >= self.gripper_open_rad - self.open_margin)
        for i in range(1, self.frame_skip + 1):
            self.data.ctrl[self.robot.actuators] = before + (goal - before) * (i / self.frame_skip)
            self._mj.mj_step(self.model, self.data)
        self._mj.mj_forward(self.model, self.data)
        self._ticks += 1
        self._measured = self._measure()
        reason = self._physical_failure(self._measured)
        if not reason and self._ik_reject_streak >= self.max_ik_rejects:
            reason = "ik_failure"
        if not reason and self._measured["status"].success:
            self._success, reason = True, "success"
        if not reason and self.data.time >= self.success_config.time_limit - 1e-9:
            reason = "time_limit"
        self._termination_reason = reason
        self._done = bool(reason)
        change = action_change(action, self._last_action)
        self._change_sum += change
        self._last_previous_action, self._last_action = self._last_action, action
        self._last_terms = self._reward(milestones, change)
        self._observe()
        self._emit_tick()
        truncated = reason == "time_limit"
        reward = float(sum(self._last_terms.values()))
        return self._observation(), reward, self._done and not truncated, truncated, self._info()

    def _info(self):
        m, t = self._measured, self._tracker
        status = m["status"]
        x, y, yaw = self.initial_placement
        return {
            "stage": "single SAC",  # Constant display label for evaluate.record_video.
            "elapsed_s": float(self.data.time), "ticks": self._ticks,
            "success": self._success, "is_success": self._success,
            "termination_reason": self._termination_reason,
            "initial_x_m": x, "initial_y_m": y, "initial_yaw_rad": yaw,
            "near_start": self.near_start, "cube_age_s": self._age_s,
            "cube_position_m": m["pose"].center.tolist(), "cube_yaw_rad": float(m["pose"].yaw),
            "eef_position_m": m["eef"].tolist(), "gripper_angle_rad": float(m["gripper_angle"]),
            "grasped": m["grasped"], "ever_grasped": t.ever_grasped, "lifted": t.ever_lifted,
            "carried": t.carried, "placed": t.placed, "released": status.released,
            "bottom_inside": status.bottom_inside, "supported": status.supported,
            "hold_elapsed_s": status.hold_elapsed_s,
            "action": self._last_action.tolist(), "previous_action": self._last_previous_action.tolist(),
            "reward_terms": dict(self._last_terms), "ik_rejected": self._last_ik_rejected,
            "ik_reject_count": self._ik_reject_count,
            "mean_action_change": self._change_sum / self._ticks if self._ticks else 0.0,
            "environment_version": self.environment_version, "observation_version": self.observation_version,
        }
