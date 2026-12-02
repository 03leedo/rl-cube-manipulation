"""MuJoCo-side robot helper: top-down IK, wrist alignment, gripper and contacts.

The grasp control point is the `gripperframe` site. Its +X axis is the approach
direction (pointing down for a top-down grasp) and its +Z axis is the direction in
which the jaws close, so the "jaw yaw" is the base-frame yaw of gripperframe +Z.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
IK_JOINTS = JOINT_NAMES[:4]          # position + keep the approach axis vertical
ROLL, GRIPPER = 4, 5
DOWN = np.array([0.0, 0.0, -1.0])


def wrap_angle(angle: float, period: float = 2.0 * np.pi) -> float:
    """Wrap to [-period/2, period/2)."""
    return float((angle + 0.5 * period) % period - 0.5 * period)


@dataclass
class IKConfig:
    iterations: int = 40              # per pitch candidate
    damping: float = 0.01
    orientation_weight: float = 0.05  # metres of position error per radian of pitch error
    pitch_step_rad: float = 0.0873    # 5 deg search step
    max_pitch_rad: float = 0.70       # 40 deg; SO-101 cannot point straight down at X~0.39
    max_position_error_m: float = 0.002
    max_pitch_error_rad: float = 0.02

    @classmethod
    def from_dict(cls, data: dict) -> "IKConfig":
        return cls(**data)


@dataclass
class IKResult:
    joints: np.ndarray       # values for IK_JOINTS
    position_error: float    # m
    pitch: float             # rad, approach-axis tilt from straight down (toward the arm's radial direction)
    ok: bool


class Robot:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, ik: IKConfig | None = None) -> None:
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

        jaw_prefixes = ("fixed_jaw_collision", "moving_jaw_collision")
        self.jaw_geoms = {
            prefix: {i for i in range(model.ngeom)
                     if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(prefix)}
            for prefix in jaw_prefixes
        }

    # --- frames -----------------------------------------------------------------------
    def _base_rotation(self) -> np.ndarray:
        return self.data.site_xmat[self.base_site].reshape(3, 3)

    def base_to_world(self, point: np.ndarray) -> np.ndarray:
        return self.data.site_xpos[self.base_site] + self._base_rotation() @ np.asarray(point, dtype=np.float64)

    def world_to_base(self, point: np.ndarray) -> np.ndarray:
        return self._base_rotation().T @ (np.asarray(point, dtype=np.float64) - self.data.site_xpos[self.base_site])

    # --- state ------------------------------------------------------------------------
    def qpos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_adr].copy()

    def grip_position(self) -> np.ndarray:
        """gripperframe position in base_link."""
        return self.world_to_base(self.data.site_xpos[self.grip_site])

    def _grip_axes_base(self, data: mujoco.MjData | None = None) -> np.ndarray:
        data = data or self.data
        return self._base_rotation().T @ data.site_xmat[self.grip_site].reshape(3, 3)

    def jaw_yaw(self) -> float:
        """Base-frame yaw of the jaw closing axis (gripperframe +Z projected on XY)."""
        axis = self._grip_axes_base()[:, 2]
        return float(np.arctan2(axis[1], axis[0]))

    def gripper_angle(self) -> float:
        return float(self.data.qpos[self.qpos_adr[GRIPPER]])

    def set_pose(self, qpos: np.ndarray) -> None:
        """Teleport joints and actuator targets (reset only)."""
        self.data.qpos[self.qpos_adr] = qpos
        self.data.qvel[self.dof_adr] = 0.0
        self.data.ctrl[self.actuators] = qpos

    def command(self, joints: np.ndarray) -> None:
        """Position targets for all six actuators."""
        self.data.ctrl[self.actuators] = joints

    # --- IK ---------------------------------------------------------------------------
    def solve_ik(self, target_base_xyz: np.ndarray, roll: float, seed: np.ndarray | None = None,
                 pitch_hint: float | None = None) -> IKResult:
        """XYZ + pitch IK over pan/lift/elbow/wrist_flex (same idea as the course IK).

        The approach axis is constrained to cos(p)*down + sin(p)*radial, where radial is
        the horizontal direction from the shoulder_pan axis to the target. Position (3)
        plus pitch (1) gives 4 equations for 4 joints, so a feasible pitch is solved
        exactly. The SO-101 cannot point straight down at the far end of the workspace
        (e.g. the goal at X=0.39), so the smallest feasible pitch in [0, max_pitch] is
        searched, starting next to `pitch_hint` (the previous step's pitch).
        wrist_roll is held at `roll` (it spins the jaws about the approach axis).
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
        if result.ok:                                   # walk down while still feasible
            while k > 0:
                lower = solve(pitches[k - 1], result.joints)
                if not lower.ok:
                    break
                result, k = lower, k - 1
            return result
        best = result
        for j in range(k + 1, len(pitches)):           # walk up until feasible
            result = solve(pitches[j], best.joints)
            if result.ok:
                return result
            if result.position_error < best.position_error:
                best = result
        return best

    def _solve_pose(self, target_world: np.ndarray, approach_world: np.ndarray, roll: float,
                    start: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Damped least squares for gripperframe position + approach direction."""
        cfg = self.ik_config
        m, d = self.model, self._ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.qpos_adr[:4]] = start
        d.qpos[self.qpos_adr[ROLL]] = roll
        dofs = self.dof_adr[:4]
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        w = cfg.orientation_weight
        for _ in range(cfg.iterations):
            mujoco.mj_forward(m, d)
            e_pos = target_world - d.site_xpos[self.grip_site]
            e_rot = np.cross(d.site_xmat[self.grip_site].reshape(3, 3)[:, 0], approach_world)
            if np.linalg.norm(e_pos) < 2e-4 and np.linalg.norm(e_rot) < 2e-3:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self.grip_site)
            jac = np.vstack((jacp[:, dofs], w * jacr[:, dofs]))
            err = np.concatenate((e_pos, w * e_rot))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + cfg.damping ** 2 * np.eye(6), err)
            q = d.qpos[self.qpos_adr[:4]] + np.clip(dq, -0.12, 0.12)
            d.qpos[self.qpos_adr[:4]] = np.clip(q, self.ranges[:4, 0], self.ranges[:4, 1])
        mujoco.mj_forward(m, d)
        pos_err = float(np.linalg.norm(target_world - d.site_xpos[self.grip_site]))
        approach = d.site_xmat[self.grip_site].reshape(3, 3)[:, 0]
        ang_err = float(np.arccos(np.clip(approach @ approach_world, -1.0, 1.0)))
        return d.qpos[self.qpos_adr[:4]].copy(), pos_err, ang_err

    # --- wrist alignment ----------------------------------------------------------------
    def roll_to_align(self, desired_jaw_yaw: float, period: float = 0.5 * np.pi) -> float:
        """Wrist-roll target that turns the jaw axis to `desired_jaw_yaw` modulo `period`.

        A cube is symmetric every 90 deg, so the smallest correction lies within
        +-45 deg. The roll -> jaw-yaw map is only 1:1 when the approach axis is
        vertical, so it is solved with a few Newton steps on a numerical derivative
        (arm joints held at their current values). Solutions outside the joint range
        fall back to another symmetric solution.
        """
        roll0 = float(self.data.qpos[self.qpos_adr[ROLL]])
        low, high = self.ranges[ROLL]
        best_roll, best_err = roll0, float("inf")
        for k in (0, -1, 1, -2, 2):
            roll = roll0
            target = None
            for _ in range(8):
                yaw = self._jaw_yaw_at(roll)
                if target is None:               # pick the k-th symmetric target once
                    target = yaw + wrap_angle(desired_jaw_yaw - yaw, period) + k * period
                err = wrap_angle(target - yaw)
                if abs(err) < 1e-4:
                    break
                slope = (self._jaw_yaw_at(roll + 1e-3) - yaw) / 1e-3
                if abs(slope) < 0.2:             # roll barely turns the jaws here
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
        mujoco.mj_kinematics(self.model, d)
        axis = self._grip_axes_base(d)[:, 2]
        return float(np.arctan2(axis[1], axis[0]))

    # --- contacts ---------------------------------------------------------------------
    def jaw_contacts(self, geom_id: int) -> tuple[bool, bool]:
        """(fixed jaw touching, moving jaw touching) the given geom."""
        fixed = moving = False
        for contact in self.data.contact[: self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if geom_id not in pair:
                continue
            other = (pair - {geom_id}).pop() if len(pair) == 2 else geom_id
            fixed |= other in self.jaw_geoms["fixed_jaw_collision"]
            moving |= other in self.jaw_geoms["moving_jaw_collision"]
        return fixed, moving
