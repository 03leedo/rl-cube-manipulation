from pathlib import Path

import mujoco
import numpy as np
import pytest

from g15_pickplace.robot import ROLL, Robot, wrap_angle

ROOT = Path(__file__).resolve().parents[1]
CUBE_Z = -0.0048495945 + 0.0125
READY = np.array([-5.21229e-05, -0.767110505, 1.51528516, 0.0, 0.0, 0.2])


@pytest.fixture(scope="module")
def robot():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "pickplace_scene.xml"))
    data = mujoco.MjData(model)
    r = Robot(model, data)
    r.set_pose(READY)
    mujoco.mj_forward(model, data)
    return r


def test_wrap_angle():
    assert wrap_angle(3 * np.pi / 4, np.pi / 2) == pytest.approx(-np.pi / 4)
    assert wrap_angle(0.1) == pytest.approx(0.1)


# Spawn-region corners, centre and the goal centre, at grasp and hover heights.
POINTS = [(x, y) for x in (0.270, 0.330) for y in (-0.060, 0.060)] + [(0.300, 0.0), (0.390, 0.0)]


@pytest.mark.parametrize("xy", POINTS)
@pytest.mark.parametrize("z", [CUBE_Z, CUBE_Z + 0.05])
@pytest.mark.parametrize("roll", [-np.pi / 4, 0.0, np.pi / 4])
def test_ik_reaches_workspace(robot, xy, z, roll):
    robot.set_pose(READY)
    mujoco.mj_forward(robot.model, robot.data)
    result = robot.solve_ik(np.array([xy[0], xy[1], z]), roll)
    assert result.ok, f"pos err {result.position_error:.4f} m, pitch {np.degrees(result.pitch):.1f} deg"


def test_ik_report_pitch_table(robot, capsys):
    """Not an assertion test: prints the smallest feasible pitch over the workspace."""
    rows = []
    for xy in POINTS:
        robot.set_pose(READY)
        mujoco.mj_forward(robot.model, robot.data)
        result = robot.solve_ik(np.array([xy[0], xy[1], CUBE_Z]), 0.0)
        rows.append(f"{xy}: {np.degrees(result.pitch):.0f} deg")
    with capsys.disabled():
        print("\nmin pitch at grasp height:", "; ".join(rows))


def test_roll_to_align_turns_jaw_axis(robot):
    for desired in (-0.7, -0.2, 0.3, 0.75):
        r = robot.roll_to_align(desired)
        q = robot.qpos()
        q[ROLL] = r
        robot.set_pose(q)
        mujoco.mj_forward(robot.model, robot.data)
        assert abs(wrap_angle(robot.jaw_yaw() - desired, np.pi / 2)) < 0.02
        robot.set_pose(READY)
        mujoco.mj_forward(robot.model, robot.data)
