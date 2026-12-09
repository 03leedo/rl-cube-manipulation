import mujoco
import numpy as np
import pytest

from learning.env import ROLL, IKConfig, SimRobot, load_config, resolve_path, wrap_angle

CFG = load_config("config.yaml")
CUBE_Z = CFG["model"]["surface_z_m"] + 0.5 * CFG["task"]["cube_size_m"]
READY = np.array(CFG["model"]["initial_qpos"])


@pytest.fixture(scope="module")
def robot():
    model = mujoco.MjModel.from_xml_path(str(resolve_path(CFG["model"]["scene"])))
    data = mujoco.MjData(model)
    r = SimRobot(model, data, IKConfig.from_dict(CFG["model"]["ik"]))
    r.set_pose(READY)
    mujoco.mj_forward(model, data)
    return r


def reset(robot):
    robot.set_pose(READY)
    mujoco.mj_forward(robot.model, robot.data)


def test_wrap_angle():
    assert wrap_angle(3 * np.pi / 4, np.pi / 2) == pytest.approx(-np.pi / 4)
    assert wrap_angle(0.1) == pytest.approx(0.1)


# 시작 영역 네 모서리, 중앙, 목표 중심을 집기 높이와 그 위 50 mm에서 확인한다.
POINTS = [(x, y) for x in (0.270, 0.330) for y in (-0.060, 0.060)] + [(0.300, 0.0), (0.390, 0.0)]


@pytest.mark.parametrize("xy", POINTS)
@pytest.mark.parametrize("dz", [0.0, 0.05])
@pytest.mark.parametrize("roll", [-np.pi / 4, 0.0, np.pi / 4])
def test_ik_reaches_workspace(robot, xy, dz, roll):
    reset(robot)
    result = robot.solve_ik(np.array([xy[0], xy[1], CUBE_Z + dz]), roll)
    assert result.ok, f"pos err {result.position_error:.4f} m, pitch {np.degrees(result.pitch):.1f} deg"


def test_ik_report_pitch_table(robot, capsys):
    """판정 테스트가 아니라 작업 영역별 최소 pitch를 출력한다."""
    rows = []
    for xy in POINTS:
        reset(robot)
        result = robot.solve_ik(np.array([xy[0], xy[1], CUBE_Z]), 0.0)
        rows.append(f"{xy}: {np.degrees(result.pitch):.0f} deg")
    with capsys.disabled():
        print("\nmin pitch at grasp height:", "; ".join(rows))


def test_roll_to_align_turns_jaw_axis(robot):
    for desired in (-0.7, -0.2, 0.3, 0.75):
        reset(robot)
        r = robot.roll_to_align(desired)
        q = robot.qpos()
        q[ROLL] = r
        robot.set_pose(q)
        mujoco.mj_forward(robot.model, robot.data)
        assert abs(wrap_angle(robot.jaw_yaw() - desired, np.pi / 2)) < 0.02



def test_fixed_joint_pitch_mode_keeps_joint_sum_and_reaches_target():
    """#16: 실물과 같은 고정 pitch(관절 합)로 풀면 관절 합이 유지되고 위치도 맞는다."""
    import dataclasses
    from learning.env import PickPlaceEnv

    env = PickPlaceEnv("config.yaml")
    env.reset(seed=0)
    robot = env.robot
    fixed = np.pi / 2 - np.radians(32.0)
    robot.ik_config = dataclasses.replace(robot.ik_config, fixed_joint_pitch_rad=fixed)
    for target in ([0.30, 0.0, 0.06], [0.39, 0.0, 0.016]):
        result = robot.solve_ik(np.array(target), 0.0)
        assert result.ok, target
        assert abs(result.joints[1:4].sum() - fixed) < 0.01
        assert abs(np.degrees(result.pitch) - 32.0) < 1.0
    env.close()



def test_joint_pitch_schedule_interpolates_radius_and_height():
    """#16: 반경·높이 규칙. 범위 밖은 끝값, 높을수록 관절 합이 작아진다(더 기울어짐)."""
    cfg = IKConfig(joint_pitch_schedule={"radius_m": [0.28, 0.39], "joint_pitch_rad": [1.5, 1.0],
                                         "height_slope_rad_per_m": 2.0, "reference_height_m": 0.016})
    assert cfg.joint_pitch_for([0.20, 0.0, 0.016]) == pytest.approx(1.5)
    assert cfg.joint_pitch_for([0.39, 0.0, 0.016]) == pytest.approx(1.0)
    assert cfg.joint_pitch_for([0.0, 0.335, 0.016]) == pytest.approx(1.25)
    assert cfg.joint_pitch_for([0.39, 0.0, 0.066]) == pytest.approx(0.9)
    assert IKConfig().joint_pitch_for([0.3, 0.0, 0.0]) is None
