"""시뮬 ↔ 실물 어댑터 일치 (#18). ROS·모터 없이 오프라인으로 돈다.

oracle 행동으로 시뮬 회차를 돌리면서 매 틱
  - 시뮬 경로: PickPlaceEnv 측정 → ControllerState
  - 실물 경로: 같은 관절값 → week06 FK + robot.adapter.Arm.state(큐브 참값 패킷)
을 만들고, 각각 PhaseController에 넣어 단계·명령이 같은지 본다.
"""
import copy
import math

import numpy as np
import pytest

from learning.env import PickPlaceEnv, load_config
from robot.adapter import Arm
from robot.control import PhaseController
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix

# 시뮬 gripperframe site와 URDF gripper frame은 축 이름만 다르다(고정 회전). 시뮬 잡는 중심
# offset [접근축 x, y, 닫힘축 z]를 실물 frame으로 옮기면 [-z, y, x]다. 예: [-0.010, 0, 0.0165] → [-0.0165, 0, -0.010].
def sim_grasp_center_in_real_frame(cfg):
    x, y, z = cfg["model"]["grasp_center_offset_m"]
    return [-z, y, x]


SIM_JAW_AXIS_IN_REAL_FRAME = [-1.0, 0.0, 0.0]


@pytest.fixture(scope="module")
def setup():
    cfg = load_config("config.yaml")
    real_cfg = copy.deepcopy(cfg)
    real_cfg["real"].update(
        gripper_frame_to_grasp_center=sim_grasp_center_in_real_frame(cfg),
        wrist_yaw_mapping=SIM_JAW_AXIS_IN_REAL_FRAME,
        tool_pitch_rad=1.0, surface_z_m=float(cfg["model"]["surface_z_m"]),
        self_align_grasp=False,  # real-only grasp heuristic; parity covers the sim behaviour
        joint_tolerance_rad=0.05, grasp_gripper_range_rad=[0.03, 0.25],
        gripper_open_rad=None, gripper_closed_rad=None,   # 시뮬 기준 각도로 비교
        grasp_xy_tolerance_m=float(cfg["real"]["grasp_xy_tolerance_m"]), ready_joint_positions_rad=list(cfg["model"]["initial_qpos"]))
    arm = Arm(real_cfg)
    arm.configure_policy()
    # 시뮬은 큐브를 잡은 각도가 빈 닫힘 명령(0.0)과 겹치지 않아야 설정 검사를 통과하는 범위를 만들 수 있다.
    # 검사 전용으로 시뮬에서 잡혀 있는 동안의 각도 범위를 직접 넣는다. 큐브 접촉을 단단하게 한 뒤(#68)
    # 잡힌 각도는 0.088~0.154 rad(처음 양쪽 접촉 순간 포함, seed 0~7). 서보 가속도 모델에서는 그리퍼가 천천히
    # 닫혀 아직 안 잡힌 0.197 rad도 지나가므로 상한을 0.17로 둔다.
    arm.grasp_range = np.array([0.05, 0.17])
    env = PickPlaceEnv(config=cfg)
    yield cfg, real_cfg, arm, env
    env.close()


@pytest.mark.parametrize("seed", [0, 3])
def test_real_adapter_follows_sim_phases(setup, seed):
    cfg, real_cfg, arm, env = setup
    sim_ctrl, real_ctrl = PhaseController(cfg), PhaseController(real_cfg)
    scale = float(cfg["observation"]["error_scale_m"])
    step = float(cfg["control"]["action_scale_xy_m"])
    worst = {"eef": 0.0, "yaw": 0.0}
    phases = []
    original = env._tick

    def tick(action):
        m = env._measured
        s_sim = env._controller_state(m)
        q = env.robot.qpos()
        pose = m["pose"]
        cube = dict(x_m=float(pose.center[0]), y_m=float(pose.center[1]), yaw_rad=float(pose.yaw),
                    bottom_z_m=float(cfg["model"]["surface_z_m"]) + env._tracker.bottom_height(pose))
        s_real = arm.state(forward_matrix(q[:5])[:3, 3], q, cube)
        worst["eef"] = max(worst["eef"], math.dist(s_sim.eef_position_m, s_real.eef_position_m))
        worst["yaw"] = max(worst["yaw"], abs(math.remainder(s_sim.gripper_yaw_rad - s_real.gripper_yaw_rad,
                                                            math.pi / 2)))
        dt = float(env.data.time) - env._last_update_time
        c_sim, p_sim = sim_ctrl.update(s_sim, tuple(action), dt)
        c_real, p_real = real_ctrl.update(s_real, tuple(action), dt)
        phases.append((p_sim.name, p_real.name, c_sim.reason, c_real.reason))
        assert c_sim.gripper_open == c_real.gripper_open
        np.testing.assert_allclose(c_sim.target_position_m, c_real.target_position_m, atol=1e-5)
        return original(action)

    env._tick = tick
    try:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(np.clip(obs[8:10] * scale / step, -1, 1))
            done = terminated or truncated
    finally:
        env._tick = original

    assert info["success"]
    assert [p[0] for p in phases] == [p[1] for p in phases], next(p for p in phases if p[0] != p[1])
    assert phases[-1][2] == phases[-1][3] == "success"
    assert worst["eef"] < 1e-5          # 측정 지연 수정 전에는 0.8 mm
    assert worst["yaw"] < 1e-4
