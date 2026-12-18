"""Real-arm targets outside the fixed-pitch reach are shortened or held, as in the sim env."""
import math

import numpy as np
import pytest

from robot.adapter import Arm, read_yaml
from robot.control import ControlCommand, Phase
from robot import ready
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix
from tests.fake_arm import ROOT


@pytest.fixture
def arm():
    cfg = read_yaml(ROOT / 'config.yaml')
    arm = Arm(cfg)
    arm.configure_policy()
    arm.reset_held()
    return arm


def reachable_q(arm):
    """A pose over the start area at the policy pitch."""
    from robot.adapter import solve
    seed = np.array([0., .3, .3, -.04, 1.5])
    q = solve(seed, np.array([.33, 0., .06]), arm.pitch, offset=arm.offset, axis=arm.axis,
              yaw=arm.real['self_align_heading_rad'], yaw_period=math.pi)
    return np.r_[q, arm.grip_angle(False)]


def command(xyz, opened=False):
    return ControlCommand(tuple(xyz), 1.358, opened, Phase.TRANSPORT, grasp_yaw_period_rad=math.pi)


def centre(arm, q):
    frame = forward_matrix(q[:5])
    return frame[:3, 3] + frame[:3, :3] @ arm.offset


def test_reachable_target_is_unchanged(arm):
    q = reachable_q(arm)
    goal = centre(arm, q) + [.004, 0, 0]
    assert arm.target(command(goal), q) == arm.target(command(goal), q, strict=True)
    assert arm.target(command(goal), q).fallback == ''


def test_overshoot_beyond_reach_is_shortened_not_rejected(arm):
    q = reachable_q(arm)
    here = centre(arm, q)
    far = here + [.12, 0, 0]          # x ~ 0.45: outside the arm's reach at pitch 0.56
    with pytest.raises(ValueError):
        arm.target(command(far), q, strict=True)
    target = arm.target(command(far), q)
    assert target.fallback.startswith('partial:')
    assert target.frame_xyz[0] > forward_matrix(q[:5])[0, 3]


def refuse_all(arm, monkeypatch):
    def refuse(*_):
        raise ValueError('IK target unreachable at requested pitch, roll and joint limits')
    monkeypatch.setattr(arm, 'solve_target', refuse)


def test_unreachable_holds_then_stops_after_one_second(arm, monkeypatch):
    q = reachable_q(arm)
    ok = arm.target(command(centre(arm, q)), q)
    impossible = command(centre(arm, q))
    refuse_all(arm, monkeypatch)
    limit = arm.max_reject_steps()
    assert limit == 20                      # 1 s at 0.05 s, the sim env's ik_valid limit
    for _ in range(limit):
        held = arm.target(impossible, q)
        assert held.fallback == 'hold' and held.frame_xyz == ok.frame_xyz
    with pytest.raises(ValueError, match='IK rejected'):
        arm.target(impossible, q)
    # A reachable command resets the streak.
    monkeypatch.undo()
    assert arm.target(command(centre(arm, q)), q).fallback == ''


def test_held_pose_still_applies_new_gripper_command(arm, monkeypatch):
    q = reachable_q(arm)
    arm.target(command(centre(arm, q), opened=False), q)
    refuse_all(arm, monkeypatch)
    held = arm.target(command(centre(arm, q), opened=True), q)
    assert held.fallback == 'hold' and held.opened and held.gripper_rad == arm.grip_angle(True)


def test_folded_ready_pose_is_realigned_for_the_policy_pitch(arm):
    folded = arm.ready_goal()
    with pytest.raises(ValueError):
        ready.policy_start_solvable(arm, folded)
    goal = ready.align_for_policy(arm, folded)
    assert goal is not None
    ready.policy_start_solvable(arm, goal)
    assert np.allclose(arm.ready_goal(), goal)
    # A pose that already works is kept as configured.
    assert ready.align_for_policy(arm, goal) is None


def test_start_here_accepts_policy_posture_and_refuses_folded_pose(arm):
    folded = arm.ready_goal()
    with pytest.raises(ValueError, match='start-here: pose is not the policy posture.*tool pitch'):
        ready.check_start_here(arm, folded)
    assert np.allclose(arm.ready_goal(), folded)           # 거부하면 준비 목표를 건드리지 않음
    posture, wrist = ready.policy_goal(arm, folded, None)  # --from-current가 맞춰 주는 자세
    posture[5] = arm.grip_angle(True)
    xyz, pitch = ready.check_start_here(arm, posture)
    assert abs(pitch - arm.pitch) < .01 and np.allclose(xyz, wrist, atol=.002)
    assert np.allclose(arm.ready_goal(), posture)
    arm.ready(posture)                                     # 정책 시작 검사도 통과
    low = posture.copy()
    low[3] -= .25                                          # 손목만 굽혀 집게 기울기가 벗어난 자세
    with pytest.raises(ValueError, match='start-here'):
        ready.check_start_here(arm, low)


@pytest.mark.parametrize('limit,turn_deg,rotated_deg', [(0.0, 16.0, 0.0), (0.35, 16.0, 16.0),
                                                         (0.35, 30.0, math.degrees(0.35)), (0.35, -4.0, -4.0)])
def test_self_align_turns_wrist_toward_rotated_cube(arm, limit, turn_deg, rotated_deg):
    # 12/18 034947·035357: 보정 방향에서 12~16도 돌아간 큐브를 한쪽 jaw만 물어 실패.
    arm.real['self_align_max_rotate_rad'] = limit
    heading = arm.real['self_align_heading_rad']
    q = reachable_q(arm)
    frame = forward_matrix(q[:5])[:3, 3]
    cube = dict(x_m=0.30, y_m=0.0, yaw_rad=heading + math.radians(turn_deg), valid=True,
                capture_stamp_sec=1.0, z_m=None)
    state = arm.state(frame, q, cube)
    jaw = heading + math.radians(rotated_deg)
    assert math.remainder(state.cube_yaw_rad - jaw, math.pi / 2) == pytest.approx(0.0, abs=1e-9)
    left = math.radians(turn_deg - rotated_deg)                 # 닫으며 맞출 나머지 각도
    extra = arm.cfg['task']['cube_size_m'] / 2 * (abs(math.cos(left)) + abs(math.sin(left)) - 1)
    assert state.cube_position_m[:2] == pytest.approx((0.30 + extra * math.cos(jaw), extra * math.sin(jaw)))
