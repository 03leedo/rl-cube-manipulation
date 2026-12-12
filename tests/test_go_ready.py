"""#60 준비 자세 복귀의 계산 부분 (ROS 없이)."""
from pathlib import Path
import unittest

import numpy as np

from robot.adapter import read_yaml
from robot.go_ready import GoReady, next_command

CONFIG = Path(__file__).resolve().parents[1] / 'config.yaml'
READY = [-0.0506, -1.0723, 0.8529, 1.2195, 1.5079, 0.6305]


class NextCommandTests(unittest.TestCase):
    def test_all_joints_arrive_together_within_step(self):
        cmd = next_command(np.zeros(6), np.array([.3, -.1, 0, 0, 0, 0]), .03)
        np.testing.assert_allclose(cmd, [.03, -.01, 0, 0, 0, 0])
        np.testing.assert_allclose(next_command(np.zeros(6), np.full(6, .01), .03), np.full(6, .01))


class GoReadyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_yaml(CONFIG)
        self.cfg['real']['ready_joint_positions_rad'] = list(READY)

    def test_moves_slowly_to_ready_and_keeps_gripper(self):
        start = [0.3, -1.5, 1.4, .5, 1.0, -0.017]                  # 접힌 자세 + 닫힌 그리퍼
        mover = GoReady(self.cfg, speed_rad_s=.3)
        commands, measured, t = [], np.array(start), 0.0
        while True:
            cmd, status = mover.step(measured, t, t)
            if status != 'moving':
                break
            commands.append(cmd)
            measured = cmd.copy()
            t += mover.period
        self.assertEqual(status, 'reached')
        np.testing.assert_allclose(measured[:5], READY[:5], atol=mover.tolerance)
        steps = np.abs(np.diff(np.array([start] + commands), axis=0))
        self.assertLessEqual(steps.max(), .3 * mover.period + 1e-9)   # 0.3 rad/s 이하
        self.assertTrue(all(c[5] == -0.017 for c in commands))          # 그리퍼 유지
        # 가장 먼 관절(손목 꺾임 0.7195 rad)이 0.3 rad/s면 약 2.4 s
        self.assertAlmostEqual(t, .7195 / .3, delta=.1)

    def test_gripper_modes(self):
        start = [0.3, -1.5, 1.4, .5, 1.0, -0.017]
        for mode, expected in (('open', .63), ('close', .20), ('ready', READY[5])):
            with self.subTest(mode=mode):
                self.assertAlmostEqual(GoReady(self.cfg, gripper=mode).target_for(np.array(start))[5], expected)

    def test_stops_on_stale_joint_states(self):
        mover = GoReady(self.cfg)
        measured = np.array([0.3, -1.5, 1.4, .5, 1.0, 0])
        mover.step(measured, 0.0, 0.0)
        cmd, status = mover.step(measured, 0.0, 0.25)                # 0.25 s 동안 새 관절값 없음
        self.assertEqual(status, 'stale_joint_states')
        np.testing.assert_allclose(cmd, measured)                    # 그 자리 유지

    def test_stops_when_arm_does_not_follow(self):
        mover = GoReady(self.cfg, speed_rad_s=.3)
        measured, t = np.array([0.3, -1.5, 1.4, .5, 1.0, 0]), 0.0
        while True:                                                   # 팔이 전혀 안 따라옴 (걸림)
            cmd, status = mover.step(measured, t, t)
            if status != 'moving':
                break
            t += mover.period
        self.assertEqual(status, 'diverged')
        np.testing.assert_allclose(cmd, measured)

    def test_timeout_reports_joint_errors(self):
        mover = GoReady(self.cfg, timeout_s=.5)
        measured, t = np.array([0.3, -1.5, 1.4, .5, 1.0, 0]), 0.0
        while True:
            cmd, status = mover.step(measured, t, t)
            if status != 'moving':
                break
            measured = measured + .1 * (cmd - measured)                # 아주 느리게 따라옴
            t += mover.period
        self.assertEqual(status, 'timeout')
        self.assertIn('elbow_flex', mover.report(measured))

    def test_rejects_missing_or_out_of_limit_ready_pose(self):
        self.cfg['real']['ready_joint_positions_rad'] = None
        with self.assertRaises(ValueError):
            GoReady(self.cfg)
        self.cfg['real']['ready_joint_positions_rad'] = [0, -3.0, 0, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'shoulder_lift'):
            GoReady(self.cfg)


if __name__ == '__main__':
    unittest.main()
