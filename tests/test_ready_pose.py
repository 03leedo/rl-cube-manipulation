"""#59 준비 자세 기록·점검 스크립트의 계산 부분 (ROS 없이)."""
from pathlib import Path
import unittest

import numpy as np

from robot.adapter import read_yaml
from robot.ready_pose import MANUAL_KEYS, POLICY_KEYS, average_joints, missing_keys, report

CONFIG = Path(__file__).resolve().parents[1] / 'config.yaml'
# 12/12 기록의 준비 후보 자세
CANDIDATE = [-0.0506, -1.0723, 0.8529, 1.2195, 1.5079, 0.6305]


class ReadyPoseTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_yaml(CONFIG)
        self.cfg['real'].update(ready_tolerance_rad=.10, gripper_open_rad=.63, gripper_open_tolerance_rad=.05)

    def test_average_joints(self):
        avg = average_joints([[0, 1, 2, 3, 4, .6], [.2, 1, 2, 3, 4, .64]])
        np.testing.assert_allclose(avg, [.1, 1, 2, 3, 4, .62])
        for bad in ([], [[0, 1, 2]], [[0, 1, 2, 3, 4, float('nan')]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                average_joints(bad)

    def test_missing_keys_lists_nulls_per_mode(self):
        real = self.cfg['real']
        real.update({key: None for key in POLICY_KEYS}, joint_tolerance_rad=None, ready_tolerance_rad=None)
        self.assertEqual(missing_keys(self.cfg, MANUAL_KEYS)[:3], list(MANUAL_KEYS))
        real.update(observation_timeout_s=.2, manual_step_limit_m=.005, manual_roll_limit_rad=.05,
                    ready_tolerance_rad=.1)
        self.assertEqual(missing_keys(self.cfg, MANUAL_KEYS), [])
        self.assertIn('surface_z_m', missing_keys(self.cfg, POLICY_KEYS))

    def test_report_without_ready_pose_prints_yaml_line(self):
        self.cfg['real']['ready_joint_positions_rad'] = None
        lines = report(self.cfg, CANDIDATE)
        self.assertEqual(lines[0], 'ready_joint_positions_rad: [-0.0506, -1.0723, 0.8529, 1.2195, 1.5079, 0.6305]')
        self.assertTrue(any('설정 없음' in line for line in lines))
        self.assertEqual(lines[-1], '정책 시작 불가 (위 항목 확인)')

    def test_report_compares_each_joint(self):
        real = self.cfg['real']
        real.update(ready_joint_positions_rad=CANDIDATE, observation_timeout_s=.2, manual_step_limit_m=.005,
                    manual_roll_limit_rad=.05, gripper_frame_to_grasp_center=[0, 0, 0],
                    wrist_yaw_mapping=[1, 0, 0], tool_pitch_rad=.96, surface_z_m=0.)
        now = list(CANDIDATE)
        for grip in (.618, -.017):                             # 그리퍼는 열림·닫힘 모두 OK
            now[5] = grip
            self.assertEqual(report(self.cfg, now)[-1], '정책 시작 가능')
        lines = report(self.cfg, now)
        pitch_line = next(line for line in lines if line.startswith('그리퍼 기울기'))
        self.assertIn('1.000 rad', pitch_line)                 # -1.0723 + 0.8529 + 1.2195
        self.assertIn('하강 기울기 0.960', pitch_line)
        now[1] += .2
        lines = report(self.cfg, now)
        self.assertTrue(any(line.strip().startswith('shoulder_lift') and '벗어남' in line for line in lines))
        self.assertTrue(any('go_ready' in line for line in lines))
        self.assertEqual(lines[-1], '정책 시작 가능')             # 벗어나도 경고만 (#59)


if __name__ == '__main__':
    unittest.main()
