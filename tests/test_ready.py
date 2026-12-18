"""Ready mode regression checks with synthetic feedback and no ROS publishers."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from robot.adapter import forward_matrix, read_yaml
from robot.runner import Trial


class ReadyTest(unittest.TestCase):
    def setUp(self):
        self.clock = 100.
        clock = patch('robot.runner.time.monotonic', side_effect=lambda: self.clock)
        clock.start()
        self.addCleanup(clock.stop)
        self.start = np.array([.013806, -1.612214, 1.601476, .682621, 1.510971, .63])
        self.goal = [-.050621, -1.072253, .852893, 1.219515, 1.507903, .63]
        self.cfg = read_yaml('config.yaml')
        self.cfg['real']['gripper_open_rad'] = .63
        self.cfg['real'].update(ready_joint_positions_rad=self.goal,
                                observation_timeout_s=.30, joint_tolerance_rad=.01,
                                ready_abort_rad=None, ready_tolerance_rad=.05,
                                # Synthetic ready pose was chosen for the earlier tool calibration.
                                tool_pitch_rad=0.9599310885968813,
                                gripper_frame_to_grasp_center=[-0.0295, 0.012, -0.0008])
        self.events = []
        self.args = SimpleNamespace(mode='ready', real=True)
        self.t = Trial(self.args, self.cfg,
                       lambda event, **kw: self.events.append((event, kw)), lambda: self.clock)
        self.sample(self.start)

    def sample(self, q):
        self.t.receive('joints', lambda: q)
        self.t.receive('fk', lambda: forward_matrix(q[:5])[:3, 3])
        self.t.receive('cube', lambda: dict(capture_stamp_sec=self.clock, seq=1))

    def test_real_simulated_feedback(self):
        t = self.t
        self.assertIsNone(t.output())
        t.start()
        np.testing.assert_allclose(t.output().frame_xyz, forward_matrix(self.start[:5])[:3,3])
        t.step()
        self.assertEqual(t.index, 0)
        for i in range(500):
            if t.started is None:
                break
            t.output()
            t.sent(i)
            t.feedback(dict(stamp_ns=i, ok=True))
            t.step()
            self.clock += .05
            self.sample(t.path[t.index][0])
            t.step()
        self.assertIsNone(t.output())
        self.assertEqual(self.events[-1][1]['reason'], 'ready_reached')

    def test_dry_only(self):
        self.args.real = False
        self.cfg['real']['observation_timeout_s'] = None
        self.t.start()
        for i in range(len(self.t.path)):
            self.clock += .05
            self.sample(self.start)
            self.t.step()
        self.assertIsNone(self.t.output())
        self.assertEqual(self.events[-1][1]['reason'], 'ready_preview_complete')
        self.assertFalse(self.events[-1][1]['success'])

    def test_reject_and_stop(self):
        self.t.start()
        self.t.sent(5)
        self.t.feedback(dict(stamp_ns=5, ok=False))
        self.assertIsNone(self.t.output())
        self.t.start()
        self.t.stop('operator_stop')
        self.assertIsNone(self.t.output())

    def test_no_bypass(self):
        with self.assertRaisesRegex(ValueError, 'outside ready.*elbow_flex'):
            self.t.arm.ready(self.start)
        self.cfg['real']['observation_timeout_s'] = None
        with self.assertRaises(ValueError):
            self.t.start()
        self.cfg['real']['observation_timeout_s'] = .3
        self.goal[5] = 1.08
        self.t.samples.pop('cube')
        self.t.start()
        self.assertEqual(self.t.path[-1][0][5], self.start[5])
        self.assertEqual(self.goal[5], 1.08)

    def test_stale_feedback_and_drift(self):
        self.t.start()
        self.clock += .31
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.t.output()
        self.t.stop('stale')
        self.sample(self.start)
        self.t.start()
        self.sample(self.start + np.array([.05,0,0,0,0,0]))
        with self.assertRaisesRegex(ValueError, 'tracking'):
            self.t.output()

    def test_auto_open_before_arm_motion(self):
        self.args.open_empty_gripper = True
        self.start[5] = .472466
        self.sample(self.start)
        t = self.t
        t.start()
        self.assertGreater(t.opening_end, 0)
        for i in range(t.opening_end + 1):
            point = t.path[i][0]
            np.testing.assert_array_equal(point[:5], self.start[:5])
            self.assertEqual(t.output().gripper_rad, point[5])
            t.sent(i)
            t.feedback(dict(stamp_ns=i, ok=True))
            t.step()
            self.assertEqual(i, t.index)
            self.clock += .05
            self.sample(point)
            t.step()
        self.assertEqual(t.index, t.opening_end + 1)
        self.assertAlmostEqual(point[5], .63)
        self.sample(self.start)
        with self.assertRaisesRegex(ValueError, 'open gripper required'):
            t.output()

    def test_auto_open_stalled(self):
        self.args.open_empty_gripper = True
        self.start[5] = .2
        self.sample(self.start)
        t = self.t
        t.start()
        with self.assertRaisesRegex(ValueError, 'ready waypoint timeout'):
            for i in range(30):
                t.output()
                t.sent(i)
                t.feedback(dict(stamp_ns=i, ok=True))
                self.clock += .05
                self.sample(self.start)
                t.step()
        self.assertLess(t.index, t.opening_end)

    def test_slow_elbow_keeps_same_target_until_measured_arrival(self):
        t = self.t
        t.start()
        q = self.start.copy()
        q[2] += .015
        original = t.target
        for i in range(10):
            t.sent(i)
            t.feedback(dict(stamp_ns=i, ok=True))
            self.clock += .05
            self.sample(q)
            t.step()
            self.assertIs(t.output(), original)
        self.assertEqual(self.events[-1][1]['worst_joint'], 'elbow_flex')
        self.clock += .05
        self.sample(self.start)
        t.step()
        self.assertEqual(t.index, 1)

    def test_sensor_updates_cannot_replace_ik_feedback(self):
        t = self.t
        t.start()
        t.sent(1)
        t.feedback(dict(stamp_ns=1, ok=True))
        q = self.start.copy()
        q[2] += .015
        with self.assertRaisesRegex(ValueError, 'IK feedback timeout'):
            for i in range(9):
                self.clock += .05
                self.sample(q)
                t.step()

    def test_auto_open_guards(self):
        self.args.open_empty_gripper = True
        for axis, angle in [(5, .31), (1, -1.87)]:
            q = self.start.copy()
            q[axis] = angle
            self.sample(q)
            with self.assertRaises(ValueError):
                self.t.start()
            self.assertIsNone(self.t.output())

    def test_partial_open_rejected(self):
        self.start[5] = .495476
        self.sample(self.start)
        with self.assertRaisesRegex(ValueError, 'open gripper'):
            self.t.start()
        self.assertIsNone(self.t.output())

    def test_recorded_opening_and_arm_tolerance_are_independent(self):
        q = np.array(self.goal)
        q[0] += .04
        for angle in (.618194, .58, .7):
            q[5] = angle
            self.t.arm.ready(q)
        q[5] = .579
        with self.assertRaisesRegex(ValueError, 'open gripper'):
            self.t.arm.ready(q)
        q[5] = .618194
        q[0] += .02
        with self.assertRaisesRegex(ValueError, 'shoulder_pan'):
            self.t.arm.ready(q)
        self.cfg['real']['gripper_open_tolerance_rad'] = .28
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            self.t.arm.require_open(.618194)

    def test_manual_outside_ready_needs_neither_camera_nor_ready_target(self):
        self.args.mode = 'manual'
        self.args.delta, self.args.roll_delta, self.args.grip = (0., 0., 0.), 0., 'hold'
        self.cfg['real']['ready_joint_positions_rad'] = None
        self.t.samples.pop('cube')
        self.t.start()
        self.t.receive_cube('{"valid":false}')
        self.assertEqual(self.t.output().gripper_rad, self.start[5])
        self.assertIsNotNone(self.t.started)

    def test_wrong_fk_and_workspace(self):
        self.t.receive('fk', lambda: np.zeros(3))
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            self.t.start()
        self.sample(self.start)
        self.goal[3] -= 1.0  # wrist pitch below PITCH_LIMIT
        with self.assertRaises(ValueError):
            self.t.start()
        self.assertIsNone(self.t.output())

    def policy_trial(self, real=True):
        args = SimpleNamespace(mode='policy', prepare_first=True, real=real,
                               config='config.yaml', model='unused')
        with patch('robot.runner.load_policy') as loader:
            self.t = Trial(args, self.cfg,
                           lambda event, **kw: self.events.append((event,kw)), lambda: self.clock)
        self.t.predict.return_value = np.zeros(2)
        self.policy_sample(self.start)
        return self.t

    def policy_sample(self, q, age=0.):
        self.sample(q)
        self.t.receive('cube', lambda: dict(capture_stamp_sec=self.clock-age, seq=1,
                                           x_m=.328,y_m=-.002,yaw_rad=-.13))

    def test_prepare_first_handoff(self):
        t = self.policy_trial()
        t.start()
        for i in range(500):
            t.sent(i)
            t.feedback(dict(stamp_ns=i,ok=True))
            self.clock += .05
            self.policy_sample(t.path[t.index][0])
            t.step()
            if t.arrival_time is not None:
                break
        self.assertIsNotNone(t.arrival_time)
        self.clock += .05
        self.policy_sample(self.goal, age=.1)
        t.step()
        self.assertTrue(t.preparing)
        t.predict.assert_not_called()
        self.clock += .05
        self.policy_sample(self.goal)
        t.step()
        self.assertFalse(t.preparing)
        self.assertIsNone(t.output())
        self.clock += .05
        self.policy_sample(self.goal)
        t.step()
        t.predict.assert_called_once()
        self.assertIsNotNone(t.output())

    def test_prepare_first_stop(self):
        t = self.policy_trial()
        t.start()
        self.assertFalse(t.occlusion_allowed())
        t.sent(9)
        t.feedback(dict(stamp_ns=9,ok=False))
        t.step()
        t.predict.assert_not_called()
        self.assertIsNone(t.output())

    def test_ready_waits_without_commands_and_times_out_without_post_arrival_cube(self):
        t = self.policy_trial()
        self.policy_sample(np.asarray(self.goal))
        t.start()
        for i in range(10):
            t.sent(i)
            t.feedback(dict(stamp_ns=i, ok=True))
            self.clock += .05
            t.receive('joints', lambda: np.asarray(self.goal))
            t.receive('fk', lambda: forward_matrix(self.goal[:5])[:3, 3])
            t.receive_cube('{"valid":false}')
            t.step()
            if t.arrival_time is not None:
                break
        self.assertIsNotNone(t.arrival_time)
        self.assertIsNone(t.output())
        for _ in range(3):
            self.clock += .08
            t.receive('joints', lambda: np.asarray(self.goal))
            t.receive('fk', lambda: forward_matrix(self.goal[:5])[:3, 3])
            t.step()
            self.assertIsNone(t.output())
        self.clock += .08
        with self.assertRaisesRegex(ValueError, 'missing fresh cube after ready'):
            t.step()
        t.predict.assert_not_called()

    def test_prepare_first_preview_has_no_handoff(self):
        t = self.policy_trial(real=False)
        t.start()
        for _ in t.path:
            self.clock += .05
            self.policy_sample(self.start)
            t.step()
        self.assertIsNone(t.output())
        t.predict.assert_not_called()
        self.assertEqual(self.events[-1][1]['reason'], 'ready_preview_complete')


class EmptyGripperByCameraTest(unittest.TestCase):
    """12/18: 조교가 놓은 시작 자세에서 집게가 잡힘 범위 각도(0.336)여도 큐브가 떨어져 보이면 연다."""

    def setUp(self):
        from robot.adapter import Arm
        cfg = read_yaml('config.yaml')
        cfg['real'].update(ready_joint_positions_rad=[.013806, -1.612214, 1.601476, .682621, 1.510971, .63],
                           joint_tolerance_rad=.01)
        self.arm = Arm(cfg)
        self.arm.configure_policy()
        self.q = np.array([.013806, -1.612214, 1.601476, .682621, 1.510971, .336])
        frame = forward_matrix(self.q[:5])
        self.centre = frame[:3, 3] + frame[:3, :3] @ np.asarray(self.arm.offset)

    def plan(self, cube):
        from robot import ready
        return ready.plan(self.arm, self.q, forward_matrix(self.q[:5])[:3, 3], .05,
                          open_empty_gripper=True, cube=cube)

    def test_cube_far_from_jaws_allows_opening(self):
        cube = dict(valid=True, x_m=self.centre[0] + .06, y_m=self.centre[1])
        path = self.plan(cube)
        self.assertAlmostEqual(path[-1][0][5], self.arm.grip_angle(True))

    def test_cube_near_jaws_or_unseen_still_refused(self):
        for cube in (dict(valid=True, x_m=self.centre[0] + .01, y_m=self.centre[1]),
                     dict(valid=False, x_m=None, y_m=None), None):
            with self.assertRaisesRegex(ValueError, 'cannot confirm empty gripper'):
                self.plan(cube)
