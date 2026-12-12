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
                                observation_timeout_s=.30, joint_tolerance_rad=.01)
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
        self.args.mode = 'manual'
        with self.assertRaisesRegex(ValueError, 'outside ready'):
            self.t.start()
        self.args.mode = 'ready'
        self.cfg['real']['observation_timeout_s'] = None
        with self.assertRaises(ValueError):
            self.t.start()
        self.cfg['real']['observation_timeout_s'] = .3
        self.goal[5] = 1.08
        with self.assertRaisesRegex(ValueError, 'open goal'):
            self.t.start()
        self.assertIsNone(self.t.output())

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

    def test_partial_open_rejected(self):
        self.start[5] = .495476
        self.sample(self.start)
        with self.assertRaisesRegex(ValueError, 'open goal'):
            self.t.start()
        self.assertIsNone(self.t.output())

    def test_wrong_fk_and_workspace(self):
        self.t.receive('fk', lambda: np.zeros(3))
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            self.t.start()
        self.sample(self.start)
        self.goal[3] -= .25
        with self.assertRaises(ValueError):
            self.t.start()
        self.assertIsNone(self.t.output())

    def policy_trial(self, real=True):
        self.cfg['real'].update(gripper_frame_to_grasp_center=[-.0165,0,-.01],
                                wrist_yaw_mapping=[-1,0,0], surface_z_m=-.00485,
                                tool_pitch_rad=.96, grasp_gripper_range_rad=[.26,.36])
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
